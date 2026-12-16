# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples import math_code_data
from examples.math_code_data import build_dataset
from examples.math_code_data.check_data_overlap import BenchmarkIndex, gate
from examples.math_code_data.export_calibration_text import export_calibration_text
from examples.math_code_data.format_conversations import digest, output_dialogue


def write_archive(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


@pytest.mark.parametrize("nsamples,seqlen", [(None, None), (1024, 4096), (1, 512)])
def test_build_without_aime_or_archive(tmp_path, monkeypatch, nsamples, seqlen):
    def benchmarks(argv):
        assert "--aime90" not in argv
        Path(argv[argv.index("--out") + 1]).write_text("benchmark inputs", encoding="utf-8")

    def training(argv):
        assert Path(argv[argv.index("--benchmarks") + 1]).is_file()
        if nsamples is None:
            assert "--recipe" not in argv
        else:
            recipe = json.loads(Path(argv[argv.index("--recipe") + 1]).read_text(encoding="utf-8"))
            config = recipe["blockap"]
            assert config["window_length"] == seqlen
            expected = [205, 51, 307, 154, 307] if nsamples == 1024 else [1]
            assert [source["windows"] for source in config["sources"]] == expected
        (Path(argv[argv.index("--out") + 1]) / "blockap").mkdir(parents=True)
        return 0

    paths = []

    def export(archive, output, expected_count):
        assert archive.is_dir()
        assert expected_count == (4096 if nsamples is None else nsamples)
        paths.append(archive)
        output.write_text('{"text": "example"}\n', encoding="utf-8")
        return 1

    monkeypatch.setattr(math_code_data, "prepare_benchmark_texts", SimpleNamespace(main=benchmarks), raising=False)
    monkeypatch.setattr(math_code_data, "prepare_training_data", SimpleNamespace(main=training), raising=False)
    monkeypatch.setattr(build_dataset, "export_calibration_text", export)
    output = tmp_path / "calibration.jsonl"
    argv = ["--output", str(output)]
    if nsamples is not None:
        argv.extend(["--nsamples", str(nsamples), "--seqlen", str(seqlen)])
    build_dataset.main(argv)
    assert json.loads(output.read_text(encoding="utf-8")) == {"text": "example"}
    assert not paths[0].exists()


def test_export_preserves_window_order_and_full_dialogues(tmp_path):
    math = {"problem": "question", "generated_solution": "reasoning\n" * 1000}
    code = {"dataset": "apps", "r1_generation": "full solution"}
    ref = {"question": "original question", "starter_code": "def solve():"}
    raw = [
        dict(
            id="math",
            kind="math",
            domain="math",
            source="math",
            record=math,
            provenance={},
            dialogue_sha256=digest(output_dialogue("math", math)),
        ),
        dict(
            id="code",
            kind="code",
            domain="code",
            source="code",
            record=code,
            provenance={},
            referenced_record={"record": ref},
            dialogue_sha256=digest(output_dialogue("code", code, ref)),
        ),
    ]
    windows = [
        dict(id=row["id"] + ":0", domain=row["domain"], segments=[{"record_id": row["id"]}], input_ids=[7])
        for row in reversed(raw)
    ]
    write_archive(tmp_path / "raw_records.jsonl.gz", raw)
    write_archive(tmp_path / "train_tokens.jsonl.gz", windows)
    output = tmp_path / "text.jsonl"

    assert gate(BenchmarkIndex([]), tmp_path)["status"] == "PASS"
    report = gate(BenchmarkIndex([{"benchmark": "math500", "id": "test", "text": math["problem"]}]), tmp_path)
    assert report["status"] == "FAIL"
    assert report["blockap"]["contamination_hits"][0]["benchmark"] == "math500"

    build_dataset.main(["--blockap", str(tmp_path), "--nsamples", "2", "--output", str(output)])

    first, second = map(json.loads, output.read_text(encoding="utf-8").splitlines())
    assert [first["record_id"], second["record_id"]] == ["code", "math"]
    assert first["messages"] == output_dialogue("code", code, ref)
    assert "def solve():" in first["text"]
    assert second["text"].endswith(math["generated_solution"])
    with pytest.raises(FileExistsError):
        export_calibration_text(tmp_path, output, 2)

    raw[0]["dialogue_sha256"] = "incorrect"
    write_archive(tmp_path / "raw_records.jsonl.gz", raw)
    invalid_output = tmp_path / "invalid.jsonl"
    with pytest.raises(ValueError, match="Dialogue hash mismatch"):
        export_calibration_text(tmp_path, invalid_output, 2)
    assert not invalid_output.exists()
