# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import gzip
import json

import pytest

from examples.math_code_data import build_dataset
from examples.math_code_data.export_calibration_text import export_calibration_text
from examples.math_code_data.format_conversations import digest, output_dialogue


def write_archive(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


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

    def export_small_archive(blockap, output):
        return export_calibration_text(blockap, output, expected_count=2)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(build_dataset, "export_calibration_text", export_small_archive)
        build_dataset.main(["--blockap", str(tmp_path), "--output", str(output)])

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
