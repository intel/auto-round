# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export full, tokenizer-independent dialogues from a Block-AP archive."""

import argparse
import gzip
import json
import os
import tempfile
from pathlib import Path

from examples.math_code_data.format_conversations import digest, output_dialogue


def read_archive(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def export_calibration_text(blockap: Path, output: Path, expected_count=4096):
    if output.exists():
        raise FileExistsError(output)
    records = {}
    for row in read_archive(blockap / "raw_records.jsonl.gz"):
        rid = row["id"]
        if rid in records:
            raise ValueError(f"Duplicate raw record: {rid}")
        records[rid] = row
    if len(records) != expected_count:
        raise ValueError(f"Expected {expected_count} raw records, got {len(records)}")

    window_ids = set()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            for window in read_archive(blockap / "train_tokens.jsonl.gz"):
                wid = window["id"]
                segments = window["segments"]
                if wid in window_ids or len(segments) != 1:
                    raise ValueError(f"Duplicate window or invalid segment count: {wid}")
                window_ids.add(wid)
                rid = segments[0]["record_id"]
                row = records.pop(rid, None)
                if row is None or row["domain"] != window["domain"]:
                    raise ValueError(f"Missing, reused, or mismatched raw record {rid} for {wid}")
                ref = row.get("referenced_record")
                messages = output_dialogue(row["kind"], row["record"], ref["record"] if ref else None)
                if digest(messages) != row["dialogue_sha256"]:
                    raise ValueError(f"Dialogue hash mismatch: {rid}")
                if not messages or not all(isinstance(m["content"], str) for m in messages):
                    raise ValueError(f"Expected text messages: {rid}")
                text = "\n\n".join(f"{m['role'].capitalize()}:\n{m['content']}" for m in messages)
                provenance = {"source_row": row["provenance"]}
                if ref:
                    provenance["referenced_row"] = ref.get("provenance")
                item = dict(
                    id=wid,
                    record_id=rid,
                    source=row["source"],
                    domain=row["domain"],
                    text=text,
                    messages=messages,
                    provenance=provenance,
                )
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        if records or len(window_ids) != expected_count:
            raise ValueError(f"Expected {expected_count} matched windows, got {len(window_ids)}")
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink()
    return len(window_ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blockap", required=True, type=Path, help="Directory with the raw and token archives")
    parser.add_argument("--output", required=True, type=Path, help="New UTF-8 JSONL file")
    parser.add_argument("--expected-count", type=int, default=4096)
    args = parser.parse_args(argv)
    count = export_calibration_text(args.blockap, args.output, args.expected_count)
    print(f"Exported {count} complete dialogues to {args.output}")


if __name__ == "__main__":
    main()
