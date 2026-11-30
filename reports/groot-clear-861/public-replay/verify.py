"""Verify the historical inputs and compare public SAPIEN replay judgments."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TR, JR = "task_success", "instruction_success"
HISTORICAL_HASHES = {
    "kit.jsonl": "a3f1c3cfe3d44cc4a055da810bc31044a3abaabd770fb8a07f414bc921f88290",
    "internal-native.jsonl": "bdb00f0ede0cdbdec803fd241b64e3d3560a5db89fa6eb4b606b3bde59a0d79a",
}
CASE_TABLE_HASH = "9a88101906acce3ecc55011121bd012e85047ba4a9b75f9e7a670309d7d0951b"


def indexed(path, digest=None):
    raw = path.read_bytes()
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path.name}: unexpected file hash")
    rows = [json.loads(line) for line in raw.splitlines()]
    index = {row["case_id"]: row for row in rows}
    if len(rows) != 861 or len(index) != 861:
        raise ValueError(f"{path.name}: expected 861 unique cases")
    return index


def outcomes(row):
    tr, jr = row[TR], row[JR]
    if (
        row["domain"] != "test"
        or type(tr) is not bool
        or type(jr) is not bool
        or (jr and not tr)
    ):
        raise ValueError(f"Invalid clear judgment: {row['case_id']}")
    return tr, jr


def compare(root, case_table=None):
    kit, native = (
        indexed(root.parent / name, digest)
        for name, digest in HISTORICAL_HASHES.items()
    )
    public = indexed(root / "receipts.jsonl")
    if kit.keys() != native.keys() or kit.keys() != public.keys():
        raise ValueError("Public and historical case sets differ")
    cases = indexed(case_table, CASE_TABLE_HASH) if case_table else None
    if cases is not None and cases.keys() != kit.keys():
        raise ValueError("Unrecognized case set")

    seen, tasks, differences = set(), {}, []
    for shard in sorted((root / "predictions").glob("*.jsonl.gz")):
        task = shard.name.removesuffix(".jsonl.gz")
        counts = tasks[task] = Counter()
        with gzip.open(shard, "rb") as stream:
            for raw in stream:
                row = json.loads(raw)
                cid = row["case_id"]
                if (
                    cid in seen
                    or cid not in kit
                    or task != row["task"]
                    or row["domain"] != "test"
                ):
                    raise ValueError(f"Duplicate or unexpected prediction: {cid}")
                if cases is not None and cases[cid]["task"] != task:
                    raise ValueError(f"Task differs from release table: {cid}")
                digest = hashlib.sha256(raw).hexdigest()
                if (
                    not digest
                    == kit[cid]["prediction_sha256"]
                    == public[cid]["prediction_sha256"]
                ):
                    raise ValueError(f"Prediction hash mismatch: {cid}")
                seen.add(cid)
                historical_tr, historical_jr = outcomes(kit[cid])
                if outcomes(native[cid]) != (historical_tr, historical_jr):
                    raise ValueError(f"Historical reference files disagree: {cid}")
                tr, jr = outcomes(public[cid])
                counts.update(
                    cases=1,
                    historical_TR=int(historical_tr),
                    historical_JR=int(historical_jr),
                    public_TR=int(tr),
                    public_JR=int(jr),
                    TR_disagreements=int(tr != historical_tr),
                    JR_disagreements=int(jr != historical_jr),
                )
                if (tr, jr) != (historical_tr, historical_jr):
                    differences.append(cid)
    if seen != kit.keys() or len(tasks) != 8:
        raise ValueError("Incomplete prediction coverage")
    totals = Counter()
    for counts in tasks.values():
        totals.update(counts)
    return {
        "tasks": tasks,
        "total": totals,
        "disagreement_case_ids": sorted(differences),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=Path, help="Optional released evaluation/test-cases.jsonl"
    )
    report = compare(HERE, parser.parse_args().cases)
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["disagreement_case_ids"]))
