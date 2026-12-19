"""Export a blinded deck or score one complete review against the sealed key."""

import argparse
import csv
import json
import math
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

BUGS = (
    "copy",
    "proxy",
    "future",
    "random_time",
    "duplicates",
    "scaler",
    "threshold",
    "slice",
    "calibration",
)
LIMIT = 600


def export(root: Path, seed: int) -> None:
    from benchmarks.audit.run import CHECKS, case, matches
    from ml.audit.runner import run_audit

    rng = random.Random(seed)
    deck = [*BUGS, *["clean"] * 5]
    rng.shuffle(deck)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    public = root / "review"
    public.mkdir()
    key = {}
    with (public / "answers.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "decision", "seconds", "evidence"])
        for i, (kind, s) in enumerate(
            zip(deck, rng.sample(range(10000, 1000000), len(deck)), strict=True)
        ):
            label = f"R{i + 1:02}"
            folder = public / label
            folder.mkdir()
            inp = replace(case(kind, s), model=None)
            assert inp.train is not None and inp.claimed_metric is not None
            inp.train.to_parquet(folder / "train.parquet", index=False)
            inp.data.assign(probability=inp.predictions).to_parquet(
                folder / "evaluation.parquet", index=False
            )
            (folder / "claim.json").write_text(inp.claimed_metric.model_dump_json())
            writer.writerow([label, "", "", ""])
            start = time.perf_counter()
            result = run_audit(inp, CHECKS, seed=s)
            elapsed = time.perf_counter() - start
            key[label] = {
                "kind": kind,
                "seed": s,
                "hit": any(matches(kind, f) for f in result.findings),
                "seconds": elapsed,
                "audit": result.model_dump(mode="json"),
            }
    (root / "key.json").write_text(json.dumps(key, allow_nan=False))


def score(key_file: Path, answers: Path) -> dict[str, Any]:
    key = json.loads(key_file.read_text())
    with answers.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(key) or {r["case"] for r in rows} != set(key):
        raise ValueError("Supply each case exactly once")
    human = []
    for row in rows:
        decision = row["decision"]
        codes = decision.split("|")
        elapsed = float(row["seconds"])
        if (
            (decision not in ("clear", "uncertain") and not set(codes).issubset(BUGS))
            or not math.isfinite(elapsed)
            or not 0 < elapsed <= LIMIT
            or not row["evidence"].strip()
        ):
            raise ValueError(f"Invalid answer for {row['case']}")
        kind = key[row["case"]]["kind"]
        hit = any(code in BUGS for code in codes) if kind == "clean" else kind in codes
        human.append({"kind": kind, "hit": hit, "seconds": elapsed})

    def summary(records: list[dict[str, Any]]) -> dict[str, Any]:
        positives = [r["hit"] for r in records if r["kind"] != "clean"]
        negatives = [r["hit"] for r in records if r["kind"] == "clean"]
        return {
            "detected": sum(positives),
            "planted": len(positives),
            "detection_rate": statistics.mean(positives),
            "alarms": sum(negatives),
            "controls": len(negatives),
            "alarm_rate": statistics.mean(negatives),
            "median_seconds": statistics.median(r["seconds"] for r in records),
            "total_seconds": sum(r["seconds"] for r in records),
        }

    return {
        "human": summary(human),
        "machine": summary(list(key.values())),
        "abstained": sum(r["decision"] == "uncertain" for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=int, metavar="PRIVATE_SEED")
    mode.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        print(json.dumps(score(args.root / "key.json", args.score), indent=2))
    else:
        export(args.root, args.export)
