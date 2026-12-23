"""Print only aggregate evidence, requiring both artifacts for each paired run."""

import json
import sys
from pathlib import Path

from replay import CASES


def summarize(out: Path) -> None:
    for name in CASES:
        for variant in ("submitted", "removed"):
            path = out / name / variant
            result = json.loads((path / "results.json").read_text())
            report = json.loads((path / "report.json").read_text())
            if report["claimed_metric"]["value"] != result["auc"]:
                raise ValueError(f"Mismatched claim for {path}")
            candidates = [
                f["check_id"]
                for f in report["findings"]
                if f["check_id"].startswith("leakage.") and f["column"] == "duration"
            ]
            print(
                name,
                variant,
                round(result["auc"], 4),
                round(result["seconds"], 2),
                candidates or "no duration evidence",
            )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
