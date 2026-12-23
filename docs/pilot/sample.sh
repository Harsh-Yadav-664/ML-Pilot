#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ref=043f489cc317198a14fdc30f657322eab6994081
git cat-file -e "$ref^{commit}" 2>/dev/null || git fetch origin "$ref"
support=$(mktemp -d)
git archive "$ref" benchmarks/audit/run.py | tar -x -C "$support"
export PYTHONPATH="backend:$support" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
from benchmarks.audit.run import CHECKS, case, matches
from ml.audit.runner import run_audit
from ml.reports.audit import build_audit_report

run = run_audit(case("proxy", 102), CHECKS, seed=102)
if not any(matches("proxy", f) for f in run.findings):
    raise SystemExit("Proxy was missed. Review before replacing the sample.")
report = build_audit_report(run).to_markdown()
Path("docs/pilot/sample-audit.md").write_text(
    "> Public demonstration · Benchmark A, proxy, seed 102. No client data. "
    "See [review guide](audit.md) before interpreting the score.\n\n" + report.rstrip() + "\n"
)
PY
