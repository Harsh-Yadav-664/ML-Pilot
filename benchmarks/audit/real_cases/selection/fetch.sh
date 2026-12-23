#!/bin/bash
set -C
set -euo pipefail
# Fetch documentation only. No external code runs.
gh api repos/scikit-learn/scikit-learn/contents/doc/common_pitfalls.rst?ref=25dee604bae18205b01548348388baf7a1cdfe0e --jq .content | base64 -d > "$1"
sha256sum "$1" | grep '^6e2b42374fbb521c35f29eeab05bcbfa9744eed344b5f92e41013338ff60a2f5 '
