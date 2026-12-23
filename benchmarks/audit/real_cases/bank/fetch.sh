#!/usr/bin/env bash
# Usage: bash fetch.sh NEW_FILE. Fetch only the public data, never run external code.
set -euo pipefail
set -C
umask 077
gh api -H 'Accept: application/vnd.github.raw+json' \
  'repos/Jessi-Liu/bank-marketing-prediction/contents/data/bank-full.csv?ref=441f235ac38717b9fc19beb142bf31335090fd45' > "$1"
printf 'd1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d  %s\n' "$1" | sha256sum -c -
