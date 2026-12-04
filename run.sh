#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install uv, then rerun this script." >&2
  exit 1
fi
uv run python src/pipeline.py

if [[ ! -s submission.csv ]]; then
  echo "submission.csv was not created or is empty." >&2
  exit 1
fi
header="$(head -n 1 submission.csv)"
if [[ "$header" != "date,outlet_id,item_id,predicted_demand,trays" ]]; then
  echo "submission.csv has an unexpected header: $header" >&2
  exit 1
fi
echo "submission.csv exists and has the expected columns."

