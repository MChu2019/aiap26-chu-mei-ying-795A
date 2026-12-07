#!/usr/bin/env bash
set -euo pipefail

# Sinar Bakery demand-forecasting pipeline
# Designed to work with:  uv run bash run.sh
# Also works with plain bash on Linux/Mac when python3 is available.

echo "=== Sinar Bakery pipeline ==="
echo "Working directory: $(pwd)"

# Prefer the Python that uv (or the active venv) provides.
# Fall back in a sensible order for different environments.
if command -v python >/dev/null 2>&1; then
  PYTHON=python
elif command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v py >/dev/null 2>&1; then
  PYTHON=py
else
  echo "ERROR: No Python interpreter found (tried python, python3, py)"
  exit 1
fi

echo "Using: $($PYTHON --version 2>&1)  ($PYTHON)"

# Ensure data is present
if [ ! -f data/bakery.db ]; then
  echo "ERROR: data/bakery.db not found"
  exit 1
fi

# Check required packages (uv already installs them from pyproject.toml)
$PYTHON -c "import pandas, numpy, sqlite3" 2>/dev/null || {
  echo "Missing dependencies. If you are using uv, run:  uv sync"
  echo "Otherwise:  $PYTHON -m pip install pandas numpy scipy"
  exit 1
}

echo "Running pipeline.py ..."
$PYTHON src/pipeline.py

if [ -f submission.csv ]; then
  echo "SUCCESS: submission.csv written"
  echo "Rows: $(wc -l < submission.csv)"
  head -n 5 submission.csv
else
  echo "ERROR: submission.csv was not produced"
  exit 1
fi

echo "=== Done ==="
