#!/usr/bin/env bash
# One command: models -> collect -> ingest -> sysid -> benchmark -> tests
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/setup_menagerie.sh
python3 -m pip install -e . -q
python3 -m armsimid.cli all
python3 -m pytest -q
echo "Done. See results/sysid, results/benchmark."
