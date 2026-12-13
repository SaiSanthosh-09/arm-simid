#!/usr/bin/env bash
# Measure control-loop jitter for 4 conditions on THIS kernel.
#   KERNEL_TAG=normal   ./scripts/jitter_matrix.sh      (run while booted into the stock kernel)
#   KERNEL_TAG=rt       ./scripts/jitter_matrix.sh      (run while booted into PREEMPT_RT)
# Needs: sudo (for SCHED_FIFO) and stress-ng (sudo apt install stress-ng).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${KERNEL_TAG:-normal}"
DUR="${DURATION:-60}"
CPU="${CPU:-2}"          # loop pinned here; stress-ng runs on the other cores
PY="${PYTHON:-python3}"
run() {  # label rt_priority
  sudo -E env "PATH=$PATH" "$PY" -m armsimid.cli jitter-run --label "$1" --rt "$2" --cpu "$CPU" --duration "$DUR"
}
echo "== ${TAG}: idle, default scheduler =="; run "${TAG}_idle_cfs" 0
echo "== ${TAG}: idle, SCHED_FIFO 80 ==";     run "${TAG}_idle_fifo" 80
OTHERS=$(( $(nproc) - 1 ))
stress-ng --cpu "$OTHERS" --vm 2 --vm-bytes 256M --timeout "$((DUR * 2 + 20))s" >/dev/null 2>&1 &
SP=$!; sleep 3
echo "== ${TAG}: stress-ng load, default scheduler =="; run "${TAG}_load_cfs" 0
echo "== ${TAG}: stress-ng load, SCHED_FIFO 80 ==";     run "${TAG}_load_fifo" 80
kill "$SP" 2>/dev/null || true
echo "Now compare:  python3 -m armsimid.cli jitter-plot results/jitter/*.csv"
