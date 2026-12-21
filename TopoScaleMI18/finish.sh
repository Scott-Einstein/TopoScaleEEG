#!/bin/bash
set -eu
source env.sh
for d in scratch motor mixed; do
 until [ -f runs/mi_2026/$d/finished ]; do
  if ! tmux has-session -t "=mi18_${d}_heads" 2>/dev/null && ! tmux has-session -t "=mi18_$d" 2>/dev/null; then echo "Check logs for $d"; exit 1; fi
  sleep 45
 done
done
python audit.py
