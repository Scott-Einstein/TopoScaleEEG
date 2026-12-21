#!/bin/bash
cd /data/qia/TopoScaleMI18
date
tmux ls 2>/dev/null | grep mi18
for f in logs/{data,motor2,mixed,scratch,motor_heads,mixed_heads,smoke,audit}.log; do
 if [ -s "$f" ]; then echo "$f"; tail -2 "$f" | cut -c1-150; fi
done
for x in validation result; do printf '%s /18: ' "$x"; find runs/mi_2026 -name "$x.json" | wc -l; done
