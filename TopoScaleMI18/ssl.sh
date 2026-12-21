#!/bin/bash
set -eu
source env.sh
export CUDA_VISIBLE_DEVICES=$2
python pretrain/train.py --project-root "$PWD" --datasets "$1" --data data/motor --sleep data/sleep --out runs/ssl_"$1" --device cuda:0 --preset full --match-motor-steps --epochs 100 --steps 400 --batch 4 --seed 42 --select motor --save-every 0 "${@:3}"
touch runs/ssl_"$1"/finished
