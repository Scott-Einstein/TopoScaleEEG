#!/bin/bash
set -eu
source env.sh
init=$1
export CUDA_VISIBLE_DEVICES=$2
ready=runs/ssl_$init/finished
if [ "$init" = scratch ]; then ready=runs/ssl_motor/data/motor/prepared.pt; fi
until [ -f "$ready" ]; do sleep 15; done
python matrix.py "$init" --epochs 50 --batch-size 64 --head-lr 0.001 --encoder-lr 0.0003 --scratch-lr 0.0003 --ea --seed "${3:-2026}" --device cuda:0
