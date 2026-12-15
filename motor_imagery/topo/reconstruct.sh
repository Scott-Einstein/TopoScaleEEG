set -eo pipefail
cd /data/qia/TopoScaleEEG
export HOME=$PWD/experiments/mi TMPDIR=$PWD/experiments/mi PATH=/data/qia/miniconda3/envs/cellpose/bin:$PATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2; export PYTHONPATH="$HOME/lib:$PWD/backbone:$PWD/pretrain:$PWD/motor_imagery"; 
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$HOME/topo_v1"

python -u motor_imagery/topo/reconstruction.py | tee "$HOME/topo_v1/matched.log"
