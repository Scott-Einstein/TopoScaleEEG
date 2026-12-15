set -eu
cd /data/qia/TopoScaleEEG
export HOME=/data/qia/TopoScaleEEG/experiments/mi TMPDIR=/data/qia/TopoScaleEEG/experiments/mi PATH=/data/qia/miniconda3/envs/cellpose/bin:$PATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2; mkdir -p "$HOME"; export PYTHONPATH="$HOME/lib:$PWD/backbone" PIP_DISABLE_PIP_VERSION_CHECK=1; 
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
if ! test -f "$HOME/mi.npz"; then
    bash motor_imagery/download.sh
    python -u motor_imagery/mi_dataset.py
fi
python -u motor_imagery/mi_train.py
python motor_imagery/report.py
python motor_imagery/power.py
