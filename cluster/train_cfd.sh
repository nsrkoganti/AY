#!/usr/bin/env bash
# cluster/train_cfd.sh — AY CFD training on Arrhenius GH200 GPUs.
#
# PREREQUISITES: run cluster/build_cache.sh first.
#
# Single GPU:  sbatch --gpus=1 cluster/train_cfd.sh
# Multi GPU:   sbatch --gpus=4 cluster/train_cfd.sh
#
# Resume after timeout/preemption:
#   sbatch --export=ALL,RESUME=1 cluster/train_cfd.sh

#SBATCH -J ay_cfd
#SBATCH -A naiss2026-4-225-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH -c 32
#SBATCH -t 24:00:00
#SBATCH --mem=256G
#SBATCH -o logs/cfd_%j.out
#SBATCH -e logs/cfd_%j.err

set -euo pipefail

REPO_DIR="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/AY"
DATA_ROOT="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/airfrans/Dataset"
CACHE_DIR="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/ay_cache"
OUT_DIR="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/ay_checkpoints"
VENV="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/ay_env"

mkdir -p "$OUT_DIR" logs

module load GPU/Python/3.13.5-bundle-SciPy-2025.07-mpi4py-4.1.0-gcc-2025b-eb
source "$VENV/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYVISTA_OFF_SCREEN=true
export DISPLAY=""
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0

N_GPUS="${SLURM_GPUS:-1}"

CKPT_ARG=""
if [[ "${RESUME:-0}" == "1" ]] && [[ -f "${OUT_DIR}/ay_cfd_latest.pt" ]]; then
    CKPT_ARG="--checkpoint ${OUT_DIR}/ay_cfd_latest.pt"
    echo "Resuming from ${OUT_DIR}/ay_cfd_latest.pt"
fi

cd "$REPO_DIR"

torchrun \
    --nproc_per_node="${N_GPUS}" \
    --master_port=29500 \
    train.py \
        --physics       cfd \
        --data_root     "$DATA_ROOT" \
        --cache_dir     "$CACHE_DIR" \
        --out_dir       "$OUT_DIR" \
        --n_nodes       50000 \
        --num_workers   8 \
        --amp \
        --patience      50 \
        --accum_steps   4 \
        --n_stats       200 \
        --epochs        700 \
        --d_model       320 \
        --coord_scale   10.0 \
        --nut_weight    0.3 \
        $CKPT_ARG

echo "Training complete. Checkpoints in $OUT_DIR"
