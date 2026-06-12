#!/usr/bin/env bash
# cluster/build_cache.sh — Pre-build the AirFRANS disk cache.
#
# WHY: Each VTU→graph conversion takes ~2-4s. Run this once so every
# training epoch loads .pt files directly (~0.05s each).
#
# USAGE:  sbatch cluster/build_cache.sh

#SBATCH -J ay_cache
#SBATCH -A naiss2026-4-225-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH --mem=64G
#SBATCH -o logs/cache_%j.out
#SBATCH -e logs/cache_%j.err

set -euo pipefail

REPO_DIR="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/AY"
DATA_ROOT="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/airfrans/Dataset"
CACHE_DIR="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/ay_cache"
VENV="/nobackup/proj/disk/naiss2026-4-225/personal/jakka/ay_env"

mkdir -p "$CACHE_DIR" "$REPO_DIR/logs"

module load GPU/Python/3.13.5-bundle-SciPy-2025.07-mpi4py-4.1.0-gcc-2025b-eb
source "$VENV/bin/activate"

export PYVISTA_OFF_SCREEN=true
export DISPLAY=""

cd "$REPO_DIR"

python - <<EOF
import sys
sys.path.insert(0, "$REPO_DIR")
from ay.loaders.airfrans import AirFRANSDataset

DATA_ROOT = "$DATA_ROOT"
CACHE_DIR = "$CACHE_DIR"
N_NODES   = 50000

for split in ("train", "val", "test"):
    ds = AirFRANSDataset(DATA_ROOT, n_nodes=N_NODES, split=split,
                         cache=False, cache_dir=CACHE_DIR)
    print(f"[{split}] {len(ds)} cases -> {CACHE_DIR}", flush=True)
    for i in range(len(ds)):
        _ = ds[i]
        if (i + 1) % 20 == 0:
            print(f"  [{split}] {i+1}/{len(ds)}", flush=True)
    print(f"[{split}] done", flush=True)

print("Cache build complete.")
EOF
