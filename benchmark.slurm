#!/usr/bin/env bash
#SBATCH --job-name=benchmark
#SBATCH --output=/beegfs/home/tdriancourt/forestsize/bashout/forestsize_%j.out
#SBATCH --error=/beegfs/home/tdriancourt/forestsize/bashout/forestsize_%j.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00

set -euo pipefail

cd /beegfs/home/tdriancourt/forestsize/forestsize

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

WORKERS=24
BATCH_SIZE=32
PREFETCH=2
N_TRAIN=1280
VALIDATION_EPOCH=5

srun uv run --frozen --no-sync python -u src/forestsize/benchmark.py \
    "$SLURM_CPUS_PER_TASK" "$WORKERS" "$BATCH_SIZE" \
    "$PREFETCH" "$N_TRAIN" "$VALIDATION_EPOCH"