#!/usr/bin/env bash
#SBATCH --job-name=forestsize_workers
#SBATCH --partition=normal
#SBATCH --nodelist=pbil-deb33
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:titan:1
#SBATCH --mem=256G
#SBATCH --time=01:30:00
#SBATCH --array=1-9%1
#SBATCH --no-requeue
#SBATCH --output=/beegfs/home/tdriancourt/forestsize/bashout/forestsize_%A_%a.out
#SBATCH --error=/beegfs/home/tdriancourt/forestsize/bashout/forestsize_%A_%a.err

set -euo pipefail
BASE=/beegfs/home/tdriancourt/forestsize
REPO="$BASE/forestsize"
ID="${SLURM_ARRAY_JOB_ID:?Submit with sbatch}"
INDEX="${SLURM_ARRAY_TASK_ID:?Missing array index}"
TEST="test${INDEX}"
DIR="$BASE/results/$ID/$TEST"
N_TRAIN=1024
BATCH_SIZE=32

case "$INDEX" in
    1|9) WORKERS=24; PREFETCH=1 ;;
    2) WORKERS=32; PREFETCH=4 ;;
    3) WORKERS=44; PREFETCH=1 ;;
    4) WORKERS=44; PREFETCH=4 ;;
    5) WORKERS=44; PREFETCH=8 ;;
    6) WORKERS=44; PREFETCH=16 ;;
    7) WORKERS=46; PREFETCH=8 ;;
    8) WORKERS=46; PREFETCH=16 ;;
    *) echo "Unknown test: $INDEX" >&2; exit 2 ;;
esac

mkdir -p "$DIR"
PHASE=setup
START=$(date -Is)
finish() {
    local rc=$?
    trap - EXIT
    printf 'test\tphase\texit_code\tstart\tend\n%s\t%s\t%s\t%s\t%s\n' \
        "$TEST" "$PHASE" "$rc" "$START" "$(date -Is)" > "$DIR/exit_status.tsv"
    exit "$rc"
}
trap finish EXIT

printf 'test\tworkers\tprefetch\tbatch_size\tn_train\tjob_id\tarray_id\tallocated_cpus\trequested_ram\n' > "$DIR/configuration.tsv"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t256G\n' \
    "$TEST" "$WORKERS" "$PREFETCH" "$BATCH_SIZE" "$N_TRAIN" \
    "$SLURM_JOB_ID" "$ID" "$SLURM_CPUS_PER_TASK" >> "$DIR/configuration.tsv"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

cd "$REPO"
git rev-parse HEAD > "$DIR/git_commit.txt"
git status --short > "$DIR/git_status.txt"
sha256sum pyproject.toml uv.lock > "$DIR/environment_sha256.txt"
{
    hostname
    lscpu
    nvidia-smi
    df -h /dev/shm
    ulimit -a
} > "$DIR/hardware.txt" 2>&1

PHASE=preflight
srun --job-name=preflight --kill-on-bad-exit=1 \
    uv run --no-sync python - > "$DIR/preflight.out" 2> "$DIR/preflight.err" <<'PY'
import os
import torch
import sbi
print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
print('sbi:', sbi.__version__)
print('Available CPUs:', len(os.sched_getaffinity(0)))
assert torch.__version__ == '2.14.0+cu126'
assert sbi.__version__ == '0.27.0'
assert torch.cuda.is_available(), 'CUDA unavailable'
assert len(os.sched_getaffinity(0)) >= int(os.environ['SLURM_CPUS_PER_TASK'])
print('GPU:', torch.cuda.get_device_name(0))
x = torch.randn(2, 1, 50000, device='cuda')
conv = torch.nn.Conv1d(1, 8, 5).cuda()
conv(x).square().mean().backward()
torch.cuda.synchronize()
print('CUDA validation: OK')
PY

PHASE=training
cd "$DIR"
echo "START $TEST workers=$WORKERS prefetch=$PREFETCH $(date -Is)"
srun --job-name=training --kill-on-bad-exit=1 \
    uv run --project "$REPO" --no-sync forestsize \
    --n-train "$N_TRAIN" \
    --batch-size "$BATCH_SIZE" \
    --n-workers "$WORKERS" \
    --prefetch-factor "$PREFETCH" \
    > "$DIR/training.out" 2> "$DIR/training.err"

PHASE=verification
uv run --project "$REPO" --no-sync python - <<'PY'
import numpy as np
prior = np.load('effective_prior.npy')
assert prior.shape == (1024, 7)
assert np.isfinite(prior).all()
assert np.load('n_accepted.npy').item() == 1024
print('Prior and accepted count: OK')
PY
PHASE=completed
echo "COMPLETED $TEST $(date -Is)"

