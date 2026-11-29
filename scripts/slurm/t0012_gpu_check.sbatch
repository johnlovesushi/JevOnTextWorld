#!/bin/bash
# T0012 GPU check (#45; not an experiment): on 4 L40S with the E0015g1-C4 configuration, starting from the
# E0015 g0-C4 SFT checkpoint,
#   straight  4 batches in one run
#   first + resume   2 batches, then --resume from its batch0002 for 2 more
#   ds        4 batches with dynamic_sampling = true (ds_max_waves 3)
# and scripts/t0012_gpu_compare.py prints the tables for the PR. Submit from the repository root:
#
#   mkdir -p runs/slurm && sbatch --job-name=T0012-gpu --exclude=<nodes> scripts/slurm/t0012_gpu_check.sbatch runs/T0012-gpu
#SBATCH --account=aip-rjliao
#SBATCH --partition=gpubase_l40s_b3
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.out
set -euo pipefail

OUT=${1:?usage: sbatch scripts/slurm/t0012_gpu_check.sbatch <out_dir>}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
if [ -e "$OUT" ]; then            # CLAUDE.md: never overwrite an existing run directory
    echo "output directory $OUT already exists; choose a new one" >&2
    exit 2
fi
mkdir -p "$OUT"

set +u
source /etc/profile
module load python/3.12 arrow cuda
source "$REPO/.venv/bin/activate"
set -u
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / NGPU ))
echo "job $SLURM_JOB_ID on $(hostname), started $(date -Is), commit $(git rev-parse HEAD), GPUs $NGPU"

CONFIG=configs/experiments/E0015g1-C4.json
START_MODEL=runs/E0015g0-C4/checkpoints/epoch04
python - "$CONFIG" "$OUT/ds_config.json" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg["grpo"]["dynamic_sampling"] = True
cfg["grpo"]["ds_max_waves"] = 3
json.dump(cfg, open(sys.argv[2], "w"), indent=1)
EOF
COMMON=(--tokenizer Qwen/Qwen3-1.7B --ref-model "$START_MODEL" --train-games data/games_C4/train
        --val-games data/games_C4/valid --val-limit 4 --eval-seeds 17 --eval-every 2 --seed 17)
run() {
    local name=$1; shift
    local t0=$(date +%s)
    echo "=== $name: $* ($(date -Is))"
    torchrun --standalone --nproc-per-node="$NGPU" -m jevtw.train --out "$OUT/$name" "${COMMON[@]}" "$@"
    echo "=== $name finished, wall time $(( $(date +%s) - t0 )) s"
}
run straight --config "$CONFIG" --model "$START_MODEL" --batches 4
run first --config "$CONFIG" --model "$START_MODEL" --batches 2
run resume --config "$CONFIG" --resume "$OUT/first/checkpoints/batch0002" --batches 4
run ds --config "$OUT/ds_config.json" --model "$START_MODEL" --batches 4
python scripts/t0012_gpu_compare.py "$OUT"
echo "finished $(date -Is)"
