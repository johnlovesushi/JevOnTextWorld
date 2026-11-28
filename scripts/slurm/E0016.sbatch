#!/bin/bash
#SBATCH --account=aip-rjliao
#SBATCH --partition=gpubase_l40s_b3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn101,kn116,kn117
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
python -c 'import torch; assert torch.cuda.device_count() == 1 and torch.cuda.is_available()'
base=data/models/Qwen3-1.7B
sft=runs/E0016-C1-SFT-reproduction
case "$1" in
sft)
    # Epoch one of the original five-epoch schedule used 27 warmup steps out of 54.
    python -m jevtw.sft --config configs/experiments/E0010b.json --model "$base" \
        --train-data data/sft/T0010/after/C1_train.jsonl --val-games data/games_C1/valid \
        --epochs 1 --warmup-frac 0.5 --eval-seeds 17 23 --seed 17 --out "$sft"
    ;;
pilot)
    python scripts/E0016_coverage.py "$sft/checkpoints/epoch01"
    ;;
train)
    shift
    for arm in "$@"; do
        level=${arm##*-}
        run="runs/E0016$arm"
        cfg="configs/experiments/E0016$arm.json"
        init="$sft/checkpoints/epoch01"
        flags=(--guard-updates)
        if [[ "$level" != C3 ]]; then flags+=(--progress-stop); fi
        [[ ! -e "$run" ]] || { echo "$run exists" >&2; exit 1; }
        python -m jevtw.train --model "$init" --config "$cfg" --out "$run" --seed 17 \
            --train-games "data/games_$level/train" --val-games "data/games_$level/valid" \
            --batches 180 --eval-every 10 --eval-seeds 17 23 --save-forecasts "${flags[@]}"
        selected=$(python scripts/E0016_select.py "$run")
        python scripts/final_eval.py --model "$selected" --config "$cfg" --games "data/games_$level/test" \
            --seeds 101 102 103 --out "$run/final_test"
    done
    ;;
*)
    echo "unknown stage $1" >&2
    exit 2
    ;;
esac
