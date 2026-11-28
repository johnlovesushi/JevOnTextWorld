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
ngpu=${SLURM_GPUS_ON_NODE:?Slurm GPU allocation required}
python -c 'import sys, torch; assert torch.cuda.is_available() and torch.cuda.device_count() == int(sys.argv[1])' "$ngpu"
launch=(python)
if (( ngpu > 1 )); then
    launch=(python -m torch.distributed.run --standalone --nproc-per-node="$ngpu")
fi
base=data/models/Qwen3-1.7B
sft=runs/E0016-C1-SFT-reproduction
case "$1" in
sft)
    # Epoch one of the original five-epoch schedule used 27 warmup steps out of 54.
    "${launch[@]}" -m jevtw.sft --config configs/experiments/E0010b.json --model "$base" \
        --train-data data/sft/T0010/after/C1_train.jsonl --val-games data/games_C1/valid \
        --epochs 1 --warmup-frac 0.5 --eval-seeds 17 23 --seed 17 --out "$sft"
    ;;
pilot)
    [[ "$ngpu" == 1 ]] || { echo "coverage pilot uses one GPU" >&2; exit 2; }
    python scripts/E0016_coverage.py "$sft/checkpoints/epoch01"
    ;;
train|train-only|test)
    stage=$1
    shift
    root=${E0016_RUN_ROOT:-runs}
    mkdir -p "$root"
    for arm in "$@"; do
        level=${arm##*-}
        run="$root/E0016$arm"
        cfg="configs/experiments/E0016$arm.json"
        init="$sft/checkpoints/epoch01"
        flags=(--guard-updates)
        if [[ "$level" != C3 ]]; then flags+=(--progress-stop); fi
        if [[ "$stage" != test ]]; then
            mkdir "$run"  # atomically claim a new output directory
            "${launch[@]}" -m jevtw.train --model "$init" --config "$cfg" --out "$run" --seed 17 \
                --train-games "data/games_$level/train" --val-games "data/games_$level/valid" \
                --batches 180 --eval-every 10 --eval-seeds 17 23 --save-forecasts "${flags[@]}"
        fi
        if [[ "$stage" == train-only ]]; then continue; fi
        selected=$(python scripts/E0016_select.py "$run")
        "${launch[@]}" scripts/final_eval.py --model "$selected" --config "$cfg" --games "data/games_$level/test" \
            --seeds 101 102 103 --out "$run/final_test"
    done
    ;;
*)
    echo "unknown stage $1" >&2
    exit 2
    ;;
esac
