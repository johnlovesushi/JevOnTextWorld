"""Tables of the T0012 GPU check (scripts/slurm/t0012_gpu_check.sbatch): straight vs first + --resume per batch
and pass, the largest parameter difference after batch 4, dynamic sampling per batch, and trainer_state.pt sizes.

  python scripts/t0012_gpu_compare.py runs/T0012-gpu"""
import json
import sys
from pathlib import Path


def rows(run: Path, split="train"):
    return [r for r in map(json.loads, (run / "metrics.jsonl").read_text().splitlines()) if r["split"] == split]


def max_param_diff(a: Path, b: Path) -> float:
    from safetensors.torch import load_file

    def tensors(d):
        out = {}
        for f in sorted(d.glob("*.safetensors")):
            out.update(load_file(f))
        return out

    x, y = tensors(a), tensors(b)
    assert x.keys() == y.keys()
    return max(float((x[k].float() - y[k].float()).abs().max()) for k in x)


def main(out: Path) -> None:
    straight = rows(out / "straight")
    resumed = rows(out / "first") + rows(out / "resume")
    print("## straight vs 2 + --resume 2 (per batch and pass)\n")
    print("| batch | pass | run | loss | KL | kl_old | grad norm | lr |")
    print("|---|---|---|---|---|---|---|---|")
    for a, b in zip(straight, resumed):
        for p in range(len(a["passes"])):
            for name, r in (("straight", a), ("resume", b)):
                q = r["passes"][p]
                print(f"| {r['batch']} | {p + 1} | {name} | {q['loss']:.6g} | {q['kl']:.6g} | {q['kl_old']:.6g} | "
                      f"{q['grad_norm']:.6g} | {r['lr']:.3g} |")
    print(f"\nlargest |parameter difference| after batch 4: "
          f"{max_param_diff(out / 'straight/checkpoints/batch0004', out / 'resume/checkpoints/batch0004'):.3g}")
    print("\n## dynamic sampling (4 batches) vs straight\n")
    print("| batch | waves | games | kept | dropped all-win | dropped all-lose | surplus | win_rate_all | rollout_s | "
          "update_s | straight rollout_s | straight update_s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r, s in zip(rows(out / "ds"), straight):
        print(f"| {r['batch']} | {r['ds_waves']} | {r['ds_games']} | {r['ds_kept']} | {r['ds_dropped_all_win']} | "
              f"{r['ds_dropped_all_lose']} | {r['ds_surplus']} | {r['win_rate_all']:.3f} | {r['rollout_s']} | "
              f"{r['update_s']} | {s['rollout_s']} | {s['update_s']} |")
    print("\n## trainer_state.pt\n")
    for run in ("straight", "first", "resume", "ds"):
        for p in sorted((out / run / "checkpoints").glob("batch*/trainer_state.pt")):
            print(f"- {p.relative_to(out)}: {p.stat().st_size / 2 ** 30:.2f} GiB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
