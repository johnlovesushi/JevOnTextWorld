"""metrics.jsonl and the final parameters of `jevtw.train --smoke` runs. tests/snapshots/t0012_train.json was written
by this file at the commit before T0012 (c953fe6; python tests/snapshot_t0012.py); test_t0012.py reruns the same
commands with the code of today and requires every logged number of the old code to be identical (new keys may be
added; times and memory are not compared)."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PATH = Path(__file__).parent / "snapshots" / "t0012_train.json"
# times, memory and the like differ from run to run
VOLATILE = {"rollout_s", "update_s", "eval_s", "gen_s", "score_s", "env_s", "prompt_s", "sec_per_decision",
            "gpu_peak_gb"}
CONFIGS = {
    "default": {},
    "platt_kl": {"policy": {"platt": True}, "grpo": {"beta": 0.04, "lam": 0.3, "alpha": 0.1, "warmup_batches": 3}},
}


def param_digest(model) -> dict:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return {"sha256": h.hexdigest(), "sum": float(sum(p.double().sum() for p in model.parameters()))}


def run(name: str, extra=()) -> dict:
    from jevtw import train

    captured = {}
    real = train.save_checkpoint

    def spy(directory, model, tokenizer, policy):
        captured["model"], captured["policy"] = model, policy
        real(directory, model, tokenizer, policy)

    train.save_checkpoint = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps(CONFIGS[name]))
            out = Path(tmp) / "run"
            train.main(["--smoke", "--out", str(out), "--config", str(cfg), "--batches", "3", *extra])
            rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    finally:
        train.save_checkpoint = real
    rows = [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows]
    platt = [float(v) for v in captured["policy"].platt_parameters()]
    return {"rows": rows, "params": param_digest(captured["model"]), "platt": platt}


def compute() -> dict:
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {name: run(name) for name in CONFIGS}


if __name__ == "__main__":
    PATH.write_text(json.dumps(compute(), indent=1))
    print(f"wrote {PATH}")
