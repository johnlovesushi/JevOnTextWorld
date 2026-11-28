"""Print the validation-selected model path, using the E0015 tie and early-stop rules."""
import json
import sys
from pathlib import Path


def select(run):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    stopped = [r["batch"] for r in rows if r["split"] == "stop"]
    validated = [r for r in rows if r["split"] == "val" and r["batch"] > 0]
    batch = stopped[-1] if stopped else max(validated, key=lambda r: (r["win_rate"], -r["batch"]))["batch"]
    path = run / "checkpoints" / f"batch{batch:04d}"
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


if __name__ == "__main__":
    print(select(Path(sys.argv[1])))
