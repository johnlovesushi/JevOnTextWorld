"""Summarize completed E0016 validation and test runs in Markdown."""
import argparse
import json
from pathlib import Path
from statistics import mean


def records(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def paired_turns(reference, candidate):
    """Keep all 120 paired outcomes for the win comparison and match turns on joint wins."""
    def outcomes(rows):
        pairs = {(r["game"], r["env_seed"], r["sample_seed"]): r for r in rows}
        if len(pairs) != len(rows):
            raise ValueError("duplicate game and seed in evaluation")
        return pairs
    base, speed = outcomes(reference), outcomes(candidate)
    if set(base) != set(speed):
        raise ValueError("final evaluations cover different games or sampling seeds")
    gains = losses = 0
    differences = []
    for key, b in base.items():
        a = speed[key]
        gains += int(a["z"] > b["z"])
        losses += int(a["z"] < b["z"])
        if a["z"] and b["z"]:
            differences.append(a["length"] - b["length"])
    return gains, losses, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    root = parser.parse_args().runs
    print("| Arm | Test wins | Mean winning turns | Timeout fraction | Brier / constant | "
          "Mean validation win rate | First batch at 0.725 (C3) |")
    print("|---|---:|---:|---:|---|---:|---:|")
    for path in sorted(root.glob("E0016*/final_test/summary.json")):
        run = path.parents[1]
        data = json.loads(path.read_text())
        vals = [r for r in records(run / "metrics.jsonl") if r["split"] == "val" and r["batch"] > 0]
        threshold = next((r["batch"] for r in vals if r["win_rate"] >= .725), None) if run.name.endswith("C3") else None
        print(f"| {run.name} | {data['wins']}/{data['episodes']} | {fmt(data['mean_winning_turns'])} | "
              f"{fmt(data['timeout_rate'])} | {fmt(data.get('forecast_brier'))} / "
              f"{fmt(data.get('forecast_brier_const'))} | {fmt(mean(r['win_rate'] for r in vals))} | "
              f"{threshold or '—'} |")
    paths = [root / run / "final_test" / "episodes.jsonl" for run in ["E0016d4-C3", "E0016-speed-C3"]]
    if all(p.with_name("summary.json").is_file() for p in paths):
        gains, losses, diff = paired_turns(*map(records, paths))
        print(f"\nC3 turn-cost arm versus d4 gained {gains} wins and lost {losses}. "
              f"On {len(diff)} joint wins, its mean change in commands was {fmt(mean(diff) if diff else None)}.")


if __name__ == "__main__":
    main()
