"""Measure C1-SFT reward coverage on 40 training games per difficulty, eight samples per game."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jevtw.config import Config
from jevtw.diagnostics import write_forecasts
from jevtw.policy import LMPolicy
from jevtw.rewards import progress_metrics
from jevtw.rollout import collect_batch
from jevtw.train import load, textworld_games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    args.smoke, args.revision, args.tokenizer = False, None, None
    cfg = Config.load("configs/experiments/E0015g2-C3.json")
    policy = LMPolicy(*load(args, cfg), cfg.policy)
    out = Path("runs/E0016-coverage")
    out.mkdir(exist_ok=True, parents=True)
    for level, horizon in [(2, 38), (3, 30), (4, 102)]:
        rng = random.Random(17)
        games = rng.sample(textworld_games(f"data/games_C{level}/train"), 40)
        episodes = []
        active = [0, 0, 0]
        for game, create, seed in games:
            jobs = [(game, create, seed, rng.randrange(2**31)) for _ in range(8)]
            group = collect_batch(policy, jobs, horizon, parallel=8)
            for index in range(3):
                returns = [ep.z + (0.5 * ep.progress[-1][index - 1] if index else 0.) for ep in group]
                active[index] += len(set(returns)) > 1
            progress_metrics(group)  # enforce winning invariants before playing the next game
            episodes.extend(group)
        write_forecasts(out / f"C{level}.jsonl", episodes)
        summary = {**progress_metrics(episodes), "wins": sum(ep.won for ep in episodes),
                   "episodes": len(episodes), "games": len(games),
                   "coverage": dict(zip(("sparse", "score", "plan"), (n / len(games) for n in active)))}
        (out / f"C{level}.json").write_text(json.dumps(summary, indent=2))
        print(level, summary, flush=True)


if __name__ == "__main__":
    main()
