"""Measure reward spacing and step latency on matched C0-C4 training walkthroughs."""
import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jevtw.envs import TextWorldEnv
from jevtw.rewards import progress_metrics, progress_potential


def measure(directory, count):
    latency = {True: [], False: []}
    episodes = []
    for index, path in enumerate(sorted(directory.glob("*.z8"))[:count]):
        commands = json.loads(path.with_suffix(".json").read_text())["metadata"]["walkthrough"]
        # Alternate measurement order to balance the effects of filesystem caching.
        for tracking in (bool(index % 2), not bool(index % 2)):
            env = TextWorldEnv(path, track_progress=tracking)
            try:
                obs = env.reset()
                initial = obs.plan_len
                states = [progress_potential(obs, initial)] if tracking else []
                for command in commands:
                    if command == "inventory":
                        continue
                    if command.startswith("open ") and command not in obs.commands and "close " + command[5:] in obs.commands:
                        continue  # T0010 redundant open
                    if command not in obs.commands:
                        raise ValueError(f"{path}: inadmissible walkthrough action {command!r}")
                    start = time.perf_counter()
                    obs = env.step(command)
                    latency[tracking].append(time.perf_counter() - start)
                    if tracking:
                        states.append(progress_potential(obs, initial))
                if not obs.won:
                    raise ValueError(f"{path}: walkthrough failed")
                if tracking:
                    episodes.append(SimpleNamespace(game=path.name, won=True, finished=True,
                                                    progress=states, length=len(states)-1))
            finally:
                env.close()
    metrics = progress_metrics(episodes)
    return {"games": len(episodes), "turns": sum(ep.length for ep in episodes),
            **{k: metrics[k] for k in ("steps_per_reward_sparse", "steps_per_reward_score", "steps_per_reward_plan")},
            "untracked_ms": 1000 * mean(latency[False]), "tracked_ms": 1000 * mean(latency[True])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-level", type=int, default=8)
    args = parser.parse_args()
    for level in range(5):
        print(json.dumps({"level": level, **measure(Path(f"data/games_C{level}/train"), args.games_per_level)}),
              flush=True)
