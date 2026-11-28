"""Replay final episodes or validation forecasts against their original game split."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jevtw.envs import TextWorldEnv
from jevtw.rewards import progress_potential


def replay(row, directory):
    env = TextWorldEnv(directory / Path(row["game"]).name)
    try:
        obs = env.reset(row["env_seed"])
        initial = obs.plan_len
        states = [progress_potential(obs, initial)]
        for step in row["steps"]:
            if step["command"] not in obs.commands:
                raise ValueError(f"{row['game']}: inadmissible recorded action {step['command']!r}")
            obs = env.step(step["command"])
            states.append(progress_potential(obs, initial))
        if obs.won != bool(row["z"]) or len(states) != row["length"] + 1 or (obs.won and states[-1] != (1., 1.)):
            raise ValueError(f"{row['game']}: replay diverged")
        return {**{k: row[k] for k in ("game", "env_seed", "sample_seed", "z", "length")},
                "finished": obs.done, "progress_score": states[-1][0], "progress_plan": states[-1][1],
                "progress": states}
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("--games", type=Path, required=True, help="Exact difficulty and split; filenames repeat.")
    args = parser.parse_args()
    with args.episodes.open() as records:
        for line in records:
            print(json.dumps(replay(json.loads(line), args.games)))
