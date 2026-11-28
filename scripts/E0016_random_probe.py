"""CPU control for reward coverage on unsuccessful trajectories from a uniform legal-action policy."""
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jevtw.envs import TextWorldEnv
from jevtw.rewards import progress_metrics, progress_potential, unequal_returns


def probe(level, horizon, count):
    games_rng = random.Random(17)
    paths = games_rng.sample(sorted(Path(f"data/games_C{level}/train").glob("*.z8")), count)
    all_episodes = []
    active = dict.fromkeys(("sparse", "score", "plan"), 0)
    for path in paths:
        env = TextWorldEnv(path)
        group = []
        try:
            for _ in range(8):
                actions = random.Random(games_rng.randrange(2**31))
                obs = env.reset()
                initial = obs.plan_len
                states = [progress_potential(obs, initial)]
                for _ in range(horizon):
                    obs = env.step(actions.choice(obs.commands))
                    states.append(progress_potential(obs, initial))
                    if obs.done:
                        break
                group.append(SimpleNamespace(game=path.name, won=obs.won, finished=obs.done,
                                             length=len(states)-1, progress=states))
        finally:
            env.close()
        for name, varied in unequal_returns(group).items():
            active[name] += varied
        all_episodes.extend(group)
    return {"level": level, "games": count, "episodes": len(all_episodes), "wins": sum(e.won for e in all_episodes),
            "active_groups": active, **progress_metrics(all_episodes)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-level", type=int, default=8)
    args = parser.parse_args()
    for difficulty, limit in [(2, 38), (3, 30), (4, 102)]:
        print(json.dumps(probe(difficulty, limit, args.games_per_level)), flush=True)
