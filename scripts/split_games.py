"""Split the train games of one difficulty into two disjoint halves for SFT and GRPO (T0012, used by E0017).

  python scripts/split_games.py data/games_C4                 # -> data/games_C4/train_sft, train_grpo (symlinks)
                                                              #    configs/splits/C4_sft.txt, C4_grpo.txt

Strata are (recipe, rooms) from the file name cook_r{recipe}_t{take}_g{rooms}_{k}.z8. The strata are processed in
sorted order with one random.Random(seed); each stratum's sorted games are shuffled and cut in half. A stratum with
an odd number of games gives its extra game alternately to GRPO and SFT (the first odd stratum to GRPO, the second
to SFT, ...), so that the two halves differ by at most one game in total.

The output directories hold relative symbolic links to every file of a game (.z8, .json, .ni) in ../train, not
copies. When a directory or manifest already exists, it must list exactly the same games; otherwise the script stops
without changing anything."""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

GAME = re.compile(r"cook_r(\d+)_t\d+_g(\d+)_\d+\.z8$")
HALVES = ("sft", "grpo")


def stratum(name: str) -> tuple[int, int]:
    m = GAME.match(name)
    if m is None:
        raise ValueError(f"cannot read (recipe, rooms) from {name!r}")
    return int(m.group(1)), int(m.group(2))


def split(names, seed: int = 0) -> dict[str, list[str]]:
    """{"sft": [...], "grpo": [...]}, each sorted."""
    strata = defaultdict(list)
    for name in names:
        strata[stratum(name)].append(name)
    rng = random.Random(seed)
    out = {h: [] for h in HALVES}
    odd = 0
    for key in sorted(strata):
        games = sorted(strata[key])
        rng.shuffle(games)
        n_sft = len(games) // 2
        if len(games) % 2:
            n_sft += odd % 2              # odd strata: GRPO gets the extra game first, then SFT, ...
            odd += 1
        out["sft"] += games[:n_sft]
        out["grpo"] += games[n_sft:]
    return {h: sorted(v) for h, v in out.items()}


def counts(names) -> dict[str, int]:
    c = defaultdict(int)
    for name in names:
        r, g = stratum(name)
        c[f"r{r}g{g}"] += 1
    return dict(sorted(c.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("level_dir", help="data/games_<level> with a train/ directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits-dir", default="configs/splits", help="where <level>_{sft,grpo}.txt are written")
    ap.add_argument("--name", help="level name in the manifest file names (default: the part after games_)")
    args = ap.parse_args(argv)

    level_dir = Path(args.level_dir)
    train = level_dir / "train"
    name = args.name or level_dir.name.removeprefix("games_")
    games = sorted(p.name for p in train.iterdir() if p.suffix == ".z8")
    if not games:
        print(f"no .z8 games in {train}", file=sys.stderr)
        return 1
    halves = split(games, args.seed)
    assert not set(halves["sft"]) & set(halves["grpo"]) and sorted(halves["sft"] + halves["grpo"]) == games

    plan = []                             # (half, link dir, manifest)
    for half in HALVES:
        out_dir = level_dir / f"train_{half}"
        manifest = Path(args.splits_dir) / f"{name}_{half}.txt"
        if manifest.exists() and manifest.read_text().split() != halves[half]:
            print(f"{manifest} exists with a different list; not changed", file=sys.stderr)
            return 1
        if out_dir.exists():
            have = sorted(p.name for p in out_dir.iterdir() if p.suffix == ".z8")
            if have != halves[half]:
                print(f"{out_dir} exists with different games; not changed", file=sys.stderr)
                return 1
        plan.append((half, out_dir, manifest))

    for half, out_dir, manifest in plan:
        out_dir.mkdir(exist_ok=True)
        for game in halves[half]:
            stem = game[:-len(".z8")]
            for src in sorted(train.glob(stem + ".*")):
                link = out_dir / src.name
                if not link.is_symlink() and not link.exists():
                    link.symlink_to(Path("..") / "train" / src.name)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("".join(g + "\n" for g in halves[half]))
        print(f"{half}: {len(halves[half])} games {counts(halves[half])} -> {out_dir}, {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
