"""Failure types per (recipe, rooms) for existing evaluation dumps (T0012), read-only.

  python scripts/failure_modes.py runs/E0015g1-C4toC4-cont --games data/games_C4/valid --batches 160 170 180
  python scripts/failure_modes.py runs/E0015-stage2/g1-C4/episodes.jsonl --games data/games_C4/test

An argument is a run directory (every forecasts/batchNNNN.jsonl, or only --batches), a final_eval.py output directory
(episodes.jsonl) or one .jsonl file. Records written before T0012 have no rooms / finished: their commands are
replayed in the TextWorld game of --games (deterministic) to get them. The table is the one of the evaluation rows
("failure_modes", `jevtw.failures`): win rate, loss types as shares of the losses, distinct rooms, go commands per
episode and the share of go commands that re-entered a visited room. Prints markdown; --json writes the numbers."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jevtw.failures import failure_rows, load_walkthroughs, markdown_table, replay  # noqa: E402


def dumps(path: Path, batches=None) -> list[tuple[str, Path]]:
    if path.is_file():
        return [(path.stem, path)]
    if (path / "episodes.jsonl").is_file():
        return [("episodes", path / "episodes.jsonl")]
    files = sorted((path / "forecasts").glob("batch*.jsonl"))
    if batches is not None:
        files = [f for f in files if int(re.sub(r"\D", "", f.stem)) in set(batches)]
    return [(f.stem, f) for f in files]


def complete(records: list[dict], games: Path | None, cache: dict) -> list[dict]:
    """Add rooms / finished by replaying when a record has none."""
    for r in records:
        if r.get("rooms") is not None and r.get("finished") is not None:
            continue
        if games is None:
            raise SystemExit(f"{r['game']}: the record has no rooms; give --games to replay it")
        commands = [s["command"] for s in r["steps"]]
        key = (r["game"], tuple(commands))
        if key not in cache:
            cache[key] = replay(games / r["game"], commands)
        r["rooms"], r["finished"] = cache[key]
    for r in records:
        r["commands"] = [s["command"] for s in r["steps"]]
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--games", type=Path, help="the game directory the episodes were played in (walkthroughs, replay)")
    ap.add_argument("--batches", type=int, nargs="+", help="only these evaluations of a run directory")
    ap.add_argument("--pool", action="store_true", help="one table over all selected files of a path")
    ap.add_argument("--json", type=Path, help="write {path: {dump: table}} here")
    args = ap.parse_args(argv)
    walkthroughs = load_walkthroughs(args.games) if args.games else {}
    cache, out = {}, {}
    for path in args.paths:
        files = dumps(path, args.batches)
        if not files:
            print(f"{path}: no evaluation dumps", file=sys.stderr)
            return 1
        tables = {}
        pooled = []
        for label, f in files:
            records = complete([json.loads(l) for l in f.read_text().splitlines() if l.strip()], args.games, cache)
            if args.pool:
                pooled += records
            else:
                tables[label] = failure_rows(records, walkthroughs)
        if args.pool:
            tables["+".join(label for label, _ in files)] = failure_rows(pooled, walkthroughs)
        out[str(path)] = tables
        for label, table in tables.items():
            print(f"\n### {path} {label}\n")
            print("\n".join(markdown_table(table)))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
