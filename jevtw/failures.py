"""How episodes are lost, per (recipe, rooms) (T0012). Used by every evaluation row ("failure_modes"), by
scripts/summarize_run.py and by scripts/failure_modes.py (existing forecasts/*.jsonl and final_eval outputs).

Loss types (shares of the lost episodes of a group):
  timeout          the episode reached H actions without the game ending
  wrong_appliance  the last command is "cook X with Y" and the walkthrough cooks X with another appliance
  double_cook      the last command is a cook command that was already issued earlier in the episode
  wrong_cut        the last command is slice / dice / chop
  other            every other loss (cooking an ingredient the recipe does not cook, eating an incomplete meal, ...)
A repeated cook command counts as double_cook even when its appliance is also wrong.

Rooms: the room of every step is the title "-= Room =-" of the observation text (`room_of`); `rooms` has one entry
for the initial observation and one after every command. rooms_visited = distinct rooms of an episode;
revisit_share = (go commands that entered a room already visited earlier in the episode) / (all go commands), pooled
over the group (a go that did not change the room is not a revisit but counts in the denominator)."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Sequence

LOSS_TYPES = ("timeout", "wrong_appliance", "double_cook", "wrong_cut", "other")
LOSS_NAMES_ZH = {"timeout": "超时", "wrong_appliance": "用错厨具", "double_cook": "重复烹饪", "wrong_cut": "切错",
                 "other": "其他"}
CUT_VERBS = ("slice", "dice", "chop")
_ROOM = re.compile(r"-=\s*(.+?)\s*=-")
_GAME = re.compile(r"cook_r(\d+)_t\d+_g(\d+)_")


def room_of(text: str) -> str | None:
    m = _ROOM.search(text)
    return m.group(1).strip().lower() if m else None


def game_group(name: str) -> str:
    """"r{recipe}g{rooms}" from a tw-cooking file name (make_games.py), "other" for anything else."""
    m = _GAME.search(name)
    return f"r{m.group(1)}g{m.group(2)}" if m else "other"


def loss_type(commands: Sequence[str], finished: bool, walkthrough: Sequence[str] = ()) -> str:
    if not finished:
        return "timeout"
    last = commands[-1]
    verb = last.split(" ", 1)[0]
    if verb == "cook":
        if last in commands[:-1]:
            return "double_cook"
        ingredient = last[len("cook "):].split(" with ")[0]
        planned = [c for c in walkthrough if c.startswith(f"cook {ingredient} with ")]
        if planned and last not in planned:
            return "wrong_appliance"
        return "other"
    if verb in CUT_VERBS:
        return "wrong_cut"
    return "other"


def room_counts(rooms: Sequence[str | None], commands: Sequence[str]) -> tuple[int, int, int]:
    """(distinct rooms, go commands, go commands into a room visited before)."""
    gos = revisits = 0
    seen = {rooms[0]} if rooms else set()
    for i, command in enumerate(commands):
        if i + 1 >= len(rooms):
            break
        before, after = rooms[i], rooms[i + 1]
        if command.startswith("go "):
            gos += 1
            revisits += after != before and after in seen
        seen.add(after)
    return len({r for r in rooms if r is not None}), gos, revisits


def failure_rows(records, walkthroughs: dict) -> dict:
    """records: dicts with game, z, finished, commands, rooms. Returns {group: stats} for every group in sorted order
    and "all"."""
    groups = defaultdict(list)
    for r in records:
        groups[game_group(r["game"])].append(r)
        groups["all"].append(r)
    out = {}
    for key in sorted(k for k in groups if k != "all") + ["all"]:
        rs = groups[key]
        losses = [loss_type(r["commands"], r["finished"], walkthroughs.get(r["game"], ())) for r in rs if not r["z"]]
        counts = [room_counts(r["rooms"], r["commands"]) for r in rs if r.get("rooms")]
        gos = sum(c[1] for c in counts)
        row = {"episodes": len(rs), "win_rate": sum(r["z"] for r in rs) / len(rs), "losses": len(losses)}
        for kind in LOSS_TYPES:
            row[f"loss_{kind}"] = (losses.count(kind) / len(losses)) if losses else None
        row["rooms_visited"] = (sum(c[0] for c in counts) / len(counts)) if counts else None
        row["go_per_episode"] = (gos / len(counts)) if counts else None
        row["revisit_share"] = (sum(c[2] for c in counts) / gos) if gos else None
        out[key] = row
    return out


def failure_table(episodes, walkthroughs: dict) -> dict:
    """failure_rows of rollout.Episode objects (their rooms are recorded while sampling)."""
    return failure_rows([{"game": ep.game, "z": ep.z, "finished": ep.finished,
                          "commands": [d.command for d in ep.decisions], "rooms": ep.rooms} for ep in episodes],
                        walkthroughs)


def load_walkthroughs(directory) -> dict:
    """{game file name: walkthrough} from the .json next to every .z8 / .ulx of a directory (none for others)."""
    out = {}
    if directory is None:
        return out
    for path in sorted(Path(directory).iterdir()):
        meta = path.with_suffix(".json")
        if path.suffix in (".z8", ".ulx") and meta.is_file():
            out[path.name] = json.loads(meta.read_text()).get("metadata", {}).get("walkthrough", [])
    return out


def replay(game_path, commands: Sequence[str]) -> tuple[list[str | None], bool]:
    """Rooms of an episode that issued `commands` in a TextWorld game (deterministic), and whether the game ended."""
    from .envs import TextWorldEnv

    env = TextWorldEnv(game_path)
    try:
        obs = env.reset()
        rooms = [room_of(obs.text)]
        for command in commands:
            if obs.done:
                raise ValueError(f"{game_path}: the game ended before {command!r}")
            obs = env.step(command)
            rooms.append(room_of(obs.text))
        return rooms, obs.done
    finally:
        env.close()


def markdown_table(table: dict) -> list[str]:
    """failure_rows / failure_table as markdown lines (loss types as shares of the losses)."""
    def f(v, digits=2):
        return "—" if v is None else f"{v:.{digits}f}"

    head = ("| 组 | 局数 | 胜率 | 输局 | " + " | ".join(LOSS_NAMES_ZH[k] for k in LOSS_TYPES)
            + " | 到过的房间 | go / 局 | 重复进入占 go |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for key, r in table.items():
        lines.append(f"| {key} | {r['episodes']} | {f(r['win_rate'], 3)} | {r['losses']} | "
                     + " | ".join(f(r[f'loss_{k}']) for k in LOSS_TYPES)
                     + f" | {f(r['rooms_visited'], 1)} | {f(r['go_per_episode'], 1)} | {f(r['revisit_share'])} |")
    return lines
