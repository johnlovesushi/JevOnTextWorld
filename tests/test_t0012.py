"""T0012: --keep-checkpoints best_last, --resume / trainer_state.pt, --rewarm, failure types per (recipe, rooms),
prompt lengths, scripts/split_games.py and dynamic sampling."""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from jevtw import failures, train  # noqa: E402
from jevtw.config import GRPOConfig  # noqa: E402

import snapshot_t0012  # noqa: E402
import split_games  # noqa: E402

C4 = ROOT / "data" / "games_C4"


def lines(run):
    return [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]


def stable(rows):
    return [{k: v for k, v in r.items() if k not in snapshot_t0012.VOLATILE} for r in rows]


def write_cfg(tmp_path, cfg, name="cfg.json"):
    path = tmp_path / name
    path.write_text(json.dumps(cfg))
    return path


# ---- 1. without the new options: bit-identical to the code before T0012

def contains(old, new, where="") -> list[str]:
    """Places where `new` differs from `old` (keys only in `new` are allowed)."""
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [where]
        out = []
        for k, v in old.items():
            out += [f"{where}.{k} missing"] if k not in new else contains(v, new[k], f"{where}.{k}")
        return out
    if isinstance(old, list):
        if not isinstance(new, list) or len(old) != len(new):
            return [where]
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in contains(a, b, f"{where}[{i}]")]
    return [] if old == new else [f"{where}: {old!r} != {new!r}"]


def test_default_runs_match_the_snapshot_before_t0012():
    old = json.loads(snapshot_t0012.PATH.read_text())
    new = snapshot_t0012.compute()
    diffs = contains(old, new)
    assert not diffs, diffs[:10]


# ---- 2. scripts/split_games.py

def fake_names():
    names, rng = [], random.Random(5)
    for r, g, n in ((2, 6, 45), (2, 9, 41), (3, 6, 69), (3, 9, 45)):
        names += [f"cook_r{r}_t{rng.randint(1, 3)}_g{g}_{k:04d}.z8" for k in range(n)]
    return names


def test_split_counts_disjoint_and_reproducible():
    names = fake_names()
    halves = split_games.split(names, seed=0)
    assert not set(halves["sft"]) & set(halves["grpo"])
    assert sorted(halves["sft"] + halves["grpo"]) == sorted(names)
    # odd strata r2g6 (45), r2g9 (41), r3g6 (69), r3g9 (45): GRPO, SFT, GRPO, SFT get the extra game
    assert split_games.counts(halves["sft"]) == {"r2g6": 22, "r2g9": 21, "r3g6": 34, "r3g9": 23}
    assert split_games.counts(halves["grpo"]) == {"r2g6": 23, "r2g9": 20, "r3g6": 35, "r3g9": 22}
    assert split_games.split(list(reversed(names)), seed=0) == halves
    assert split_games.split(names, seed=1) != halves


def test_split_main_links_and_refuses_a_different_list(tmp_path):
    train_dir = tmp_path / "games_X" / "train"
    train_dir.mkdir(parents=True)
    names = fake_names()[:12]
    for n in names:
        for suffix in (".z8", ".json", ".ni"):
            (train_dir / n.replace(".z8", suffix)).write_text(n)
    splits = tmp_path / "splits"
    assert split_games.main([str(tmp_path / "games_X"), "--splits-dir", str(splits)]) == 0
    sft = (splits / "X_sft.txt").read_text().split()
    grpo = (splits / "X_grpo.txt").read_text().split()
    assert sorted(sft + grpo) == sorted(names) and not set(sft) & set(grpo)
    link = tmp_path / "games_X" / "train_sft" / sft[0].replace(".z8", ".json")
    assert link.is_symlink() and not Path(link.readlink()).is_absolute() and link.read_text() == sft[0]
    assert split_games.main([str(tmp_path / "games_X"), "--splits-dir", str(splits)]) == 0      # idempotent
    assert split_games.main([str(tmp_path / "games_X"), "--splits-dir", str(splits), "--seed", "3"]) == 1
    assert (splits / "X_sft.txt").read_text().split() == sft


@pytest.mark.skipif(not (ROOT / "configs" / "splits" / "C4_sft.txt").is_file(), reason="no C4 manifest")
def test_committed_c4_manifests():
    sft = (ROOT / "configs" / "splits" / "C4_sft.txt").read_text().split()
    grpo = (ROOT / "configs" / "splits" / "C4_grpo.txt").read_text().split()
    assert split_games.counts(sft) == {"r2g6": 22, "r2g9": 21, "r3g6": 34, "r3g9": 23}
    assert split_games.counts(grpo) == {"r2g6": 23, "r2g9": 20, "r3g6": 35, "r3g9": 22}
    assert not set(sft) & set(grpo)
    if (C4 / "train").is_dir():
        assert sorted(sft + grpo) == sorted(p.name for p in (C4 / "train").iterdir() if p.suffix == ".z8")
        assert split_games.split(sorted(sft + grpo), 0) == {"sft": sorted(sft), "grpo": sorted(grpo)}


# ---- 3. failure types and rooms

WALK = ["examine cookbook", "take carrot", "go east", "cook carrot with oven", "slice carrot with knife",
        "prepare meal", "eat meal"]


def test_loss_types():
    assert failures.loss_type(["go east"] * 5, finished=False, walkthrough=WALK) == "timeout"
    assert failures.loss_type(["take carrot", "cook carrot with stove"], True, WALK) == "wrong_appliance"
    assert failures.loss_type(["cook carrot with oven", "go west", "cook carrot with oven"], True, WALK) == \
        "double_cook"
    # repeated and wrong appliance: double_cook
    assert failures.loss_type(["cook carrot with stove", "cook carrot with stove"], True, WALK) == "double_cook"
    assert failures.loss_type(["take carrot", "dice carrot with knife"], True, WALK) == "wrong_cut"
    assert failures.loss_type(["cook apple with oven"], True, WALK) == "other"     # not cooked in the recipe
    assert failures.loss_type(["eat meal"], True, WALK) == "other"


def test_rooms_and_failure_rows():
    assert failures.room_of("blah\n-= Kitchen =-\nYou are in a kitchen") == "kitchen"
    assert failures.room_of("no title") is None
    # back and forth: kitchen -> hall -> kitchen -> hall, plus a go into a wall
    rooms = ["kitchen", "hall", "kitchen", "kitchen", "hall"]
    cmds = ["go east", "go west", "go north", "go east"]
    assert failures.room_counts(rooms, cmds) == (2, 4, 2)
    records = [
        {"game": "cook_r2_t1_g6_0001.z8", "z": 1, "finished": True, "commands": WALK,
         "rooms": ["kitchen"] * 3 + ["hall"] * 5},
        {"game": "cook_r2_t1_g6_0002.z8", "z": 0, "finished": False, "commands": cmds, "rooms": rooms},
        {"game": "cook_r3_t1_g9_0001.z8", "z": 0, "finished": True, "commands": ["dice carrot with knife"],
         "rooms": ["pantry", "pantry"]},
    ]
    table = failures.failure_rows(records, {})
    assert list(table) == ["r2g6", "r3g9", "all"]
    r2 = table["r2g6"]
    assert r2["episodes"] == 2 and r2["win_rate"] == 0.5 and r2["losses"] == 1 and r2["loss_timeout"] == 1.0
    assert r2["rooms_visited"] == 2.0 and r2["go_per_episode"] == 2.5 and r2["revisit_share"] == 2 / 5
    assert table["r3g9"]["loss_wrong_cut"] == 1.0 and table["r3g9"]["revisit_share"] is None
    a = table["all"]
    assert a["losses"] == 2 and a["loss_timeout"] == 0.5 and a["loss_wrong_cut"] == 0.5 and a["loss_other"] == 0
    won = failures.failure_rows(records[:1], {})["all"]
    assert won["loss_timeout"] is None and won["losses"] == 0
    assert len(failures.markdown_table(table)) == 2 + len(table)


def walkthrough_rooms(meta: dict) -> int:
    """Rooms the walkthrough passes through, from the world facts of a tw-cooking .json."""
    facts = [(f["name"], [a["name"] for a in f["arguments"]]) for f in meta["world"]]
    room = next(args[1] for name, args in facts if name == "at" and args[0] == "P")
    moves = {}                            # (from room, direction) -> room; north_of(a, b): a is north of b
    for name, args in facts:
        if name.endswith("_of") and name.split("_")[0] in ("north", "south", "east", "west"):
            moves[(args[1], name.split("_")[0])] = args[0]
    seen = {room}
    for c in meta["metadata"]["walkthrough"]:
        if c.startswith("go "):
            room = moves[(room, c[3:])]
            seen.add(room)
    return len(seen)


@pytest.mark.skipif(not (C4 / "valid").is_dir(), reason="data/games_C4 not prepared")
def test_room_count_on_a_real_c4_walkthrough():
    pytest.importorskip("textworld")
    games = sorted((C4 / "valid").glob("cook_r*_g9_*.z8"))[:1] + sorted((C4 / "valid").glob("cook_r*_g6_*.z8"))[:1]
    for game in games:
        meta = json.loads(game.with_suffix(".json").read_text())
        walk = meta["metadata"]["walkthrough"]
        rooms, done = failures.replay(game, walk)
        assert done and len(rooms) == len(walk) + 1
        assert failures.room_counts(rooms, walk)[0] == walkthrough_rooms(meta)


def test_eval_rows_have_prompt_lengths_and_failure_modes(tmp_path):
    out = tmp_path / "run"
    train.main(["--smoke", "--out", str(out), "--batches", "0"])
    val = lines(out)[0]
    assert val["max_prompt_tokens"] >= val["mean_prompt_tokens"] > 0
    assert val["failure_modes"]["all"]["episodes"] == val["episodes"]
    rows = [x for x in lines(out) if x["split"] == "train"]
    assert all("rollout_s" in r and "update_s" in r for r in rows)


# ---- 4. --keep-checkpoints best_last

def test_best_batch_ties_and_batch_zero():
    assert train.best_batch({0: 0.9, 10: 0.5, 20: 0.7, 30: 0.7}) == 20     # batch 0 excluded, tie -> earlier
    assert train.best_batch({0: 0.9}) is None
    assert train.best_batch({}) is None


def test_prune_checkpoints(tmp_path):
    d = tmp_path / "checkpoints"
    for b in (10, 20, 30, 40):
        (d / f"batch{b:04d}").mkdir(parents=True)
    other = tmp_path / "other" / "batch0010"
    other.mkdir(parents=True)
    val = {0: 1.0, 10: 0.4, 20: 0.6, 30: 0.6, 40: 0.5}
    assert train.prune_checkpoints(d, val, latest=40) == [10, 30]
    assert sorted(p.name for p in d.iterdir()) == ["batch0020", "batch0040"]
    assert other.is_dir()
    # the best is in the run this one continues: only the latest stays here
    val2 = {**val, 15: 0.9, 50: 0.1}         # batch 15 is in the original run
    (d / "batch0050").mkdir()
    train.prune_checkpoints(d, val2, latest=50)
    assert sorted(p.name for p in d.iterdir()) == ["batch0050"]


def test_origin_val_follows_the_chain(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for run, rows, args in (
            (a, [(0, 0.1), (10, 0.5), (20, 0.4), (30, 0.9)], {"model": "base", "start_batch": 1}),
            (b, [(30, 0.2), (40, 0.3)], {"resume": str(a / "checkpoints" / "batch0020"), "start_batch": 21})):
        (run / "checkpoints").mkdir(parents=True)
        (run / "metrics.jsonl").write_text("".join(json.dumps({"batch": x, "split": "val", "win_rate": w}) + "\n"
                                                   for x, w in rows) + json.dumps({"batch": 5, "split": "train"}))
        (run / "config.json").write_text(json.dumps({"args": args}))
    # c continues b from batch 40: b's rows < 41, then a's rows < 21 (a's batch 30 was after the fork)
    assert train.origin_val(b / "checkpoints" / "batch0040", 41) == {30: 0.2, 40: 0.3, 0: 0.1, 10: 0.5, 20: 0.4}


def test_best_last_smoke_run(tmp_path):
    out = tmp_path / "run"
    train.main(["--smoke", "--out", str(out), "--batches", "6", "--keep-checkpoints", "best_last"])
    val = {r["batch"]: r["win_rate"] for r in lines(out) if r["split"] == "val"}
    keep = {train.best_batch(val), 6}
    assert {train.checkpoint_batch(p) for p in (out / "checkpoints").iterdir()} == keep
    assert (out / "checkpoints" / "batch0006" / train.TRAINER_STATE).is_file()
    # resume with best_last: the original's val rows count, its directory is not touched
    cont = tmp_path / "cont"
    train.main(["--smoke", "--out", str(cont), "--batches", "8", "--keep-checkpoints", "best_last",
                "--resume", str(out / "checkpoints" / "batch0006"), "--ref-model", "tiny"])
    assert {train.checkpoint_batch(p) for p in (out / "checkpoints").iterdir()} == keep
    val.update({r["batch"]: r["win_rate"] for r in lines(cont) if r["split"] == "val"})
    best = train.best_batch(val)
    left = {train.checkpoint_batch(p) for p in (cont / "checkpoints").iterdir()}
    assert left == ({8, best} if best > 6 else {8})


# ---- 5. --resume, trainer_state.pt and --rewarm

PLATT_KL = {"policy": {"platt": True}, "grpo": {"beta": 0.04, "lam": 0.3, "alpha": 0.1, "warmup_batches": 3}}


def capture_models(monkeypatch):
    seen = []
    real = train.save_checkpoint

    def spy(directory, model, tokenizer, policy):
        seen.append((Path(directory), snapshot_t0012.param_digest(model),
                     [float(v) for v in policy.platt_parameters()]))
        real(directory, model, tokenizer, policy)

    monkeypatch.setattr(train, "save_checkpoint", spy)
    return seen


def train_rows(run):
    return [r for r in stable(lines(run))]


@pytest.mark.parametrize("cfg", [PLATT_KL, {"grpo": {"dynamic_sampling": True, "ds_max_waves": 2, "lam": 0.3}}],
                         ids=["platt_kl", "dynamic"])
def test_resume_is_bit_identical(tmp_path, monkeypatch, cfg):
    torch.use_deterministic_algorithms(True, warn_only=True)
    path = write_cfg(tmp_path, cfg)
    seen = capture_models(monkeypatch)
    full = tmp_path / "full"
    train.main(["--smoke", "--out", str(full), "--config", str(path), "--batches", "4"])
    full_final = seen[-1]
    assert not (full / "checkpoints" / "batch0002" / train.TRAINER_STATE).exists()   # only the latest keeps it
    assert (full / "checkpoints" / "batch0004" / train.TRAINER_STATE).is_file()

    first = tmp_path / "first"
    train.main(["--smoke", "--out", str(first), "--config", str(path), "--batches", "2"])
    cont = tmp_path / "cont"
    train.main(["--smoke", "--out", str(cont), "--config", str(path), "--batches", "4",
                "--resume", str(first / "checkpoints" / "batch0002"), "--ref-model", "tiny"])
    assert seen[-1][1:] == full_final[1:]                 # parameters and Platt a, b
    straight, resumed = train_rows(full), train_rows(first) + train_rows(cont)
    assert resumed == straight                            # loss, KL, lr, every logged number (and the draws)
    assert not any(r["batch"] == 0 for r in lines(cont))  # no evaluation of batch 0 after a resume


def test_resume_checks(tmp_path):
    out = tmp_path / "run"
    train.main(["--smoke", "--out", str(out), "--batches", "2"])
    ck = out / "checkpoints" / "batch0002"
    with pytest.raises(SystemExit):                       # --ref-model is required
        train.main(["--smoke", "--out", str(tmp_path / "a"), "--batches", "4", "--resume", str(ck)])
    with pytest.raises(SystemExit):                       # not with --start-batch
        train.main(["--smoke", "--out", str(tmp_path / "b"), "--batches", "4", "--resume", str(ck),
                    "--ref-model", "tiny", "--start-batch", "3"])
    state = torch.load(ck / train.TRAINER_STATE, weights_only=False)
    assert state["batches_done"] == 2 and state["world"] == 1 and len(state["rng"]) == 1
    assert set(state["optimizer"]) == {"state", "param_groups"}
    state["world"] = 2
    torch.save(state, ck / train.TRAINER_STATE)
    with pytest.raises(SystemExit, match="processes"):
        train.main(["--smoke", "--out", str(tmp_path / "c"), "--batches", "4", "--resume", str(ck),
                    "--ref-model", "tiny"])
    (ck / train.TRAINER_STATE).unlink()
    with pytest.raises(SystemExit, match="not found"):
        train.main(["--smoke", "--out", str(tmp_path / "d"), "--batches", "4", "--resume", str(ck),
                    "--ref-model", "tiny"])


def test_rewarm_learning_rates(tmp_path):
    cfg = write_cfg(tmp_path, {"grpo": {"warmup_batches": 2, "learning_rate": 1e-3}})
    out = tmp_path / "run"
    train.main(["--smoke", "--out", str(out), "--config", str(cfg), "--batches", "2"])
    cont = tmp_path / "cont"
    train.main(["--smoke", "--out", str(cont), "--config", str(cfg), "--batches", "6", "--start-batch", "3",
                "--model", str(out / "checkpoints" / "batch0002"), "--rewarm", "3"])
    lr = {r["batch"]: r["lr"] for r in lines(cont) if r["split"] == "train"}
    # warmup is over (b >= 2); rewarm factor (b - 3 + 1) / 3 for b = 3, 4, 5, then 1
    assert lr == pytest.approx({3: 1e-3 / 3, 4: 2e-3 / 3, 5: 1e-3, 6: 1e-3}, rel=1e-12)
    with pytest.raises(SystemExit):                       # --rewarm needs --start-batch
        train.main(["--smoke", "--out", str(tmp_path / "x"), "--rewarm", "2"])


def test_rewarm_factor_combines_with_warmup(policy):
    from jevtw.trainer import Trainer

    t = Trainer(policy, GRPOConfig(warmup_batches=4, learning_rate=1.0))
    t.rewarm_batches, t.rewarm_from = 2, 2
    factors = []
    for _ in range(5):
        factors.append(t._set_learning_rate())
        t.batches_done += 1
    # batch b = 2, 3, 4, 5 (rewarm starts at 2): min(1, b / 4) * min(1, (b - 2 + 1) / 2)
    assert factors[1:] == pytest.approx([2 / 4 * 1 / 2, 3 / 4 * 1, 1.0, 1.0])
    assert t.optimizer.param_groups[0]["lr"] == 1.0


# ---- 6. dynamic sampling

def fake_group(zs):
    return [SimpleNamespace(z=z, bonus=None, decisions=[SimpleNamespace(conf_bin=None, p=None)]) for z in zs]


MIXED, WIN, LOSE = (1, 0, 0, 1), (1, 1, 1, 1), (0, 0, 0, 0)


def run_waves(waves, max_waves=3):
    g = GRPOConfig(games_per_batch=4, group_size=4, dynamic_sampling=True, ds_max_waves=max_waves)
    it = iter(waves)
    draws = []

    def draw():
        draws.append(1)
        return next(it)

    kept, eps, info = train.sample_dynamic(draw, lambda wave: [fake_group(zs) for zs in wave], g)
    return kept, eps, info, len(draws)


def test_sample_dynamic_keeps_groups_in_draw_order():
    kept, eps, info, n = run_waves([[WIN, MIXED, LOSE, (0, 1, 1, 1)], [LOSE, MIXED, (1, 1, 0, 1), MIXED]])
    assert n == 2 and [tuple(ep.z for ep in g) for g in kept] == [MIXED, (0, 1, 1, 1), MIXED, (1, 1, 0, 1)]
    assert info == {"ds_waves": 2, "ds_games": 8, "ds_dropped_all_win": 1, "ds_dropped_all_lose": 2,
                    "ds_surplus": 1, "ds_kept": 4, "ds_skipped": 0, "win_rate_all": 16 / 32}
    assert len(eps) == 32


def test_sample_dynamic_cap_and_empty_batch():
    kept, _, info, n = run_waves([[WIN, LOSE, LOSE, MIXED], [LOSE] * 4, [WIN] * 4, [MIXED] * 4], max_waves=3)
    assert n == 3 and len(kept) == 1 and info["ds_waves"] == 3 and info["ds_skipped"] == 0
    kept, _, info, n = run_waves([[LOSE] * 4] * 2, max_waves=2)
    assert kept == [] and info["ds_skipped"] == 1 and info["ds_dropped_all_lose"] == 8 and n == 2


def test_dynamic_sampling_errors(tmp_path):
    verbal = write_cfg(tmp_path, {"policy": {"confidence_mode": "verbal", "forecast": False},
                                  "grpo": {"dynamic_sampling": True}})
    with pytest.raises(SystemExit, match="logit"):
        train.main(["--smoke", "--out", str(tmp_path / "v"), "--config", str(verbal), "--no-save"])
    ds = write_cfg(tmp_path, {"grpo": {"dynamic_sampling": True}}, "ds.json")
    out = tmp_path / "run"
    train.main(["--smoke", "--out", str(out), "--batches", "2"])
    with pytest.raises(SystemExit, match="--resume"):
        train.main(["--smoke", "--out", str(tmp_path / "s"), "--config", str(ds), "--batches", "3",
                    "--start-batch", "3", "--model", str(out / "checkpoints" / "batch0002")])
    with pytest.raises(ValueError):
        GRPOConfig(ds_max_waves=0)


def test_dynamic_sampling_updates_with_kept_groups_only(tmp_path, monkeypatch):
    """Scripted outcomes: wave 1 of batch 1 has one mixed group, wave 2 another; batch 2 has none in 2 waves (no
    update; counters advance). Trainer.step sees exactly the kept groups, so dropped groups add no gradient."""
    plans = iter([[MIXED, LOSE], [WIN, MIXED], [LOSE, LOSE], [WIN, LOSE]])
    real_collect = train.collect_batch

    def scripted(policy, jobs, max_actions, parallel, stats):
        episodes = real_collect(policy, jobs, max_actions, parallel, stats)
        if len(jobs) != 8:                # the evaluation (--val-limit 1: 2 episodes)
            return episodes
        plan = next(plans)
        for k, ep in enumerate(episodes):
            ep.won = bool(plan[k // 4][k % 4])
        return episodes

    stepped = []
    real_step = train.Trainer.step

    def spy(self, groups):
        stepped.append([tuple(ep.z for ep in g) for g in groups])
        return real_step(self, groups)

    monkeypatch.setattr(train, "collect_batch", scripted)
    monkeypatch.setattr(train.Trainer, "step", spy)
    seen = capture_models(monkeypatch)
    cfg = write_cfg(tmp_path, {"grpo": {"dynamic_sampling": True, "ds_max_waves": 2}})
    out = tmp_path / "run"
    train.main(["--smoke", "--out", str(out), "--config", str(cfg), "--batches", "2", "--val-limit", "1"])
    assert stepped == [[MIXED, MIXED]]
    rows = [r for r in lines(out) if r["split"] == "train"]
    assert rows[0]["ds_kept"] == 2 and rows[0]["ds_waves"] == 2 and rows[0]["active_groups"] == 2
    assert rows[0]["ds_dropped_all_lose"] == 1 and rows[0]["ds_dropped_all_win"] == 1
    assert rows[0]["win_rate"] == 0.5 and rows[0]["win_rate_all"] == 8 / 16
    assert rows[1]["ds_skipped"] == 1 and rows[1]["passes"] == [] and rows[1]["ds_waves"] == 2
    assert rows[1]["win_rate_all"] == 4 / 16
    assert seen and seen[-1][0].name == "batch0002"
    state = torch.load(out / "checkpoints" / "batch0002" / train.TRAINER_STATE, weights_only=False)
    assert state["batches_done"] == 2


def test_dynamic_sampling_run_summarizes(tmp_path):
    cfg = write_cfg(tmp_path, {"grpo": {"dynamic_sampling": True}})
    out = tmp_path / "run"
    train.main(["--smoke", "--out", str(out), "--config", str(cfg), "--batches", "2"])
    import summarize_run

    s = summarize_run.summarize(out, "X", "t")
    text = summarize_run.markdown(s, "", "")
    assert "ds_kept" in text or "ds_waves" in text
