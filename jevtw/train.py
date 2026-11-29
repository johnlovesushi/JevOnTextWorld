"""Training loop: sample games, roll out G episodes per game, one GRPO update per batch, periodic evaluation.

  # TextWorld (GPU): games made by scripts/make_games.py
  python -m jevtw.train --config configs/grpo.json --model Qwen/Qwen3-1.7B \
      --train-games data/games/train --val-games data/games/valid --out runs/grpo
  # CPU smoke run: tiny random model, byte tokenizer, KeyChest POMDP
  python -m jevtw.train --smoke --out runs/smoke

  # Evaluate a checkpoint only, and dump every forecast
  python -m jevtw.train --config <the run's config> --model runs/<ID>/checkpoints/batch0040 --batches 0 \
      --val-games data/games/valid --train-games data/games/train --save-forecasts --out runs/<new ID>

Outputs in --out: config.json, metrics.jsonl (one line per batch / evaluation), checkpoints/batchNNNN/ (model,
tokenizer and, with Platt scaling, platt.json; the latest one also trainer_state.pt for --resume), and with
--save-forecasts forecasts/batchNNNN.jsonl.

Continuing a run (T0012):
  --resume runs/<ID>/checkpoints/batchNNNN --ref-model <the model the run started from>
      restores the model, Platt a and b, AdamW (both parameter groups), batches_done, the Python RNG of the game
      draws and the torch / CUDA RNG of every rank from trainer_state.pt; the run continues at batch NNNN + 1 as if
      it had not stopped (bit-identical on one process). Needs the same number of processes.
  --model <checkpoint> --start-batch N [--rewarm K]
      for a checkpoint without trainer_state.pt: replays the game draws, AdamW starts empty; --rewarm K multiplies
      the learning rate of batches N, N+1, ... by min(1, (b - N + 1) / K).
--keep-checkpoints best_last keeps only the checkpoint with the highest validation win rate so far (batch 0 not
counted, ties to the earlier batch; a continued run counts the val rows of the run(s) it continues) and the latest
one; only directories in its own --out/checkpoints are deleted.

Dynamic sampling (GRPOConfig.dynamic_sampling, T0012): every batch samples up to ds_max_waves waves of
games_per_batch games x G episodes and keeps, in draw order, the groups whose action advantages are not all 0, until
games_per_batch are kept (`sample_dynamic`). The update uses the kept groups only; a batch without any kept group
makes no update but advances the batch, warmup and rewarm counters.
With --wandb-project the same lines also go to Weights & Biases (optional; wandb is only imported then).

Several GPUs of one node (T0009): start the same command with `torchrun --standalone --nproc-per-node=2 -m
jevtw.train ...`. The games of a batch and the episodes of an evaluation are split over the processes and gathered;
the update is split by decisions (`jevtw.dist`, `trainer.Trainer`). Only process 0 writes logs and checkpoints."""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path

import torch

from .config import Config
from . import dist as dist_mod
from .diagnostics import forecast_metrics, verbal_metrics, write_forecasts, write_reasonings
from .envs import KeyChestEnv, TextWorldEnv
from .failures import failure_table, load_walkthroughs
from .policy import PLATT_FILE, LMPolicy
from .rollout import collect_batch, rollout_metrics
from .trainer import Trainer, assign_returns

GAME_SUFFIXES = (".z8", ".ulx")
TRAINER_STATE = "trainer_state.pt"
SMOKE_BATCHES = 3                         # --smoke without --batches
WANDB_INIT_TIMEOUT = 60                   # seconds an online wandb.init may take before falling back to offline


def textworld_games(directory: str) -> list[tuple[str, object, int]]:
    paths = sorted(p for p in Path(directory).iterdir() if p.suffix in GAME_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no {GAME_SUFFIXES} games in {directory}")
    return [(p.name, (lambda p=p: TextWorldEnv(p)), 0) for p in paths]


def keychest_games(seeds) -> list[tuple[str, object, int]]:
    return [(f"keychest-{s}", KeyChestEnv, s) for s in seeds]


def run_metadata(cfg: Config, args) -> dict:
    """What a report needs to identify the run: code version, host, library versions, device."""
    root = Path(__file__).resolve().parents[1]

    def git(*cmd):
        try:
            return subprocess.run(["git", "-C", str(root), *cmd], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    import transformers

    meta = {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "host": platform.node(),
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    return {"meta": meta, "args": vars(args), **cfg.to_dict()}


def evaluate(policy: LMPolicy, games, seeds, max_actions: int, parallel: int = 1,
             forecasts_path: Path | None = None, reasonings_path: Path | None = None,
             dist: dist_mod.Dist | None = None, walkthroughs: dict | None = None) -> dict:
    """One sampled episode per (game, seed). Reports the win rate, how well the forecast predicted z
    (`diagnostics.forecast_metrics`), sampling speed and the peak GPU memory of the evaluation; writes every
    forecast to `forecasts_path` and every reasoning (as text) to `reasonings_path` when given.
    With several processes (`dist`) the episodes are split over them and gathered; every process returns the same
    metrics (timings and memory are its own), and only process 0 writes the files.
    The row also has the mean and maximum prompt length in tokens over all decisions and, under "failure_modes",
    the win rate, loss types and room counts per (recipe, rooms) (`failures.failure_table`; `walkthroughs` maps
    a game name to its walkthrough, needed to tell a wrong appliance from other losses)."""
    dist = dist if dist is not None else dist_mod.current()
    jobs = [(name, make_env, env_seed, s) for name, make_env, env_seed in games for s in seeds]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    stats, start = {}, time.time()
    episodes = dist.run_split(jobs, lambda part: collect_batch(policy, part, max_actions, parallel, stats))
    sampling = rollout_metrics(episodes, stats, time.time() - start, policy.eos_id)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
    if forecasts_path is not None and dist.main:
        write_forecasts(forecasts_path, episodes)
    if reasonings_path is not None and dist.main:
        write_reasonings(reasonings_path, episodes, policy.tokenizer.decode)
    prompts = [len(d.prompt_ids) for ep in episodes for d in ep.decisions]
    return {"episodes": len(episodes), "win_rate": sum(ep.z for ep in episodes) / len(episodes),
            "mean_length": sum(ep.length for ep in episodes) / len(episodes),
            "gpu_peak_gb": None if peak is None else round(peak, 2),
            "mean_prompt_tokens": sum(prompts) / len(prompts), "max_prompt_tokens": max(prompts),
            **forecast_metrics(episodes), **verbal_metrics(episodes), **sampling,
            "failure_modes": failure_table(episodes, walkthroughs or {})}


def draw_jobs(rng: random.Random, train_games, g) -> list:
    """The games of one batch: one list of G (name, make_env, env_seed, episode seed) jobs per game. The games are
    split over the processes."""
    jobs = []
    for name, make_env, env_seed in (rng.choice(train_games) for _ in range(g.games_per_batch)):
        jobs.append([(name, make_env, env_seed, rng.randrange(2 ** 31)) for _ in range(g.group_size)])
    return jobs


def sample_dynamic(draw, play, g) -> tuple[list, list, dict]:
    """Dynamic sampling of one batch. draw() gives the game jobs of one wave (`draw_jobs`), play(jobs) its groups.
    Returns (kept groups, every sampled episode, log fields). A group is kept when one of its action advantages is
    not 0 (as `active_groups`); groups after the games_per_batch-th kept one (in the last wave) are "surplus"."""
    kept, episodes = [], []
    info = {"ds_waves": 0, "ds_games": 0, "ds_dropped_all_win": 0, "ds_dropped_all_lose": 0, "ds_surplus": 0}
    for _ in range(g.ds_max_waves):
        groups = play(draw())
        assign_returns(groups, g)
        info["ds_waves"] += 1
        info["ds_games"] += len(groups)
        for group in groups:
            episodes += group
            if len(kept) == g.games_per_batch:
                info["ds_surplus"] += 1
            elif any(ep.advantage != 0 for ep in group):
                kept.append(group)
            elif all(ep.z for ep in group):
                info["ds_dropped_all_win"] += 1
            else:
                info["ds_dropped_all_lose"] += 1
        if len(kept) == g.games_per_batch:
            break
    info["ds_kept"] = len(kept)
    info["ds_skipped"] = int(not kept)
    info["win_rate_all"] = sum(ep.z for ep in episodes) / len(episodes)
    return kept, episodes, info


def save_trainer_state(directory: Path, trainer: Trainer, rng: random.Random, dist: dist_mod.Dist) -> dict | None:
    """trainer_state.pt (every process calls this; process 0 writes): Trainer.state_dict, the Python RNG of the game
    draws and the torch / CUDA RNG of every rank. Returns {"bytes", "save_s"} on process 0."""
    local = {"torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}
    ranks = [r[0] for r in dist.gather([local])]
    if not dist.main:
        return None
    start = time.time()
    path = directory / TRAINER_STATE
    torch.save({**trainer.state_dict(), "python_rng": rng.getstate(), "rng": ranks, "world": dist.world}, path)
    return {"bytes": path.stat().st_size, "save_s": round(time.time() - start, 2)}


def load_trainer_state(directory: Path, trainer: Trainer, rng: random.Random, dist: dist_mod.Dist) -> float:
    """Restore what save_trainer_state wrote (on every process, its own RNG). Returns the load time in seconds."""
    start = time.time()
    path = Path(directory) / TRAINER_STATE
    if not path.is_file():
        raise SystemExit(f"--resume: {path} not found (only the latest checkpoint of a run has it; use --start-batch "
                         "for others)")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["world"] != dist.world:
        raise SystemExit(f"--resume: {path} was written by {state['world']} processes, this run has {dist.world}")
    trainer.load_state_dict(state)
    rng.setstate(state["python_rng"])
    mine = state["rng"][dist.rank]
    torch.set_rng_state(mine["torch"])
    if mine["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(mine["cuda"])
    return time.time() - start


def checkpoint_batch(path) -> int | None:
    name = Path(path).name
    return int(name[len("batch"):]) if name.startswith("batch") and name[len("batch"):].isdigit() else None


def origin_val(model_dir, start_batch: int) -> dict[int, float]:
    """Validation win rates of the run(s) a continued run continues: {batch: win_rate} for batch < start_batch from
    <checkpoint>/../../metrics.jsonl, following the chain of --resume / --start-batch runs (newer rows win)."""
    out, seen = {}, set()
    run, before = Path(model_dir).parent.parent, start_batch
    while (run / "metrics.jsonl").is_file() and run.resolve() not in seen:
        seen.add(run.resolve())
        for line in (run / "metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("split") == "val" and r["batch"] < before and "win_rate" in r:
                out.setdefault(r["batch"], r["win_rate"])
        config = run / "config.json"
        prev = json.loads(config.read_text()).get("args", {}) if config.is_file() else {}
        nxt = prev.get("resume") or (prev.get("model") if (prev.get("start_batch") or 1) > 1 else None)
        if not nxt or checkpoint_batch(nxt) is None:
            break
        run, before = Path(nxt).parent.parent, checkpoint_batch(nxt) + 1
    return out


def best_batch(val: dict[int, float]) -> int | None:
    """Batch with the highest validation win rate, batch 0 excluded, ties to the earlier batch."""
    scored = [b for b in val if b > 0 and val[b] is not None]
    return min(scored, key=lambda b: (-val[b], b)) if scored else None


def prune_checkpoints(directory: Path, val: dict[int, float], latest: int) -> list[int]:
    """--keep-checkpoints best_last: delete every batchNNNN in `directory` except the best so far and `latest`.
    Returns the batches deleted."""
    keep = {latest, best_batch(val)}
    deleted = []
    for path in sorted(directory.glob("batch*")):
        b = checkpoint_batch(path)
        if b is not None and b not in keep and path.is_dir():
            shutil.rmtree(path)
            deleted.append(b)
    return deleted


def save_checkpoint(directory: Path, model, tokenizer, policy: LMPolicy) -> None:
    """Model weights, the tokenizer (so that the directory can be given to --model on its own) and platt.json."""
    model.save_pretrained(directory)
    if hasattr(tokenizer, "save_pretrained"):         # the smoke run's ByteTokenizer has nothing to save
        tokenizer.save_pretrained(directory)
    policy.save_platt(directory)


def wandb_record(record: dict) -> dict:
    """One metrics.jsonl line as a flat W&B row. Evaluation lines get the prefix "val/"; the per-pass list of a
    training line becomes pass1/<key> (first pass) and pass_last/<key>. The step is record["batch"]."""
    if record.get("split") == "val":
        return {f"val/{k}": v for k, v in record.items() if k not in ("batch", "split")}
    row = {k: v for k, v in record.items() if k not in ("batch", "split", "passes")}
    passes = record.get("passes") or []
    if passes:
        row.update({f"pass1/{k}": v for k, v in passes[0].items()})
        row.update({f"pass_last/{k}": v for k, v in passes[-1].items()})
    return row


def start_wandb(project: str, name: str, mode: str, config: dict, directory: Path):
    """wandb.init that cannot stop the training: when the online initialisation fails (no network, no login,
    timeout), warn and continue with an offline run (`wandb sync` uploads it later)."""
    import wandb  # optional dependency, imported only when --wandb-project is given

    kwargs = dict(project=project, name=name, config=config, dir=str(directory))
    if mode == "online":
        try:
            return wandb.init(mode="online", settings=wandb.Settings(init_timeout=WANDB_INIT_TIMEOUT), **kwargs)
        except Exception as error:  # noqa: BLE001 - whatever went wrong, training goes on
            print(f"WARNING: wandb online init failed ({type(error).__name__}: {error}); logging offline instead",
                  flush=True)
    return wandb.init(mode="offline", **kwargs)


def load(args, cfg: Config):
    if args.smoke:
        from .testing import ByteTokenizer, tiny_model

        cfg.policy.yes_text, cfg.policy.no_text = "Y", "N"
        cfg.policy.confidence_prompt = "\nWill you win? Y or N:"
        cfg.policy.chat_yes_text, cfg.policy.chat_no_text = "Y", "N"
        if Path(args.model).is_dir():     # a checkpoint of an earlier smoke run
            from transformers import AutoModelForCausalLM

            return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval(), ByteTokenizer()
        return tiny_model(seed=args.seed), ByteTokenizer()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype).to(device)
    model.eval()                          # dropout off: sampling and training forwards use the same function
    # --revision names a revision of --model; a tokenizer given separately is loaded at its default revision.
    if args.tokenizer:
        return model, AutoTokenizer.from_pretrained(args.tokenizer)
    return model, AutoTokenizer.from_pretrained(args.model, revision=args.revision)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON with optional 'policy' and 'grpo' sections")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision")
    ap.add_argument("--tokenizer", help="tokenizer name or directory (default: the same as --model)")
    ap.add_argument("--train-games")
    ap.add_argument("--val-games")
    ap.add_argument("--val-limit", type=int, help="evaluate on the first N validation games only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=None, help=f"default 400 ({SMOKE_BATCHES} with --smoke)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[17, 23, 29])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--ref-model", help="model of the KL term (default: a copy of --model); a resumed run gives "
                                        "the model the interrupted run started from")
    ap.add_argument("--start-batch", type=int, default=1,
                    help="resume: --model is the checkpoint after batch N-1 of an interrupted run with the same "
                         "--seed; the game draws of batches 1..N-1 are replayed, the warmup counts them, and the "
                         "evaluation of batch 0 is skipped. The optimizer state is not restored (see --resume)")
    ap.add_argument("--resume", metavar="DIR",
                    help="continue from the latest checkpoint DIR of a run: model, Platt, AdamW, batches_done and "
                         "the RNG states (trainer_state.pt); needs --ref-model and the same number of processes")
    ap.add_argument("--rewarm", type=int, default=0, metavar="N",
                    help="with --start-batch: the learning rate of the first N batches after the start rises "
                         "linearly from 0 (factor (k + 1) / N for the k-th batch, k = 0, 1, ...); 0 = off")
    ap.add_argument("--keep-checkpoints", choices=("all", "best_last"), default="all",
                    help="best_last: keep only the best validation checkpoint so far and the latest one")
    ap.add_argument("--no-save", action="store_true", help="do not write checkpoints")
    ap.add_argument("--smoke", action="store_true", help="tiny random model on KeyChest, CPU")
    ap.add_argument("--save-forecasts", action="store_true",
                    help="every evaluation writes forecasts/batchNNNN.jsonl: one line per episode with s and p of "
                         "every step")
    ap.add_argument("--save-reasonings", action="store_true",
                    help="write the text of every reasoning of each evaluation to <out>/reasonings/batchNNNN.jsonl")
    ap.add_argument("--wandb-project", help="also log to this Weights & Biases project (off when not given)")
    ap.add_argument("--wandb-run-name", help="default: the name of the --out directory")
    ap.add_argument("--wandb-mode", choices=("online", "offline"), default="online",
                    help="online falls back to offline when wandb.init fails")
    args = ap.parse_args(argv)
    if args.batches is None:
        args.batches = SMOKE_BATCHES if args.smoke else 400
    if args.resume:
        if args.start_batch != 1:
            ap.error("--resume and --start-batch exclude each other")
        if not args.ref_model:
            ap.error("--resume needs --ref-model (the model the interrupted run started from)")
        if checkpoint_batch(args.resume) is None:
            ap.error("--resume: DIR must be a checkpoint directory batchNNNN")
        args.start_batch = checkpoint_batch(args.resume) + 1
        args.model = args.resume
        if args.start_batch > args.batches:
            ap.error(f"--resume: the checkpoint is after batch {args.start_batch - 1}, nothing left of --batches")
    if args.rewarm < 0:
        ap.error("--rewarm must be non-negative")
    if args.rewarm and args.start_batch == 1:
        ap.error("--rewarm needs --start-batch")
    if not 1 <= args.start_batch <= max(args.batches, 1):   # --batches 0 (evaluation only) keeps the default
        ap.error("need 1 <= --start-batch <= --batches")
    dist = dist_mod.setup()
    try:
        _run(args, dist)
    finally:
        dist_mod.teardown()


def _run(args, dist: dist_mod.Dist):
    cfg = Config.load(args.config) if args.config else Config()
    if args.smoke:
        cfg.policy.max_reasoning_tokens = min(cfg.policy.max_reasoning_tokens, 8)
        cfg.grpo.games_per_batch, cfg.grpo.group_size, cfg.grpo.max_actions = 2, 4, 4
        args.eval_every, args.eval_seeds = 2, [0, 1]
        if not Path(args.model).is_dir():
            args.model = "tiny-random-llama (smoke)"
    # A checkpoint with platt.json was trained with Platt scaling: its forecasts need a and b.
    platt_file = Path(args.model) / PLATT_FILE
    if platt_file.is_file() and not cfg.policy.platt:
        print(f"{platt_file} found: turning PolicyConfig.platt on", flush=True)
        cfg.policy.platt = True
    model, tokenizer = load(args, cfg)
    if args.smoke:
        train_games, val_games = keychest_games(range(8)), keychest_games(range(100, 104))
    else:
        if not args.train_games and args.batches > 0:
            raise SystemExit("--train-games is required unless --smoke or --batches 0")
        train_games = textworld_games(args.train_games) if args.train_games else []
        val_games = textworld_games(args.val_games) if args.val_games else []
    if args.val_limit is not None:
        val_games = val_games[:args.val_limit]
    walkthroughs = {} if args.smoke else load_walkthroughs(args.val_games)

    out = Path(args.out)
    run_config = run_metadata(cfg, args)
    run_config["meta"]["world_size"] = dist.world
    metrics_file = wandb_run = None
    if dist.main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(run_config, indent=2))
        metrics_file = (out / "metrics.jsonl").open("a")
    if args.wandb_project and dist.main:
        wandb_run = start_wandb(args.wandb_project, args.wandb_run_name or out.resolve().name, args.wandb_mode,
                                run_config, out)

    def log(record):
        if not dist.main:
            return
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()
        print(json.dumps(record), flush=True)
        if wandb_run is not None:
            wandb_run.log(wandb_record(record), step=record["batch"])

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    reference = None
    if cfg.grpo.beta > 0:
        if args.ref_model:
            reference = load(argparse.Namespace(**{**vars(args), "model": args.ref_model, "revision": None}),
                             cfg)[0].requires_grad_(False)
        else:
            reference = copy.deepcopy(model).requires_grad_(False)
    policy = LMPolicy(model, tokenizer, cfg.policy)
    if policy.load_platt(args.model):
        print(f"loaded Platt parameters a = {float(policy.platt_a):.6g}, b = {float(policy.platt_b):.6g}", flush=True)
    trainer = Trainer(policy, cfg.grpo, reference_model=reference, dist=dist)
    g = cfg.grpo
    if g.dynamic_sampling:
        if policy.cfg.confidence_mode != "logit":
            raise SystemExit('dynamic_sampling needs confidence_mode = "logit": with verbal confidence the '
                             "confidence advantage is not 0 in groups without action advantage")
        if args.start_batch > 1 and not args.resume:
            raise SystemExit("dynamic_sampling with --start-batch: the game draws depend on the outcomes and cannot "
                             "be replayed; continue with --resume")
    if args.resume:
        load_s = load_trainer_state(Path(args.resume), trainer, rng, dist)
        if trainer.batches_done != args.start_batch - 1:
            raise SystemExit(f"--resume: trainer_state.pt has batches_done = {trainer.batches_done}, the directory "
                             f"name says {args.start_batch - 1}")
        if dist.main:
            print(f"resumed from {args.resume} ({TRAINER_STATE} loaded in {load_s:.2f} s)", flush=True)
    else:
        for _ in range(1, args.start_batch):  # --start-batch: the same games and env seeds as the uninterrupted run
            draw_jobs(rng, train_games, g)
        trainer.batches_done = args.start_batch - 1
    if args.rewarm:
        trainer.rewarm_batches, trainer.rewarm_from = args.rewarm, args.start_batch
    # Validation win rates for --keep-checkpoints best_last, with those of the run this one continues.
    val_history = origin_val(args.model, args.start_batch) if args.start_batch > 1 else {}
    state_dir = None                      # the checkpoint of this run that holds trainer_state.pt

    def run_eval(batch):
        if val_games:
            start = time.time()
            path = out / "forecasts" / f"batch{batch:04d}.jsonl" if args.save_forecasts else None
            texts = out / "reasonings" / f"batch{batch:04d}.jsonl" if args.save_reasonings else None
            result = evaluate(policy, val_games, args.eval_seeds, g.max_actions, g.parallel_episodes, path, texts,
                              dist=dist, walkthroughs=walkthroughs)
            val_history[batch] = result["win_rate"]
            log({"batch": batch, "split": "val", "eval_s": round(time.time() - start, 2), **result})

    try:
        if args.start_batch == 1:
            run_eval(0)
        for batch in range(args.start_batch, args.batches + 1):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = time.time()
            stats = {}

            def play(parts):
                episodes = collect_batch(policy, [job for part in parts for job in part], g.max_actions,
                                         g.parallel_episodes, stats)
                return [episodes[k:k + g.group_size] for k in range(0, len(episodes), g.group_size)]

            ds = {}
            if g.dynamic_sampling:
                groups, episodes, ds = sample_dynamic(lambda: draw_jobs(rng, train_games, g),
                                                      lambda jobs: dist.run_split(jobs, play), g)
            else:
                groups = dist.run_split(draw_jobs(rng, train_games, g), play)
                episodes = [ep for group in groups for ep in group]
            rollout_time = time.time() - start
            metrics = trainer.step(groups) if groups else trainer.skip()
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
            log({"batch": batch, "split": "train", "rollout_s": round(rollout_time, 2),
                 "update_s": round(time.time() - start - rollout_time, 2),
                 "reasoning_tokens": sum(len(d.reasoning_ids) for ep in episodes for d in ep.decisions),
                 "gpu_peak_gb": None if peak is None else round(peak, 2),
                 **rollout_metrics(episodes, stats, rollout_time, policy.eos_id), **ds, **metrics})
            if batch % args.eval_every == 0 or batch == args.batches:
                run_eval(batch)
                if not args.no_save:
                    directory = out / "checkpoints" / f"batch{batch:04d}"
                    if dist.main:
                        save_checkpoint(directory, model, tokenizer, policy)
                    saved = save_trainer_state(directory, trainer, rng, dist)
                    if dist.main:
                        if state_dir is not None and (state_dir / TRAINER_STATE).is_file():
                            (state_dir / TRAINER_STATE).unlink()      # only the latest checkpoint keeps it
                        state_dir = directory
                        print(f"{directory / TRAINER_STATE}: {saved['bytes'] / 2 ** 30:.2f} GiB, saved in "
                              f"{saved['save_s']:.2f} s", flush=True)
                        if args.keep_checkpoints == "best_last":
                            deleted = prune_checkpoints(out / "checkpoints", val_history, batch)
                            if deleted:
                                print(f"best_last: deleted checkpoints of batches {deleted}", flush=True)
                dist.barrier()
    finally:
        if wandb_run is not None:
            wandb_run.finish()
    if metrics_file is not None:
        metrics_file.close()


if __name__ == "__main__":
    main()
