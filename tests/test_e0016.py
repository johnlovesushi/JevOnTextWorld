import math
import random
from types import SimpleNamespace

import pytest

from jevtw.config import GRPOConfig
from jevtw.envs import KeyChestEnv, TextWorldEnv
from jevtw.rewards import progress_potential, reward_to_go_advantages, shaped_return, step_rewards


def test_step_credit_and_absorbing_baseline():
    rewards = [[0.25, 1.25], [0.5], [0., 0., 0.]]
    result = reward_to_go_advantages(rewards)
    returns = [sum(row) for row in rewards]
    for i, row in enumerate(result):
        for t, a in enumerate(row):
            past = [sum(r[:t]) for r in rewards]
            assert a == pytest.approx(returns[i] - sum(returns)/3 - past[i] + sum(past)/3)
    assert result[2][2] == 0
    assert result[0][1] == pytest.approx(1.25 * 2/3)


def test_efficiency_respects_wins_and_no_suicide_incentive():
    cfg = GRPOConfig(dense_reward="plan", dense_coef=.5, turn_cost=.1, max_actions=30)
    def value(length, win):
        ep = SimpleNamespace(progress=[(0., 0.)] * length + [(1., 1.) if win else (.9, .9)],
                             length=length, won=win, z=int(win), bonus=None)
        assert sum(step_rewards(ep, cfg)) == pytest.approx(shaped_return(ep, cfg))
        return shaped_return(ep, cfg)
    assert value(8, True) > value(30, True) > value(1, False)
    assert value(1, False) == value(30, False)


def test_keychest_gradient_credit():
    # One Bernoulli logit per decision between the expert next command and waiting.
    # The derivative of log pi(a) at logit zero is +/- 0.5.
    rng = random.Random(17)
    diffs = []
    for _ in range(2000):
        rewards, scores = [], []
        for _ in range(4):
            env = KeyChestEnv()
            obs = env.reset(17)
            l0 = obs.plan_len
            phi = 0.
            row, grad = [], []
            for t in range(5):
                act = rng.randrange(2)
                target = "open " + env._state["key_in"]
                cmd = target if target in obs.commands else "take key" if "take key" in obs.commands else "open chest"
                obs = env.step(cmd if act else "wait")
                new = progress_potential(obs, l0)[1]
                row.append(.5 * (new - phi) + obs.won)
                grad.append(act - .5)
                phi = new
                if obs.done:
                    break
            rewards.append(row)
            scores.append(grad)
        step = reward_to_go_advantages(rewards)
        diffs.append(sum((a - row[0]) * g for row, grads in zip(step, scores) for a, g in zip(row, grads))/4)
    mean = sum(diffs)/len(diffs)
    se = math.sqrt(sum((d-mean)**2 for d in diffs)/(len(diffs)-1)/len(diffs))
    assert abs(mean) < 4*se


def test_textworld_oracle_trace(cooking_game):
    env = TextWorldEnv(cooking_game)
    try:
        obs = env.reset()
        l0 = obs.plan_len
        prev = (0., 0.)
        while not obs.done:
            obs = env.step(env._env.state["policy_commands"][0])
            phi = progress_potential(obs, l0)
            assert phi[0] >= prev[0] and phi[1] > prev[1]
            prev = phi
        assert obs.won and prev == (1., 1.)
    finally:
        env.close()


def test_textworld_progress_keeps_policy_inputs_and_freezes_on_loss(cooking_game):
    env = TextWorldEnv(cooking_game)
    legacy = TextWorldEnv(cooking_game, track_progress=False)
    try:
        obs, original = env.reset(), legacy.reset()
        initial = obs.plan_len
        for _ in range(initial + 1):
            assert (obs.text, obs.commands, obs.feedback) == (original.text, original.commands, original.feedback)
            if obs.done:
                assert not obs.won and progress_potential(obs, initial) == previous
                break
            previous = progress_potential(obs, initial)
            cmd = next((c for c in obs.commands if c.startswith("eat ") and c != "eat meal"),
                       env._env.state["policy_commands"][0])
            obs, original = env.step(cmd), legacy.step(cmd)
        else:
            pytest.fail("expected a premature eating loss")
    finally:
        env.close()
        legacy.close()


def test_model_selection_uses_e0015_ties_and_stop(tmp_path):
    import json
    from scripts.E0016_select import select

    rows = [{"split": "val", "batch": b, "win_rate": w} for b, w in [(0, 1.), (10, .7), (20, .7), (60, .5)]]
    for batch in (10, 20, 60):
        (tmp_path / "checkpoints" / f"batch{batch:04d}").mkdir(parents=True)
    log = tmp_path / "metrics.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert select(tmp_path).name == "batch0010"
    with log.open("a") as report:
        report.write(json.dumps({"split": "stop", "batch": 60}) + "\n")
    assert select(tmp_path).name == "batch0060"


@pytest.mark.parametrize("kl", [0.6, float("nan")], ids=["sustained-kl", "nonfinite"])
def test_guard_outcome_and_checkpoint(tmp_path, monkeypatch, kl):
    import json
    from jevtw import train
    from scripts.E0016_select import select

    monkeypatch.setattr(train.Trainer, "step", lambda self, groups: {"passes": [{"kl": kl}]})
    output = tmp_path / "guard"
    args = ["--smoke", "--guard-updates", "--batches", "3", "--out", str(output)]
    if math.isnan(kl):
        with pytest.raises(FloatingPointError):
            train.main(args)
        assert not (output / "checkpoints").exists()
        return
    train.main(args)
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [(row["batch"], row["split"]) for row in rows[-3:]] == [(3, "train"), (3, "val"), (3, "stop")]
    assert rows[-1]["max_pass_kl"] == kl
    assert select(output).name == "batch0003"
