"""Episode returns and group-relative advantages, eqs. (6)-(7)."""
from __future__ import annotations

import math
from typing import Sequence


def brier_bonus(forecasts: Sequence[float], z: int) -> float:
    """b_i = 1 - (1/T_i) sum_t (p_t - z)^2, in [0, 1]. One forecast per decision of the episode."""
    if z not in (0, 1):
        raise ValueError(f"z must be 0 or 1, got {z}")
    if not forecasts:
        raise ValueError("an episode needs at least one decision")
    for p in forecasts:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"forecast {p} is not a probability")
    return 1.0 - sum((p - z) ** 2 for p in forecasts) / len(forecasts)


def episode_return(z: int, b: float, lam: float) -> float:
    """R_i = z_i + lam * b_i. With 0 <= lam < 1 and b in [0, 1], every win (R >= 1) beats every loss (R <= lam)."""
    if not 0.0 <= lam < 1.0:
        raise ValueError(f"lam must satisfy 0 <= lam < 1, got {lam}")
    return float(z) + lam * b


def group_advantages(returns: Sequence[float], delta: float = 1e-8, norm: str = "std") -> list[float]:
    """A_i = (R_i - mean R) / (sd(R) + delta) over one game's G rollouts (norm "std", eq. 7; sd is the population
    sd, ddof = 0), or A_i = R_i - mean R (norm "mean").

    A group whose returns are all equal gets zero advantages."""
    if len(returns) < 2:
        raise ValueError("need at least two rollouts per group")
    if norm in {"mean", "std"} and all(r == returns[0] for r in returns):
        return [0.] * len(returns)
    mean = sum(returns) / len(returns)
    if norm == "mean":
        return [r - mean for r in returns]
    if norm != "std":
        raise ValueError(f"unknown advantage normalisation {norm!r}")
    sd = math.sqrt(sum((r - mean) ** 2 for r in returns) / len(returns))
    return [(r - mean) / (sd + delta) for r in returns]


def score(c: float, z: int) -> float:
    """S(c, z) = 1 - (c - z)^2, the per-decision term of b_i (E0012 section 2.3)."""
    return 1.0 - (c - z) ** 2


def bin_values(m: int) -> list[float]:
    """v_m = m / (M - 1), m = 0 .. M - 1: the values of the verbal confidence answers."""
    return [i / (m - 1) for i in range(m)]


def decoupled_conf_advantage(conf_logps: Sequence[float], conf_bin: int, z: int) -> float:
    """A^c_t = S(v_{m_t}, z) - sum_m pi^c_old(m) S(v_m, z) (E0012 eq. 2.5b). `conf_logps` = log pi^c_old over the M
    bins (normalised), `conf_bin` = m_t. The baseline is the expected score under pi^c_old given the outcome z;
    it does not depend on m_t, so the estimator stays unbiased (m_t does not influence z)."""
    values = bin_values(len(conf_logps))
    baseline = sum(math.exp(lp) * score(v, z) for lp, v in zip(conf_logps, values))
    return score(values[conf_bin], z) - baseline


def progress_potential(obs, initial_plan_len: int) -> tuple[float, float]:
    """Normalized score and remaining-command progress at a state."""
    if initial_plan_len <= 0 or obs.max_score <= 0:
        raise ValueError("progress needs positive initial plan length and max score")
    return obs.score / obs.max_score, max(-1., min(1., 1. - obs.plan_len / initial_plan_len))


def step_rewards(ep, cfg) -> list[float]:
    """Potential differences, optional horizon-normalized time cost, and terminal outcome."""
    rewards = [-cfg.turn_cost / cfg.max_actions] * ep.length
    if cfg.dense_coef and cfg.dense_reward != "none":
        index = ("score", "plan").index(cfg.dense_reward)
        if len(ep.progress) != ep.length + 1:
            raise ValueError("missing progress states")
        for t, (before, after) in enumerate(zip(ep.progress, ep.progress[1:])):
            rewards[t] += cfg.dense_coef * (after[index] - before[index])
    rewards[-1] += episode_return(ep.z, ep.bonus or 0., cfg.lam)
    if not ep.won:
        rewards[-1] -= cfg.turn_cost * (1 - ep.length / cfg.max_actions)
    return rewards


def shaped_return(ep, cfg) -> float:
    base = episode_return(ep.z, ep.bonus or 0., cfg.lam)
    if cfg.dense_coef and cfg.dense_reward != "none":
        index = ("score", "plan").index(cfg.dense_reward)
        base += cfg.dense_coef * (ep.progress[-1][index] - ep.progress[0][index])
    return base - cfg.turn_cost * (ep.length / cfg.max_actions if ep.won else 1.)


def reward_to_go_advantages(rewards, norm="mean", delta=1e-8):
    """Center future returns across the original group, padding completed trajectories with zero."""
    future = []
    for row in rewards:
        tail = []
        total = 0.
        for reward in reversed(row):
            total += reward
            tail.append(total)
        future.append(tail[::-1])
    advantages = [[] for row in rewards]
    for t in range(max(map(len, future))):
        column = [row[t] if t < len(row) else 0. for row in future]
        centered = group_advantages(column, delta, norm)
        for i, row in enumerate(future):
            if t < len(row):
                advantages[i].append(centered[i])
    return advantages


def progress_metrics(episodes):
    """Reward event spacing uses pooled action counts. An empty denominator is reported as null."""
    actions = sum(ep.length for ep in episodes)
    wins = [ep for ep in episodes if ep.won]
    out = {"timeout_rate": sum(not ep.finished for ep in episodes) / len(episodes),
           "mean_winning_turns": sum(ep.length for ep in wins) / len(wins) if wins else None,
           "steps_per_reward_sparse": actions / len(wins) if wins else None}
    if not all(ep.progress for ep in episodes):
        return out
    for i, name in enumerate(("score", "plan")):
        events = 0
        for ep in episodes:
            if ep.won and ep.progress[-1] != (1., 1.):
                raise ValueError(f"{ep.game}: winning episode has incomplete progress")
            for t, (before, after) in enumerate(zip(ep.progress, ep.progress[1:])):
                events += (after[i] != before[i] or (ep.won and t == ep.length - 1))
        out[f"steps_per_reward_{name}"] = actions / events if events else None
        for suffix, subset in [("", episodes), ("_win", wins), ("_loss", [ep for ep in episodes if not ep.won])]:
            out[f"progress_{name}{suffix}"] = sum(ep.progress[-1][i] for ep in subset) / len(subset) if subset else None
    return out


def unequal_returns(group):
    """Coverage indicators for the E0016 sparse, score and planner returns on one game."""
    return {"sparse": len({ep.won for ep in group}) > 1,
            **{name: len({ep.won + 0.5 * ep.progress[-1][i] for ep in group}) > 1
               for i, name in enumerate(("score", "plan"))}}
