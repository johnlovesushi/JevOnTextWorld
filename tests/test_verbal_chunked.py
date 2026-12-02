"""E0017 g5-h24 (job 8311591) ran out of GPU memory in the batch-0 evaluation: the rollout's `verbal_forward` folds
the prefix (~9 K tokens at h = 24) and the whole tree of K options x 101 confidence answers (~12 K tokens) into one
sequence with a (total x total) attention mask, and attention needed 15 GiB at once. Without gradients and above
VERBAL_FOLD_TOKENS the tree is now scored in chunks against a KV cache of the prefix. The numbers must be those of
the fold; training (gradients, one branch) keeps the fold."""
import pytest
import torch

from jevtw.envs import KeyChestEnv
from jevtw.policy import LMPolicy
from jevtw.rollout import collect_group
from jevtw.testing import tiny_model

from test_policy_trainer import ENDINGS, _manual_decision
from test_t0008 import _verbal_cfg, flat_model, ref_conf


def _spy_masks(monkeypatch, model):
    """Records the (query, key) shape of every 4D attention mask passed to the backbone."""
    shapes, forward = [], model.base_model.forward

    def spy(*args, **kwargs):
        mask = kwargs.get("attention_mask")
        if mask is not None and mask.dim() == 4:
            shapes.append(tuple(mask.shape[-2:]))
        return forward(*args, **kwargs)

    monkeypatch.setattr(model.base_model, "forward", spy)
    return shapes


def _mode(monkeypatch, chunked: bool, chunk_tokens: int = 60):
    monkeypatch.setattr(LMPolicy, "VERBAL_FOLD_TOKENS", 0 if chunked else 10 ** 9)
    monkeypatch.setattr(LMPolicy, "VERBAL_CHUNK_TOKENS", chunk_tokens)


@pytest.mark.parametrize("bins", [11, 101])
@pytest.mark.parametrize("forecast", [False, True])
@pytest.mark.parametrize("ending", ENDINGS)
def test_chunked_matches_fold(tokenizer, policy_cfg, monkeypatch, ending, forecast, bins):
    model = tiny_model(seed=4)
    policy = LMPolicy(model, tokenizer, _verbal_cfg(policy_cfg, confidence_bins=bins))
    d = _manual_decision(policy, ending, n_options=12, action=10)
    shapes = _spy_masks(monkeypatch, model)
    with torch.no_grad():
        _mode(monkeypatch, chunked=False)
        fold = policy.verbal_forward(model, d, forecast, range(12))          # all K branches, as in `decide`
        (total, _), = shapes
        shapes.clear()
        _mode(monkeypatch, chunked=True)
        chunked = policy.verbal_forward(model, d, forecast, range(12))
    p = len(d.action_context_ids) - 1
    assert len(shapes) > 2                                                   # several chunks on the prefix cache
    assert all(k == p + q and q < total for q, k in shapes)                  # never the (total x total) fold mask
    assert sum(q for q, _ in shapes) == total - p                            # every tree token exactly once
    for a, b, name in zip(fold, chunked, ("reasoning", "scores", "s", "conf")):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(b, a, atol=2e-5, rtol=1e-5, msg=lambda m, name=name: f"{name}: {m}")
    for j in (10, 3):                                                        # and the naive reference
        torch.testing.assert_close(chunked[3][j], ref_conf(policy, model, d, j), atol=2e-5, rtol=1e-5)


def test_one_unit_larger_than_a_chunk(tokenizer, policy_cfg, monkeypatch):
    """A unit (an option with its whole answer tree) is never split, even when it alone exceeds the chunk size."""
    model = tiny_model(seed=5)
    policy = LMPolicy(model, tokenizer, _verbal_cfg(policy_cfg, confidence_bins=101))
    d = _manual_decision(policy, "eos", n_options=12, action=2)
    with torch.no_grad():
        _mode(monkeypatch, chunked=False)
        fold = policy.verbal_forward(model, d, True, range(12))
        _mode(monkeypatch, chunked=True, chunk_tokens=1)
        shapes = _spy_masks(monkeypatch, model)
        chunked = policy.verbal_forward(model, d, True, range(12))
    assert len(shapes) == 12                                                  # one chunk per option
    torch.testing.assert_close(chunked[3], fold[3], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(chunked[1], fold[1], atol=2e-5, rtol=1e-5)


def test_training_keeps_the_fold(tokenizer, policy_cfg, monkeypatch):
    """With gradients (training: one branch) the fold is used whatever the size; the result is unchanged."""
    model = tiny_model(seed=6)
    policy = LMPolicy(model, tokenizer, _verbal_cfg(policy_cfg, confidence_bins=101))
    d = _manual_decision(policy, "answer", n_options=12, action=7)

    def grads():
        model.zero_grad(set_to_none=True)
        logps, s, log_pc = policy.score_with_confidence(d, forecast=True)
        (logps.sum() + s + log_pc[30]).backward()
        return torch.cat([w.grad.flatten() for w in model.parameters() if w.grad is not None])

    _mode(monkeypatch, chunked=False)
    g_fold = grads()
    _mode(monkeypatch, chunked=True)
    called = []
    monkeypatch.setattr(LMPolicy, "_verbal_hidden_chunked", lambda *a, **k: called.append(1))
    g_chunked = grads()
    assert called == []
    torch.testing.assert_close(g_chunked, g_fold, atol=0, rtol=0)


def test_rollout_unchanged(tokenizer, policy_cfg, monkeypatch):
    """`decide` (rollout) samples the same actions and confidence bins with the same log-probabilities."""
    def run(chunked):
        _mode(monkeypatch, chunked=chunked)
        policy = LMPolicy(flat_model(seed=2), tokenizer, _verbal_cfg(policy_cfg, confidence_bins=101))
        return collect_group(policy, KeyChestEnv, "keychest-1", 1, [100, 101, 102, 103], 3)

    fold, chunked = run(False), run(True)
    for a, b in zip(fold, chunked):
        assert [d.command for d in a.decisions] == [d.command for d in b.decisions]
        assert [d.conf_bin for d in a.decisions] == [d.conf_bin for d in b.decisions]
        for da, db in zip(a.decisions, b.decisions):
            assert db.behavior_logps == pytest.approx(da.behavior_logps, abs=1e-5)
            assert db.conf_logps == pytest.approx(da.conf_logps, abs=1e-5)
