"""policy.gradient_checkpointing (E0017): h = 24 ran out of GPU memory in the GRPO update on 4 x L40S (the decoder
activations of one ~9 K-token decision did not fit in 44 GB). With the option on, the forwards that build a graph
recompute the decoder layers in the backward pass. Values, gradients and updates must not change; rollouts (no
gradients, KV cache) must not see it; the model stays in eval mode."""
import copy

import pytest
import torch
import torch.utils.checkpoint

from jevtw.config import GRPOConfig, PolicyConfig
from jevtw.envs import KeyChestEnv
from jevtw.policy import LMPolicy, _checkpoint_layers
from jevtw.rollout import collect_group
from jevtw.sft import SFTTrainer
from jevtw.testing import tiny_model
from jevtw.trainer import Trainer

from test_policy_trainer import ENDINGS, _manual_decision


def _pair(tokenizer, policy_cfg, seed=0, **kw):
    off = LMPolicy(tiny_model(seed=seed), tokenizer, PolicyConfig(**{**policy_cfg.__dict__, **kw}))
    on = LMPolicy(tiny_model(seed=seed), tokenizer,
                  PolicyConfig(**{**policy_cfg.__dict__, **kw, "gradient_checkpointing": True}))
    return off, on


def _count_checkpoints(monkeypatch) -> list[int]:
    calls, original = [], torch.utils.checkpoint.checkpoint

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", spy)
    return calls


def _grads(policy, d, verbal=False):
    params = [w for w in policy.model.parameters() if w.requires_grad]
    policy.model.zero_grad(set_to_none=True)
    if verbal:
        r_lp, scores, s, conf = policy.verbal_forward(policy.model, d, True, [d.action])
        out = r_lp.sum() + torch.log_softmax(scores, 0)[d.action] + s[d.action] + conf[0].logsumexp(0)
    else:
        lp, scores, s = policy.decision_forward(policy.model, d, forecast=True)
        out = lp.sum() + torch.log_softmax(scores, 0)[d.action] + s[d.action]
    out.backward()
    return out.detach(), torch.cat([w.grad.flatten() for w in params if w.grad is not None])


@pytest.mark.parametrize("verbal", [False, True])
@pytest.mark.parametrize("ending", ENDINGS)
def test_same_values_and_gradients(tokenizer, policy_cfg, ending, verbal, monkeypatch):
    kw = {"confidence_mode": "verbal", "verbal_prompt": "\nConf:"} if verbal else {}
    off, on = _pair(tokenizer, policy_cfg, **kw)
    d = _manual_decision(off, ending)
    v_off, g_off = _grads(off, d, verbal)
    calls = _count_checkpoints(monkeypatch)
    v_on, g_on = _grads(on, d, verbal)
    assert len(calls) == len(_checkpoint_layers(on.model)) > 0           # every decoder layer, once
    assert v_on.item() == pytest.approx(v_off.item(), abs=1e-6)
    assert g_off.norm() > 0 and (g_on - g_off).norm() / g_off.norm() < 1e-6
    # The layers' flags are restored: the model is back in the state it was in.
    assert all(not m.training and not m.gradient_checkpointing for m in _checkpoint_layers(on.model))


def test_no_checkpointing_without_gradients_and_rollouts_unchanged(tokenizer, policy_cfg, monkeypatch):
    off, on = _pair(tokenizer, policy_cfg)
    calls = _count_checkpoints(monkeypatch)
    g_off = collect_group(off, KeyChestEnv, "keychest-0", 0, [0, 1, 2, 3], 3)
    g_on = collect_group(on, KeyChestEnv, "keychest-0", 0, [0, 1, 2, 3], 3)
    assert calls == []                                                   # cached sampling and no_grad scoring
    for a, b in zip(g_off, g_on):
        assert [d.command for d in a.decisions] == [d.command for d in b.decisions]
        assert [d.behavior_logps for d in a.decisions] == [d.behavior_logps for d in b.decisions]
    with torch.no_grad():
        on.decision_forward(on.model, _manual_decision(on, "answer"), forecast=True)
    assert calls == []


def test_grpo_step_is_unchanged(tokenizer, policy_cfg):
    off, on = _pair(tokenizer, policy_cfg, seed=2)
    groups = [collect_group(off, KeyChestEnv, f"keychest-{g}", g, list(range(100 * g, 100 * g + 4)), 3)
              for g in range(2)]
    cfg = GRPOConfig(lam=0.5, alpha=0.1, beta=0.05, learning_rate=1e-3)
    m_off = Trainer(off, cfg, copy.deepcopy(off.model)).step(copy.deepcopy(groups))
    m_on = Trainer(on, cfg, copy.deepcopy(on.model)).step(copy.deepcopy(groups))
    for a, b in zip(m_off["passes"], m_on["passes"]):
        for k in ("loss", "kl", "grad_norm"):
            assert b[k] == pytest.approx(a[k], rel=1e-5, abs=1e-7), k
    for (k, a), b in zip(off.model.state_dict().items(), on.model.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6), k


def test_sft_step_is_unchanged(tokenizer, policy_cfg):
    off, on = _pair(tokenizer, policy_cfg, seed=3)
    decisions = [_manual_decision(off, e, action=j) for j, e in enumerate(ENDINGS)]
    s_off = SFTTrainer(off, lr=1e-3, weight_decay=0.0, grad_clip=1.0, total_steps=2, warmup_frac=0.0).step(decisions)
    s_on = SFTTrainer(on, lr=1e-3, weight_decay=0.0, grad_clip=1.0, total_steps=2, warmup_frac=0.0).step(decisions)
    assert s_on["loss_sum"] == pytest.approx(s_off["loss_sum"], rel=1e-6)
    assert s_on["grad_norm"] == pytest.approx(s_off["grad_norm"], rel=1e-5)
    for (k, a), b in zip(off.model.state_dict().items(), on.model.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6), k


def test_model_without_checkpointable_layers_is_rejected(tokenizer, policy_cfg):
    class Plain(torch.nn.Module):
        base_model = property(lambda self: self)

        def forward(self, input_ids=None, past_key_values=None):
            pass

        eos = None

    model = Plain()
    model.lin = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        LMPolicy(model, tokenizer, PolicyConfig(**{**policy_cfg.__dict__, "gradient_checkpointing": True}))
