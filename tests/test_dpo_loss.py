"""
DPO loss math verification. Do not skip these.

If these pass, the loss function is correct. If the loss function is
correct, the rest is just training infrastructure. These four tests are
the single most important correctness gate in the project.
"""
from __future__ import annotations

import math

import torch

from src.engine.rlhf.dpo_trainer import DPOConfig, DPOTrainer


def _trainer(beta: float = 0.1) -> DPOTrainer:
    t = DPOTrainer.__new__(DPOTrainer)
    t.config = DPOConfig(beta=beta)
    return t


def test_loss_decreases_when_policy_prefers_chosen():
    t = _trainer()
    loss_prefers_chosen = t.dpo_loss(
        policy_logp_chosen=torch.tensor([0.0]),
        policy_logp_rejected=torch.tensor([-2.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )
    loss_indifferent = t.dpo_loss(
        policy_logp_chosen=torch.tensor([-1.0]),
        policy_logp_rejected=torch.tensor([-1.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )
    assert loss_prefers_chosen < loss_indifferent


def test_swapping_chosen_and_rejected_increases_loss():
    t = _trainer()
    normal = t.dpo_loss(
        policy_logp_chosen=torch.tensor([0.0]),
        policy_logp_rejected=torch.tensor([-2.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )
    swapped = t.dpo_loss(
        policy_logp_chosen=torch.tensor([-2.0]),
        policy_logp_rejected=torch.tensor([0.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )
    assert swapped > normal


def test_indifferent_policy_yields_log2_loss():
    t = _trainer()
    loss = t.dpo_loss(
        policy_logp_chosen=torch.tensor([0.0]),
        policy_logp_rejected=torch.tensor([0.0]),
        reference_logp_chosen=torch.tensor([0.0]),
        reference_logp_rejected=torch.tensor([0.0]),
    )
    assert abs(loss.item() - math.log(2)) < 1e-6


def test_beta_scales_gradient_but_not_sign():
    args = dict(
        policy_logp_chosen=torch.tensor([0.0]),
        policy_logp_rejected=torch.tensor([-2.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )
    l_small = _trainer(beta=0.1).dpo_loss(**args)
    l_large = _trainer(beta=0.5).dpo_loss(**args)
    assert l_large < l_small
    assert l_small > 0 and l_large > 0
