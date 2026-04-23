"""
Direct Preference Optimization (DPO) trainer.

The hardest problem in this project. Read this file third, after types.py
and router.py. The full math derivation is in docs/hardest-problem.md.

Core insight: instead of training a reward model and then running PPO,
directly optimize the policy to prefer 'chosen' responses over 'rejected'
responses while staying close to a reference policy via implicit KL
regularization.

For non-technical readers: DPO is how we teach the system "this answer
was better than that answer" using actual production outcomes (5-star
job vs 2-star job). It is fundamentally different from fine-tuning on
labels, and it is what lets quality compound over time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from src.types import PreferencePair


@dataclass
class DPOConfig:
    """Training hyperparameters. Defaults match the original DPO paper."""

    beta: float = 0.1
    learning_rate: float = 5e-6
    max_seq_length: int = 512
    gradient_clip: float = 1.0


class DPOTrainer:
    """
    Train a language-model policy directly from preference pairs.

    Given (prompt, chosen, rejected) triples, make the policy prefer
    `chosen` over `rejected`, while a frozen reference model stops the
    policy drifting too far from its starting point.
    """

    def __init__(
        self,
        policy_model,
        reference_model,
        tokenizer,
        config: Optional[DPOConfig] = None,
    ):
        self.policy = policy_model
        self.reference = reference_model
        if self.reference is not None:
            self.reference.requires_grad_(False)
        self.tokenizer = tokenizer
        self.config = config or DPOConfig()
        if tokenizer is not None and tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    def dpo_loss(
        self,
        policy_logp_chosen: torch.Tensor,
        policy_logp_rejected: torch.Tensor,
        reference_logp_chosen: torch.Tensor,
        reference_logp_rejected: torch.Tensor,
    ) -> torch.Tensor:
        """
        DPO loss from Rafailov et al. 2023, equation 7.

        Intuition in three lines:
          - We want policy to give *higher* log-prob to chosen than to rejected.
          - The reference model is an anchor preventing runaway drift.
          - beta controls how tightly we must stay near the reference.

        The minus-logsigmoid form is the Bradley-Terry preference likelihood.
        """
        chosen_logratio = policy_logp_chosen - reference_logp_chosen
        rejected_logratio = policy_logp_rejected - reference_logp_rejected

        chosen_rewards = self.config.beta * chosen_logratio
        rejected_rewards = self.config.beta * rejected_logratio

        loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
        return loss

    def train_step(self, batch: list[PreferencePair]) -> dict:
        chosen_inputs = self._tokenize([p.prompt + p.chosen for p in batch])
        rejected_inputs = self._tokenize([p.prompt + p.rejected for p in batch])

        policy_lp_c = self._sequence_logp(self.policy, chosen_inputs)
        policy_lp_r = self._sequence_logp(self.policy, rejected_inputs)

        with torch.no_grad():
            ref_lp_c = self._sequence_logp(self.reference, chosen_inputs)
            ref_lp_r = self._sequence_logp(self.reference, rejected_inputs)

        loss = self.dpo_loss(policy_lp_c, policy_lp_r, ref_lp_c, ref_lp_r)
        return {
            "loss": loss,
            "chosen_reward": (policy_lp_c - ref_lp_c).mean().detach(),
            "rejected_reward": (policy_lp_r - ref_lp_r).mean().detach(),
            "accuracy": (policy_lp_c > policy_lp_r).float().mean().detach(),
        }

    def _tokenize(self, texts: list[str]):
        return self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_seq_length,
        )

    def _sequence_logp(self, model, inputs) -> torch.Tensor:
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        shift_mask = attention_mask[..., 1:].contiguous().float()

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_logp = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
        token_logp = token_logp * shift_mask
        return token_logp.sum(dim=-1)
