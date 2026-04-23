"""
Evaluate a trained policy on held-out preference pairs.

Accuracy = fraction of pairs where the policy assigns higher total
log-probability to chosen than to rejected. A policy at 0.5 is guessing;
a well-trained policy should be 0.65–0.80 on in-domain dispatch data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from src.engine.rlhf.dpo_trainer import DPOTrainer
from src.engine.types import PreferencePair


@dataclass
class AlignmentScore:
    """One-number summary of how aligned the policy is with preferences."""

    accuracy: float
    mean_margin: float
    num_pairs: int


def evaluate(
    trainer: DPOTrainer,
    pairs: Iterable[PreferencePair],
    batch_size: int = 8,
) -> AlignmentScore:
    pairs = list(pairs)
    if not pairs:
        return AlignmentScore(accuracy=0.0, mean_margin=0.0, num_pairs=0)

    correct = 0
    margin_sum = 0.0
    trainer.policy.eval()
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            chosen = trainer._tokenize([p.prompt + p.chosen for p in batch])
            rejected = trainer._tokenize([p.prompt + p.rejected for p in batch])
            lp_c = trainer._sequence_logp(trainer.policy, chosen)
            lp_r = trainer._sequence_logp(trainer.policy, rejected)
            for m in (lp_c - lp_r).cpu().tolist():
                margin_sum += m
                if m > 0:
                    correct += 1
    return AlignmentScore(
        accuracy=correct / len(pairs),
        mean_margin=margin_sum / len(pairs),
        num_pairs=len(pairs),
    )
