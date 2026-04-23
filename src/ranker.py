"""
Candidate ranker.

Given a parsed Intent and a list of candidate technicians, return them
ordered by predicted outcome quality. Start heuristic (distance × rating
× skill match); graduate to LightGBM once we have real outcomes to train
on.

For non-technical readers: after the router understands what the customer
needs, we usually have 5–20 technicians who *could* do the job. This file
decides who goes first. The heuristic is a hand-tuned weighted recipe;
the LightGBM version learns the recipe from past jobs. The heuristic
never goes away — it is the baseline the ML models must beat.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Protocol

from src.types import Candidate, Intent


@dataclass
class TechFeatures:
    """Minimal feature set for a candidate. Expand freely."""

    tech_id: str
    rating: float = 4.0
    experience_jobs: int = 0
    distance_km: float = 5.0
    skill_match: float = 0.5
    brand_experience: float = 0.5
    decline_rate: float = 0.1


class Ranker(Protocol):
    def rank(self, intent: Intent, techs: list[TechFeatures]) -> list[Candidate]: ...


@dataclass
class HeuristicRanker:
    """
    Weighted-sum baseline. Ships in production from day one.

    Weights are tuned by hand — and stay tuned by hand until we have ~500
    labelled outcomes. This class is also the *baseline* the ML models
    must beat in A/B tests. Never delete it.
    """

    w_rating: float = 0.35
    w_distance: float = 0.25
    w_skill: float = 0.20
    w_brand: float = 0.10
    w_decline: float = 0.10

    def rank(self, intent: Intent, techs: list[TechFeatures]) -> list[Candidate]:
        scored = [(t, self._score(intent, t)) for t in techs]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            Candidate(
                tech_id=t.tech_id,
                score=round(s, 4),
                rationale=self._rationale(t, s),
            )
            for t, s in scored
        ]

    def _score(self, intent: Intent, t: TechFeatures) -> float:
        rating = t.rating / 5.0
        distance = math.exp(-t.distance_km / 5.0)
        reliability = 1.0 - min(t.decline_rate, 1.0)
        return (
            self.w_rating * rating
            + self.w_distance * distance
            + self.w_skill * t.skill_match
            + self.w_brand * t.brand_experience
            + self.w_decline * reliability
        )

    def _rationale(self, t: TechFeatures, score: float) -> str:
        return (
            f"rating={t.rating:.1f}, dist={t.distance_km:.1f}km, "
            f"skill={t.skill_match:.2f}, brand={t.brand_experience:.2f}, "
            f"final={score:.3f}"
        )


@dataclass
class LightGBMRanker:
    """
    Gradient-boosted outcome-predictor.

    Train on (intent, tech, outcome) tuples. The model learns the
    non-linear feature interactions that a weighted sum cannot express.
    MVP stubs `train()`; the notebook walks the full training.
    """

    model: Optional[object] = None
    feature_names: list[str] = field(default_factory=lambda: [
        "rating", "experience_jobs", "distance_km",
        "skill_match", "brand_experience", "decline_rate",
    ])

    def rank(self, intent: Intent, techs: list[TechFeatures]) -> list[Candidate]:
        if self.model is None:
            return HeuristicRanker().rank(intent, techs)
        import numpy as np

        X = np.array([
            [t.rating, t.experience_jobs, t.distance_km,
             t.skill_match, t.brand_experience, t.decline_rate]
            for t in techs
        ])
        preds = self.model.predict(X)  # type: ignore[attr-defined]
        scored = sorted(zip(techs, preds), key=lambda x: x[1], reverse=True)
        return [
            Candidate(tech_id=t.tech_id, score=float(p),
                      rationale=f"lgbm_pred={float(p):.3f}")
            for t, p in scored
        ]

    def train(self, X, y, groups) -> None:
        import lightgbm as lgb

        dataset = lgb.Dataset(X, label=y, group=groups)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [5, 10],
            "learning_rate": 0.05,
            "num_leaves": 31,
            "verbose": -1,
        }
        self.model = lgb.train(params, dataset, num_boost_round=200)
