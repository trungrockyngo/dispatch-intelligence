# The Gist

A multi-model LLM router classifies request complexity, routes to the appropriate model with fallback, caches semantically, and feeds production outcomes into a preference-based policy trainer (DPO) to continuously improve routing decisions.

That is the whole project in one sentence. The rest of this repository is implementation detail.

## The Two Files That Contain The Whole Project

1. [`src/router.py`](../src/router.py) — the decision loop. Everything bolts onto this.
2. [`src/rlhf/dpo_trainer.py`](../src/rlhf/dpo_trainer.py) — the learning loop. The reason quality compounds.

## The 5-Step Path A Request Takes

1. Arrives at `MultiModelRouter.route()` as a `Request`.
2. Checked against the `SemanticCache` — hit returns immediately (zero model cost).
3. `_classify_complexity` assigns a 0–1 score from keywords + length.
4. The score picks a provider role (`simple`/`complex`/`fallback`).
5. Provider call; response stored in cache; returned.

## The 5-Step Path A Training Example Takes

1. A job completes in production → `Outcome` logged (rating, completion, retention).
2. Outcomes for similar requests are contrasted into `PreferencePair` (better vs worse).
3. `DPOTrainer` consumes pairs; the loss function gradients update the policy.
4. `evaluator.evaluate()` scores the new policy on held-out pairs (should be 0.65+).
5. If alignment improves, swap the policy into production. Otherwise, rollback.

## Why These Particular Choices

- **Multi-model, not single-model.** Using only GPT-4o wastes $0.004/call on trivial requests. Using only GPT-4o-mini mis-classifies complex ones. Routing is the cheapest form of cost optimisation.
- **Semantic cache, not exact-match cache.** Customers phrase the same problem many ways. Exact-match hit rate is ~5%. Semantic hit rate (95% similarity) reaches 40%+ at stable traffic.
- **DPO, not PPO or SFT.** PPO requires a separate reward model + rollout buffer + reference policy — three places to get wrong. SFT does not learn from negatives. DPO is the minimum viable modern RLHF recipe.
- **Heuristic ranker alongside ML ranker.** The heuristic is the baseline every ML model must beat in A/B tests. Without it, we cannot tell if the ML is helping or hurting.

## Maintainability Gates (Revisit In 6–12 Months)

- `README.md` still fits in one screen.
- `src/router.py` still reads top-to-bottom without jumping.
- `tests/test_dpo_loss.py` still passes on the first run.
- No file in `src/` exceeds 200 lines.
- `python -m src.main run-demo` still runs in under 60 seconds with no API keys.

If any of these fail, refactor before adding more features.
