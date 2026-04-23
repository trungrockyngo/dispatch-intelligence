# Dispatch Intelligence — MVP

> A learning dispatch engine for home services. Every booking makes the next one better.

## In One Sentence

A multi-model LLM router classifies each customer request, picks the right model, caches semantically, and learns from real outcomes via Direct Preference Optimization (DPO) — so dispatch quality **compounds over time** instead of staying flat.

## Why This Matters (For Non-Technical Readers)

Home-services apps today match customers to workers using simple rules: "closest available." This is why you get the wrong technician, wait too long, or pay for someone unqualified.

Our system is different in one specific way: **it learns**. Every completed job becomes a training example. Every 5-star rating and every cancellation feeds a policy trainer that updates routing decisions. In six months the system that launches today will route bookings measurably better — without writing new code.

## Why This Is Defensible

Competitors (Be's *Giúp Việc*, Điện Máy Xanh's *Tận Tâm*, US auto-repair apps like YourMechanic or RepairPal) operate as **directories** or **marketplaces**. They connect buyers and sellers. We operate as a **learning system**. The difference compounds: after 10,000 bookings they still match on distance × rating. We match on predicted outcome quality, which the data has taught us to recognise.

See [`docs/competitors.md`](docs/competitors.md) for the full teardown.

## Run It

```bash
uv sync                                     # install dependencies
uv run python -m src.main run-demo          # end-to-end pipeline, no API keys required
uv run pytest                               # verify the math (7 tests, <5 seconds)
```

Zero API keys needed for the demo — mock providers let you see the routing logic work. Set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`, then add `--real` to route to real models.

## The Three Files To Read, In Order

1. [`src/router.py`](src/router.py) — the gist of the entire project (≤150 lines)
2. [`src/rlhf/dpo_trainer.py`](src/rlhf/dpo_trainer.py) — the hardest problem (≤150 lines)
3. [`docs/hardest-problem.md`](docs/hardest-problem.md) — the math behind #2

## Full Tour

| Audience | Start here |
|---|---|
| Future-you (developer) | [`docs/gist.md`](docs/gist.md) → `src/router.py` → `src/rlhf/dpo_trainer.py` |
| Non-technical investor | [`docs/investor-brief.md`](docs/investor-brief.md) → [`docs/competitors.md`](docs/competitors.md) |
| ML researcher | [`docs/hardest-problem.md`](docs/hardest-problem.md) → [`tests/test_dpo_loss.py`](tests/test_dpo_loss.py) |

## Repository Map

```
dispatch-intelligence/
├── src/                  code that runs
│   ├── types.py          pydantic contracts shared everywhere
│   ├── providers.py      OpenAI + Anthropic + Mock (zero-key demo)
│   ├── cache.py          semantic cache (in-memory; Qdrant-ready)
│   ├── router.py         ⭐ THE GIST — read first
│   ├── ranker.py         heuristic + LightGBM ranker
│   ├── rlhf/
│   │   ├── dpo_trainer.py  ⭐ THE HARDEST PROBLEM — read second
│   │   └── evaluator.py    held-out preference alignment score
│   └── main.py           CLI entry
├── data/                 small synthetic seed data, checked in
├── notebooks/            demo notebooks (not logic)
├── tests/                correctness gates (DPO math verified here)
└── docs/                 the three explainers
```

---

*Built by Trung (Rocky) Ngo · Mechanic Maintenance Platform · 2026.*
