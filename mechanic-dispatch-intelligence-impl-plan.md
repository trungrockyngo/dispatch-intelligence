# MVP REVISION — Read This First

> **Purpose of this section:** The 16-week plan below is the aspirational production build. Before touching any of that, execute the MVP defined here. When revisiting this code in 6-12 months, you must instantly understand (a) what it does (the gist), (b) what was actually hard about it (the hardest problem). Everything else is secondary.

---

## The Gist (One Paragraph — Memorize This)

**A multi-model LLM router classifies request complexity, routes to the appropriate model with fallback, caches semantically, and feeds production outcomes into a preference-based policy trainer (DPO) to continuously improve routing decisions.** That is the whole project in one sentence. Everything else is implementation detail.

## The Hardest Problem (The Piece That Is Genuinely Difficult)

**Implementing Direct Preference Optimization (DPO) correctly from production feedback signals without a separate reward model.** This is where 70% of the learning happens. The router and cache are engineering; the DPO trainer is the AI-engineering piece that proves you understand modern LLM post-training.

---

## MVP Scope (1-2 Weeks Solo, Not 16 Weeks)

Forget production. Forget the marketplace. Forget Kafka, Terraform, and multi-region. The MVP proves:

1. Multi-model routing works end-to-end with real API calls
2. Semantic caching reduces cost measurably
3. DPO training loop runs on synthetic preference pairs
4. When revisited later, the code tells you what it does in 5 minutes

**If it takes more than 2 weeks, you are overbuilding.** The 16-week production plan below is where that complexity lives.

---

## MVP Repository Structure

```
dispatch-intelligence-mvp/
├── README.md                         # 200 words max, explains the goal + how to run
├── pyproject.toml                    # Poetry or uv, minimal deps
├── src/
│   ├── __init__.py
│   ├── types.py                      # Pydantic models: Request, Intent, Candidate, Outcome
│   ├── router.py                     # THE GIST: multi-model routing
│   ├── cache.py                      # Semantic cache (Qdrant or simple FAISS)
│   ├── ranker.py                     # Candidate ranking (heuristic → LightGBM)
│   ├── rlhf/
│   │   ├── __init__.py
│   │   ├── dpo_trainer.py            # THE HARDEST PROBLEM
│   │   └── evaluator.py              # Policy evaluation on held-out preferences
│   └── main.py                       # CLI entry: `python -m src.main run-demo`
├── data/
│   ├── synthetic_requests.jsonl      # 500-1000 synthetic booking descriptions
│   └── preferences.jsonl             # Preference pairs for DPO training
├── notebooks/
│   ├── 01_router_demo.ipynb          # End-to-end routing demo
│   ├── 02_ranker_training.ipynb      # LightGBM ranker training
│   └── 03_dpo_training.ipynb         # DPO training walkthrough
├── tests/
│   ├── test_router.py
│   ├── test_cache.py
│   └── test_dpo_loss.py              # Critical: verify DPO loss math
└── docs/
    ├── gist.md                       # The one-paragraph explanation (above)
    └── hardest-problem.md            # Deep dive on DPO implementation
```

---

## MVP 10-Day Plan (Realistic Solo Execution)

| Day | Task | Output |
|---|---|---|
| Day 1 | Set up project skeleton, Pydantic types, README draft | Compiles, `python -m src.main --help` works |
| Day 2 | Implement router.py with 2 providers (OpenAI + Anthropic), fallback chain | Unit tests pass; demo notebook routes 5 requests |
| Day 3 | Implement cache.py with Qdrant local or FAISS in-memory | Cache hit rate measured on synthetic traffic |
| Day 4 | Generate synthetic request dataset (500-1000 examples) | `data/synthetic_requests.jsonl` with labeled intents |
| Day 5 | Implement heuristic ranker → LightGBM ranker | Ranker outperforms random on synthetic eval |
| Day 6 | Generate synthetic preference pairs | `data/preferences.jsonl` with 500+ preference pairs |
| Day 7 | Implement DPO loss function, verify math with unit test | `test_dpo_loss.py` passes |
| Day 8 | Build DPO training loop on small base model (GPT-2 or Llama 3.1 1B) | Training runs, loss decreases |
| Day 9 | Evaluate DPO policy on held-out preferences | Evaluator reports preference alignment score |
| Day 10 | Polish README, write gist.md + hardest-problem.md, verify everything runs | `make demo` runs full pipeline end-to-end |

---

## The Gist — Code Skeleton (For Future-You To Recognize Immediately)

Place this in `src/router.py`. Future-you reads this file first.

```python
"""
Multi-model LLM router: the gist of this entire project.

Input: user request (free-text description + metadata).
Output: routed LLM response with model used, latency, cost logged.

Why this exists: different request complexities deserve different models.
Simple requests waste money on GPT-4o; complex requests fail on GPT-4o-mini.
Router picks the right model, caches semantically, falls back on failure.
"""

from typing import Protocol, Optional
from dataclasses import dataclass
from src.types import Request, Response, Complexity
from src.cache import SemanticCache


class LLMProvider(Protocol):
    """All providers implement this. Keep it minimal."""
    async def complete(self, prompt: str, timeout_ms: int) -> Response: ...


@dataclass
class RouterConfig:
    complexity_threshold_simple: float = 0.3
    complexity_threshold_complex: float = 0.7
    cache_similarity_threshold: float = 0.95
    timeout_ms_default: int = 3000


class MultiModelRouter:
    """
    The core routing logic. Read this class top-to-bottom to understand
    the whole project.
    """

    def __init__(
        self,
        providers: dict[str, LLMProvider],
        cache: SemanticCache,
        config: RouterConfig,
    ):
        self.providers = providers  # {"simple": gpt-4o-mini, "complex": gpt-4o, "fallback": claude-haiku}
        self.cache = cache
        self.config = config

    async def route(self, request: Request) -> Response:
        # 1. Semantic cache lookup
        cached = await self.cache.lookup(request.text, threshold=self.config.cache_similarity_threshold)
        if cached is not None:
            return cached.with_cache_hit()

        # 2. Classify complexity (cheap local model or heuristic)
        complexity = self._classify_complexity(request)

        # 3. Select primary provider
        primary_key = self._select_provider_key(complexity)
        primary = self.providers[primary_key]

        # 4. Execute with fallback
        try:
            response = await primary.complete(
                prompt=self._build_prompt(request),
                timeout_ms=self.config.timeout_ms_default,
            )
        except (TimeoutError, RateLimitError, ProviderError) as e:
            response = await self.providers["fallback"].complete(
                prompt=self._build_prompt(request),
                timeout_ms=self.config.timeout_ms_default,
            )
            response.fallback_reason = str(e)

        # 5. Cache for future
        await self.cache.store(request.text, response)
        return response

    def _classify_complexity(self, request: Request) -> Complexity:
        # MVP: simple heuristic (text length + keyword presence).
        # Production: small classifier model.
        ...

    def _select_provider_key(self, complexity: Complexity) -> str:
        if complexity.score < self.config.complexity_threshold_simple:
            return "simple"
        if complexity.score > self.config.complexity_threshold_complex:
            return "complex"
        return "complex"  # default to higher capability on ambiguous
```

**The whole project extends from this file.** Every future complexity (tracing, multi-tenant, rate limiting, etc.) bolts onto this structure.

---

## The Hardest Problem — DPO Implementation

Place this in `src/rlhf/dpo_trainer.py`. Future-you reads this second.

### Why DPO Is The Hardest Problem In This MVP

DPO (Direct Preference Optimization) is what lets the policy improve from human preferences without needing to train a separate reward model first. It is the key insight that differentiates modern RLHF from older approaches.

Most engineers copy-paste DPO code without understanding it. To stand out, you implement the loss function from the paper yourself and verify it matches a reference implementation.

### The DPO Loss (Core Formula)

Given preference pairs (request, chosen_response, rejected_response):

```
L_DPO = -log(σ(β * (log π_θ(chosen | request) / π_ref(chosen | request)
                   - log π_θ(rejected | request) / π_ref(rejected | request))))
```

Where:
- `π_θ` is the policy being trained (our model)
- `π_ref` is the reference model (same base, frozen)
- `β` is the KL regularization strength (typically 0.1-0.5)
- `σ` is the sigmoid function

### Implementation

```python
"""
Direct Preference Optimization trainer.

This is the hardest problem in the project. Read this file third (after types.py
and router.py). The math is in docs/hardest-problem.md.

Core insight: instead of training a reward model then running PPO, directly
optimize the policy to prefer 'chosen' responses over 'rejected' responses
while staying close to a reference policy via implicit KL regularization.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.types import PreferencePair


class DPOTrainer:
    def __init__(
        self,
        policy_model: AutoModelForCausalLM,
        reference_model: AutoModelForCausalLM,  # frozen copy of policy at start
        tokenizer: AutoTokenizer,
        beta: float = 0.1,
    ):
        self.policy = policy_model
        self.reference = reference_model
        self.reference.requires_grad_(False)  # frozen
        self.tokenizer = tokenizer
        self.beta = beta

    def dpo_loss(
        self,
        policy_logp_chosen: torch.Tensor,
        policy_logp_rejected: torch.Tensor,
        reference_logp_chosen: torch.Tensor,
        reference_logp_rejected: torch.Tensor,
    ) -> torch.Tensor:
        """
        The DPO loss. Verify this matches the paper's equation 7.

        Intuition:
        - We want policy to give higher log-probability to chosen than rejected
        - We use reference model as anchor (prevents policy from drifting too far)
        - Beta controls how strictly we stay close to reference
        """
        # Log ratios (policy vs reference for each response)
        chosen_logratio = policy_logp_chosen - reference_logp_chosen
        rejected_logratio = policy_logp_rejected - reference_logp_rejected

        # The "implicit reward" = beta * log_ratio
        chosen_rewards = self.beta * chosen_logratio
        rejected_rewards = self.beta * rejected_logratio

        # Bradley-Terry preference model: P(chosen > rejected) = sigmoid(r_c - r_r)
        # Loss: maximize log P(chosen > rejected) = -log sigmoid(...)
        loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
        return loss

    def train_step(self, batch: list[PreferencePair]) -> dict:
        """Single training step on a batch of preference pairs."""
        # 1. Tokenize chosen and rejected responses
        chosen_inputs = self.tokenizer(
            [p.prompt + p.chosen for p in batch],
            return_tensors="pt", padding=True, truncation=True,
        )
        rejected_inputs = self.tokenizer(
            [p.prompt + p.rejected for p in batch],
            return_tensors="pt", padding=True, truncation=True,
        )

        # 2. Compute log-probabilities under policy and reference
        policy_logp_chosen = self._compute_logp(self.policy, chosen_inputs)
        policy_logp_rejected = self._compute_logp(self.policy, rejected_inputs)

        with torch.no_grad():
            ref_logp_chosen = self._compute_logp(self.reference, chosen_inputs)
            ref_logp_rejected = self._compute_logp(self.reference, rejected_inputs)

        # 3. Compute DPO loss
        loss = self.dpo_loss(
            policy_logp_chosen, policy_logp_rejected,
            ref_logp_chosen, ref_logp_rejected,
        )

        return {
            "loss": loss.item(),
            "chosen_reward": (policy_logp_chosen - ref_logp_chosen).mean().item(),
            "rejected_reward": (policy_logp_rejected - ref_logp_rejected).mean().item(),
        }

    def _compute_logp(self, model, inputs) -> torch.Tensor:
        """Compute log-probability of the sequence under the model."""
        outputs = model(**inputs, labels=inputs.input_ids)
        # outputs.loss is the average cross-entropy; we want log-probability
        # Multiply by sequence length and negate
        seq_len = (inputs.input_ids != self.tokenizer.pad_token_id).sum(dim=-1)
        return -outputs.loss * seq_len  # approximate; cleaner impl uses labels properly
```

### Verification Test (Critical — Don't Skip)

```python
# tests/test_dpo_loss.py

import torch
from src.rlhf.dpo_trainer import DPOTrainer


def test_dpo_loss_direction():
    """DPO loss should be lower when policy prefers chosen over rejected."""
    trainer = DPOTrainer(policy_model=None, reference_model=None, tokenizer=None, beta=0.1)

    # Case A: policy strongly prefers chosen
    loss_a = trainer.dpo_loss(
        policy_logp_chosen=torch.tensor([0.0]),
        policy_logp_rejected=torch.tensor([-2.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )

    # Case B: policy equally prefers both
    loss_b = trainer.dpo_loss(
        policy_logp_chosen=torch.tensor([-1.0]),
        policy_logp_rejected=torch.tensor([-1.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )

    assert loss_a < loss_b, "Loss should be lower when policy prefers chosen"


def test_dpo_loss_symmetry():
    """Swapping chosen and rejected should increase the loss."""
    trainer = DPOTrainer(policy_model=None, reference_model=None, tokenizer=None, beta=0.1)

    loss_normal = trainer.dpo_loss(
        policy_logp_chosen=torch.tensor([0.0]),
        policy_logp_rejected=torch.tensor([-2.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )

    loss_swapped = trainer.dpo_loss(
        policy_logp_chosen=torch.tensor([-2.0]),
        policy_logp_rejected=torch.tensor([0.0]),
        reference_logp_chosen=torch.tensor([-1.0]),
        reference_logp_rejected=torch.tensor([-1.0]),
    )

    assert loss_swapped > loss_normal
```

---

## Maintainability Checklist (Revisit In 6-12 Months)

When you come back to this code, the following must still hold:

- [ ] `README.md` explains the goal in 3 sentences or less
- [ ] `docs/gist.md` is readable in under 2 minutes
- [ ] `docs/hardest-problem.md` is readable in under 5 minutes
- [ ] `src/router.py` is readable top-to-bottom without jumping around
- [ ] `src/rlhf/dpo_trainer.py` has comments explaining the math
- [ ] `tests/test_dpo_loss.py` verifies the loss function math
- [ ] `notebooks/` run end-to-end with `jupyter execute`
- [ ] `make demo` or `python -m src.main run-demo` runs the full pipeline
- [ ] Every Pydantic model in `types.py` has a docstring
- [ ] No file exceeds 200 lines (if it does, refactor before committing)

## Key Code Patterns (Non-Negotiable)

- **Type hints everywhere.** Every function signature has types. Future-you thanks present-you.
- **Dataclasses or Pydantic models for structured data.** No anonymous dicts.
- **Small functions.** Under 30 lines. If longer, break apart.
- **Docstrings on public functions and classes.** Not every line — just the ones future-you needs to understand.
- **Tests before complexity.** Any function whose correctness is non-obvious has a test.
- **No premature abstraction.** If you only have 2 providers, don't build a plugin system.

## Minimum Dependencies

```toml
# pyproject.toml essentials
[tool.poetry.dependencies]
python = "^3.11"
openai = "^1.50"
anthropic = "^0.40"
pydantic = "^2.0"
torch = "^2.3"
transformers = "^4.45"
lightgbm = "^4.0"
qdrant-client = "^1.11"
pandas = "^2.2"

[tool.poetry.group.dev.dependencies]
pytest = "^8.0"
jupyter = "^1.0"
ruff = "^0.6"
```

That is it. Nothing else. If you feel tempted to add more, you are overbuilding.

---

## When To Graduate MVP → Full Production Plan

The 16-week production plan below is the target IF AND ONLY IF:

1. MVP runs end-to-end demonstrably
2. DPO training actually converges on synthetic data
3. You have domain data to train on (not just synthetic)
4. You have a co-founder, team, or funded runway for 16 weeks of focused work

Until then, stay at MVP scope. The production plan is aspirational.

---
---

# 16-WEEK PRODUCTION PLAN (Below)

> The section below is the full 16-week aspirational build plan. Execute the MVP above first. The plan below is the roadmap for AFTER the MVP proves the concept and you have time + resources for a production system.

---

# Mechanic Platform — Dispatch Intelligence System
## Implementation Plan (LLM + RLHF + Multi-Model Routing)

**Project codename:** DMZ-Dispatch (internal)
**External name:** Cargolens Dispatch Intelligence (working name)
**Owner:** Trung (Rocky) Ngo
**Start date:** Week of 2026-04-28
**Target production deployment:** Week 16 (roughly Aug 2026)
**Status:** Pre-implementation — this document is the build spec.

---

## Executive Summary

Build a production-grade LLM-powered dispatch intelligence system for the Mechanic Maintenance Platform that:

1. Routes customer booking requests to optimal technicians using multi-model LLM routing
2. Maintains rich context (customer history, tech history, building patterns) for dispatch decisions
3. Continuously improves via RLHF from customer ratings + tech completion signals
4. Achieves sub-200ms P99 dispatch decision latency at production scale
5. Maps architecturally to both (a) immediate Mechanic Platform production needs and (b) future Horseef freight audit platform training data

**Success criterion:** By Week 16, the dispatch engine serves 100% of production bookings with measurable quality metrics outperforming the rule-based baseline.

---

## System Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│              CUSTOMER BOOKING REQUEST                     │
│  (free-text description + service type + location)        │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│           INTENT PARSING LAYER (LLM Router)               │
│  ┌────────────────────────────────────────────┐          │
│  │  Simple booking → GPT-3.5 or cheap model   │          │
│  │  Complex diagnosis → GPT-4 or Claude        │          │
│  │  Vietnamese slang → fine-tuned VN model     │          │
│  └────────────────────────────────────────────┘          │
│  Output: structured intent (service_type, urgency,        │
│  complexity, brand_hints, skill_requirements)             │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│         CONTEXT RETRIEVAL LAYER                           │
│  - Customer profile + past bookings + preferences         │
│  - Building-level metadata + service history              │
│  - Brand expertise requirements                           │
│  - Current supply state (tech availability, location)     │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│         CANDIDATE SELECTION (PostGIS)                     │
│  Query: techs within radius × skill match × available     │
│  Output: 5-20 candidate techs                             │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│         RANKING MODEL                                     │
│  Phase 1: heuristic score (distance + rating + exp)       │
│  Phase 2: LightGBM trained on historical outcomes         │
│  Phase 3: neural ranker with tech embeddings              │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│         OFFER MANAGEMENT                                  │
│  Sequential offers with 60-second timeout per tech        │
│  Decline tracking, automatic next-candidate promotion     │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│         ASSIGNMENT + PRODUCTION FEEDBACK LOOP             │
│  Job completes → rating → added to training data          │
│  Periodic model retraining (weekly initially)             │
│  Reward model trained on rating + retention signals       │
└──────────────────────────────────────────────────────────┘
```

---

## Technology Stack

### Core Services

| Layer | Technology | Rationale |
|---|---|---|
| Backend services | NestJS + TypeScript | Consistent with Mechanic platform main stack |
| ML serving | FastAPI + Python 3.11 | Python-native ML ecosystem |
| Database | PostgreSQL 16 + PostGIS | Spatial dispatch queries |
| Cache | Redis 7 (Upstash or ElastiCache) | Sub-millisecond context retrieval |
| Event backbone | Kafka (Redpanda for simpler ops) | Event sourcing for RLHF training data |
| Message queue | BullMQ + Redis | Job scheduling, async tasks |
| Vector DB | Qdrant (self-hosted or cloud) | Customer/tech embedding similarity search |
| Model orchestration | LangChain + custom router | Multi-model routing with fallbacks |
| Observability | OpenTelemetry + Grafana Loki | End-to-end tracing |
| Model serving | Triton Inference Server (Phase 3) | High-throughput ML serving |

### LLM Providers & Models

| Use Case | Primary Model | Fallback Model |
|---|---|---|
| Simple intent classification | GPT-4o-mini | Claude Haiku |
| Complex diagnosis parsing | GPT-4o | Claude Sonnet 4.6 |
| Vietnamese slang / idiomatic | Fine-tuned Llama 3 VN | GPT-4o |
| Embeddings | text-embedding-3-small | Voyage AI |
| On-device summaries (tech app) | Gemma 2 2B (local) | — |

### Infrastructure

| Component | Phase 1 | Phase 2 | Phase 3 |
|---|---|---|---|
| Hosting | Vercel + Supabase | AWS ECS + RDS | Multi-region AWS |
| ML compute | OpenAI API + local | Dedicated FastAPI + GPU for fine-tuning | Ray cluster |
| Data platform | PostgreSQL only | + ClickHouse + dbt | + Snowflake/S3 lake |
| Monitoring | Sentry + PostHog | + Grafana stack | + DataDog |

---

## Phase 0 — Data Foundation (Weeks 1-2)

**Goal:** Schema and data pipeline ready to capture training signals from Day 1 of Mechanic platform operations.

### Tasks

1. **Database schema** — `bookings`, `dispatches`, `techs`, `customers`, `buildings`, `appliances`, `reviews`, `dispatch_events`
   - Every state change emits an event row
   - Include all fields needed for future ML features (even if not used immediately)

2. **Event sourcing** — every dispatch decision logs:
   - `booking_id`, `candidate_techs[]`, `chosen_tech_id`, `score_rationale`, `inference_latency_ms`, `model_used`, `context_embedding`, `outcome`

3. **Feature store schema** — initial feature set:
   - Customer: avg rating given, booking frequency, preferred time slots, churn risk
   - Tech: rating, completion rate, skill tags, brand experience, geographic radius
   - Booking: service type, urgency, complexity score, predicted duration

4. **Data access layer** — Python + SQLAlchemy, queryable from both TypeScript services and Python ML code.

5. **Baseline data synthesis** — since you have no production data yet, generate synthetic training data from:
   - Public Vietnamese Zalo group tech discussions (scraped with consent or API)
   - Public appliance service blog posts for service type vocabulary
   - Manual founder-labeled 500-1000 examples for seed dataset

**Deliverables:**
- `/lib/db/schema.prisma` complete
- `/lib/ml/features.py` with feature extraction
- Seed synthetic dataset: 1,000-2,000 labeled booking examples
- Feature store infrastructure (PostgreSQL tables)

---

## Phase 1 — Intent Parsing Layer (Weeks 3-4)

**Goal:** Multi-model LLM router that converts free-text customer descriptions into structured booking intent.

### Component: LLM Router

#### Architecture

```python
class MultiModelRouter:
    def __init__(self):
        self.providers = {
            "simple_intent": OpenAIProvider(model="gpt-4o-mini"),
            "complex_diagnosis": OpenAIProvider(model="gpt-4o"),
            "vietnamese_context": AnthropicProvider(model="claude-sonnet-4-6"),
            "fallback": AnthropicProvider(model="claude-haiku-4-5"),
        }
        self.cache = SemanticCache(vector_db=QdrantClient(...))
        self.complexity_classifier = ComplexityClassifier()
    
    async def parse_intent(self, raw_text: str, context: BookingContext) -> Intent:
        # 1. Check semantic cache
        cached = await self.cache.lookup(raw_text, threshold=0.95)
        if cached: return cached
        
        # 2. Classify complexity → route to appropriate model
        complexity = self.complexity_classifier.score(raw_text)
        
        # 3. Route with fallback chain
        provider = self.select_provider(complexity, context.language)
        
        try:
            result = await provider.parse(raw_text, timeout_ms=2000)
        except (TimeoutError, RateLimitError):
            result = await self.providers["fallback"].parse(raw_text)
        
        # 4. Cache and return
        await self.cache.store(raw_text, result)
        return result
```

### Tasks

1. **LLM provider abstraction** — `BaseLLMProvider` interface, implementations for OpenAI, Anthropic, local models
2. **Complexity classifier** — small model (DistilBERT-sized) that scores request complexity 0-1
3. **Semantic cache** — Qdrant-based similarity search, 95% threshold for cache hits
4. **Structured output validation** — Pydantic schemas for `Intent`, `ServiceType`, `Urgency`, `BrandHint`
5. **Fallback chains** — configurable per use case
6. **Observability** — every LLM call logged with latency, cost, provider, confidence

### Success Metrics

- Intent classification accuracy ≥ 90% on labeled validation set
- P95 latency ≤ 500ms (cached) / ≤ 3s (cold)
- Cost per request ≤ $0.005
- Cache hit rate ≥ 40% after 2 weeks of production data

**Deliverables:**
- `/ml/intent_parser/` service package
- Evaluation harness with labeled test set
- Grafana dashboard for router metrics

---

## Phase 2 — Context Retrieval & Embedding Layer (Weeks 5-6)

**Goal:** Rich context feeds into dispatch decisions via vector similarity and structured profiles.

### Tasks

1. **Customer embedding pipeline**
   - Features: booking history, rating patterns, service type preferences, time-slot preferences
   - Generate 384-dim embedding via text-embedding-3-small on concatenated profile text
   - Update embeddings daily via Airflow job

2. **Tech embedding pipeline**
   - Features: skills, brand experience, rating distribution, service area, customer demographics served
   - 384-dim embedding
   - Update embeddings weekly

3. **Building metadata service**
   - Scrape building-level data (floors, unit count, apartment vs house)
   - Store per-building service history aggregates
   - Enable "buildings like this one need X" queries

4. **Context assembly service**
   - Given a new booking, assemble:
     - Customer profile summary (structured + embedding)
     - Candidate tech summaries (top 20)
     - Building context
     - Historical outcomes for similar bookings
   - Return as JSON ≤ 10KB for downstream models

### Architecture

```python
class ContextService:
    async def assemble_context(self, booking: Booking) -> DispatchContext:
        customer = await self.customer_service.get_profile(booking.customer_id)
        building = await self.building_service.get_metadata(booking.address_id)
        candidates = await self.pg.query_candidates(
            location=booking.location,
            required_skills=booking.intent.skills,
            radius_km=5,
        )
        similar_bookings = await self.vector_db.search(
            collection="bookings",
            query_embedding=booking.embedding,
            limit=50,
        )
        
        return DispatchContext(
            customer=customer,
            building=building,
            candidates=candidates,
            similar_past=similar_bookings,
            timestamp=now(),
        )
```

### Success Metrics

- Context assembly P95 ≤ 50ms
- Customer profile freshness: 24h max
- Tech profile freshness: 7d max
- Similar-booking retrieval relevance ≥ 80% manual review

**Deliverables:**
- `/ml/context_service/` package
- Qdrant collections for customers, techs, bookings
- Airflow DAGs for embedding updates

---

## Phase 3 — Ranking Model (Weeks 7-9)

**Goal:** Score candidate techs for a given booking, ordered to maximize outcome quality.

### Model Evolution

**Phase 3a: Heuristic ranker (Week 7)**
- Simple weighted sum: distance × rating × skill_match × (1 - decline_rate)
- Baseline to beat with ML
- Ship this to production as Day 1 dispatcher

**Phase 3b: LightGBM ranker (Week 8)**
- Features: 50+ engineered features from context
- Training data: synthetic + early production (first 500-2000 bookings)
- Gradient boosting regression on "outcome score" (rating × completion × customer retained)
- Deploy behind feature flag at 10% traffic initially

**Phase 3c: Neural ranker with embeddings (Week 9)**
- Two-tower model: customer+booking tower, tech tower
- Dot-product similarity + MLP for final score
- Train on cumulative production data (should have 5K+ bookings by this week)
- Deploy at 50% traffic behind feature flag

### Training Pipeline

```python
class RankingTrainer:
    def train(self, start_date: date, end_date: date) -> Model:
        # 1. Load completed bookings with outcomes
        bookings = self.db.load_bookings(start_date, end_date)
        
        # 2. Compute outcome label
        # outcome = 0.5 * rating + 0.3 * completion + 0.2 * retention_signal
        labels = self.compute_outcomes(bookings)
        
        # 3. Build training pairs (booking, tech) → outcome
        features = self.feature_builder.build(bookings)
        
        # 4. Train-test split chronologically
        train, test = self.chronological_split(features, labels, 0.8)
        
        # 5. Train
        model = LightGBMRanker(objective="lambdarank")
        model.fit(train.X, train.y, train.groups)
        
        # 6. Evaluate
        metrics = self.evaluate(model, test)
        if metrics.ndcg_at_5 < self.current_model_ndcg:
            raise RegressionError("New model underperforms")
        
        # 7. Register in model registry
        return self.registry.register(model, metrics)
```

### Success Metrics

- NDCG@5 ≥ 0.75 on test set
- Top-ranked tech accepts 50%+ of offers (vs baseline ~30%)
- Customer satisfaction with top-ranked tech ≥ 4.5 avg
- Production A/B test: ML ranker beats heuristic on customer retention by ≥ 10%

**Deliverables:**
- `/ml/ranker/` package with training + inference
- Model registry (MLflow)
- A/B testing framework integrated

---

## Phase 4 — Inference Optimization (Weeks 10-11)

**Goal:** Sub-200ms P99 end-to-end dispatch latency at production scale.

### Optimizations

1. **Parallel inference** — intent parsing + context assembly run concurrently, not sequentially
2. **Pre-warmed connections** — keep HTTP/2 connections alive to LLM providers
3. **Request batching** — for background tasks (embedding updates), batch to 50-100 per API call
4. **Local model fallback** — small on-device model for simple intent classification when cloud LLMs are slow
5. **Aggressive caching** — 60-70% cache hit rate target on intent parsing
6. **Response streaming** — offer to first tech immediately; continue processing candidates asynchronously for backup

### Architecture

```python
async def dispatch(booking: Booking) -> DispatchResult:
    # Parallel fetch
    intent_task = asyncio.create_task(router.parse_intent(booking.description))
    context_task = asyncio.create_task(context_service.assemble(booking))
    
    intent, context = await asyncio.gather(intent_task, context_task)
    
    # Rank (fast — in-memory LightGBM)
    ranked = ranker.rank(context.candidates, intent)
    
    # Start offer to #1 immediately
    offer_task = asyncio.create_task(offer_service.offer_to(ranked[0]))
    
    # Continue processing #2-5 as warm backup
    backup_task = asyncio.create_task(warmup_backup_candidates(ranked[1:5]))
    
    # Return offer task for caller to await
    return DispatchResult(
        primary_offer=offer_task,
        backups=backup_task,
        total_latency_ms=measure_latency(),
    )
```

### Success Metrics

- P50 dispatch latency ≤ 80ms
- P95 dispatch latency ≤ 180ms
- P99 dispatch latency ≤ 300ms
- Cost per dispatch ≤ $0.003 (including all LLM calls)

**Deliverables:**
- Load testing suite (k6)
- Performance regression detection in CI
- Cost monitoring dashboard

---

## Phase 5 — Fine-Tuning Vietnamese Corpus (Weeks 12-13)

**Goal:** Fine-tune a small open-source LLM on Vietnamese appliance service domain for cost reduction and offline capability.

### Tasks

1. **Dataset curation**
   - Collect 5,000-10,000 labeled examples of Vietnamese booking descriptions
   - Sources: production data (redacted), synthetic, Zalo group content (with consent)
   - Annotation: service type, urgency, complexity, brand, specific issue

2. **Base model selection**
   - Candidates: Llama 3.1 8B, Gemma 2 9B, Qwen 2.5 7B
   - Evaluate each on zero-shot Vietnamese intent classification
   - Pick base with highest starting point

3. **Fine-tuning**
   - LoRA or QLoRA on selected base model
   - Training infrastructure: single A100 (rent on Modal or Lambda Labs, ~$2-5/hour)
   - Training duration: 4-8 hours
   - Cost: $50-200 total

4. **Evaluation**
   - Hold-out test set, 500 examples
   - Compare to GPT-4o zero-shot baseline
   - Target: within 95% of GPT-4o accuracy at 5% of the cost

5. **Deployment**
   - Serve via vLLM on a single GPU instance (A10 or L4)
   - Or serverless via Modal if volume is low
   - Route requests to local model for simple cases (40-60% of traffic)

### Success Metrics

- Accuracy ≥ 92% on Vietnamese intent classification
- Inference latency ≤ 150ms P95 (on-demand serving)
- Cost per request ≤ $0.0005 (vs $0.005 for GPT-4o-mini)

**Deliverables:**
- Fine-tuned model artifact (registered in MLflow)
- Evaluation report
- Production serving infrastructure

---

## Phase 6 — RLHF Policy Training (Weeks 14-16)

**Goal:** Continuously improve dispatch policy from production feedback.

### Reward Model

```python
class DispatchRewardModel:
    """
    Predicts long-term outcome score from dispatch decision features.
    Trained on cumulative production data.
    """
    
    def compute_reward(self, booking: Booking, tech: Tech, outcome: Outcome) -> float:
        # Multi-objective reward
        rating_score = outcome.customer_rating / 5.0
        completion_score = 1.0 if outcome.completed_successfully else 0.0
        retention_score = 1.0 if outcome.customer_rebooked_within_6mo else 0.0
        tech_satisfaction = outcome.tech_rating_of_customer / 5.0
        platform_margin_score = outcome.platform_profit / outcome.total_revenue
        
        return (
            0.40 * rating_score +
            0.20 * completion_score +
            0.20 * retention_score +
            0.10 * tech_satisfaction +
            0.10 * platform_margin_score
        )
```

### Policy Training

1. **Offline RL approach (simpler, safer for Phase 1)**
   - Use Conservative Q-Learning (CQL) or Decision Transformer
   - Train on historical (booking, tech, outcome) tuples
   - No exploration in production
   - Periodic retraining (weekly)

2. **Evaluation framework**
   - Hold-out period validation
   - Off-policy evaluation (OPE) to estimate performance before deployment
   - A/B testing against current ranker at 10% traffic

3. **Deployment**
   - Shadow mode: run RL policy alongside ranker, log decisions but don't act
   - Canary: 10% traffic for 2 weeks
   - Gradual ramp to 100% if metrics beat baseline

### DPO Alternative (Simpler Than PPO)

Instead of full PPO-based RLHF, use Direct Preference Optimization:
- Pair comparisons from ratings (tech_A preferred over tech_B for this booking)
- Fine-tune ranker to reflect preferences directly
- No reward model training needed
- Substantially simpler pipeline

### Success Metrics

- Customer satisfaction uplift ≥ 5% vs baseline ranker
- Customer retention uplift ≥ 8%
- Platform margin uplift ≥ 3%
- No degradation in operational metrics (latency, cost, error rate)

**Deliverables:**
- `/ml/rl_policy/` package
- Reward model in MLflow
- Offline evaluation report
- A/B test analysis at weeks 15, 16

---

## Data Requirements

### Minimum Viable Training Data (Phase 1 Production Launch)

- 2,000 completed bookings with ratings
- 500 customer profiles with 3+ bookings each (retention signal)
- 100 technicians with 20+ completed jobs each
- 50 buildings with 10+ bookings each

### Ideal Training Data (Phase 2 Scale)

- 20,000 completed bookings
- 5,000 customer profiles
- 300 technicians
- 200 buildings

### Data Quality Gates

- 90%+ bookings have customer rating (post-service survey drive)
- 95%+ bookings have tech completion status
- 80%+ customers rebook within 12 months (retention signal)

---

## Observability & Monitoring

### Service-Level Metrics

- Dispatch latency (P50, P95, P99)
- Dispatch cost per request
- LLM provider error rate
- Cache hit rate
- Model inference latency
- Queue depth (BullMQ)

### Business Metrics

- Top-ranked tech acceptance rate
- Customer satisfaction per service type
- Customer retention rate
- Tech utilization rate
- Dispute rate

### Alerts

- Dispatch latency P99 > 500ms for 5 minutes
- Model inference error rate > 1% for 5 minutes
- LLM provider failover rate > 10% for 15 minutes
- Customer satisfaction drop > 0.3 points in 24 hours

---

## Risk Mitigation

| Risk | Mitigation |
|---|---|
| LLM provider outage | Multi-provider fallback (OpenAI + Anthropic minimum) |
| Cost overrun | Per-request cost monitoring, hard caps via feature flags |
| Model regression | Shadow mode testing before deployment, offline eval gates |
| Data drift | Weekly feature distribution monitoring |
| Cold start (no data) | Synthetic data seeding, heuristic baseline |
| Privacy concerns | PII redaction before LLM calls, Vietnamese PDPD compliance |
| Bias in rankings | Fairness metrics per tech demographic, regular audits |

---

## Success Definition (Week 16 Checkpoint)

System is considered successful if ALL of the following hold:

1. Dispatch engine serves 100% of production bookings
2. P99 end-to-end latency ≤ 300ms
3. Top-ranked tech acceptance rate ≥ 50%
4. Customer satisfaction ≥ 4.5 average
5. Cost per dispatch ≤ $0.005
6. RLHF policy beats baseline ranker in A/B test (or scheduled for next iteration with clear path)

If not successful, document what failed and why — each failure is a training signal for next iteration.

---

## Connection To Horseef Platform

Every component built here transfers directly to Horseef freight audit:

- **Multi-model routing** → freight document extraction across languages
- **Context retrieval** → shipment history + carrier history context
- **Ranking model** → freight audit dispute prioritization
- **Fine-tuned Vietnamese model** → parallel Chinese/Thai/Indonesian customs document models
- **RLHF policy** → dispute resolution strategy optimization
- **Inference optimization** → high-throughput invoice processing

Estimated code reuse: 60-70% of the platform. Every month building this IS training wheels for Horseef R&D (Phase 4 of Horseef plan in main strategy doc).

---

## Weekly Checkpoints

| Week | Milestone | Blocker Criteria |
|---|---|---|
| 1 | Schema + event sourcing live | Can log dispatches end-to-end |
| 2 | Synthetic dataset + feature store | 2K labeled examples ready |
| 3 | LLM router MVP | Parses real Vietnamese bookings with 85%+ accuracy |
| 4 | Router observability + cache | P95 latency ≤ 500ms, cache functional |
| 5 | Customer embeddings live | Daily update pipeline running |
| 6 | Tech embeddings + context service | Context assembly ≤ 50ms |
| 7 | Heuristic ranker in production | Serving real bookings |
| 8 | LightGBM ranker deployed at 10% | Beats heuristic on NDCG |
| 9 | Neural ranker deployed at 50% | Beats LightGBM on customer rating |
| 10 | Inference optimization phase 1 | P99 ≤ 300ms |
| 11 | Inference optimization phase 2 | P95 ≤ 180ms |
| 12 | Fine-tune dataset ready | 8K labeled Vietnamese examples |
| 13 | Fine-tuned model deployed | 92%+ accuracy, $0.0005/request |
| 14 | Reward model trained | Correlation with held-out ratings ≥ 0.7 |
| 15 | RL policy in shadow mode | No production impact, logging decisions |
| 16 | RL policy A/B test | Canary at 10% traffic |

---

## Execution Reality Check

**This is a 16-week plan for a solo engineer with part-time focus.** Realistic adjustments:

- If you're also running Mechanic platform ops (recruiting techs, marketing, customer service) = this doubles to 24-32 weeks.
- If you're also doing DOLISA case + CV job interviews = add another 4-8 weeks buffer.
- If a co-founder (Dang after he leaves HDS, or Tinh if recruited) joins = compress back to 12-14 weeks.

**Honest timeline with bootstrap reality:** Weeks 1-16 stretch into Weeks 4-24. Production-grade RLHF by end of 2026.

This is fine. The goal is not speed — the goal is shipping a system that actually improves production dispatch AND demonstrates to CEOs + investors that you can build LLM-powered production AI systems, not just talk about them.

---

## Document History

- **v1 (2026-04-22):** Initial plan. Solo build, 16-week target.
- **v2 (TBD):** Revised after Weeks 1-4 reality check.
- **v3 (TBD):** Incorporates co-founder if/when Dan or Tinh joins.
