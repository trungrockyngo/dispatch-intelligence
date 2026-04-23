"""
CLI entry point.

Usage:
    python -m src.main --help
    python -m src.main run-demo             # full pipeline, mock providers
    python -m src.main run-demo --real      # use real provider API keys
    python -m src.main train-dpo            # run a DPO training pass on GPT-2

This file has zero business logic; it only wires engine + dispatch modules
together. Every import is lazy so `--help` runs without pulling in
torch/transformers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_router(real: bool = False):
    """
    Wire up the router for either demo (mocks) or real multi-provider use.

    Real mode picks the cheapest-for-the-quality mix from whichever API keys
    are present:
      - simple   → Gemini 2.0 Flash  (free tier) else gpt-4o-mini
      - complex  → Claude Sonnet 4.6 (paid, best) else GPT-4o
      - fallback → Claude Haiku 4.5  (paid, cheap) else gpt-4o-mini
    """
    from src.engine.cache import HashEmbedder, SemanticCache
    from src.engine.providers import (
        AnthropicProvider, GoogleAIProvider, MockProvider, OpenAIProvider,
    )
    from src.engine.router import MultiModelRouter, RouterConfig

    has_google = bool(os.environ.get("GOOGLE_API_KEY"))
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_openai = bool(os.environ.get("OPENAI_API_KEY"))

    if real and (has_google or has_anthropic or has_openai):
        simple = (
            GoogleAIProvider(model="gemini-2.0-flash") if has_google
            else OpenAIProvider(model="gpt-4o-mini")
        )
        complex_ = (
            AnthropicProvider(model="claude-sonnet-4-6") if has_anthropic
            else OpenAIProvider(model="gpt-4o")
        )
        fallback = (
            AnthropicProvider(model="claude-haiku-4-5-20251001") if has_anthropic
            else OpenAIProvider(model="gpt-4o-mini")
        )
        providers = {"simple": simple, "complex": complex_, "fallback": fallback}
        cache = SemanticCache()
    else:
        providers = {
            "simple":   MockProvider(name="mock-simple",   fake_latency_ms=30),
            "complex":  MockProvider(name="mock-complex",  fake_latency_ms=120),
            "fallback": MockProvider(name="mock-fallback", fake_latency_ms=200),
        }
        cache = SemanticCache(embedder=HashEmbedder())
    return MultiModelRouter(providers=providers, cache=cache, config=RouterConfig())


async def run_demo(real: bool = False) -> None:
    from src.dispatch.ranker import HeuristicRanker, TechFeatures
    from src.dispatch.types import Intent, ServiceType
    from src.engine.types import Request

    print("=" * 60)
    print("  DISPATCH INTELLIGENCE — MVP DEMO")
    print("=" * 60)
    router = build_router(real=real)

    requests_file = DATA_DIR / "synthetic_requests.jsonl"
    if requests_file.exists():
        samples = [json.loads(l) for l in requests_file.read_text().splitlines() if l.strip()]
    else:
        samples = [
            {"text": "Máy giặt không vắt được.", "language": "vi"},
            {"text": "Điều hòa nhà tôi chảy nước và kêu to.", "language": "vi"},
            {"text": "Washing machine won't spin anymore.", "language": "en"},
        ]

    total_cost = 0.0
    for i, s in enumerate(samples[:10], start=1):
        req = Request(text=s["text"], language=s.get("language", "vi"))
        resp = await router.route(req)
        print(f"\n[{i}] Request: {req.text[:80]}")
        print(
            f"    Model: {resp.model_used}  Latency: {resp.latency_ms}ms"
            f"  Cost: ${resp.cost_usd:.6f}  CacheHit: {resp.cache_hit}"
        )
        total_cost += resp.cost_usd

    print("\n--- Ranker demo (heuristic) ---")
    ranker = HeuristicRanker()
    techs = [
        TechFeatures(tech_id="T001", rating=4.8, distance_km=1.2, skill_match=0.90, brand_experience=0.8),
        TechFeatures(tech_id="T002", rating=4.3, distance_km=3.0, skill_match=0.70, brand_experience=0.4),
        TechFeatures(tech_id="T003", rating=4.9, distance_km=7.5, skill_match=0.95, brand_experience=0.9),
    ]
    ranked = ranker.rank(Intent(service_type=ServiceType.APPLIANCE_REPAIR), techs)
    for c in ranked:
        print(f"    {c.tech_id}  score={c.score:.3f}  {c.rationale}")

    print("\n" + "=" * 60)
    print(f"  Cache hit rate: {router.cache.hit_rate:.0%}")
    print(f"  Total cost (demo): ${total_cost:.6f}")
    print("  Next: `pytest` to verify the DPO math.")
    print("=" * 60)


def train_dpo() -> None:
    """Small, CPU-runnable DPO training loop on GPT-2."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.engine.rlhf.dpo_trainer import DPOConfig, DPOTrainer
    from src.engine.types import PreferencePair

    print("Loading GPT-2 as base policy... (first run downloads ~500MB)")
    tok = AutoTokenizer.from_pretrained("gpt2")
    policy = AutoModelForCausalLM.from_pretrained("gpt2")
    reference = AutoModelForCausalLM.from_pretrained("gpt2")

    trainer = DPOTrainer(policy, reference, tok, DPOConfig(beta=0.1))
    opt = torch.optim.AdamW(policy.parameters(), lr=trainer.config.learning_rate)

    prefs_path = DATA_DIR / "preferences.jsonl"
    if not prefs_path.exists():
        print(f"[error] preferences file missing: {prefs_path}")
        sys.exit(1)

    pairs = [PreferencePair(**json.loads(l)) for l in prefs_path.read_text().splitlines() if l.strip()]
    print(f"Training on {len(pairs)} preference pairs for 3 epochs...")
    batch_size = 4
    for epoch in range(3):
        total = 0.0
        n_batches = 0
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            out = trainer.train_step(batch)
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), trainer.config.gradient_clip)
            opt.step()
            total += out["loss"].item()
            n_batches += 1
        print(f"  Epoch {epoch + 1}: mean loss = {total / max(1, n_batches):.4f}")

    out_path = Path(__file__).resolve().parent.parent / "checkpoints" / "policy.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), out_path)
    print(f"Saved trained policy to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(prog="dispatch-intelligence")
    sub = p.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("run-demo", help="Run the full pipeline with sample data.")
    demo.add_argument("--real", action="store_true", help="Use real provider API keys.")

    sub.add_parser("train-dpo", help="Train the DPO policy on preferences.jsonl.")

    args = p.parse_args()
    if args.command == "run-demo":
        asyncio.run(run_demo(real=args.real))
    elif args.command == "train-dpo":
        train_dpo()


if __name__ == "__main__":
    main()
