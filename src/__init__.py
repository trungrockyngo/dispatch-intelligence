"""
Dispatch Intelligence MVP.

The gist: a multi-model LLM router classifies request complexity, routes to the
appropriate model with fallback, caches semantically, and learns from production
outcomes via Direct Preference Optimization.

Read order: src/router.py, then src/rlhf/dpo_trainer.py.
"""
__version__ = "0.1.0"
