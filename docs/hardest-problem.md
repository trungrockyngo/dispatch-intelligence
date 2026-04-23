# The Hardest Problem: Direct Preference Optimization (DPO)

**Reading time:** 5 minutes.
**After reading, you should be able to:** explain DPO to another engineer in 2 minutes, and point at the exact line of `src/rlhf/dpo_trainer.py` that implements each piece of the math.

## Why DPO Matters

Most engineers who claim to "do RLHF" have trained a supervised fine-tuning (SFT) model and called it a day. That is not RLHF — it is just fine-tuning on labels. Real RLHF means **updating a policy from preferences**, not from labels. DPO is the simplest correct way to do that.

DPO was published in [Rafailov et al. 2023](https://arxiv.org/abs/2305.18290) — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. Its key insight: the standard RLHF recipe (train a reward model, then run PPO) can be collapsed into a single loss that directly optimises the policy. No separate reward model, no PPO, no sampling, no rollout buffer. Just a clean cross-entropy-style loss.

## The Setup

We have:
- A **policy** `π_θ` — the model we are training.
- A **reference model** `π_ref` — a frozen copy of the policy at t=0. Anchor that prevents drift.
- A dataset of preference pairs `(prompt x, chosen y_w, rejected y_l)`. In production, these come from contrasting outcomes on real jobs (5-star vs 2-star).
- A scalar `β` — strength of implicit KL regularization.

## The Loss

For one preference pair, the DPO loss is:

```
L = -log σ( β · ( [log π_θ(y_w | x) - log π_ref(y_w | x)]
               - [log π_θ(y_l | x) - log π_ref(y_l | x)] ) )
```

In code (`src/rlhf/dpo_trainer.py::dpo_loss`):

```python
chosen_logratio   = policy_logp_chosen   - reference_logp_chosen
rejected_logratio = policy_logp_rejected - reference_logp_rejected
chosen_rewards    = beta * chosen_logratio
rejected_rewards  = beta * rejected_logratio
loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
```

Four lines of arithmetic, one sigmoid, one negative log. Every other line in the file is tokenisation or boilerplate.

## The Intuition

Think of `β · log(π_θ / π_ref)` as an **implicit reward**: the log-odds of how much more our policy prefers this answer than the reference did. We do not need a separately trained reward model — the log-odds **is** the reward.

Given two responses, the Bradley-Terry preference model says:

```
P(y_w > y_l | x) = σ(r(x, y_w) - r(x, y_l))
```

Plug in our implicit reward, take the negative log-likelihood, and the DPO loss drops out.

## Why The Reference Model

Without an anchor, the policy exploits the preference signal in degenerate ways — it will learn to always output "yes" if "yes" is slightly preferred. The reference model is a KL leash: the more the policy drifts from `π_ref`, the larger the penalty.

`β` controls leash length:
- Small β (0.05) — policy can drift far; risks degeneration.
- Large β (0.5)  — policy barely moves; may not learn enough.
- Paper default: 0.1. Our default matches.

## Why `β` Scales Loss Magnitude But Not Direction

`tests/test_dpo_loss.py::test_beta_scales_gradient_but_not_sign` checks exactly this: for the same preference pair, raising `β` lowers the loss (the reward difference is amplified) but never flips its sign. This is a subtle correctness property — a bug in the sign or the scaling order would fail this test.

## Four Things That Go Wrong In Practice

When DPO stops converging, check these in order:

1. **Reference model not frozen.** If the reference keeps training too, the loss goes to zero trivially. `reference_model.requires_grad_(False)` must be called. (We do this in `DPOTrainer.__init__`.)
2. **Token-level vs sequence-level log-probs.** The loss expects the **sum** of token log-probs per sequence, not the mean. If you average, longer responses get artificially favoured. `_sequence_logp` sums after masking pad tokens.
3. **Pad tokens leaking into log-probs.** If `attention_mask` is not applied when summing, pad tokens contribute large negative numbers. Our code multiplies by `shift_mask` before summing.
4. **Learning rate too high.** DPO is sensitive. The paper uses 5e-6 with Llama 7B; we match it. If the loss oscillates, halve the LR before trying anything else.

## Evaluation

`src/rlhf/evaluator.py::evaluate` runs the trained policy on held-out pairs and reports:
- **Accuracy.** Fraction of pairs where the policy assigns higher log-prob to chosen. Random = 0.5; reasonable DPO runs land at 0.65–0.80.
- **Mean margin.** Average `log π_θ(y_w) − log π_θ(y_l)`. Positive = the policy has internalised the preference.

## How This Connects To The Business

In production, preference pairs come from contrasting outcomes: (same request context, 5-star job's dispatch response, 2-star job's dispatch response). Every rated job generates roughly one pair. With 10K bookings/day and ~40% rated, that is 4K pairs/day — enough to retrain the policy weekly.

Every weekly retrain makes the *next* week's dispatches measurably better. This compounding is the thing competitors without DPO cannot replicate without rebuilding their stack.

## Further Reading

- [Rafailov et al. 2023 — Direct Preference Optimization (arXiv:2305.18290)](https://arxiv.org/abs/2305.18290). Read equations 5–7 carefully.
- [Anthropic 2022 — Constitutional AI](https://arxiv.org/abs/2212.08073). Deep on the preference-pair generation side.
- Hugging Face TRL — `DPOTrainer` reference implementation. Cross-check our math against theirs when modifying.
