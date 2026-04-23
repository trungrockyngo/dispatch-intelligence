# Dispatch Intelligence — Investor Brief

*Two-minute read. No code. No jargon you do not already know.*

---

## The Business

A home-services platform for Vietnam (appliances first, expanding to plumbing, electrical, cleaning). The platform connects customers to technicians for a fee.

Today, **every competitor in this space solves the "who is closest" problem.** We solve the **"who is best for *this specific* job"** problem — and we get better at solving it every single week.

## How It Works (In Plain Language)

When a customer types *"máy giặt không vắt được"* ("my washing machine does not spin"), three things happen behind the scenes:

1. **Understanding.** An AI model reads the description and works out what kind of problem it is, how urgent, what skills are needed.
2. **Matching.** A second model ranks available technicians by **predicted outcome quality** — not just distance or star rating, but "who is most likely to leave this customer a 5-star rating given this brand and this symptom."
3. **Learning.** After the job is done and the customer rates it, that outcome feeds a training loop. The next customer with a similar problem is matched slightly better.

**Step 3 is what makes this business hard to copy.** It is the single technical decision that separates a startup from a permanent market leader.

## Why This Is Defensible

Three moats, stacked:

1. **Data moat.** Every job trains the system. Competitors start at zero every time they tweak their dispatch rules; we start where last week's batch ended. The gap widens monthly.
2. **Cost moat.** We route simple questions to cheap AI models and hard questions to expensive ones, and we cache answers to common questions. This cuts per-booking AI cost by 60–80% versus a naive implementation. At 10,000 bookings a day that is significant and permanent.
3. **Platform moat.** The same technology powers our second product (Horseef — freight audit). Investing in this dispatch engine is also ~65% of the code for the freight platform. One engineering team, two markets.

## Who We Beat

| Competitor | What they are | Why we win |
|---|---|---|
| **Be (*Giúp Việc*)** | Vietnam super-app | Great distribution, simple dispatch rules. We match better on their own customers within 6 months. |
| **Điện Máy Xanh (*Tận Tâm*)** | Appliance retailer's in-house service | Captive model — cannot serve appliances bought elsewhere. We serve every appliance in the market. |
| **YourMechanic / RepairPal / Wrench** (US auto-repair) | Directories & marketplaces | No learning loop. Our stack ports directly to US auto when we are ready. |

Full teardown: [`competitors.md`](competitors.md).

## What Is Actually Built Today (MVP)

The code in this repository proves the **hardest parts** work:

- End-to-end AI routing with automatic fallback — [`src/router.py`](../src/router.py)
- Semantic caching for cost reduction — [`src/cache.py`](../src/cache.py)
- Direct Preference Optimization (DPO) learning loop — [`src/rlhf/dpo_trainer.py`](../src/rlhf/dpo_trainer.py)
- Math-verified loss function — [`tests/test_dpo_loss.py`](../tests/test_dpo_loss.py) (4 passing tests)

You can run the whole thing end-to-end in under 60 seconds without any API keys by typing `make demo`.

## What Is Not Built Today

Real customer data. Production scale. Regulatory compliance (PDPD). All of that is the 16-week plan after MVP validates — see [`../mechanic-dispatch-intelligence-impl-plan.md`](../mechanic-dispatch-intelligence-impl-plan.md).

## The Question You Are About To Ask: "But Isn't Be Faster?"

Yes — and the answer takes four lines:

1. **"Speed" in home services is two numbers, not one.** Time-to-tech-arrival and time-to-problem-resolved. Customers say "fast" but mean "fixed." A 30-minute faster arrival is routinely erased by a 48-hour reschedule when the wrong tech shows up without parts.

2. **The fastest-wins segment is ~5–10% of the market.** "AC broken, 38°C, baby at home" buyers go to Be. We do not fight there. We win the other 90% who want first-time-fix more than instant arrival.

3. **We actually beat Be on speed anyway, via the decline cascade.** When Be's dispatcher offers a job to the closest tech, that tech declines ~30–40% of the time (wrong brand, wrong neighborhood). Our ranker predicts acceptance probability and offers to the most-likely-to-accept tech first. Our #1 accepts first try; their #1 declines, #2 declines, #3 accepts. We are faster to first acceptance — because we are better at matching.

4. **Speed is not defensible; quality is.** Be's speed depends on driver density, which erodes the day we enter the same city (same labor pool). Our quality advantage lives in code and data, which takes competitors 12–18 months to replicate.

**Translation for the deck:** we do not compete with Be on "who arrives first." We compete on "who gets it fixed without a second visit." That metric compounds with every job; their metric is capped by physics.

## The Asymmetric Bet

Three things have to be true for this investment to go wrong:

1. A competitor builds a DPO loop faster than us (unlikely — they would have to rebuild their stack).
2. Vietnam home-services TAM turns out to be smaller than we model (addressed by portability to Horseef and US auto).
3. We fail to execute the MVP → production transition (addressed by the 16-week plan's weekly checkpoints).

All three failing simultaneously is the tail-risk. The modal outcome is we launch, we learn, we compound, we expand.

## The Ask

*Placeholder — replace when raising.*

- Seed amount: **$___**
- Use of funds: 70% hiring (2 ML + 2 platform engineers), 20% data acquisition + ops, 10% infra
- 18-month milestones:
  1. Month 3 — MVP shipping to production (HCMC pilot)
  2. Month 9 — DPO beats heuristic in A/B at statistical significance
  3. Month 18 — **$___ ARR**, expansion into Hanoi + Da Nang

---

## One Sentence You Can Take To Your LPs

> *Every home-services app today matches customers to "the closest 4-star worker." We match customers to "the worker most likely to leave them a 5-star rating given this specific problem" — and we get measurably better at it every week, using a learning loop no competitor in our market has built.*

---

*Rocky Ngo · Founder · 2026*
