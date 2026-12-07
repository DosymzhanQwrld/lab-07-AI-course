# JUSTIFICATION — which route, and why

All numbers below come from my own run of `lab07_three_routes.ipynb` in Google Colab (also saved in
`results.json`). Unless stated otherwise: γ = 0.95, score = exact expected discounted return from a
starting stock of 5 in the endless shop (`score_policy`), ten seeds (0–9), Q-learning with the
default step rule α / (1 + n / 50), α = 0.5, ε = 0.2. I did not change these defaults.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions: `bellman_backup` (value iteration's
one-step lookahead Q(s,a) = R(s,a) + γ Σ P(s'|s,a) V(s'), with orders that do not fit set to −∞),
`epsilon_greedy` (a random legal order with probability ε, otherwise the legal order with the highest
Q) and `q_update` (Q(s,a) ← Q(s,a) + α [r + γ max over legal a' of Q(s',a') − Q(s,a)]). The shop, the
drivers (`run_value_iteration`, `run_q_learning`, `run_order_up_to_sweep`), the scoring and the
comparison were supplied. I chose one value: the delivery fee K = 200.

**Checks.** `check_bellman_backup` printed "all three tests passed" and `check_q_learning` printed
"all tests passed". They test that each function computes the right numbers on small cases (one of
them built from the shop's own day rules). They do not test whether the learned policy is good:
that is what the scoring in Parts 3–4 measures.

**Held identical for all three routes:** the same shop (`ShopParams()` in Part 3,
`ShopParams(order_fixed_cost=200)` in Part 4b/4c), the same γ = 0.95, the same scoring rule
(`score_policy`, start stock 5) and, for the two routes that use randomness, the same ten seeds.
This is visible in the calls to `compare_strategies(...)` in Part 3 and Part 4b, which take one shop,
one `GAMMA` and one `SEEDS` for all routes.

**Not identical: the information and the days each route used.** Value iteration used the
transition table and 0 days; the sweep used 33,000 simulated days per run; Q-learning used 100,000.
Part 4c removes this difference for the sweep and Q-learning by giving both the same budget, except
at 1,000 days, where the sweep needs at least 2 episodes and actually used 2,200 days, more than
Q-learning had.

## 2. Why each route behaves as it does

**Value iteration — dynamic programming with the Bellman optimality operator.** The backup is a
γ-contraction in the max norm, so repeating it converges to the unique fixed point V*, and the greedy
policy of V* is optimal *for the given model*. Expected: exact optimum, no randomness, no days.
Observed: it stopped after 386 sweeps (25,476 state–action backups, 0.02 s/run), and its policy
scored 8,460.2 on the lecture shop and 6,065.5 with K = 200. No other route scored higher on any
seed, as the theory says. **Where it stops applying:** it needs P and R. If they are wrong (for
example, the demand distribution was estimated badly), it returns the exact optimum of the wrong shop,
and nothing in its output warns about it. Its cost per sweep also grows with states² × actions, so a
much larger shop (many products, longer delivery lead times) would make the table impractical.

**Order-up-to sweep — search over a restricted policy family, evaluated by simulation.** It can
only return a rule "order up to S", so it is exactly as good as the best member of that family.
Expected: perfect when the optimum is inside the family, a fixed loss when it is not. Observed: with
no fee the optimal policy is "order up to 4 when stock ≤ 3", which *is* order-up-to-4, and the sweep
found it on all ten seeds (regret 0.0). With K = 200 the optimum is "order up to 6 when stock ≤ 2":
order less often but more at a time, so the fee is paid on fewer days. This is an (s, S) policy, the
structure inventory theory predicts when there is a fixed ordering cost, and it is outside the
order-up-to family. The sweep's regret was 983.3 on every seed (sd 0.0), and in Part 4c it stayed at
983.3 from 29,700 to 99,000 days: more days cannot remove a bias of the family. At small budgets
(2,200 and 9,900 days) the mean regret was 1,004.2, slightly worse, because noisy simulated returns
sometimes picked the wrong level. **Where it stops applying:** whenever the optimal policy has a
shape the family cannot express. Part 4a shows the gap grows with the fee: 0.0, 54.3, 352.1, 983.3,
1,896.2 and 2,864.5 tenge at K = 0, 50, 100, 200, 300, 400.

**Q-learning — stochastic approximation of the Bellman optimality equation from samples.** Each
update moves one Q(s,a) towards a sampled target r + γ max Q(s',·). It is off-policy: it learns the
greedy policy while behaving ε-greedily. It converges to Q* with probability 1 if every legal pair is
tried infinitely often (ε > 0 gives that) and the step sizes satisfy Σα = ∞, Σα² < ∞ (the decaying
rule α / (1 + n/50) does). Expected: no model needed, but noise and slow progress with a finite
number of days. Observed: on the lecture shop, mean regret 39.2 after 100,000 days (score sd 41.5,
worst seed 8,341.5, best 8,460.2); with K = 200, mean regret 86.2 (sd 108.2, worst seed 5,691.6, i.e.
regret 373.9). The convergence guarantee is only in the limit. In Part 4c the mean regret was 641.8,
351.4, 204.6, 46.2 and 86.2 after 1,000, 3,000, 10,000, 30,000 and 100,000 days: it is not monotone,
because when two orders have nearly equal Q values a little noise flips the greedy choice, and
rarely visited stock levels stay poorly estimated. **Where it stops applying:** without a simulator,
every sample is a real day; 30,000 days is about 82 years of a real shop. Exploration also costs money
in a real shop (ε = 0.2 means one day in five a random order). A large state space would need function
approximation, and then the tabular guarantee no longer holds.

## 3. What was measured

**Lecture shop, K = 0** (Part 3, 10 seeds; optimum 8,460.2 tenge):

| route | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 | 0.42 |
| value iteration | 8,460.2 | — | — | — | 0.0 | 0 | 25,476 | 0.02 |
| Q-learning | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 | 3.04 |

**Shop with a delivery fee K = 200** (Part 4b, 10 seeds; optimum 6,065.5 tenge):

| route | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 5,082.2 | 0.0 | 5,082.2 | 5,082.2 | 983.3 | 33,000 | 0 | 0.49 |
| value iteration | 6,065.5 | — | — | — | 0.0 | 0 | 24,882 | 0.01 |
| Q-learning | 5,979.3 | 108.2 | 5,691.6 | 6,044.3 | 86.2 | 100,000 | 100,000 | 3.01 |

**Same budget of days, K = 200** (Part 4c, 10 seeds; regret in tenge):

| days | Q-learning mean | sd | max | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 641.8 | 355.3 | 1,424.8 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 351.4 | 221.3 | 747.6 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 204.6 | 203.2 | 687.3 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 46.2 | 40.5 | 135.5 | 29,700 | 983.3 | 983.3 |
| 100,000 | 86.2 | 108.2 | 373.9 | 99,000 | 983.3 | 983.3 |

Q-learning's mean regret was below the sweep's at every budget. sec/run is wall-clock in Colab and
only indicative.

**Why K = 200.** In Part 4a the best order-up-to rule loses only 54.3 tenge at K = 50, which is small,
but 983.3 at K = 200, a clear loss that ten seeds cannot hide. K = 200 also equals the margin on one
unit (500 − 300), so it is a plausible fee for a small shop, and it is the fee the README uses, so my
numbers can be compared with the instructor's.

**Why regret and the same seeds.** Regret (optimum − score) puts all routes on one reference point,
the exact optimum from value iteration. It stays meaningful when scores are negative, as they can be
with a fee, where a percentage would not. Using the same ten seeds means the sweep and Q-learning face
the same random demand sequences, so a difference between them comes from the route, not from luck in
the draws. The score itself is exact (no simulation noise), so all the spread comes from the learning.

**Reproducibility.** The notebook fixes the seeds (0–9), γ, the fee and the learner's defaults;
running it top to bottom reproduces every number above, apart from sec/run.

## 4. The choice, and what would reverse it

**Recommendation: value iteration, for a shop manager who knows the shop's model**: the prices, the
holding and shortage costs, the delivery fee and a demand distribution estimated from past sales
records. For this manager a day of experience is a real day of trading, which is expensive and slow,
while the model is already available.

**Against what, and by how much.** With K = 200, value iteration beats the order-up-to sweep by
983.3 tenge of expected discounted profit and Q-learning by 86.2 on average (373.9 on the worst of ten
seeds). It does so with 0 days of experience and 0.01 s/run, against 33,000 days for the sweep and
100,000 for Q-learning. It is also the only route whose answer does not depend on the seed. On the
lecture shop it ties with the sweep (both regret 0.0) and beats Q-learning by 39.2. Accuracy and cost
both point the same way: there is no trade-off to weigh when the model is available.

**What would reverse the choice:**

- **No model, but a simulator (or a model that cannot be trusted)** → Q-learning. It was within 46.2
  tenge (30,000 days) to 86.2 (100,000 days) of the optimum with a fee, and it beat the sweep at every
  budget, because it is not tied to one family of policies.
- **No fee (or a very small one) and a need for a simple rule staff can follow** → the order-up-to sweep.
  At K = 0 it found the optimum on all ten seeds, and "top the shelf up to 4" is easy to explain. At
  K = 50 it loses 54.3 tenge (Part 4a), which may be acceptable for that simplicity. At K = 200 and
  above it should not be used.
- **Only real days, no model and no simulator** → none of the sample-based routes is affordable:
  1,000 days (about 2.7 years) left Q-learning 641.8 tenge from the optimum on average. Here the
  better path is to estimate the demand from the days observed and run value iteration on that
  estimated model.
- **A much larger shop** (many products, lead times) → the exact table becomes too big for value
  iteration, and an approximate method would be needed instead.

## 5. What this comparison cannot settle

- **One shop family, one demand distribution, γ = 0.95.** I compared the routes on the lecture shop
  and one fee (K = 200) for all three routes. Part 4a covers other fees, but only for value iteration
  against the order-up-to rule, not for Q-learning.
- **The model is assumed correct.** The "optimum" is optimal for the table it was given. The
  comparison never tests value iteration with a wrong or estimated P, which is exactly the situation
  where Q-learning would gain an advantage. This is the biggest limit of my recommendation.
- **Ten seeds and one setting of the learner.** I did not vary α, the half-life or ε. The difference
  between Q-learning's 46.2 (30,000 days, sd 40.5) and 86.2 (100,000 days, sd 108.2) is smaller than
  its spread across seeds, so I do not claim that fewer days are better. On the lecture shop,
  Q-learning's mean regret of 39.2 is about the size of its score sd (41.5). The gaps that are clearly
  larger than the spread are value iteration and Q-learning against the sweep with a fee (983.3).
- **Stationary demand, lost sales, an endless horizon.** A real shop has seasons and trends, so a
  policy computed once could go stale for every route.
- **What I would run next:** more seeds (for example 50); a sweep over ε and α for Q-learning; value
  iteration on a model estimated from 1,000 / 10,000 / 100,000 simulated days, to compare model-based and
  model-free learning on equal data; and Q-learning across the fee range of Part 4a.

These limits temper section 4: "use value iteration" holds when the manager's model is accurate. How
accurate it must be before Q-learning wins is the question this lab does not answer.

## 6. AI-use declaration

I used **Claude (Anthropic, Claude Opus 5.5, in the Claude desktop app)** in this assignment.

What Claude did:

- explained the lab step by step (what to commit first, how to run the notebook in Colab, what each
  ✏️ cell asks for);
- wrote a draft of `DECOMPOSITION.md`, which I [committed as it was / edited: describe what you
  changed];
- wrote the code of the three ✏️ functions (`bellman_backup`, `epsilon_greedy`, `q_update`) and
  explained each line; it suggested K = 200 for Part 4b, with the reasons given in section 3;
- read the outputs of my notebook and drafted this `JUSTIFICATION.md` from my numbers.

What I did myself:

- forked the repository, made all the commits and ran the notebook top to bottom in Colab. Every
  number in this document was printed by my own run and is in my `results.json`;
- [describe what you checked or changed yourself, e.g. "I checked the numbers against my notebook
  and rewrote sections … in my own words"].

[One or two sentences in your own words: what you understood from the lab, e.g. why value iteration
needs P while Q-learning does not, and why the order-up-to rule fails with a delivery fee.]
