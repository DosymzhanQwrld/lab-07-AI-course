# DECOMPOSITION — the task in named parts, before any code

**Task.** Given the shop, obtain an ordering policy by each of three routes (order-up-to sweep,
value iteration, Q-learning), score all three by one rule, see what changes when one condition of
the shop changes, and recommend one route in writing.

This document was written from the README only, before opening the notebook.

## 1. The subproblems

I split the task into nine subproblems. Each one produces exactly one kind of artefact, and no
artefact is produced by two of them.

| # | Subproblem | What it does |
|---|---|---|
| S1 | **Shop model** | Defines the shop once: states (stock on the shelf in the morning), legal actions (units ordered), the day's dynamics (delivery, random demand, sales, lost sales) and the reward (profit minus the delivery fee K on days with an order). It exposes the same rules in two forms: a simulator that draws one day, and the tables P and R. |
| S2 | **Scoring rule** | Gives any policy one number: its exact expected discounted return from a starting stock of 5, γ = 0.95, endless shop. Converts scores into regret (optimum − score). The only place where policies are judged. |
| S3 | **Route A: order-up-to sweep** | Tries the rules "order up to S" for a range of S using simulated days only, and returns the best S found as a policy. |
| S4 | **Route B: value iteration** | Uses P and R to repeat the Bellman optimality backup until the values stop changing, then returns the greedy policy. Uses no days. |
| S5 | **Route C: Q-learning** | Learns Q(s, a) from simulated days only (ε-greedy choice, one-step update) and returns the greedy policy from Q. Never sees P or R. |
| S6 | **Comparison run** | Runs S3–S5 on the same shop, the same γ and the same ten seeds. Scores every policy with S2 and tabulates regret (mean, sd, min, max) and cost (days, backups, seconds). |
| S7 | **Changed condition** | Chooses one delivery fee K > 0, rebuilds the shop with it (S1) and repeats S6, so the two shops can be compared route by route. |
| S8 | **Equal-budget experiment** | Gives the sweep and Q-learning the same number of days (1,000 to 100,000) and records how their regret depends on that budget. |
| S9 | **Recommendation** | Reads the tables of S6–S8, saves the numbers to results.json and argues in writing which route to use, for which manager, when the choice reverses and what the comparison cannot settle. |

**No overlaps.** Only S1 knows how the shop works. Only S2 judges a policy. Each route (S3–S5)
only produces a policy and never scores itself. Only S6–S8 decide what is run with which settings.
Only S9 draws conclusions. A reader can check this by listing the artefacts (shop, score, three
policies, three tables, written choice): each has exactly one producer above.

**Nothing missing.** Every phrase of the task maps to a subproblem: "given the shop" → S1;
"obtain an ordering policy by each of three routes" → S3, S4, S5; "score all three by one rule" →
S2, S6; "see what changes when one condition changes" → S7, plus S8 for the budget of days;
"recommend one route in writing" → S9.

**Could the set be smaller?** S7 and S8 reuse the machinery of S6 and could be folded into it as
settings. I keep them apart because each answers a different question (does the fee change the
ranking? does the number of days?) and S7 contains its own decision, the choice of K. I keep S2
apart from the routes on purpose: if each route scored itself, the scores would not be comparable.
S1 stays one subproblem, not "simulator" and "table" apart, because both must come from the same
rules. Otherwise value iteration and Q-learning could end up solving two slightly different shops.

## 2. Inputs, outputs and data flow

Notation: `n_s` = number of stock levels (0 … capacity), `n_a` = number of order sizes,
a **policy** is an integer array `pi` of shape `(n_s,)` with `pi[s]` = units ordered at stock `s`.

| # | Inputs | Outputs | If the input is wrong / the result is unusable |
|---|---|---|---|
| S1 | prices (tenge), demand distribution, capacity, fee `K` (float ≥ 0) | `step(s, a, rng) → (r, s_next)`; `P` float array `(n_s, n_a, n_s)`, rows sum to 1; `R` float array `(n_s, n_a)` (expected reward); `legal(s)` → list of allowed orders | Rejects an illegal action (order that overflows the shelf or is negative) with an error; it never silently clips it. |
| S2 | policy `pi`, shop (P, R), `γ = 0.95`, start stock `s0 = 5` | `score` (float, tenge); `regret = optimum − score` (float ≥ 0) | Refuses a policy with an illegal action in any state. Regret below 0 (beyond rounding) means the "optimum" is wrong: stop and check S4. |
| S3 | shop simulator, list of levels `S`, budget of days, `seed` | best level `S*` (int), its policy `pi_A`, days used (int) | If the budget is too small to try every level, it reports how many days it actually used instead of pretending it used the budget. |
| S4 | `P`, `R`, `γ`, tolerance `tol`, iteration limit | `V` float `(n_s,)`, `Q` float `(n_s, n_a)`, `pi_B` (greedy, legal actions only), number of backups | If it does not converge within the limit, it reports that and the policy is not called optimal. Illegal actions are masked out before the argmax. |
| S5 | simulator `step`, number of days, `alpha`, `alpha_half_life`, `epsilon`, `γ`, `seed` | `Q` float `(n_s, n_a)`, `pi_C` (greedy from Q over legal actions), days used, backups | State–action pairs never visited keep their initial value; that is reported as a known weakness, not hidden. A greedy choice is still restricted to legal actions. |
| S6 | shop, `γ`, ten seeds, the three routes, S2 | table per route: regret mean / sd / min / max, days, backups, sec/run | If two routes differ by less than the spread across seeds, the table is read as "no difference yet", not as a ranking. |
| S7 | fee `K > 0`, everything S6 needs | the S6 table for the shop with fee K; the gap of the best order-up-to rule over a range of fees | K = 0 is not allowed here (it would repeat S6). |
| S8 | list of day budgets (1,000 … 100,000), seeds | regret of the sweep and Q-learning per budget | Budgets below the sweep's minimum are flagged with the days the sweep actually used. |
| S9 | the tables of S6–S8 | results.json; the written recommendation | Every number quoted must come from these tables; a missing entry is reported as missing. |

**Data flow (in order):**

1. S1 builds the shop → gives `step` to S3 and S5, gives `P, R` to S4 and to S2.
2. S4 runs first → its policy `pi_B` is scored by S2 → this score is the **optimum**.
3. S3 and S5 run on each of the ten seeds → policies `pi_A`, `pi_C`.
4. S2 scores `pi_A`, `pi_B`, `pi_C` → regret against the optimum from step 2.
5. S6 collects regret and cost into one table.
6. S7 changes K in S1 and repeats steps 1–5; S8 repeats steps 3–5 for each budget of days.
7. S9 reads all tables → results.json and the written choice.

```
        ┌──────── step(s,a) ───────┐
S1 shop ┤                          ├─► S3 sweep ──┐
        │                          └─► S5 Q-lrn ──┤ policies
        └── P, R ──► S4 VI ───────────────────────┤
                 └──────────────────► S2 score ◄──┘
                                          │ score, regret
                                          ▼
                             S6 table ─► S7 (fee K), S8 (days)
                                          │
                                          ▼
                                     S9 choice + results.json
```

Each row of the table above is enough to implement that subproblem on its own: it states the names,
types and shapes it receives, what it must return and what it does on bad input.

## 3. Constraints, assumptions and the reason for the split

**Constraints**

| Constraint | Bears on |
|---|---|
| S4 may use P and R; S5 may use only days from the simulator, never P or R; S3 may use only simulated days. | S3, S4, S5 |
| All routes are judged by S2 only, with the same γ = 0.95 and the same start stock 5. | S2, S6, S7, S8 |
| The routes that use randomness (S3, S5) run on the same ten seeds. | S3, S5, S6 |
| Only one condition is changed: the delivery fee K. Everything else stays as in S6. | S7 |
| In S8 both sample-based routes get the same number of days. | S8 |
| Every number in the write-up must be printed by my own notebook run. | S9 |

**Assumptions**

- *Demand is stationary* (same distribution every day, independent of the past). Matters for S1, and
  for S4 most: an optimal policy for the wrong demand is not optimal.
- *P and R are exact* (they describe the same shop as the simulator). Matters for S4 and S2: the
  "optimum" is only an optimum for this table.
- *Endless shop, γ = 0.95.* Matters for S2 and S4; a 100-day shop would give slightly different numbers.
- *Lost sales, no backorders; the fee is paid once per day with an order, whatever its size.* Matters for S1.
- *Ten seeds are enough to see the spread.* Matters for S6–S8: differences smaller than the spread are not findings.
- *A simulated day is free.* True here, false in a real shop (100,000 days ≈ 274 years). Matters for S8 and S9.

**Why this split.** The split follows the three things the task must keep separate: *the shop*
(S1), *the judge* (S2) and *the candidates* (S3–S5). Experiments (S6–S8) only arrange runs and
conclusions (S9) only read tables. This makes the comparison fair by construction: no route can
score itself, and all routes face the same shop.

**Alternative split considered and rejected: one block per route, end to end.** Each route would have
its own copy of the shop, its own evaluation and its own table ("VI pipeline", "Q-learning
pipeline", "sweep pipeline"). It looks simple, because each block could be built and tested alone.
I rejected it because the comparison would then depend on three evaluations that could differ
(different horizon, start stock or noise), and on three copies of the shop that could drift apart.
The task asks for one scoring rule, so scoring has to be a shared subproblem, not three.

**The assumption that would hurt most if wrong:** that P and R are the true shop. If the real
demand differs from the table, value iteration's "exact optimum" is optimal for the wrong shop, and
every regret in the comparison is measured from the wrong reference point. A model-free route
(S5) would then have an advantage that this comparison cannot show.
