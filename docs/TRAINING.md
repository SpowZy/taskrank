# A from-scratch guide to everything in TaskRank

This is the document I wish every ranking repo shipped with. It explains why each technique
is here and the intuition behind it, then ends with questions you can use to check yourself.
If you can explain every section in your own words, you understand the system end to end.

## 1. The problem: ranking a two-sided marketplace

A client searches, say "cleaning, NYC", and the platform has to order a handful of candidate
taskers. Unlike a classic recommender, you are not chasing one number. You care about:

* Close rate: does the search turn into a booking?
* Revenue: the commission on that booking.
* Satisfaction: was the client happy, so they come back and leave a good review?
* Supply health: do new taskers get a fair shot, so the marketplace keeps growing?

Those goals pull in different directions, and managing that tension is the actual job.

## 2. Learning to rank, and LambdaMART

Pointwise ranking scores each item on its own (regression or classification) and sorts the
results. It ignores the fact that ranking is relative within a single query. Pairwise methods
learn "A should sit above B". Listwise methods optimise a whole-list metric directly.

LambdaMART is the listwise workhorse: gradient-boosted trees whose gradients (the "lambdas")
are scaled by how much swapping two items would change NDCG. XGBoost exposes it as
`objective="rank:ndcg"`.

NDCG@k (Normalised Discounted Cumulative Gain) rewards putting the most relevant items near
the top, with a logarithmic discount on position:

```
DCG@k  = sum over i=1..k of (2^rel_i - 1) / log2(i + 1)
NDCG@k = DCG@k / IDCG@k        (IDCG is the DCG of the ideal ordering)
```

NDCG of 1.0 is a perfect order. TaskRank reaches 0.944 against 0.802 for sorting by displayed
rating, so the model is pulling out signal the naive baseline misses.

One implementation detail that trips people up: the ranker has to know which rows belong to the
same search. We sort rows by `session_id` and pass `qid`, so XGBoost computes its gradients
inside each session and never across sessions (see `taskrank/features/build.py` and
`taskrank/models/ranker.py`).

## 3. Three models instead of one

`MarketplaceRanker` trains a LambdaMART ranker for close/relevance, an `XGBRegressor` for
`revenue_if_booked`, and another for `satisfaction_if_booked`.

Why not a single model with one combined label? Because that hard-codes the trade-off into
training. Keeping them separate leaves the trade-off in config, so you can tune or experiment
with it, even per request, without retraining anything.

## 4. Multi-objective optimisation

The three signals are combined by scalarisation, which is just a weighted sum:

```
score = w_close * close_n + w_revenue * revenue_n + w_satisfaction * satisfaction_n
```

Two details matter. First, normalisation happens inside each session. The three signals live on
different scales (a relevance score, dollars, stars), so each is min-max scaled within the
session before blending. Min-max is order preserving, so a single objective is never distorted
(`taskrank/objectives/multi_objective.py`). Second, the revenue term is expected revenue, not
list price: revenue only counts if the booking happens, so it is weighted by booking propensity
(`close_n * revenue_pred`).

Sweep the weights and you trace a Pareto frontier of operating points, configurations where you
cannot improve one objective without giving up another. The right panel of `policy_eval.png` is
that frontier for revenue against close rate. Choosing a weight vector is a business decision
about where you want to sit on it.

## 5. Cold start is an exploration problem

A new tasker's displayed rating is a noisy estimate of their true quality, because they have few
reviews. A greedy ranker that always shows the current best will keep new taskers buried, since
they never get the bookings that would reveal whether they are any good. That is the classic
explore versus exploit dilemma.

Multi-armed bandits formalise it, and UCB (Upper Confidence Bound) is the clean answer: rank by
`estimate + bonus`, where the bonus grows with uncertainty. TaskRank's uplift bonus is

```
exploration_coef * 1/sqrt(1 + past_tasks)  +  new_tasker_boost * is_new
```

The `1/sqrt(1+n)` term is the canonical UCB shape: large when the number of completed tasks is
small, shrinking toward zero as a tasker builds history, so exploration anneals on its own. The
second term is an explicit fairness floor. The payoff in the sim is a 8.5 point jump in top-5
exposure for new taskers, and because some of them really are good, their booking share rises
without sinking revenue (`taskrank/uplift/exploration.py`).

## 6. Off-policy evaluation (IPS)

You cannot A/B test every idea, it is too slow and too risky. Off-policy, or counterfactual,
evaluation estimates a new policy's value from data logged under the old one.

The catch is position bias: items shown higher get examined more, so a logged booking partly
reflects where the item sat, not just how good it was. The fix is Inverse Propensity Scoring:
weight each logged outcome by `1 / propensity`, where the propensity is the chance the item was
examined at its logged position. Rare-but-converted placements get up-weighted, and the estimate
is unbiased under the position-based examination model (Joachims, Swaminathan and Schnabel,
2017). See `ips_policy_value` in `taskrank/evaluation/metrics.py`.

## 7. A/B testing done properly

`taskrank/experiments/ab_test.py` shows the full discipline:

* Randomise by session, so each search gets one consistent experience.
* Use a bootstrap confidence interval: resample sessions with replacement many times to get the
  distribution of the metric difference, with no normality assumption.
* Use Welch's t-test for a p-value, since the variances are not equal.
* Do a power analysis up front. Before launching, work out how many sessions per arm you need to
  detect a given effect. Here it is about 46,000 per arm for a 2% revenue move, which is why the
  real effect (+8.35%) is detectable but a 2% one would not be at small scale. Reporting this is
  what stops a team from shipping on underpowered noise.

The headline test gives revenue +8.35% (p = 0.001) and close rate -4.20% (p = 0.007). Notice
that you win one metric and lose another. That is honest multi-objective reality, and deciding
whether the trade is worth it is exactly the product conversation this kind of role describes.

## 8. MLOps: serving, parity, monitoring

* Serving parity: `serving/app.py` reuses the offline scoring path and the stored feature
  metadata, so online rankings match offline.
* Drift monitoring with PSI: live feature distributions move (seasonality, new regions, a
  pricing change). The Population Stability Index quantifies the shift per feature. Below 0.10 is
  fine, 0.10 to 0.25 is worth investigating, above 0.25 calls for a retrain
  (`taskrank/monitoring/drift.py`). Put it on a schedule and alert on it.
* Reproducibility and CI: typed config, fixed seeds, a test suite, and a GitHub Actions pipeline
  that runs the tests and an end-to-end smoke on every push.

## 9. Check yourself

1. Why is NDCG a better training target here than accuracy or MSE?
2. What breaks if you do not group by `session_id` when training the ranker?
3. Why normalise objectives inside a session rather than globally?
4. Give two reasons a relevance-only ranker under-serves new taskers.
5. Why does the uplift bonus use `1/sqrt(1+n)` instead of a constant?
6. What bias does IPS correct, and what assumption makes it unbiased?
7. Why bootstrap the A/B confidence interval instead of using a closed-form formula?
8. Revenue went up but close rate fell. How would you decide whether to ship?
9. What does a PSI of 0.4 on `price_per_hour` tell you, and what do you do about it?
10. Where exactly would you plug in real logged data, and what would you change about the labels
    (hint: section 6)?

If any of these feels fuzzy, re-read the linked module. The code is short on purpose.
