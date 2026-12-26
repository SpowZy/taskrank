# TaskRank: multi-objective ranking for two-sided marketplaces

[![CI](https://github.com/SpowZy/taskrank/actions/workflows/ci.yml/badge.svg)](https://github.com/SpowZy/taskrank/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-24%20passing-brightgreen)
![Model](https://img.shields.io/badge/model-XGBoost%20LambdaMART-orange)

TaskRank is a learning-to-rank engine for marketplaces that pair clients with service
providers ("taskers"). It ranks a search result against several business goals at the
same time (booking/close rate, marketplace revenue, customer satisfaction), and it tackles
the problem every growing marketplace eventually hits: how do you give new, inexperienced
providers enough visibility to get going without hurting the numbers that pay the bills?

I built it as a small framework rather than a notebook. Inside you get a reproducible
marketplace simulator, an XGBoost **LambdaMART** ranker with separate revenue and
satisfaction heads, a tunable multi-objective scorer, a bandit-style cold-start uplift
module, an A/B-test harness (bootstrap confidence intervals and power analysis),
off-policy evaluation (IPS), a FastAPI scoring service, feature-drift monitoring (PSI),
a test suite, and CI.

> **On the data.** There is no proprietary dataset here. The marketplace is simulated on
> purpose, so the whole project runs from a clean clone to results in a single command. The
> simulator is written so the objectives genuinely fight each other and the cold-start
> problem is real rather than decorative (see [Why the simulation is honest](#why-the-simulation-is-honest)).

## Results

Trained on simulated search sessions and evaluated on a held-out split of sessions
(`python -m taskrank.pipeline.demo`).

**Ranking quality.** The LambdaMART ranker is well clear of a naive rating sort:

| | NDCG@5 | NDCG@10 |
|---|---|---|
| Rating-sort baseline | 0.802 | n/a |
| **LambdaMART ranker** | **0.944** | **0.968** |

**Four ranking strategies on the same sessions:**

| policy | revenue/session | close rate | satisfaction | new-tasker top-5 exposure | new-tasker booking share |
|---|---:|---:|---:|---:|---:|
| `baseline_rating` (no ML) | 17.49 | 0.618 | 4.134 | 29.2% | 33.9% |
| `relevance_only` (exploit) | 18.84 | **0.670** | 4.109 | 29.7% | 26.2% |
| `multi_objective` | **20.30** | 0.662 | **4.143** | 29.4% | 25.5% |
| `multi_objective+uplift` | 20.12 | 0.658 | 4.132 | **38.3%** | **34.0%** |

**A/B test.** `relevance_only` (control) against `multi_objective+uplift` (treatment),
8,000 sessions, randomised by session:

* Revenue/session: **+8.35%**, 95% CI `[+0.60, +2.52]`, p = 0.0012 (significant).
* Close rate: **-4.20%**, 95% CI `[-0.049, -0.009]`, p = 0.0069 (significant).
* Power: roughly 46,000 sessions per arm are needed to detect a 2% revenue move at
  alpha 0.05, power 0.80.

The one-line takeaway: about 8% more revenue and 29% more exposure for new taskers, paid
for with a measured, statistically honest 4% drop in conversion. It is an explicit,
tunable trade-off, not a black box.

![Policy comparison and revenue vs close-rate Pareto frontier](docs/assets/policy_eval.png)

*Left: the four policies across every objective (each column min-max scaled). Right:
sweeping the objective weights traces a revenue vs close-rate Pareto frontier, with
satisfaction encoded as colour.*

## What a marketplace ranking role actually needs, and where it lives here

| Requirement | Where it lives |
|---|---|
| Balance revenue, close rate and customer satisfaction | `taskrank/objectives/multi_objective.py` (within-session normalisation, weighted blend) |
| Uplift inexperienced taskers | `taskrank/uplift/exploration.py` (UCB-style optimism plus a fairness floor) |
| A/B testing to measure impact on key metrics | `taskrank/experiments/ab_test.py` (randomisation, bootstrap CI, Welch test, power) |
| Ranking, recommendation, optimisation | `taskrank/models/ranker.py` (XGBoost **LambdaMART**, `rank:ndcg`) |
| A robust, reusable in-house ML framework | the package itself: typed config, composable policies, clean module seams |
| MLOps: deployment and monitoring | `taskrank/serving/app.py` (FastAPI), `taskrank/monitoring/drift.py` (PSI), Docker, CI |
| Python, XGBoost, scikit-learn | throughout, plus off-policy IPS for counterfactual evaluation |

## Quickstart

```bash
git clone https://github.com/SpowZy/taskrank.git && cd taskrank
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 1) Train and evaluate end to end (writes ./artifacts: model, report, plots, CSVs)
python -m taskrank.pipeline.demo

# 2) Serve rankings
uvicorn taskrank.serving.app:app --reload          # then POST /rank

# 3) Run the tests
pytest -q
```

Everything is config-driven, so you can override any setting:

```bash
python -m taskrank.pipeline.demo --config configs/default.yaml
```

### Scoring a request

```bash
curl -s localhost:8000/rank -H 'content-type: application/json' -d '{
  "session_id": 1,
  "use_uplift": true,
  "weights": {"close": 0.5, "revenue": 0.3, "satisfaction": 0.2},
  "candidates": [
    {"tasker_id": 1, "past_tasks": 220, "tenure_days": 800, "is_new": 0,
     "displayed_rating": 4.8, "num_reviews": 180, "price_per_hour": 32,
     "est_hours": 3, "response_time_hrs": 0.5, "completion_rate": 0.98,
     "distance_km": 4.0, "category_match": 0.95, "category": "cleaning", "region": "NYC"},
    {"tasker_id": 2, "past_tasks": 1, "tenure_days": 10, "is_new": 1,
     "displayed_rating": 4.4, "num_reviews": 1, "price_per_hour": 25,
     "est_hours": 3, "response_time_hrs": 1.2, "completion_rate": 0.9,
     "distance_km": 6.0, "category_match": 0.92, "category": "cleaning", "region": "NYC"}
  ]
}'
```

The response returns the candidates best first, each with its score and the objective
breakdown behind it. Flip `use_uplift` or change the `weights` and the ranking shifts
immediately, which is the lever a product or experimentation team turns without a redeploy.

## Architecture

```
   simulate_marketplace        (taskrank/data)        synthetic but honest log,
            |                                          with latent truth and position bias
            v
     feature assembly           (taskrank/features)   stable dtypes, query grouping
            |
            v
  MarketplaceRanker             (taskrank/models)      three XGBoost models:
     LambdaMART  -> close                              interpretable signals you can
     regressor   -> revenue                            recombine, instead of one
     regressor   -> satisfaction                       opaque blended label
            |
            v
  MultiObjectiveScorer          (objectives)           within-session norm + weighted blend
            |
            v
  uplift / exploration          (uplift)               UCB-style bonus for cold-start taskers
            |
            v
  RankingPolicy                 (policy)               composable strategies you can A/B test
       |                |                  |
       v                v                  v
  policy sim + IPS   A/B harness     FastAPI /rank + PSI drift
  (evaluation)       (experiments)   (serving, monitoring)
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design, and
[`docs/TRAINING.md`](docs/TRAINING.md) for a from-scratch explanation of every technique
used (LambdaMART, multi-objective scalarisation, bandits and UCB, off-policy IPS, bootstrap
A/B testing, PSI).

## Why the simulation is honest

A demo only proves something if the underlying problem is real. The simulator
(`taskrank/data/simulator.py`) is built so that:

* **The objectives genuinely conflict.** Cheaper taskers convert better but earn the
  platform less commission (revenue against close), and the best converter is not always the
  one who leaves the client happiest (close against satisfaction). One label cannot hold all
  of that, which is the whole reason for the multi-objective design.
* **Cold start is a real signal problem.** A tasker's displayed rating is a noisy estimate of
  their latent quality, and the noise is much larger for newcomers with few reviews. A purely
  exploitative ranker therefore buries good new taskers, which the uplift module measurably
  fixes (the +8.5 point jump in top-5 exposure above).
* **Clicks are position biased.** Examination falls off with rank, so logged bookings are
  biased, which is exactly why off-policy IPS is included to value a new policy from logged
  data alone.

The model only ever sees observable columns. Every `true_*` column is latent ground truth
used only by the evaluator. Swap `simulate_marketplace` for a real data loader and the rest
of the pipeline is unchanged.

## Repository layout

```
taskrank/
  config.py          typed, YAML-driven configuration
  data/              marketplace simulator and leak-free session splits
  features/          feature assembly, query grouping, serving metadata
  models/            LambdaMART ranker plus revenue and satisfaction heads
  objectives/        multi-objective scoring and Pareto utilities
  uplift/            cold-start exploration and fairness boost
  policy.py          composable ranking policies
  evaluation/        NDCG and recall, IPS off-policy, counterfactual policy sim
  experiments/       A/B-test harness and power analysis
  monitoring/        PSI feature-drift monitoring
  serving/           FastAPI scoring service
  pipeline/          train, evaluate and demo entry points
tests/               24 tests across every module
configs/             default.yaml and a small ci.yaml
docs/                architecture and a from-scratch learning guide
```

## What I would add next with real data

* Debias the training labels with logged propensities (the IPS machinery is already here)
  instead of training on clean relevance.
* Replace the static uplift bonus with a contextual bandit that learns the exploration value
  per segment, and close the loop so today's exposure feeds tomorrow's data.
* Calibrate the close head (isotonic regression) so the revenue term is a true expected value.
* Track per-segment metrics, wire the PSI monitor and model-quality alerts into a scheduled
  job, and run every ranking change in shadow before ramping it.

## License

MIT, see [`LICENSE`](LICENSE).
