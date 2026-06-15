# Architecture

TaskRank is built as a small framework, not a script. The rule I followed: keep every
concern in its own module with a narrow interface, so a real team could swap any single
piece (the data source, the ranker, the exploration strategy, the experiment design)
without touching the others.

## Data flow

```
configs/default.yaml -> Config (typed)
                          |
   simulate_marketplace <-'                taskrank/data
        |  impression log (observable features, latent truth, logged positions)
        v
   split_by_session  (leak-free: whole queries held out)
        v
   make_feature_frame / qid_array          taskrank/features
        v
   MarketplaceRanker.fit                    taskrank/models
     - XGBRanker(rank:ndcg)  -> close/relevance
     - XGBRegressor          -> revenue_if_booked
     - XGBRegressor          -> satisfaction_if_booked
        v
   MultiObjectiveScorer   -> within-session normalise, weighted blend   taskrank/objectives
        v
   apply_uplift           -> add a UCB-style bonus for cold-start taskers   taskrank/uplift
        v
   RankingPolicy          -> score(df) becomes an ordering                  taskrank/policy
        |                          |                          |
        v                          v                          v
   simulate_policy / IPS       run_ab_test               FastAPI /rank
   (counterfactual outcomes)   (bootstrap CI, power)     (online parity)
   taskrank/evaluation         taskrank/experiments      taskrank/serving
```

## Key design decisions

**Three models, not one.** Folding revenue and satisfaction into a single ranking label
would bake a fixed trade-off into training. Keeping a ranker (close) and two regressors
(revenue, satisfaction) puts the trade-off in configuration (`objectives.weights`), where it
can be re-tuned, A/B tested, or even set per request at serving time without retraining.

**Within-session normalisation.** Ranking is a per-query decision, so each objective is
min-max scaled inside the session before the blend. That makes a weighted sum comparable
across categories with very different price and satisfaction scales, and because min-max is
order preserving it never distorts a single objective on its own.

**Uplift as exploration, not a hack.** The cold-start bonus is
`exploration_coef * 1/sqrt(1+past_tasks) + new_tasker_boost * is_new`. The first term is
optimism under uncertainty (the idea behind UCB bandits): it is largest when the estimate is
least certain and decays as a tasker builds history. That framing is easy to defend to a
data-science partner, which a magic constant would not be.

**Policies are first-class.** A `RankingPolicy` is just `df -> scores`. The model stays
fixed while policies vary the strategy, so an A/B test compares strategies (relevance-only,
multi-objective, plus uplift). That is how ranking changes actually ship.

**Evaluate on outcomes, not only NDCG.** NDCG measures ordering quality, but the business
cares about revenue, conversion, satisfaction and supply health. The counterfactual simulator
replays each session under a policy's order with position-biased examination and the
simulator's latent truth, producing business metrics. IPS adds an estimate you could compute
from logged data alone.

## Configuration

One typed `Config` (dataclasses backed by YAML) flows through every stage, so a run is fully
described by one file. Partial YAML is fine: anything you leave out falls back to the defaults
in `taskrank/config.py`. `configs/ci.yaml` is a small override CI uses for a fast end-to-end
smoke test.

## Serving parity

The FastAPI service reuses the exact offline scoring path (`MultiObjectiveScorer` plus
`apply_uplift`) and the model's stored feature metadata to rebuild identical categorical
encodings for a single request. Online and offline rankings cannot quietly drift apart, which
is a common and painful production bug.

## Extension points

| Want to | Change only |
|---|---|
| use real data | `taskrank/data` (keep the column contract) |
| try a different ranker (LightGBM, a neural LTR) | `taskrank/models/ranker.py` |
| add an objective (say, cancellation risk) | a head in `models` and a weight in `objectives` |
| change exploration (a contextual bandit) | `taskrank/uplift/exploration.py` |
| add CUPED or stratified assignment to A/B | `taskrank/experiments/ab_test.py` |
