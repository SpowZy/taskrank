"""TaskRank, a multi-objective learning-to-rank engine for two-sided marketplaces.

The package is organised as a small, opinionated ML framework:

    taskrank.config        typed, YAML-driven configuration
    taskrank.data          synthetic two-sided marketplace simulator
    taskrank.features      feature assembly for the models
    taskrank.models        XGBoost LambdaMART ranker + revenue/satisfaction heads
    taskrank.objectives    multi-objective scoring (close x revenue x satisfaction)
    taskrank.uplift        cold-start exploration / fairness boost for new taskers
    taskrank.policy        composable ranking policies
    taskrank.evaluation    offline metrics (NDCG, IPS) + counterfactual policy simulation
    taskrank.experiments   A/B-test harness with bootstrap confidence intervals
    taskrank.monitoring    feature-drift monitoring (PSI)
    taskrank.serving       FastAPI scoring service
    taskrank.pipeline      train / evaluate / demo entry points
"""

__version__ = "0.1.0"
