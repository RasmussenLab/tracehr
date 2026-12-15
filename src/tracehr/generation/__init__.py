# src/tracehr/generation/__init__.py
"""Using the trained model as a next-token predictor: test metrics and token analysis
(pipeline 02), and generation from anchor-truncated histories (pipeline 03; its explanations
are in tracehr.explainability). model_io is shared with the later pipelines.
Pipelines: 02 and 03; model_io in 02-06.

Modules:
    model_io         checkpoint loading and checks, metrics files (shared)
    evaluation       next-token test metrics (pipeline 02)
    token_analysis   what the model learned about each vocabulary token (pipeline 02)
    predict          autoregressive generation from anchor-truncated histories (pipeline 03)
    rollout_metrics  the rollouts scored against the real continuation (pipeline 03)
"""
