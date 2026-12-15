"""Explaining the predictions of the trained model (pipeline 03) and of the finetuned model
(pipeline 06) with Captum, and the cohort summaries of the explanations.
Pipelines: 03 and 06.

Modules:
    captum_core         the attribution methods both pipelines share
    cohort_tables       the cohort tables and figures of the explanations (shared)
    generation_explain  explaining the token generated at the anchor (pipeline 03)
    outcome_explain     explaining the finetuned model's test predictions (pipeline 06)
"""
