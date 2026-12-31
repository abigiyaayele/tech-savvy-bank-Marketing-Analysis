"""Run the phone campaign analysis from download to report."""

import json
import logging
from pathlib import Path

import pandas as pd

from bankmkt.phone import campaign, data, figures, model

logger = logging.getLogger(__name__)
MODEL_FILE = "call_ranking.joblib"


def run(frame: pd.DataFrame, reports: Path, models: Path) -> dict:
    """Write every table, chart and model, and return the headline results."""
    charts = reports / "figures"
    charts.mkdir(parents=True, exist_ok=True)

    logger.info("Comparing months and customer groups")
    monthly = campaign.monthly_results(frame)
    groups = campaign.group_comparison(frame)

    logger.info("Choosing a model on 2009")
    chosen, selection = model.select(frame, model.candidates())
    logger.info("Testing %s (%s) on 2010", chosen.name, chosen.kind)
    test, predictions = model.evaluate_test_year(frame, chosen)
    pitfalls = model.evaluation_pitfalls(frame)
    importance = model.importance(frame, chosen)
    model.save(frame, chosen, models / MODEL_FILE)

    figures.monthly(monthly, charts / "monthly_results.png")
    figures.groups(groups, charts / "customer_groups.png")
    figures.pitfalls(pitfalls, charts / "evaluation_pitfalls.png")
    figures.model_against_rule(test, charts / "model_against_rule.png")

    tables = {
        "monthly_results": monthly,
        "customer_groups": groups,
        "model_selection": selection,
        "evaluation_pitfalls": pitfalls,
        "input_importance": importance,
        "test_predictions": predictions[["period", "poutcome", "subscribed", "score", "rule"]],
    }
    for name, table in tables.items():
        table.to_csv(reports / f"{name}.csv", index=False, float_format="%.4f")
    results = {
        "data": data.quality_summary(frame),
        "chosen_model": {
            "inputs": chosen.features,
            "kind": chosen.kind,
            "strength": chosen.strength,
        },
        "test_2010": test,
    }
    text = json.dumps(_rounded(results), indent=2)
    (reports / "results.json").write_text(text + "\n", encoding="utf-8")
    return results


def _rounded(value: object) -> object:
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return round(value, 4) if isinstance(value, float) else value
