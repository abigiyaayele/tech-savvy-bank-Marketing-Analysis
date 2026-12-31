import json

import numpy as np
import pandas as pd
import pytest

from bankmkt.phone import model, pipeline


def test_no_candidate_uses_facts_learned_after_the_call():
    used = {feature for option in model.candidates() for feature in option.features}
    assert not used & set(model.AFTER_THE_FACT)


def test_scores_never_depend_on_the_present_or_future(calls):
    option = model.Candidate("history", model.HISTORY, "logistic", 1.0)
    before = model.score_forward(calls, option, "2009-05", "2009-05")
    changed = calls.copy()
    later = changed["period"] >= "2009-05"
    changed.loc[later, "subscribed"] = 1 - changed.loc[later, "subscribed"]
    after = model.score_forward(changed, option, "2009-05", "2009-05")
    pd.testing.assert_series_equal(before, after)


def test_same_month_auc_ignores_knowing_which_month_it_is():
    period = pd.Series(["a"] * 200 + ["b"] * 200)
    y = pd.Series([1] * 20 + [0] * 180 + [1] * 160 + [0] * 40)
    month_only = period.map({"a": 0.1, "b": 0.8})
    assert model.same_month_auc(y, month_only, period) == pytest.approx(0.5)
    assert model.same_month_auc(y, y.astype(float), period) == pytest.approx(1)


def test_sales_lift_shares_tied_places():
    period = pd.Series(["a"] * 100)
    y = pd.Series([1] * 10 + [0] * 90)
    assert model.sales_lift(y, pd.Series(np.zeros(100)), period) == pytest.approx(1)
    assert model.sales_lift(y, y.astype(float), period) == pytest.approx(5)


def test_model_is_chosen_without_seeing_the_test_year(calls):
    options = model.candidates()[:5]
    chosen, table = model.select(calls, options)
    flipped = calls.copy()
    test_year = flipped["period"] >= model.TEST_START
    flipped.loc[test_year, "subscribed"] = 1 - flipped.loc[test_year, "subscribed"]
    again, table_again = model.select(flipped, options)
    assert chosen == again
    pd.testing.assert_frame_equal(table, table_again)


def test_rule_order_and_validation():
    customers = pd.DataFrame({"id": [1, 2, 3], "poutcome": ["failure", "nonexistent", "success"]})
    assert model.rank_by_rule(customers)["id"].tolist() == [3, 2, 1]
    with pytest.raises(ValueError, match="poutcome must be"):
        model.rank_by_rule(customers.replace("failure", "other"))


def test_saved_model_reloads_and_checks_its_input(calls, tmp_path):
    path = tmp_path / "model.joblib"
    option = model.Candidate("history", model.CUSTOMER + model.HISTORY, "logistic", 1.0)
    model.save(calls, option, path)
    customers = calls.head(30)

    ranked = model.rank_customers(path, customers)
    expected = model.build(option).fit(calls[option.features], calls["subscribed"])
    expected_scores = expected.predict_proba(customers[option.features])[:, 1]
    assert ranked["score"].is_monotonic_decreasing
    assert ranked["score"].sort_index().to_numpy() == pytest.approx(expected_scores)

    # A job never seen in training must not crash a campaign.
    model.rank_customers(path, customers.assign(job="astronaut"))
    with pytest.raises(ValueError, match="Missing columns"):
        model.rank_customers(path, customers.drop(columns="age"))
    with pytest.raises(ValueError, match="no empty values"):
        model.rank_customers(path, customers.assign(age=np.nan))


def test_pipeline_runs_end_to_end(calls, tmp_path, monkeypatch):
    few = model.candidates()[4:7]
    monkeypatch.setattr(model, "candidates", lambda: few)
    monkeypatch.setattr(model.bootstrap, "__defaults__", (20, 0))
    pipeline.run(calls, tmp_path / "reports", tmp_path / "models")

    results = json.loads((tmp_path / "reports" / "results.json").read_text())
    assert results["test_2010"]["same_month_auc"]["simple rule"]["value"] > 0.6
    assert len(list((tmp_path / "reports" / "figures").glob("*.png"))) == 4
    assert (tmp_path / "models" / pipeline.MODEL_FILE).exists()
