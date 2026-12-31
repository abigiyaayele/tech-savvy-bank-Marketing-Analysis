import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from bankmkt import dashboard

ROOT = Path(__file__).parents[1]


@pytest.fixture
def app(monkeypatch) -> AppTest:
    monkeypatch.chdir(ROOT)
    return AppTest.from_file(str(ROOT / "src/bankmkt/dashboard.py"), default_timeout=30).run()


def test_dashboard_agrees_with_the_published_lift(app):
    assert not app.exception
    predictions = pd.read_csv(ROOT / "reports/phone/test_predictions.csv")
    lift = json.loads((ROOT / "reports/phone/results.json").read_text())["test_2010"]["sales_lift"]
    random_sales = predictions["subscribed"].sum() * 0.2
    for column, name in {"rule": "simple rule", "score": "model"}.items():
        found = dashboard.sales_found(predictions, column, 0.2)
        assert found / random_sales == pytest.approx(lift[name]["value"], abs=0.01)


def test_calling_everyone_finds_every_sale(app):
    app.slider[0].set_value(100).run()
    assert not app.exception
    assert len({metric.value for metric in app.metric[:3]}) == 1


def test_planner_responds(app):
    size = app.metric[3].value
    uplift = next(box for box in app.number_input if box.label.startswith("Smallest rise"))
    uplift.set_value(2.0).run()
    assert not app.exception
    assert app.metric[3].value != size
