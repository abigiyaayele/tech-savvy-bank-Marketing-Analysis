import os

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, inspect

from bankmkt.phone import data

PERIODS = [f"{y}-{m:02d}" for y, first, last in ((2008, 5, 12), (2009, 3, 12), (2010, 3, 11))
           for m in range(first, last + 1)]  # fmt: skip


@pytest.fixture(scope="session")
def raw_calls() -> pd.DataFrame:
    """Made-up customers in the real file's format. Earlier buyers subscribe more often."""
    rng = np.random.default_rng(7)
    periods = np.repeat(PERIODS, 130)
    n = len(periods)
    history = rng.choice(["success", "failure", "nonexistent"], n, p=[0.2, 0.2, 0.6])
    chance = pd.Series(history).map({"success": 0.7, "failure": 0.1, "nonexistent": 0.3})
    frame = {name: rng.choice(sorted(values), n) for name, values in data.ALLOWED.items()}
    frame |= {
        "month": [data.MONTHS[int(p[-2:]) - 1] for p in periods],
        "poutcome": history,
        "age": rng.integers(18, 90, n),
        "duration": rng.integers(0, 900, n),
        "campaign": rng.integers(1, 6, n),
        "pdays": 999,
        "previous": (history != "nonexistent").astype(int),
        "y": np.where(rng.random(n) < chance, "yes", "no"),
    }
    for name in ("emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"):
        frame[name] = rng.normal(size=n)
    return pd.DataFrame(frame)


@pytest.fixture(scope="session")
def calls(raw_calls, tmp_path_factory) -> pd.DataFrame:
    path = tmp_path_factory.mktemp("data") / "calls.csv"
    raw_calls.to_csv(path, index=False)
    return data.load(path)


@pytest.fixture
def postgres_url() -> str:
    """An empty PostgreSQL database for tests. CI provides one."""
    url = os.environ.get("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is not set")
    if tables := inspect(create_engine(url)).get_table_names():
        pytest.fail(f"The test database must be empty, because it is wiped. Found: {tables}")
    return url
