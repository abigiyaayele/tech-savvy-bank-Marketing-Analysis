"""Checks on the downloaded files. They run in CI after the pipeline has fetched the data."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine

from bankmkt.telegram import data, pipeline, store

DATA = Path(__file__).parents[1] / "data"

pytestmark = pytest.mark.skipif(
    not all((DATA / name).exists() for name in data.FILES), reason="run `make pipeline` first"
)


def test_two_sources_combine_in_post_order():
    ads = data.load_ads(DATA)  # raises if any decoded number or date is out of order
    assert len(ads) == 130
    assert ads["bank"].value_counts()["Bank of Abyssinia"] == 15


def test_reviews_carry_no_personal_columns():
    assert set(data.load_reviews(DATA)) == {"written_at", "stars", "app_version", "text", "label"}


def test_published_results_can_be_reproduced(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    store.metadata.create_all(engine)
    pipeline.run(DATA, tmp_path, engine)
    published = DATA.parent / "reports" / "telegram"
    for name in ("results.json", "factor_tests.csv", "views_by_bank.csv"):
        assert (tmp_path / name).read_text() == (published / name).read_text()
