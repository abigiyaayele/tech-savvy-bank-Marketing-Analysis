"""Run the Telegram analysis from download to report."""

import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine

from bankmkt.telegram import data, effect, figures, reach, store

logger = logging.getLogger(__name__)

# Bank of Abyssinia ads during the review period, read from the archived boa_analysis notebook.
# The downloaded files hold no ads from that bank after 23 April 2024.
ADS_IN_REVIEW_PERIOD = ["2024-04-30", "2024-05-07", "2024-05-10", "2024-05-14"]


def review_facts(reviews: pd.DataFrame) -> tuple[pd.Series, dict[str, object]]:
    """Reviews per full day, and what the review table can support."""
    day = reviews["written_at"].dt.tz_convert(data.ETHIOPIA).dt.tz_localize(None).dt.normalize()
    # The first and last days are only partly covered, so an ad on 30 April falls outside.
    every_day = pd.date_range(day.min(), day.max(), freq="D")
    daily = day.value_counts().reindex(every_day, fill_value=0).iloc[1:-1]
    daily = daily.rename("reviews")
    amharic = reviews["text"].fillna("").str.contains("[\u1200-\u137f]")
    clear = reviews[reviews["stars"] != 3]
    agrees = ((clear["stars"] > 3) & (clear["label"] == "Positive")) | (
        (clear["stars"] < 3) & (clear["label"] == "Negative")
    )
    facts: dict[str, object] = {
        "reviews": len(reviews),
        "first_day": str(day.min().date()),
        "last_day": str(day.max().date()),
        "one_star_share": float((reviews["stars"] == 1).mean()),
        "label_matches_stars": float(agrees.mean()),
        "amharic_reviews": int(amharic.sum()),
        "amharic_labelled_neutral": int((amharic & (reviews["label"] == "Neutral")).sum()),
    }
    return daily, facts


def run(folder: Path, reports: Path, engine: Engine) -> dict:
    """Load the ads through the database, analyse them, and write the report files."""
    charts = reports / "figures"
    charts.mkdir(parents=True, exist_ok=True)
    stored = store.save_ads(engine, data.load_ads(folder))
    logger.info("Stored %d ads", stored)
    ads = reach.add_features(store.load_ads(engine))
    tests = reach.factor_tests(ads)

    daily, facts = review_facts(data.load_reviews(folder))
    ad_days = [pd.Timestamp(day) for day in ADS_IN_REVIEW_PERIOD]
    result = effect.ad_day_effect(daily, ad_days)

    for column in ("bank", "time_of_day", "several_pictures"):
        reach.summary(ads, column).to_csv(reports / f"views_by_{column}.csv", index=False)
    tests.to_csv(reports / "factor_tests.csv", index=False, float_format="%.4f")
    daily.rename_axis("day").to_csv(reports / "reviews_per_day.csv")
    figures.views_by_group(ads, charts / "ad_views.png")
    figures.reviews(daily, ad_days, charts / "reviews_and_ads.png")

    results = {
        "ads": len(ads),
        "first_ad": str(ads["posted_at"].min().date()),
        "last_ad": str(ads["posted_at"].max().date()),
        "median_views": float(ads["views"].median()),
        "several_pictures": reach.picture_effect(ads),
        "reviews": facts,
        "reviews_after_ads": asdict(result),
    }
    rounded = json.loads(json.dumps(results), parse_float=lambda x: round(float(x), 4))
    (reports / "results.json").write_text(json.dumps(rounded, indent=2) + "\n", encoding="utf-8")
    return results
