"""Keep ads and daily counts in SQLite or PostgreSQL.

The keys make the 2024 mistakes impossible: an ad can only be stored once, and a daily count is
stamped with the day it was recorded.
"""

from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Engine,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    insert,
    select,
)

from bankmkt.telegram.data import ETHIOPIA

METRICS = ("app_installs", "channel_subscribers")

metadata = MetaData()
ads_table = Table(
    "ads",
    metadata,
    Column("post_id", BigInteger, primary_key=True, autoincrement=False),
    Column("posted_at", DateTime(timezone=True), nullable=False),
    Column("bank", String(60), nullable=False),
    Column("pictures", BigInteger),
    Column("views", BigInteger, nullable=False),
    CheckConstraint("views >= 0"),
    CheckConstraint("pictures >= 1"),
)
daily_totals = Table(
    "daily_totals",
    metadata,
    Column("metric", String(40), primary_key=True),
    Column("day", Date, primary_key=True),
    Column("total", BigInteger, nullable=False),
    CheckConstraint("total >= 0"),
)


def connect(url: str) -> Engine:
    engine = create_engine(url)
    metadata.create_all(engine)
    return engine


def save_ads(engine: Engine, ads: pd.DataFrame) -> int:
    """Add new ads and refresh known ones, so loading twice changes nothing."""
    records: list[dict[str, Any]] = ads.astype({"pictures": object}).to_dict("records")  # type: ignore[assignment]
    rows = [
        {
            "post_id": int(ad["post_id"]),
            "posted_at": ad["posted_at"].to_pydatetime(),
            "bank": ad["bank"],
            "pictures": None if pd.isna(ad["pictures"]) else int(ad["pictures"]),
            "views": int(ad["views"]),
        }
        for ad in records
    ]
    with engine.begin() as connection:
        connection.execute(
            delete(ads_table).where(ads_table.c.post_id.in_([r["post_id"] for r in rows]))
        )
        connection.execute(insert(ads_table), rows)
    return len(rows)


def load_ads(engine: Engine) -> pd.DataFrame:
    with engine.connect() as connection:
        ads = pd.read_sql(select(ads_table).order_by(ads_table.c.post_id), connection)
    ads["posted_at"] = pd.to_datetime(ads["posted_at"], utc=True)
    return ads.astype({"pictures": "Int64"})


def record_total(engine: Engine, metric: str, total: int, now: datetime | None = None) -> date:
    """Store today's total. There is deliberately no way to fill in a past day."""
    if metric not in METRICS:
        raise ValueError(f"Metric must be one of {', '.join(METRICS)}")
    if total < 0:
        raise ValueError("A total cannot be negative")
    today = (now or datetime.now(UTC)).astimezone(ZoneInfo(ETHIOPIA)).date()
    with engine.begin() as connection:
        connection.execute(
            delete(daily_totals).where(daily_totals.c.metric == metric, daily_totals.c.day == today)
        )
        connection.execute(insert(daily_totals).values(metric=metric, day=today, total=total))
    return today


def load_totals(engine: Engine, metric: str) -> pd.Series:
    query = select(daily_totals).where(daily_totals.c.metric == metric)
    with engine.connect() as connection:
        frame = pd.read_sql(query.order_by(daily_totals.c.day), connection)
    return pd.Series(
        frame["total"].to_numpy(), index=pd.DatetimeIndex(frame["day"], name="day"), name=metric
    )
