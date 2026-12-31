"""Download, check and load the UCI Bank Marketing data (bank-additional-full)."""

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# UCI's own site ships a zip. This mirror holds the same table as one CSV, pinned to a revision.
# It was compared cell by cell with a second, independently uploaded copy and matched.
SOURCE_URL = (
    "https://huggingface.co/datasets/kokul/bank-marketing-propensity/resolve/"
    "46939f1961c0b0e9164b5910a0a9efb71a6c5927/bank-additional-full.csv"
)
SHA256 = "bb45add91d4e02870fcde28ee4f913b78268a5aa6051e8fbe2c3e16010404355"
FILENAME = "bank-additional-full.csv"

NUMERIC = (
    "age",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
)
ALLOWED = {
    "job": {
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    },
    "marital": {"divorced", "married", "single", "unknown"},
    "education": {
        "basic.4y",
        "basic.6y",
        "basic.9y",
        "high.school",
        "illiterate",
        "professional.course",
        "university.degree",
        "unknown",
    },
    "default": {"no", "yes", "unknown"},
    "housing": {"no", "yes", "unknown"},
    "loan": {"no", "yes", "unknown"},
    "contact": {"cellular", "telephone"},
    "month": {"mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"},
    "day_of_week": {"mon", "tue", "wed", "thu", "fri"},
    "poutcome": {"failure", "nonexistent", "success"},
}
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_NUMBER = {name: number for number, name in enumerate(MONTHS, start=1)}


class DataError(ValueError):
    """The input does not match what the analysis expects."""


def download(folder: Path) -> Path:
    """Fetch the file once and refuse anything whose checksum differs."""
    path = folder / FILENAME
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s", SOURCE_URL)
        response = requests.get(SOURCE_URL, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise DataError(f"{path} has checksum {digest}, expected {SHA256}. Delete it and retry.")
    return path


def validate(frame: pd.DataFrame, *, labelled: bool = True) -> None:
    """Raise one error that lists every problem found."""
    required = {*NUMERIC, *ALLOWED} | ({"y"} if labelled else set())
    if missing := required - set(frame.columns):
        raise DataError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise DataError("The table has no rows")

    problems = []
    if empty := [c for c in sorted(required) if frame[c].isna().any()]:
        problems.append(f"empty values in {empty}")
    for column, allowed in ALLOWED.items():
        if unexpected := set(frame[column].dropna()) - allowed:
            problems.append(f"unexpected {column}: {sorted(map(str, unexpected))}")
    for column in NUMERIC:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            problems.append(f"{column} is not numeric")
    if not problems:
        if not frame["age"].between(17, 110).all():
            problems.append("age outside 17 to 110")
        if (frame[["duration", "previous", "pdays"]] < 0).any(axis=None):
            problems.append("negative duration, previous or pdays")
        if (frame["campaign"] < 1).any():
            problems.append("campaign must count at least the current call")
        contacted = frame["previous"] > 0
        if (contacted == (frame["poutcome"] == "nonexistent")).any():
            problems.append("poutcome disagrees with previous")
        if labelled and not set(frame["y"]) <= {"yes", "no"}:
            problems.append("y must be yes or no")
    if problems:
        raise DataError("; ".join(problems))


def add_calendar(frame: pd.DataFrame, first_year: int = 2008) -> pd.DataFrame:
    """Rebuild the calendar month of each call.

    The file stores only a month name, but its authors document that rows run in date order from
    May 2008 to November 2010. The year therefore rises whenever the month number drops.
    """
    month = frame["month"].map(MONTH_NUMBER)
    year = first_year + (month.diff() < 0).cumsum()
    period = year.astype(str) + "-" + month.astype(str).str.zfill(2)
    return frame.assign(period=period)


def load(path: Path) -> pd.DataFrame:
    """Load a checked table with a calendar month and a 0/1 outcome."""
    frame = pd.read_csv(path)
    validate(frame)
    frame = add_calendar(frame)
    if (frame["period"].iloc[0], frame["period"].iloc[-1]) != ("2008-05", "2010-11"):
        raise DataError("Rows are not in the documented date order")
    return frame.assign(subscribed=(frame["y"] == "yes").astype(int)).drop(columns="y")


def quality_summary(frame: pd.DataFrame) -> dict[str, object]:
    """Facts a reader needs before trusting the results."""
    unknown = {c: int((frame[c] == "unknown").sum()) for c in ALLOWED}
    return {
        "rows": len(frame),
        "subscribed": int(frame["subscribed"].sum()),
        "exact_duplicates": int(frame.duplicated().sum()),
        "unknown_values": {c: n for c, n in unknown.items() if n},
        "contacted_before_but_pdays_999": int(
            np.sum((frame["previous"] > 0) & (frame["pdays"] == 999))
        ),
    }
