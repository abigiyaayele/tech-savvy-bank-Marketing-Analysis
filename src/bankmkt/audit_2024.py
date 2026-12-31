"""Check the results saved in the 2024 notebooks.

The original data files are gone, but the notebooks still hold their printed outputs. Each check
reads those outputs, so every claim in the report can be reproduced from the repository.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Finding:
    title: str
    evidence: str
    consequence: str


def printed_output(notebook: Path) -> str:
    """Join all text a notebook printed, without its charts."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    parts = []
    for cell in cells:
        for output in cell.get("outputs", []):
            text = output.get("text") or output.get("data", {}).get("text/plain", [])
            parts.append("".join(text))
    return "\n".join(parts)


def _search(pattern: str, text: str) -> re.Match[str]:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"Expected output not found in the archived notebook: {pattern}")
    return match


def check_double_counted_ads(folder: Path) -> Finding:
    """The database loader appended the same ads twice."""
    ads = printed_output(folder / "ads_performance.ipynb")
    rows = float(_search(r"^count\s+([\d.]+)", ads)[1])
    mean = float(_search(r"^mean\s+([\d.]+)", ads)[1])
    banks = printed_output(folder / "banks.ipynb")
    total = float(_search(r"Boa_data\s+(\d+)$", banks)[1])
    distinct = round(total / mean)
    if rows != 2 * distinct:
        raise ValueError(f"Expected each ad twice, found {rows:.0f} rows for {distinct} ads")
    return Finding(
        "Bank of Abyssinia ads were counted twice",
        f"The database table had {rows:.0f} rows averaging {mean:,.0f} views. The spreadsheet "
        f"totals {total:,.0f} views at the same average, which is {distinct} ads.",
        "Any total or confidence interval from that table is wrong.",
    )


def check_flat_installs(folder: Path) -> Finding:
    """One install total was copied onto every past date."""
    text = printed_output(folder / "daily_installation.ipynb")
    rows = re.findall(r"^\d+\s+(\d{4}-\d{2}-\d{2})\s+(\d+)$", text, flags=re.MULTILINE)
    values = {int(value) for _, value in rows}
    days = int(_search(r"\[(\d+) rows x", text)[1])
    if len(values) != 1:
        raise ValueError("The install history is not flat")
    return Finding(
        "The app install history is one number repeated",
        f"Every printed day shows {values.pop():,} installs, from {rows[0][0]} to {rows[-1][0]} "
        f"({days:,} rows). The script asked Google Play for today's total once per past date.",
        "There is no install history, so no ad can be linked to installs.",
    )


def check_subscribers(folder: Path) -> Finding:
    """Subscriber history was counted in one sitting."""
    text = printed_output(folder / "telegram.ipynb")
    low = float(_search(r"^min\s+([\d.]+)", text)[1])
    high = float(_search(r"^max\s+([\d.]+)", text)[1])
    return Finding(
        "The Telegram subscriber history was counted in one sitting",
        f"Seven years of data run only from {low:,.0f} to {high:,.0f} subscribers. The script "
        "looped over past dates but always read the current count.",
        "The rise is what happened while the script ran, not channel growth.",
    )


def check_sentiment(folder: Path) -> Finding:
    """Sentiment was derived from an empty column."""
    text = printed_output(folder / "BOA_app_review.ipynb")
    row = _search(r"^count\s+(.+)$", text)[1].split()
    reviews, filled = float(row[0]), 0.0
    if f"{filled}" not in row:
        raise ValueError("The sentiment column is not empty")
    return Finding(
        "Every review was labelled neutral",
        f"The sentiment column held 0 values for {reviews:.0f} reviews. The code turned "
        "each missing value into 'neutral' and never read the review text.",
        "The sentiment chart shows nothing about customers.",
    )


def check_time_of_day(folder: Path) -> Finding:
    """Posting times were lost before being classified."""
    text = printed_output(folder / "ads_performance.ipynb")
    rows = re.findall(r"BOA\s+(\w+)\s+\d{4}-\d{2}-\d{2}\s+(\w+)\s*$", text, flags=re.MULTILINE)
    if not rows or {computed for _, computed in rows} != {"Night"}:
        raise ValueError("Computed times of day are not all 'Night'")
    wrong = sum(original.lower() != "night" for original, _ in rows)
    return Finding(
        "Every ad was filed under 'Night'",
        f"The time of day was worked out from a date with no hour. In the {len(rows)} printed "
        f"rows, {wrong} disagree with the time recorded in the spreadsheet.",
        "The 'best time to post' chart has a single bar. Later scripts used UTC hours, which are "
        "three hours behind Ethiopia.",
    )


CHECKS = (
    check_flat_installs,
    check_subscribers,
    check_double_counted_ads,
    check_sentiment,
    check_time_of_day,
)


def run_audit(folder: Path) -> list[Finding]:
    return [check(folder) for check in CHECKS]


def render(findings: list[Finding]) -> str:
    lines = [
        "# What the 2024 results can and cannot show",
        "",
        "Generated by `make audit` from the outputs saved in `notebooks/archive`.",
        "",
    ]
    for number, finding in enumerate(findings, start=1):
        lines += [
            f"## {number}. {finding.title}",
            "",
            finding.evidence,
            "",
            f"**So:** {finding.consequence}",
            "",
        ]
    return "\n".join(lines)
