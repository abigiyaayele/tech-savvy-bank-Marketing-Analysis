"""Load the 2024 Telegram ads and app reviews, repairing known collection errors.

The files come from juniorworku/marketing-analytics-dashboard, which covers the same training
project and the same Tikvah channel. They were checked against the 2024 notebooks in this
repository: post 87134 has the same time and the same views to the nearest thousand in both.
"""

import re
from pathlib import Path

import pandas as pd

from bankmkt.download import DataError, fetch

SOURCE = (
    "https://raw.githubusercontent.com/juniorworku/marketing-analytics-dashboard/"
    "43bd60d8f2e942ecf76be1266b724b3e9394ca84/data/"
)
FILES = {
    "banks_telegram_posts_data.csv": (
        "c3bdce0f206141695252111a8178072834dbf0f82c0f7d0d2f2416162795e821"
    ),
    "all_banks_telegram_messages.csv": (
        "ed55a7b2fe3683d9d48fe76c968906c05232ab1259b30535d928baf605b4499f"
    ),
    "abyssinia_bank_reviews.csv": (
        "1de82411eebdb8d5be8f752c17ef756d32d77a5922bac90f126a0b7bf8cac2e7"
    ),
}
ETHIOPIA = "Africa/Addis_Ababa"
BANKS = {
    "#CBE": "Commercial Bank of Ethiopia",
    "#GlobalBankEthiopia": "Global Bank",
    "#Hibretbank": "Hibret Bank",
    "#AwashBank": "Awash Bank",
    "#WegagenBank": "Wegagen Bank",
    "BOA": "Bank of Abyssinia",
    "Global Bank Ethiopia": "Global Bank",
}
# Some tools add 2^32 to Telegram's own post number.
ID_OFFSET = 2**32
HAND_COLLECTED = re.compile(
    r"^(?P<day>[A-Z][a-z]{2} \d{1,2})(?:, (?P<year>\d{4}))? at (?P<time>\d{2}:\d{2}),"
    r"https://t\.me/tikvahethiopia/(?P<post_id>\d+),(?P<views>\d+),,(?P<bank>[^,]+),?$"
)


def download(folder: Path) -> Path:
    for name, sha256 in FILES.items():
        fetch(SOURCE + name, folder / name, sha256)
    return folder


def _bank_names(names: pd.Series) -> pd.Series:
    if unknown := set(names) - set(BANKS):
        raise DataError(f"Unknown banks: {sorted(unknown)}")
    return names.map(BANKS)


def read_scraped_ads(path: Path) -> pd.DataFrame:
    """Read the automatically collected ads as one row per ad.

    An ad with several pictures has several post numbers but one time and one view count. Counting
    each picture would weigh those ads two to five times.
    """
    raw = pd.read_csv(path)
    raw["post_id"] = raw["post_link"].str.extract(r"/(\d+)$")[0].astype(int)
    raw["posted_at"] = pd.to_datetime(raw["date"], utc=True)
    raw["bank"] = _bank_names(raw["bank"])
    dated = raw.dropna(subset="posted_at")
    ads = dated.groupby(["posted_at", "bank"], as_index=False).agg(
        post_id=("post_id", "min"),
        pictures=("post_id", "size"),
        views=("views", "max"),
        view_counts=("views", "nunique"),
    )
    if (ads["view_counts"] > 1).any():
        raise DataError("Pictures of one ad disagree on its views")
    return ads.drop(columns="view_counts").astype({"pictures": "Int64"})


def read_hand_collected_ads(path: Path) -> pd.DataFrame:
    """Read the second file, undoing four problems in how it was made.

    - Times are Ethiopian and leave out the year when it is 2024.
    - Post numbers have 2^32 added.
    - The last three digits of each Bank of Abyssinia count were filled in at random by the
      collecting script, so counts are cut to whole thousands.
    - Global Bank counts lost their "K", so 282 means 282,000.
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        match = HAND_COLLECTED.match(line)
        if match is None:
            raise DataError(f"Cannot read this ad: {line!r}")
        rows.append(match.groupdict())
    raw = pd.DataFrame(rows)
    text = raw["day"] + " " + raw["year"].fillna("2024") + " " + raw["time"]
    views = raw["views"].astype(int)
    return pd.DataFrame(
        {
            "posted_at": pd.to_datetime(text, format="%b %d %Y %H:%M")
            .dt.tz_localize(ETHIOPIA)
            .dt.tz_convert("UTC"),
            "bank": _bank_names(raw["bank"]),
            "post_id": raw["post_id"].astype(int) - ID_OFFSET,
            "pictures": pd.Series(pd.NA, index=raw.index, dtype="Int64"),  # not recorded
            "views": views.where(views < 1000, views // 1000) * 1000,
        }
    )


def check_ads(ads: pd.DataFrame) -> None:
    """Telegram numbers posts in time order, which exposes a wrong date or number."""
    if ads["post_id"].duplicated().any():
        raise DataError("The same ad appears twice")
    if not ads.sort_values("post_id")["posted_at"].is_monotonic_increasing:
        raise DataError("Post numbers and dates disagree, so some dates are wrong")
    if not ads["views"].between(1_000, 5_000_000).all():
        raise DataError("View counts are outside the plausible range")


def load_ads(folder: Path) -> pd.DataFrame:
    """Combine both files into one checked table, with Ethiopian time parts."""
    ads = pd.concat(
        [
            read_scraped_ads(folder / "banks_telegram_posts_data.csv"),
            read_hand_collected_ads(folder / "all_banks_telegram_messages.csv"),
        ],
        ignore_index=True,
    )
    check_ads(ads)
    return ads.sort_values("post_id", ignore_index=True)


def load_reviews(folder: Path) -> pd.DataFrame:
    """Read review facts only. Names, photos and profile links are never loaded."""
    columns = {
        "at": "written_at",
        "score": "stars",
        "appVersion": "app_version",
        "Comments": "text",
        "Sentiment": "label",
    }
    reviews = pd.read_csv(folder / "abyssinia_bank_reviews.csv", usecols=list(columns))
    reviews = reviews.rename(columns=columns)
    reviews["written_at"] = pd.to_datetime(reviews["written_at"], utc=True)
    if not reviews["stars"].between(1, 5).all():
        raise DataError("Stars must be 1 to 5")
    return reviews.sort_values("written_at", ignore_index=True)
