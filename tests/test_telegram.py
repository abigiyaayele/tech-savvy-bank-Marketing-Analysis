from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from bankmkt.cli import main
from bankmkt.download import DataError
from bankmkt.telegram import data, effect, reach, store

HEADER = "Date,Post link,View,Post Hour,Bank,Time of day\n"
LINK = "https://t.me/tikvahethiopia/"


def test_hand_collected_ad_matches_the_2024_notebook(tmp_path):
    path = tmp_path / "ads.csv"
    path.write_text(HEADER + f"Apr 23 at 17:23,{LINK}4295054430,293217,,BOA,\n")
    ad = data.read_hand_collected_ads(path).iloc[0]

    # The archived boa_analysis notebook lists post 87134 at 14:23 UTC with 293,085 views.
    assert ad["post_id"] == 87134
    assert ad["posted_at"] == pd.Timestamp("2024-04-23 14:23", tz="UTC")
    assert ad["views"] == 293_000


def test_lost_thousands_and_explicit_year(tmp_path):
    path = tmp_path / "ads.csv"
    path.write_text(
        HEADER + f'Dec 23, 2023 at 18:39,{LINK}4295051018,238,,Global Bank Ethiopia\n'
    )  # fmt: skip
    ad = data.read_hand_collected_ads(path).iloc[0]
    assert ad["views"] == 238_000
    assert ad["posted_at"].year == 2023
    assert pd.isna(ad["pictures"])


def test_unreadable_line_is_reported(tmp_path):
    path = tmp_path / "ads.csv"
    path.write_text(HEADER + "nonsense\n")
    with pytest.raises(DataError, match="nonsense"):
        data.read_hand_collected_ads(path)


def test_pictures_of_one_ad_are_counted_once(tmp_path):
    path = tmp_path / "ads.csv"
    stamp = "2022-05-19T13:47:14+00:00"
    path.write_text(
        "post_link,date,views,post_time,bank,time_of_day\n"
        f"{LINK}70382,{stamp},310300,13:47:14,#CBE,afternoon\n"
        f"{LINK}70383,{stamp},310300,13:47:14,#CBE,afternoon\n"
        f"{LINK}70390,,250000,,#CBE,\n"
    )
    ads = data.read_scraped_ads(path)
    assert ads[["post_id", "pictures", "views"]].to_numpy().tolist() == [[70382, 2, 310300]]


@pytest.fixture
def ads() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 240
    pictures = pd.array(rng.integers(1, 3, n), dtype="Int64")
    lift = np.where(np.asarray(pictures) > 1, 1.3, 1.0)
    return pd.DataFrame(
        {
            "post_id": range(1000, 1000 + n),
            "posted_at": pd.date_range("2023-01-01", periods=n, freq="31h", tz="UTC"),
            "bank": rng.choice(["A", "B"], n),
            "pictures": pictures,
            "views": (250_000 * lift * rng.normal(1, 0.08, n)).round().astype(int),
        }
    )


def test_swapped_day_and_month_is_caught(ads):
    data.check_ads(ads)
    ads.loc[100, "posted_at"] = ads.loc[100, "posted_at"] - pd.Timedelta(days=90)
    with pytest.raises(DataError, match="dates disagree"):
        data.check_ads(ads)


def test_time_of_day_uses_ethiopian_time(ads):
    one = ads.head(1).assign(posted_at=pd.Timestamp("2024-01-05 17:30", tz="UTC"))
    assert reach.add_features(one)["time_of_day"].item() == "20:00 and later"


def test_reach_finds_a_real_effect_and_no_false_one(ads):
    featured = reach.add_features(ads)
    result = reach.picture_effect(featured)
    assert result["all_months"]["low"] < 0.3 < result["all_months"]["high"]
    assert result["weakest"]["difference"] > 0.2
    p_values = reach.factor_tests(featured).set_index("factor")["p_value"]
    assert p_values["Bank"] > 0.05


def test_picture_effect_from_one_month_is_exposed(ads):
    march = ads["posted_at"].dt.strftime("%Y-%m") == "2023-03"
    ads["views"] = np.where(march, 330_000, 250_000) + np.arange(len(ads)) % 7 * 1000
    ads["pictures"] = pd.array(np.where(march & (ads.index % 5 > 0), 2, 1), dtype="Int64")
    ads.loc[ads.index[::40], "pictures"] = 2
    result = reach.picture_effect(reach.add_features(ads))
    assert result["all_months"]["difference"] > 0.05
    assert result["weakest"]["month_left_out"] == "2023-03"
    assert abs(result["weakest"]["difference"]) < 0.02


def days(values) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values)), dtype=float)


def test_ad_day_effect_detects_a_planted_effect_and_ignores_noise():
    noise = np.random.default_rng(1).normal(100, 5, 120)
    ad_days = pd.date_range("2024-01-01", periods=120)[[5, 17, 40, 52, 77, 91, 110]]
    index = days(noise).index
    planted = days(noise) + 30 * index.isin(ad_days)
    assert effect.ad_day_effect(planted, list(ad_days)).p_value < 0.05
    assert effect.ad_day_effect(days(noise), list(ad_days)).p_value > 0.05


def test_gaps_and_missing_ads_are_refused():
    series = days(range(20))
    with pytest.raises(ValueError, match="without gaps"):
        effect.ad_day_effect(series.drop(series.index[4]), [series.index[2]])
    with pytest.raises(ValueError, match="with and days without"):
        effect.ad_day_effect(series, [])


def test_the_2024_install_history_is_refused():
    with pytest.raises(ValueError, match="copied across days"):
        effect.daily_gain(days([397_581] * 60))


def check_round_trip(engine, ads):
    ads = ads.copy()
    ads.loc[0, "pictures"] = pd.NA
    store.save_ads(engine, ads)
    ads.loc[1, "views"] += 5
    store.save_ads(engine, ads)
    pd.testing.assert_frame_equal(store.load_ads(engine), ads, check_dtype=False)

    store.record_total(engine, "app_installs", 10, datetime(2024, 5, 1, 22, tzinfo=UTC))
    day = store.record_total(engine, "app_installs", 12, datetime(2024, 5, 1, 23, tzinfo=UTC))
    assert str(day) == "2024-05-02"  # already tomorrow in Ethiopia
    totals = store.load_totals(engine, "app_installs")
    assert totals.to_dict() == {pd.Timestamp("2024-05-02"): 12}


def test_store_keeps_one_row_per_ad_and_per_day(tmp_path, ads):
    check_round_trip(store.connect(f"sqlite:///{tmp_path}/test.db"), ads)


def test_store_works_on_postgresql(ads, postgres_url):
    engine = store.connect(postgres_url)
    try:
        check_round_trip(engine, ads)
    finally:
        store.metadata.drop_all(engine)


def test_store_rejects_bad_totals(tmp_path):
    engine = store.connect(f"sqlite:///{tmp_path}/test.db")
    with pytest.raises(ValueError, match="Metric must be"):
        store.record_total(engine, "likes", 5)
    with pytest.raises(ValueError, match="negative"):
        store.record_total(engine, "app_installs", -1)


def test_recorded_totals_can_be_compared_with_ads(tmp_path, ads, capsys):
    url = f"sqlite:///{tmp_path}/test.db"
    engine = store.connect(url)
    store.save_ads(engine, ads.iloc[::8])
    for day in range(60):
        moment = datetime.fromtimestamp(1672747200 + 86400 * day, UTC)
        store.record_total(engine, "app_installs", 1000 + 50 * day + day % 3, moment)
    main(["ad-effect", "app_installs", "--bank", "A", "--database", url])
    assert "not proof" in capsys.readouterr().out


def test_record_command_stamps_today(tmp_path, capsys):
    url = f"sqlite:///{tmp_path}/test.db"
    main(["record", "channel_subscribers", "161605", "--database", url])
    assert "161,605" in capsys.readouterr().out
    assert len(store.load_totals(store.connect(url), "channel_subscribers")) == 1
