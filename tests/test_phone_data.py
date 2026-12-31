import pytest

from bankmkt.phone import data


def test_calendar_is_rebuilt_from_row_order(calls):
    assert calls["period"].is_monotonic_increasing
    assert calls["period"].iloc[0] == "2008-05"
    assert calls["period"].nunique() == 27


def test_shuffled_rows_are_rejected(raw_calls, tmp_path):
    path = tmp_path / "shuffled.csv"
    raw_calls.sample(frac=1, random_state=0).to_csv(path, index=False)
    with pytest.raises(data.DataError, match="date order"):
        data.load(path)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("job", "astronaut", "unexpected job"),
        ("age", 7, "age outside"),
        ("campaign", 0, "campaign must count"),
        ("education", None, "empty values"),
        ("y", "maybe", "y must be"),
    ],
)
def test_bad_values_are_named(raw_calls, column, value, message):
    broken = raw_calls.copy()
    broken.loc[0, column] = value
    with pytest.raises(data.DataError, match=message):
        data.validate(broken)


def test_history_must_agree_with_itself(raw_calls):
    broken = raw_calls.assign(previous=0)
    with pytest.raises(data.DataError, match="poutcome disagrees"):
        data.validate(broken)


def test_missing_column_is_named(raw_calls):
    with pytest.raises(data.DataError, match="euribor3m"):
        data.validate(raw_calls.drop(columns="euribor3m"))


def test_altered_download_is_refused(tmp_path):
    (tmp_path / data.FILENAME).write_text("not the real file")
    with pytest.raises(data.DataError, match="checksum"):
        data.download(tmp_path)
