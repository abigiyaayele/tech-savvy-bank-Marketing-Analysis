import pandas as pd
import pytest

from bankmkt.cli import main


def test_rank_writes_a_calling_order(tmp_path, capsys):
    source, output = tmp_path / "customers.csv", tmp_path / "order.csv"
    pd.DataFrame({"id": [1, 2], "poutcome": ["failure", "success"]}).to_csv(source, index=False)
    main(["rank", str(source), str(output)])
    assert pd.read_csv(output)["id"].tolist() == [2, 1]
    assert "Ranked 2 customers" in capsys.readouterr().out


def test_missing_file_exits_with_a_message(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["rank", str(tmp_path / "none.csv"), str(tmp_path / "out.csv")])
    assert stopped.value.code == 1
    assert "none.csv" in capsys.readouterr().err


def test_plan_test_states_both_groups(capsys):
    main(["plan-test", "--baseline", "0.05", "--uplift", "0.01"])
    assert "8,158" in capsys.readouterr().out
