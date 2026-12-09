import pandas as pd

from src.notebook import ASSETS, export_tables, number_format, set_display


def test_number_format_separates_thousands_and_rounds_small_numbers():
    fmt = number_format(4)
    assert fmt(1234567.8) == "1,234,568"
    assert fmt(0.123456) == "0.1235"
    assert number_format(3)(0.123456) == "0.123"
    assert fmt(-2500.0) == "-2,500"


def test_set_display_sets_only_the_options_given():
    with pd.option_context("display.max_rows", 60, "display.width", 80):
        set_display(digits=3, rows=80)
        assert pd.get_option("display.max_rows") == 80
        assert pd.get_option("display.width") == 80                 # not given: left alone
        assert pd.get_option("display.max_columns") == 30
        assert pd.get_option("display.float_format")(0.123456) == "0.123"
    pd.reset_option("display.float_format")
    pd.reset_option("display.max_columns")


def test_export_tables_rounds_writes_and_reports_rows(tmp_path, capsys):
    tables = {"a.csv": pd.DataFrame({"x": [0.123456, 2.0]}, index=pd.Index([2000, 2001], name="year")),
              "b.csv": pd.DataFrame({"y": [1, 2, 3]})}
    rows = export_tables(tables, folder=tmp_path)
    assert rows == {"a.csv": 2, "b.csv": 3}
    a = pd.read_csv(tmp_path / "a.csv")
    assert list(a.columns) == ["year", "x"] and a["x"].tolist() == [0.1235, 2.0]
    assert "data/processed/b.csv: 3 rows" in capsys.readouterr().out
    export_tables({"c.csv": tables["b.csv"]}, index=False, folder=tmp_path)
    assert list(pd.read_csv(tmp_path / "c.csv").columns) == ["y"]


def test_assets_is_the_project_assets_folder():
    assert ASSETS.name == "assets" and ASSETS.parent.name == "economics-of-cinema"
