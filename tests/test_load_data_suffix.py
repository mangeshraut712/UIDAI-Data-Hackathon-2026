"""load_data should accept mixed-case suffixes and pathlib paths."""
from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing.data_loader import load_data


def test_load_data_reads_uppercase_csv_suffix(tmp_path: Path) -> None:
    path = tmp_path / "enrolment.CSV"
    pd.DataFrame({"state": ["MH"], "count": [1]}).to_csv(path, index=False)

    loaded = load_data(path)

    assert list(loaded.columns) == ["state", "count"]
    assert loaded.iloc[0].to_dict() == {"state": "MH", "count": 1}


def test_load_data_reads_string_path_with_mixed_case_suffix(tmp_path: Path) -> None:
    path = tmp_path / "enrolment.Csv"
    pd.DataFrame({"state": ["KA"]}).to_csv(path, index=False)

    loaded = load_data(str(path))

    assert loaded.loc[0, "state"] == "KA"


def test_load_data_rejects_unknown_suffix(tmp_path: Path) -> None:
    path = tmp_path / "enrolment.txt"
    path.write_text("not a table", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_data(path)


def test_csv_chunks_are_returned_from_the_first_row(tmp_path: Path, capsys) -> None:
    path = tmp_path / "districts.CSV"
    path.write_text("state,count\nGoa,10\nGoa,20\nGoa,30\n")
    with load_data(path, chunksize=2) as reader:
        assert [chunk["count"].tolist() for chunk in reader] == [[10, 20], [30]]
    assert "rows and" not in capsys.readouterr().out


def test_iterator_allows_an_incremental_read_and_early_exit(tmp_path: Path) -> None:
    path = tmp_path / "counts.csv"
    path.write_text("count\n10\n20\n30\n")
    with load_data(str(path), iterator=True) as reader:
        assert reader.get_chunk(1)["count"].tolist() == [10]
        assert reader.get_chunk(1)["count"].tolist() == [20]

    loaded = load_data(path, nrows=2)
    assert isinstance(loaded, pd.DataFrame)
    assert loaded["count"].tolist() == [10, 20]


@pytest.fixture
def workbook(tmp_path):
    path = tmp_path / "report.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, counts in [("Enrolment", [3, 5]), ("Updates", [0]), ("Empty", [])]:
            pd.DataFrame({"count": counts}).to_excel(writer, sheet_name=name, index=False)
    return path


@pytest.mark.parametrize("selection, keys", [
    (None, ["Enrolment", "Updates", "Empty"]),
    (["Updates", "Enrolment"], ["Updates", "Enrolment"]),
    ([1, 0], [1, 0]),
    (["Updates"], ["Updates"]),
])
def test_workbook_selection_preserves_sheet_keys_and_tables(workbook, selection, keys, capsys):
    tables = load_data(workbook, sheet_name=selection, nrows=1)
    assert list(tables) == keys
    for key in keys:
        expected = pd.read_excel(workbook, sheet_name=key, nrows=1)
        pd.testing.assert_frame_equal(tables[key], expected)
    unit = "sheet" if len(keys) == 1 else "sheets"
    assert f"Loaded {len(keys)} {unit} from" in capsys.readouterr().out


def test_single_sheet_and_missing_sheet_keep_pandas_behavior(workbook):
    assert load_data(workbook)["count"].tolist() == [3, 5]
    assert load_data(workbook, sheet_name="Updates")["count"].tolist() == [0]
    with pytest.raises(ValueError, match="Missing"):
        load_data(workbook, sheet_name=["Updates", "Missing"])
