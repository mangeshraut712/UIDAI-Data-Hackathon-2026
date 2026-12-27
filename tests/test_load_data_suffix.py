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
