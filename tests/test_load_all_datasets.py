"""Tests for UIDAIAnalyzer.load_all_datasets date parsing and dataset wiring."""

import pandas as pd
import pytest

from src.analysis.comprehensive_analysis import UIDAIAnalyzer


def _write_csv(path, header, rows):
    path.write_text("\n".join([header, *rows]) + "\n")


def test_load_all_datasets_parses_day_first_dates(tmp_path):
    """Raw UIDAI exports use DD-MM-YYYY; loading must parse explicitly day-first.

    '07-01-2026' is ambiguous (7 Jan vs 1 Jul) and must resolve to 2026-01-07;
    '13-01-2026' is unambiguously day-first and must parse without error.
    """
    raw = tmp_path / "data" / "raw"
    dirs = {
        "enrolment": raw / "api_data_aadhar_enrolment",
        "demographic": raw / "api_data_aadhar_demographic",
        "biometric": raw / "api_data_aadhar_biometric",
    }
    for d in dirs.values():
        d.mkdir(parents=True)

    _write_csv(
        dirs["enrolment"] / "chunk.csv",
        "date,state,district,pincode,age_0_5,age_5_17,age_18_greater",
        [
            "07-01-2026,Maharashtra,Pune,411001,1,2,3",
            "13-01-2026,Maharashtra,Pune,411001,4,5,6",
        ],
    )
    _write_csv(
        dirs["demographic"] / "chunk.csv",
        "date,state,district,pincode,demo_age_5_17,demo_age_17_",
        ["07-01-2026,Maharashtra,Pune,411001,7,8"],
    )
    _write_csv(
        dirs["biometric"] / "chunk.csv",
        "date,state,district,pincode,bio_age_5_17,bio_age_17_",
        ["07-01-2026,Maharashtra,Pune,411001,9,10"],
    )

    data = UIDAIAnalyzer(base_dir=tmp_path).load_all_datasets()

    assert set(data) == {"enrolment", "demographic", "biometric"}
    assert list(data["enrolment"]["date"]) == [
        pd.Timestamp("2026-01-07"),
        pd.Timestamp("2026-01-13"),
    ]
    assert data["demographic"]["date"].iloc[0] == pd.Timestamp("2026-01-07")
    assert data["biometric"]["date"].iloc[0] == pd.Timestamp("2026-01-07")


AGE_FIELDS = {
    "enrolment": ["age_0_5", "age_5_17", "age_18_greater"],
    "demographic": ["demo_age_5_17", "demo_age_17_"],
    "biometric": ["bio_age_5_17", "bio_age_17_"],
}


def _write_chunks(root, invalid_field=None, invalid_value=-5):
    for name, fields in AGE_FIELDS.items():
        folder = root / "data" / "raw" / f"api_data_aadhar_{name}"
        folder.mkdir(parents=True)
        header = "date,state,district,pincode," + ",".join(fields)
        for part in (1, 2):
            counts = [0] + [15] * (len(fields) - 1)
            if part == 2 and invalid_field in fields:
                counts[fields.index(invalid_field)] = invalid_value
            row = f"0{part}-03-2025,Goa,A,111111," + ",".join(map(str, counts))
            _write_csv(folder / f"part{part}.csv", header, [row])


@pytest.mark.parametrize("field", [f for fields in AGE_FIELDS.values() for f in fields])
def test_negative_count_rejected_before_reporting_success(tmp_path, field, capsys):
    _write_chunks(tmp_path, field)
    analyzer = UIDAIAnalyzer(tmp_path)
    with pytest.raises(ValueError) as error:
        analyzer.load_all_datasets()
    assert "part2.csv" in str(error.value)
    assert field in str(error.value)
    assert "CLEANED SUCCESSFULLY" not in capsys.readouterr().out
    assert not analyzer.data


def test_negative_count_cannot_wrap_to_zero_before_validation(tmp_path):
    _write_chunks(tmp_path, "age_0_5", -(2**32))
    with pytest.raises(ValueError, match="age_0_5"):
        UIDAIAnalyzer(tmp_path).load_all_datasets()


def test_zero_counts_survive_in_every_dataset(tmp_path):
    _write_chunks(tmp_path)
    data = UIDAIAnalyzer(tmp_path).load_all_datasets()
    for name, fields in AGE_FIELDS.items():
        assert data[name][fields[0]].tolist() == [0, 0]
        assert data[name][fields[-1]].tolist() == [15, 15]


def test_large_positive_counts_are_not_truncated(tmp_path):
    _write_chunks(tmp_path, "age_0_5", 2**31 - 1)
    enrolment = UIDAIAnalyzer(tmp_path).load_all_datasets()["enrolment"]
    totals = enrolment.age_0_5 + enrolment.age_5_17 + enrolment.age_18_greater
    assert totals.tolist() == [30, 2**31 + 29]


@pytest.mark.parametrize("name", AGE_FIELDS)
@pytest.mark.parametrize("position", ["first", "later", "only"])
def test_extra_count_cannot_be_silently_dropped(tmp_path, name, position):
    _write_chunks(tmp_path)
    path = tmp_path / "data" / "raw" / f"api_data_aadhar_{name}" / "part2.csv"
    header, row = path.read_text().splitlines()
    bad = row + ",-5"
    rows = {"first": [bad, row], "later": [row, bad], "only": [bad]}
    path.write_text("\n".join([header, *rows[position]]) + "\n")
    analyzer = UIDAIAnalyzer(tmp_path)
    with pytest.raises(ValueError, match="part2.csv"):
        analyzer.load_all_datasets()
    assert not analyzer.data


@pytest.mark.parametrize("name", AGE_FIELDS)
def test_declared_extra_field_with_quoted_comma(tmp_path, name):
    _write_chunks(tmp_path)
    path = tmp_path / "data" / "raw" / f"api_data_aadhar_{name}" / "part2.csv"
    header, row = path.read_text().splitlines()
    path.write_text(f'{header},notes\n{row},"Goa, India"\n')
    data = UIDAIAnalyzer(tmp_path).load_all_datasets()[name]
    assert "notes" not in data
    assert data[AGE_FIELDS[name][-1]].tolist() == [15, 15]


def test_missing_header_is_named(tmp_path):
    _write_chunks(tmp_path)
    path = tmp_path / "data/raw/api_data_aadhar_enrolment/part2.csv"
    path.write_text(path.read_text().replace("age_0_5", "other"))
    with pytest.raises(ValueError, match="part2.csv.*age_0_5"):
        UIDAIAnalyzer(tmp_path).load_all_datasets()


@pytest.mark.parametrize("value", ["-1e-324", "0.5", 2**63 - 1])
def test_rejects_counts_that_round_or_overflow_the_total(tmp_path, value):
    _write_chunks(tmp_path, "age_0_5", value)
    with pytest.raises(ValueError, match="part2.csv"):
        UIDAIAnalyzer(tmp_path).load_all_datasets()


def test_integral_decimal_count_keeps_all_digits(tmp_path):
    _write_chunks(tmp_path, "age_0_5", "9007199254740993.0")
    data = UIDAIAnalyzer(tmp_path).load_all_datasets()["enrolment"]
    assert data["age_0_5"].tolist() == [0, 9007199254740993]


@pytest.mark.parametrize("name", AGE_FIELDS)
@pytest.mark.parametrize("value", ["", "NaT", "31-02-2025"])
@pytest.mark.parametrize("part", [1, 2])
def test_unusable_dates_rejected_with_source_before_reporting_success(
    tmp_path, name, value, part, capsys
):
    _write_chunks(tmp_path)
    source = f"api_data_aadhar_{name}/part{part}.csv"
    path = tmp_path / "data" / "raw" / source
    path.write_text(path.read_text().replace(f"0{part}-03-2025", value))

    if part == 1:
        # A later malformed file must not mask the first chunk's date error.
        path.with_name("part2.csv").write_text("unrelated_header\n1\n")

    analyzer = UIDAIAnalyzer(tmp_path)
    with pytest.raises(ValueError) as error:
        analyzer.load_all_datasets()
    assert source in str(error.value)
    assert "date" in str(error.value)
    assert "CLEANED SUCCESSFULLY" not in capsys.readouterr().out
    assert not analyzer.data


@pytest.mark.parametrize("name", AGE_FIELDS)
@pytest.mark.parametrize("column", ["date", "state", "district", "pincode", "count"])
def test_duplicate_required_headers_preserve_previous_load(tmp_path, name, column, capsys):
    _write_chunks(tmp_path)
    analyzer = UIDAIAnalyzer(tmp_path)
    previous = analyzer.load_all_datasets()
    capsys.readouterr()
    path = tmp_path / "data/raw" / f"api_data_aadhar_{name}" / "part2.csv"
    field = AGE_FIELDS[name][-1] if column == "count" else column
    header, row = path.read_text().splitlines()
    path.write_text(f'\ufeff\n{header},"{field}"\n{row},999\n', encoding="utf-8")
    with pytest.raises(ValueError) as error:
        analyzer.load_all_datasets()
    assert f"{path.parent.name}/{path.name}" in str(error.value)
    assert "duplicate" in str(error.value) and field in str(error.value)
    assert "CLEANED SUCCESSFULLY" not in capsys.readouterr().out
    assert analyzer.data is previous


def test_extra_metadata_and_explicit_numbered_headers_remain_valid(tmp_path):
    _write_chunks(tmp_path)
    path = tmp_path / "data/raw/api_data_aadhar_enrolment/part2.csv"
    header, row = path.read_text().splitlines()
    path.write_text(f'{header},"notes, raw",age_0_5.1,notes,notes\n{row},extra,777,a,b\n')
    data = UIDAIAnalyzer(tmp_path).load_all_datasets()
    assert data["enrolment"]["age_0_5"].tolist() == [0, 0]


@pytest.mark.parametrize("name", AGE_FIELDS)
@pytest.mark.parametrize("kind", ["no-files", "headers-only"])
def test_missing_source_rows_preserve_previous_load(tmp_path, name, kind, capsys):
    _write_chunks(tmp_path)
    analyzer = UIDAIAnalyzer(tmp_path)
    previous = analyzer.load_all_datasets()
    capsys.readouterr()
    folder = tmp_path / "data/raw" / f"api_data_aadhar_{name}"
    for chunk in sorted(folder.glob("*.csv")):
        if kind == "no-files":
            chunk.rename(chunk.with_suffix(".pending"))
        else:
            chunk.write_text(chunk.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError) as error:
        analyzer.load_all_datasets()
    assert folder.name in str(error.value)
    reason = "no CSV files" if kind == "no-files" else "no data rows"
    assert reason in str(error.value)
    assert analyzer.data is previous
    assert "CLEANED SUCCESSFULLY" not in capsys.readouterr().out


@pytest.mark.parametrize("name", AGE_FIELDS)
def test_header_only_chunk_does_not_change_valid_rows(tmp_path, name):
    _write_chunks(tmp_path)
    analyzer = UIDAIAnalyzer(tmp_path)
    expected = analyzer.load_all_datasets()[name]
    folder = tmp_path / "data/raw" / f"api_data_aadhar_{name}"
    header = (folder / "part1.csv").read_text().splitlines()[0]
    _write_csv(folder / "part0.csv", header, [])
    pd.testing.assert_frame_equal(analyzer.load_all_datasets()[name], expected)


def test_header_only_chunk_still_requires_all_columns(tmp_path):
    _write_chunks(tmp_path)
    chunk = tmp_path / "data/raw/api_data_aadhar_enrolment/part0.csv"
    _write_csv(chunk, "date,state", [])
    with pytest.raises(ValueError, match="part0.csv: missing columns"):
        UIDAIAnalyzer(tmp_path).load_all_datasets()


@pytest.mark.parametrize("name", AGE_FIELDS)
def test_state_filter_cannot_replace_a_dataset_with_no_usable_rows(tmp_path, name, capsys):
    _write_chunks(tmp_path)
    analyzer = UIDAIAnalyzer(tmp_path)
    folder = tmp_path / "data/raw" / f"api_data_aadhar_{name}"
    first = folder / "part1.csv"
    first.write_text(first.read_text().replace(",Goa,", ",100000,"))
    previous = analyzer.load_all_datasets()
    assert previous[name]["state"].tolist() == ["Goa"]
    capsys.readouterr()

    last = folder / "part2.csv"
    last.write_text(last.read_text().replace(",Goa,", ",,"))
    with pytest.raises(ValueError, match=rf"{folder.name}: no rows .*state"):
        analyzer.load_all_datasets()
    assert analyzer.data is previous
    assert "CLEANED SUCCESSFULLY" not in capsys.readouterr().out


def test_district_padding_does_not_split_state_totals_across_chunks(tmp_path):
    for name, fields in AGE_FIELDS.items():
        folder = tmp_path / "data" / "raw" / f"api_data_aadhar_{name}"
        folder.mkdir(parents=True)
        header = "date,state,district,pincode," + ",".join(fields)
        counts = ",".join(["3"] * len(fields))
        _write_csv(folder / "one.csv", header, [
            f"01-03-2025,Goa,North District,111111,{counts}",
            f"01-03-2025,Assam,North District,222222,{counts}",
        ])
        _write_csv(folder / "two.csv", header, [
            f'02-03-2025,Goa,"  North District\t",111111,{counts}',
            f"02-03-2025,Goa,,333333,{counts}",
        ])

    analyzer = UIDAIAnalyzer(base_dir=tmp_path)
    data = analyzer.load_all_datasets()
    stats = analyzer.basic_statistics()
    for name, frame in data.items():
        assert stats[name]["districts"] == 2
        assert frame["district"].isna().sum() == 1
        totals = frame.groupby(["state", "district"], observed=True)[AGE_FIELDS[name][0]].sum()
        assert totals.to_dict() == {("Goa", "North District"): 6, ("Assam", "North District"): 3}
