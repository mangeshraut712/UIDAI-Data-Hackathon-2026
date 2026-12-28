"""Preserve exact pincode keys before combining CSV chunks."""

import pytest

from src.analysis.comprehensive_analysis import UIDAIAnalyzer


def write_sources(root):
    columns = {
        "enrolment": "age_0_5,age_5_17,age_18_greater",
        "demographic": "demo_age_5_17,demo_age_17_",
        "biometric": "bio_age_5_17,bio_age_17_",
    }
    for name, fields in columns.items():
        directory = root / "data/raw" / f"api_data_aadhar_{name}"
        directory.mkdir(parents=True)
        counts = ",".join("1" for field in fields.split(","))
        (directory / "part.csv").write_text(
            f"date,state,district,pincode,{fields}\n"
            f"01-02-2025,Goa,North,111111,{counts}\n"
            f"02-02-2025,Goa,South,222222,{counts}\n"
        )


@pytest.mark.parametrize("name", ["enrolment", "demographic", "biometric"])
@pytest.mark.parametrize("invalid", ["111111.000000000001", "-1", "2147483648", "", "1.2"])
def test_invalid_pincode_identifies_source_and_preserves_previous_load(tmp_path, name, invalid):
    write_sources(tmp_path)
    analyzer = UIDAIAnalyzer(tmp_path)
    previous = analyzer.load_all_datasets()
    path = tmp_path / "data/raw" / f"api_data_aadhar_{name}" / "part.csv"
    path.write_text(path.read_text().replace("222222", invalid))
    with pytest.raises(ValueError, match=rf"{path.parent.name}/part.csv: .*pincode"):
        analyzer.load_all_datasets()
    assert analyzer.data is previous


@pytest.mark.parametrize("raw", ["222222", "222222.0", "2.22222e5"])
def test_exact_pincodes_keep_integer_storage(tmp_path, raw):
    write_sources(tmp_path)
    path = tmp_path / "data/raw/api_data_aadhar_enrolment/part.csv"
    path.write_text(path.read_text().replace("222222", raw))
    codes = UIDAIAnalyzer(tmp_path).load_all_datasets()["enrolment"]["pincode"]
    assert codes.tolist() == [111111, 222222]
    assert codes.dtype == "int32"
