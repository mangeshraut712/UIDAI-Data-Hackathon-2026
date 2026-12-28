import pandas as pd

from src.preprocessing.data_loader import load_data, save_processed_data


def test_xlsx_round_trip(tmp_path):
    records = pd.DataFrame({"state": ["Goa", "Kerala"], "count": [42, 0]})
    path = tmp_path / "report.xlsx"

    save_processed_data(records, path, format="excel")

    pd.testing.assert_frame_equal(load_data(path), records)
