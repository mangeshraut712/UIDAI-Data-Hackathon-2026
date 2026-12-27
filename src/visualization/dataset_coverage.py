"""Coverage shared by the two summary infographics."""

import pandas as pd


def dataset_coverage(*frames):
    """Count observed state/district pairs and calendar months across sources."""
    states, districts, months = set(), set(), set()
    for frame in frames:
        states.update(frame["state"].dropna().unique())
        pairs = frame[["state", "district"]].drop_duplicates().dropna()
        districts.update(pairs.itertuples(index=False, name=None))
        if "date" in frame:
            dates = pd.to_datetime(frame["date"].dropna().unique())
            months.update(dates.to_period("M"))
    return sum(map(len, frames)), len(states), len(districts), str(len(months)) if months else "N/A"
