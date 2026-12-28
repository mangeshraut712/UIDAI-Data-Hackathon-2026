"""Coverage shared by the two summary infographics."""

import pandas as pd


def _complete_pair(state, district):
    return bool(str(state).strip() and str(district).strip())


def observed_states(frame):
    return {state for state in frame["state"].dropna().unique() if str(state).strip()}


def observed_districts(frame):
    """Check distinct keys rather than scanning repeated labels in Python."""
    pairs = frame[["state", "district"]].drop_duplicates().dropna()
    return {key for key in pairs.itertuples(index=False, name=None) if _complete_pair(*key)}


def district_totals(frame):
    totals = frame.groupby(["state", "district"], observed=True)["total"].sum()
    return totals.loc[[_complete_pair(*key) for key in totals.index]]


def dataset_coverage(*frames):
    """Count observed state/district pairs and calendar months across sources."""
    states, districts, months = set(), set(), set()
    for frame in frames:
        states.update(observed_states(frame))
        districts.update(observed_districts(frame))
        if "date" in frame:
            dates = pd.to_datetime(frame["date"].dropna().unique())
            months.update(dates.to_period("M"))
    return sum(map(len, frames)), len(states), len(districts), str(len(months)) if months else "N/A"
