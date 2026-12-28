"""Draw only the intervals covered by consecutive observations."""

import numpy as np
import pandas as pd


def plot_observed(axis, periods, totals, *, color, shade=True, **style):
    """Plot sorted daily or monthly periods with one separator per gap."""
    monthly = isinstance(periods, pd.PeriodIndex)
    calendar = periods if monthly else pd.DatetimeIndex(periods).to_period("D")
    x = calendar.asi8 if monthly else np.asarray(periods)
    y = np.asarray(totals, dtype=float)
    breaks = np.flatnonzero(np.diff(calendar.asi8) > 1) + 1
    if len(breaks):
        # Duplicate the next x coordinate only for the invisible NaN separator.
        x = np.insert(x, breaks, x[breaks])
        y = np.insert(y, breaks, np.nan)
    if len(breaks) or len(y) == 1:
        style.setdefault("marker", "o")
        style.setdefault("markersize", 3)
    if shade:
        axis.fill_between(x, y, alpha=0.3, color=color)
    axis.plot(x, y, color=color, **style)


def month_ticks(positions):
    # Keep the endpoints and leave room for labels even when observations cluster.
    ticks = [0] if len(positions) else []
    if len(positions) > 1:
        spacing = (positions[-1] - positions[0]) / 12
        for i in range(1, len(positions) - 1):
            if (positions[i] - positions[ticks[-1]] >= spacing
                    and positions[-1] - positions[i] >= spacing):
                ticks.append(i)
        ticks.append(len(positions) - 1)
        if len(ticks) > 12:  # Twelve equal intervals include thirteen endpoints.
            ticks.pop(len(ticks) // 2)
    return ticks
