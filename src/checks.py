"""
Step 2: checks of the data and of the model parameters that do NOT use the
Bayesian fit. They are used to CHECK the posterior, never as priors.

  - Evening decays: once the room is empty (o = 0) the model says
        C - Cout = (C0 - Cout) * exp(-lam * t),
    so each evening gives its own lam. I estimate it from CO2 and, when the
    file has it, from the humidity ratio: two gases, two different sensors.
    If they agree, the value (and its change from day to day) is real.
  - Night minima: after many hours empty the room reads close to Cout, so
    the night minimum is an upper bound for Cout (as read by the sensor).
  - Temperature drops: an open window in winter makes the room temperature
    fall by degrees within minutes; small drops mean the windows stayed closed.
"""

import numpy as np
import pandas as pd


def split_into_episodes(df, mask):
    """Split df into pieces of consecutive minutes where mask is True (a list of DataFrames)."""
    # The id increases by one every time mask changes value or a minute is missing,
    # so consecutive minutes with the same value share the same id.
    episode_id = ((mask != mask.shift()) | (df["date"].diff() != pd.Timedelta("1min"))).cumsum()
    return [episode for _, episode in df[mask].groupby(episode_id[mask])]


def fit_decay(values, lag_minutes=10):
    """
    Fit an exponential decay without assuming the final level.

    From the exact solution with the room empty:
        x(t + lag) = a * x(t) + b,   a = exp(-lam * lag),  b = level * (1 - a)
    A straight-line fit of x(t + lag) against x(t) gives a and b, so
        lam   = -log(a) / lag        (lag in hours)
        level = b / (1 - a)          (where the decay is heading: Cout for CO2)
    """
    x = np.asarray(values)
    a, b = np.polyfit(x[:-lag_minutes], x[lag_minutes:], 1)
    return -np.log(a) / (lag_minutes / 60), b / (1 - a)


def evening_decays(datasets, hours=3, first_hour=17):
    """lam of every evening decay (room empty from after first_hour for at least `hours` hours)."""
    rows = []
    for name, df in datasets.items():
        for episode in split_into_episodes(df, df["Occupancy"] == 0):
            starts_in_evening = episode["date"].iloc[0].hour >= first_hour
            if not starts_in_evening or len(episode) < hours * 60:
                continue
            first = episode.iloc[:hours * 60 + 1]
            lam_co2, level_co2 = fit_decay(first["CO2"])
            lam_w = fit_decay(1000 * first["HumidityRatio"])[0] if "HumidityRatio" in df else np.nan
            rows.append({"file": name, "start": first["date"].iloc[0],
                         "lam_from_CO2": round(lam_co2, 2), "lam_from_humidity": round(lam_w, 2),
                         "CO2_level_ppm": round(level_co2)})
    return pd.DataFrame(rows)


def night_minima(datasets, first_hour=1, last_hour=6):
    """Lowest CO2 (and humidity ratio, if present) between first_hour and last_hour, per night."""
    rows = []
    for name, df in datasets.items():
        night = df[(df["date"].dt.hour >= first_hour) & (df["date"].dt.hour < last_hour)]
        for day, d in night.groupby(night["date"].dt.date):
            row = {"file": name, "night_of": day, "weekday": f"{day:%a}", "min_CO2": round(d["CO2"].min())}
            if "HumidityRatio" in d:
                row["min_humidity_g_per_kg"] = round(1000 * d["HumidityRatio"].min(), 2)
            rows.append(row)
    return pd.DataFrame(rows)


def largest_temperature_drop(datasets, minutes=10):
    """Largest fall of the room temperature in `minutes` minutes while people are in, per file."""
    rows = []
    for name, df in datasets.items():
        fall = -df["Temperature"].diff(minutes)
        fall[df["date"].diff(minutes) != pd.Timedelta(minutes=minutes)] = np.nan    # not across a gap
        rows.append({"file": name, "largest_drop_C": round(fall[df["Occupancy"] == 1].max(), 2)})
    return pd.DataFrame(rows)
