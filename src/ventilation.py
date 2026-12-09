"""
Task 3: on one day (9 Feb), the smallest constant increase of the air-change
rate, from the first occupied minute, that keeps the room below 1000 ppm all
day, with probability >= 90%.

"The day as it happened" = the final model with that day's lam, its hourly g and
Cout (all from the posterior), the real occupancy labels, and the measured
CO2 at the first occupied minute as the start.

For every posterior draw I find the smallest increase `delta` that keeps the
simulated maximum below the limit. More ventilation means lower CO2 at every
minute, so "stays below" switches from False to True exactly once as delta
grows: the smallest delta can be found by bisection. Across draws I get a
distribution of deltas; P(stay below | delta) = share of draws whose needed
delta is <= delta. The answer is the 90th percentile.
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bayes_fit import draws_of, hour_key
from src.co2_model import ROOM_VOLUME_M3, simulate, time_steps

LIMIT_PPM = 1000


def day_from_first_occupied_minute(df, day):
    """Rows of one calendar day, from the first occupied minute to midnight."""
    one_day = df[df["date"].dt.strftime("%Y-%m-%d") == day].reset_index(drop=True)
    first_occupied = one_day.index[one_day["Occupancy"] == 1][0]
    return one_day.iloc[first_occupied:].reset_index(drop=True)


def smallest_delta(simulate_with_delta, n_draws, low=0.0, high=10.0, iterations=30):
    """
    Bisection, for all draws at once. simulate_with_delta(delta) must return
    the CO2 (n_minutes, n_draws) when the air-change rate is increased by
    delta (an array with one value per draw). Returns the smallest delta per
    draw that keeps the maximum below LIMIT_PPM (to ~1e-8 /h).
    """
    low = np.full(n_draws, low)
    high = np.full(n_draws, high)
    for _ in range(iterations):
        middle = (low + high) / 2
        stays_below = simulate_with_delta(middle).max(axis=0) < LIMIT_PPM
        high = np.where(stays_below, middle, high)    # enough: try less
        low = np.where(stays_below, low, middle)      # not enough: need more
    return high


def model_parameters_for_day(day_df, idata):
    """Cout, lam of the day (n_draws,), and g per minute (n_minutes, n_draws), from the final model."""
    days = list(idata.posterior["day"].values)
    hours = list(idata.posterior["hour"].values)
    day = day_df["date"].iloc[0].strftime("%Y-%m-%d")
    lam = draws_of(idata, "lam")[:, days.index(day)]
    hour_index = [hours.index(h) if h in hours else 0 for h in hour_key(day_df["date"])]
    g = draws_of(idata, "g")[:, hour_index].T
    return draws_of(idata, "Cout"), lam, g


def run_day(day_df, idata, delta, excess_factor=1.0):
    """
    Simulated CO2 of the day for every draw, with lam + delta.
    excess_factor: "what if the sensor read the rise above Cout wrongly?"
    If the true rise is excess_factor x the measured one, the true source is
    excess_factor x g (lam does not change: a decay rate does not depend on scale),
    and the day starts at Cout + excess_factor x (measured start - Cout).
    """
    cout, lam, g = model_parameters_for_day(day_df, idata)
    c_start = cout + excess_factor * (day_df["CO2"].iloc[0] - cout)
    return simulate(c_start, day_df["Occupancy"], lam + delta, cout, excess_factor * g,
                    dt=time_steps(day_df["date"]))


def needed_increase(day_df, idata, excess_factor=1.0):
    """Smallest delta that keeps the day below the limit, for every posterior draw."""
    n_draws = len(draws_of(idata, "Cout"))
    return smallest_delta(lambda delta: run_day(day_df, idata, delta, excess_factor), n_draws)


def sensor_what_if(day_df, idata, factors=(0.92, 1.0, 1.08)):
    """
    The 90% answer if the sensor read the CO2 above Cout too high (factor < 1)
    or too low (factor > 1). 0.92-1.08 ~ the datasheet accuracy at the 9 Feb
    peak (+-(5% + 30 ppm) at ~2000 ppm).
    """
    rows = [{"excess_factor": k,
             "delta_90pct_per_h": round(np.percentile(needed_increase(day_df, idata, k), 90), 2)}
            for k in factors]
    return pd.DataFrame(rows)


def answer_table(deltas, lam_day):
    """The 90% answer, the lam of the day, and the answer as extra outdoor air per hour."""
    answer = np.percentile(deltas, 90)
    return pd.DataFrame([{"delta_90pct_per_h": round(answer, 2),
                          "lam_of_the_day": round(np.mean(lam_day), 2),
                          "extra_air_m3_per_h": round(answer * ROOM_VOLUME_M3)}])


@plt.rc_context({"font.size": 7})     # small figure for the report
def plot_day(day_df, idata, delta, out_path):
    """Measured day, the model as it happened, and the model with lam + delta."""
    as_it_was = run_day(day_df, idata, 0.0)
    with_more_air = run_day(day_df, idata, delta)
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    ax.plot(day_df["date"], day_df["CO2"], color="black", linewidth=0.8, label="measured")
    for runs, color, label in [(as_it_was, "tab:blue", "model, as it happened"),
                               (with_more_air, "tab:green", f"model, air-change rate +{delta:.2f} /h")]:
        low, median, high = np.percentile(runs, [5, 50, 95], axis=1)
        ax.fill_between(day_df["date"], low, high, color=color, alpha=0.25)
        ax.plot(day_df["date"], median, color=color, label=f"{label} (median, 90% band)")
    ax.fill_between(day_df["date"], 0, 1, where=day_df["Occupancy"] == 1, color="tab:orange",
                    alpha=0.12, transform=ax.get_xaxis_transform())
    ax.axhline(LIMIT_PPM, color="red", linestyle="--", linewidth=0.8)
    ax.set_ylabel("CO2 [ppm]")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title(f"{day_df['date'].iloc[0]:%A %d %b %Y} (orange = occupied)")
    ax.legend(fontsize=5.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


# ---------------------------------------------------------------------------
# Task 4: what was measured (no model)
# ---------------------------------------------------------------------------

def occupied_readings(df):
    """The CO2 readings of the minutes with people in."""
    return df.loc[df["Occupancy"] == 1, "CO2"]


def share_above_limit(groups):
    """For each group of readings: number of minutes and share above the limit."""
    return pd.DataFrame([{"group": label, "occupied_minutes": len(co2),
                          "pct_above_1000": round(100 * (co2 > LIMIT_PPM).mean(), 1)}
                         for label, co2 in groups.items()])


@plt.rc_context({"font.size": 7})     # small figure for the report
def plot_occupied_co2(groups, out_path):
    """
    One box per group (e.g. door closed / door open): CO2 readings while people are in.
    Box: the middle half of the readings, line = median; whiskers: lowest to highest reading.
    """
    table = share_above_limit(groups)
    labels = [f"{row.group}\n{row.pct_above_1000:.0f}% of the minutes above 1000 ppm" for row in table.itertuples()]
    fig, ax = plt.subplots(figsize=(6.4, 1.7))
    ax.boxplot(list(groups.values()), vert=False, widths=0.5, whis=(0, 100))
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.axvline(LIMIT_PPM, color="red", linestyle="--", linewidth=0.8)
    ax.set_xlabel("CO2 reading while people are in [ppm]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure: {out_path}")
