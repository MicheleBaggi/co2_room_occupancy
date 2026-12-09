"""
Task 2: predict the CO2 of a file the model has never seen.

Information used from the new file: the timestamps, the occupancy label of
every minute, and the FIRST CO2 reading (starting point). Nothing else.

For each posterior draw of the final model:
  - Cout comes from the draw;
  - every new calendar day gets a new lam, every clock hour a new g, drawn
    from the common distributions learned in task 1 (typical value x a
    LogNormal factor with the learned spread): the wind and the number of
    people of days the model has not seen are unknown;
  - free run of the whole file from the first reading.
Then measurement noise (Normal with the draw's sigma) is added, so the band
describes where a *reading* should fall, not only the room average.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bayes_fit import draws_of, day_key, hour_key
from src.co2_model import ROOM_VOLUME_M3, simulate, time_steps


def new_period_parameters(df, idata, n_draws, rng):
    """Cout (n_draws,), lam and g per minute (n_minutes, n_draws) for unseen days."""
    pick = rng.choice(len(draws_of(idata, "Cout")), size=n_draws, replace=False)
    cout = draws_of(idata, "Cout")[pick]

    # One new lam per calendar day of the new file, for each draw
    days = sorted(set(day_key(df["date"])))
    lam_new = (draws_of(idata, "lam_typical")[pick]
               * np.exp(draws_of(idata, "lam_spread")[pick] * rng.standard_normal((len(days), n_draws))))
    # One new g per clock hour of the new file, for each draw
    # (hours with nobody inside get a value too, but it is multiplied by o = 0)
    hours = sorted(set(hour_key(df["date"])))
    g_new = (draws_of(idata, "g_typical")[pick]
             * np.exp(draws_of(idata, "g_spread")[pick] * rng.standard_normal((len(hours), n_draws))))

    day_of_minute = [days.index(d) for d in day_key(df["date"])]
    hour_of_minute = [hours.index(h) for h in hour_key(df["date"])]
    return cout, lam_new[day_of_minute], g_new[hour_of_minute]


# ---------------------------------------------------------------------------
# The open door (physics prior, nothing fitted)
# ---------------------------------------------------------------------------
# Air exchanged through an open door between two spaces at slightly different
# temperatures (buoyancy-driven two-way flow through a large opening):
#     Q = (Cd * W / 3) * sqrt(g * H^3 * dT / T)
# Door W x H = 0.9 x 2.0 m (assumed, standard office door), Cd ~ 0.6,
# T ~ 294 K, dT = room - corridor temperature difference (unknown, 0.1-2 K).
DOOR_WIDTH_M, DOOR_HEIGHT_M, DISCHARGE_COEFFICIENT = 0.9, 2.0, 0.6
# Prior for the extra air-change rate with the door open, from the formula
# (see door_air_changes): median 3 /h, 95% range ~1.5-6 /h.
DOOR_LAM_MEDIAN, DOOR_LAM_LOG_SD = 3.0, 0.35
# The air coming in through the door is corridor air: CO2 above Cout by
# an unknown amount, prior uniform 0-150 ppm (other offices, people walking by).
CORRIDOR_EXCESS_MAX_PPM = 150


def door_air_changes(delta_t_kelvin):
    """Extra air changes per hour through the open door, from the formula above."""
    flow_m3_per_s = (DISCHARGE_COEFFICIENT * DOOR_WIDTH_M / 3
                     * np.sqrt(9.81 * DOOR_HEIGHT_M ** 3 * delta_t_kelvin / 294))
    return flow_m3_per_s * 3600 / ROOM_VOLUME_M3


def add_open_door(df, cout, lam, door_open, rng):
    """
    Combine the window/leak ventilation (lam, Cout) with the open door
    (lam_door, corridor air) into one air-change rate and one incoming CO2:
        lam_total = lam + lam_door
        C_in      = (lam * Cout + lam_door * C_corridor) / lam_total
    so that co2_model.step can be used unchanged. lam_door and the corridor
    excess are drawn once per calendar day and draw (the temperature
    difference with the corridor changes from day to day).
    door_open: boolean array, one value per minute.
    """
    n_minutes, n_draws = len(df), len(cout)
    lam = np.broadcast_to(lam, (n_minutes, n_draws))          # per minute and draw
    days = sorted(set(day_key(df["date"])))
    day_of_minute = [days.index(d) for d in day_key(df["date"])]

    lam_door = DOOR_LAM_MEDIAN * np.exp(DOOR_LAM_LOG_SD * rng.standard_normal((len(days), n_draws)))
    corridor = cout + rng.uniform(0, CORRIDOR_EXCESS_MAX_PPM, size=(len(days), n_draws))
    lam_door = lam_door[day_of_minute] * np.asarray(door_open, dtype=float)[:, None]
    corridor = corridor[day_of_minute]

    lam_total = lam + lam_door
    c_in = (lam * cout + lam_door * corridor) / lam_total
    return c_in, lam_total


def predict_file(df, idata, n_draws=1000, seed=0, door_open=None):
    """
    Predictive draws for every minute of df: array (n_minutes, n_draws).
    Uses only df['date'], df['Occupancy'] and the first value of df['CO2'],
    plus, if given, door_open (one True/False per minute, external information).
    """
    rng = np.random.default_rng(seed)
    cout, lam, g = new_period_parameters(df, idata, n_draws, rng)
    if door_open is not None:
        cout, lam = add_open_door(df, cout, lam, door_open, rng)
    runs = simulate(df["CO2"].iloc[0], df["Occupancy"], lam, cout, g, dt=time_steps(df["date"]))
    sigma = draws_of(idata, "sigma")[rng.choice(len(draws_of(idata, "sigma")), size=n_draws)]
    return runs + sigma * rng.standard_normal(runs.shape)


def summarise_predictions(df, runs):
    """Add the point prediction (median) and the 90% band to a copy of df."""
    out = df.copy()
    out["predicted"] = np.median(runs, axis=1)
    out["band_low"], out["band_high"] = np.percentile(runs, [5, 95], axis=1)
    out["within_25pct"] = (out["predicted"] - out["CO2"]).abs() <= 0.25 * out["CO2"]
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def scores(measured, predicted):
    """The assignment's criterion and the mean error (> 0: the prediction is too high)."""
    error = predicted - measured
    return {"n_minutes": len(measured),
            "pct_within_25pct": round(100 * np.mean(np.abs(error) <= 0.25 * measured), 1),
            "mean_error_ppm": round(np.mean(error))}


def evaluation_table(predictions, trusted, trusted_label, cout_constant):
    """
    One row per (prediction, subset of minutes).
    predictions   : dict {name: DataFrame from summarise_predictions}
    trusted       : boolean array, True where the CO2 reading can be trusted
                    (the days before the sensor failed)
    trusted_label : name of that subset in the table
    cout_constant : the no-model prediction "always Cout"
    """
    first = next(iter(predictions.values()))
    occupied = (first["Occupancy"] == 1).to_numpy()
    trusted = np.asarray(trusted, dtype=bool)
    subsets = {"all minutes": np.ones(len(first), dtype=bool),
               trusted_label: trusted,
               f"{trusted_label}, occupied": trusted & occupied,
               f"{trusted_label}, empty": trusted & ~occupied}
    rows = []
    for subset_name, mask in subsets.items():
        measured = first["CO2"].to_numpy()[mask]
        for name, p in predictions.items():
            rows.append({"prediction": name, "minutes": subset_name,
                         **scores(measured, p["predicted"].to_numpy()[mask])})
        rows.append({"prediction": f"always Cout ({cout_constant:.0f})", "minutes": subset_name,
                     **scores(measured, np.full(mask.sum(), cout_constant))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

@plt.rc_context({"font.size": 7})     # small figure for the report
def plot_prediction(predictions, trusted, out_path, title):
    """
    Measured CO2 and, for each prediction in the dict, its median and 90% band.
    The strip below marks the minutes missed (> 25%) by the LAST prediction.
    """
    colors = ["tab:green", "tab:purple", "tab:blue"]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True,
                             gridspec_kw={"height_ratios": [5, 1]})
    ax = axes[0]
    for (name, p), color in zip(predictions.items(), colors):
        ax.fill_between(p["date"], p["band_low"], p["band_high"], color=color, alpha=0.18)
        ax.plot(p["date"], p["predicted"], color=color, linewidth=1, label=f"{name}: median, 90% band")
    last_name, prediction = list(predictions.items())[-1]
    ax.plot(prediction["date"], prediction["CO2"], color="black", linewidth=0.7, label="measured")
    suspect = prediction[~np.asarray(trusted, dtype=bool)]
    ax.scatter(suspect["date"], suspect["CO2"], s=2, color="red", label="measured, not trusted")
    ax.fill_between(prediction["date"], 0, 1, where=prediction["Occupancy"] == 1,
                    color="tab:orange", alpha=0.15, transform=ax.get_xaxis_transform())
    ax.axhline(1000, color="red", linestyle="--", linewidth=0.7)
    ax.set_ylabel("CO2 [ppm]")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=6, markerscale=4)

    miss = ~prediction["within_25pct"]
    axes[1].fill_between(prediction["date"], 0, 1, where=miss, color="tab:red", step="post")
    axes[1].set_yticks([])
    axes[1].set_ylabel(f"miss >25%\n{last_name}", fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {out_path}")
