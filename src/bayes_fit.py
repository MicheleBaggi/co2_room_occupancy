"""
Task 1: Bayesian fit of the CO2 model with PyMC.

Likelihood: the data are cut into 10-minute windows aligned to the clock
(08:00-08:10, 08:10-08:20, ...). For each window I start from the measured
CO2 at its start, apply the exact one-minute solution (co2_model.step) ten
times with the real occupancy labels, and compare with the measured CO2 at
its end:
    C(t+10) ~ Normal( 10 x step(...) from C(t), sigma )
Why 10 minutes and not 1: on flat nights the sensor noise on the starting
value of a one-minute pair looks like a very fast return to Cout and biases
lam upwards; over 10 minutes the real change is 10 times larger, the noise
the same.

Two models:
  base : one lam, one g for everything (the model of the assignment).
  final: lam per calendar day, g per occupied clock hour, both drawn from a
         common distribution. Reason: the evening decays show that lam changes
         between days (with the wind), and the 0/1 label hides 1 to 3 people.

Priors (where each value comes from):
  Cout  ~ Normal(420, 30) ppm      outdoor CO2 was ~400 ppm in 2015 and a little
                                   higher near the ground in a city in winter;
                                   +-30 ppm = sensor accuracy (paper, Table 2)
  lam   ~ LogNormal(log 1, 0.7) /h the paper gives no ventilation data: typical
                                   range from rooms ventilated only by leaks
                                   (a few tenths per hour) to mechanically
                                   ventilated offices (a few per hour)
  g     ~ LogNormal(log 400, 0.5)  a seated adult exhales ~18 L of CO2 per hour;
                                   in the 72 m3 room (paper) that is ~250 ppm/h
                                   per person; 1 to 3 people (paper: usually 2)
  sigma ~ HalfNormal(10) ppm       reading noise (sensor resolution 1 ppm, paper)
                                   plus model error over 10 minutes
In the final model the lam and g priors are those of the *typical* value, and
the spread between days/hours on the log scale gets HalfNormal(0.5)
(a factor ~1.6 between days is typical, a factor 2.7 is possible).
"""

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

from src.co2_model import step, simulate
from src.load_data import flag_spikes

WINDOW_MINUTES = 10

PRIOR_COUT_MEAN, PRIOR_COUT_SD = 420, 30
PRIOR_LAM_MEDIAN, PRIOR_LAM_LOG_SD = 1.0, 0.7
PRIOR_G_MEDIAN, PRIOR_G_LOG_SD = 400, 0.5
PRIOR_SIGMA_SD = 10
PRIOR_SPREAD_SD = 0.5


def day_key(dates):
    return pd.Series(dates).dt.strftime("%Y-%m-%d").to_numpy()


def hour_key(dates):
    return pd.Series(dates).dt.strftime("%Y-%m-%d %H").to_numpy()


# ---------------------------------------------------------------------------
# Data for the fit
# ---------------------------------------------------------------------------

def prepare_windows(datasets, minutes=WINDOW_MINUTES):
    """
    Cut every file into windows of `minutes` minutes that start at hh:00,
    hh:10, ... Returns
      windows   : DataFrame with start, day, hour, c_start, c_end
      occupancy : array (n_windows, minutes), the label of each minute
    Windows whose start or end reading is a spike, or with missing minutes
    inside, are dropped. Windows never cross from one file to the next.
    """
    windows, occupancy, n_spikes, n_gaps = [], [], 0, 0
    for name, df in datasets.items():
        spike = flag_spikes(df).to_numpy()
        n_spikes += spike.sum()
        dates = df["date"].to_numpy()
        co2 = df["CO2"].to_numpy()
        labels = df["Occupancy"].to_numpy()
        starts = np.where(df["date"].dt.minute.to_numpy() % minutes == 0)[0]
        for s in starts:
            e = s + minutes
            if e >= len(df) or spike[s] or spike[e]:
                continue
            if dates[e] - dates[s] != np.timedelta64(minutes, "m"):    # missing minutes inside
                n_gaps += 1
                continue
            windows.append({"file": name, "start": df["date"].iloc[s],
                            "c_start": co2[s], "c_end": co2[e]})
            occupancy.append(labels[s:e])
    windows = pd.DataFrame(windows)
    windows["day"] = day_key(windows["start"])
    windows["hour"] = hour_key(windows["start"])
    print(f"Fitting data: {len(windows)} windows of {minutes} minutes ({n_spikes} spike minutes left out, "
          f"{n_gaps} windows with missing minutes left out)")
    return windows, np.array(occupancy, dtype=float)


def occupied_hours(datasets):
    """Every clock hour (e.g. '2015-02-03 09') with at least one occupied minute."""
    hours = set()
    for df in datasets.values():
        hours.update(hour_key(df.loc[df["Occupancy"] == 1, "date"]))
    return sorted(hours)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def hierarchical(name, prior_median, prior_log_sd, spread_sd, dims):
    """
    One value per group (day or hour) around a typical value:
        value_group = typical * exp(spread * z_group),  z_group ~ Normal(0, 1)
    This "non-centred" way of writing it is the same model but much easier
    for the sampler.
    """
    typical = pm.LogNormal(f"{name}_typical", mu=np.log(prior_median), sigma=prior_log_sd)
    spread = pm.HalfNormal(f"{name}_spread", spread_sd)
    z = pm.Normal(f"{name}_z", 0, 1, dims=dims)
    return pm.Deterministic(name, typical * pm.math.exp(spread * z), dims=dims)


def predict_window_end(c_start, occupancy, lam, cout, g):
    """Apply the exact one-minute solution once per minute of the window."""
    c = c_start
    for minute in range(occupancy.shape[1]):
        c = step(c, occupancy[:, minute], lam, cout, g)
    return c


def build_model(windows, occupancy, hours, kind, prior_width=1.0):
    """
    kind = 'base' or 'final' (see the top of this file).
    prior_width multiplies every prior width (2 = all priors twice as wide):
    used to check how much the results depend on the priors.
    """
    w = prior_width
    days = sorted(windows["day"].unique())
    day_index = windows["day"].map({d: i for i, d in enumerate(days)}).to_numpy()
    # Windows in an hour with nobody present get index 0: their g is multiplied by o = 0.
    hour_index = windows["hour"].map({h: i for i, h in enumerate(hours)}).fillna(0).astype(int).to_numpy()

    with pm.Model(coords={"day": days, "hour": hours}) as model:
        cout = pm.Normal("Cout", PRIOR_COUT_MEAN, PRIOR_COUT_SD * w)
        sigma = pm.HalfNormal("sigma", PRIOR_SIGMA_SD * w)

        if kind == "base":
            lam = pm.LogNormal("lam", mu=np.log(PRIOR_LAM_MEDIAN), sigma=PRIOR_LAM_LOG_SD * w)
            g = pm.LogNormal("g", mu=np.log(PRIOR_G_MEDIAN), sigma=PRIOR_G_LOG_SD * w)
            lam_window, g_window = lam, g
        else:   # final model: lam per day, g per occupied clock hour
            lam = hierarchical("lam", PRIOR_LAM_MEDIAN, PRIOR_LAM_LOG_SD * w, PRIOR_SPREAD_SD * w, dims="day")
            g = hierarchical("g", PRIOR_G_MEDIAN, PRIOR_G_LOG_SD * w, PRIOR_SPREAD_SD * w, dims="hour")
            lam_window, g_window = lam[day_index], g[hour_index]

        predicted = predict_window_end(windows["c_start"].to_numpy(), occupancy,
                                       lam_window, cout, g_window)
        pm.Normal("C_end", mu=predicted, sigma=sigma, observed=windows["c_end"].to_numpy())
    return model


def fit(model, seed, draws=2000, tune=1000, chains=4, target_accept=0.95):
    """
    Sample the posterior with NUTS (4 chains, 1000 tuning steps then 2000 draws each).
    target_accept = 0.95 (default 0.8) makes the sampler take smaller steps,
    which removes the few divergences of the hierarchical model.
    """
    with model:
        return pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed,
                         target_accept=target_accept, progressbar=False)


# ---------------------------------------------------------------------------
# Did the sampler work?
# ---------------------------------------------------------------------------

def sampler_report(idata, kind, label):
    """Print the divergences, max R-hat and min ESS; return the summary table (mean, sd, 90% interval, ESS, R-hat)."""
    var_names = scalar_names(kind) + ([] if kind == "base" else ["lam", "g"])
    summary = az.summary(idata, var_names=var_names, ci_prob=0.9)
    divergences = int(idata.sample_stats["diverging"].sum())
    print(f"\n{label}: divergences = {divergences}, max R-hat = {summary['r_hat'].max():.3f}, "
          f"min bulk ESS = {summary['ess_bulk'].min():.0f}  (want 0, < 1.01, > 400)")
    return summary


def prior_sensitivity(fits_by_width, evening_decays):
    """
    Compare the main results of the final model fitted with normal and wider priors.
    fits_by_width: {prior_width: idata}. If the numbers barely move, the data
    (not the priors) decide them.
    """
    rows = []
    for width, idata in fits_by_width.items():
        days = list(idata.posterior["day"].values)
        lam = draws_of(idata, "lam")
        row = {"prior_width": width}
        for name in ["Cout", "sigma", "lam_typical", "lam_spread", "g_typical", "g_spread"]:
            row[name] = round(draws_of(idata, name).mean(), 3 if "spread" in name or "lam" in name else 1)
        for _, decay in evening_decays.iterrows():
            day = decay["start"].strftime("%Y-%m-%d")
            row[f"lam {day[5:]}"] = round(lam[:, days.index(day)].mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def draws_of(idata, name):
    """All posterior draws of one variable, chains stacked: (n_draws,) or (n_draws, n_groups)."""
    values = idata.posterior[name].values          # (chain, draw, ...)
    return values.reshape((-1,) + values.shape[2:])


def scalar_names(kind):
    """The main one-number parameters of each model (for tables and plots)."""
    if kind == "base":
        return ["Cout", "lam", "g", "sigma"]
    return ["Cout", "sigma", "lam_typical", "lam_spread", "g_typical", "g_spread"]


def plot_traces(idata, var_names, out_path):
    """Left: trace of each chain (should look like overlapping 'hairy caterpillars').
    Right: posterior histogram of each chain (should overlap)."""
    fig, axes = plt.subplots(len(var_names), 2, figsize=(11, 2.0 * len(var_names)))
    for row, name in zip(axes, var_names):
        values = idata.posterior[name].values      # (chain, draw)
        for chain in range(values.shape[0]):
            row[0].plot(values[chain], linewidth=0.4)
            row[1].hist(values[chain], bins=40, histtype="step", density=True)
        row[0].set_ylabel(name)
    axes[0, 0].set_title("trace per chain")
    axes[0, 1].set_title("posterior per chain")
    axes[-1, 0].set_xlabel("draw")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


# ---------------------------------------------------------------------------
# Is the posterior physically sensible? (checks with independent estimates)
# ---------------------------------------------------------------------------

def compare_with_independent_estimates(fits, evening_decays, night_minima):
    """
    One row per model: Cout vs the night minima, and lam of each day with an
    evening decay vs lam measured on that decay (from CO2 and from humidity).
    """
    rows = []
    for kind, idata in fits.items():
        row = {"model": kind,
               "Cout_mean": round(draws_of(idata, "Cout").mean()),
               "night_min_range": f"{night_minima.min():.0f}-{night_minima.max():.0f}",
               "sigma_ppm": round(draws_of(idata, "sigma").mean(), 1)}
        lam = draws_of(idata, "lam")
        for _, decay in evening_decays.iterrows():
            day = decay["start"].strftime("%Y-%m-%d")
            if kind == "base":
                value = lam.mean()
            else:
                value = lam[:, list(idata.posterior["day"].values).index(day)].mean()
            row[f"lam {day[5:]}"] = round(value, 2)
        rows.append(row)
    measured = {"model": "evening decay (CO2 / humidity)", "Cout_mean": "", "night_min_range": "",
                "sigma_ppm": ""}
    for _, decay in evening_decays.iterrows():
        measured[f"lam {decay['start']:%m-%d}"] = f"{decay['lam_from_CO2']:.2f} / {decay['lam_from_humidity']:.2f}"
    rows.append(measured)
    return pd.DataFrame(rows)



