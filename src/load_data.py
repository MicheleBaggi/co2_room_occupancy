"""
Step 1: read the raw sensor files, clean them, save them in one format.

Every raw file is read with the same function, so all files end up
identical in structure:
    date (one row per minute, "YYYY-MM-DD HH:MM"), Temperature, Humidity,
    Light, CO2, HumidityRatio, Occupancy

Problems found in the raw files:
  1. The header has 7 names but each row has 8 values: the first value is a
     row number. I drop it.
  2. Some readings are stamped hh:mm:59 instead of hh:mm+1:00 (a logging
     artefact), so I round every timestamp to the nearest minute.
  3. CO2 spikes: a jump of more than 100 ppm away from the median of the 11
     minutes around it, coming back within minutes. No person or ventilation
     can do that in a room of 72 m3: these minutes are left out of the fit
     (flag_spikes). The CO2 values themselves are never changed.

A file from another room may have missing minutes (gaps). They are allowed:
the exact solution of the model works for any time step (co2_model.simulate).
"""

import matplotlib.pyplot as plt
import pandas as pd

SPIKE_WINDOW_MINUTES = 11
SPIKE_THRESHOLD_PPM = 100


def read_raw_file(path):
    """Read one raw file and return a DataFrame with a clean 'date' column."""
    df = pd.read_csv(path)

    # Because the header is one name shorter than the rows, pandas uses the
    # first value (the row number) as the index. It is not needed.
    df = df.reset_index(drop=True)

    # Convert text to datetime and round to the nearest minute
    # (e.g. 14:19:59 -> 14:20:00).
    df["date"] = pd.to_datetime(df["date"]).dt.round("min")

    # Time order, one reading per minute, no incomplete rows.
    return df.sort_values("date").drop_duplicates("date").dropna().reset_index(drop=True)


def check_clean_data(df, name):
    """Stop with an error if the occupancy is not 0/1; report the gaps (missing minutes)."""
    assert set(df["Occupancy"].unique()) <= {0, 1}, f"{name}: occupancy is not 0/1"

    steps = df["date"].diff()
    gaps = steps[steps > pd.Timedelta("1min")]
    gap_text = f", {len(gaps)} gaps (longest {gaps.max()})" if len(gaps) else ", no gaps"

    print(f"{name}: OK  {len(df)} readings, "
          f"{df['date'].iloc[0]} -> {df['date'].iloc[-1]}, "
          f"CO2 {df['CO2'].min():.0f}-{df['CO2'].max():.0f} ppm, "
          f"occupied {100 * df['Occupancy'].mean():.0f}% of the time{gap_text}")


def save_clean_file(df, path):
    """Save the cleaned data as a plain CSV with dates like '2015-02-02 14:20'."""
    df.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M")


def load_clean_file(path):
    """Read a cleaned CSV file (the format written by save_clean_file)."""
    return pd.read_csv(path, parse_dates=["date"])


def clean_all_files(raw_folder, clean_folder, file_names):
    """Clean every raw file, check it, and save it in the clean folder."""
    for name in file_names:
        df = read_raw_file(f"{raw_folder}/{name}")
        check_clean_data(df, name)
        save_clean_file(df, f"{clean_folder}/{name.replace('.txt', '.csv')}")


def flag_spikes(df):
    """True where the CO2 jumps away from the median of the 11 minutes around it by > 100 ppm."""
    local_median = df["CO2"].rolling(SPIKE_WINDOW_MINUTES, center=True, min_periods=1).median()
    return (df["CO2"] - local_median).abs() > SPIKE_THRESHOLD_PPM


def plot_co2_and_occupancy(datasets, out_path):
    """One panel per file: CO2 over time with the occupied minutes shaded."""
    fig, axes = plt.subplots(len(datasets), 1, figsize=(12, 3 * len(datasets)), squeeze=False)
    for ax, (name, df) in zip(axes[:, 0], datasets.items()):
        ax.plot(df["date"], df["CO2"], color="black", linewidth=0.8, label="CO2")
        ax.fill_between(df["date"], 0, 1, where=df["Occupancy"] == 1, color="tab:orange",
                        alpha=0.3, label="occupied", transform=ax.get_xaxis_transform())
        ax.axhline(1000, color="red", linestyle="--", linewidth=0.8, label="1000 ppm")
        ax.set_title(name)
        ax.set_ylabel("CO2 [ppm]")
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {out_path}")
