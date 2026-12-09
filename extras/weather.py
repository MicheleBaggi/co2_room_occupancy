"""
Outdoor weather in Mons, February 2015 (hourly, local time).

Source: Open-Meteo historical API (ERA5 reanalysis), downloaded from
https://archive-api.open-meteo.com/v1/archive?latitude=50.45&longitude=3.95&start_date=2015-02-01&end_date=2015-02-19&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,wind_speed_10m,wind_direction_10m&timezone=Europe%2FBrussels&format=csv
Used only to *understand and explain* the room data
(why the air-change rate changes, what the outdoor humidity is), not as an
input of the CO2 model: a file from another room will not come with weather.
"""

import numpy as np
import pandas as pd


def humidity_ratio_from_dew_point(dew_point_c, pressure_hpa):
    """
    Humidity ratio [g water / kg dry air] from the dew point and the pressure.
    Vapour pressure from the Magnus formula, then W = 0.622 * pw / (p - pw)
    (the same definition of humidity ratio used in the paper).
    """
    vapour_pressure = 6.112 * np.exp(17.62 * dew_point_c / (243.12 + dew_point_c))
    return 1000 * 0.622 * vapour_pressure / (pressure_hpa - vapour_pressure)


def read_weather(path):
    """Read the Open-Meteo CSV and add the outdoor humidity ratio."""
    # The first 3 lines describe the location; the table starts after them.
    weather = pd.read_csv(path, skiprows=3)
    weather.columns = ["time", "T_out", "RH_out", "dew_point_out",
                       "pressure_hpa", "wind_kmh", "wind_direction"]
    weather["time"] = pd.to_datetime(weather["time"])
    weather["W_out"] = humidity_ratio_from_dew_point(weather["dew_point_out"],
                                                     weather["pressure_hpa"])
    return weather


def add_weather_to_room(df, weather):
    """
    Add the weather columns to the room data, one value per minute.
    The weather is hourly, so we interpolate linearly between the hours.
    """
    df = df.copy()
    minutes = df["date"].astype("int64")        # time as a number, for np.interp
    hours = weather["time"].astype("int64")
    for column in ["T_out", "W_out", "pressure_hpa", "wind_kmh"]:
        df[column] = np.interp(minutes, hours, weather[column])
    return df


def add_weather_to_decays(decays, datasets, weather, hours=3):
    """
    For every evening decay in `decays` (from src.checks.evening_decays),
    add the mean wind, outdoor temperature and indoor-outdoor temperature
    difference during the `hours` hours of the decay.
    """
    rows = []
    for _, decay in decays.iterrows():
        end = decay["start"] + pd.Timedelta(hours=hours)
        outside = weather[(weather["time"] >= decay["start"]) & (weather["time"] <= end)]
        room = datasets[decay["file"]]
        inside = room[(room["date"] >= decay["start"]) & (room["date"] <= end)]
        rows.append({"wind_kmh": round(outside["wind_kmh"].mean(), 1),
                     "T_out": round(outside["T_out"].mean(), 1),
                     "T_in_minus_T_out": round(inside["Temperature"].mean()
                                               - outside["T_out"].mean(), 1)})
    return pd.concat([decays.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

