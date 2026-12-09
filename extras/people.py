"""
Estimate the number of people in the room from two tracers: CO2 and water vapour.

Each person exhales CO2 and water vapour; ventilation removes both.
Turning the mass balance around gives the source, minute by minute:
    source(t) = dX/dt + lam * (X - X_out)
and dividing by what one person produces gives a "people equivalent".

    CO2:      X = CO2 [ppm],               X_out = Cout (constant)
    humidity: X = humidity ratio [g/kg],    X_out = outdoor humidity ratio
                                                    (from the weather data)

If the two tracers agree, we trust the estimate. Nobody counted the people,
so agreement between the two is the only check we have.
"""

import pandas as pd

# What one seated person adds per hour in this room (volume ~72 m3, ~86 kg of air):
CO2_PER_PERSON = 250      # ppm/h:  ~18 L/h of CO2 / 72,000 L of air
WATER_PER_PERSON = 0.58   # g/kg/h: ~50 g/h of water vapour / 86 kg of air


def smooth(series, minutes=31):
    """Centred moving average: removes the minute-to-minute sensor noise."""
    return series.rolling(minutes, center=True).mean()


def rate_per_hour(series):
    """Time derivative from the neighbours (one minute before and after), per hour."""
    return (series.shift(-1) - series.shift(1)) / (2 / 60)


def people_from_tracer(values, outside, lam, per_person):
    """People equivalent from one tracer: [dX/dt + lam (X - X_out)] / per_person."""
    x = smooth(values)
    return (rate_per_hour(x) + lam * (x - outside)) / per_person


def add_people_estimates(df, lam, cout):
    """Add 'people_from_CO2' and 'people_from_humidity' (needs the W_out column)."""
    df = df.copy()
    df["people_from_CO2"] = people_from_tracer(df["CO2"], cout, lam, CO2_PER_PERSON)
    df["people_from_humidity"] = people_from_tracer(1000 * df["HumidityRatio"], df["W_out"],
                                                    lam, WATER_PER_PERSON)
    return df


def people_summary(datasets_with_people):
    """Mean people equivalent per day, separately for occupied and empty minutes."""
    rows = []
    for name, df in datasets_with_people.items():
        for day, d in df.groupby(df["date"].dt.date):
            occupied = d[d["Occupancy"] == 1]
            empty = d[d["Occupancy"] == 0]
            rows.append({"file": name, "day": day, "weekday": f"{day:%a}",
                         "occupied_minutes": len(occupied),
                         "occupied_people_CO2": round(occupied["people_from_CO2"].mean(), 2),
                         "occupied_people_humidity": round(occupied["people_from_humidity"].mean(), 2),
                         "empty_people_CO2": round(empty["people_from_CO2"].mean(), 2),
                         "empty_people_humidity": round(empty["people_from_humidity"].mean(), 2)})
    return pd.DataFrame(rows)
