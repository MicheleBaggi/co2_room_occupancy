"""
EXTRA analyses, run by main.py only when RUN_EXTRAS = True.
They need the weather file of Mons, so they are specific to this data set.

  1. weather: the lam of each evening decay next to the wind and temperatures
  2. people estimated from CO2 and from humidity (two independent tracers)

Tables go to results/extras/.
"""

import os

from extras import people, weather


def run_extras(datasets, decays, night_min, fit_sets, weather_file, out_folder="results/extras"):
    os.makedirs(out_folder, exist_ok=True)
    weather_data = weather.read_weather(weather_file)

    def save(table, file_name, title):
        table.to_csv(f"{out_folder}/{file_name}", index=False)
        print(f"\n{title}  (saved to {out_folder}/{file_name})")
        print(table.to_string(index=False))

    print("\n== EXTRA 1. Weather and evening decays")
    save(weather.add_weather_to_decays(decays, fit_sets, weather_data), "decays_and_weather.csv",
         "Evening decays with wind and temperatures")

    print("\n== EXTRA 2. People from CO2 and from humidity")
    # Rough lam and Cout from the core checks, rounded (0.6 /h and 430 ppm here).
    lam_rough = round(decays["lam_from_CO2"].median(), 1)
    cout_rough = round(night_min["min_CO2"].median(), -1)
    with_people = {name: people.add_people_estimates(weather.add_weather_to_room(df, weather_data),
                                                     lam_rough, cout_rough)
                   for name, df in datasets.items()}
    save(people.people_summary(with_people), "people_summary.csv",
         f"People from CO2 and from humidity (lam {lam_rough}, Cout {cout_rough:.0f})")
