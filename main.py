"""
Run the whole analysis:
    python main.py

Steps (one function each, below):
  1. clean the raw files                                   src/load_data.py
  2. checks without the model: evening decays, night minima,
     largest temperature drop                                      src/checks.py
  3. task 1: Bayesian fit, base model and final model       src/bayes_fit.py
  4. task 2: predict the test file without fitting it       src/predict.py
  5. task 3: extra ventilation needed on one day            src/ventilation.py
  6. task 4: CO2 while people are in, door closed / open   src/ventilation.py
  (extras: weather, people from CO2 and humidity           extras/run_extras.py)

Tables go to results/, figures to results/figures/.
For a file from another room: change FIT_FILES (and TEST_FILE, or None),
set SENSOR_OK_UNTIL = None, TASK3_DAY = None, RUN_EXTRAS = False.
"""

import os

import numpy as np
import pandas as pd

from src import bayes_fit, checks, co2_model, load_data, predict, ventilation

# ---- Settings ---------------------------------------------------------------
RAW_FOLDER = "data/raw"
CLEAN_FOLDER = "data/clean"
RESULTS_FOLDER = "results"
FIGURE_FOLDER = "results/figures"

FIT_FILES = ["datatest.txt", "datatraining.txt"]   # task 1: fit on these files
TEST_FILE = "datatest2.txt"                         # task 2: predict this file (None: skip task 2)
DOOR_OPEN_IN_TEST = True          # task 2: the paper says the door was open in the test file
SENSOR_OK_UNTIL = "2015-02-15"    # task 2: last day the CO2 sensor is trusted (None: all days)
TASK3_DAY = "2015-02-09"          # task 3: the day to ventilate (None: the day with the highest CO2)
RUN_PRIOR_CHECK = True            # task 1: refit with priors twice as wide (~1 more minute)
RUN_EXTRAS = True                 # extras/run_extras.py (needs the weather file below)
WEATHER_FILE = "data/raw/weather_mons_feb2015.csv"
SEED = 2015                       # random seed: the same numbers at every run
# -----------------------------------------------------------------------------

pd.set_option("display.width", 200)


def main():
    os.makedirs(CLEAN_FOLDER, exist_ok=True)
    os.makedirs(FIGURE_FOLDER, exist_ok=True)

    datasets = step1_clean()
    fit_sets = {csv_name(f): datasets[csv_name(f)] for f in FIT_FILES}
    decays, night_min = step2_checks(datasets, fit_sets)
    final = step3_task1(fit_sets, decays, night_min)
    if TEST_FILE:
        step4_task2(datasets[csv_name(TEST_FILE)], final)
    step5_task3(fit_sets, final)
    step6_task4(fit_sets, datasets[csv_name(TEST_FILE)] if TEST_FILE else None)

    if RUN_EXTRAS:
        from extras.run_extras import run_extras
        run_extras(datasets, decays, night_min, fit_sets, WEATHER_FILE)


def step1_clean():
    """Round the timestamps to the minute, check the files, save them in one format."""
    print("\n== 1. Clean the data")
    names = FIT_FILES + ([TEST_FILE] if TEST_FILE else [])
    load_data.clean_all_files(RAW_FOLDER, CLEAN_FOLDER, names)
    datasets = {csv_name(n): load_data.load_clean_file(f"{CLEAN_FOLDER}/{csv_name(n)}") for n in names}
    load_data.plot_co2_and_occupancy(datasets, f"{FIGURE_FOLDER}/data_overview.png")
    return datasets


def step2_checks(datasets, fit_sets):
    """Numbers that do not use the model: used to check it."""
    print("\n== 2. Checks without the model")
    decays = checks.evening_decays(fit_sets)
    save_and_print(decays, "evening_decays.csv", "Evening decays: lam from CO2 and from humidity")
    night_min = checks.night_minima(datasets)
    save_and_print(night_min, "night_minima.csv", "Night minima (01:00-06:00)")
    save_and_print(checks.largest_temperature_drop(datasets), "temperature_drops.csv",
                   "Windows: largest fall of the room temperature in 10 minutes with people in")
    fit_night_min = night_min[night_min["file"].isin(list(fit_sets))]
    return decays, fit_night_min


def step3_task1(fit_sets, decays, night_min):
    """Task 1: fit the base model (one lam, one g) and the final model (lam per day, g per hour)."""
    print("\n== 3. Task 1: Bayesian fit")
    co2_model.check_exact_solution()
    windows, window_occupancy = bayes_fit.prepare_windows(fit_sets)
    hours = bayes_fit.occupied_hours(fit_sets)

    fits, summaries = {}, []
    for kind in ["base", "final"]:
        fits[kind] = bayes_fit.fit(bayes_fit.build_model(windows, window_occupancy, hours, kind), seed=SEED)
        summary = bayes_fit.sampler_report(fits[kind], kind, f"{kind} model")
        summaries.append(summary.assign(model=kind))
        bayes_fit.plot_traces(fits[kind], bayes_fit.scalar_names(kind), f"{FIGURE_FOLDER}/task1_traces_{kind}.png")
    pd.concat(summaries).to_csv(f"{RESULTS_FOLDER}/task1_posterior_summary.csv")
    print(f"Posterior summaries saved to {RESULTS_FOLDER}/task1_posterior_summary.csv")
    save_and_print(bayes_fit.compare_with_independent_estimates(fits, decays, night_min["min_CO2"]),
                   "task1_vs_checks.csv", "Posterior means vs the checks of step 2")

    if RUN_PRIOR_CHECK:
        wide = bayes_fit.fit(bayes_fit.build_model(windows, window_occupancy, hours, "final", prior_width=2.0),
                             seed=SEED)
        bayes_fit.sampler_report(wide, "final", "final model, priors twice as wide")
        save_and_print(bayes_fit.prior_sensitivity({1.0: fits["final"], 2.0: wide}, decays),
                       "task1_prior_check.csv", "Final model with normal and twice as wide priors")
    return fits["final"]


def step4_task2(test, idata):
    """Task 2: predict the test file from its labels and its first reading only."""
    print("\n== 4. Task 2: predict the test file without fitting it")
    print(f"Information used from {csv_name(TEST_FILE)}: timestamps, occupancy labels, and the first "
          f"CO2 reading ({test['CO2'].iloc[0]:.1f} ppm at {test['date'].iloc[0]}).")
    predictions = {"model": predict.summarise_predictions(test, predict.predict_file(test, idata, seed=SEED))}
    if DOOR_OPEN_IN_TEST:
        # Extra information, declared: door open while occupied (paper, Table 5).
        # Door flow from physics (src/predict.py); nothing is fitted to this file.
        print("Open door, extra air changes from the door-flow formula: " +
              ", ".join(f"dT {dt} K -> {predict.door_air_changes(dt):.1f} /h" for dt in [0.1, 0.5, 2]))
        door_open = (test["Occupancy"] == 1).to_numpy()
        predictions["model + open door"] = predict.summarise_predictions(
            test, predict.predict_file(test, idata, seed=SEED, door_open=door_open))

    # Readings after SENSOR_OK_UNTIL are not trusted (the sensor drifted): used only to evaluate.
    if SENSOR_OK_UNTIL:
        trusted = (test["date"] < pd.Timestamp(SENSOR_OK_UNTIL) + pd.Timedelta(days=1)).to_numpy()
    else:
        trusted = np.ones(len(test), dtype=bool)
    cout_mean = bayes_fit.draws_of(idata, "Cout").mean()
    save_and_print(predict.evaluation_table(predictions, trusted, "sensor OK", cout_mean), "task2_evaluation.csv",
                   "Task 2: share of minutes within 25% and mean error")
    predict.plot_prediction(predictions, trusted, f"{FIGURE_FOLDER}/task2_prediction.png",
                            f"{csv_name(TEST_FILE)}: prediction from the fitting files (no fitting to this file)")


def step5_task3(fit_sets, idata):
    """Task 3: smallest constant increase of lam that keeps the day below 1000 ppm (90%)."""
    day_name = TASK3_DAY or highest_co2_day(fit_sets)
    print(f"\n== 5. Task 3: {day_name}, smallest increase of the air-change rate")
    whole_file = next(df for df in fit_sets.values() if (df["date"].dt.strftime("%Y-%m-%d") == day_name).any())
    day = ventilation.day_from_first_occupied_minute(whole_file, day_name)
    print(f"From the first occupied minute ({day['date'].iloc[0]:%H:%M}, CO2 {day['CO2'].iloc[0]:.0f} ppm) "
          f"to midnight; measured peak {day['CO2'].max():.0f} ppm; median simulated peak with no extra air "
          f"{np.median(ventilation.run_day(day, idata, 0.0).max(axis=0)):.0f} ppm")

    deltas = ventilation.needed_increase(day, idata)
    _, lam_day, g_day = ventilation.model_parameters_for_day(day, idata)
    afternoon = day["date"].dt.hour.between(14, 16).to_numpy()
    print(f"Physics check: mean hourly g 14:00-16:59 = {g_day[afternoon].mean():.0f} ppm/h")
    save_and_print(ventilation.answer_table(deltas, lam_day), "task3_answer.csv",
                   "Task 3 answer (delta_90pct: P(below 1000 ppm all day) >= 90%)")
    save_and_print(ventilation.sensor_what_if(day, idata, factors=(0.92, 1.0, 1.08)), "task3_sensor_what_if.csv",
                   "What if the sensor read the rise above Cout wrongly (datasheet accuracy +-8%)?")
    ventilation.plot_day(day, idata, np.percentile(deltas, 90), f"{FIGURE_FOLDER}/task3_day.png")


def step6_task4(fit_sets, test):
    """Task 4: CO2 while people are in, door closed (fitting files, paper Table 5) and door open (test file)."""
    print("\n== 6. Task 4: CO2 while people are in")
    fit_label = "door closed" if test is not None and DOOR_OPEN_IN_TEST else "all days"
    groups = {fit_label: ventilation.occupied_readings(pd.concat(fit_sets.values()))}
    if test is not None:
        if SENSOR_OK_UNTIL:    # only the days the CO2 sensor can be trusted
            test = test[test["date"] < pd.Timestamp(SENSOR_OK_UNTIL) + pd.Timedelta(days=1)]
        groups["door open" if DOOR_OPEN_IN_TEST else "test file"] = ventilation.occupied_readings(test)
    save_and_print(ventilation.share_above_limit(groups), "task4_co2_while_occupied.csv",
                   "Task 4: CO2 readings while people are in")
    ventilation.plot_occupied_co2(groups, f"{FIGURE_FOLDER}/task4_co2_while_occupied.png")


# -----------------------------------------------------------------------------

def csv_name(raw_name):
    return raw_name.replace(".txt", ".csv")


def highest_co2_day(datasets):
    """The calendar day with the highest CO2 reading."""
    df = pd.concat(datasets.values())
    return df.loc[df["CO2"].idxmax(), "date"].strftime("%Y-%m-%d")


def save_and_print(table, file_name, title):
    """Save a table to results/ and print it with a title."""
    path = f"{RESULTS_FOLDER}/{file_name}"
    table.to_csv(path, index=False)
    print(f"\n{title}  (saved to {path})")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
