# CO2 room occupancy

Bayesian model of the CO2 in an office room (UCI Occupancy Detection data, Mons, February 2015).

## Run

```
pip install -r requirements.txt
python main.py
```

It takes a few minutes. Tables go to `results/`, figures to `results/figures/`.

## Files

- `main.py`: runs everything, settings at the top
- `src/`: data cleaning, model, tasks 1-4
- `extras/`: optional analyses (weather, people from CO2 and humidity), switched on with `RUN_EXTRAS` in `main.py`
- `report/`: the PDF report

## Another room

The file needs the same columns as the UCI files: `date`, `Temperature`, `CO2`, `Occupancy` (0/1), and `HumidityRatio` if available, one reading per minute (missing minutes are allowed).
Put the file in `data/raw/` and in `main.py` set:

```
FIT_FILES = ["other_room.txt"]
TEST_FILE = None
SENSOR_OK_UNTIL = None
TASK3_DAY = None
RUN_EXTRAS = False
```

## Data

- UCI Occupancy Detection data set: https://archive.ics.uci.edu/dataset/357/occupancy+detection
- L. M. Candanedo and V. Feldheim, "Accurate occupancy detection of an office room from light,
  temperature, humidity and CO2 measurements using statistical learning models",
  *Energy and Buildings* 112 (2016) 28-39, https://doi.org/10.1016/j.enbuild.2015.11.071
- Weather for the extras: Open-Meteo historical archive (ERA5 reanalysis), see `extras/weather.py`
