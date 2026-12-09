# Tools used

## Software

Python 3.12 with PyMC 6.4 (Bayesian model, NUTS sampler), ArviZ 1.3 (sampler
diagnostics), NumPy, pandas and Matplotlib.

## Data and sources

- The UCI Occupancy Detection data set and the paper by Candanedo and Feldheim (2016).
- Hourly weather for Mons (ERA5 reanalysis) from the Open-Meteo archive API, and the
  February 2015 monthly report of the Belgian weather service (IRM/KMI).
- The Telaire 6613 (CO2) and DHT22 (humidity) sensor datasheets.

## AI assistant: Claude Opus 5.5 (Anthropic)

The questions and the main decisions were mine: what to check in the data, why
the third file is predicted badly (the sensor, the open door), the use of the
weather and of humidity, the one-zone (PDE) argument, which model to keep and
what to put in the report. The assistant wrote most of the code and drafted most
of the text under my supervision, proposed some of the methods (for example the
10-minute windows and the hierarchical model), helped me with the fluid-dynamics
formulas (the flow through the open door, the mixing time scales), and looked up
datasheets and weather data. I reviewed the code, ran it, checked every number
in the report, and asked for changes until I understood and agreed with each part.

The extra analyses in `extras/` come from my own ideas, but their code was
written entirely by the assistant.
