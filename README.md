# The sunspot cycle: how far ahead can we forecast it?

## Question and data

The sunspot cycle: how far ahead can we forecast it?

The number of spots on the Sun rises and falls roughly every 11 years. The Royal Observatory of Belgium publishes a yearly mean going back to 1700, so there are 326 values to 2025, from 0 up to 269 in 1957.

It is also a famous dataset in statistics: Yule used sunspot numbers in 1927 when he introduced the autoregression.

The question for this series: how regular is the cycle, and how many years ahead can a simple model see?

## Method

First a periodogram, I(f) = |sum (x_t - mean) exp(-2 pi i f t)|^2 / n, to find the period that carries the most power.

Then Yule's model, x_t = c + phi1 x_(t-1) + phi2 x_(t-2) + noise. When phi1^2 + 4 phi2 < 0 it behaves like a damped swing with period 2 pi / arccos(phi1 / (2 sqrt(-phi2))).

I let BIC choose how many past years to use, and tested forecasts from 1925 onwards, refitting each time on earlier years only, against simple rules such as repeating the value from 11 years before.

## Forecast error

A short memory fades quickly.

One year ahead, the autoregression (order chosen with past data only) has an error of 25.7 sunspots, against 48.5 for repeating the value 11 years earlier. Two years ahead it is 40.4 against 48.7.

At 3 years they are about level, 49.5 against 48.9. By 5 years the old rule of thumb wins, 49.1 against 55.1.

Plain AR(2) does worse than the longer model at every horizon from 1 to 11 years.

## Results

The periodogram peaks at 11.00 years and Yule's AR(2) implies 10.64. BIC on the full series prefers 9 lags.

The catch: with only the data up to 1924, BIC picks 2 lags. An AR(9) backtest looks like it beats the 11-year rule at 5 years (43.8 against 49.1), but it borrows that choice from the future. Choosing the order at each forecast date gives 55.1, which loses.

Limits: real cycles rise faster than they fall and differ in height, which a linear model misses, and the early records are sparse.

The table of errors for every horizon is in `rmse_by_horizon.csv`.

## Files

- `sunspot_cycle_ar.ipynb` notebook with equations and all outputs
- `build.py` builds the notebook, `cards.py` draws the cards
- `data/` yearly mean sunspot number
- `figures/`, `cards/`

Run: `python build.py`, then `python -m jupyter nbconvert --to notebook --execute --inplace sunspot_cycle_ar.ipynb`.

## Data

WDC-SILSO, Royal Observatory of Belgium, Brussels, yearly mean total sunspot number V2.0, licence CC BY-NC 4.0. https://www.sidc.be/SILSO/datafiles
