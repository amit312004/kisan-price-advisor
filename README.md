# kisan-price-advisor
Crops prices forecasting and advice to sell or hold the crops in order to have the max profit

## Data cleaning
- Removed rows with zero price or modal price outside the min-to-max range ([N] rows)
- Combined varieties into one median price per crop, mandi and day
- Flagged prices more than 3x or below 1/3 of the 30-day rolling median as errors ([N] removed)
- Kept missing days as missing (no guessing); added an is_trading_day flag
- Modelling period: 2019-01-01 to 2025-11, because earlier years have large gaps

- Weather: Open-Meteo historical weather API (CC BY 4.0), daily rainfall and temperature at each mandi
- Holidays: Python `holidays` package (India); Diwali dates added manually
- MSP: Directorate of Economics and Statistics, Ministry of Agriculture and Farmers Welfare

## Validation and baselines
- Walk-forward validation: train on all years before the test year, test on 2022, 2023, 2024 and 2025,
  with an h-day gap to prevent target leakage
- Baselines: no change, seasonal naive (same period last year), mean reversion (30-day average)
- Best baseline MAE (percentage points): 7 days [x], 14 days [x], 28 days [x]