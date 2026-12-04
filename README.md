# Stainless Steel Price Outlook: Houston (Streamlit app)

Live app: https://stainless-steel-forecast-6kfrfe2ave4kaymxyaz3so.streamlit.app/

A dashboard for procurement engineers. It forecasts the stainless steel pipe/tube PPI up to 3 months ahead, shows the price range Houston paid per kg in past months with the same PPI level, and checks whether a supplier quote looks Cheap, Normal or Expensive. It is a historical benchmark, not a forecast of Houston prices.

The analysis behind it (data, notebooks, method, results) is in the main project repository:
https://github.com/alondracarreon0506/Final_Project_Stainless_Steel

## What the app shows
1. PPI outlook: actual PPI, the model's backtest, and the new 2 or 3 month forecast.
2. Three tariff scenarios (follows the events file, ON, OFF): forecast PPI, market regime (Low / Medium / High), Houston price range in today's dollars, and a quote check.
3. PPI and nickel history with Section 232 tariff events.
4. Houston import price history shaded by PPI regime.

## Files
- `load_files.py`: the app (main file)
- `requirements.txt`: packages
- `data/`: `ppi_stainless_steel.csv`, `nickel_price.csv`, `CPI.csv`, `tarrif_steel.csv`, `IMPORTS.xlsx`

## Data
PPI, nickel and CPI are loaded live from FRED when the app starts (cached for 6 hours). If FRED is unavailable, the app uses the copies in `data/`. Houston imports (`IMPORTS.xlsx`) and the tariff events (`tarrif_steel.csv`) are updated by hand. In the events file, a broad event must start with "All" in the `who_is_affected` column to be used by the model.

## Run locally
    pip install -r requirements.txt
    streamlit run load_files.py

The first load is slow because the forecasting models are trained at startup.
