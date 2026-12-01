import logging
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path
from prophet import Prophet

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)    # keep Prophet quiet
logging.getLogger("prophet").setLevel(logging.WARNING)

DATA = Path(__file__).parent / "data"        # the data folder that sits next to this file


# ---------------------------------------------------------------- STEP 1: load the data
@st.cache_data                                # runs once, then remembers the result
def load_data():
    # PPI pipe/tube: one row per month
    ppi = pd.read_csv(DATA / "ppi_stainless_steel.csv")
    ppi.columns = ["ds", "ppi"]
    ppi["ds"] = pd.to_datetime(ppi["ds"])
    ppi = ppi.sort_values("ds").reset_index(drop=True)

    # Nickel price, one row per month
    nickel = pd.read_csv(DATA / "nickel_price.csv")
    nickel.columns = ["ds", "nickel"]
    nickel["ds"] = pd.to_datetime(nickel["ds"])

    # Inflation index (CPI)
    cpi = pd.read_csv(DATA / "CPI.csv")
    cpi.columns = ["ds", "cpi"]
    cpi["ds"] = pd.to_datetime(cpi["ds"])

    # Tariff events (Section 232)
    events = pd.read_csv(DATA / "tarrif_steel.csv")

    # Houston imports: add up value and kilos per month, then price per kg
    imports = pd.read_excel(DATA / "IMPORTS.xlsx", sheet_name="Query Results")
    clean = imports[imports["HTS Number"].astype(str).str.isdigit()].copy()
    clean["ds"] = pd.to_datetime(dict(year=clean["Year"].astype(int), month=clean["Month"].astype(int), day=1))
    clean["amount"] = pd.to_numeric(clean["Customs Value"].astype(str).str.replace(",", ""), errors="coerce")
    value = clean[clean["Data Type"] == "Customs Value"].groupby("ds")["amount"].sum()
    kilos = clean[clean["Data Type"] == "First Unit of Quantity"].groupby("ds")["amount"].sum()
    houston = pd.DataFrame({"value": value, "kilos": kilos})
    houston["unit_price"] = houston["value"] / houston["kilos"]

    return ppi, nickel, cpi, events, houston


# ---------------------------------------------------------------- STEP 2: prepare the model tables
def prepare_tables(ppi, nickel, events):
    # Nickel: monthly % change, and the same change 2 and 3 months later
    n = nickel.set_index("ds").sort_index()
    last_month = max(n.index.max(), ppi["ds"].max())                   # covers a month nickel or PPI is missing
    n = n.reindex(pd.date_range(n.index.min(), last_month, freq="MS"))
    n["nickel_chg"] = n["nickel"].pct_change(fill_method=None) * 100    # a missing month stays blank (no fake 0)
    n["nickel_chg_lag2"] = n["nickel_chg"].shift(2)
    n["nickel_chg_lag3"] = n["nickel_chg"].shift(3)

    # Tariff windows: announcement month + 3 months after each "main" event
    ev = events.copy()
    ev["t"] = pd.to_datetime(ev["announcement_date"]).dt.to_period("M").dt.to_timestamp()
    # "Main" event = who_is_affected starts with "All". An event written differently (e.g. "Every country") is MISSED.
    main_events = ev[ev["who_is_affected"].str.startswith("All", na=False)]["t"]
    starts = main_events.values
    ends = (main_events + pd.DateOffset(months=3)).values

    # d2 = what Prophet learns from: PPI % change + nickel lags + tariff window (1/0)
    d2 = ppi.copy()
    d2["y"] = d2["ppi"].pct_change() * 100
    d2["nickel_chg_lag2"] = d2["ds"].map(n["nickel_chg_lag2"])
    d2["nickel_chg_lag3"] = d2["ds"].map(n["nickel_chg_lag3"])
    d2["tariff_window"] = ((d2["ds"].values[:, None] >= starts) & (d2["ds"].values[:, None] <= ends)).any(axis=1).astype(float)

    return d2, n, main_events, starts, ends


@st.cache_resource                            # train once, keep the trained models in memory
def train_models(d2):
    def fit_model(lag_col):
        train = d2.dropna(subset=["y", lag_col])
        m = Prophet(growth="flat", yearly_seasonality=False)
        m.add_regressor(lag_col)
        m.add_regressor("tariff_window")
        m.fit(train[["ds", "y", lag_col, "tariff_window"]])
        return m
    return fit_model("nickel_chg_lag2"), fit_model("nickel_chg_lag3")


def forecast_3m(d2, n, m_lag2, m_lag3, starts, ends, tariff_on=None):
    last = d2.iloc[-1]
    months = pd.date_range(last["ds"] + pd.DateOffset(months=1), periods=3, freq="MS")
    f = pd.DataFrame({"ds": months})
    f["nickel_chg_lag2"] = n["nickel_chg"].reindex(f["ds"] - pd.DateOffset(months=2)).values
    f["nickel_chg_lag3"] = n["nickel_chg"].reindex(f["ds"] - pd.DateOffset(months=3)).values
    f["tariff_window"] = ((f["ds"].values[:, None] >= starts) & (f["ds"].values[:, None] <= ends)).any(axis=1).astype(float) if tariff_on is None else float(tariff_on)

    ok2 = f["nickel_chg_lag2"].notna()
    ok3 = f["nickel_chg_lag3"].notna()
    f["yhat2"] = m_lag2.predict(f.fillna({"nickel_chg_lag2": 0}))["yhat"]
    f["yhat3"] = m_lag3.predict(f.fillna({"nickel_chg_lag3": 0}))["yhat"]
    f["pct_change"] = np.select([ok2, ok3], [f["yhat2"], f["yhat3"]], default=np.nan)
    f["model"] = np.select([ok2, ok3], ["nickel lag 2", "nickel lag 3"], default="no nickel yet")

    f["forecast_ppi"] = last["ppi"] * (1 + f["pct_change"] / 100).cumprod()
    f["regime"] = pd.cut(f["forecast_ppi"], [-np.inf, 100, 150, np.inf], labels=["Low", "Medium", "High"], right=False)
    f["near_boundary"] = (f["forecast_ppi"] - 100).abs().lt(4) | (f["forecast_ppi"] - 150).abs().lt(4)
    f["month"] = f["ds"].dt.strftime("%Y-%m")
    return f[["month", "model", "pct_change", "forecast_ppi", "regime", "near_boundary"]].round(2)


# ---------------------------------------------------------------- THE PAGE
st.title("Stainless steel price outlook: Houston")

ppi, nickel, cpi, events, houston = load_data()
d2, n, main_events, starts, ends = prepare_tables(ppi, nickel, events)
m_lag2, m_lag3 = train_models(d2)

st.subheader("PPI forecast (next 3 months)")
st.dataframe(forecast_3m(d2, n, m_lag2, m_lag3, starts, ends), hide_index=True)
st.caption(f"Last PPI: {d2['ppi'].iloc[-1]:.1f} ({d2['ds'].iloc[-1]:%Y-%m}). "
           f"Tariff events used: {', '.join(main_events.dt.strftime('%Y-%m'))}.")

with st.expander("Data check"):
    st.write(f"PPI: {len(ppi)} months, last month {ppi['ds'].max():%Y-%m}")
    st.write(f"Nickel: {len(nickel)} months, last month {nickel['ds'].max():%Y-%m}")
    st.write(f"CPI: {len(cpi)} months, last month {cpi['ds'].max():%Y-%m}")
    st.write(f"Tariff events: {len(events)} rows")
    st.write(f"Houston imports: {len(houston)} months, last month {houston.index.max():%Y-%m}, last price ${houston['unit_price'].iloc[-1]:.2f}/kg")
