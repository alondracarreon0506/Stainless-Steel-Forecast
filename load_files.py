import io
import logging
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from prophet import Prophet

st.set_page_config(page_title="Stainless steel price outlook: Houston", layout="wide")

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)    # keep Prophet quiet
logging.getLogger("prophet").setLevel(logging.WARNING)

DATA = Path(__file__).parent / "data"        # the data folder that sits next to this file


# ============================================================ LOAD THE DATA
FRED_IDS = {"ppi": "WPU10170674", "nickel": "PNICKUSDM", "cpi": "CPIAUCSL"}   # FRED series codes


def fetch_fred(series_id):
    # Download one series from FRED as a 2-column table (date, value). Public CSV link, no key needed.
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=15)
    r.raise_for_status()                                                   # error if FRED answers with a failure
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["ds", "value"]
    df["ds"] = pd.to_datetime(df["ds"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")              # FRED writes "." for a missing month
    return df


@st.cache_data(ttl=6 * 3600)                  # remembers the result for 6 hours, then asks FRED again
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

    # Try FRED first. If it fails, keep the file from the repo (the "fallback")
    sources = {}
    tables = {"ppi": ppi, "nickel": nickel, "cpi": cpi}
    for name in tables:
        try:
            live = fetch_fred(FRED_IDS[name]).rename(columns={"value": name})
            if name == "ppi":
                live = live.dropna()                                       # a PPI month without value is not usable
            if len(live) < len(tables[name]) * 0.9:                        # sanity check: a much shorter series means something went wrong
                raise ValueError("series too short")
            tables[name] = live.sort_values("ds").reset_index(drop=True)
            sources[name] = "FRED (live)"
        except Exception as e:
            sources[name] = f"repo file (FRED failed: {type(e).__name__})"
    ppi, nickel, cpi = tables["ppi"], tables["nickel"], tables["cpi"]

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

    return ppi, nickel, cpi, events, houston, sources


# ============================================================ PREPARE THE MODEL TABLES
def prepare_tables(ppi, nickel, events):
    # Nickel: monthly % change, and the same change 2 and 3 months later
    n = nickel.set_index("ds").sort_index()
    last_month = max(n.index.max(), ppi["ds"].max())                   # covers a month nickel or PPI is missing
    n = n.reindex(pd.date_range(n.index.min(), last_month, freq="MS"))
    n["nickel_chg"] = n["nickel"].pct_change(fill_method=None) * 100    # a missing month stays blank (no fake 0)
    n["nickel_chg_lag2"] = n["nickel_chg"].shift(2)
    n["nickel_chg_lag3"] = n["nickel_chg"].shift(3)

    # Tariff events: month of each announcement, and which ones are "main"
    ev = events.copy()
    ev["t"] = pd.to_datetime(ev["announcement_date"]).dt.to_period("M").dt.to_timestamp()
    # "Main" event = who_is_affected starts with "All". An event written differently (e.g. "Every country") is MISSED.
    ev["is_main"] = ev["who_is_affected"].str.startswith("All", na=False)
    main_events = ev.loc[ev["is_main"], "t"]
    starts = main_events.values                                         # first month of each tariff window
    ends = (main_events + pd.DateOffset(months=3)).values               # last month of each window

    # d2 = what Prophet learns from: PPI % change + nickel lags + tariff window (1/0)
    d2 = ppi.copy()
    d2["y"] = d2["ppi"].pct_change() * 100
    d2["nickel_chg_lag2"] = d2["ds"].map(n["nickel_chg_lag2"])
    d2["nickel_chg_lag3"] = d2["ds"].map(n["nickel_chg_lag3"])
    d2["tariff_window"] = ((d2["ds"].values[:, None] >= starts) & (d2["ds"].values[:, None] <= ends)).any(axis=1).astype(float)

    return d2, n, ev, main_events, starts, ends


@st.cache_resource                            # train once, keep the trained models in memory
def train_models(train_table):
    def fit_model(lag_col):
        train = train_table.dropna(subset=["y", lag_col])
        m = Prophet(growth="flat", yearly_seasonality=False)
        m.add_regressor(lag_col)
        m.add_regressor("tariff_window")
        m.fit(train[["ds", "y", lag_col, "tariff_window"]])
        return m
    return fit_model("nickel_chg_lag2"), fit_model("nickel_chg_lag3")


def backtest(d2, model, lag_col, h):
    # What the model would have predicted h months earlier, for every month
    inputs = d2[["ds", lag_col, "tariff_window"]].fillna({lag_col: 0})
    yhat = model.predict(inputs)["yhat"].values
    growth = pd.Series(1 + yhat / 100, index=d2.index).rolling(h).apply(np.prod, raw=True)   # chain the h monthly changes
    return d2["ppi"].shift(h) * growth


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
    return f[["ds", "month", "model", "pct_change", "forecast_ppi", "regime", "near_boundary", "tariff_window"]].round({"pct_change": 2, "forecast_ppi": 2})


# ============================================================ HOUSTON PRICE RANGES (in today's dollars)
def price_ranges(df, by):
    g = df.groupby(by, observed=True)["price_today"]
    return pd.DataFrame({"months": g.size(), "cheap_below": g.quantile(0.25), "typical": g.median(), "expensive_above": g.quantile(0.75)})


def prepare_prices(d2, houston, cpi):
    cpi_m = cpi.set_index("ds")["cpi"].sort_index().interpolate()      # a blank CPI month (Oct 2025) is filled between its neighbours
    latest_cpi = cpi_m.dropna().iloc[-1]                               # CPI of the latest month = "today's dollars"
    latest_cpi_month = cpi_m.dropna().index[-1]

    reg = d2[["ds", "ppi"]].merge(houston[["unit_price"]], left_on="ds", right_index=True, how="inner")
    reg["level"] = pd.cut(reg["ppi"], [-np.inf, 100, 150, np.inf], labels=["Low", "Medium", "High"], right=False)
    reg["period"] = np.where(reg["ds"] < "2024-01-01", "2016-2023", "2024-2026")
    reg["cpi"] = reg["ds"].map(cpi_m)
    reg["price_today"] = reg["unit_price"] * latest_cpi / reg["cpi"]   # months without CPI stay blank

    ranged = reg.dropna(subset=["price_today"])
    all_regimes = price_ranges(ranged, "level")
    high_split = price_ranges(ranged[ranged["level"] == "High"], "period")
    high_split.index = "High " + high_split.index                       # rows "High 2016-2023" and "High 2024-2026"
    price_table = pd.concat([all_regimes, high_split]).round(2)
    return reg, price_table, latest_cpi, latest_cpi_month


# ============================================================ TABLE FOR ONE TARIFF SCENARIO
def money(s):
    return s.map(lambda v: "—" if pd.isna(v) else f"${v:.2f}")


def verdict(quote, low, high):
    return np.select([low.isna(), quote < low, quote > high], ["—", "Cheap", "Expensive"], default="Normal")


def scenario_table(fc, price_table, quote):
    cols = ["cheap_below", "typical", "expensive_above"]
    t = fc.copy()
    t["row"] = t["regime"].astype(str)                                  # regime as text, to match the price table rows
    t = t.merge(price_table[cols], left_on="row", right_index=True, how="left")
    t["recent_row"] = np.where(t["row"] == "High", "High 2024-2026", "")
    t = t.merge(price_table[cols].add_suffix("_recent"), left_on="recent_row", right_index=True, how="left").reset_index(drop=True)

    out = pd.DataFrame({
        "PPI change": t["pct_change"].map(lambda v: "not available yet" if pd.isna(v) else f"{v:+.2f}%"),
        "Forecast PPI": t["forecast_ppi"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
        "Regime": t["row"].replace("nan", "—").fillna("—"),                # a month with no forecast has no regime
        "Lower price ($/kg)": money(t["cheap_below"]),
        "Median price ($/kg)": money(t["typical"]),
        "Higher price ($/kg)": money(t["expensive_above"]),
        "Lower price since 2024": money(t["cheap_below_recent"]),
        "Median price since 2024": money(t["typical_recent"]),
        "Higher price since 2024": money(t["expensive_above_recent"]),
        "Near a regime boundary": np.where(t["forecast_ppi"].isna(), "—", np.where(t["near_boundary"], "Yes", "No")),
    })
    if quote:                                                           # only when the engineer typed a quote
        out["Quote check (all years)"] = verdict(quote, t["cheap_below"], t["expensive_above"])
        out["Quote check (since 2024)"] = verdict(quote, t["cheap_below_recent"], t["expensive_above_recent"])

    out.index = t["ds"].dt.strftime("%b %Y") + pd.Series([" (next month)", " (in 2 months)", " (in 3 months)"])
    return out.T


# ============================================================ THE PAGE
st.title("Stainless steel price outlook: Houston")
st.caption("A historical benchmark for procurement: it forecasts the stainless steel pipe/tube PPI, "
           "then shows what Houston paid per kg in past months with the same PPI level. It is not a forecast of Houston prices.")

ppi, nickel, cpi, events, houston, sources = load_data()
d2, n, ev, main_events, starts, ends = prepare_tables(ppi, nickel, events)
reg_all, price_table, latest_cpi, latest_cpi_month = prepare_prices(d2, houston, cpi)

split_idx = int(len(d2) * 0.8)                                          # first 80% of months to check the model, last 20% = test
m_lag2, m_lag3 = train_models(d2)                                       # models for the real forecast (all the data)
bt_lag2, bt_lag3 = train_models(d2.iloc[:split_idx])                    # models for the backtest (first 80% only)

fc_default = forecast_3m(d2, n, m_lag2, m_lag3, starts, ends)
fc_on = forecast_3m(d2, n, m_lag2, m_lag3, starts, ends, tariff_on=True)
fc_off = forecast_3m(d2, n, m_lag2, m_lag3, starts, ends, tariff_on=False)

# ------------------------------------------------------------ 1. PPI dashboard
st.header("1. PPI outlook")
horizon = st.radio("Forecast horizon", [2, 3], format_func=lambda h: f"{h} months ahead", horizontal=True)

lag_col = "nickel_chg_lag2" if horizon == 2 else "nickel_chg_lag3"
pred = backtest(d2, bt_lag2 if horizon == 2 else bt_lag3, lag_col, horizon)
is_test = d2.index >= split_idx
mae = (d2["ppi"] - pred)[is_test].abs().mean()

points = fc_default.iloc[:horizon].dropna(subset=["forecast_ppi"])      # forecast months to draw
fx = pd.concat([d2["ds"].iloc[[-1]], points["ds"]])                     # start the red line at the last real PPI
fy = pd.concat([d2["ppi"].iloc[[-1]], points["forecast_ppi"]])
shown = d2["ds"] >= "2021-01-01"

fig1 = go.Figure()
fig1.add_vrect(x0=d2.loc[split_idx, "ds"], x1=d2["ds"].iloc[-1], fillcolor="gray", opacity=0.08, line_width=0,
               annotation_text="Backtest period (not used to train these models)", annotation_position="top left")
fig1.add_trace(go.Scatter(x=d2.loc[shown, "ds"], y=d2.loc[shown, "ppi"], name="Actual PPI", line=dict(color="black", width=2.5)))
fig1.add_trace(go.Scatter(x=d2.loc[is_test, "ds"], y=pred[is_test], name=f"Model, predicted {horizon} months earlier",
                          line=dict(color="royalblue", dash="dash", width=2)))
fig1.add_trace(go.Scatter(x=fx, y=fy, name="New forecast", mode="lines+markers", line=dict(color="crimson", width=3), marker=dict(size=9)))
fig1.add_hline(y=150, line_dash="dash", line_color="gray", annotation_text="High: 150 or more", annotation_position="top left")
fig1.add_hline(y=100, line_dash="dash", line_color="gray", annotation_text="Low: below 100", annotation_position="bottom left")
fig1.update_layout(height=500, hovermode="x unified", yaxis_title="PPI (Dec 2010 = 100)",
                   legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=40, b=10))
st.plotly_chart(fig1, width="stretch")
st.caption(f"The dashed blue line shows what the model would have predicted {horizon} months earlier, on the last "
           f"{int(is_test.sum())} months (it was trained on the earlier months only). Average error there: {mae:.2f} PPI points. "
           f"The red line is the new forecast from the last real PPI ({d2['ppi'].iloc[-1]:.1f}, {d2['ds'].iloc[-1]:%b %Y}). "
           f"Between 100 and 150 the market is Medium.")

# ------------------------------------------------------------ 2. Scenario tables
st.header("2. Next 3 months under three tariff scenarios")
tables_area = st.container()
quote_area = st.container()
last = reg_all.dropna(subset=["price_today"]).iloc[-1]                  # latest month that has an import price and a CPI
quote_area.info(f"Latest actual Houston import price ({last['ds']:%b %Y}): **${last['price_today']:.2f}/kg** in today's dollars "
                f"(${last['unit_price']:.2f}/kg in original dollars). PPI regime that month: {last['level']}.")
quote = quote_area.number_input("Quote to check ($/kg, in today's dollars). Leave empty to hide the quote check.",
                                min_value=0.0, value=None, step=0.05, format="%.2f", placeholder="e.g. 3.50")

with tables_area:
    st.subheader("Default: follows the tariff events file")
    st.table(scenario_table(fc_default, price_table, quote))
    if fc_default["tariff_window"].eq(0).all():
        st.caption("No tariff window is active in these months, so Default is the same as OFF. "
                   "It will differ once a new main event is added to the events file.")
    else:
        st.caption("A tariff window from the events file is active in at least one of these months.")
    st.subheader("Tariff pressure ON")
    st.table(scenario_table(fc_on, price_table, quote))
    st.subheader("Tariff pressure OFF")
    st.table(scenario_table(fc_off, price_table, quote))

st.caption(f"Prices are Houston import prices (customs value per kg) from past months with the same PPI regime, converted to "
           f"today's dollars ({latest_cpi_month:%b %Y} CPI). Lower price = the price below which the cheapest quarter of those "
           f"months fell; Higher price = the price above which the most expensive quarter fell; Median = the middle month. "
           f"For High, the 'since 2024' rows use only {int(price_table.loc['High 2024-2026', 'months'])} months, so treat them as a hint. "
           f"Tariff ON adds about +0.7 to +1.1 percentage points of PPI change per month, a historical average from only 3 events.")

# ------------------------------------------------------------ 3. PPI and nickel history with tariff events
st.header("3. PPI and nickel history, with tariff events")
nick = n.loc[n.index >= d2["ds"].min(), "nickel"]
top = d2["ppi"].max() * 1.08
fig3 = make_subplots(specs=[[{"secondary_y": True}]])
fig3.add_trace(go.Scatter(x=d2["ds"], y=d2["ppi"], name="PPI (left)", line=dict(color="black", width=2.5)), secondary_y=False)
fig3.add_trace(go.Scatter(x=nick.index, y=nick, name="Nickel, $/ton (right)", line=dict(color="darkorange", width=2)), secondary_y=True)
fig3.add_trace(go.Scatter(
    x=ev["t"], y=pd.Series(top * 0.985, index=ev.index), mode="markers", name="Tariff events (hover for details)",
    marker=dict(symbol="diamond", size=np.where(ev["is_main"], 12, 8), color=np.where(ev["is_main"], "crimson", "gray")),
    hoverinfo="text",
    hovertext=ev["event_id"] + " (" + ev["announcement_date"].astype(str) + "): " + ev["action"].str.slice(0, 110)), secondary_y=False)
fig3.update_layout(
    height=480, hovermode="closest", margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.1),
    shapes=[dict(type="line", xref="x", yref="paper", x0=d, x1=d, y0=0, y1=1,
                 line=dict(color="crimson" if m else "lightgray", width=2.5 if m else 1, dash="solid" if m else "dot"))
            for d, m in zip(ev["t"], ev["is_main"])])
fig3.update_yaxes(title_text="PPI (Dec 2010 = 100)", range=[d2["ppi"].min() * 0.9, top], secondary_y=False)
fig3.update_yaxes(title_text="Nickel ($/ton)", showgrid=False, tickformat=",", tickmode="auto", secondary_y=True)
st.plotly_chart(fig3, width="stretch")
st.caption("Bold red lines and diamonds are the 3 main events used by the model (Mar 2018, Feb 2025, Jun 2025). "
           "Faint lines are the other, country-specific events. Hover over a diamond to read the event.")

# ------------------------------------------------------------ 4. Houston import prices by PPI regime
st.header("4. Houston import prices and the PPI regime they belong to")
dollars = st.radio("Prices shown in", ["Today's dollars", "Original dollars"], horizontal=True)
price_col = "price_today" if dollars == "Today's dollars" else "unit_price"
rg = reg_all.dropna(subset=[price_col]).reset_index(drop=True)

run_id = (rg["level"] != rg["level"].shift()).cumsum()                  # a new number every time the regime changes
bands = rg.groupby(run_id).agg(start=("ds", "min"), end=("ds", "max"), level=("level", "first"))
colors = {"Low": "rgba(31,119,180,0.18)", "Medium": "rgba(128,128,128,0.18)", "High": "rgba(214,39,40,0.18)"}

fig4 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.38, 0.62], vertical_spacing=0.05,
                     subplot_titles=("PPI (dashed lines = regime cut points)", "Houston import price, shaded by the PPI regime"))
fig4.update_layout(                                                      # shaded regime bands first (this call would overwrite earlier shapes)
    height=620, hovermode="x unified", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.06),
    shapes=[dict(type="rect", xref="x2", yref="y2 domain", x0=s - pd.Timedelta(days=15), x1=e + pd.Timedelta(days=15), y0=0, y1=1,
                 fillcolor=colors[str(l)], line_width=0, layer="below")
            for s, e, l in zip(bands["start"], bands["end"], bands["level"])])
fig4.add_trace(go.Scatter(x=rg["ds"], y=rg["ppi"], name="PPI", line=dict(color="black", width=2.5), showlegend=False), row=1, col=1)
fig4.add_hline(y=100, line_dash="dash", line_color="gray", row=1, col=1)
fig4.add_hline(y=150, line_dash="dash", line_color="gray", row=1, col=1)
fig4.add_trace(go.Scatter(x=rg["ds"], y=rg[price_col], name="Houston import price", line=dict(color="darkorange", width=2), showlegend=False), row=2, col=1)
fig4.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, symbol="square", color=colors["Low"]), name="Low PPI (below 100)"), row=2, col=1)
fig4.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, symbol="square", color=colors["Medium"]), name="Medium PPI (100-150)"), row=2, col=1)
fig4.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, symbol="square", color=colors["High"]), name="High PPI (150 or more)"), row=2, col=1)
fig4.update_yaxes(title_text="PPI", row=1, col=1)
fig4.update_yaxes(title_text="$/kg", row=2, col=1)
st.plotly_chart(fig4, width="stretch")
st.caption("Each shaded stretch is a period when the PPI was Low, Medium or High. These are the months behind the price ranges in section 2.")

with st.expander("Data check"):
    st.write("Data sources: " + "; ".join(f"{k} = {v}" for k, v in sources.items()))
    st.write(f"PPI: {len(ppi)} months, last month {ppi['ds'].max():%Y-%m}")
    st.write(f"Nickel: {len(nickel)} months, last month {nickel['ds'].max():%Y-%m}")
    st.write(f"CPI: {len(cpi)} months, last month {cpi['ds'].max():%Y-%m}")
    st.write(f"Tariff events: {len(events)} rows ({int(ev['is_main'].sum())} main events used by the model)")
    st.write(f"Houston imports: {len(houston)} months, last month {houston.index.max():%Y-%m}, last price ${houston['unit_price'].iloc[-1]:.2f}/kg")
    st.dataframe(price_table)
