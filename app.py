"""Smart Electricity Prediction System - Streamlit entry point."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from electricity.data import make_demo_data, normalize_upload
from electricity.forecasting import ForecastResult, forecast_consumption
from electricity.recommendations import make_recommendations
from electricity.simulation import APPLIANCES, appliance_summary

st.set_page_config(page_title="Smart Electricity", page_icon="⚡", layout="wide")

st.title("⚡ Smart Electricity Prediction System")
st.caption("Understand household usage, estimate bills, and explore ways to save energy.")


@st.cache_data(show_spinner=False)
def demo_data() -> pd.DataFrame:
    return make_demo_data()


with st.sidebar:
    st.header("Data and settings")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"], help="Provide a date/time column and an electricity consumption column in kWh.")
    st.caption("Required CSV fields: date/time and consumption (kWh). Common column names are detected automatically.")
    model_name = st.selectbox("Forecast model", ["Random Forest", "Linear Regression"])
    horizon = st.slider("Forecast horizon (days)", min_value=7, max_value=30, value=14)
    rate = st.number_input("Electricity rate (₹ per kWh)", min_value=0.0, value=8.0, step=0.5)
    fixed_charge = st.number_input("Monthly fixed charge (₹)", min_value=0.0, value=100.0, step=25.0)

try:
    if uploaded is not None:
        usage = normalize_upload(pd.read_csv(uploaded))
        data_label = "Uploaded data"
    else:
        usage = demo_data()
        data_label = "Demo data"
except (ValueError, pd.errors.ParserError) as exc:
    st.error(f"Could not read the uploaded data: {exc}")
    st.stop()

st.info(f"Showing **{data_label}** · {len(usage):,} daily records · {usage['date'].min():%d %b %Y} to {usage['date'].max():%d %b %Y}")

try:
    result: ForecastResult = forecast_consumption(usage, horizon=horizon, model_name=model_name)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

monthly_kwh = float(usage.tail(30)["kwh"].sum())
estimated_bill = monthly_kwh * rate + fixed_charge
average_daily = float(usage.tail(30)["kwh"].mean())
forecast_total = float(result.forecast["predicted_kwh"].sum())

metric_cols = st.columns(4)
metric_cols[0].metric("Last 30 days", f"{monthly_kwh:,.1f} kWh")
metric_cols[1].metric("Average per day", f"{average_daily:,.2f} kWh")
metric_cols[2].metric("Estimated monthly bill", f"₹{estimated_bill:,.0f}")
metric_cols[3].metric(f"Next {horizon} days", f"{forecast_total:,.1f} kWh")

tab_overview, tab_forecast, tab_savings, tab_home, tab_data = st.tabs(["Overview", "Forecast", "Save energy", "Virtual home", "Data"])

with tab_overview:
    left, right = st.columns([1.6, 1])
    with left:
        st.subheader("Daily electricity consumption")
        history = usage.tail(90)
        fig = px.area(history, x="date", y="kwh", labels={"date": "Date", "kwh": "Consumption (kWh)"}, template="plotly_white")
        fig.update_traces(line_color="#1769aa", fillcolor="rgba(23,105,170,0.18)")
        fig.update_layout(margin=dict(l=10, r=10, t=15, b=10), height=350)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("At a glance")
        st.write(f"**Highest day:** {usage.loc[usage.kwh.idxmax(), 'date']:%d %b} · {usage.kwh.max():.2f} kWh")
        st.write(f"**Lowest day:** {usage.loc[usage.kwh.idxmin(), 'date']:%d %b} · {usage.kwh.min():.2f} kWh")
        st.write(f"**Forecast model:** {result.model_name}")
        if result.mae is not None:
            st.write(f"**Holdout MAE:** {result.mae:.2f} kWh/day")
        st.caption("The holdout score is measured on the most recent portion of available history. It is an estimate, not a guarantee of future accuracy.")

with tab_forecast:
    st.subheader("Predicted daily consumption")
    combined = pd.concat([
        usage.tail(45).assign(series="Actual", value=lambda frame: frame.kwh)[["date", "series", "value"]],
        result.forecast.assign(series="Forecast", value=lambda frame: frame.predicted_kwh)[["date", "series", "value"]],
    ], ignore_index=True)
    fig = px.line(combined, x="date", y="value", color="series", markers=True, labels={"value": "Consumption (kWh)", "date": "Date"}, template="plotly_white")
    fig.update_layout(margin=dict(l=10, r=10, t=15, b=10), height=400)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(result.forecast.rename(columns={"date": "Date", "predicted_kwh": "Predicted kWh"}).style.format({"Predicted kWh": "{:.2f}"}), hide_index=True, width="stretch")

with tab_savings:
    st.subheader("Energy-saving suggestions")
    for item in make_recommendations(usage, result.forecast):
        st.markdown(f"- {item}")
    st.markdown("#### Bill estimate")
    st.write(f"Estimated energy charge: **₹{monthly_kwh * rate:,.2f}**  ")
    st.write(f"Fixed charge: **₹{fixed_charge:,.2f}**  ")
    st.write(f"Estimated total: **₹{estimated_bill:,.2f}**")
    st.caption("This simple estimate uses one user-entered rate and does not include taxes, slab tariffs, or provider-specific fees.")

with tab_home:
    st.subheader("Virtual appliance controls")
    st.write("Switches here are a software demonstration. They do not control physical devices.")
    if "appliance_states" not in st.session_state:
        st.session_state.appliance_states = {name: False for name in APPLIANCES}
    cols = st.columns(3)
    for i, (name, watts) in enumerate(APPLIANCES.items()):
        with cols[i % 3]:
            st.session_state.appliance_states[name] = st.toggle(f"{name} · {watts} W", value=st.session_state.appliance_states[name], key=f"toggle_{name}")
    active_count, active_watts, daily_cost = appliance_summary(st.session_state.appliance_states, rate)
    a, b, c = st.columns(3)
    a.metric("Appliances on", str(active_count))
    b.metric("Simulated load", f"{active_watts:,} W")
    c.metric("If left on 1 hour", f"₹{daily_cost:.2f}")
    st.caption("The hourly cost is an illustrative estimate based on the selected electricity rate and active appliance wattage.")

with tab_data:
    st.subheader("Consumption records")
    st.dataframe(usage.rename(columns={"date": "Date", "kwh": "Consumption (kWh)"}), hide_index=True, width="stretch")
    csv_bytes = usage.to_csv(index=False).encode("utf-8")
    st.download_button("Download normalized data as CSV", csv_bytes, "electricity_usage.csv", "text/csv")

st.divider()
st.caption("Smart Electricity Prediction System · Educational prototype. Forecasts depend on the quality and history of the supplied data.")
