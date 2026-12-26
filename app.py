"""Run with: streamlit run app.py"""
import os
import joblib
import pandas as pd
import streamlit as st
import train
from train import COLS

st.title("Predictive Maintenance: Remaining Useful Life")


@st.cache_resource
def get_model():
    if not os.path.exists("model.joblib"):
        train.main()
    return joblib.load("model.joblib")


try:
    bundle = get_model()
except FileNotFoundError:
    st.error("Training data files are missing.")
    st.stop()

file = st.file_uploader("Upload sensor data (C-MAPSS format, .txt)", type="txt") or "test_FD001.txt"
if file is None:
    st.stop()
try:
    df = pd.read_csv(file, sep=r"\s+", header=None)
    df.columns = COLS
    df = df.astype(float)
except ValueError:
    st.error("The file must contain 26 numeric columns separated by spaces.")
    st.stop()

unit = st.selectbox("Engine number", sorted(df["unit"].unique().astype(int)))
data = df[df["unit"] == unit].sort_values("cycle")
rul = float(bundle["model"].predict(data[bundle["features"]].tail(1))[0])

st.metric("Predicted remaining cycles", f"{rul:.0f}")
if rul > 80:
    st.success("Healthy: continue normal operation.")
elif rul > 30:
    st.warning("Warning: schedule an inspection.")
else:
    st.error("Critical: plan maintenance immediately.")
st.caption(f"Model: {bundle['name']}")

sensor = st.selectbox("Sensor trend", [f for f in bundle["features"] if f.startswith("s") and f[1].isdigit()])
import altair as alt
st.altair_chart(alt.Chart(data).mark_line().encode(x="cycle", y=alt.Y(sensor).scale(zero=False)))
