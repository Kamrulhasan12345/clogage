import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import joblib

st.set_page_config(layout="wide", page_title="ClogAge AI Predictor")

st.title("🌊 ClogAge: Predictive Drainage Maintenance")

# Load resources
@st.cache_resource
def load_model():
    try:
        return joblib.load("clog_model.joblib")
    except FileNotFoundError:
        return None

@st.cache_data
def load_basin_data():
    try:
        return pd.read_csv("processed_basins.csv")
    except FileNotFoundError:
        return None

model = load_model()
df_basins = load_basin_data()

if model is None or df_basins is None:
    st.error("Model or data not found. Please run `python process_data.py` first.")
    st.stop()

# Sidebar: Simulation Controls
st.sidebar.header("🔮 Future Forecast Simulation")

st.sidebar.markdown("### 1. Set Antecedent Conditions")
api_input = st.sidebar.slider(
    "Soil Saturation (API)", 
    min_value=0.0, 
    max_value=150.0, 
    value=50.0,
    help="Antecedent Precipitation Index: How wet is the ground from previous days?"
)

st.sidebar.markdown("### 2. Simulate Storm Event")
rain_input = st.sidebar.slider(
    "Storm Intensity (mm/hr)", 
    min_value=0.0, 
    max_value=100.0, 
    value=0.0,
    help="Predicted rainfall for the upcoming hour."
)

# Live Inference
st.subheader("Real-Time Clog Risk Prediction")

# Prepare input for model
# Features must match training: ['Age', 'Rainfall', 'API']
input_data = df_basins[['Age']].copy()
input_data['Rainfall'] = rain_input
input_data['API'] = api_input

# Predict Probabilities
probs = model.predict_proba(input_data)[:, 1] # Probability of class 1 (Clog)
df_basins['Risk_Prob'] = probs

# Metrics
col1, col2, col3 = st.columns(3)
high_risk_count = (probs > 0.6).sum()
med_risk_count = ((probs >= 0.2) & (probs <= 0.6)).sum()

with col1:
    st.metric("High Risk Basins (>60%)", int(high_risk_count), delta_color="inverse")
with col2:
    st.metric("Medium Risk Basins (20-60%)", int(med_risk_count), delta_color="off")
with col3:
    st.metric("System Stress Level", f"{api_input:.1f} API")

# Visualization Logic
def get_color(prob):
    if prob > 0.6:
        return [255, 0, 0, 200]  # Red
    elif prob > 0.2:
        return [255, 255, 0, 200]  # Yellow
    else:
        return [0, 255, 0, 100]  # Green

df_basins['color'] = df_basins['Risk_Prob'].apply(get_color)

# Map
layer = pdk.Layer(
    "ScatterplotLayer",
    df_basins,
    get_position=["LONGITUDE", "LATITUDE"],
    get_color="color",
    get_radius=50,
    pickable=True,
)

view_state = pdk.ViewState(
    latitude=df_basins['LATITUDE'].mean(),
    longitude=df_basins['LONGITUDE'].mean(),
    zoom=12,
    pitch=0,
)

tooltip = {
    "html": "<b>ID:</b> {CATCH_BASIN_ID}<br/><b>Age:</b> {Age} years<br/><b>Risk Probability:</b> {Risk_Prob}",
    "style": {"backgroundColor": "steelblue", "color": "white"}
}

st.pydeck_chart(pdk.Deck(
    layers=[layer], 
    initial_view_state=view_state,
    tooltip=tooltip
))

st.markdown("""
---
**Legend:**
- 🟢 **Low Risk (<20%)**: System functioning normally.
- 🟡 **Medium Risk (20-60%)**: Preventive maintenance recommended.
- 🔴 **High Risk (>60%)**: Immediate action required. High flood probability.
""")
