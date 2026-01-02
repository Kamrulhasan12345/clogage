import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk

st.set_page_config(layout="wide", page_title="ClogAge Dashboard")

st.title("Storm Drain Clog Prediction Dashboard")

# Load data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("synthetic_clog_data.csv")
        return df
    except FileNotFoundError:
        return None

df = load_data()

if df is None:
    st.error("Data file 'synthetic_clog_data.csv' not found. Please run `python process_data.py` first.")
    st.stop()

# Sidebar controls
st.sidebar.header("Simulation Controls")
time_step = st.sidebar.slider("Time Step (Hour)", min_value=int(df['Time_Step'].min()), max_value=int(df['Time_Step'].max()), value=0)

# Filter data for current time step
current_df = df[df['Time_Step'] == time_step].copy()

# Metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Rainfall (mm)", f"{current_df['Rainfall'].iloc[0]:.2f}")
with col2:
    st.metric("API (Saturation)", f"{current_df['API'].iloc[0]:.2f}")
with col3:
    clogged_count = current_df['Clog_Label'].sum()
    st.metric("Active Clogs", int(clogged_count))

# Map Visualization
st.subheader(f"Drainage System Status - Hour {time_step}")

# Assign colors based on Clog_Label (Simulating probability for visualization)
# Green: Normal, Red: Clogged
def get_color(row):
    if row['Clog_Label'] == 1:
        return [255, 0, 0, 200]  # Red
    else:
        # Visualize risk based on Age/API even if not clogged yet
        risk_score = (row['Age'] / 50) * 0.5 + (row['API'] / 100) * 0.5
        if risk_score > 0.6:
            return [255, 255, 0, 200] # Yellow
        return [0, 255, 0, 200] # Green

current_df['color'] = current_df.apply(get_color, axis=1)

layer = pdk.Layer(
    "ScatterplotLayer",
    current_df,
    get_position=["LONGITUDE", "LATITUDE"],
    get_color="color",
    get_radius=30,
    pickable=True,
)

view_state = pdk.ViewState(
    latitude=current_df['LATITUDE'].mean(),
    longitude=current_df['LONGITUDE'].mean(),
    zoom=13,
    pitch=0,
)

tooltip = {
    "html": "<b>ID:</b> {CATCH_BASIN_ID}<br/><b>Age:</b> {Age}<br/><b>Status:</b> {Clog_Label}",
    "style": {"backgroundColor": "steelblue", "color": "white"}
}

st.pydeck_chart(pdk.Deck(
    layers=[layer], 
    initial_view_state=view_state,
    tooltip=tooltip
))

st.subheader("Recent Sensor Data")
st.dataframe(current_df[['CATCH_BASIN_ID', 'Age', 'Sensor_Depth', 'Sensor_Flow', 'Sensor_H2S', 'Clog_Label']].head(10))
