import pandas as pd
import numpy as np
import networkx as nx
from scipy.spatial import KDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import requests
import joblib
from datetime import datetime, timedelta

# Configuration
DATA_PATH = 'datasets/storm_drain_w_dc.csv'
MODEL_PATH = 'clog_model.joblib'
PROCESSED_DATA_PATH = 'processed_basins.csv'
CURRENT_YEAR = 2026
API_DECAY = 0.95

def load_and_preprocess(filepath):
    """
    Step 1: Initialize Nodes & Static Features
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return pd.DataFrame()

    # Clean LATITUDE and LONGITUDE columns
    def clean_coord(val):
        if isinstance(val, str):
            parts = val.split('.')
            if len(parts) > 2:
                try:
                    return float(parts[0] + '.' + ''.join(parts[1:]))
                except ValueError:
                    return np.nan
            try:
                return float(val)
            except ValueError:
                return np.nan
        return val

    if 'LATITUDE' in df.columns:
        df['LATITUDE'] = df['LATITUDE'].apply(clean_coord)
    if 'LONGITUDE' in df.columns:
        df['LONGITUDE'] = df['LONGITUDE'].apply(clean_coord)
        
    df = df.dropna(subset=['LATITUDE', 'LONGITUDE'])

    if 'CATCH_BASIN_ID' not in df.columns:
        df['CATCH_BASIN_ID'] = df.index

    # Calculate Pipe Age
    if 'YEAR_MARKED' in df.columns:
        df['YEAR_MARKED'] = pd.to_numeric(df['YEAR_MARKED'], errors='coerce').fillna(2000)
        df['Age'] = CURRENT_YEAR - df['YEAR_MARKED']
    else:
        df['Age'] = np.random.randint(5, 50, size=len(df))

    return df

def infer_connectivity(df):
    """
    Step 1: Establish the "Spatial Graph"
    """
    if 'LATITUDE' not in df.columns or 'LONGITUDE' not in df.columns:
        return nx.DiGraph()

    coords = df[['LATITUDE', 'LONGITUDE']].values
    tree = KDTree(coords)
    
    # Find 3 nearest neighbors (k=4 because the first one is the point itself)
    dists, indices = tree.query(coords, k=4)
    
    G = nx.DiGraph()
    ids = df['CATCH_BASIN_ID'].values
    
    for i, neighbors in enumerate(indices):
        u = ids[i]
        G.add_node(u)
        # Connect to 2-3 nearest neighbors
        # Heuristic: Flow towards the neighbor that appears "downstream" 
        # (Since we lack elevation, we'll just connect to neighbors for the graph structure)
        for neighbor_idx in neighbors[1:]:
            v = ids[neighbor_idx]
            # In a real app with elevation: if elev[u] > elev[v]: G.add_edge(u, v)
            # Here we just create edges to represent the network
            G.add_edge(u, v)
            
    return G

def fetch_weather_data():
    """
    Step 2: Fetch Real Weather Data (Open-Meteo)
    """
    print("Fetching historical weather data...")
    # DC Coordinates: 38.9072° N, 77.0369° W
    # Last 12 months (approx 2025)
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 38.9072,
        "longitude": -77.0369,
        "start_date": "2025-01-01",
        "end_date": "2025-12-31",
        "hourly": "precipitation"
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        hourly = data.get('hourly', {})
        df_weather = pd.DataFrame({
            'time': pd.to_datetime(hourly.get('time', [])),
            'precipitation': hourly.get('precipitation', [])
        })
        return df_weather
    except Exception as e:
        print(f"Failed to fetch weather data: {e}")
        # Fallback to synthetic
        dates = pd.date_range(start='2025-01-01', end='2025-12-31', freq='H')
        return pd.DataFrame({
            'time': dates,
            'precipitation': np.random.gamma(shape=1, scale=1, size=len(dates)) * (np.random.rand(len(dates)) > 0.8)
        })

def calculate_api(weather_df):
    """
    Step 3: Engineer "Memory" Features (API)
    """
    precip = weather_df['precipitation'].values
    api = np.zeros_like(precip)
    
    for t in range(1, len(precip)):
        api[t] = precip[t] + (API_DECAY * api[t-1])
        
    weather_df['API'] = api
    return weather_df

def generate_training_data(df_basins, df_weather):
    """
    Step 4: Synthetic Training Data
    """
    print("Generating training dataset...")
    
    # We need to combine basins with weather to create a training set.
    # Since creating a row for every basin for every hour is too large (2000 basins * 8760 hours = 17M rows),
    # we will sample.
    
    # 1. Sample random timepoints
    n_samples = 50000
    sample_indices = np.random.choice(len(df_weather), n_samples)
    sampled_weather = df_weather.iloc[sample_indices].reset_index(drop=True)
    
    # 2. Sample random basins
    sampled_basins = df_basins.sample(n_samples, replace=True).reset_index(drop=True)
    
    # 3. Combine
    df_train = pd.concat([sampled_basins[['Age']], sampled_weather[['precipitation', 'API']]], axis=1)
    df_train.rename(columns={'precipitation': 'Rainfall'}, inplace=True)
    
    # 4. Labeling Logic
    # Label = 1 if (Rainfall > 25mm) AND (Pipe_Age > 30 years) AND (API > 70).
    conditions = (
        (df_train['Rainfall'] > 25) & 
        (df_train['Age'] > 30) & 
        (df_train['API'] > 70)
    )
    df_train['Clog_Risk'] = conditions.astype(int)
    
    # 5. Add Noise (Flip 5% of labels)
    noise_mask = np.random.rand(len(df_train)) < 0.05
    df_train.loc[noise_mask, 'Clog_Risk'] = 1 - df_train.loc[noise_mask, 'Clog_Risk']
    
    # Add some more positive cases randomly to balance slightly if needed, 
    # or rely on the noise to create "soft" boundaries
    
    return df_train

def train_and_save_model(df_train):
    """
    Step 5: Train the ML Model
    """
    print("Training Random Forest Model...")
    
    features = ['Age', 'Rainfall', 'API']
    X = df_train[features]
    y = df_train['Clog_Risk']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X, y)
    
    print("Model trained.")
    print(classification_report(y, model.predict(X)))
    
    # Save model
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model

if __name__ == "__main__":
    # 1. Load Basins
    df_basins = load_and_preprocess(DATA_PATH)
    if df_basins.empty:
        exit()
        
    # Save processed basins for dashboard
    df_basins.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved processed basins to {PROCESSED_DATA_PATH}")

    # 2. Build Graph (Optional for now, but good for future features)
    G = infer_connectivity(df_basins)
    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # 3. Get Weather & Calculate API
    df_weather = fetch_weather_data()
    df_weather = calculate_api(df_weather)
    
    # 4. Generate Training Data
    df_train = generate_training_data(df_basins, df_weather)
    
    # 5. Train & Save
    train_and_save_model(df_train)
