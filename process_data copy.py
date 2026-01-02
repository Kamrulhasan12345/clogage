import pandas as pd
import numpy as np
import networkx as nx
from scipy.spatial import KDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Configuration
DATA_PATH = 'datasets/storm_drain_w_dc.csv'
SIMULATION_HOURS = 30 * 24  # 30 days of hourly data
API_DECAY = 0.95
CURRENT_YEAR = 2024

def load_and_preprocess(filepath):
    """
    Step 1: Initialize Nodes
    Load CSV and calculate static features like Age.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return pd.DataFrame()

    # Clean LATITUDE and LONGITUDE columns
    def clean_coord(val):
        if isinstance(val, str):
            # Remove all dots except the first one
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
        
    # Drop rows with invalid coordinates
    df = df.dropna(subset=['LATITUDE', 'LONGITUDE'])

    # Ensure we have a unique ID. If CATCH_BASIN_ID is missing, use index.
    if 'CATCH_BASIN_ID' not in df.columns:
        df['CATCH_BASIN_ID'] = df.index

    # Calculate Pipe Age
    if 'YEAR_MARKED' in df.columns:
        # Handle non-numeric or missing years if necessary
        df['YEAR_MARKED'] = pd.to_numeric(df['YEAR_MARKED'], errors='coerce').fillna(2000)
        df['Age'] = CURRENT_YEAR - df['YEAR_MARKED']
    else:
        print("Warning: 'YEAR_MARKED' column not found. Simulating Age.")
        df['Age'] = np.random.randint(5, 50, size=len(df))

    return df

def infer_connectivity(df):
    """
    Step 1 (Continued): Infer Connectivity (Edges)
    Use KDTree to find nearest neighbors to simulate pipe connections.
    """
    if 'LATITUDE' not in df.columns or 'LONGITUDE' not in df.columns:
        print("Missing spatial columns. Cannot infer connectivity.")
        return nx.Graph()

    coords = df[['LATITUDE', 'LONGITUDE']].values
    tree = KDTree(coords)

    # Distance threshold: approx 0.0005 degrees is roughly 50 meters
    dist_threshold = 0.0005 
    
    edges = []
    ids = df['CATCH_BASIN_ID'].values
    
    # Query all pairs within distance
    pairs = tree.query_pairs(r=dist_threshold)
    
    for i, j in pairs:
        # In a real scenario with elevation, we would check:
        # if elevation[i] > elevation[j]: add_edge(i, j)
        edges.append((ids[i], ids[j]))

    # Create Graph
    G = nx.Graph()
    G.add_nodes_from(ids)
    G.add_edges_from(edges)
    
    return G

def generate_synthetic_data(df_basins):
    """
    Step 2: Generate Synthetic Data
    Simulate rainfall, API, and clog events over time.
    """
    print("Generating synthetic weather and sensor data...")
    
    # 1. Simulate Rainfall Time-Series (Gamma Distribution)
    # Shape=2, Scale=2 gives a right-skewed distribution (mostly low, some spikes)
    rainfall_series = np.random.gamma(shape=2, scale=2, size=SIMULATION_HOURS)
    # Force some dry periods (if rain < 1mm, set to 0)
    rainfall_series[rainfall_series < 1] = 0
    
    # 2. Calculate Antecedent Precipitation Index (API)
    api_series = np.zeros_like(rainfall_series)
    for t in range(1, SIMULATION_HOURS):
        api_series[t] = rainfall_series[t] + (API_DECAY * api_series[t-1])

    records = []
    
    # Convert basins to list of dicts for faster iteration
    basins = df_basins.to_dict('records')
    
    for t in range(SIMULATION_HOURS):
        current_rain = rainfall_series[t]
        current_api = api_series[t]
        
        for basin in basins:
            basin_id = basin['CATCH_BASIN_ID']
            age = basin.get('Age', 0)
            
            # --- Logic Triggers for Clog Probability ---
            prob_clog = 0.01 # Base probability
            
            # Age Trigger
            if age > 30:
                prob_clog += 0.15
            
            # Intensity Trigger (Siltation)
            if current_rain > 25:
                prob_clog += 0.30
                
            # Memory Trigger (Saturation)
            if current_api > 80:
                prob_clog += 0.25
                
            # Determine Label
            is_clogged = 1 if np.random.rand() < prob_clog else 0
            
            # --- Simulate Sensor Feedback ---
            if is_clogged:
                # Clogged: Depth spikes, Flow drops, H2S rises
                sensor_depth = 95 + np.random.normal(0, 2)
                sensor_flow = 0 + np.random.normal(0, 0.5)
                sensor_h2s = 50 + np.random.normal(0, 10)
            else:
                # Normal: Depth correlates with rain, Flow is high
                sensor_depth = (current_rain * 0.5) + np.random.normal(0, 1)
                sensor_flow = (current_rain * 2) + np.random.normal(0, 2)
                sensor_h2s = 5 + np.random.normal(0, 2)
            
            # Ensure non-negative sensor readings
            sensor_depth = max(0, sensor_depth)
            sensor_flow = max(0, sensor_flow)
            sensor_h2s = max(0, sensor_h2s)

            records.append({
                'Time_Step': t,
                'CATCH_BASIN_ID': basin_id,
                'LATITUDE': basin.get('LATITUDE'),
                'LONGITUDE': basin.get('LONGITUDE'),
                'Age': age,
                'Rainfall': current_rain,
                'API': current_api,
                'Sensor_Depth': sensor_depth,
                'Sensor_Flow': sensor_flow,
                'Sensor_H2S': sensor_h2s,
                'Clog_Label': is_clogged
            })
            
    return pd.DataFrame(records)

def train_model(df):
    """
    Step 3: Train Random Forest Classifier
    """
    print("Training Random Forest Model...")
    
    features = ['Age', 'Rainfall', 'API', 'Sensor_Depth', 'Sensor_Flow', 'Sensor_H2S']
    target = 'Clog_Label'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    
    print("\n--- Model Performance ---")
    print(classification_report(y_test, y_pred))
    
    print("\n--- Feature Importance ---")
    importances = clf.feature_importances_
    for name, imp in zip(features, importances):
        print(f"{name}: {imp:.4f}")
        
    return clf

if __name__ == "__main__":
    # 1. Load Data
    df_basins = load_and_preprocess(DATA_PATH)
    
    if not df_basins.empty:
        print(f"Loaded {len(df_basins)} basins.")
        
        # 2. Infer Connectivity (Graph)
        G = infer_connectivity(df_basins)
        print(f"Inferred Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        
        # Optimization: Subsample basins for simulation speed if dataset is large
        if len(df_basins) > 50:
            print("Subsampling 50 basins for simulation speed...")
            df_sim_input = df_basins.sample(50, random_state=42)
        else:
            df_sim_input = df_basins

        # 3. Generate Data
        simulation_df = generate_synthetic_data(df_sim_input)
        print(f"Generated {len(simulation_df)} rows of synthetic training data.")
        
        # 4. Train Model
        model = train_model(simulation_df)
        
        # Save processed data for dashboard
        simulation_df.to_csv("synthetic_clog_data.csv", index=False)
        print("Saved synthetic data to synthetic_clog_data.csv")
