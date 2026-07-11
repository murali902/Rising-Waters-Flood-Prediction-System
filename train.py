import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def generate_synthetic_data(num_samples=5000, random_state=42):
    np.random.seed(random_state)
    
    # Generate features
    # 1. Annual Rainfall (mm): 1000 to 4500
    annual_rainfall = np.random.uniform(1000, 4500, num_samples)
    
    # 2. Monsoon Rainfall (mm): highly correlated with annual rainfall (usually 60-80% of annual)
    monsoon_ratio = np.random.uniform(0.6, 0.8, num_samples)
    monsoon_rainfall = annual_rainfall * monsoon_ratio + np.random.normal(0, 100, num_samples)
    monsoon_rainfall = np.clip(monsoon_rainfall, 500, 4000)
    
    # 3. Cloud Visibility (index from 0 to 10, lower is worse visibility/higher clouds)
    cloud_visibility = np.random.uniform(0, 10, num_samples)
    
    # 4. Wet Days (rainy days during monsoon): 10 to 100 days
    wet_days = np.random.randint(10, 100, num_samples)
    
    # 5. Previous Floods (count in past 10 years): 0 to 8
    previous_floods = np.random.randint(0, 9, num_samples)
    
    # 6. River Level Rise (meters above base level): 0 to 10 meters
    river_level = np.random.uniform(0, 10, num_samples)
    
    # 7. Drainage Efficiency Score (1 to 10, higher is better drainage)
    drainage_efficiency = np.random.uniform(1, 10, num_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'AnnualRainfall': annual_rainfall,
        'MonsoonRainfall': monsoon_rainfall,
        'CloudVisibility': cloud_visibility,
        'WetDays': wet_days,
        'PreviousFloods': previous_floods,
        'RiverLevel': river_level,
        'DrainageEfficiency': drainage_efficiency
    })
    
    # Define Flood Probability Formula
    # Factors that increase flood risk: high monsoon rainfall, low cloud visibility (more thick clouds),
    # more wet days, history of previous floods, high river level rise.
    # Factors that decrease flood risk: high drainage efficiency.
    
    # Normalize features for probability score calculation
    norm_monsoon = (monsoon_rainfall - 500) / 3500
    norm_vis = (10 - cloud_visibility) / 10 # lower visibility -> higher score
    norm_wet = wet_days / 100
    norm_prev = previous_floods / 8
    norm_river = river_level / 10
    norm_drain = (10 - drainage_efficiency) / 9 # lower drainage -> higher score
    
    prob_score = (
        0.30 * norm_monsoon +
        0.10 * norm_vis +
        0.15 * norm_wet +
        0.10 * norm_prev +
        0.25 * norm_river +
        0.10 * norm_drain
    )
    
    # Add random noise
    noise = np.random.normal(0, 0.05, num_samples)
    final_prob = np.clip(prob_score + noise, 0, 1)
    
    # Target label: Flood (1) if final_prob >= 0.52 else No Flood (0)
    df['FloodLikelihood'] = final_prob
    df['Flood'] = (final_prob >= 0.52).astype(int)
    
    return df

def train_and_save_model():
    print("Generating synthetic meteorological data...")
    df = generate_synthetic_data(num_samples=5000)
    
    # Features & target
    feature_cols = [
        'AnnualRainfall', 'MonsoonRainfall', 'CloudVisibility',
        'WetDays', 'PreviousFloods', 'RiverLevel', 'DrainageEfficiency'
    ]
    X = df[feature_cols]
    y = df['Flood']
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest Classifier
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the scaler and model
    os.makedirs('models', exist_ok=True)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    print("Model and Scaler successfully saved to 'models/' directory.")

if __name__ == '__main__':
    train_and_save_model()
