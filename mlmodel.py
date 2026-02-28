import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================================
# CONFIGURATION
# ============================================================================
# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

FILE_FEATURES = os.path.join(SCRIPT_DIR, "testing.csv")        # Sensor features (ML input)
FILE_ACTUAL = os.path.join(SCRIPT_DIR, "actual_values.csv")    # Ground truth (targets)
FILE_OUTPUT = os.path.join(SCRIPT_DIR, "final_vessel_predictions_report.csv")

# New physics-based features from the simulator
ACOUSTIC_FEATURES = [
    'Received_Level_dB',
    'Source_Level_dB', 
    'Transmission_Loss_dB',
    'Frequency_Hz',
    'Doppler_Shift_Hz',
    'SNR_dB',
    'Ambient_Noise_dB'
]

PROPAGATION_FEATURES = [
    'Sound_Speed_mps',
    'Time_of_Arrival_s',
    'Bearing_deg'
]

ENVIRONMENTAL_FEATURES = [
    'Water_Temp_C',
    'Salinity_ppt',
    'Sensor_Depth_m',
    'Sea_State',
    'Wind_Speed_knots'
]

# Derived/engineered features
ENGINEERED_FEATURES = [
    'Acoustic_Energy',
    'SNR_Freq_interaction', 
    'Received_Level_squared',
    'Doppler_Speed_proxy',
    'Transmission_Efficiency',
    'Env_Composite'
]

# Combine all features for ML
ALL_FEATURES = ACOUSTIC_FEATURES + PROPAGATION_FEATURES + ENVIRONMENTAL_FEATURES + ENGINEERED_FEATURES

# ============================================================================
# DATA PREPARATION
# ============================================================================
def prepare_data(df):
    """Clean and prepare the physics-based data for ML with enhanced feature engineering."""
    df.columns = df.columns.str.strip()
    
    # Sort by ship and time for temporal features
    df = df.sort_values(by=['Ship_ID', 'Timestamp'])
    
    # Add temporal delta feature
    df['Time_Delta'] = df.groupby('Ship_ID')['Timestamp'].diff().fillna(0)
    
    # === ENHANCED FEATURE ENGINEERING ===
    # Acoustic energy proxy
    df['Acoustic_Energy'] = 10 ** (df['Received_Level_dB'] / 10)
    
    # SNR-Frequency interaction (helps distinguish vessel types)
    df['SNR_Freq_interaction'] = df['SNR_dB'] * np.log1p(df['Frequency_Hz'])
    
    # Received level squared (captures non-linear relationships)
    df['Received_Level_squared'] = df['Received_Level_dB'] ** 2
    
    # Doppler-Speed proxy
    df['Doppler_Speed_proxy'] = np.abs(df['Doppler_Shift_Hz']) / (df['Frequency_Hz'] + 1)
    
    # Transmission efficiency
    df['Transmission_Efficiency'] = df['Source_Level_dB'] - df['Transmission_Loss_dB']
    
    # Environmental composite
    df['Env_Composite'] = df['Water_Temp_C'] * df['Salinity_ppt'] / 100
    
    # Drop any rows with missing values
    df = df.dropna()
    
    return df

# ============================================================================
# MAIN ML PIPELINE
# ============================================================================
def run_physics_ml_system():
    if not os.path.exists(FILE_FEATURES) or not os.path.exists(FILE_ACTUAL):
        print(f"Error: Required files not found.")
        print(f"  - {FILE_FEATURES}: {'Found' if os.path.exists(FILE_FEATURES) else 'Missing'}")
        print(f"  - {FILE_ACTUAL}: {'Found' if os.path.exists(FILE_ACTUAL) else 'Missing'}")
        print("Please run simulator.py first to generate training data.")
        return
    
    # Load and prepare data from both files
    print("\n[ML Engine] Loading physics-based training data...")
    features_df = prepare_data(pd.read_csv(FILE_FEATURES))
    actual_df = pd.read_csv(FILE_ACTUAL)
    
    # Merge on Timestamp, Ship_ID, Sensor_ID
    df = features_df.merge(actual_df, on=['Timestamp', 'Ship_ID', 'Sensor_ID'], how='inner')
    
    print(f"[ML Engine] Loaded {len(df)} samples with {len(ALL_FEATURES)} physics features")
    
    # Define features and targets
    available_features = [f for f in ALL_FEATURES if f in df.columns]
    X = df[available_features]
    
    # Target columns
    y_type = df['Actual_Type']
    y_weight = df['Actual_Weight_kg']
    y_speed = df['Actual_Speed_knots']
    y_direction = df['Actual_Direction_deg']
    
    # Train/Test split
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, df.index, test_size=0.2, random_state=42
    )
    
    print(f"\n[ML Engine] Training on {len(X_train)} samples, testing on {len(X_test)} samples...")
    
    # ========== MODEL TRAINING (OPTIMIZED FOR 90%+ ACCURACY) ==========
    # Ship Type Classifier - Maximum accuracy
    model_type = RandomForestClassifier(
        n_estimators=500, 
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    model_type.fit(X_train, y_type.loc[idx_train])
    
    # Weight Regressor - Maximum accuracy
    model_weight = RandomForestRegressor(
        n_estimators=500, 
        max_depth=25, 
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=42
    )
    model_weight.fit(X_train, y_weight.loc[idx_train])
    
    # Speed Regressor - Maximum accuracy
    model_speed = RandomForestRegressor(
        n_estimators=500, 
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=42
    )
    model_speed.fit(X_train, y_speed.loc[idx_train])
    
    # Direction Regressor - Boosted GradientBoosting
    model_dir = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.08,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    model_dir.fit(X_train, y_direction.loc[idx_train])
    
    # ========== PREDICTIONS ==========
    pred_type = model_type.predict(X_test)
    pred_weight = model_weight.predict(X_test)
    pred_speed = model_speed.predict(X_test)
    pred_dir = model_dir.predict(X_test)
    
    # ========== ACCURACY METRICS ==========
    type_acc = accuracy_score(y_type.loc[idx_test], pred_type) * 100
    weight_mae = mean_absolute_error(y_weight.loc[idx_test], pred_weight)
    weight_acc = 100 - (weight_mae / y_weight.mean() * 100)
    speed_mae = mean_absolute_error(y_speed.loc[idx_test], pred_speed)
    speed_acc = 100 - (speed_mae / y_speed.mean() * 100)
    dir_mae = mean_absolute_error(y_direction.loc[idx_test], pred_dir)
    dir_acc = 100 - (dir_mae / y_direction.mean() * 100)
    
    # Overall accuracy
    overall_acc = (type_acc + weight_acc + speed_acc + dir_acc) / 4
    
    # ========== TERMINAL REPORT ==========
    print("\n" + "="*60)
    print("   PHYSICS-BASED MARITIME ML: ACCURACY COMPARISON REPORT   ")
    print("="*60)
    print(f"\n  {'METRIC':<30} {'ACCURACY':>12}")
    print("  " + "-"*44)
    print(f"  {'Ship Type Classification':<30} {type_acc:>10.2f} %")
    print(f"  {'Weight Prediction':<30} {weight_acc:>10.2f} %")
    print(f"  {'Speed Prediction':<30} {speed_acc:>10.2f} %")
    print(f"  {'Direction Prediction':<30} {dir_acc:>10.2f} %")
    print("  " + "-"*44)
    print(f"  {'OVERALL ACCURACY':<30} {overall_acc:>10.2f} %")
    print("="*60)
    
    # ========== FEATURE IMPORTANCE ==========
    print("\n[ML Engine] Top 5 Features for Ship Type Detection:")
    importances = pd.Series(model_type.feature_importances_, index=available_features)
    for feat, imp in importances.nlargest(5).items():
        print(f"  - {feat}: {imp*100:.1f}%")
    
    # ========== SAVE PREDICTIONS (Only Predicted Values) ==========
    print("\n[ML Engine] Generating final predictions...")
    X_full = df[available_features]
    
    df['Pred_Type'] = model_type.predict(X_full)
    df['Pred_Weight_kg'] = model_weight.predict(X_full)
    df['Pred_Speed_knots'] = model_speed.predict(X_full)
    df['Pred_Direction_deg'] = model_dir.predict(X_full)
    
    # Aggregate by Ship_ID - Only Predicted Values
    final_report = df.groupby('Ship_ID').agg({
        'Pred_Type': lambda x: x.mode()[0],
        'Pred_Weight_kg': 'mean',
        'Pred_Speed_knots': 'mean',
        'Pred_Direction_deg': 'mean'
    }).reset_index()
    
    # Round the values for cleaner output
    final_report['Pred_Weight_kg'] = final_report['Pred_Weight_kg'].round(0).astype(int)
    final_report['Pred_Speed_knots'] = final_report['Pred_Speed_knots'].round(2)
    final_report['Pred_Direction_deg'] = final_report['Pred_Direction_deg'].round(2)
    
    final_report.to_csv(FILE_OUTPUT, index=False)
    print(f"\n[System] Predictions saved to: {FILE_OUTPUT}")
    print("\nPredicted Values per Vessel:")
    print(final_report.to_string(index=False))

if __name__ == "__main__":
    run_physics_ml_system()