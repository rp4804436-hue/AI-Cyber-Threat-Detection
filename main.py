import pandas as pd
import joblib
import time
import os
from src.preprocess import clean_and_prepare

def run_threat_simulator():
    print("\n" + "!"*50)
    print("LIVE CYBER-SECURITY MONITORING SYSTEM")
    print("!"*50 + "\n")

    # 1. Load the AI Brain
    if not os.path.exists('models/threat_model.pkl'):
        print("❌ ERROR: No trained model found. Run 'python -m src.train' first.")
        return

    model = joblib.load('models/threat_model.pkl')
    feature_cols = joblib.load('models/features.pkl')

    # 2. Load Testing Data for Simulation
    test_path = 'data/UNSW_NB15_testing-set.csv'
    if not os.path.exists(test_path):
        print(f"❌ ERROR: Test dataset missing at {test_path}")
        return

    test_df = pd.read_csv(test_path).head(50) # Take 50 rows for simulation
    cleaned_test = clean_and_prepare(test_df)
    
    # Ensure columns match training
    cleaned_test = cleaned_test.reindex(columns=feature_cols + ['label'], fill_value=0)

    # 3. Simulation Loop
    threats_found = 0
    for i in range(len(cleaned_test)):
        sample = cleaned_test.iloc[[i]].drop('label', axis=1)
        prediction = model.predict(sample)[0]
        
        timestamp = time.strftime("%H:%M:%S")
        
        if prediction == 1:
            print(f"[{timestamp}] ⚠️  ALERT: Malicious Pattern Detected! -> Blocked")
            threats_found += 1
        else:
            print(f"[{timestamp}] ✅ INFO: Normal Traffic Pattern    -> Allowed")
        
        time.sleep(0.4) # Add delay for "Real-Time" feel

    print("\n" + "="*50)
    print(f"SIMULATION COMPLETE. Threats Mitigated: {threats_found}")
    print("="*50)

if __name__ == "__main__":
    run_threat_simulator()