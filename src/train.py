import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from src.preprocess import clean_and_prepare

def train_pipeline(train_path):
    print("\n" + "="*50)
    print("🛡️  AI CYBER-THREAT DETECTOR: TRAINING PHASE")
    print("="*50)

    if not os.path.exists(train_path):
        print(f"❌ ERROR: File not found at {train_path}")
        return

    # Debug: Check file size
    file_size = os.path.getsize(train_path)
    print(f"DEBUG: File size is {file_size} bytes")

    print(f"--- Phase 1: Loading Data ---")
    try:
        # Check if it looks like a webpage/HTML
        with open(train_path, 'r') as f:
            first_line = f.read(100)
            print(f"DEBUG: First 100 characters of file: {first_line}")

        # Try loading
        raw_df = pd.read_csv(train_path, sep=None, engine='python', on_bad_lines='skip')
        print(f"✅ Initial rows loaded: {len(raw_df)}")
        
        if len(raw_df) == 0:
            print("❌ ERROR: The file has no rows. Please replace it with the REAL dataset.")
            return

        raw_df.columns = raw_df.columns.str.lower().str.strip()
        if 'label' not in raw_df.columns:
            raw_df.rename(columns={raw_df.columns[-1]: 'label'}, inplace=True)

    except Exception as e:
        print(f"❌ FAILED TO READ CSV: {e}")
        return

    print("--- Phase 2: Cleaning Data ---")
    df = clean_and_prepare(raw_df)
    print(f"✅ Rows remaining: {len(df)}")

    if len(df) == 0:
        print("❌ ERROR: No samples left after cleaning.")
        return

    # Training
    X = df.drop('label', axis=1)
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("--- Phase 3: Training Random Forest ---")
    model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    model.fit(X_train, y_train)

    if not os.path.exists('models'): os.makedirs('models')
    joblib.dump(model, 'models/threat_model.pkl')
    joblib.dump(X.columns.tolist(), 'models/features.pkl')
    
    print(f"✨ Accuracy: {accuracy_score(y_test, model.predict(X_test)):.2%}")
    print("✅ SUCCESS: Model saved.")

if __name__ == "__main__":
    train_pipeline('data/UNSW_NB15_training-set.csv')