import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def clean_and_prepare(df):
    # 1. Remove leading/trailing spaces from column names
    df.columns = df.columns.str.strip()
    
    # 2. Drop irrelevant columns only if they exist
    cols_to_drop = ['id', 'attack_cat']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # 3. Handle Missing Values
    df = df.dropna() # Remove rows with empty cells
    
    # 4. Convert categorical text to numbers
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col].astype(str))
        
    return df