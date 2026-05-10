"""
Data Preprocessing for Heart Disease Dataset
Handles missing values, binarizes target, and saves cleaned data.
"""
import os
import pandas as pd


DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(DATA_DIR, 'data', 'heart.csv')
CLEAN_PATH = os.path.join(DATA_DIR, 'data', 'heart_cleaned.csv')


def load_raw_data(path=None):
    """Load raw heart disease dataset."""
    path = path or RAW_PATH
    df = pd.read_csv(path)
    return df


def preprocess(df):
    """Clean and preprocess the heart disease dataset."""
    df = df.copy()

    # Impute missing values with mode
    for col in ['ca', 'thal']:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  Imputed {col} missing values with mode={mode_val}")

    # Binarize target: 0 = no disease, 1 = disease present
    df['target'] = (df['num'] > 0).astype(int)
    df = df.drop(columns=['num'])

    print(f"  Shape after preprocessing: {df.shape}")
    print(f"  Target distribution: {df['target'].value_counts().to_dict()}")
    print(f"  Missing values remaining: {df.isnull().sum().sum()}")

    return df


def run_preprocessing(raw_path=None, clean_path=None):
    """Full preprocessing pipeline."""
    raw_path = raw_path or RAW_PATH
    clean_path = clean_path or CLEAN_PATH

    print("Loading raw data...")
    df = load_raw_data(raw_path)
    print(f"  Raw shape: {df.shape}")

    print("Preprocessing...")
    df = preprocess(df)

    df.to_csv(clean_path, index=False)
    print(f"Saved cleaned data to: {clean_path}")

    return df


if __name__ == '__main__':
    run_preprocessing()
