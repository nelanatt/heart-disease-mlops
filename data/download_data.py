"""
Data Download Script for Heart Disease UCI Dataset
Source: https://archive.ics.uci.edu/ml/datasets/heart+Disease
"""
import os
import shutil
import pandas as pd


COLUMNS = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num'
]

LOCAL_SOURCE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    '..', 'heart+disease', 'processed.cleveland.data'
)

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heart.csv')


def download_data():
    """Load Heart Disease Cleveland dataset and save as CSV with headers."""
    # Try local extracted zip first
    source = os.path.normpath(LOCAL_SOURCE)
    if os.path.exists(source):
        print(f"Loading from local file: {source}")
        df = pd.read_csv(source, names=COLUMNS, na_values='?')
    else:
        # Fallback: fetch from UCI ML repo
        print("Local file not found. Fetching from UCI ML Repository...")
        try:
            from ucimlrepo import fetch_ucirepo
            heart = fetch_ucirepo(id=45)
            df = pd.concat([heart.data.features, heart.data.targets], axis=1)
            df.columns = COLUMNS
        except Exception as e:
            # Last resort: direct URL
            print(f"ucimlrepo failed ({e}), trying direct URL...")
            url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                   "heart-disease/processed.cleveland.data")
            df = pd.read_csv(url, names=COLUMNS, na_values='?')

    print(f"Dataset shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"Target distribution:\n{df['num'].value_counts().sort_index()}")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved to: {OUTPUT_PATH}")
    return df


if __name__ == '__main__':
    download_data()
