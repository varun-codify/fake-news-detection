# src/utils.py
import pandas as pd
import joblib
import os

def ensure_dirs():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

def load_dataset(path="data/dataset.csv"):
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("dataset.csv must have 'text' and 'label' columns")
    return df

def save_model(obj, path):
    joblib.dump(obj, path)

def load_model(path):
    return joblib.load(path)
