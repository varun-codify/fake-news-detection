# src/predict.py
from src.preprocess import clean_text
import joblib
import numpy as np

MODEL_PATH = "models/model.pkl"
VEC_PATH = "models/vectorizer.pkl"

def predict_news(text):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)

    cleaned = clean_text(text)
    vect = vectorizer.transform([cleaned])

    probas = model.predict_proba(vect)[0]
    label = model.predict(vect)[0]

    result = "REAL" if label == 1 else "FAKE"
    confidence = float(np.max(probas))

    return result, confidence
