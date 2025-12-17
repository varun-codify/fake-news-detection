# src/train.py
from src.preprocess import clean_text
from src.utils import load_dataset, ensure_dirs, save_model

import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main():

    ensure_dirs()

    print("Loading dataset...")
    df = load_dataset("data/dataset.csv")

    print("Cleaning text...")
    df["clean_text"] = df["text"].apply(clean_text)

    # TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    X = vectorizer.fit_transform(df["clean_text"])
    y = df["label"].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    print("Training Logistic Regression...")
    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, preds))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))

    # Save model + vectorizer
    save_model(model, "models/model.pkl")
    save_model(vectorizer, "models/vectorizer.pkl")

    print("\nModel & vectorizer saved successfully!")

if __name__ == "__main__":
    main()
