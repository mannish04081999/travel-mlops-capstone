"""
Train the gender classification model (first name -> male/female).

Usage:
    python src/train_classification.py
"""
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "users.csv")
MODEL_PATH = os.path.join(ROOT, "models", "gender_model.joblib")


def clean_first_name(name):
    """'Roy Braun' -> 'roy' (lower case, letters only)."""
    first = str(name).strip().split()[0] if str(name).strip() else ""
    return "".join(ch for ch in first.lower() if ch.isalpha())


def main():
    users = pd.read_csv(DATA_PATH)
    users = users[users["gender"].isin(["male", "female"])]     # 'none' = not declared
    X = users["name"].apply(clean_first_name)
    y = users["gender"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
                      ("model", RandomForestClassifier(n_estimators=200, random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f} | F1: {f1_score(y_test, pred, pos_label='female'):.3f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Model saved to", MODEL_PATH)


if __name__ == "__main__":
    main()
