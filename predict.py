"""
Classify unlabeled articles in the database using the trained model,
and store the predictions.

Usage:
    python predict.py                # classify all unlabeled articles in DB
    python predict.py --text "..."   # classify a single ad-hoc string
"""
import argparse
from pathlib import Path

import joblib

from db.db_utils import get_connection, fetch_unlabeled_articles, insert_prediction
from text_clean import clean_text

MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"
LABELS = {0: "fake", 1: "real"}


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run train.py first.")
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["version"]


def classify_text(pipeline, text):
    text = clean_text(text)
    proba = pipeline.predict_proba([text])[0]
    label = int(proba.argmax())
    confidence = float(proba[label])
    return label, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", help="Classify a single string instead of DB articles")
    args = parser.parse_args()

    pipeline, model_version = load_model()

    if args.text:
        label, confidence = classify_text(pipeline, args.text)
        print(f"Prediction: {LABELS[label]} (confidence: {confidence:.2%})")
        return

    conn = get_connection()
    rows = fetch_unlabeled_articles(conn)

    if not rows:
        print("No unlabeled articles found. Run fetch_news.py first.")
        conn.close()
        return

    for row in rows:
        label, confidence = classify_text(pipeline, row["text"])
        insert_prediction(conn, row["id"], label, confidence, model_version)
        title = (row["title"] or "")[:70]
        print(f"[{LABELS[label]:>4} | {confidence:.2%}] {title}")

    conn.close()
    print(f"\nClassified {len(rows)} articles using model version {model_version}.")


if __name__ == "__main__":
    main()
