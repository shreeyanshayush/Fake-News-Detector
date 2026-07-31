"""
Classify unlabeled articles using the transformer-embedding model trained
by train_transformer.py (a separate model from predict.py's TF-IDF one).

Usage:
    python predict_transformer.py
    python predict_transformer.py --text "..."
"""
import argparse
from pathlib import Path

import joblib
import numpy as np

from db.db_utils import get_connection, fetch_unlabeled_articles, insert_prediction
from text_clean import clean_text
from style_features import StyleFeatures

MODEL_PATH = Path(__file__).parent / "models" / "transformer_model.joblib"
LABELS = {0: "fake", 1: "real"}

_encoder_cache = {}


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained transformer model found. Run train_transformer.py first.")
    return joblib.load(MODEL_PATH)


def get_encoder(embedding_model_name):
    if embedding_model_name not in _encoder_cache:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit(
                "sentence-transformers isn't installed. Run:\n    pip install sentence-transformers"
            )
        _encoder_cache[embedding_model_name] = SentenceTransformer(embedding_model_name)
    return _encoder_cache[embedding_model_name]


def classify_text(clf, encoder, text):
    text = clean_text(text)
    embedding = encoder.encode([text], convert_to_numpy=True)
    style_feats = StyleFeatures().transform([text])
    combined = np.hstack([embedding, style_feats])
    proba = clf.predict_proba(combined)[0]
    label = int(proba.argmax())
    confidence = float(proba[label])
    return label, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", help="Classify a single string instead of DB articles")
    args = parser.parse_args()

    bundle = load_model()
    clf = bundle["classifier"]
    encoder = get_encoder(bundle["embedding_model_name"])
    model_version = "transformer_" + bundle["version"]

    if args.text:
        label, confidence = classify_text(clf, encoder, args.text)
        print(f"Prediction: {LABELS[label]} (confidence: {confidence:.2%})")
        return

    conn = get_connection()
    rows = fetch_unlabeled_articles(conn)

    if not rows:
        print("No unlabeled articles found. Run fetch_news.py first.")
        conn.close()
        return

    for row in rows:
        label, confidence = classify_text(clf, encoder, row["text"])
        insert_prediction(conn, row["id"], label, confidence, model_version)
        title = (row["title"] or "")[:70]
        print(f"[{LABELS[label]:>4} | {confidence:.2%}] {title}")

    conn.close()
    print(f"\nClassified {len(rows)} articles using model version {model_version}.")


if __name__ == "__main__":
    main()
