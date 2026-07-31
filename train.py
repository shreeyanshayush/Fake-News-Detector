"""
Train a fake-news classifier on labeled articles stored in SQLite.

Pipeline: (TF-IDF + stylistic features) -> classifier.
Saves the fitted pipeline to models/model.joblib.

Usage:
    python train.py
    python train.py --test-size 0.2 --max-features 20000
    python train.py --model svm          # try a different classifier
    python train.py --compare-models     # cross-validate several and compare
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from db.db_utils import get_connection, fetch_labeled_articles
from text_clean import clean_and_snippet
from style_features import StyleFeatures

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_CHOICES = {
    "logreg": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
    "sgd": lambda: SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42),
    # LinearSVC has no predict_proba; CalibratedClassifierCV adds one so
    # predict.py / app.py's predict_proba() calls keep working unchanged.
    "svm": lambda: CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000)),
}


def load_training_data(max_words: int) -> pd.DataFrame:
    conn = get_connection()
    rows = fetch_labeled_articles(conn)
    conn.close()
    if not rows:
        raise SystemExit(
            "No labeled articles found in the database. "
            "Run data/load_dataset.py first to load a labeled dataset."
        )
    df = pd.DataFrame([dict(r) for r in rows])
    # Strip source-format artifacts (Reuters datelines, "Featured image" etc.)
    # and truncate to a length comparable to live headline+description text,
    # so the model learns from content rather than dataset formatting quirks.
    df["text"] = df["text"].apply(lambda t: clean_and_snippet(t, max_words=max_words))
    df = df[df["text"].str.len() > 10]  # drop rows that were stripped to near-nothing
    return df


def build_pipeline(max_features: int, model_name: str) -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            ("tfidf", TfidfVectorizer(
                max_features=max_features,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2,
            )),
            ("style", StyleFeatures()),
        ])),
        ("clf", MODEL_CHOICES[model_name]()),
    ])


def compare_models(X, y, max_features, cv_folds):
    """Cross-validate each available classifier and print mean F1 scores."""
    print(f"\nComparing models with {cv_folds}-fold cross-validation "
          f"(this may take a while on large datasets)...\n")
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}
    for name in MODEL_CHOICES:
        pipeline = build_pipeline(max_features, name)
        scores = cross_val_score(pipeline, X, y, cv=skf, scoring="f1_weighted", n_jobs=1)
        results[name] = scores
        print(f"{name:>8}: mean F1 = {scores.mean():.4f}  (std = {scores.std():.4f})  folds = {np.round(scores, 4)}")

    best = max(results, key=lambda k: results[k].mean())
    print(f"\nBest performing model: {best}")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-words", type=int, default=80,
                         help="Truncate training articles to this many words, to match "
                              "the length of live headline+description text")
    parser.add_argument("--model", choices=list(MODEL_CHOICES), default="logreg",
                         help="Classifier to use: logreg (default), sgd, or svm")
    parser.add_argument("--compare-models", action="store_true",
                         help="Cross-validate all classifier choices and report which performs best "
                              "(does not change which model gets saved -- use --model to pick it)")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    df = load_training_data(max_words=args.max_words)
    print(f"Loaded {len(df)} labeled articles "
          f"({(df['label'] == 1).sum()} real, {(df['label'] == 0).sum()} fake)")

    if args.compare_models:
        compare_models(df["text"], df["label"], args.max_features, args.cv_folds)
        print(f"\nRe-run with --model <name> to train and save that classifier.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=df["label"],
    )

    pipeline = build_pipeline(args.max_features, args.model)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["fake", "real"], output_dict=True)
    print(f"\nModel: {args.model}")
    print(classification_report(y_test, y_pred, target_names=["fake", "real"]))
    print("Confusion matrix (rows=true, cols=pred, order=[fake, real]):")
    print(confusion_matrix(y_test, y_pred))

    model_version = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = MODEL_DIR / "model.joblib"
    joblib.dump({"pipeline": pipeline, "version": model_version, "model_name": args.model}, model_path)

    metrics_path = MODEL_DIR / "last_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"version": model_version, "model": args.model, "report": report}, f, indent=2)

    print(f"\nSaved model to {model_path} (version {model_version})")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
