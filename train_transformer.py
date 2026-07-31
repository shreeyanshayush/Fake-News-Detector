"""
Train a fake-news classifier using transformer sentence embeddings instead
of TF-IDF word counts.

Why this instead of TF-IDF: TF-IDF only sees which words appear, not what
they mean in context -- "the bill passed easily" and "the bill was rejected"
look nearly identical to a bag-of-words model. A transformer embedding
captures meaning, so semantically similar sentences land near each other in
vector space even if they share few exact words. This uses a small
pretrained model (all-MiniLM-L6-v2, ~80MB) to turn each article into a
384-number vector, then trains a plain classifier on those vectors -- no
GPU or fine-tuning required, just running text through a frozen pretrained
encoder.

First run downloads the model from Hugging Face (~80MB, needs internet).
After that it's cached locally and runs offline.

Usage:
    python train_transformer.py
    python train_transformer.py --sample-size 20000   # faster on a big dataset
    python train_transformer.py --model svm
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from train import load_training_data  # reuses the same cleaning/truncation logic as train.py
from style_features import StyleFeatures

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

MODEL_CHOICES = {
    "logreg": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
    "sgd": lambda: SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42),
    "svm": lambda: CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000)),
}


def load_baseline_metrics():
    """Load the existing TF-IDF model's metrics for a side-by-side comparison, if available."""
    path = MODEL_DIR / "last_metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def embed_texts(encoder, texts, batch_size=64):
    """
    Combines transformer sentence embeddings with the same stylistic
    features (caps ratio, exclamation marks, etc.) used in the TF-IDF
    pipeline, so this is a fair comparison rather than embeddings alone
    vs. embeddings-plus-signals.
    """
    texts = list(texts)
    print(f"Encoding {len(texts)} articles with {EMBEDDING_MODEL_NAME} "
          f"(this is a one-time pass, not iterative training)...")
    start = time.time()
    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"Encoding finished in {time.time() - start:.1f}s")

    style_feats = StyleFeatures().transform(texts)
    combined = np.hstack([embeddings, style_feats])
    print(f"Combined feature shape: {combined.shape} "
          f"({embeddings.shape[1]} embedding dims + {style_feats.shape[1]} style features)")
    return combined


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-words", type=int, default=80)
    parser.add_argument("--model", choices=list(MODEL_CHOICES), default="logreg")
    parser.add_argument("--sample-size", type=int, default=None,
                         help="Train on a random subset instead of the full dataset -- "
                              "encoding is the slow part, so this speeds up experimentation")
    args = parser.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit(
            "sentence-transformers isn't installed. Run:\n"
            "    pip install sentence-transformers\n"
            "then try again. The first run will also download the embedding "
            "model (~80MB) from Hugging Face, so you'll need internet access once."
        )

    df = load_training_data(max_words=args.max_words)
    if args.sample_size and len(df) > args.sample_size:
        df = df.sample(n=args.sample_size, random_state=args.random_state)
    print(f"Loaded {len(df)} labeled articles "
          f"({(df['label'] == 1).sum()} real, {(df['label'] == 0).sum()} fake)")

    print(f"\nLoading {EMBEDDING_MODEL_NAME}... (downloads on first run, cached after)")
    encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=df["label"],
    )

    X_train = embed_texts(encoder, X_train_text)
    X_test = embed_texts(encoder, X_test_text)

    clf = MODEL_CHOICES[args.model]()
    print(f"\nTraining {args.model} on {X_train.shape[1]}-dimensional embeddings...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["fake", "real"], output_dict=True)
    print(f"\nModel: {args.model} (transformer embeddings + stylistic features)")
    print(classification_report(y_test, y_pred, target_names=["fake", "real"]))
    print("Confusion matrix (rows=true, cols=pred, order=[fake, real]):")
    print(confusion_matrix(y_test, y_pred))

    baseline = load_baseline_metrics()
    if baseline:
        base_acc = baseline["report"]["accuracy"]
        new_acc = report["accuracy"]
        diff = (new_acc - base_acc) * 100
        direction = "better" if diff > 0 else "worse" if diff < 0 else "the same"
        print(f"\n--- Comparison against your saved TF-IDF model ---")
        print(f"TF-IDF model ({baseline.get('model', 'unknown')}):        {base_acc:.4f} accuracy")
        print(f"Transformer model ({args.model}):  {new_acc:.4f} accuracy")
        print(f"Transformer embeddings are {abs(diff):.2f} points {direction} on this held-out split.")
    else:
        print("\n(No saved TF-IDF metrics found to compare against -- run train.py first "
              "if you want a side-by-side comparison.)")

    model_version = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = MODEL_DIR / "transformer_model.joblib"
    joblib.dump({
        "classifier": clf,
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "version": model_version,
        "model_name": args.model,
    }, model_path)

    metrics_path = MODEL_DIR / "transformer_last_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"version": model_version, "model": args.model, "report": report}, f, indent=2)

    print(f"\nSaved model to {model_path} (version {model_version})")
    print(f"Saved metrics to {metrics_path}")
    print("\nThis is a separate model file from your TF-IDF one (models/model.joblib) "
          "-- run predict_transformer.py to classify with it.")


if __name__ == "__main__":
    main()
