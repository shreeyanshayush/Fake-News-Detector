"""
Diagnose why the model might be skewed toward one class.

Checks:
  1. Class balance in the labeled training data
  2. The words/n-grams the model weights most heavily toward "fake" vs "real"
     (this usually exposes dataset artifacts, e.g. wire-service boilerplate)
  3. Text length: training articles vs. articles currently being classified
     (TF-IDF models trained on long articles can behave oddly on short
     headline-only text, which is what NewsAPI's free tier returns)
  4. Prediction distribution and confidence, split by text length bucket

Usage:
    python diagnose_model.py
"""
from pathlib import Path

import joblib
import numpy as np

from db.db_utils import get_connection
from model_utils import get_combined_feature_names, get_linear_coef

MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"


def word_count(text):
    return len((text or "").split())


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run train.py first.")

    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle["pipeline"]
    version = bundle["version"]
    model_name = bundle.get("model_name", "unknown")
    clf = pipeline.named_steps["clf"]

    conn = get_connection()

    print(f"Model version: {version}  (classifier: {model_name})\n")

    # 1. Class balance in training data
    print("=" * 60)
    print("1. TRAINING DATA CLASS BALANCE")
    print("=" * 60)
    labeled = conn.execute("SELECT label, text FROM articles WHERE label IS NOT NULL").fetchall()
    fake_n = sum(1 for r in labeled if r["label"] == 0)
    real_n = sum(1 for r in labeled if r["label"] == 1)
    total = fake_n + real_n
    print(f"Total labeled: {total}  |  fake: {fake_n} ({fake_n/total:.1%})  |  real: {real_n} ({real_n/total:.1%})")
    if abs(fake_n - real_n) / total > 0.15:
        print(">> Class imbalance is significant (>15pp gap). This alone can bias predictions.")
    else:
        print(">> Class balance looks reasonable; imbalance is unlikely to be the main cause.")

    # 2. Top features per class
    print("\n" + "=" * 60)
    print("2. STRONGEST WORDS/PHRASES DRIVING EACH CLASS")
    print("=" * 60)
    coefs = get_linear_coef(clf)
    if coefs is None:
        print("This model type doesn't expose linear coefficients, so word-level")
        print("attribution isn't available. Skipping this section.")
    else:
        feature_names = get_combined_feature_names(pipeline)
        top_real_idx = np.argsort(coefs)[-20:][::-1]
        top_fake_idx = np.argsort(coefs)[:20]

        print("\nTop 20 words/phrases pushing toward REAL:")
        print(", ".join(feature_names[top_real_idx]))

        print("\nTop 20 words/phrases pushing toward FAKE:")
        print(", ".join(feature_names[top_fake_idx]))

        print("\n>> If the 'REAL' list is full of wire-service boilerplate (e.g. 'reuters',")
        print("   'washington reuters', dateline-style phrases), the model likely learned")
        print("   'sounds like a Reuters wire story' rather than 'is factually accurate'.")
        print("   That would explain flagging legit non-wire-style journalism as fake.")
        print("   Note: 'style__*' entries are stylistic features (caps ratio, exclamation")
        print("   marks, etc.), not vocabulary words.")

    # 3 & 4. Length mismatch + prediction distribution by length
    print("\n" + "=" * 60)
    print("3. TEXT LENGTH: TRAINING DATA vs. LIVE ARTICLES")
    print("=" * 60)
    train_lengths = [word_count(r["text"]) for r in labeled]
    print(f"Training text length (words): avg={np.mean(train_lengths):.0f}, "
          f"median={np.median(train_lengths):.0f}, min={np.min(train_lengths)}, max={np.max(train_lengths)}")

    live = conn.execute("""
        SELECT a.text, p.label, p.confidence
        FROM predictions p JOIN articles a ON a.id = p.article_id
    """).fetchall()

    if not live:
        print("\nNo predictions found yet. Run predict.py first, then re-run this script.")
        conn.close()
        return

    live_lengths = [word_count(r["text"]) for r in live]
    print(f"Live/classified text length (words): avg={np.mean(live_lengths):.0f}, "
          f"median={np.median(live_lengths):.0f}, min={np.min(live_lengths)}, max={np.max(live_lengths)}")

    ratio = np.mean(train_lengths) / max(np.mean(live_lengths), 1)
    if ratio > 3:
        print(f">> Training articles are ~{ratio:.1f}x longer on average than what you're classifying.")
        print("   A model trained mostly on full-length articles may not generalize well")
        print("   to short headline+snippet text from NewsAPI's free tier.")

    print("\n" + "=" * 60)
    print("4. PREDICTION DISTRIBUTION")
    print("=" * 60)
    fake_preds = [r for r in live if r["label"] == 0]
    real_preds = [r for r in live if r["label"] == 1]
    print(f"Predicted fake: {len(fake_preds)} ({len(fake_preds)/len(live):.1%})  |  "
          f"Predicted real: {len(real_preds)} ({len(real_preds)/len(live):.1%})")

    if fake_preds:
        print(f"Avg confidence on 'fake' calls: {np.mean([r['confidence'] for r in fake_preds]):.1%}")
    if real_preds:
        print(f"Avg confidence on 'real' calls: {np.mean([r['confidence'] for r in real_preds]):.1%}")

    avg_conf = np.mean([r["confidence"] for r in live])
    if avg_conf < 0.75:
        print(f"\n>> Average confidence across all live predictions is {avg_conf:.1%} — fairly low.")
        print("   Combined with a skewed fake/real split, this points to the model being")
        print("   uncertain and defaulting toward one class on unfamiliar (short/live) text,")
        print("   rather than confidently detecting misinformation.")

    conn.close()


if __name__ == "__main__":
    main()
