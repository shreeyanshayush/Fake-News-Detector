"""
Local web dashboard for the Fake News Detector.

Serves a single-page dashboard reading from the SQLite database:
- Summary stats (total predictions, fake/real split, avg confidence)
- A browsable, filterable feed of classified articles
- A "test a headline" box that classifies ad-hoc text on the spot

Usage:
    python app.py
    # then open http://127.0.0.1:5000 in your browser
"""
from pathlib import Path

from flask import Flask, render_template, request, jsonify
import joblib

from db.db_utils import get_connection
from text_clean import clean_text
from model_utils import explain_text

MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"
LABELS = {0: "fake", 1: "real"}

app = Flask(__name__)

_model_cache = {}


def get_model():
    """Lazily load and cache the trained pipeline."""
    if "pipeline" not in _model_cache:
        if not MODEL_PATH.exists():
            return None, None
        bundle = joblib.load(MODEL_PATH)
        _model_cache["pipeline"] = bundle["pipeline"]
        _model_cache["version"] = bundle["version"]
    return _model_cache["pipeline"], _model_cache["version"]


def fetch_dashboard_rows(label_filter=None, search=None, limit=200):
    conn = get_connection()
    query = """
        SELECT a.id, a.title, a.source, a.published_at, a.url,
               p.label, p.confidence, p.model_version, p.predicted_at
        FROM predictions p
        JOIN articles a ON a.id = p.article_id
        WHERE 1=1
    """
    params = []

    if label_filter in ("0", "1"):
        query += " AND p.label = ?"
        params.append(int(label_filter))

    if search:
        query += " AND (a.title LIKE ? OR a.source LIKE ?)"
        params.extend([f"%{search}%", f"%{search}%"])

    query += " ORDER BY p.predicted_at DESC LIMIT ?"
    params.append(limit)

    rows = conn.execute(query, params).fetchall()

    stats = conn.execute("""
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN label = 0 THEN 1 ELSE 0 END) AS fake_count,
            SUM(CASE WHEN label = 1 THEN 1 ELSE 0 END) AS real_count,
            AVG(confidence) AS avg_confidence
        FROM predictions
    """).fetchone()

    conn.close()
    return rows, stats


@app.route("/")
def index():
    label_filter = request.args.get("label", "")
    search = request.args.get("q", "").strip()

    rows, stats = fetch_dashboard_rows(label_filter=label_filter, search=search)
    ticker_rows, _ = fetch_dashboard_rows(label_filter=None, search=None, limit=14)
    _, model_version = get_model()

    return render_template(
        "index.html",
        rows=rows,
        stats=stats,
        ticker_rows=ticker_rows,
        labels=LABELS,
        active_filter=label_filter,
        search=search,
        model_version=model_version,
        model_missing=(model_version is None),
    )


@app.route("/api/feed")
def api_feed():
    """Returns just the feed HTML fragment, for AJAX filtering without a full page reload."""
    label_filter = request.args.get("label", "")
    search = request.args.get("q", "").strip()
    rows, _ = fetch_dashboard_rows(label_filter=label_filter, search=search)
    return render_template("_feed.html", rows=rows)


@app.route("/api/trend")
def api_trend():
    """Predictions grouped by day, split by label, for the trend chart."""
    conn = get_connection()
    data = conn.execute("""
        SELECT date(predicted_at) AS day, label, COUNT(*) AS cnt
        FROM predictions
        GROUP BY day, label
        ORDER BY day
    """).fetchall()
    conn.close()

    days = {}
    for r in data:
        day = r["day"] or "unknown"
        bucket = days.setdefault(day, {"date": day, "fake": 0, "real": 0})
        bucket["fake" if r["label"] == 0 else "real"] = r["cnt"]

    return jsonify(sorted(days.values(), key=lambda x: x["date"]))


@app.route("/explain/<int:article_id>")
def explain(article_id):
    """Returns the top words/n-grams driving this article's classification."""
    pipeline, _ = get_model()
    if pipeline is None:
        return jsonify({"error": "No trained model found."}), 400

    conn = get_connection()
    row = conn.execute("""
        SELECT a.text, p.label, p.confidence
        FROM articles a JOIN predictions p ON p.article_id = a.id
        WHERE a.id = ?
        ORDER BY p.predicted_at DESC LIMIT 1
    """, (article_id,)).fetchone()
    conn.close()

    if row is None:
        return jsonify({"error": "No prediction found for this article."}), 404

    contributions = explain_text(pipeline, clean_text(row["text"]))
    if contributions is None:
        return jsonify({
            "error": "This model type doesn't support word-level explanations. "
                     "Try retraining with --model logreg or --model sgd."
        }), 400

    return jsonify({
        "label": LABELS[row["label"]],
        "confidence": row["confidence"],
        # positive weight -> pushed toward "real", negative -> pushed toward "fake"
        "words": [{"word": w, "weight": w_val} for w, w_val in contributions],
    })


@app.route("/api/classify", methods=["POST"])
def api_classify():
    """JSON classify endpoint used by the AJAX 'test a headline' form."""
    data = request.get_json(silent=True) or request.form
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400

    pipeline, model_version = get_model()
    if pipeline is None:
        return jsonify({"error": "No trained model found."}), 400

    proba = pipeline.predict_proba([clean_text(text)])[0]
    pred = int(proba.argmax())
    return jsonify({
        "label": LABELS[pred],
        "confidence": float(proba[pred]),
        "model_version": model_version,
    })


@app.route("/classify", methods=["POST"])
def classify():
    text = request.form.get("text", "").strip()
    label_filter = request.args.get("label", "")
    search = request.args.get("q", "").strip()

    result = None
    if text:
        pipeline, model_version = get_model()
        if pipeline is not None:
            proba = pipeline.predict_proba([clean_text(text)])[0]
            pred = int(proba.argmax())
            result = {
                "text": text,
                "label": LABELS[pred],
                "confidence": float(proba[pred]),
            }

    rows, stats = fetch_dashboard_rows(label_filter=label_filter, search=search)
    _, model_version = get_model()

    return render_template(
        "index.html",
        rows=rows,
        stats=stats,
        labels=LABELS,
        active_filter=label_filter,
        search=search,
        model_version=model_version,
        model_missing=(model_version is None),
        result=result,
    )


if __name__ == "__main__":
    app.run(debug=True)
