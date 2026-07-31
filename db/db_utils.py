"""
Shared SQLite helper functions for the Fake News Detector project.
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "fake_news.db"
SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if they don't already exist."""
    conn = get_connection(db_path)
    with open(SCHEMA_PATH, "r") as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()


def insert_article(conn, title, text, source, url, published_at, label=None):
    """Insert an article; ignores duplicates based on unique URL."""
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR IGNORE INTO articles (title, text, source, url, published_at, label)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (title, text, source, url, published_at, label),
    )
    conn.commit()
    return cur.lastrowid


def insert_prediction(conn, article_id, label, confidence, model_version):
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO predictions (article_id, label, confidence, model_version)
        VALUES (?, ?, ?, ?)
        """,
        (article_id, label, confidence, model_version),
    )
    conn.commit()
    return cur.lastrowid


def fetch_labeled_articles(conn):
    """Return all articles that have a ground-truth label (for training)."""
    cur = conn.cursor()
    cur.execute("SELECT id, text, label FROM articles WHERE label IS NOT NULL")
    return cur.fetchall()


def fetch_unlabeled_articles(conn):
    """Return articles with no label (e.g. freshly pulled from News API)."""
    cur = conn.cursor()
    cur.execute("SELECT id, title, text FROM articles WHERE label IS NULL")
    return cur.fetchall()


if __name__ == "__main__":
    init_db()
    print(f"Initialized database at {DB_PATH}")
