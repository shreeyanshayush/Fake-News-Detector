-- Schema for the Fake News Detector project

CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT,
    text TEXT NOT NULL,
    source TEXT,
    url TEXT UNIQUE,
    published_at TEXT,
    fetched_at TEXT DEFAULT (datetime('now')),
    label INTEGER  -- 1 = real, 0 = fake, NULL = unlabeled (e.g. live pulls)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER NOT NULL,
    label INTEGER NOT NULL,       -- predicted class
    confidence REAL NOT NULL,     -- probability of predicted class
    model_version TEXT NOT NULL,
    predicted_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (article_id) REFERENCES articles(id)
);

CREATE INDEX IF NOT EXISTS idx_articles_label ON articles(label);
CREATE INDEX IF NOT EXISTS idx_predictions_article_id ON predictions(article_id);
