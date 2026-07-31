"""
Load a labeled fake/real news CSV dataset into the SQLite database.

Expects a CSV with at minimum a text column and a label column. Commonly
used datasets (e.g. Kaggle's "Fake and Real News Dataset") ship as two
separate files (Fake.csv / True.csv) with columns: title, text, subject, date.
This loader supports both:
  1. A single CSV with an explicit label column, or
  2. Two CSVs (fake + real) with no label column, where the label is
     inferred from which file the row came from.

Usage:
    # Single labeled file (must have a 'label' column: 0=fake, 1=real)
    python load_dataset.py --csv data/news.csv --label-col label

    # Two-file Kaggle-style dataset
    python load_dataset.py --fake-csv data/Fake.csv --real-csv data/True.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from db.db_utils import get_connection, init_db, insert_article  # noqa: E402


def load_single_csv(path, label_col, text_col, title_col, source_col, url_col, date_col):
    df = pd.read_csv(path)
    df = df.rename(columns={text_col: "text", label_col: "label"})
    for col, default in [(title_col, "title"), (source_col, "source"), (url_col, "url"), (date_col, "published_at")]:
        if col and col in df.columns:
            df = df.rename(columns={col: default})
        else:
            df[default] = None
    return df[["title", "text", "source", "url", "published_at", "label"]]


def load_two_files(fake_path, real_path, text_col, title_col, date_col):
    fake_df = pd.read_csv(fake_path)
    real_df = pd.read_csv(real_path)

    fake_df["label"] = 0  # 0 = fake
    real_df["label"] = 1  # 1 = real

    combined = pd.concat([fake_df, real_df], ignore_index=True)
    combined = combined.rename(columns={text_col: "text", title_col: "title"})

    if date_col and date_col in combined.columns:
        combined = combined.rename(columns={date_col: "published_at"})
    else:
        combined["published_at"] = None

    combined["source"] = None
    combined["url"] = None  # Kaggle dataset has no URLs; dedup relies on text instead

    return combined[["title", "text", "source", "url", "published_at", "label"]]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text"])
    df = df.drop_duplicates(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 20]  # drop near-empty rows
    return df


def main():
    parser = argparse.ArgumentParser(description="Load labeled news data into SQLite.")
    parser.add_argument("--csv", help="Path to a single labeled CSV")
    parser.add_argument("--label-col", default="label", help="Name of the label column (single-CSV mode)")
    parser.add_argument("--fake-csv", help="Path to CSV of fake articles (two-file mode)")
    parser.add_argument("--real-csv", help="Path to CSV of real articles (two-file mode)")
    parser.add_argument("--text-col", default="text", help="Column containing article body text")
    parser.add_argument("--title-col", default="title", help="Column containing article title")
    parser.add_argument("--source-col", default="subject", help="Column containing source/subject (single-CSV mode)")
    parser.add_argument("--url-col", default="url", help="Column containing article URL, if any")
    parser.add_argument("--date-col", default="date", help="Column containing publish date")
    args = parser.parse_args()

    if args.csv:
        df = load_single_csv(args.csv, args.label_col, args.text_col, args.title_col, args.source_col, args.url_col, args.date_col)
    elif args.fake_csv and args.real_csv:
        df = load_two_files(args.fake_csv, args.real_csv, args.text_col, args.title_col, args.date_col)
    else:
        parser.error("Provide either --csv, or both --fake-csv and --real-csv")
        return

    df = clean(df)

    init_db()
    conn = get_connection()

    inserted = 0
    for _, row in df.iterrows():
        rid = insert_article(
            conn,
            title=row.get("title"),
            text=row["text"],
            source=row.get("source"),
            url=row.get("url"),
            published_at=row.get("published_at"),
            label=int(row["label"]),
        )
        if rid:
            inserted += 1

    conn.close()
    print(f"Loaded {len(df)} rows, inserted {inserted} new articles into the database.")


if __name__ == "__main__":
    main()
