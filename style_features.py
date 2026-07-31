"""
Stylistic features that complement TF-IDF word frequency.

Word-frequency features (TF-IDF) can't easily capture things like "this
headline is in ALL CAPS with three exclamation marks" -- but that kind of
surface-level sensationalism is a well-established signal for clickbait
and misinformation. These features add that signal alongside the text
content itself.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class StyleFeatures(BaseEstimator, TransformerMixin):
    """Extracts stylistic signals from raw text: capitalization, punctuation,
    and length statistics. Designed to be combined with TfidfVectorizer via
    sklearn's FeatureUnion -- both take a list of strings as input."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            text = text or ""
            n_chars = max(len(text), 1)
            words = text.split()
            n_words = max(len(words), 1)

            caps_ratio = sum(1 for c in text if c.isupper()) / n_chars
            exclam_count = text.count("!")
            question_count = text.count("?")
            avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0
            all_caps_words = sum(1 for w in words if w.isupper() and len(w) > 2)
            all_caps_ratio = all_caps_words / n_words

            rows.append([
                caps_ratio,
                exclam_count,
                question_count,
                avg_word_len,
                all_caps_ratio,
                n_words,
            ])
        return np.array(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "style__caps_ratio",
            "style__exclamation_count",
            "style__question_count",
            "style__avg_word_length",
            "style__all_caps_word_ratio",
            "style__word_count",
        ])
