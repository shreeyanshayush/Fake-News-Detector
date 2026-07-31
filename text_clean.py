"""
Text cleaning shared by training and inference.

The stock Kaggle Fake/Real News dataset has known artifacts that let a
model "cheat" by detecting the source format instead of the content:
  - Real articles nearly all start with a Reuters dateline, e.g.
    "WASHINGTON (Reuters) - ..."
  - Fake articles often carry scraped webpage debris: "Featured image via
    Getty Images", raw URLs, "WATCH:", "READ MORE:", etc.
  - Real articles in the dataset are full-length wire copy (~400 words);
    live headlines from NewsAPI's free tier are ~10-100 words.

clean_text() strips the artifacts. snippet() truncates long training text
down to a length comparable to what the live pipeline actually sees, so
the model learns from content rather than length or formatting quirks.
"""
import re

_DATELINE_RE = re.compile(r"^[A-Z][A-Za-z.,\s]{2,40}\(Reuters\)\s*-\s*")
_URL_RE = re.compile(r"https?://\S+")
_BOILERPLATE_PATTERNS = [
    re.compile(r"featured image\s*(via|by|credit)?[^.\n]*", re.IGNORECASE),
    re.compile(r"getty images", re.IGNORECASE),
    re.compile(r"image (via|by|credit)[^.\n]*", re.IGNORECASE),
    re.compile(r"\b(watch|read more|click here)\s*:", re.IGNORECASE),
    re.compile(r"\breuters\b", re.IGNORECASE),  # drop the word itself, not just the dateline
]


def clean_text(text: str) -> str:
    """Strip dataset-specific artifacts that leak the source rather than the content."""
    if not text:
        return ""
    text = _DATELINE_RE.sub("", text)
    text = _URL_RE.sub("", text)
    for pattern in _BOILERPLATE_PATTERNS:
        text = pattern.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def snippet(text: str, max_words: int = 80) -> str:
    """Truncate to the first max_words words, to match live headline+description length."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def clean_and_snippet(text: str, max_words: int = 80) -> str:
    return snippet(clean_text(text), max_words=max_words)
