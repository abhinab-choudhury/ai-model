"""Text preprocessing for multilingual offensive-language detection.

Stdlib-only so it can be unit-tested without torch/sklearn installed.
"""
from __future__ import annotations

import csv
import html
import re
import unicodedata
from pathlib import Path

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[\w]+")
HASHTAG_RE = re.compile(r"#(\w+)")
# Keeps Latin, Devanagari and other Unicode letters: \w with re.UNICODE
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

OFFENSIVE_LABELS = {"off", "hof", "prfn", "hate", "offensive", "1", "abusive", "hateful"}
NON_OFFENSIVE_LABELS = {"not", "none", "non-offensive", "nonoffensive", "0", "neutral", "non-abusive", "non-hateful"}


def clean_text(text: str) -> str:
    """Paper step 3.1: noise removal / filtering, multilingual-safe."""
    if text is None:
        return ""
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFC", text)
    text = URL_RE.sub(" url ", text)
    text = MENTION_RE.sub(" user ", text)
    text = HASHTAG_RE.sub(r"\1", text)          # keep hashtag words, drop '#'
    text = text.replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    """Word tokens; preserves Devanagari, umlauts, Roman-Hindi, etc."""
    return TOKEN_RE.findall(clean_text(text))


def normalize_label(raw) -> int | None:
    """Map HASOC/OLID binary labels to 1=offensive, 0=not. None = skip row."""
    if raw is None:
        return None
    v = str(raw).strip().lower()
    if v in OFFENSIVE_LABELS:
        return 1
    if v in NON_OFFENSIVE_LABELS:
        return 0
    return None


def detect_script_language(text: str) -> str:
    """Rough script-based language guess, used only when a file has no lang column."""
    if re.search(r"[\u0900-\u097F]", text or ""):
        return "hi"      # Devanagari
    if re.search(r"[\u00C0-\u024F]", text or "") and re.search(r"\b(und|die|das|ist|nicht|ein|eine)\b", (text or "").lower()):
        return "de"
    return "en"


TEXT_COLS = ["cleaned_tweet", "cleaned tweets", "clean_tweet", "cleaned_text",
             "text", "tweet", "rawtweets", "raw_tweet", "comment", "content"]
LABEL_COLS = ["subtask_a", "binary class", "label", "class", "task_a", "binary_label", "offensive"]
LANG_COLS = ["language", "lang"]


def _pick(row: dict, candidates: list[str]) -> str:
    lower = {str(k).strip().lower(): v for k, v in row.items()}
    for c in candidates:
        if c in lower and lower[c] not in (None, ""):
            return str(lower[c])
    return ""


def load_csv_flexible(path: Path, default_language: str, source: str) -> list[dict]:
    """Normalize any HASOC/OLID-style CSV to {text, label, language, source} rows."""
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            reader = csv.DictReader(f, dialect=dialect)
        except csv.Error:
            f.seek(0)
            reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return rows
        for row in reader:
            text = _pick(row, TEXT_COLS)
            label = normalize_label(_pick(row, LABEL_COLS))
            if not text.strip() or label is None:
                continue
            lang = _pick(row, LANG_COLS).strip().lower() or default_language
            if lang == "auto":
                lang = detect_script_language(text)
            rows.append({"text": clean_text(text), "label": label,
                         "language": lang[:2], "source": source})
    return rows


def deduplicate(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        key = (r["text"], r["language"])
        if r["text"] and key not in seen:
            seen.add(key)
            out.append(r)
    return out
