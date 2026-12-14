"""Shared text normalization utilities for embeddings and classification.

Strictly UI-agnostic: must never import Streamlit or presentation libraries.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from functools import lru_cache

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def _coerce_text(value: object) -> str:
    """Convert raw input (including None / NaN) safely to string."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value)
    return "" if text.lower() == "nan" else text


def _light_normalize(text: str) -> str:
    """Strip HTML tags/entities and control chars while keeping natural morphology."""
    cleaned = html.unescape(_coerce_text(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _CONTROL_CHAR_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def clean_text_for_embedding(title: str, abstract: str) -> str:
    """Light normalization preserving Indonesian morphology for dense embeddings."""
    clean_title = _light_normalize(title)
    clean_abstract = _light_normalize(abstract)
    if clean_title and clean_abstract:
        if clean_title[-1] in ".!?":
            return f"{clean_title} {clean_abstract}"
        return f"{clean_title}. {clean_abstract}"
    return clean_title or clean_abstract


@lru_cache(maxsize=1)
def _get_sastrawi_stemmer():
    """Lazy-load Sastrawi stemmer only when stemming is explicitly enabled."""
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    return StemmerFactory().create_stemmer()


def clean_text_for_classifier(text: str, use_stemming: bool = False) -> str:
    """Deterministic lowercase/punctuation/whitespace cleaning for TF-IDF + LinearSVC."""
    cleaned = _light_normalize(text).lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if use_stemming and cleaned:
        cleaned = _get_sastrawi_stemmer().stem(cleaned)
    return cleaned
