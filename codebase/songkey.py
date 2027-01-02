"""
songkey.py
----------
Normalizes song titles for matching across different releases.
"""

import re
import unicodedata


def title_key(title):
    """
    Normalize a song title for identity matching.

    Removes common release labels, punctuation and accents while
    preserving meaningful version differences such as Live and Acoustic.
    """
    if title is None:
        return ""

    text = str(title).strip()
    if not text:
        return ""

    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii").lower()

    # Remove release/version labels, including a year before or after
    # the word "remaster".
    text = re.sub(
        r"\b(?:(?:19|20)\d{2}\s+)?remaster(?:ed)?"
        r"(?:\s+(?:19|20)\d{2})?\b",
        " ",
        text,
    )

    text = re.sub(
        r"\b(?:single version|album version|radio edit|official audio)\b",
        " ",
        text,
    )

    # Remove punctuation and normalize whitespace.
    text = re.sub(r"[^a-z0-9]+", " ", text)

    return " ".join(text.split())