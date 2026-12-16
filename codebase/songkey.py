"""songkey.py: recognise the same song released more than once (single, album, remaster...)."""
import re

# tokens is in the project root
try:
    from matching import tokens
except ImportError:
    # Fallback implementation if matching module not available
    def tokenize(text):
        return " ".join(c for c in text.lower() if c.isalnum())

NOISE = re.compile(r"remaster|\bversion\b|\bmono\b|\bstereo\b|deluxe|anniversary|bonus"
                   r"|\b(?:19|20)\d\d\b", re.I)
KEEP = re.compile(r"\b(?:live|acoustic|demo|remix|instrumental|cover|unplugged)\b", re.I)
BRACKETED = re.compile(r"\s*[\(\[][^)\]]*[\)\]]")


def _release_label(text):
    return bool(NOISE.search(text)) and not KEEP.search(text)


def title_key(title):
    """A title with release labels removed, as lower-case words."""
    text = BRACKETED.sub(lambda m: " " if _release_label(m.group(0)) else m.group(0), title or "")
    first, *rest = re.split(r"\s+-\s+", text)
    kept = [first] + [p for p in rest if not _release_label(p)]
    return " ".join(tokens(" ".join(kept)))