import base64
import io
import json
import re

import pytest
from PIL import Image, ImageDraw

from codebase import catalogue_page
from codebase.catalogue import add_track, open_db, set_override
from codebase.catalogue_page import COLORS, render_page


@pytest.fixture
def conn():
    c = open_db(":memory:")
    yield c
    c.close()


def embedded_songs(page):
    return json.loads(re.search(r"const D = (.*?);\nconst LAYOUT", page, re.S).group(1).replace("<\\/", "</"))


def png(path, size):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    w, h = size
    ImageDraw.Draw(img).ellipse([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=(30, 160, 90, 255))
    img.save(path)


def decode(page, pattern):
    m = re.search(pattern, page)
    return Image.open(io.BytesIO(base64.b64decode(m.group(1)))) if m else None


def logo_of(page):
    return decode(page, r'class="logo" src="data:image/png;base64,([^"]+)"')


def icon_of(page):
    return decode(page, r'rel="icon" type="image/png" href="data:image/png;base64,([^"]+)"')


def test_page_lists_songs_and_all_nine_moods(conn):
    add_track(conn, file="a.mp3", valence=0.9, arousal=0.9, model_type="reg", title="A", artist="X")
    page = render_page(conn)
    assert embedded_songs(page)[0]["mood"] == "euphoric"
    for mood in ("intense", "serene", "melancholy", "cheerful"):
        assert mood in page


def test_song_title_cannot_break_the_script_block(conn):
    add_track(conn, file="a.mp3", valence=0.5, arousal=0.5, model_type="reg",
              title="</script><b>oops", artist="O'Brien")
    page = render_page(conn)
    assert page.count("</script>") == 1                      # only the page's own closing tag
    assert embedded_songs(page)[0]["title"] == "</script><b>oops"


def test_pinned_songs_are_marked_and_never_borderline(conn):
    add_track(conn, file="a.mp3", valence=0.667, arousal=0.9, model_type="reg")  # on a boundary
    assert embedded_songs(render_page(conn))[0]["borderline"] is True
    set_override(conn, "a.mp3", "serene")
    song = embedded_songs(render_page(conn))[0]
    assert song["pinned"] is True and song["borderline"] is False and song["mood"] == "serene"


def test_header_is_centred_with_no_generated_date_or_style_menu(conn, tmp_path):
    page = render_page(conn, assets_dir=tmp_path / "none")
    assert 'class="brand"' in page and ">Moodr AI</h1>" in page
    assert "generated" not in page.lower() and 'id="style"' not in page


def test_logo_and_icon_are_found_ignoring_case_and_punctuation_and_downscaled(conn, tmp_path):
    lh, ih = catalogue_page.LOGO_MAX_HEIGHT, catalogue_page.ICON_MAX_HEIGHT
    png(tmp_path / "MoodrAI-Clear.png", (4 * lh, 2 * lh))   # twice too tall, 2:1
    png(tmp_path / "MOODRAIM.PNG", (2 * ih, 2 * ih))
    page = render_page(conn, assets_dir=tmp_path)
    logo, icon = logo_of(page), icon_of(page)
    assert logo.size == (2 * lh, lh)
    assert logo.getpixel((0, 0))[3] == 0                                  # transparency is kept
    assert logo.getpixel((logo.width // 2, logo.height // 2))[3] == 255   # and the symbol is opaque
    assert icon.size == (ih, ih)


def test_title_text_is_hidden_when_the_logo_carries_the_name(conn, tmp_path, monkeypatch):
    png(tmp_path / "moodraiclear.png", (200, 100))
    page = render_page(conn, assets_dir=tmp_path)
    assert '<h1 class="sr">Moodr AI</h1>' in page and 'data-logo-only="true">' in page
    monkeypatch.setattr(catalogue_page, "SHOW_TITLE_TEXT", True)
    page = render_page(conn, assets_dir=tmp_path)
    assert "<h1>Moodr AI</h1>" in page and 'data-logo-only="false">' in page


def test_small_images_are_not_enlarged(conn, tmp_path):
    png(tmp_path / "moodraiclear.png", (100, 50))
    assert logo_of(render_page(conn, assets_dir=tmp_path)).size == (100, 50)


def test_missing_or_broken_assets_do_not_break_the_page(conn, tmp_path):
    (tmp_path / "moodraim.png").write_bytes(b"not an image")
    page = render_page(conn, assets_dir=tmp_path)
    assert 'rel="icon"' not in page and 'class="logo"' not in page
    assert "<h1>Moodr AI</h1>" in page                    # the name stays visible without a logo


def test_the_nine_mood_colours_are_unchanged(conn):
    page = render_page(conn)
    assert len(COLORS) == 9 and all(c in page for c in COLORS.values())