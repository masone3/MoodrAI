from codebase.songkey import title_key


def test_release_labels_are_ignored():
    base = title_key("Down In A Hole")
    for variant in ("Down In A Hole (2022 Remaster)", "Down In A Hole - 2022 Remaster",
                    "Down In A Hole - Remastered 2011", "Down In A Hole [Single Version]"):
        assert title_key(variant) == base


def test_meaningful_differences_are_kept():
    plain = title_key("The Man Who Sold The World")
    assert title_key("The Man Who Sold The World - Live") != plain
    assert title_key("The Man Who Sold The World (Acoustic)") != plain
    assert title_key("The Man Who Sold The World (Live 1996)") != plain


def test_year_titles_and_hyphenated_words_survive():
    assert title_key("1999") == "1999"
    assert title_key("Heart-Shaped Box") == "heart shaped box"