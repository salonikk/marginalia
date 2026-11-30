from marginalia.retrieval.tokenize import tokenize


def test_lowercases_and_splits_on_punctuation():
    assert tokenize("Biscuit's DHPP-booster") == ["biscuit", "s", "dhpp", "booster"]


def test_keeps_digits_so_dates_and_numbers_are_searchable():
    assert tokenize("Booster on 2026-10-12, 3 weeks") == [
        "booster",
        "on",
        "2026",
        "10",
        "12",
        "3",
        "weeks",
    ]


def test_keeps_accented_letters():
    assert tokenize("Café crème") == ["café", "crème"]


def test_underscores_split_tokens():
    assert tokenize("front_clip") == ["front", "clip"]


def test_text_with_no_letters_or_digits_has_no_tokens():
    assert tokenize("??? -- !!") == []
