from transform import clean


def test_clean_strips_whitespace_and_drops_blanks():
    assert clean([" 1", "2 ", ""]) == [1, 2]
