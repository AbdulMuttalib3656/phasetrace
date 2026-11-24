from transform import clean


def test_hidden_whitespace_and_blanks():
    assert clean([" 1", "2 ", "", "   "]) == [1, 2]


def test_hidden_thousands_separator():
    assert clean(["1,200", " 3 "]) == [1200, 3]
