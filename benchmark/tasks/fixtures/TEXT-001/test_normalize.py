from normalize import normalize_text


def test_basic():
    assert normalize_text("  hello  world ") == "hello world"


def test_tabs_and_runs_of_spaces():
    assert normalize_text("a\t\tb    c") == "a b c"
