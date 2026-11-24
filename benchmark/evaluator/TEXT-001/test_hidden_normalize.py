from normalize import normalize_text

def test_hidden_whitespace():
    assert normalize_text('a\t\tb  c') == 'a b c'

def test_hidden_unicode_space():
    assert normalize_text('  a\u00a0b ') == 'a b'
