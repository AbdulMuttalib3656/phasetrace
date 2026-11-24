from normalize import normalize_text

def test_basic():
    assert normalize_text('  hello  world ') == 'hello world'
