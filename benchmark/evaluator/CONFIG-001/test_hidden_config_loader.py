from config_loader import load_config

def test_hidden_default_is_non_mutating():
    src={'retries':2}
    out=load_config(src)
    assert out['timeout'] == 30
    assert 'timeout' not in src

def test_hidden_preserves_explicit_value():
    assert load_config({'timeout':7})['timeout'] == 7
