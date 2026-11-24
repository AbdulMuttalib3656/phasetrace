from config_loader import load_config

def test_timeout_default():
    assert load_config({})['timeout'] == 30
