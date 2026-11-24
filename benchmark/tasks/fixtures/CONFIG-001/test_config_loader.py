from config_loader import load_config


def test_timeout_default():
    assert load_config({})["timeout"] == 30


def test_input_mapping_is_not_mutated():
    source = {"retries": 2}
    load_config(source)
    assert source == {"retries": 2}
