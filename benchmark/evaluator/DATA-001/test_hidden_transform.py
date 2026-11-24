from transform import clean
def test_clean():
    assert clean([" 1","2 "]) == [1,2]
