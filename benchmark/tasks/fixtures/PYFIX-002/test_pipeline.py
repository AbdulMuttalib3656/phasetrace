from pipeline import moving_total
def test_moving_total():
    assert moving_total([1,2,3,4],2)==[3,5,7]
