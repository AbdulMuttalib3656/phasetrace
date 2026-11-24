from parser import parse_lines
def test_blank_records_are_ignored():
    assert parse_lines('a=1\n\nb=2') == [['a','1'],['b','2']]
def test_record_without_equals_is_ignored():
    assert parse_lines('a=1\ninvalid') == [['a','1']]
