from response import public_response
def test_internal_fields_removed():
    assert public_response({'id':1,'_debug':'x'}) == {'id':1}
