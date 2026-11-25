from cache import LRUCache


def test_hidden_update_refreshes_recency():
    c = LRUCache(2)
    c.put('a', 1)
    c.put('b', 2)
    c.put('a', 10)
    c.put('c', 3)
    assert c.get('a') == 10 and c.get('b') is None and c.get('c') == 3


def test_hidden_missing_key_does_not_change_order():
    c = LRUCache(2)
    c.put('a', 1)
    c.put('b', 2)
    c.get('zzz')
    c.put('c', 3)
    assert c.get('a') is None and c.get('b') == 2
