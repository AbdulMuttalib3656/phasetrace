from cache import LRUCache


def test_get_refreshes_recency():
    c = LRUCache(2)
    c.put('a', 1)
    c.put('b', 2)
    c.get('a')
    c.put('c', 3)
    assert c.get('a') == 1 and c.get('b') is None
