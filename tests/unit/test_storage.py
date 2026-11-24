def test_store_schema(store):
    assert store.count("tasks") == 0
    store.query("INSERT INTO experiments VALUES (?,?,datetime('now'))", ("e", "{}"))
    assert store.count("experiments") == 1
