from src.collect import http_cache


class FakeEndpoint:
    calls = 0

    def __init__(self, season, headers=None, timeout=None):
        FakeEndpoint.calls += 1
        self.season = season

    def get_dict(self):
        return {"resultSets": [{"name": "X", "headers": ["A", "B"], "rowSet": [[1, self.season]]}]}


def test_second_call_uses_cache(tmp_path):
    db = tmp_path / "c.sqlite"
    b1 = http_cache.fetch(FakeEndpoint, pause=(0, 0), cache_path=db, season="2023-24")
    b2 = http_cache.fetch(FakeEndpoint, pause=(0, 0), cache_path=db, season="2023-24")
    assert FakeEndpoint.calls == 1
    assert b1 == b2
    df = http_cache.to_df(b2)
    assert list(df.columns) == ["A", "B"] and df.iloc[0, 1] == "2023-24"


def test_key_independent_of_param_order():
    assert http_cache.make_key("E", {"a": 1, "b": 2}) == http_cache.make_key("E", {"b": 2, "a": 1})


def test_result_set_singular_shape():
    body = {"resultSet": {"name": "Y", "headers": ["A"], "rowSet": [[5]]}}
    assert http_cache.to_df(body, "Y").iloc[0, 0] == 5
