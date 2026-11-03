"""Pure-python helpers."""

from dualmtp.utils import to_namespace


def test_to_namespace_nested():
    ns = to_namespace({"a": 1, "b": {"c": [1, 2]}, "d": [{"e": 3}]})
    assert ns.a == 1
    assert ns.b.c == [1, 2]
    assert ns.d[0].e == 3
