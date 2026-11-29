from decimal import Decimal
from itertools import chain

import pytest

import networkx as nx


def _check_partition(G, cut_value, partition, weight):
    assert isinstance(partition, tuple)
    assert len(partition) == 2
    assert isinstance(partition[0], list)
    assert isinstance(partition[1], list)
    assert len(partition[0]) > 0
    assert len(partition[1]) > 0
    assert sum(map(len, partition)) == len(G)
    assert set(chain.from_iterable(partition)) == set(G)
    partition = tuple(map(set, partition))
    w = 0
    for u, v, e in G.edges(data=True):
        if (u in partition[0]) == (v in partition[1]):
            w += e.get(weight, 1)
    assert w == cut_value


def _test_stoer_wagner(G, answer, weight="weight"):
    cut_value, partition = nx.stoer_wagner(G, weight, heap=nx.utils.PairingHeap)
    assert cut_value == answer
    _check_partition(G, cut_value, partition, weight)
    cut_value, partition = nx.stoer_wagner(G, weight, heap=nx.utils.BinaryHeap)
    assert cut_value == answer
    _check_partition(G, cut_value, partition, weight)


def test_graph1():
    G = nx.Graph()
    G.add_edge("x", "a", weight=3)
    G.add_edge("x", "b", weight=1)
    G.add_edge("a", "c", weight=3)
    G.add_edge("b", "c", weight=5)
    G.add_edge("b", "d", weight=4)
    G.add_edge("d", "e", weight=2)
    G.add_edge("c", "y", weight=2)
    G.add_edge("e", "y", weight=3)
    _test_stoer_wagner(G, 4)


def test_graph2():
    G = nx.Graph()
    G.add_edge("x", "a")
    G.add_edge("x", "b")
    G.add_edge("a", "c")
    G.add_edge("b", "c")
    G.add_edge("b", "d")
    G.add_edge("d", "e")
    G.add_edge("c", "y")
    G.add_edge("e", "y")
    _test_stoer_wagner(G, 2)


def test_graph3():
    # Source:
    # Stoer, M. and Wagner, F. (1997). "A simple min-cut algorithm". Journal of
    # the ACM 44 (4), 585-591.
    G = nx.Graph()
    G.add_edge(1, 2, weight=2)
    G.add_edge(1, 5, weight=3)
    G.add_edge(2, 3, weight=3)
    G.add_edge(2, 5, weight=2)
    G.add_edge(2, 6, weight=2)
    G.add_edge(3, 4, weight=4)
    G.add_edge(3, 7, weight=2)
    G.add_edge(4, 7, weight=2)
    G.add_edge(4, 8, weight=2)
    G.add_edge(5, 6, weight=3)
    G.add_edge(6, 7, weight=1)
    G.add_edge(7, 8, weight=3)
    _test_stoer_wagner(G, 4)


def test_weight_name():
    G = nx.Graph()
    G.add_edge(1, 2, weight=1, cost=8)
    G.add_edge(1, 3, cost=2)
    G.add_edge(2, 3, cost=4)
    _test_stoer_wagner(G, 6, weight="cost")


def test_exceptions():
    G = nx.Graph()
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G.add_node(1)
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G.add_node(2)
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G.add_edge(1, 2, weight=-2)
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G = nx.DiGraph()
    pytest.raises(nx.NetworkXNotImplemented, nx.stoer_wagner, G)
    G = nx.MultiGraph()
    pytest.raises(nx.NetworkXNotImplemented, nx.stoer_wagner, G)
    G = nx.MultiDiGraph()
    pytest.raises(nx.NetworkXNotImplemented, nx.stoer_wagner, G)


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_inf_weights(heap):
    G = nx.Graph()
    G.add_edge(0, 1, weight=float("inf"))
    G.add_edge(1, 2, weight=float("inf"))
    G.add_edge(0, 2, weight=float("inf"))
    cut_value, partition = nx.stoer_wagner(G, heap=heap)
    assert cut_value == float("inf")
    _check_partition(G, cut_value, partition, "weight")

    G_mixed = nx.Graph()
    G_mixed.add_edge(0, 1, weight=float("inf"))
    G_mixed.add_edge(1, 2, weight=3)
    G_mixed.add_edge(0, 2, weight=4)
    cut_value, partition = nx.stoer_wagner(G_mixed, heap=heap)
    assert cut_value == 7
    _check_partition(G_mixed, cut_value, partition, "weight")


@pytest.mark.parametrize("nan_val", (float("nan"), Decimal("NaN"), Decimal("sNaN")))
def test_nan_weights(nan_val):
    G = nx.Graph()
    G.add_edge(0, 1, weight=nan_val)
    G.add_edge(1, 2, weight=1)
    with pytest.raises(nx.NetworkXError, match="NaN"):
        nx.stoer_wagner(G)


@pytest.mark.parametrize(
    ("dtype_name", "val", "expected"),
    [
        ("uint8", 200, 400),
        ("int8", 100, 200),
        ("bool_", True, 2),
    ],
)
def test_numpy_fixed_width_weights(dtype_name, val, expected):
    np = pytest.importorskip("numpy")
    dtype = getattr(np, dtype_name)
    G = nx.Graph()
    G.add_edge(0, 1, weight=dtype(val))
    G.add_edge(1, 2, weight=dtype(val))
    G.add_edge(0, 2, weight=dtype(val))
    for heap in (nx.utils.BinaryHeap, nx.utils.PairingHeap):
        cut_value, partition = nx.stoer_wagner(G, heap=heap)
        assert cut_value == expected
        assert len(partition) == 2
        assert set(chain.from_iterable(partition)) == {0, 1, 2}


def test_weight_none_and_zero_weights():
    G = nx.Graph([(0, 1), (1, 2), (0, 2)])
    for u, v in G.edges():
        G[u][v]["weight"] = 10
        G[u][v][None] = 10
    for heap in (nx.utils.BinaryHeap, nx.utils.PairingHeap):
        cut_value, partition = nx.stoer_wagner(G, weight=None, heap=heap)
        assert cut_value == 2
        assert set(chain.from_iterable(partition)) == {0, 1, 2}

    G_zero = nx.Graph()
    G_zero.add_edge(0, 1, weight=0)
    G_zero.add_edge(1, 2, weight=5)
    G_zero.add_edge(0, 2, weight=0)
    _test_stoer_wagner(G_zero, 0)

    G_none_single = nx.Graph()
    G_none_single.add_edge(0, 1, weight=None)
    with pytest.raises(nx.NetworkXError, match="None"):
        nx.stoer_wagner(G_none_single)

    G_none_val = nx.Graph([(0, 1, {"weight": None}), (1, 2, {"weight": 2})])
    with pytest.raises(nx.NetworkXError, match="None"):
        nx.stoer_wagner(G_none_val)
    for heap in (nx.utils.BinaryHeap, nx.utils.PairingHeap):
        cut_value, partition = nx.stoer_wagner(G_none_val, weight=None, heap=heap)
        assert cut_value == 1
        assert set(chain.from_iterable(partition)) == {0, 1, 2}
