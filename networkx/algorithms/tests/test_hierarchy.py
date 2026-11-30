from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx


def test_hierarchy_undirected():
    G = nx.cycle_graph(5)
    pytest.raises(nx.NetworkXError, nx.flow_hierarchy, G)


def test_hierarchy_cycle():
    G = nx.cycle_graph(5, create_using=nx.DiGraph())
    assert nx.flow_hierarchy(G) == 0.0


def test_hierarchy_tree():
    G = nx.full_rary_tree(2, 16, create_using=nx.DiGraph())
    assert nx.flow_hierarchy(G) == 1.0


def test_hierarchy_1():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 1), (3, 4), (0, 4)])
    assert nx.flow_hierarchy(G) == 0.5


def test_hierarchy_weight():
    G = nx.DiGraph()
    G.add_edges_from(
        [
            (0, 1, {"weight": 0.3}),
            (1, 2, {"weight": 0.1}),
            (2, 3, {"weight": 0.1}),
            (3, 1, {"weight": 0.1}),
            (3, 4, {"weight": 0.3}),
            (0, 4, {"weight": 0.3}),
        ]
    )
    assert nx.flow_hierarchy(G, weight="weight") == 0.75


@pytest.mark.parametrize("n", (0, 1, 3))
def test_hierarchy_empty_graph(n):
    G = nx.empty_graph(n, create_using=nx.DiGraph)
    with pytest.raises(nx.NetworkXError, match=".*not applicable to empty graphs"):
        nx.flow_hierarchy(G)


def test_hierarchy_narrow_numpy_scalar_weights():
    np = pytest.importorskip("numpy")
    for w in (np.uint8(200), np.int8(60), np.float16(40000)):
        G = nx.DiGraph(
            [(0, 1, {"weight": w}), (1, 0, {"weight": w}), (1, 2, {"weight": w})]
        )
        assert nx.flow_hierarchy(G, weight="weight") == pytest.approx(1 / 3)


@pytest.mark.parametrize("w", (1e308, 1e-320))
def test_hierarchy_extreme_float_weights(w):
    G = nx.DiGraph(
        [(0, 1, {"weight": w}), (1, 0, {"weight": w}), (1, 2, {"weight": w})]
    )
    assert nx.flow_hierarchy(G, weight="weight") == pytest.approx(1 / 3)


def test_hierarchy_exact_decimal_and_fraction_weights():
    G_dec = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1.5")}),
            (1, 0, {"weight": Decimal("1.5")}),
            (1, 2, {"weight": Decimal("1.5")}),
        ]
    )
    ans_dec = nx.flow_hierarchy(G_dec, weight="weight")
    assert isinstance(ans_dec, Decimal)
    assert ans_dec == Decimal("1.5") / Decimal("4.5")

    G_frac = nx.DiGraph(
        [
            (0, 1, {"weight": Fraction(1, 3)}),
            (1, 0, {"weight": Fraction(1, 3)}),
            (1, 2, {"weight": Fraction(1, 3)}),
        ]
    )
    ans_frac = nx.flow_hierarchy(G_frac, weight="weight")
    assert isinstance(ans_frac, Fraction)
    assert ans_frac == Fraction(1, 3)


def test_hierarchy_zero_total_weight_raises():
    G = nx.DiGraph([(0, 1, {"weight": 0})])
    with pytest.raises(nx.NetworkXError):
        nx.flow_hierarchy(G, weight="weight")

    G_cancel = nx.DiGraph([(0, 1, {"weight": 1}), (1, 2, {"weight": -1})])
    with pytest.raises(nx.NetworkXError):
        nx.flow_hierarchy(G_cancel, weight="weight")


def test_hierarchy_weight_none_ignores_none_attr():
    for cls in (nx.DiGraph, nx.MultiDiGraph):
        G = cls([(0, 1, {None: 100}), (1, 0, {None: 100}), (1, 2, {None: 1})])
        assert nx.flow_hierarchy(G, weight=None) == pytest.approx(1 / 3)


def test_hierarchy_multidigraph_and_self_loop():
    M = nx.MultiDiGraph()
    M.add_edge(0, 0, weight=2)
    M.add_edge(0, 1, weight=3)
    M.add_edge(0, 1, weight=5)
    assert nx.flow_hierarchy(M, weight="weight") == pytest.approx(0.8)
