"""
Tests for second order centrality.
"""

import math
from decimal import Decimal

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import networkx as nx


def test_empty():
    with pytest.raises(nx.NetworkXException):
        G = nx.empty_graph()
        nx.second_order_centrality(G)


def test_non_connected():
    with pytest.raises(nx.NetworkXException):
        G = nx.Graph()
        G.add_node(0)
        G.add_node(1)
        nx.second_order_centrality(G)


def test_non_negative_edge_weights():
    with pytest.raises(nx.NetworkXException):
        G = nx.path_graph(2)
        G.add_edge(0, 1, weight=-1)
        nx.second_order_centrality(G)


def test_weight_attribute():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 3.5)], weight="w")
    expected = {0: 3.431, 1: 3.082, 2: 5.612}
    b = nx.second_order_centrality(G, weight="w")

    for n in sorted(G):
        assert b[n] == pytest.approx(expected[n], abs=1e-2)


def test_one_node_graph():
    """Second order centrality: single node"""
    G = nx.Graph()
    G.add_node(0)
    G.add_edge(0, 0)
    assert nx.second_order_centrality(G)[0] == 0


def test_P3():
    """Second order centrality: line graph, as defined in paper"""
    G = nx.path_graph(3)
    b_answer = {0: 3.741, 1: 1.414, 2: 3.741}

    b = nx.second_order_centrality(G)

    for n in sorted(G):
        assert b[n] == pytest.approx(b_answer[n], abs=1e-2)


def test_K3():
    """Second order centrality: complete graph, as defined in paper"""
    G = nx.complete_graph(3)
    b_answer = {0: 1.414, 1: 1.414, 2: 1.414}

    b = nx.second_order_centrality(G)

    for n in sorted(G):
        assert b[n] == pytest.approx(b_answer[n], abs=1e-2)


def test_ring_graph():
    """Second order centrality: ring graph, as defined in paper"""
    G = nx.cycle_graph(5)
    b_answer = {0: 4.472, 1: 4.472, 2: 4.472, 3: 4.472, 4: 4.472}

    b = nx.second_order_centrality(G)

    for n in sorted(G):
        assert b[n] == pytest.approx(b_answer[n], abs=1e-2)


def test_weight_none_ignores_weight_and_none_attr():
    G = nx.path_graph(3)
    G[0][1]["weight"] = 100.0
    G[1][2]["weight"] = float("nan")
    G[0][1][None] = -5.0
    expected = nx.second_order_centrality(nx.path_graph(3), weight=None)
    actual = nx.second_order_centrality(G, weight=None)
    assert actual == pytest.approx(expected)


def test_existing_self_loop_preserved():
    # In star_graph(3), center 0 has deg=3 and leaves 1, 2, 3 have deg=1.
    # Adding a self-loop of weight 1 to leaf 1 raises its degree to 2 <= d_max=3,
    # so Metropolis-Hastings balancing adds 1 more self-loop weight (total 2),
    # yielding the exact same transition matrix as without the self-loop.
    G_base = nx.star_graph(3)
    G_loop = nx.star_graph(3)
    G_loop.add_edge(1, 1, weight=1.0)
    assert nx.second_order_centrality(G_loop) == pytest.approx(
        nx.second_order_centrality(G_base)
    )


def test_multigraph_aggregates_parallel_edges():
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, weight=2.0)
    MG.add_edge(0, 1, weight=3.0)
    MG.add_edge(1, 2, weight=1.0)

    SG = nx.Graph()
    SG.add_edge(0, 1, weight=5.0)
    SG.add_edge(1, 2, weight=1.0)

    assert nx.second_order_centrality(MG) == pytest.approx(
        nx.second_order_centrality(SG)
    )

    MG_unw = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
    SG_eq = nx.Graph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0})])
    assert nx.second_order_centrality(MG_unw, weight=None) == pytest.approx(
        nx.second_order_centrality(SG_eq, weight="weight")
    )


def test_extreme_weight_scale_1e308():
    G = nx.path_graph(3)
    for u, v in G.edges():
        G[u][v]["weight"] = 1e308
    assert nx.second_order_centrality(G) == pytest.approx(
        nx.second_order_centrality(nx.path_graph(3))
    )


@pytest.mark.parametrize(
    "bad_weight",
    [float("nan"), float("inf"), float("-inf"), None, "bad", Decimal("sNaN")],
)
def test_invalid_weights_raise(bad_weight):
    G = nx.path_graph(3)
    G[0][1]["weight"] = bad_weight
    with pytest.raises(nx.NetworkXException):
        nx.second_order_centrality(G)


def test_zero_weight_disconnecting_support_raises():
    G = nx.path_graph(3)
    G[0][1]["weight"] = 1.0
    G[1][2]["weight"] = 0.0
    with pytest.raises(nx.NetworkXException):
        nx.second_order_centrality(G)

    G2 = nx.path_graph(2)
    G2[0][1]["weight"] = 0.0
    with pytest.raises(nx.NetworkXException):
        nx.second_order_centrality(G2)


def test_custom_weight_zero_degree_with_positive_matrix_weight():
    G = nx.Graph([(0, 1, {"w": 0.0, "weight": 1.0}), (1, 2, {"w": 2.0, "weight": 1.0})])
    expected = {0: math.sqrt(6), 1: math.sqrt(2), 2: math.sqrt(26)}
    assert nx.second_order_centrality(G, weight="w") == pytest.approx(expected)

    # Disconnected in matrix weight still raises even when custom degree weight > 0
    G_disc = nx.Graph(
        [(0, 1, {"w": 1.0, "weight": 0.0}), (1, 2, {"w": 1.0, "weight": 1.0})]
    )
    with pytest.raises(nx.NetworkXException):
        nx.second_order_centrality(G_disc, weight="w")


def test_multigraph_custom_weight_complementary_parallel_edges():
    MG2 = nx.MultiGraph()
    MG2.add_edge(0, 1, w=0.0, weight=1.0)
    MG2.add_edge(0, 1, w=1.0, weight=0.0)
    SG2 = nx.Graph([(0, 1, {"w": 1.0, "weight": 1.0})])
    assert nx.second_order_centrality(MG2, weight="w") == pytest.approx(
        nx.second_order_centrality(SG2, weight="w")
    )

    MG3 = nx.MultiGraph()
    MG3.add_edge(0, 1, w=0.0, weight=1.0)
    MG3.add_edge(0, 1, w=1.0, weight=0.0)
    MG3.add_edge(1, 2, w=1.0, weight=1.0)
    SG3 = nx.Graph(
        [(0, 1, {"w": 1.0, "weight": 1.0}), (1, 2, {"w": 1.0, "weight": 1.0})]
    )
    assert nx.second_order_centrality(MG3, weight="w") == pytest.approx(
        nx.second_order_centrality(SG3, weight="w")
    )


def test_extreme_tiny_weight_subnormal():
    G = nx.path_graph(3)
    for u, v in G.edges():
        G[u][v]["weight"] = 5e-324
    assert nx.second_order_centrality(G) == pytest.approx(
        nx.second_order_centrality(nx.path_graph(3))
    )
