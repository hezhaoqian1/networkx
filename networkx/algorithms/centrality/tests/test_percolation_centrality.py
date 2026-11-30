import math
from decimal import Decimal

import pytest

import networkx as nx


def example1a_G():
    G = nx.Graph()
    G.add_node(1, percolation=0.1)
    G.add_node(2, percolation=0.2)
    G.add_node(3, percolation=0.2)
    G.add_node(4, percolation=0.2)
    G.add_node(5, percolation=0.3)
    G.add_node(6, percolation=0.2)
    G.add_node(7, percolation=0.5)
    G.add_node(8, percolation=0.5)
    G.add_edges_from([(1, 4), (2, 4), (3, 4), (4, 5), (5, 6), (6, 7), (6, 8)])
    return G


def example1b_G():
    G = nx.Graph()
    G.add_node(1, percolation=0.3)
    G.add_node(2, percolation=0.5)
    G.add_node(3, percolation=0.5)
    G.add_node(4, percolation=0.2)
    G.add_node(5, percolation=0.3)
    G.add_node(6, percolation=0.2)
    G.add_node(7, percolation=0.1)
    G.add_node(8, percolation=0.1)
    G.add_edges_from([(1, 4), (2, 4), (3, 4), (4, 5), (5, 6), (6, 7), (6, 8)])
    return G


def test_percolation_example1a():
    """percolation centrality: example 1a"""
    G = example1a_G()
    p = nx.percolation_centrality(G)
    p_answer = {4: 0.625, 6: 0.667}
    for n, k in p_answer.items():
        assert p[n] == pytest.approx(k, abs=1e-3)


def test_percolation_example1b():
    """percolation centrality: example 1a"""
    G = example1b_G()
    p = nx.percolation_centrality(G)
    p_answer = {4: 0.825, 6: 0.4}
    for n, k in p_answer.items():
        assert p[n] == pytest.approx(k, abs=1e-3)


def test_converge_to_betweenness():
    """percolation centrality: should converge to betweenness
    centrality when all nodes are percolated the same"""
    # taken from betweenness test test_florentine_families_graph
    G = nx.florentine_families_graph()
    b_answer = {
        "Acciaiuoli": 0.000,
        "Albizzi": 0.212,
        "Barbadori": 0.093,
        "Bischeri": 0.104,
        "Castellani": 0.055,
        "Ginori": 0.000,
        "Guadagni": 0.255,
        "Lamberteschi": 0.000,
        "Medici": 0.522,
        "Pazzi": 0.000,
        "Peruzzi": 0.022,
        "Ridolfi": 0.114,
        "Salviati": 0.143,
        "Strozzi": 0.103,
        "Tornabuoni": 0.092,
    }

    # If no initial state is provided, state for
    # every node defaults to 1
    p_answer = nx.percolation_centrality(G)
    assert p_answer == pytest.approx(b_answer, abs=1e-3)

    p_states = {k: 0.3 for k, v in b_answer.items()}
    p_answer = nx.percolation_centrality(G, states=p_states)
    assert p_answer == pytest.approx(b_answer, abs=1e-3)


def test_default_percolation():
    G = nx.erdos_renyi_graph(42, 0.42, seed=42)
    assert nx.percolation_centrality(G) == pytest.approx(nx.betweenness_centrality(G))


def test_small_graphs():
    assert nx.percolation_centrality(nx.Graph()) == {}

    res1 = nx.percolation_centrality(nx.empty_graph(1))
    assert res1 == {0: 0.0}
    assert math.copysign(1.0, res1[0]) > 0

    assert nx.percolation_centrality(nx.path_graph(2)) == {0: 0.0, 1: 0.0}


def test_single_and_zero_percolated_states():
    G = nx.path_graph(3)
    assert nx.percolation_centrality(G, states={0: 0, 1: 0, 2: 0}) == {
        0: 0.0,
        1: 0.0,
        2: 0.0,
    }
    assert nx.percolation_centrality(G, states={0: 0, 1: 1, 2: 0}) == {
        0: 0.0,
        1: 0.0,
        2: 0.0,
    }
    assert nx.percolation_centrality(G, states={0: 1, 1: 0, 2: 0}) == {
        0: 0.0,
        1: 1.0,
        2: 0.0,
    }


def test_extra_keys_in_states_ignored():
    G = nx.path_graph(3)
    expected = nx.percolation_centrality(G, states={0: 1, 1: 1, 2: 1})
    actual = nx.percolation_centrality(G, states={0: 1, 1: 1, 2: 1, 99: 100})
    assert actual == pytest.approx(expected)


def test_decimal_states():
    G = nx.path_graph(3)
    expected = nx.percolation_centrality(G, states={0: 0.1, 1: 0.2, 2: 0.3})
    actual = nx.percolation_centrality(
        G, states={0: Decimal("0.1"), 1: Decimal("0.2"), 2: Decimal("0.3")}
    )
    assert actual == pytest.approx(expected)


def test_numpy_narrow_dtype_states():
    np = pytest.importorskip("numpy")
    G = nx.path_graph(3)
    expected = {0: 0.0, 1: 1.0, 2: 0.0}

    for val in (np.uint8(200), np.int8(100), np.float16(50000)):
        states = {0: val, 1: val, 2: val}
        assert nx.percolation_centrality(G, states=states) == pytest.approx(expected)

        H = G.copy()
        nx.set_node_attributes(H, states, "percolation")
        assert nx.percolation_centrality(H) == pytest.approx(expected)


def test_attribute_none_ignores_none_node_key():
    G = nx.path_graph(4)
    G.nodes[0][None] = 99
    assert nx.percolation_centrality(G, attribute=None) == pytest.approx(
        nx.betweenness_centrality(G)
    )


def test_extreme_finite_float_states_scale_invariance():
    G = nx.path_graph(4)
    expected_uniform = nx.betweenness_centrality(G)
    for scale in (1e308, 1e-308, 1e-320):
        got = nx.percolation_centrality(G, states={u: scale for u in G})
        assert got == pytest.approx(expected_uniform)

    expected_weighted = nx.percolation_centrality(
        G, states={0: 1.0, 1: 2.0, 2: 1.0, 3: 3.0}
    )
    for scale in (1e307, 1e-307):
        got = nx.percolation_centrality(
            G, states={0: 1.0 * scale, 1: 2.0 * scale, 2: 1.0 * scale, 3: 3.0 * scale}
        )
        assert got == pytest.approx(expected_weighted)
