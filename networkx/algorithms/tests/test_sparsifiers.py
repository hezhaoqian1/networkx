"""Unit tests for the sparsifier computation functions."""

import math
from decimal import Decimal

import pytest

import networkx as nx
from networkx.utils import py_random_state

_seed = 2


def _test_spanner(G, spanner, stretch, weight=None):
    """Test whether a spanner is valid.

    This function tests whether the given spanner is a subgraph of the
    given graph G with the same node set. It also tests for all shortest
    paths whether they adhere to the given stretch.

    Parameters
    ----------
    G : NetworkX graph
        The original graph for which the spanner was constructed.

    spanner : NetworkX graph
        The spanner to be tested.

    stretch : float
        The proclaimed stretch of the spanner.

    weight : object
        The edge attribute to use as distance.
    """
    # check node set
    assert set(G.nodes()) == set(spanner.nodes())

    # check edge set and weights
    for u, v in spanner.edges():
        assert G.has_edge(u, v)
        if weight:
            assert spanner[u][v][weight] == G[u][v][weight]

    # check connectivity and stretch
    original_length = dict(nx.shortest_path_length(G, weight=weight))
    spanner_length = dict(nx.shortest_path_length(spanner, weight=weight))
    for u in G.nodes():
        for v in G.nodes():
            if u in original_length and v in original_length[u]:
                assert spanner_length[u][v] <= stretch * original_length[u][v]


@py_random_state(1)
def _assign_random_weights(G, seed=None):
    """Assigns random weights to the edges of a graph.

    Parameters
    ----------

    G : NetworkX graph
        The original graph for which the spanner was constructed.

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.
    """
    for u, v in G.edges():
        G[u][v]["weight"] = seed.random()


def test_spanner_trivial():
    """Test a trivial spanner with stretch 1."""
    G = nx.complete_graph(20)
    spanner = nx.spanner(G, 1, seed=_seed)

    for u, v in G.edges:
        assert spanner.has_edge(u, v)


def test_spanner_unweighted_complete_graph():
    """Test spanner construction on a complete unweighted graph."""
    G = nx.complete_graph(20)

    spanner = nx.spanner(G, 4, seed=_seed)
    _test_spanner(G, spanner, 4)

    spanner = nx.spanner(G, 10, seed=_seed)
    _test_spanner(G, spanner, 10)


def test_spanner_weighted_complete_graph():
    """Test spanner construction on a complete weighted graph."""
    G = nx.complete_graph(20)
    _assign_random_weights(G, seed=_seed)

    spanner = nx.spanner(G, 4, weight="weight", seed=_seed)
    _test_spanner(G, spanner, 4, weight="weight")

    spanner = nx.spanner(G, 10, weight="weight", seed=_seed)
    _test_spanner(G, spanner, 10, weight="weight")


def test_spanner_unweighted_gnp_graph():
    """Test spanner construction on an unweighted gnp graph."""
    G = nx.gnp_random_graph(20, 0.4, seed=_seed)

    spanner = nx.spanner(G, 4, seed=_seed)
    _test_spanner(G, spanner, 4)

    spanner = nx.spanner(G, 10, seed=_seed)
    _test_spanner(G, spanner, 10)


def test_spanner_weighted_gnp_graph():
    """Test spanner construction on an weighted gnp graph."""
    G = nx.gnp_random_graph(20, 0.4, seed=_seed)
    _assign_random_weights(G, seed=_seed)

    spanner = nx.spanner(G, 4, weight="weight", seed=_seed)
    _test_spanner(G, spanner, 4, weight="weight")

    spanner = nx.spanner(G, 10, weight="weight", seed=_seed)
    _test_spanner(G, spanner, 10, weight="weight")


def test_spanner_unweighted_disconnected_graph():
    """Test spanner construction on a disconnected graph."""
    G = nx.disjoint_union(nx.complete_graph(10), nx.complete_graph(10))

    spanner = nx.spanner(G, 4, seed=_seed)
    _test_spanner(G, spanner, 4)

    spanner = nx.spanner(G, 10, seed=_seed)
    _test_spanner(G, spanner, 10)


def test_spanner_invalid_stretch():
    """Check whether an invalid stretch is caught."""
    with pytest.raises(ValueError):
        G = nx.empty_graph()
        nx.spanner(G, 0)


def test_spanner_empty_graph():
    """Empty graph should return an empty spanner."""
    G = nx.Graph()
    H = nx.spanner(G, 3, seed=_seed)
    assert len(H) == 0
    assert H.number_of_edges() == 0


@pytest.mark.parametrize("stretch", [float("nan"), -math.inf, -1, 0.5])
def test_spanner_invalid_stretch_values(stretch):
    """NaN and stretches < 1 must raise ValueError."""
    for G in (nx.complete_graph(5), nx.Graph()):
        with pytest.raises(ValueError):
            nx.spanner(G, stretch, seed=_seed)


def test_spanner_infinite_stretch():
    """Infinite stretch should return a sparse spanning forest."""
    G = nx.complete_graph(20)
    H = nx.spanner(G, math.inf, seed=_seed)
    assert set(H.nodes()) == set(G.nodes())
    assert H.number_of_edges() == G.number_of_nodes() - 1
    assert nx.is_connected(H)

    Gw = nx.complete_graph(20)
    _assign_random_weights(Gw, seed=_seed)
    Hw = nx.spanner(Gw, math.inf, weight="weight", seed=_seed)
    assert Hw.number_of_edges() == Gw.number_of_nodes() - 1
    assert nx.is_connected(Hw)
    for u, v in Hw.edges():
        assert Hw[u][v]["weight"] == Gw[u][v]["weight"]

    Gd = nx.disjoint_union(nx.complete_graph(10), nx.complete_graph(10))
    Hd = nx.spanner(Gd, math.inf, seed=_seed)
    assert Hd.number_of_edges() == Gd.number_of_nodes() - 2
    assert nx.number_connected_components(Hd) == 2


@pytest.mark.parametrize("stretch", [1e9, 1e308, 10**400])
def test_spanner_huge_stretch(stretch):
    """Very large finite stretches should finish quickly and produce a valid spanner."""
    G = nx.complete_graph(20)
    H = nx.spanner(G, stretch, seed=_seed)
    _test_spanner(G, H, stretch)
    assert H.number_of_edges() == G.number_of_nodes() - 1


def test_spanner_huge_stretch_weighted():
    """Very large finite stretch on a weighted graph preserves stretch bound."""
    G = nx.complete_graph(20)
    _assign_random_weights(G, seed=_seed)
    H = nx.spanner(G, 1e9, weight="weight", seed=_seed)
    _test_spanner(G, H, 1e9, weight="weight")
    assert H.number_of_edges() == G.number_of_nodes() - 1


def test_spanner_decimal_weights():
    """Decimal edge weights should work for finite and infinite stretches."""
    G = nx.complete_graph(8)
    for i, (u, v) in enumerate(G.edges(), start=1):
        G[u][v]["weight"] = Decimal(i) / Decimal(10)
    H = nx.spanner(G, 4, weight="weight", seed=_seed)
    _test_spanner(G, H, 4, weight="weight")
    H_inf = nx.spanner(G, math.inf, weight="weight", seed=_seed)
    assert H_inf.number_of_edges() == G.number_of_nodes() - 1
    assert nx.is_connected(H_inf)
