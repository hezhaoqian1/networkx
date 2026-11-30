import pytest

import networkx as nx
from networkx import Graph, NetworkXError
from networkx.algorithms.community import asyn_fluidc


@pytest.mark.parametrize("graph_constructor", (nx.DiGraph, nx.MultiGraph))
def test_raises_on_directed_and_multigraphs(graph_constructor):
    G = graph_constructor([(0, 1), (1, 2)])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.community.asyn_fluidc(G, 1)


def test_exceptions():
    test = Graph()
    test.add_node("a")
    pytest.raises(NetworkXError, asyn_fluidc, test, "hi")
    pytest.raises(NetworkXError, asyn_fluidc, test, -1)
    pytest.raises(NetworkXError, asyn_fluidc, test, 3)
    with pytest.raises(ValueError, match="must be greater than 0"):
        asyn_fluidc(test, 1, max_iter=0)
    test.add_node("b")
    pytest.raises(NetworkXError, asyn_fluidc, test, 1)


def test_single_node():
    test = Graph()

    test.add_node("a")

    # ground truth
    ground_truth = {frozenset(["a"])}

    communities = asyn_fluidc(test, 1)
    result = {frozenset(c) for c in communities}
    assert result == ground_truth


def test_two_nodes():
    test = Graph()

    test.add_edge("a", "b")

    # ground truth
    ground_truth = {frozenset(["a"]), frozenset(["b"])}

    communities = asyn_fluidc(test, 2)
    result = {frozenset(c) for c in communities}
    assert result == ground_truth


def test_two_clique_communities():
    test = Graph()

    # c1
    test.add_edge("a", "b")
    test.add_edge("a", "c")
    test.add_edge("b", "c")

    # connection
    test.add_edge("c", "d")

    # c2
    test.add_edge("d", "e")
    test.add_edge("d", "f")
    test.add_edge("f", "e")

    # ground truth
    ground_truth = {frozenset(["a", "c", "b"]), frozenset(["e", "d", "f"])}

    communities = asyn_fluidc(test, 2, seed=7)
    result = {frozenset(c) for c in communities}
    assert result == ground_truth


def test_five_clique_ring():
    test = Graph()

    # c1
    test.add_edge("1a", "1b")
    test.add_edge("1a", "1c")
    test.add_edge("1a", "1d")
    test.add_edge("1b", "1c")
    test.add_edge("1b", "1d")
    test.add_edge("1c", "1d")

    # c2
    test.add_edge("2a", "2b")
    test.add_edge("2a", "2c")
    test.add_edge("2a", "2d")
    test.add_edge("2b", "2c")
    test.add_edge("2b", "2d")
    test.add_edge("2c", "2d")

    # c3
    test.add_edge("3a", "3b")
    test.add_edge("3a", "3c")
    test.add_edge("3a", "3d")
    test.add_edge("3b", "3c")
    test.add_edge("3b", "3d")
    test.add_edge("3c", "3d")

    # c4
    test.add_edge("4a", "4b")
    test.add_edge("4a", "4c")
    test.add_edge("4a", "4d")
    test.add_edge("4b", "4c")
    test.add_edge("4b", "4d")
    test.add_edge("4c", "4d")

    # c5
    test.add_edge("5a", "5b")
    test.add_edge("5a", "5c")
    test.add_edge("5a", "5d")
    test.add_edge("5b", "5c")
    test.add_edge("5b", "5d")
    test.add_edge("5c", "5d")

    # connections
    test.add_edge("1a", "2c")
    test.add_edge("2a", "3c")
    test.add_edge("3a", "4c")
    test.add_edge("4a", "5c")
    test.add_edge("5a", "1c")

    # ground truth
    ground_truth = {
        frozenset(["1a", "1b", "1c", "1d"]),
        frozenset(["2a", "2b", "2c", "2d"]),
        frozenset(["3a", "3b", "3c", "3d"]),
        frozenset(["4a", "4b", "4c", "4d"]),
        frozenset(["5a", "5b", "5c", "5d"]),
    }

    communities = asyn_fluidc(test, 5, seed=9)
    result = {frozenset(c) for c in communities}
    assert result == ground_truth


def test_asyn_fluidc_max_iter():
    """Check that setting `max_iter` stops the algorithm early."""
    test = nx.barbell_graph(3, 2)

    c1 = asyn_fluidc(test, 2, max_iter=1, seed=42)
    c2 = asyn_fluidc(test, 2, max_iter=100, seed=42)
    assert {map(frozenset, c1)} != {map(frozenset, c2)}


def test_asyn_fluidc_large_communities_scale_invariant():
    """Communities larger than 10,000 nodes must not freeze due to absolute tol."""
    n_leaves = 12_000
    G = Graph()
    G.add_edge("h1", "h2")
    G.add_edges_from(("h1", f"a{i}") for i in range(n_leaves))
    G.add_edges_from(("h2", f"b{i}") for i in range(n_leaves))

    expected = {
        frozenset({"h1", *(f"a{i}" for i in range(n_leaves))}),
        frozenset({"h2", *(f"b{i}" for i in range(n_leaves))}),
    }
    result = {frozenset(c) for c in asyn_fluidc(G, 2, max_iter=100, seed=2)}
    assert result == expected


def test_asyn_fluidc_max_iter_returns_partition():
    """Early `max_iter` termination must still return a valid k-partition."""
    G = nx.path_graph(50)
    cs_early = list(asyn_fluidc(G, 2, max_iter=1, seed=42))
    assert len(cs_early) == 2
    assert nx.community.is_partition(G, cs_early)
    assert all(nx.is_connected(G.subgraph(c)) for c in cs_early)
    assert isinstance(nx.community.modularity(G, cs_early), float)

    # Also verify non-comparable node labels under early max_iter
    G_mixed = Graph([(0, "a"), ("a", 1), (1, "b"), ("b", 2), (2, "c"), ("c", 3)])
    cs_mixed = list(asyn_fluidc(G_mixed, 2, max_iter=1, seed=42))
    assert len(cs_mixed) == 2
    assert nx.community.is_partition(G_mixed, cs_mixed)
    assert all(nx.is_connected(G_mixed.subgraph(c)) for c in cs_mixed)

    # And barbell_graph(3, 2) with max_iter=1 is a valid partition
    G_bb = nx.barbell_graph(3, 2)
    cs_bb = list(asyn_fluidc(G_bb, 2, max_iter=1, seed=42))
    assert len(cs_bb) == 2
    assert nx.community.is_partition(G_bb, cs_bb)


def test_asyn_fluidc_selfloops_not_double_counted():
    """Self-loops must not double-count a vertex's own community density."""
    G = nx.path_graph(8)
    G_loop = G.copy()
    G_loop.add_edges_from((u, u) for u in G)

    for seed in (6, 7):
        expected = {frozenset(c) for c in asyn_fluidc(G, 2, seed=seed)}
        result = {frozenset(c) for c in asyn_fluidc(G_loop, 2, seed=seed)}
        assert result == expected
