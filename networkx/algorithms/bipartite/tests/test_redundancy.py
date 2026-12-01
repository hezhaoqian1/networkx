"""Unit tests for the :mod:`networkx.algorithms.bipartite.redundancy` module."""

import pytest

from networkx import NetworkXError, cycle_graph
from networkx.algorithms.bipartite import complete_bipartite_graph, node_redundancy


def test_no_redundant_nodes():
    G = complete_bipartite_graph(2, 2)

    # when nodes is None
    rc = node_redundancy(G)
    assert all(redundancy == 1 for redundancy in rc.values())

    # when set of nodes is specified
    rc = node_redundancy(G, (2, 3))
    assert rc == {2: 1.0, 3: 1.0}


def test_redundant_nodes():
    G = cycle_graph(6)
    edge = {0, 3}
    G.add_edge(*edge)
    redundancy = node_redundancy(G)
    for v in edge:
        assert redundancy[v] == 2 / 3
    for v in set(G) - edge:
        assert redundancy[v] == 1


def test_not_enough_neighbors():
    with pytest.raises(NetworkXError):
        G = complete_bipartite_graph(1, 2)
        node_redundancy(G)


def test_generator_nodes():
    G = complete_bipartite_graph(2, 2)
    rc = node_redundancy(G, (n for n in (2, 3)))
    assert rc == {2: 1.0, 3: 1.0}

    with pytest.raises(NetworkXError):
        node_redundancy(complete_bipartite_graph(1, 2), (n for n in (0, 1, 2)))


def test_directed_and_multigraph_node_redundancy():
    import networkx as nx

    # One-way directed K_{2,2}: both top nodes share neighbors 2 and 3.
    DG = nx.DiGraph([(0, 2), (0, 3), (1, 2), (1, 3)])
    assert node_redundancy(DG, [0, 1]) == {0: 1.0, 1: 1.0}
    assert node_redundancy(DG.subgraph([0, 1, 2, 3]), [0, 1]) == {0: 1.0, 1: 1.0}

    # Partial overlap: only {a, b} shares another predecessor (1).
    DG_partial = nx.DiGraph(
        [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (2, "c")]
    )
    assert node_redundancy(DG_partial, [0]) == {0: pytest.approx(1 / 3)}

    # Reversed edges from neighbors to node 1 do not form (1, u), (1, w) in E.
    DG_wrong_dir = nx.DiGraph([(0, 2), (0, 3), (2, 1), (3, 1)])
    assert node_redundancy(DG_wrong_dir, [0]) == {0: 0.0}

    # Bidirectional DiGraph matches undirected redundancy exactly.
    G = cycle_graph(6)
    G.add_edge(0, 3)
    assert node_redundancy(G.to_directed()) == node_redundancy(G)

    # MultiGraph and MultiDiGraph with parallel edges.
    MG = nx.MultiGraph([(0, 2), (0, 2), (0, 3), (1, 2), (1, 3)])
    assert node_redundancy(MG) == {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}

    MDG = nx.MultiDiGraph([(0, 2), (0, 2), (0, 3), (1, 2), (1, 3)])
    assert node_redundancy(MDG, [0, 1]) == {0: 1.0, 1: 1.0}

    # Parallel edges to a single neighbor still have fewer than 2 distinct neighbors.
    MDG_one_nbr = nx.MultiDiGraph([(0, 2), (0, 2), (1, 2)])
    with pytest.raises(NetworkXError):
        node_redundancy(MDG_one_nbr, [0])
