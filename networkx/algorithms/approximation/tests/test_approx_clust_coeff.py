import pytest

import networkx as nx
from networkx.algorithms.approximation import average_clustering

# This approximation has to be exact in regular graphs
# with no triangles or with all possible triangles.


def test_petersen():
    # Actual coefficient is 0
    G = nx.petersen_graph()
    assert average_clustering(G, trials=len(G) // 2) == nx.average_clustering(G)


def test_petersen_seed():
    # Actual coefficient is 0
    G = nx.petersen_graph()
    assert average_clustering(G, trials=len(G) // 2, seed=1) == nx.average_clustering(G)


def test_tetrahedral():
    # Actual coefficient is 1
    G = nx.tetrahedral_graph()
    assert average_clustering(G, trials=len(G) // 2) == nx.average_clustering(G)


def test_dodecahedral():
    # Actual coefficient is 0
    G = nx.dodecahedral_graph()
    assert average_clustering(G, trials=len(G) // 2) == nx.average_clustering(G)


def test_empty():
    G = nx.empty_graph(5)
    assert average_clustering(G, trials=len(G) // 2) == 0


def test_complete():
    G = nx.complete_graph(5)
    assert average_clustering(G, trials=len(G) // 2) == 1
    G = nx.complete_graph(7)
    assert average_clustering(G, trials=len(G) // 2) == 1


def test_selfloops_ignored():
    G = nx.Graph([(0, 1), (0, 0), (1, 1)])
    assert average_clustering(G, trials=100, seed=1) == 0.0

    S = nx.star_graph(3)
    S.add_edge(0, 0)
    assert average_clustering(S, trials=100, seed=1) == 0.0

    K = nx.complete_graph(3)
    K.add_edges_from([(0, 0), (1, 1), (2, 2)])
    assert average_clustering(K, trials=50, seed=1) == 1.0


def test_null_graph():
    assert average_clustering(nx.Graph(), trials=10, seed=1) == 0.0


@pytest.mark.parametrize("trials", [0, -5])
def test_nonpositive_trials(trials):
    with pytest.raises(ValueError, match="trials"):
        average_clustering(nx.complete_graph(3), trials=trials)
