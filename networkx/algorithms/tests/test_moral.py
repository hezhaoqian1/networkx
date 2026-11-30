import networkx as nx
from networkx.algorithms.moral import moral_graph


def test_get_moral_graph():
    graph = nx.DiGraph()
    graph.add_nodes_from([1, 2, 3, 4, 5, 6, 7])
    graph.add_edges_from([(1, 2), (3, 2), (4, 1), (4, 5), (6, 5), (7, 5)])
    H = moral_graph(graph)
    assert not H.is_directed()
    assert H.has_edge(1, 3)
    assert H.has_edge(4, 6)
    assert H.has_edge(6, 7)
    assert H.has_edge(4, 7)
    assert not H.has_edge(1, 5)


def test_moral_graph_multidigraph_no_duplicate_married_edges():
    # Parents 1 and 2 are already adjacent via (1, 2)
    G = nx.MultiDiGraph([(1, 2), (1, 3), (2, 3)])
    H = moral_graph(G)
    assert not H.is_directed()
    assert H.number_of_edges(1, 2) == 1
    assert H.number_of_edges() == 3

    # Parents 1 and 2 share multiple children (3 and 4)
    G_multi_child = nx.MultiDiGraph([(1, 3), (2, 3), (1, 4), (2, 4)])
    H_multi_child = moral_graph(G_multi_child)
    assert H_multi_child.number_of_edges(1, 2) == 1
    assert H_multi_child.number_of_edges() == 5

    # Existing parallel edges are preserved, married edge added once
    G_parallel = nx.MultiDiGraph([(1, 3), (1, 3), (2, 3)])
    H_parallel = moral_graph(G_parallel)
    assert H_parallel.number_of_edges(1, 3) == 2
    assert H_parallel.number_of_edges(2, 3) == 1
    assert H_parallel.number_of_edges(1, 2) == 1
