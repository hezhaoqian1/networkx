import pytest

import networkx as nx


def test_2d_grid_graph():
    # FC article claims 2d grid graph of size n is (3,3)-connected
    # and (5,9)-connected, but I don't think it is (5,9)-connected
    G = nx.grid_2d_graph(8, 8, periodic=True)
    assert nx.is_kl_connected(G, 3, 3)
    assert not nx.is_kl_connected(G, 5, 9)
    (H, graphOK) = nx.kl_connected_subgraph(G, 5, 9, same_as_graph=True)
    assert not graphOK


def test_small_graph():
    G = nx.Graph()
    G.add_edge(1, 2)
    G.add_edge(1, 3)
    G.add_edge(2, 3)
    assert nx.is_kl_connected(G, 2, 2)
    H = nx.kl_connected_subgraph(G, 2, 2)
    (H, graphOK) = nx.kl_connected_subgraph(
        G, 2, 2, low_memory=True, same_as_graph=True
    )
    assert graphOK


def test_is_kl_connected_low_memory():
    G = nx.complete_graph(3)
    assert nx.is_kl_connected(G, 2, 2, low_memory=True)
    assert not nx.is_kl_connected(nx.cycle_graph(5), 2, 2, low_memory=True)
    grid = nx.grid_2d_graph(8, 8, periodic=True)
    assert nx.is_kl_connected(grid, 3, 3, low_memory=True)
    assert not nx.is_kl_connected(grid, 5, 9, low_memory=True)


@pytest.mark.parametrize("low_memory", [False, True])
def test_kl_connected_path_length_bound(low_memory):
    C100 = nx.cycle_graph(100)
    assert not nx.is_kl_connected(C100, k=2, l=2, low_memory=low_memory)
    H, graph_ok = nx.kl_connected_subgraph(
        C100, k=2, l=2, low_memory=low_memory, same_as_graph=True
    )
    assert not graph_ok
    assert H.number_of_edges() == 0

    C4 = nx.cycle_graph(4)
    assert nx.is_kl_connected(C4, k=3, l=2, low_memory=low_memory)
    assert not nx.is_kl_connected(C4, k=2, l=2, low_memory=low_memory)

    K3 = nx.complete_graph(3)
    assert not nx.is_kl_connected(K3, k=0, l=1, low_memory=low_memory)
    H0, ok0 = nx.kl_connected_subgraph(
        K3, k=0, l=1, low_memory=low_memory, same_as_graph=True
    )
    assert not ok0
    assert H0.number_of_edges() == 0
    assert nx.is_kl_connected(K3, k=0, l=0, low_memory=low_memory)


@pytest.mark.parametrize("low_memory", [False, True])
def test_kl_connected_subgraph_cascading_removal(low_memory):
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (1, 4)])
    H, graph_ok = nx.kl_connected_subgraph(
        G, k=2, l=3, low_memory=low_memory, same_as_graph=True
    )
    assert not graph_ok
    assert H.number_of_edges() == 0
    assert nx.is_kl_connected(H, k=2, l=3, low_memory=low_memory)


@pytest.mark.parametrize("low_memory", [False, True])
def test_kl_connected_self_loops(low_memory):
    G_loop = nx.Graph([(0, 0)])
    assert nx.is_kl_connected(G_loop, k=1, l=1, low_memory=low_memory)
    assert not nx.is_kl_connected(G_loop, k=1, l=2, low_memory=low_memory)
    assert not nx.is_kl_connected(G_loop, k=1, l=100, low_memory=low_memory)
    assert not nx.is_kl_connected(G_loop, k=0, l=1, low_memory=low_memory)
    H, graph_ok = nx.kl_connected_subgraph(
        G_loop, k=1, l=100, low_memory=low_memory, same_as_graph=True
    )
    assert not graph_ok
    assert H.number_of_edges() == 0

    # Undirected bridge edge cannot be traversed twice as 0-1-0
    G_lollipop = nx.Graph([(0, 0), (0, 1)])
    assert not nx.is_kl_connected(G_lollipop, k=5, l=2, low_memory=low_memory)

    # Self-loop plus triangle gives a second edge-disjoint path of length 3
    G_tri_loop = nx.Graph([(0, 0), (0, 1), (1, 2), (2, 0)])
    assert nx.is_kl_connected(G_tri_loop, k=3, l=2, low_memory=low_memory)
    assert not nx.is_kl_connected(G_tri_loop, k=2, l=2, low_memory=low_memory)
    assert not nx.is_kl_connected(G_tri_loop, k=3, l=3, low_memory=low_memory)


@pytest.mark.parametrize("low_memory", [False, True])
def test_kl_connected_frozen_graph(low_memory):
    G = nx.freeze(nx.complete_graph(3))
    assert nx.is_kl_connected(G, k=2, l=2, low_memory=low_memory)
    H, graph_ok = nx.kl_connected_subgraph(
        G, k=2, l=2, low_memory=low_memory, same_as_graph=True
    )
    assert graph_ok
    assert set(H.edges()) == set(G.edges())
