import pytest

import networkx as nx
from networkx.algorithms import approximation as approx


def test_global_node_connectivity():
    # Figure 1 chapter on Connectivity
    G = nx.Graph()
    G.add_edges_from(
        [
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (2, 3),
            (2, 6),
            (3, 4),
            (3, 6),
            (4, 6),
            (4, 7),
            (5, 7),
            (6, 8),
            (6, 9),
            (7, 8),
            (7, 10),
            (8, 11),
            (9, 10),
            (9, 11),
            (10, 11),
        ]
    )
    assert 2 == approx.local_node_connectivity(G, 1, 11)
    assert 2 == approx.node_connectivity(G)
    assert 2 == approx.node_connectivity(G, 1, 11)


def test_white_harary1():
    # Figure 1b white and harary (2001)
    # A graph with high adhesion (edge connectivity) and low cohesion
    # (node connectivity)
    G = nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))
    G.remove_node(7)
    for i in range(4, 7):
        G.add_edge(0, i)
    G = nx.disjoint_union(G, nx.complete_graph(4))
    G.remove_node(G.order() - 1)
    for i in range(7, 10):
        G.add_edge(0, i)
    assert 1 == approx.node_connectivity(G)


def test_complete_graphs():
    for n in range(5, 25, 5):
        G = nx.complete_graph(n)
        assert n - 1 == approx.node_connectivity(G)
        assert n - 1 == approx.node_connectivity(G, 0, 3)


def test_empty_graphs():
    for k in range(5, 25, 5):
        G = nx.empty_graph(k)
        assert 0 == approx.node_connectivity(G)
        assert 0 == approx.node_connectivity(G, 0, 3)


def test_petersen():
    G = nx.petersen_graph()
    assert 3 == approx.node_connectivity(G)
    assert 3 == approx.node_connectivity(G, 0, 5)


# Approximation fails with tutte graph
# def test_tutte():
#    G = nx.tutte_graph()
#    assert_equal(3, approx.node_connectivity(G))


def test_dodecahedral():
    G = nx.dodecahedral_graph()
    assert 3 == approx.node_connectivity(G)
    assert 3 == approx.node_connectivity(G, 0, 5)


def test_octahedral():
    G = nx.octahedral_graph()
    assert 4 == approx.node_connectivity(G)
    assert 4 == approx.node_connectivity(G, 0, 5)


# Approximation can fail with icosahedral graph depending
# on iteration order.
# def test_icosahedral():
#    G=nx.icosahedral_graph()
#    assert_equal(5, approx.node_connectivity(G))
#    assert_equal(5, approx.node_connectivity(G, 0, 5))


def test_only_source():
    G = nx.complete_graph(5)
    pytest.raises(nx.NetworkXError, approx.node_connectivity, G, s=0)


def test_only_target():
    G = nx.complete_graph(5)
    pytest.raises(nx.NetworkXError, approx.node_connectivity, G, t=0)


def test_missing_source():
    G = nx.path_graph(4)
    pytest.raises(nx.NetworkXError, approx.node_connectivity, G, 10, 1)


def test_missing_target():
    G = nx.path_graph(4)
    pytest.raises(nx.NetworkXError, approx.node_connectivity, G, 1, 10)


def test_source_equals_target():
    G = nx.complete_graph(5)
    pytest.raises(nx.NetworkXError, approx.local_node_connectivity, G, 0, 0)


def test_directed_node_connectivity():
    G = nx.cycle_graph(10, create_using=nx.DiGraph())  # only one direction
    D = nx.cycle_graph(10).to_directed()  # 2 reciprocal edges
    assert 1 == approx.node_connectivity(G)
    assert 1 == approx.node_connectivity(G, 1, 4)
    assert 2 == approx.node_connectivity(D)
    assert 2 == approx.node_connectivity(D, 1, 4)


def test_directed_complete_node_connectivity():
    G = nx.complete_graph(5, create_using=nx.DiGraph)
    assert approx.node_connectivity(G) == 4


def test_directed_weakly_connected_sink_or_source():
    # Sink node 2 has in-degree 2, out-degree 0, and its neighbors {0, 1}
    # are mutually adjacent; raw G.degree(2) == 2 previously masked K == 0.
    sink_graph = nx.DiGraph([(0, 1), (1, 0), (0, 2), (1, 2)])
    assert approx.node_connectivity(sink_graph) == 0

    source_graph = nx.DiGraph([(0, 1), (1, 0), (2, 0), (2, 1)])
    assert approx.node_connectivity(source_graph) == 0


def test_directed_asymmetric_strongly_connected():
    # Two bidirectional K_3 cliques joined by 2 forward edges (1->3, 2->4)
    # and only 1 return edge (5->1). Every node has min(in_deg, out_deg) >= 2,
    # node 0 has local connectivity 2 to {3, 4, 5}, but only 1 from {3, 4, 5}.
    G = nx.DiGraph()
    G.add_edges_from(nx.complete_graph(3, create_using=nx.DiGraph).edges())
    G.add_edges_from(
        (u + 3, v + 3) for u, v in nx.complete_graph(3, create_using=nx.DiGraph).edges()
    )
    G.add_edges_from([(1, 3), (2, 4), (5, 1)])
    assert nx.node_connectivity(G) == 1
    assert approx.node_connectivity(G) == 1


def test_node_connectivity_selfloops():
    G = nx.complete_graph(3)
    G.add_edges_from([(u, u) for u in G])
    assert approx.node_connectivity(G) == 2

    D = nx.complete_graph(3, create_using=nx.DiGraph)
    D.add_edges_from([(u, u) for u in D])
    assert approx.node_connectivity(D) == 2

    S = nx.Graph([(0, 0)])
    assert approx.node_connectivity(S) == 0


def test_node_connectivity_multigraph():
    MG = nx.MultiGraph([(0, 1), (0, 1), (0, 1)])
    assert approx.node_connectivity(MG) == 1

    MD = nx.MultiDiGraph([(0, 1), (0, 1), (1, 0), (1, 0)])
    assert approx.node_connectivity(MD) == 1

    MG_k3 = nx.MultiGraph(nx.complete_graph(3))
    MG_k3.add_edges_from([(0, 1), (1, 2), (0, 0)])
    assert approx.node_connectivity(MG_k3) == 2


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_node_connectivity_lower_bound_random(graph_cls):
    import random

    rng = random.Random(42)
    directed = graph_cls.is_directed(graph_cls())
    multigraph = graph_cls.is_multigraph(graph_cls())
    for seed in range(25):
        base = nx.gnp_random_graph(8, 0.4, seed=seed, directed=directed)
        G = graph_cls(base)
        # Inject self-loops and parallel edges to exercise degree/neighbor handling
        for u in G:
            if rng.random() < 0.3:
                G.add_edge(u, u)
        if multigraph:
            for u, v in list(G.edges()):
                if rng.random() < 0.4:
                    G.add_edge(u, v)
        approx_k = approx.node_connectivity(G)
        exact_k = nx.node_connectivity(G)
        assert 0 <= approx_k <= exact_k


class TestAllPairsNodeConnectivityApprox:
    @classmethod
    def setup_class(cls):
        cls.path = nx.path_graph(7)
        cls.directed_path = nx.path_graph(7, create_using=nx.DiGraph())
        cls.cycle = nx.cycle_graph(7)
        cls.directed_cycle = nx.cycle_graph(7, create_using=nx.DiGraph())
        cls.gnp = nx.gnp_random_graph(30, 0.1)
        cls.directed_gnp = nx.gnp_random_graph(30, 0.1, directed=True)
        cls.K20 = nx.complete_graph(20)
        cls.K10 = nx.complete_graph(10)
        cls.K5 = nx.complete_graph(5)
        cls.G_list = [
            cls.path,
            cls.directed_path,
            cls.cycle,
            cls.directed_cycle,
            cls.gnp,
            cls.directed_gnp,
            cls.K10,
            cls.K5,
            cls.K20,
        ]

    def test_cycles(self):
        K_undir = approx.all_pairs_node_connectivity(self.cycle)
        for source in K_undir:
            for target, k in K_undir[source].items():
                assert k == 2
        K_dir = approx.all_pairs_node_connectivity(self.directed_cycle)
        for source in K_dir:
            for target, k in K_dir[source].items():
                assert k == 1

    def test_complete(self):
        for G in [self.K10, self.K5, self.K20]:
            K = approx.all_pairs_node_connectivity(G)
            for source in K:
                for target, k in K[source].items():
                    assert k == len(G) - 1

    def test_paths(self):
        K_undir = approx.all_pairs_node_connectivity(self.path)
        for source in K_undir:
            for target, k in K_undir[source].items():
                assert k == 1
        K_dir = approx.all_pairs_node_connectivity(self.directed_path)
        for source in K_dir:
            for target, k in K_dir[source].items():
                if source < target:
                    assert k == 1
                else:
                    assert k == 0

    def test_cutoff(self):
        for G in [self.K10, self.K5, self.K20]:
            for mp in [2, 3, 4]:
                paths = approx.all_pairs_node_connectivity(G, cutoff=mp)
                for source in paths:
                    for target, K in paths[source].items():
                        assert K == mp

    def test_all_pairs_connectivity_nbunch(self):
        G = nx.complete_graph(5)
        nbunch = [0, 2, 3]
        C = approx.all_pairs_node_connectivity(G, nbunch=nbunch)
        assert len(C) == len(nbunch)


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_approx_all_pairs_node_connectivity_nbunch_edge_cases(graph_cls):
    G = graph_cls([(0, 1), (1, 2), (2, 3), (0, 2), (2, 0), (0, 0), (4, 5)])
    if G.is_multigraph():
        G.add_edges_from([(0, 1), (1, 2), (0, 0)])

    # Missing nodes only -> empty dict (must not fabricate keys)
    assert approx.all_pairs_node_connectivity(G, nbunch=[999]) == {}
    assert approx.all_pairs_node_connectivity(G, nbunch=[998, 999]) == {}
    assert approx.all_pairs_node_connectivity(G, nbunch=[]) == {}

    # Mixed present + missing + duplicate nodes (including single-pass iterator)
    expected_024 = approx.all_pairs_node_connectivity(G, nbunch=[0, 2, 4])
    assert approx.all_pairs_node_connectivity(G, nbunch=[0, 999, 2, 4]) == expected_024
    assert approx.all_pairs_node_connectivity(G, nbunch=[0, 0, 2, 2, 4]) == expected_024
    assert (
        approx.all_pairs_node_connectivity(G, nbunch=iter([0, 999, 2, 0, 4]))
        == expected_024
    )
    assert expected_024[0][4] == 0
    assert expected_024[4][0] == 0

    # Single node present in G (non-iterable int, plus string and tuple nodes)
    assert approx.all_pairs_node_connectivity(G, nbunch=0) == {0: {}}

    G_str = graph_cls([("ab", "cd")])
    assert approx.all_pairs_node_connectivity(G_str, nbunch="ab") == {"ab": {}}
    assert approx.all_pairs_node_connectivity(G_str, nbunch=["ab", "zz"]) == {"ab": {}}

    G_tup = graph_cls([((0, 0), (0, 1))])
    assert approx.all_pairs_node_connectivity(G_tup, nbunch=(0, 0)) == {(0, 0): {}}

    # Invalid scalar missing node or unhashable element in sequence -> NetworkXError
    with pytest.raises(nx.NetworkXError):
        approx.all_pairs_node_connectivity(G, nbunch=999)
    with pytest.raises(nx.NetworkXError):
        approx.all_pairs_node_connectivity(G, nbunch=[[0]])

    # Graph views: nodes excluded by the view must be ignored
    view = nx.restricted_view(G, [3, 4], [])
    assert approx.all_pairs_node_connectivity(view, nbunch=[3, 4]) == {}
    assert approx.all_pairs_node_connectivity(
        view, nbunch=[0, 2, 3, 4]
    ) == approx.all_pairs_node_connectivity(view, nbunch=[0, 2])
    sub = G.subgraph([0, 1, 2])
    assert approx.all_pairs_node_connectivity(
        sub, nbunch=[0, 2, 5]
    ) == approx.all_pairs_node_connectivity(sub, nbunch=[0, 2])
    if G.is_directed():
        rev = nx.reverse_view(G)
        assert approx.all_pairs_node_connectivity(
            rev, nbunch=[0, 3, 999]
        ) == approx.all_pairs_node_connectivity(rev, nbunch=[0, 3])
