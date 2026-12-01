import pytest

import networkx as nx


@pytest.mark.parametrize("n", range(1, 6))
def test_chordal_graph_clique_ignores_selfloops(n):
    """The one and only chordal graph clique of a complete graph K_n is the
    set of n nodes. Ensure this is the case even when self-loops are present."""
    G = nx.complete_graph(n)
    assert list(nx.chordal_graph_cliques(G)) == [frozenset(G)]
    G.add_edge(0, 0)
    assert list(nx.chordal_graph_cliques(G)) == [frozenset(G)]
    for u in G:
        G.add_edge(u, u)
    assert list(nx.chordal_graph_cliques(G)) == [frozenset(G)]


@pytest.mark.parametrize("n", [4, 5, 6])
def test_chordal_graph_cliques_rejects_chordless_cycles(n):
    G = nx.cycle_graph(n)
    with pytest.raises(nx.NetworkXError, match="Input graph is not chordal"):
        list(nx.chordal_graph_cliques(G))
    G.add_edge(n - 1, n - 1)
    with pytest.raises(nx.NetworkXError, match="Input graph is not chordal"):
        list(nx.chordal_graph_cliques(G))


@pytest.mark.parametrize("G", (nx.DiGraph(), nx.MultiGraph(), nx.MultiDiGraph()))
def test_chordal_graph_cliques_not_implemented(G):
    G.add_edges_from([(0, 1), (1, 2), (2, 0)])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.chordal_graph_cliques(G)


def test_chordal_graph_treewidth_empty_and_singleton():
    assert nx.chordal_graph_treewidth(nx.Graph()) == 0
    assert nx.chordal_graph_treewidth(nx.empty_graph(1)) == 0
    assert nx.chordal_graph_treewidth(nx.empty_graph(3)) == 0
    assert list(nx.chordal_graph_cliques(nx.Graph())) == []


@pytest.mark.parametrize(
    ("G", "expected"),
    (
        # Actual trees (so treewidth == 1)
        (nx.path_graph(5), 1),
        (nx.balanced_tree(2, 3), 1),
        (nx.star_graph(6), 1),
        # Graphs with maximal cliques
        (nx.cycle_graph(3), 2),
        (nx.barbell_graph(4, 6), 3),
        (nx.lollipop_graph(7, 2), 6),
    ),
)
def test_chordal_graph_treewidth(G, expected):
    assert nx.chordal_graph_treewidth(G) == expected


def test_chordal_graph_treewidth_highest_degree_node_not_in_clique():
    """chordal_graph_cliques often yields the largest clique first. In this
    example, the highest degree node (the center of the star) is *not*
    in the largest maximal clique and thus *isn't* yielded first.

    This test case fails if `max(nx.chordal_graph_cliques)` doesn't include
    `key=len`. See gh-8470."""
    G = nx.star_graph(10)
    G.add_edges_from(nx.complete_graph("abcde").edges)
    G.add_edge(5, "a")  # Connect a "spoke" on the star to the K5

    assert nx.chordal_graph_treewidth(G) == 4  # len(K5) - 1


class TestMCS:
    @classmethod
    def setup_class(cls):
        # simple graph
        connected_chordal_G = nx.Graph()
        connected_chordal_G.add_edges_from(
            [
                (1, 2),
                (1, 3),
                (2, 3),
                (2, 4),
                (3, 4),
                (3, 5),
                (3, 6),
                (4, 5),
                (4, 6),
                (5, 6),
            ]
        )
        cls.connected_chordal_G = connected_chordal_G

        chordal_G = nx.Graph()
        chordal_G.add_edges_from(
            [
                (1, 2),
                (1, 3),
                (2, 3),
                (2, 4),
                (3, 4),
                (3, 5),
                (3, 6),
                (4, 5),
                (4, 6),
                (5, 6),
                (7, 8),
            ]
        )
        chordal_G.add_node(9)
        cls.chordal_G = chordal_G

        non_chordal_G = nx.Graph()
        non_chordal_G.add_edges_from([(1, 2), (1, 3), (2, 4), (2, 5), (3, 4), (3, 5)])
        cls.non_chordal_G = non_chordal_G

        cls.self_loop_G = nx.Graph([(1, 1)])

    @pytest.mark.parametrize("G", (nx.DiGraph(), nx.MultiGraph(), nx.MultiDiGraph()))
    def test_is_chordal_not_implemented(self, G):
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.is_chordal(G)

    def test_is_chordal(self):
        assert not nx.is_chordal(self.non_chordal_G)
        assert nx.is_chordal(self.chordal_G)
        assert nx.is_chordal(self.connected_chordal_G)
        assert nx.is_chordal(nx.Graph())
        assert nx.is_chordal(nx.complete_graph(3))
        assert nx.is_chordal(nx.cycle_graph(3))
        assert not nx.is_chordal(nx.cycle_graph(5))
        assert nx.is_chordal(self.self_loop_G)

    def test_induced_nodes(self):
        G = nx.generators.classic.path_graph(10)
        Induced_nodes = nx.find_induced_nodes(G, 1, 9, 2)
        assert Induced_nodes == {1, 2, 3, 4, 5, 6, 7, 8, 9}
        pytest.raises(
            nx.NetworkXTreewidthBoundExceeded, nx.find_induced_nodes, G, 1, 9, 1
        )
        Induced_nodes = nx.find_induced_nodes(self.chordal_G, 1, 6)
        assert Induced_nodes == {1, 2, 4, 6}
        pytest.raises(nx.NetworkXError, nx.find_induced_nodes, self.non_chordal_G, 1, 5)

    def test_find_induced_nodes_treewidth_bound_ignores_selfloops(self):
        # Self-loops must not inflate current_treewidth in _find_chordality_breaker.
        G = nx.path_graph(5)
        G.add_edge(2, 2)
        assert (
            nx.algorithms.chordal._find_chordality_breaker(G, treewidth_bound=1) == ()
        )
        assert nx.find_induced_nodes(G, 0, 1, treewidth_bound=1) == set()
        assert nx.find_induced_nodes(G, 0, 4, treewidth_bound=2) == {0, 1, 2, 3, 4}
        with pytest.raises(nx.NetworkXTreewidthBoundExceeded):
            nx.find_induced_nodes(G, 0, 4, treewidth_bound=1)

        # Self-loops on every node must give the same tight treewidth behavior.
        G_all = nx.path_graph(5)
        G_all.add_edges_from((u, u) for u in G_all)
        assert nx.find_induced_nodes(G_all, 0, 4, treewidth_bound=2) == {0, 1, 2, 3, 4}

    def test_find_induced_nodes_symmetry_connectivity_and_edge_cases(self):
        # 1. Previously omitted source node s when s did not appear in a breaker triplet.
        G_omit_s = nx.Graph()
        G_omit_s.add_nodes_from([3, 5, 0, 1, 4, 2])
        G_omit_s.add_edges_from(
            [
                (0, 1),
                (3, 0),
                (3, 1),
                (3, 2),
                (3, 5),
                (4, 2),
                (5, 1),
                (5, 2),
                (5, 4),
            ]
        )
        assert nx.is_chordal(G_omit_s)
        assert nx.find_induced_nodes(G_omit_s, 0, 2) == {0, 1, 5, 2}
        assert nx.find_induced_nodes(G_omit_s, 2, 0) == {0, 1, 5, 2}

        # 2. Previously returned a disconnected set when the unique neighbor u of s
        #    had len(induced_nodes & set(G[u])) > 2, and broke s <-> t symmetry.
        G_disc = nx.Graph([(0, 1), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)])
        assert nx.is_chordal(G_disc)
        assert nx.find_induced_nodes(G_disc, 0, 4) == {0, 1, 2, 3, 4}
        assert nx.find_induced_nodes(G_disc, 4, 0) == {0, 1, 2, 3, 4}

        # 3. Parallel chordless paths requiring multiple second-path nodes from g_s - g_t,
        #    plus a universal apex (common neighbor of s and t) that must be excluded.
        G_par = nx.Graph(
            [
                (0, 1),
                (0, 2),
                (1, 2),
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4),
                (3, 4),
                (3, 5),
                (4, 5),
            ]
        )
        assert nx.is_chordal(G_par)
        assert nx.find_induced_nodes(G_par, 0, 5) == {0, 1, 2, 3, 4, 5}
        assert nx.find_induced_nodes(G_par, 5, 0) == {0, 1, 2, 3, 4, 5}

        G_fan = G_par.copy()
        for u in range(6):
            G_fan.add_edge(99, u)
        assert nx.is_chordal(G_fan)
        assert nx.find_induced_nodes(G_fan, 0, 5) == {0, 1, 2, 3, 4, 5}
        assert nx.find_induced_nodes(G_fan, 5, 0) == {0, 1, 2, 3, 4, 5}

        # 4. Pendant triangle neighbor on (s, u) must NOT be added spuriously.
        G_tri = nx.Graph()
        G_tri.add_edges_from([(0, 9), (1, 9), (0, 1), (1, 2), (2, 3), (3, 4)])
        assert nx.is_chordal(G_tri)
        assert nx.find_induced_nodes(G_tri, 0, 4) == {0, 1, 2, 3, 4}
        assert nx.find_induced_nodes(G_tri, 4, 0) == {0, 1, 2, 3, 4}

        # 5. Edge cases: s == t, adjacent (s, t), disconnected s/t, self-loops, subgraph_view.
        assert nx.find_induced_nodes(G_disc, 0, 0) == set()
        assert nx.find_induced_nodes(G_disc, 0, 1) == set()
        assert nx.find_induced_nodes(self.chordal_G, 1, 7) == set()
        assert nx.find_induced_nodes(self.chordal_G, 1, 9) == set()

        G_loops = G_disc.copy()
        G_loops.add_edges_from([(0, 0), (1, 1), (4, 4)])
        assert nx.find_induced_nodes(G_loops, 0, 4) == {0, 1, 2, 3, 4}
        assert nx.find_induced_nodes(G_loops, 4, 0) == {0, 1, 2, 3, 4}

        view = nx.subgraph_view(G_fan, filter_node=lambda n: n != 99)
        assert nx.find_induced_nodes(view, 0, 5) == {0, 1, 2, 3, 4, 5}
        assert nx.find_induced_nodes(view, 5, 0) == {0, 1, 2, 3, 4, 5}

    def test_graph_treewidth(self):
        with pytest.raises(nx.NetworkXError, match="Input graph is not chordal"):
            nx.chordal_graph_treewidth(self.non_chordal_G)
        G = nx.complete_graph(5, create_using=nx.DiGraph)
        with pytest.raises(nx.NetworkXNotImplemented, match=".*directed"):
            nx.chordal_graph_treewidth(G)

    def test_chordal_find_cliques(self):
        cliques = {
            frozenset([9]),
            frozenset([7, 8]),
            frozenset([1, 2, 3]),
            frozenset([2, 3, 4]),
            frozenset([3, 4, 5, 6]),
        }
        assert set(nx.chordal_graph_cliques(self.chordal_G)) == cliques
        assert set(nx.chordal_graph_cliques(self.self_loop_G)) == {frozenset([1])}
        with pytest.raises(nx.NetworkXError, match="Input graph is not chordal"):
            set(nx.chordal_graph_cliques(self.non_chordal_G))

    def test_chordal_find_cliques_path(self):
        G = nx.path_graph(10)
        cliqueset = nx.chordal_graph_cliques(G)
        for u, v in G.edges():
            assert frozenset([u, v]) in cliqueset or frozenset([v, u]) in cliqueset

    def test_chordal_find_cliquesCC(self):
        cliques = {frozenset([1, 2, 3]), frozenset([2, 3, 4]), frozenset([3, 4, 5, 6])}
        cgc = nx.chordal_graph_cliques
        assert set(cgc(self.connected_chordal_G)) == cliques

    def test_complete_to_chordal_graph(self):
        fgrg = nx.fast_gnp_random_graph
        test_graphs = [
            nx.barbell_graph(6, 2),
            nx.cycle_graph(15),
            nx.wheel_graph(20),
            nx.grid_graph([10, 4]),
            nx.ladder_graph(15),
            nx.star_graph(5),
            nx.bull_graph(),
            fgrg(20, 0.3, seed=1),
        ]
        for G in test_graphs:
            H, a = nx.complete_to_chordal_graph(G)
            assert nx.is_chordal(H)
            assert len(a) == H.number_of_nodes()
            if nx.is_chordal(G):
                assert G.number_of_edges() == H.number_of_edges()
                assert set(a.values()) == {0}
            else:
                assert len(set(a.values())) == H.number_of_nodes()
