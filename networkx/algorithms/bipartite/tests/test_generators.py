import numbers
import sys

import pytest

import networkx as nx

from ..generators import (
    alternating_havel_hakimi_graph,
    complete_bipartite_graph,
    configuration_model,
    gnmk_random_graph,
    havel_hakimi_graph,
    preferential_attachment_graph,
    random_graph,
    reverse_havel_hakimi_graph,
)

"""
Generators - Bipartite
----------------------
"""


class TestGeneratorsBipartite:
    def test_complete_bipartite_graph(self):
        G = complete_bipartite_graph(0, 0)
        assert nx.is_isomorphic(G, nx.null_graph())

        for i in [1, 5]:
            G = complete_bipartite_graph(i, 0)
            assert nx.is_isomorphic(G, nx.empty_graph(i))
            G = complete_bipartite_graph(0, i)
            assert nx.is_isomorphic(G, nx.empty_graph(i))

        G = complete_bipartite_graph(2, 2)
        assert nx.is_isomorphic(G, nx.cycle_graph(4))

        G = complete_bipartite_graph(1, 5)
        assert nx.is_isomorphic(G, nx.star_graph(5))

        G = complete_bipartite_graph(5, 1)
        assert nx.is_isomorphic(G, nx.star_graph(5))

        # complete_bipartite_graph(m1,m2) is a connected graph with
        # m1+m2 nodes and  m1*m2 edges
        for m1, m2 in [(5, 11), (7, 3)]:
            G = complete_bipartite_graph(m1, m2)
            assert nx.number_of_nodes(G) == m1 + m2
            assert nx.number_of_edges(G) == m1 * m2

        with pytest.raises(nx.NetworkXError):
            complete_bipartite_graph(7, 3, create_using=nx.DiGraph)
        with pytest.raises(nx.NetworkXError):
            complete_bipartite_graph(7, 3, create_using=nx.MultiDiGraph)

        mG = complete_bipartite_graph(7, 3, create_using=nx.MultiGraph)
        assert mG.is_multigraph()
        assert sorted(mG.edges()) == sorted(G.edges())

        mG = complete_bipartite_graph(7, 3, create_using=nx.MultiGraph)
        assert mG.is_multigraph()
        assert sorted(mG.edges()) == sorted(G.edges())

        mG = complete_bipartite_graph(7, 3)  # default to Graph
        assert sorted(mG.edges()) == sorted(G.edges())
        assert not mG.is_multigraph()
        assert not mG.is_directed()

        # specify nodes rather than number of nodes
        for n1, n2 in [([1, 2], "ab"), (3, 2), (3, "ab"), ("ab", 3)]:
            G = complete_bipartite_graph(n1, n2)
            if isinstance(n1, numbers.Integral):
                if isinstance(n2, numbers.Integral):
                    n2 = range(n1, n1 + n2)
                n1 = range(n1)
            elif isinstance(n2, numbers.Integral):
                n2 = range(n2)
            edges = {(u, v) for u in n1 for v in n2}
            assert edges == set(G.edges)
            assert G.size() == len(edges)

        # raise when node sets are not distinct
        for n1, n2 in [([1, 2], 3), (3, [1, 2]), ("abc", "bcd")]:
            pytest.raises(nx.NetworkXError, complete_bipartite_graph, n1, n2)

    def test_configuration_model(self):
        aseq = []
        bseq = []
        G = configuration_model(aseq, bseq)
        assert len(G) == 0

        aseq = [0, 0]
        bseq = [0, 0]
        G = configuration_model(aseq, bseq)
        assert len(G) == 4
        assert G.number_of_edges() == 0

        aseq = [3, 3, 3, 3]
        bseq = [2, 2, 2, 2, 2]
        pytest.raises(nx.NetworkXError, configuration_model, aseq, bseq)

        aseq = [3, 3, 3, 3]
        bseq = [2, 2, 2, 2, 2, 2]
        G = configuration_model(aseq, bseq)
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        aseq = [2, 2, 2, 2, 2, 2]
        bseq = [3, 3, 3, 3]
        G = configuration_model(aseq, bseq)
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        aseq = [2, 2, 2, 1, 1, 1]
        bseq = [3, 3, 3]
        G = configuration_model(aseq, bseq)
        assert G.is_multigraph()
        assert not G.is_directed()
        assert sorted(d for n, d in G.degree()) == [1, 1, 1, 2, 2, 2, 3, 3, 3]

        GU = nx.projected_graph(nx.Graph(G), range(len(aseq)))
        assert GU.number_of_nodes() == 6

        GD = nx.projected_graph(nx.Graph(G), range(len(aseq), len(aseq) + len(bseq)))
        assert GD.number_of_nodes() == 3

        G = reverse_havel_hakimi_graph(aseq, bseq, create_using=nx.Graph)
        assert not G.is_multigraph()
        assert not G.is_directed()

        pytest.raises(
            nx.NetworkXError, configuration_model, aseq, bseq, create_using=nx.DiGraph()
        )
        pytest.raises(
            nx.NetworkXError, configuration_model, aseq, bseq, create_using=nx.DiGraph
        )
        pytest.raises(
            nx.NetworkXError,
            configuration_model,
            aseq,
            bseq,
            create_using=nx.MultiDiGraph,
        )

    def test_havel_hakimi_graph(self):
        aseq = []
        bseq = []
        G = havel_hakimi_graph(aseq, bseq)
        assert len(G) == 0

        aseq = [0, 0]
        bseq = [0, 0]
        G = havel_hakimi_graph(aseq, bseq)
        assert len(G) == 4
        assert G.number_of_edges() == 0

        aseq = [3, 3, 3, 3]
        bseq = [2, 2, 2, 2, 2]
        pytest.raises(nx.NetworkXError, havel_hakimi_graph, aseq, bseq)

        bseq = [2, 2, 2, 2, 2, 2]
        G = havel_hakimi_graph(aseq, bseq)
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        aseq = [2, 2, 2, 2, 2, 2]
        bseq = [3, 3, 3, 3]
        G = havel_hakimi_graph(aseq, bseq)
        assert G.is_multigraph()
        assert not G.is_directed()
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        GU = nx.projected_graph(nx.Graph(G), range(len(aseq)))
        assert GU.number_of_nodes() == 6

        GD = nx.projected_graph(nx.Graph(G), range(len(aseq), len(aseq) + len(bseq)))
        assert GD.number_of_nodes() == 4

        G = reverse_havel_hakimi_graph(aseq, bseq, create_using=nx.Graph)
        assert not G.is_multigraph()
        assert not G.is_directed()

        pytest.raises(
            nx.NetworkXError, havel_hakimi_graph, aseq, bseq, create_using=nx.DiGraph
        )
        pytest.raises(
            nx.NetworkXError, havel_hakimi_graph, aseq, bseq, create_using=nx.DiGraph
        )
        pytest.raises(
            nx.NetworkXError,
            havel_hakimi_graph,
            aseq,
            bseq,
            create_using=nx.MultiDiGraph,
        )

    def test_reverse_havel_hakimi_graph(self):
        aseq = []
        bseq = []
        G = reverse_havel_hakimi_graph(aseq, bseq)
        assert len(G) == 0

        aseq = [0, 0]
        bseq = [0, 0]
        G = reverse_havel_hakimi_graph(aseq, bseq)
        assert len(G) == 4
        assert G.number_of_edges() == 0

        aseq = [3, 3, 3, 3]
        bseq = [2, 2, 2, 2, 2]
        pytest.raises(nx.NetworkXError, reverse_havel_hakimi_graph, aseq, bseq)

        bseq = [2, 2, 2, 2, 2, 2]
        G = reverse_havel_hakimi_graph(aseq, bseq)
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        aseq = [2, 2, 2, 2, 2, 2]
        bseq = [3, 3, 3, 3]
        G = reverse_havel_hakimi_graph(aseq, bseq)
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        aseq = [2, 2, 2, 1, 1, 1]
        bseq = [3, 3, 3]
        G = reverse_havel_hakimi_graph(aseq, bseq)
        assert G.is_multigraph()
        assert not G.is_directed()
        assert sorted(d for n, d in G.degree()) == [1, 1, 1, 2, 2, 2, 3, 3, 3]

        GU = nx.projected_graph(nx.Graph(G), range(len(aseq)))
        assert GU.number_of_nodes() == 6

        GD = nx.projected_graph(nx.Graph(G), range(len(aseq), len(aseq) + len(bseq)))
        assert GD.number_of_nodes() == 3

        G = reverse_havel_hakimi_graph(aseq, bseq, create_using=nx.Graph)
        assert not G.is_multigraph()
        assert not G.is_directed()

        pytest.raises(
            nx.NetworkXError,
            reverse_havel_hakimi_graph,
            aseq,
            bseq,
            create_using=nx.DiGraph,
        )
        pytest.raises(
            nx.NetworkXError,
            reverse_havel_hakimi_graph,
            aseq,
            bseq,
            create_using=nx.DiGraph,
        )
        pytest.raises(
            nx.NetworkXError,
            reverse_havel_hakimi_graph,
            aseq,
            bseq,
            create_using=nx.MultiDiGraph,
        )

    def test_alternating_havel_hakimi_graph(self):
        aseq = []
        bseq = []
        G = alternating_havel_hakimi_graph(aseq, bseq)
        assert len(G) == 0

        aseq = [0, 0]
        bseq = [0, 0]
        G = alternating_havel_hakimi_graph(aseq, bseq)
        assert len(G) == 4
        assert G.number_of_edges() == 0

        aseq = [3, 3, 3, 3]
        bseq = [2, 2, 2, 2, 2]
        pytest.raises(nx.NetworkXError, alternating_havel_hakimi_graph, aseq, bseq)

        bseq = [2, 2, 2, 2, 2, 2]
        G = alternating_havel_hakimi_graph(aseq, bseq)
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        aseq = [2, 2, 2, 2, 2, 2]
        bseq = [3, 3, 3, 3]
        G = alternating_havel_hakimi_graph(aseq, bseq)
        assert sorted(d for n, d in G.degree()) == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3]

        aseq = [2, 2, 2, 1, 1, 1]
        bseq = [3, 3, 3]
        G = alternating_havel_hakimi_graph(aseq, bseq)
        assert G.is_multigraph()
        assert not G.is_directed()
        assert sorted(d for n, d in G.degree()) == [1, 1, 1, 2, 2, 2, 3, 3, 3]

        GU = nx.projected_graph(nx.Graph(G), range(len(aseq)))
        assert GU.number_of_nodes() == 6

        GD = nx.projected_graph(nx.Graph(G), range(len(aseq), len(aseq) + len(bseq)))
        assert GD.number_of_nodes() == 3

        G = reverse_havel_hakimi_graph(aseq, bseq, create_using=nx.Graph)
        assert not G.is_multigraph()
        assert not G.is_directed()

        pytest.raises(
            nx.NetworkXError,
            alternating_havel_hakimi_graph,
            aseq,
            bseq,
            create_using=nx.DiGraph,
        )
        pytest.raises(
            nx.NetworkXError,
            alternating_havel_hakimi_graph,
            aseq,
            bseq,
            create_using=nx.DiGraph,
        )
        pytest.raises(
            nx.NetworkXError,
            alternating_havel_hakimi_graph,
            aseq,
            bseq,
            create_using=nx.MultiDiGraph,
        )

    def test_preferential_attachment(self):
        aseq = [3, 2, 1, 1]
        G = preferential_attachment_graph(aseq, 0.5)
        assert G.is_multigraph()
        assert not G.is_directed()

        G = preferential_attachment_graph(aseq, 0.5, create_using=nx.Graph)
        assert not G.is_multigraph()
        assert not G.is_directed()

        pytest.raises(
            nx.NetworkXError,
            preferential_attachment_graph,
            aseq,
            0.5,
            create_using=nx.DiGraph(),
        )
        pytest.raises(
            nx.NetworkXError,
            preferential_attachment_graph,
            aseq,
            0.5,
            create_using=nx.DiGraph(),
        )
        pytest.raises(
            nx.NetworkXError,
            preferential_attachment_graph,
            aseq,
            0.5,
            create_using=nx.DiGraph(),
        )

    def test_random_graph(self):
        n = 10
        m = 20
        G = random_graph(n, m, 0.9)
        assert len(G) == 30
        assert nx.is_bipartite(G)
        X, Y = nx.algorithms.bipartite.sets(G)
        assert set(range(n)) == X
        assert set(range(n, n + m)) == Y

    def test_random_digraph(self):
        n = 10
        m = 20
        G = random_graph(n, m, 0.9, directed=True)
        assert len(G) == 30
        assert nx.is_bipartite(G)
        X, Y = nx.algorithms.bipartite.sets(G)
        assert set(range(n)) == X
        assert set(range(n, n + m)) == Y

    def test_gnmk_random_graph(self):
        n = 10
        m = 20
        edges = 100
        # set seed because sometimes it is not connected
        # which raises an error in bipartite.sets(G) below.
        G = gnmk_random_graph(n, m, edges, seed=1234)
        assert len(G) == n + m
        assert nx.is_bipartite(G)
        X, Y = nx.algorithms.bipartite.sets(G)
        assert set(range(n)) == X
        assert set(range(n, n + m)) == Y
        assert edges == len(list(G.edges()))

    def test_gnmk_random_graph_complete(self):
        n = 10
        m = 20
        edges = 200
        G = gnmk_random_graph(n, m, edges)
        assert len(G) == n + m
        assert nx.is_bipartite(G)
        X, Y = nx.algorithms.bipartite.sets(G)
        assert set(range(n)) == X
        assert set(range(n, n + m)) == Y
        assert edges == len(list(G.edges()))

    @pytest.mark.parametrize("n", (4, range(4), {0, 1, 2, 3}))
    @pytest.mark.parametrize("m", (range(4, 7), {4, 5, 6}))
    def test_complete_bipartite_graph_str(self, n, m):
        """Ensure G.name is consistent for all inputs accepted by nodes_or_number.
        See gh-7396"""
        G = nx.complete_bipartite_graph(n, m)
        ans = "Graph named 'complete_bipartite_graph(4, 3)' with 7 nodes and 12 edges"
        assert str(G) == ans

    def test_random_graph_p_one(self):
        G_dir = random_graph(3, 4, 1.0, directed=True)
        assert G_dir.is_directed()
        assert len(G_dir) == 7
        assert G_dir.number_of_edges() == 24
        assert G_dir.name == "fast_gnp_random_graph(3,4,1.0)"
        assert all(G_dir.nodes[u]["bipartite"] == 0 for u in range(3))
        assert all(G_dir.nodes[v]["bipartite"] == 1 for v in range(3, 7))
        expected_dir = {(u, 3 + v) for u in range(3) for v in range(4)} | {
            (3 + v, u) for u in range(3) for v in range(4)
        }
        assert set(G_dir.edges()) == expected_dir

        G_undir = random_graph(3, 4, 1.0, directed=False)
        assert not G_undir.is_directed()
        assert len(G_undir) == 7
        assert G_undir.number_of_edges() == 12
        assert G_undir.name == "fast_gnp_random_graph(3,4,1.0)"
        assert all(G_undir.nodes[u]["bipartite"] == 0 for u in range(3))
        assert all(G_undir.nodes[v]["bipartite"] == 1 for v in range(3, 7))

    @pytest.mark.parametrize(
        "n,m,k,expected_edges",
        [
            (1, 5, 3, 3),
            (5, 1, 3, 3),
            (1, 5, 5, 5),
            (1, 5, 10, 5),
            (0, 5, 3, 0),
            (5, 0, 3, 0),
            (3, 4, 0, 0),
            (3, 4, -2, 0),
        ],
    )
    def test_gnmk_random_graph_boundary_sizes(self, n, m, k, expected_edges):
        G = gnmk_random_graph(n, m, k, seed=1)
        assert not G.is_directed()
        assert len(G) == n + m
        assert G.number_of_edges() == expected_edges
        assert nx.is_bipartite(G)

    def test_gnmk_random_graph_directed(self):
        G_full = gnmk_random_graph(3, 4, 12, seed=1, directed=True)
        assert G_full.is_directed()
        assert len(G_full) == 7
        assert G_full.number_of_edges() == 12
        assert G_full.name == "bipartite_gnm_random_graph(3,4,12)"
        assert all(G_full.nodes[u]["bipartite"] == 0 for u in range(3))
        assert all(G_full.nodes[v]["bipartite"] == 1 for v in range(3, 7))
        assert set(G_full.edges()) == {(u, 3 + v) for u in range(3) for v in range(4)}

        G_over = gnmk_random_graph(3, 4, 20, seed=1, directed=True)
        assert G_over.is_directed()
        assert G_over.number_of_edges() == 12
        assert set(G_over.edges()) == set(G_full.edges())

        G_n1 = gnmk_random_graph(1, 5, 3, seed=1, directed=True)
        assert G_n1.is_directed()
        assert G_n1.number_of_edges() == 3
        assert all(u == 0 and 1 <= v <= 5 for u, v in G_n1.edges())

        G_empty = gnmk_random_graph(0, 3, 0, seed=1, directed=True)
        assert G_empty.is_directed()
        assert len(G_empty) == 3
        assert G_empty.number_of_edges() == 0

    @pytest.mark.parametrize(
        "builder",
        [
            havel_hakimi_graph,
            reverse_havel_hakimi_graph,
            alternating_havel_hakimi_graph,
        ],
    )
    @pytest.mark.parametrize(
        "aseq,bseq",
        [([-1, 2], [1]), ([1], [-1, 2]), ([-1, 1], [0]), ([-1], [-1])],
    )
    def test_havel_hakimi_negative_degrees_raises(self, builder, aseq, bseq):
        with pytest.raises(nx.NetworkXError):
            builder(aseq, bseq)

    @pytest.mark.parametrize(
        "builder",
        [
            havel_hakimi_graph,
            reverse_havel_hakimi_graph,
            alternating_havel_hakimi_graph,
        ],
    )
    @pytest.mark.parametrize(
        "aseq,bseq",
        [
            ([1, 1], [0, 2]),
            ([2], [0, 1, 1]),
            ([0, 2], [0, 1, 1]),
            ([3, 1], [2, 2]),
            ([2], [2]),
            ([3], [1, 2]),
            ([5], [2, 3]),
            ([4, 2, 0], [0, 3, 3]),
        ],
    )
    def test_havel_hakimi_zero_degrees_and_high_multiplicity(self, builder, aseq, bseq):
        G = builder(aseq, bseq)
        expected = dict(enumerate(aseq + bseq))
        assert dict(G.degree()) == expected
        assert nx.is_bipartite(G)

    def test_reverse_havel_hakimi_single_sort_and_unbalanced_multipass(self):
        # reverse_havel_hakimi_graph decrements only a sorted prefix of bstubs,
        # so bstubs remains sorted without re-sorting inside the inner loop.
        aseq = [1] * 200
        bseq = [10] * 20
        sort_calls = 0
        old_profile = sys.getprofile()

        def count_list_sorts(frame, event, arg):
            nonlocal sort_calls
            if (
                event == "c_call"
                and getattr(arg, "__name__", None) == "sort"
                and isinstance(getattr(arg, "__self__", None), list)
            ):
                sort_calls += 1

        sys.setprofile(count_list_sorts)
        try:
            G = reverse_havel_hakimi_graph(aseq, bseq)
        finally:
            sys.setprofile(old_profile)

        assert sort_calls == 2
        assert dict(G.degree()) == dict(enumerate(aseq + bseq))
        assert nx.is_bipartite(G)

        # Unbalanced multi-pass and zero-degree sequences realize exact degrees.
        for a, b in [
            ([7, 5, 3, 0, 1], [0, 4, 6, 6]),
            ([9, 0, 4, 2], [3, 0, 5, 7]),
            ([1] * (500 * 20), [20] * 500),
        ]:
            G_u = reverse_havel_hakimi_graph(a, b)
            assert dict(G_u.degree()) == dict(enumerate(a + b))
            assert nx.is_bipartite(G_u)
