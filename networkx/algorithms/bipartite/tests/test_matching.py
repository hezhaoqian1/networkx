"""Unit tests for the :mod:`networkx.algorithms.bipartite.matching` module."""

import itertools
from decimal import Decimal

import pytest

import networkx as nx
from networkx.algorithms.bipartite.matching import (
    eppstein_matching,
    hopcroft_karp_matching,
    maximum_matching,
    minimum_weight_full_matching,
    to_vertex_cover,
)


class TestMatching:
    """Tests for bipartite matching algorithms."""

    def setup_method(self):
        """Creates a bipartite graph for use in testing matching algorithms.

        The bipartite graph has a maximum cardinality matching that leaves
        vertex 1 and vertex 10 unmatched. The first six numbers are the left
        vertices and the next six numbers are the right vertices.

        """
        self.simple_graph = nx.complete_bipartite_graph(2, 3)
        self.simple_solution = {0: 2, 1: 3, 2: 0, 3: 1}

        edges = [(0, 7), (0, 8), (2, 6), (2, 9), (3, 8), (4, 8), (4, 9), (5, 11)]
        self.top_nodes = set(range(6))
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(12))
        self.graph.add_edges_from(edges)

        # Example bipartite graph from issue 2127
        G = nx.Graph()
        G.add_nodes_from(
            [
                (1, "C"),
                (1, "B"),
                (0, "G"),
                (1, "F"),
                (1, "E"),
                (0, "C"),
                (1, "D"),
                (1, "I"),
                (0, "A"),
                (0, "D"),
                (0, "F"),
                (0, "E"),
                (0, "H"),
                (1, "G"),
                (1, "A"),
                (0, "I"),
                (0, "B"),
                (1, "H"),
            ]
        )
        G.add_edge((1, "C"), (0, "A"))
        G.add_edge((1, "B"), (0, "A"))
        G.add_edge((0, "G"), (1, "I"))
        G.add_edge((0, "G"), (1, "H"))
        G.add_edge((1, "F"), (0, "A"))
        G.add_edge((1, "F"), (0, "C"))
        G.add_edge((1, "F"), (0, "E"))
        G.add_edge((1, "E"), (0, "A"))
        G.add_edge((1, "E"), (0, "C"))
        G.add_edge((0, "C"), (1, "D"))
        G.add_edge((0, "C"), (1, "I"))
        G.add_edge((0, "C"), (1, "G"))
        G.add_edge((0, "C"), (1, "H"))
        G.add_edge((1, "D"), (0, "A"))
        G.add_edge((1, "I"), (0, "A"))
        G.add_edge((1, "I"), (0, "E"))
        G.add_edge((0, "A"), (1, "G"))
        G.add_edge((0, "A"), (1, "H"))
        G.add_edge((0, "E"), (1, "G"))
        G.add_edge((0, "E"), (1, "H"))
        self.disconnected_graph = G

    def check_match(self, matching):
        """Asserts that the matching is what we expect from the bipartite graph
        constructed in the :meth:`setup` fixture.

        """
        # For the sake of brevity, rename `matching` to `M`.
        M = matching
        matched_vertices = frozenset(itertools.chain(*M.items()))
        # Assert that the maximum number of vertices (10) is matched.
        assert matched_vertices == frozenset(range(12)) - {1, 10}
        # Assert that no vertex appears in two edges, or in other words, that
        # the matching (u, v) and (v, u) both appear in the matching
        # dictionary.
        assert all(u == M[M[u]] for u in range(12) if u in M)

    def test_eppstein_matching(self):
        """Tests that David Eppstein's implementation of the Hopcroft--Karp
        algorithm produces a maximum cardinality matching.

        """
        self.check_match(eppstein_matching(self.graph, self.top_nodes))

    def test_hopcroft_karp_matching(self):
        """Tests that the Hopcroft--Karp algorithm produces a maximum
        cardinality matching in a bipartite graph.

        """
        self.check_match(hopcroft_karp_matching(self.graph, self.top_nodes))

    def test_to_vertex_cover(self):
        """Test for converting a maximum matching to a minimum vertex cover."""
        matching = maximum_matching(self.graph, self.top_nodes)
        vertex_cover = to_vertex_cover(self.graph, matching, self.top_nodes)

        # For this fixture graph, the minimum vertex cover has size 5.
        assert len(vertex_cover) == 5

        # Assert that the set is truly a vertex cover.
        assert all(
            u in vertex_cover or v in vertex_cover for u, v in self.graph.edges()
        )

        # Assert the expected vertices for this fixture (keep the test explicit).
        assert set(vertex_cover) == {0, 2, 3, 4, 5}

    def test_eppstein_matching_simple(self):
        match = eppstein_matching(self.simple_graph)
        assert match == self.simple_solution

    def test_hopcroft_karp_matching_simple(self):
        match = hopcroft_karp_matching(self.simple_graph)
        assert match == self.simple_solution

    def test_eppstein_matching_disconnected(self):
        with pytest.raises(nx.AmbiguousSolution):
            match = eppstein_matching(self.disconnected_graph)

    def test_hopcroft_karp_matching_disconnected(self):
        with pytest.raises(nx.AmbiguousSolution):
            match = hopcroft_karp_matching(self.disconnected_graph)

    def test_issue_2127(self):
        """Test from issue 2127"""
        # Build the example DAG
        G = nx.DiGraph()
        G.add_edge("A", "C")
        G.add_edge("A", "B")
        G.add_edge("C", "E")
        G.add_edge("C", "D")
        G.add_edge("E", "G")
        G.add_edge("E", "F")
        G.add_edge("G", "I")
        G.add_edge("G", "H")

        tc = nx.transitive_closure(G)
        btc = nx.Graph()

        # Create a bipartite graph based on the transitive closure of G
        for v in tc.nodes():
            btc.add_node((0, v))
            btc.add_node((1, v))

        for u, v in tc.edges():
            btc.add_edge((0, u), (1, v))

        top_nodes = {n for n in btc if n[0] == 0}
        matching = hopcroft_karp_matching(btc, top_nodes)
        vertex_cover = to_vertex_cover(btc, matching, top_nodes)
        independent_set = set(G) - {v for _, v in vertex_cover}
        assert {"B", "D", "F", "I", "H"} == independent_set

    def test_vertex_cover_issue_2384(self):
        G = nx.Graph([(0, 3), (1, 3), (1, 4), (2, 3)])
        matching = maximum_matching(G)
        vertex_cover = to_vertex_cover(G, matching)
        for u, v in G.edges():
            assert u in vertex_cover or v in vertex_cover

    def test_vertex_cover_issue_3306(self):
        G = nx.Graph()
        edges = [(0, 2), (1, 0), (1, 1), (1, 2), (2, 2)]
        G.add_edges_from([((i, "L"), (j, "R")) for i, j in edges])

        matching = maximum_matching(G)
        vertex_cover = to_vertex_cover(G, matching)
        for u, v in G.edges():
            assert u in vertex_cover or v in vertex_cover

    def test_unorderable_nodes(self):
        a = object()
        b = object()
        c = object()
        d = object()
        e = object()
        G = nx.Graph([(a, d), (b, d), (b, e), (c, d)])
        matching = maximum_matching(G)
        vertex_cover = to_vertex_cover(G, matching)
        for u, v in G.edges():
            assert u in vertex_cover or v in vertex_cover

    def test_matching_and_vertex_cover_directed_and_multigraph(self):
        top_nodes = {0, 1, 2}
        graphs = [
            nx.DiGraph([(3, 0), (3, 1), (4, 1), (3, 2)]),
            nx.MultiGraph([(0, 3), (0, 3), (1, 3), (1, 4), (2, 3)]),
            nx.MultiDiGraph([(3, 0), (0, 3), (3, 1), (4, 1), (3, 2), (3, 2)]),
        ]
        for G in graphs:
            for algo in (hopcroft_karp_matching, eppstein_matching):
                matching = algo(G, top_nodes)
                assert len(matching) == 4
                assert all(matching[matching[u]] == u for u in matching)
                assert all(
                    G.has_edge(u, v) or G.has_edge(v, u) for u, v in matching.items()
                )
                vc = to_vertex_cover(G, matching, top_nodes)
                assert len(vc) == 2
                assert all(u in vc or v in vc for u, v in G.edges())

    def test_matching_and_vertex_cover_invalid_and_empty(self):
        for cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            empty = cls()
            assert hopcroft_karp_matching(empty) == {}
            assert eppstein_matching(empty) == {}
            assert to_vertex_cover(empty, {}) == set()

            isolated = cls()
            isolated.add_node(0)
            assert hopcroft_karp_matching(isolated) == {}
            assert eppstein_matching(isolated) == {}
            assert to_vertex_cover(isolated, {}) == set()

        invalid_cases = [
            (nx.complete_graph(3), None),
            (nx.Graph([(0, 0), (0, 1)]), None),
            (nx.path_graph(4), [0, 1]),
            (nx.path_graph(4), [0, 2, 99]),
        ]
        for G, top in invalid_cases:
            with pytest.raises(nx.NetworkXError):
                hopcroft_karp_matching(G, top)
            with pytest.raises(nx.NetworkXError):
                eppstein_matching(G, top)
            with pytest.raises(nx.NetworkXError):
                to_vertex_cover(G, {}, top)

    def test_deep_augmenting_path_no_recursion_error(self):
        n = 1250
        G = nx.Graph()
        for i in range(n - 1):
            G.add_edge(i, 2000 + i)
            G.add_edge(i, 2000 + i + 1)
        G.add_edge(n - 1, 2000)
        top_nodes = range(n)

        for algo in (hopcroft_karp_matching, eppstein_matching):
            matching = algo(G, top_nodes)
            assert len(matching) == 2 * n
            assert all(
                matching[matching[u]] == u and G.has_edge(u, matching[u])
                for u in matching
            )

        G_odd = G.copy()
        G_odd.remove_node(2000 + n - 1)
        matching_odd = hopcroft_karp_matching(G_odd, top_nodes)
        assert len(matching_odd) == 2 * (n - 1)
        vc = to_vertex_cover(G_odd, matching_odd, top_nodes)
        assert len(vc) == n - 1
        assert all(u in vc or v in vc for u, v in G_odd.edges())


def test_eppstein_matching():
    """Test in accordance to issue #1927"""
    G = nx.Graph()
    G.add_nodes_from(["a", 2, 3, 4], bipartite=0)
    G.add_nodes_from([1, "b", "c"], bipartite=1)
    G.add_edges_from([("a", 1), ("a", "b"), (2, "b"), (2, "c"), (3, "c"), (4, 1)])
    matching = eppstein_matching(G)
    assert len(matching) == len(maximum_matching(G))
    assert all(x in set(matching.keys()) for x in set(matching.values()))


class TestMinimumWeightFullMatching:
    @classmethod
    def setup_class(cls):
        pytest.importorskip("scipy")

    def test_minimum_weight_full_matching_incomplete_graph(self):
        B = nx.Graph()
        B.add_nodes_from([1, 2], bipartite=0)
        B.add_nodes_from([3, 4], bipartite=1)
        B.add_edge(1, 4, weight=100)
        B.add_edge(2, 3, weight=100)
        B.add_edge(2, 4, weight=50)
        matching = minimum_weight_full_matching(B)
        assert matching == {1: 4, 2: 3, 4: 1, 3: 2}

    def test_minimum_weight_full_matching_with_no_full_matching(self):
        B = nx.Graph()
        B.add_nodes_from([1, 2, 3], bipartite=0)
        B.add_nodes_from([4, 5, 6], bipartite=1)
        B.add_edge(1, 4, weight=100)
        B.add_edge(2, 4, weight=100)
        B.add_edge(3, 4, weight=50)
        B.add_edge(3, 5, weight=50)
        B.add_edge(3, 6, weight=50)
        with pytest.raises(ValueError):
            minimum_weight_full_matching(B)

    def test_minimum_weight_full_matching_square(self):
        G = nx.complete_bipartite_graph(3, 3)
        G.add_edge(0, 3, weight=400)
        G.add_edge(0, 4, weight=150)
        G.add_edge(0, 5, weight=400)
        G.add_edge(1, 3, weight=400)
        G.add_edge(1, 4, weight=450)
        G.add_edge(1, 5, weight=600)
        G.add_edge(2, 3, weight=300)
        G.add_edge(2, 4, weight=225)
        G.add_edge(2, 5, weight=300)
        matching = minimum_weight_full_matching(G)
        assert matching == {0: 4, 1: 3, 2: 5, 4: 0, 3: 1, 5: 2}

    def test_minimum_weight_full_matching_smaller_left(self):
        G = nx.complete_bipartite_graph(3, 4)
        G.add_edge(0, 3, weight=400)
        G.add_edge(0, 4, weight=150)
        G.add_edge(0, 5, weight=400)
        G.add_edge(0, 6, weight=1)
        G.add_edge(1, 3, weight=400)
        G.add_edge(1, 4, weight=450)
        G.add_edge(1, 5, weight=600)
        G.add_edge(1, 6, weight=2)
        G.add_edge(2, 3, weight=300)
        G.add_edge(2, 4, weight=225)
        G.add_edge(2, 5, weight=290)
        G.add_edge(2, 6, weight=3)
        matching = minimum_weight_full_matching(G)
        assert matching == {0: 4, 1: 6, 2: 5, 4: 0, 5: 2, 6: 1}

    def test_minimum_weight_full_matching_smaller_top_nodes_right(self):
        G = nx.complete_bipartite_graph(3, 4)
        G.add_edge(0, 3, weight=400)
        G.add_edge(0, 4, weight=150)
        G.add_edge(0, 5, weight=400)
        G.add_edge(0, 6, weight=1)
        G.add_edge(1, 3, weight=400)
        G.add_edge(1, 4, weight=450)
        G.add_edge(1, 5, weight=600)
        G.add_edge(1, 6, weight=2)
        G.add_edge(2, 3, weight=300)
        G.add_edge(2, 4, weight=225)
        G.add_edge(2, 5, weight=290)
        G.add_edge(2, 6, weight=3)
        matching = minimum_weight_full_matching(G, top_nodes=[3, 4, 5, 6])
        assert matching == {0: 4, 1: 6, 2: 5, 4: 0, 5: 2, 6: 1}

    def test_minimum_weight_full_matching_smaller_right(self):
        G = nx.complete_bipartite_graph(4, 3)
        G.add_edge(0, 4, weight=400)
        G.add_edge(0, 5, weight=400)
        G.add_edge(0, 6, weight=300)
        G.add_edge(1, 4, weight=150)
        G.add_edge(1, 5, weight=450)
        G.add_edge(1, 6, weight=225)
        G.add_edge(2, 4, weight=400)
        G.add_edge(2, 5, weight=600)
        G.add_edge(2, 6, weight=290)
        G.add_edge(3, 4, weight=1)
        G.add_edge(3, 5, weight=2)
        G.add_edge(3, 6, weight=3)
        matching = minimum_weight_full_matching(G)
        assert matching == {1: 4, 2: 6, 3: 5, 4: 1, 5: 3, 6: 2}

    def test_minimum_weight_full_matching_negative_weights(self):
        G = nx.complete_bipartite_graph(2, 2)
        G.add_edge(0, 2, weight=-2)
        G.add_edge(0, 3, weight=0.2)
        G.add_edge(1, 2, weight=-2)
        G.add_edge(1, 3, weight=0.3)
        matching = minimum_weight_full_matching(G)
        assert matching == {0: 3, 1: 2, 2: 1, 3: 0}

    def test_minimum_weight_full_matching_different_weight_key(self):
        G = nx.complete_bipartite_graph(2, 2)
        G.add_edge(0, 2, mass=2)
        G.add_edge(0, 3, mass=0.2)
        G.add_edge(1, 2, mass=1)
        G.add_edge(1, 3, mass=2)
        matching = minimum_weight_full_matching(G, weight="mass")
        assert matching == {0: 3, 1: 2, 2: 1, 3: 0}

    def test_minimum_weight_full_matching_multigraph_min_weight_both_orders(self):
        expected = {0: 2, 1: 3, 2: 0, 3: 1}
        for pair in ((100, 1), (1, 100)):
            MG = nx.MultiGraph()
            MG.add_edge(0, 2, weight=pair[0])
            MG.add_edge(0, 2, weight=pair[1])
            MG.add_edge(0, 3, weight=10)
            MG.add_edge(1, 2, weight=10)
            MG.add_edge(1, 3, weight=pair[0])
            MG.add_edge(1, 3, weight=pair[1])
            assert minimum_weight_full_matching(MG, top_nodes=[0, 1]) == expected

            MD = nx.MultiDiGraph()
            MD.add_edge(0, 2, weight=pair[0])
            MD.add_edge(2, 0, weight=pair[1])
            MD.add_edge(0, 3, weight=10)
            MD.add_edge(1, 2, weight=10)
            MD.add_edge(1, 3, weight=pair[0])
            MD.add_edge(3, 1, weight=pair[1])
            assert minimum_weight_full_matching(MD, top_nodes=[0, 1]) == expected

    def test_minimum_weight_full_matching_digraph_reverse_and_bidirectional_edges(self):
        expected = {0: 2, 1: 3, 2: 0, 3: 1}

        D_rev = nx.DiGraph()
        D_rev.add_edge(2, 0, weight=5)
        D_rev.add_edge(3, 1, weight=5)
        assert minimum_weight_full_matching(D_rev, top_nodes=[0, 1]) == expected

        D_mix = nx.DiGraph()
        D_mix.add_edge(2, 0, weight=1)
        D_mix.add_edge(3, 1, weight=1)
        D_mix.add_edge(0, 3, weight=50)
        D_mix.add_edge(1, 2, weight=50)
        assert minimum_weight_full_matching(D_mix, top_nodes=[0, 1]) == expected

        D_bi = nx.DiGraph()
        D_bi.add_edge(0, 2, weight=100)
        D_bi.add_edge(2, 0, weight=1)
        D_bi.add_edge(0, 3, weight=10)
        D_bi.add_edge(1, 2, weight=10)
        D_bi.add_edge(1, 3, weight=100)
        D_bi.add_edge(3, 1, weight=1)
        assert minimum_weight_full_matching(D_bi, top_nodes=[0, 1]) == expected

    def test_minimum_weight_full_matching_weight_none_and_empty_or_one_sided(self):
        for cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            assert minimum_weight_full_matching(cls()) == {}

        single = nx.Graph()
        single.add_node(0)
        assert minimum_weight_full_matching(single) == {}

        one_sided = nx.Graph()
        one_sided.add_nodes_from([0, 1])
        assert minimum_weight_full_matching(one_sided, top_nodes=[0, 1]) == {}

        G = nx.Graph()
        G.add_edge(0, 2)
        G.add_edge(1, 3)
        G[0][2][None] = "not_a_number"
        G[1][3][None] = float("nan")
        assert minimum_weight_full_matching(G, top_nodes=[0, 1], weight=None) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

    def test_minimum_weight_full_matching_zero_numpy_and_bool_weights(self):
        import numpy as np

        G_zero = nx.Graph()
        G_zero.add_edge(0, 1, weight=0)
        assert minimum_weight_full_matching(G_zero) == {0: 1, 1: 0}

        G = nx.Graph()
        G.add_edge(0, 3, weight=0)
        G.add_edge(0, 4, weight=np.int64(2))
        G.add_edge(0, 5, weight=-3.5)
        G.add_edge(1, 3, weight=np.uint8(4))
        G.add_edge(1, 4, weight=np.bool_(False))
        G.add_edge(1, 5, weight=np.float32(10.0))
        G.add_edge(2, 4, weight=np.bool_(True))
        G.add_edge(2, 5, weight=Decimal("0.5"))
        assert minimum_weight_full_matching(G, top_nodes=[0, 1, 2]) == {
            0: 3,
            1: 4,
            2: 5,
            3: 0,
            4: 1,
            5: 2,
        }

        MG = nx.MultiGraph()
        MG.add_edge(0, 2, weight=np.int64(0))
        MG.add_edge(0, 2, weight=np.int64(10))
        MG.add_edge(0, 3, weight=np.int64(5))
        MG.add_edge(1, 2, weight=np.int64(5))
        MG.add_edge(1, 3, weight=np.bool_(False))
        MG.add_edge(1, 3, weight=np.int64(10))
        assert minimum_weight_full_matching(MG, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

    def test_minimum_weight_full_matching_invalid_weights(self):
        bad_weights = (
            float("nan"),
            Decimal("NaN"),
            Decimal("sNaN"),
            None,
            float("-inf"),
            10**400,
        )
        for bad_w in bad_weights:
            G = nx.Graph()
            G.add_edge(0, 2, weight=bad_w)
            G.add_edge(1, 3, weight=1.0)
            with pytest.raises(ValueError):
                minimum_weight_full_matching(G, top_nodes=[0, 1])

            for first_w, second_w in ((5.0, bad_w), (bad_w, 5.0)):
                MG = nx.MultiGraph()
                MG.add_edge(0, 2, weight=first_w)
                MG.add_edge(0, 2, weight=second_w)
                MG.add_edge(1, 3, weight=1.0)
                with pytest.raises(ValueError):
                    minimum_weight_full_matching(MG, top_nodes=[0, 1])

        G_inf_req = nx.Graph()
        G_inf_req.add_edge(0, 2, weight=float("inf"))
        with pytest.raises(ValueError):
            minimum_weight_full_matching(G_inf_req, top_nodes=[0])

        for first_w, second_w in ((float("inf"), 1.0), (1.0, float("inf"))):
            MG_inf = nx.MultiGraph()
            MG_inf.add_edge(0, 2, weight=first_w)
            MG_inf.add_edge(0, 2, weight=second_w)
            assert minimum_weight_full_matching(MG_inf, top_nodes=[0]) == {0: 2, 2: 0}

        G_inf_opt = nx.Graph()
        G_inf_opt.add_edge(0, 2, weight=1)
        G_inf_opt.add_edge(1, 3, weight=1)
        G_inf_opt.add_edge(0, 3, weight=float("inf"))
        G_inf_opt.add_edge(1, 2, weight=float("inf"))
        assert minimum_weight_full_matching(G_inf_opt, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

    def test_minimum_weight_full_matching_decimal_overflow_and_infinity(self):
        import decimal
        from fractions import Fraction

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            for bad_w in (
                Decimal("1e400"),
                Decimal("-1e400"),
                Fraction(10**400, 1),
                Fraction(-(10**400), 1),
            ):
                # Optional edge on K_{2,2} must still raise overflow ValueError.
                G_opt = nx.Graph()
                G_opt.add_edge(0, 2, weight=1)
                G_opt.add_edge(1, 3, weight=1)
                G_opt.add_edge(0, 3, weight=bad_w)
                G_opt.add_edge(1, 2, weight=1)
                with pytest.raises(ValueError, match="overflows float"):
                    minimum_weight_full_matching(G_opt, top_nodes=[0, 1])

                # Parallel edge on MultiGraph must not silently drop overflowing Decimal.
                for first_w, second_w in ((5.0, bad_w), (bad_w, 5.0)):
                    MG = nx.MultiGraph()
                    MG.add_edge(0, 2, weight=first_w)
                    MG.add_edge(0, 2, weight=second_w)
                    MG.add_edge(1, 3, weight=1.0)
                    with pytest.raises(ValueError, match="overflows float"):
                        minimum_weight_full_matching(MG, top_nodes=[0, 1])

            # Explicit Decimal('Infinity') preserves the float('inf') contract.
            G_inf_req = nx.Graph()
            G_inf_req.add_edge(0, 2, weight=Decimal("Infinity"))
            with pytest.raises(ValueError):
                minimum_weight_full_matching(G_inf_req, top_nodes=[0])

            for first_w, second_w in (
                (Decimal("Infinity"), Decimal("1.0")),
                (Decimal("1.0"), Decimal("Infinity")),
            ):
                MG_inf = nx.MultiGraph()
                MG_inf.add_edge(0, 2, weight=first_w)
                MG_inf.add_edge(0, 2, weight=second_w)
                assert minimum_weight_full_matching(MG_inf, top_nodes=[0]) == {
                    0: 2,
                    2: 0,
                }

            G_inf_opt = nx.Graph()
            G_inf_opt.add_edge(0, 2, weight=Decimal("1"))
            G_inf_opt.add_edge(1, 3, weight=Decimal("1"))
            G_inf_opt.add_edge(0, 3, weight=Decimal("Infinity"))
            G_inf_opt.add_edge(1, 2, weight=Decimal("Infinity"))
            assert minimum_weight_full_matching(G_inf_opt, top_nodes=[0, 1]) == {
                0: 2,
                1: 3,
                2: 0,
                3: 1,
            }

            G_neg_inf = nx.Graph()
            G_neg_inf.add_edge(0, 2, weight=Decimal("-Infinity"))
            with pytest.raises(ValueError):
                minimum_weight_full_matching(G_neg_inf, top_nodes=[0])

    def test_minimum_weight_full_matching_extreme_float_magnitudes(self):
        import decimal

        import numpy as np

        # Minimal reproducer: 1e308 + 1e308 overflows internal LSAP augmenting sum.
        G = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 3, {"weight": 2.5e307}),
                (2, 3, {"weight": 1e308}),
            ]
        )
        assert minimum_weight_full_matching(G, top_nodes=[0, 2]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
        }

        # Mixed-sign and negative extreme weights.
        G_mixed = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 3, {"weight": -1e308}),
                (2, 3, {"weight": 1e308}),
            ]
        )
        assert minimum_weight_full_matching(G_mixed, top_nodes=[0, 2]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
        }

        G_neg = nx.Graph(
            [
                (0, 1, {"weight": -1e308}),
                (0, 3, {"weight": -2.5e307}),
                (2, 3, {"weight": -1e308}),
            ]
        )
        assert minimum_weight_full_matching(G_neg, top_nodes=[0, 2]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
        }

        # 3x3 extreme chain.
        G_chain = nx.Graph(
            [
                (0, 3, {"weight": 1e308}),
                (0, 4, {"weight": 1e307}),
                (1, 4, {"weight": 1e308}),
                (1, 5, {"weight": 1e307}),
                (2, 5, {"weight": 1e308}),
            ]
        )
        assert minimum_weight_full_matching(G_chain, top_nodes=[0, 1, 2]) == {
            0: 3,
            1: 4,
            2: 5,
            3: 0,
            4: 1,
            5: 2,
        }

        # Subnormal float64 weights (5e-324) in both orientations.
        G_sub = nx.Graph(
            [
                (0, 2, {"weight": 5e-324}),
                (0, 3, {"weight": 1.5e-323}),
                (1, 2, {"weight": 5e-324}),
                (1, 3, {"weight": 1e-323}),
            ]
        )
        assert minimum_weight_full_matching(G_sub, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }
        assert minimum_weight_full_matching(G_sub, top_nodes=[2, 3]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

        # MultiGraph parallel 1e308 edges and DiGraph reverse extreme edges.
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, weight=1e308)
        MG.add_edge(0, 1, weight=1.5e308)
        MG.add_edge(0, 3, weight=2.5e307)
        MG.add_edge(0, 3, weight=1e308)
        MG.add_edge(2, 3, weight=1.5e308)
        MG.add_edge(2, 3, weight=1e308)
        assert minimum_weight_full_matching(MG, top_nodes=[0, 2]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
        }

        DG = nx.DiGraph()
        DG.add_edge(1, 0, weight=1e308)
        DG.add_edge(0, 3, weight=2.5e307)
        DG.add_edge(3, 2, weight=1e308)
        assert minimum_weight_full_matching(DG, top_nodes=[0, 2]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
        }

        # Disconnected components with extreme weights.
        G_disc = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 3, {"weight": 2.5e307}),
                (2, 3, {"weight": 1e308}),
                (4, 5, {"weight": 1e308}),
            ]
        )
        assert minimum_weight_full_matching(G_disc, top_nodes=[0, 2, 4]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
            4: 5,
            5: 4,
        }
        with pytest.raises(nx.AmbiguousSolution):
            minimum_weight_full_matching(G_disc)

        # Narrow NumPy float16/float32 extreme finite values must not overflow.
        G_f16 = nx.Graph(
            [
                (0, 1, {"weight": np.float16(65504.0)}),
                (0, 3, {"weight": np.float16(16384.0)}),
                (2, 3, {"weight": np.float16(65504.0)}),
            ]
        )
        assert minimum_weight_full_matching(G_f16, top_nodes=[0, 2]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
        }
        G_f32 = nx.Graph(
            [
                (0, 1, {"weight": np.float32(3.4e38)}),
                (0, 3, {"weight": np.float32(1.0e38)}),
                (2, 3, {"weight": np.float32(3.4e38)}),
            ]
        )
        assert minimum_weight_full_matching(G_f32, top_nodes=[0, 2]) == {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
        }

        # Decimal extreme finite weights under FloatOperation trap.
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            G_dec = nx.Graph(
                [
                    (0, 1, {"weight": Decimal("1e308")}),
                    (0, 3, {"weight": Decimal("2.5e307")}),
                    (2, 3, {"weight": Decimal("1e308")}),
                ]
            )
            assert minimum_weight_full_matching(G_dec, top_nodes=[0, 2]) == {
                0: 1,
                1: 0,
                2: 3,
                3: 2,
            }

        # Self-loops must still be rejected as non-bipartite.
        G_loop = G.copy()
        G_loop.add_edge(0, 0, weight=1e308)
        with pytest.raises(nx.NetworkXError):
            minimum_weight_full_matching(G_loop, top_nodes=[0, 2])

    def test_minimum_weight_full_matching_multiscale_absorption(self):
        # Row-aligned and column-aligned multi-scale weights (both top_nodes sides).
        G_row = nx.Graph(
            [
                (0, 2, {"weight": 1e18}),
                (0, 3, {"weight": 1e18}),
                (1, 2, {"weight": 50.0}),
                (1, 3, {"weight": 1.0}),
            ]
        )
        assert minimum_weight_full_matching(G_row, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }
        # Swapping top_nodes transposes the matrix to [[1e18, 50.0], [1e18, 1.0]].
        assert minimum_weight_full_matching(G_row, top_nodes=[2, 3]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

        G_col = nx.Graph(
            [
                (0, 2, {"weight": 1e18}),
                (0, 3, {"weight": 50.0}),
                (1, 2, {"weight": 1e18}),
                (1, 3, {"weight": 1.0}),
            ]
        )
        assert minimum_weight_full_matching(G_col, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

        # Catastrophic cancellation: exact optimal sum is 1.0 vs suboptimal 50.0.
        G_cancel = nx.Graph(
            [
                (0, 3, {"weight": 1e18}),
                (0, 4, {"weight": 1e18}),
                (0, 5, {"weight": 50.0}),
                (1, 3, {"weight": 1e18}),
                (1, 4, {"weight": 1e18}),
                (1, 5, {"weight": 1.0}),
                (2, 3, {"weight": -1e18}),
                (2, 4, {"weight": -1e18}),
                (2, 5, {"weight": 1e18}),
            ]
        )
        matching = minimum_weight_full_matching(G_cancel, top_nodes=[0, 1, 2])
        assert matching[1] == 5
        assert matching[5] == 1
        assert {matching[0], matching[2]} == {3, 4}

        # Rectangular 2x3 and 3x2 (including isolated node on the larger side).
        G_rect = nx.Graph(
            [
                (0, 2, {"weight": 1e18}),
                (0, 3, {"weight": 50.0}),
                (0, 4, {"weight": 1e18}),
                (1, 2, {"weight": 1e18}),
                (1, 3, {"weight": 1.0}),
                (1, 4, {"weight": 1e18}),
            ]
        )
        m_2x3 = minimum_weight_full_matching(G_rect, top_nodes=[0, 1])
        assert m_2x3[1] == 3 and m_2x3[0] in {2, 4}
        m_3x2 = minimum_weight_full_matching(G_rect, top_nodes=[2, 3, 4])
        assert m_3x2[1] == 3 and m_3x2[0] in {2, 4}

        G_iso = nx.Graph(
            [
                (0, 3, {"weight": 1e18}),
                (0, 4, {"weight": 50.0}),
                (1, 3, {"weight": 1e18}),
                (1, 4, {"weight": 1.0}),
            ]
        )
        G_iso.add_node(2)
        assert minimum_weight_full_matching(G_iso, top_nodes=[0, 1, 2]) == {
            0: 3,
            1: 4,
            3: 0,
            4: 1,
        }
        assert minimum_weight_full_matching(G_iso, top_nodes=[3, 4]) == {
            0: 3,
            1: 4,
            3: 0,
            4: 1,
        }

        # Extreme combined dynamic range: 1e308 alongside 5e-324 subnormals.
        G_extreme_mix = nx.Graph(
            [
                (0, 2, {"weight": 1e308}),
                (0, 3, {"weight": 5e-324}),
                (1, 2, {"weight": 1e308}),
                (1, 3, {"weight": 1e-323}),
            ]
        )
        assert minimum_weight_full_matching(G_extreme_mix, top_nodes=[0, 1]) == {
            0: 3,
            1: 2,
            2: 1,
            3: 0,
        }

        # Multi-scale infeasible graph must still raise ValueError.
        G_infeas = nx.Graph(
            [
                (0, 2, {"weight": 1e18}),
                (0, 3, {"weight": 1.0}),
            ]
        )
        G_infeas.add_node(1)
        with pytest.raises(ValueError):
            minimum_weight_full_matching(G_infeas, top_nodes=[0, 1])

        # MultiGraph and DiGraph with multi-scale weights.
        MG = nx.MultiGraph()
        MG.add_edge(0, 2, weight=1e18)
        MG.add_edge(0, 3, weight=50.0)
        MG.add_edge(0, 3, weight=1e18)
        MG.add_edge(1, 2, weight=1e18)
        MG.add_edge(1, 3, weight=100.0)
        MG.add_edge(1, 3, weight=1.0)
        assert minimum_weight_full_matching(MG, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

        DG = nx.DiGraph()
        DG.add_edge(2, 0, weight=1e18)
        DG.add_edge(0, 3, weight=50.0)
        DG.add_edge(1, 2, weight=1e18)
        DG.add_edge(3, 1, weight=1.0)
        assert minimum_weight_full_matching(DG, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

    def test_minimum_weight_full_matching_large_ints_and_shared_float_offsets(self):
        import numpy as np

        # Plain Python ints >= 2**53 (and negative / huge 10**30 / 64-bit NumPy ints).
        for base in (2**53, -(2**53) - 1, 10**30, -(10**30), 2**100):
            G = nx.Graph(
                [
                    (0, 2, {"weight": base}),
                    (0, 3, {"weight": base}),
                    (1, 2, {"weight": base}),
                    (1, 3, {"weight": base + 1}),
                ]
            )
            m = minimum_weight_full_matching(G, top_nodes=[0, 1])
            assert m == {0: 3, 1: 2, 3: 0, 2: 1}
            assert G[0][m[0]]["weight"] + G[1][m[1]]["weight"] == 2 * base

        # 64-bit NumPy signed/unsigned ints including INT64_MIN (no abs() overflow).
        G_i64 = nx.Graph(
            [
                (0, 2, {"weight": np.int64(-(2**63))}),
                (0, 3, {"weight": np.int64(-(2**63))}),
                (1, 2, {"weight": np.int64(-(2**63))}),
                (1, 3, {"weight": np.int64(-(2**63) + 1)}),
            ]
        )
        assert minimum_weight_full_matching(G_i64, top_nodes=[0, 1]) == {
            0: 3,
            1: 2,
            3: 0,
            2: 1,
        }
        G_u64 = nx.Graph(
            [
                (0, 2, {"weight": np.uint64(2**63)}),
                (0, 3, {"weight": np.uint64(2**63)}),
                (1, 2, {"weight": np.uint64(2**63)}),
                (1, 3, {"weight": np.uint64(2**63 + 1)}),
            ]
        )
        assert minimum_weight_full_matching(G_u64, top_nodes=[0, 1]) == {
            0: 3,
            1: 2,
            3: 0,
            2: 1,
        }

        # Non-shiftable large int spread (shifted values still exceed 2**53).
        G_spread = nx.Graph(
            [
                (0, 2, {"weight": 0}),
                (0, 3, {"weight": 10**30 + 1}),
                (1, 2, {"weight": 0}),
                (1, 3, {"weight": 10**30}),
            ]
        )
        assert minimum_weight_full_matching(G_spread, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

        # Mixed large int and fractional float weights.
        G_mix = nx.Graph(
            [
                (0, 2, {"weight": 2**53 + 1}),
                (0, 3, {"weight": 2**53 + 1}),
                (1, 2, {"weight": 0.5}),
                (1, 3, {"weight": 0.25}),
            ]
        )
        assert minimum_weight_full_matching(G_mix, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }
        G_mix2 = nx.Graph(
            [
                (0, 2, {"weight": 0.5}),
                (0, 3, {"weight": 2**53 + 1}),
                (1, 2, {"weight": 0.0}),
                (1, 3, {"weight": 2**53 + 1}),
            ]
        )
        assert minimum_weight_full_matching(G_mix2, top_nodes=[0, 1]) == {
            0: 3,
            1: 2,
            3: 0,
            2: 1,
        }

        # Parallel edges in MultiGraph differing by 1 above 2**53 in both orders.
        for pair in ((2**53 + 1, 2**53), (2**53, 2**53 + 1)):
            MG = nx.MultiGraph()
            MG.add_edge(0, 2, weight=2**53 + 1)
            MG.add_edge(0, 3, weight=2**53 + 1)
            MG.add_edge(1, 2, weight=pair[0])
            MG.add_edge(1, 2, weight=pair[1])
            MG.add_edge(1, 3, weight=2**53 + 1)
            assert minimum_weight_full_matching(MG, top_nodes=[0, 1]) == {
                0: 3,
                1: 2,
                3: 0,
                2: 1,
            }

        # Exact float64 weights sharing a large offset (positive and negative).
        off = [[0, 1, 0], [2, 3, 3], [0, 2, 3]]
        for base_f in (float(2**52), -float(2**52)):
            G_f = nx.Graph()
            for i in range(3):
                for j in range(3):
                    G_f.add_edge(i, 3 + j, weight=base_f + off[i][j])
            m_f = minimum_weight_full_matching(G_f, top_nodes=[0, 1, 2])
            assert sum(off[i][m_f[i] - 3] for i in range(3)) == 3

        # Non-uniform float64 offset where row_min == 0.0 cannot remove 2**52.
        base_f = float(2**52)
        G_nu = nx.Graph(
            [
                (0, 3, {"weight": 0.0}),
                (0, 4, {"weight": base_f + 1.0}),
                (0, 5, {"weight": base_f + 2.0}),
                (1, 3, {"weight": base_f + 2.0}),
                (1, 4, {"weight": base_f + 3.0}),
                (1, 5, {"weight": base_f + 3.0}),
                (2, 3, {"weight": base_f + 0.0}),
                (2, 4, {"weight": base_f + 2.0}),
                (2, 5, {"weight": base_f + 3.0}),
            ]
        )
        m_nu = minimum_weight_full_matching(G_nu, top_nodes=[0, 1, 2])
        assert m_nu == {0: 3, 1: 5, 2: 4, 3: 0, 5: 1, 4: 2}

        # Every row has 0.0 in col 0 (no row shift); rectangular 2x3 also skips col shift.
        G_nu_all = nx.Graph(
            [
                (0, 3, {"weight": 0.0}),
                (0, 4, {"weight": base_f + 1.0}),
                (0, 5, {"weight": base_f + 0.0}),
                (1, 3, {"weight": 0.0}),
                (1, 4, {"weight": base_f + 3.0}),
                (1, 5, {"weight": base_f + 3.0}),
                (2, 3, {"weight": 0.0}),
                (2, 4, {"weight": base_f + 2.0}),
                (2, 5, {"weight": base_f + 3.0}),
            ]
        )
        m_nu_all = minimum_weight_full_matching(G_nu_all, top_nodes=[0, 1, 2])
        assert m_nu_all == {0: 5, 1: 3, 2: 4, 5: 0, 3: 1, 4: 2}
        G_nu_rect = nx.Graph(
            [
                (0, 2, {"weight": 0.0}),
                (0, 3, {"weight": base_f + 1.0}),
                (0, 4, {"weight": base_f + 0.0}),
                (1, 2, {"weight": 0.0}),
                (1, 3, {"weight": base_f + 3.0}),
                (1, 4, {"weight": base_f + 1.0}),
            ]
        )
        assert minimum_weight_full_matching(G_nu_rect, top_nodes=[0, 1]) == {
            0: 4,
            1: 2,
            4: 0,
            2: 1,
        }
        assert minimum_weight_full_matching(G_nu_rect, top_nodes=[2, 3, 4]) == {
            0: 4,
            1: 2,
            4: 0,
            2: 1,
        }

        # Non-uniform float64 where subtracting negative row_min would absorb 0.25.
        G_absorb = nx.Graph(
            [
                (0, 2, {"weight": -0.25}),
                (0, 3, {"weight": base_f + 1.0}),
                (1, 2, {"weight": 0.0}),
                (1, 3, {"weight": base_f + 1.0}),
            ]
        )
        assert minimum_weight_full_matching(G_absorb, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

        # Rectangular 2x3 and 3x2 for both large int and shifted float64 weights.
        for base_r in (2**53, float(2**52)):
            G_rect = nx.Graph(
                [
                    (0, 2, {"weight": base_r + 2}),
                    (0, 3, {"weight": base_r + 1}),
                    (0, 4, {"weight": base_r}),
                    (1, 2, {"weight": base_r + 3}),
                    (1, 3, {"weight": base_r}),
                    (1, 4, {"weight": base_r}),
                ]
            )
            expected_rect = {0: 4, 1: 3, 4: 0, 3: 1}
            assert (
                minimum_weight_full_matching(G_rect, top_nodes=[0, 1]) == expected_rect
            )
            assert (
                minimum_weight_full_matching(G_rect, top_nodes=[2, 3, 4])
                == expected_rect
            )

        # TwoSum-shiftable rectangular 2x3 float64 (no Sterbenz, distinct entries).
        G_ts = nx.Graph(
            [
                (0, 2, {"weight": 0.0}),
                (0, 3, {"weight": float(2**51 + 1)}),
                (0, 4, {"weight": float(2**52)}),
                (1, 2, {"weight": float(2**50)}),
                (1, 3, {"weight": float(2**51 + 2**50 + 2)}),
                (1, 4, {"weight": float(2**52)}),
            ]
        )
        assert minimum_weight_full_matching(G_ts, top_nodes=[0, 1]) == {
            0: 3,
            1: 2,
            3: 0,
            2: 1,
        }
        assert minimum_weight_full_matching(G_ts, top_nodes=[2, 3, 4]) == {
            0: 3,
            1: 2,
            3: 0,
            2: 1,
        }

        # Infeasible graphs with large ints and float64 offsets still raise ValueError.
        G_inf_i = nx.Graph([(0, 2, {"weight": 2**53 + 1})])
        G_inf_i.add_nodes_from([1, 3])
        with pytest.raises(ValueError):
            minimum_weight_full_matching(G_inf_i, top_nodes=[0, 1])
        G_inf_col = nx.Graph(
            [(0, 2, {"weight": 2**53 + 1}), (1, 2, {"weight": 2**53 + 2})]
        )
        G_inf_col.add_node(3)
        with pytest.raises(ValueError):
            minimum_weight_full_matching(G_inf_col, top_nodes=[0, 1])

        # Extreme opposite-sign float64 row must not overflow on shift.
        G_opp = nx.Graph(
            [
                (0, 2, {"weight": -1e300}),
                (0, 3, {"weight": 1e300}),
                (1, 2, {"weight": -1e300}),
                (1, 3, {"weight": 0.0}),
            ]
        )
        assert minimum_weight_full_matching(G_opp, top_nodes=[0, 1]) == {
            0: 2,
            1: 3,
            2: 0,
            3: 1,
        }

    def test_minimum_weight_full_matching_float64_offset_3x4_and_fast_path(
        self, monkeypatch
    ):
        import numpy as np

        from networkx.algorithms.bipartite import matching as matching_mod

        # Exact float64 offset matrix spaced ~2**45 apart where SciPy picks [1, 2, 0]
        # (cost = opt + 1) instead of optimal [2, 1, 0].
        W = np.array(
            [
                [0.0, 4503599627370497.0, 4538783999459329.0, 4785074604081154.0],
                [0.0, 4573968371548162.0, 4609152743636995.0, 4855443348258817.0],
                [0.0, 4644337115725824.0, 4679521487814659.0, 4925812092436482.0],
            ]
        )
        G_w = nx.Graph()
        for i in range(3):
            for j in range(4):
                G_w.add_edge(i, 3 + j, weight=float(W[i, j]))
        expected_w = {0: 5, 1: 4, 2: 3, 5: 0, 4: 1, 3: 2}
        assert minimum_weight_full_matching(G_w, top_nodes=[0, 1, 2]) == expected_w
        assert minimum_weight_full_matching(G_w, top_nodes=[3, 4, 5, 6]) == expected_w

        # Continuous float64 matrices and ultra-large float64 scales must stay on
        # SciPy's fast path without invoking the exact integer solver.
        calls = 0
        orig_exact = matching_mod._exact_linear_sum_assignment

        def spy_exact(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_exact(*args, **kwargs)

        monkeypatch.setattr(matching_mod, "_exact_linear_sum_assignment", spy_exact)

        def _graph_from_matrix(mat):
            nr, nc = mat.shape
            G = nx.Graph()
            G.add_weighted_edges_from(
                (i, nr + j, float(mat[i, j])) for i in range(nr) for j in range(nc)
            )
            return G, list(range(nr))

        rng = np.random.default_rng(12345)
        u01 = rng.random((40, 40))
        u01_close = u01.copy()
        u01_close[0, 0] = 0.3
        u01_close[0, 1] = 0.1 + 0.2
        matrices = (
            u01,
            u01_close,
            rng.uniform(10.0, 11.0, (40, 40)),
            rng.standard_normal((40, 40)),
            rng.uniform(0.0, 1e20, (40, 40)),
            rng.uniform(1e16, 1.1e16, (40, 40)),
        )
        for mat in matrices:
            G_m, top = _graph_from_matrix(mat)
            m = minimum_weight_full_matching(G_m, top_nodes=top)
            assert len(m) == 2 * len(top)
        assert calls == 0
