"""Unit tests for the :mod:`networkx.algorithms.cuts` module."""

import decimal
import warnings
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx


class TestCutSize:
    """Unit tests for the :func:`~networkx.cut_size` function."""

    def test_symmetric(self):
        """Tests that the cut size is symmetric."""
        G = nx.barbell_graph(3, 0)
        S = {0, 1, 4}
        T = {2, 3, 5}
        assert nx.cut_size(G, S, T) == 4
        assert nx.cut_size(G, T, S) == 4

    def test_single_edge(self):
        """Tests for a cut of a single edge."""
        G = nx.barbell_graph(3, 0)
        S = {0, 1, 2}
        T = {3, 4, 5}
        assert nx.cut_size(G, S, T) == 1
        assert nx.cut_size(G, T, S) == 1

    def test_directed(self):
        """Tests that each directed edge is counted once in the cut."""
        G = nx.barbell_graph(3, 0).to_directed()
        S = {0, 1, 2}
        T = {3, 4, 5}
        assert nx.cut_size(G, S, T) == 2
        assert nx.cut_size(G, T, S) == 2

    def test_directed_symmetric(self):
        """Tests that a cut in a directed graph is symmetric."""
        G = nx.barbell_graph(3, 0).to_directed()
        S = {0, 1, 4}
        T = {2, 3, 5}
        assert nx.cut_size(G, S, T) == 8
        assert nx.cut_size(G, T, S) == 8

    def test_multigraph(self):
        """Tests that parallel edges are each counted for a cut."""
        G = nx.MultiGraph(["ab", "ab"])
        assert nx.cut_size(G, {"a"}, {"b"}) == 2

    def test_directed_default_T_and_generators(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        assert nx.cut_size(G, {0}) == 2
        assert nx.cut_size(G, (n for n in [0])) == 2
        assert nx.cut_size(G, (n for n in [0]), (n for n in [1, 2])) == 2

        MG = nx.MultiDiGraph([(0, 1), (0, 1), (1, 0)])
        assert nx.cut_size(MG, {0}) == 3

    def test_weight_none_ignores_none_edge_attr(self):
        G = nx.Graph([(0, 1)])
        G[0][1][None] = 99
        assert nx.cut_size(G, {0}, {1}, weight=None) == 1
        assert nx.cut_size(G, {0}, weight=None) == 1

        DG = nx.DiGraph([(0, 1), (1, 0)])
        DG[0][1][None] = 99
        DG[1][0][None] = 50
        assert nx.cut_size(DG, {0}, weight=None) == 2

    def test_narrow_numpy_weights(self):
        np = pytest.importorskip("numpy")
        for dtype, val, expected in [
            (np.uint8, 200, 400),
            (np.int8, 100, 200),
            (np.float16, 40000, 80000.0),
        ]:
            G = nx.Graph()
            G.add_edge(0, 1, w=dtype(val))
            G.add_edge(0, 2, w=dtype(val))
            assert nx.cut_size(G, {0}, weight="w") == expected


class TestVolume:
    """Unit tests for the :func:`~networkx.volume` function."""

    def test_graph(self):
        G = nx.cycle_graph(4)
        assert nx.volume(G, {0, 1}) == 4

    def test_digraph(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0)])
        assert nx.volume(G, {0, 1}) == 2

    def test_multigraph(self):
        edges = list(nx.cycle_graph(4).edges())
        G = nx.MultiGraph(edges * 2)
        assert nx.volume(G, {0, 1}) == 8

    def test_multidigraph(self):
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        G = nx.MultiDiGraph(edges * 2)
        assert nx.volume(G, {0, 1}) == 4

    def test_barbell(self):
        G = nx.barbell_graph(3, 0)
        assert nx.volume(G, {0, 1, 2}) == 7
        assert nx.volume(G, {3, 4, 5}) == 7

    def test_weight_none_ignores_none_edge_attr(self):
        G = nx.Graph([(0, 1)])
        G[0][1][None] = 99
        assert nx.volume(G, {0}, weight=None) == 1

        DG = nx.DiGraph([(0, 1), (1, 0)])
        DG[0][1][None] = 99
        DG[1][0][None] = 50
        assert nx.volume(DG, {0}, weight=None) == 1

        MG = nx.MultiGraph([(0, 1), (0, 1)])
        MG[0][1][0][None] = 99
        assert nx.volume(MG, {0}, weight=None) == 2

        MDG = nx.MultiDiGraph([(0, 1), (0, 1), (1, 0)])
        MDG[0][1][0][None] = 99
        assert nx.volume(MDG, {0}, weight=None) == 2

    def test_narrow_numpy_weights_graph_and_self_loop(self):
        np = pytest.importorskip("numpy")
        for dtype, val, expected in [
            (np.uint8, 200, 400),
            (np.int8, 100, 200),
            (np.float16, 40000, 80000.0),
        ]:
            G = nx.Graph([(0, 1, {"w": dtype(val)}), (0, 2, {"w": dtype(val)})])
            assert nx.volume(G, {0}, weight="w") == expected

            G_loop = nx.Graph([(0, 0, {"w": dtype(val)})])
            assert nx.volume(G_loop, {0}, weight="w") == expected

    def test_narrow_numpy_weights_digraph_and_multigraphs(self):
        np = pytest.importorskip("numpy")
        for dtype, val in [
            (np.uint8, 200),
            (np.int8, 100),
            (np.float16, 40000),
        ]:
            w = dtype(val)

            DG = nx.DiGraph([(0, 1, {"w": w}), (0, 2, {"w": w}), (2, 0, {"w": w})])
            assert nx.volume(DG, {0}, weight="w") == 2 * val
            DG.add_edge(0, 0, w=w)
            assert nx.volume(DG, {0}, weight="w") == 3 * val

            MG = nx.MultiGraph([(0, 1, {"w": w}), (0, 1, {"w": w})])
            assert nx.volume(MG, {0}, weight="w") == 2 * val
            MG.add_edge(0, 0, w=w)
            assert nx.volume(MG, {0}, weight="w") == 4 * val

            MDG = nx.MultiDiGraph(
                [(0, 1, {"w": w}), (0, 1, {"w": w}), (1, 0, {"w": w})]
            )
            assert nx.volume(MDG, {0}, weight="w") == 2 * val
            MDG.add_edge(0, 0, w=w)
            assert nx.volume(MDG, {0}, weight="w") == 3 * val

    def test_narrow_numpy_weights_conductance_and_normalized_cut_size(self):
        np = pytest.importorskip("numpy")
        for dtype, val in [
            (np.uint8, 200),
            (np.int8, 100),
            (np.float16, 40000),
        ]:
            w = dtype(val)
            G = nx.Graph(
                [
                    (0, 1, {"w": w}),
                    (0, 2, {"w": w}),
                    (0, 3, {"w": w}),
                    (1, 2, {"w": w}),
                ]
            )
            assert nx.conductance(G, {0, 3}, weight="w") == pytest.approx(0.5)
            assert nx.normalized_cut_size(G, {0, 3}, weight="w") == pytest.approx(1.0)

    def test_weighted_nbunch_semantics(self):
        G = nx.Graph([(0, 1, {"w": 3}), (0, 2)])
        assert nx.volume(G, {0}, weight="w") == 4
        assert nx.volume(G, [0, 0], weight="w") == 8
        assert nx.volume(G, {0, 99}, weight="w") == 4
        assert nx.volume(G, (n for n in [0, 1]), weight="w") == 7
        assert nx.volume(G, set(), weight="w") == 0


class TestNormalizedCutSize:
    """Unit tests for the :func:`~networkx.normalized_cut_size` function."""

    def test_graph(self):
        G = nx.path_graph(4)
        S = {1, 2}
        T = set(G) - S
        size = nx.normalized_cut_size(G, S, T)
        # The cut looks like this: o-{-o--o-}-o
        expected = 2 * ((1 / 4) + (1 / 2))
        assert expected == size
        # Test with no input T
        assert expected == nx.normalized_cut_size(G, S)

    def test_directed(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 3)])
        S = {1, 2}
        T = set(G) - S
        size = nx.normalized_cut_size(G, S, T)
        # The cut looks like this: o-{->o-->o-}->o
        expected = 2 * ((1 / 2) + (1 / 1))
        assert expected == size
        # Test with no input T
        assert expected == nx.normalized_cut_size(G, S)

    def test_extreme_tiny_weights_zero_cut_and_exact_types(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Tiny positive weights must not overflow 1/vol_S + 1/vol_T to inf
            for w in (1e-308, 5e-324):
                G = nx.Graph([(0, 1, {"w": w})])
                assert nx.normalized_cut_size(G, {0}, {1}, weight="w") == pytest.approx(
                    2.0, rel=1e-12, abs=0
                )

            # Disconnected tiny weights must return 0.0, not 0 * inf = nan
            G_disc = nx.Graph([(0, 1, {"w": 1e-309}), (2, 3, {"w": 1e-309})])
            assert nx.normalized_cut_size(G_disc, {0, 1}, {2, 3}, weight="w") == 0.0

        # ZeroDivisionError preserved when either side has zero volume
        G_iso = nx.Graph([(0, 1)])
        G_iso.add_node(2)
        with pytest.raises(ZeroDivisionError):
            nx.normalized_cut_size(G_iso, {0, 1}, {2})

        # Exact Fraction and Decimal (under FloatOperation trap) preserve exact types
        G_frac = nx.Graph(
            [
                (0, 1, {"w": Fraction(1, 3)}),
                (1, 2, {"w": Fraction(2, 3)}),
                (2, 3, {"w": Fraction(1, 3)}),
            ]
        )
        res_frac = nx.normalized_cut_size(G_frac, {0, 1}, {2, 3}, weight="w")
        assert isinstance(res_frac, Fraction)
        assert res_frac == Fraction(1, 1)

        G_dec = nx.Graph([(0, 1, {"w": Decimal("0.25")})])
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            res_dec = nx.normalized_cut_size(G_dec, {0}, {1}, weight="w")
            assert isinstance(res_dec, Decimal)
            assert res_dec == Decimal("2")


class TestConductance:
    """Unit tests for the :func:`~networkx.conductance` function."""

    def test_graph(self):
        G = nx.barbell_graph(5, 0)
        # Consider the singleton sets containing the "bridge" nodes.
        # There is only one cut edge, and each set has volume five.
        S = {4}
        T = {5}
        conductance = nx.conductance(G, S, T)
        expected = 1 / 5
        assert expected == conductance
        # Test with no input T
        G2 = nx.barbell_graph(3, 0)
        # There is only one cut edge, and each set has volume seven.
        S2 = {0, 1, 2}
        assert nx.conductance(G2, S2) == 1 / 7


class TestEdgeExpansion:
    """Unit tests for the :func:`~networkx.edge_expansion` function."""

    def test_graph(self):
        G = nx.barbell_graph(5, 0)
        S = set(range(5))
        T = set(G) - S
        expansion = nx.edge_expansion(G, S, T)
        expected = 1 / 5
        assert expected == expansion
        # Test with no input T
        assert expected == nx.edge_expansion(G, S)


class TestNodeExpansion:
    """Unit tests for the :func:`~networkx.node_expansion` function."""

    def test_graph(self):
        G = nx.path_graph(8)
        S = {3, 4, 5}
        expansion = nx.node_expansion(G, S)
        # The neighborhood of S has cardinality five, and S has
        # cardinality three.
        expected = 5 / 3
        assert expected == expansion


class TestBoundaryExpansion:
    """Unit tests for the :func:`~networkx.boundary_expansion` function."""

    def test_graph(self):
        G = nx.complete_graph(10)
        S = set(range(4))
        expansion = nx.boundary_expansion(G, S)
        # The node boundary of S has cardinality six, and S has
        # cardinality three.
        expected = 6 / 4
        assert expected == expansion


class TestMixingExpansion:
    """Unit tests for the :func:`~networkx.mixing_expansion` function."""

    def test_graph(self):
        G = nx.barbell_graph(5, 0)
        S = set(range(5))
        T = set(G) - S
        expansion = nx.mixing_expansion(G, S, T)
        # There is one cut edge, and the total number of edges in the
        # graph is twice the total number of edges in a clique of size
        # five, plus one more for the bridge.
        expected = 1 / (2 * (5 * 4 + 1))
        assert expected == expansion

    def test_directed_default_T(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        assert nx.mixing_expansion(G, {0}) == 2 / (2 * 3)
