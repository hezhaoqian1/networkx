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


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_cuts_extreme_weights_overflow_and_mixed_huge_int(graph_cls):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Extreme 1e308 weights causing float64 sum overflow to inf
        G = graph_cls()
        G.add_edge(0, 1, w=1e308)
        G.add_edge(1, 2, w=1e308)
        G.add_edge(2, 3, w=1e308)
        G.add_edge(3, 0, w=1e308)
        if G.is_multigraph():
            G.add_edge(0, 1, w=1e308)
        G.add_edge(0, 0, w=1e308)  # self-loop

        # Compute exact expected cut & volumes via unit-scaled graph
        G_unit = graph_cls()
        G_unit.add_edge(0, 1, w=1)
        G_unit.add_edge(1, 2, w=1)
        G_unit.add_edge(2, 3, w=1)
        G_unit.add_edge(3, 0, w=1)
        if G_unit.is_multigraph():
            G_unit.add_edge(0, 1, w=1)
        G_unit.add_edge(0, 0, w=1)

        S = {0, 1}
        expected_cond = nx.conductance(G_unit, S, weight="w")
        expected_ncut = nx.normalized_cut_size(G_unit, S, weight="w")

        assert nx.conductance(G, S, weight="w") == pytest.approx(expected_cond)
        assert nx.normalized_cut_size(G, S, weight="w") == pytest.approx(expected_ncut)
        # Graph view
        G_view = G.subgraph([0, 1, 2, 3])
        assert nx.conductance(G_view, S, weight="w") == pytest.approx(expected_cond)
        assert nx.normalized_cut_size(G_view, S, weight="w") == pytest.approx(
            expected_ncut
        )

        # 2. Mixed huge int 10**400 + float 1.0 (must not raise OverflowError)
        G_mix = graph_cls()
        G_mix.add_edge(0, 1, w=10**400)
        G_mix.add_edge(1, 2, w=1.0)
        G_mix.add_edge(2, 3, w=10**400)
        G_mix.add_edge(3, 0, w=1.0)
        if G_mix.is_multigraph():
            G_mix.add_edge(1, 2, w=1.0)
        cond_mix = nx.conductance(G_mix, {0, 1}, weight="w")
        ncut_mix = nx.normalized_cut_size(G_mix, {0, 1}, weight="w")
        assert cond_mix == pytest.approx(0.0, abs=1e-12)
        assert ncut_mix == pytest.approx(0.0, abs=1e-12)

        # Non-trivial ratio with 10**400 on cut + 1.0 internal
        G_mix2 = graph_cls()
        G_mix2.add_edge(0, 1, w=10**400)
        G_mix2.add_edge(1, 0, w=10**400) if G_mix2.is_directed() else None
        G_mix2.add_edge(0, 2, w=1.0)
        G_mix2.add_edge(1, 3, w=1.0)
        if G_mix2.is_directed():
            G_mix2.add_edge(2, 0, w=1.0)
            G_mix2.add_edge(3, 1, w=1.0)
        cond_mix2 = nx.conductance(G_mix2, {0, 2}, weight="w")
        ncut_mix2 = nx.normalized_cut_size(G_mix2, {0, 2}, weight="w")
        expected_c2 = 2.0 if G_mix2.is_directed() else 1.0
        assert cond_mix2 == pytest.approx(expected_c2)
        assert ncut_mix2 == pytest.approx(2.0 * expected_c2)

    # 3. Cancelling +/-1e308 weights where exact volume is 0 must raise ZeroDivisionError
    G_cancel = nx.Graph(
        [
            (0, 1, {"w": 1e308}),
            (0, 2, {"w": 1e308}),
            (0, 3, {"w": -1e308}),
            (0, 4, {"w": -1e308}),
            (1, 2, {"w": 1.0}),
        ]
    )
    with pytest.raises(ZeroDivisionError):
        nx.conductance(G_cancel, {0}, weight="w")
    with pytest.raises(ZeroDivisionError):
        nx.normalized_cut_size(G_cancel, {0}, weight="w")

    # 4. Disconnected graph with overflowing 1e308 weights returns 0.0 (not 0/inf = 0 or nan)
    G_disc = nx.Graph(
        [
            (0, 1, {"w": 1e308}),
            (1, 2, {"w": 1e308}),
            (2, 0, {"w": 1e308}),
            (3, 4, {"w": 1e308}),
            (4, 5, {"w": 1e308}),
            (5, 3, {"w": 1e308}),
        ]
    )
    assert nx.conductance(G_disc, {0, 1, 2}, weight="w") == 0.0
    assert nx.normalized_cut_size(G_disc, {0, 1, 2}, weight="w") == 0.0


def test_cuts_one_shot_generator_and_exact_types():
    G = nx.path_graph(4)
    DG = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0)])

    for graph in (G, DG):
        S_set = {1, 2}
        T_set = {0, 3}
        assert nx.normalized_cut_size(graph, (n for n in [1, 2])) == (
            nx.normalized_cut_size(graph, S_set)
        )
        assert nx.normalized_cut_size(
            graph, (n for n in [1, 2]), (n for n in [0, 3])
        ) == nx.normalized_cut_size(graph, S_set, T_set)
        assert nx.conductance(graph, (n for n in [1, 2])) == nx.conductance(
            graph, S_set
        )
        assert nx.conductance(
            graph, (n for n in [1, 2]), (n for n in [0, 3])
        ) == nx.conductance(graph, S_set, T_set)
        assert nx.edge_expansion(graph, (n for n in [1, 2])) == nx.edge_expansion(
            graph, S_set
        )
        assert nx.edge_expansion(
            graph, (n for n in [1, 2]), (n for n in [0, 3])
        ) == nx.edge_expansion(graph, S_set, T_set)
        assert nx.node_expansion(graph, (n for n in [1, 2])) == nx.node_expansion(
            graph, S_set
        )
        assert nx.boundary_expansion(
            graph, (n for n in [1, 2])
        ) == nx.boundary_expansion(graph, S_set)

    # Duplicate list elements in S preserved for volume semantics
    # vol([0, 0]) = 6, vol({1, 2}) = 4 + 1 = 5 -> 3 / min(6, 5) = 3/5 (vs 3/3 = 1 for {0})
    G_dup = nx.Graph([(0, 1, {"w": 3}), (1, 2, {"w": 1})])
    assert nx.conductance(G_dup, {0}, {1, 2}, weight="w") == pytest.approx(1.0)
    assert nx.conductance(G_dup, [0, 0], {1, 2}, weight="w") == pytest.approx(3 / 5)

    # Exact Fraction and Decimal (under FloatOperation trap) preserved in conductance
    G_frac = nx.Graph(
        [
            (0, 1, {"w": Fraction(1, 3)}),
            (1, 2, {"w": Fraction(2, 3)}),
            (2, 3, {"w": Fraction(1, 3)}),
        ]
    )
    c_frac = nx.conductance(G_frac, {0, 1}, {2, 3}, weight="w")
    assert isinstance(c_frac, Fraction)
    assert c_frac == Fraction(1, 2)

    G_dec = nx.Graph([(0, 1, {"w": Decimal("0.25")}), (1, 2, {"w": Decimal("0.75")})])
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        c_dec = nx.conductance(G_dec, {0}, {1, 2}, weight="w")
        assert isinstance(c_dec, Decimal)
        assert c_dec == Decimal("1")


def test_cuts_expansion_huge_int_overflow_and_1e308_parallel_edges():
    import math
    from time import perf_counter

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Huge int 10**400 in edge_expansion & mixing_expansion (including generator S/T)
        G_huge = nx.Graph([(0, 1, {"w": 10**400}), (1, 2, {"w": 1})])
        assert nx.edge_expansion(G_huge, {0}, weight="w") == math.inf
        assert nx.mixing_expansion(G_huge, {0}, weight="w") == math.inf
        assert nx.mixing_expansion(G_huge, (n for n in [0]), weight="w") == math.inf
        assert (
            nx.mixing_expansion(
                G_huge, (n for n in [0]), (n for n in [1, 2]), weight="w"
            )
            == math.inf
        )

        G_huge_neg = nx.Graph([(0, 1, {"w": -(10**400)})])
        assert nx.edge_expansion(G_huge_neg, {0}, weight="w") == -math.inf
        assert nx.mixing_expansion(G_huge_neg, {0}, weight="w") == -math.inf

        # 2. 1e308 parallel-edge intermediate overflow cancellation: [1e308, 1e308, -1e308] == 1e308
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, w=1e308)
        MG.add_edge(0, 1, w=1e308)
        MG.add_edge(0, 1, w=-1e308)
        assert nx.cut_size(MG, {0}, weight="w") == 1e308
        assert nx.volume(MG, {0}, weight="w") == 1e308
        assert nx.edge_expansion(MG, {0}, weight="w") == 1e308
        assert nx.mixing_expansion(MG, {0}, weight="w") == pytest.approx(1e308 / 6)
        assert nx.conductance(MG, {0}, weight="w") == pytest.approx(1.0)
        assert nx.normalized_cut_size(MG, {0}, weight="w") == pytest.approx(2.0)

        # MultiGraph self-loop double-counting with 1e308 cancellation
        MG_loop = nx.MultiGraph()
        MG_loop.add_edge(0, 0, w=1e308)
        MG_loop.add_edge(0, 0, w=1e308)
        MG_loop.add_edge(0, 0, w=-1e308)
        MG_loop.add_edge(0, 1, w=1.0)
        assert (
            nx.volume(MG_loop, {0}, weight="w") == math.inf
        )  # 2 * 1e308 + 1 overflows
        MG_loop2 = nx.MultiGraph()
        MG_loop2.add_edge(0, 0, w=5e307)
        MG_loop2.add_edge(0, 0, w=5e307)
        MG_loop2.add_edge(0, 0, w=-5e307)
        assert nx.volume(MG_loop2, {0}, weight="w") == 1e308

        # Overflowing float cut_size whose ratio fits in float64
        MG2 = nx.MultiGraph([(0, 1, {"w": 1e308}), (0, 1, {"w": 1e308})])
        MG2.add_nodes_from([2, 3])
        assert nx.edge_expansion(MG2, {0, 2}, {1, 3}, weight="w") == 1e308
        assert nx.mixing_expansion(MG2, {0, 2}, {1, 3}, weight="w") == 5e307

        # 3. Multi-node volume float cancellation (avoiding spurious 0.0 / ZeroDivisionError)
        G_cancel = nx.Graph(
            [
                (0, 2, {"w": 1e16}),
                (1, 2, {"w": -1e16}),
                (0, 1, {"w": 0.5}),
                (2, 3, {"w": 1.0}),
            ]
        )
        assert nx.cut_size(G_cancel, {0, 1}, weight="w") == 0.0
        assert nx.volume(G_cancel, {0, 1}, weight="w") == 1.0
        assert nx.conductance(G_cancel, {0, 1}, weight="w") == 0.0
        assert nx.normalized_cut_size(G_cancel, {0, 1}, weight="w") == 0.0

    # 4. Decimal cancellation & mixed Decimal+float / Decimal+Fraction under FloatOperation trap
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        G_dec_cut = nx.MultiGraph(
            [
                (0, 1, {"w": Decimal("1e30")}),
                (0, 1, {"w": Decimal("1")}),
                (0, 1, {"w": Decimal("-1e30")}),
                (1, 2, {"w": Decimal("1")}),
            ]
        )
        assert nx.cut_size(G_dec_cut, {0}, weight="w") == Decimal("1")
        assert nx.volume(G_dec_cut, {0}, weight="w") == Decimal("1")
        assert nx.conductance(G_dec_cut, {0}, weight="w") == Decimal("1")
        assert nx.edge_expansion(G_dec_cut, {0}, weight="w") == Decimal("1")
        assert nx.mixing_expansion(G_dec_cut, {0}, weight="w") == Decimal("0.125")

        G_dec_vol = nx.Graph(
            [
                (0, 2, {"w": Decimal("1e30")}),
                (1, 2, {"w": Decimal("-1e30")}),
                (0, 1, {"w": Decimal("0.5")}),
                (2, 3, {"w": Decimal("1")}),
            ]
        )
        assert nx.cut_size(G_dec_vol, {0, 1}, weight="w") == Decimal("0")
        assert nx.volume(G_dec_vol, {0, 1}, weight="w") == Decimal("1.0")
        assert nx.conductance(G_dec_vol, {0, 1}, weight="w") == Decimal("0")
        assert nx.normalized_cut_size(G_dec_vol, {0, 1}, weight="w") == Decimal("0")

        # Mixed Decimal + float (same cut & cross-component S/cut/T)
        G_df = nx.Graph(
            [
                (0, 2, {"w": Decimal("1.5")}),
                (1, 2, {"w": 2.5}),
                (0, 1, {"w": Decimal("1.0")}),
                (2, 3, {"w": 4.0}),
            ]
        )
        assert nx.cut_size(G_df, {0, 1}, weight="w") == Decimal("4.0")
        assert nx.volume(G_df, {0, 1}, weight="w") == Decimal("6.0")
        assert nx.conductance(G_df, {0, 1}, weight="w") == Decimal("4") / Decimal("6")
        assert nx.normalized_cut_size(G_df, {0, 1}, weight="w") == (
            Decimal("4") / Decimal("6") + Decimal("4") / Decimal("12")
        )
        assert nx.edge_expansion(G_df, {0, 1}, weight="w") == Decimal("2.0")
        assert nx.mixing_expansion(G_df, {0, 1}, weight="w") == Decimal("0.5")

        # Cross-set Decimal on S only, float on cut & T
        G_df_cross = nx.Graph(
            [
                (0, 1, {"w": Decimal("1.0")}),
                (1, 2, {"w": 2.0}),
                (2, 3, {"w": 3.0}),
            ]
        )
        assert nx.conductance(G_df_cross, {0, 1}, {2, 3}, weight="w") == Decimal("0.5")
        assert nx.normalized_cut_size(G_df_cross, {0, 1}, {2, 3}, weight="w") == (
            Decimal("0.75")
        )

        # Mixed Decimal + Fraction (exact Fraction for exp <= 1000)
        G_dq = nx.Graph(
            [
                (0, 2, {"w": Decimal("1.5")}),
                (1, 2, {"w": Fraction(1, 2)}),
                (0, 1, {"w": Decimal("1")}),
                (2, 3, {"w": Fraction(1, 1)}),
            ]
        )
        assert nx.cut_size(G_dq, {0, 1}, weight="w") == Fraction(2, 1)
        assert nx.volume(G_dq, {0, 1}, weight="w") == Fraction(4, 1)
        assert nx.conductance(G_dq, {0, 1}, weight="w") == Fraction(1, 2)
        assert nx.normalized_cut_size(G_dq, {0, 1}, weight="w") == Fraction(1, 1)
        assert nx.edge_expansion(G_dq, {0, 1}, weight="w") == Fraction(1, 1)
        assert nx.mixing_expansion(G_dq, {0, 1}, weight="w") == Fraction(1, 4)

        # Cross-set Decimal on S, Fraction on T (disconnected)
        G_dq_disc = nx.Graph(
            [
                (0, 1, {"w": Decimal("1")}),
                (2, 3, {"w": Fraction(1, 3)}),
            ]
        )
        assert nx.conductance(G_dq_disc, {0, 1}, {2, 3}, weight="w") == Fraction(0)
        assert nx.normalized_cut_size(G_dq_disc, {0, 1}, {2, 3}, weight="w") == (
            Fraction(0)
        )

        # Huge Decimal("1e2000") + Fraction(1, 2) guard (no giant Fraction materialization)
        G_dq_huge = nx.MultiGraph(
            [
                (0, 1, {"w": Decimal("1e2000")}),
                (0, 1, {"w": Fraction(1, 2)}),
                (0, 1, {"w": Decimal("-1e2000")}),
                (1, 2, {"w": Decimal("1")}),
            ]
        )
        t0 = perf_counter()
        assert nx.cut_size(G_dq_huge, {0}, weight="w") == Decimal("0.5")
        assert nx.volume(G_dq_huge, {0}, weight="w") == Decimal("0.5")
        assert nx.conductance(G_dq_huge, {0}, weight="w") == Decimal("1")
        assert perf_counter() - t0 < 0.5


class TestMixedDecimalIntHarmonization:
    def test_connected_undirected_and_multigraph_self_loops(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            # Connected undirected Decimal + default (int 1) weights
            G = nx.Graph()
            G.add_edge(0, 1)
            G.add_edge(1, 2)
            G.add_edge(2, 3, weight=Decimal("2.5"))
            ncs = nx.normalized_cut_size(G, {0, 1}, {2, 3}, weight="weight")
            cond = nx.conductance(G, {0, 1}, {2, 3}, weight="weight")
            assert type(ncs) is Decimal
            assert ncs == Decimal(1) / Decimal(3) + Decimal(1) / Decimal("6.0")
            assert type(cond) is Decimal
            assert cond == Decimal(1) / Decimal(3)

            # Connected MultiGraph with self-loops, default int(1), explicit int, and Decimal
            MG = nx.MultiGraph()
            MG.add_edge(0, 0, weight=1)
            MG.add_edge(0, 1)
            MG.add_edge(1, 2, weight=2)
            MG.add_edge(2, 3, weight=Decimal("2.5"))
            MG.add_edge(2, 3, weight=Decimal("0.5"))
            # cut = 2, vol_S = (2 + 1) + (1 + 2) = 6 (int), vol_T = 5.0 + 3.0 = 8.0 (Decimal)
            mg_ncs = nx.normalized_cut_size(MG, {0, 1}, {2, 3}, weight="weight")
            mg_cond = nx.conductance(MG, {0, 1}, {2, 3}, weight="weight")
            assert type(mg_ncs) is Decimal
            assert mg_ncs == Decimal(2) / Decimal(6) + Decimal(2) / Decimal(8)
            assert type(mg_cond) is Decimal
            assert mg_cond == Decimal(2) / Decimal(6)

            # Symmetry when Decimal side has smaller volume than int side (with self-loop)
            MG_rev = nx.MultiGraph()
            MG_rev.add_edge(0, 0, weight=3)
            MG_rev.add_edge(0, 1, weight=2)
            MG_rev.add_edge(1, 2, weight=2)
            MG_rev.add_edge(2, 3, weight=Decimal("1.5"))
            MG_rev.add_edge(3, 3, weight=Decimal("0.5"))
            # cut = 2, vol_S = (6 + 2) + (2 + 2) = 12 (int), vol_T = (2 + 1.5) + (1.5 + 1.0) = 6.0 (Decimal)
            mg_rev_ncs = nx.normalized_cut_size(MG_rev, {0, 1}, {2, 3}, weight="weight")
            mg_rev_cond = nx.conductance(MG_rev, {0, 1}, {2, 3}, weight="weight")
            assert type(mg_rev_ncs) is Decimal
            assert mg_rev_ncs == Decimal(2) / Decimal(12) + Decimal(2) / Decimal(6)
            assert type(mg_rev_cond) is Decimal
            assert mg_rev_cond == Decimal(2) / Decimal(6)

    def test_disconnected_int_and_decimal_sides(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            for int_w, dec_w in ((2, Decimal("2.5")), (5, Decimal("2.5"))):
                G_disc = nx.Graph()
                G_disc.add_edge(0, 1, weight=int_w)
                G_disc.add_edge(2, 3, weight=dec_w)
                disc_ncs = nx.normalized_cut_size(
                    G_disc, {0, 1}, {2, 3}, weight="weight"
                )
                disc_cond = nx.conductance(G_disc, {0, 1}, {2, 3}, weight="weight")
                assert type(disc_ncs) is Decimal
                assert disc_ncs == Decimal(0)
                assert type(disc_cond) is Decimal
                assert disc_cond == Decimal(0)

    def test_directed_and_multidigraph_int_and_decimal(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            DG = nx.DiGraph()
            DG.add_edge(0, 1, weight=1)
            DG.add_edge(1, 2, weight=2)
            DG.add_edge(2, 3, weight=Decimal("4.0"))
            # cut = 2, vol_S = 3 (int), vol_T = 4.0 (Decimal)
            dg_ncs = nx.normalized_cut_size(DG, {0, 1}, {2, 3}, weight="weight")
            dg_cond = nx.conductance(DG, {0, 1}, {2, 3}, weight="weight")
            assert type(dg_ncs) is Decimal
            assert dg_ncs == Decimal(2) / Decimal(3) + Decimal(2) / Decimal(4)
            assert type(dg_cond) is Decimal
            assert dg_cond == Decimal(2) / Decimal(3)

            MDG = nx.MultiDiGraph()
            MDG.add_edge(0, 1)
            MDG.add_edge(1, 2, weight=1)
            MDG.add_edge(1, 2, weight=2)
            MDG.add_edge(2, 3, weight=Decimal("1.5"))
            MDG.add_edge(2, 3, weight=Decimal("1.5"))
            # cut = 3, vol_S = 4 (int), vol_T = 3.0 (Decimal)
            mdg_ncs = nx.normalized_cut_size(MDG, {0, 1}, {2, 3}, weight="weight")
            mdg_cond = nx.conductance(MDG, {0, 1}, {2, 3}, weight="weight")
            assert type(mdg_ncs) is Decimal
            assert mdg_ncs == Decimal("1.75")
            assert type(mdg_cond) is Decimal
            assert mdg_cond == Decimal(1)

    def test_huge_int_and_extreme_decimal_under_float_trap(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            G_huge = nx.Graph()
            G_huge.add_edge(0, 1, weight=10**400)
            G_huge.add_edge(1, 2, weight=10**400)
            G_huge.add_edge(2, 3, weight=Decimal("1e5000"))
            huge_ncs = nx.normalized_cut_size(G_huge, {0, 1}, {2, 3}, weight="weight")
            huge_cond = nx.conductance(G_huge, {0, 1}, {2, 3}, weight="weight")
            assert type(huge_ncs) is Decimal
            assert huge_ncs == Decimal(1) / Decimal(3)
            assert type(huge_cond) is Decimal
            assert huge_cond == Decimal(1) / Decimal(3)

            # Directed OverflowError case: cut=10**400 (int), vol_S=1 (int), vol_T=Decimal("1e5000")
            DG_huge = nx.DiGraph()
            DG_huge.add_edge(0, 1, weight=1)
            DG_huge.add_edge(2, 0, weight=10**400)
            DG_huge.add_edge(2, 3, weight=Decimal("1e5000"))
            dg_huge_ncs = nx.normalized_cut_size(
                DG_huge, {0, 1}, {2, 3}, weight="weight"
            )
            dg_huge_cond = nx.conductance(DG_huge, {0, 1}, {2, 3}, weight="weight")
            assert type(dg_huge_ncs) is Decimal
            assert dg_huge_ncs == Decimal("1e400")
            assert type(dg_huge_cond) is Decimal
            assert dg_huge_cond == Decimal("1e400")

    def test_pure_type_fast_path_parity(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            G_dec = nx.Graph(
                [
                    (0, 1, {"w": Decimal("1")}),
                    (1, 2, {"w": Decimal("1")}),
                    (2, 3, {"w": Decimal("2")}),
                ]
            )
            dec_ncs = nx.normalized_cut_size(G_dec, {0, 1}, {2, 3}, weight="w")
            dec_cond = nx.conductance(G_dec, {0, 1}, {2, 3}, weight="w")
            assert type(dec_ncs) is Decimal
            assert dec_ncs == Decimal(1) / Decimal(3) + Decimal(1) / Decimal(5)
            assert type(dec_cond) is Decimal
            assert dec_cond == Decimal(1) / Decimal(3)

        G_int = nx.Graph([(0, 1, {"w": 1}), (1, 2, {"w": 1}), (2, 3, {"w": 2})])
        int_ncs = nx.normalized_cut_size(G_int, {0, 1}, {2, 3}, weight="w")
        int_cond = nx.conductance(G_int, {0, 1}, {2, 3}, weight="w")
        assert type(int_ncs) is float
        assert int_ncs == pytest.approx(1 / 3 + 1 / 5)
        assert type(int_cond) is float
        assert int_cond == pytest.approx(1 / 3)

        G_flt = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 1.0}), (2, 3, {"w": 2.0})])
        flt_ncs = nx.normalized_cut_size(G_flt, {0, 1}, {2, 3}, weight="w")
        flt_cond = nx.conductance(G_flt, {0, 1}, {2, 3}, weight="w")
        assert type(flt_ncs) is float
        assert flt_ncs == pytest.approx(1 / 3 + 1 / 5)
        assert type(flt_cond) is float
        assert flt_cond == pytest.approx(1 / 3)

    @pytest.mark.parametrize("func", [nx.normalized_cut_size, nx.conductance])
    @pytest.mark.parametrize("trap_invalid_op", [True, False])
    def test_zero_volume_raises_zero_division_error(self, func, trap_invalid_op):
        G_dec = nx.Graph([(0, 1, {"w": Decimal("2.5")})])
        G_dec.add_node(2)

        G_mix = nx.Graph([(0, 1, {"w": Decimal("2.5")}), (1, 3, {"w": 1})])
        G_mix.add_node(2)

        cases = [
            (G_dec, {2}, None),
            (G_dec, {0, 1}, {2}),
            (G_dec, set(), None),
            (G_mix, {2}, None),
            (G_mix, {0, 1, 3}, {2}),
            (G_mix, set(), None),
        ]

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.InvalidOperation] = trap_invalid_op
            ctx.traps[decimal.FloatOperation] = True
            for G, S, T in cases:
                with pytest.raises(ZeroDivisionError):
                    func(G, S, T, weight="w")

    def test_negative_volume_conductance_with_zero_other_side(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            # Undirected: vol_S = Decimal("-5.0"), vol_T = 0, cut = 0
            G_neg = nx.Graph([(0, 1, {"w": Decimal("-2.5")})])
            G_neg.add_node(2)
            cond_zero = nx.conductance(G_neg, {0, 1}, {2}, weight="w")
            assert type(cond_zero) is Decimal
            assert cond_zero == Decimal(0)

            # Directed: cut = 1 (int), vol_S = Decimal("-5"), vol_T = 0 -> min(-5, 0) == -5
            DG_neg = nx.DiGraph()
            DG_neg.add_edge(0, 1, w=Decimal("-6"))
            DG_neg.add_edge(0, 2, w=1)
            for S, T in (({0, 1}, {2}), ({2}, {0, 1})):
                cond = nx.conductance(DG_neg, S, T, weight="w")
                assert type(cond) is Decimal
                assert cond == Decimal("-0.2")
                with pytest.raises(ZeroDivisionError):
                    nx.normalized_cut_size(DG_neg, S, T, weight="w")
