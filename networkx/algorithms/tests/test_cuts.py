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
