import math
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx
from networkx.algorithms.assortativity.correlation import attribute_ac

from .base_test import BaseTestAttributeMixing, BaseTestDegreeMixing

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy")


class TestDegreeMixingCorrelation(BaseTestDegreeMixing):
    def test_degree_assortativity_undirected(self):
        r = nx.degree_assortativity_coefficient(self.P4)
        np.testing.assert_almost_equal(r, -1.0 / 2, decimal=4)

    def test_degree_assortativity_node_kwargs(self):
        G = nx.Graph()
        edges = [(0, 1), (0, 3), (1, 2), (1, 3), (1, 4), (5, 9), (9, 0)]
        G.add_edges_from(edges)
        r = nx.degree_assortativity_coefficient(G, nodes=[1, 2, 4])
        np.testing.assert_almost_equal(r, -1.0, decimal=4)

    def test_degree_assortativity_directed(self):
        r = nx.degree_assortativity_coefficient(self.D)
        np.testing.assert_almost_equal(r, -0.57735, decimal=4)

    def test_degree_assortativity_directed2(self):
        """Test degree assortativity for a directed graph where the set of
        in/out degree does not equal the total degree."""
        r = nx.degree_assortativity_coefficient(self.D2)
        np.testing.assert_almost_equal(r, 0.14852, decimal=4)

    def test_degree_assortativity_multigraph(self):
        r = nx.degree_assortativity_coefficient(self.M)
        np.testing.assert_almost_equal(r, -1.0 / 7.0, decimal=4)

    def test_degree_pearson_assortativity_undirected(self):
        r = nx.degree_pearson_correlation_coefficient(self.P4)
        np.testing.assert_almost_equal(r, -1.0 / 2, decimal=4)

    def test_degree_pearson_assortativity_directed(self):
        r = nx.degree_pearson_correlation_coefficient(self.D)
        np.testing.assert_almost_equal(r, -0.57735, decimal=4)

    def test_degree_pearson_assortativity_directed2(self):
        """Test degree assortativity with Pearson for a directed graph where
        the set of in/out degree does not equal the total degree."""
        r = nx.degree_pearson_correlation_coefficient(self.D2)
        np.testing.assert_almost_equal(r, 0.14852, decimal=4)

    def test_degree_pearson_assortativity_multigraph(self):
        r = nx.degree_pearson_correlation_coefficient(self.M)
        np.testing.assert_almost_equal(r, -1.0 / 7.0, decimal=4)

    def test_degree_assortativity_weighted(self):
        r = nx.degree_assortativity_coefficient(self.W, weight="weight")
        np.testing.assert_almost_equal(r, -0.1429, decimal=4)

    def test_degree_assortativity_double_star(self):
        r = nx.degree_assortativity_coefficient(self.DS)
        np.testing.assert_almost_equal(r, -0.9339, decimal=4)

    @pytest.mark.parametrize(
        "G",
        [
            nx.empty_graph(2),
            nx.DiGraph([(1, 2)]),
            nx.Graph([(1, 1)]),
        ],
    )
    def test_degree_pearson_assortativity_insufficient_samples(self, G):
        r = nx.degree_pearson_correlation_coefficient(G)
        assert np.isnan(r)

    def test_degree_pearson_assortativity_selfloop_only_graph(self):
        G = nx.Graph([(1, 1), (2, 2), (3, 3)])
        with pytest.warns(sp.stats.ConstantInputWarning):
            r = nx.degree_pearson_correlation_coefficient(G)
        assert np.isnan(r)

    def test_degree_assortativity_uint8_weights(self):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, np.uint8(200), "weight")
        assert nx.degree_assortativity_coefficient(G, weight="weight") == pytest.approx(
            -0.5
        )
        assert nx.degree_pearson_correlation_coefficient(
            G, weight="weight"
        ) == pytest.approx(-0.5)

        G2 = nx.path_graph(5)
        weights = [100, 100, 156, 100]
        for (u, v), w in zip(G2.edges(), weights):
            G2[u][v]["weight"] = np.uint8(w)
        G2_f = nx.path_graph(5)
        for (u, v), w in zip(G2_f.edges(), weights):
            G2_f[u][v]["weight"] = float(w)
        expected = nx.degree_assortativity_coefficient(G2_f, weight="weight")
        assert nx.degree_assortativity_coefficient(
            G2, weight="weight"
        ) == pytest.approx(expected)
        assert nx.degree_pearson_correlation_coefficient(
            G2, weight="weight"
        ) == pytest.approx(expected)

    @pytest.mark.parametrize("w", [1e200, 1e308, 5e-324])
    def test_degree_assortativity_extreme_float_weights(self, w):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, w, "weight")
        assert nx.degree_assortativity_coefficient(G, weight="weight") == pytest.approx(
            -0.5
        )
        assert nx.degree_pearson_correlation_coefficient(
            G, weight="weight"
        ) == pytest.approx(-0.5)

    @pytest.mark.parametrize("cls", [Decimal, Fraction])
    def test_degree_assortativity_decimal_and_fraction_weights(self, cls):
        G = nx.Graph()
        G.add_edges_from([(0, 3), (1, 3), (2, 3)], weight=cls(1) / cls(2))
        G.add_edge(0, 2, weight=cls(1))
        expected = nx.degree_assortativity_coefficient(self.W, weight="weight")
        assert nx.degree_assortativity_coefficient(G, weight="weight") == pytest.approx(
            expected
        )
        assert nx.degree_pearson_correlation_coefficient(
            G, weight="weight"
        ) == pytest.approx(expected)

    def test_degree_assortativity_generator_nodes(self):
        r = nx.degree_assortativity_coefficient(self.P4, nodes=(n for n in self.P4))
        assert r == pytest.approx(-0.5)
        rp = nx.degree_pearson_correlation_coefficient(
            self.P4, nodes=(n for n in self.P4)
        )
        assert rp == pytest.approx(-0.5)
        rd = nx.degree_assortativity_coefficient(self.D, nodes=(n for n in self.D))
        assert rd == pytest.approx(-0.57735, abs=1e-4)

    def test_degree_assortativity_weight_none_ignores_none_attribute(self):
        G = nx.path_graph(4)
        G[1][2][None] = 999
        assert nx.degree_assortativity_coefficient(G, weight=None) == pytest.approx(
            -0.5
        )
        assert nx.degree_pearson_correlation_coefficient(
            G, weight=None
        ) == pytest.approx(-0.5)

    def test_degree_assortativity_directed_mixed_scale_subset(self):
        # Subset [0, 1, 2, 3] has out-weights ~1e160 and in-weights ~1e-170.
        # Out-degrees of (0,1,2,3) ~ (1,2,3,4)*1e160; in-degrees of (1,2,3) ~ (3,2,1)*1e-170.
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, 1e-170),
                (1, 2, 1e-170),
                (2, 3, 1e-170),
                (0, 2, 1e-170),
                (98, 1, 2e-170),
                (0, 99, 1e160),
                (1, 99, 2e160),
                (2, 99, 3e160),
                (3, 99, 4e160),
            ]
        )
        # Edge pairs (out_u, in_v) on [0, 1, 2, 3]: (1, 3), (2, 2), (3, 1), (1, 2)
        expected = float(
            sp.stats.pearsonr([1.0, 2.0, 3.0, 1.0], [3.0, 2.0, 1.0, 2.0])[0]
        )
        assert nx.degree_assortativity_coefficient(
            G, x="out", y="in", weight="weight", nodes=[0, 1, 2, 3]
        ) == pytest.approx(expected)
        assert nx.degree_pearson_correlation_coefficient(
            G, x="out", y="in", weight="weight", nodes=[0, 1, 2, 3]
        ) == pytest.approx(expected)

    @pytest.mark.parametrize("bad_kw", [{"x": "invalid"}, {"y": "invalid"}])
    def test_degree_assortativity_invalid_xy_empty_nodes(self, bad_kw):
        D = nx.DiGraph([(0, 1, {"weight": 1.0})])
        for weight in (None, "weight"):
            with pytest.raises(KeyError):
                nx.degree_assortativity_coefficient(
                    D, weight=weight, nodes=[], **bad_kw
                )
            with pytest.raises(KeyError):
                nx.degree_pearson_correlation_coefficient(
                    D, weight=weight, nodes=[], **bad_kw
                )
        D_empty = nx.DiGraph()
        for weight in (None, "weight"):
            with pytest.raises(KeyError):
                nx.degree_assortativity_coefficient(D_empty, weight=weight, **bad_kw)
            with pytest.raises(KeyError):
                nx.degree_pearson_correlation_coefficient(
                    D_empty, weight=weight, **bad_kw
                )


class TestAttributeMixingCorrelation(BaseTestAttributeMixing):
    def test_attribute_assortativity_undirected(self):
        r = nx.attribute_assortativity_coefficient(self.G, "fish")
        assert r == 6.0 / 22.0

    def test_attribute_assortativity_directed(self):
        r = nx.attribute_assortativity_coefficient(self.D, "fish")
        assert r == 1.0 / 3.0

    def test_attribute_assortativity_multigraph(self):
        r = nx.attribute_assortativity_coefficient(self.M, "fish")
        assert r == 1.0

    def test_attribute_assortativity_coefficient(self):
        # from "Mixing patterns in networks"
        # fmt: off
        a = np.array([[0.258, 0.016, 0.035, 0.013],
                      [0.012, 0.157, 0.058, 0.019],
                      [0.013, 0.023, 0.306, 0.035],
                      [0.005, 0.007, 0.024, 0.016]])
        # fmt: on
        r = attribute_ac(a)
        np.testing.assert_almost_equal(r, 0.623, decimal=3)

    def test_attribute_assortativity_coefficient2(self):
        # fmt: off
        a = np.array([[0.18, 0.02, 0.01, 0.03],
                      [0.02, 0.20, 0.03, 0.02],
                      [0.01, 0.03, 0.16, 0.01],
                      [0.03, 0.02, 0.01, 0.22]])
        # fmt: on
        r = attribute_ac(a)
        np.testing.assert_almost_equal(r, 0.68, decimal=2)

    def test_attribute_assortativity(self):
        a = np.array([[50, 50, 0], [50, 50, 0], [0, 0, 2]])
        r = attribute_ac(a)
        np.testing.assert_almost_equal(r, 0.029, decimal=3)

    def test_attribute_assortativity_negative(self):
        r = nx.numeric_assortativity_coefficient(self.N, "margin")
        np.testing.assert_almost_equal(r, -0.2903, decimal=4)

    def test_assortativity_node_kwargs(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1], size=2)
        G.add_nodes_from([2, 3], size=3)
        G.add_edges_from([(0, 1), (2, 3)])
        r = nx.numeric_assortativity_coefficient(G, "size", nodes=[0, 3])
        np.testing.assert_almost_equal(r, 1.0, decimal=4)

    def test_attribute_assortativity_float(self):
        r = nx.numeric_assortativity_coefficient(self.F, "margin")
        np.testing.assert_almost_equal(r, -0.1429, decimal=4)

    def test_attribute_assortativity_mixed(self):
        r = nx.numeric_assortativity_coefficient(self.K, "margin")
        np.testing.assert_almost_equal(r, 0.4340, decimal=4)

    @pytest.mark.parametrize(
        "attrs",
        [
            {0: 10**10, 1: 10**10, 2: 2 * 10**10, 3: 2 * 10**10},
            {0: np.uint8(20), 1: np.uint8(20), 2: np.uint8(200), 3: np.uint8(200)},
            {0: 1e9, 1: 1e9, 2: 1e9 + 1.0, 3: 1e9 + 1.0},
            {
                0: np.float16(300),
                1: np.float16(300),
                2: np.float16(400),
                3: np.float16(400),
            },
            {0: 1e200, 1: 1e200, 2: 2e200, 3: 2e200},
            {0: -1e308, 1: -1e308, 2: 1e308, 3: 1e308},
            {0: 5e-324, 1: 5e-324, 2: 1e-323, 3: 1e-323},
            {
                0: Decimal("1.5"),
                1: Decimal("1.5"),
                2: Decimal("3.5"),
                3: Decimal("3.5"),
            },
            {
                0: Fraction(1, 3),
                1: Fraction(1, 3),
                2: Fraction(2, 3),
                3: Fraction(2, 3),
            },
        ],
    )
    def test_numeric_assortativity_dtypes_and_precision(self, attrs):
        G = nx.Graph([(0, 1), (2, 3)])
        nx.set_node_attributes(G, attrs, "v")
        assert nx.numeric_assortativity_coefficient(G, "v") == pytest.approx(1.0)

    def test_numeric_assortativity_isolated_extreme_node(self):
        G = nx.Graph([(0, 1), (2, 3)])
        G.add_node(4)
        nx.set_node_attributes(G, {0: 1.0, 1: 1.0, 2: 2.0, 3: 2.0, 4: 1e300}, "v")
        assert nx.numeric_assortativity_coefficient(G, "v") == pytest.approx(1.0)

    def test_numeric_and_attribute_assortativity_generator_nodes(self):
        G = nx.Graph([(0, 1), (2, 3)])
        nx.set_node_attributes(G, {0: 1, 1: 1, 2: 2, 3: 2}, "s")
        assert nx.numeric_assortativity_coefficient(
            G, "s", nodes=(n for n in G)
        ) == pytest.approx(1.0)
        assert nx.attribute_assortativity_coefficient(
            G, "s", nodes=(n for n in G)
        ) == pytest.approx(1.0)

    def test_numeric_assortativity_nodes_subset_external_neighbor_value(self):
        G = nx.Graph([(0, 1), (2, 3)])
        nx.set_node_attributes(G, {0: 2, 1: 4, 2: 3, 3: 3}, "s")
        assert nx.numeric_assortativity_coefficient(
            G, "s", nodes=[0, 3]
        ) == pytest.approx(-1.0)

    def test_numeric_assortativity_directed_star_constant_source(self):
        G = nx.DiGraph([(0, i) for i in range(1, 30)])
        G.nodes[0]["v"] = 500
        for i in range(1, 30):
            G.nodes[i]["v"] = i
        assert math.isnan(nx.numeric_assortativity_coefficient(G, "v"))
        assert math.isnan(nx.numeric_assortativity_coefficient(G.reverse(), "v"))

    def test_attribute_ac_empty_edgeless_and_single_attribute(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")

            # Empty graph (was returning 0.0)
            assert math.isnan(
                nx.attribute_assortativity_coefficient(nx.Graph(), "color")
            )

            # Edgeless graph with node attributes (was emitting RuntimeWarning)
            G_edgeless = nx.Graph()
            G_edgeless.add_nodes_from([0, 1], color="red")
            G_edgeless.add_nodes_from([2, 3], color="blue")
            assert math.isnan(
                nx.attribute_assortativity_coefficient(G_edgeless, "color")
            )

            # Single-attribute graph with edges (s == 1.0 was emitting RuntimeWarning)
            G_single = nx.path_graph(4)
            nx.set_node_attributes(G_single, "red", "color")
            assert math.isnan(nx.attribute_assortativity_coefficient(G_single, "color"))

            # Direct attribute_ac boundary matrices
            for M in (
                np.empty((0, 0)),
                np.zeros((2, 2)),
                np.array([[1.0]]),
                np.array([[0.0, 0.0], [0.0, 5.0]]),
                np.array([[float("nan")]]),
                np.array([[float("inf")]]),
            ):
                assert math.isnan(attribute_ac(M))

    @pytest.mark.parametrize(
        "scale",
        [
            10**400,
            Decimal("1e400"),
            Decimal("1e-400"),
            Fraction(10**400, 1),
            Fraction(1, 10**400),
        ],
    )
    def test_degree_assortativity_extreme_exact_weights(self, scale):
        base_edges = [(0, 1, 1), (1, 2, 2), (2, 3, 1), (0, 2, 3), (0, 0, 1)]
        for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            G_ref = graph_cls()
            G_ext = graph_cls()
            for u, v, w in base_edges:
                G_ref.add_edge(u, v, weight=float(w))
                G_ext.add_edge(u, v, weight=scale * w)
            if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
                G_ref.add_edge(1, 2, weight=1.0)
                G_ext.add_edge(1, 2, weight=scale)

            exp_da = nx.degree_assortativity_coefficient(G_ref, weight="weight")
            exp_dp = nx.degree_pearson_correlation_coefficient(G_ref, weight="weight")
            assert nx.degree_assortativity_coefficient(
                G_ext, weight="weight"
            ) == pytest.approx(exp_da)
            assert nx.degree_pearson_correlation_coefficient(
                G_ext, weight="weight"
            ) == pytest.approx(exp_dp)

            # View parity
            view_ext = nx.subgraph_view(G_ext)
            assert nx.degree_assortativity_coefficient(
                view_ext, weight="weight"
            ) == pytest.approx(exp_da)

        # Negative and zero exact weights
        G_neg_ref = nx.Graph(
            [
                (0, 1, {"weight": 2.0}),
                (1, 2, {"weight": -1.0}),
                (2, 3, {"weight": 0.0}),
                (3, 4, {"weight": 3.0}),
            ]
        )
        G_neg_ext = nx.Graph(
            [
                (0, 1, {"weight": scale * 2}),
                (1, 2, {"weight": -scale}),
                (2, 3, {"weight": scale * 0}),
                (3, 4, {"weight": scale * 3}),
            ]
        )
        assert nx.degree_assortativity_coefficient(
            G_neg_ext, weight="weight"
        ) == pytest.approx(
            nx.degree_assortativity_coefficient(G_neg_ref, weight="weight")
        )

    @pytest.mark.parametrize(
        "attrs",
        [
            {0: 10**400, 1: 10**400, 2: 2 * 10**400, 3: 2 * 10**400},
            {0: 10**400, 1: 10**400, 2: 10**400 + 1, 3: 10**400 + 1},
            {
                0: Decimal("1e400"),
                1: Decimal("1e400"),
                2: Decimal("2e400"),
                3: Decimal("2e400"),
            },
            {
                0: Decimal("1e-400"),
                1: Decimal("1e-400"),
                2: Decimal("2e-400"),
                3: Decimal("2e-400"),
            },
            {
                0: Decimal("1e20"),
                1: Decimal("1e20"),
                2: Decimal("1e20") + 1,
                3: Decimal("1e20") + 1,
            },
            {
                0: Decimal("1e400"),
                1: Decimal("1e400"),
                2: Decimal("1e400") + Decimal("1e380"),
                3: Decimal("1e400") + Decimal("1e380"),
            },
            {
                0: Fraction(10**400, 1),
                1: Fraction(10**400, 1),
                2: Fraction(2 * 10**400, 1),
                3: Fraction(2 * 10**400, 1),
            },
            {
                0: Fraction(1, 10**400),
                1: Fraction(1, 10**400),
                2: Fraction(2, 10**400),
                3: Fraction(2, 10**400),
            },
        ],
    )
    def test_numeric_assortativity_extreme_exact_attributes(self, attrs):
        G = nx.Graph([(0, 1), (2, 3)])
        nx.set_node_attributes(G, attrs, "v")
        assert nx.numeric_assortativity_coefficient(G, "v") == pytest.approx(1.0)
        assert nx.numeric_assortativity_coefficient(
            nx.subgraph_view(G), "v"
        ) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "bad_val",
        [Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), float("inf")],
    )
    def test_numeric_assortativity_nonfinite_returns_nan_without_warnings(
        self, bad_val
    ):
        import warnings

        G = nx.Graph([(0, 1), (2, 3)])
        nx.set_node_attributes(G, {0: bad_val, 1: 1, 2: 2, 3: 2}, "v")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert math.isnan(nx.numeric_assortativity_coefficient(G, "v"))

    @pytest.mark.parametrize(
        "bad_val",
        [Decimal("NaN"), Decimal("sNaN"), np.float32("nan"), float("nan")],
    )
    def test_numeric_assortativity_star_nonfinite_no_quadratic_memory(self, bad_val):
        import tracemalloc
        import warnings

        G = nx.star_graph(1500)
        attrs = {i: i for i in G}
        attrs[0] = bad_val
        nx.set_node_attributes(G, attrs, "v")

        tracemalloc.start()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                res = nx.numeric_assortativity_coefficient(G, "v")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert math.isnan(res)
        # Must not allocate an O(m^2) dense matrix (~72+ MB for star_graph(1500))
        assert peak < 5 * 1024 * 1024

    def test_numeric_assortativity_many_distinct_nans_no_quadratic_memory(self):
        import tracemalloc

        G = nx.path_graph(1500)
        nx.set_node_attributes(G, {i: float("nan") for i in G}, "v")

        tracemalloc.start()
        try:
            res = nx.numeric_assortativity_coefficient(G, "v")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert math.isnan(res)
        assert peak < 5 * 1024 * 1024

    def test_decimal_float_operation_trap(self):
        import decimal

        # Minimal reproducer with ordinary Decimal weights
        G_min = nx.Graph([(0, 1, {"w": Decimal("2")}), (1, 2, {"w": Decimal("3")})])
        G_min_ref = nx.Graph([(0, 1, {"w": 2.0}), (1, 2, {"w": 3.0})])
        exp_min_da = nx.degree_assortativity_coefficient(G_min_ref, weight="w")
        exp_min_dp = nx.degree_pearson_correlation_coefficient(G_min_ref, weight="w")
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            got_da = nx.degree_assortativity_coefficient(G_min, weight="w")
            got_dp = nx.degree_pearson_correlation_coefficient(G_min, weight="w")
        if math.isnan(exp_min_da):
            assert math.isnan(got_da)
        else:
            assert got_da == pytest.approx(exp_min_da)
        if math.isnan(exp_min_dp):
            assert math.isnan(got_dp)
        else:
            assert got_dp == pytest.approx(exp_min_dp)

        # Ordinary and extreme Decimal scales across Graph/DiGraph/MultiGraph/MultiDiGraph
        # with self-loops and disconnected (isolated) nodes
        base_edges = [(0, 1, 1), (1, 2, 2), (2, 3, 1), (0, 2, 3), (0, 0, 1)]
        for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            G_ref = graph_cls()
            G_ref.add_node(99)
            for u, v, w in base_edges:
                G_ref.add_edge(u, v, w=float(w))
            if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
                G_ref.add_edge(1, 2, w=1.0)
            exp_da = nx.degree_assortativity_coefficient(G_ref, weight="w")
            exp_dp = nx.degree_pearson_correlation_coefficient(G_ref, weight="w")

            for scale in (Decimal("1"), Decimal("1e200"), Decimal("1e-200")):
                G_dec = graph_cls()
                G_dec.add_node(99)
                for u, v, w in base_edges:
                    G_dec.add_edge(u, v, w=scale * w)
                if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
                    G_dec.add_edge(1, 2, w=scale)
                with decimal.localcontext() as ctx:
                    ctx.traps[decimal.FloatOperation] = True
                    assert nx.degree_assortativity_coefficient(
                        G_dec, weight="w"
                    ) == pytest.approx(exp_da)
                    assert nx.degree_pearson_correlation_coefficient(
                        G_dec, weight="w"
                    ) == pytest.approx(exp_dp)

        # Mixed Decimal + int / Fraction / float edge weights (both edge orderings)
        for other_cls in (int, Fraction, float):
            for flip in (False, True):
                G_mix = nx.Graph()
                G_ref_m = nx.Graph()
                for idx, (u, v, w) in enumerate(base_edges):
                    use_dec = (idx % 2 == 0) ^ flip
                    G_mix.add_edge(u, v, w=Decimal(w) if use_dec else other_cls(w))
                    G_ref_m.add_edge(u, v, w=float(w))
                exp_m = nx.degree_assortativity_coefficient(G_ref_m, weight="w")
                with decimal.localcontext() as ctx:
                    ctx.traps[decimal.FloatOperation] = True
                    assert nx.degree_assortativity_coefficient(
                        G_mix, weight="w"
                    ) == pytest.approx(exp_m)

        # numeric_assortativity_coefficient: ordinary, extreme, and mixed Decimal attributes
        G_num = nx.Graph([(0, 1), (2, 3), (0, 0)])
        G_num.add_node(4)
        for attrs in (
            {
                0: Decimal("2"),
                1: Decimal("2"),
                2: Decimal("3"),
                3: Decimal("3"),
                4: Decimal("5"),
            },
            {
                0: Decimal("1e200"),
                1: Decimal("1e200"),
                2: Decimal("2e200"),
                3: Decimal("2e200"),
                4: Decimal("3e200"),
            },
            {
                0: Decimal("1e-200"),
                1: Decimal("1e-200"),
                2: Decimal("2e-200"),
                3: Decimal("2e-200"),
                4: Decimal("3e-200"),
            },
            {
                0: Decimal("2"),
                1: Decimal("2"),
                2: Fraction(3, 1),
                3: Fraction(3, 1),
                4: Fraction(5, 1),
            },
            {
                0: Decimal("1e200"),
                1: Decimal("1e200"),
                2: Fraction(2 * 10**200, 1),
                3: Fraction(2 * 10**200, 1),
                4: Decimal("3e200"),
            },
            {0: Decimal("2"), 1: 2.0, 2: 3.0, 3: Decimal("3"), 4: 5.0},
            {0: 2.0, 1: Decimal("2"), 2: Decimal("3"), 3: 3.0, 4: Decimal("5")},
        ):
            nx.set_node_attributes(G_num, attrs, "v")
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                assert nx.numeric_assortativity_coefficient(
                    G_num, "v"
                ) == pytest.approx(1.0)
