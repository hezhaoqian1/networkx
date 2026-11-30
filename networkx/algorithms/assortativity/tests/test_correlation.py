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
