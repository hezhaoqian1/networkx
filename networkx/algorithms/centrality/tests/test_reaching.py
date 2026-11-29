"""Unit tests for the :mod:`networkx.algorithms.centrality.reaching` module."""

import warnings
from decimal import Decimal

import pytest

import networkx as nx


class TestGlobalReachingCentrality:
    """Unit tests for the global reaching centrality function."""

    def test_non_positive_weights(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.DiGraph()
            nx.global_reaching_centrality(G, weight="weight")

    def test_negatively_weighted(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph()
            G.add_weighted_edges_from([(0, 1, -2), (1, 2, +1)])
            nx.global_reaching_centrality(G, weight="weight")

    def test_directed_star(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(1, 2, 0.5), (1, 3, 0.5)])
        grc = nx.global_reaching_centrality
        assert grc(G, normalized=False, weight="weight") == 0.5
        assert grc(G) == 1

    def test_undirected_unweighted_star(self):
        G = nx.star_graph(2)
        grc = nx.global_reaching_centrality
        assert grc(G, normalized=False, weight=None) == 0.25

    def test_undirected_weighted_star(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(1, 2, 1), (1, 3, 2)])
        grc = nx.global_reaching_centrality
        assert grc(G, normalized=False, weight="weight") == 0.375

    def test_cycle_directed_unweighted(self):
        G = nx.DiGraph()
        G.add_edge(1, 2)
        G.add_edge(2, 1)
        assert nx.global_reaching_centrality(G, weight=None) == 0

    def test_cycle_undirected_unweighted(self):
        G = nx.Graph()
        G.add_edge(1, 2)
        assert nx.global_reaching_centrality(G, weight=None) == 0

    def test_cycle_directed_weighted(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(1, 2, 1), (2, 1, 1)])
        assert nx.global_reaching_centrality(G) == 0

    def test_cycle_undirected_weighted(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=1)
        grc = nx.global_reaching_centrality
        assert grc(G, normalized=False) == 0

    def test_directed_weighted(self):
        G = nx.DiGraph()
        G.add_edge("A", "B", weight=5)
        G.add_edge("B", "C", weight=1)
        G.add_edge("B", "D", weight=0.25)
        G.add_edge("D", "E", weight=1)

        denom = len(G) - 1
        A_local = sum([5, 3, 2.625, 2.0833333333333]) / denom
        B_local = sum([1, 0.25, 0.625]) / denom
        C_local = 0
        D_local = sum([1]) / denom
        E_local = 0

        local_reach_ctrs = [A_local, C_local, B_local, D_local, E_local]
        max_local = max(local_reach_ctrs)
        expected = sum(max_local - lrc for lrc in local_reach_ctrs) / denom
        grc = nx.global_reaching_centrality
        actual = grc(G, normalized=False, weight="weight")
        assert expected == pytest.approx(actual, abs=1e-7)

    def test_single_node_with_cycle(self):
        G = nx.DiGraph([(1, 1)])
        with pytest.raises(nx.NetworkXError, match="local_reaching_centrality"):
            nx.global_reaching_centrality(G)

    def test_single_node_with_weighted_cycle(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(1, 1, 2)])
        with pytest.raises(nx.NetworkXError, match="local_reaching_centrality"):
            nx.global_reaching_centrality(G, weight="weight")

    def test_missing_weight_attribute_defaults_to_one(self):
        G_missing = nx.DiGraph([(0, 1, {"weight": 2}), (1, 2)])
        G_explicit = nx.DiGraph([(0, 1, {"weight": 2}), (1, 2, {"weight": 1})])
        for normalized in (True, False):
            assert nx.global_reaching_centrality(
                G_missing, weight="weight", normalized=normalized
            ) == pytest.approx(
                nx.global_reaching_centrality(
                    G_explicit, weight="weight", normalized=normalized
                ),
                abs=1e-12,
            )

    @pytest.mark.parametrize(
        "bad_weight",
        [
            0,
            -1,
            float("nan"),
            float("inf"),
            float("-inf"),
            None,
            Decimal("sNaN"),
            Decimal("NaN"),
            Decimal("Infinity"),
            "2.5",
        ],
    )
    def test_invalid_weights_mixed_with_positive(self, bad_weight):
        G = nx.DiGraph([(0, 1, {"weight": 2}), (1, 2, {"weight": bad_weight})])
        with pytest.raises(nx.NetworkXError):
            nx.global_reaching_centrality(G, weight="weight")

    def test_decimal_weights(self):
        G_dec = nx.DiGraph(
            [(0, 1, {"weight": Decimal("1.5")}), (1, 2, {"weight": Decimal("2.5")})]
        )
        G_flt = nx.DiGraph([(0, 1, {"weight": 1.5}), (1, 2, {"weight": 2.5})])
        for normalized in (True, False):
            assert nx.global_reaching_centrality(
                G_dec, weight="weight", normalized=normalized
            ) == pytest.approx(
                nx.global_reaching_centrality(
                    G_flt, weight="weight", normalized=normalized
                ),
                abs=1e-12,
            )

    def test_float16_no_overflow(self):
        np = pytest.importorskip("numpy")
        w = np.float16(40000)
        G_f16 = nx.DiGraph([(0, 1, {"weight": w}), (1, 2, {"weight": w})])
        G_flt = nx.DiGraph([(0, 1, {"weight": float(w)}), (1, 2, {"weight": float(w)})])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for normalized in (True, False):
                assert nx.global_reaching_centrality(
                    G_f16, weight="weight", normalized=normalized
                ) == pytest.approx(
                    nx.global_reaching_centrality(
                        G_flt, weight="weight", normalized=normalized
                    ),
                    rel=1e-12,
                )

    def test_multidigraph_weighted(self):
        MG = nx.MultiDiGraph([(0, 1, {"weight": 2})])
        DG = nx.DiGraph([(0, 1, {"weight": 2})])
        for normalized in (True, False):
            assert nx.global_reaching_centrality(
                MG, weight="weight", normalized=normalized
            ) == pytest.approx(
                nx.global_reaching_centrality(
                    DG, weight="weight", normalized=normalized
                ),
                abs=1e-12,
            )


class TestLocalReachingCentrality:
    """Unit tests for the local reaching centrality function."""

    def test_non_positive_weights(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.DiGraph()
            G.add_weighted_edges_from([(0, 1, 0)])
            nx.local_reaching_centrality(G, 0, weight="weight")

    def test_negatively_weighted(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph()
            G.add_weighted_edges_from([(0, 1, -2), (1, 2, +1)])
            nx.local_reaching_centrality(G, 0, weight="weight")

    def test_undirected_unweighted_star(self):
        G = nx.star_graph(2)
        grc = nx.local_reaching_centrality
        assert grc(G, 1, weight=None, normalized=False) == 0.75

    def test_undirected_weighted_star(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(1, 2, 1), (1, 3, 2)])
        centrality = nx.local_reaching_centrality(
            G, 1, normalized=False, weight="weight"
        )
        assert centrality == 1.5

    def test_undirected_weighted_normalized(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(1, 2, 1), (1, 3, 2)])
        centrality = nx.local_reaching_centrality(
            G, 1, normalized=True, weight="weight"
        )
        assert centrality == 1.0

    def test_single_node_with_cycle(self):
        G = nx.DiGraph([(1, 1)])
        with pytest.raises(nx.NetworkXError, match="local_reaching_centrality"):
            nx.local_reaching_centrality(G, 1)

    def test_single_node_with_weighted_cycle(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(1, 1, 2)])
        with pytest.raises(nx.NetworkXError, match="local_reaching_centrality"):
            nx.local_reaching_centrality(G, 1, weight="weight")

    def test_missing_weight_attribute_defaults_to_one(self):
        G_missing = nx.DiGraph([(0, 1, {"weight": 2}), (1, 2)])
        G_explicit = nx.DiGraph([(0, 1, {"weight": 2}), (1, 2, {"weight": 1})])
        for normalized in (True, False):
            assert nx.local_reaching_centrality(
                G_missing, 0, weight="weight", normalized=normalized
            ) == pytest.approx(
                nx.local_reaching_centrality(
                    G_explicit, 0, weight="weight", normalized=normalized
                ),
                abs=1e-12,
            )

    @pytest.mark.parametrize(
        "bad_weight",
        [
            0,
            -1,
            float("nan"),
            float("inf"),
            float("-inf"),
            None,
            Decimal("sNaN"),
            Decimal("NaN"),
            Decimal("Infinity"),
            "2.5",
        ],
    )
    def test_invalid_weights_mixed_with_positive(self, bad_weight):
        G = nx.DiGraph([(0, 1, {"weight": 2}), (1, 2, {"weight": bad_weight})])
        with pytest.raises(nx.NetworkXError):
            nx.local_reaching_centrality(G, 0, weight="weight")

    def test_decimal_and_float16_weights(self):
        G_dec = nx.MultiDiGraph(
            [
                (0, 1, {"weight": Decimal("1.5")}),
                (0, 1, {"weight": Decimal("2.5")}),
                (1, 2, {"weight": Decimal("1.5")}),
            ]
        )
        G_flt = nx.MultiDiGraph(
            [(0, 1, {"weight": 1.5}), (0, 1, {"weight": 2.5}), (1, 2, {"weight": 1.5})]
        )
        for normalized in (True, False):
            assert nx.local_reaching_centrality(
                G_dec, 0, weight="weight", normalized=normalized
            ) == pytest.approx(
                nx.local_reaching_centrality(
                    G_flt, 0, weight="weight", normalized=normalized
                ),
                abs=1e-12,
            )

        np = pytest.importorskip("numpy")
        w = np.float16(40000)
        MG_f16 = nx.MultiDiGraph(
            [(0, 1, {"weight": w}), (0, 1, {"weight": w}), (1, 2, {"weight": w})]
        )
        MG_flt = nx.MultiDiGraph(
            [
                (0, 1, {"weight": float(w)}),
                (0, 1, {"weight": float(w)}),
                (1, 2, {"weight": float(w)}),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for normalized in (True, False):
                assert nx.local_reaching_centrality(
                    MG_f16, 0, weight="weight", normalized=normalized
                ) == pytest.approx(
                    nx.local_reaching_centrality(
                        MG_flt, 0, weight="weight", normalized=normalized
                    ),
                    rel=1e-12,
                )

    def test_multigraph_weighted(self):
        MG = nx.MultiDiGraph([(0, 1, {"weight": 2})])
        assert nx.local_reaching_centrality(
            MG, 0, weight="weight", normalized=True
        ) == pytest.approx(1.0, abs=1e-12)
        assert nx.local_reaching_centrality(
            MG, 0, weight="weight", normalized=False
        ) == pytest.approx(2.0, abs=1e-12)

        # Parallel edges: shortest path uses strongest (weight=4) edge; missing defaults to 1
        MG2 = nx.MultiDiGraph([(0, 1, {"weight": 1}), (0, 1, {"weight": 4}), (1, 2)])
        # paths from 0: [0] -> 0, [0, 1] -> 4, [0, 1, 2] -> (4 + 1) / 2 = 2.5
        # unnormalized lrc = (4 + 2.5) / 2 = 3.25
        # norm = (1 + 4 + 1) / 3 = 2.0 -> normalized lrc = 3.25 / 2.0 = 1.625
        assert nx.local_reaching_centrality(
            MG2, 0, weight="weight", normalized=False
        ) == pytest.approx(3.25, abs=1e-12)
        assert nx.local_reaching_centrality(
            MG2, 0, weight="weight", normalized=True
        ) == pytest.approx(1.625, abs=1e-12)

        # Undirected MultiGraph with parallel edges
        UG = nx.MultiGraph([(0, 1, {"weight": 1}), (0, 1, {"weight": 3})])
        assert nx.local_reaching_centrality(
            UG, 0, weight="weight", normalized=False
        ) == pytest.approx(3.0, abs=1e-12)
        assert nx.local_reaching_centrality(
            UG, 0, weight="weight", normalized=True
        ) == pytest.approx(1.5, abs=1e-12)
