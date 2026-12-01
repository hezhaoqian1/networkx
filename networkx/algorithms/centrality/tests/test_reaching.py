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

    def test_extreme_weight_ratios_no_distance_overflow(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # total_weight / 1e-200 = 1e400 overflows naive total_weight / w to inf;
            # shortest path 0 -> 3 -> 2 (cost 2e180) must beat 0 -> 1 -> 2 (cost 1e200)
            G = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e200}),
                    (1, 2, {"weight": 1e-200}),
                    (0, 3, {"weight": 1e-180}),
                    (3, 2, {"weight": 1e-180}),
                ]
            )
            assert nx.local_reaching_centrality(
                G, 0, weight="weight", normalized=False
            ) == pytest.approx(1e200 / 3, rel=1e-12, abs=0)
            assert nx.local_reaching_centrality(
                G, 0, weight="weight", normalized=True
            ) == pytest.approx(4.0 / 3.0, rel=1e-12, abs=0)
            assert nx.global_reaching_centrality(
                G, weight="weight", normalized=True
            ) == pytest.approx(4.0 / 3.0, rel=1e-12, abs=0)

            # MultiDiGraph with the same extreme weight ratio
            MG = nx.MultiDiGraph(G.edges(data=True))
            MG.add_edge(0, 3, weight=1e-210)
            assert nx.local_reaching_centrality(
                MG, 0, weight="weight", normalized=False
            ) == pytest.approx(1e200 / 3, rel=1e-12, abs=0)

            # Span near float64 limits (1e308 vs 1e-300 / 1e-280) and subnormal 5e-324
            G_wide = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": 1e-300}),
                    (0, 3, {"weight": 1e-280}),
                    (3, 2, {"weight": 1e-280}),
                ]
            )
            assert nx.local_reaching_centrality(
                G_wide, 0, weight="weight", normalized=False
            ) == pytest.approx(1e308 / 3, rel=1e-12, abs=0)

            G_sub = nx.DiGraph([(0, 1, {"weight": 5e-324}), (1, 2, {"weight": 5e-324})])
            assert nx.local_reaching_centrality(
                G_sub, 0, weight="weight", normalized=True
            ) == pytest.approx(1.0, rel=1e-12, abs=0)

            G_span = nx.DiGraph([(0, 1, {"weight": 1e308}), (1, 2, {"weight": 5e-324})])
            assert nx.local_reaching_centrality(
                G_span, 0, weight="weight", normalized=False
            ) == pytest.approx(0.75e308, rel=1e-12, abs=0)

            # Exponent span > 2000: 5e-324 alongside 1e305 and 4e307 must not
            # underflow large-weight distances to 0.0 (0->1->2 beats 0->3->2)
            G_fork = nx.DiGraph(
                [
                    (0, 3, {"weight": 1e305}),
                    (3, 2, {"weight": 1e305}),
                    (0, 1, {"weight": 4e307}),
                    (1, 2, {"weight": 4e307}),
                    (2, 4, {"weight": 5e-324}),
                ]
            )
            expected_fork_unnorm = (1e305 + 4e307 + 4e307 + 8e307 / 3) / 4
            expected_fork_norm = expected_fork_unnorm / (8.02e307 / 5)
            assert nx.local_reaching_centrality(
                G_fork, 0, weight="weight", normalized=False
            ) == pytest.approx(expected_fork_unnorm, rel=1e-12, abs=0)
            assert nx.local_reaching_centrality(
                G_fork, 0, weight="weight", normalized=True
            ) == pytest.approx(expected_fork_norm, rel=1e-12, abs=0)
            # global_reaching_centrality must also pick 0->1->2 over 0->3->2
            expected_fork_grc = (
                (expected_fork_unnorm - (4e307 + 2e307) / 4)
                + (expected_fork_unnorm - 5e-324 / 4)
                + (expected_fork_unnorm - (1e305 + 5e304) / 4)
                + expected_fork_unnorm
            ) / (4 * (8.02e307 / 5))
            assert nx.global_reaching_centrality(
                G_fork, weight="weight", normalized=True
            ) == pytest.approx(expected_fork_grc, rel=1e-12, abs=0)

            # 1-hop weak (1e305) vs 2-hop strong (4e307) with subnormal 5e-324
            G_hop = nx.DiGraph(
                [
                    (0, 2, {"weight": 1e305}),
                    (0, 1, {"weight": 4e307}),
                    (1, 2, {"weight": 4e307}),
                    (2, 3, {"weight": 5e-324}),
                ]
            )
            expected_hop_unnorm = (4e307 + 4e307 + 8e307 / 3) / 3
            expected_hop_norm = expected_hop_unnorm / (8.01e307 / 4)
            assert nx.local_reaching_centrality(
                G_hop, 0, weight="weight", normalized=False
            ) == pytest.approx(expected_hop_unnorm, rel=1e-12, abs=0)
            assert nx.local_reaching_centrality(
                G_hop, 0, weight="weight", normalized=True
            ) == pytest.approx(expected_hop_norm, rel=1e-12, abs=0)

            # MultiDiGraph with exponent span > 2000 (parallel weak + strong edges)
            MG_fork = nx.MultiDiGraph(G_fork.edges(data=True))
            MG_fork.add_edge(0, 1, weight=5e-324)
            assert nx.local_reaching_centrality(
                MG_fork, 0, weight="weight", normalized=False
            ) == pytest.approx(expected_fork_unnorm, rel=1e-12, abs=0)
            assert nx.local_reaching_centrality(
                MG_fork, 0, weight="weight", normalized=True
            ) == pytest.approx(expected_fork_unnorm / (8.02e307 / 6), rel=1e-12, abs=0)

    def test_edgeless_graph_with_explicit_paths_weighted(self):
        G = nx.DiGraph()
        G.add_nodes_from([0, 1])
        for normalized in (True, False):
            with pytest.raises(nx.NetworkXError, match="Size of G must be positive"):
                nx.local_reaching_centrality(
                    G, 0, paths={0: [0]}, weight="weight", normalized=normalized
                )

        G1 = nx.DiGraph()
        G1.add_node(0)
        for normalized in (True, False):
            with pytest.raises(nx.NetworkXError, match="Size of G must be positive"):
                nx.local_reaching_centrality(
                    G1, 0, paths={0: [0]}, weight="weight", normalized=normalized
                )

    def test_extreme_weights_no_sum_overflow_and_decimal_fraction(self):
        from fractions import Fraction

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # 1e308 + 7e307: total_weight is finite (1.7e308), but sum(avgw) = 1.85e308
            # overflows to inf -> global_reaching_centrality yields nan without scaling
            G = nx.DiGraph([(0, 1, {"weight": 1e308}), (1, 2, {"weight": 7e307})])
            G_ref = nx.DiGraph([(0, 1, {"weight": 10.0}), (1, 2, {"weight": 7.0})])
            assert nx.local_reaching_centrality(
                G, 0, weight="weight", normalized=True
            ) == pytest.approx(
                nx.local_reaching_centrality(
                    G_ref, 0, weight="weight", normalized=True
                ),
                rel=1e-12,
            )
            assert nx.global_reaching_centrality(
                G, weight="weight", normalized=True
            ) == pytest.approx(
                nx.global_reaching_centrality(G_ref, weight="weight", normalized=True),
                rel=1e-12,
            )
            assert nx.local_reaching_centrality(
                G, 0, weight="weight", normalized=False
            ) == pytest.approx(
                nx.local_reaching_centrality(
                    G_ref, 0, weight="weight", normalized=False
                )
                * 1e307,
                rel=1e-12,
            )
            assert nx.global_reaching_centrality(
                G, weight="weight", normalized=False
            ) == pytest.approx(
                nx.global_reaching_centrality(G_ref, weight="weight", normalized=False)
                * 1e307,
                rel=1e-12,
            )

            # Multiple 1e308 edges whose unscaled total_weight overflows float64
            for graph_cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph):
                G_big = graph_cls(
                    [
                        (0, 1, {"weight": 1e308}),
                        (1, 2, {"weight": 1e308}),
                        (0, 2, {"weight": 1e307}),
                    ]
                )
                G_big_ref = graph_cls(
                    [
                        (0, 1, {"weight": 10.0}),
                        (1, 2, {"weight": 10.0}),
                        (0, 2, {"weight": 1.0}),
                    ]
                )
                if G_big.is_multigraph():
                    G_big.add_edge(0, 1, weight=1e308)
                    G_big_ref.add_edge(0, 1, weight=10.0)
                assert nx.local_reaching_centrality(
                    G_big, 0, weight="weight", normalized=True
                ) == pytest.approx(
                    nx.local_reaching_centrality(
                        G_big_ref, 0, weight="weight", normalized=True
                    ),
                    rel=1e-12,
                )
                assert nx.global_reaching_centrality(
                    G_big, weight="weight", normalized=True
                ) == pytest.approx(
                    nx.global_reaching_centrality(
                        G_big_ref, weight="weight", normalized=True
                    ),
                    rel=1e-12,
                )
                assert nx.local_reaching_centrality(
                    G_big, 0, weight="weight", normalized=False
                ) == pytest.approx(
                    nx.local_reaching_centrality(
                        G_big_ref, 0, weight="weight", normalized=False
                    )
                    * 1e307,
                    rel=1e-12,
                )
                assert nx.global_reaching_centrality(
                    G_big, weight="weight", normalized=False
                ) == pytest.approx(
                    nx.global_reaching_centrality(
                        G_big_ref, weight="weight", normalized=False
                    )
                    * 1e307,
                    rel=1e-12,
                )

            # Subnormal weights: power-of-2 scaling preserves full precision
            G_sub = nx.DiGraph([(0, 1, {"weight": 5e-324}), (1, 2, {"weight": 1e-323})])
            G_sub_ref = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 2.0})])
            assert nx.local_reaching_centrality(
                G_sub, 0, weight="weight", normalized=True
            ) == pytest.approx(
                nx.local_reaching_centrality(
                    G_sub_ref, 0, weight="weight", normalized=True
                ),
                rel=1e-12,
            )
            assert nx.global_reaching_centrality(
                G_sub, weight="weight", normalized=True
            ) == pytest.approx(
                nx.global_reaching_centrality(
                    G_sub_ref, weight="weight", normalized=True
                ),
                rel=1e-12,
            )

            # Disconnected extreme components: unnormalized must not underflow tiny edge
            G_disc = nx.DiGraph([(0, 1, {"weight": 1e200}), (2, 3, {"weight": 1e-200})])
            assert nx.local_reaching_centrality(
                G_disc, 2, weight="weight", normalized=False
            ) == pytest.approx(1e-200 / 3, rel=1e-12, abs=0)

            # Decimal extreme and Fraction weights
            G_dec = nx.DiGraph(
                [
                    (0, 1, {"weight": Decimal("1e308")}),
                    (1, 2, {"weight": Decimal("7e307")}),
                ]
            )
            assert nx.global_reaching_centrality(
                G_dec, weight="weight", normalized=True
            ) == pytest.approx(
                nx.global_reaching_centrality(G_ref, weight="weight", normalized=True),
                rel=1e-12,
            )

            G_frac = nx.DiGraph(
                [
                    (0, 1, {"weight": Fraction(10, 1)}),
                    (1, 2, {"weight": Fraction(7, 1)}),
                ]
            )
            for normalized in (True, False):
                assert nx.global_reaching_centrality(
                    G_frac, weight="weight", normalized=normalized
                ) == pytest.approx(
                    nx.global_reaching_centrality(
                        G_ref, weight="weight", normalized=normalized
                    ),
                    rel=1e-12,
                )

    def test_edgeless_and_single_node_explicit_paths_unweighted(self):
        for graph_cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph):
            for n_nodes in (1, 2):
                G = nx.empty_graph(n_nodes, create_using=graph_cls)
                for normalized in (True, False):
                    with pytest.raises(
                        nx.NetworkXError, match="Size of G must be positive"
                    ):
                        nx.local_reaching_centrality(
                            G,
                            0,
                            paths={0: [0]},
                            weight=None,
                            normalized=normalized,
                        )
