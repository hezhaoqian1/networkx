import math
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx


class TestAverageNeighbor:
    def test_degree_p4(self):
        G = nx.path_graph(4)
        answer = {0: 2, 1: 1.5, 2: 1.5, 3: 2}
        nd = nx.average_neighbor_degree(G)
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_neighbor_degree(D)
        assert nd == answer

        D = nx.DiGraph(G.edges(data=True))
        nd = nx.average_neighbor_degree(D)
        assert nd == {0: 1, 1: 1, 2: 0, 3: 0}
        nd = nx.average_neighbor_degree(D, "in", "out")
        assert nd == {0: 0, 1: 1, 2: 1, 3: 1}
        nd = nx.average_neighbor_degree(D, "out", "in")
        assert nd == {0: 1, 1: 1, 2: 1, 3: 0}
        nd = nx.average_neighbor_degree(D, "in", "in")
        assert nd == {0: 0, 1: 0, 2: 1, 3: 1}

    def test_degree_p4_weighted(self):
        G = nx.path_graph(4)
        G[1][2]["weight"] = 4
        answer = {0: 2, 1: 1.8, 2: 1.8, 3: 2}
        nd = nx.average_neighbor_degree(G, weight="weight")
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_neighbor_degree(D, weight="weight")
        assert nd == answer

        D = nx.DiGraph(G.edges(data=True))
        nd = nx.average_neighbor_degree(D, weight="weight")
        assert nd == {0: 1, 1: 1, 2: 0, 3: 0}
        nd = nx.average_neighbor_degree(D, "out", "out", weight="weight")
        assert nd == {0: 1, 1: 1, 2: 0, 3: 0}
        nd = nx.average_neighbor_degree(D, "in", "in", weight="weight")
        assert nd == {0: 0, 1: 0, 2: 1, 3: 1}
        nd = nx.average_neighbor_degree(D, "in", "out", weight="weight")
        assert nd == {0: 0, 1: 1, 2: 1, 3: 1}
        nd = nx.average_neighbor_degree(D, "out", "in", weight="weight")
        assert nd == {0: 1, 1: 1, 2: 1, 3: 0}
        nd = nx.average_neighbor_degree(D, source="in+out", weight="weight")
        assert nd == {0: 1.0, 1: 1.0, 2: 0.8, 3: 1.0}
        nd = nx.average_neighbor_degree(D, target="in+out", weight="weight")
        assert nd == {0: 2.0, 1: 2.0, 2: 1.0, 3: 0.0}

        D = G.to_directed()
        nd = nx.average_neighbor_degree(D, weight="weight")
        assert nd == answer
        nd = nx.average_neighbor_degree(D, source="out", target="out", weight="weight")
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_neighbor_degree(D, source="in", target="in", weight="weight")
        assert nd == answer

    def test_degree_k4(self):
        G = nx.complete_graph(4)
        answer = {0: 3, 1: 3, 2: 3, 3: 3}
        nd = nx.average_neighbor_degree(G)
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_neighbor_degree(D)
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_neighbor_degree(D)
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_neighbor_degree(D, source="in", target="in")
        assert nd == answer

    def test_degree_k4_nodes(self):
        G = nx.complete_graph(4)
        answer = {1: 3.0, 2: 3.0}
        nd = nx.average_neighbor_degree(G, nodes=[1, 2])
        assert nd == answer

    def test_degree_barrat(self):
        G = nx.star_graph(5)
        G.add_edges_from([(5, 6), (5, 7), (5, 8), (5, 9)])
        G[0][5]["weight"] = 5
        nd = nx.average_neighbor_degree(G)[5]
        assert nd == 1.8
        nd = nx.average_neighbor_degree(G, weight="weight")[5]
        assert nd == pytest.approx(3.222222, abs=1e-5)

    def test_error_invalid_source_target(self):
        G = nx.path_graph(4)
        with pytest.raises(nx.NetworkXError):
            nx.average_neighbor_degree(G, "error")
        with pytest.raises(nx.NetworkXError):
            nx.average_neighbor_degree(G, "in", "error")
        G = G.to_directed()
        with pytest.raises(nx.NetworkXError):
            nx.average_neighbor_degree(G, "error")
        with pytest.raises(nx.NetworkXError):
            nx.average_neighbor_degree(G, "in", "error")

    def test_multigraph_unweighted(self):
        G = nx.MultiGraph([(0, 1), (0, 1), (0, 1)])
        assert nx.average_neighbor_degree(G) == {0: 3.0, 1: 3.0}

        G2 = nx.MultiGraph([(0, 1), (0, 1), (0, 2)])
        nd = nx.average_neighbor_degree(G2)
        assert nd == {0: pytest.approx(5 / 3), 1: 3.0, 2: 3.0}

    def test_multigraph_weighted(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1, weight=10)
        G.add_edge(0, 1, weight=20)
        G.add_edge(0, 2, weight=1)
        nd = nx.average_neighbor_degree(G, weight="weight")
        assert nd == {0: pytest.approx(61 / 31), 1: 3.0, 2: 3.0}

    def test_multigraph_edge_key_equals_weight(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1, key="weight", weight=10)
        assert nx.average_neighbor_degree(G, weight="weight") == {0: 1.0, 1: 1.0}

    def test_multidigraph(self):
        D = nx.MultiDiGraph([(0, 1), (0, 1), (0, 1), (1, 2)])
        assert nx.average_neighbor_degree(D, source="out", target="out") == {
            0: 1.0,
            1: 0.0,
            2: 0.0,
        }
        Dw = nx.MultiDiGraph()
        Dw.add_edge(0, 1, weight=10)
        Dw.add_edge(0, 1, weight=20)
        Dw.add_edge(0, 2, weight=1)
        nd = nx.average_neighbor_degree(Dw, source="out", target="in", weight="weight")
        assert nd == {0: pytest.approx(61 / 31), 1: 0.0, 2: 0.0}

    def test_undirected_selfloop(self):
        assert nx.average_neighbor_degree(nx.Graph([(0, 0)])) == {0: 2.0}

        G = nx.Graph([(0, 0, {"weight": 100}), (0, 1, {"weight": 1})])
        nd = nx.average_neighbor_degree(G, weight="weight")
        assert nd == {0: pytest.approx(601 / 201), 1: 3.0}

        MG = nx.MultiGraph([(0, 0), (0, 0), (0, 1)])
        assert nx.average_neighbor_degree(MG) == {0: pytest.approx(21 / 5), 1: 5.0}

    def test_uint8_weights(self):
        np = pytest.importorskip("numpy")
        G = nx.Graph(
            [
                (0, 1, {"weight": np.uint8(200)}),
                (0, 2, {"weight": np.uint8(200)}),
            ]
        )
        assert nx.average_neighbor_degree(G, weight="weight") == {
            0: 1.0,
            1: 2.0,
            2: 2.0,
        }

    @pytest.mark.parametrize("w", [1e308, 5e-324])
    def test_extreme_float_weights(self, w):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, w, "weight")
        assert nx.average_neighbor_degree(G, weight="weight") == {
            0: 2.0,
            1: 1.5,
            2: 1.5,
            3: 2.0,
        }
        Gsl = nx.Graph([(0, 0, {"weight": w})])
        assert nx.average_neighbor_degree(Gsl, weight="weight") == {0: 2.0}

    @pytest.mark.parametrize("cls", [Decimal, Fraction])
    def test_decimal_and_fraction_weights(self, cls):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, cls(1), "weight")
        G[1][2]["weight"] = cls(4)
        assert nx.average_neighbor_degree(G, weight="weight") == {
            0: 2.0,
            1: pytest.approx(1.8),
            2: pytest.approx(1.8),
            3: 2.0,
        }

    def test_single_node_and_generator_nodes(self):
        G = nx.path_graph(3)
        assert nx.average_neighbor_degree(G, nodes=0) == {0: 2.0}
        nd = nx.average_neighbor_degree(G, nodes=(n for n in [2, 0]))
        assert list(nd.items()) == [(2, 2.0), (0, 2.0)]

    def test_weight_none_ignores_none_attribute(self):
        G = nx.path_graph(4)
        G[1][2][None] = 999
        assert nx.average_neighbor_degree(G, weight=None) == {
            0: 2.0,
            1: 1.5,
            2: 1.5,
            3: 2.0,
        }

    def test_nan_weights_propagate(self):
        G_single = nx.Graph([(0, 1, {"weight": float("nan")})])
        nd_single = nx.average_neighbor_degree(G_single, weight="weight")
        assert math.isnan(nd_single[0])
        assert math.isnan(nd_single[1])

        G_mixed = nx.Graph(
            [
                (0, 1, {"weight": 1.0}),
                (0, 2, {"weight": float("nan")}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        nd_mixed = nx.average_neighbor_degree(G_mixed, weight="weight")
        assert math.isnan(nd_mixed[0])
        assert nd_mixed[1] == 2.0
        assert math.isnan(nd_mixed[2])

        D = nx.DiGraph([(0, 1, {"weight": float("nan")})])
        nd_dir = nx.average_neighbor_degree(
            D, source="in", target="out", weight="weight"
        )
        assert nd_dir[0] == 0.0
        assert math.isnan(nd_dir[1])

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
    def test_extreme_exact_weights(self, scale):
        # Undirected Graph with self-loop
        G_ref = nx.Graph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 4.0}),
                (2, 3, {"weight": 1.0}),
                (0, 0, {"weight": 2.0}),
            ]
        )
        G_ext = nx.Graph(
            [
                (0, 1, {"weight": scale}),
                (1, 2, {"weight": scale * 4}),
                (2, 3, {"weight": scale}),
                (0, 0, {"weight": scale * 2}),
            ]
        )
        expected = nx.average_neighbor_degree(G_ref, weight="weight")
        got = nx.average_neighbor_degree(G_ext, weight="weight")
        assert got == pytest.approx(expected)
        assert nx.average_neighbor_degree(
            nx.subgraph_view(G_ext), weight="weight"
        ) == pytest.approx(expected)

        # MultiGraph and MultiDiGraph across source/target modes
        for graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
            M_ref = graph_cls()
            M_ext = graph_cls()
            for u, v, w in [(0, 1, 10), (0, 1, 20), (0, 2, 1), (1, 2, 3), (0, 0, 2)]:
                M_ref.add_edge(u, v, weight=float(w))
                M_ext.add_edge(u, v, weight=scale * w)
            if M_ref.is_directed():
                for src in ("in", "out", "in+out"):
                    for tgt in ("in", "out", "in+out"):
                        assert nx.average_neighbor_degree(
                            M_ext, source=src, target=tgt, weight="weight"
                        ) == pytest.approx(
                            nx.average_neighbor_degree(
                                M_ref, source=src, target=tgt, weight="weight"
                            )
                        )
            else:
                assert nx.average_neighbor_degree(
                    M_ext, weight="weight"
                ) == pytest.approx(nx.average_neighbor_degree(M_ref, weight="weight"))

        # Cancelling negative exact weights and zero weights
        G_neg = nx.Graph(
            [
                (0, 1, {"weight": scale}),
                (0, 2, {"weight": -scale}),
                (1, 3, {"weight": scale * 0}),
            ]
        )
        assert nx.average_neighbor_degree(G_neg, weight="weight") == {
            0: 0.0,
            1: 2.0,
            2: 2.0,
            3: 0.0,
        }

    @pytest.mark.parametrize("bad_dec", [Decimal("NaN"), Decimal("sNaN")])
    def test_decimal_nan_weights_propagate(self, bad_dec):
        G = nx.Graph([(0, 1, {"weight": bad_dec}), (1, 2, {"weight": Decimal("1")})])
        nd = nx.average_neighbor_degree(G, weight="weight")
        assert math.isnan(nd[0])
        assert math.isnan(nd[1])
        assert nd[2] == 2.0

    def test_decimal_float_operation_trap(self):
        import decimal

        # Minimal reproducer with ordinary Decimal weights
        G_min = nx.Graph([(0, 1, {"w": Decimal("2")}), (1, 2, {"w": Decimal("3")})])
        G_min_ref = nx.Graph([(0, 1, {"w": 2.0}), (1, 2, {"w": 3.0})])
        exp_min = nx.average_neighbor_degree(G_min_ref, weight="w")
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            assert nx.average_neighbor_degree(G_min, weight="w") == pytest.approx(
                exp_min
            )

        # Ordinary and extreme Decimal scales across Graph/DiGraph/MultiGraph/MultiDiGraph
        # with self-loops and disconnected (isolated) nodes
        base_edges = [(0, 1, 2), (1, 2, 3), (2, 3, 1), (0, 0, 2)]
        for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            G_ref = graph_cls()
            G_ref.add_node(99)
            for u, v, w in base_edges:
                G_ref.add_edge(u, v, w=float(w))
            if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
                G_ref.add_edge(0, 1, w=4.0)

            for scale in (Decimal("1"), Decimal("1e200"), Decimal("1e-200")):
                G_dec = graph_cls()
                G_dec.add_node(99)
                for u, v, w in base_edges:
                    G_dec.add_edge(u, v, w=scale * w)
                if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
                    G_dec.add_edge(0, 1, w=scale * 4)

                with decimal.localcontext() as ctx:
                    ctx.traps[decimal.FloatOperation] = True
                    if G_dec.is_directed():
                        for src in ("in", "out", "in+out"):
                            for tgt in ("in", "out", "in+out"):
                                assert nx.average_neighbor_degree(
                                    G_dec, source=src, target=tgt, weight="w"
                                ) == pytest.approx(
                                    nx.average_neighbor_degree(
                                        G_ref, source=src, target=tgt, weight="w"
                                    )
                                )
                    else:
                        assert nx.average_neighbor_degree(
                            G_dec, weight="w"
                        ) == pytest.approx(
                            nx.average_neighbor_degree(G_ref, weight="w")
                        )

        # Mixed Decimal + int / Fraction / float edge weights (both orderings)
        for other_cls in (int, Fraction, float):
            for flip in (False, True):
                G_mix = nx.Graph()
                G_ref_m = nx.Graph()
                for idx, (u, v, w) in enumerate(base_edges):
                    use_dec = (idx % 2 == 0) ^ flip
                    G_mix.add_edge(u, v, w=Decimal(w) if use_dec else other_cls(w))
                    G_ref_m.add_edge(u, v, w=float(w))
                exp_m = nx.average_neighbor_degree(G_ref_m, weight="w")
                with decimal.localcontext() as ctx:
                    ctx.traps[decimal.FloatOperation] = True
                    assert nx.average_neighbor_degree(
                        G_mix, weight="w"
                    ) == pytest.approx(exp_m)
