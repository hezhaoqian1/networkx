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
