import math
from decimal import Decimal
from fractions import Fraction
from itertools import permutations

import pytest

import networkx as nx


class TestNeighborConnectivity:
    def test_degree_p4(self):
        G = nx.path_graph(4)
        answer = {1: 2.0, 2: 1.5}
        nd = nx.average_degree_connectivity(G)
        assert nd == answer

        D = G.to_directed()
        answer = {2: 2.0, 4: 1.5}
        nd = nx.average_degree_connectivity(D)
        assert nd == answer

        answer = {1: 2.0, 2: 1.5}
        D = G.to_directed()
        nd = nx.average_degree_connectivity(D, source="in", target="in")
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_degree_connectivity(D, source="in", target="in")
        assert nd == answer

    def test_degree_p4_weighted(self):
        G = nx.path_graph(4)
        G[1][2]["weight"] = 4
        answer = {1: 2.0, 2: 1.8}
        nd = nx.average_degree_connectivity(G, weight="weight")
        assert nd == answer
        answer = {1: 2.0, 2: 1.5}
        nd = nx.average_degree_connectivity(G)
        assert nd == answer

        D = G.to_directed()
        answer = {2: 2.0, 4: 1.8}
        nd = nx.average_degree_connectivity(D, weight="weight")
        assert nd == answer

        answer = {1: 2.0, 2: 1.8}
        D = G.to_directed()
        nd = nx.average_degree_connectivity(
            D, weight="weight", source="in", target="in"
        )
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_degree_connectivity(
            D, source="in", target="out", weight="weight"
        )
        assert nd == answer

    def test_weight_keyword(self):
        G = nx.path_graph(4)
        G[1][2]["other"] = 4
        answer = {1: 2.0, 2: 1.8}
        nd = nx.average_degree_connectivity(G, weight="other")
        assert nd == answer
        answer = {1: 2.0, 2: 1.5}
        nd = nx.average_degree_connectivity(G, weight=None)
        assert nd == answer

        D = G.to_directed()
        answer = {2: 2.0, 4: 1.8}
        nd = nx.average_degree_connectivity(D, weight="other")
        assert nd == answer

        answer = {1: 2.0, 2: 1.8}
        D = G.to_directed()
        nd = nx.average_degree_connectivity(D, weight="other", source="in", target="in")
        assert nd == answer

        D = G.to_directed()
        nd = nx.average_degree_connectivity(D, weight="other", source="in", target="in")
        assert nd == answer

    def test_degree_barrat(self):
        G = nx.star_graph(5)
        G.add_edges_from([(5, 6), (5, 7), (5, 8), (5, 9)])
        G[0][5]["weight"] = 5
        nd = nx.average_degree_connectivity(G)[5]
        assert nd == 1.8
        nd = nx.average_degree_connectivity(G, weight="weight")[5]
        assert nd == pytest.approx(3.222222, abs=1e-5)

    def test_zero_deg(self):
        G = nx.DiGraph()
        G.add_edge(1, 2)
        G.add_edge(1, 3)
        G.add_edge(1, 4)
        c = nx.average_degree_connectivity(G)
        assert c == {1: 0, 3: 1}
        c = nx.average_degree_connectivity(G, source="in", target="in")
        assert c == {0: 0, 1: 0}
        c = nx.average_degree_connectivity(G, source="in", target="out")
        assert c == {0: 0, 1: 3}
        c = nx.average_degree_connectivity(G, source="in", target="in+out")
        assert c == {0: 0, 1: 3}
        c = nx.average_degree_connectivity(G, source="out", target="out")
        assert c == {0: 0, 3: 0}
        c = nx.average_degree_connectivity(G, source="out", target="in")
        assert c == {0: 0, 3: 1}
        c = nx.average_degree_connectivity(G, source="out", target="in+out")
        assert c == {0: 0, 3: 1}

    def test_in_out_weight(self):
        G = nx.DiGraph()
        G.add_edge(1, 2, weight=1)
        G.add_edge(1, 3, weight=1)
        G.add_edge(3, 1, weight=1)
        for s, t in permutations(["in", "out", "in+out"], 2):
            c = nx.average_degree_connectivity(G, source=s, target=t)
            cw = nx.average_degree_connectivity(G, source=s, target=t, weight="weight")
            assert c == cw

    def test_invalid_source(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.DiGraph()
            nx.average_degree_connectivity(G, source="bogus")

    def test_invalid_target(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.DiGraph()
            nx.average_degree_connectivity(G, target="bogus")

    def test_invalid_undirected_graph(self):
        G = nx.Graph()
        with pytest.raises(nx.NetworkXError):
            nx.average_degree_connectivity(G, target="bogus")
        with pytest.raises(nx.NetworkXError):
            nx.average_degree_connectivity(G, source="bogus")

    def test_single_node(self):
        # TODO Is this really the intended behavior for providing a
        # single node as the argument `nodes`? Shouldn't the function
        # just return the connectivity value itself?
        G = nx.trivial_graph()
        conn = nx.average_degree_connectivity(G, nodes=0)
        assert conn == {0: 0}

    def test_multigraph_unweighted(self):
        G = nx.MultiGraph([(0, 1), (0, 1), (0, 1)])
        assert nx.average_degree_connectivity(G) == {3: 3.0}

    def test_multigraph_weighted(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1, weight=10)
        G.add_edge(0, 1, weight=20)
        G.add_edge(0, 2, weight=1)
        assert nx.average_degree_connectivity(G, weight="weight") == {
            3: pytest.approx(61 / 31),
            2: 3.0,
            1: 3.0,
        }

    def test_multigraph_edge_key_equals_weight(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1, key="weight", weight=10)
        assert nx.average_degree_connectivity(G, weight="weight") == {1: 1.0}

    def test_multidigraph(self):
        D = nx.MultiDiGraph([(0, 1), (0, 1), (0, 1), (1, 2)])
        assert nx.average_degree_connectivity(D, source="out", target="out") == {
            3: 1.0,
            1: 0.0,
            0: 0.0,
        }
        Dw = nx.MultiDiGraph()
        Dw.add_edge(0, 1, weight=10)
        Dw.add_edge(0, 1, weight=20)
        Dw.add_edge(0, 2, weight=1)
        assert nx.average_degree_connectivity(
            Dw, source="out", target="in", weight="weight"
        ) == {3: pytest.approx(61 / 31), 0: 0.0}

    def test_undirected_selfloop(self):
        assert nx.average_degree_connectivity(nx.Graph([(0, 0)])) == {2: 2.0}

        G = nx.Graph([(0, 0, {"weight": 100}), (0, 1, {"weight": 1})])
        assert nx.average_degree_connectivity(G, weight="weight") == {
            3: pytest.approx(601 / 201),
            1: 3.0,
        }

    def test_uint8_weights(self):
        np = pytest.importorskip("numpy")
        G = nx.Graph(
            [
                (0, 1, {"weight": np.uint8(200)}),
                (0, 2, {"weight": np.uint8(200)}),
            ]
        )
        assert nx.average_degree_connectivity(G, weight="weight") == {2: 1.0, 1: 2.0}

    @pytest.mark.parametrize("w", [1e308, 5e-324])
    def test_extreme_float_weights(self, w):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, w, "weight")
        assert nx.average_degree_connectivity(G, weight="weight") == {1: 2.0, 2: 1.5}
        Gsl = nx.Graph([(0, 0, {"weight": w})])
        assert nx.average_degree_connectivity(Gsl, weight="weight") == {2: 2.0}

    @pytest.mark.parametrize("cls", [Decimal, Fraction])
    def test_decimal_and_fraction_weights(self, cls):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, cls(1), "weight")
        G[1][2]["weight"] = cls(4)
        assert nx.average_degree_connectivity(G, weight="weight") == {
            1: 2.0,
            2: pytest.approx(1.8),
        }

    def test_weight_none_ignores_none_attribute(self):
        G = nx.path_graph(4)
        G[1][2][None] = 999
        assert nx.average_degree_connectivity(G, weight=None) == {1: 2.0, 2: 1.5}

    def test_generator_nodes(self):
        G = nx.path_graph(4)
        assert nx.average_degree_connectivity(G, nodes=(n for n in [0, 1])) == {
            1: 2.0,
            2: 1.5,
        }

    def test_nan_weights_propagate(self):
        G_single = nx.Graph([(0, 1, {"weight": float("nan")})])
        res_single = nx.average_degree_connectivity(G_single, weight="weight")
        assert math.isnan(res_single[1])

        G_mixed = nx.Graph(
            [
                (0, 1, {"weight": 1.0}),
                (0, 2, {"weight": float("nan")}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        res_mixed = nx.average_degree_connectivity(G_mixed, weight="weight")
        assert math.isnan(res_mixed[2])

        D = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (2, 0, {"weight": float("nan")}),
            ]
        )
        res_dir = nx.average_degree_connectivity(
            D, source="in+out", target="in+out", weight="weight"
        )
        assert math.isnan(res_dir[2])

    def test_cancelling_and_tiny_weights_same_degree(self):
        # Cancelling (+1e100, -1e100) degree-2 node must not underflow a
        # tiny (1e-300) degree-2 node in either node order.
        for nodes_order in ([0, 3], [3, 0]):
            G = nx.Graph()
            G.add_weighted_edges_from([(0, 1, 1e100), (0, 2, -1e100)])
            G.add_weighted_edges_from(
                [(3, 4, 1e-300), (3, 5, 1e-300), (5, 6, 1.0), (5, 7, 1.0)]
            )
            res = nx.average_degree_connectivity(G, nodes=nodes_order, weight="weight")
            assert res[2] == pytest.approx(2.0)

    def test_zero_norm_nonzero_sum_unscaled(self):
        G = nx.Graph(
            [
                (0, 1, {"weight": 2.0}),
                (0, 2, {"weight": -2.0}),
                (2, 3, {"weight": 1.0}),
                (2, 4, {"weight": 1.0}),
            ]
        )
        res = nx.average_degree_connectivity(G, weight="weight")
        assert res == {
            2: pytest.approx(-4.0),
            1: pytest.approx(2.5),
            3: pytest.approx(-2.0),
        }
