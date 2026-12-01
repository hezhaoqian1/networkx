import decimal
import math
from decimal import Decimal
from fractions import Fraction
from functools import partial

import pytest

import networkx as nx


def _test_func(G, ebunch, expected, predict_func, **kwargs):
    result = predict_func(G, ebunch, **kwargs)
    exp_dict = {tuple(sorted([u, v])): score for u, v, score in expected}
    res_dict = {tuple(sorted([u, v])): score for u, v, score in result}

    assert len(exp_dict) == len(res_dict)
    for p in exp_dict:
        assert exp_dict[p] == pytest.approx(res_dict[p], abs=1e-7)


class TestResourceAllocationIndex:
    @classmethod
    def setup_class(cls):
        cls.func = staticmethod(nx.resource_allocation_index)
        cls.test = staticmethod(partial(_test_func, predict_func=cls.func))

    def test_K5(self):
        G = nx.complete_graph(5)
        self.test(G, [(0, 1)], [(0, 1, 0.75)])

    def test_P3(self):
        G = nx.path_graph(3)
        self.test(G, [(0, 2)], [(0, 2, 0.5)])

    def test_S4(self):
        G = nx.star_graph(4)
        self.test(G, [(1, 2)], [(1, 2, 0.25)])

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        G = graph_type([(0, 1), (1, 2)])
        with pytest.raises(nx.NetworkXNotImplemented):
            self.func(G, [(0, 2)])

    def test_node_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_no_common_neighbor(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_equal_nodes(self):
        G = nx.complete_graph(4)
        self.test(G, [(0, 0)], [(0, 0, 1)])

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        self.test(G, None, [(0, 3, 0.5), (1, 2, 0.5), (1, 3, 0)])

    def test_self_loop_neighbor_cardinality(self):
        G = nx.Graph([(0, 1), (1, 2), (1, 1)])
        self.test(G, [(0, 2)], [(0, 2, 1 / 3)])
        self.test(G, [(0, 0)], [(0, 0, 1 / 3)])


class TestJaccardCoefficient:
    @classmethod
    def setup_class(cls):
        cls.func = staticmethod(nx.jaccard_coefficient)
        cls.test = staticmethod(partial(_test_func, predict_func=cls.func))

    def test_K5(self):
        G = nx.complete_graph(5)
        self.test(G, [(0, 1)], [(0, 1, 0.6)])

    def test_P4(self):
        G = nx.path_graph(4)
        self.test(G, [(0, 2)], [(0, 2, 0.5)])

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        G = graph_type([(0, 1), (1, 2)])
        with pytest.raises(nx.NetworkXNotImplemented):
            self.func(G, [(0, 2)])

    def test_node_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_no_common_neighbor(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (2, 3)])
        self.test(G, [(0, 2)], [(0, 2, 0)])

    def test_isolated_nodes(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        self.test(G, None, [(0, 3, 0.5), (1, 2, 0.5), (1, 3, 0)])

    def test_self_loops(self):
        self.test(nx.Graph([(0, 0), (0, 1)]), [(0, 0)], [(0, 0, 1.0)])
        self.test(nx.Graph([(0, 0)]), [(0, 0)], [(0, 0, 0)])
        self.test(nx.Graph([(0, 0), (1, 2)]), [(0, 1)], [(0, 1, 0)])
        self.test(nx.Graph([(0, 0), (0, 2), (1, 2)]), [(0, 1)], [(0, 1, 1.0)])
        self.test(nx.Graph([(0, 0), (1, 1)]), [(0, 1)], [(0, 1, 0)])
        G_k5_loop = nx.complete_graph(5)
        G_k5_loop.add_edge(0, 0)
        self.test(G_k5_loop, [(0, 1)], [(0, 1, 0.6)])


class TestAdamicAdarIndex:
    @classmethod
    def setup_class(cls):
        cls.func = staticmethod(nx.adamic_adar_index)
        cls.test = staticmethod(partial(_test_func, predict_func=cls.func))

    def test_K5(self):
        G = nx.complete_graph(5)
        self.test(G, [(0, 1)], [(0, 1, 3 / math.log(4))])

    def test_P3(self):
        G = nx.path_graph(3)
        self.test(G, [(0, 2)], [(0, 2, 1 / math.log(2))])

    def test_S4(self):
        G = nx.star_graph(4)
        self.test(G, [(1, 2)], [(1, 2, 1 / math.log(4))])

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        with pytest.raises(nx.NetworkXNotImplemented):
            G = graph_type([(0, 1), (1, 2)])
            self.func(G, [(0, 2)])

    def test_node_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_no_common_neighbor(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_equal_nodes(self):
        G = nx.complete_graph(4)
        self.test(G, [(0, 0)], [(0, 0, 3 / math.log(3))])

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        self.test(
            G, None, [(0, 3, 1 / math.log(2)), (1, 2, 1 / math.log(2)), (1, 3, 0)]
        )

    def test_self_loop_neighbor_cardinality(self):
        G = nx.Graph([(0, 1), (1, 2), (1, 1)])
        self.test(G, [(0, 2)], [(0, 2, 1 / math.log(3))])
        self.test(nx.Graph([(0, 1), (1, 1)]), [(0, 0)], [(0, 0, 1 / math.log(2))])
        with pytest.raises(ZeroDivisionError):
            list(self.func(nx.Graph([(0, 1)]), [(0, 0)]))


class TestCommonNeighborCentrality:
    @classmethod
    def setup_class(cls):
        cls.func = staticmethod(nx.common_neighbor_centrality)
        cls.test = staticmethod(partial(_test_func, predict_func=cls.func))

    def test_K5(self):
        G = nx.complete_graph(5)
        self.test(G, [(0, 1)], [(0, 1, 3.0)], alpha=1)
        self.test(G, [(0, 1)], [(0, 1, 5.0)], alpha=0)

    def test_P3(self):
        G = nx.path_graph(3)
        self.test(G, [(0, 2)], [(0, 2, 1.25)], alpha=0.5)

    def test_S4(self):
        G = nx.star_graph(4)
        self.test(G, [(1, 2)], [(1, 2, 1.75)], alpha=0.5)

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        G = graph_type([(0, 1), (1, 2)])
        with pytest.raises(nx.NetworkXNotImplemented):
            self.func(G, [(0, 2)])

    def test_node_u_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(1, 3), (2, 3)])
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 1)])

    def test_node_v_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_no_common_neighbor(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_equal_nodes(self):
        G = nx.complete_graph(4)
        with pytest.raises(nx.NetworkXAlgorithmError):
            self.test(G, [(0, 0)], [])

    def test_equal_nodes_with_alpha_one_raises_error(self):
        G = nx.complete_graph(4)
        with pytest.raises(nx.NetworkXAlgorithmError):
            self.test(G, [(0, 0)], [], alpha=1.0)

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        self.test(G, None, [(0, 3, 1.5), (1, 2, 1.5), (1, 3, 2 / 3)], alpha=0.5)

    def test_ebunch_validated_before_shortest_path_length(self, monkeypatch):
        G = nx.path_graph(4)

        def fail_shortest_path_length(*args, **kwargs):
            raise AssertionError("shortest_path_length should not be called")

        monkeypatch.setattr(nx, "shortest_path_length", fail_shortest_path_length)
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 99)])
        assert list(self.func(G, [])) == []

    def test_decimal_and_fraction_alpha_disconnected(self):
        from decimal import Decimal
        from fractions import Fraction

        G_disc = nx.Graph([(0, 1), (2, 3)])
        res_dec = list(self.func(G_disc, [(0, 2)], alpha=Decimal("0.8")))
        assert res_dec == [(0, 2, Decimal("0.0"))]
        assert isinstance(res_dec[0][2], Decimal)

        res_all = list(self.func(G_disc, alpha=Decimal("0.8")))
        assert len(res_all) == 4
        assert all(score == Decimal("0.0") for _, _, score in res_all)

        G_conn = nx.path_graph(3)
        res_conn = list(self.func(G_conn, [(0, 2)], alpha=Decimal("0.5")))
        assert res_conn == [(0, 2, Decimal("1.25"))]
        assert isinstance(res_conn[0][2], Decimal)

        res_frac = list(self.func(G_disc, [(0, 2)], alpha=Fraction(4, 5)))
        assert res_frac == [(0, 2, Fraction(0, 1))]
        assert isinstance(res_frac[0][2], Fraction)

    def test_alpha_one_preserves_exact_types(self):
        G = nx.complete_graph(5)
        G_disc = nx.Graph([(0, 1), (2, 3)])

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            res_dec = list(self.func(G, [(0, 1)], alpha=Decimal("1")))
            assert res_dec == [(0, 1, Decimal("3"))]
            assert isinstance(res_dec[0][2], Decimal)

            res_dec_disc = list(self.func(G_disc, [(0, 2)], alpha=Decimal("1")))
            assert res_dec_disc == [(0, 2, Decimal("0"))]
            assert isinstance(res_dec_disc[0][2], Decimal)

            res_dec_half = list(self.func(G, [(0, 1)], alpha=Decimal("0.5")))
            assert res_dec_half == [(0, 1, Decimal("4.0"))]
            assert isinstance(res_dec_half[0][2], Decimal)

        res_frac = list(self.func(G, [(0, 1)], alpha=Fraction(1, 1)))
        assert res_frac == [(0, 1, Fraction(3, 1))]
        assert isinstance(res_frac[0][2], Fraction)

        res_frac_half = list(self.func(G, [(0, 1)], alpha=Fraction(1, 2)))
        assert res_frac_half == [(0, 1, Fraction(4, 1))]
        assert isinstance(res_frac_half[0][2], Fraction)

        res_float = list(self.func(G, [(0, 1)], alpha=1.0))
        assert res_float == [(0, 1, 3.0)]
        assert type(res_float[0][2]) is float

        res_int = list(self.func(G, [(0, 1)], alpha=1))
        assert res_int == [(0, 1, 3)]
        assert type(res_int[0][2]) is int

    def test_narrow_numpy_alpha(self):
        np = pytest.importorskip("numpy")
        G = nx.path_graph(200)

        res_int8 = list(self.func(G, [(0, 2)], alpha=np.int8(0)))
        assert res_int8 == [(0, 2, 100.0)]
        assert type(res_int8[0][2]) is float

        res_int8_arr = list(self.func(G, [(0, 2)], alpha=np.array(0, dtype=np.int8)))
        assert res_int8_arr == [(0, 2, 100.0)]
        assert type(res_int8_arr[0][2]) is float

        res_int8_one = list(self.func(G, [(0, 2)], alpha=np.int8(1)))
        assert res_int8_one == [(0, 2, 1)]
        assert type(res_int8_one[0][2]) is int

        res_f16 = list(self.func(G, [(0, 2)], alpha=np.float16(0.5)))
        assert res_f16 == [(0, 2, 50.5)]
        assert type(res_f16[0][2]) is float

        res_f16_one = list(self.func(G, [(0, 2)], alpha=np.float16(1.0)))
        assert res_f16_one == [(0, 2, 1.0)]
        assert type(res_f16_one[0][2]) is float

        res_ld = list(self.func(G, [(0, 2)], alpha=np.longdouble(0.5)))
        assert res_ld == [(0, 2, 50.5)]
        assert type(res_ld[0][2]) is float


class TestPreferentialAttachment:
    @classmethod
    def setup_class(cls):
        cls.func = staticmethod(nx.preferential_attachment)
        cls.test = staticmethod(partial(_test_func, predict_func=cls.func))

    def test_K5(self):
        G = nx.complete_graph(5)
        self.test(G, [(0, 1)], [(0, 1, 16)])

    def test_P3(self):
        G = nx.path_graph(3)
        self.test(G, [(0, 1)], [(0, 1, 2)])

    def test_S4(self):
        G = nx.star_graph(4)
        self.test(G, [(0, 2)], [(0, 2, 4)])

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        G = graph_type([(0, 1), (1, 2)])
        with pytest.raises(nx.NetworkXNotImplemented):
            self.func(G, [(0, 2)])

    def test_node_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_zero_degrees(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        self.test(G, None, [(0, 3, 2), (1, 2, 2), (1, 3, 1)])

    def test_self_loop_neighbor_cardinality(self):
        self.test(nx.Graph([(0, 0)]), [(0, 0)], [(0, 0, 1)])
        G = nx.Graph([(0, 1), (1, 2), (1, 1)])
        self.test(G, [(0, 1), (1, 1)], [(0, 1, 3), (1, 1, 9)])


class TestCNSoundarajanHopcroft:
    @classmethod
    def setup_class(cls):
        cls.func = staticmethod(nx.cn_soundarajan_hopcroft)
        cls.test = staticmethod(
            partial(_test_func, predict_func=cls.func, community="community")
        )

    def test_K5(self):
        G = nx.complete_graph(5)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 1
        self.test(G, [(0, 1)], [(0, 1, 5)])

    def test_P3(self):
        G = nx.path_graph(3)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        self.test(G, [(0, 2)], [(0, 2, 1)])

    def test_S4(self):
        G = nx.star_graph(4)
        G.nodes[0]["community"] = 1
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 1
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 0
        self.test(G, [(1, 2)], [(1, 2, 2)])

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        G = graph_type([(0, 1), (1, 2)])
        G.add_nodes_from([0, 1, 2], community=0)
        with pytest.raises(nx.NetworkXNotImplemented):
            self.func(G, [(0, 2)])

    def test_node_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_no_common_neighbor(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_equal_nodes(self):
        G = nx.complete_graph(3)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        self.test(G, [(0, 0)], [(0, 0, 4)])

    def test_different_community(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 1
        self.test(G, [(0, 3)], [(0, 3, 2)])

    def test_no_community_information(self):
        G = nx.complete_graph(5)
        with pytest.raises(nx.NetworkXAlgorithmError):
            list(self.func(G, [(0, 1)]))

    def test_insufficient_community_information(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[3]["community"] = 0
        with pytest.raises(nx.NetworkXAlgorithmError):
            list(self.func(G, [(0, 3)]))

    def test_sufficient_community_information(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)])
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 0
        self.test(G, [(1, 4)], [(1, 4, 4)])

    def test_custom_community_attribute_name(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["cmty"] = 0
        G.nodes[1]["cmty"] = 0
        G.nodes[2]["cmty"] = 0
        G.nodes[3]["cmty"] = 1
        self.test(G, [(0, 3)], [(0, 3, 2)], community="cmty")

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        self.test(G, None, [(0, 3, 2), (1, 2, 1), (1, 3, 0)])


class TestRAIndexSoundarajanHopcroft:
    @classmethod
    def setup_class(cls):
        cls.func = staticmethod(nx.ra_index_soundarajan_hopcroft)
        cls.test = staticmethod(
            partial(_test_func, predict_func=cls.func, community="community")
        )

    def test_K5(self):
        G = nx.complete_graph(5)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 1
        self.test(G, [(0, 1)], [(0, 1, 0.5)])

    def test_P3(self):
        G = nx.path_graph(3)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        self.test(G, [(0, 2)], [(0, 2, 0)])

    def test_S4(self):
        G = nx.star_graph(4)
        G.nodes[0]["community"] = 1
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 1
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 0
        self.test(G, [(1, 2)], [(1, 2, 0.25)])

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        G = graph_type([(0, 1), (1, 2)])
        G.add_nodes_from([0, 1, 2], community=0)
        with pytest.raises(nx.NetworkXNotImplemented):
            self.func(G, [(0, 2)])

    def test_node_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_no_common_neighbor(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_equal_nodes(self):
        G = nx.complete_graph(3)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        self.test(G, [(0, 0)], [(0, 0, 1)])

    def test_different_community(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 1
        self.test(G, [(0, 3)], [(0, 3, 0)])

    def test_no_community_information(self):
        G = nx.complete_graph(5)
        with pytest.raises(nx.NetworkXAlgorithmError):
            list(self.func(G, [(0, 1)]))

    def test_insufficient_community_information(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[3]["community"] = 0
        with pytest.raises(nx.NetworkXAlgorithmError):
            list(self.func(G, [(0, 3)]))

    def test_sufficient_community_information(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)])
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 0
        self.test(G, [(1, 4)], [(1, 4, 1)])

    def test_custom_community_attribute_name(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["cmty"] = 0
        G.nodes[1]["cmty"] = 0
        G.nodes[2]["cmty"] = 0
        G.nodes[3]["cmty"] = 1
        self.test(G, [(0, 3)], [(0, 3, 0)], community="cmty")

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        self.test(G, None, [(0, 3, 0.5), (1, 2, 0), (1, 3, 0)])

    def test_self_loop_neighbor_cardinality(self):
        G = nx.Graph([(0, 1), (1, 2), (1, 1)])
        G.add_nodes_from([0, 1, 2], community=0)
        self.test(G, [(0, 2)], [(0, 2, 1 / 3)])


class TestWithinInterCluster:
    @classmethod
    def setup_class(cls):
        cls.delta = 0.001
        cls.func = staticmethod(nx.within_inter_cluster)
        cls.test = staticmethod(
            partial(
                _test_func,
                predict_func=cls.func,
                delta=cls.delta,
                community="community",
            )
        )

    def test_K5(self):
        G = nx.complete_graph(5)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 1
        self.test(G, [(0, 1)], [(0, 1, 2 / (1 + self.delta))])

    def test_P3(self):
        G = nx.path_graph(3)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        self.test(G, [(0, 2)], [(0, 2, 0)])

    def test_S4(self):
        G = nx.star_graph(4)
        G.nodes[0]["community"] = 1
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 1
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 0
        self.test(G, [(1, 2)], [(1, 2, 1 / self.delta)])

    @pytest.mark.parametrize("graph_type", (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    def test_notimplemented(self, graph_type):
        G = graph_type([(0, 1), (1, 2)])
        G.add_nodes_from([0, 1, 2], community=0)
        with pytest.raises(nx.NetworkXNotImplemented):
            self.func(G, [(0, 2)])

    def test_node_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        with pytest.raises(nx.NodeNotFound):
            self.func(G, [(0, 4)])

    def test_no_common_neighbor(self):
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        self.test(G, [(0, 1)], [(0, 1, 0)])

    def test_equal_nodes(self):
        G = nx.complete_graph(3)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        self.test(G, [(0, 0)], [(0, 0, 2 / self.delta)])

    def test_different_community(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 1
        self.test(G, [(0, 3)], [(0, 3, 0)])

    def test_no_inter_cluster_common_neighbor(self):
        G = nx.complete_graph(4)
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        self.test(G, [(0, 3)], [(0, 3, 2 / self.delta)])

    def test_no_community_information(self):
        G = nx.complete_graph(5)
        with pytest.raises(nx.NetworkXAlgorithmError):
            list(self.func(G, [(0, 1)]))

    def test_insufficient_community_information(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 0
        G.nodes[3]["community"] = 0
        with pytest.raises(nx.NetworkXAlgorithmError):
            list(self.func(G, [(0, 3)]))

    def test_sufficient_community_information(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)])
        G.nodes[1]["community"] = 0
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        G.nodes[4]["community"] = 0
        self.test(G, [(1, 4)], [(1, 4, 2 / self.delta)])

    def test_invalid_delta(self):
        G = nx.complete_graph(3)
        G.add_nodes_from([0, 1, 2], community=0)
        with pytest.raises(nx.NetworkXAlgorithmError):
            self.func(G, [(0, 1)], 0)
        with pytest.raises(nx.NetworkXAlgorithmError):
            self.func(G, [(0, 1)], -0.5)
        with pytest.raises(nx.NetworkXAlgorithmError):
            self.func(G, [(0, 1)], float("nan"))

    def test_custom_community_attribute_name(self):
        G = nx.complete_graph(4)
        G.nodes[0]["cmty"] = 0
        G.nodes[1]["cmty"] = 0
        G.nodes[2]["cmty"] = 0
        G.nodes[3]["cmty"] = 0
        self.test(G, [(0, 3)], [(0, 3, 2 / self.delta)], community="cmty")

    def test_all_nonexistent_edges(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        G.nodes[0]["community"] = 0
        G.nodes[1]["community"] = 1
        G.nodes[2]["community"] = 0
        G.nodes[3]["community"] = 0
        self.test(G, None, [(0, 3, 1 / self.delta), (1, 2, 0), (1, 3, 0)])

    def test_narrow_numpy_and_exact_delta(self):
        np = pytest.importorskip("numpy")

        # 70 within-cluster common neighbors: 70 / float16(0.001) overflows float16.
        G_within = nx.Graph()
        G_within.add_nodes_from(range(72), community=0)
        for w in range(2, 72):
            G_within.add_edge(0, w)
            G_within.add_edge(1, w)
        f16_delta = np.float16(0.001)
        res_f16 = list(self.func(G_within, [(0, 1)], delta=f16_delta))
        assert math.isfinite(res_f16[0][2])
        assert type(res_f16[0][2]) is float
        assert res_f16[0][2] == pytest.approx(70 / float(f16_delta))

        res_f16_arr = list(
            self.func(G_within, [(0, 1)], delta=np.array(0.001, dtype=np.float16))
        )
        assert math.isfinite(res_f16_arr[0][2])
        assert type(res_f16_arr[0][2]) is float

        # 199 inter-cluster common neighbors: 199 + int8(1) overflows int8.
        G_inter = nx.Graph()
        G_inter.add_nodes_from([0, 1, 2], community=0)
        G_inter.add_nodes_from(range(3, 202), community=1)
        for w in range(2, 202):
            G_inter.add_edge(0, w)
            G_inter.add_edge(1, w)
        res_int8 = list(self.func(G_inter, [(0, 1)], delta=np.int8(1)))
        assert res_int8 == [(0, 1, 1 / 200)]
        assert type(res_int8[0][2]) is float

        res_ld = list(self.func(G_inter, [(0, 1)], delta=np.longdouble(1.0)))
        assert res_ld == [(0, 1, 1 / 200)]
        assert type(res_ld[0][2]) is float

        for bad_delta in (
            np.float16(float("nan")),
            np.int8(0),
            np.int8(-1),
            Decimal("NaN"),
            Decimal("sNaN"),
            Decimal("0"),
            Decimal("-0.5"),
        ):
            with pytest.raises(nx.NetworkXAlgorithmError):
                self.func(G_inter, [(0, 1)], delta=bad_delta)

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            res_dec = list(self.func(G_inter, [(0, 1)], delta=Decimal("1")))
            assert res_dec == [(0, 1, Decimal("0.005"))]
            assert isinstance(res_dec[0][2], Decimal)

        res_frac = list(self.func(G_inter, [(0, 1)], delta=Fraction(1, 1)))
        assert res_frac == [(0, 1, Fraction(1, 200))]
        assert isinstance(res_frac[0][2], Fraction)


@pytest.mark.parametrize(
    "func",
    [
        nx.resource_allocation_index,
        nx.jaccard_coefficient,
        nx.adamic_adar_index,
        nx.common_neighbor_centrality,
        nx.preferential_attachment,
        nx.cn_soundarajan_hopcroft,
        nx.ra_index_soundarajan_hopcroft,
        nx.within_inter_cluster,
    ],
)
def test_single_pass_ebunch_iterator(func):
    G = nx.Graph([(0, 1), (0, 2), (2, 3)])
    G.add_nodes_from([(0, {"community": 0}), (1, {"community": 1})])
    G.add_nodes_from([(2, {"community": 0}), (3, {"community": 0})])

    expected = list(func(G))
    preds = func(G, nx.non_edges(G))
    assert iter(preds) is preds
    assert list(preds) == expected

    gen_preds = list(func(G, ((u, v) for u, v in [(0, 3), (1, 2)])))
    assert len(gen_preds) == 2
    assert {(u, v) for u, v, _ in gen_preds} == {(0, 3), (1, 2)}
