from decimal import Decimal
from itertools import combinations

import pytest

import networkx as nx
from networkx.algorithms.flow import (
    boykov_kolmogorov,
    dinitz,
    edmonds_karp,
    preflow_push,
    shortest_augmenting_path,
)

flow_funcs = [
    boykov_kolmogorov,
    dinitz,
    edmonds_karp,
    preflow_push,
    shortest_augmenting_path,
]


class TestGomoryHuTree:
    def minimum_edge_weight(self, T, u, v):
        path = nx.shortest_path(T, u, v, weight="weight")
        return min((T[u][v]["weight"], (u, v)) for (u, v) in zip(path, path[1:]))

    def compute_cutset(self, G, T_orig, edge):
        T = T_orig.copy()
        T.remove_edge(*edge)
        U, V = list(nx.connected_components(T))
        cutset = set()
        for x, nbrs in ((n, G[n]) for n in U):
            cutset.update((x, y) for y in nbrs if y in V)
        return cutset

    def test_default_flow_function_karate_club_graph(self):
        G = nx.karate_club_graph()
        nx.set_edge_attributes(G, 1, "capacity")
        T = nx.gomory_hu_tree(G)
        assert nx.is_tree(T)
        for u, v in combinations(G, 2):
            cut_value, edge = self.minimum_edge_weight(T, u, v)
            assert nx.minimum_cut_value(G, u, v) == cut_value

    def test_karate_club_graph(self):
        G = nx.karate_club_graph()
        nx.set_edge_attributes(G, 1, "capacity")
        for flow_func in flow_funcs:
            T = nx.gomory_hu_tree(G, flow_func=flow_func)
            assert nx.is_tree(T)
            for u, v in combinations(G, 2):
                cut_value, edge = self.minimum_edge_weight(T, u, v)
                assert nx.minimum_cut_value(G, u, v) == cut_value

    def test_davis_southern_women_graph(self):
        G = nx.davis_southern_women_graph()
        nx.set_edge_attributes(G, 1, "capacity")
        for flow_func in flow_funcs:
            T = nx.gomory_hu_tree(G, flow_func=flow_func)
            assert nx.is_tree(T)
            for u, v in combinations(G, 2):
                cut_value, edge = self.minimum_edge_weight(T, u, v)
                assert nx.minimum_cut_value(G, u, v) == cut_value

    def test_florentine_families_graph(self):
        G = nx.florentine_families_graph()
        nx.set_edge_attributes(G, 1, "capacity")
        for flow_func in flow_funcs:
            T = nx.gomory_hu_tree(G, flow_func=flow_func)
            assert nx.is_tree(T)
            for u, v in combinations(G, 2):
                cut_value, edge = self.minimum_edge_weight(T, u, v)
                assert nx.minimum_cut_value(G, u, v) == cut_value

    @pytest.mark.slow
    def test_les_miserables_graph_cutset(self):
        G = nx.les_miserables_graph()
        nx.set_edge_attributes(G, 1, "capacity")
        for flow_func in flow_funcs:
            T = nx.gomory_hu_tree(G, flow_func=flow_func)
            assert nx.is_tree(T)
            for u, v in combinations(G, 2):
                cut_value, edge = self.minimum_edge_weight(T, u, v)
                assert nx.minimum_cut_value(G, u, v) == cut_value

    def test_karate_club_graph_cutset(self):
        G = nx.karate_club_graph()
        nx.set_edge_attributes(G, 1, "capacity")
        T = nx.gomory_hu_tree(G)
        assert nx.is_tree(T)
        u, v = 0, 33
        cut_value, edge = self.minimum_edge_weight(T, u, v)
        cutset = self.compute_cutset(G, T, edge)
        assert cut_value == len(cutset)

    def test_wikipedia_example(self):
        # Example from https://en.wikipedia.org/wiki/Gomory%E2%80%93Hu_tree
        G = nx.Graph()
        G.add_weighted_edges_from(
            (
                (0, 1, 1),
                (0, 2, 7),
                (1, 2, 1),
                (1, 3, 3),
                (1, 4, 2),
                (2, 4, 4),
                (3, 4, 1),
                (3, 5, 6),
                (4, 5, 2),
            )
        )
        for flow_func in flow_funcs:
            T = nx.gomory_hu_tree(G, capacity="weight", flow_func=flow_func)
            assert nx.is_tree(T)
            for u, v in combinations(G, 2):
                cut_value, edge = self.minimum_edge_weight(T, u, v)
                assert nx.minimum_cut_value(G, u, v, capacity="weight") == cut_value

    def test_directed_raises(self):
        with pytest.raises(nx.NetworkXNotImplemented):
            G = nx.DiGraph()
            T = nx.gomory_hu_tree(G)

    def test_empty_raises(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.empty_graph()
            T = nx.gomory_hu_tree(G)

    @pytest.mark.parametrize("nan_val", [Decimal("NaN"), Decimal("sNaN")])
    def test_gomory_hu_decimal_nan_snan(self, nan_val):
        G_ref = nx.Graph()
        G_ref.add_edge(0, 1, capacity=Decimal("3"))
        G_ref.add_edge(1, 2, capacity=Decimal("2"))
        G_ref.add_edge(0, 2, capacity=float("nan"))

        G = nx.Graph()
        G.add_edge(0, 1, capacity=Decimal("3"))
        G.add_edge(1, 2, capacity=Decimal("2"))
        G.add_edge(0, 2, capacity=nan_val)

        for flow_func in flow_funcs:
            T_ref = nx.gomory_hu_tree(G_ref, flow_func=flow_func)
            T = nx.gomory_hu_tree(G, flow_func=flow_func)
            assert nx.is_tree(T)
            for u, v in combinations(G, 2):
                cut_val, _ = self.minimum_edge_weight(T, u, v)
                ref_val, _ = self.minimum_edge_weight(T_ref, u, v)
                mc_val, _ = nx.minimum_cut(G, u, v, flow_func=flow_func)
                mc_ref, _ = nx.minimum_cut(G_ref, u, v, flow_func=flow_func)
                assert cut_val == ref_val == mc_val == mc_ref

        G_only = nx.Graph()
        G_only.add_edge(0, 1, capacity=nan_val)
        T_only = nx.gomory_hu_tree(G_only)
        assert nx.is_tree(T_only)
        assert T_only[0][1]["weight"] == 0
        assert nx.minimum_cut(G_only, 0, 1)[0] == 0

    def test_gomory_hu_non_callable_flow_func_single_node(self):
        G = nx.path_graph(1)
        with pytest.raises(nx.NetworkXError, match="flow_func has to be callable"):
            nx.gomory_hu_tree(G, flow_func=123)
