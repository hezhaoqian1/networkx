import pytest

import networkx as nx
import networkx.algorithms.regular as reg
import networkx.generators as gen


class TestKFactor:
    @pytest.mark.parametrize("n", [3, 4, 5])
    def test_k_factor_cycle(self, n):
        g = nx.cycle_graph(n)
        kf = nx.k_factor(g, 2)
        assert g.edges == kf.edges
        assert g.nodes == kf.nodes

    @pytest.mark.parametrize("k", range(3))
    def test_k_factor_grid(self, k):
        g = nx.grid_2d_graph(4, 4)
        kf = nx.k_factor(g, k)
        assert g.nodes == kf.nodes
        assert all(g.has_edge(*e) for e in kf.edges)
        assert nx.is_k_regular(kf, k)

    @pytest.mark.parametrize("k", range(6))
    def test_k_factor_complete(self, k):
        g = nx.complete_graph(6)
        kf = nx.k_factor(g, k)
        assert g.nodes == kf.nodes
        assert all(g.has_edge(*e) for e in kf.edges)
        assert nx.is_k_regular(kf, k)

    def test_k_factor_degree(self):
        g = nx.grid_2d_graph(4, 4)
        with pytest.raises(nx.NetworkXUnfeasible, match=r"degree less than"):
            nx.k_factor(g, 3)

    def test_k_factor_no_matching(self):
        g = nx.hexagonal_lattice_graph(4, 4)
        # Perfect matching doesn't exist for 4,4 hexagonal lattice graph
        with pytest.raises(nx.NetworkXUnfeasible, match=r"no perfect matching"):
            nx.k_factor(g, 2)

    @pytest.mark.parametrize("graph_type", [nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph])
    def test_k_factor_not_implemented(self, graph_type):
        with pytest.raises(nx.NetworkXNotImplemented, match=r"not implemented for"):
            nx.k_factor(graph_type(), 2)

    def test_k_factor_self_loops(self):
        g = nx.Graph([(0, 0), (1, 1)])
        g[0][0]["weight"] = 7
        kf = nx.k_factor(g, 2)
        assert g.nodes == kf.nodes
        assert set(kf.edges) == {(0, 0), (1, 1)}
        assert kf[0][0]["weight"] == 7
        assert nx.is_k_regular(kf, 2)

        # Mixed self-loops and ordinary edge: degrees are (3, 3)
        g_mix = nx.Graph([(0, 0), (0, 1), (1, 1)])
        for k in range(4):
            kf_mix = nx.k_factor(g_mix, k)
            assert kf_mix.nodes == g_mix.nodes
            assert all(g_mix.has_edge(*e) for e in kf_mix.edges)
            assert nx.is_k_regular(kf_mix, k)

        # Triangle plus self-loop on node 0
        g_tri = nx.Graph([(0, 0), (0, 1), (1, 2), (2, 0)])
        kf_tri = nx.k_factor(g_tri, 2)
        assert kf_tri.nodes == g_tri.nodes
        assert all(g_tri.has_edge(*e) for e in kf_tri.edges)
        assert nx.is_k_regular(kf_tri, 2)

        # Only 2-factor must keep self-loop (0, 0) and triangle (1, 2, 3)
        g_req = nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3), (3, 1)])
        kf_req = nx.k_factor(g_req, 2)
        assert kf_req.nodes == g_req.nodes
        assert all(g_req.has_edge(*e) for e in kf_req.edges)
        assert nx.is_k_regular(kf_req, 2)
        assert kf_req.has_edge(0, 0)
        assert not kf_req.has_edge(0, 1)

        # Single self-loop cannot yield a 1-factor (degree is 0 or 2)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.k_factor(nx.Graph([(0, 0)]), 1)

    def test_k_factor_tuple_node_collision(self):
        g = nx.Graph([(0, (0, 0)), ((0, 0), 1), (1, 0)])
        kf = nx.k_factor(g, 2)
        assert kf.nodes == g.nodes
        assert set(kf.edges) == set(g.edges)
        assert nx.is_k_regular(kf, 2)

    def test_k_factor_negative_k(self):
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.k_factor(nx.cycle_graph(4), -1)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.k_factor(nx.Graph(), -1)

    def test_k_factor_non_string_edge_attr_keys(self):
        g = nx.cycle_graph(4)
        g[0][1][None] = 99
        g[2][3][123] = "v"
        for k in (1, 2):
            kf = nx.k_factor(g, k=k)
            assert kf.nodes == g.nodes
            assert nx.is_k_regular(kf, k)
            if kf.has_edge(0, 1):
                assert kf[0][1][None] == 99
            if kf.has_edge(2, 3):
                assert kf[2][3][123] == "v"

        g_sl = nx.Graph([(0, 0), (1, 1)])
        g_sl[0][0][None] = 99
        kf_sl = nx.k_factor(g_sl, k=2)
        assert kf_sl.has_edge(0, 0)
        assert kf_sl[0][0][None] == 99


class TestIsRegular:
    @pytest.mark.parametrize(
        "graph,expected",
        [
            (nx.cycle_graph(4), True),
            (nx.complete_graph(5), True),
            (nx.path_graph(5), False),
            (nx.lollipop_graph(5, 5), False),
            (nx.cycle_graph(3, create_using=nx.DiGraph), True),
            (nx.Graph([(0, 1)]), True),
            (nx.DiGraph([(0, 1)]), False),
            (nx.MultiGraph([(0, 1), (0, 1)]), True),
            (nx.MultiDiGraph([(0, 1), (0, 1)]), False),
        ],
    )
    def test_is_regular(self, graph, expected):
        assert reg.is_regular(graph) == expected

    def test_is_regular_empty_graph_raises(self):
        G = nx.Graph()
        with pytest.raises(nx.NetworkXPointlessConcept, match="Graph has no nodes"):
            nx.is_regular(G)


class TestIsKRegular:
    def test_is_k_regular1(self):
        g = gen.cycle_graph(4)
        assert reg.is_k_regular(g, 2)
        assert not reg.is_k_regular(g, 3)

    def test_is_k_regular2(self):
        g = gen.complete_graph(5)
        assert reg.is_k_regular(g, 4)
        assert not reg.is_k_regular(g, 3)
        assert not reg.is_k_regular(g, 6)

    def test_is_k_regular3(self):
        g = gen.lollipop_graph(5, 5)
        assert not reg.is_k_regular(g, 5)
        assert not reg.is_k_regular(g, 6)
