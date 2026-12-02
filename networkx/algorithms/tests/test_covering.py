import pytest

import networkx as nx


class TestMinEdgeCover:
    """Tests for :func:`networkx.algorithms.min_edge_cover`"""

    def test_empty_graph(self):
        G = nx.Graph()
        assert nx.min_edge_cover(G) == set()

    def test_graph_with_loop(self):
        G = nx.Graph()
        G.add_edge(0, 0)
        assert nx.min_edge_cover(G) == {(0, 0)}

    def test_graph_with_isolated_v(self):
        G = nx.Graph()
        G.add_node(1)
        with pytest.raises(
            nx.NetworkXException,
            match="Graph has a node with no edge incident on it, so no edge cover exists.",
        ):
            nx.min_edge_cover(G)

    def test_graph_single_edge(self):
        G = nx.Graph([(0, 1)])
        assert nx.min_edge_cover(G) in ({(0, 1)}, {(1, 0)})

    def test_graph_two_edge_path(self):
        G = nx.path_graph(3)
        min_cover = nx.min_edge_cover(G)
        assert len(min_cover) == 2
        for u, v in G.edges:
            assert (u, v) in min_cover or (v, u) in min_cover

    def test_bipartite_explicit(self):
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3, 4], bipartite=0)
        G.add_nodes_from(["a", "b", "c"], bipartite=1)
        G.add_edges_from([(1, "a"), (1, "b"), (2, "b"), (2, "c"), (3, "c"), (4, "a")])
        # Use bipartite method by prescribing the algorithm
        min_cover = nx.min_edge_cover(
            G, nx.algorithms.bipartite.matching.eppstein_matching
        )
        assert nx.is_edge_cover(G, min_cover)
        assert len(min_cover) == 8
        # Use the default method which is not specialized for bipartite
        min_cover2 = nx.min_edge_cover(G)
        assert nx.is_edge_cover(G, min_cover2)
        assert len(min_cover2) == 4

    def test_complete_graph_even(self):
        G = nx.complete_graph(10)
        min_cover = nx.min_edge_cover(G)
        assert nx.is_edge_cover(G, min_cover)
        assert len(min_cover) == 5

    def test_complete_graph_odd(self):
        G = nx.complete_graph(11)
        min_cover = nx.min_edge_cover(G)
        assert nx.is_edge_cover(G, min_cover)
        assert len(min_cover) == 6

    def test_ignores_edge_weight_attribute(self):
        G = nx.path_graph(4)
        G[0][1]["weight"] = None
        cover = nx.min_edge_cover(G)
        assert nx.is_edge_cover(G, cover)
        assert len(cover) == 2

        G_str = nx.path_graph(4)
        G_str[0][1]["weight"] = "heavy"
        cover_str = nx.min_edge_cover(G_str)
        assert nx.is_edge_cover(G_str, cover_str)
        assert len(cover_str) == 2

        G_nan = nx.path_graph(4)
        G_nan[0][1]["weight"] = float("nan")
        cover_nan = nx.min_edge_cover(G_nan)
        assert nx.is_edge_cover(G_nan, cover_nan)
        assert len(cover_nan) == 2

        C4_a = nx.cycle_graph(4)
        C4_b = nx.cycle_graph(4)
        C4_a[0][1]["weight"] = 1000
        C4_a[2][3]["weight"] = 1000
        C4_b[1][2]["weight"] = 1000
        C4_b[3][0]["weight"] = 1000
        assert nx.min_edge_cover(C4_a) == nx.min_edge_cover(C4_b)


class TestIsEdgeCover:
    """Tests for :func:`networkx.algorithms.is_edge_cover`"""

    def test_empty_graph(self):
        G = nx.Graph()
        assert nx.is_edge_cover(G, set())

    def test_graph_with_loop(self):
        G = nx.Graph()
        G.add_edge(1, 1)
        assert nx.is_edge_cover(G, {(1, 1)})

    def test_graph_single_edge(self):
        G = nx.Graph()
        G.add_edge(0, 1)
        assert nx.is_edge_cover(G, {(0, 0), (1, 1)})
        assert nx.is_edge_cover(G, {(0, 1), (1, 0)})
        assert nx.is_edge_cover(G, {(0, 1)})
        assert not nx.is_edge_cover(G, {(0, 0)})

    def test_multigraph_edge_keys_and_data_ignored(self):
        # 3-tuple (u, v, key) and 4-tuple (u, v, key, data) must only cover u and v
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, key=2, weight=3)
        MG.add_node(2)
        assert not nx.is_edge_cover(MG, MG.edges(keys=True))
        assert not nx.is_edge_cover(MG, MG.edges(keys=True, data=True))
        assert not nx.is_edge_cover(MG, (e for e in MG.edges(keys=True)))

        # Valid MultiGraph edge cover with keys and data
        MG_cov = nx.MultiGraph()
        MG_cov.add_edge(0, 1, key="k1", weight=3)
        MG_cov.add_edge(1, 2, key="k2", weight=4)
        assert nx.is_edge_cover(MG_cov, MG_cov.edges(keys=True))
        assert nx.is_edge_cover(MG_cov, MG_cov.edges(keys=True, data=True))
        assert nx.is_edge_cover(MG_cov, {(0, 0, 99), (1, 2, 88)})

        # Self-loop MultiGraph where edge key collides with uncovered node
        MG_loop = nx.MultiGraph()
        MG_loop.add_edge(0, 0, key=1)
        MG_loop.add_node(1)
        assert not nx.is_edge_cover(MG_loop, MG_loop.edges(keys=True))
        MG_loop_ok = nx.MultiGraph()
        MG_loop_ok.add_edge(0, 0, key=1)
        assert nx.is_edge_cover(MG_loop_ok, MG_loop_ok.edges(keys=True))

        # Simple Graph with data=True / data="weight" colliding with uncovered node
        G = nx.Graph([(0, 1, {"weight": 2})])
        G.add_node(2)
        assert not nx.is_edge_cover(G, G.edges(data="weight"))
        assert not nx.is_edge_cover(G, G.edges(data=True))

        # Tuple nodes on MultiGraph where tuple key collides with uncovered node
        MG_tup = nx.MultiGraph()
        MG_tup.add_edge((0, 0), (0, 1), key=(1, 1))
        MG_tup.add_node((1, 1))
        assert not nx.is_edge_cover(MG_tup, MG_tup.edges(keys=True))

        # Directed graphs still raise NetworkXNotImplemented
        for cls in (nx.DiGraph, nx.MultiDiGraph):
            DG = cls([(0, 1)])
            with pytest.raises(nx.NetworkXNotImplemented):
                nx.is_edge_cover(DG, {(0, 1)})
