import pytest

import networkx as nx
from networkx.algorithms import bipartite


class TestMinEdgeCover:
    """Tests for :func:`networkx.algorithms.bipartite.min_edge_cover`"""

    def test_empty_graph(self):
        G = nx.Graph()
        assert bipartite.min_edge_cover(G) == set()

    def test_graph_single_edge(self):
        G = nx.Graph()
        G.add_edge(0, 1)
        assert bipartite.min_edge_cover(G) == {(0, 1), (1, 0)}

    def test_bipartite_default(self):
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3, 4], bipartite=0)
        G.add_nodes_from(["a", "b", "c"], bipartite=1)
        G.add_edges_from([(1, "a"), (1, "b"), (2, "b"), (2, "c"), (3, "c"), (4, "a")])
        min_cover = bipartite.min_edge_cover(G)
        assert nx.is_edge_cover(G, min_cover)
        assert len(min_cover) == 8

    def test_bipartite_explicit(self):
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3, 4], bipartite=0)
        G.add_nodes_from(["a", "b", "c"], bipartite=1)
        G.add_edges_from([(1, "a"), (1, "b"), (2, "b"), (2, "c"), (3, "c"), (4, "a")])
        min_cover = bipartite.min_edge_cover(G, bipartite.eppstein_matching)
        assert nx.is_edge_cover(G, min_cover)
        assert len(min_cover) == 8

    def test_disconnected_bipartite(self):
        G = nx.Graph([(0, 1), (2, 3)])
        min_cover = bipartite.min_edge_cover(G)
        assert min_cover == {(0, 1), (1, 0), (2, 3), (3, 2)}

        H = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (7, 8)])
        cover = bipartite.min_edge_cover(H)
        assert nx.is_edge_cover(H, cover)
        assert len(cover) == 10

    def test_non_bipartite_raises(self):
        with pytest.raises(nx.NetworkXError):
            bipartite.min_edge_cover(nx.complete_graph(3))
        H = nx.union(nx.complete_graph(3), nx.path_graph(2), rename=("a", "b"))
        with pytest.raises(nx.NetworkXError):
            bipartite.min_edge_cover(H)

    def test_isolated_node_raises(self):
        G = nx.Graph([(0, 1)])
        G.add_node(2)
        with pytest.raises(nx.NetworkXException):
            bipartite.min_edge_cover(G)

    def test_connected_matches_hopcroft_karp(self):
        for G in (
            nx.davis_southern_women_graph(),
            nx.bipartite.random_graph(6, 6, 0.5, seed=13),
        ):
            expected = nx.min_edge_cover(
                G, matching_algorithm=bipartite.hopcroft_karp_matching
            )
            assert bipartite.min_edge_cover(G) == expected
