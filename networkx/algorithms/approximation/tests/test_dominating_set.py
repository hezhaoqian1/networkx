import pytest

import networkx as nx
from networkx.algorithms.approximation import (
    min_edge_dominating_set,
    min_weighted_dominating_set,
)


class TestMinWeightDominatingSet:
    def test_min_weighted_dominating_set(self):
        graph = nx.Graph()
        graph.add_edge(1, 2)
        graph.add_edge(1, 5)
        graph.add_edge(2, 3)
        graph.add_edge(2, 5)
        graph.add_edge(3, 4)
        graph.add_edge(3, 6)
        graph.add_edge(5, 6)

        vertices = {1, 2, 3, 4, 5, 6}
        # due to ties, this might be hard to test tight bounds
        dom_set = min_weighted_dominating_set(graph)
        for vertex in vertices - dom_set:
            neighbors = set(graph.neighbors(vertex))
            assert len(neighbors & dom_set) > 0, "Non dominating set found!"

    def test_star_graph(self):
        """Tests that an approximate dominating set for the star graph,
        even when the center node does not have the smallest integer
        label, gives just the center node.

        For more information, see #1527.

        """
        # Create a star graph in which the center node has the highest
        # label instead of the lowest.
        G = nx.star_graph(10)
        G = nx.relabel_nodes(G, {0: 9, 9: 0})
        assert min_weighted_dominating_set(G) == {9}

    def test_null_graph(self):
        """Tests that the unique dominating set for the null graph is an empty set"""
        G = nx.Graph()
        assert min_weighted_dominating_set(G) == set()

    def test_cost_accounts_for_already_dominated(self):
        """Tests that the greedy cost function considers nodes dominated by
        neighbors of the dominating set, not just nodes in the set itself.

        Regression test for #8523.
        """
        # K5 + path 4-5-6: nodes 0-4 form a clique, 5 and 6 hang off node 4.
        # Any minimum dominating set has 2 nodes: one from the clique (0-4)
        # and one from the tail (5 or 6). E.g. {0, 5}, {4, 6}, {2, 5}, etc.
        graph = nx.complete_graph(5)
        graph.add_edge(4, 5)
        graph.add_edge(5, 6)
        dom_set = min_weighted_dominating_set(graph)
        assert nx.is_dominating_set(graph, dom_set)
        assert len(dom_set) == 2

    def test_min_edge_dominating_set(self):
        graph = nx.path_graph(5)
        dom_set = min_edge_dominating_set(graph)

        # this is a crappy way to test, but good enough for now.
        for edge in graph.edges():
            if edge in dom_set:
                continue
            else:
                u, v = edge
                found = False
                for dom_edge in dom_set:
                    found |= u == dom_edge[0] or u == dom_edge[1]
                assert found, "Non adjacent edge found!"

        graph = nx.complete_graph(10)
        dom_set = min_edge_dominating_set(graph)

        # this is a crappy way to test, but good enough for now.
        for edge in graph.edges():
            if edge in dom_set:
                continue
            else:
                u, v = edge
                found = False
                for dom_edge in dom_set:
                    found |= u == dom_edge[0] or u == dom_edge[1]
                assert found, "Non adjacent edge found!"

        graph = nx.Graph()  # empty Networkx graph
        with pytest.raises(ValueError, match="Expected non-empty NetworkX graph!"):
            min_edge_dominating_set(graph)

    def test_weight_none_ignores_none_node_attr(self):
        G = nx.star_graph(4)
        G.nodes[0][None] = 1000
        assert min_weighted_dominating_set(G, weight=None) == {0}

    def test_infinite_weight_no_redundant_nodes(self):
        G = nx.Graph([(0, 1)])
        G.add_node(0, w=1)
        G.add_node(1, w=1)
        G.add_node(2, w=float("inf"))
        dom_set = min_weighted_dominating_set(G, weight="w")
        assert nx.is_dominating_set(G, dom_set)
        assert dom_set == {0, 2}

    def test_min_edge_dominating_set_selfloops(self):
        G_loop = nx.Graph([(0, 0)])
        assert min_edge_dominating_set(G_loop) == {(0, 0)}

        G_disjoint = nx.Graph([(0, 1), (2, 2)])
        assert min_edge_dominating_set(G_disjoint) == {(0, 1), (2, 2)}

        G_covered = nx.Graph([(0, 1), (0, 0)])
        assert min_edge_dominating_set(G_covered) == {(0, 1)}

        G_path_loop = nx.Graph([(0, 1), (1, 2), (2, 2)])
        dom = min_edge_dominating_set(G_path_loop)
        covered = {u for e in dom for u in e}
        assert all(u in covered or v in covered for u, v in G_path_loop.edges())
