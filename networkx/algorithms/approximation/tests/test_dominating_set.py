from decimal import Decimal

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

    def test_large_int_weights_no_overflow(self):
        big = 10**400
        G = nx.star_graph(4)
        G.nodes[0]["w"] = big
        for i in range(1, 5):
            G.nodes[i]["w"] = big
        dom = min_weighted_dominating_set(G, weight="w")
        assert nx.is_dominating_set(G, dom)
        assert dom == {0}

        # Distinguish 10**400 vs 10**400 + 1 accurately via exact Fraction
        G2 = nx.Graph([(0, 1)])
        G2.nodes[0]["w"] = big + 1
        G2.nodes[1]["w"] = big
        dom2 = min_weighted_dominating_set(G2, weight="w")
        assert dom2 == {1}

    @pytest.mark.parametrize("nan_val", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
    def test_nan_weights_ranked_worse_than_finite_and_inf(self, nan_val):
        # NaN-weight node ordered FIRST must not beat finite hub
        G = nx.Graph()
        G.add_node(0, w=nan_val)
        G.add_node(1, w=1)
        G.add_node(2, w=10)
        G.add_edges_from([(0, 1), (1, 2)])
        dom = min_weighted_dominating_set(G, weight="w")
        assert nx.is_dominating_set(G, dom)
        assert dom == {1}

        # Isolated NaN node alongside finite component must still be selected
        # without adding redundant already-covered nodes
        G_iso = nx.Graph([(0, 1)])
        G_iso.add_node(0, w=1)
        G_iso.add_node(1, w=1)
        G_iso.add_node(2, w=nan_val)
        dom_iso = min_weighted_dominating_set(G_iso, weight="w")
        assert nx.is_dominating_set(G_iso, dom_iso)
        assert dom_iso == {0, 2}

        # +inf uncovered node beats NaN uncovered node ordered first
        G_inf = nx.Graph([(0, 1)])
        G_inf.add_node(0, w=nan_val)
        G_inf.add_node(1, w=float("inf"))
        dom_inf = min_weighted_dominating_set(G_inf, weight="w")
        assert dom_inf == {1}

    def test_mixed_int_float_tie_breaking(self):
        # Mixed default int(1) vs float(1.0) must preserve first-node tie-breaking
        # identically to float division (no Fraction vs float 1/3 or 1/5 bias).
        G3 = nx.complete_graph(3)
        G3.nodes[1]["w"] = 1.0
        G3.nodes[2]["w"] = 100.0
        assert min_weighted_dominating_set(G3, weight="w") == {0}

        G5 = nx.complete_graph(5)
        G5.nodes[0]["w"] = 1.0
        for i in range(2, 5):
            G5.nodes[i]["w"] = 100.0
        assert min_weighted_dominating_set(G5, weight="w") == {0}

        # Exact precision still kicks in at >= 2**53 (both int and Integral)
        G_thresh = nx.Graph([(0, 1)])
        G_thresh.nodes[0]["w"] = (1 << 53) + 1
        G_thresh.nodes[1]["w"] = 1 << 53
        assert min_weighted_dominating_set(G_thresh, weight="w") == {1}
