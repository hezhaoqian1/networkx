from decimal import Decimal

import pytest

import networkx as nx
from networkx.algorithms.approximation import min_weighted_vertex_cover


def is_cover(G, node_cover):
    return all({u, v} & node_cover for u, v in G.edges())


class TestMWVC:
    """Unit tests for the approximate minimum weighted vertex cover
    function,
    :func:`~networkx.algorithms.approximation.vertex_cover.min_weighted_vertex_cover`.

    """

    def test_unweighted_directed(self):
        # Create a star graph in which half the nodes are directed in
        # and half are directed out.
        G = nx.DiGraph()
        G.add_edges_from((0, v) for v in range(1, 26))
        G.add_edges_from((v, 0) for v in range(26, 51))
        cover = min_weighted_vertex_cover(G)
        assert 1 == len(cover)
        assert is_cover(G, cover)

    def test_unweighted_undirected(self):
        # create a simple star graph
        size = 50
        sg = nx.star_graph(size)
        cover = min_weighted_vertex_cover(sg)
        assert 1 == len(cover)
        assert is_cover(sg, cover)

    def test_weighted(self):
        wg = nx.Graph()
        wg.add_node(0, weight=10)
        wg.add_node(1, weight=1)
        wg.add_node(2, weight=1)
        wg.add_node(3, weight=1)
        wg.add_node(4, weight=1)

        wg.add_edge(0, 1)
        wg.add_edge(0, 2)
        wg.add_edge(0, 3)
        wg.add_edge(0, 4)

        wg.add_edge(1, 2)
        wg.add_edge(2, 3)
        wg.add_edge(3, 4)
        wg.add_edge(4, 1)

        cover = min_weighted_vertex_cover(wg, weight="weight")
        csum = sum(wg.nodes[node]["weight"] for node in cover)
        assert 4 == csum
        assert is_cover(wg, cover)

    def test_unweighted_self_loop(self):
        slg = nx.Graph()
        slg.add_node(0)
        slg.add_node(1)
        slg.add_node(2)

        slg.add_edge(0, 1)
        slg.add_edge(2, 2)

        cover = min_weighted_vertex_cover(slg)
        assert 2 == len(cover)
        assert is_cover(slg, cover)

    def test_weight_none_ignores_none_node_attr(self):
        G = nx.star_graph(4)
        G.nodes[0][None] = 100
        cover = min_weighted_vertex_cover(G, weight=None)
        assert len(cover) == 1
        assert is_cover(G, cover)

    def test_narrow_numpy_weights(self):
        np = pytest.importorskip("numpy")
        G = nx.Graph([(0, 1), (1, 2)])
        G.nodes[0]["w"] = np.int8(-50)
        G.nodes[1]["w"] = np.int8(100)
        G.nodes[2]["w"] = np.int8(120)
        cover = min_weighted_vertex_cover(G, weight="w")
        assert cover == {0, 2}
        assert is_cover(G, cover)

    @pytest.mark.parametrize(
        ("inf_val", "fin_hi", "fin_lo"),
        [
            (float("inf"), 100.0, 1.0),
            (float("-inf"), 100.0, 1.0),
            (Decimal("Infinity"), Decimal("100"), Decimal("1")),
            (Decimal("-Infinity"), Decimal("100"), Decimal("1")),
        ],
    )
    def test_infinite_and_decimal_infinite_weights(self, inf_val, fin_hi, fin_lo):
        # Equal infinite weights on (0, 1) must set residual cost[1] = 0
        # without producing inf - inf = NaN or Decimal InvalidOperation,
        # preserving tie-breaking (picks 0) and not corrupting finite nodes.
        G = nx.Graph()
        G.add_node(0, w=inf_val)
        G.add_node(1, w=inf_val)
        G.add_node(2, w=fin_hi)
        G.add_node(3, w=fin_lo)
        G.add_edges_from([(0, 1), (2, 1), (2, 3)])
        cover = min_weighted_vertex_cover(G, weight="w")
        assert is_cover(G, cover)
        assert 0 in cover
        assert 1 in cover
        assert 2 not in cover and 3 in cover

    @pytest.mark.parametrize("nan_val", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
    def test_nan_weights_do_not_corrupt_finite_neighbors(self, nan_val):
        # Edge (finite, NaN) and (NaN, finite) both avoid picking the NaN node
        # and never corrupt finite neighbor costs with cost[w] -= NaN.
        for edge_order in ([(1, 0), (2, 1), (3, 2)], [(0, 1), (2, 1), (3, 2)]):
            G = nx.Graph()
            G.add_node(0, w=nan_val)
            G.add_node(1, w=10)
            G.add_node(2, w=100)
            G.add_node(3, w=1)
            G.add_edges_from(edge_order)
            cover = min_weighted_vertex_cover(G, weight="w")
            assert is_cover(G, cover)
            assert 0 not in cover
            assert cover == {1, 3}

        # Edge whose endpoints are BOTH NaN still produces a valid cover
        G_both = nx.Graph()
        G_both.add_node(0, w=nan_val)
        G_both.add_node(1, w=nan_val)
        G_both.add_edge(0, 1)
        cover_both = min_weighted_vertex_cover(G_both, weight="w")
        assert is_cover(G_both, cover_both)
        assert cover_both == {0}
