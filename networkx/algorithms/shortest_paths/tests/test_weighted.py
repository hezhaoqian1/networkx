import decimal
import math
import random
import warnings
from decimal import Decimal
from fractions import Fraction
from unittest.mock import patch

import pytest

import networkx as nx
from networkx.algorithms.shortest_paths import weighted as weighted_mod
from networkx.utils import pairwise


def validate_path(G, s, t, soln_len, path, weight="weight"):
    assert path[0] == s
    assert path[-1] == t

    if callable(weight):
        weight_f = weight
    else:
        if G.is_multigraph():

            def weight_f(u, v, d):
                return min(e.get(weight, 1) for e in d.values())

        else:

            def weight_f(u, v, d):
                return d.get(weight, 1)

    computed = sum(weight_f(u, v, G[u][v]) for u, v in pairwise(path))
    assert soln_len == computed


def validate_length_path(G, s, t, soln_len, length, path, weight="weight"):
    assert soln_len == length
    validate_path(G, s, t, length, path, weight=weight)


class WeightedTestBase:
    """Base class for test classes that test functions for computing
    shortest paths in weighted graphs.

    """

    def setup_method(self):
        """Creates some graphs for use in the unit tests."""
        cnlti = nx.convert_node_labels_to_integers
        self.grid = cnlti(nx.grid_2d_graph(4, 4), first_label=1, ordering="sorted")
        self.cycle = nx.cycle_graph(7)
        self.directed_cycle = nx.cycle_graph(7, create_using=nx.DiGraph())
        self.XG = nx.DiGraph()
        self.XG.add_weighted_edges_from(
            [
                ("s", "u", 10),
                ("s", "x", 5),
                ("u", "v", 1),
                ("u", "x", 2),
                ("v", "y", 1),
                ("x", "u", 3),
                ("x", "v", 5),
                ("x", "y", 2),
                ("y", "s", 7),
                ("y", "v", 6),
            ]
        )
        self.MXG = nx.MultiDiGraph(self.XG)
        self.MXG.add_edge("s", "u", weight=15)
        self.XG2 = nx.DiGraph()
        self.XG2.add_weighted_edges_from(
            [
                [1, 4, 1],
                [4, 5, 1],
                [5, 6, 1],
                [6, 3, 1],
                [1, 3, 50],
                [1, 2, 100],
                [2, 3, 100],
            ]
        )

        self.XG3 = nx.Graph()
        self.XG3.add_weighted_edges_from(
            [[0, 1, 2], [1, 2, 12], [2, 3, 1], [3, 4, 5], [4, 5, 1], [5, 0, 10]]
        )

        self.XG4 = nx.Graph()
        self.XG4.add_weighted_edges_from(
            [
                [0, 1, 2],
                [1, 2, 2],
                [2, 3, 1],
                [3, 4, 1],
                [4, 5, 1],
                [5, 6, 1],
                [6, 7, 1],
                [7, 0, 1],
            ]
        )
        self.MXG4 = nx.MultiGraph(self.XG4)
        self.MXG4.add_edge(0, 1, weight=3)
        self.G = nx.DiGraph()  # no weights
        self.G.add_edges_from(
            [
                ("s", "u"),
                ("s", "x"),
                ("u", "v"),
                ("u", "x"),
                ("v", "y"),
                ("x", "u"),
                ("x", "v"),
                ("x", "y"),
                ("y", "s"),
                ("y", "v"),
            ]
        )


class TestWeightedPath(WeightedTestBase):
    def test_dijkstra(self):
        (D, P) = nx.single_source_dijkstra(self.XG, "s")
        validate_path(self.XG, "s", "v", 9, P["v"])
        assert D["v"] == 9

        validate_path(
            self.XG, "s", "v", 9, nx.single_source_dijkstra_path(self.XG, "s")["v"]
        )
        assert nx.single_source_dijkstra_path_length(self.XG, "s")["v"] == 9

        validate_path(
            self.XG, "s", "v", 9, nx.single_source_dijkstra(self.XG, "s")[1]["v"]
        )
        validate_path(
            self.MXG, "s", "v", 9, nx.single_source_dijkstra_path(self.MXG, "s")["v"]
        )

        GG = self.XG.to_undirected()
        # make sure we get lower weight
        # to_undirected might choose either edge with weight 2 or weight 3
        GG["u"]["x"]["weight"] = 2
        (D, P) = nx.single_source_dijkstra(GG, "s")
        validate_path(GG, "s", "v", 8, P["v"])
        assert D["v"] == 8  # uses lower weight of 2 on u<->x edge
        validate_path(GG, "s", "v", 8, nx.dijkstra_path(GG, "s", "v"))
        assert nx.dijkstra_path_length(GG, "s", "v") == 8

        validate_path(self.XG2, 1, 3, 4, nx.dijkstra_path(self.XG2, 1, 3))
        validate_path(self.XG3, 0, 3, 15, nx.dijkstra_path(self.XG3, 0, 3))
        assert nx.dijkstra_path_length(self.XG3, 0, 3) == 15
        validate_path(self.XG4, 0, 2, 4, nx.dijkstra_path(self.XG4, 0, 2))
        assert nx.dijkstra_path_length(self.XG4, 0, 2) == 4
        validate_path(self.MXG4, 0, 2, 4, nx.dijkstra_path(self.MXG4, 0, 2))
        validate_path(
            self.G, "s", "v", 2, nx.single_source_dijkstra(self.G, "s", "v")[1]
        )
        validate_path(
            self.G, "s", "v", 2, nx.single_source_dijkstra(self.G, "s")[1]["v"]
        )

        validate_path(self.G, "s", "v", 2, nx.dijkstra_path(self.G, "s", "v"))
        assert nx.dijkstra_path_length(self.G, "s", "v") == 2

        # NetworkXError: node s not reachable from moon
        pytest.raises(nx.NetworkXNoPath, nx.dijkstra_path, self.G, "s", "moon")
        pytest.raises(nx.NetworkXNoPath, nx.dijkstra_path_length, self.G, "s", "moon")

        validate_path(self.cycle, 0, 3, 3, nx.dijkstra_path(self.cycle, 0, 3))
        validate_path(self.cycle, 0, 4, 3, nx.dijkstra_path(self.cycle, 0, 4))

        assert nx.single_source_dijkstra(self.cycle, 0, 0) == (0, [0])

    def test_bidirectional_dijkstra(self):
        validate_length_path(
            self.XG, "s", "v", 9, *nx.bidirectional_dijkstra(self.XG, "s", "v")
        )
        validate_length_path(
            self.G, "s", "v", 2, *nx.bidirectional_dijkstra(self.G, "s", "v")
        )
        validate_length_path(
            self.cycle, 0, 3, 3, *nx.bidirectional_dijkstra(self.cycle, 0, 3)
        )
        validate_length_path(
            self.cycle, 0, 4, 3, *nx.bidirectional_dijkstra(self.cycle, 0, 4)
        )
        validate_length_path(
            self.XG3, 0, 3, 15, *nx.bidirectional_dijkstra(self.XG3, 0, 3)
        )
        validate_length_path(
            self.XG4, 0, 2, 4, *nx.bidirectional_dijkstra(self.XG4, 0, 2)
        )

        # need more tests here
        P = nx.single_source_dijkstra_path(self.XG, "s")["v"]
        validate_path(
            self.XG,
            "s",
            "v",
            sum(self.XG[u][v]["weight"] for u, v in zip(P[:-1], P[1:])),
            nx.dijkstra_path(self.XG, "s", "v"),
        )

        # check absent source
        G = nx.path_graph(2)
        pytest.raises(nx.NodeNotFound, nx.bidirectional_dijkstra, G, 3, 0)

    def test_weight_functions(self):
        def heuristic(*z):
            return sum(val**2 for val in z)

        def getpath(pred, v, s):
            return [v] if v == s else getpath(pred, pred[v], s) + [v]

        def goldberg_radzik(g, s, t, weight="weight"):
            pred, dist = nx.goldberg_radzik(g, s, weight=weight)
            dist = dist[t]
            return dist, getpath(pred, t, s)

        def astar(g, s, t, weight="weight"):
            path = nx.astar_path(g, s, t, heuristic, weight=weight)
            dist = nx.astar_path_length(g, s, t, heuristic, weight=weight)
            return dist, path

        def vlp(G, s, t, l, F, w):
            res = F(G, s, t, weight=w)
            validate_length_path(G, s, t, l, *res, weight=w)

        G = self.cycle
        s = 6
        t = 4
        path = [6] + list(range(t + 1))

        def weight(u, v, _):
            return 1 + v**2

        length = sum(weight(u, v, None) for u, v in pairwise(path))
        vlp(G, s, t, length, nx.bidirectional_dijkstra, weight)
        vlp(G, s, t, length, nx.single_source_dijkstra, weight)
        vlp(G, s, t, length, nx.single_source_bellman_ford, weight)
        vlp(G, s, t, length, goldberg_radzik, weight)
        vlp(G, s, t, length, astar, weight)

        def weight(u, v, _):
            return 2 ** (u * v)

        length = sum(weight(u, v, None) for u, v in pairwise(path))
        vlp(G, s, t, length, nx.bidirectional_dijkstra, weight)
        vlp(G, s, t, length, nx.single_source_dijkstra, weight)
        vlp(G, s, t, length, nx.single_source_bellman_ford, weight)
        vlp(G, s, t, length, goldberg_radzik, weight)
        vlp(G, s, t, length, astar, weight)

    def test_bidirectional_dijkstra_no_path(self):
        with pytest.raises(nx.NetworkXNoPath):
            G = nx.Graph()
            nx.add_path(G, [1, 2, 3])
            nx.add_path(G, [4, 5, 6])
            path = nx.bidirectional_dijkstra(G, 1, 6)

    @pytest.mark.parametrize(
        "fn",
        (
            nx.dijkstra_path,
            nx.dijkstra_path_length,
            nx.single_source_dijkstra_path,
            nx.single_source_dijkstra_path_length,
            nx.single_source_dijkstra,
            nx.dijkstra_predecessor_and_distance,
        ),
    )
    def test_absent_source(self, fn):
        G = nx.path_graph(2)
        with pytest.raises(nx.NodeNotFound):
            fn(G, 3, 0)
        # Test when source == target, which is handled specially by some functions
        with pytest.raises(nx.NodeNotFound):
            fn(G, 3, 3)

    def test_dijkstra_predecessor1(self):
        G = nx.path_graph(4)
        assert nx.dijkstra_predecessor_and_distance(G, 0) == (
            {0: [], 1: [0], 2: [1], 3: [2]},
            {0: 0, 1: 1, 2: 2, 3: 3},
        )

    def test_dijkstra_predecessor2(self):
        # 4-cycle
        G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0)])
        pred, dist = nx.dijkstra_predecessor_and_distance(G, (0))
        assert pred[0] == []
        assert pred[1] == [0]
        assert pred[2] in [[1, 3], [3, 1]]
        assert pred[3] == [0]
        assert dist == {0: 0, 1: 1, 2: 2, 3: 1}

    def test_dijkstra_predecessor3(self):
        XG = nx.DiGraph()
        XG.add_weighted_edges_from(
            [
                ("s", "u", 10),
                ("s", "x", 5),
                ("u", "v", 1),
                ("u", "x", 2),
                ("v", "y", 1),
                ("x", "u", 3),
                ("x", "v", 5),
                ("x", "y", 2),
                ("y", "s", 7),
                ("y", "v", 6),
            ]
        )
        (P, D) = nx.dijkstra_predecessor_and_distance(XG, "s")
        assert P["v"] == ["u"]
        assert D["v"] == 9
        (P, D) = nx.dijkstra_predecessor_and_distance(XG, "s", cutoff=8)
        assert "v" not in D

    def test_single_source_dijkstra_path_length(self):
        pl = nx.single_source_dijkstra_path_length
        assert dict(pl(self.MXG4, 0))[2] == 4
        spl = pl(self.MXG4, 0, cutoff=2)
        assert 2 not in spl

    def test_bidirectional_dijkstra_multigraph(self):
        G = nx.MultiGraph()
        G.add_edge("a", "b", weight=10)
        G.add_edge("a", "b", weight=100)
        dp = nx.bidirectional_dijkstra(G, "a", "b")
        assert dp == (10, ["a", "b"])

    def test_dijkstra_pred_distance_multigraph(self):
        G = nx.MultiGraph()
        G.add_edge("a", "b", key="short", foo=5, weight=100)
        G.add_edge("a", "b", key="long", bar=1, weight=110)
        p, d = nx.dijkstra_predecessor_and_distance(G, "a")
        assert p == {"a": [], "b": ["a"]}
        assert d == {"a": 0, "b": 100}

    def test_negative_edge_cycle(self):
        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        assert not nx.negative_edge_cycle(G)
        G.add_edge(8, 9, weight=-7)
        G.add_edge(9, 8, weight=3)
        graph_size = len(G)
        assert nx.negative_edge_cycle(G)
        assert graph_size == len(G)
        pytest.raises(ValueError, nx.single_source_dijkstra_path_length, G, 8)
        pytest.raises(ValueError, nx.single_source_dijkstra, G, 8)
        pytest.raises(ValueError, nx.dijkstra_predecessor_and_distance, G, 8)
        G.add_edge(9, 10)
        pytest.raises(ValueError, nx.bidirectional_dijkstra, G, 8, 10)
        G = nx.MultiDiGraph()
        G.add_edge(2, 2, weight=-1)
        assert nx.negative_edge_cycle(G)

    def test_negative_edge_cycle_empty(self):
        G = nx.DiGraph()
        assert not nx.negative_edge_cycle(G)

    def test_negative_edge_cycle_custom_weight_key(self):
        d = nx.DiGraph()
        d.add_edge("a", "b", w=-2)
        d.add_edge("b", "a", w=-1)
        assert nx.negative_edge_cycle(d, weight="w")

    def test_weight_function(self):
        """Tests that a callable weight is interpreted as a weight
        function instead of an edge attribute.

        """
        # Create a triangle in which the edge from node 0 to node 2 has
        # a large weight and the other two edges have a small weight.
        G = nx.complete_graph(3)
        G.adj[0][2]["weight"] = 10
        G.adj[0][1]["weight"] = 1
        G.adj[1][2]["weight"] = 1

        # The weight function will take the multiplicative inverse of
        # the weights on the edges. This way, weights that were large
        # before now become small and vice versa.

        def weight(u, v, d):
            return 1 / d["weight"]

        # The shortest path from 0 to 2 using the actual weights on the
        # edges should be [0, 1, 2].
        distance, path = nx.single_source_dijkstra(G, 0, 2)
        assert distance == 2
        assert path == [0, 1, 2]
        # However, with the above weight function, the shortest path
        # should be [0, 2], since that has a very small weight.
        distance, path = nx.single_source_dijkstra(G, 0, 2, weight=weight)
        assert distance == 1 / 10
        assert path == [0, 2]

    def test_all_pairs_dijkstra_path(self):
        cycle = nx.cycle_graph(7)
        p = dict(nx.all_pairs_dijkstra_path(cycle))
        assert p[0][3] == [0, 1, 2, 3]

        cycle[1][2]["weight"] = 10
        p = dict(nx.all_pairs_dijkstra_path(cycle))
        assert p[0][3] == [0, 6, 5, 4, 3]

    def test_all_pairs_dijkstra_path_length(self):
        cycle = nx.cycle_graph(7)
        pl = dict(nx.all_pairs_dijkstra_path_length(cycle))
        assert pl[0] == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}

        cycle[1][2]["weight"] = 10
        pl = dict(nx.all_pairs_dijkstra_path_length(cycle))
        assert pl[0] == {0: 0, 1: 1, 2: 5, 3: 4, 4: 3, 5: 2, 6: 1}

    def test_all_pairs_dijkstra(self):
        cycle = nx.cycle_graph(7)
        out = dict(nx.all_pairs_dijkstra(cycle))
        assert out[0][0] == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert out[0][1][3] == [0, 1, 2, 3]

        cycle[1][2]["weight"] = 10
        out = dict(nx.all_pairs_dijkstra(cycle))
        assert out[0][0] == {0: 0, 1: 1, 2: 5, 3: 4, 4: 3, 5: 2, 6: 1}
        assert out[0][1][3] == [0, 6, 5, 4, 3]


class TestDijkstraPathLength:
    """Unit tests for the :func:`networkx.dijkstra_path_length`
    function.

    """

    def test_weight_function(self):
        """Tests for computing the length of the shortest path using
        Dijkstra's algorithm with a user-defined weight function.

        """
        # Create a triangle in which the edge from node 0 to node 2 has
        # a large weight and the other two edges have a small weight.
        G = nx.complete_graph(3)
        G.adj[0][2]["weight"] = 10
        G.adj[0][1]["weight"] = 1
        G.adj[1][2]["weight"] = 1

        # The weight function will take the multiplicative inverse of
        # the weights on the edges. This way, weights that were large
        # before now become small and vice versa.

        def weight(u, v, d):
            return 1 / d["weight"]

        # The shortest path from 0 to 2 using the actual weights on the
        # edges should be [0, 1, 2]. However, with the above weight
        # function, the shortest path should be [0, 2], since that has a
        # very small weight.
        length = nx.dijkstra_path_length(G, 0, 2, weight=weight)
        assert length == 1 / 10


class TestMultiSourceDijkstra:
    """Unit tests for the multi-source dialect of Dijkstra's shortest
    path algorithms.

    """

    def test_no_sources(self):
        with pytest.raises(ValueError):
            nx.multi_source_dijkstra(nx.Graph(), {})

    def test_path_no_sources(self):
        with pytest.raises(ValueError):
            nx.multi_source_dijkstra_path(nx.Graph(), {})

    def test_path_length_no_sources(self):
        with pytest.raises(ValueError):
            nx.multi_source_dijkstra_path_length(nx.Graph(), {})

    @pytest.mark.parametrize(
        "fn",
        (
            nx.multi_source_dijkstra_path,
            nx.multi_source_dijkstra_path_length,
            nx.multi_source_dijkstra,
        ),
    )
    def test_absent_source(self, fn):
        G = nx.path_graph(2)
        with pytest.raises(nx.NodeNotFound):
            fn(G, [3], 0)
        with pytest.raises(nx.NodeNotFound):
            fn(G, [3], 3)

    def test_two_sources(self):
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, 10), (3, 4, 1)]
        G = nx.Graph()
        G.add_weighted_edges_from(edges)
        sources = {0, 4}
        distances, paths = nx.multi_source_dijkstra(G, sources)
        expected_distances = {0: 0, 1: 1, 2: 2, 3: 1, 4: 0}
        expected_paths = {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [4, 3], 4: [4]}
        assert distances == expected_distances
        assert paths == expected_paths

    def test_simple_paths(self):
        G = nx.path_graph(4)
        lengths = nx.multi_source_dijkstra_path_length(G, [0])
        assert lengths == {n: n for n in G}
        paths = nx.multi_source_dijkstra_path(G, [0])
        assert paths == {n: list(range(n + 1)) for n in G}

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_generator_sources(self, graph_cls):
        G = graph_cls()
        G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1)])
        if G.is_multigraph():
            G.add_edge(0, 1, weight=5)

        expected_dist = {0: 0, 1: 1, 2: 2}
        expected_paths = {0: [0], 1: [0, 1], 2: [0, 1, 2]}

        assert nx.multi_source_dijkstra(G, (n for n in [0])) == (
            expected_dist,
            expected_paths,
        )
        assert nx.multi_source_dijkstra(G, (n for n in [0]), target=2) == (
            2,
            [0, 1, 2],
        )
        assert nx.multi_source_dijkstra(G, (n for n in [0]), target=0) == (0, [0])
        assert nx.multi_source_dijkstra_path(G, (n for n in [0])) == expected_paths
        assert (
            nx.multi_source_dijkstra_path_length(G, (n for n in [0])) == expected_dist
        )

        # Callable weight with generator sources
        def wf(u, v, d):
            if G.is_multigraph():
                return min(attr.get("weight", 1) for attr in d.values()) * 2
            return d.get("weight", 1) * 2

        assert nx.multi_source_dijkstra(G, (n for n in [0]), target=2, weight=wf) == (
            4,
            [0, 1, 2],
        )
        assert nx.multi_source_dijkstra_path_length(G, (n for n in [0]), weight=wf) == {
            0: 0,
            1: 2,
            2: 4,
        }

        # Empty generator raises ValueError
        for fn in (
            nx.multi_source_dijkstra,
            nx.multi_source_dijkstra_path,
            nx.multi_source_dijkstra_path_length,
        ):
            with pytest.raises(ValueError):
                fn(G, (n for n in []))

        # Generator containing an absent node raises NodeNotFound
        for fn in (
            nx.multi_source_dijkstra,
            nx.multi_source_dijkstra_path,
            nx.multi_source_dijkstra_path_length,
        ):
            with pytest.raises(nx.NodeNotFound):
                fn(G, (n for n in [0, 99]))

    def test_generator_sources_preserves_insertion_order(self):
        G = nx.path_graph(3)
        assert nx.multi_source_dijkstra_path(G, (n for n in [0, 2]))[1] == [0, 1]
        assert nx.multi_source_dijkstra_path(G, (n for n in [2, 0]))[1] == [2, 1]
        assert nx.multi_source_dijkstra(G, (n for n in [2, 0, 2]), target=1) == (
            1,
            [2, 1],
        )

    @pytest.mark.parametrize(
        "fn",
        [
            nx.multi_source_dijkstra,
            nx.multi_source_dijkstra_path,
            nx.multi_source_dijkstra_path_length,
        ],
    )
    @pytest.mark.parametrize(
        "sources_factory",
        [
            lambda: [[]],
            lambda: [0, [1, 2]],
            lambda: (x for x in [[]]),
            lambda: (x for x in [0, [1, 2]]),
        ],
    )
    def test_unhashable_sources(self, fn, sources_factory):
        G = nx.path_graph(3)
        with pytest.raises(nx.NodeNotFound):
            fn(G, sources_factory())


class TestBellmanFordAndGoldbergRadzik(WeightedTestBase):
    def test_single_node_graph(self):
        G = nx.DiGraph()
        G.add_node(0)
        assert nx.single_source_bellman_ford_path(G, 0) == {0: [0]}
        assert nx.single_source_bellman_ford_path_length(G, 0) == {0: 0}
        assert nx.single_source_bellman_ford(G, 0) == ({0: 0}, {0: [0]})
        assert nx.bellman_ford_predecessor_and_distance(G, 0) == ({0: []}, {0: 0})
        assert nx.goldberg_radzik(G, 0) == ({0: None}, {0: 0})

    def test_absent_source_bellman_ford(self):
        # the check is in _bellman_ford; this provides regression testing
        # against later changes to "client" Bellman-Ford functions
        G = nx.path_graph(2)
        for fn in (
            nx.bellman_ford_predecessor_and_distance,
            nx.bellman_ford_path,
            nx.bellman_ford_path_length,
            nx.single_source_bellman_ford_path,
            nx.single_source_bellman_ford_path_length,
            nx.single_source_bellman_ford,
        ):
            pytest.raises(nx.NodeNotFound, fn, G, 3, 0)
            pytest.raises(nx.NodeNotFound, fn, G, 3, 3)

    def test_absent_source_goldberg_radzik(self):
        with pytest.raises(nx.NodeNotFound):
            G = nx.path_graph(2)
            nx.goldberg_radzik(G, 3, 0)

    def test_negative_cycle_heuristic(self):
        G = nx.DiGraph()
        G.add_edge(0, 1, weight=-1)
        G.add_edge(1, 2, weight=-1)
        G.add_edge(2, 3, weight=-1)
        G.add_edge(3, 0, weight=3)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        G.add_edge(2, 0, weight=1.999)
        assert nx.negative_edge_cycle(G, heuristic=True)
        G.edges[2, 0]["weight"] = 2
        assert not nx.negative_edge_cycle(G, heuristic=True)

    def test_negative_cycle_consistency(self):
        import random

        unif = random.uniform
        for random_seed in range(2):  # range(20):
            random.seed(random_seed)
            for density in [0.1, 0.9]:  # .3, .7, .9]:
                for N in [1, 10, 20]:  # range(1, 60 - int(30 * density)):
                    for max_cost in [1, 90]:  # [1, 10, 40, 90]:
                        G = nx.binomial_graph(N, density, seed=4, directed=True)
                        edges = ((u, v, unif(-1, max_cost)) for u, v in G.edges)
                        G.add_weighted_edges_from(edges)

                        no_heuristic = nx.negative_edge_cycle(G, heuristic=False)
                        with_heuristic = nx.negative_edge_cycle(G, heuristic=True)
                        assert no_heuristic == with_heuristic

    def test_negative_cycle(self):
        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        G.add_edge(1, 2, weight=-7)
        for i in range(5):
            pytest.raises(
                nx.NetworkXUnbounded, nx.single_source_bellman_ford_path, G, i
            )
            pytest.raises(
                nx.NetworkXUnbounded, nx.single_source_bellman_ford_path_length, G, i
            )
            pytest.raises(nx.NetworkXUnbounded, nx.single_source_bellman_ford, G, i)
            pytest.raises(
                nx.NetworkXUnbounded, nx.bellman_ford_predecessor_and_distance, G, i
            )
            pytest.raises(nx.NetworkXUnbounded, nx.goldberg_radzik, G, i)
        G = nx.cycle_graph(5)  # undirected Graph
        G.add_edge(1, 2, weight=-3)
        for i in range(5):
            pytest.raises(
                nx.NetworkXUnbounded, nx.single_source_bellman_ford_path, G, i
            )
            pytest.raises(
                nx.NetworkXUnbounded, nx.single_source_bellman_ford_path_length, G, i
            )
            pytest.raises(nx.NetworkXUnbounded, nx.single_source_bellman_ford, G, i)
            pytest.raises(
                nx.NetworkXUnbounded, nx.bellman_ford_predecessor_and_distance, G, i
            )
            pytest.raises(nx.NetworkXUnbounded, nx.goldberg_radzik, G, i)
        G = nx.DiGraph([(1, 1, {"weight": -1})])
        pytest.raises(nx.NetworkXUnbounded, nx.single_source_bellman_ford_path, G, 1)
        pytest.raises(
            nx.NetworkXUnbounded, nx.single_source_bellman_ford_path_length, G, 1
        )
        pytest.raises(nx.NetworkXUnbounded, nx.single_source_bellman_ford, G, 1)
        pytest.raises(
            nx.NetworkXUnbounded, nx.bellman_ford_predecessor_and_distance, G, 1
        )
        pytest.raises(nx.NetworkXUnbounded, nx.goldberg_radzik, G, 1)
        G = nx.MultiDiGraph([(1, 1, {"weight": -1})])
        pytest.raises(nx.NetworkXUnbounded, nx.single_source_bellman_ford_path, G, 1)
        pytest.raises(
            nx.NetworkXUnbounded, nx.single_source_bellman_ford_path_length, G, 1
        )
        pytest.raises(nx.NetworkXUnbounded, nx.single_source_bellman_ford, G, 1)
        pytest.raises(
            nx.NetworkXUnbounded, nx.bellman_ford_predecessor_and_distance, G, 1
        )
        pytest.raises(nx.NetworkXUnbounded, nx.goldberg_radzik, G, 1)

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_bellman_ford_source_equals_target_negative_cycle(self, graph_cls):
        # Negative self-loop (with a heavier parallel loop for multigraphs)
        G_loop = graph_cls()
        if G_loop.is_multigraph():
            G_loop.add_edge(0, 0, weight=5)
        G_loop.add_edge(0, 0, weight=-1)

        for fn in (
            lambda g: nx.bellman_ford_path(g, 0, 0),
            lambda g: nx.bellman_ford_path_length(g, 0, 0),
            lambda g: nx.single_source_bellman_ford(g, 0, target=0),
            lambda g: nx.shortest_path(g, 0, 0, weight="weight", method="bellman-ford"),
            lambda g: nx.shortest_path_length(
                g, 0, 0, weight="weight", method="bellman-ford"
            ),
        ):
            with pytest.raises(nx.NetworkXUnbounded):
                fn(G_loop)

        # Reachable negative cycle not containing source
        G_reach = graph_cls()
        G_reach.add_weighted_edges_from([(0, 1, 1), (1, 2, -3), (2, 3, 1), (3, 1, 1)])
        for fn in (
            lambda g: nx.bellman_ford_path(g, 0, 0),
            lambda g: nx.bellman_ford_path_length(g, 0, 0),
            lambda g: nx.single_source_bellman_ford(g, 0, target=0),
            lambda g: nx.shortest_path(g, 0, 0, weight="weight", method="bellman-ford"),
            lambda g: nx.shortest_path_length(
                g, 0, 0, weight="weight", method="bellman-ford"
            ),
        ):
            with pytest.raises(nx.NetworkXUnbounded):
                fn(G_reach)

        # Unreachable negative cycle in a disconnected component must NOT raise
        G_disc = graph_cls()
        G_disc.add_edge(0, 1, weight=2)
        G_disc.add_edge(2, 2, weight=-1)
        G_disc.add_weighted_edges_from([(3, 4, -5), (4, 5, 1), (5, 3, 1)])
        assert nx.bellman_ford_path(G_disc, 0, 0) == [0]
        assert nx.bellman_ford_path_length(G_disc, 0, 0) == 0
        assert nx.single_source_bellman_ford(G_disc, 0, target=0) == (0, [0])
        assert nx.shortest_path(
            G_disc, 0, 0, weight="weight", method="bellman-ford"
        ) == [0]
        assert (
            nx.shortest_path_length(
                G_disc, 0, 0, weight="weight", method="bellman-ford"
            )
            == 0
        )

        # Zero-weight self-loop (and directed zero-weight cycle through source)
        # must NOT raise
        G_zero = graph_cls()
        G_zero.add_edge(0, 0, weight=0)
        if G_zero.is_directed():
            G_zero.add_weighted_edges_from([(0, 1, 1), (1, 0, -1)])
        assert nx.bellman_ford_path(G_zero, 0, 0) == [0]
        assert nx.bellman_ford_path_length(G_zero, 0, 0) == 0
        assert nx.single_source_bellman_ford(G_zero, 0, target=0) == (0, [0])

        # In a directed graph, a negative cycle that reaches source (but is not
        # reachable from source) must NOT raise.
        if G_disc.is_directed():
            G_disc.add_edge(2, 0, weight=1)
            assert nx.bellman_ford_path(G_disc, 0, 0) == [0]
            assert nx.bellman_ford_path_length(G_disc, 0, 0) == 0
            assert nx.single_source_bellman_ford(G_disc, 0, target=0) == (0, [0])

        # Callable weight: negative self-loop raises, hidden self-loop returns 0/[0]
        with pytest.raises(nx.NetworkXUnbounded):
            nx.bellman_ford_path(G_zero, 0, 0, weight=lambda u, v, d: -1)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.bellman_ford_path_length(G_zero, 0, 0, weight=lambda u, v, d: -1)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.single_source_bellman_ford(
                G_zero, 0, target=0, weight=lambda u, v, d: -1
            )

        assert nx.bellman_ford_path(G_loop, 0, 0, weight=lambda u, v, d: None) == [0]
        assert (
            nx.bellman_ford_path_length(G_loop, 0, 0, weight=lambda u, v, d: None) == 0
        )
        assert nx.single_source_bellman_ford(
            G_loop, 0, target=0, weight=lambda u, v, d: None
        ) == (0, [0])

        # Absent source when source == target still raises NodeNotFound
        for fn in (
            nx.bellman_ford_path,
            nx.bellman_ford_path_length,
            nx.single_source_bellman_ford,
        ):
            with pytest.raises(nx.NodeNotFound):
                fn(G_loop, 99, 99)

    def test_zero_cycle(self):
        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        G.add_edge(2, 3, weight=-4)
        # check that zero cycle doesn't raise
        nx.goldberg_radzik(G, 1)
        nx.bellman_ford_predecessor_and_distance(G, 1)

        G.add_edge(2, 3, weight=-4.0001)
        # check that negative cycle does raise
        pytest.raises(
            nx.NetworkXUnbounded, nx.bellman_ford_predecessor_and_distance, G, 1
        )
        pytest.raises(nx.NetworkXUnbounded, nx.goldberg_radzik, G, 1)

    def test_find_negative_cycle_longer_cycle(self):
        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        nx.add_cycle(G, [3, 5, 6, 7, 8, 9])
        G.add_edge(1, 2, weight=-30)
        assert nx.find_negative_cycle(G, 1) == [0, 1, 2, 3, 4, 0]
        assert nx.find_negative_cycle(G, 7) == [2, 3, 4, 0, 1, 2]

    def test_find_negative_cycle_no_cycle(self):
        G = nx.path_graph(5, create_using=nx.DiGraph())
        pytest.raises(nx.NetworkXError, nx.find_negative_cycle, G, 3)

    def test_find_negative_cycle_single_edge(self):
        G = nx.Graph()
        G.add_edge(0, 1, weight=-1)
        assert nx.find_negative_cycle(G, 1) == [1, 0, 1]

    @staticmethod
    def _assert_negative_cycle(G, cycle, weight="weight"):
        assert len(cycle) >= 2
        assert cycle[0] == cycle[-1]
        assert len(cycle[:-1]) == len(set(cycle[:-1]))
        total = 0
        for u, v in nx.utils.pairwise(cycle):
            assert G.has_edge(u, v)
            if callable(weight):
                total += weight(u, v, G[u][v])
            elif G.is_multigraph():
                total += min(d.get(weight, 1) for d in G[u][v].values())
            else:
                total += G[u][v].get(weight, 1)
        assert total < 0

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_find_negative_cycle_self_loop(self, graph_cls):
        G = graph_cls()
        G.add_edge(0, 0, weight=-1)
        cycle = nx.find_negative_cycle(G, 0)
        assert cycle == [0, 0]
        self._assert_negative_cycle(G, cycle)

    def test_find_negative_cycle_ignores_zero_weight_self_loop(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 0, 0), (0, 1, -3), (1, 0, 2)])
        cycle = nx.find_negative_cycle(G, 0)
        self._assert_negative_cycle(G, cycle)
        assert set(cycle) == {0, 1}

    def test_find_negative_cycle_downstream_of_cycle(self):
        # Sink node 4 (out-degree 0) reaches n relaxations before the negative
        # cycle 1->2->3->1 triggers early detection, so Bellman-Ford reports an
        # off-cycle node whose predecessor walk still leads back into the cycle.
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 4, 100),
                (0, 1, 0),
                (1, 4, 50),
                (1, 2, 0),
                (2, 4, 20),
                (2, 3, 0),
                (3, 4, 10),
                (3, 1, -100),
            ]
        )
        cycle = nx.find_negative_cycle(G, 0)
        self._assert_negative_cycle(G, cycle)
        assert set(cycle) == {1, 2, 3}

    def test_find_negative_cycle_stale_heuristic_acyclic_pred(self):
        # Cycle 1->2->3->4->1 (total weight -1) plus deeper negative chain
        # 0->x0->...->x5->1 (weight -100) triggers heuristic detection while
        # predecessor pointers are temporarily acyclic.
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 1, -1)]
        )
        chain = [0, "x0", "x1", "x2", "x3", "x4", "x5", 1]
        for u, v in nx.utils.pairwise(chain):
            G.add_edge(u, v, weight=-100 if v == 1 else 0)
        cycle = nx.find_negative_cycle(G, 0)
        self._assert_negative_cycle(G, cycle)
        assert set(cycle) == {1, 2, 3, 4}

    def test_find_negative_cycle_callable_weight_and_noncomparable_nodes(self):
        a, b = object(), object()
        G = nx.DiGraph([(a, a, {"cost": 0}), (a, b, {"cost": -3}), (b, a, {"cost": 2})])

        def wf(u, v, d):
            return d["cost"]

        cycle = nx.find_negative_cycle(G, a, weight=wf)
        self._assert_negative_cycle(G, cycle, weight=wf)
        assert set(cycle) == {a, b}

    def test_find_negative_cycle_spfa_skip_order_preserved(self):
        # Equal-distance predecessor (1 -> 2, weight 0) must still participate
        # in SPFA skip checks during find_negative_cycle so valid-input cycle
        # selection matches standard Bellman-Ford order.
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, 1),
                (0, 5, 2),
                (0, 2, 1),
                (1, 4, -1),
                (1, 2, 0),
                (5, 1, -2),
                (2, 2, -1),
                (4, 1, -5),
            ]
        )
        assert nx.find_negative_cycle(G, 0) == [1, 4, 1]

    def test_negative_weight(self):
        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        G.add_edge(1, 2, weight=-3)
        assert nx.single_source_bellman_ford_path(G, 0) == {
            0: [0],
            1: [0, 1],
            2: [0, 1, 2],
            3: [0, 1, 2, 3],
            4: [0, 1, 2, 3, 4],
        }
        assert nx.single_source_bellman_ford_path_length(G, 0) == {
            0: 0,
            1: 1,
            2: -2,
            3: -1,
            4: 0,
        }
        assert nx.single_source_bellman_ford(G, 0) == (
            {0: 0, 1: 1, 2: -2, 3: -1, 4: 0},
            {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3], 4: [0, 1, 2, 3, 4]},
        )
        assert nx.bellman_ford_predecessor_and_distance(G, 0) == (
            {0: [], 1: [0], 2: [1], 3: [2], 4: [3]},
            {0: 0, 1: 1, 2: -2, 3: -1, 4: 0},
        )
        assert nx.goldberg_radzik(G, 0) == (
            {0: None, 1: 0, 2: 1, 3: 2, 4: 3},
            {0: 0, 1: 1, 2: -2, 3: -1, 4: 0},
        )

    def test_not_connected(self):
        G = nx.complete_graph(6)
        G.add_edge(10, 11)
        G.add_edge(10, 12)
        assert nx.single_source_bellman_ford_path(G, 0) == {
            0: [0],
            1: [0, 1],
            2: [0, 2],
            3: [0, 3],
            4: [0, 4],
            5: [0, 5],
        }
        assert nx.single_source_bellman_ford_path_length(G, 0) == {
            0: 0,
            1: 1,
            2: 1,
            3: 1,
            4: 1,
            5: 1,
        }
        assert nx.single_source_bellman_ford(G, 0) == (
            {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1},
            {0: [0], 1: [0, 1], 2: [0, 2], 3: [0, 3], 4: [0, 4], 5: [0, 5]},
        )
        assert nx.bellman_ford_predecessor_and_distance(G, 0) == (
            {0: [], 1: [0], 2: [0], 3: [0], 4: [0], 5: [0]},
            {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1},
        )
        assert nx.goldberg_radzik(G, 0) == (
            {0: None, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
            {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1},
        )

        # not connected, with a component not containing the source that
        # contains a negative cycle.
        G = nx.complete_graph(6)
        G.add_edges_from(
            [
                ("A", "B", {"load": 3}),
                ("B", "C", {"load": -10}),
                ("C", "A", {"load": 2}),
            ]
        )
        assert nx.single_source_bellman_ford_path(G, 0, weight="load") == {
            0: [0],
            1: [0, 1],
            2: [0, 2],
            3: [0, 3],
            4: [0, 4],
            5: [0, 5],
        }
        assert nx.single_source_bellman_ford_path_length(G, 0, weight="load") == {
            0: 0,
            1: 1,
            2: 1,
            3: 1,
            4: 1,
            5: 1,
        }
        assert nx.single_source_bellman_ford(G, 0, weight="load") == (
            {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1},
            {0: [0], 1: [0, 1], 2: [0, 2], 3: [0, 3], 4: [0, 4], 5: [0, 5]},
        )
        assert nx.bellman_ford_predecessor_and_distance(G, 0, weight="load") == (
            {0: [], 1: [0], 2: [0], 3: [0], 4: [0], 5: [0]},
            {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1},
        )
        assert nx.goldberg_radzik(G, 0, weight="load") == (
            {0: None, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
            {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1},
        )

    def test_multigraph(self):
        assert nx.bellman_ford_path(self.MXG, "s", "v") == ["s", "x", "u", "v"]
        assert nx.bellman_ford_path_length(self.MXG, "s", "v") == 9
        assert nx.single_source_bellman_ford_path(self.MXG, "s")["v"] == [
            "s",
            "x",
            "u",
            "v",
        ]
        assert nx.single_source_bellman_ford_path_length(self.MXG, "s")["v"] == 9
        D, P = nx.single_source_bellman_ford(self.MXG, "s", target="v")
        assert D == 9
        assert P == ["s", "x", "u", "v"]
        P, D = nx.bellman_ford_predecessor_and_distance(self.MXG, "s")
        assert P["v"] == ["u"]
        assert D["v"] == 9
        P, D = nx.goldberg_radzik(self.MXG, "s")
        assert P["v"] == "u"
        assert D["v"] == 9
        assert nx.bellman_ford_path(self.MXG4, 0, 2) == [0, 1, 2]
        assert nx.bellman_ford_path_length(self.MXG4, 0, 2) == 4
        assert nx.single_source_bellman_ford_path(self.MXG4, 0)[2] == [0, 1, 2]
        assert nx.single_source_bellman_ford_path_length(self.MXG4, 0)[2] == 4
        D, P = nx.single_source_bellman_ford(self.MXG4, 0, target=2)
        assert D == 4
        assert P == [0, 1, 2]
        P, D = nx.bellman_ford_predecessor_and_distance(self.MXG4, 0)
        assert P[2] == [1]
        assert D[2] == 4
        P, D = nx.goldberg_radzik(self.MXG4, 0)
        assert P[2] == 1
        assert D[2] == 4

    def test_others(self):
        assert nx.bellman_ford_path(self.XG, "s", "v") == ["s", "x", "u", "v"]
        assert nx.bellman_ford_path_length(self.XG, "s", "v") == 9
        assert nx.single_source_bellman_ford_path(self.XG, "s")["v"] == [
            "s",
            "x",
            "u",
            "v",
        ]
        assert nx.single_source_bellman_ford_path_length(self.XG, "s")["v"] == 9
        D, P = nx.single_source_bellman_ford(self.XG, "s", target="v")
        assert D == 9
        assert P == ["s", "x", "u", "v"]
        (P, D) = nx.bellman_ford_predecessor_and_distance(self.XG, "s")
        assert P["v"] == ["u"]
        assert D["v"] == 9
        (P, D) = nx.goldberg_radzik(self.XG, "s")
        assert P["v"] == "u"
        assert D["v"] == 9

    def test_path_graph(self):
        G = nx.path_graph(4)
        assert nx.single_source_bellman_ford_path(G, 0) == {
            0: [0],
            1: [0, 1],
            2: [0, 1, 2],
            3: [0, 1, 2, 3],
        }
        assert nx.single_source_bellman_ford_path_length(G, 0) == {
            0: 0,
            1: 1,
            2: 2,
            3: 3,
        }
        assert nx.single_source_bellman_ford(G, 0) == (
            {0: 0, 1: 1, 2: 2, 3: 3},
            {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3]},
        )
        assert nx.bellman_ford_predecessor_and_distance(G, 0) == (
            {0: [], 1: [0], 2: [1], 3: [2]},
            {0: 0, 1: 1, 2: 2, 3: 3},
        )
        assert nx.goldberg_radzik(G, 0) == (
            {0: None, 1: 0, 2: 1, 3: 2},
            {0: 0, 1: 1, 2: 2, 3: 3},
        )
        assert nx.single_source_bellman_ford_path(G, 3) == {
            0: [3, 2, 1, 0],
            1: [3, 2, 1],
            2: [3, 2],
            3: [3],
        }
        assert nx.single_source_bellman_ford_path_length(G, 3) == {
            0: 3,
            1: 2,
            2: 1,
            3: 0,
        }
        assert nx.single_source_bellman_ford(G, 3) == (
            {0: 3, 1: 2, 2: 1, 3: 0},
            {0: [3, 2, 1, 0], 1: [3, 2, 1], 2: [3, 2], 3: [3]},
        )
        assert nx.bellman_ford_predecessor_and_distance(G, 3) == (
            {0: [1], 1: [2], 2: [3], 3: []},
            {0: 3, 1: 2, 2: 1, 3: 0},
        )
        assert nx.goldberg_radzik(G, 3) == (
            {0: 1, 1: 2, 2: 3, 3: None},
            {0: 3, 1: 2, 2: 1, 3: 0},
        )

    def test_4_cycle(self):
        # 4-cycle
        G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0)])
        dist, path = nx.single_source_bellman_ford(G, 0)
        assert dist == {0: 0, 1: 1, 2: 2, 3: 1}
        assert path[0] == [0]
        assert path[1] == [0, 1]
        assert path[2] in [[0, 1, 2], [0, 3, 2]]
        assert path[3] == [0, 3]

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        assert pred[0] == []
        assert pred[1] == [0]
        assert pred[2] in [[1, 3], [3, 1]]
        assert pred[3] == [0]
        assert dist == {0: 0, 1: 1, 2: 2, 3: 1}

        pred, dist = nx.goldberg_radzik(G, 0)
        assert pred[0] is None
        assert pred[1] == 0
        assert pred[2] in [1, 3]
        assert pred[3] == 0
        assert dist == {0: 0, 1: 1, 2: 2, 3: 1}

    def test_negative_weight_bf_path(self):
        G = nx.DiGraph()
        G.add_nodes_from("abcd")
        G.add_edge("a", "d", weight=0)
        G.add_edge("a", "b", weight=1)
        G.add_edge("b", "c", weight=-3)
        G.add_edge("c", "d", weight=1)

        assert nx.bellman_ford_path(G, "a", "d") == ["a", "b", "c", "d"]
        assert nx.bellman_ford_path_length(G, "a", "d") == -1

    def test_zero_cycle_smoke(self):
        D = nx.DiGraph()
        D.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 1, -2)])

        nx.bellman_ford_path(D, 1, 3)
        nx.dijkstra_path(D, 1, 3)
        nx.bidirectional_dijkstra(D, 1, 3)
        # FIXME nx.goldberg_radzik(D, 1)

    def test_skip_visited_unweighted(self):
        """Check that `goldberg_radzik` correctly skips visited nodes in `topo_sort`.

        This doesn't reliably get tested by other tests because iterating over
        the `relabeled` set is not deterministic.
        """
        G = nx.Graph([(0, 4), (0, 5), (1, 3), (1, 4), (2, 3), (2, 5), (3, 5), (3, 6)])

        _, dist = nx.goldberg_radzik(G, 4)
        assert dist == {0: 1, 1: 1, 2: 3, 3: 2, 4: 0, 5: 2, 6: 3}

    def test_bellman_ford_float_absorption_reachability(self):
        # Float absorption on b->c (0.0 + 1.0 == 1e-16 + 1.0) must not drop c
        # from the relaxation queue and leave downstream node d unreachable.
        G = nx.DiGraph(
            [
                ("s", "b", {"weight": 1e-16}),
                ("s", "a", {"weight": 0.0}),
                ("a", "b", {"weight": 0.0}),
                ("b", "c", {"weight": 1.0}),
                ("c", "d", {"weight": 1.0}),
            ]
        )
        assert nx.bellman_ford_path_length(G, "s", "d") == 2.0
        assert nx.bellman_ford_path(G, "s", "d") == ["s", "a", "b", "c", "d"]
        pred, dist = nx.bellman_ford_predecessor_and_distance(G, "s")
        assert dist["d"] == 2.0
        assert pred["d"] == ["c"]
        assert list(
            nx.all_shortest_paths(G, "s", "d", weight="weight", method="bellman-ford")
        ) == [["s", "a", "b", "c", "d"]]

    def test_bellman_ford_float_absorption_no_duplicate_predecessor(self):
        G = nx.DiGraph(
            [
                ("s", "b", {"weight": 1e-16}),
                ("s", "a", {"weight": 0.0}),
                ("a", "b", {"weight": 0.0}),
                ("b", "c", {"weight": 1.0}),
                ("c", "d", {"weight": 1.0}),
            ]
        )
        pred, _ = nx.bellman_ford_predecessor_and_distance(G, "s")
        assert pred["c"] == ["b"]
        assert list(
            nx.all_shortest_paths(G, "s", "c", weight="weight", method="bellman-ford")
        ) == [["s", "a", "b", "c"]]

    def test_bellman_ford_two_pass_dense_equal_weight_predecessors(self):
        # 2-pass K_{m,m} equal-weight DAG: L1 nodes expand twice (first at dist
        # 10, then at dist 4); every L2 node must record all L1 predecessors
        # without duplicates and in exact relaxation order.
        m = 10
        layer1 = [f"L1_{i}" for i in range(m)]
        layer2 = [f"L2_{j}" for j in range(m)]
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                ("s", "a", 10),
                ("s", "b1", 1),
                ("b1", "b2", 1),
                ("b2", "b3", 1),
                ("b3", "a", 1),
            ]
        )
        for u in layer1:
            G.add_edge("a", u, weight=0)
            for v in layer2:
                G.add_edge(u, v, weight=0)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, "s")
        assert dist["a"] == 4
        for u in layer1:
            assert dist[u] == 4
            assert pred[u] == ["a"]
        for v in layer2:
            assert dist[v] == 4
            assert pred[v] == layer1

    def test_bellman_ford_two_pass_float_absorption_multi_predecessor(self):
        # Node b expands twice with absorbed float distance into multi-predecessor
        # node c (whose other predecessor is e); c must be re-enqueued after skip
        # and retain duplicate-free ordered predecessors ["b", "e"].
        G = nx.DiGraph(
            [
                ("s", "b", {"weight": 1e-16}),
                ("s", "e", {"weight": 0.0}),
                ("s", "a", {"weight": 0.0}),
                ("a", "b", {"weight": 0.0}),
                ("b", "c", {"weight": 1.0}),
                ("e", "c", {"weight": 1.0}),
                ("c", "d", {"weight": 1.0}),
            ]
        )
        pred, dist = nx.bellman_ford_predecessor_and_distance(G, "s")
        assert dist["d"] == 2.0
        assert pred["c"] == ["b", "e"]
        assert pred["d"] == ["c"]
        assert list(
            nx.all_shortest_paths(G, "s", "d", weight="weight", method="bellman-ford")
        ) == [["s", "a", "b", "c", "d"], ["s", "e", "c", "d"]]

    def test_bellman_ford_skipped_node_no_premature_reenqueue_tie_order(self):
        # An equal-distance edge from an unrelated predecessor (b1 -> v) must
        # not prematurely re-enqueue a skipped node v before its queued
        # predecessor (a) expands, preserving SPFA queue and tie-breaking order.
        G = nx.DiGraph(
            [
                ("s", "a", {"weight": 10}),
                ("s", "b0", {"weight": 0}),
                ("s", "p", {"weight": 1}),
                ("a", "e", {"weight": 1}),
                ("a", "v", {"weight": 1}),
                ("b0", "b1", {"weight": 0}),
                ("b1", "v", {"weight": 11}),
                ("p", "a", {"weight": 1}),
                ("e", "t", {"weight": 1}),
                ("v", "t", {"weight": 1}),
            ]
        )
        pred, dist = nx.bellman_ford_predecessor_and_distance(G, "s")
        assert dist == {
            "s": 0,
            "a": 2,
            "b0": 0,
            "p": 1,
            "e": 3,
            "v": 3,
            "b1": 0,
            "t": 4,
        }
        assert pred == {
            "s": [],
            "a": ["p"],
            "b0": ["s"],
            "p": ["s"],
            "e": ["a"],
            "v": ["a"],
            "b1": ["b0"],
            "t": ["e", "v"],
        }
        assert nx.bellman_ford_path(G, "s", "t") == ["s", "p", "a", "e", "t"]

    @staticmethod
    def _assert_exact_negative_cycle(G, cycle, weight="weight"):
        assert len(cycle) >= 2
        assert cycle[0] == cycle[-1]
        assert len(cycle[:-1]) == len(set(cycle[:-1]))
        weights = []
        for u, v in nx.utils.pairwise(cycle):
            assert G.has_edge(u, v)
            if callable(weight):
                w = weight(u, v, G[u][v])
            elif G.is_multigraph():
                w = min(d.get(weight, 1) for d in G[u][v].values())
            else:
                w = G[u][v].get(weight, 1)
            weights.append(w)
        has_neg_inf = any(w == -math.inf for w in weights)
        has_pos_inf = any(w == math.inf for w in weights)
        if has_neg_inf or has_pos_inf:
            assert has_neg_inf and not has_pos_inf
        else:
            assert sum((Fraction(w) for w in weights), Fraction(0)) < 0

    @staticmethod
    def _assert_acyclic_primary_pred(pred, source):
        assert pred[source] == []
        for node in pred:
            cur = node
            seen = set()
            while cur != source:
                assert cur not in seen, f"Cycle in predecessors at {cur!r}: {pred}"
                seen.add(cur)
                assert pred.get(cur), f"Missing predecessor for {cur!r}: {pred}"
                cur = pred[cur][0]

    @staticmethod
    def _assert_acyclic_gr_pred(pred, source):
        assert pred[source] is None
        for node in pred:
            cur = node
            seen = set()
            while cur != source:
                assert cur not in seen, f"Cycle in GR predecessors at {cur!r}: {pred}"
                seen.add(cur)
                cur = pred[cur]
                assert cur is not None

    def test_zero_cycle_float_absorption_3node(self):
        # 1e-16 + 1.0 == 1.0 in float64, so 1.0 + (-1.0) == 0.0 < 1e-16;
        # exact cycle weight is 0, so no negative cycle exists.
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 1e-16), (1, 2, 1.0), (2, 1, -1.0)])
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        assert not nx.negative_edge_cycle(G, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        self._assert_acyclic_primary_pred(pred, 0)
        assert 0 in pred[1] and 1 in pred[2]
        assert dist == {0: 0, 1: 1e-16, 2: 1.0}

        ss_dist, ss_paths = nx.single_source_bellman_ford(G, 0)
        assert ss_dist == {0: 0, 1: 1e-16, 2: 1.0}
        assert ss_paths == {0: [0], 1: [0, 1], 2: [0, 1, 2]}
        assert nx.bellman_ford_path(G, 0, 1) == [0, 1]
        assert nx.bellman_ford_path(G, 0, 2) == [0, 1, 2]
        assert nx.bellman_ford_path_length(G, 0, 1) == 1e-16
        assert nx.bellman_ford_path_length(G, 0, 2) == 1.0

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_pred == {0: None, 1: 0, 2: 1}
        assert gr_dist == {0: 0, 1: 1e-16, 2: 1.0}

        j_paths = nx.johnson(G)
        assert j_paths[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}
        assert j_paths[1] == {1: [1], 2: [1, 2]}
        assert j_paths[2] == {2: [2], 1: [2, 1]}

    def test_zero_cycle_float_absorption_4node_order(self):
        G = nx.DiGraph()
        G.add_nodes_from([0, 1, 3, 2])
        G.add_weighted_edges_from(
            [(0, 1, 1e-16), (1, 2, 1.0), (2, 3, 1.0), (3, 1, -2.0)]
        )
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        assert not nx.negative_edge_cycle(G, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        self._assert_acyclic_primary_pred(pred, 0)
        assert 0 in pred[1] and 1 in pred[2] and 2 in pred[3]
        assert dist == {0: 0, 1: 1e-16, 2: 1.0, 3: 2.0}

        ss_dist, ss_paths = nx.single_source_bellman_ford(G, 0)
        assert ss_dist == {0: 0, 1: 1e-16, 2: 1.0, 3: 2.0}
        assert ss_paths == {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3]}
        assert nx.bellman_ford_path(G, 0, 3) == [0, 1, 2, 3]
        assert nx.bellman_ford_path_length(G, 0, 1) == 1e-16

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_pred == {0: None, 1: 0, 2: 1, 3: 2}
        assert gr_dist == {0: 0, 1: 1e-16, 2: 1.0, 3: 2.0}

        j_paths = nx.johnson(G)
        assert j_paths[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3]}

    def test_positive_near_zero_cycle_not_unbounded(self):
        # Exact cycle weight is 1e-16 + 1.0 - 1.0 - 5e-17 = +5e-17 > 0.
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [(0, 1, 1e-16), (1, 2, 1.0), (2, 3, -1.0), (3, 0, -5e-17)]
        )
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        assert not nx.negative_edge_cycle(G, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        self._assert_acyclic_primary_pred(pred, 0)
        assert pred == {0: [], 1: [0], 2: [1], 3: [2]}
        assert dist == {0: 0, 1: 1e-16, 2: 1.0, 3: 1e-16}

        ss_dist, ss_paths = nx.single_source_bellman_ford(G, 0)
        assert ss_dist == {0: 0, 1: 1e-16, 2: 1.0, 3: 1e-16}
        assert ss_paths[3] == [0, 1, 2, 3]
        assert nx.bellman_ford_path(G, 0, 3) == [0, 1, 2, 3]
        assert nx.bellman_ford_path_length(G, 0, 3) == 1e-16

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_pred == {0: None, 1: 0, 2: 1, 3: 2}
        assert gr_dist == {0: 0, 1: 1e-16, 2: 1.0, 3: 1e-16}

        j_paths = nx.johnson(G)
        assert j_paths[0][3] == [0, 1, 2, 3]
        assert j_paths[1][0] == [1, 2, 3, 0]
        assert j_paths[2][1] == [2, 3, 0, 1]
        assert j_paths[3][2] == [3, 0, 1, 2]

    def test_zero_cycle_multidigraph_selfloops_disconnected(self):
        G = nx.MultiDiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, 1e-16),
                (0, 1, 5.0),
                (1, 2, 1.0),
                (1, 2, 9.0),
                (2, 1, -1.0),
                (2, 1, 2.0),
                (1, 1, 0.0),
                (0, 0, 3.0),
                (10, 11, 2.0),
                (10, 11, 0.5),
            ]
        )
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        assert not nx.negative_edge_cycle(G, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        self._assert_acyclic_primary_pred(pred, 0)
        assert dist == {0: 0, 1: 1e-16, 2: 1.0}
        assert 10 not in dist

        assert nx.bellman_ford_path(G, 0, 2) == [0, 1, 2]
        assert nx.bellman_ford_path_length(G, 0, 1) == 1e-16
        assert nx.bellman_ford_path_length(G, 10, 11) == 0.5

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_pred == {0: None, 1: 0, 2: 1}
        assert gr_dist == {0: 0, 1: 1e-16, 2: 1.0}

        j_paths = nx.johnson(G)
        assert j_paths[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}
        assert j_paths[10] == {10: [10], 11: [10, 11]}

    def test_zero_cycle_float32(self):
        np = pytest.importorskip("numpy")
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, np.float32(1e-8)),
                (1, 2, np.float32(1.0)),
                (2, 1, np.float32(-1.0)),
            ]
        )
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        assert not nx.negative_edge_cycle(G, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        self._assert_acyclic_primary_pred(pred, 0)
        assert dist[0] == 0
        assert dist[1] == np.float32(1e-8)
        assert dist[2] == np.float32(1.0)
        assert nx.bellman_ford_path(G, 0, 2) == [0, 1, 2]

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_dist[1] == np.float32(1e-8)

        assert nx.johnson(G)[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}

    def test_zero_cycle_decimal(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, Decimal("1e-30")),
                (1, 2, Decimal("1.0")),
                (2, 1, Decimal("-1.0")),
            ]
        )
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        assert not nx.negative_edge_cycle(G, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        self._assert_acyclic_primary_pred(pred, 0)
        assert dist[0] == 0
        assert dist[1] == Decimal("1e-30")
        assert dist[2] == Decimal("1.0")
        assert nx.bellman_ford_path(G, 0, 2) == [0, 1, 2]

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_dist[1] == Decimal("1e-30")

        assert nx.johnson(G)[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}

    def test_zero_cycle_large_float_1e308(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 1e308), (2, 1, -1e308)])
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0)
        assert not nx.negative_edge_cycle(G, heuristic=True)
        assert not nx.negative_edge_cycle(G, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
        self._assert_acyclic_primary_pred(pred, 0)
        assert dist == {0: 0, 1: 1.0, 2: 1e308}
        assert nx.bellman_ford_path(G, 0, 2) == [0, 1, 2]

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_dist == {0: 0, 1: 1.0, 2: 1e308}

        assert nx.johnson(G)[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}

    def test_zero_cycle_callable_weight(self):
        G = nx.DiGraph([(0, 1, {"w": 1e-16}), (1, 2, {"w": 1.0}), (2, 1, {"w": -1.0})])

        def wf(u, v, d):
            return d["w"]

        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0, weight=wf)
        assert not nx.negative_edge_cycle(G, weight=wf, heuristic=True)
        assert not nx.negative_edge_cycle(G, weight=wf, heuristic=False)

        pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0, weight=wf)
        self._assert_acyclic_primary_pred(pred, 0)
        assert dist == {0: 0, 1: 1e-16, 2: 1.0}
        assert nx.bellman_ford_path(G, 0, 2, weight=wf) == [0, 1, 2]

        gr_pred, gr_dist = nx.goldberg_radzik(G, 0, weight=wf)
        self._assert_acyclic_gr_pred(gr_pred, 0)
        assert gr_dist == {0: 0, 1: 1e-16, 2: 1.0}

        assert nx.johnson(G, weight=wf)[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}

    @pytest.mark.parametrize(
        ("edges", "source", "target", "cycle_nodes"),
        [
            # Exact sum Fraction(-0.1) + Fraction(-0.2) + Fraction(0.3) < 0.
            ([(0, 1, -0.1), (1, 2, -0.2), (2, 0, 0.3)], 0, 2, {0, 1, 2}),
            # Same negative cycle shifted by a +1.0 entry edge.
            (
                [(99, 0, 1.0), (0, 1, -0.1), (1, 2, -0.2), (2, 0, 0.3)],
                99,
                2,
                {0, 1, 2},
            ),
            # Exact sum 1e16 + (-1.0) + (-1e16) == -1.0 < 0 (float64 absorbs -1.0).
            ([(0, 1, 1e16), (1, 2, -1.0), (2, 0, -1e16)], 0, 2, {0, 1, 2}),
            # Mixed large int + float: exact sum 0.0 - (2**53 + 1) + 2**53 == -1 < 0.
            ([(0, 1, 0.0), (1, 2, -(2**53 + 1)), (2, 0, 2**53)], 0, 2, {0, 1, 2}),
            # Exact-0 cycle 1<->2 with chord 2->3->1 of exact sum -1.0 < 0
            # (3-color DFS on pred skips cross-edge 3->2 after 2 finishes).
            (
                [
                    (0, 1, 0.0),
                    (1, 2, 1e16),
                    (2, 1, -1e16),
                    (2, 3, -1.0),
                    (3, 1, -1e16),
                ],
                0,
                3,
                {1, 2, 3},
            ),
            # Exact-0 cycle 1<->2 with chord 1->3->2 of exact sum -1.0 < 0
            # (3-color tight-edge DFS in goldberg_radzik skips cross-edge 3->2).
            (
                [(1, 2, 1e16), (2, 1, -1e16), (1, 3, 1e16), (3, 2, -1.0)],
                1,
                3,
                {1, 2, 3},
            ),
            # Negative cycle (exact sum -0.7 < 0) where float64 absorption
            # leaves pred, pred_edge, and tight edges completely acyclic.
            (
                [
                    (0, 1, 1e16 + 2.0),
                    (1, 2, -0.9),
                    (2, 3, -1e16),
                    (3, 4, -0.9),
                    (4, 5, -0.9),
                    (5, 0, 0.0),
                ],
                0,
                5,
                {0, 1, 2, 3, 4, 5},
            ),
            # Single-source entry at 1e16 absorbs negative cycle (exact sum -0.19).
            (
                [
                    ("s", 0, 1e16),
                    ("s", 1, 1e16),
                    ("s", 2, 1e16),
                    (0, 1, 1.01),
                    (1, 2, -0.6),
                    (2, 0, -0.6),
                ],
                "s",
                2,
                {0, 1, 2},
            ),
            # Decimal absorption rounding up hides exact sum -2 < 0 with acyclic pred.
            (
                [
                    (0, 1, Decimal("1e28") + Decimal("10")),
                    (1, 2, Decimal("-4")),
                    (2, 3, Decimal("-1e28")),
                    (3, 4, Decimal("-4")),
                    (4, 5, Decimal("-4")),
                    (5, 0, Decimal("0")),
                ],
                0,
                5,
                {0, 1, 2, 3, 4, 5},
            ),
        ],
    )
    def test_missed_negative_cycle_float_absorption(
        self, edges, source, target, cycle_nodes
    ):
        G = nx.DiGraph()
        G.add_weighted_edges_from(edges)

        assert nx.negative_edge_cycle(G, heuristic=True)
        assert nx.negative_edge_cycle(G, heuristic=False)

        cycle = nx.find_negative_cycle(G, source)
        self._assert_exact_negative_cycle(G, cycle)
        assert set(cycle) == cycle_nodes

        with pytest.raises(nx.NetworkXUnbounded):
            nx.bellman_ford_predecessor_and_distance(G, source)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.single_source_bellman_ford(G, source)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.bellman_ford_path(G, source, target)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.bellman_ford_path_length(G, source, target)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.goldberg_radzik(G, source)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.johnson(G)

    def test_neg_inf_cycle_with_float_absorption_zero_cycle(self):
        # Genuine -math.inf cycle {1, 2} alongside exact 0-weight float cycle {3, 4}:
        # find_negative_cycle must return {1, 2} (not {3, 4}), and Bellman-Ford /
        # negative_edge_cycle / Johnson must detect the -inf negative cycle.
        G_both = nx.DiGraph()
        G_both.add_weighted_edges_from(
            [
                (0, 1, -math.inf),
                (1, 2, -math.inf),
                (2, 1, 1.0),
                (0, 3, 1e-16),
                (3, 4, 1.0),
                (4, 3, -1.0),
            ]
        )
        G_only = nx.DiGraph()
        G_only.add_weighted_edges_from(
            [(0, 1, -math.inf), (1, 2, -math.inf), (2, 1, 1.0)]
        )
        for G, target in ((G_both, 4), (G_only, 2)):
            assert nx.negative_edge_cycle(G, heuristic=True)
            assert nx.negative_edge_cycle(G, heuristic=False)

            cycle = nx.find_negative_cycle(G, 0)
            self._assert_exact_negative_cycle(G, cycle)
            assert set(cycle) == {1, 2}

            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_predecessor_and_distance(G, 0)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.single_source_bellman_ford(G, 0)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_path(G, 0, target)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_path_length(G, 0, target)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.goldberg_radzik(G, 0)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.johnson(G)

    @pytest.mark.parametrize("heuristic", [True, False])
    def test_negative_edge_cycle_frozen_and_callable_weight(self, heuristic):
        G_neg = nx.DiGraph([(0, 1, {"w": -1}), (1, 0, {"w": -1})])
        G_pos = nx.DiGraph([(0, 1, {"w": 1}), (1, 2, {"w": 2})])
        nx.freeze(G_neg)
        nx.freeze(G_pos)

        assert nx.negative_edge_cycle(G_neg, weight="w", heuristic=heuristic)
        assert not nx.negative_edge_cycle(G_pos, weight="w", heuristic=heuristic)

        def strict_w(u, v, d):
            return d["w"]

        assert nx.negative_edge_cycle(G_neg, weight=strict_w, heuristic=heuristic)
        assert not nx.negative_edge_cycle(G_pos, weight=strict_w, heuristic=heuristic)

        G_undir = nx.Graph([(0, 1, {"w": -1})])
        nx.freeze(G_undir)
        assert nx.negative_edge_cycle(G_undir, weight=strict_w, heuristic=heuristic)

    def test_neg_inf_plus_pos_inf_decimal_and_float32_no_crash_or_warning(self):
        G_dec = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("-Infinity")}),
                (1, 2, {"weight": Decimal("Infinity")}),
            ]
        )
        assert not nx.negative_edge_cycle(G_dec, heuristic=True)
        assert not nx.negative_edge_cycle(G_dec, heuristic=False)
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G_dec, 0)
        pred_d, dist_d = nx.bellman_ford_predecessor_and_distance(G_dec, 0)
        assert dist_d == {0: 0, 1: Decimal("-Infinity")}
        assert 2 not in dist_d
        assert pred_d == {0: [], 1: [0]}
        gr_pred_d, gr_dist_d = nx.goldberg_radzik(G_dec, 0)
        assert gr_dist_d == {0: 0, 1: Decimal("-Infinity")}
        assert gr_pred_d == {0: None, 1: 0}

        np = pytest.importorskip("numpy")
        G_f32 = nx.DiGraph(
            [
                (0, 1, {"weight": np.float32(-np.inf)}),
                (1, 2, {"weight": np.float32(np.inf)}),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not nx.negative_edge_cycle(G_f32, heuristic=True)
            assert not nx.negative_edge_cycle(G_f32, heuristic=False)
            with pytest.raises(nx.NetworkXError):
                nx.find_negative_cycle(G_f32, 0)
            _, dist_f = nx.bellman_ford_predecessor_and_distance(G_f32, 0)
            assert dist_f[1] == -math.inf and 2 not in dist_f
            _, gr_dist_f = nx.goldberg_radzik(G_f32, 0)
            assert gr_dist_f[1] == -math.inf and 2 not in gr_dist_f

    def test_mixed_huge_fraction_and_float_no_overflow(self):
        huge = Fraction(-(10**400), 1)
        G_ss = nx.DiGraph(
            [
                (0, 2, {"weight": -1.0}),
                (2, 1, {"weight": 0.0}),
                (0, 3, {"weight": 0}),
                (3, 1, {"weight": huge}),
                (1, 4, {"weight": 0.0}),
            ]
        )
        _, dist_bf = nx.bellman_ford_predecessor_and_distance(G_ss, 0)
        assert type(dist_bf[1]) is Fraction and dist_bf[1] == huge
        assert dist_bf[2] == -1.0
        assert dist_bf[4] == -math.inf
        _, dist_gr = nx.goldberg_radzik(G_ss, 0)
        assert type(dist_gr[1]) is Fraction and dist_gr[1] == huge
        assert dist_gr[4] == -math.inf
        assert not nx.negative_edge_cycle(G_ss, heuristic=True)
        assert not nx.negative_edge_cycle(G_ss, heuristic=False)

        G_ms = nx.DiGraph()
        G_ms.add_nodes_from([1, 0, 2])
        G_ms.add_edge(0, 1, weight=huge)
        G_ms.add_edge(0, 2, weight=-1.0)
        assert not nx.negative_edge_cycle(G_ms, heuristic=True)
        assert not nx.negative_edge_cycle(G_ms, heuristic=False)

    def test_ignored_decimal_nan_or_pos_inf_does_not_convert_float_distances(self):
        # Float zero-cycle forces exact fallback; ignored Decimal NaN/+Infinity
        # edges must not turn finite float distances into Decimal.
        for ignored_w in (Decimal("NaN"), Decimal("Infinity")):
            G = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e-16}),
                    (1, 2, {"weight": 1.0}),
                    (2, 1, {"weight": -1.0}),
                    (0, 3, {"weight": ignored_w}),
                ]
            )
            _, dist_bf = nx.bellman_ford_predecessor_and_distance(G, 0)
            assert type(dist_bf[1]) is float and dist_bf[1] == 1e-16
            assert type(dist_bf[2]) is float and dist_bf[2] == 1.0
            _, dist_gr = nx.goldberg_radzik(G, 0)
            assert type(dist_gr[1]) is float and dist_gr[1] == 1e-16
            assert type(dist_gr[2]) is float and dist_gr[2] == 1.0

    @pytest.mark.parametrize(
        "func",
        [nx.bellman_ford_predecessor_and_distance, nx.goldberg_radzik],
    )
    def test_multigraph_callable_weight_selfloop_key_lookup(self, func):
        G = nx.MultiDiGraph()
        G.add_edge(0, 0, key="a", w=5)
        G.add_edge(0, 0, key="b", w=-2)
        G.add_edge(0, 1, key="a", w=1)

        def wf_key(u, v, d):
            return d["a"]["w"]

        _, dist = func(G, 0, weight=wf_key)
        assert dist == {0: 0, 1: 1}

    @pytest.mark.parametrize(
        "func",
        [nx.bellman_ford_predecessor_and_distance, nx.goldberg_radzik],
    )
    def test_multigraph_callable_weight_selfloop_aggregate(self, func):
        G = nx.MultiDiGraph()
        G.add_edge(0, 0, key="a", w=5)
        G.add_edge(0, 0, key="b", w=-2)
        G.add_edge(0, 1, key="a", w=1)

        def wf_sum(u, v, d):
            return sum(a["w"] for a in d.values())

        _, dist = func(G, 0, weight=wf_sum)
        assert dist == {0: 0, 1: 1}

        G_neg = nx.MultiDiGraph()
        G_neg.add_edge(0, 0, key="a", w=1)
        G_neg.add_edge(0, 0, key="b", w=-5)
        G_neg.add_edge(0, 1, key="a", w=1)
        with pytest.raises(nx.NetworkXUnbounded):
            func(G_neg, 0, weight=wf_sum)

    def test_np_float64_goldberg_radzik_fast_path_and_tiebreak(self, monkeypatch):
        np = pytest.importorskip("numpy")
        edges_py = [(0, 1, 1.0), (0, 2, 1.0), (1, 3, 0.0), (2, 4, -1.0), (3, 4, -1.0)]
        G_py = nx.DiGraph()
        G_py.add_weighted_edges_from(edges_py)
        G_np = nx.DiGraph()
        G_np.add_weighted_edges_from((u, v, np.float64(w)) for u, v, w in edges_py)

        weighted_mod = nx.algorithms.shortest_paths.weighted
        orig_exact = weighted_mod._inner_bellman_ford_exact
        exact_calls = 0

        def spy_exact(*args, **kwargs):
            nonlocal exact_calls
            exact_calls += 1
            return orig_exact(*args, **kwargs)

        monkeypatch.setattr(weighted_mod, "_inner_bellman_ford_exact", spy_exact)

        pred_py, dist_py = nx.goldberg_radzik(G_py, 0)
        assert pred_py[4] == 3
        assert exact_calls == 0

        pred_np, dist_np = nx.goldberg_radzik(G_np, 0)
        assert pred_np[4] == 3
        assert pred_np == pred_py
        assert dist_np == dist_py
        assert exact_calls == 0

    def test_np_float64_bellman_ford_fast_path(self, monkeypatch):
        np = pytest.importorskip("numpy")
        edges_py = [(0, 1, 1.0), (0, 2, 1.0), (1, 3, 0.0), (2, 4, -1.0), (3, 4, -1.0)]
        G_np = nx.DiGraph()
        G_np.add_weighted_edges_from((u, v, np.float64(w)) for u, v, w in edges_py)

        weighted_mod = nx.algorithms.shortest_paths.weighted
        orig_exact = weighted_mod._inner_bellman_ford_exact
        exact_calls = 0

        def spy_exact(*args, **kwargs):
            nonlocal exact_calls
            exact_calls += 1
            return orig_exact(*args, **kwargs)

        monkeypatch.setattr(weighted_mod, "_inner_bellman_ford_exact", spy_exact)

        pred_bf, dist_bf = nx.bellman_ford_predecessor_and_distance(G_np, 0)
        assert pred_bf == {0: [], 1: [0], 2: [0], 3: [1], 4: [2, 3]}
        assert dist_bf == {0: 0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 0.0}
        assert exact_calls == 0

    @pytest.mark.parametrize(
        ("exact_weight", "expected_type"),
        [
            (2**53 + 1, int),
            (Fraction(1, 3), Fraction),
        ],
    )
    @pytest.mark.parametrize("algo", ["bellman_ford", "goldberg_radzik"])
    def test_mixed_exact_and_float_dag_preserves_exact_type(
        self, exact_weight, expected_type, algo
    ):
        G = nx.DiGraph(
            [
                (0, 1, {"weight": exact_weight}),
                (0, 2, {"weight": -1.0}),
            ]
        )
        if algo == "bellman_ford":
            val = nx.bellman_ford_path_length(G, 0, 1)
        else:
            _, gr_dist = nx.goldberg_radzik(G, 0)
            val = gr_dist[1]
            assert type(gr_dist[2]) is float and gr_dist[2] == -1.0
        assert type(val) is expected_type and val == exact_weight

    @pytest.mark.parametrize(
        "mode",
        ["bf_heuristic_false", "bf_heuristic_true", "single_source_bf"],
    )
    def test_zero_selfloop_does_not_trigger_exact_fallback(self, monkeypatch, mode):
        G = nx.path_graph(50, create_using=nx.DiGraph)
        G.add_edge(0, 0, weight=0.0)
        G.add_edge(0, 1, weight=-1.0)

        weighted_mod = nx.algorithms.shortest_paths.weighted
        orig_exact = weighted_mod._inner_bellman_ford_exact
        exact_calls = 0

        def spy_exact(*args, **kwargs):
            nonlocal exact_calls
            exact_calls += 1
            return orig_exact(*args, **kwargs)

        monkeypatch.setattr(weighted_mod, "_inner_bellman_ford_exact", spy_exact)

        if mode == "bf_heuristic_false":
            _, dist = nx.bellman_ford_predecessor_and_distance(G, 0, heuristic=False)
        elif mode == "bf_heuristic_true":
            _, dist = nx.bellman_ford_predecessor_and_distance(G, 0, heuristic=True)
        else:
            dist, _ = nx.single_source_bellman_ford(G, 0)

        assert dist[0] == 0
        assert dist[1] == -1.0
        assert dist[49] == 47.0
        assert exact_calls == 0


class TestJohnsonAlgorithm(WeightedTestBase):
    def test_single_node_graph(self):
        G = nx.DiGraph()
        G.add_node(0)
        assert nx.johnson(G) == {0: {0: [0]}}

    def test_negative_cycle(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                ("0", "3", 3),
                ("0", "1", -5),
                ("1", "0", -5),
                ("0", "2", 2),
                ("1", "2", 4),
                ("2", "3", 1),
            ]
        )
        pytest.raises(nx.NetworkXUnbounded, nx.johnson, G)
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                ("0", "3", 3),
                ("0", "1", -5),
                ("1", "0", -5),
                ("0", "2", 2),
                ("1", "2", 4),
                ("2", "3", 1),
            ]
        )
        pytest.raises(nx.NetworkXUnbounded, nx.johnson, G)

    def test_negative_weights(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [("0", "3", 3), ("0", "1", -5), ("0", "2", 2), ("1", "2", 4), ("2", "3", 1)]
        )
        paths = nx.johnson(G)
        assert paths == {
            "1": {"1": ["1"], "3": ["1", "2", "3"], "2": ["1", "2"]},
            "0": {
                "1": ["0", "1"],
                "0": ["0"],
                "3": ["0", "1", "2", "3"],
                "2": ["0", "1", "2"],
            },
            "3": {"3": ["3"]},
            "2": {"3": ["2", "3"], "2": ["2"]},
        }

    def test_unweighted_graph(self):
        G = nx.Graph()
        G.add_edges_from([(1, 0), (2, 1)])
        H = G.copy()
        nx.set_edge_attributes(H, values=1, name="weight")
        assert nx.johnson(G) == nx.johnson(H)

    def test_partially_weighted_graph_with_negative_edges(self):
        G = nx.DiGraph()
        G.add_edges_from([(0, 1), (1, 2), (2, 0), (1, 0)])
        G[1][0]["weight"] = -2
        G[0][1]["weight"] = 3
        G[1][2]["weight"] = -4

        H = G.copy()
        H[2][0]["weight"] = 1

        I = G.copy()
        I[2][0]["weight"] = 8

        assert nx.johnson(G) == nx.johnson(H)
        assert nx.johnson(G) != nx.johnson(I)

    def test_graphs(self):
        validate_path(self.XG, "s", "v", 9, nx.johnson(self.XG)["s"]["v"])
        validate_path(self.MXG, "s", "v", 9, nx.johnson(self.MXG)["s"]["v"])
        validate_path(self.XG2, 1, 3, 4, nx.johnson(self.XG2)[1][3])
        validate_path(self.XG3, 0, 3, 15, nx.johnson(self.XG3)[0][3])
        validate_path(self.XG4, 0, 2, 4, nx.johnson(self.XG4)[0][2])
        validate_path(self.MXG4, 0, 2, 4, nx.johnson(self.MXG4)[0][2])

    def test_johnson_float_absorption_no_spurious_negative_weight(self):
        # Negative-cycle-free directed float graph where float absorption during
        # multi-source Bellman-Ford previously skipped relaxing edge (2, 0),
        # leaving a large negative reweighted edge and crashing Dijkstra.
        G = nx.DiGraph(
            [
                (0, 2, {"weight": 8.71729431744276}),
                (0, 3, {"weight": 15.13998812782569}),
                (0, 6, {"weight": 14.394379182768455}),
                (2, 0, {"weight": -8.517294317442762}),
                (3, 1, {"weight": -7.564770821455991}),
                (3, 6, {"weight": -0.6456089450572352}),
                (6, 2, {"weight": -5.877084865325694}),
                (1, 6, {"weight": 6.919161876398755}),
                (5, 0, {"weight": -3.1043611156617095}),
            ]
        )
        assert not nx.negative_edge_cycle(G)
        fw = nx.floyd_warshall(G)
        paths = nx.johnson(G)
        for u in G:
            for v in G:
                if fw[u][v] == float("inf"):
                    assert v not in paths[u]
                else:
                    path = paths[u][v]
                    assert path[0] == u and path[-1] == v
                    path_len = sum(
                        G[x][y]["weight"] for x, y in nx.utils.pairwise(path)
                    )
                    assert path_len == pytest.approx(fw[u][v], rel=0, abs=1e-14)

    def test_johnson_decimal_neg_inf(self):
        G = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("-Infinity")}),
                (1, 2, {"weight": Decimal("1")}),
            ]
        )
        assert nx.johnson(G) == {
            0: {0: [0], 1: [0, 1], 2: [0, 1, 2]},
            1: {1: [1], 2: [1, 2]},
            2: {2: [2]},
        }

        G_cycle = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("-Infinity")}),
                (1, 0, {"weight": Decimal("1")}),
            ]
        )
        with pytest.raises(nx.NetworkXUnbounded):
            nx.johnson(G_cycle)

    def test_johnson_float_neg_inf(self):
        G = nx.DiGraph(
            [
                (0, 1, {"weight": -math.inf}),
                (0, 2, {"weight": 5.0}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        paths = nx.johnson(G)
        assert paths[0][2] == [0, 1, 2]
        assert paths == {
            0: {0: [0], 1: [0, 1], 2: [0, 1, 2]},
            1: {1: [1], 2: [1, 2]},
            2: {2: [2]},
        }

    def test_johnson_nan_weight_ignored(self):
        for nan_w, unit_w in (
            (float("nan"), 1.0),
            (Decimal("NaN"), Decimal("1.0")),
            (Decimal("sNaN"), Decimal("1.0")),
        ):
            G = nx.DiGraph(
                [
                    (0, 1, {"weight": nan_w}),
                    (0, 2, {"weight": unit_w}),
                    (2, 1, {"weight": unit_w}),
                ]
            )
            assert nx.johnson(G)[0][1] == [0, 2, 1]

    def test_johnson_mixed_huge_fraction_and_int_float_no_overflow(self):
        # Repro A: huge negative Fraction/int in dist_bellman mixed with float.
        for huge_neg in (Fraction(-(10**400), 1), -(10**400)):
            G_a = nx.DiGraph([(0, 1, {"weight": huge_neg}), (2, 1, {"weight": 1.0})])
            assert nx.johnson(G_a) == {
                0: {0: [0], 1: [0, 1]},
                1: {1: [1]},
                2: {2: [2], 1: [2, 1]},
            }

        # Repro B: negative float potential with huge positive integer edge.
        G_b = nx.DiGraph([(0, 1, {"weight": -1.0}), (1, 2, {"weight": 10**400})])
        assert nx.johnson(G_b) == {
            0: {0: [0], 1: [0, 1], 2: [0, 1, 2]},
            1: {1: [1], 2: [1, 2]},
            2: {2: [2]},
        }

        # Repro C: all-positive (has_neg=False) mixed float and huge int.
        G_c = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 10**400})])
        _, dist_bf = nx.bellman_ford_predecessor_and_distance(G_c, 0)
        assert dist_bf == {0: 0, 1: 1.0, 2: math.inf}
        _, dist_gr = nx.goldberg_radzik(G_c, 0)
        assert dist_gr == {0: 0, 1: 1.0, 2: math.inf}
        assert nx.johnson(G_c) == {
            0: {0: [0], 1: [0, 1], 2: [0, 1, 2]},
            1: {1: [1], 2: [1, 2]},
            2: {2: [2]},
        }

    def test_johnson_finite_float_reweight_overflow_and_pos_inf_parity(self):
        # Finite float64 reweighting w_e + h[u] - h[v] overflows to +inf.
        G_ovf = nx.DiGraph()
        G_ovf.add_weighted_edges_from(
            [
                (0, 1, -1e308),
                (2, 1, 1.5e308),
                (2, 3, 0.5e308),
                (3, 1, 0.5e308),
            ]
        )
        assert nx.johnson(G_ovf)[2][1] == [2, 3, 1]

        # +inf edges must be ignored consistently whether or not -inf triggers
        # Bellman-Ford fallback.
        G1 = nx.DiGraph()
        G1.add_weighted_edges_from([(0, 1, math.inf), (2, 3, 1.0)])
        G2 = nx.DiGraph()
        G2.add_weighted_edges_from([(0, 1, math.inf), (2, 3, -math.inf)])
        assert nx.johnson(G1)[0] == {0: [0]} == nx.johnson(G2)[0]

    def test_johnson_multihop_reweight_overflow_and_all_positive_overflow(self):
        # Individually finite reweighted edges whose multi-hop sum overflows to
        # +inf in Dijkstra must fall back to Bellman-Ford and return optimal
        # [0, 1, 2] rather than suboptimal [0, 3, 2].
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (9, 2, -1.5e308),
                (0, 1, 0.45e308),
                (1, 2, 0.05e308),
                (0, 3, 0.40e308),
                (3, 2, 0.20e308),
            ]
        )
        assert nx.johnson(G)[0][2] == [0, 1, 2]

        # All-positive graph (no negative potentials) preserves Dijkstra's
        # [0, 1, 2] path even when the 2-hop sum overflows float64.
        G_pos = nx.DiGraph()
        G_pos.add_weighted_edges_from([(0, 1, 1e308), (1, 2, 1e308)])
        assert nx.johnson(G_pos)[0][2] == [0, 1, 2]

    def test_johnson_exact_bf_fallback_on_float_overflow(self):
        # Unrelated negative potential triggers Dijkstra overflow fallback;
        # source 0 cannot reach any negative edge, yet exact BF must preserve
        # reachable 2-hop overflow path [0, 1, 2].
        G1 = nx.DiGraph()
        G1.add_weighted_edges_from([(9, 10, -1.0), (0, 1, 1e308), (1, 2, 1e308)])
        assert nx.johnson(G1)[0][2] == [0, 1, 2]

        # Reweighting overflow on edge (1, 2) triggers fallback; source 0
        # cannot reach the negative edge (9, 2).
        G2 = nx.DiGraph()
        G2.add_weighted_edges_from([(9, 2, -1e308), (0, 1, 1e308), (1, 2, 1e308)])
        assert nx.johnson(G2)[0][2] == [0, 1, 2]

        # Exact BF fallback must distinguish overflowing 2-hop totals
        # (2.0e308 < 2.2e308) and pick optimal [0, 1, 2].
        G3 = nx.DiGraph()
        G3.add_weighted_edges_from(
            [
                (9, 2, -1e308),
                (0, 1, 1.0e308),
                (1, 2, 1.0e308),
                (0, 3, 1.1e308),
                (3, 2, 1.1e308),
            ]
        )
        assert nx.johnson(G3)[0][2] == [0, 1, 2]

        # MultiDiGraph with -inf fallback, parallel edges, ignored NaN/+inf,
        # overflowing 2-hop path, and an isolated node.
        MG = nx.MultiDiGraph()
        MG.add_edge(9, 10, weight=-math.inf)
        MG.add_edge(0, 1, weight=1.5e308)
        MG.add_edge(0, 1, weight=1.0e308)
        MG.add_edge(0, 1, weight=float("nan"))
        MG.add_edge(1, 2, weight=1.0e308)
        MG.add_edge(0, 2, weight=math.inf)
        MG.add_edge(0, 3, weight=1.1e308)
        MG.add_edge(3, 2, weight=1.1e308)
        MG.add_node(4)
        paths_mg = nx.johnson(MG)
        assert paths_mg[0][2] == [0, 1, 2]
        assert paths_mg[9][10] == [9, 10]
        assert paths_mg[4] == {4: [4]}


class TestWeightedEdgeCasesAndFallback:
    @pytest.mark.parametrize(
        ("nan_w", "neg_w", "pos_w"),
        [
            (float("nan"), -1.0, 1.0),
            (Decimal("sNaN"), Decimal("-1.0"), Decimal("1.0")),
        ],
    )
    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_multigraph_parallel_nan_and_negative_selfloop(
        self, nan_w, neg_w, pos_w, reverse_order
    ):
        G = nx.MultiDiGraph()
        loops = [nan_w, neg_w]
        if reverse_order:
            loops.reverse()
        for w in loops:
            G.add_edge(0, 0, weight=w)
        G.add_edge(0, 1, weight=pos_w)

        with pytest.raises(nx.NetworkXUnbounded):
            nx.bellman_ford_predecessor_and_distance(G, 0)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.goldberg_radzik(G, 0)

    @pytest.mark.parametrize(
        ("nan_w", "fin_w"),
        [
            (float("nan"), 3),
            (Decimal("sNaN"), Decimal("3")),
        ],
    )
    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_multigraph_parallel_nan_and_finite_edge(self, nan_w, fin_w, reverse_order):
        G = nx.MultiDiGraph()
        weights = [nan_w, fin_w]
        if reverse_order:
            weights.reverse()
        for w in weights:
            G.add_edge(0, 1, weight=w)
        assert nx.bellman_ford_path_length(G, 0, 1) == fin_w

    @pytest.mark.parametrize("nan_w", [float("nan"), Decimal("sNaN")])
    def test_multigraph_all_parallel_nan_edges_no_path(self, nan_w):
        G = nx.MultiDiGraph()
        G.add_edge(0, 1, weight=nan_w)
        G.add_edge(0, 1, weight=nan_w)
        with pytest.raises(nx.NetworkXNoPath):
            nx.bellman_ford_path_length(G, 0, 1)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize(
        ("w02", "w21", "expected_d1"),
        [
            (1, 2, 3),
            (1.0, -0.5, 0.5),
            (Decimal("1"), Decimal("-0.5"), Decimal("0.5")),
        ],
    )
    def test_callable_weight_returning_none_hides_edges(
        self, graph_cls, w02, w21, expected_d1
    ):
        G = graph_cls()
        G.add_edge(0, 0, weight=-10, hide=True)
        G.add_edge(0, 1, weight=-5, hide=True)
        G.add_edge(0, 2, weight=w02, hide=False)
        G.add_edge(2, 1, weight=w21, hide=False)

        if G.is_multigraph():

            def wf(u, v, d):
                vals = [a["weight"] for a in d.values() if not a.get("hide")]
                return min(vals) if vals else None

        else:

            def wf(u, v, d):
                return None if d.get("hide") else d["weight"]

        _, dist_bf = nx.bellman_ford_predecessor_and_distance(G, 0, weight=wf)
        assert dist_bf == {0: 0, 2: w02, 1: expected_d1}
        assert nx.bellman_ford_path(G, 0, 1, weight=wf) == [0, 2, 1]

        _, dist_gr = nx.goldberg_radzik(G, 0, weight=wf)
        assert dist_gr == {0: 0, 2: w02, 1: expected_d1}

        assert not nx.negative_edge_cycle(G, weight=wf)
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0, weight=wf)
        assert nx.johnson(G, weight=wf)[0][1] == [0, 2, 1]

    def test_large_safe_int_does_not_trigger_exact_fallback(self, monkeypatch):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 3, 0.0),
                (2, 4, -1.0),
                (3, 4, -1.0),
                (0, 5, 2**51),
            ]
        )
        G_flt = nx.DiGraph()
        G_flt.add_weighted_edges_from(
            [
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 3, 0.0),
                (2, 4, -1.0),
                (3, 4, -1.0),
                (0, 5, float(2**51)),
            ]
        )

        weighted_mod = nx.algorithms.shortest_paths.weighted
        orig_exact = weighted_mod._inner_bellman_ford_exact
        exact_calls = 0

        def spy_exact(*args, **kwargs):
            nonlocal exact_calls
            exact_calls += 1
            return orig_exact(*args, **kwargs)

        monkeypatch.setattr(weighted_mod, "_inner_bellman_ford_exact", spy_exact)

        pred_flt, _ = nx.goldberg_radzik(G_flt, 0)
        pred, _ = nx.goldberg_radzik(G, 0)
        assert exact_calls == 0
        assert pred[4] == pred_flt[4] == 3

        nx.bellman_ford_predecessor_and_distance(G, 0)
        assert exact_calls == 0

    def test_needs_exact_float_fallback_caches_callable_weight_pass2(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, 1.0),
                (1, 2, 1.0),
                (2, 3, float(2**53)),
                (3, 4, -0.75),
                (0, 4, float(2**53 + 2)),
            ]
        )
        calls = {}

        def counting_weight(u, v, d):
            calls[(u, v)] = calls.get((u, v), 0) + 1
            return d["weight"]

        nx.bellman_ford_predecessor_and_distance(G, 0, weight=counting_weight)
        assert calls[(0, 1)] <= 2

    @pytest.mark.parametrize("heuristic", [False, True])
    def test_bellman_ford_zero_cycle_star_linear_weight_calls(self, heuristic):
        n = 200
        G = nx.DiGraph()
        G.add_edge(0, n, weight=-1.0)
        for k in range(1, n):
            G.add_edge(0, k, weight=0.0)
        for k in range(1, n - 1):
            G.add_edge(k, k + 1, weight=0.0)
        G.add_edge(n - 1, 0, weight=0.0)

        total_calls = 0

        def counting_weight(u, v, d):
            nonlocal total_calls
            total_calls += 1
            return d["weight"]

        _, dist = nx.bellman_ford_predecessor_and_distance(
            G, 0, weight=counting_weight, heuristic=heuristic
        )
        assert dist[n] == -1.0
        assert all(dist[k] == 0.0 for k in range(n))
        assert total_calls < 20 * G.number_of_edges()

    def test_disjoint_zero_cycle_and_unrelated_rounding_no_exact_fallback(
        self, monkeypatch
    ):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [(0, 1, 1.0), (1, 0, -1.0), (2, 3, -1.0), (3, 4, 0.3), (0, 2, 1.0)]
        )
        # Single-source variant where max_neg_err is non-empty even from source 0.
        G_ss = nx.DiGraph()
        G_ss.add_weighted_edges_from(
            [(0, 1, 1.0), (1, 0, -1.0), (2, 3, -1.0), (3, 4, 0.3), (0, 2, 0.0)]
        )

        weighted_mod = nx.algorithms.shortest_paths.weighted
        orig_exact = weighted_mod._inner_bellman_ford_exact
        exact_calls = 0

        def spy_exact(*args, **kwargs):
            nonlocal exact_calls
            exact_calls += 1
            return orig_exact(*args, **kwargs)

        monkeypatch.setattr(weighted_mod, "_inner_bellman_ford_exact", spy_exact)

        for H in (G, G_ss):
            nx.bellman_ford_predecessor_and_distance(H, 0)
            nx.goldberg_radzik(H, 0)
            assert not nx.negative_edge_cycle(H)
        assert exact_calls == 0

        # Positive control: when the rounding edge lies inside the cycle's SCC
        # and creates a hidden negative cycle (exact sum -5.55e-17), exact
        # fallback must trigger and detect the negative cycle.
        G_in_scc = nx.DiGraph()
        G_in_scc.add_weighted_edges_from(
            [
                (0, 1, 1.0),
                (1, 0, -1.0),
                (0, 2, 0.0),
                (2, 3, -1.0),
                (3, 4, 0.3),
                (4, 0, 0.7),
            ]
        )
        with pytest.raises(nx.NetworkXUnbounded):
            nx.goldberg_radzik(G_in_scc, 0)
        assert exact_calls >= 1
        with pytest.raises(nx.NetworkXUnbounded):
            nx.bellman_ford_predecessor_and_distance(G_in_scc, 0)
        assert nx.negative_edge_cycle(G_in_scc)

    @pytest.mark.parametrize(
        "graph_cls", [nx.DiGraph, nx.MultiDiGraph, nx.Graph, nx.MultiGraph]
    )
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize(
        "algo", ["bellman_ford_h_true", "bellman_ford_h_false", "goldberg_radzik"]
    )
    def test_unreachable_negative_selfloop_ignored(self, graph_cls, weight_mode, algo):
        G = graph_cls()
        G.add_edge(0, 1, weight=1)
        G.add_edge(2, 2, weight=-1)
        if G.is_multigraph():
            G.add_edge(0, 1, weight=3)
            G.add_edge(2, 2, weight=5)

            def weight_fn(u, v, d):
                return min(attr["weight"] for attr in d.values())

        else:

            def weight_fn(u, v, d):
                return d["weight"]

        w = "weight" if weight_mode == "attr" else weight_fn

        if algo == "bellman_ford_h_true":
            pred, dist = nx.bellman_ford_predecessor_and_distance(
                G, 0, weight=w, heuristic=True
            )
            assert pred == {0: [], 1: [0]}
            assert dist == {0: 0, 1: 1}
        elif algo == "bellman_ford_h_false":
            pred, dist = nx.bellman_ford_predecessor_and_distance(
                G, 0, weight=w, heuristic=False
            )
            assert pred == {0: [], 1: [0]}
            assert dist == {0: 0, 1: 1}
        else:
            pred, dist = nx.goldberg_radzik(G, 0, weight=w)
            assert pred == {0: None, 1: 0}
            assert dist == {0: 0, 1: 1}

        assert nx.single_source_bellman_ford(G, 0, weight=w) == (
            {0: 0, 1: 1},
            {0: [0], 1: [0, 1]},
        )
        assert nx.bellman_ford_path(G, 0, 1, weight=w) == [0, 1]
        assert nx.bellman_ford_path_length(G, 0, 1, weight=w) == 1
        with pytest.raises(nx.NetworkXError):
            nx.find_negative_cycle(G, 0, weight=w)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize(
        "block_mode", ["reverse_edge", "hidden_none", "nan_edge", "inf_edge"]
    )
    def test_unreachable_negative_selfloop_directed_or_hidden_edge(
        self, graph_cls, block_mode
    ):
        G = graph_cls()
        G.add_edge(0, 1, weight=2)
        G.add_edge(2, 2, weight=-1)
        w = "weight"

        if block_mode == "reverse_edge":
            G.add_edge(2, 0, weight=1)
        elif block_mode == "hidden_none":
            G.add_edge(0, 2, weight=1)

            def wf(u, v, d):
                if (u, v) == (0, 2):
                    return None
                if G.is_multigraph():
                    return min(attr["weight"] for attr in d.values())
                return d["weight"]

            w = wf
        elif block_mode == "nan_edge":
            G.add_edge(0, 2, weight=float("nan"))
        elif block_mode == "inf_edge":
            G.add_edge(0, 2, weight=math.inf)

        for heuristic in (True, False):
            pred_bf, dist_bf = nx.bellman_ford_predecessor_and_distance(
                G, 0, weight=w, heuristic=heuristic
            )
            assert pred_bf == {0: [], 1: [0]}
            assert dist_bf == {0: 0, 1: 2}

        pred_gr, dist_gr = nx.goldberg_radzik(G, 0, weight=w)
        assert pred_gr == {0: None, 1: 0}
        assert dist_gr == {0: 0, 1: 2}

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    def test_unreachable_negative_selfloop_does_not_call_weight(self, graph_cls):
        G = graph_cls()
        G.add_edge(0, 1, weight=1)
        G.add_edge(2, 2, weight=-1)

        def strict_weight(u, v, d):
            assert u != 2 and v != 2
            if G.is_multigraph():
                return min(attr["weight"] for attr in d.values())
            return d["weight"]

        for heuristic in (True, False):
            _, dist_bf = nx.bellman_ford_predecessor_and_distance(
                G, 0, weight=strict_weight, heuristic=heuristic
            )
            assert dist_bf == {0: 0, 1: 1}
        _, dist_gr = nx.goldberg_radzik(G, 0, weight=strict_weight)
        assert dist_gr == {0: 0, 1: 1}

    @pytest.mark.parametrize(
        "graph_cls", [nx.DiGraph, nx.MultiDiGraph, nx.Graph, nx.MultiGraph]
    )
    @pytest.mark.parametrize(
        "scenario",
        ["singleton_source", "source_with_isolated", "source_with_edge", "downstream"],
    )
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_reachable_negative_selfloop_detected(
        self, graph_cls, scenario, weight_mode
    ):
        G = graph_cls()
        if scenario == "singleton_source":
            G.add_edge(0, 0, weight=-1)
        elif scenario == "source_with_isolated":
            G.add_edge(0, 0, weight=-1)
            G.add_node(1)
        elif scenario == "source_with_edge":
            G.add_edge(0, 0, weight=-1)
            G.add_edge(0, 1, weight=2)
        elif scenario == "downstream":
            G.add_edge(0, 1, weight=2)
            G.add_edge(1, 1, weight=-1)

        if G.is_multigraph():
            loop_node = 1 if scenario == "downstream" else 0
            G.add_edge(loop_node, loop_node, weight=5)

            def weight_fn(u, v, d):
                return min(attr["weight"] for attr in d.values())

        else:

            def weight_fn(u, v, d):
                return d["weight"]

        w = "weight" if weight_mode == "attr" else weight_fn

        for heuristic in (True, False):
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_predecessor_and_distance(
                    G, 0, weight=w, heuristic=heuristic
                )
        with pytest.raises(nx.NetworkXUnbounded):
            nx.goldberg_radzik(G, 0, weight=w)

    @pytest.mark.parametrize(
        ("edge01", "loop_w"),
        [
            (None, -math.inf),
            (None, Decimal("-Infinity")),
            (None, Fraction(-1, 3)),
            (None, -1e-300),
            (1e20, -1.0),
            (1.0, -1e-30),
            (1.0, -math.inf),
            (-math.inf, -1),
            (Decimal("1e30"), Decimal("-1e-30")),
            (Decimal("1"), Decimal("-Infinity")),
            (Fraction(1, 2), Fraction(-1, 3)),
        ],
    )
    def test_reachable_negative_selfloop_numeric_types(self, edge01, loop_w):
        G = nx.DiGraph()
        if edge01 is None:
            G.add_edge(0, 0, weight=loop_w)
        else:
            G.add_edge(0, 1, weight=edge01)
            G.add_edge(1, 1, weight=loop_w)

        for heuristic in (True, False):
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_predecessor_and_distance(G, 0, heuristic=heuristic)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.goldberg_radzik(G, 0)

    @pytest.mark.parametrize(
        "loop_w",
        [
            0,
            0.0,
            -0.0,
            5,
            math.inf,
            float("nan"),
            Decimal("-0.0"),
            Decimal("sNaN"),
            None,
        ],
    )
    def test_singleton_non_negative_or_ignored_selfloop(self, loop_w):
        G = nx.DiGraph()
        G.add_edge(0, 0, weight=loop_w)
        w = (lambda u, v, d: d["weight"]) if loop_w is None else "weight"

        for heuristic in (True, False):
            assert nx.bellman_ford_predecessor_and_distance(
                G, 0, weight=w, heuristic=heuristic
            ) == ({0: []}, {0: 0})
        assert nx.goldberg_radzik(G, 0, weight=w) == ({0: None}, {0: 0})

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("nan_w", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
    def test_dijkstra_nan_edge_weights_skipped(self, graph_cls, nan_w):
        w1 = Decimal("1") if isinstance(nan_w, Decimal) else 1
        w2 = Decimal("2") if isinstance(nan_w, Decimal) else 2
        w4 = Decimal("4") if isinstance(nan_w, Decimal) else 4
        expected_dist = {0: 0, 1: w1, 2: w1 + w2, 3: w1 + w2 + w4}
        expected_pred = {0: [], 1: [0], 2: [1], 3: [2]}

        # Chord NaN (or all-NaN parallel bundle) skipped in favor of 2-hop finite
        # detour 0 -> 1 -> 2, and downstream node 3 stays finite.
        G = graph_cls()
        G.add_edge(0, 2, weight=nan_w)
        if G.is_multigraph():
            G.add_edge(0, 2, weight=nan_w)
        G.add_edge(0, 1, weight=w1)
        G.add_edge(1, 2, weight=w2)
        G.add_edge(2, 3, weight=w4)
        if G.is_multigraph():
            G.add_edge(2, 3, weight=nan_w)

        dist, paths = nx.single_source_dijkstra(G, 0)
        assert dist == expected_dist
        assert paths[2] == [0, 1, 2]
        assert paths[3] == [0, 1, 2, 3]
        assert nx.dijkstra_path(G, 0, 2) == [0, 1, 2]
        assert nx.dijkstra_path(G, 0, 3) == [0, 1, 2, 3]
        assert nx.dijkstra_path_length(G, 0, 2) == w1 + w2
        assert nx.dijkstra_path_length(G, 0, 3) == w1 + w2 + w4
        assert nx.dijkstra_predecessor_and_distance(G, 0) == (
            expected_pred,
            expected_dist,
        )
        assert nx.bidirectional_dijkstra(G, 0, 2) == (w1 + w2, [0, 1, 2])
        assert nx.bidirectional_dijkstra(G, 0, 3) == (w1 + w2 + w4, [0, 1, 2, 3])

        # Only-NaN edge (or all-NaN parallel bundle) makes target unreachable.
        G_only = graph_cls()
        G_only.add_edge(0, 1, weight=nan_w)
        if G_only.is_multigraph():
            G_only.add_edge(0, 1, weight=nan_w)

        assert nx.single_source_dijkstra(G_only, 0) == ({0: 0}, {0: [0]})
        assert nx.dijkstra_predecessor_and_distance(G_only, 0) == ({0: []}, {0: 0})
        with pytest.raises(nx.NetworkXNoPath):
            nx.single_source_dijkstra(G_only, 0, target=1)
        with pytest.raises(nx.NetworkXNoPath):
            nx.dijkstra_path(G_only, 0, 1)
        with pytest.raises(nx.NetworkXNoPath):
            nx.dijkstra_path_length(G_only, 0, 1)
        with pytest.raises(nx.NetworkXNoPath):
            nx.bidirectional_dijkstra(G_only, 0, 1)

        # Callable weight returning NaN is skipped just like None.
        G_call = graph_cls()
        G_call.add_edge(0, 2, w=w1, bad=True)
        G_call.add_edge(0, 1, w=w1)
        G_call.add_edge(1, 2, w=w2)
        G_call.add_edge(2, 3, w=w4)

        if G_call.is_multigraph():

            def wf(u, v, d):
                if any(attr.get("bad") for attr in d.values()):
                    return nan_w
                return min(attr["w"] for attr in d.values())

        else:

            def wf(u, v, d):
                return nan_w if d.get("bad") else d["w"]

        dist_c, paths_c = nx.single_source_dijkstra(G_call, 0, weight=wf)
        assert dist_c == expected_dist
        assert paths_c[3] == [0, 1, 2, 3]
        assert nx.dijkstra_path(G_call, 0, 3, weight=wf) == [0, 1, 2, 3]
        assert nx.dijkstra_path_length(G_call, 0, 3, weight=wf) == w1 + w2 + w4
        assert nx.dijkstra_predecessor_and_distance(G_call, 0, weight=wf) == (
            expected_pred,
            expected_dist,
        )
        assert nx.bidirectional_dijkstra(G_call, 0, 3, weight=wf) == (
            w1 + w2 + w4,
            [0, 1, 2, 3],
        )

    def test_dijkstra_numpy_nan_edge_weights_skipped(self):
        np = pytest.importorskip("numpy")
        for nan_w in (np.nan, np.float32("nan")):
            G = nx.DiGraph()
            G.add_edge(0, 2, weight=nan_w)
            G.add_edge(0, 1, weight=1)
            G.add_edge(1, 2, weight=2)
            assert nx.dijkstra_path(G, 0, 2) == [0, 1, 2]
            assert nx.dijkstra_path_length(G, 0, 2) == 3
            assert nx.bidirectional_dijkstra(G, 0, 2) == (3, [0, 1, 2])
            assert nx.single_source_dijkstra(G, 0, cutoff=nan_w) == ({}, {})

    @pytest.mark.parametrize("cutoff", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
    def test_dijkstra_nan_cutoff(self, cutoff):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 1), (1, 2, 2)])

        assert nx.single_source_dijkstra(G, 0, cutoff=cutoff) == ({}, {})
        assert nx.single_source_dijkstra_path(G, 0, cutoff=cutoff) == {}
        assert nx.single_source_dijkstra_path_length(G, 0, cutoff=cutoff) == {}
        with pytest.raises(nx.NetworkXNoPath):
            nx.single_source_dijkstra(G, 0, target=0, cutoff=cutoff)
        with pytest.raises(nx.NetworkXNoPath):
            nx.single_source_dijkstra(G, 0, target=1, cutoff=cutoff)

        assert nx.multi_source_dijkstra(G, {0, 2}, cutoff=cutoff) == ({}, {})
        assert nx.multi_source_dijkstra_path(G, {0, 2}, cutoff=cutoff) == {}
        assert nx.multi_source_dijkstra_path_length(G, {0, 2}, cutoff=cutoff) == {}
        with pytest.raises(nx.NetworkXNoPath):
            nx.multi_source_dijkstra(G, {0, 2}, target=0, cutoff=cutoff)
        with pytest.raises(nx.NetworkXNoPath):
            nx.multi_source_dijkstra(G, {0, 2}, target=1, cutoff=cutoff)

        assert nx.dijkstra_predecessor_and_distance(G, 0, cutoff=cutoff) == ({}, {})
        assert dict(nx.all_pairs_dijkstra(G, cutoff=cutoff)) == {
            0: ({}, {}),
            1: ({}, {}),
            2: ({}, {}),
        }
        assert dict(nx.all_pairs_dijkstra_path(G, cutoff=cutoff)) == {
            0: {},
            1: {},
            2: {},
        }
        assert dict(nx.all_pairs_dijkstra_path_length(G, cutoff=cutoff)) == {
            0: {},
            1: {},
            2: {},
        }

        with pytest.raises(nx.NodeNotFound):
            nx.single_source_dijkstra(G, 99, cutoff=cutoff)
        with pytest.raises(nx.NodeNotFound):
            nx.dijkstra_predecessor_and_distance(G, 99, cutoff=cutoff)
        with pytest.raises(ValueError):
            nx.multi_source_dijkstra(G, set(), cutoff=cutoff)

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("cutoff", [-1, -0.5, -math.inf])
    def test_dijkstra_negative_cutoff(self, graph_cls, cutoff):
        G = graph_cls()
        G.add_weighted_edges_from([(0, 1, 1), (1, 2, 0)])
        if G.is_multigraph():
            G.add_edge(0, 1, weight=3)

        assert nx.single_source_dijkstra(G, 0, cutoff=cutoff) == ({}, {})
        assert nx.single_source_dijkstra_path(G, 0, cutoff=cutoff) == {}
        assert nx.single_source_dijkstra_path_length(G, 0, cutoff=cutoff) == {}
        with pytest.raises(nx.NetworkXNoPath):
            nx.single_source_dijkstra(G, 0, target=0, cutoff=cutoff)
        with pytest.raises(nx.NetworkXNoPath):
            nx.single_source_dijkstra(G, 0, target=1, cutoff=cutoff)

        assert nx.multi_source_dijkstra(G, {0, 2}, cutoff=cutoff) == ({}, {})
        assert nx.multi_source_dijkstra(G, (n for n in [0, 2]), cutoff=cutoff) == (
            {},
            {},
        )
        assert nx.multi_source_dijkstra_path(G, {0, 2}, cutoff=cutoff) == {}
        assert nx.multi_source_dijkstra_path_length(G, {0, 2}, cutoff=cutoff) == {}
        with pytest.raises(nx.NetworkXNoPath):
            nx.multi_source_dijkstra(G, {0, 2}, target=0, cutoff=cutoff)
        with pytest.raises(nx.NetworkXNoPath):
            nx.multi_source_dijkstra(G, {0, 2}, target=1, cutoff=cutoff)

        assert nx.dijkstra_predecessor_and_distance(G, 0, cutoff=cutoff) == ({}, {})
        assert dict(nx.all_pairs_dijkstra(G, cutoff=cutoff)) == {
            0: ({}, {}),
            1: ({}, {}),
            2: ({}, {}),
        }
        assert dict(nx.all_pairs_dijkstra_path(G, cutoff=cutoff)) == {
            0: {},
            1: {},
            2: {},
        }
        assert dict(nx.all_pairs_dijkstra_path_length(G, cutoff=cutoff)) == {
            0: {},
            1: {},
            2: {},
        }

        # Callable weight with negative cutoff
        assert nx.single_source_dijkstra(
            G, 0, cutoff=cutoff, weight=lambda u, v, d: 1
        ) == ({}, {})

        # Missing source and empty sources still raise before cutoff short-circuit
        with pytest.raises(nx.NodeNotFound):
            nx.single_source_dijkstra(G, 99, cutoff=cutoff)
        with pytest.raises(nx.NodeNotFound):
            nx.single_source_dijkstra_path_length(G, 99, cutoff=cutoff)
        with pytest.raises(nx.NodeNotFound):
            nx.dijkstra_predecessor_and_distance(G, 99, cutoff=cutoff)
        with pytest.raises(nx.NodeNotFound):
            nx.multi_source_dijkstra(G, (n for n in [0, 99]), cutoff=cutoff)
        with pytest.raises(ValueError):
            nx.multi_source_dijkstra(G, set(), cutoff=cutoff)
        with pytest.raises(ValueError):
            nx.multi_source_dijkstra(G, (n for n in []), cutoff=cutoff)
        with pytest.raises(ValueError):
            nx.multi_source_dijkstra_path_length(G, (n for n in []), cutoff=cutoff)

    @pytest.mark.parametrize("cutoff", [0, 0.0, -0.0])
    def test_dijkstra_zero_cutoff_preserves_zero_distance_paths(self, cutoff):
        G = nx.DiGraph([(0, 1, {"weight": 0}), (1, 2, {"weight": 1})])
        assert nx.single_source_dijkstra(G, 0, cutoff=cutoff) == (
            {0: 0, 1: 0},
            {0: [0], 1: [0, 1]},
        )
        assert nx.single_source_dijkstra(G, 0, target=0, cutoff=cutoff) == (0, [0])
        assert nx.single_source_dijkstra(G, 0, target=1, cutoff=cutoff) == (0, [0, 1])
        with pytest.raises(nx.NetworkXNoPath):
            nx.single_source_dijkstra(G, 0, target=2, cutoff=cutoff)
        assert nx.dijkstra_predecessor_and_distance(G, 0, cutoff=cutoff) == (
            {0: [], 1: [0]},
            {0: 0, 1: 0},
        )

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize(
        ("dtype_name", "weights", "expected_total"),
        [
            ("int8", [60, 70, 50], 180),
            ("uint8", [200, 100, 150], 450),
            ("int16", [20000, 20000, 10000], 50000),
            ("int64", [2**62, 2**62, 10], 2**63 + 10),
            ("float16", [40000.0, 40000.0, 10000.0], 90000.0),
            ("float32", [3e38, 3e38, 1e38], None),
        ],
    )
    def test_dijkstra_narrow_numpy_weights_no_overflow(
        self, graph_cls, dtype_name, weights, expected_total
    ):
        np = pytest.importorskip("numpy")
        dtype = getattr(np, dtype_name)
        G = graph_cls()
        unwrapped = []
        for i, val in enumerate(weights):
            w = dtype(val)
            unwrapped.append(w.item())
            G.add_edge(i, i + 1, weight=w)
            if G.is_multigraph():
                G.add_edge(i, i + 1, key="alt", weight=w)
        total = expected_total if expected_total is not None else sum(unwrapped)
        first = unwrapped[0]

        if G.is_multigraph():

            def wf(u, v, d):
                return min(a["weight"] for a in d.values())

        else:

            def wf(u, v, d):
                return d["weight"]

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for w_arg in ("weight", wf):
                assert nx.dijkstra_path_length(G, 0, 3, weight=w_arg) == total
                assert nx.dijkstra_path(G, 0, 3, weight=w_arg) == [0, 1, 2, 3]
                assert nx.bidirectional_dijkstra(G, 0, 3, weight=w_arg) == (
                    total,
                    [0, 1, 2, 3],
                )
                dist, paths = nx.single_source_dijkstra(G, 0, weight=w_arg)
                assert dist[3] == total
                assert paths[3] == [0, 1, 2, 3]
                pred, pdist = nx.dijkstra_predecessor_and_distance(G, 0, weight=w_arg)
                assert pdist[3] == total
                assert pred[3] == [2]
                cut_dist = nx.single_source_dijkstra_path_length(
                    G, 0, cutoff=dtype(weights[0]), weight=w_arg
                )
                assert cut_dist == {0: 0, 1: first}

    def test_dijkstra_narrow_numpy_eccentricity_no_overflow(self):
        np = pytest.importorskip("numpy")
        G = nx.Graph(
            [
                (0, 1, {"weight": np.int8(60)}),
                (1, 2, {"weight": np.int8(70)}),
                (2, 3, {"weight": np.int8(50)}),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert nx.eccentricity(G, weight="weight") == {
                0: 180,
                1: 120,
                2: 130,
                3: 180,
            }

    @pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph])
    def test_dijkstra_multigraph_custom_keys_and_weight_none(self, graph_cls):
        G = graph_cls()
        G.add_edge(0, 1, key="k1", weight=5)
        G.add_edge(1, 2, key="k2", weight=3)
        G.add_edge(0, 2, key="k3", weight=float("nan"))
        G.add_edge(0, 2, key="k4", weight=None)
        assert nx.dijkstra_path_length(G, 0, 2) == 8
        assert nx.bidirectional_dijkstra(G, 0, 2) == (8, [0, 1, 2])
        assert nx.single_source_dijkstra(G, 0, cutoff=8) == (
            {0: 0, 1: 5, 2: 8},
            {0: [0], 1: [0, 1], 2: [0, 1, 2]},
        )

        # weight=None looks up key None in edge attribute dict, matching _weight_function.
        H = graph_cls()
        ek01 = H.add_edge(0, 1, key="a")
        H[0][1][ek01][None] = 7
        ek12 = H.add_edge(1, 2, key="b")
        H[1][2][ek12][None] = 2
        ek02 = H.add_edge(0, 2, key="c")
        H[0][2][ek02][None] = None
        assert nx.dijkstra_path_length(H, 0, 2, weight=None) == 9
        assert nx.bidirectional_dijkstra(H, 0, 2, weight=None) == (9, [0, 1, 2])

    @pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph])
    def test_multigraph_mixed_narrow_numpy_and_python_weights(self, graph_cls):
        np = pytest.importorskip("numpy")

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Precision loss when comparing float32 with Python float (both orders)
            for ws, expected in (
                ((np.float32(1.0), 0.99999999), 0.99999999),
                ((0.99999999, np.float32(1.0)), 0.99999999),
                ((np.float32(1.0), 1.00000001), 1.0),
                ((1.00000001, np.float32(1.0)), 1.0),
                ((np.array(np.float32(1.0)), 0.99999999), 0.99999999),
                ((0.99999999, np.array(np.float32(1.0))), 0.99999999),
            ):
                G = graph_cls()
                for w in ws:
                    G.add_edge(0, 1, weight=w)
                assert nx.single_source_dijkstra_path_length(G, 0)[1] == expected
                assert (
                    nx.single_source_dijkstra_path_length(G, 0, cutoff=5)[1] == expected
                )
                assert nx.dijkstra_predecessor_and_distance(G, 0)[1][1] == expected
                assert nx.bidirectional_dijkstra(G, 0, 1)[0] == expected
                assert nx.bellman_ford_path_length(G, 0, 1) == expected
                assert nx.goldberg_radzik(G, 0)[1][1] == expected

            # Verify Johnson selects the strictly shorter parallel edge over a detour
            for ws, expected_path in (
                ((np.float32(1.0), 0.99999999), [0, 2]),
                ((0.99999999, np.float32(1.0)), [0, 2]),
                ((1.00000001, np.float32(1.0)), [0, 2]),
            ):
                G_j = graph_cls()
                for w in ws:
                    G_j.add_edge(0, 2, weight=w)
                G_j.add_edge(0, 1, weight=0.5)
                G_j.add_edge(1, 2, weight=0.500000005)
                assert nx.johnson(G_j)[0][2] == expected_path

            # float16 vs out-of-range int must not emit RuntimeWarning
            for ws in ((np.float16(1.5), 70000), (70000, np.float16(1.5))):
                G_f16 = graph_cls()
                for w in ws:
                    G_f16.add_edge(0, 1, weight=w)
                assert nx.single_source_dijkstra_path_length(G_f16, 0)[1] == 1.5
                assert (
                    nx.single_source_dijkstra_path_length(G_f16, 0, cutoff=10)[1] == 1.5
                )
                assert nx.dijkstra_predecessor_and_distance(G_f16, 0)[1][1] == 1.5
                assert nx.bellman_ford_path_length(G_f16, 0, 1) == 1.5
                assert nx.goldberg_radzik(G_f16, 0)[1][1] == 1.5
                assert nx.johnson(G_f16)[0][1] == [0, 1]

            # float32 vs huge Python int must not raise OverflowError
            for ws in ((np.float32(1.0), 10**400), (10**400, np.float32(1.0))):
                G_huge = graph_cls()
                for w in ws:
                    G_huge.add_edge(0, 1, weight=w)
                assert nx.single_source_dijkstra_path_length(G_huge, 0)[1] == 1.0
                assert (
                    nx.single_source_dijkstra_path_length(G_huge, 0, cutoff=10)[1]
                    == 1.0
                )
                assert nx.dijkstra_predecessor_and_distance(G_huge, 0)[1][1] == 1.0
                assert nx.bellman_ford_path_length(G_huge, 0, 1) == 1.0
                assert nx.goldberg_radzik(G_huge, 0)[1][1] == 1.0
                assert nx.johnson(G_huge)[0][1] == [0, 1]

            # Narrow integer scalars mixed with larger Python ints stay unwrapped ints
            for pair, expected_sum in (
                ((np.int8(100), 1000), 200),
                ((1000, np.int8(100)), 200),
                ((np.uint8(200), 300), 400),
                ((300, np.uint8(200)), 400),
            ):
                G_int = graph_cls()
                for w in pair:
                    G_int.add_edge(0, 1, weight=w)
                    G_int.add_edge(1, 2, weight=w)
                d_cut = nx.single_source_dijkstra_path_length(G_int, 0, cutoff=500)[2]
                assert type(d_cut) is int and d_cut == expected_sum
                d_bf = nx.bellman_ford_path_length(G_int, 0, 2)
                assert type(d_bf) is int and d_bf == expected_sum
                d_gr = nx.goldberg_radzik(G_int, 0)[1][2]
                assert type(d_gr) is int and d_gr == expected_sum

            # 0-d object None and NumPy NaN parallel edges are skipped cleanly
            G_skip = graph_cls()
            G_skip.add_edge(0, 1, weight=np.array(None, dtype=object))
            G_skip.add_edge(0, 1, weight=np.float32("nan"))
            G_skip.add_edge(0, 1, weight=np.float32(2.5))
            assert nx.single_source_dijkstra_path_length(G_skip, 0, cutoff=5)[1] == 2.5
            assert nx.bellman_ford_path_length(G_skip, 0, 1) == 2.5

            # Decimal and Fraction parallel weights remain exact and untouched
            G_dec = graph_cls()
            G_dec.add_edge(0, 1, weight=Decimal("1.50"))
            G_dec.add_edge(0, 1, weight=Decimal("1.25"))
            d_dec = nx.single_source_dijkstra_path_length(
                G_dec, 0, cutoff=Decimal("5")
            )[1]
            assert isinstance(d_dec, Decimal) and d_dec == Decimal("1.25")

            G_frac = graph_cls()
            G_frac.add_edge(0, 1, weight=Fraction(1, 2))
            G_frac.add_edge(0, 1, weight=Fraction(1, 3))
            d_frac = nx.single_source_dijkstra_path_length(
                G_frac, 0, cutoff=Fraction(2, 1)
            )[1]
            assert isinstance(d_frac, Fraction) and d_frac == Fraction(1, 3)

    def test_multidigraph_negative_mixed_narrow_numpy_weights(self):
        np = pytest.importorskip("numpy")

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for ws, expected in (
                ((np.float32(-1.0), -1.00000001), -1.00000001),
                ((-1.00000001, np.float32(-1.0)), -1.00000001),
                ((np.float32(-1.0), -0.99999999), -1.0),
                ((-0.99999999, np.float32(-1.0)), -1.0),
                ((np.uint8(10), -1), -1),
                ((-1, np.uint8(10)), -1),
            ):
                G = nx.MultiDiGraph()
                for w in ws:
                    G.add_edge(0, 1, weight=w)
                assert nx.bellman_ford_path_length(G, 0, 1) == expected
                assert nx.goldberg_radzik(G, 0)[1][1] == expected
                assert nx.johnson(G)[0][1] == [0, 1]


class TestWeightedBatch50ARegressions:
    """Regression tests for narrow NumPy overflow, float64 overflow, Johnson
    reweighting cancellation/clamping, mixed huge-int Dijkstra overflow,
    Decimal FloatOperation trap, and zero-weight self-loop predecessors.
    """

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_narrow_numpy_no_wrap_or_overflow_bf_gr_johnson(
        self, graph_cls, weight_mode, use_view
    ):
        np = pytest.importorskip("numpy")

        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        def _wrap(G):
            return nx.subgraph_view(G) if use_view else G

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # 1. uint8 wraparound: 200 + 200 == 400 (must not wrap to 144).
            G_u8 = graph_cls()
            G_u8.add_edge(0, 1, weight=np.uint8(200))
            G_u8.add_edge(1, 2, weight=np.uint8(200))
            G_u8.add_edge(0, 2, weight=np.uint8(250))
            G_u8.add_node(99)  # disconnected
            H_u8 = _wrap(G_u8)
            w_u8 = _make_weight(H_u8)

            pred_bf, dist_bf = nx.bellman_ford_predecessor_and_distance(
                H_u8, 0, weight=w_u8
            )
            assert dist_bf == {0: 0, 1: 200, 2: 250}
            assert pred_bf[2] == [0]
            assert 99 not in dist_bf
            _, dist_gr = nx.goldberg_radzik(H_u8, 0, weight=w_u8)
            assert dist_gr == {0: 0, 1: 200, 2: 250}
            assert not nx.negative_edge_cycle(H_u8, weight=w_u8)
            with pytest.raises(nx.NetworkXError):
                nx.find_negative_cycle(H_u8, 0, weight=w_u8)
            assert nx.johnson(H_u8, weight=w_u8)[0][2] == [0, 2]

            # 2. float16 overflow: 40000 + 40000 == 80000.0 (must not drop node 2).
            G_f16 = graph_cls()
            G_f16.add_edge(0, 1, weight=np.float16(40000))
            G_f16.add_edge(1, 2, weight=np.float16(40000))
            G_f16.add_node(99)
            H_f16 = _wrap(G_f16)
            w_f16 = _make_weight(H_f16)

            _, dist_bf16 = nx.bellman_ford_predecessor_and_distance(
                H_f16, 0, weight=w_f16
            )
            assert dist_bf16 == {0: 0, 1: 40000.0, 2: 80000.0}
            assert type(dist_bf16[2]) is float
            _, dist_gr16 = nx.goldberg_radzik(H_f16, 0, weight=w_f16)
            assert dist_gr16 == {0: 0, 1: 40000.0, 2: 80000.0}
            assert type(dist_gr16[2]) is float
            assert not nx.negative_edge_cycle(H_f16, weight=w_f16)
            assert nx.johnson(H_f16, weight=w_f16)[0][2] == [0, 1, 2]

            # 3. float32 overflow: 3e38 + 3e38 == 6e38 (fits in float64).
            G_f32 = graph_cls()
            w32 = np.float32(3e38)
            G_f32.add_edge(0, 1, weight=w32)
            G_f32.add_edge(1, 2, weight=w32)
            H_f32 = _wrap(G_f32)
            w_f32 = _make_weight(H_f32)
            expected_f32_sum = w32.item() + w32.item()
            _, dist_bf32 = nx.bellman_ford_predecessor_and_distance(
                H_f32, 0, weight=w_f32
            )
            assert dist_bf32[2] == expected_f32_sum
            assert type(dist_bf32[2]) is float
            _, dist_gr32 = nx.goldberg_radzik(H_f32, 0, weight=w_f32)
            assert dist_gr32[2] == expected_f32_sum
            assert nx.johnson(H_f32, weight=w_f32)[0][2] == [0, 1, 2]

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_narrow_numpy_positive_int8_cycle_not_negative_and_exact_fallback_f16(
        self, graph_cls, weight_mode
    ):
        np = pytest.importorskip("numpy")

        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # All-positive int8 cycle: 100 + 100 wraps to -56 in int8!
            G_pos = graph_cls()
            G_pos.add_edge(0, 1, weight=np.int8(100))
            G_pos.add_edge(1, 2, weight=np.int8(100))
            G_pos.add_edge(2, 0, weight=np.int8(10))
            w_pos = _make_weight(G_pos)

            assert not nx.negative_edge_cycle(G_pos, weight=w_pos, heuristic=True)
            assert not nx.negative_edge_cycle(G_pos, weight=w_pos, heuristic=False)
            with pytest.raises(nx.NetworkXError):
                nx.find_negative_cycle(G_pos, 0, weight=w_pos)
            _, dist_bf = nx.bellman_ford_predecessor_and_distance(
                G_pos, 0, weight=w_pos
            )
            assert dist_bf == {0: 0, 1: 100, 2: 200}
            assert type(dist_bf[2]) is int
            _, dist_gr = nx.goldberg_radzik(G_pos, 0, weight=w_pos)
            assert dist_gr == {0: 0, 1: 100, 2: 200}
            assert nx.johnson(G_pos, weight=w_pos)[0][2] == [0, 1, 2]

            # Exact fallback triggered on float16 graph must return finite Python
            # float 80000.0 rather than casting to np.float16(inf).
            G_ex = graph_cls()
            G_ex.add_edge(0, 1, weight=np.float16(40000))
            G_ex.add_edge(1, 2, weight=np.float16(40000))
            G_ex.add_edge(0, 3, weight=1e-16)
            G_ex.add_edge(3, 4, weight=1.0)
            G_ex.add_edge(4, 3, weight=-1.0)
            w_ex = _make_weight(G_ex)

            _, dist_ex_bf = nx.bellman_ford_predecessor_and_distance(
                G_ex, 0, weight=w_ex
            )
            assert dist_ex_bf[2] == 80000.0 and type(dist_ex_bf[2]) is float
            _, dist_ex_gr = nx.goldberg_radzik(G_ex, 0, weight=w_ex)
            assert dist_ex_gr[2] == 80000.0 and type(dist_ex_gr[2]) is float
            assert nx.johnson(G_ex, weight=w_ex)[0][2] == [0, 1, 2]

            # 1-node self-loop with callable returning 0-d numpy array / None.
            G_one = graph_cls()
            G_one.add_edge(0, 0, w=np.array(None, dtype=object))
            wf_one = (
                (lambda u, v, d: next(iter(d.values()))["w"])
                if G_one.is_multigraph()
                else (lambda u, v, d: d["w"])
            )
            assert nx.bellman_ford_predecessor_and_distance(
                G_one, 0, weight=wf_one
            ) == ({0: []}, {0: 0})
            assert nx.goldberg_radzik(G_one, 0, weight=wf_one) == ({0: None}, {0: 0})

            G_one_neg = graph_cls()
            G_one_neg.add_edge(0, 0, w=np.array(np.int8(-1)))
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_predecessor_and_distance(G_one_neg, 0, weight=wf_one)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.goldberg_radzik(G_one_neg, 0, weight=wf_one)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_float64_overflow_reachability_cancellation_and_negative_cycle(
        self, graph_cls, weight_mode
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        # 1. Positive overflow chain drops node 2 without exact fallback;
        # also verify optimal path selection among two overflowing paths.
        G_pos = graph_cls()
        G_pos.add_edge(0, 1, weight=1.0e308)
        G_pos.add_edge(1, 2, weight=1.0e308)
        G_pos.add_edge(0, 3, weight=1.1e308)
        G_pos.add_edge(3, 2, weight=1.1e308)
        G_pos.add_edge(0, 4, weight=math.inf)  # explicit +inf still skipped
        w_pos = _make_weight(G_pos)

        for heuristic in (True, False):
            pred_bf, dist_bf = nx.bellman_ford_predecessor_and_distance(
                G_pos, 0, weight=w_pos, heuristic=heuristic
            )
            assert dist_bf[2] == math.inf
            assert pred_bf[2] == [1]
            assert 4 not in dist_bf
        assert nx.bellman_ford_path(G_pos, 0, 2, weight=w_pos) == [0, 1, 2]
        assert nx.bellman_ford_path_length(G_pos, 0, 2, weight=w_pos) == math.inf
        pred_gr, dist_gr = nx.goldberg_radzik(G_pos, 0, weight=w_pos)
        assert dist_gr[2] == math.inf
        assert pred_gr[2] == 1
        assert 4 not in dist_gr

        # 2. Downstream finite cancellation: +1e308 + 1e308 - 1e308 == 1e308.
        G_cancel = graph_cls()
        G_cancel.add_edge(0, 1, weight=1e308)
        G_cancel.add_edge(1, 2, weight=1e308)
        G_cancel.add_edge(2, 3, weight=-1e308)
        w_c = _make_weight(G_cancel)

        _, dist_c_bf = nx.bellman_ford_predecessor_and_distance(G_cancel, 0, weight=w_c)
        assert dist_c_bf == {0: 0, 1: 1e308, 2: math.inf, 3: 1e308}
        _, dist_c_gr = nx.goldberg_radzik(G_cancel, 0, weight=w_c)
        assert dist_c_gr == {0: 0, 1: 1e308, 2: math.inf, 3: 1e308}
        assert not nx.negative_edge_cycle(G_cancel, weight=w_c)
        assert nx.johnson(G_cancel, weight=w_c)[0][3] == [0, 1, 2, 3]

        # 3. Negative overflow with positive cancellation: -1e308 - 1e308 + 1e308 == -1e308,
        # plus positive cycle sum (-1e308 - 1e308 + 1.5e308 + 1.5e308 == +1e308 > 0).
        G_neg_cancel = graph_cls()
        G_neg_cancel.add_edge(0, 1, weight=-1e308)
        G_neg_cancel.add_edge(1, 2, weight=-1e308)
        G_neg_cancel.add_edge(2, 3, weight=1.5e308)
        G_neg_cancel.add_edge(3, 0, weight=1.5e308)
        w_nc = _make_weight(G_neg_cancel)

        assert not nx.negative_edge_cycle(G_neg_cancel, weight=w_nc, heuristic=True)
        assert not nx.negative_edge_cycle(G_neg_cancel, weight=w_nc, heuristic=False)
        _, dist_nc_bf = nx.bellman_ford_predecessor_and_distance(
            G_neg_cancel, 0, weight=w_nc
        )
        assert dist_nc_bf == {0: 0, 1: -1e308, 2: -math.inf, 3: -0.5e308}
        _, dist_nc_gr = nx.goldberg_radzik(G_neg_cancel, 0, weight=w_nc)
        assert dist_nc_gr == {0: 0, 1: -1e308, 2: -math.inf, 3: -0.5e308}

        # 4. Reachable negative cycle hidden behind +1e308 + 1e308 overflow.
        G_neg_cyc = graph_cls()
        G_neg_cyc.add_edge(0, 1, weight=1e308)
        G_neg_cyc.add_edge(1, 2, weight=1e308)
        G_neg_cyc.add_edge(2, 3, weight=-1.5e308)
        G_neg_cyc.add_edge(3, 0, weight=-1.5e308)
        w_neg = _make_weight(G_neg_cyc)

        assert nx.negative_edge_cycle(G_neg_cyc, weight=w_neg, heuristic=True)
        assert nx.negative_edge_cycle(G_neg_cyc, weight=w_neg, heuristic=False)
        cyc = nx.find_negative_cycle(G_neg_cyc, 0, weight=w_neg)
        assert set(cyc) == {0, 1, 2, 3} and cyc[0] == cyc[-1]
        for heuristic in (True, False):
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_predecessor_and_distance(
                    G_neg_cyc, 0, weight=w_neg, heuristic=heuristic
                )
        with pytest.raises(nx.NetworkXUnbounded):
            nx.goldberg_radzik(G_neg_cyc, 0, weight=w_neg)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.johnson(G_neg_cyc, weight=w_neg)

    def test_float64_numpy_overflow_no_runtime_warning(self):
        np = pytest.importorskip("numpy")
        G = nx.DiGraph(
            [
                (0, 1, {"weight": np.float64(1e308)}),
                (1, 2, {"weight": np.float64(1e308)}),
                (2, 3, {"weight": np.float64(-1e308)}),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _, dist_bf = nx.bellman_ford_predecessor_and_distance(G, 0)
            assert dist_bf == {0: 0, 1: 1e308, 2: math.inf, 3: 1e308}
            _, dist_gr = nx.goldberg_radzik(G, 0)
            assert dist_gr == {0: 0, 1: 1e308, 2: math.inf, 3: 1e308}

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_johnson_potential_cancellation_and_no_negative_clamping(
        self, graph_cls, weight_mode, use_view
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        def _wrap(G):
            return nx.subgraph_view(G) if use_view else G

        # 1. Float64 left-to-right absorption (cost 100 vs cost 2).
        G1 = graph_cls()
        G1.add_edge(9, 0, weight=-1e20)
        G1.add_edge(0, 1, weight=1.0)
        G1.add_edge(1, 2, weight=1.0)
        G1.add_edge(0, 2, weight=100.0)
        H1 = _wrap(G1)
        assert nx.johnson(H1, weight=_make_weight(H1))[0][2] == [0, 1, 2]

        # 2. Float64 asymmetric absorption (h[0]=0, h[2]=-1e20).
        G1b = graph_cls()
        G1b.add_edge(9, 2, weight=-1e20)
        G1b.add_edge(0, 1, weight=1.0)
        G1b.add_edge(1, 2, weight=1.0)
        G1b.add_edge(0, 2, weight=100.0)
        H1b = _wrap(G1b)
        assert nx.johnson(H1b, weight=_make_weight(H1b))[0][2] == [0, 1, 2]

        # 3. Float64 infeasible potential: clamping w < 0 -> 0 picks cost 3.8 vs 3.5.
        G2 = graph_cls()
        G2.add_edge(9, 0, weight=-1e16)
        G2.add_edge(0, 1, weight=-0.5)
        G2.add_edge(1, 2, weight=4.0)
        G2.add_edge(0, 2, weight=3.8)
        H2 = _wrap(G2)
        assert nx.johnson(H2, weight=_make_weight(H2))[0][2] == [0, 1, 2]

        # 4. Decimal cancellation & clamping under FloatOperation trap.
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            G3 = graph_cls()
            G3.add_edge(9, 0, weight=Decimal("-1e30"))
            G3.add_edge(0, 1, weight=Decimal("1"))
            G3.add_edge(1, 2, weight=Decimal("1"))
            G3.add_edge(0, 2, weight=Decimal("100"))
            H3 = _wrap(G3)
            assert nx.johnson(H3, weight=_make_weight(H3))[0][2] == [0, 1, 2]

            G4 = graph_cls()
            G4.add_edge(9, 0, weight=Decimal("-1e30"))
            G4.add_edge(0, 1, weight=Decimal("-0.5"))
            G4.add_edge(1, 2, weight=Decimal("4.0"))
            G4.add_edge(0, 2, weight=Decimal("3.8"))
            H4 = _wrap(G4)
            assert nx.johnson(H4, weight=_make_weight(H4))[0][2] == [0, 1, 2]

        # 5. Mixed int (> 2**53) and float in johnson must preserve exact precision.
        G5 = graph_cls()
        G5.add_edge(9, 0, weight=-float(2**53))
        G5.add_edge(0, 1, weight=2**53 + 2)
        G5.add_edge(0, 2, weight=2**53 + 1)
        G5.add_edge(2, 1, weight=0)
        H5 = _wrap(G5)
        assert nx.johnson(H5, weight=_make_weight(H5))[0][1] == [0, 2, 1]

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("huge", [10**400, Fraction(10**400, 1)])
    @pytest.mark.parametrize("huge_first", [True, False])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_dijkstra_and_bidirectional_mixed_huge_int_fraction_float_overflow(
        self, graph_cls, huge, huge_first, weight_mode
    ):
        G = graph_cls()
        w01, w12 = (huge, 1.0) if huge_first else (1.0, huge)
        G.add_edge(0, 1, weight=w01)
        G.add_edge(1, 2, weight=w12)
        if G.is_multigraph():
            G.add_edge(0, 1, weight=w01)

        if weight_mode == "attr":
            w_arg = "weight"
        elif G.is_multigraph():

            def w_arg(u, v, d):
                return min(a["weight"] for a in d.values())

        else:

            def w_arg(u, v, d):
                return d["weight"]

        assert nx.dijkstra_path_length(G, 0, 2, weight=w_arg) == math.inf
        assert nx.dijkstra_path(G, 0, 2, weight=w_arg) == [0, 1, 2]
        assert nx.single_source_dijkstra_path_length(G, 0, weight=w_arg)[2] == math.inf
        dist, paths = nx.single_source_dijkstra(G, 0, weight=w_arg)
        assert dist[2] == math.inf and paths[2] == [0, 1, 2]
        pred, pdist = nx.dijkstra_predecessor_and_distance(G, 0, weight=w_arg)
        assert pdist[2] == math.inf and pred[2] == [1]
        assert (
            nx.single_source_dijkstra_path_length(G, 0, cutoff=math.inf, weight=w_arg)[
                2
            ]
            == math.inf
        )
        assert (
            nx.dijkstra_predecessor_and_distance(G, 0, cutoff=math.inf, weight=w_arg)[
                1
            ][2]
            == math.inf
        )
        assert nx.bidirectional_dijkstra(G, 0, 2, weight=w_arg) == (
            math.inf,
            [0, 1, 2],
        )
        assert nx.bellman_ford_path_length(G, 0, 2, weight=w_arg) == math.inf
        assert nx.goldberg_radzik(G, 0, weight=w_arg)[1][2] == math.inf

        # Shorter finite alternative beats overflowing path.
        G.add_edge(0, 3, weight=1.0)
        G.add_edge(3, 2, weight=2.0)
        assert nx.dijkstra_path_length(G, 0, 2, weight=w_arg) == 3.0
        assert nx.bidirectional_dijkstra(G, 0, 2, weight=w_arg) == (3.0, [0, 3, 2])

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_decimal_float_operation_trap_bf_gr_find_neg_cycle_avg_spl(
        self, graph_cls, weight_mode
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            # Strongly connected positive Decimal graph + disconnected node for BF/GR.
            G = graph_cls()
            G.add_edge(0, 1, weight=Decimal("1.5"))
            G.add_edge(1, 2, weight=Decimal("2.25"))
            G.add_edge(2, 0, weight=Decimal("0.75"))
            if G.is_multigraph():
                G.add_edge(0, 1, weight=Decimal("5.0"))
            w = _make_weight(G)

            expected_avg = (
                Decimal("13.5") / Decimal("6")
                if G.is_directed()
                else Decimal("9.0") / Decimal("6")
            )
            avg_bf = nx.average_shortest_path_length(G, weight=w, method="bellman-ford")
            assert avg_bf == expected_avg

            G.add_node(99)  # disconnected
            G.add_edge(0, 3, weight=Decimal("Infinity"))
            G.add_edge(0, 4, weight=Decimal("sNaN"))
            if G.is_multigraph() and weight_mode == "callable":
                # Keep callable NaN-safe on multigraph
                def w_safe(u, v, d):
                    vals = [a["weight"] for a in d.values() if not a["weight"].is_nan()]
                    return min(vals) if vals else Decimal("NaN")

                w = w_safe

            pred_bf, dist_bf = nx.bellman_ford_predecessor_and_distance(G, 0, weight=w)
            assert dist_bf[0] == 0
            assert dist_bf[1] == Decimal("1.5")
            assert 99 not in dist_bf and 3 not in dist_bf and 4 not in dist_bf
            assert pred_bf[0] == []
            pred_gr, dist_gr = nx.goldberg_radzik(G, 0, weight=w)
            assert dist_gr[1] == Decimal("1.5")
            assert 99 not in dist_gr and 3 not in dist_gr and 4 not in dist_gr
            assert pred_gr[0] is None
            assert not nx.negative_edge_cycle(G, weight=w, heuristic=True)
            assert not nx.negative_edge_cycle(G, weight=w, heuristic=False)
            with pytest.raises(nx.NetworkXError):
                nx.find_negative_cycle(G, 0, weight=w)
            j_paths = nx.johnson(G, weight=w)
            assert j_paths[0][1] == [0, 1]

            # Directed negative-edge (acyclic) & negative-cycle cases under trap.
            if G.is_directed():
                G_neg_dag = graph_cls()
                G_neg_dag.add_edge(0, 1, weight=Decimal("2.0"))
                G_neg_dag.add_edge(1, 2, weight=Decimal("-1.5"))
                G_neg_dag.add_edge(0, 2, weight=Decimal("1.0"))
                w_dag = _make_weight(G_neg_dag)
                _, dist_dag_bf = nx.bellman_ford_predecessor_and_distance(
                    G_neg_dag, 0, weight=w_dag
                )
                assert dist_dag_bf == {0: 0, 1: Decimal("2.0"), 2: Decimal("0.5")}
                _, dist_dag_gr = nx.goldberg_radzik(G_neg_dag, 0, weight=w_dag)
                assert dist_dag_gr == {0: 0, 1: Decimal("2.0"), 2: Decimal("0.5")}
                assert nx.johnson(G_neg_dag, weight=w_dag)[0][2] == [0, 1, 2]

                G_neg_cyc = graph_cls()
                G_neg_cyc.add_edge(0, 1, weight=Decimal("1.0"))
                G_neg_cyc.add_edge(1, 2, weight=Decimal("-2.5"))
                G_neg_cyc.add_edge(2, 0, weight=Decimal("1.0"))
                w_cyc = _make_weight(G_neg_cyc)
                assert nx.negative_edge_cycle(G_neg_cyc, weight=w_cyc, heuristic=True)
                assert nx.negative_edge_cycle(G_neg_cyc, weight=w_cyc, heuristic=False)
                cyc = nx.find_negative_cycle(G_neg_cyc, 0, weight=w_cyc)
                assert set(cyc) == {0, 1, 2} and cyc[0] == cyc[-1]
                with pytest.raises(nx.NetworkXUnbounded):
                    nx.bellman_ford_predecessor_and_distance(G_neg_cyc, 0, weight=w_cyc)
                with pytest.raises(nx.NetworkXUnbounded):
                    nx.goldberg_radzik(G_neg_cyc, 0, weight=w_cyc)

                # 1-node negative Decimal self-loop under trap.
                G_one = graph_cls()
                G_one.add_edge(0, 0, weight=Decimal("-1"))
                w_one = _make_weight(G_one)
                assert nx.find_negative_cycle(G_one, 0, weight=w_one) == [0, 0]
                with pytest.raises(nx.NetworkXUnbounded):
                    nx.bellman_ford_predecessor_and_distance(G_one, 0, weight=w_one)
                with pytest.raises(nx.NetworkXUnbounded):
                    nx.goldberg_radzik(G_one, 0, weight=w_one)

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_zero_weight_selfloop_not_appended_to_pred(
        self, graph_cls, weight_mode, use_view
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        def _wrap(G):
            return nx.subgraph_view(G) if use_view else G

        # 1. Singleton 0-weight self-loop: 1-node invariance.
        G1 = graph_cls()
        G1.add_edge(0, 0, weight=0)
        if G1.is_multigraph():
            G1.add_edge(0, 0, weight=5)
        H1 = _wrap(G1)
        w1 = _make_weight(H1)

        assert nx.dijkstra_predecessor_and_distance(H1, 0, weight=w1) == (
            {0: []},
            {0: 0},
        )
        assert nx.dijkstra_predecessor_and_distance(H1, 0, cutoff=10, weight=w1) == (
            {0: []},
            {0: 0},
        )
        for heuristic in (True, False):
            assert nx.bellman_ford_predecessor_and_distance(
                H1, 0, weight=w1, heuristic=heuristic
            ) == ({0: []}, {0: 0})

        # 2. Multi-node graph with 0-weight self-loops + equal-distance diamond.
        G = graph_cls()
        G.add_edge(0, 0, weight=0)
        G.add_edge(0, 1, weight=1)
        G.add_edge(0, 2, weight=1)
        G.add_edge(1, 1, weight=0)
        G.add_edge(1, 3, weight=1)
        G.add_edge(2, 3, weight=1)
        G.add_edge(3, 3, weight=0)
        if G.is_multigraph():
            G.add_edge(0, 0, weight=3)
            G.add_edge(3, 3, weight=7)
        H = _wrap(G)
        w = _make_weight(H)

        for cutoff in (None, 5):
            pred_d, dist_d = nx.dijkstra_predecessor_and_distance(
                H, 0, cutoff=cutoff, weight=w
            )
            assert dist_d == {0: 0, 1: 1, 2: 1, 3: 2}
            assert pred_d[0] == []
            assert pred_d[1] == [0]
            assert pred_d[2] == [0]
            assert set(pred_d[3]) == {1, 2} and len(pred_d[3]) == 2
            for u, ps in pred_d.items():
                assert u not in ps

        for heuristic in (True, False):
            pred_bf, dist_bf = nx.bellman_ford_predecessor_and_distance(
                H, 0, weight=w, heuristic=heuristic
            )
            assert dist_bf == {0: 0, 1: 1, 2: 1, 3: 2}
            assert pred_bf[0] == []
            assert pred_bf[1] == [0]
            assert pred_bf[2] == [0]
            assert set(pred_bf[3]) == {1, 2} and len(pred_bf[3]) == 2
            for u, ps in pred_bf.items():
                assert u not in ps

        # 3. Exact Bellman-Ford fallback path with 0-weight self-loops (directed).
        if G.is_directed():
            G_ex = graph_cls()
            G_ex.add_edge(0, 0, weight=0.0)
            G_ex.add_edge(0, 1, weight=1e-16)
            G_ex.add_edge(1, 1, weight=0.0)
            G_ex.add_edge(1, 2, weight=1.0)
            G_ex.add_edge(2, 1, weight=-1.0)
            G_ex.add_edge(2, 2, weight=0.0)
            H_ex = _wrap(G_ex)
            w_ex = _make_weight(H_ex)
            pred_ex, dist_ex = nx.bellman_ford_predecessor_and_distance(
                H_ex, 0, weight=w_ex
            )
            assert dist_ex == {0: 0, 1: 1e-16, 2: 1.0}
            assert pred_ex[0] == []
            for u, ps in pred_ex.items():
                assert u not in ps

            # Non-self-loop 0-weight cycle still records non-self equal-distance pred.
            G_zcyc = graph_cls()
            G_zcyc.add_edge(0, 1, weight=0)
            G_zcyc.add_edge(1, 0, weight=0)
            G_zcyc.add_edge(1, 2, weight=1)
            H_zcyc = _wrap(G_zcyc)
            w_zcyc = _make_weight(H_zcyc)
            pred_z_d, dist_z_d = nx.dijkstra_predecessor_and_distance(
                H_zcyc, 0, weight=w_zcyc
            )
            assert dist_z_d == {0: 0, 1: 0, 2: 1}
            assert pred_z_d[0] == [1]
            assert pred_z_d[1] == [0]
            pred_z_bf, dist_z_bf = nx.bellman_ford_predecessor_and_distance(
                H_zcyc, 0, weight=w_zcyc
            )
            assert dist_z_bf == {0: 0, 1: 0, 2: 1}
            assert pred_z_bf[0] == [1]
            assert pred_z_bf[1] == [0]

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_johnson_ordinary_negative_float_no_exact_bf_fallback(
        self, graph_cls, weight_mode, use_view
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():

                def _mw(u, v, d):
                    vals = [
                        a["weight"]
                        for a in d.values()
                        if a["weight"] is not None and a["weight"] == a["weight"]
                    ]
                    return min(vals) if vals else float("nan")

                return _mw
            return lambda u, v, d: d["weight"]

        def _wrap(G):
            return nx.subgraph_view(G) if use_view else G

        # 1. Minimal 3-node negative-float path (-0.1, -0.7) + self-loop + isolated + NaN/+inf.
        G = graph_cls()
        G.add_edge(0, 1, weight=-0.1)
        G.add_edge(1, 2, weight=-0.7)
        G.add_edge(1, 1, weight=0.0)
        G.add_edge(0, 2, weight=float("nan"))
        G.add_edge(2, 0, weight=math.inf)
        if G.is_multigraph():
            G.add_edge(0, 1, weight=5.0)
            G.add_edge(1, 2, weight=1.0)
        G.add_node(99)
        H = _wrap(G)
        w = _make_weight(H)

        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            paths = nx.johnson(H, weight=w)
            assert spy.call_count == 0
        assert paths[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}
        assert paths[99] == {99: [99]}

        # 2. Mixed int/float where dist_bellman is all int yet edge (1, 2) has w < 0.
        G_mix = graph_cls()
        G_mix.add_edge(0, 1, weight=-1)
        G_mix.add_edge(0, 2, weight=-1)
        G_mix.add_edge(1, 2, weight=-1e-17)
        H_mix = _wrap(G_mix)
        w_mix = _make_weight(H_mix)
        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            paths_mix = nx.johnson(H_mix, weight=w_mix)
            assert spy.call_count == 0
        assert paths_mix[0][2] == [0, 1, 2]

        # 3. Exact 0-weight 4-cycle with no feasible single-float64 potential.
        #    _bellman_ford invokes _inner_bellman_ford_exact once to certify the
        #    float-absorbed cycle is non-negative, while johnson's double-double
        #    potentials avoid the O(V^2 E) _all_pairs_bf_paths fallback (1 vs 5).
        eps = 2.0**-53
        G_cyc = graph_cls()
        G_cyc.add_edge(0, 1, weight=-1.0)
        G_cyc.add_edge(1, 2, weight=-eps)
        G_cyc.add_edge(2, 3, weight=-eps)
        G_cyc.add_edge(3, 0, weight=1.0 + 2.0 * eps)
        H_cyc = _wrap(G_cyc)
        w_cyc = _make_weight(H_cyc)
        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            paths_cyc = nx.johnson(H_cyc, weight=w_cyc)
            assert spy.call_count == 1
        assert paths_cyc[0][3] == [0, 1, 2, 3]

    def test_johnson_narrow_numpy_negative_float_no_exact_fallback(self):
        np = pytest.importorskip("numpy")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for dtype in (np.float32, np.float16):
                G = nx.DiGraph(
                    [
                        (0, 1, {"weight": dtype(-0.1)}),
                        (1, 2, {"weight": dtype(-0.7)}),
                    ]
                )
                with patch.object(
                    weighted_mod,
                    "_inner_bellman_ford_exact",
                    wraps=weighted_mod._inner_bellman_ford_exact,
                ) as spy:
                    paths = nx.johnson(G)
                    assert spy.call_count == 0
                assert paths[0][2] == [0, 1, 2]

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_johnson_random_ordinary_negative_float_no_exact_fallback(
        self, graph_cls, weight_mode
    ):
        rng = random.Random(38)
        n = 30
        pot = [rng.uniform(-10.0, 10.0) for _ in range(n)]
        G = graph_cls()
        G.add_nodes_from(range(n))
        for u in range(n):
            for v in range(n):
                if u != v and rng.random() < 0.25:
                    w_val = pot[v] - pot[u] + rng.uniform(0.01, 5.0)
                    G.add_edge(u, v, weight=w_val)
                    if G.is_multigraph() and rng.random() < 0.3:
                        G.add_edge(u, v, weight=w_val + rng.uniform(0.5, 3.0))
        # Add 0-weight self-loop and disconnected negative-float component.
        G.add_edge(0, 0, weight=0.0)
        G.add_edge(30, 31, weight=-0.1)
        G.add_edge(31, 32, weight=-0.7)
        G.add_node(33)

        if weight_mode == "attr":
            w_arg = "weight"
        elif G.is_multigraph():

            def w_arg(u, v, d):
                return min(a["weight"] for a in d.values())

        else:

            def w_arg(u, v, d):
                return d["weight"]

        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            j_paths = nx.johnson(G, weight=w_arg)
            assert spy.call_count == 0

        wf = weighted_mod._weight_function(G, w_arg)
        bf_dists = dict(nx.all_pairs_bellman_ford_path_length(G, weight=w_arg))
        for u in G:
            assert set(j_paths[u].keys()) == set(bf_dists[u].keys())
            for v, path in j_paths[u].items():
                assert path[0] == u and path[-1] == v
                j_len = math.fsum(wf(a, b, G._adj[a][b]) for a, b in pairwise(path))
                assert j_len == pytest.approx(bf_dists[u][v], rel=1e-12, abs=1e-12)
        assert j_paths[30][32] == [30, 31, 32]
        assert j_paths[33] == {33: [33]}

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_johnson_multiscale_adversarial_exact_parity(
        self, graph_cls, weight_mode, use_view
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        def _wrap(G):
            return nx.subgraph_view(G) if use_view else G

        # 1. Multi-scale 1e16: naive ulp clamping on (0, 1) flips [0, 1, 4, 3] vs [0, 2, 3].
        G_1e16 = graph_cls()
        G_1e16.add_edge(9, 0, weight=-0.9)
        G_1e16.add_edge(0, 1, weight=-1e16)
        G_1e16.add_edge(1, 4, weight=1e16)
        G_1e16.add_edge(4, 3, weight=3.0)
        G_1e16.add_edge(0, 2, weight=1.3)
        G_1e16.add_edge(2, 3, weight=2.0)
        H = _wrap(G_1e16)
        assert nx.johnson(H, weight=_make_weight(H))[0][3] == [0, 1, 4, 3]

        # 2. Multi-scale 1e8: naive ulp clamping flips [0, 1, 4, 3] vs [0, 2, 3].
        G_1e8 = graph_cls()
        G_1e8.add_edge(9, 0, weight=-0.7e-8)
        G_1e8.add_edge(0, 1, weight=-1e8)
        G_1e8.add_edge(1, 4, weight=1e8)
        G_1e8.add_edge(4, 3, weight=3.0e-8)
        G_1e8.add_edge(0, 2, weight=1.0e-8)
        G_1e8.add_edge(2, 3, weight=2.2e-8)
        H = _wrap(G_1e8)
        assert nx.johnson(H, weight=_make_weight(H))[0][3] == [0, 1, 4, 3]

        # 3. Subcase 2c (1e15): all local ratios on (0, 1) are ~1e-16, yet local
        #    clamping flips [0, 1, 4, 3] (cost 1e15 + 0.2) vs [0, 5, 3] (cost 1e15 + 0.25).
        G_2c = graph_cls()
        G_2c.add_edge(9, 0, weight=-1e15 - 0.125)
        G_2c.add_edge(0, 1, weight=-1e15)
        G_2c.add_edge(1, 4, weight=2e15)
        G_2c.add_edge(4, 3, weight=0.2)
        G_2c.add_edge(0, 5, weight=1e15 + 0.125)
        G_2c.add_edge(5, 3, weight=0.125)
        H = _wrap(G_2c)
        assert nx.johnson(H, weight=_make_weight(H))[0][3] == [0, 1, 4, 3]

        # 4. G2_mid (-1e8) scaled infeasible-potential diamond.
        G2_mid = graph_cls()
        G2_mid.add_edge(9, 0, weight=-1e8)
        G2_mid.add_edge(0, 1, weight=-0.5e-8)
        G2_mid.add_edge(1, 2, weight=4.0e-8)
        G2_mid.add_edge(0, 2, weight=3.8e-8)
        H = _wrap(G2_mid)
        assert nx.johnson(H, weight=_make_weight(H))[0][2] == [0, 1, 2]

        # 5. G1b_mid (-1e15 and -10**15 int): partial precision collapse in reweighted cost.
        for neg_pot in (-1e15, -(10**15)):
            G1b_mid = graph_cls()
            G1b_mid.add_edge(9, 2, weight=neg_pot)
            G1b_mid.add_edge(0, 1, weight=0.07)
            G1b_mid.add_edge(1, 2, weight=0.07)
            G1b_mid.add_edge(0, 2, weight=0.15)
            H = _wrap(G1b_mid)
            assert nx.johnson(H, weight=_make_weight(H))[0][2] == [0, 1, 2]

        # 6. 3-scale adversarial graph (-1e32, -1e16, -0.9) exceeding double-double:
        #    must fall back cleanly and return exact [0, 10, 1, 4, 3].
        G_3s = graph_cls()
        G_3s.add_edge(8, 9, weight=-1e32)
        G_3s.add_edge(9, 0, weight=-1e16)
        G_3s.add_edge(0, 10, weight=-0.9)
        G_3s.add_edge(10, 1, weight=1e16)
        G_3s.add_edge(1, 4, weight=1e32)
        G_3s.add_edge(4, 3, weight=3.0)
        G_3s.add_edge(0, 5, weight=1e16)
        G_3s.add_edge(5, 6, weight=1e32)
        G_3s.add_edge(6, 3, weight=2.5)
        H = _wrap(G_3s)
        assert nx.johnson(H, weight=_make_weight(H))[0][3] == [0, 10, 1, 4, 3]

        # 7. Negative float self-loop still raises NetworkXUnbounded.
        G_sl = graph_cls()
        G_sl.add_edge(0, 0, weight=-0.1)
        H = _wrap(G_sl)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.johnson(H, weight=_make_weight(H))

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_johnson_decimal_tie_no_exact_bf_fallback(
        self, graph_cls, weight_mode, use_view
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        def _wrap(G):
            return nx.subgraph_view(G) if use_view else G

        # 1. Minimal 4-node decimal tie (-0.1 + -0.2 vs -0.3) leaves ~1-ULP
        #    positive reduced cost; must not fall back to exact Bellman-Ford.
        G_tie = graph_cls()
        G_tie.add_edge(0, 1, weight=-0.1)
        G_tie.add_edge(1, 2, weight=-0.2)
        G_tie.add_edge(0, 2, weight=-0.3)
        G_tie.add_edge(2, 3, weight=1.0)
        if G_tie.is_multigraph():
            G_tie.add_edge(0, 2, weight=2.0)
        H_tie = _wrap(G_tie)
        w_tie = _make_weight(H_tie)
        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            paths_tie = nx.johnson(H_tie, weight=w_tie)
            assert spy.call_count == 0
        assert paths_tie[0][3] == [0, 1, 2, 3]

        # 2. Cancelling decimal path (-0.1, -0.2, +0.3) paired with a 0.0 edge:
        #    residual ~1-ULP reduced cost on the 0.0 edge must not trigger fallback.
        G_zero = graph_cls()
        G_zero.add_edge(0, 1, weight=-0.1)
        G_zero.add_edge(1, 2, weight=-0.2)
        G_zero.add_edge(2, 3, weight=0.3)
        G_zero.add_edge(4, 3, weight=0.0)
        G_zero.add_edge(3, 5, weight=1.0)
        H_zero = _wrap(G_zero)
        w_zero = _make_weight(H_zero)
        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            paths_zero = nx.johnson(H_zero, weight=w_zero)
            assert spy.call_count == 0
        assert paths_zero[4][5] == [4, 3, 5]

        # 3. 10x10 decimal DAG grid with {-0.1, 0.1, 0.2, 0.3}: zero fallbacks
        #    and full distance parity against all-pairs Bellman-Ford.
        rng = random.Random(1)
        vals = [-0.1, 0.1, 0.2, 0.3]
        G_grid = graph_cls()
        for r in range(10):
            for c in range(10):
                u = (r, c)
                if r + 1 < 10:
                    w_val = rng.choice(vals)
                    G_grid.add_edge(u, (r + 1, c), weight=w_val)
                    if G_grid.is_multigraph():
                        G_grid.add_edge(u, (r + 1, c), weight=w_val + 1.0)
                if c + 1 < 10:
                    w_val = rng.choice(vals)
                    G_grid.add_edge(u, (r, c + 1), weight=w_val)
                    if G_grid.is_multigraph():
                        G_grid.add_edge(u, (r, c + 1), weight=w_val + 1.0)
        H_grid = _wrap(G_grid)
        w_grid = _make_weight(H_grid)
        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            j_paths = nx.johnson(H_grid, weight=w_grid)
            assert spy.call_count == 0
        wf = weighted_mod._weight_function(H_grid, w_grid)
        bf_dists = dict(nx.all_pairs_bellman_ford_path_length(H_grid, weight=w_grid))
        for u in H_grid:
            assert set(j_paths[u].keys()) == set(bf_dists[u].keys())
            for v, path in j_paths[u].items():
                assert path[0] == u and path[-1] == v
                j_len = math.fsum(
                    wf(a, b, H_grid._adj[a][b]) for a, b in pairwise(path)
                )
                assert j_len == pytest.approx(bf_dists[u][v], rel=1e-12, abs=1e-12)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_johnson_mixed_int_potential_small_float_exact_parity(
        self, graph_cls, weight_mode, use_view
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        def _wrap(G):
            return nx.subgraph_view(G) if use_view else G

        # 1. Mixed int negative potential -(2 * 10**15) with small float edges
        #    after a 0.0 float or 1 int bridge edge: true shortest 0 -> 3 is
        #    [0, 1, 3] (0.13 vs 0.14).
        for neg_pot in (-(2 * 10**15), -2e15):
            for bridge_w in (0.0, 1):
                G = graph_cls()
                G.add_edge(9, 1, weight=neg_pot)
                G.add_edge(9, 2, weight=neg_pot)
                G.add_edge(9, 3, weight=neg_pot)
                G.add_edge(0, 1, weight=bridge_w)
                G.add_edge(1, 2, weight=0.07)
                G.add_edge(2, 3, weight=0.07)
                G.add_edge(1, 3, weight=0.13)
                H = _wrap(G)
                assert nx.johnson(H, weight=_make_weight(H))[0][3] == [0, 1, 3]

        # 2. Large common potential offset cancelling with -1e6 + 0.07 edges
        #    (both int and float potentials): true shortest 0 -> 3 is [0, 1, 3].
        for neg_pot, offset in (
            (-(2 * 10**15), 10**6),
            (-2e15, 1e6),
        ):
            G_off = graph_cls()
            G_off.add_edge(9, 1, weight=neg_pot)
            G_off.add_edge(9, 2, weight=neg_pot - offset)
            G_off.add_edge(9, 3, weight=neg_pot - 2 * offset)
            G_off.add_edge(0, 1, weight=0.0 if isinstance(neg_pot, float) else 1)
            G_off.add_edge(1, 2, weight=-float(offset) + 0.07)
            G_off.add_edge(2, 3, weight=-float(offset) + 0.07)
            G_off.add_edge(1, 3, weight=-2.0 * float(offset) + 0.13)
            H_off = _wrap(G_off)
            assert nx.johnson(H_off, weight=_make_weight(H_off))[0][3] == [0, 1, 3]

        # 3. -(2**53) int potential with a 0.0 float edge converting int sums
        #    into float64 where +1 is absorbed (cost 3 would falsely beat cost 2).
        G_pow53 = graph_cls()
        neg53 = -(2**53)
        for dst in (1, 2, 3, 4):
            G_pow53.add_edge(9, dst, weight=neg53)
        G_pow53.add_edge(0, 1, weight=1)
        G_pow53.add_edge(1, 2, weight=0.0)
        G_pow53.add_edge(2, 4, weight=1)
        G_pow53.add_edge(4, 3, weight=1)
        G_pow53.add_edge(1, 3, weight=1)
        H_pow53 = _wrap(G_pow53)
        assert nx.johnson(H_pow53, weight=_make_weight(H_pow53))[0][3] == [0, 1, 3]

    @pytest.mark.parametrize(
        "case_name",
        [
            "1a_off_1e12",
            "1b_n1000_off_1e6",
            "1c_60x_alt",
            "1d_zero_dd_bypass",
            "2a_neg53_5node",
            "2b_neg53_6node",
            "2c_neg53_zero_bridge",
            "2d_neg53_large_int",
            "3_int_pot_cancel_float",
            "4_alt_1ulp_low",
            "5_beyond_dd_1e18",
        ],
    )
    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    @pytest.mark.parametrize("use_view", [False, True])
    def test_johnson_multiscale_and_mixed_int_blocking_regressions(
        self, case_name, graph_cls, weight_mode, use_view
    ):
        def _make_weight(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        G = graph_cls()
        neg53 = -(2**53)
        if case_name == "1a_off_1e12":
            # 1a. 5-node G_off at offset=1e12: true shortest 0 -> 3 is [0, 1, 3].
            G.add_edges_from(
                [
                    (9, 1, {"weight": -2e15}),
                    (9, 2, {"weight": -2e15 - 1e12}),
                    (9, 3, {"weight": -2e15 - 2e12}),
                    (0, 1, {"weight": 0.0}),
                    (1, 2, {"weight": -1e12 + 0.07}),
                    (2, 3, {"weight": -1e12 + 0.07}),
                    (1, 3, {"weight": -2e12 + 0.13}),
                ]
            )
            expected = [0, 1, 3]
        elif case_name == "1b_n1000_off_1e6":
            # 1b. offset=1e6 inside n=1000 graph: true shortest 0 -> 3 is [0, 1, 3].
            G.add_nodes_from(range(1000))
            G.add_edges_from(
                [
                    (9, 1, {"weight": -2e12}),
                    (9, 2, {"weight": -2e12 - 1e6}),
                    (9, 3, {"weight": -2e12 - 2e6}),
                    (0, 1, {"weight": 0.0}),
                    (1, 2, {"weight": -1e6 + 9e-5}),
                    (2, 3, {"weight": -1e6 + 9e-5}),
                    (1, 3, {"weight": -2e6 + 1.5e-4}),
                ]
            )
            expected = [0, 1, 3]
        elif case_name == "1c_60x_alt":
            # 1c. 60x length-error alternating +/-off + 0.09375 (M=-2e15, off=1e12):
            #     3-hop 0->1->4->3 (len 0.15625) vs 100 alternating hops (len 9.375).
            M = -2e15
            off = 1e12
            G.add_edge(9, 1, weight=M)
            G.add_edge(9, 4, weight=M - off)
            G.add_edge(9, 3, weight=M)
            G.add_edge(0, 1, weight=0.0)
            G.add_edge(1, 4, weight=-off)
            G.add_edge(4, 3, weight=off + 0.15625)
            prev = 1
            for i in range(100):
                nxt = 3 if i == 99 else 100 + i
                if i % 2 == 0:
                    G.add_edge(9, nxt, weight=M - off)
                    G.add_edge(prev, nxt, weight=-off + 0.09375)
                else:
                    if nxt != 3:
                        G.add_edge(9, nxt, weight=M)
                    G.add_edge(prev, nxt, weight=off + 0.09375)
                prev = nxt
            expected = [0, 1, 4, 3]
        elif case_name == "1d_zero_dd_bypass":
            # 1d. 0.0-weight edge + DD lo bypass: true shortest 0 -> 3 is [0, 1, 12, 3].
            G.add_edges_from(
                [
                    (9, 10, {"weight": -2e15}),
                    (10, 1, {"weight": 0.0}),
                    (10, 11, {"weight": -1e12}),
                    (11, 2, {"weight": 1e12 - 0.09375}),
                    (11, 3, {"weight": 1e12 - 0.1875}),
                    (0, 1, {"weight": 0.0}),
                    (1, 2, {"weight": 0.0}),
                    (2, 3, {"weight": 0.0}),
                    (1, 12, {"weight": -1e12}),
                    (12, 3, {"weight": 1e12 - 0.03125}),
                ]
            )
            expected = [0, 1, 12, 3]
        elif case_name == "2a_neg53_5node":
            # 2a. -(2**53) int potential + int/float mix (5-node): shortest is [0, 2, 3].
            G.add_edges_from(
                [
                    (9, 1, {"weight": neg53}),
                    (9, 2, {"weight": neg53}),
                    (9, 3, {"weight": neg53}),
                    (0, 1, {"weight": 1}),
                    (1, 3, {"weight": 1000000.75}),
                    (0, 2, {"weight": 0}),
                    (2, 3, {"weight": 1000001.25}),
                ]
            )
            expected = [0, 2, 3]
        elif case_name == "2b_neg53_6node":
            # 2b. -(2**53) int potential + 1000000.0 float edge (6-node): [0, 1, 3].
            G.add_edges_from(
                [
                    (9, 1, {"weight": neg53}),
                    (9, 2, {"weight": neg53}),
                    (9, 3, {"weight": neg53}),
                    (9, 4, {"weight": neg53}),
                    (0, 1, {"weight": 1}),
                    (1, 2, {"weight": 1000000.0}),
                    (2, 4, {"weight": 1}),
                    (4, 3, {"weight": 1}),
                    (1, 3, {"weight": 1000001}),
                ]
            )
            expected = [0, 1, 3]
        elif case_name == "2c_neg53_zero_bridge":
            # 2c. -(2**53) int potential with 0-weight bridges and 1000000.25 vs
            #     1000000.75 (0.5 diff < ulp(2**53) = 2.0): shortest is [0, 1, 3].
            G.add_edges_from(
                [
                    (9, 1, {"weight": neg53}),
                    (9, 2, {"weight": neg53}),
                    (9, 3, {"weight": neg53}),
                    (0, 2, {"weight": 0}),
                    (2, 3, {"weight": 1000000.75}),
                    (0, 1, {"weight": 0}),
                    (1, 3, {"weight": 1000000.25}),
                ]
            )
            expected = [0, 1, 3]
        elif case_name == "2d_neg53_large_int":
            # 2d. -(2**53) int potential with large int bridges (1000001 vs 1000000)
            #     where 2**53 + 1000001 loses +1 in float64: shortest is [0, 2, 3].
            G.add_edges_from(
                [
                    (9, 1, {"weight": neg53}),
                    (9, 2, {"weight": neg53}),
                    (9, 3, {"weight": neg53}),
                    (0, 1, {"weight": 1000001}),
                    (1, 3, {"weight": 1000000.75}),
                    (0, 2, {"weight": 1000000}),
                    (2, 3, {"weight": 1000001.25}),
                ]
            )
            expected = [0, 2, 3]
        elif case_name == "3_int_pot_cancel_float":
            # 3. int negative potentials + cancelling float edges: shortest is [0, 1, 3].
            G.add_edges_from(
                [
                    (9, 1, {"weight": -(2 * 10**15)}),
                    (9, 2, {"weight": -(2 * 10**15 + 10**12)}),
                    (9, 3, {"weight": -(2 * 10**15 + 2 * 10**12)}),
                    (0, 1, {"weight": 1}),
                    (1, 2, {"weight": -1e12 + 0.07}),
                    (2, 3, {"weight": -1e12 + 0.07}),
                    (1, 3, {"weight": -2e12 + 0.13}),
                ]
            )
            expected = [0, 1, 3]
        elif case_name == "4_alt_1ulp_low":
            # 4. 50x alternating error at M=-2e12, off=1e12, delta=2**-13 (1 ULP of off).
            M_low = -2e12
            off = 1e12
            G.add_edge(9, 1, weight=M_low)
            G.add_edge(9, 4, weight=M_low - off)
            G.add_edge(9, 3, weight=M_low)
            G.add_edge(0, 1, weight=0.0)
            G.add_edge(1, 4, weight=-off)
            G.add_edge(4, 3, weight=off + 2.0**-12)
            prev = 1
            for i in range(100):
                nxt = 3 if i == 99 else 100 + i
                if i % 2 == 0:
                    G.add_edge(9, nxt, weight=M_low - off)
                    G.add_edge(prev, nxt, weight=-off + 2.0**-13)
                else:
                    if nxt != 3:
                        G.add_edge(9, nxt, weight=M_low)
                    G.add_edge(prev, nxt, weight=off + 2.0**-13)
                prev = nxt
            expected = [0, 1, 4, 3]
        else:
            # 5. Beyond-106-bit scale (1e18 vs 1.0 + 2**-52) must fall back to
            #    exact Bellman-Ford and preserve the 53rd bit: shortest is [0, 2, 3].
            G.add_edges_from(
                [
                    (9, 1, {"weight": -1e18}),
                    (9, 2, {"weight": -1e18}),
                    (9, 3, {"weight": -1e18}),
                    (0, 1, {"weight": 0.0}),
                    (1, 3, {"weight": 1.0 + 2.0**-52}),
                    (0, 2, {"weight": 0.0}),
                    (2, 3, {"weight": 1.0}),
                ]
            )
            expected = [0, 2, 3]

        H = nx.subgraph_view(G) if use_view else G
        assert nx.johnson(H, weight=_make_weight(H))[0][3] == expected

    def test_johnson_2dec_general_graph_no_exact_bf_fallback(self):
        # General 2-decimal graph with tight decimal ties across multiple scales
        # must not fall back to exact Bellman-Ford.
        rng = random.Random(1)
        n = 60
        pot_c = [rng.randint(-500, 500) for _ in range(n)]
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for u in range(n):
            for _ in range(8):
                v = rng.randrange(n)
                if u != v:
                    slack_c = rng.choice([1, 2, 5, 10, 20, 50, 100])
                    G.add_edge(u, v, weight=(pot_c[v] - pot_c[u] + slack_c) / 100.0)
        with patch.object(
            weighted_mod,
            "_inner_bellman_ford_exact",
            wraps=weighted_mod._inner_bellman_ford_exact,
        ) as spy:
            j_paths = nx.johnson(G)
            assert spy.call_count == 0
        bf_dists = dict(nx.all_pairs_bellman_ford_path_length(G))
        for u in G:
            assert set(j_paths[u].keys()) == set(bf_dists[u].keys())
            for v, path in j_paths[u].items():
                assert path[0] == u and path[-1] == v
                j_len = math.fsum(G[a][b]["weight"] for a, b in pairwise(path))
                assert j_len == pytest.approx(bf_dists[u][v], rel=1e-12, abs=1e-12)


class TestWeightedLongdoubleRegressions:
    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_longdouble_overflow_positive_no_runtime_warning(
        self, graph_cls, weight_mode
    ):
        np = pytest.importorskip("numpy")
        w = np.longdouble(1e308)
        is_8byte = w.dtype.itemsize <= 8
        expected_sum = math.inf if is_8byte else w + w
        unwrapped_0d = weighted_mod._unwrap_scalar(np.array(w))
        assert unwrapped_0d == (float(w) if is_8byte else w)
        if is_8byte:
            assert type(unwrapped_0d) is float

        G = graph_cls()
        G.add_edge(0, 1, weight=w)
        G.add_edge(1, 2, weight=w)
        if G.is_multigraph():
            G.add_edge(0, 1, key="alt", weight=np.longdouble("inf"))
            G.add_edge(1, 2, key="alt", weight=w)

        if weight_mode == "attr":
            w_arg = "weight"
        elif G.is_multigraph():

            def w_arg(u, v, d):
                return min(a["weight"] for a in d.values())

        else:

            def w_arg(u, v, d):
                return d["weight"]

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            assert nx.dijkstra_path(G, 0, 2, weight=w_arg) == [0, 1, 2]
            d_len = nx.dijkstra_path_length(G, 0, 2, weight=w_arg)
            assert d_len == expected_sum
            if is_8byte:
                assert type(d_len) is float

            bd_len, bd_path = nx.bidirectional_dijkstra(G, 0, 2, weight=w_arg)
            assert bd_len == expected_sum
            assert bd_path == [0, 1, 2]

            ss_dist, ss_paths = nx.single_source_dijkstra(
                G, 0, cutoff=np.longdouble("inf"), weight=w_arg
            )
            assert ss_dist[2] == expected_sum
            assert ss_paths[2] == [0, 1, 2]

            pred_d, dist_d = nx.dijkstra_predecessor_and_distance(
                G, 0, cutoff=w, weight=w_arg
            )
            assert dist_d == {0: 0, 1: float(w) if is_8byte else w}
            assert pred_d[1] == [0]

            assert nx.bellman_ford_path(G, 0, 2, weight=w_arg) == [0, 1, 2]
            _, bf_dist = nx.bellman_ford_predecessor_and_distance(G, 0, weight=w_arg)
            assert bf_dist[2] == expected_sum

            _, gr_dist = nx.goldberg_radzik(G, 0, weight=w_arg)
            assert gr_dist[2] == expected_sum

            j_paths = nx.johnson(G, weight=w_arg)
            assert j_paths[0][2] == [0, 1, 2]

            assert not nx.negative_edge_cycle(G, weight=w_arg, heuristic=True)
            assert not nx.negative_edge_cycle(G, weight=w_arg, heuristic=False)
            with pytest.raises(nx.NetworkXError):
                nx.find_negative_cycle(G, 0, weight=w_arg)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_longdouble_negative_weights_and_johnson_no_exact_fallback(
        self, graph_cls, weight_mode
    ):
        np = pytest.importorskip("numpy")
        is_8byte = np.longdouble(0.0).dtype.itemsize <= 8

        G = graph_cls()
        G.add_edge(0, 1, weight=np.longdouble(-0.1))
        G.add_edge(1, 2, weight=np.longdouble(-0.7))
        G.add_edge(0, 2, weight=np.longdouble(-0.5))
        if G.is_multigraph():
            G.add_edge(0, 1, key="alt", weight=np.longdouble(0.5))
            G.add_edge(1, 2, key="alt", weight=np.longdouble(-0.2))

        if weight_mode == "attr":
            w_arg = "weight"
        elif G.is_multigraph():

            def w_arg(u, v, d):
                return min(a["weight"] for a in d.values())

        else:

            def w_arg(u, v, d):
                return d["weight"]

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            assert nx.bellman_ford_path(G, 0, 2, weight=w_arg) == [0, 1, 2]
            _, bf_dist = nx.bellman_ford_predecessor_and_distance(G, 0, weight=w_arg)
            assert bf_dist[2] == pytest.approx(-0.8)
            if is_8byte:
                assert type(bf_dist[2]) is float

            _, gr_dist = nx.goldberg_radzik(G, 0, weight=w_arg)
            assert gr_dist[2] == pytest.approx(-0.8)
            if is_8byte:
                assert type(gr_dist[2]) is float

            assert not nx.negative_edge_cycle(G, weight=w_arg, heuristic=True)
            assert not nx.negative_edge_cycle(G, weight=w_arg, heuristic=False)
            with pytest.raises(nx.NetworkXError):
                nx.find_negative_cycle(G, 0, weight=w_arg)

            with patch.object(
                weighted_mod,
                "_inner_bellman_ford_exact",
                wraps=weighted_mod._inner_bellman_ford_exact,
            ) as spy:
                j_paths = nx.johnson(G, weight=w_arg)
                if is_8byte:
                    assert spy.call_count == 0
            assert j_paths[0][2] == [0, 1, 2]

        # Non-cycle negative overflowing longdouble path.
        G_neg_path = graph_cls()
        G_neg_path.add_edge(0, 1, weight=np.longdouble(-1e308))
        G_neg_path.add_edge(1, 2, weight=np.longdouble(-1e308))
        if G_neg_path.is_multigraph():
            G_neg_path.add_edge(0, 1, key="alt", weight=np.longdouble(1.0))

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert not nx.negative_edge_cycle(G_neg_path, weight=w_arg, heuristic=True)
            assert not nx.negative_edge_cycle(G_neg_path, weight=w_arg, heuristic=False)
            with pytest.raises(nx.NetworkXError):
                nx.find_negative_cycle(G_neg_path, 0, weight=w_arg)
            assert nx.bellman_ford_path(G_neg_path, 0, 2, weight=w_arg) == [0, 1, 2]
            _, bf_neg_dist = nx.bellman_ford_predecessor_and_distance(
                G_neg_path, 0, weight=w_arg
            )
            assert bf_neg_dist[2] == -math.inf
            _, gr_neg_dist = nx.goldberg_radzik(G_neg_path, 0, weight=w_arg)
            assert gr_neg_dist[2] == -math.inf
            assert nx.johnson(G_neg_path, weight=w_arg)[0][2] == [0, 1, 2]

        # Negative cycle with overflowing longdouble magnitudes.
        G_neg = graph_cls()
        G_neg.add_edge(0, 1, weight=np.longdouble(-1e308))
        G_neg.add_edge(1, 2, weight=np.longdouble(-1e308))
        G_neg.add_edge(2, 0, weight=np.longdouble(1e308))
        if G_neg.is_multigraph():
            G_neg.add_edge(0, 1, key="alt", weight=np.longdouble(1.0))

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert nx.negative_edge_cycle(G_neg, weight=w_arg, heuristic=True)
            assert nx.negative_edge_cycle(G_neg, weight=w_arg, heuristic=False)
            cyc = nx.find_negative_cycle(G_neg, 0, weight=w_arg)
            assert cyc[0] == cyc[-1]
            assert set(cyc) == {0, 1, 2}
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_predecessor_and_distance(G_neg, 0, weight=w_arg)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.goldberg_radzik(G_neg, 0, weight=w_arg)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.johnson(G_neg, weight=w_arg)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    def test_longdouble_nan_inf_neg_inf_weights(self, graph_cls):
        np = pytest.importorskip("numpy")
        nan_ld = np.longdouble("nan")
        inf_ld = np.longdouble("inf")
        ninf_ld = np.longdouble("-inf")

        G = graph_cls()
        G.add_edge(0, 1, weight=nan_ld)
        G.add_edge(0, 2, weight=inf_ld)
        G.add_edge(0, 3, weight=np.longdouble(2.0))
        G.add_edge(3, 4, weight=np.longdouble(3.0))
        if G.is_multigraph():
            # Parallel non-NaN edge must beat NaN edge.
            G.add_edge(0, 1, key="good", weight=np.longdouble(1.5))

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            assert nx.dijkstra_path_length(G, 0, 4) == 5.0
            assert nx.bidirectional_dijkstra(G, 0, 4) == (5.0, [0, 3, 4])
            assert nx.dijkstra_path_length(G, 0, 2) == math.inf
            assert nx.bidirectional_dijkstra(G, 0, 2) == (math.inf, [0, 2])
            if G.is_multigraph():
                assert nx.dijkstra_path_length(G, 0, 1) == 1.5
                assert nx.bidirectional_dijkstra(G, 0, 1) == (1.5, [0, 1])
            else:
                with pytest.raises(nx.NetworkXNoPath):
                    nx.dijkstra_path_length(G, 0, 1)
                with pytest.raises(nx.NetworkXNoPath):
                    nx.bidirectional_dijkstra(G, 0, 1)

            # NaN cutoff returns empty / NetworkXNoPath without warning.
            assert nx.single_source_dijkstra_path_length(G, 0, cutoff=nan_ld) == {}
            with pytest.raises(nx.NetworkXNoPath):
                nx.single_source_dijkstra(G, 0, target=4, cutoff=nan_ld)

            _, bf_dist = nx.bellman_ford_predecessor_and_distance(G, 0)
            assert bf_dist[4] == 5.0
            assert 2 not in bf_dist
            _, gr_dist = nx.goldberg_radzik(G, 0)
            assert gr_dist[4] == 5.0
            assert 2 not in gr_dist
            j_paths = nx.johnson(G)
            assert j_paths[0][4] == [0, 3, 4]
            assert 2 not in j_paths[0]

            # -inf edge without cycle.
            G_ninf = graph_cls()
            G_ninf.add_edge(0, 1, weight=ninf_ld)
            G_ninf.add_edge(1, 2, weight=np.longdouble(1.0))
            _, bf_ninf = nx.bellman_ford_predecessor_and_distance(G_ninf, 0)
            assert bf_ninf[2] == -math.inf
            _, gr_ninf = nx.goldberg_radzik(G_ninf, 0)
            assert gr_ninf[2] == -math.inf
            assert nx.johnson(G_ninf)[0][2] == [0, 1, 2]
            assert not nx.negative_edge_cycle(G_ninf)

            # 1-node negative and NaN longdouble self-loops.
            G_self_neg = graph_cls()
            G_self_neg.add_edge(0, 0, weight=np.longdouble(-0.1))
            with pytest.raises(nx.NetworkXUnbounded):
                nx.bellman_ford_predecessor_and_distance(G_self_neg, 0)
            with pytest.raises(nx.NetworkXUnbounded):
                nx.goldberg_radzik(G_self_neg, 0)

            G_self_nan = graph_cls()
            G_self_nan.add_edge(0, 0, weight=nan_ld)
            assert nx.bellman_ford_predecessor_and_distance(G_self_nan, 0) == (
                {0: []},
                {0: 0},
            )
            assert nx.goldberg_radzik(G_self_nan, 0) == ({0: None}, {0: 0})

    def test_to_fraction_and_exact_cycle_wide_float_as_integer_ratio(self):
        import numbers

        class _WideDType:
            kind = "f"
            itemsize = 16

        class _WideFloat:
            dtype = _WideDType()

            def __init__(self, num, den=1, special=None):
                self._num = num
                self._den = den
                self._special = special

            def item(self):
                return self

            def as_integer_ratio(self):
                if self._special is not None:
                    raise OverflowError("non-finite")
                return (self._num, self._den)

            def __float__(self):
                if self._special is not None:
                    return self._special
                raise OverflowError("exceeds float64 range")

            def _to_frac(self, other):
                if isinstance(other, _WideFloat):
                    return Fraction(other._num, other._den)
                return Fraction(other)

            def __add__(self, other):
                if self._special is not None:
                    return self._special + other
                q = Fraction(self._num, self._den) + self._to_frac(other)
                return _WideFloat(q.numerator, q.denominator)

            def __radd__(self, other):
                return self.__add__(other)

            def __sub__(self, other):
                if self._special is not None:
                    return self._special - other
                q = Fraction(self._num, self._den) - self._to_frac(other)
                return _WideFloat(q.numerator, q.denominator)

            def __rsub__(self, other):
                if self._special is not None:
                    return other - self._special
                q = self._to_frac(other) - Fraction(self._num, self._den)
                return _WideFloat(q.numerator, q.denominator)

            def __lt__(self, other):
                if self._special is not None:
                    return self._special < other
                if isinstance(other, float) and not math.isfinite(other):
                    return False if math.isnan(other) else other > 0
                return Fraction(self._num, self._den) < self._to_frac(other)

            def __gt__(self, other):
                if self._special is not None:
                    return self._special > other
                if isinstance(other, float) and not math.isfinite(other):
                    return False if math.isnan(other) else other < 0
                return Fraction(self._num, self._den) > self._to_frac(other)

            def __eq__(self, other):
                if self._special is not None:
                    return self._special == other
                if isinstance(other, float) and not math.isfinite(other):
                    return False
                if isinstance(other, _WideFloat):
                    if other._special is not None:
                        return False
                    return self._num * other._den == other._num * self._den
                if isinstance(other, (int, Fraction)):
                    return Fraction(self._num, self._den) == other
                return False

            def __ne__(self, other):
                return not self.__eq__(other)

        class _CustomIntegral(numbers.Integral):
            def __init__(self, v):
                self._v = int(v)

            def __int__(self):
                return self._v

            def __index__(self):
                return self._v

            def __abs__(self):
                return _CustomIntegral(abs(self._v))

            def __add__(self, other):
                return self._v + other

            def __radd__(self, other):
                return other + self._v

            def __neg__(self):
                return _CustomIntegral(-self._v)

            def __pos__(self):
                return self

            def __mul__(self, other):
                return self._v * other

            def __rmul__(self, other):
                return other * self._v

            def __truediv__(self, other):
                return self._v / other

            def __rtruediv__(self, other):
                return other / self._v

            def __floordiv__(self, other):
                return self._v // other

            def __rfloordiv__(self, other):
                return other // self._v

            def __mod__(self, other):
                return self._v % other

            def __rmod__(self, other):
                return other % self._v

            def __pow__(self, exponent, modulus=None):
                return pow(self._v, exponent, modulus)

            def __rpow__(self, base):
                return pow(base, self._v)

            def __lshift__(self, other):
                return self._v << other

            def __rlshift__(self, other):
                return other << self._v

            def __rshift__(self, other):
                return self._v >> other

            def __rrshift__(self, other):
                return other >> self._v

            def __and__(self, other):
                return self._v & other

            def __rand__(self, other):
                return other & self._v

            def __xor__(self, other):
                return self._v ^ other

            def __rxor__(self, other):
                return other ^ self._v

            def __or__(self, other):
                return self._v | other

            def __ror__(self, other):
                return other | self._v

            def __invert__(self):
                return ~self._v

            def __trunc__(self):
                return self._v

            def __floor__(self):
                return self._v

            def __ceil__(self):
                return self._v

            def __round__(self, ndigits=None):
                return round(self._v, ndigits)

            def __eq__(self, other):
                return self._v == other

            def __lt__(self, other):
                return self._v < other

            def __le__(self, other):
                return self._v <= other

        wide_huge = _WideFloat(1 << 2000, 1)
        assert weighted_mod._unwrap_scalar(wide_huge) is wide_huge
        assert weighted_mod._to_fraction(wide_huge) == Fraction(1 << 2000, 1)

        wide_nan = _WideFloat(0, 1, special=float("nan"))
        wide_inf = _WideFloat(0, 1, special=math.inf)
        wide_ninf = _WideFloat(0, 1, special=-math.inf)
        assert math.isnan(weighted_mod._unwrap_scalar(wide_nan))
        assert type(weighted_mod._unwrap_scalar(wide_nan)) is float
        assert weighted_mod._unwrap_scalar(wide_inf) == math.inf
        assert type(weighted_mod._unwrap_scalar(wide_inf)) is float
        assert weighted_mod._unwrap_scalar(wide_ninf) == -math.inf
        assert type(weighted_mod._unwrap_scalar(wide_ninf)) is float

        wide_64bit = _WideFloat((1 << 60) + 1, 1 << 60)
        assert weighted_mod._to_fraction(wide_64bit) == Fraction((1 << 60) + 1, 1 << 60)

        custom_int = _CustomIntegral((1 << 100) + 7)
        assert weighted_mod._to_fraction(custom_int) == Fraction((1 << 100) + 7)

        # Exact cycle sign with wide floats beyond float64 range and precision.
        assert weighted_mod._exact_cycle_is_negative(
            [_WideFloat(1 << 2000, 1), _WideFloat(-(1 << 2000) - 1, 1)]
        )
        assert not weighted_mod._exact_cycle_is_negative(
            [_WideFloat(1 << 2000, 1), _WideFloat(-(1 << 2000) + 1, 1)]
        )
        assert weighted_mod._exact_cycle_is_negative(
            [_WideFloat(1, 1), _WideFloat(-((1 << 60) + 1), 1 << 60)]
        )

        # End-to-end exact Bellman-Ford / Goldberg-Radzik / Johnson with >53-bit
        # wide floats where float64 truncation would collapse both paths to 0.
        G_wide = nx.DiGraph()
        G_wide.add_edge(0, 1, weight=_WideFloat((1 << 58) + 1, 1 << 58))
        G_wide.add_edge(1, 2, weight=_WideFloat(-1, 1))
        G_wide.add_edge(0, 3, weight=_WideFloat((1 << 59) + 1, 1 << 59))
        G_wide.add_edge(3, 2, weight=_WideFloat(-1, 1))
        assert nx.bellman_ford_path(G_wide, 0, 2) == [0, 3, 2]
        assert nx.johnson(G_wide)[0][2] == [0, 3, 2]
        pred_gr, _ = nx.goldberg_radzik(G_wide, 0)
        assert pred_gr[2] == 3

        # End-to-end exact path selection with wide floats exceeding 1e308.
        G_huge = nx.DiGraph()
        G_huge.add_edge(0, 1, weight=_WideFloat(1 << 2000, 1))
        G_huge.add_edge(1, 2, weight=_WideFloat(-(1 << 2000) + 5, 1))
        G_huge.add_edge(0, 3, weight=_WideFloat(1 << 2000, 1))
        G_huge.add_edge(3, 2, weight=_WideFloat(-(1 << 2000) + 3, 1))
        assert nx.bellman_ford_path(G_huge, 0, 2) == [0, 3, 2]
        assert nx.johnson(G_huge)[0][2] == [0, 3, 2]
        assert not nx.negative_edge_cycle(G_huge)

        # Simulated 16-byte wide float path with two -1e308 edges routes through
        # exact Bellman-Ford and converts Fraction(-2e308) to -math.inf.
        w_neg_wide = _WideFloat(*(-1e308).as_integer_ratio())
        G_wide_neg = nx.DiGraph()
        G_wide_neg.add_edge(0, 1, weight=w_neg_wide)
        G_wide_neg.add_edge(1, 2, weight=w_neg_wide)
        _, bf_wide_neg_dist = nx.bellman_ford_predecessor_and_distance(G_wide_neg, 0)
        assert bf_wide_neg_dist[2] == -math.inf
        _, gr_wide_neg_dist = nx.goldberg_radzik(G_wide_neg, 0)
        assert gr_wide_neg_dist[2] == -math.inf
        assert nx.bellman_ford_path(G_wide_neg, 0, 2) == [0, 1, 2]
        assert nx.johnson(G_wide_neg)[0][2] == [0, 1, 2]

        # Positive 16-byte wide float 1e308 + 1e308 stays finite across Dijkstra,
        # Bellman-Ford, and Goldberg-Radzik without entering exact fallback.
        w_pos_wide = _WideFloat(*(1e308).as_integer_ratio())
        G_wide_pos = nx.DiGraph()
        G_wide_pos.add_edge(0, 1, weight=w_pos_wide)
        G_wide_pos.add_edge(1, 2, weight=w_pos_wide)
        expected_wide_pos = w_pos_wide + w_pos_wide
        assert nx.dijkstra_path_length(G_wide_pos, 0, 2) == expected_wide_pos
        _, bf_wide_pos_dist = nx.bellman_ford_predecessor_and_distance(G_wide_pos, 0)
        assert bf_wide_pos_dist[2] == expected_wide_pos
        _, gr_wide_pos_dist = nx.goldberg_radzik(G_wide_pos, 0)
        assert gr_wide_pos_dist[2] == expected_wide_pos
