import math
import time
import warnings
from decimal import Decimal
from fractions import Fraction
from random import Random

import pytest

import networkx as nx

floyd_fns = [
    nx.floyd_warshall_predecessor_and_distance,
    nx.floyd_warshall_tree,
]


class _TimedDict(dict):
    """Dict wrapper raising TimeoutError if lookup spins past a deadline."""

    def __init__(self, data, deadline):
        super().__init__(data)
        self._deadline = deadline

    def __getitem__(self, key):
        if time.monotonic() > self._deadline:
            raise TimeoutError("reconstruct_path timed out in cycle")
        return super().__getitem__(key)


def _timed_reconstruct_path(source, target, predecessors, timeout=2.0):
    wrapped = {source: _TimedDict(predecessors[source], time.monotonic() + timeout)}
    return nx.reconstruct_path(source, target, wrapped)


@pytest.mark.parametrize("floyd_fn", floyd_fns)
class TestFloyd:
    @classmethod
    def setup_class(cls):
        pass

    def test_floyd_warshall_predecessor_and_distance(self, floyd_fn):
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
        path, dist = floyd_fn(XG)
        assert dist["s"]["v"] == 9
        assert path["s"]["v"] == "u"
        assert dist == {
            "y": {"y": 0, "x": 12, "s": 7, "u": 15, "v": 6},
            "x": {"y": 2, "x": 0, "s": 9, "u": 3, "v": 4},
            "s": {"y": 7, "x": 5, "s": 0, "u": 8, "v": 9},
            "u": {"y": 2, "x": 2, "s": 9, "u": 0, "v": 1},
            "v": {"y": 1, "x": 13, "s": 8, "u": 16, "v": 0},
        }

        GG = XG.to_undirected()
        # make sure we get lower weight
        # to_undirected might choose either edge with weight 2 or weight 3
        GG["u"]["x"]["weight"] = 2
        path, dist = floyd_fn(GG)
        assert dist["s"]["v"] == 8
        # skip this test, could be alternate path s-u-v
        #        assert_equal(path['s']['v'],'y')

        G = nx.DiGraph()  # no weights
        G.add_edges_from(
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
        path, dist = floyd_fn(G)
        assert dist["s"]["v"] == 2
        # skip this test, could be alternate path s-u-v
        # assert_equal(path['s']['v'],'x')

        # floyd_warshall_predecessor_and_distance returns
        # dicts-of-defautdicts
        # make sure we don't get empty dictionary
        XG = nx.DiGraph()
        XG.add_weighted_edges_from(
            [("v", "x", 5.0), ("y", "x", 5.0), ("v", "y", 6.0), ("x", "u", 2.0)]
        )
        path, dist = floyd_fn(XG)
        inf = float("inf")
        assert dist == {
            "v": {"v": 0, "x": 5.0, "y": 6.0, "u": 7.0},
            "x": {"x": 0, "u": 2.0, "v": inf, "y": inf},
            "y": {"y": 0, "x": 5.0, "v": inf, "u": 7.0},
            "u": {"u": 0, "v": inf, "x": inf, "y": inf},
        }
        assert path == {
            "v": {"x": "v", "y": "v", "u": "x"},
            "x": {"u": "x"},
            "y": {"x": "y", "u": "x"},
        }

    def test_reconstruct_path(self, floyd_fn):
        with pytest.raises(KeyError):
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
            predecessors, _ = floyd_fn(XG)

            path = nx.reconstruct_path("s", "v", predecessors)
            assert path == ["s", "x", "u", "v"]

            path = nx.reconstruct_path("s", "s", predecessors)
            assert path == []

            # this part raises the keyError
            nx.reconstruct_path("1", "2", predecessors)

    def test_cycle(self, floyd_fn):
        path, dist = floyd_fn(nx.cycle_graph(7))
        assert dist[0][3] == 3
        assert path[0][3] == 2
        assert dist[0][4] == 3

    def test_weighted(self, floyd_fn):
        XG3 = nx.Graph()
        XG3.add_weighted_edges_from(
            [[0, 1, 2], [1, 2, 12], [2, 3, 1], [3, 4, 5], [4, 5, 1], [5, 0, 10]]
        )
        path, dist = floyd_fn(XG3)
        assert dist[0][3] == 15
        assert path[0][3] == 2

    def test_weighted2(self, floyd_fn):
        XG4 = nx.Graph()
        XG4.add_weighted_edges_from(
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
        path, dist = floyd_fn(XG4)
        assert dist[0][2] == 4
        assert path[0][2] == 1

    def test_weight_parameter(self, floyd_fn):
        XG4 = nx.Graph()
        XG4.add_edges_from(
            [
                (0, 1, {"heavy": 2}),
                (1, 2, {"heavy": 2}),
                (2, 3, {"heavy": 1}),
                (3, 4, {"heavy": 1}),
                (4, 5, {"heavy": 1}),
                (5, 6, {"heavy": 1}),
                (6, 7, {"heavy": 1}),
                (7, 0, {"heavy": 1}),
            ]
        )
        path, dist = floyd_fn(XG4, weight="heavy")
        assert dist[0][2] == 4
        assert path[0][2] == 1

    def test_zero_distance(self, floyd_fn):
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
                ("x", "x", 3),  # added a positive self loop
            ]
        )
        path, dist = floyd_fn(XG)

        for u in XG:
            assert dist[u][u] == 0

        GG = XG.to_undirected()
        # make sure we get lower weight
        # to_undirected might choose either edge with weight 2 or weight 3
        GG["u"]["x"]["weight"] = 2
        path, dist = floyd_fn(GG)

        for u in GG:
            assert dist[u][u] == 0

    def test_zero_weight(self, floyd_fn):
        G = nx.DiGraph()
        edges = [(1, 2, -2), (2, 3, -4), (1, 5, 1), (5, 4, 0), (4, 3, -5), (2, 5, -7)]
        G.add_weighted_edges_from(edges)

        pred, dist = floyd_fn(G)
        assert dist[1][3] == -14

        G = nx.MultiDiGraph()
        edges.append((2, 5, -7))
        G.add_weighted_edges_from(edges)

        pred, dist = floyd_fn(G)
        assert dist[1][3] == -14

    def test_weight_function(self, floyd_fn):
        """Floyd Warshall algorithm using user defined weight function"""
        G = nx.complete_graph(3)
        G.adj[0][2]["weight"] = 10  # assymetric
        G.adj[0][1]["weight"] = 1
        G.adj[1][2]["weight"] = 1

        # weight function is inverse of "weight"
        def weight(u, v, d):
            return 1 / d["weight"]

        pred, dist = floyd_fn(G, weight)
        # shortest: direct edge (smallest inverse "weight") dist=1/10
        assert dist[0][2] == 1 / 10

        def weight_02_hidden(u, v, d):
            if u == 0 and v == 2:
                return None  # hides direct edge 0--2
            return 1 / d["weight"]

        pred, dist = floyd_fn(G, weight_02_hidden)
        # Direct edge hidden ==> Only 1 path exist ==> dist=2
        assert dist[0][2] == 2

    def test_negative_cycle(self, floyd_fn):
        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        G.add_edge(1, 2, weight=-7)
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

        G = nx.cycle_graph(5)  # undirected Graph
        G.add_edge(1, 2, weight=-3)
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

        G.add_edge(1, 2, weight=-7)
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

        G = nx.DiGraph([(1, 1, {"weight": -1})])
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

        G = nx.MultiDiGraph([(1, 1, {"weight": -1})])
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

        G = nx.Graph()
        G.add_edge(0, 1, weight=-1)
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        nx.add_cycle(G, [3, 5, 6, 7, 8, 9])
        G.add_edge(1, 2, weight=-30)
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

    def test_zero_cycle(self, floyd_fn):
        G = nx.cycle_graph(5, create_using=nx.DiGraph())
        G.add_edge(2, 3, weight=-4)
        floyd_fn(G)  # check that zero cycle doesn't raise

        G.add_edge(2, 3, weight=-4.0001)
        # check that negative cycle does raise
        pytest.raises(nx.NetworkXUnbounded, floyd_fn, G)

    def test_zero_cycle_float_absorption_3node_acyclic_predecessors(self, floyd_fn):
        # 1e-16 + 1.0 == 1.0 in float64, so 1.0 + (-1.0) == 0.0 < 1e-16;
        # predecessors must stay acyclic so reconstruct_path terminates.
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 1e-16), (1, 2, 1.0), (2, 1, -1.0)])
        pred, dist = floyd_fn(G)
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]
        assert dist[0][1] == 1e-16
        assert dist[0][2] == 1.0

    def test_zero_cycle_float_absorption_4node_order_acyclic(self, floyd_fn):
        G = nx.DiGraph()
        G.add_nodes_from([0, 1, 3, 2])
        G.add_weighted_edges_from(
            [(0, 1, 1e-16), (1, 2, 1.0), (2, 3, 1.0), (3, 1, -2.0)]
        )
        pred, dist = floyd_fn(G)
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]
        assert _timed_reconstruct_path(0, 3, pred) == [0, 1, 2, 3]
        assert dist[0][1] == 1e-16

    def test_zero_cycle_mixed_equal_tie_acyclic(self, floyd_fn):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [(0, 2, 1e-16), (2, 1, 1.0), (0, 3, 0.0), (3, 1, 1.0), (1, 2, -1.0)]
        )
        pred, dist = floyd_fn(G)
        for target, exp_dist in ((1, 1.0), (2, 0.0)):
            path = _timed_reconstruct_path(0, target, pred)
            assert path[0] == 0 and path[-1] == target
            assert len(path) == len(set(path))
            path_wt = sum(G[u][v]["weight"] for u, v in zip(path, path[1:]))
            assert path_wt == exp_dist
            assert dist[0][target] == exp_dist

    def test_positive_near_zero_cycle_not_unbounded(self, floyd_fn):
        # Exact cycle weight is 1e-16 + 1.0 - 1.0 - 5e-17 = +5e-17 > 0.
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [(0, 1, 1e-16), (1, 2, 1.0), (2, 3, -1.0), (3, 0, -5e-17)]
        )
        pred, dist = floyd_fn(G)
        for u in G:
            assert dist[u][u] == 0
        assert _timed_reconstruct_path(0, 3, pred) == [0, 1, 2, 3]

    def test_zero_cycle_float32_acyclic(self, floyd_fn):
        np = pytest.importorskip("numpy")
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                (0, 1, np.float32(1e-8)),
                (1, 2, np.float32(1.0)),
                (2, 1, np.float32(-1.0)),
            ]
        )
        pred, _ = floyd_fn(G)
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]

    def test_zero_cycle_decimal_complete_graph_acyclic(self, floyd_fn):
        G = nx.complete_graph(3, create_using=nx.DiGraph)
        for u, v in G.edges():
            G[u][v]["weight"] = Decimal("10.0")
        G[0][1]["weight"] = Decimal("1e-30")
        G[1][2]["weight"] = Decimal("1.0")
        G[2][1]["weight"] = Decimal("-1.0")
        pred, _ = floyd_fn(G)
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]

    def test_zero_cycle_large_float_1e308_acyclic(self, floyd_fn):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 1e308), (2, 1, -1e308)])
        pred, _ = floyd_fn(G)
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]

    def test_zero_cycle_callable_weight_single_evaluation(self, floyd_fn):
        G = nx.DiGraph()
        G.add_edges_from(
            [(0, 1, {"w": 1e-16}), (1, 2, {"w": 1.0}), (2, 1, {"w": -1.0})]
        )
        calls = 0

        def weight_fn(u, v, d):
            nonlocal calls
            calls += 1
            return d["w"]

        pred, _ = floyd_fn(G, weight=weight_fn)
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert calls == G.number_of_edges()

    def test_zero_cycle_multidigraph_selfloops_disconnected(self, floyd_fn):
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
        pred, dist = floyd_fn(G)
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]
        assert _timed_reconstruct_path(10, 11, pred) == [10, 11]
        assert dist[10][11] == 0.5
        assert dist[0][10] == float("inf")

    def test_step2_float_absorbed_strictly_longer_path_not_spliced(self, floyd_fn):
        # Exact path [0, 2] has weight 2e-17, whereas [0, 3, 1, 2] has exact
        # weight 1.0 + 5e-17 - 1.0 = 5e-17 (strictly longer, though float64
        # rounds 5e-17 + (-1.0) to -1.0 and 1.0 + (-1.0) to 0.0 < 2e-17).
        G = nx.DiGraph()
        G.add_nodes_from([2, 1, 3, 0])
        G.add_weighted_edges_from(
            [(0, 2, 2e-17), (2, 1, 1.0), (0, 3, 1.0), (3, 1, 5e-17), (1, 2, -1.0)]
        )
        pred, dist = floyd_fn(G)
        assert _timed_reconstruct_path(0, 2, pred) == [0, 2]
        assert dist[0][2] == 2e-17

    def test_leaf_maybe_cycle_false_negative_preserves_distance(self, floyd_fn):
        # Walk 0 -> 1 -> 2 -> 1 -> 3 -> 4 traverses the zero-weight cycle
        # 1 -> 2 -> 1 whose float64 rounding absorbs the leading 1e-16, so
        # relaxing leaf nodes 3 and 4 via 2 must not corrupt dist[0][3] or
        # dist[0][4] from exact 1e-16 down to 0.0.
        G = nx.DiGraph()
        G.add_nodes_from([1, 3, 5, 2, 4, 0])
        G.add_weighted_edges_from(
            [
                (0, 5, 1e-16),
                (5, 1, 0.0),
                (1, 2, 1.0),
                (2, 1, -1.0),
                (1, 3, 0.0),
                (3, 4, 0.0),
                (0, 1, 1e-16),
            ]
        )
        pred, dist = floyd_fn(G)
        assert dist[0][3] == 1e-16
        assert dist[0][4] == 1e-16
        for target in (3, 4):
            path = _timed_reconstruct_path(0, target, pred)
            assert path[0] == 0 and path[-1] == target
            assert len(path) == len(set(path))
            assert sum(G[u][v]["weight"] for u, v in zip(path, path[1:])) == 1e-16

    def test_mixed_large_int_and_float_negative_cycle_raises(self, floyd_fn):
        # Exact cycle sum is -(2**53 + 1) + 2**53 + 0.0 == -1 < 0, which
        # math.fsum truncates to 0.0 if large ints are coerced to float64.
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, -(2**53 + 1)), (1, 2, 2**53), (2, 0, 0.0)])
        with pytest.raises(nx.NetworkXUnbounded):
            floyd_fn(G)

    def test_hidden_selfloop_exact_fallback_no_self_predecessor(self, floyd_fn):
        # Callable weight hiding a self-loop by returning None must not leak
        # `0 in pred[0]` when exact fallback runs on a zero-weight float cycle.
        G = nx.DiGraph(
            [
                (0, 0, {"w": 1.0}),
                (0, 1, {"w": 1e-16}),
                (1, 2, {"w": 1.0}),
                (2, 1, {"w": -1.0}),
            ]
        )
        pred, dist = floyd_fn(G, weight=lambda u, v, d: None if u == v else d["w"])
        assert 0 not in pred[0]
        assert _timed_reconstruct_path(0, 1, pred) == [0, 1]
        assert dist[0][1] == 1e-16

    def test_negative_float_dag_omits_sink_and_isolated_from_pred(self, floyd_fn):
        G = nx.DiGraph([(0, 1, {"weight": -1.0})])
        G.add_node(2)
        pred, dist = floyd_fn(G)
        assert 1 not in pred
        assert 2 not in pred
        assert pred == {0: {1: 0}}
        assert dist[0][1] == -1.0

    def test_exact_fallback_omits_sink_and_isolated_from_pred(self, floyd_fn):
        G = nx.DiGraph(
            [
                (0, 1, {"weight": 1e-16}),
                (1, 2, {"weight": 1.0}),
                (2, 1, {"weight": -1.0}),
                (2, 3, {"weight": 0.5}),
            ]
        )
        G.add_node(4)
        pred, dist = floyd_fn(G)
        assert 3 not in pred
        assert 4 not in pred
        assert set(pred) == {0, 1, 2}
        assert _timed_reconstruct_path(0, 3, pred) == [0, 1, 2, 3]
        assert dist[0][3] == 1.5

    def test_exact_fallback_populates_unreachable_inf_in_dist(self, floyd_fn):
        G = nx.DiGraph(
            [
                (0, 1, {"weight": 1e-16}),
                (1, 2, {"weight": 1.0}),
                (2, 1, {"weight": -1.0}),
            ]
        )
        pred, dist = floyd_fn(G)
        assert 0 in dist[1]
        assert dist[1][0] == float("inf")
        assert 0 in dist[2]
        assert dist[2][0] == float("inf")
        assert dict(dist[1]) == {0: float("inf"), 1: 0, 2: 1.0}
        assert dict(dist[2]) == {0: float("inf"), 1: -1.0, 2: 0}
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]

    def test_neg_inf_edge_into_zero_cycle_exact_fallback_acyclic(self, floyd_fn):
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [(0, 1, -math.inf), (1, 2, 1e-16), (2, 3, 1.0), (3, 2, -1.0)]
        )
        pred, dist = floyd_fn(G)
        assert _timed_reconstruct_path(0, 3, pred) == [0, 1, 2, 3]
        assert _timed_reconstruct_path(1, 2, pred) == [1, 2]
        assert dist[0][2] == -math.inf
        assert dist[0][3] == -math.inf
        assert dist[1][2] == 1e-16

    def test_neg_inf_cycle_exact_fallback_raises(self, floyd_fn):
        # Directed cycle with -math.inf alongside a float-absorption zero-cycle.
        G = nx.DiGraph()
        G.add_nodes_from([2, 3, 4, 0, 1])
        G.add_weighted_edges_from(
            [
                (2, 3, 1e-16),
                (3, 4, 1.0),
                (4, 3, -1.0),
                (0, 1, -math.inf),
                (1, 0, 1.0),
            ]
        )
        with pytest.raises(nx.NetworkXUnbounded):
            floyd_fn(G)

        # -math.inf cycle forced onto exact fallback via a large integer weight.
        G_large = nx.DiGraph()
        G_large.add_weighted_edges_from([(0, 1, -math.inf), (1, 0, 2**53 + 1)])
        with pytest.raises(nx.NetworkXUnbounded):
            floyd_fn(G_large)

        # Complete K_4 Decimal graph with Decimal("-Infinity") forms a negative
        # cycle with the finite return edge (1, 0).
        G_dec = nx.complete_graph(4, create_using=nx.DiGraph)
        for u, v in G_dec.edges():
            G_dec[u][v]["weight"] = Decimal("10.0")
        G_dec[0][1]["weight"] = Decimal("-Infinity")
        G_dec[1][2]["weight"] = Decimal("1e-30")
        G_dec[2][3]["weight"] = Decimal("1")
        G_dec[3][2]["weight"] = Decimal("-1")
        with pytest.raises(nx.NetworkXUnbounded):
            floyd_fn(G_dec)

    def test_non_complete_decimal_negative_cycle_raises(self, floyd_fn):
        G = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("-1")}),
                (1, 2, {"weight": Decimal("-1")}),
                (2, 0, {"weight": Decimal("1")}),
                (0, 3, {"weight": Decimal("5")}),
            ]
        )
        with pytest.raises(nx.NetworkXUnbounded):
            floyd_fn(G)

    def test_non_complete_decimal_zero_cycle_float_negative_cast(self, floyd_fn):
        # Exact Decimal sum (-0.1) + (-0.2) + 0.3 == 0, while float64 cast is negative.
        G = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("-0.1")}),
                (1, 2, {"weight": Decimal("-0.2")}),
                (2, 0, {"weight": Decimal("0.3")}),
                (0, 3, {"weight": Decimal("1")}),
            ]
        )
        pred, dist = floyd_fn(G)
        assert dist[0][0] == 0
        assert dist[0][1] == Decimal("-0.1")
        assert dist[0][2] == Decimal("-0.3")
        assert dist[0][3] == Decimal("1")
        assert dist[1][0] == Decimal("0.1")
        assert dist[1][2] == Decimal("-0.2")
        assert dist[1][3] == Decimal("1.1")
        assert dist[2][0] == Decimal("0.3")
        assert dist[2][1] == Decimal("0.2")
        assert dist[2][3] == Decimal("1.3")
        assert dist[3][0] == float("inf")
        assert dist[3][1] == float("inf")
        assert dist[3][2] == float("inf")
        assert dist[3][3] == 0
        assert _timed_reconstruct_path(0, 2, pred) == [0, 1, 2]
        assert _timed_reconstruct_path(1, 3, pred) == [1, 2, 0, 3]
        assert _timed_reconstruct_path(2, 1, pred) == [2, 0, 1]

    def test_non_complete_decimal_positive_cycle_and_path(self, floyd_fn):
        # Non-complete tiny positive Decimal cycle (exact sum +5e-17 > 0) + sink.
        G_cycle = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1")}),
                (1, 2, {"weight": Decimal("-1")}),
                (2, 0, {"weight": Decimal("5e-17")}),
                (0, 3, {"weight": Decimal("2")}),
            ]
        )
        pred, dist = floyd_fn(G_cycle)
        for u in G_cycle:
            assert dist[u][u] == 0
        assert dist[0][2] == Decimal("0")
        assert dist[0][3] == Decimal("2")
        assert dist[1][0] == Decimal("-0.99999999999999995")
        assert dist[2][0] == Decimal("5e-17")
        assert dist[3][0] == float("inf")
        assert _timed_reconstruct_path(1, 3, pred) == [1, 2, 0, 3]

        # Non-complete positive Decimal cycle whose float64 cast is negative.
        G_pos = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1e-16")}),
                (1, 2, {"weight": Decimal("1.0")}),
                (2, 3, {"weight": Decimal("-1.0")}),
                (3, 0, {"weight": Decimal("-5e-17")}),
                (0, 4, {"weight": Decimal("2")}),
            ]
        )
        pred_p, dist_p = floyd_fn(G_pos)
        for u in G_pos:
            assert dist_p[u][u] == 0
        assert dist_p[0][3] == Decimal("1e-16")
        assert dist_p[0][4] == Decimal("2")
        assert dist_p[4][0] == float("inf")
        assert _timed_reconstruct_path(0, 3, pred_p) == [0, 1, 2, 3]

        # Non-complete positive Decimal path: exact Decimal("0.3") distance.
        G_path = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("0.1")}),
                (1, 2, {"weight": Decimal("0.2")}),
            ]
        )
        pred_path, dist_path = floyd_fn(G_path)
        assert dist_path[0][2] == Decimal("0.3")
        assert dist_path[2][0] == float("inf")
        assert _timed_reconstruct_path(0, 2, pred_path) == [0, 1, 2]

    def test_int_graph_with_positive_decimal_selfloop_preserves_int_type(
        self, floyd_fn
    ):
        G = nx.DiGraph()
        G.add_edge(0, 0, weight=Decimal("1.0"))
        G.add_edge(0, 1, weight=2)
        _, dist = floyd_fn(G)
        assert type(dist[0][1]) is int
        assert dist[0][1] == 2


@pytest.mark.parametrize("floyd_fn", floyd_fns)
def test_floyd_warshall_decimal_neg_inf_into_zero_cycle_acyclic(floyd_fn):
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (0, 1, Decimal("-Infinity")),
            (1, 2, Decimal("1e-30")),
            (2, 3, Decimal("1")),
            (3, 2, Decimal("-1")),
        ]
    )
    pred, dist = floyd_fn(G)
    assert _timed_reconstruct_path(0, 3, pred) == [0, 1, 2, 3]
    assert _timed_reconstruct_path(1, 2, pred) == [1, 2]
    assert dist[0][2] == Decimal("-Infinity")
    assert dist[0][3] == Decimal("-Infinity")
    assert dist[1][2] == Decimal("1e-30")


def test_floyd_warshall_positive_near_zero_cycle_not_unbounded():
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [(0, 1, 1e-16), (1, 2, 1.0), (2, 3, -1.0), (3, 0, -5e-17)]
    )
    dist = nx.floyd_warshall(G)
    for u in G:
        assert dist[u][u] == 0


def test_floyd_warshall_numpy_positive_near_zero_cycle_not_unbounded():
    np = pytest.importorskip("numpy")
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [(0, 1, 1e-16), (1, 2, 1.0), (2, 3, -1.0), (3, 0, -5e-17)]
    )
    dist = nx.floyd_warshall_numpy(G)
    assert np.all(np.diag(dist) == 0)


def test_floyd_warshall_numpy_int_negative_cycle_no_python_fallback(monkeypatch):
    pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 0, -3)])

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError(
            "floyd_warshall_predecessor_and_distance must not be called for integer negative cycles"
        )

    monkeypatch.setattr(
        dense, "floyd_warshall_predecessor_and_distance", _forbid_fallback
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G)


def test_floyd_warshall_numpy_large_int_positive_cycle_not_unbounded():
    # Pure-int cycle with exact sum 2**53 + 1 + 1 - 2**53 - 1 == +1 > 0, where
    # each individual edge fits in float64 (|w| <= 2**53) but intermediate
    # float64 sums absorb +1 and produce a spurious negative diagonal.
    np = pytest.importorskip("numpy")
    G = nx.DiGraph(
        [
            (0, 1, {"weight": 2**53}),
            (1, 2, {"weight": 1}),
            (2, 3, {"weight": 1}),
            (3, 4, {"weight": -(2**53)}),
            (4, 0, {"weight": -1}),
        ]
    )
    A = nx.floyd_warshall_numpy(G)
    assert np.all(np.diag(A) == 0)


def test_floyd_warshall_non_complete_decimal():
    G_neg = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("-1")}),
            (1, 2, {"weight": Decimal("-1")}),
            (2, 0, {"weight": Decimal("1")}),
            (0, 3, {"weight": Decimal("5")}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall(G_neg)

    G_zero = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("-0.1")}),
            (1, 2, {"weight": Decimal("-0.2")}),
            (2, 0, {"weight": Decimal("0.3")}),
            (0, 3, {"weight": Decimal("1")}),
        ]
    )
    dist = nx.floyd_warshall(G_zero)
    assert dist[0][2] == Decimal("-0.3")
    assert dist[1][3] == Decimal("1.1")
    assert dist[3][0] == float("inf")

    G_path = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("0.1")}),
            (1, 2, {"weight": Decimal("0.2")}),
        ]
    )
    dist_path = nx.floyd_warshall(G_path)
    assert dist_path[0][2] == Decimal("0.3")
    assert dist_path[2][0] == float("inf")


def test_floyd_warshall_numpy_non_complete_decimal():
    np = pytest.importorskip("numpy")

    G_neg = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("-1")}),
            (1, 2, {"weight": Decimal("-1")}),
            (2, 0, {"weight": Decimal("1")}),
            (0, 3, {"weight": Decimal("5")}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_neg)

    G_zero = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("-0.1")}),
            (1, 2, {"weight": Decimal("-0.2")}),
            (2, 0, {"weight": Decimal("0.3")}),
            (0, 3, {"weight": Decimal("1")}),
        ]
    )
    A_zero = nx.floyd_warshall_numpy(G_zero)
    expected_zero = np.array(
        [
            [0.0, -0.1, -0.3, 1.0],
            [0.1, 0.0, -0.2, 1.1],
            [0.3, 0.2, 0.0, 1.3],
            [np.inf, np.inf, np.inf, 0.0],
        ],
        dtype=float,
    )
    assert np.array_equal(A_zero, expected_zero)

    G_tiny = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1")}),
            (1, 2, {"weight": Decimal("-1")}),
            (2, 0, {"weight": Decimal("5e-17")}),
            (0, 3, {"weight": Decimal("2")}),
        ]
    )
    A_tiny = nx.floyd_warshall_numpy(G_tiny)
    assert np.all(np.diag(A_tiny) == 0)
    assert A_tiny[0, 3] == 2.0
    assert A_tiny[3, 0] == np.inf

    G_pos = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1e-16")}),
            (1, 2, {"weight": Decimal("1.0")}),
            (2, 3, {"weight": Decimal("-1.0")}),
            (3, 0, {"weight": Decimal("-5e-17")}),
            (0, 4, {"weight": Decimal("2")}),
        ]
    )
    A_pos = nx.floyd_warshall_numpy(G_pos)
    assert np.all(np.diag(A_pos) == 0)
    assert A_pos[0, 4] == 2.0
    assert A_pos[4, 0] == np.inf

    G_path = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("0.1")}),
            (1, 2, {"weight": Decimal("0.2")}),
        ]
    )
    A_path = nx.floyd_warshall_numpy(G_path)
    assert math.isclose(A_path[0, 2], 0.3, rel_tol=1e-15, abs_tol=0.0)
    assert A_path[2, 0] == np.inf


def test_floyd_warshall_numpy_float_negative_2cycle_no_python_fallback(monkeypatch):
    pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("unexpected Python FW fallback")

    monkeypatch.setattr(
        dense, "floyd_warshall_predecessor_and_distance", _forbid_fallback
    )

    G_undir = nx.Graph(
        [
            (0, 1, {"weight": -0.5}),
            (1, 2, {"weight": 2.0}),
            (2, 0, {"weight": 3.0}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_undir)

    G_dir2 = nx.DiGraph(
        [
            (0, 1, {"weight": 0.1}),
            (1, 0, {"weight": -0.2}),
            (1, 2, {"weight": 1.5}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_dir2)


def test_floyd_warshall_numpy_float_negative_3cycle_no_python_fallback(monkeypatch):
    pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("unexpected Python FW fallback")

    monkeypatch.setattr(
        dense, "floyd_warshall_predecessor_and_distance", _forbid_fallback
    )

    G = nx.DiGraph(
        [
            (0, 1, {"weight": 0.1}),
            (1, 2, {"weight": 0.1}),
            (2, 0, {"weight": -0.3}),
            (0, 3, {"weight": 1.0}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G)


def test_floyd_warshall_numpy_zero_2cycle_no_false_positive_or_warning():
    np = pytest.importorskip("numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        G1 = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 0, {"weight": -1.0})])
        A1 = nx.floyd_warshall_numpy(G1)
        assert np.array_equal(A1, np.array([[0.0, 1.0], [-1.0, 0.0]]))

        G2 = nx.DiGraph([(0, 1, {"weight": -1e-16}), (1, 0, {"weight": 1e-16})])
        A2 = nx.floyd_warshall_numpy(G2)
        assert np.array_equal(A2, np.array([[0.0, -1e-16], [1e-16, 0.0]]))


def test_floyd_warshall_numpy_one_way_neg_inf_no_warning_or_nan():
    np = pytest.importorskip("numpy")
    G = nx.DiGraph([(0, 1, {"weight": -math.inf})])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        A = nx.floyd_warshall_numpy(G)
    assert A[0, 0] == 0.0
    assert A[0, 1] == -np.inf
    assert A[1, 0] == np.inf
    assert A[1, 1] == 0.0


def test_floyd_warshall_numpy_neg_inf_3cycle_with_isolated_node_raises():
    pytest.importorskip("numpy")
    G = nx.DiGraph(
        [
            (0, 1, {"weight": -math.inf}),
            (1, 2, {"weight": 1.0}),
            (2, 0, {"weight": 1.0}),
        ]
    )
    G.add_node(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(nx.NetworkXUnbounded):
            nx.floyd_warshall_numpy(G)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_float64_rounding_missed_negative_3cycle(floyd_fn):
    if floyd_fn is nx.floyd_warshall_numpy:
        pytest.importorskip("numpy")
    # Exact cycle sum is (2**54 + 4) - (2**53 + 8) - (2**53 - 3) == -1 < 0,
    # while float64 FW in node order [2, 0, 1] rounds every diagonal up to 0.0
    # with acyclic predecessors.
    G = nx.DiGraph()
    G.add_nodes_from([2, 0, 1])
    G.add_weighted_edges_from(
        [
            (0, 1, float(2**54 + 4)),
            (1, 2, float(-(2**53 + 8))),
            (2, 0, float(-(2**53 - 3))),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        floyd_fn(G)


@pytest.mark.parametrize(
    "edges",
    [
        pytest.param([(0, 1, 2**53), (1, 0, -(2**53 + 1))], id="int"),
        pytest.param(
            [(0, 1, Decimal("1.0")), (1, 0, Decimal("-1.00000000000000000001"))],
            id="decimal",
        ),
        pytest.param(
            [(0, 1, Fraction(1, 1)), (1, 0, Fraction(-(10**20 + 1), 10**20))],
            id="fraction",
        ),
    ],
)
def test_floyd_warshall_numpy_exact_negative_2cycle_raises(edges):
    pytest.importorskip("numpy")
    G = nx.DiGraph()
    G.add_weighted_edges_from(edges)
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_np_float64_negative_dag_no_exact_fallback(
    monkeypatch, floyd_fn
):
    np = pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    orig_exact = dense._floyd_warshall_exact
    exact_calls = 0

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    orig_nec = nx.negative_edge_cycle
    nec_calls = 0

    def _spy_nec(*args, **kwargs):
        nonlocal nec_calls
        nec_calls += 1
        return orig_nec(*args, **kwargs)

    monkeypatch.setattr(dense, "_floyd_warshall_exact", _spy_exact)
    monkeypatch.setattr(nx, "negative_edge_cycle", _spy_nec)

    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (0, 1, np.float64(-1.5)),
            (1, 2, np.float64(2.5)),
            (0, 2, np.float64(2.0)),
            (2, 3, np.float64(-0.5)),
        ]
    )
    res = floyd_fn(G)
    assert exact_calls == 0
    assert nec_calls == 0
    if floyd_fn is nx.floyd_warshall_numpy:
        assert res[0, 1] == -1.5
        assert res[0, 2] == 1.0
        assert res[0, 3] == 0.5
        assert res[3, 0] == np.inf
    elif floyd_fn is nx.floyd_warshall:
        assert res[0][1] == -1.5
        assert res[0][2] == 1.0
        assert res[0][3] == 0.5
        assert res[3][0] == math.inf
    else:
        pred, dist = res
        assert dist[0][1] == -1.5
        assert dist[0][2] == 1.0
        assert dist[0][3] == 0.5
        assert dist[3][0] == math.inf
        assert _timed_reconstruct_path(0, 3, pred) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
    ],
)
def test_floyd_warshall_mixed_large_int_and_float_dag_preserves_types(floyd_fn):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 2**53 + 1), (0, 2, -1.0)])
    res = floyd_fn(G)
    dist = res if floyd_fn is nx.floyd_warshall else res[1]
    assert type(dist[0][1]) is int and dist[0][1] == 2**53 + 1
    assert type(dist[0][2]) is float and dist[0][2] == -1.0


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
    ],
)
def test_floyd_warshall_mixed_fraction_large_int_and_float_dag_preserves_types(
    floyd_fn,
):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, Fraction(1, 3)), (0, 2, -1.0), (0, 3, 2**53 + 1)])
    res = floyd_fn(G)
    dist = res if floyd_fn is nx.floyd_warshall else res[1]
    assert type(dist[0][1]) is Fraction and dist[0][1] == Fraction(1, 3)
    assert type(dist[0][2]) is float and dist[0][2] == -1.0
    assert type(dist[0][3]) is int and dist[0][3] == 2**53 + 1


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
    ],
)
def test_floyd_warshall_mixed_huge_fraction_and_float_dag_no_overflow(floyd_fn):
    huge = Fraction(-(10**400), 1)
    G_base = nx.DiGraph()
    G_base.add_weighted_edges_from([(0, 1, huge), (0, 2, -1.0)])
    res_base = floyd_fn(G_base)
    dist_base = res_base if floyd_fn is nx.floyd_warshall else res_base[1]
    assert type(dist_base[0][1]) is Fraction and dist_base[0][1] == huge
    assert type(dist_base[0][2]) is float and dist_base[0][2] == -1.0

    G_extra = nx.DiGraph()
    G_extra.add_weighted_edges_from([(0, 1, huge), (0, 2, -1.0), (1, 3, 1.0)])
    res_extra = floyd_fn(G_extra)
    dist_extra = res_extra if floyd_fn is nx.floyd_warshall else res_extra[1]
    assert type(dist_extra[0][1]) is Fraction and dist_extra[0][1] == huge
    assert type(dist_extra[0][2]) is float and dist_extra[0][2] == -1.0
    assert dist_extra[0][3] == -math.inf


def test_floyd_warshall_numpy_midloop_neginf_overflow_dag():
    np = pytest.importorskip("numpy")
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, -1e308), (1, 2, -1e308), (2, 3, 1.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        A = nx.floyd_warshall_numpy(G)
    assert not np.any(np.isnan(A))
    assert A[0].tolist() == [0.0, -1e308, -math.inf, -math.inf]


@pytest.mark.parametrize(
    "case",
    ["simple_cycle_15", "doubling_scc_15", "doubling_scc_with_isolated_15"],
)
def test_floyd_warshall_numpy_exponential_doubling_overflow_cycle(case):
    pytest.importorskip("numpy")
    G = nx.DiGraph()
    if case == "simple_cycle_15":
        G.add_weighted_edges_from([(i, (i + 1) % 15, -1e305) for i in range(15)])
    elif case == "doubling_scc_15":
        # 15-node directed graph with no 2-cycles where a negative 3-cycle
        # closes early and doubles exponentially (2**k) across iterations 3..14,
        # overflowing float64 to -inf even though 15 * (-1e305) is well within range.
        G.add_weighted_edges_from([(0, 1, -1e305), (1, 2, -1e305), (2, 0, -1e305)])
        for k in range(3, 15):
            G.add_weighted_edges_from([(2, k, -1e305), (k, 0, -1e305)])
    else:
        # Same exponential 2**k doubling with an isolated node so unguarded
        # (-inf) + (+inf) produces NaN and wipes the negative diagonal.
        G.add_weighted_edges_from([(0, 1, -1e305), (1, 2, -1e305), (2, 0, -1e305)])
        for k in range(3, 14):
            G.add_weighted_edges_from([(2, k, -1e305), (k, 0, -1e305)])
        G.add_node(14)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(nx.NetworkXUnbounded):
            nx.floyd_warshall_numpy(G)


@pytest.mark.parametrize(
    ("graph_cls", "edges"),
    [
        pytest.param(
            nx.DiGraph,
            [(0, 0, {"weight": Decimal("-1e-400")})],
            id="dir_self_decimal",
        ),
        pytest.param(
            nx.Graph,
            [(0, 1, {"weight": Decimal("-1e-400")})],
            id="undir_decimal",
        ),
        pytest.param(
            nx.DiGraph,
            [
                (0, 1, {"weight": Decimal("-1e-400")}),
                (1, 0, {"weight": Decimal("0")}),
            ],
            id="dir_2cycle_decimal",
        ),
        pytest.param(
            nx.DiGraph,
            [(0, 0, {"weight": Fraction(-1, 10**400)})],
            id="dir_self_fraction",
        ),
        pytest.param(
            nx.Graph,
            [(0, 1, {"weight": Fraction(-1, 10**400)})],
            id="undir_fraction",
        ),
        pytest.param(
            nx.DiGraph,
            [
                (0, 1, {"weight": Fraction(-1, 10**400)}),
                (1, 0, {"weight": Fraction(0)}),
            ],
            id="dir_2cycle_fraction",
        ),
    ],
)
def test_floyd_warshall_numpy_underflow_negative_cycle_raises(graph_cls, edges):
    pytest.importorskip("numpy")
    G = graph_cls(edges)
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G)


def test_floyd_warshall_numpy_neg_zero_float_not_unbounded_no_fallback(monkeypatch):
    pytest.importorskip("numpy")

    orig_nec = nx.negative_edge_cycle
    nec_calls = 0

    def _spy_nec(*args, **kwargs):
        nonlocal nec_calls
        nec_calls += 1
        return orig_nec(*args, **kwargs)

    monkeypatch.setattr(nx, "negative_edge_cycle", _spy_nec)

    G = nx.Graph([(0, 1, {"weight": -0.0})])
    A = nx.floyd_warshall_numpy(G)
    assert nec_calls == 0
    assert A[0, 1] == 0.0
    assert A[1, 0] == 0.0
    assert A[0, 0] == 0.0
    assert A[1, 1] == 0.0


@pytest.mark.parametrize(
    "edges",
    [
        pytest.param(
            [
                (0, 1, {"weight": Decimal("1e400")}),
                (1, 2, {"weight": Decimal("-1e400")}),
                (2, 0, {"weight": Decimal("-1")}),
            ],
            id="decimal",
        ),
        pytest.param(
            [
                (0, 1, {"weight": Fraction(10**400, 1)}),
                (1, 2, {"weight": Fraction(-(10**400), 1)}),
                (2, 0, {"weight": Fraction(-1, 1)}),
            ],
            id="fraction",
        ),
    ],
)
def test_floyd_warshall_numpy_overflow_negative_cycle_raises(edges):
    pytest.importorskip("numpy")
    G = nx.DiGraph(edges)
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G)


@pytest.mark.parametrize(
    ("graph_nodes", "nodelist"),
    [
        pytest.param([2, 0, 1], [1, 0, 2], id="permuted_nodelist_1_0_2"),
        pytest.param([0, 1, 2], [2, 0, 1], id="permuted_nodelist_2_0_1"),
    ],
)
def test_floyd_warshall_numpy_float64_rounding_missed_negative_3cycle_nodelist(
    graph_nodes, nodelist
):
    pytest.importorskip("numpy")
    G = nx.DiGraph()
    G.add_nodes_from(graph_nodes)
    G.add_weighted_edges_from(
        [
            (0, 1, float(2**54 + 4)),
            (1, 2, float(-(2**53 + 8))),
            (2, 0, float(-(2**53 - 3))),
        ]
    )
    assert list(G) != nodelist
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G, nodelist=nodelist)


@pytest.mark.parametrize(
    ("graph_nodes", "nodelist"),
    [
        pytest.param(
            [6, 5, 0, 4, 3, 2, 1],
            [1, 2, 3, 4, 0, 5, 6],
            id="reversed_nodelist",
        ),
        pytest.param(
            [0, 1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 0, 6, 5],
            id="permuted_nodelist",
        ),
    ],
)
def test_floyd_warshall_numpy_early_break_false_alarm_nodelist(graph_nodes, nodelist):
    np = pytest.importorskip("numpy")
    # 5-node positive cycle (exact sum +1) whose float64 diagonal turns
    # negative before node 0 is processed in nodelist order, triggering an
    # early loop break with upstream/downstream paths still unrelaxed.
    G = nx.DiGraph()
    G.add_nodes_from(graph_nodes)
    G.add_weighted_edges_from(
        [
            (0, 1, 2**53),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, -(2**53)),
            (4, 0, -1),
            (4, 5, 7),
            (6, 0, 3),
        ]
    )
    assert list(G) != nodelist
    A = nx.floyd_warshall_numpy(G, nodelist=nodelist)
    dist = nx.floyd_warshall(G)
    expected = np.array(
        [[dist[u][v] for v in nodelist] for u in nodelist], dtype=A.dtype
    )
    assert np.array_equal(A, expected)
    idx = {u: i for i, u in enumerate(nodelist)}
    assert A[idx[6], idx[5]] == 12.0
    assert A[idx[0], idx[4]] == 2.0


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_spfa_polish_avoids_exact_fallback(monkeypatch, floyd_fn):
    if floyd_fn is nx.floyd_warshall_numpy:
        np = pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    # In node order [3, 2, 1, 0, 4], FW parenthesizes
    # h[2] = -0.1 + -0.2 = -0.30000000000000004 and
    # h[3] = -0.1 + (-0.2 + -0.3) = -0.6, leaving a 1-ULP violation on (2, 3)
    # since h[2] + (-0.3) < h[3]. SPFA polish inside _verify_johnson_potential
    # repairs h[3] and propagates across (3, 4) so neither _floyd_warshall_exact
    # nor nx.negative_edge_cycle is needed.
    G = nx.DiGraph()
    G.add_nodes_from([3, 2, 1, 0, 4])
    G.add_weighted_edges_from([(0, 1, -0.1), (1, 2, -0.2), (2, 3, -0.3), (3, 4, -0.25)])

    orig_neff = dense._needs_exact_float_fallback
    neff_results = []

    def _spy_neff(*args, **kwargs):
        result = orig_neff(*args, **kwargs)
        neff_results.append(result)
        return result

    orig_exact = dense._floyd_warshall_exact
    exact_calls = 0

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    orig_nec = nx.negative_edge_cycle
    nec_calls = 0

    def _spy_nec(*args, **kwargs):
        nonlocal nec_calls
        nec_calls += 1
        return orig_nec(*args, **kwargs)

    monkeypatch.setattr(dense, "_needs_exact_float_fallback", _spy_neff)
    monkeypatch.setattr(dense, "_floyd_warshall_exact", _spy_exact)
    monkeypatch.setattr(nx, "negative_edge_cycle", _spy_nec)

    res = floyd_fn(G)
    assert neff_results == [True, False]
    assert exact_calls == 0
    assert nec_calls == 0
    if floyd_fn is nx.floyd_warshall_numpy:
        idx = {u: i for i, u in enumerate(G)}
        assert math.isclose(res[idx[0], idx[3]], -0.6, rel_tol=1e-15, abs_tol=0.0)
        assert math.isclose(res[idx[0], idx[4]], -0.85, rel_tol=1e-15, abs_tol=0.0)
        assert res[idx[4], idx[0]] == np.inf
    elif floyd_fn is nx.floyd_warshall:
        assert math.isclose(res[0][3], -0.6, rel_tol=1e-15, abs_tol=0.0)
        assert math.isclose(res[0][4], -0.85, rel_tol=1e-15, abs_tol=0.0)
        assert res[4][0] == math.inf
    else:
        pred, dist = res
        assert math.isclose(dist[0][3], -0.6, rel_tol=1e-15, abs_tol=0.0)
        assert math.isclose(dist[0][4], -0.85, rel_tol=1e-15, abs_tol=0.0)
        assert dist[4][0] == math.inf
        assert _timed_reconstruct_path(0, 4, pred) == [0, 1, 2, 3, 4]


def test_exact_cycle_is_negative_mixed_decimal_and_numpy_float32():
    np = pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths.dense import _exact_cycle_is_negative

    assert _exact_cycle_is_negative([Decimal("1"), np.float32(-1.0)]) is False
    assert _exact_cycle_is_negative([Decimal("1"), np.float32(-1.5)]) is True
    assert (
        _exact_cycle_is_negative([Decimal("1e-30"), Decimal("1"), Decimal("-1")])
        is False
    )
    assert (
        _exact_cycle_is_negative([Decimal("-1e-30"), Decimal("1"), Decimal("-1")])
        is True
    )
    assert _exact_cycle_is_negative([np.int64(-(2**53 + 1)), 2**53]) is True


def test_reconstruct_path_cyclic_predecessors_raises():
    cyclic_pred = {0: {1: 2, 2: 1}}
    with pytest.raises(nx.NetworkXError):
        _timed_reconstruct_path(0, 1, cyclic_pred)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
    ],
)
def test_floyd_warshall_mixed_fraction_negative_scc_and_float_raises(floyd_fn):
    w = Fraction(-(10**305), 1)
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, w), (1, 2, w), (2, 0, w)])
    for k in range(3, 15):
        G.add_weighted_edges_from([(2, k, w), (k, 0, w)])
    G.add_edge(14, 15, weight=1.0)
    with pytest.raises(nx.NetworkXUnbounded):
        floyd_fn(G)


def test_floyd_warshall_numpy_multigraph_parallel_nan_and_negative_edge():
    pytest.importorskip("numpy")

    G_self = nx.MultiDiGraph()
    G_self.add_weighted_edges_from([(0, 0, math.nan), (0, 0, -1.0)])
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_self)

    G_undir = nx.MultiGraph()
    G_undir.add_weighted_edges_from([(0, 1, math.nan), (0, 1, -1.0)])
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_undir)

    G_dir = nx.MultiDiGraph()
    G_dir.add_weighted_edges_from([(0, 1, math.nan), (0, 1, -2.0), (1, 0, 1.0)])
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_dir)

    G_snan = nx.MultiDiGraph()
    G_snan.add_weighted_edges_from(
        [
            (0, 1, Decimal("sNaN")),
            (0, 1, Decimal("-2")),
            (1, 0, Decimal("1")),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_snan)

    G_snan_3cycle = nx.MultiDiGraph()
    G_snan_3cycle.add_weighted_edges_from(
        [
            (0, 1, Decimal("sNaN")),
            (0, 1, Decimal("-2")),
            (1, 2, Decimal("0.5")),
            (2, 0, Decimal("0.5")),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_snan_3cycle)

    for edges in (
        [(0, 1, math.nan), (0, 1, 3.0)],
        [(0, 1, 3.0), (0, 1, math.nan)],
    ):
        G_pos = nx.MultiDiGraph()
        G_pos.add_weighted_edges_from(edges)
        A = nx.floyd_warshall_numpy(G_pos)
        assert A[0, 1] == 3.0


def test_floyd_warshall_tree_pure_int_negative_scc_early_exit():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, -1), (1, 2, -1), (2, 0, -1)])
    for k in range(3, 200):
        G.add_weighted_edges_from([(2, k, -1), (k, 0, -1)])
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_tree(G)


def test_floyd_warshall_numpy_explicit_none_weight_with_negative_edge():
    pytest.importorskip("numpy")

    G_dag = nx.DiGraph([(0, 1, {"weight": -1.0}), (1, 2, {"weight": None})])
    A = nx.floyd_warshall_numpy(G_dag)
    assert A[0, 1] == -1.0

    G_cyc = nx.DiGraph(
        [
            (0, 1, {"weight": -1.0}),
            (1, 0, {"weight": -1.0}),
            (1, 2, {"weight": None}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_cyc)

    G_cyc3 = nx.DiGraph(
        [
            (0, 1, {"weight": -1.0}),
            (1, 3, {"weight": -1.0}),
            (3, 0, {"weight": 1.0}),
            (1, 2, {"weight": None}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_cyc3)


@pytest.mark.parametrize("nodelist", [None, [2, 0, 1]])
def test_floyd_warshall_numpy_overflowing_decimal_cancellation(nodelist):
    np = pytest.importorskip("numpy")
    G = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1e400")}),
            (1, 2, {"weight": Decimal("-1e400")}),
        ]
    )
    A = nx.floyd_warshall_numpy(G, nodelist=nodelist)
    nodes = list(G) if nodelist is None else nodelist
    idx = {u: i for i, u in enumerate(nodes)}
    assert A[idx[0], idx[2]] == 0.0
    assert A[idx[0], idx[1]] == np.inf
    assert A[idx[1], idx[2]] == -np.inf
    assert np.all(np.diag(A) == 0.0)


def test_floyd_warshall_numpy_overflowing_decimal_and_float_cancellation():
    pytest.importorskip("numpy")

    G_dec = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1.8e308")}),
            (1, 2, {"weight": Decimal("-1e308")}),
        ]
    )
    A_dec = nx.floyd_warshall_numpy(G_dec)
    assert A_dec[0, 2] == 8e307

    G_flt = nx.DiGraph(
        [
            (0, 1, {"weight": 1e308}),
            (1, 2, {"weight": 1e308}),
            (2, 3, {"weight": -1e308}),
            (3, 0, {"weight": -1e308}),
        ]
    )
    A_flt = nx.floyd_warshall_numpy(G_flt)
    dist_flt = nx.floyd_warshall(G_flt)
    assert A_flt[0, 3] == 1e308
    assert A_flt[0, 3] == dist_flt[0][3]


def test_floyd_warshall_numpy_real_inf_dag_no_exact_fallback(monkeypatch):
    np = pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    fw_calls = 0
    exact_calls = 0
    orig_fw = dense.floyd_warshall_predecessor_and_distance
    orig_exact = dense._floyd_warshall_exact

    def _spy_fw(*args, **kwargs):
        nonlocal fw_calls
        fw_calls += 1
        return orig_fw(*args, **kwargs)

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    monkeypatch.setattr(dense, "floyd_warshall_predecessor_and_distance", _spy_fw)
    monkeypatch.setattr(dense, "_floyd_warshall_exact", _spy_exact)

    G = nx.DiGraph([(0, 1, {"weight": -math.inf}), (1, 2, {"weight": 1.0})])
    assert not dense._has_overflowing_finite_weight(G, "weight")
    A = nx.floyd_warshall_numpy(G)
    assert fw_calls == 0
    assert exact_calls == 0
    assert A[0, 1] == -np.inf
    assert A[0, 2] == -np.inf
    assert A[1, 2] == 1.0

    for edges in (
        [(0, 1, {"weight": math.inf}), (1, 2, {"weight": -1.0})],
        [(0, 1, {"weight": Decimal("-Infinity")}), (1, 2, {"weight": Decimal("1")})],
        [(0, 1, {"weight": Decimal("Infinity")}), (1, 2, {"weight": Decimal("-1")})],
    ):
        G_inf = nx.DiGraph(edges)
        assert not dense._has_overflowing_finite_weight(G_inf, "weight")
        nx.floyd_warshall_numpy(G_inf)
        assert fw_calls == 0
        assert exact_calls == 0


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
@pytest.mark.parametrize(
    "edges",
    [
        pytest.param(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (2, 3, {"weight": -1e308}),
            ],
            id="dag",
        ),
        pytest.param(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (2, 3, {"weight": -1e308}),
                (3, 0, {"weight": -0.5e308}),
            ],
            id="scc_positive_cycle",
        ),
    ],
)
def test_floyd_warshall_overflowing_finite_float_cancellation(floyd_fn, edges):
    if floyd_fn is nx.floyd_warshall_numpy:
        np = pytest.importorskip("numpy")
    G = nx.DiGraph(edges)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = floyd_fn(G)
    if floyd_fn is nx.floyd_warshall_numpy:
        assert res[0, 3] == 1e308
        assert res[0, 2] == np.inf
        assert res[1, 3] == 0.0
        assert np.all(np.diag(res) == 0.0)
    elif floyd_fn is nx.floyd_warshall:
        assert res[0][3] == 1e308
        assert res[0][2] == math.inf
        assert res[1][3] == 0.0
    else:
        pred, dist = res
        assert dist[0][3] == 1e308
        assert dist[0][2] == math.inf
        assert dist[1][3] == 0.0
        assert _timed_reconstruct_path(0, 3, pred) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "edges",
    [
        pytest.param(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (2, 3, {"weight": -1e308}),
            ],
            id="dag",
        ),
        pytest.param(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (2, 3, {"weight": -1e308}),
                (3, 0, {"weight": -0.5e308}),
            ],
            id="scc_positive_cycle",
        ),
    ],
)
def test_floyd_warshall_numpy_overflowing_finite_float_permuted_nodelist(edges):
    np = pytest.importorskip("numpy")
    G = nx.DiGraph(edges)
    nodelist = [3, 1, 0, 2]
    idx = {u: i for i, u in enumerate(nodelist)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        A = nx.floyd_warshall_numpy(G, nodelist=nodelist)
    assert A[idx[0], idx[3]] == 1e308
    assert A[idx[0], idx[2]] == np.inf
    assert A[idx[1], idx[3]] == 0.0
    assert np.all(np.diag(A) == 0.0)


@pytest.mark.parametrize(
    ("w01", "w12", "w23"),
    [
        pytest.param(1.7e308, 1e307, -1e307, id="float"),
        pytest.param(
            Decimal("1.7e308"),
            Decimal("1e307"),
            Decimal("-1e307"),
            id="decimal",
        ),
    ],
)
def test_floyd_warshall_numpy_positive_overflow_no_runtime_warning(w01, w12, w23):
    np = pytest.importorskip("numpy")
    G = nx.DiGraph(
        [
            (0, 1, {"weight": w01}),
            (1, 2, {"weight": w12}),
            (2, 3, {"weight": w23}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        A = nx.floyd_warshall_numpy(G)
    assert A[0, 3] == 1.7e308
    assert A[0, 2] == np.inf
    assert A[1, 3] == 0.0
    assert np.all(np.diag(A) == 0.0)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
    ],
)
def test_floyd_warshall_int_2_51_with_negative_float_no_exact_fallback(
    monkeypatch, floyd_fn
):
    from networkx.algorithms.shortest_paths import dense

    exact_calls = 0
    orig_exact = dense._floyd_warshall_exact

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    monkeypatch.setattr(dense, "_floyd_warshall_exact", _spy_exact)

    G = nx.DiGraph(
        [
            (0, 1, {"weight": 2**51}),
            (0, 2, {"weight": -1.0}),
            (1, 3, {"weight": 0}),
            (2, 4, {"weight": -1.0}),
        ]
    )
    res = floyd_fn(G)
    dist = res if floyd_fn is nx.floyd_warshall else res[1]
    assert exact_calls == 0
    assert dist[0][1] == 2**51
    assert dist[0][3] == 2**51
    assert dist[0][4] == -2.0


@pytest.mark.parametrize(
    ("pos", "neg"),
    [
        pytest.param(10**400, -(10**400), id="int"),
        pytest.param(Fraction(10**400, 1), Fraction(-(10**400), 1), id="fraction"),
    ],
)
def test_floyd_warshall_numpy_huge_int_and_fraction_dag_permuted_nodelist(pos, neg):
    np = pytest.importorskip("numpy")
    G = nx.DiGraph([(0, 1, {"weight": pos}), (1, 2, {"weight": neg})])
    nodelist = [2, 0, 1]
    A = nx.floyd_warshall_numpy(G, nodelist=nodelist)
    idx = {u: i for i, u in enumerate(nodelist)}
    assert A[idx[0], idx[2]] == 0.0
    assert A[idx[0], idx[1]] == np.inf
    assert A[idx[1], idx[2]] == -np.inf
    assert np.all(np.diag(A) == 0.0)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
    ],
)
def test_floyd_warshall_negative_int_scc_with_float_edge_no_overflow(floyd_fn):
    w = -(2**52)
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, w), (1, 2, w), (2, 0, w)])
    for k in range(3, 490):
        G.add_weighted_edges_from([(2, k, w), (k, 0, w)])
    G.add_edge(489, 490, weight=1.0)
    with pytest.raises(nx.NetworkXUnbounded):
        floyd_fn(G)


@pytest.mark.parametrize("seed", list(range(10)))
@pytest.mark.parametrize("n", list(range(10, 20)))
@pytest.mark.parametrize("prob", [x / 10 for x in range(0, 10, 2)])
def test_floyd_warshall_consistency(seed, n, prob):
    """Validate consistency of all Floyd-Warshall algorithm variants.

    Distances returned by nx.floyd_warshall_predecessor_and_distance
    and nx.floyd_warshall_tree must match on the same graph for both
    unweighted and weighted cases. The graph may be connected or
    disconnected; behavior must remain consistent.

    Note: Predecessor data can differ when multiple shortest paths exist.
    """
    rng = Random(seed)

    # random graph, possibly disconnected
    graph = nx.erdos_renyi_graph(n, prob, seed=rng)

    # unweighted case
    base_pred, base_dist = floyd_fns[0](graph)
    for floyd_fn in floyd_fns[1:]:
        pred, dist = floyd_fn(graph)
        for u in graph:
            for v in graph:
                assert dist[u][v] == base_dist[u][v]

    # weighted case
    max_weight_list = [5, 10, 1000]
    for max_weight in max_weight_list:
        for u, v in graph.edges():
            graph[u][v]["w"] = rng.randint(1, max_weight)

        base_pred_w, base_dist_w = floyd_fns[0](graph, weight="w")
        for floyd_fn in floyd_fns[1:]:
            pred_w, dist_w = floyd_fn(graph, weight="w")
            for u in graph:
                for v in graph:
                    assert dist_w[u][v] == base_dist_w[u][v]


def test_floyd_warshall_numpy_none_weight_hidden_parity():
    np = pytest.importorskip("numpy")

    G = nx.DiGraph()
    G.add_edge(0, 1, weight=1.0)
    G.add_edge(1, 2, weight=1.0)
    G.add_edge(0, 2, weight=None)
    A = nx.floyd_warshall_numpy(G, nodelist=[0, 1, 2])
    fw = nx.floyd_warshall(G)
    assert A[0, 2] == 2.0
    assert A[0, 2] == fw[0][2]

    U = nx.Graph()
    U.add_edge(0, 1, weight=1.0)
    U.add_edge(1, 2, weight=1.0)
    U.add_edge(0, 2, weight=None)
    AU = nx.floyd_warshall_numpy(U, nodelist=[2, 0, 1])
    assert AU[1, 0] == 2.0
    assert AU[0, 1] == 2.0

    G2 = nx.DiGraph()
    G2.add_edge(0, 1, weight=None)
    A2 = nx.floyd_warshall_numpy(G2, nodelist=[0, 1])
    fw2 = nx.floyd_warshall(G2)
    assert A2[0, 1] == np.inf
    assert A2[0, 1] == fw2[0][1]

    MG = nx.MultiDiGraph()
    MG.add_edge(0, 1, weight=1.0)
    MG.add_edge(1, 2, weight=1.0)
    MG.add_edge(0, 2, weight=None)
    assert nx.floyd_warshall_numpy(MG, nodelist=[0, 1, 2])[0, 2] == 2.0
    MG.add_edge(0, 2, weight=5.0)
    assert nx.floyd_warshall_numpy(MG, nodelist=[0, 1, 2])[0, 2] == 2.0

    G_mix = nx.DiGraph()
    G_mix.add_edge(0, 1, weight=1.0)
    G_mix.add_edge(1, 2, weight=1.0)
    G_mix.add_edge(0, 2, weight=None)
    G_mix.add_edge(2, 0, weight=float("nan"))
    A_mix = nx.floyd_warshall_numpy(G_mix, nodelist=[0, 1, 2])
    assert A_mix[0, 2] == 2.0
    assert np.isnan(A_mix[2, 0])


def test_floyd_warshall_numpy_weight_none_hidden_attr_parity():
    np = pytest.importorskip("numpy")

    G = nx.DiGraph()
    G.add_edge(0, 1)
    G[0][1][None] = None
    A = nx.floyd_warshall_numpy(G, nodelist=[0, 1], weight=None)
    fw = nx.floyd_warshall(G, weight=None)
    assert A[0, 1] == np.inf
    assert A[0, 1] == fw[0][1]

    G_detour = nx.DiGraph([(0, 1), (0, 2), (2, 1)])
    G_detour[0][1][None] = None
    A_det = nx.floyd_warshall_numpy(G_detour, nodelist=[0, 1, 2], weight=None)
    fw_det = nx.floyd_warshall(G_detour, weight=None)
    assert A_det[0, 1] == 2.0
    assert A_det[0, 1] == fw_det[0][1]

    U = nx.Graph([(0, 1), (0, 2), (2, 1)])
    U[0][1][None] = None
    AU = nx.floyd_warshall_numpy(U, nodelist=[2, 0, 1], weight=None)
    fw_u = nx.floyd_warshall(U, weight=None)
    assert AU[1, 2] == 2.0
    assert AU[2, 1] == 2.0
    assert AU[1, 2] == fw_u[0][1]

    U_only = nx.Graph([(0, 1)])
    U_only[0][1][None] = None
    AU_only = nx.floyd_warshall_numpy(U_only, nodelist=[0, 1], weight=None)
    assert AU_only[0, 1] == np.inf
    assert AU_only[1, 0] == np.inf

    G_nan = nx.DiGraph([(0, 1)])
    G_nan[0][1][None] = float("nan")
    assert np.isnan(nx.floyd_warshall_numpy(G_nan, nodelist=[0, 1], weight=None)[0, 1])


def test_floyd_warshall_numpy_weight_none_overflow_fallback_hidden_attr():
    np = pytest.importorskip("numpy")

    G = nx.DiGraph([(0, 1), (1, 2)])
    G[0][1][None] = 10**400
    G[1][2][None] = None
    A = nx.floyd_warshall_numpy(G, nodelist=[0, 1, 2], weight=None)
    fw = nx.floyd_warshall(G, weight=None)
    assert A[0, 1] == np.inf
    assert A[1, 2] == np.inf
    assert A[0, 2] == np.inf
    assert A[1, 2] == fw[1][2]
    assert A[0, 2] == fw[0][2]

    MG = nx.MultiDiGraph()
    MG.add_edge(0, 1)
    MG.add_edge(1, 2)
    MG[0][1][0][None] = 10**400
    MG[1][2][0][None] = None
    AM = nx.floyd_warshall_numpy(MG, nodelist=[0, 1, 2], weight=None)
    fw_m = nx.floyd_warshall(MG, weight=None)
    assert AM[0, 1] == np.inf
    assert AM[1, 2] == np.inf
    assert AM[0, 2] == np.inf
    assert AM[1, 2] == fw_m[1][2]
    assert AM[0, 2] == fw_m[0][2]


def test_floyd_warshall_numpy_weight_none_float_drift_false_neg_cycle():
    np = pytest.importorskip("numpy")

    G_dec = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    G_dec[0][1][None] = Decimal("-0.1")
    G_dec[1][2][None] = Decimal("-0.2")
    G_dec[2][0][None] = Decimal("0.3")
    A_dec = nx.floyd_warshall_numpy(G_dec, nodelist=[0, 1, 2], weight=None)
    fw_dec = nx.floyd_warshall(G_dec, weight=None)
    assert np.all(np.diag(A_dec) == 0)
    for u in range(3):
        for v in range(3):
            assert A_dec[u, v] == float(fw_dec[u][v])

    G_flt = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0)])
    G_flt[0][1][None] = 1e-16
    G_flt[1][2][None] = 1.0
    G_flt[2][3][None] = -1.0
    G_flt[3][0][None] = -5e-17
    A_flt = nx.floyd_warshall_numpy(G_flt, nodelist=[0, 1, 2, 3], weight=None)
    fw_flt = nx.floyd_warshall(G_flt, weight=None)
    assert np.all(np.diag(A_flt) == 0)
    assert A_flt[0, 3] == fw_flt[0][3]


def test_floyd_warshall_numpy_weight_none_overflowing_finite_weight():
    np = pytest.importorskip("numpy")

    G = nx.DiGraph([(0, 1), (1, 2), (2, 3)])
    G[0][1][None] = 1e308
    G[1][2][None] = 1e308
    G[2][3][None] = -1e308
    A = nx.floyd_warshall_numpy(G, nodelist=[0, 1, 2, 3], weight=None)
    fw = nx.floyd_warshall(G, weight=None)
    assert A[0, 3] == 1e308
    assert A[0, 3] == fw[0][3]


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_numpy_narrow_scalar_weights(floyd_fn):
    np = pytest.importorskip("numpy")

    # uint8 wraparound: 200 + 200 must equal 400 (not 144)
    G_u8 = nx.DiGraph(
        [
            (0, 1, {"weight": np.uint8(200)}),
            (1, 2, {"weight": np.uint8(200)}),
            (0, 2, {"weight": np.uint8(250)}),
        ]
    )
    res_u8 = floyd_fn(G_u8)
    if floyd_fn is nx.floyd_warshall_numpy:
        assert res_u8[0, 2] == 250.0
    elif floyd_fn is nx.floyd_warshall:
        assert res_u8[0][2] == 250
    else:
        pred_u8, dist_u8 = res_u8
        assert dist_u8[0][2] == 250
        assert nx.reconstruct_path(0, 2, pred_u8) == [0, 2]

    G_u8_chain = nx.DiGraph(
        [
            (0, 1, {"weight": np.uint8(200)}),
            (1, 2, {"weight": np.uint8(200)}),
        ]
    )
    res_u8c = floyd_fn(G_u8_chain)
    if floyd_fn is nx.floyd_warshall_numpy:
        assert res_u8c[0, 2] == 400.0
    elif floyd_fn is nx.floyd_warshall:
        assert res_u8c[0][2] == 400
    else:
        pred_u8c, dist_u8c = res_u8c
        assert dist_u8c[0][2] == 400
        assert nx.reconstruct_path(0, 2, pred_u8c) == [0, 1, 2]

    # int8 wraparound on all-positive cycle must not raise NetworkXUnbounded
    G_i8_cyc = nx.DiGraph(
        [
            (0, 1, {"weight": np.int8(100)}),
            (1, 2, {"weight": np.int8(100)}),
            (2, 0, {"weight": np.int8(1)}),
        ]
    )
    res_i8 = floyd_fn(G_i8_cyc)
    if floyd_fn is nx.floyd_warshall_numpy:
        assert np.all(np.diag(res_i8) == 0.0)
        assert res_i8[0, 2] == 200.0
    elif floyd_fn is nx.floyd_warshall:
        assert all(res_i8[u][u] == 0 for u in G_i8_cyc)
        assert res_i8[0][2] == 200
    else:
        pred_i8, dist_i8 = res_i8
        assert all(dist_i8[u][u] == 0 for u in G_i8_cyc)
        assert dist_i8[0][2] == 200
        assert nx.reconstruct_path(0, 2, pred_i8) == [0, 1, 2]

    # float16 overflow: 40000 + 40000 must equal 80000.0 (not inf)
    G_f16 = nx.DiGraph(
        [
            (0, 1, {"weight": np.float16(40000)}),
            (1, 2, {"weight": np.float16(40000)}),
        ]
    )
    res_f16 = floyd_fn(G_f16)
    if floyd_fn is nx.floyd_warshall_numpy:
        assert res_f16[0, 2] == 80000.0
    elif floyd_fn is nx.floyd_warshall:
        assert res_f16[0][2] == 80000.0
    else:
        pred_f16, dist_f16 = res_f16
        assert dist_f16[0][2] == 80000.0
        assert nx.reconstruct_path(0, 2, pred_f16) == [0, 1, 2]


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_positive_float64_overflow_reconstruct_path(floyd_fn):
    if floyd_fn is nx.floyd_warshall_numpy:
        np = pytest.importorskip("numpy")

    G = nx.DiGraph(
        [
            (0, 1, {"weight": 1e308}),
            (1, 2, {"weight": 1e308}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = floyd_fn(G)
    if floyd_fn is nx.floyd_warshall_numpy:
        assert res[0, 2] == np.inf
        assert res[0, 1] == 1e308
    elif floyd_fn is nx.floyd_warshall:
        assert res[0][2] == math.inf
        assert res[0][1] == 1e308
    else:
        pred, dist = res
        assert dist[0][2] == math.inf
        assert dist[0][1] == 1e308
        assert nx.reconstruct_path(0, 2, pred) == [0, 1, 2]

    # Competing overflowing paths: 1.2e308 + 0.8e308 < 1.1e308 + 1.1e308
    G_cmp = nx.DiGraph(
        [
            (0, 3, {"weight": 1.1e308}),
            (3, 2, {"weight": 1.1e308}),
            (0, 1, {"weight": 1.2e308}),
            (1, 2, {"weight": 0.8e308}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res_cmp = floyd_fn(G_cmp)
    if floyd_fn in floyd_fns:
        pred_cmp, dist_cmp = res_cmp
        assert dist_cmp[0][2] == math.inf
        assert nx.reconstruct_path(0, 2, pred_cmp) == [0, 1, 2]


def test_floyd_warshall_numpy_decimal_snan_simple_graphs():
    np = pytest.importorskip("numpy")

    # Simple DiGraph with single sNaN edge
    G_only = nx.DiGraph([(0, 1, {"weight": Decimal("sNaN")})])
    A_only = nx.floyd_warshall_numpy(G_only, nodelist=[0, 1])
    assert np.isnan(A_only[0, 1])
    assert A_only[1, 0] == np.inf
    assert A_only[0, 0] == 0.0

    # Simple DiGraph with detour beating sNaN edge
    G_dir = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("sNaN")}),
            (0, 2, {"weight": Decimal("1")}),
            (2, 1, {"weight": Decimal("2")}),
        ]
    )
    A_dir = nx.floyd_warshall_numpy(G_dir, nodelist=[2, 0, 1])
    fw_dir = nx.floyd_warshall(G_dir)
    assert A_dir[1, 2] == 3.0
    assert A_dir[1, 2] == float(fw_dir[0][1])

    # Simple undirected Graph with sNaN edge and detour
    G_undir = nx.Graph(
        [
            (0, 1, {"weight": Decimal("sNaN")}),
            (0, 2, {"weight": Decimal("1")}),
            (2, 1, {"weight": Decimal("2")}),
        ]
    )
    A_undir = nx.floyd_warshall_numpy(G_undir, nodelist=[0, 1, 2])
    assert A_undir[0, 1] == 3.0
    assert A_undir[1, 0] == 3.0

    # Self-loop sNaN on simple DiGraph
    G_self = nx.DiGraph(
        [
            (0, 0, {"weight": Decimal("sNaN")}),
            (0, 1, {"weight": 1}),
        ]
    )
    A_self = nx.floyd_warshall_numpy(G_self, nodelist=[0, 1])
    assert A_self[0, 0] == 0.0
    assert A_self[0, 1] == 1.0

    # weight=None attribute parity with Decimal("sNaN")
    G_none = nx.DiGraph([(0, 1), (0, 2), (2, 1)])
    G_none[0][1][None] = Decimal("sNaN")
    G_none[0][2][None] = Decimal("1")
    G_none[2][1][None] = Decimal("2")
    A_none = nx.floyd_warshall_numpy(G_none, nodelist=[0, 1, 2], weight=None)
    fw_none = nx.floyd_warshall(G_none, weight=None)
    assert A_none[0, 1] == 3.0
    assert A_none[0, 1] == float(fw_none[0][1])

    # Negative cycle alongside sNaN still raises NetworkXUnbounded
    G_neg = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("sNaN")}),
            (0, 2, {"weight": Decimal("-1")}),
            (2, 0, {"weight": Decimal("-1")}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_neg)

    # Genuinely non-numeric string weights still raise ValueError
    G_bad = nx.DiGraph([(0, 1, {"weight": "abc"})])
    with pytest.raises(ValueError):
        nx.floyd_warshall_numpy(G_bad)

    G_bad_with_dec = nx.DiGraph(
        [(0, 1, {"weight": Decimal("1")}), (1, 2, {"weight": "abc"})]
    )
    with pytest.raises(ValueError):
        nx.floyd_warshall_numpy(G_bad_with_dec)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
@pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph])
def test_floyd_warshall_multigraph_mixed_narrow_numpy_weights(floyd_fn, graph_cls):
    np = pytest.importorskip("numpy")

    def _dist(res, u, v):
        if floyd_fn is nx.floyd_warshall_numpy:
            return res[u, v]
        if floyd_fn is nx.floyd_warshall:
            return res[u][v]
        return res[1][u][v]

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
            assert _dist(floyd_fn(G), 0, 1) == expected

        # float16 vs out-of-range int must not emit RuntimeWarning
        for ws in ((np.float16(1.5), 70000), (70000, np.float16(1.5))):
            G_f16 = graph_cls()
            for w in ws:
                G_f16.add_edge(0, 1, weight=w)
            assert _dist(floyd_fn(G_f16), 0, 1) == 1.5

        # float32 vs huge Python int must not raise OverflowError
        for ws in ((np.float32(1.0), 10**400), (10**400, np.float32(1.0))):
            G_huge = graph_cls()
            for w in ws:
                G_huge.add_edge(0, 1, weight=w)
            assert _dist(floyd_fn(G_huge), 0, 1) == 1.0

            # Also exercise floyd_warshall_numpy OverflowError fallback path
            G_huge_fb = graph_cls()
            for w in ws:
                G_huge_fb.add_edge(0, 1, weight=w)
            G_huge_fb.add_edge(1, 2, weight=10**400)
            res_fb = floyd_fn(G_huge_fb)
            assert _dist(res_fb, 0, 1) == 1.0
            if floyd_fn is nx.floyd_warshall_numpy:
                assert _dist(res_fb, 1, 2) == np.inf
            else:
                assert _dist(res_fb, 1, 2) == 10**400

        # Narrow integer scalars mixed with larger Python ints do not overflow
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
            assert _dist(floyd_fn(G_int), 0, 2) == expected_sum

        # 0-d object None and NumPy NaN parallel edges are skipped cleanly
        G_skip = graph_cls()
        G_skip.add_edge(0, 1, weight=np.array(None, dtype=object))
        G_skip.add_edge(0, 1, weight=np.float32("nan"))
        G_skip.add_edge(0, 1, weight=np.float32(2.5))
        assert _dist(floyd_fn(G_skip), 0, 1) == 2.5

        # Decimal and Fraction parallel weights remain untouched
        G_dec = graph_cls()
        G_dec.add_edge(0, 1, weight=Decimal("1.50"))
        G_dec.add_edge(0, 1, weight=Decimal("1.25"))
        d_dec = _dist(floyd_fn(G_dec), 0, 1)
        if floyd_fn is nx.floyd_warshall_numpy:
            assert d_dec == 1.25
        else:
            assert isinstance(d_dec, Decimal) and d_dec == Decimal("1.25")

        G_frac = graph_cls()
        G_frac.add_edge(0, 1, weight=Fraction(1, 2))
        G_frac.add_edge(0, 1, weight=Fraction(1, 3))
        d_frac = _dist(floyd_fn(G_frac), 0, 1)
        if floyd_fn is nx.floyd_warshall_numpy:
            assert d_frac == pytest.approx(1 / 3)
        else:
            assert isinstance(d_frac, Fraction) and d_frac == Fraction(1, 3)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_multidigraph_negative_mixed_narrow_numpy_weights(floyd_fn):
    np = pytest.importorskip("numpy")

    def _dist(res, u, v):
        if floyd_fn is nx.floyd_warshall_numpy:
            return res[u, v]
        if floyd_fn is nx.floyd_warshall:
            return res[u][v]
        return res[1][u][v]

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
            assert _dist(floyd_fn(G), 0, 1) == expected


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
@pytest.mark.parametrize("nan_val", [float("nan"), Decimal("NaN")])
@pytest.mark.parametrize(
    "graph_cls", [nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph]
)
def test_floyd_warshall_direct_nan_edge_beaten_by_finite_detour(
    floyd_fn, nan_val, graph_cls
):
    from itertools import permutations

    if floyd_fn is nx.floyd_warshall_numpy:
        np = pytest.importorskip("numpy")

    def _dist(res, nodes, u, v):
        if floyd_fn is nx.floyd_warshall_numpy:
            return float(res[nodes.index(u), nodes.index(v)])
        if floyd_fn is nx.floyd_warshall:
            return res[u][v]
        return res[1][u][v]

    # Direct NaN edge (0, 1) beaten by finite detour 0 -> 2 -> 1 across all node orders.
    for order in permutations([0, 1, 2]):
        G = graph_cls()
        G.add_nodes_from(order)
        G.add_edge(0, 1, weight=nan_val)
        G.add_edge(0, 2, weight=1.0)
        G.add_edge(2, 1, weight=2.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = (
                floyd_fn(G, nodelist=list(order))
                if floyd_fn is nx.floyd_warshall_numpy
                else floyd_fn(G)
            )
        assert _dist(res, list(order), 0, 1) == 3.0
        if floyd_fn in floyd_fns:
            assert nx.reconstruct_path(0, 1, res[0]) == [0, 2, 1]

    # Downstream reachability 0 -> 2 -> 1 -> 3 must not be poisoned by direct (0, 1) NaN.
    for order in ([0, 1, 2, 3], [1, 0, 3, 2], [3, 2, 1, 0]):
        G2 = graph_cls()
        G2.add_nodes_from(order)
        G2.add_edge(0, 1, weight=nan_val)
        G2.add_edge(0, 2, weight=1.0)
        G2.add_edge(2, 1, weight=2.0)
        G2.add_edge(1, 3, weight=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res2 = (
                floyd_fn(G2, nodelist=order)
                if floyd_fn is nx.floyd_warshall_numpy
                else floyd_fn(G2)
            )
        assert _dist(res2, order, 0, 1) == 3.0
        assert _dist(res2, order, 0, 3) == 4.0

    # Isolated direct NaN edge (no finite detour) stays NaN, even with unrelated negative edge.
    G_iso = nx.DiGraph(
        [
            (0, 1, {"weight": nan_val}),
            (2, 3, {"weight": -1.0}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_iso = (
            floyd_fn(G_iso, nodelist=[0, 1, 2, 3])
            if floyd_fn is nx.floyd_warshall_numpy
            else floyd_fn(G_iso)
        )
    d01 = _dist(res_iso, [0, 1, 2, 3], 0, 1)
    assert math.isnan(d01) if not isinstance(d01, Decimal) else d01.is_nan()
    assert _dist(res_iso, [0, 1, 2, 3], 2, 3) == -1.0
    if floyd_fn in floyd_fns:
        assert res_iso[0][0][1] == 0

    # Overflowing finite detour 0 -> 2 (1e308) -> 1 (1e308) beats direct NaN edge -> +inf.
    G_ovf = nx.DiGraph(
        [
            (0, 1, {"weight": nan_val}),
            (0, 2, {"weight": 1e308}),
            (2, 1, {"weight": 1e308}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_ovf = (
            floyd_fn(G_ovf, nodelist=[0, 1, 2])
            if floyd_fn is nx.floyd_warshall_numpy
            else floyd_fn(G_ovf)
        )
    assert _dist(res_ovf, [0, 1, 2], 0, 1) == math.inf
    if floyd_fn in floyd_fns:
        assert nx.reconstruct_path(0, 1, res_ovf[0]) == [0, 2, 1]


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
@pytest.mark.parametrize(
    ("kind", "pos_w", "mid_w", "neg_w", "direct_short", "direct_long"),
    [
        pytest.param("float", 1e20, 1.0, -1e20, 0.5, 2.0, id="float_1e20"),
        pytest.param("int", 10**20, 1, -(10**20), None, 2, id="int_1e20"),
        pytest.param(
            "decimal",
            Decimal("1e30"),
            Decimal("1"),
            Decimal("-1e30"),
            Decimal("0.5"),
            Decimal("2"),
            id="decimal_1e30",
        ),
        pytest.param(
            "fraction",
            Fraction(10**20, 1),
            Fraction(1, 1),
            Fraction(-(10**20), 1),
            Fraction(1, 2),
            Fraction(2, 1),
            id="fraction_1e20",
        ),
        pytest.param("mixed_int_float", 2**50, 1e-6, -(2**50), 5e-7, 2e-6, id="mixed"),
    ],
)
def test_floyd_warshall_catastrophic_cancellation_distances_and_paths(
    floyd_fn, kind, pos_w, mid_w, neg_w, direct_short, direct_long
):
    import decimal

    if floyd_fn is nx.floyd_warshall_numpy:
        np = pytest.importorskip("numpy")

    def _dist(res, nodes, u, v):
        if floyd_fn is nx.floyd_warshall_numpy:
            return res[nodes.index(u), nodes.index(v)]
        if floyd_fn is nx.floyd_warshall:
            return res[u][v]
        return res[1][u][v]

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Case 1: direct_short beats cancelling path 0->1->2->3 (exact sum mid_w)
            if direct_short is not None:
                G_short = nx.DiGraph(
                    [
                        (0, 1, {"weight": pos_w}),
                        (1, 2, {"weight": mid_w}),
                        (2, 3, {"weight": neg_w}),
                        (0, 3, {"weight": direct_short}),
                    ]
                )
                res_s = floyd_fn(G_short)
                d03 = _dist(res_s, list(G_short), 0, 3)
                expected_s = (
                    float(direct_short)
                    if floyd_fn is nx.floyd_warshall_numpy
                    else direct_short
                )
                assert d03 == expected_s
                if floyd_fn in floyd_fns:
                    assert nx.reconstruct_path(0, 3, res_s[0]) == [0, 3]

            # Case 2: cancelling path 0->1->2->3 (exact sum mid_w) beats direct_long
            G_long = nx.DiGraph(
                [
                    (0, 1, {"weight": pos_w}),
                    (1, 2, {"weight": mid_w}),
                    (2, 3, {"weight": neg_w}),
                    (0, 3, {"weight": direct_long}),
                ]
            )
            nodelist = [3, 1, 0, 2]
            res_l = (
                floyd_fn(G_long, nodelist=nodelist)
                if floyd_fn is nx.floyd_warshall_numpy
                else floyd_fn(G_long)
            )
            nodes_l = nodelist if floyd_fn is nx.floyd_warshall_numpy else list(G_long)
            d03_l = _dist(res_l, nodes_l, 0, 3)
            expected_l = float(mid_w) if floyd_fn is nx.floyd_warshall_numpy else mid_w
            assert d03_l == expected_l
            if floyd_fn in floyd_fns:
                assert nx.reconstruct_path(0, 3, res_l[0]) == [0, 1, 2, 3]
            if floyd_fn is nx.floyd_warshall_numpy:
                assert np.all(np.diag(res_l) == 0.0)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_cancellation_graph_classes_selfloops_disconnected_and_residue(
    floyd_fn,
):
    import decimal

    if floyd_fn is nx.floyd_warshall_numpy:
        pytest.importorskip("numpy")

    def _dist(res, nodes, u, v):
        if floyd_fn is nx.floyd_warshall_numpy:
            return res[nodes.index(u), nodes.index(v)]
        if floyd_fn is nx.floyd_warshall:
            return res[u][v]
        return res[1][u][v]

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # MultiDiGraph with parallel edges, positive self-loops, disconnected component
            MG = nx.MultiDiGraph()
            MG.add_weighted_edges_from(
                [
                    (0, 1, 1e20),
                    (0, 1, 5e20),
                    (1, 2, 1.0),
                    (1, 2, 9.0),
                    (2, 3, -1e20),
                    (2, 3, 3.0),
                    (0, 3, 0.5),
                    (0, 0, 10.0),
                    (1, 1, 0.0),
                    (10, 11, 2.5),
                    (10, 11, 7.0),
                ]
            )
            res_mg = floyd_fn(MG)
            nodes_mg = list(MG)
            assert _dist(res_mg, nodes_mg, 0, 3) == 0.5
            assert _dist(res_mg, nodes_mg, 10, 11) == 2.5
            assert _dist(res_mg, nodes_mg, 0, 10) == math.inf
            if floyd_fn in floyd_fns:
                assert nx.reconstruct_path(0, 3, res_mg[0]) == [0, 3]
                assert nx.reconstruct_path(10, 11, res_mg[0]) == [10, 11]

            # Residue cancellation with NO small edge: 10**20 + (-(10**20) + 1) == 1
            for w1, w2, w_dir, exp in (
                (10**20, -(10**20) + 1, 2, 1),
                (
                    Fraction(10**20, 1),
                    Fraction(-(10**20) + 1, 1),
                    Fraction(2, 1),
                    Fraction(1, 1),
                ),
                (
                    Decimal("1000000000000000000000000000000"),
                    Decimal("-999999999999999999999999999999"),
                    Decimal("2"),
                    Decimal("1"),
                ),
            ):
                G_res = nx.DiGraph(
                    [
                        (0, 1, {"weight": w1}),
                        (1, 2, {"weight": w2}),
                        (0, 2, {"weight": w_dir}),
                    ]
                )
                r = floyd_fn(G_res)
                got = _dist(r, list(G_res), 0, 2)
                assert got == (
                    float(exp) if floyd_fn is nx.floyd_warshall_numpy else exp
                )

            # Hidden negative cycle under cancellation raises NetworkXUnbounded
            G_neg_cyc = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e20}),
                    (1, 2, {"weight": -1.0}),
                    (2, 0, {"weight": -1e20}),
                ]
            )
            with pytest.raises(nx.NetworkXUnbounded):
                floyd_fn(G_neg_cyc)

            # Undirected Graph and MultiGraph with cancelling negative edge -> unbounded
            for cls in (nx.Graph, nx.MultiGraph):
                UG = cls()
                UG.add_edge(0, 1, weight=1e20)
                UG.add_edge(1, 2, weight=-1e20)
                with pytest.raises(nx.NetworkXUnbounded):
                    floyd_fn(UG)


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_floyd_warshall_numpy_callable_weight(graph_cls):
    import decimal

    np = pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Empty graph preserves (0, 0) shape and float dtype
            G_empty = graph_cls()
            A_empty = nx.floyd_warshall_numpy(G_empty, weight=lambda u, v, d: 1)
            assert A_empty.shape == (0, 0)
            assert A_empty.dtype == float

            # Basic weighted graph + disconnected node + self-loop + single evaluation
            G = graph_cls()
            G.add_nodes_from([0, 1, 2, 3])
            G.add_edge(0, 1, w=5)
            G.add_edge(1, 2, w=7)
            G.add_edge(0, 2, w=20)
            G.add_edge(0, 0, w=3)
            if G.is_multigraph():
                G.add_edge(0, 1, w=100)

            calls = 0

            def sym_weight(u, v, d):
                nonlocal calls
                calls += 1
                if G.is_multigraph():
                    return min(attr["w"] for attr in d.values())
                return d["w"]

            nodelist = [2, 0, 3, 1]
            A = nx.floyd_warshall_numpy(G, nodelist=nodelist, weight=sym_weight)
            expected_calls = (
                G.number_of_edges()
                if G.is_directed() and not G.is_multigraph()
                else sum(len(nbrs) for nbrs in G._adj.values())
            )
            assert calls == expected_calls

            fw = nx.floyd_warshall(G, weight=sym_weight)
            expected = np.array(
                [[fw[u][v] for v in nodelist] for u in nodelist], dtype=float
            )
            assert np.array_equal(A, expected)
            idx = {u: i for i, u in enumerate(nodelist)}
            assert A[idx[0], idx[2]] == 12.0
            assert A[idx[0], idx[3]] == np.inf
            assert A[idx[0], idx[0]] == 0.0

            # Invalid nodelist still raises NetworkXError
            with pytest.raises(nx.NetworkXError):
                nx.floyd_warshall_numpy(G, nodelist=[0, 1], weight=sym_weight)

            # Asymmetric callable weight (including on undirected Graph/MultiGraph)
            def asym_weight(u, v, d):
                return 2.0 if u < v else 9.0

            A_asym = nx.floyd_warshall_numpy(
                G, nodelist=[0, 1, 2, 3], weight=asym_weight
            )
            fw_asym = nx.floyd_warshall(G, weight=asym_weight)
            assert A_asym[0, 2] == 2.0
            assert A_asym[0, 2] == fw_asym[0][2]
            if not G.is_directed():
                assert A_asym[2, 0] == 9.0
                assert A_asym[2, 0] == fw_asym[2][0]

            # None-hiding callable weight (hiding direct 0->2 forces 0->1->2)
            def hide_02(u, v, d):
                if (u, v) == (0, 2):
                    return None
                if G.is_multigraph():
                    return min(attr["w"] for attr in d.values())
                return d["w"]

            A_hide = nx.floyd_warshall_numpy(G, nodelist=[0, 1, 2, 3], weight=hide_02)
            assert A_hide[0, 2] == 12.0

            # Narrow NumPy scalars, Decimal, Fraction via callable
            for val, exp in (
                (np.uint8(200), 400.0),
                (np.int8(100), 200.0),
                (np.float16(40000), 80000.0),
                (Decimal("1.25"), 2.5),
                (Fraction(1, 3), 2 / 3),
            ):
                P = graph_cls()
                P.add_edges_from([(0, 1), (1, 2)])
                A_p = nx.floyd_warshall_numpy(
                    P, nodelist=[0, 1, 2], weight=lambda u, v, d, val=val: val
                )
                assert A_p[0, 2] == pytest.approx(exp, rel=1e-15)

    # Cancelling weights via callable on DiGraph / MultiDiGraph
    if graph_cls in (nx.DiGraph, nx.MultiDiGraph):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            for w_map, exp in (
                ({(0, 1): 1e20, (1, 2): 1.0, (2, 3): -1e20, (0, 3): 0.5}, 0.5),
                ({(0, 1): 10**20, (1, 2): 1, (2, 3): -(10**20), (0, 3): 2}, 1.0),
                (
                    {
                        (0, 1): Decimal("1e30"),
                        (1, 2): Decimal("1"),
                        (2, 3): Decimal("-1e30"),
                        (0, 3): Decimal("2"),
                    },
                    1.0,
                ),
                (
                    {
                        (0, 1): Fraction(10**20, 1),
                        (1, 2): Fraction(1, 1),
                        (2, 3): Fraction(-(10**20), 1),
                        (0, 3): Fraction(2, 1),
                    },
                    1.0,
                ),
            ):
                GC = graph_cls()
                GC.add_edges_from(w_map.keys())
                A_c = nx.floyd_warshall_numpy(
                    GC,
                    nodelist=[0, 1, 2, 3],
                    weight=lambda u, v, d, wm=w_map: wm[(u, v)],
                )
                assert A_c[0, 3] == exp


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_random_signed_johnson_no_exact_fallback(monkeypatch, floyd_fn):
    if floyd_fn is nx.floyd_warshall_numpy:
        pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    orig_exact = dense._floyd_warshall_exact
    exact_calls = 0

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    orig_nec = nx.negative_edge_cycle
    nec_calls = 0

    def _spy_nec(*args, **kwargs):
        nonlocal nec_calls
        nec_calls += 1
        return orig_nec(*args, **kwargs)

    monkeypatch.setattr(dense, "_floyd_warshall_exact", _spy_exact)
    monkeypatch.setattr(nx, "negative_edge_cycle", _spy_nec)

    rng = Random(53)
    for _ in range(50):
        n = rng.randint(5, 10)
        pot = [rng.uniform(0.1, 10.0) for _ in range(n)]
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for u in range(n):
            v_next = (u + 1) % n
            G.add_edge(u, v_next, weight=rng.uniform(0.1, 10.0) + pot[u] - pot[v_next])
            for v in range(n):
                if u != v and v != v_next and rng.random() < 0.45:
                    G.add_edge(u, v, weight=rng.uniform(0.1, 10.0) + pot[u] - pot[v])
        floyd_fn(G)

    assert exact_calls == 0
    assert nec_calls == 0


def test_floyd_warshall_numpy_0d_object_array_decimal_and_fraction_cancellation():
    import decimal

    np = pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            G_dec = nx.DiGraph(
                [
                    (
                        0,
                        1,
                        {
                            "weight": np.array(
                                Decimal("1000000000000000000000000000000"),
                                dtype=object,
                            )
                        },
                    ),
                    (
                        1,
                        2,
                        {
                            "weight": np.array(
                                Decimal("-999999999999999999999999999999"),
                                dtype=object,
                            )
                        },
                    ),
                ]
            )
            assert nx.floyd_warshall_numpy(G_dec, nodelist=[0, 1, 2])[0, 2] == 1.0

            G_frac = nx.DiGraph(
                [
                    (0, 1, {"weight": np.array(Fraction(10**20, 1), dtype=object)}),
                    (
                        1,
                        2,
                        {"weight": np.array(Fraction(-(10**20) + 1, 1), dtype=object)},
                    ),
                ]
            )
            assert nx.floyd_warshall_numpy(G_frac, nodelist=[0, 1, 2])[0, 2] == 1.0

            MG = nx.MultiDiGraph()
            MG.add_edge(
                0,
                1,
                weight=np.array(
                    Decimal("1000000000000000000000000000000"), dtype=object
                ),
            )
            MG.add_edge(
                0,
                1,
                weight=np.array(
                    Decimal("2000000000000000000000000000000"), dtype=object
                ),
            )
            MG.add_edge(
                1,
                2,
                weight=np.array(
                    Decimal("-999999999999999999999999999999"), dtype=object
                ),
            )
            assert nx.floyd_warshall_numpy(MG, nodelist=[0, 1, 2])[0, 2] == 1.0


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_cancelling_int_2_52_plus_1_with_negative_float(floyd_fn):
    if floyd_fn is nx.floyd_warshall_numpy:
        pytest.importorskip("numpy")

    def _dist(res, nodes, u, v):
        if floyd_fn is nx.floyd_warshall_numpy:
            return res[nodes.index(u), nodes.index(v)]
        if floyd_fn is nx.floyd_warshall:
            return res[u][v]
        return res[1][u][v]

    G = nx.DiGraph(
        [
            (0, 1, {"weight": 2**52 + 1}),
            (1, 2, {"weight": 2**52 + 1}),
            (2, 3, {"weight": 2**52 + 1}),
            (3, 4, {"weight": float(-(3 * 2**52 + 2))}),
        ]
    )
    res = floyd_fn(G)
    assert _dist(res, list(G), 0, 4) == 1.0
    if floyd_fn in floyd_fns:
        assert nx.reconstruct_path(0, 4, res[0]) == [0, 1, 2, 3, 4]

    G_dir = G.copy()
    G_dir.add_edge(0, 4, weight=1.5)
    res_dir = floyd_fn(G_dir)
    assert _dist(res_dir, list(G_dir), 0, 4) == 1.0
    if floyd_fn in floyd_fns:
        assert nx.reconstruct_path(0, 4, res_dir[0]) == [0, 1, 2, 3, 4]

    # Symmetric case: negative cancelling ints + positive float
    G_sym = nx.DiGraph(
        [
            (0, 1, {"weight": -(2**52 + 1)}),
            (1, 2, {"weight": -(2**52 + 1)}),
            (2, 3, {"weight": -(2**52 + 1)}),
            (3, 4, {"weight": float(3 * 2**52 + 4)}),
        ]
    )
    res_sym = floyd_fn(G_sym)
    assert _dist(res_sym, list(G_sym), 0, 4) == 1.0


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ],
)
def test_floyd_warshall_mixed_decimal_and_float_raises_typeerror(floyd_fn):
    import decimal

    if floyd_fn is nx.floyd_warshall_numpy:
        pytest.importorskip("numpy")

    G_df = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1e30")}),
            (1, 2, {"weight": Decimal("1")}),
            (2, 0, {"weight": Decimal("-1e30")}),
            (0, 2, {"weight": 1e31}),
        ]
    )
    with pytest.raises(TypeError):
        floyd_fn(G_df)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with pytest.raises((TypeError, decimal.FloatOperation)):
            floyd_fn(G_df)

    if floyd_fn is not nx.floyd_warshall_numpy:
        # Comparison-only Decimal vs float respects FloatOperation trap
        G_cmp = nx.DiGraph()
        G_cmp.add_nodes_from([1, 0, 2])
        G_cmp.add_edge(0, 1, weight=Decimal("1"))
        G_cmp.add_edge(1, 2, weight=Decimal("1"))
        G_cmp.add_edge(0, 2, weight=1.5)
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            with pytest.raises(decimal.FloatOperation):
                floyd_fn(G_cmp)


def test_floyd_warshall_subnormal_and_extreme_ratio_cancellation():
    pytest.importorskip("numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Extreme subnormal ratio: 1e-305 + 5e-324 + (-1e-305) == 5e-324
        G_sub = nx.DiGraph(
            [
                (0, 1, {"weight": 1e-305}),
                (1, 2, {"weight": 5e-324}),
                (2, 3, {"weight": -1e-305}),
                (0, 3, {"weight": 1e-322}),
            ]
        )
        for floyd_fn in (
            nx.floyd_warshall,
            nx.floyd_warshall_predecessor_and_distance,
            nx.floyd_warshall_tree,
            nx.floyd_warshall_numpy,
        ):
            res = floyd_fn(G_sub)
            d03 = (
                res[0, 3]
                if floyd_fn is nx.floyd_warshall_numpy
                else (res[0][3] if floyd_fn is nx.floyd_warshall else res[1][0][3])
            )
            assert d03 == 5e-324

        # Large scale n=100 graph with cancel_scale=1e308, min_pos=1e298
        G_big = nx.DiGraph()
        G_big.add_nodes_from(range(100))
        G_big.add_edge(0, 1, weight=1e308)
        G_big.add_edge(1, 2, weight=1e298)
        G_big.add_edge(2, 3, weight=-1e308)
        G_big.add_edge(0, 3, weight=2e298)
        assert nx.floyd_warshall(G_big)[0][3] == 1e298
        assert nx.floyd_warshall_numpy(G_big, nodelist=list(range(100)))[0, 3] == 1e298


@pytest.mark.parametrize("kind", ["dec_dyadic", "dec_2dp", "frac_dyadic", "frac_small"])
def test_floyd_warshall_numpy_signed_ordinary_decimal_and_fraction_fast_path(
    monkeypatch, kind
):
    import decimal

    np = pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("unexpected Python FW fallback on ordinary signed weights")

    rng = Random(77)
    n = 15
    pot = [rng.randint(-5, 5) for _ in range(n)]
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u in range(n):
        v_next = (u + 1) % n
        targets = [v_next] + [
            x for x in range(n) if x != u and x != v_next and rng.random() < 0.35
        ]
        for v in targets:
            b = rng.randint(1, 6) + pot[u] - pot[v]
            if kind == "dec_dyadic":
                w = Decimal(b) / Decimal(2)
            elif kind == "dec_2dp":
                w = Decimal(b * 10 + rng.randint(1, 9)) / Decimal(10)
            elif kind == "frac_dyadic":
                w = Fraction(b, 2)
            else:
                w = Fraction(b * 3 + rng.randint(1, 2), 3)
            G.add_edge(u, v, weight=w)

    ref = nx.floyd_warshall(G)
    nodes = list(G)
    expected = np.array([[float(ref[u][v]) for v in nodes] for u in nodes], dtype=float)

    monkeypatch.setattr(
        dense, "floyd_warshall_predecessor_and_distance", _forbid_fallback
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        A = nx.floyd_warshall_numpy(G, nodelist=nodes)

    if kind in ("dec_dyadic", "frac_dyadic"):
        assert np.array_equal(A, expected)
    else:
        assert np.allclose(A, expected, rtol=1e-13, atol=1e-13)


def test_floyd_warshall_numpy_signed_lossy_decimal_fraction_and_mixed_exact():
    import decimal

    pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # 17-digit Decimal residue cancellation
        G_dec = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1.0000000000000001")}),
                (1, 2, {"weight": Decimal("-1.0")}),
                (0, 2, {"weight": Decimal("2e-16")}),
            ]
        )
        A_dec = nx.floyd_warshall_numpy(G_dec, nodelist=[0, 1, 2])
        assert math.isclose(A_dec[0, 2], 1e-16, rel_tol=1e-15, abs_tol=0.0)

        # Large-numerator Fraction residue cancellation
        G_frac = nx.DiGraph(
            [
                (0, 1, {"weight": Fraction(10**14, 3)}),
                (1, 2, {"weight": Fraction(-(10**14) + 3, 3)}),
                (0, 2, {"weight": Fraction(2, 1)}),
            ]
        )
        A_frac = nx.floyd_warshall_numpy(G_frac, nodelist=[0, 1, 2])
        assert A_frac[0, 2] == 1.0

        # Signed mixed Decimal + Fraction must not crash with TypeError
        G_mix = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1.5")}),
                (1, 2, {"weight": Fraction(-1, 2)}),
                (0, 2, {"weight": Decimal("2.0")}),
            ]
        )
        A_mix = nx.floyd_warshall_numpy(G_mix, nodelist=[0, 1, 2])
        assert A_mix[0, 2] == 1.0


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_floyd_warshall_numpy_callable_uses_numpy_fast_path(monkeypatch, graph_cls):
    import decimal

    np = pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense

    orig_fw_pd = dense.floyd_warshall_predecessor_and_distance
    fw_pd_calls = 0

    def _spy_fw_pd(*args, **kwargs):
        nonlocal fw_pd_calls
        fw_pd_calls += 1
        return orig_fw_pd(*args, **kwargs)

    monkeypatch.setattr(dense, "floyd_warshall_predecessor_and_distance", _spy_fw_pd)

    G = graph_cls()
    G.add_nodes_from([0, 1, 2, 3, 4])
    G.add_edge(0, 1, w=2.5)
    G.add_edge(1, 2, w=3.5)
    G.add_edge(0, 2, w=10.0)
    G.add_edge(2, 3, w=1.0)
    G.add_edge(0, 0, w=4.0)
    if G.is_multigraph():
        G.add_edge(0, 1, w=99.0)

    calls = 0

    def weight_fn(u, v, d):
        nonlocal calls
        calls += 1
        if (u, v) == (0, 2):
            return None
        if G.is_multigraph():
            return min(a["w"] for a in d.values())
        return d["w"]

    nodelist = [3, 0, 4, 2, 1]
    A = nx.floyd_warshall_numpy(G, nodelist=nodelist, weight=weight_fn)
    expected_calls = sum(len(nbrs) for nbrs in G._adj.values())
    assert calls == expected_calls
    assert fw_pd_calls == 0

    fw = nx.floyd_warshall(G, weight=weight_fn)
    expected = np.array([[fw[u][v] for v in nodelist] for u in nodelist], dtype=float)
    assert np.array_equal(A, expected)

    # Signed asymmetric undirected callable without negative cycle stays on NumPy fast path
    if not G.is_directed():
        fw_pd_calls = 0
        calls_asym = 0

        def asym_signed(u, v, d):
            nonlocal calls_asym
            calls_asym += 1
            if u == v:
                return 0.0
            return -2.0 if u < v else 5.0

        A_asym = nx.floyd_warshall_numpy(
            G, nodelist=[0, 1, 2, 3, 4], weight=asym_signed
        )
        assert fw_pd_calls == 0
        assert calls_asym == expected_calls
        assert A_asym[0, 3] == -6.0
        assert A_asym[3, 0] == 10.0  # 3 -> 2 -> 0 via chord (0, 2)

        # Asymmetric negative 2-cycle (5 + (-10) = -5 < 0) raises NetworkXUnbounded
        with pytest.raises(nx.NetworkXUnbounded):
            nx.floyd_warshall_numpy(G, weight=lambda u, v, d: 5.0 if u < v else -10.0)

        # One-way negative edge (hidden reverse) is NOT a negative cycle
        fw_pd_calls = 0
        A_oneway = nx.floyd_warshall_numpy(
            G,
            nodelist=[0, 1, 2, 3, 4],
            weight=lambda u, v, d: -2.0 if u < v else None,
        )
        assert fw_pd_calls == 0
        assert A_oneway[0, 3] == -6.0
        assert A_oneway[3, 0] == np.inf

    # Special callable returns: NaN detour, sNaN, +/-inf, extreme Decimal("1e50000"), single eval
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            G_nan = graph_cls()
            G_nan.add_edges_from([(0, 1), (1, 2), (0, 2)])
            nan_calls = 0

            def nan_fn(u, v, d):
                nonlocal nan_calls
                nan_calls += 1
                return float("nan") if (u, v) == (0, 2) else 1.5

            fw_pd_calls = 0
            A_nan = nx.floyd_warshall_numpy(G_nan, nodelist=[0, 1, 2], weight=nan_fn)
            assert fw_pd_calls == 0
            assert nan_calls == sum(len(nbrs) for nbrs in G_nan._adj.values())
            assert A_nan[0, 2] == 3.0

            G_snan = graph_cls()
            G_snan.add_edges_from([(0, 1), (1, 2), (0, 2)])
            snan_calls = 0

            def snan_fn(u, v, d):
                nonlocal snan_calls
                snan_calls += 1
                return Decimal("sNaN") if (u, v) == (0, 2) else Decimal("1.5")

            A_snan = nx.floyd_warshall_numpy(G_snan, nodelist=[0, 1, 2], weight=snan_fn)
            assert snan_calls == sum(len(nbrs) for nbrs in G_snan._adj.values())
            assert A_snan[0, 2] == 3.0

    if graph_cls in (nx.DiGraph, nx.MultiDiGraph):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            G_ext = graph_cls()
            G_ext.add_edges_from([(0, 1), (1, 2), (2, 3)])
            ext_map = {
                (0, 1): Decimal("1e50000"),
                (1, 2): Decimal("1"),
                (2, 3): Decimal("-1e50000"),
            }
            ext_calls = 0

            def ext_fn(u, v, d):
                nonlocal ext_calls
                ext_calls += 1
                return ext_map[(u, v)]

            A_ext = nx.floyd_warshall_numpy(G_ext, nodelist=[0, 1, 2, 3], weight=ext_fn)
            assert ext_calls == 3
            assert A_ext[0, 3] == 1.0


def test_floyd_warshall_numpy_multi_denom_frac_14digit_dec_and_mixed_float_frac():
    import decimal

    pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # Blocker 1A: multi-denominator Fraction catastrophic cancellation
        G_1a = nx.DiGraph(
            [
                (0, 1, {"weight": Fraction(1, 2_000_000_001)}),
                (1, 2, {"weight": Fraction(1, 2_000_000_003)}),
                (2, 3, {"weight": Fraction(-1, 1_000_000_001)}),
                (3, 0, {"weight": Fraction(0, 1)}),
            ]
        )
        A_1a = nx.floyd_warshall_numpy(G_1a, nodelist=[0, 1, 2, 3])
        exp_1a = float(
            Fraction(1, 2_000_000_001)
            + Fraction(1, 2_000_000_003)
            - Fraction(1, 1_000_000_001)
        )
        assert math.isclose(A_1a[0, 3], exp_1a, rel_tol=1e-14, abs_tol=0.0)

        # Blocker 1B: 4-edge Fraction finite-difference cancellation
        k = 1_000_000
        G_1b = nx.DiGraph(
            [
                (0, 1, {"weight": Fraction(1, k)}),
                (1, 2, {"weight": Fraction(-3, k + 1)}),
                (2, 3, {"weight": Fraction(3, k + 2)}),
                (3, 4, {"weight": Fraction(-1, k + 3)}),
            ]
        )
        A_1b = nx.floyd_warshall_numpy(G_1b, nodelist=[0, 1, 2, 3, 4])
        exp_1b = float(
            Fraction(1, k)
            - Fraction(3, k + 1)
            + Fraction(3, k + 2)
            - Fraction(1, k + 3)
        )
        assert math.isclose(A_1b[0, 4], exp_1b, rel_tol=1e-14, abs_tol=0.0)

        # Blocker 2A & 2B: 14-digit Decimal residue cancellation
        G_2a = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("9.9999999999999")}),
                (1, 2, {"weight": Decimal("-9.9999999999998")}),
                (2, 0, {"weight": Decimal("0")}),
            ]
        )
        A_2a = nx.floyd_warshall_numpy(G_2a, nodelist=[0, 1, 2])
        assert math.isclose(A_2a[0, 2], 1e-13, rel_tol=1e-14, abs_tol=0.0)

        G_2b = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("9999999999999.1")}),
                (1, 2, {"weight": Decimal("-9999999999999.0")}),
                (2, 0, {"weight": Decimal("0")}),
            ]
        )
        A_2b = nx.floyd_warshall_numpy(G_2b, nodelist=[0, 1, 2])
        assert math.isclose(A_2b[0, 2], 0.1, rel_tol=1e-14, abs_tol=0.0)

    # Blocker 3: signed mixed float + Fraction cancellation
    G_3 = nx.DiGraph(
        [
            (0, 1, {"weight": Fraction(1, 3)}),
            (1, 2, {"weight": -float(Fraction(1, 3))}),
            (2, 0, {"weight": 0.0}),
        ]
    )
    A_3 = nx.floyd_warshall_numpy(G_3, nodelist=[0, 1, 2])
    exp_3 = float(Fraction(1, 3) + Fraction(-float(Fraction(1, 3))))
    assert math.isclose(A_3[0, 2], exp_3, rel_tol=1e-14, abs_tol=0.0)


@pytest.mark.parametrize(
    "floyd_fn",
    [
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
    ],
)
def test_floyd_warshall_exact_decimal_no_28digit_truncation_and_huge_exp(floyd_fn):
    import decimal

    def _run(G):
        res = floyd_fn(G)
        if floyd_fn is nx.floyd_warshall:
            return None, res
        return res

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # Exact 31-digit integer Decimal (must not truncate to 28 digits)
        G_30 = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1E+30")}),
                (1, 2, {"weight": Decimal("10")}),
                (0, 3, {"weight": Decimal("1E+30")}),
                (3, 2, {"weight": Decimal("1")}),
            ]
        )
        pred_30, dist_30 = _run(G_30)
        assert dist_30[0][2] == Decimal("1000000000000000000000000000001")
        if pred_30 is not None:
            assert nx.reconstruct_path(0, 2, pred_30) == [0, 3, 2]

        # Exact terminating Decimal with denominator 2 (> 28 digits)
        G_half = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1E+30")}),
                (1, 2, {"weight": Decimal("0.5")}),
            ]
        )
        _, dist_half = _run(G_half)
        assert dist_half[0][2] == Decimal("1000000000000000000000000000000.5")

        # Huge-exponent Decimals (> _MAX_EXACT_DEC_EXP) without giant Fraction OOM
        for exp in (2000, 50000):
            big = Decimal(f"1E+{exp}")
            G_huge = nx.DiGraph(
                [
                    (0, 1, {"weight": big}),
                    (1, 2, {"weight": Decimal("1")}),
                    (2, 3, {"weight": -big}),
                ]
            )
            _, dist_huge = _run(G_huge)
            assert dist_huge[0][2] == Decimal("1" + "0" * (exp - 1) + "1")
            assert dist_huge[0][3] == Decimal("1")

        # Ultra-huge same-scale Decimal (would OOM/hang if converted to Fraction)
        G_ultra = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1E+10000000")}),
                (1, 2, {"weight": Decimal("2E+10000000")}),
            ]
        )
        _, dist_ultra = _run(G_ultra)
        assert dist_ultra[0][2] == Decimal("3E+10000000")

        # Preserve Suite #12 decimal_fraction_mix semantics
        G_mix = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1.5")}),
                (1, 2, {"weight": Fraction(1, 3)}),
            ]
        )
        _, dist_mix = _run(G_mix)
        assert isinstance(dist_mix[0][2], Decimal)
        assert dist_mix[0][2] == Decimal(11) / Decimal(6)


_ALL_DEC_TRAPS = (
    "FloatOperation",
    "Inexact",
    "Overflow",
    "Underflow",
    "Subnormal",
    "Rounded",
    "Clamped",
)


def test_floyd_warshall_huge_dec_frac_missed_negative_cycle():
    import decimal

    pytest.importorskip("numpy")

    # 3-node negative cycle: 1E+2000 + (-1/3) - 1E+2000 (default ctx & all traps ON)
    G_neg3 = nx.DiGraph()
    G_neg3.add_nodes_from([1, 2, 0])
    G_neg3.add_edge(0, 1, weight=Decimal("1E+2000"))
    G_neg3.add_edge(1, 2, weight=Fraction(-1, 3))
    G_neg3.add_edge(2, 0, weight=Decimal("-1E+2000"))
    for fn in (
        nx.floyd_warshall,
        nx.floyd_warshall_predecessor_and_distance,
        nx.floyd_warshall_tree,
        nx.floyd_warshall_numpy,
    ):
        with pytest.raises(nx.NetworkXUnbounded):
            fn(G_neg3)
    with decimal.localcontext() as ctx:
        for name in _ALL_DEC_TRAPS:
            ctx.traps[getattr(decimal, name)] = True
        for fn in (
            nx.floyd_warshall,
            nx.floyd_warshall_predecessor_and_distance,
            nx.floyd_warshall_tree,
            nx.floyd_warshall_numpy,
        ):
            with pytest.raises(nx.NetworkXUnbounded):
                fn(G_neg3)

    # Cross-part negative cycle: 1E+2000 + (-1E+2000 - 1/3) < 0
    G_neg_cross = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 0, {"weight": Fraction(-3 * 10**2000 - 1, 3)}),
        ]
    )
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall(G_neg_cross)
    with pytest.raises(nx.NetworkXUnbounded):
        nx.floyd_warshall_numpy(G_neg_cross)

    # Cross-part exact zero cycle: 1E+2000 + (-10**2000) == 0 (no false positive)
    G_zero_cross = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 0, {"weight": Fraction(-(10**2000), 1)}),
        ]
    )
    assert nx.floyd_warshall(G_zero_cross)[0][0] == 0
    assert nx.floyd_warshall_numpy(G_zero_cross, nodelist=[0, 1])[0, 0] == 0.0

    # 4-node negative cycle with Fraction(-1, 2)
    G_neg4 = nx.DiGraph()
    G_neg4.add_nodes_from([1, 2, 3, 0])
    G_neg4.add_edge(0, 1, weight=Decimal("1E+2000"))
    G_neg4.add_edge(1, 2, weight=Fraction(-1, 2))
    G_neg4.add_edge(2, 3, weight=Decimal("0"))
    G_neg4.add_edge(3, 0, weight=Decimal("-1E+2000"))
    for fn in (nx.floyd_warshall, nx.floyd_warshall_numpy):
        with pytest.raises(nx.NetworkXUnbounded):
            fn(G_neg4)


def test_floyd_warshall_huge_dec_frac_zero_cycle_no_false_positive():
    import decimal

    pytest.importorskip("numpy")

    G_zero = nx.DiGraph()
    G_zero.add_nodes_from([1, 2, 3, 4, 5, 0])
    G_zero.add_edge(0, 1, weight=Decimal("1E+2000"))
    G_zero.add_edge(1, 2, weight=Fraction(1, 3))
    G_zero.add_edge(2, 3, weight=Fraction(1, 3))
    G_zero.add_edge(3, 4, weight=Fraction(1, 3))
    G_zero.add_edge(4, 5, weight=Decimal("-1"))
    G_zero.add_edge(5, 0, weight=Decimal("-1E+2000"))
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        d_zero = nx.floyd_warshall(G_zero)
        assert d_zero[0][0] == 0
        assert d_zero[0][4] == Decimal("1" + "0" * 1999 + "1")
        assert d_zero[0][5] == Decimal("1E+2000")
        a_zero = nx.floyd_warshall_numpy(G_zero, nodelist=[0, 1, 2, 3, 4, 5])
        assert a_zero[0, 0] == 0.0


def test_floyd_warshall_huge_dec_frac_distance_cancellation_and_precision():
    import decimal

    pytest.importorskip("numpy")

    # Distance cancellation wipeout + full caller precision (28 and 50 digits)
    G_cancel_third = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 2, {"weight": Fraction(1, 3)}),
            (2, 3, {"weight": Decimal("-1E+2000")}),
            (3, 4, {"weight": Decimal("1")}),  # sets dec_min_lo=0 (was 17-digit bug)
        ]
    )
    for prec in (28, 50):
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            ctx.traps[decimal.FloatOperation] = True
            d_c = nx.floyd_warshall(G_cancel_third)
            assert d_c[0][3] == Decimal(1) / Decimal(3)
            assert len(d_c[0][3].as_tuple().digits) == prec
            assert d_c[0][4] == Decimal(4) / Decimal(3)
    a_c = nx.floyd_warshall_numpy(G_cancel_third, nodelist=[0, 1, 2, 3, 4])
    assert a_c[0, 3] == 1.0 / 3.0
    assert a_c[0, 4] == 4.0 / 3.0

    # Pure 3-edge cancellation without dec_min_lo=0 anchor
    G_cancel_pure = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 2, {"weight": Fraction(1, 3)}),
            (2, 3, {"weight": Decimal("-1E+2000")}),
        ]
    )
    assert nx.floyd_warshall(G_cancel_pure)[0][3] == Decimal(1) / Decimal(3)
    assert nx.floyd_warshall_numpy(G_cancel_pure, nodelist=[0, 1, 2, 3])[0, 3] == (
        1.0 / 3.0
    )

    # Direct huge Decimal + cancelling non-terminating huge Fraction
    G_cancel_cross = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 2, {"weight": Fraction(-3 * 10**2000 + 1, 3)}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert nx.floyd_warshall(G_cancel_cross)[0][2] == Decimal(1) / Decimal(3)
        assert nx.floyd_warshall_numpy(G_cancel_cross, nodelist=[0, 1, 2])[0, 2] == (
            1.0 / 3.0
        )


def test_floyd_warshall_huge_dec_frac_terminating_traps_and_narrow_emax():
    import decimal

    pytest.importorskip("numpy")

    # Terminating Fraction(1, 2) cancellation & exact digits with ALL traps ON
    G_cancel_half = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 2, {"weight": Fraction(1, 2)}),
            (2, 3, {"weight": Decimal("-1E+2000")}),
        ]
    )
    with decimal.localcontext() as ctx:
        for name in _ALL_DEC_TRAPS:
            ctx.traps[getattr(decimal, name)] = True
        d_h = nx.floyd_warshall(G_cancel_half)
        assert d_h[0][2] == Decimal("1" + "0" * 2000 + ".5")
        assert d_h[0][3] == Decimal("0.5")
        a_h = nx.floyd_warshall_numpy(G_cancel_half, nodelist=[0, 1, 2, 3])
        assert a_h[0, 3] == 0.5

    # Huge Fraction(10**3000, 1) and Fraction(10**3000, 3) under narrow Emax=500
    G_emax = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 2, {"weight": Fraction(10**3000, 1)}),
            (2, 3, {"weight": Decimal("-1E+2000")}),
            (3, 4, {"weight": Fraction(-(10**3000) + 7, 1)}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.Emax = 500
        ctx.Emin = -500
        for name in _ALL_DEC_TRAPS:
            ctx.traps[getattr(decimal, name)] = True
        d_e = nx.floyd_warshall(G_emax)
        assert d_e[0][2] == Decimal(10**3000 + 10**2000)
        assert d_e[0][3] == Decimal(10**3000)
        assert d_e[0][4] == Decimal(7)
        a_e = nx.floyd_warshall_numpy(G_emax, nodelist=[0, 1, 2, 3, 4])
        assert a_e[0, 4] == 7.0

    G_emax_nt = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 2, {"weight": Fraction(10**3000, 3)}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.Emax = 500
        ctx.Emin = -500
        ctx.traps[decimal.Overflow] = True
        ctx.traps[decimal.FloatOperation] = True
        d_ent = nx.floyd_warshall(G_emax_nt)
        assert d_ent[0][2] == Decimal("3.333333333333333333333333333E+2999")


def test_floyd_warshall_huge_dec_frac_ultra_scale_and_neg_inf():
    import decimal

    G_hi = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+10000000")}),
            (1, 2, {"weight": Fraction(1, 3)}),
            (6, 7, {"weight": Decimal("-Infinity")}),
            (7, 8, {"weight": Fraction(1, 2)}),
            (6, 9, {"weight": Decimal("1E+10000000")}),
            (9, 8, {"weight": Decimal("-Infinity")}),
        ]
    )
    G_lo = nx.DiGraph(
        [
            (3, 4, {"weight": Decimal("1E-10000000")}),
            (4, 5, {"weight": Fraction(1, 3)}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        d_hi = nx.floyd_warshall(G_hi)
        assert d_hi[0][2] == Decimal("1.000000000000000000000000000E+10000000")
        assert d_hi[6][8] == Decimal("-Infinity")
        d_lo = nx.floyd_warshall(G_lo)
        assert d_lo[3][5] == Decimal(1) / Decimal(3)


def test_floyd_warshall_numpy_small_signed_decimal_float_dag_typeerror():
    pytest.importorskip("numpy")
    G = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1.5")}),
            (1, 2, {"weight": -0.5}),
        ]
    )
    with pytest.raises(TypeError):
        nx.floyd_warshall_numpy(G, nodelist=[0, 1, 2])
    with pytest.raises(TypeError):
        nx.floyd_warshall(G)


def test_floyd_warshall_huge_decimal_zero_exponent_normalization():
    import decimal

    G = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1E+2000")}),
            (1, 2, {"weight": Decimal("0E-2000")}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        ctx.traps[decimal.Rounded] = True
        ctx.traps[decimal.Inexact] = True
        d = nx.floyd_warshall(G)
        assert d[1][2] == Decimal(0)
        assert d[1][2].as_tuple().exponent == 0
        assert d[0][2] == Decimal("1E+2000")
        assert d[0][2].as_tuple().exponent == 2000
