import math
import warnings
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx
from networkx.utils import pairwise


class TestAStar:
    @classmethod
    def setup_class(cls):
        edges = [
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
        cls.XG = nx.DiGraph()
        cls.XG.add_weighted_edges_from(edges)

    def test_multiple_optimal_paths(self):
        """Tests that A* algorithm finds any of multiple optimal paths"""
        heuristic_values = {"a": 1.35, "b": 1.18, "c": 0.67, "d": 0}

        def h(u, v):
            return heuristic_values[u]

        graph = nx.Graph()
        points = ["a", "b", "c", "d"]
        edges = [("a", "b", 0.18), ("a", "c", 0.68), ("b", "c", 0.50), ("c", "d", 0.67)]

        graph.add_nodes_from(points)
        graph.add_weighted_edges_from(edges)

        path1 = ["a", "c", "d"]
        path2 = ["a", "b", "c", "d"]
        assert nx.astar_path(graph, "a", "d", h) in (path1, path2)

    def test_astar_directed(self):
        assert nx.astar_path(self.XG, "s", "v") == ["s", "x", "u", "v"]
        assert nx.astar_path_length(self.XG, "s", "v") == 9

    def test_astar_directed_weight_function(self):
        def w1(u, v, d):
            return d["weight"]

        assert nx.astar_path(self.XG, "x", "u", weight=w1) == ["x", "u"]
        assert nx.astar_path_length(self.XG, "x", "u", weight=w1) == 3
        assert nx.astar_path(self.XG, "s", "v", weight=w1) == ["s", "x", "u", "v"]
        assert nx.astar_path_length(self.XG, "s", "v", weight=w1) == 9

        def w2(u, v, d):
            return None if (u, v) == ("x", "u") else d["weight"]

        assert nx.astar_path(self.XG, "x", "u", weight=w2) == ["x", "y", "s", "u"]
        assert nx.astar_path_length(self.XG, "x", "u", weight=w2) == 19
        assert nx.astar_path(self.XG, "s", "v", weight=w2) == ["s", "x", "v"]
        assert nx.astar_path_length(self.XG, "s", "v", weight=w2) == 10

        def w3(u, v, d):
            return d["weight"] + 10

        assert nx.astar_path(self.XG, "x", "u", weight=w3) == ["x", "u"]
        assert nx.astar_path_length(self.XG, "x", "u", weight=w3) == 13
        assert nx.astar_path(self.XG, "s", "v", weight=w3) == ["s", "x", "v"]
        assert nx.astar_path_length(self.XG, "s", "v", weight=w3) == 30

    def test_astar_multigraph(self):
        G = nx.MultiDiGraph(self.XG)
        G.add_weighted_edges_from((u, v, 1000) for (u, v) in list(G.edges()))
        assert nx.astar_path(G, "s", "v") == ["s", "x", "u", "v"]
        assert nx.astar_path_length(G, "s", "v") == 9

    def test_astar_undirected(self):
        GG = self.XG.to_undirected()
        # make sure we get lower weight
        # to_undirected might choose either edge with weight 2 or weight 3
        GG["u"]["x"]["weight"] = 2
        GG["y"]["v"]["weight"] = 2
        assert nx.astar_path(GG, "s", "v") == ["s", "x", "u", "v"]
        assert nx.astar_path_length(GG, "s", "v") == 8

    def test_astar_directed2(self):
        XG2 = nx.DiGraph()
        edges = [
            (1, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 3, 1),
            (1, 3, 50),
            (1, 2, 100),
            (2, 3, 100),
        ]
        XG2.add_weighted_edges_from(edges)
        assert nx.astar_path(XG2, 1, 3) == [1, 4, 5, 6, 3]

    def test_astar_undirected2(self):
        XG3 = nx.Graph()
        edges = [(0, 1, 2), (1, 2, 12), (2, 3, 1), (3, 4, 5), (4, 5, 1), (5, 0, 10)]
        XG3.add_weighted_edges_from(edges)
        assert nx.astar_path(XG3, 0, 3) == [0, 1, 2, 3]
        assert nx.astar_path_length(XG3, 0, 3) == 15

    def test_astar_undirected3(self):
        XG4 = nx.Graph()
        edges = [
            (0, 1, 2),
            (1, 2, 2),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
            (7, 0, 1),
        ]
        XG4.add_weighted_edges_from(edges)
        assert nx.astar_path(XG4, 0, 2) == [0, 1, 2]
        assert nx.astar_path_length(XG4, 0, 2) == 4

    """ Tests that A* finds correct path when multiple paths exist
        and the best one is not expanded first (GH issue #3464)
    """

    def test_astar_directed3(self):
        heuristic_values = {"n5": 36, "n2": 4, "n1": 0, "n0": 0}

        def h(u, v):
            return heuristic_values[u]

        edges = [("n5", "n1", 11), ("n5", "n2", 9), ("n2", "n1", 1), ("n1", "n0", 32)]
        graph = nx.DiGraph()
        graph.add_weighted_edges_from(edges)
        answer = ["n5", "n2", "n1", "n0"]
        assert nx.astar_path(graph, "n5", "n0", h) == answer

    """ Tests that parent is not wrongly overridden when a node
        is re-explored multiple times.
    """

    def test_astar_directed4(self):
        edges = [
            ("a", "b", 1),
            ("a", "c", 1),
            ("b", "d", 2),
            ("c", "d", 1),
            ("d", "e", 1),
        ]
        graph = nx.DiGraph()
        graph.add_weighted_edges_from(edges)
        assert nx.astar_path(graph, "a", "e") == ["a", "c", "d", "e"]

    # >>> MXG4=NX.MultiGraph(XG4)
    # >>> MXG4.add_edge(0,1,3)
    # >>> NX.dijkstra_path(MXG4,0,2)
    # [0, 1, 2]

    def test_astar_w1(self):
        G = nx.DiGraph()
        G.add_edges_from(
            [
                ("s", "u"),
                ("s", "x"),
                ("u", "v"),
                ("u", "x"),
                ("v", "y"),
                ("x", "u"),
                ("x", "w"),
                ("w", "v"),
                ("x", "y"),
                ("y", "s"),
                ("y", "v"),
            ]
        )
        assert nx.astar_path(G, "s", "v") == ["s", "u", "v"]
        assert nx.astar_path_length(G, "s", "v") == 2

    def test_astar_nopath(self):
        with pytest.raises(nx.NodeNotFound):
            nx.astar_path(self.XG, "s", "moon")

    def test_astar_cutoff(self):
        with pytest.raises(nx.NetworkXNoPath):
            # optimal path_length in XG is 9
            nx.astar_path(self.XG, "s", "v", cutoff=8.0)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(self.XG, "s", "v", cutoff=8.0)

    def test_astar_admissible_heuristic_with_cutoff(self):
        heuristic_values = {"s": 36, "y": 4, "x": 0, "u": 0, "v": 0}

        def h(u, v):
            return heuristic_values[u]

        assert nx.astar_path_length(self.XG, "s", "v") == 9
        assert nx.astar_path_length(self.XG, "s", "v", heuristic=h) == 9
        assert nx.astar_path_length(self.XG, "s", "v", heuristic=h, cutoff=12) == 9
        assert nx.astar_path_length(self.XG, "s", "v", heuristic=h, cutoff=9) == 9
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(self.XG, "s", "v", heuristic=h, cutoff=8)

    def test_astar_inadmissible_heuristic_with_cutoff(self):
        heuristic_values = {"s": 36, "y": 14, "x": 10, "u": 10, "v": 0}

        def h(u, v):
            return heuristic_values[u]

        # optimal path_length in XG is 9. This heuristic gives over-estimate.
        assert nx.astar_path_length(self.XG, "s", "v", heuristic=h) == 10
        assert nx.astar_path_length(self.XG, "s", "v", heuristic=h, cutoff=15) == 10
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(self.XG, "s", "v", heuristic=h, cutoff=9)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(self.XG, "s", "v", heuristic=h, cutoff=12)

    def test_astar_cutoff2(self):
        assert nx.astar_path(self.XG, "s", "v", cutoff=10.0) == ["s", "x", "u", "v"]
        assert nx.astar_path_length(self.XG, "s", "v") == 9

    def test_cycle(self):
        C = nx.cycle_graph(7)
        assert nx.astar_path(C, 0, 3) == [0, 1, 2, 3]
        assert nx.dijkstra_path(C, 0, 4) == [0, 6, 5, 4]

    def test_unorderable_nodes(self):
        """Tests that A* accommodates nodes that are not orderable.

        For more information, see issue #554.

        """
        # Create the cycle graph on four nodes, with nodes represented
        # as (unorderable) Python objects.
        nodes = [object() for n in range(4)]
        G = nx.Graph()
        G.add_edges_from(pairwise(nodes, cyclic=True))
        path = nx.astar_path(G, nodes[0], nodes[2])
        assert len(path) == 3

    def test_astar_NetworkXNoPath(self):
        """Tests that exception is raised when there exists no
        path between source and target"""
        G = nx.gnp_random_graph(10, 0.2, seed=10)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G, 4, 9)

    def test_astar_NodeNotFound(self):
        """Tests that exception is raised when either
        source or target is not in graph"""
        G = nx.gnp_random_graph(10, 0.2, seed=10)
        with pytest.raises(nx.NodeNotFound):
            nx.astar_path_length(G, 11, 9)

    def test_astar_cutoff_zero(self):
        G = nx.DiGraph([(0, 1, {"weight": 1}), (0, 2, {"weight": 0})])
        assert nx.astar_path(G, 0, 2, cutoff=0) == [0, 2]
        assert nx.astar_path_length(G, 0, 2, cutoff=0) == 0
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G, 0, 1, cutoff=0)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(G, 0, 1, cutoff=0)

    def test_astar_cutoff_source_equals_target_and_negative(self):
        G = nx.DiGraph([(0, 1, {"weight": 1})])
        assert nx.astar_path(G, 0, 0, cutoff=0) == [0]
        assert nx.astar_path_length(G, 0, 0, cutoff=0) == 0
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G, 0, 0, cutoff=-1)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(G, 0, 0, cutoff=-1)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G, 0, 0, heuristic=lambda u, v: 5, cutoff=2)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(G, 0, 0, heuristic=lambda u, v: 5, cutoff=2)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G, 0, 1, cutoff=float("nan"))
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G, 0, 1, cutoff=Decimal("sNaN"))

    def test_astar_negative_weight_raises(self):
        # Acyclic single-edge graph with default string weight
        G = nx.DiGraph([(0, 1, {"weight": -1})])
        with pytest.raises(ValueError, match="Negative edge weight"):
            nx.astar_path(G, 0, 1)
        with pytest.raises(ValueError, match="Negative edge weight"):
            nx.astar_path_length(G, 0, 1)

        # Negative cycle with call-counter guard so unpatched code cannot hang
        C = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": -1}),
                (2, 1, {"weight": -1}),
            ]
        )
        C.add_node(3)
        calls = 0

        def guarded_weight(u, v, d):
            nonlocal calls
            calls += 1
            if calls > 200:
                raise RuntimeError("did not terminate")
            return d["weight"]

        with pytest.raises(ValueError, match="Negative edge weight"):
            nx.astar_path(C, 0, 3, weight=guarded_weight)

    def test_astar_nan_weight_skipped_and_terminates(self):
        # Acyclic graphs with default string weight (float NaN, Decimal NaN, sNaN)
        for nan_val in (float("nan"), Decimal("NaN"), Decimal("sNaN")):
            one = Decimal("1") if isinstance(nan_val, Decimal) else 1
            two = Decimal("2") if isinstance(nan_val, Decimal) else 2
            G = nx.DiGraph(
                [
                    (0, 1, {"weight": nan_val}),
                    (0, 2, {"weight": one}),
                    (2, 1, {"weight": two}),
                ]
            )
            assert nx.astar_path(G, 0, 1) == [0, 2, 1]
            assert nx.astar_path_length(G, 0, 1) == 3

            G_only = nx.DiGraph([(0, 1, {"weight": nan_val})])
            with pytest.raises(nx.NetworkXNoPath):
                nx.astar_path(G_only, 0, 1)

        # NaN cycle with call-counter guard so unpatched code cannot hang
        C = nx.DiGraph(
            [
                (0, 1, {"weight": float("nan")}),
                (1, 2, {"weight": float("nan")}),
                (2, 1, {"weight": float("nan")}),
            ]
        )
        C.add_node(3)
        calls = 0

        def guarded_weight(u, v, d):
            nonlocal calls
            calls += 1
            if calls > 200:
                raise RuntimeError("did not terminate")
            return d["weight"]

        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(C, 0, 3, weight=guarded_weight)

        # NaN heuristic must raise ValueError
        G_h = nx.DiGraph([(0, 1, {"weight": 1})])
        for nan_val in (float("nan"), Decimal("NaN"), Decimal("sNaN")):
            with pytest.raises(ValueError, match="Heuristic"):
                nx.astar_path(G_h, 0, 1, heuristic=lambda u, v, val=nan_val: val)

    def test_astar_multigraph_special_weights(self):
        for special in (None, float("nan"), Decimal("sNaN")):
            G = nx.MultiDiGraph()
            five = Decimal("5") if isinstance(special, Decimal) else 5
            G.add_edge(0, 1, weight=special)
            G.add_edge(0, 1, weight=five)
            assert nx.astar_path(G, 0, 1) == [0, 1]
            assert nx.astar_path_length(G, 0, 1) == five

        G_hidden = nx.MultiDiGraph()
        G_hidden.add_edge(0, 1, weight=None)
        G_hidden.add_edge(0, 1, weight=float("nan"))
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G_hidden, 0, 1)

    def test_astar_inf_minus_inf_heuristic(self):
        for pos_inf, neg_inf, one, zero in (
            (float("inf"), float("-inf"), 1, 0),
            (Decimal("Infinity"), Decimal("-Infinity"), Decimal("1"), Decimal("0")),
        ):
            G = nx.DiGraph()
            G.add_edge(0, 1, weight=pos_inf)
            G.add_edge(1, 2, weight=one)

            def heuristic(u, v, neg=neg_inf, z=zero):
                return neg if u == 1 else z

            with pytest.raises(ValueError, match="Heuristic value cannot be NaN"):
                nx.astar_path(G, 0, 2, heuristic=heuristic)

    def test_astar_numpy_narrow_scalar_weights_and_heuristics(self):
        np = pytest.importorskip("numpy")

        # uint8 wraparound: 200 + 200 wraps to 144 < 300 if not unwrapped
        G1 = nx.DiGraph(
            [
                (0, 1, {"weight": np.uint8(200)}),
                (1, 2, {"weight": np.uint8(200)}),
                (0, 2, {"weight": 300}),
            ]
        )
        assert nx.astar_path(G1, 0, 2) == [0, 2]
        assert nx.astar_path_length(G1, 0, 2) == 300

        G1_chain = nx.DiGraph(
            [
                (0, 1, {"weight": np.uint8(200)}),
                (1, 2, {"weight": np.uint8(200)}),
            ]
        )
        assert nx.astar_path(G1_chain, 0, 2) == [0, 1, 2]
        len_u8 = nx.astar_path_length(G1_chain, 0, 2)
        assert len_u8 == 400
        assert type(len_u8) is int

        # int8 wraparound: 100 + 100 wraps to -56 < 120 if not unwrapped
        G2 = nx.DiGraph(
            [
                (0, 1, {"weight": np.int8(100)}),
                (1, 2, {"weight": np.int8(100)}),
                (0, 2, {"weight": np.int8(120)}),
            ]
        )
        assert nx.astar_path(G2, 0, 2) == [0, 2]
        len_i8 = nx.astar_path_length(G2, 0, 2)
        assert len_i8 == 120
        assert type(len_i8) is int

        G2_chain = nx.DiGraph(
            [
                (0, 1, {"weight": np.int8(100)}),
                (1, 2, {"weight": np.int8(100)}),
            ]
        )
        assert nx.astar_path_length(G2_chain, 0, 2) == 200

        # float16 overflow: 40000 + 40000 overflows float16 to inf if not unwrapped
        G_f16 = nx.DiGraph(
            [
                (0, 1, {"weight": np.float16(40000)}),
                (1, 2, {"weight": np.float16(40000)}),
                (0, 2, {"weight": np.float32(90000)}),
            ]
        )
        assert nx.astar_path(G_f16, 0, 2) == [0, 1, 2]
        len_f16 = nx.astar_path_length(G_f16, 0, 2)
        assert len_f16 == 80000.0
        assert type(len_f16) is float

        # uint8 heuristic wraparound: g(1) + h(1) = 200 + 100 = 300 > 205
        G3 = nx.DiGraph(
            [
                (0, 1, {"weight": np.uint8(200)}),
                (1, 2, {"weight": np.uint8(2)}),
            ]
        )

        def h_u8(u, v):
            return np.uint8(100) if u == 1 else np.uint8(0)

        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G3, 0, 2, heuristic=h_u8, cutoff=205)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(G3, 0, 2, heuristic=h_u8, cutoff=205)

        # numpy scalar cutoff on source == target and NaN cutoff
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(
                G3, 0, 0, heuristic=lambda u, v: np.uint8(10), cutoff=np.uint8(5)
            )
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G3, 0, 1, cutoff=np.float64("nan"))

    def test_astar_float64_overflow_exact_path(self):
        # 1.1e308 + 1.1e308 == 2.2e308 > 1.2e308 + 0.8e308 == 2.0e308,
        # but both overflow float64 to inf.
        G4 = nx.DiGraph(
            [
                (0, 3, {"weight": 1.1e308}),
                (3, 2, {"weight": 1.1e308}),
                (0, 1, {"weight": 1.2e308}),
                (1, 2, {"weight": 0.8e308}),
            ]
        )
        assert nx.astar_path(G4, 0, 2) == [0, 1, 2]
        assert nx.astar_path_length(G4, 0, 2) == math.inf

        # Finite overflowing path beats explicit +inf edge
        G4_inf = G4.copy()
        G4_inf.add_edge(0, 2, weight=math.inf)
        assert nx.astar_path(G4_inf, 0, 2) == [0, 1, 2]

        # Heuristic causing ncost + h overflow and cutoff comparisons
        def h(u, v):
            return {3: 1.1e308, 1: 0.8e308}.get(u, 0.0)

        assert nx.astar_path(G4, 0, 2, heuristic=h) == [0, 1, 2]
        assert nx.astar_path(G4, 0, 2, heuristic=h, cutoff=math.inf) == [0, 1, 2]
        assert nx.astar_path(G4, 0, 2, heuristic=h, cutoff=21 * 10**307) == [0, 1, 2]
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G4, 0, 2, heuristic=h, cutoff=1.7e308)

        # Exact Decimal and Fraction weights stay intact
        G_dec = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1.5")}),
                (1, 2, {"weight": Decimal("2.5")}),
            ]
        )
        dec_len = nx.astar_path_length(G_dec, 0, 2)
        assert isinstance(dec_len, Decimal) and dec_len == Decimal("4.0")

        G_frac = nx.DiGraph(
            [
                (0, 1, {"weight": Fraction(1, 3)}),
                (1, 2, {"weight": Fraction(2, 3)}),
            ]
        )
        frac_len = nx.astar_path_length(G_frac, 0, 2)
        assert isinstance(frac_len, Fraction) and frac_len == Fraction(1, 1)

    def test_astar_huge_int_and_fraction_mixed_float_overflow(self):
        huge_int = 10**400
        huge_frac = Fraction(10**400, 1)

        for w1, w2 in (
            (huge_int, 1.0),
            (1.0, huge_int),
            (huge_frac, 1.0),
            (1.0, huge_frac),
        ):
            G = nx.DiGraph([(0, 1, {"weight": w1}), (1, 2, {"weight": w2})])
            assert nx.astar_path(G, 0, 2) == [0, 1, 2]
            length = nx.astar_path_length(G, 0, 2)
            assert length == math.inf
            assert type(length) is float

        # Exact comparison between two overflowing mixed int/float paths
        G_cmp = nx.DiGraph(
            [
                (0, 1, {"weight": huge_int}),
                (1, 2, {"weight": 2.0}),
                (0, 3, {"weight": huge_int}),
                (3, 2, {"weight": 1.0}),
            ]
        )
        assert nx.astar_path(G_cmp, 0, 2) == [0, 3, 2]
        assert nx.astar_path_length(G_cmp, 0, 2) == math.inf

        # Pure huge int and pure huge Fraction preserve exact types without OverflowError
        G_int = nx.DiGraph([(0, 1, {"weight": huge_int}), (1, 2, {"weight": 1})])
        int_len = nx.astar_path_length(G_int, 0, 2)
        assert type(int_len) is int and int_len == huge_int + 1

        G_frac = nx.DiGraph(
            [(0, 1, {"weight": huge_frac}), (1, 2, {"weight": Fraction(1, 2)})]
        )
        frac_len = nx.astar_path_length(G_frac, 0, 2)
        assert isinstance(frac_len, Fraction) and frac_len == huge_frac + Fraction(1, 2)

    @pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph])
    def test_astar_multigraph_mixed_narrow_numpy_and_python_weights(self, graph_cls):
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
                assert nx.astar_path_length(G, 0, 1) == expected

            # Verify astar_path picks the strictly shorter parallel edge over a detour
            for ws in (
                (np.float32(1.0), 0.99999999),
                (0.99999999, np.float32(1.0)),
                (1.00000001, np.float32(1.0)),
            ):
                G_det = graph_cls()
                for w in ws:
                    G_det.add_edge(0, 2, weight=w)
                G_det.add_edge(0, 1, weight=0.5)
                G_det.add_edge(1, 2, weight=0.500000005)
                assert nx.astar_path(G_det, 0, 2) == [0, 2]

            # float16 vs out-of-range int must not emit RuntimeWarning
            for ws in ((np.float16(1.5), 70000), (70000, np.float16(1.5))):
                G_f16 = graph_cls()
                for w in ws:
                    G_f16.add_edge(0, 1, weight=w)
                assert nx.astar_path(G_f16, 0, 1) == [0, 1]
                assert nx.astar_path_length(G_f16, 0, 1) == 1.5

            # float32 vs huge Python int must not raise OverflowError
            for ws in ((np.float32(1.0), 10**400), (10**400, np.float32(1.0))):
                G_huge = graph_cls()
                for w in ws:
                    G_huge.add_edge(0, 1, weight=w)
                assert nx.astar_path(G_huge, 0, 1) == [0, 1]
                assert nx.astar_path_length(G_huge, 0, 1) == 1.0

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
                res = nx.astar_path_length(G_int, 0, 2)
                assert type(res) is int and res == expected_sum

            # 0-d object None and NumPy NaN parallel edges are skipped cleanly
            G_skip = graph_cls()
            G_skip.add_edge(0, 1, weight=np.array(None, dtype=object))
            G_skip.add_edge(0, 1, weight=np.float32("nan"))
            G_skip.add_edge(0, 1, weight=np.float32(2.5))
            assert nx.astar_path_length(G_skip, 0, 1) == 2.5

            # Decimal and Fraction parallel weights remain exact and untouched
            G_dec = graph_cls()
            G_dec.add_edge(0, 1, weight=Decimal("1.50"))
            G_dec.add_edge(0, 1, weight=Decimal("1.25"))
            d_dec = nx.astar_path_length(G_dec, 0, 1)
            assert isinstance(d_dec, Decimal) and d_dec == Decimal("1.25")

            G_frac = graph_cls()
            G_frac.add_edge(0, 1, weight=Fraction(1, 2))
            G_frac.add_edge(0, 1, weight=Fraction(1, 3))
            d_frac = nx.astar_path_length(G_frac, 0, 1)
            assert isinstance(d_frac, Fraction) and d_frac == Fraction(1, 3)
