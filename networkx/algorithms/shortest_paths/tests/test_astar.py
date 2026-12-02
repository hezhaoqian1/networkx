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

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("weight_mode", ["attr", "callable"])
    def test_astar_absorption_cutoff_bypass_and_decimal_overflow(
        self, graph_cls, weight_mode
    ):
        import decimal
        from time import perf_counter

        def _w(G):
            if weight_mode == "attr":
                return "weight"
            if G.is_multigraph():
                return lambda u, v, d: min(a["weight"] for a in d.values())
            return lambda u, v, d: d["weight"]

        big_f = float(2**53)

        # 1. Float64 suboptimal path reversal: 2**53 + 4*0.5 vs 2**53 + 1.5
        G_flt = graph_cls()
        G_flt.add_edge(0, 1, weight=big_f)
        G_flt.add_edge(1, 2, weight=0.5)
        G_flt.add_edge(2, 3, weight=0.5)
        G_flt.add_edge(3, 4, weight=0.5)
        G_flt.add_edge(4, 5, weight=0.5)
        G_flt.add_edge(0, 6, weight=big_f)
        G_flt.add_edge(6, 5, weight=1.5)
        if G_flt.is_multigraph():
            G_flt.add_edge(6, 5, weight=3.0)
        assert nx.astar_path(G_flt, 0, 5, weight=_w(G_flt)) == [0, 6, 5]

        # Float64 path length must not lose absorbed edge weights
        G_chain = graph_cls()
        G_chain.add_edge(0, 1, weight=big_f)
        G_chain.add_edge(1, 2, weight=1.0)
        G_chain.add_edge(2, 3, weight=1.0)
        G_chain.add_edge(3, 4, weight=1.0)
        G_chain.add_edge(4, 5, weight=1.0)
        chain_len = nx.astar_path_length(G_chain, 0, 5, weight=_w(G_chain))
        assert type(chain_len) is float and chain_len == big_f + 4.0

        # 2. Float64 cutoff bypass: 1e20 + 1.0 > cutoff=1e20
        G_cut = graph_cls()
        G_cut.add_edge(0, 1, weight=1e20)
        G_cut.add_edge(1, 2, weight=1.0)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G_cut, 0, 2, weight=_w(G_cut), cutoff=1e20)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path_length(G_cut, 0, 2, weight=_w(G_cut), cutoff=1e20)

        # Heuristic fcost absorption cutoff bypass: ncost=1e20, h(1)=1.0, cutoff=1e20
        G_hcut = graph_cls()
        G_hcut.add_edge(0, 1, weight=1e20)
        G_hcut.add_edge(1, 2, weight=0.0)
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(
                G_hcut,
                0,
                2,
                heuristic=lambda u, v: 1.0 if u == 1 else 0.0,
                weight=_w(G_hcut),
                cutoff=1e20,
            )

        # 3. Decimal suboptimal path reversal, length loss, and cutoff bypass
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            G_dec = graph_cls()
            G_dec.add_edge(0, 1, weight=Decimal("1e27"))
            G_dec.add_edge(1, 2, weight=Decimal("0.4"))
            G_dec.add_edge(2, 3, weight=Decimal("0.4"))
            G_dec.add_edge(3, 4, weight=Decimal("0.4"))
            G_dec.add_edge(0, 5, weight=Decimal("1e27"))
            G_dec.add_edge(5, 4, weight=Decimal("0.6"))
            assert nx.astar_path(G_dec, 0, 4, weight=_w(G_dec)) == [0, 5, 4]
            d_len = nx.astar_path_length(G_dec, 0, 4, weight=_w(G_dec))
            assert isinstance(d_len, Decimal)
            assert d_len == Decimal("1000000000000000000000000000.6")

            G_dec_chain = graph_cls()
            G_dec_chain.add_edge(0, 1, weight=Decimal("1e27"))
            G_dec_chain.add_edge(1, 2, weight=Decimal("0.4"))
            G_dec_chain.add_edge(2, 3, weight=Decimal("0.4"))
            G_dec_chain.add_edge(3, 4, weight=Decimal("0.4"))
            chain_d_len = nx.astar_path_length(
                G_dec_chain, 0, 4, weight=_w(G_dec_chain)
            )
            assert isinstance(chain_d_len, Decimal)
            assert chain_d_len == Decimal("1000000000000000000000000001.2")
            with pytest.raises(nx.NetworkXNoPath):
                nx.astar_path(
                    G_dec_chain, 0, 4, weight=_w(G_dec_chain), cutoff=Decimal("1e27")
                )

            # 4. decimal.Overflow on huge Decimal exponents (trapped and untrapped)
            for trap_ovf in (True, False):
                with decimal.localcontext() as ovf_ctx:
                    ovf_ctx.traps[decimal.FloatOperation] = True
                    ovf_ctx.traps[decimal.Overflow] = trap_ovf

                    G_ovf = graph_cls()
                    G_ovf.add_edge(0, 1, weight=Decimal("6e999999"))
                    G_ovf.add_edge(1, 2, weight=Decimal("6e999999"))
                    G_ovf.add_edge(0, 3, weight=Decimal("7e999999"))
                    G_ovf.add_edge(3, 2, weight=Decimal("6e999999"))
                    G_ovf.add_node(99)  # disconnected

                    t0 = perf_counter()
                    assert nx.astar_path(G_ovf, 0, 2, weight=_w(G_ovf)) == [0, 1, 2]
                    ovf_len = nx.astar_path_length(G_ovf, 0, 2, weight=_w(G_ovf))
                    assert perf_counter() - t0 < 1.0
                    assert isinstance(ovf_len, Decimal)
                    assert ovf_len == Decimal("1.2E+1000000")
                    assert nx.astar_path(
                        G_ovf, 0, 2, weight=_w(G_ovf), cutoff=Decimal("1.25e1000000")
                    ) == [0, 1, 2]
                    with pytest.raises(nx.NetworkXNoPath):
                        nx.astar_path(
                            G_ovf, 0, 2, weight=_w(G_ovf), cutoff=Decimal("1.1e1000000")
                        )
                    with pytest.raises(nx.NetworkXNoPath):
                        nx.astar_path(G_ovf, 0, 99, weight=_w(G_ovf))

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_astar_decimal_float_operation_trap_with_float_cutoff(self, graph_cls):
        import decimal

        G_dec = graph_cls()
        G_dec.add_edge(0, 1, weight=Decimal("1.5"))
        G_dec.add_edge(1, 2, weight=Decimal("2.5"))
        G_dec.add_edge(0, 0, weight=Decimal("0.5"))  # self-loop

        G_flt = graph_cls()
        G_flt.add_edge(0, 1, weight=1.5)
        G_flt.add_edge(1, 2, weight=2.5)

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            # Decimal weights + float("inf") and finite float cutoffs
            assert nx.astar_path(G_dec, 0, 2, cutoff=float("inf")) == [0, 1, 2]
            assert nx.astar_path_length(G_dec, 0, 2, cutoff=float("inf")) == Decimal(
                "4.0"
            )
            assert nx.astar_path(G_dec, 0, 2, cutoff=4.0) == [0, 1, 2]
            with pytest.raises(nx.NetworkXNoPath):
                nx.astar_path(G_dec, 0, 2, cutoff=3.5)

            # source == target with Decimal heuristic and float cutoff
            assert nx.astar_path(
                G_dec, 0, 0, heuristic=lambda u, v: Decimal("0"), cutoff=float("inf")
            ) == [0]
            with pytest.raises(nx.NetworkXNoPath):
                nx.astar_path(
                    G_dec, 0, 0, heuristic=lambda u, v: Decimal("5"), cutoff=2.0
                )

            # float weights / heuristic + Decimal cutoff
            assert nx.astar_path(G_flt, 0, 2, cutoff=Decimal("4.0")) == [0, 1, 2]
            with pytest.raises(nx.NetworkXNoPath):
                nx.astar_path(G_flt, 0, 2, cutoff=Decimal("3.5"))
            with pytest.raises(nx.NetworkXNoPath):
                nx.astar_path(
                    G_flt, 0, 0, heuristic=lambda u, v: 5.0, cutoff=Decimal("2")
                )

            # Huge Decimal weights + float("inf") and finite float cutoff
            G_huge = graph_cls()
            G_huge.add_edge(0, 1, weight=Decimal("6e999999"))
            G_huge.add_edge(1, 2, weight=Decimal("6e999999"))
            assert nx.astar_path(G_huge, 0, 2, cutoff=float("inf")) == [0, 1, 2]
            with pytest.raises(nx.NetworkXNoPath):
                nx.astar_path(G_huge, 0, 2, cutoff=1e308)

    def test_astar_ordinary_floats_avoid_fallback_and_cutoff_parity(self, monkeypatch):
        import random

        import networkx.algorithms.shortest_paths.astar as astar_mod

        fallback_calls = 0
        orig_exact = astar_mod._astar_path_exact
        orig_dec = astar_mod._astar_path_decimal

        def spy_exact(*args, **kwargs):
            nonlocal fallback_calls
            fallback_calls += 1
            return orig_exact(*args, **kwargs)

        def spy_dec(*args, **kwargs):
            nonlocal fallback_calls
            fallback_calls += 1
            return orig_dec(*args, **kwargs)

        monkeypatch.setattr(astar_mod, "_astar_path_exact", spy_exact)
        monkeypatch.setattr(astar_mod, "_astar_path_decimal", spy_dec)

        # Ordinary 10x10 Euclidean float grid must never trigger exact fallback
        rng = random.Random(42)
        GG = nx.grid_graph([10, 10])
        for u, v in GG.edges():
            GG[u][v]["weight"] = rng.uniform(1.0, 10.0)

        def h(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        p_h = nx.astar_path(GG, (0, 0), (9, 9), heuristic=h)
        p_0 = nx.astar_path(GG, (0, 0), (9, 9), heuristic=None)
        assert p_h[0] == (0, 0) and p_h[-1] == (9, 9)
        assert p_0[0] == (0, 0) and p_0[-1] == (9, 9)

        # astar_path(..., cutoff=astar_path_length(...)) must succeed on 0.3 + 0.6
        for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            G03 = graph_cls([(0, 1, {"weight": 0.3}), (1, 2, {"weight": 0.6})])
            L = nx.astar_path_length(G03, 0, 2)
            assert L == 0.3 + 0.6
            assert nx.astar_path(G03, 0, 2, cutoff=L) == [0, 1, 2]
            assert nx.astar_path_length(G03, 0, 2, cutoff=L) == L

        assert fallback_calls == 0

    def test_astar_callable_weight_and_heuristic_single_evaluation_contract(self):
        from collections import Counter

        # 1. Docstring grid_graph([3, 3]) example: baseline call counts (9 h, 17 w)
        G3 = nx.grid_graph(dim=[3, 3])
        nx.set_edge_attributes(G3, {e: e[1][0] * 2 for e in G3.edges()}, "cost")
        h_counts = Counter()
        w_counts = Counter()

        def dist(a, b):
            h_counts[a] += 1
            return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

        def cost_fn(u, v, d):
            w_counts[(u, v)] += 1
            return d["cost"]

        path3 = nx.astar_path(G3, (0, 0), (2, 2), heuristic=dist, weight=cost_fn)
        assert path3 == [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]
        assert sum(h_counts.values()) == 9
        assert sum(w_counts.values()) == 17
        assert max(h_counts.values()) == 1
        assert max(w_counts.values()) == 1

        # 2. Exact Fraction fallback mid-search must not re-invoke heuristic or weight
        big_f = float(2**53)
        G_mid = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": big_f}),
                (2, 3, {"weight": 0.5}),
                (3, 4, {"weight": 0.5}),
                (0, 5, {"weight": 1.0}),
                (5, 6, {"weight": big_f}),
                (6, 4, {"weight": 0.75}),
                (0, 7, {"weight": 2.0}),  # pruned by cutoff before fallback
            ]
        )
        h_mid = Counter()
        w_mid = Counter()

        def h_mid_fn(u, v):
            h_mid[u] += 1
            return 1e30 if u == 7 else 0.0

        def w_mid_fn(u, v, d):
            w_mid[(u, v)] += 1
            return d["weight"]

        p_mid = nx.astar_path(
            G_mid, 0, 4, heuristic=h_mid_fn, weight=w_mid_fn, cutoff=1e20
        )
        assert p_mid == [0, 5, 6, 4]
        assert max(h_mid.values()) == 1
        assert max(w_mid.values()) == 1

        # 3. Huge Decimal precision-doubling restarts must not re-invoke weight/heuristic
        G_dec = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("6e999999")}),
                (1, 2, {"weight": Decimal("6e999999")}),
                (2, 3, {"weight": Decimal("1e999900")}),
                (3, 4, {"weight": Decimal("1e999700")}),
                (4, 5, {"weight": Decimal("1e999400")}),
            ]
        )
        h_dec = Counter()
        w_dec = Counter()

        def h_dec_fn(u, v):
            h_dec[u] += 1
            return Decimal("0")

        def w_dec_fn(u, v, d):
            w_dec[(u, v)] += 1
            return d["weight"]

        assert nx.astar_path(G_dec, 0, 5, heuristic=h_dec_fn, weight=w_dec_fn) == [
            0,
            1,
            2,
            3,
            4,
            5,
        ]
        assert sum(w_dec.values()) == 5 and max(w_dec.values()) == 1
        assert sum(h_dec.values()) == 5 and max(h_dec.values()) == 1

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    @pytest.mark.parametrize("use_heuristic", [False, True])
    def test_astar_three_edge_float_sum_cutoff_and_dijkstra_parity(
        self, graph_cls, use_heuristic
    ):
        G = graph_cls(
            [
                (0, 1, {"weight": 0.1}),
                (1, 2, {"weight": 0.2}),
                (2, 3, {"weight": 0.3}),
            ]
        )
        if G.is_multigraph():
            G.add_edge(1, 2, weight=10.0)

        h = (lambda u, v: 0.1 * (v - u)) if use_heuristic else None
        expected_len = (0.1 + 0.2) + 0.3

        L = nx.astar_path_length(G, 0, 3, heuristic=h)
        assert L == expected_len
        assert L == nx.dijkstra_path_length(G, 0, 3)
        assert nx.astar_path(G, 0, 3, heuristic=h, cutoff=L) == [0, 1, 2, 3]
        assert nx.astar_path_length(G, 0, 3, heuristic=h, cutoff=L) == L
        with pytest.raises(nx.NetworkXNoPath):
            nx.astar_path(G, 0, 3, heuristic=h, cutoff=math.nextafter(L, 0.0))

    @pytest.mark.parametrize("use_heuristic", [False, True])
    def test_astar_random_8x8_grids_cutoff_and_dijkstra_parity(self, use_heuristic):
        import random

        h = (
            (lambda a, b: 0.1 * (abs(a[0] - b[0]) + abs(a[1] - b[1])))
            if use_heuristic
            else None
        )
        cutoff_fails = 0
        dijkstra_mismatches = 0

        for seed in range(50):
            rng = random.Random(seed)
            G = nx.grid_graph([8, 8])
            for u, v in G.edges():
                G[u][v]["weight"] = rng.uniform(0.1, 10.0)

            L = nx.astar_path_length(G, (0, 0), (7, 7), heuristic=h)
            L_dijk = nx.dijkstra_path_length(G, (0, 0), (7, 7))
            if L != L_dijk:
                dijkstra_mismatches += 1
            try:
                p_cut = nx.astar_path(G, (0, 0), (7, 7), heuristic=h, cutoff=L)
                L_cut = nx.astar_path_length(G, (0, 0), (7, 7), heuristic=h, cutoff=L)
                if p_cut[0] != (0, 0) or p_cut[-1] != (7, 7) or L_cut != L:
                    cutoff_fails += 1
            except nx.NetworkXNoPath:
                cutoff_fails += 1

        assert cutoff_fails == 0, f"{cutoff_fails}/50 cutoff=L failures"
        assert dijkstra_mismatches == 0, (
            f"{dijkstra_mismatches}/50 dijkstra_path_length mismatches"
        )

    def test_astar_sum_path_weights_edge_cases(self):
        from networkx.algorithms.shortest_paths.astar import _sum_path_weights

        # Empty path and single-edge paths
        assert _sum_path_weights([]) == 0
        assert type(_sum_path_weights([])) is int
        G_empty = nx.DiGraph([(0, 1, {"weight": 0.1})])
        empty_len = nx.astar_path_length(G_empty, 0, 0)
        assert empty_len == 0 and type(empty_len) is int

        for w, expected_type in (
            (0.0, float),
            (0.1, float),
            (1e308, float),
            (math.inf, float),
            (5, int),
        ):
            G_single = nx.DiGraph([(0, 1, {"weight": w})])
            single_len = nx.astar_path_length(G_single, 0, 1)
            assert single_len == w and type(single_len) is expected_type

        # Zero weights and +/-inf weights
        assert _sum_path_weights([0.0, 0.0]) == 0.0
        assert _sum_path_weights([0.0, 0.1, 0.2, 0.3]) == (0.1 + 0.2) + 0.3
        assert _sum_path_weights([math.inf, 1.0]) == math.inf
        assert _sum_path_weights([1.0, math.inf]) == math.inf
        assert _sum_path_weights([0.0, math.inf]) == math.inf
        assert _sum_path_weights([-math.inf, 1.0]) == -math.inf
        assert _sum_path_weights([10**400, math.inf]) == math.inf

        # Absorption and overflow fallback still active
        assert _sum_path_weights([1e16, 1.0]) == 1e16
        assert _sum_path_weights([1e16, 1.0, 1.0]) == 10000000000000002.0
        assert _sum_path_weights([1e18, 50.0, 50.0, 50.0]) == math.fsum(
            [1e18, 50.0, 50.0, 50.0]
        )
        assert _sum_path_weights([1e308, 1e308]) == math.inf
        assert _sum_path_weights([10**400, 0.0]) == math.inf

        # Mixed int + float near 2**53 boundary
        for weights, expected in (
            ([2**53 + 1, 0.5, 0.5], float(2**53 + 2)),
            ([0.5, 0.5, 2**53 + 1], float(2**53 + 2)),
            ([2**52, 2**52, 1, 0.5, 0.5], float(2**53 + 2)),
            ([2**53, 1, 1.0], float(2**53 + 2)),
            ([2**53 + 1, 0.0], float(2**53)),
        ):
            G = nx.DiGraph([(i, i + 1, {"weight": w}) for i, w in enumerate(weights)])
            res = nx.astar_path_length(G, 0, len(weights))
            assert type(res) is float and res == expected
