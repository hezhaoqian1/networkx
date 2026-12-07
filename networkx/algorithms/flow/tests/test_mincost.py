import bz2
import decimal
import importlib.resources
import pickle
from decimal import Decimal

import pytest

import networkx as nx


class TestMinCostFlow:
    def test_simple_digraph(self):
        G = nx.DiGraph()
        G.add_node("a", demand=-5)
        G.add_node("d", demand=5)
        G.add_edge("a", "b", weight=3, capacity=4)
        G.add_edge("a", "c", weight=6, capacity=10)
        G.add_edge("b", "d", weight=1, capacity=9)
        G.add_edge("c", "d", weight=2, capacity=5)
        flowCost, H = nx.network_simplex(G)
        soln = {"a": {"b": 4, "c": 1}, "b": {"d": 4}, "c": {"d": 1}, "d": {}}
        assert flowCost == 24
        assert nx.min_cost_flow_cost(G) == 24
        assert H == soln
        assert nx.min_cost_flow(G) == soln
        assert nx.cost_of_flow(G, H) == 24

        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == 24
        assert nx.cost_of_flow(G, H) == 24
        assert H == soln

    def test_negcycle_infcap(self):
        G = nx.DiGraph()
        G.add_node("s", demand=-5)
        G.add_node("t", demand=5)
        G.add_edge("s", "a", weight=1, capacity=3)
        G.add_edge("a", "b", weight=3)
        G.add_edge("c", "a", weight=-6)
        G.add_edge("b", "d", weight=1)
        G.add_edge("d", "c", weight=-2)
        G.add_edge("d", "t", weight=1, capacity=3)
        pytest.raises(nx.NetworkXUnfeasible, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnbounded, nx.capacity_scaling, G)

    def test_sum_demands_not_zero(self):
        G = nx.DiGraph()
        G.add_node("s", demand=-5)
        G.add_node("t", demand=4)
        G.add_edge("s", "a", weight=1, capacity=3)
        G.add_edge("a", "b", weight=3)
        G.add_edge("a", "c", weight=-6)
        G.add_edge("b", "d", weight=1)
        G.add_edge("c", "d", weight=-2)
        G.add_edge("d", "t", weight=1, capacity=3)
        pytest.raises(nx.NetworkXUnfeasible, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnfeasible, nx.capacity_scaling, G)

    def test_no_flow_satisfying_demands(self):
        G = nx.DiGraph()
        G.add_node("s", demand=-5)
        G.add_node("t", demand=5)
        G.add_edge("s", "a", weight=1, capacity=3)
        G.add_edge("a", "b", weight=3)
        G.add_edge("a", "c", weight=-6)
        G.add_edge("b", "d", weight=1)
        G.add_edge("c", "d", weight=-2)
        G.add_edge("d", "t", weight=1, capacity=3)
        pytest.raises(nx.NetworkXUnfeasible, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnfeasible, nx.capacity_scaling, G)

    @pytest.mark.parametrize(
        "fn",
        (nx.network_simplex, nx.min_cost_flow, nx.capacity_scaling),
    )
    def test_no_residual_edges_infeasible(self, fn):
        # See gh-8934.
        # Excess demand without edges (i.e. no capacity) is infeasible
        G = nx.DiGraph()
        G.add_node(0, demand=1)
        G.add_node(1, demand=-1)
        with pytest.raises(
            nx.NetworkXUnfeasible, match="no flow satisfies all node demands"
        ):
            fn(G)

        # Same for 0-capacity edges
        G.add_edge(1, 0, capacity=0, weight=1)
        with pytest.raises(
            nx.NetworkXUnfeasible, match="no flow satisfies all node demands"
        ):
            fn(G)

    def test_transshipment(self):
        G = nx.DiGraph()
        G.add_node("a", demand=1)
        G.add_node("b", demand=-2)
        G.add_node("c", demand=-2)
        G.add_node("d", demand=3)
        G.add_node("e", demand=-4)
        G.add_node("f", demand=-4)
        G.add_node("g", demand=3)
        G.add_node("h", demand=2)
        G.add_node("r", demand=3)
        G.add_edge("a", "c", weight=3)
        G.add_edge("r", "a", weight=2)
        G.add_edge("b", "a", weight=9)
        G.add_edge("r", "c", weight=0)
        G.add_edge("b", "r", weight=-6)
        G.add_edge("c", "d", weight=5)
        G.add_edge("e", "r", weight=4)
        G.add_edge("e", "f", weight=3)
        G.add_edge("h", "b", weight=4)
        G.add_edge("f", "d", weight=7)
        G.add_edge("f", "h", weight=12)
        G.add_edge("g", "d", weight=12)
        G.add_edge("f", "g", weight=-1)
        G.add_edge("h", "g", weight=-10)
        flowCost, H = nx.network_simplex(G)
        soln = {
            "a": {"c": 0},
            "b": {"a": 0, "r": 2},
            "c": {"d": 3},
            "d": {},
            "e": {"r": 3, "f": 1},
            "f": {"d": 0, "g": 3, "h": 2},
            "g": {"d": 0},
            "h": {"b": 0, "g": 0},
            "r": {"a": 1, "c": 1},
        }
        assert flowCost == 41
        assert nx.min_cost_flow_cost(G) == 41
        assert H == soln
        assert nx.min_cost_flow(G) == soln
        assert nx.cost_of_flow(G, H) == 41

        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == 41
        assert nx.cost_of_flow(G, H) == 41
        assert H == soln

    def test_max_flow_min_cost(self):
        G = nx.DiGraph()
        G.add_edge("s", "a", bandwidth=6)
        G.add_edge("s", "c", bandwidth=10, cost=10)
        G.add_edge("a", "b", cost=6)
        G.add_edge("b", "d", bandwidth=8, cost=7)
        G.add_edge("c", "d", cost=10)
        G.add_edge("d", "t", bandwidth=5, cost=5)
        soln = {
            "s": {"a": 5, "c": 0},
            "a": {"b": 5},
            "b": {"d": 5},
            "c": {"d": 0},
            "d": {"t": 5},
            "t": {},
        }
        flow = nx.max_flow_min_cost(G, "s", "t", capacity="bandwidth", weight="cost")
        assert flow == soln
        assert nx.cost_of_flow(G, flow, weight="cost") == 90

        G.add_edge("t", "s", cost=-100)
        flowCost, flow = nx.capacity_scaling(G, capacity="bandwidth", weight="cost")
        G.remove_edge("t", "s")
        assert flowCost == -410
        assert flow["t"]["s"] == 5
        del flow["t"]["s"]
        assert flow == soln
        assert nx.cost_of_flow(G, flow, weight="cost") == 90

    def test_digraph1(self):
        # From Bradley, S. P., Hax, A. C. and Magnanti, T. L. Applied
        # Mathematical Programming. Addison-Wesley, 1977.
        G = nx.DiGraph()
        G.add_node(1, demand=-20)
        G.add_node(4, demand=5)
        G.add_node(5, demand=15)
        G.add_edges_from(
            [
                (1, 2, {"capacity": 15, "weight": 4}),
                (1, 3, {"capacity": 8, "weight": 4}),
                (2, 3, {"weight": 2}),
                (2, 4, {"capacity": 4, "weight": 2}),
                (2, 5, {"capacity": 10, "weight": 6}),
                (3, 4, {"capacity": 15, "weight": 1}),
                (3, 5, {"capacity": 5, "weight": 3}),
                (4, 5, {"weight": 2}),
                (5, 3, {"capacity": 4, "weight": 1}),
            ]
        )
        flowCost, H = nx.network_simplex(G)
        soln = {
            1: {2: 12, 3: 8},
            2: {3: 8, 4: 4, 5: 0},
            3: {4: 11, 5: 5},
            4: {5: 10},
            5: {3: 0},
        }
        assert flowCost == 150
        assert nx.min_cost_flow_cost(G) == 150
        assert H == soln
        assert nx.min_cost_flow(G) == soln
        assert nx.cost_of_flow(G, H) == 150

        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == 150
        assert H == soln
        assert nx.cost_of_flow(G, H) == 150

    def test_digraph2(self):
        # Example from ticket #430 from mfrasca. Original source:
        # http://www.cs.princeton.edu/courses/archive/spr03/cs226/lectures/mincost.4up.pdf, slide 11.
        G = nx.DiGraph()
        G.add_edge("s", 1, capacity=12)
        G.add_edge("s", 2, capacity=6)
        G.add_edge("s", 3, capacity=14)
        G.add_edge(1, 2, capacity=11, weight=4)
        G.add_edge(2, 3, capacity=9, weight=6)
        G.add_edge(1, 4, capacity=5, weight=5)
        G.add_edge(1, 5, capacity=2, weight=12)
        G.add_edge(2, 5, capacity=4, weight=4)
        G.add_edge(2, 6, capacity=2, weight=6)
        G.add_edge(3, 6, capacity=31, weight=3)
        G.add_edge(4, 5, capacity=18, weight=4)
        G.add_edge(5, 6, capacity=9, weight=5)
        G.add_edge(4, "t", capacity=3)
        G.add_edge(5, "t", capacity=7)
        G.add_edge(6, "t", capacity=22)
        flow = nx.max_flow_min_cost(G, "s", "t")
        soln = {
            1: {2: 6, 4: 5, 5: 1},
            2: {3: 6, 5: 4, 6: 2},
            3: {6: 20},
            4: {5: 2, "t": 3},
            5: {6: 0, "t": 7},
            6: {"t": 22},
            "s": {1: 12, 2: 6, 3: 14},
            "t": {},
        }
        assert flow == soln

        G.add_edge("t", "s", weight=-100)
        flowCost, flow = nx.capacity_scaling(G)
        G.remove_edge("t", "s")
        assert flow["t"]["s"] == 32
        assert flowCost == -3007
        del flow["t"]["s"]
        assert flow == soln
        assert nx.cost_of_flow(G, flow) == 193

    def test_digraph3(self):
        """Combinatorial Optimization: Algorithms and Complexity,
        Papadimitriou Steiglitz at page 140 has an example, 7.1, but that
        admits multiple solutions, so I alter it a bit. From ticket #430
        by mfrasca."""

        G = nx.DiGraph()
        G.add_edge("s", "a")
        G["s"]["a"].update({0: 2, 1: 4})
        G.add_edge("s", "b")
        G["s"]["b"].update({0: 2, 1: 1})
        G.add_edge("a", "b")
        G["a"]["b"].update({0: 5, 1: 2})
        G.add_edge("a", "t")
        G["a"]["t"].update({0: 1, 1: 5})
        G.add_edge("b", "a")
        G["b"]["a"].update({0: 1, 1: 3})
        G.add_edge("b", "t")
        G["b"]["t"].update({0: 3, 1: 2})

        "PS.ex.7.1: testing main function"
        sol = nx.max_flow_min_cost(G, "s", "t", capacity=0, weight=1)
        flow = sum(v for v in sol["s"].values())
        assert 4 == flow
        assert 23 == nx.cost_of_flow(G, sol, weight=1)
        assert sol["s"] == {"a": 2, "b": 2}
        assert sol["a"] == {"b": 1, "t": 1}
        assert sol["b"] == {"a": 0, "t": 3}
        assert sol["t"] == {}

        G.add_edge("t", "s")
        G["t"]["s"].update({1: -100})
        flowCost, sol = nx.capacity_scaling(G, capacity=0, weight=1)
        G.remove_edge("t", "s")
        flow = sum(v for v in sol["s"].values())
        assert 4 == flow
        assert sol["t"]["s"] == 4
        assert flowCost == -377
        del sol["t"]["s"]
        assert sol["s"] == {"a": 2, "b": 2}
        assert sol["a"] == {"b": 1, "t": 1}
        assert sol["b"] == {"a": 0, "t": 3}
        assert sol["t"] == {}
        assert nx.cost_of_flow(G, sol, weight=1) == 23

    def test_zero_capacity_edges(self):
        """Address issue raised in ticket #617 by arv."""
        G = nx.DiGraph()
        G.add_edges_from(
            [
                (1, 2, {"capacity": 1, "weight": 1}),
                (1, 5, {"capacity": 1, "weight": 1}),
                (2, 3, {"capacity": 0, "weight": 1}),
                (2, 5, {"capacity": 1, "weight": 1}),
                (5, 3, {"capacity": 2, "weight": 1}),
                (5, 4, {"capacity": 0, "weight": 1}),
                (3, 4, {"capacity": 2, "weight": 1}),
            ]
        )
        G.nodes[1]["demand"] = -1
        G.nodes[2]["demand"] = -1
        G.nodes[4]["demand"] = 2

        flowCost, H = nx.network_simplex(G)
        soln = {1: {2: 0, 5: 1}, 2: {3: 0, 5: 1}, 3: {4: 2}, 4: {}, 5: {3: 2, 4: 0}}
        assert flowCost == 6
        assert nx.min_cost_flow_cost(G) == 6
        assert H == soln
        assert nx.min_cost_flow(G) == soln
        assert nx.cost_of_flow(G, H) == 6

        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == 6
        assert H == soln
        assert nx.cost_of_flow(G, H) == 6

    def test_digon(self):
        """Check if digons are handled properly. Taken from ticket
        #618 by arv."""
        nodes = [(1, {}), (2, {"demand": -4}), (3, {"demand": 4})]
        edges = [
            (1, 2, {"capacity": 3, "weight": 600000}),
            (2, 1, {"capacity": 2, "weight": 0}),
            (2, 3, {"capacity": 5, "weight": 714285}),
            (3, 2, {"capacity": 2, "weight": 0}),
        ]
        G = nx.DiGraph(edges)
        G.add_nodes_from(nodes)
        flowCost, H = nx.network_simplex(G)
        soln = {1: {2: 0}, 2: {1: 0, 3: 4}, 3: {2: 0}}
        assert flowCost == 2857140
        assert nx.min_cost_flow_cost(G) == 2857140
        assert H == soln
        assert nx.min_cost_flow(G) == soln
        assert nx.cost_of_flow(G, H) == 2857140

        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == 2857140
        assert H == soln
        assert nx.cost_of_flow(G, H) == 2857140

    def test_deadend(self):
        """Check if one-node cycles are handled properly. Taken from ticket
        #2906 from @sshraven."""
        G = nx.DiGraph()

        G.add_nodes_from(range(5), demand=0)
        G.nodes[4]["demand"] = -13
        G.nodes[3]["demand"] = 13

        G.add_edges_from([(0, 2), (0, 3), (2, 1)], capacity=20, weight=0.1)
        pytest.raises(nx.NetworkXUnfeasible, nx.min_cost_flow, G)

    def test_infinite_capacity_neg_digon(self):
        """An infinite capacity negative cost digon results in an unbounded
        instance."""
        nodes = [(1, {}), (2, {"demand": -4}), (3, {"demand": 4})]
        edges = [
            (1, 2, {"weight": -600}),
            (2, 1, {"weight": 0}),
            (2, 3, {"capacity": 5, "weight": 714285}),
            (3, 2, {"capacity": 2, "weight": 0}),
        ]
        G = nx.DiGraph(edges)
        G.add_nodes_from(nodes)
        pytest.raises(nx.NetworkXUnbounded, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnbounded, nx.capacity_scaling, G)

    def test_finite_capacity_neg_digon(self):
        """The digon should receive the maximum amount of flow it can handle.
        Taken from ticket #749 by @chuongdo."""
        G = nx.DiGraph()
        G.add_edge("a", "b", capacity=1, weight=-1)
        G.add_edge("b", "a", capacity=1, weight=-1)
        min_cost = -2
        assert nx.min_cost_flow_cost(G) == min_cost

        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == -2
        assert H == {"a": {"b": 1}, "b": {"a": 1}}
        assert nx.cost_of_flow(G, H) == -2

    def test_multidigraph(self):
        """Multidigraphs are acceptable."""
        G = nx.MultiDiGraph()
        G.add_weighted_edges_from([(1, 2, 1), (2, 3, 2)], weight="capacity")
        flowCost, H = nx.network_simplex(G)
        assert flowCost == 0
        assert H == {1: {2: {0: 0}}, 2: {3: {0: 0}}, 3: {}}

        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == 0
        assert H == {1: {2: {0: 0}}, 2: {3: {0: 0}}, 3: {}}

    def test_negative_selfloops(self):
        """Negative selfloops should cause an exception if uncapacitated and
        always be saturated otherwise.
        """
        G = nx.DiGraph()
        G.add_edge(1, 1, weight=-1)
        pytest.raises(nx.NetworkXUnbounded, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnbounded, nx.capacity_scaling, G)
        G[1][1]["capacity"] = 2
        flowCost, H = nx.network_simplex(G)
        assert flowCost == -2
        assert H == {1: {1: 2}}
        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == -2
        assert H == {1: {1: 2}}

        G = nx.MultiDiGraph()
        G.add_edge(1, 1, "x", weight=-1)
        G.add_edge(1, 1, "y", weight=1)
        pytest.raises(nx.NetworkXUnbounded, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnbounded, nx.capacity_scaling, G)
        G[1][1]["x"]["capacity"] = 2
        flowCost, H = nx.network_simplex(G)
        assert flowCost == -2
        assert H == {1: {1: {"x": 2, "y": 0}}}
        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == -2
        assert H == {1: {1: {"x": 2, "y": 0}}}

    def test_bone_shaped(self):
        # From #1283
        G = nx.DiGraph()
        G.add_node(0, demand=-4)
        G.add_node(1, demand=2)
        G.add_node(2, demand=2)
        G.add_node(3, demand=4)
        G.add_node(4, demand=-2)
        G.add_node(5, demand=-2)
        G.add_edge(0, 1, capacity=4)
        G.add_edge(0, 2, capacity=4)
        G.add_edge(4, 3, capacity=4)
        G.add_edge(5, 3, capacity=4)
        G.add_edge(0, 3, capacity=0)
        flowCost, H = nx.network_simplex(G)
        assert flowCost == 0
        assert H == {0: {1: 2, 2: 2, 3: 0}, 1: {}, 2: {}, 3: {}, 4: {3: 2}, 5: {3: 2}}
        flowCost, H = nx.capacity_scaling(G)
        assert flowCost == 0
        assert H == {0: {1: 2, 2: 2, 3: 0}, 1: {}, 2: {}, 3: {}, 4: {3: 2}, 5: {3: 2}}

    def test_exceptions(self):
        G = nx.Graph()
        pytest.raises(nx.NetworkXNotImplemented, nx.network_simplex, G)
        pytest.raises(nx.NetworkXNotImplemented, nx.capacity_scaling, G)
        G = nx.MultiGraph()
        pytest.raises(nx.NetworkXNotImplemented, nx.network_simplex, G)
        pytest.raises(nx.NetworkXNotImplemented, nx.capacity_scaling, G)
        G = nx.DiGraph()
        pytest.raises(nx.NetworkXError, nx.network_simplex, G)
        pytest.raises(nx.NetworkXError, nx.capacity_scaling, G)
        G.add_node(0, demand=float("inf"))
        pytest.raises(nx.NetworkXError, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnfeasible, nx.capacity_scaling, G)
        G.nodes[0]["demand"] = 0
        G.add_node(1, demand=0)
        G.add_edge(0, 1, weight=-float("inf"))
        pytest.raises(nx.NetworkXError, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnfeasible, nx.capacity_scaling, G)
        G[0][1]["weight"] = 0
        G.add_edge(0, 0, weight=float("inf"))
        pytest.raises(nx.NetworkXError, nx.network_simplex, G)
        pytest.raises(nx.NetworkXError, nx.capacity_scaling, G)
        G[0][0]["weight"] = 0
        G[0][1]["capacity"] = -1
        pytest.raises(nx.NetworkXUnfeasible, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnfeasible, nx.capacity_scaling, G)
        G[0][1]["capacity"] = 0
        G[0][0]["capacity"] = -1
        pytest.raises(nx.NetworkXUnfeasible, nx.network_simplex, G)
        pytest.raises(nx.NetworkXUnfeasible, nx.capacity_scaling, G)

    def test_large(self):
        fname = (
            importlib.resources.files("networkx.algorithms.flow.tests")
            / "netgen-2.gpickle.bz2"
        )
        with bz2.BZ2File(fname, "rb") as f:
            G = pickle.load(f)
        flowCost, flowDict = nx.network_simplex(G)
        assert 6749969302 == flowCost
        assert 6749969302 == nx.cost_of_flow(G, flowDict)
        flowCost, flowDict = nx.capacity_scaling(G)
        assert 6749969302 == flowCost
        assert 6749969302 == nx.cost_of_flow(G, flowDict)

    @staticmethod
    def _cap_pivots(monkeypatch, limit=200):
        from networkx.algorithms.flow.networksimplex import (
            _DataEssentialsAndFunctions,
        )

        orig = _DataEssentialsAndFunctions.find_entering_edges

        def guarded(self):
            for count, item in enumerate(orig(self), 1):
                if count > limit:
                    raise AssertionError("network_simplex exceeded pivot limit")
                yield item

        monkeypatch.setattr(_DataEssentialsAndFunctions, "find_entering_edges", guarded)

    @pytest.mark.parametrize("nan_val", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
    @pytest.mark.parametrize(
        "case",
        [
            "demand",
            "edge_weight",
            "selfloop_weight",
            "selfloop_weight_capped",
            "edge_capacity",
            "selfloop_capacity",
        ],
    )
    def test_network_simplex_nan_rejected(self, monkeypatch, case, nan_val):
        self._cap_pivots(monkeypatch)

        G = nx.DiGraph()
        if case == "demand":
            G.add_node(0, demand=nan_val)
            G.add_node(1, demand=0)
            G.add_edge(0, 1, capacity=1, weight=1)
        elif case == "edge_weight":
            G.add_edge(0, 1, capacity=1, weight=nan_val)
        elif case == "selfloop_weight":
            G.add_edge(0, 0, weight=nan_val)
        elif case == "selfloop_weight_capped":
            G.add_edge(0, 0, capacity=2, weight=nan_val)
        elif case == "edge_capacity":
            G.add_edge(0, 1, capacity=nan_val, weight=1)
        elif case == "selfloop_capacity":
            G.add_edge(0, 0, capacity=nan_val, weight=-1)

        with pytest.raises(nx.NetworkXError):
            nx.network_simplex(G)

    def test_network_simplex_intersecting_inf_neg_cycles(self, monkeypatch):
        self._cap_pivots(monkeypatch)

        # Edge-sharing intersecting negative cycles with infinite capacity
        # previously caused inf - inf = nan and an infinite pivot loop.
        G = nx.DiGraph()
        G.add_edge(0, 1, weight=-1)
        G.add_edge(1, 0, weight=-1)
        G.add_edge(1, 2, weight=-1)
        G.add_edge(2, 0, weight=-1)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.network_simplex(G)

        # Vertex-sharing intersecting negative cycles with infinite capacity
        G2 = nx.DiGraph()
        G2.add_edge(0, 1, weight=-1)
        G2.add_edge(1, 0, weight=-1)
        G2.add_edge(1, 2, weight=-1)
        G2.add_edge(2, 1, weight=-1)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.network_simplex(G2)

        # Combined with infeasible demands, infeasibility takes precedence.
        G.add_node(0, demand=-1)
        G.add_node(3, demand=1)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.network_simplex(G)

    @pytest.mark.parametrize(
        "attr,val",
        [
            ("weight", 1e308),
            ("capacity", 1e308),
        ],
    )
    def test_network_simplex_huge_float_rejected(self, monkeypatch, attr, val):
        self._cap_pivots(monkeypatch)

        G = nx.DiGraph()
        G.add_node(0, demand=-1)
        G.add_node(1, demand=1)
        G.add_edge(0, 1, **{attr: val})
        with pytest.raises(nx.NetworkXError):
            nx.network_simplex(G)

    def test_network_simplex_numpy_integer_no_wraparound(self):
        np = pytest.importorskip("numpy")

        # np.uint8 capacities & weights whose products/sums exceed 255
        G = nx.DiGraph()
        G.add_node(0, demand=-200)
        G.add_node(1, demand=200)
        G.add_edge(0, 1, capacity=np.uint8(200), weight=np.uint8(200))
        G.add_edge(1, 0, capacity=np.uint8(200), weight=np.uint8(1))
        flow_cost, flow_dict = nx.network_simplex(G)
        assert flow_cost == 40000
        assert type(flow_cost) is int
        assert flow_dict == {0: {1: 200}, 1: {0: 0}}
        assert type(flow_dict[0][1]) is int

        # np.int8(-128) (where abs(np.int8(-128)) overflows in NumPy)
        G_np = nx.DiGraph()
        G_np.add_node(0, demand=np.int8(-128))
        G_np.add_node(1, demand=np.int16(128))
        G_np.add_edge(0, 1, capacity=np.uint8(200), weight=np.int8(-128))
        G_np.add_edge(0, 0, capacity=np.uint8(200), weight=np.int8(-128))

        G_py = nx.DiGraph()
        G_py.add_node(0, demand=-128)
        G_py.add_node(1, demand=128)
        G_py.add_edge(0, 1, capacity=200, weight=-128)
        G_py.add_edge(0, 0, capacity=200, weight=-128)

        cost_np, flow_np = nx.network_simplex(G_np)
        cost_py, flow_py = nx.network_simplex(G_py)
        assert cost_np == cost_py == -41984
        assert type(cost_np) is int
        assert flow_np == flow_py
        assert type(flow_np[0][1]) is int
        assert type(flow_np[0][0]) is int

    def test_cost_of_flow_multidigraph(self):
        G = nx.MultiDiGraph()
        G.add_node("s", demand=-5)
        G.add_node("t", demand=5)
        G.add_edge("s", "t", key="cheap", capacity=3, weight=2)
        G.add_edge("s", "t", key="expensive", capacity=4, weight=5)
        G.add_edge("s", "s", key="loop", capacity=2, weight=-3)

        for solver in (nx.network_simplex, nx.capacity_scaling):
            flow_cost, flow_dict = solver(G)
            assert flow_cost == 10
            assert nx.cost_of_flow(G, flow_dict) == flow_cost

    def test_cost_of_flow_numpy_scalars_and_exact_types(self):
        import warnings
        from fractions import Fraction

        np = pytest.importorskip("numpy")

        with warnings.catch_warnings():
            warnings.simplefilter("error")

            # uint8 weight wraparound on DiGraph
            G_u8 = nx.DiGraph()
            G_u8.add_node(0, demand=-200)
            G_u8.add_node(1, demand=200)
            G_u8.add_edge(0, 1, capacity=np.uint8(200), weight=np.uint8(200))
            cost_u8, flow_u8 = nx.network_simplex(G_u8)
            assert cost_u8 == 40000
            cof_u8 = nx.cost_of_flow(G_u8, flow_u8)
            assert cof_u8 == cost_u8
            assert type(cof_u8) is int

            # int8(-128) weight OverflowError and wraparound on DiGraph
            G_i8 = nx.DiGraph()
            G_i8.add_node(0, demand=-128)
            G_i8.add_node(1, demand=128)
            G_i8.add_edge(0, 1, capacity=200, weight=np.int8(-128))
            cost_i8, flow_i8 = nx.network_simplex(G_i8)
            assert cost_i8 == -16384
            cof_i8 = nx.cost_of_flow(G_i8, flow_i8)
            assert cof_i8 == cost_i8
            assert type(cof_i8) is int
            assert nx.cost_of_flow(G_i8, {0: {1: 100}, 1: {}}) == -12800

            # float16 overflow on DiGraph
            G_f16 = nx.DiGraph()
            G_f16.add_node(0, demand=-2)
            G_f16.add_node(1, demand=2)
            G_f16.add_edge(0, 1, capacity=2, weight=np.float16(50000))
            cost_f16, flow_f16 = nx.network_simplex(G_f16)
            assert cost_f16 == 99968.0
            cof_f16 = nx.cost_of_flow(G_f16, flow_f16)
            assert cof_f16 == cost_f16
            assert type(cof_f16) is float

            # MultiDiGraph with narrow NumPy weights and narrow NumPy flows
            MG = nx.MultiDiGraph()
            MG.add_edge(0, 1, key="u8", weight=np.uint8(200))
            MG.add_edge(0, 1, key="i8", weight=np.int8(-128))
            MG.add_edge(0, 1, key="b", weight=np.bool_(True))
            mg_flow = {
                0: {1: {"u8": np.uint8(200), "i8": np.uint8(128), "b": np.uint8(255)}},
                1: {},
            }
            mg_cost = nx.cost_of_flow(MG, mg_flow)
            assert mg_cost == 200 * 200 + 128 * (-128) + 255
            assert type(mg_cost) is int

            MG_f16 = nx.MultiDiGraph()
            MG_f16.add_edge(0, 1, key="a", weight=np.float16(50000))
            mg_f16_cost = nx.cost_of_flow(MG_f16, {0: {1: {"a": np.float16(2)}}, 1: {}})
            assert mg_f16_cost == 99968.0
            assert type(mg_f16_cost) is float

            # Decimal and Fraction preserved exactly
            G_dec = nx.DiGraph([(0, 1, {"weight": Decimal("0.1")})])
            dec_cost = nx.cost_of_flow(G_dec, {0: {1: Decimal("3")}, 1: {}})
            assert dec_cost == Decimal("0.3")
            assert isinstance(dec_cost, Decimal)

            G_frac = nx.DiGraph([(0, 1, {"weight": Fraction(1, 3)})])
            frac_cost = nx.cost_of_flow(G_frac, {0: {1: Fraction(2, 5)}, 1: {}})
            assert frac_cost == Fraction(2, 15)
            assert isinstance(frac_cost, Fraction)

    def test_max_flow_min_cost_ignores_preexisting_demand(self):
        G_clean = nx.DiGraph()
        G_clean.add_edges_from(
            [
                ("s", "a", {"capacity": 4, "weight": 1}),
                ("s", "b", {"capacity": 4, "weight": 3}),
                ("a", "b", {"capacity": 2, "weight": 1}),
                ("a", "t", {"capacity": 3, "weight": 1}),
                ("b", "t", {"capacity": 5, "weight": 1}),
            ]
        )
        flow_clean = nx.max_flow_min_cost(G_clean, "s", "t")
        cost_clean = nx.cost_of_flow(G_clean, flow_clean)

        # Unbalanced pre-existing demand on an intermediate node
        G_unbal = G_clean.copy()
        G_unbal.nodes["a"]["demand"] = 5
        flow_unbal = nx.max_flow_min_cost(G_unbal, "s", "t")
        assert flow_unbal == flow_clean
        assert nx.cost_of_flow(G_unbal, flow_unbal) == cost_clean
        assert G_unbal.nodes["a"]["demand"] == 5
        assert "demand" not in G_unbal.nodes["s"]
        assert "demand" not in G_unbal.nodes["t"]

        # Balanced pre-existing demands on intermediate nodes
        G_bal = G_clean.copy()
        G_bal.nodes["a"]["demand"] = 2
        G_bal.nodes["b"]["demand"] = -2
        flow_bal = nx.max_flow_min_cost(G_bal, "s", "t")
        assert flow_bal == flow_clean
        assert nx.cost_of_flow(G_bal, flow_bal) == cost_clean
        for node in ("a", "b"):
            in_flow = sum(flow_bal[u][node] for u in G_bal.predecessors(node))
            out_flow = sum(flow_bal[node][v] for v in G_bal.successors(node))
            assert in_flow == out_flow
        assert G_bal.nodes["a"]["demand"] == 2
        assert G_bal.nodes["b"]["demand"] == -2

    @pytest.mark.parametrize("graph_cls", [nx.Graph, nx.MultiGraph])
    def test_max_flow_min_cost_undirected_not_implemented(self, graph_cls):
        G = graph_cls()
        G.add_edge(0, 1, capacity=2, weight=1)
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.max_flow_min_cost(G, 0, 1)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize(
        ("bad_weight", "cs_exc"),
        [
            (float("nan"), nx.NetworkXError),
            (Decimal("NaN"), nx.NetworkXError),
            (Decimal("sNaN"), nx.NetworkXError),
            (float("inf"), nx.NetworkXError),
            (float("-inf"), nx.NetworkXUnfeasible),
            (None, nx.NetworkXError),
        ],
    )
    def test_zero_capacity_edge_invalid_weight_rejected(
        self, graph_cls, bad_weight, cs_exc
    ):
        G = graph_cls()
        G.add_edge(0, 1, capacity=0, weight=bad_weight)
        with pytest.raises(nx.NetworkXError):
            nx.network_simplex(G)
        with pytest.raises(cs_exc):
            nx.capacity_scaling(G)

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize(
        "case",
        [
            "demand",
            "edge_capacity",
            "selfloop_capacity",
            "edge_weight",
            "selfloop_weight",
        ],
    )
    def test_none_attributes_rejected(self, graph_cls, case):
        G = graph_cls()
        if case == "demand":
            G.add_node(0, demand=None)
            G.add_node(1, demand=0)
            G.add_edge(0, 1, capacity=1, weight=1)
        elif case == "edge_capacity":
            G.add_edge(0, 1, capacity=None, weight=1)
        elif case == "selfloop_capacity":
            G.add_edge(0, 0, capacity=None, weight=-1)
        elif case == "edge_weight":
            G.add_edge(0, 1, capacity=1, weight=None)
        elif case == "selfloop_weight":
            G.add_edge(0, 0, capacity=1, weight=None)

        for solver in (nx.network_simplex, nx.capacity_scaling):
            with pytest.raises(nx.NetworkXError):
                solver(G)

    def test_network_simplex_large_capacity_precision_and_overflow(self):
        # Large integer capacities must not inflate dummy arc weights/potentials
        # and cause float64 or Decimal precision loss in reduced_cost().
        G_flt = nx.DiGraph()
        G_flt.add_node("s", demand=-2)
        G_flt.add_node("t", demand=2)
        G_flt.add_edge("s", "a", capacity=1 << 62, weight=0.25)
        G_flt.add_edge("a", "t", capacity=1 << 62, weight=0.0)
        G_flt.add_edge("s", "t", capacity=1 << 62, weight=0.5)
        cost_flt, flow_flt = nx.network_simplex(G_flt)
        assert cost_flt == 0.5
        assert flow_flt == {"s": {"a": 2, "t": 0}, "a": {"t": 2}, "t": {}}

        G_dec = nx.DiGraph()
        G_dec.add_node("s", demand=-2)
        G_dec.add_node("t", demand=2)
        G_dec.add_edge("s", "a", capacity=10**30, weight=Decimal("0.25"))
        G_dec.add_edge("a", "t", capacity=10**30, weight=Decimal("0"))
        G_dec.add_edge("s", "t", capacity=10**30, weight=Decimal("0.5"))
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            cost_dec, flow_dec = nx.network_simplex(G_dec)
        assert cost_dec == Decimal("0.50")
        assert flow_dec == {"s": {"a": 2, "t": 0}, "a": {"t": 2}, "t": {}}

        # Huge integer capacity with float weight and small demand must not
        # raise OverflowError when converting faux_inf to float in potentials.
        G_huge = nx.DiGraph()
        G_huge.add_node("s", demand=-1)
        G_huge.add_node("t", demand=1)
        G_huge.add_edge("s", "a", capacity=10**400, weight=0.25)
        G_huge.add_edge("a", "t", capacity=10**400, weight=0.25)
        G_huge.add_edge("s", "t", capacity=10**400, weight=1.0)
        cost_huge, flow_huge = nx.network_simplex(G_huge)
        assert cost_huge == 0.5
        assert flow_huge == {"s": {"a": 1, "t": 0}, "a": {"t": 1}, "t": {}}

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize("solver", [nx.network_simplex, nx.capacity_scaling])
    def test_mincost_decimal_under_float_operation_trap(self, graph_cls, solver):
        G = graph_cls()
        G.add_node("s", demand=Decimal(-2))
        G.add_node("t", demand=Decimal(2))
        G.add_edge("s", "a", capacity=Decimal(5), weight=Decimal("0.25"))
        G.add_edge("a", "t", weight=Decimal("0.25"))
        G.add_edge("s", "t", capacity=Decimal(5), weight=Decimal("1.0"))
        G.add_edge("s", "s", capacity=Decimal(2), weight=Decimal("-0.5"))

        G_zero = graph_cls()
        G_zero.add_node("s", demand=Decimal(0))
        G_zero.add_node("t", demand=Decimal(0))
        G_zero.add_edge("s", "t", capacity=Decimal(0), weight=Decimal("0.25"))

        G_unbounded = graph_cls()
        G_unbounded.add_edge("a", "b", weight=Decimal("-1"))
        G_unbounded.add_edge("b", "a", weight=Decimal("-1"))

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            cost, flow = solver(G)
            assert cost == Decimal("0.00")
            assert nx.cost_of_flow(G, flow) == cost

            cost_z, _ = solver(G_zero)
            assert cost_z == 0

            with pytest.raises(nx.NetworkXUnbounded):
                solver(G_unbounded)

    def test_network_simplex_float_weights_no_tree_edge_reentry(self, monkeypatch):
        """Spanning-tree edges must not re-enter the basis due to float rounding."""
        import math
        import random

        self._cap_pivots(monkeypatch, limit=500)

        # Minimal 2-node 1-edge reproducer (0.2 weight caused infinite loop)
        G = nx.DiGraph()
        G.add_node(0, demand=-1)
        G.add_node(1, demand=1)
        G.add_edge(0, 1, capacity=2, weight=0.2)
        cost, flow = nx.network_simplex(G)
        assert math.isclose(cost, 0.2, rel_tol=1e-12)
        assert flow == {0: {1: 1}, 1: {}}

        # max_flow_min_cost with float weight 0.4
        G_mfmc = nx.DiGraph()
        G_mfmc.add_edge(0, 1, capacity=2, weight=0.4)
        flow_mfmc = nx.max_flow_min_cost(G_mfmc, 0, 1)
        assert flow_mfmc == {0: {1: 2}, 1: {}}

        # MultiDiGraph with parallel float-weight edges
        MG = nx.MultiDiGraph()
        MG.add_node(0, demand=-3)
        MG.add_node(1, demand=3)
        MG.add_edge(0, 1, key="cheap", capacity=2, weight=0.2)
        MG.add_edge(0, 1, key="mid", capacity=2, weight=0.4)
        MG.add_edge(0, 1, key="exp", capacity=2, weight=0.7)
        mg_cost, mg_flow = nx.network_simplex(MG)
        assert math.isclose(mg_cost, 0.8, rel_tol=1e-12)
        assert mg_flow == {0: {1: {"cheap": 2, "mid": 1, "exp": 0}}, 1: {}}

        # Float-weight negative cycles (finite and infinite capacity)
        G_neg_fin = nx.DiGraph()
        G_neg_fin.add_edge(0, 1, capacity=2, weight=-0.2)
        G_neg_fin.add_edge(1, 0, capacity=2, weight=-0.1)
        c_neg, f_neg = nx.network_simplex(G_neg_fin)
        assert math.isclose(c_neg, -0.6, rel_tol=1e-12)
        assert f_neg == {0: {1: 2}, 1: {0: 2}}

        G_neg_inf = nx.DiGraph()
        G_neg_inf.add_edge(0, 1, weight=-0.2)
        G_neg_inf.add_edge(1, 0, weight=-0.1)
        with pytest.raises(nx.NetworkXUnbounded):
            nx.network_simplex(G_neg_inf)

        # Deterministic batch cross-checked against exact integer-scaled network_simplex
        rng = random.Random(2026)
        for trial in range(60):
            n = rng.randint(3, 8)
            is_multi = trial % 3 == 0
            H_flt = nx.MultiDiGraph() if is_multi else nx.DiGraph()
            H_int = nx.MultiDiGraph() if is_multi else nx.DiGraph()
            dems = [rng.randint(-4, 4) for _ in range(n - 1)]
            dems.append(-sum(dems))
            for u, dm in enumerate(dems):
                H_flt.add_node(u, demand=dm)
                H_int.add_node(u, demand=dm)
            for u in range(n):
                for v in range(n):
                    if u != v and rng.random() < 0.35:
                        copies = rng.randint(1, 2) if is_multi else 1
                        for k in range(copies):
                            cap = rng.randint(1, 8)
                            wi = rng.randint(-15, 15)
                            wf = wi / 10.0
                            if is_multi:
                                H_flt.add_edge(u, v, key=k, capacity=cap, weight=wf)
                                H_int.add_edge(u, v, key=k, capacity=cap, weight=wi)
                            else:
                                H_flt.add_edge(u, v, capacity=cap, weight=wf)
                                H_int.add_edge(u, v, capacity=cap, weight=wi)
            try:
                c_int, _ = nx.network_simplex(H_int)
            except nx.NetworkXUnfeasible:
                with pytest.raises(nx.NetworkXUnfeasible):
                    nx.network_simplex(H_flt)
            else:
                c_flt, _ = nx.network_simplex(H_flt)
                assert math.isclose(c_flt, c_int / 10.0, rel_tol=1e-11, abs_tol=1e-11)


class TestCapacityScalingHardening:
    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    def test_empty_graph_rejected(self, graph_cls):
        G = graph_cls()
        with pytest.raises(nx.NetworkXError):
            nx.capacity_scaling(G)

    @pytest.mark.parametrize("edge", [(0, 1), (0, 0)])
    def test_positive_inf_weight_rejected(self, edge):
        G = nx.DiGraph()
        G.add_edge(*edge, capacity=5, weight=float("inf"))
        with pytest.raises(nx.NetworkXError):
            nx.capacity_scaling(G)

    @pytest.mark.parametrize("cap", [-1, -float("inf")])
    @pytest.mark.parametrize("edge", [(0, 1), (0, 0)])
    def test_negative_capacity_rejected(self, edge, cap):
        G = nx.DiGraph()
        G.add_edge(*edge, capacity=cap, weight=1)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.capacity_scaling(G)

    @pytest.mark.parametrize("cap", [-1, -float("inf")])
    def test_negative_capacity_multidigraph_parallel_edge(self, cap):
        G = nx.MultiDiGraph()
        G.add_edge(0, 1, key="ok", capacity=5, weight=1)
        G.add_edge(0, 1, key="bad", capacity=cap, weight=1)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.capacity_scaling(G)

    @pytest.mark.parametrize(
        "bad_val", [float("nan"), Decimal("NaN"), Decimal("sNaN"), None]
    )
    @pytest.mark.parametrize(
        "case",
        [
            "demand",
            "edge_capacity",
            "selfloop_capacity",
            "edge_weight",
            "selfloop_weight_uncapped",
            "selfloop_weight_capped",
        ],
    )
    def test_nan_and_none_rejected(self, case, bad_val):
        G = nx.DiGraph()
        if case == "demand":
            G.add_node(0, demand=bad_val)
            G.add_node(1, demand=0)
            G.add_edge(0, 1, capacity=1, weight=1)
        elif case == "edge_capacity":
            G.add_edge(0, 1, capacity=bad_val, weight=1)
        elif case == "selfloop_capacity":
            G.add_edge(0, 0, capacity=bad_val, weight=-1)
        elif case == "edge_weight":
            G.add_edge(0, 1, capacity=1, weight=bad_val)
        elif case == "selfloop_weight_uncapped":
            G.add_edge(0, 0, weight=bad_val)
        elif case == "selfloop_weight_capped":
            G.add_edge(0, 0, capacity=2, weight=bad_val)

        with pytest.raises(nx.NetworkXError):
            nx.capacity_scaling(G)

    def test_finite_cap_neg_inf_weight_selfloop_unfeasible(self):
        G = nx.DiGraph()
        G.add_edge(0, 0, capacity=2, weight=-float("inf"))
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.capacity_scaling(G)

    def test_invalid_edge_after_unbounded_selfloop_fails_deterministically(self):
        G = nx.DiGraph()
        G.add_edge(0, 0, weight=-1)
        G.add_edge(0, 1, weight=float("nan"))
        with pytest.raises(nx.NetworkXError):
            nx.capacity_scaling(G)

        G2 = nx.DiGraph()
        G2.add_edge(0, 0, weight=-1)
        G2.add_edge(0, 1, capacity=-1)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.capacity_scaling(G2)

    def test_numpy_fixed_width_ints_and_bool(self):
        np = pytest.importorskip("numpy")

        # np.uint8 capacities & weights whose sums/products exceed 255
        G_u8 = nx.DiGraph()
        G_u8.add_node(0, demand=-200)
        G_u8.add_node(1, demand=200)
        G_u8.add_edge(0, 1, capacity=np.uint8(200), weight=np.uint8(200))
        G_u8.add_edge(1, 0, capacity=np.uint8(200), weight=np.uint8(1))
        cost, flow = nx.capacity_scaling(G_u8)
        assert cost == 40000
        assert type(cost) is int
        assert flow == {0: {1: 200}, 1: {0: 0}}
        assert type(flow[0][1]) is int

        # np.int8 demand sum overflow: 100 + 100 + 56 == 256 (wraps to 0 in int8)
        G_ovf = nx.DiGraph()
        G_ovf.add_node(0, demand=np.int8(100))
        G_ovf.add_node(1, demand=np.int8(100))
        G_ovf.add_node(2, demand=np.int8(56))
        G_ovf.add_edge(0, 1, capacity=100, weight=1)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.capacity_scaling(G_ovf)

        # np.int8(-128) where -val / abs(val) overflows in NumPy,
        # and np.int8(50) * np.int8(-50) selfloop cost overflow
        G_i8 = nx.DiGraph()
        G_i8.add_node(0, demand=np.int8(-128))
        G_i8.add_node(1, demand=np.int16(128))
        G_i8.add_edge(0, 1, capacity=np.uint8(200), weight=np.int8(-128))
        G_i8.add_edge(0, 0, capacity=np.int8(50), weight=np.int8(-50))
        cost, flow = nx.capacity_scaling(G_i8)
        assert cost == 128 * (-128) + 50 * (-50)
        assert type(cost) is int
        assert flow == {0: {1: 128, 0: 50}, 1: {}}
        assert type(flow[0][1]) is int
        assert type(flow[0][0]) is int

        # MultiDiGraph negative selfloop normalization
        MG = nx.MultiDiGraph()
        MG.add_edge(0, 0, key="loop", capacity=np.int8(50), weight=np.int8(-50))
        cost, flow = nx.capacity_scaling(MG)
        assert cost == -2500
        assert type(cost) is int
        assert flow == {0: {0: {"loop": 50}}}
        assert type(flow[0][0]["loop"]) is int

        # np.int64(2**62) capacity where 2 * finite_cap_sum overflows int64
        cap62 = 2**62
        G_i64 = nx.DiGraph()
        G_i64.add_node(0, demand=np.int64(-cap62))
        G_i64.add_node(1, demand=np.int64(cap62))
        G_i64.add_edge(0, 1, capacity=np.int64(cap62), weight=1)
        cost, flow = nx.capacity_scaling(G_i64)
        assert cost == cap62
        assert type(cost) is int
        assert flow == {0: {1: cap62}, 1: {}}
        assert type(flow[0][1]) is int

        # np.bool_(True) on demands, capacities, weights, and selfloop
        G_bool = nx.DiGraph()
        G_bool.add_node(0, demand=-2)
        G_bool.add_node(1, demand=np.bool_(True))
        G_bool.add_node(2, demand=np.bool_(True))
        G_bool.add_edge(0, 1, capacity=np.bool_(True), weight=np.bool_(True))
        G_bool.add_edge(0, 2, capacity=np.bool_(True), weight=np.bool_(True))
        G_bool.add_edge(0, 0, capacity=np.bool_(True), weight=np.int8(-3))
        cost, flow = nx.capacity_scaling(G_bool)
        assert cost == -1
        assert type(cost) is int
        assert flow == {0: {1: 1, 2: 1, 0: 1}, 1: {}, 2: {}}
        assert type(flow[0][1]) is int
        assert type(flow[0][0]) is int

    @pytest.mark.parametrize("cap", [2**29, 2**100 + 7, 2**1025 + 3])
    def test_large_int_capacities(self, cap):
        G = nx.DiGraph()
        G.add_node(0, demand=-cap)
        G.add_node(1, demand=cap)
        G.add_edge(0, 1, capacity=cap, weight=1)
        cost, flow = nx.capacity_scaling(G)
        assert cost == cap
        assert flow == {0: {1: cap}, 1: {}}

    def test_fractional_capacity_below_one(self):
        G = nx.DiGraph()
        G.add_edge(0, 1, capacity=0.5, weight=1)
        with pytest.raises(nx.NetworkXError, match="non-integer capacity"):
            nx.capacity_scaling(G)

    def test_non_integer_capacities_and_demands_rejected(self):
        from fractions import Fraction

        # Previously silently returned suboptimal 0 on capacity=0.5 negative cycle
        G_half_cycle = nx.DiGraph()
        G_half_cycle.add_edge(0, 1, capacity=0.5, weight=-1)
        G_half_cycle.add_edge(1, 0, capacity=0.5, weight=-1)
        with pytest.raises(nx.NetworkXError, match="non-integer capacity"):
            nx.capacity_scaling(G_half_cycle)

        # Previously raised false NetworkXUnfeasible on capacity=1.5 negative cycle
        G_one_half_cycle = nx.DiGraph()
        G_one_half_cycle.add_edge(0, 1, capacity=1.5, weight=-2)
        G_one_half_cycle.add_edge(1, 0, capacity=1.5, weight=1)
        with pytest.raises(nx.NetworkXError, match="non-integer capacity"):
            nx.capacity_scaling(G_one_half_cycle)

        # Non-integer finite capacities across numeric types and self-loops
        for bad_cap in (0.5, 1.5, Decimal("1.5"), Fraction(3, 2)):
            for edge in ((0, 1), (0, 0)):
                G_cap = nx.DiGraph()
                G_cap.add_edge(*edge, capacity=bad_cap, weight=-1)
                with pytest.raises(nx.NetworkXError, match="non-integer capacity"):
                    nx.capacity_scaling(G_cap)

        # Non-integer finite demands across numeric types
        for bad_dem in (0.5, 1.5, Decimal("0.5"), Fraction(1, 2)):
            G_dem = nx.DiGraph()
            G_dem.add_node(0, demand=-bad_dem)
            G_dem.add_node(1, demand=bad_dem)
            G_dem.add_edge(0, 1, capacity=5, weight=1)
            with pytest.raises(nx.NetworkXError, match="non-integer demand"):
                nx.capacity_scaling(G_dem)

        # Exact integer floats, Decimal integers, Fraction integers, inf caps,
        # and float weights must remain supported.
        G_flt_int = nx.DiGraph()
        G_flt_int.add_node(0, demand=-2.0)
        G_flt_int.add_node(1, demand=2.0)
        G_flt_int.add_edge(0, 1, capacity=2.0, weight=0.25)
        G_flt_int.add_edge(0, 2, capacity=float("inf"), weight=1.5)
        G_flt_int.add_edge(2, 1, capacity=0.0, weight=0.5)
        cost, flow = nx.capacity_scaling(G_flt_int)
        assert cost == 0.5
        assert flow == {0: {1: 2, 2: 0}, 1: {}, 2: {1: 0}}

        G_frac_int = nx.DiGraph()
        G_frac_int.add_node(0, demand=Fraction(-4, 2))
        G_frac_int.add_node(1, demand=Fraction(4, 2))
        G_frac_int.add_edge(0, 1, capacity=Fraction(6, 2), weight=Fraction(1, 4))
        cost_f, flow_f = nx.capacity_scaling(G_frac_int)
        assert cost_f == Fraction(1, 2)
        assert flow_f == {0: {1: 2}, 1: {}}

        G_dec_int = nx.DiGraph()
        G_dec_int.add_node(0, demand=Decimal("-2.00"))
        G_dec_int.add_node(1, demand=Decimal("2.00"))
        G_dec_int.add_edge(0, 1, capacity=Decimal("2.0"), weight=Decimal("0.25"))
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            cost_d, flow_d = nx.capacity_scaling(G_dec_int)
        assert cost_d == Decimal("0.50")
        assert flow_d == {0: {1: 2}, 1: {}}

    def test_disconnected_infeasible(self):
        G = nx.DiGraph()
        G.add_node(0, demand=-1)
        G.add_node(1, demand=0)
        G.add_edge(0, 1, capacity=5, weight=1)
        G.add_node(2, demand=0)
        G.add_node(3, demand=1)
        G.add_edge(2, 3, capacity=5, weight=1)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.capacity_scaling(G)

    def test_huge_finite_capacity_overflow_rejected(self):
        G = nx.DiGraph()
        G.add_node(0, demand=-1)
        G.add_node(2, demand=1)
        G.add_edge(0, 1, capacity=1e308, weight=1)
        G.add_edge(1, 2, weight=1)
        with pytest.raises(nx.NetworkXError):
            nx.capacity_scaling(G)

    def test_huge_demands_overflow_rejected(self):
        G = nx.DiGraph()
        G.add_node(0, demand=-1e308)
        G.add_node(1, demand=1e308)
        G.add_edge(0, 1, weight=1)
        with pytest.raises(nx.NetworkXError):
            nx.capacity_scaling(G)

    @pytest.mark.parametrize("cap_spec", [("float16", 40000), ("float32", 2e38)])
    def test_numpy_narrow_float_capacities_no_overflow(self, cap_spec):
        import warnings

        np = pytest.importorskip("numpy")
        dtype_name, value = cap_spec
        cap = getattr(np, dtype_name)(value)

        G = nx.DiGraph()
        G.add_node(0, demand=-1)
        G.add_node(2, demand=1)
        G.add_edge(0, 1, capacity=cap, weight=1)
        G.add_edge(1, 2, weight=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cost, flow = nx.capacity_scaling(G)
        assert cost == 2
        assert flow == {0: {1: 1}, 1: {2: 1}, 2: {}}
