"""Maximum flow algorithms test suite."""

import math
import time
import warnings
from decimal import Decimal
from fractions import Fraction
from numbers import Integral

import pytest

import networkx as nx
from networkx.algorithms.flow import (
    boykov_kolmogorov,
    build_flow_dict,
    build_residual_network,
    dinitz,
    edmonds_karp,
    preflow_push,
    shortest_augmenting_path,
)
from networkx.algorithms.flow.utils import _augment_residual_edge, _capacity_function

flow_funcs = {
    boykov_kolmogorov,
    dinitz,
    edmonds_karp,
    preflow_push,
    shortest_augmenting_path,
}

max_min_funcs = {nx.maximum_flow, nx.minimum_cut}
flow_value_funcs = {nx.maximum_flow_value, nx.minimum_cut_value}
interface_funcs = max_min_funcs | flow_value_funcs
all_funcs = flow_funcs | interface_funcs


def compute_cutset(G, partition):
    reachable, non_reachable = partition
    cutset = set()
    for u, nbrs in ((n, G[n]) for n in reachable):
        cutset.update((u, v) for v in nbrs if v in non_reachable)
    return cutset


def validate_flows(G, s, t, flowDict, solnValue, capacity, flow_func):
    errmsg = f"Assertion failed in function: {flow_func.__name__}"
    assert set(G) == set(flowDict), errmsg
    for u in G:
        assert set(G[u]) == set(flowDict[u]), errmsg
    excess = {u: 0 for u in flowDict}
    capacity = _capacity_function(G, capacity)
    for u in flowDict:
        for v, flow in flowDict[u].items():
            cap = capacity(u, v, G[u][v])
            if cap is not None:
                assert flow <= cap
            assert flow >= 0, errmsg
            excess[u] -= flow
            excess[v] += flow
    for u, exc in excess.items():
        if u == s:
            assert exc == -solnValue, errmsg
        elif u == t:
            assert exc == solnValue, errmsg
        else:
            assert exc == 0, errmsg


def validate_cuts(G, s, t, solnValue, partition, capacity, flow_func):
    errmsg = f"Assertion failed in function: {flow_func.__name__}"
    assert all(n in G for n in partition[0]), errmsg
    assert all(n in G for n in partition[1]), errmsg
    cutset = compute_cutset(G, partition)
    assert all(G.has_edge(u, v) for (u, v) in cutset), errmsg
    capacity = _capacity_function(G, capacity)
    assert solnValue == sum(
        cap for (u, v) in cutset if (cap := capacity(u, v, G[u][v])) is not None
    ), errmsg
    H = G.copy()
    H.remove_edges_from(cutset)
    if not G.is_directed():
        assert not nx.is_connected(H), errmsg
    else:
        assert not nx.is_strongly_connected(H), errmsg


def compare_flows_and_cuts(G, s, t, solnValue, capacity="capacity"):
    for flow_func in flow_funcs:
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        R = flow_func(G, s, t, capacity)
        # Test both legacy and new implementations.
        flow_value = R.graph["flow_value"]
        flow_dict = build_flow_dict(G, R)
        assert flow_value == solnValue, errmsg
        validate_flows(G, s, t, flow_dict, solnValue, capacity, flow_func)
        # Minimum cut
        cut_value, partition = nx.minimum_cut(
            G, s, t, capacity=capacity, flow_func=flow_func
        )
        validate_cuts(G, s, t, solnValue, partition, capacity, flow_func)


class TestMaxflowMinCutCommon:
    def test_graph1(self):
        # Trivial undirected graph
        G = nx.Graph()
        G.add_edge(1, 2, capacity=1.0)

        # solution flows
        # {1: {2: 1.0}, 2: {1: 1.0}}

        compare_flows_and_cuts(G, 1, 2, 1.0)

    def test_graph2(self):
        # A more complex undirected graph
        # adapted from https://web.archive.org/web/20220815055650/https://www.topcoder.com/thrive/articles/Maximum%20Flow:%20Part%20One
        G = nx.Graph()
        G.add_edge("x", "a", capacity=3.0)
        G.add_edge("x", "b", capacity=1.0)
        G.add_edge("a", "c", capacity=3.0)
        G.add_edge("b", "c", capacity=5.0)
        G.add_edge("b", "d", capacity=4.0)
        G.add_edge("d", "e", capacity=2.0)
        G.add_edge("c", "y", capacity=2.0)
        G.add_edge("e", "y", capacity=3.0)

        # H
        # {
        #     "x": {"a": 3, "b": 1},
        #     "a": {"c": 3, "x": 3},
        #     "b": {"c": 1, "d": 2, "x": 1},
        #     "c": {"a": 3, "b": 1, "y": 2},
        #     "d": {"b": 2, "e": 2},
        #     "e": {"d": 2, "y": 2},
        #     "y": {"c": 2, "e": 2},
        # }

        compare_flows_and_cuts(G, "x", "y", 4.0)

    def test_digraph1(self):
        # The classic directed graph example
        G = nx.DiGraph()
        G.add_edge("a", "b", capacity=1000.0)
        G.add_edge("a", "c", capacity=1000.0)
        G.add_edge("b", "c", capacity=1.0)
        G.add_edge("b", "d", capacity=1000.0)
        G.add_edge("c", "d", capacity=1000.0)

        # H
        # {
        #     "a": {"b": 1000.0, "c": 1000.0},
        #     "b": {"c": 0, "d": 1000.0},
        #     "c": {"d": 1000.0},
        #     "d": {},
        # }

        compare_flows_and_cuts(G, "a", "d", 2000.0)

    def test_digraph2(self):
        # An example in which some edges end up with zero flow.
        G = nx.DiGraph()
        G.add_edge("s", "b", capacity=2)
        G.add_edge("s", "c", capacity=1)
        G.add_edge("c", "d", capacity=1)
        G.add_edge("d", "a", capacity=1)
        G.add_edge("b", "a", capacity=2)
        G.add_edge("a", "t", capacity=2)

        # H
        # {
        #     "s": {"b": 2, "c": 0},
        #     "c": {"d": 0},
        #     "d": {"a": 0},
        #     "b": {"a": 2},
        #     "a": {"t": 2},
        #     "t": {},
        # }

        compare_flows_and_cuts(G, "s", "t", 2)

    def test_digraph3(self):
        # A directed graph example from Cormen et al.
        G = nx.DiGraph()
        G.add_edge("s", "v1", capacity=16.0)
        G.add_edge("s", "v2", capacity=13.0)
        G.add_edge("v1", "v2", capacity=10.0)
        G.add_edge("v2", "v1", capacity=4.0)
        G.add_edge("v1", "v3", capacity=12.0)
        G.add_edge("v3", "v2", capacity=9.0)
        G.add_edge("v2", "v4", capacity=14.0)
        G.add_edge("v4", "v3", capacity=7.0)
        G.add_edge("v3", "t", capacity=20.0)
        G.add_edge("v4", "t", capacity=4.0)

        # H
        # {
        #     "s": {"v1": 12.0, "v2": 11.0},
        #     "v2": {"v1": 0, "v4": 11.0},
        #     "v1": {"v2": 0, "v3": 12.0},
        #     "v3": {"v2": 0, "t": 19.0},
        #     "v4": {"v3": 7.0, "t": 4.0},
        #     "t": {},
        # }

        compare_flows_and_cuts(G, "s", "t", 23.0)

    def test_digraph4(self):
        # A more complex directed graph
        # from https://web.archive.org/web/20220815055650/https://www.topcoder.com/thrive/articles/Maximum%20Flow:%20Part%20One
        G = nx.DiGraph()
        G.add_edge("x", "a", capacity=3.0)
        G.add_edge("x", "b", capacity=1.0)
        G.add_edge("a", "c", capacity=3.0)
        G.add_edge("b", "c", capacity=5.0)
        G.add_edge("b", "d", capacity=4.0)
        G.add_edge("d", "e", capacity=2.0)
        G.add_edge("c", "y", capacity=2.0)
        G.add_edge("e", "y", capacity=3.0)

        # H
        # {
        #     "x": {"a": 2.0, "b": 1.0},
        #     "a": {"c": 2.0},
        #     "b": {"c": 0, "d": 1.0},
        #     "c": {"y": 2.0},
        #     "d": {"e": 1.0},
        #     "e": {"y": 1.0},
        #     "y": {},
        # }

        compare_flows_and_cuts(G, "x", "y", 3.0)

    def test_wikipedia_dinitz_example(self):
        # Nice example from https://en.wikipedia.org/wiki/Dinic's_algorithm
        G = nx.DiGraph()
        G.add_edge("s", 1, capacity=10)
        G.add_edge("s", 2, capacity=10)
        G.add_edge(1, 3, capacity=4)
        G.add_edge(1, 4, capacity=8)
        G.add_edge(1, 2, capacity=2)
        G.add_edge(2, 4, capacity=9)
        G.add_edge(3, "t", capacity=10)
        G.add_edge(4, 3, capacity=6)
        G.add_edge(4, "t", capacity=10)

        # solution flows
        # {
        #     1: {2: 0, 3: 4, 4: 6},
        #     2: {4: 9},
        #     3: {"t": 9},
        #     4: {3: 5, "t": 10},
        #     "s": {1: 10, 2: 9},
        #     "t": {},
        # }

        compare_flows_and_cuts(G, "s", "t", 19)

    def test_optional_capacity(self):
        # Test optional capacity parameter.
        G = nx.DiGraph()
        G.add_edge("x", "a", spam=3.0)
        G.add_edge("x", "b", spam=1.0)
        G.add_edge("a", "c", spam=3.0)
        G.add_edge("b", "c", spam=5.0)
        G.add_edge("b", "d", spam=4.0)
        G.add_edge("d", "e", spam=2.0)
        G.add_edge("c", "y", spam=2.0)
        G.add_edge("e", "y", spam=3.0)

        # solution flows
        # {
        #     "x": {"a": 2.0, "b": 1.0},
        #     "a": {"c": 2.0},
        #     "b": {"c": 0, "d": 1.0},
        #     "c": {"y": 2.0},
        #     "d": {"e": 1.0},
        #     "e": {"y": 1.0},
        #     "y": {},
        # }
        solnValue = 3.0
        s = "x"
        t = "y"

        compare_flows_and_cuts(G, s, t, solnValue, capacity="spam")

    def test_digraph_infcap_edges(self):
        # DiGraph with infinite capacity edges
        G = nx.DiGraph()
        G.add_edge("s", "a")
        G.add_edge("s", "b", capacity=30)
        G.add_edge("a", "c", capacity=25)
        G.add_edge("b", "c", capacity=12)
        G.add_edge("a", "t", capacity=60)
        G.add_edge("c", "t")

        # H
        # {
        #     "s": {"a": 85, "b": 12},
        #     "a": {"c": 25, "t": 60},
        #     "b": {"c": 12},
        #     "c": {"t": 37},
        #     "t": {},
        # }

        compare_flows_and_cuts(G, "s", "t", 97)

        # DiGraph with infinite capacity digon
        G = nx.DiGraph()
        G.add_edge("s", "a", capacity=85)
        G.add_edge("s", "b", capacity=30)
        G.add_edge("a", "c")
        G.add_edge("c", "a")
        G.add_edge("b", "c", capacity=12)
        G.add_edge("a", "t", capacity=60)
        G.add_edge("c", "t", capacity=37)

        # H
        # {
        #     "s": {"a": 85, "b": 12},
        #     "a": {"c": 25, "t": 60},
        #     "c": {"a": 0, "t": 37},
        #     "b": {"c": 12},
        #     "t": {},
        # }

        compare_flows_and_cuts(G, "s", "t", 97)

    def test_digraph_infcap_path(self):
        # Graph with infinite capacity (s, t)-path
        G = nx.DiGraph()
        G.add_edge("s", "a")
        G.add_edge("s", "b", capacity=30)
        G.add_edge("a", "c")
        G.add_edge("b", "c", capacity=12)
        G.add_edge("a", "t", capacity=60)
        G.add_edge("c", "t")

        for flow_func in all_funcs:
            pytest.raises(nx.NetworkXUnbounded, flow_func, G, "s", "t")

    def test_graph_infcap_edges(self):
        # Undirected graph with infinite capacity edges
        G = nx.Graph()
        G.add_edge("s", "a")
        G.add_edge("s", "b", capacity=30)
        G.add_edge("a", "c", capacity=25)
        G.add_edge("b", "c", capacity=12)
        G.add_edge("a", "t", capacity=60)
        G.add_edge("c", "t")

        # H
        # {
        #     "s": {"a": 85, "b": 12},
        #     "a": {"c": 25, "s": 85, "t": 60},
        #     "b": {"c": 12, "s": 12},
        #     "c": {"a": 25, "b": 12, "t": 37},
        #     "t": {"a": 60, "c": 37},
        # }

        compare_flows_and_cuts(G, "s", "t", 97)

    def test_digraph5(self):
        # From ticket #429 by mfrasca.
        G = nx.DiGraph()
        G.add_edge("s", "a", capacity=2)
        G.add_edge("s", "b", capacity=2)
        G.add_edge("a", "b", capacity=5)
        G.add_edge("a", "t", capacity=1)
        G.add_edge("b", "a", capacity=1)
        G.add_edge("b", "t", capacity=3)
        # flow solution
        # {
        #     "a": {"b": 1, "t": 1},
        #     "b": {"a": 0, "t": 3},
        #     "s": {"a": 2, "b": 2},
        #     "t": {},
        # }
        compare_flows_and_cuts(G, "s", "t", 4)

    def test_disconnected(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 1)], weight="capacity")
        G.remove_node(1)
        assert nx.maximum_flow_value(G, 0, 3) == 0
        # flow solution
        # {0: {}, 2: {3: 0}, 3: {2: 0}}
        compare_flows_and_cuts(G, 0, 3, 0)

    def test_capacity_func(self):
        G = nx.DiGraph()
        # directed line graph: 0---->1---->2
        G.add_edge(0, 1, capacity=1 / 2)
        G.add_edge(1, 2, capacity=1 / 8)

        # flow solution using capacity="capacity"
        # {
        #     0: {1: 1/8},
        #     1: {2: 1/8},
        #     2: {},
        # }
        compare_flows_and_cuts(G, 0, 2, 1 / 8, capacity="capacity")

        # Now, define my_cap function to be inverse of "capacity" attribute
        def my_cap(u, v, e_attr):
            return 1 / e_attr["capacity"]

        # flow solution using capacity=my_cap
        # {
        #     0: {1: 2},
        #     1: {2: 2},
        #     2: {},
        # }
        compare_flows_and_cuts(G, 0, 2, 2, capacity=my_cap)

        # hide the direct edge 0--1, making G appear disconnected
        def my_cap_01_hidden(u, v, e_attr):
            if u == 0 and v == 1:
                return None
            return 1 / e_attr["capacity"]

        # flow solution using capacity=my_cap_01_hidden
        # {
        #     0: {},
        #     1: {2: 0},
        #     2: {},
        # }
        compare_flows_and_cuts(G, 0, 2, 0, capacity=my_cap_01_hidden)

    def test_source_target_not_in_graph(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 1)], weight="capacity")
        G.remove_node(0)
        for flow_func in all_funcs:
            pytest.raises(nx.NetworkXError, flow_func, G, 0, 3)
        G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 1)], weight="capacity")
        G.remove_node(3)
        for flow_func in all_funcs:
            pytest.raises(nx.NetworkXError, flow_func, G, 0, 3)

    def test_source_target_coincide(self):
        G = nx.Graph()
        G.add_node(0)
        for flow_func in all_funcs:
            pytest.raises(nx.NetworkXError, flow_func, G, 0, 0)

    def test_multigraphs_raise(self):
        G = nx.MultiGraph()
        M = nx.MultiDiGraph()
        G.add_edges_from([(0, 1), (1, 0)], capacity=True)
        for flow_func in all_funcs:
            pytest.raises(nx.NetworkXError, flow_func, G, 0, 0)


class TestMaxFlowMinCutInterface:
    def setup_method(self):
        G = nx.DiGraph()
        G.add_edge("x", "a", capacity=3.0)
        G.add_edge("x", "b", capacity=1.0)
        G.add_edge("a", "c", capacity=3.0)
        G.add_edge("b", "c", capacity=5.0)
        G.add_edge("b", "d", capacity=4.0)
        G.add_edge("d", "e", capacity=2.0)
        G.add_edge("c", "y", capacity=2.0)
        G.add_edge("e", "y", capacity=3.0)
        self.G = G
        H = nx.DiGraph()
        H.add_edge(0, 1, capacity=1.0)
        H.add_edge(1, 2, capacity=1.0)
        self.H = H

    def test_flow_func_not_callable(self):
        elements = ["this_should_be_callable", 10, {1, 2, 3}]
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 1)], weight="capacity")
        for flow_func in interface_funcs:
            for element in elements:
                pytest.raises(nx.NetworkXError, flow_func, G, 0, 1, flow_func=element)
                pytest.raises(nx.NetworkXError, flow_func, G, 0, 1, flow_func=element)

    def test_flow_func_parameters(self):
        G = self.G
        fv = 3.0
        for interface_func in interface_funcs:
            for flow_func in flow_funcs:
                errmsg = (
                    f"Assertion failed in function: {flow_func.__name__} "
                    f"in interface {interface_func.__name__}"
                )
                result = interface_func(G, "x", "y", flow_func=flow_func)
                if interface_func in max_min_funcs:
                    result = result[0]
                assert fv == result, errmsg

    def test_minimum_cut_no_cutoff(self):
        G = self.G
        pytest.raises(
            nx.NetworkXError,
            nx.minimum_cut,
            G,
            "x",
            "y",
            flow_func=preflow_push,
            cutoff=1.0,
        )
        pytest.raises(
            nx.NetworkXError,
            nx.minimum_cut_value,
            G,
            "x",
            "y",
            flow_func=preflow_push,
            cutoff=1.0,
        )

    def test_kwargs(self):
        G = self.H
        fv = 1.0
        to_test = (
            (shortest_augmenting_path, {"two_phase": True}),
            (preflow_push, {"global_relabel_freq": 5}),
        )
        for interface_func in interface_funcs:
            for flow_func, kwargs in to_test:
                errmsg = (
                    f"Assertion failed in function: {flow_func.__name__} "
                    f"in interface {interface_func.__name__}"
                )
                result = interface_func(G, 0, 2, flow_func=flow_func, **kwargs)
                if interface_func in max_min_funcs:
                    result = result[0]
                assert fv == result, errmsg

    def test_kwargs_default_flow_func(self):
        G = self.H
        for interface_func in interface_funcs:
            pytest.raises(
                nx.NetworkXError, interface_func, G, 0, 1, global_relabel_freq=2
            )

    def test_reusing_residual(self):
        G = self.G
        fv = 3.0
        s, t = "x", "y"
        R = build_residual_network(G, "capacity")
        for interface_func in interface_funcs:
            for flow_func in flow_funcs:
                errmsg = (
                    f"Assertion failed in function: {flow_func.__name__} "
                    f"in interface {interface_func.__name__}"
                )
                for i in range(3):
                    result = interface_func(
                        G, "x", "y", flow_func=flow_func, residual=R
                    )
                    if interface_func in max_min_funcs:
                        result = result[0]
                    assert fv == result, errmsg

    def test_reusing_residual_after_edge_replacement(self):
        # Replacing residual edges between runs rebuilds their attribute
        # dicts without changing the edge count (and the copies retain
        # stale flow values); flow functions must still reset and compute
        # correctly, so any per-edge state cached across runs on the
        # residual network must not trust previously seen dicts.
        G = self.G
        s, t = "x", "y"
        R = build_residual_network(G, "capacity")
        for flow_func in flow_funcs:
            errmsg = f"Assertion failed in function: {flow_func.__name__}"
            fv = nx.maximum_flow_value(G, s, t, flow_func=flow_func, residual=R)
            for u, v in [("x", "a"), ("b", "c")]:
                d = dict(R[u][v])
                R.remove_edge(u, v)
                R.add_edge(u, v, **d)
            result = nx.maximum_flow_value(G, s, t, flow_func=flow_func, residual=R)
            assert fv == result, errmsg


# Tests specific to one algorithm
def test_preflow_push_global_relabel_freq():
    G = nx.DiGraph()
    G.add_edge(1, 2, capacity=1)
    R = preflow_push(G, 1, 2, global_relabel_freq=None)
    assert R.graph["flow_value"] == 1
    pytest.raises(nx.NetworkXError, preflow_push, G, 1, 2, global_relabel_freq=-1)


def test_preflow_push_makes_enough_space():
    # From ticket #1542
    G = nx.DiGraph()
    nx.add_path(G, [0, 1, 3], capacity=1)
    nx.add_path(G, [1, 2, 3], capacity=1)
    R = preflow_push(G, 0, 3, value_only=False)
    assert R.graph["flow_value"] == 1


def test_shortest_augmenting_path_two_phase():
    k = 5
    p = 1000
    G = nx.DiGraph()
    for i in range(k):
        G.add_edge("s", (i, 0), capacity=1)
        nx.add_path(G, ((i, j) for j in range(p)), capacity=1)
        G.add_edge((i, p - 1), "t", capacity=1)
    R = shortest_augmenting_path(G, "s", "t", two_phase=True)
    assert R.graph["flow_value"] == k
    R = shortest_augmenting_path(G, "s", "t", two_phase=False)
    assert R.graph["flow_value"] == k


def _assert_dinitz_float_invariants(G, s, t, expected_value):
    R = dinitz(G, s, t)
    flow_val = R.graph["flow_value"]
    ek_val = nx.maximum_flow_value(G, s, t, flow_func=edmonds_karp)
    pp_val = nx.maximum_flow_value(G, s, t, flow_func=preflow_push)
    assert flow_val == pytest.approx(expected_value, rel=0, abs=1e-12)
    assert flow_val == pytest.approx(ek_val, rel=0, abs=1e-12)
    assert flow_val == pytest.approx(pp_val, rel=0, abs=1e-12)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]

    flow_val_pub, flow_dict = nx.maximum_flow(G, s, t, flow_func=dinitz)
    assert flow_val_pub == pytest.approx(expected_value, rel=0, abs=1e-12)
    assert flow_val_pub == pytest.approx(flow_val, rel=0, abs=1e-12)
    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            assert 0 <= f <= G[u][v]["capacity"]
    for node in G:
        if node in (s, t):
            continue
        outflow = sum(flow_dict[node].values())
        inflow = sum(flow_dict[u].get(node, 0) for u in G)
        assert outflow == pytest.approx(inflow, rel=0, abs=1e-12)
    return R


@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
def test_dinitz_float_capacity_overshoot(graph_cls):
    # Two-phase augmentation on edge ("s", "a") with capacity 0.45:
    # 0.15 + (0.45 - 0.15) == 0.45000000000000007 (+1 ULP overshoot).
    G = graph_cls(
        [
            ("s", "a", {"capacity": 0.45}),
            ("a", "t", {"capacity": 0.15}),
            ("a", "b", {"capacity": 1.0}),
            ("b", "t", {"capacity": 1.0}),
        ]
    )
    R = _assert_dinitz_float_invariants(G, "s", "t", expected_value=0.45)
    assert R["s"]["a"]["flow"] == R["s"]["a"]["capacity"]


def test_dinitz_float_capacity_opposite_sign_overshoot():
    # Opposite-sign augmentation on ("b", "a") with capacity 0.3 and prior
    # flow -0.1: -0.1 + (0.3 - (-0.1)) == 0.30000000000000004 (+1 ULP).
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.1}),
            ("a", "b", {"capacity": 0.1}),
            ("b", "t", {"capacity": 0.1}),
            ("s", "x", {"capacity": 1.0}),
            ("x", "b", {"capacity": 1.0}),
            ("b", "a", {"capacity": 0.3}),
            ("a", "y", {"capacity": 1.0}),
            ("y", "t", {"capacity": 1.0}),
        ]
    )
    R = _assert_dinitz_float_invariants(G, "s", "t", expected_value=0.5)
    assert R["b"]["a"]["flow"] == R["b"]["a"]["capacity"]


def test_dinitz_float_capacity_opposite_sign_undershoot():
    # Opposite-sign augmentation on ("b", "a") with capacity 0.1 and prior
    # flow -0.6: -0.6 + (0.1 - (-0.6)) == 0.09999999999999998 (-1 ULP).
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.6}),
            ("a", "b", {"capacity": 0.6}),
            ("b", "t", {"capacity": 0.6}),
            ("s", "x", {"capacity": 1.0}),
            ("x", "b", {"capacity": 1.0}),
            ("b", "a", {"capacity": 0.1}),
            ("a", "y", {"capacity": 1.0}),
            ("y", "t", {"capacity": 1.0}),
        ]
    )
    R = _assert_dinitz_float_invariants(G, "s", "t", expected_value=1.3)
    assert R["b"]["a"]["flow"] == R["b"]["a"]["capacity"]


def test_dinitz_mixed_int_float_saturation_preserves_float_type():
    G = nx.DiGraph([("s", "a", {"capacity": 1}), ("a", "t", {"capacity": 1.0})])
    R = dinitz(G, "s", "t")
    assert R.graph["flow_value"] == 1.0
    assert type(R["s"]["a"]["flow"]) is float
    assert type(R["a"]["s"]["flow"]) is float
    assert R["s"]["a"]["flow"] == 1.0
    assert R["a"]["s"]["flow"] == -1.0


def test_dinitz_reverse_zero_cap_saturation_preserves_pos_zero_float():
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.5}),
            ("a", "b", {"capacity": 1.0}),
            ("b", "t", {"capacity": 0.5}),
            ("s", "x", {"capacity": 0.5}),
            ("x", "b", {"capacity": 0.5}),
            ("a", "y", {"capacity": 0.5}),
            ("y", "t", {"capacity": 0.5}),
        ]
    )
    R = dinitz(G, "s", "t")
    assert R.graph["flow_value"] == 1.0
    assert type(R["a"]["b"]["flow"]) is float
    assert type(R["b"]["a"]["flow"]) is float
    assert R["a"]["b"]["flow"] == 0.0
    assert R["b"]["a"]["flow"] == 0.0
    assert math.copysign(1.0, R["b"]["a"]["flow"]) > 0


def test_dinitz_decimal_preserves_type():
    # Pure-Decimal 3-pass graph: pass 1 pushes 0.5 on a->b, pass 2 cancels it
    # via reverse edge b->a (capacity=0 int), pass 3 reuses a->b. Promoting
    # int capacity 0 to float would crash pass 3 with TypeError (Decimal - float).
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": Decimal("0.5")}),
            ("a", "b", {"capacity": Decimal("1.0")}),
            ("b", "t", {"capacity": Decimal("0.5")}),
            ("s", "x", {"capacity": Decimal("0.5")}),
            ("x", "b", {"capacity": Decimal("0.5")}),
            ("a", "y", {"capacity": Decimal("0.5")}),
            ("y", "t", {"capacity": Decimal("0.5")}),
            ("s", "p1", {"capacity": Decimal("0.5")}),
            ("p1", "p2", {"capacity": Decimal("0.5")}),
            ("p2", "p3", {"capacity": Decimal("0.5")}),
            ("p3", "a", {"capacity": Decimal("0.5")}),
            ("b", "r1", {"capacity": Decimal("0.5")}),
            ("r1", "r2", {"capacity": Decimal("0.5")}),
            ("r2", "r3", {"capacity": Decimal("0.5")}),
            ("r3", "t", {"capacity": Decimal("0.5")}),
        ]
    )
    R = dinitz(G, "s", "t")
    assert R.graph["flow_value"] == Decimal("1.5")
    assert type(R["a"]["b"]["flow"]) is Decimal
    assert type(R["b"]["a"]["flow"]) is Decimal
    assert R["a"]["b"]["flow"] == Decimal("0.5")
    assert R["b"]["a"]["flow"] == Decimal("-0.5")

    # Mixed int / Decimal capacities must preserve Decimal flow type.
    G_mix = nx.DiGraph(
        [("s", "a", {"capacity": 1}), ("a", "t", {"capacity": Decimal("1.0")})]
    )
    R_mix = dinitz(G_mix, "s", "t")
    assert R_mix.graph["flow_value"] == Decimal("1.0")
    assert type(R_mix["s"]["a"]["flow"]) is Decimal
    assert type(R_mix["a"]["s"]["flow"]) is Decimal


def test_dinitz_fraction_preserves_type():
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": Fraction(1, 2)}),
            ("a", "b", {"capacity": Fraction(1, 1)}),
            ("b", "t", {"capacity": Fraction(1, 2)}),
            ("s", "x", {"capacity": Fraction(1, 2)}),
            ("x", "b", {"capacity": Fraction(1, 2)}),
            ("a", "y", {"capacity": Fraction(1, 2)}),
            ("y", "t", {"capacity": Fraction(1, 2)}),
        ]
    )
    R = dinitz(G, "s", "t")
    assert R.graph["flow_value"] == Fraction(1, 1)
    assert type(R["a"]["b"]["flow"]) is Fraction
    assert type(R["b"]["a"]["flow"]) is Fraction
    assert R["a"]["b"]["flow"] == Fraction(0, 1)
    assert R["b"]["a"]["flow"] == Fraction(0, 1)


def test_dinitz_numpy_scalar_preserves_type_and_precision():
    np = pytest.importorskip("numpy")

    # np.int64 > 2**53 must not lose precision via float promotion.
    big = np.int64(2**55 + 1)
    G_i64_mix = nx.DiGraph(
        [("s", "a", {"capacity": int(big)}), ("a", "t", {"capacity": big})]
    )
    R_i64_mix = dinitz(G_i64_mix, "s", "t")
    assert R_i64_mix.graph["flow_value"] == big
    assert type(R_i64_mix["s"]["a"]["flow"]) is np.int64
    assert type(R_i64_mix["a"]["s"]["flow"]) is np.int64
    assert int(R_i64_mix["s"]["a"]["flow"]) == 2**55 + 1

    G_i64 = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "b", {"capacity": np.int64(2) * big}),
            ("b", "t", {"capacity": big}),
            ("s", "x", {"capacity": big}),
            ("x", "b", {"capacity": big}),
            ("a", "y", {"capacity": big}),
            ("y", "t", {"capacity": big}),
        ]
    )
    R_i64 = dinitz(G_i64, "s", "t")
    assert R_i64.graph["flow_value"] == np.int64(2) * big
    assert type(R_i64["a"]["b"]["flow"]) is np.int64
    assert type(R_i64["b"]["a"]["flow"]) is np.int64

    # np.float32 reverse-edge cancel must preserve np.float32 type and +0.0 sign.
    G_f32 = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float32(0.5)}),
            ("a", "b", {"capacity": np.float32(1.0)}),
            ("b", "t", {"capacity": np.float32(0.5)}),
            ("s", "x", {"capacity": np.float32(0.5)}),
            ("x", "b", {"capacity": np.float32(0.5)}),
            ("a", "y", {"capacity": np.float32(0.5)}),
            ("y", "t", {"capacity": np.float32(0.5)}),
        ]
    )
    R_f32 = dinitz(G_f32, "s", "t")
    assert R_f32.graph["flow_value"] == np.float32(1.0)
    assert type(R_f32["a"]["b"]["flow"]) is np.float32
    assert type(R_f32["b"]["a"]["flow"]) is np.float32
    assert R_f32["a"]["b"]["flow"] == np.float32(0.0)
    assert R_f32["b"]["a"]["flow"] == np.float32(0.0)
    assert math.copysign(1.0, float(R_f32["b"]["a"]["flow"])) > 0


def test_augment_residual_edge_numpy_unsigned_int_no_wraparound():
    np = pytest.importorskip("numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # np.uint8 capacity + float flow with 1-ULP overshoot must clamp to
        # float +/-1.0 without RuntimeWarning or unsigned wraparound to 255.
        af = {"capacity": np.uint8(1), "flow": 0.3}
        ar = {"capacity": 0, "flow": -0.3}
        assert _augment_residual_edge(af, ar, 0.7000000000000002)
        assert af["flow"] == 1.0
        assert ar["flow"] == -1.0
        assert type(af["flow"]) is float
        assert type(ar["flow"]) is float

        # np.uint8 capacity + exact float saturation (0.0 + 1.0).
        af0 = {"capacity": np.uint8(1), "flow": 0.0}
        ar0 = {"capacity": 0, "flow": 0.0}
        assert _augment_residual_edge(af0, ar0, 1.0)
        assert af0["flow"] == 1.0
        assert ar0["flow"] == -1.0
        assert type(af0["flow"]) is float
        assert type(ar0["flow"]) is float

        # np.uint8 capacity + Python int flow must not wrap -cap to 255.
        af_i = {"capacity": np.uint8(1), "flow": 0}
        ar_i = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(af_i, ar_i, 1)
        assert af_i["flow"] == 1
        assert ar_i["flow"] == -1

        # Exact precision for large np.uint64 > 2**53 with Python int flow.
        big_u64 = np.uint64((1 << 63) + 1)
        af_big_u = {"capacity": big_u64, "flow": 0}
        ar_big_u = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(af_big_u, ar_big_u, int(big_u64))
        assert af_big_u["flow"] == (1 << 63) + 1
        assert ar_big_u["flow"] == -((1 << 63) + 1)


def test_augment_residual_edge_numpy_signed_int_float_promotion():
    np = pytest.importorskip("numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # np.int64 capacity + float flow triggering saturation clamp must
        # promote clamped flow to float (consistent with Python int capacity).
        af_i64 = {"capacity": np.int64(1), "flow": 0.3}
        ar_i64 = {"capacity": 0, "flow": -0.3}
        assert _augment_residual_edge(af_i64, ar_i64, 0.7000000000000002)
        assert af_i64["flow"] == 1.0
        assert ar_i64["flow"] == -1.0
        assert type(af_i64["flow"]) is float
        assert type(ar_i64["flow"]) is float

        # Exact precision for large np.int64 > 2**53 with Python int flow.
        big_i64 = np.int64((1 << 55) + 1)
        af_big_i = {"capacity": big_i64, "flow": 0}
        ar_big_i = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(af_big_i, ar_big_i, int(big_i64))
        assert af_big_i["flow"] == (1 << 55) + 1
        assert ar_big_i["flow"] == -((1 << 55) + 1)


def test_dinitz_numpy_uint8_capacity_no_wraparound():
    np = pytest.importorskip("numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        G = nx.DiGraph(
            [("s", "a", {"capacity": np.uint8(1)}), ("a", "t", {"capacity": 1.0})]
        )
        R = dinitz(G, "s", "t")
    assert R.graph["flow_value"] == 1.0
    assert R["s"]["a"]["flow"] == 1.0
    assert R["a"]["s"]["flow"] == -1.0
    assert type(R["s"]["a"]["flow"]) is float
    assert type(R["a"]["s"]["flow"]) is float


@pytest.mark.parametrize(
    ("cap", "push", "uint_init", "expected_sat"),
    [
        pytest.param(1, 1, True, True, id="saturated_uint8_init"),
        pytest.param(5, 2, True, False, id="unsaturated_uint8_init"),
        pytest.param(5, 2, False, False, id="unsaturated_int_init"),
    ],
)
def test_augment_residual_edge_numpy_unsigned_flow_no_wraparound(
    cap, push, uint_init, expected_sat
):
    np = pytest.importorskip("numpy")

    init = np.uint8(0) if uint_init else 0
    af = {"capacity": np.uint8(cap), "flow": init}
    ar = {"capacity": 0, "flow": init}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sat = _augment_residual_edge(af, ar, np.uint8(push))
    assert sat is expected_sat
    assert af["flow"] == push
    assert ar["flow"] == -push
    if not expected_sat:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not _augment_residual_edge(af, ar, np.uint8(1))
        assert af["flow"] == push + 1
        assert ar["flow"] == -(push + 1)


@pytest.mark.parametrize("flow_func", [dinitz, edmonds_karp])
@pytest.mark.parametrize(("cap_sa", "cap_at", "expected"), [(5, 2, 2), (1, 1, 1)])
def test_flow_all_numpy_uint8_no_wraparound(flow_func, cap_sa, cap_at, expected):
    np = pytest.importorskip("numpy")

    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.uint8(cap_sa)}),
            ("a", "t", {"capacity": np.uint8(cap_at)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t")
    assert R.graph["flow_value"] == expected
    assert R["s"]["a"]["flow"] == expected
    assert R["a"]["s"]["flow"] == -expected
    assert R["a"]["t"]["flow"] == expected
    assert R["t"]["a"]["flow"] == -expected


@pytest.mark.parametrize(
    ("big", "rounds_up"),
    [
        pytest.param((1 << 54) + 3, True, id="2p54_plus_3_rounds_up"),
        pytest.param((1 << 55) + 5, True, id="2p55_plus_5_rounds_up"),
        pytest.param((1 << 55) + 1, False, id="2p55_plus_1_rounds_down"),
        pytest.param((1 << 55) + 3, False, id="2p55_plus_3_rounds_down"),
    ],
)
def test_augment_residual_edge_large_int_capacity_no_float_downcast(big, rounds_up):
    # Verify rounding direction in IEEE-754 float64:
    # - float(big) > big: big - 0.5 rounds up past remaining capacity, saturating
    #   without float upcast above af["capacity"].
    # - float(big) < big: big - 0.5 rounds down below remaining capacity, so it must
    #   not falsely saturate via phantom flow; pushing the exact remaining residual
    #   then saturates to exact int without float downcast below af["capacity"].
    assert (float(big) > big) is rounds_up
    assert (float(big) < big) is (not rounds_up)

    af = {"capacity": big, "flow": 0}
    ar = {"capacity": 0, "flow": 0}
    assert _augment_residual_edge(af, ar, 0.5) is False
    push = big - 0.5
    sat = _augment_residual_edge(af, ar, push)
    if rounds_up:
        assert sat is True
    else:
        expected_partial = Fraction(1, 2) + Fraction(float(push))
        assert sat is False
        assert af["flow"] == expected_partial
        assert ar["flow"] == -expected_partial
        assert af["flow"] < af["capacity"]
        rem = af["capacity"] - af["flow"]
        assert rem == Fraction(big) - expected_partial
        assert _augment_residual_edge(af, ar, rem) is True
    assert isinstance(af["flow"], Integral)
    assert isinstance(ar["flow"], Integral)
    assert af["flow"] == big
    assert af["flow"] == af["capacity"]
    assert af["flow"] <= af["capacity"]
    assert not (af["flow"] < af["capacity"])
    assert ar["flow"] == -big


@pytest.mark.parametrize(
    ("dtype_name", "val", "rounds_up"),
    [
        pytest.param("int64", (1 << 55) + 1, False, id="int64_2p55_plus_1_rounds_down"),
        pytest.param("int64", (1 << 55) + 5, True, id="int64_2p55_plus_5_rounds_up"),
        pytest.param(
            "uint64", (1 << 63) + 1, False, id="uint64_2p63_plus_1_rounds_down"
        ),
        pytest.param(
            "uint64", (1 << 63) + 1025, True, id="uint64_2p63_plus_1025_rounds_up"
        ),
    ],
)
def test_augment_residual_edge_numpy_large_int_capacity_no_float_downcast(
    dtype_name, val, rounds_up
):
    np = pytest.importorskip("numpy")

    big = getattr(np, dtype_name)(val)
    assert (float(big) > val) is rounds_up
    assert (float(big) < val) is (not rounds_up)

    af = {"capacity": big, "flow": 0}
    ar = {"capacity": 0, "flow": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _augment_residual_edge(af, ar, 0.5) is False
        push = big - 0.5
        sat = _augment_residual_edge(af, ar, push)
        if rounds_up:
            assert sat is True
        else:
            expected_partial = Fraction(1, 2) + Fraction(float(push))
            assert sat is False
            assert af["flow"] == expected_partial
            assert ar["flow"] == -expected_partial
            assert af["flow"] < val
            rem = af["capacity"] - af["flow"]
            assert rem == Fraction(val) - expected_partial
            assert _augment_residual_edge(af, ar, rem) is True
    # NumPy compares np.float64 == np.int64/int via lossy float64 casting,
    # so verify exact Integral preservation directly.
    assert isinstance(af["flow"], Integral)
    assert isinstance(ar["flow"], Integral)
    assert af["flow"] == int(big)
    assert ar["flow"] == -int(big)
    assert int(af["flow"]) == val
    assert int(ar["flow"]) == -val
    assert af["flow"] == af["capacity"]
    assert af["flow"] <= af["capacity"]
    assert not (af["flow"] < af["capacity"])


_AUGMENTING_FLOW_FUNCS = [
    pytest.param(edmonds_karp, {}, id="edmonds_karp"),
    pytest.param(shortest_augmenting_path, {"two_phase": False}, id="sap_1phase"),
    pytest.param(shortest_augmenting_path, {"two_phase": True}, id="sap_2phase"),
    pytest.param(boykov_kolmogorov, {}, id="boykov_kolmogorov"),
    pytest.param(dinitz, {}, id="dinitz"),
]


def _exact_fraction(val):
    if isinstance(val, Integral):
        return Fraction(int(val))
    if isinstance(val, (Fraction, Decimal, float)):
        return Fraction(val)
    return Fraction(float(val))


def _guard_augment_residual_edge(monkeypatch, *, max_calls=1000, timeout=2.0):
    orig_augment = _augment_residual_edge
    deadline = time.monotonic() + timeout
    calls = 0

    def guarded_augment(attr_fwd, attr_rev, flow):
        nonlocal calls
        calls += 1
        if calls > max_calls or time.monotonic() > deadline:
            raise TimeoutError(
                f"Non-terminating augmentation loop detected after {calls} calls"
            )
        return orig_augment(attr_fwd, attr_rev, flow)

    for target in (
        "networkx.algorithms.flow.utils._augment_residual_edge",
        "networkx.algorithms.flow.edmondskarp._augment_residual_edge",
        "networkx.algorithms.flow.shortestaugmentingpath._augment_residual_edge",
        "networkx.algorithms.flow.dinitz_alg._augment_residual_edge",
        "networkx.algorithms.flow.boykovkolmogorov._augment_residual_edge",
    ):
        monkeypatch.setattr(target, guarded_augment)


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_large_int_capacity_mixed_float_terminates_and_saturates(
    monkeypatch, flow_func, kwargs
):
    # big = (1 << 55) + 1 rounds down in IEEE-754 float64 (float(big) < big).
    # With a->t = 1.0 and a->b->t = 1 << 55, total capacity out of `a` equals
    # `big` exactly, so s->a genuinely saturates with exact flow == big and no
    # phantom flow. Guard against infinite augmentation loops via monkeypatch.
    big = (1 << 55) + 1
    assert float(big) < big

    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "t", {"capacity": 1.0}),
            ("a", "b", {"capacity": 1 << 55}),
            ("b", "t", {"capacity": 1 << 55}),
        ]
    )
    _guard_augment_residual_edge(monkeypatch)

    R = flow_func(G, "s", "t", **kwargs)
    assert R["s"]["a"]["flow"] == big
    assert R["a"]["s"]["flow"] == -big
    assert R["s"]["a"]["flow"] <= R["s"]["a"]["capacity"]
    assert not (R["s"]["a"]["flow"] < R["s"]["a"]["capacity"])
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]

    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["s"]["a"]) == sum(
        _exact_fraction(f) for f in fd["a"].values()
    )
    assert _exact_fraction(fd["a"]["b"]) == _exact_fraction(fd["b"]["t"])
    assert _exact_fraction(fd["s"]["a"]) == Fraction(big)
    assert abs(_exact_fraction(R.graph["flow_value"]) - Fraction(big)) <= 1


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_large_int_capacity_mixed_float_no_phantom_flow(monkeypatch, flow_func, kwargs):
    # big = (1 << 55) + 3 rounds down by 3 in IEEE-754 float64.
    # Pass 1 pushes 0.5 along s->a->t; pass 2 pushes 1 << 55 along s->a->b->t.
    # Total flow on s->a is (1 << 55) + 0.5 < big, so s->a is NOT yet saturated:
    # clamping s->a to `big` invents +2.5 phantom flow at `a` and starves a->c->t.
    big = (1 << 55) + 3
    assert float(big) < big

    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "t", {"capacity": 0.5}),
            ("a", "b", {"capacity": 1 << 55}),
            ("b", "t", {"capacity": 1 << 55}),
            ("a", "c", {"capacity": 10}),
            ("c", "t", {"capacity": 10}),
        ]
    )
    _guard_augment_residual_edge(monkeypatch)

    R = flow_func(G, "s", "t", **kwargs)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]

    fd = build_flow_dict(G, R)
    inflow_a = _exact_fraction(fd["s"]["a"])
    outflow_a = sum(_exact_fraction(f) for f in fd["a"].values())
    assert inflow_a == outflow_a
    assert _exact_fraction(fd["a"]["b"]) == _exact_fraction(fd["b"]["t"])
    assert _exact_fraction(fd["a"]["c"]) == _exact_fraction(fd["c"]["t"])
    assert fd["a"]["c"] > 0
    assert inflow_a == Fraction(big)
    assert abs(_exact_fraction(R.graph["flow_value"]) - inflow_a) <= (
        Fraction(math.ulp(float(big))) / 2
    )


@pytest.mark.parametrize(
    ("big", "old_flow", "push"),
    [
        pytest.param((1 << 55) + 1, 0.0, 1 << 55, id="2p55_plus_1_old_0.0"),
        pytest.param((1 << 55) + 3, 1.0, 1 << 55, id="2p55_plus_3_old_1.0"),
    ],
)
def test_augment_residual_edge_large_int_mixed_float_not_falsely_saturated(
    big, old_flow, push
):
    af = {"capacity": big, "flow": old_flow}
    ar = {"capacity": 0, "flow": -old_flow}
    sat = _augment_residual_edge(af, ar, push)
    assert sat is False
    assert type(sat) is bool
    assert af["flow"] != big
    assert af["flow"] < big
    assert ar["flow"] == -af["flow"]


@pytest.mark.parametrize(
    "case_id",
    [
        "pyint_cap_npf64_flow",
        "npi64_cap_pyflt_flow",
        "pyflt_cap_npi64_flow",
    ],
)
def test_augment_residual_edge_numpy_mixed_large_not_falsely_saturated(case_id):
    np = pytest.importorskip("numpy")

    cases = {
        "pyint_cap_npf64_flow": ((1 << 55) + 1, np.float64(1 << 55)),
        "npi64_cap_pyflt_flow": (np.int64((1 << 55) + 1), float(1 << 55)),
        "pyflt_cap_npi64_flow": (float(1 << 55), np.int64((1 << 55) - 1)),
    }
    cap, flow = cases[case_id]
    af = {"capacity": cap, "flow": 0}
    ar = {"capacity": 0, "flow": 0}
    sat = _augment_residual_edge(af, ar, flow)
    assert sat is False
    assert type(sat) is bool
    assert _exact_fraction(af["flow"]) < _exact_fraction(cap)
    assert ar["flow"] == -af["flow"]


def test_augment_residual_edge_numpy_signed_int8_reverse_cancel():
    np = pytest.importorskip("numpy")

    af = {"capacity": np.int8(70), "flow": np.int8(-70)}
    ar = {"capacity": np.int8(70), "flow": np.int8(70)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sat = _augment_residual_edge(af, ar, np.int8(1))
    assert sat is False
    assert type(sat) is bool
    assert af["flow"] == -69
    assert ar["flow"] == 69


@pytest.mark.parametrize(
    ("dtype_name", "cap_val", "flow_val", "expected_sat"),
    [
        pytest.param("int64", 10, 3, False, id="int64_unsaturated"),
        pytest.param("int64", 10, 10, True, id="int64_saturated"),
        pytest.param("float64", 10.0, 3.0, False, id="float64_unsaturated"),
        pytest.param("float64", 10.0, 10.0, True, id="float64_saturated"),
    ],
)
def test_augment_residual_edge_numpy_returns_python_bool(
    dtype_name, cap_val, flow_val, expected_sat
):
    np = pytest.importorskip("numpy")

    dtype = getattr(np, dtype_name)
    af = {"capacity": dtype(cap_val), "flow": dtype(0)}
    ar = {"capacity": dtype(0), "flow": dtype(0)}
    sat = _augment_residual_edge(af, ar, dtype(flow_val))
    assert type(sat) is bool
    assert sat is expected_sat


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_numpy_signed_int8_no_overflow(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.int8(70)}),
            ("a", "t", {"capacity": np.int8(70)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t", **kwargs)
    assert R.graph["flow_value"] == 70
    assert R["s"]["a"]["flow"] == 70
    assert R["a"]["s"]["flow"] == -70
    assert R["a"]["t"]["flow"] == 70
    assert R["t"]["a"]["flow"] == -70


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_numpy_signed_int64_large_no_overflow(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    cap = np.int64(2**62)
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": cap}),
            ("a", "t", {"capacity": cap}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t", **kwargs)
    assert R.graph["flow_value"] == 2**62
    assert R["s"]["a"]["flow"] == 2**62
    assert R["a"]["s"]["flow"] == -(2**62)
    assert R["a"]["t"]["flow"] == 2**62
    assert R["t"]["a"]["flow"] == -(2**62)


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_numpy_uint8_large_sum_no_wraparound(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    # sum(caps) == 200 -> 3 * sum wraps around uint8 in build_residual_network.
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.uint8(100)}),
            ("a", "t", {"capacity": np.uint8(100)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t", **kwargs)
    assert R.graph["flow_value"] == 100
    assert R["s"]["a"]["flow"] == 100
    assert R["a"]["s"]["flow"] == -100
    assert R["a"]["t"]["flow"] == 100
    assert R["t"]["a"]["flow"] == -100


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_numpy_uint8_undirected_and_antiparallel(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    G_undir_simple = nx.Graph(
        [
            ("s", "a", {"capacity": np.uint8(5)}),
            ("a", "t", {"capacity": np.uint8(3)}),
        ]
    )
    G_anti_simple = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.uint8(5)}),
            ("a", "s", {"capacity": np.uint8(5)}),
            ("a", "t", {"capacity": np.uint8(3)}),
        ]
    )
    # Reverse-cancellation graphs force all augmenting-path solvers (including
    # edmonds_karp and shortest_augmenting_path) to compute cap - negative_flow
    # on a uint8 reverse edge.
    G_undir_cancel = nx.Graph(
        [
            ("s", "a", {"capacity": np.uint8(3)}),
            ("a", "b", {"capacity": np.uint8(5)}),
            ("b", "t", {"capacity": np.uint8(3)}),
            ("s", "x", {"capacity": np.uint8(3)}),
            ("x", "b", {"capacity": np.uint8(3)}),
            ("a", "y", {"capacity": np.uint8(3)}),
            ("y", "t", {"capacity": np.uint8(3)}),
        ]
    )
    G_anti_cancel = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.uint8(3)}),
            ("a", "b", {"capacity": np.uint8(5)}),
            ("b", "a", {"capacity": np.uint8(5)}),
            ("b", "t", {"capacity": np.uint8(3)}),
            ("s", "x", {"capacity": np.uint8(3)}),
            ("x", "b", {"capacity": np.uint8(3)}),
            ("a", "y", {"capacity": np.uint8(3)}),
            ("y", "t", {"capacity": np.uint8(3)}),
        ]
    )
    for G, expected in (
        (G_undir_simple, 3),
        (G_anti_simple, 3),
        (G_undir_cancel, 6),
        (G_anti_cancel, 6),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R = flow_func(G, "s", "t", **kwargs)
        assert R.graph["flow_value"] == expected


def _assert_augmenting_flow_float_invariants(
    G, s, t, flow_func, expected_value, **kwargs
):
    R = flow_func(G, s, t, **kwargs)
    assert R.graph["flow_value"] == pytest.approx(expected_value, rel=0, abs=1e-12)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]

    flow_val_pub, flow_dict = nx.maximum_flow(G, s, t, flow_func=flow_func, **kwargs)
    assert flow_val_pub == pytest.approx(expected_value, rel=0, abs=1e-12)
    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            assert 0 <= f <= G[u][v]["capacity"]
    for node in G:
        if node in (s, t):
            continue
        outflow = sum(flow_dict[node].values())
        inflow = sum(flow_dict[u].get(node, 0) for u in G)
        assert outflow == pytest.approx(inflow, rel=0, abs=1e-12)
    return R


@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_float_capacity_overshoot(graph_cls, flow_func, kwargs):
    # Two-phase augmentation on edge ("s", "a") with capacity 0.45:
    # 0.15 + (0.45 - 0.15) == 0.45000000000000007 (+1 ULP overshoot).
    G = graph_cls(
        [
            ("s", "a", {"capacity": 0.45}),
            ("a", "t", {"capacity": 0.15}),
            ("a", "b", {"capacity": 1.0}),
            ("b", "t", {"capacity": 1.0}),
        ]
    )
    _assert_augmenting_flow_float_invariants(G, "s", "t", flow_func, 0.45, **kwargs)


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_float_opposite_sign_overshoot_and_undershoot(
    flow_func, kwargs
):
    # Opposite-sign +1 ULP overshoot on ("b", "a") with capacity 0.3 and prior
    # flow -0.1: -0.1 + (0.3 - (-0.1)) == 0.30000000000000004.
    G_over = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.1}),
            ("a", "b", {"capacity": 0.1}),
            ("b", "t", {"capacity": 0.1}),
            ("s", "x", {"capacity": 1.0}),
            ("x", "b", {"capacity": 1.0}),
            ("b", "a", {"capacity": 0.3}),
            ("a", "y", {"capacity": 1.0}),
            ("y", "t", {"capacity": 1.0}),
        ]
    )
    _assert_augmenting_flow_float_invariants(G_over, "s", "t", flow_func, 0.5, **kwargs)

    # Opposite-sign Outcome-C -1 ULP undershoot on ("b", "a") with capacity 0.1
    # and prior flow -0.6: -0.6 + (0.1 - (-0.6)) == 0.09999999999999998.
    G_under = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.6}),
            ("a", "b", {"capacity": 0.6}),
            ("b", "t", {"capacity": 0.6}),
            ("s", "x", {"capacity": 1.0}),
            ("x", "b", {"capacity": 1.0}),
            ("b", "a", {"capacity": 0.1}),
            ("a", "y", {"capacity": 1.0}),
            ("y", "t", {"capacity": 1.0}),
        ]
    )
    R_under = _assert_augmenting_flow_float_invariants(
        G_under, "s", "t", flow_func, 1.3, **kwargs
    )
    assert R_under["b"]["a"]["flow"] == R_under["b"]["a"]["capacity"]


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_undirected_overshoot(flow_func, kwargs):
    # Undirected 4-node graph triggering +1 ULP overshoot on (1, 5) across
    # boykov_kolmogorov, edmonds_karp, and shortest_augmenting_path.
    G = nx.Graph(
        [
            (0, 1, {"capacity": 0.15}),
            (0, 2, {"capacity": 0.45}),
            (1, 2, {"capacity": 1.0}),
            (1, 5, {"capacity": 0.45}),
        ]
    )
    _assert_augmenting_flow_float_invariants(G, 0, 5, flow_func, 0.45, **kwargs)


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_multitype_reverse_cancel_preserves_type(flow_func, kwargs):
    # 3-pass Decimal graph: pass 2 saturates reverse zero-cap (int 0) edge b->a;
    # pass 3 reuses a->b and would raise TypeError if flow was promoted to float.
    G_dec = nx.DiGraph(
        [
            ("s", "a", {"capacity": Decimal("0.5")}),
            ("a", "b", {"capacity": Decimal("1.0")}),
            ("b", "t", {"capacity": Decimal("0.5")}),
            ("s", "x", {"capacity": Decimal("0.5")}),
            ("x", "b", {"capacity": Decimal("0.5")}),
            ("a", "y", {"capacity": Decimal("0.5")}),
            ("y", "t", {"capacity": Decimal("0.5")}),
            ("s", "p1", {"capacity": Decimal("0.5")}),
            ("p1", "p2", {"capacity": Decimal("0.5")}),
            ("p2", "p3", {"capacity": Decimal("0.5")}),
            ("p3", "a", {"capacity": Decimal("0.5")}),
            ("b", "r1", {"capacity": Decimal("0.5")}),
            ("r1", "r2", {"capacity": Decimal("0.5")}),
            ("r2", "r3", {"capacity": Decimal("0.5")}),
            ("r3", "t", {"capacity": Decimal("0.5")}),
        ]
    )
    R_dec = flow_func(G_dec, "s", "t", **kwargs)
    assert R_dec.graph["flow_value"] == Decimal("1.5")
    assert type(R_dec["a"]["b"]["flow"]) is Decimal
    assert type(R_dec["b"]["a"]["flow"]) is Decimal

    G_frac = nx.DiGraph(
        [
            ("s", "a", {"capacity": Fraction(1, 2)}),
            ("a", "b", {"capacity": Fraction(1, 1)}),
            ("b", "t", {"capacity": Fraction(1, 2)}),
            ("s", "x", {"capacity": Fraction(1, 2)}),
            ("x", "b", {"capacity": Fraction(1, 2)}),
            ("a", "y", {"capacity": Fraction(1, 2)}),
            ("y", "t", {"capacity": Fraction(1, 2)}),
        ]
    )
    R_frac = flow_func(G_frac, "s", "t", **kwargs)
    assert R_frac.graph["flow_value"] == Fraction(1, 1)
    assert type(R_frac["a"]["b"]["flow"]) is Fraction
    assert type(R_frac["b"]["a"]["flow"]) is Fraction

    np = pytest.importorskip("numpy")
    big = np.int64(2**55 + 1)
    G_i64 = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "b", {"capacity": np.int64(2) * big}),
            ("b", "t", {"capacity": big}),
            ("s", "x", {"capacity": big}),
            ("x", "b", {"capacity": big}),
            ("a", "y", {"capacity": big}),
            ("y", "t", {"capacity": big}),
        ]
    )
    R_i64 = flow_func(G_i64, "s", "t", **kwargs)
    assert R_i64.graph["flow_value"] == np.int64(2) * big
    assert type(R_i64["a"]["b"]["flow"]) is np.int64
    assert type(R_i64["b"]["a"]["flow"]) is np.int64

    G_f32 = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float32(0.5)}),
            ("a", "b", {"capacity": np.float32(1.0)}),
            ("b", "t", {"capacity": np.float32(0.5)}),
            ("s", "x", {"capacity": np.float32(0.5)}),
            ("x", "b", {"capacity": np.float32(0.5)}),
            ("a", "y", {"capacity": np.float32(0.5)}),
            ("y", "t", {"capacity": np.float32(0.5)}),
        ]
    )
    R_f32 = flow_func(G_f32, "s", "t", **kwargs)
    assert R_f32.graph["flow_value"] == np.float32(1.0)
    assert type(R_f32["a"]["b"]["flow"]) is np.float32
    assert type(R_f32["b"]["a"]["flow"]) is np.float32
    assert math.copysign(1.0, float(R_f32["b"]["a"]["flow"])) > 0


@pytest.mark.parametrize(
    ("cap", "dtype_name"),
    [
        pytest.param((1 << 25) + 3, "float32", id="float32_2p25_plus_3"),
        pytest.param((1 << 12) + 3, "float16", id="float16_2p12_plus_3"),
        pytest.param(10**40 + 1, "float32", id="float32_1e40_plus_1"),
    ],
)
def test_augment_residual_edge_numpy_narrow_float_large_int_two_step(cap, dtype_name):
    np = pytest.importorskip("numpy")

    dtype = getattr(np, dtype_name)
    af = {"capacity": cap, "flow": 0}
    ar = {"capacity": 0, "flow": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sat1 = _augment_residual_edge(af, ar, dtype(0.5))
        rem1 = af["capacity"] - af["flow"]
        sat2 = _augment_residual_edge(af, ar, dtype(1.0))
        rem2 = af["capacity"] - af["flow"]
    assert sat1 is False
    assert type(sat1) is bool
    assert sat2 is False
    assert type(sat2) is bool
    assert af["flow"] == Fraction(3, 2)
    assert ar["flow"] == Fraction(-3, 2)
    assert rem1 == Fraction(cap) - Fraction(1, 2)
    assert rem2 == Fraction(cap) - Fraction(3, 2)


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_numpy_float32_mixed_large_int(monkeypatch, flow_func, kwargs):
    np = pytest.importorskip("numpy")

    big = (1 << 25) + 3
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "t", {"capacity": np.float32(0.5)}),
            ("a", "b", {"capacity": 1 << 25}),
            ("b", "t", {"capacity": 1 << 25}),
            ("a", "c", {"capacity": np.float32(10.0)}),
            ("c", "t", {"capacity": np.float32(10.0)}),
        ]
    )
    _guard_augment_residual_edge(monkeypatch)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t", **kwargs)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]

    fd = build_flow_dict(G, R)
    inflow_a = _exact_fraction(fd["s"]["a"])
    outflow_a = sum(_exact_fraction(f) for f in fd["a"].values())
    assert inflow_a == outflow_a
    assert _exact_fraction(fd["a"]["b"]) == _exact_fraction(fd["b"]["t"])
    assert _exact_fraction(fd["a"]["c"]) == _exact_fraction(fd["c"]["t"])
    assert fd["a"]["c"] == 2.5
    assert _exact_fraction(fd["a"]["c"]) == Fraction(5, 2)
    assert R.graph["flow_value"] == big
    assert _exact_fraction(R.graph["flow_value"]) == Fraction(big)


@pytest.mark.parametrize(
    ("dtype_name", "cap_rev_val"),
    [
        pytest.param("int64", (1 << 55) + 1, id="int64_2p55_plus_1"),
        pytest.param("uint64", (1 << 63) + 1, id="uint64_2p63_plus_1"),
    ],
)
def test_augment_residual_edge_numpy_large_rev_cap_preserves_precision(
    dtype_name, cap_rev_val
):
    np = pytest.importorskip("numpy")

    af = {"capacity": 10, "flow": 0}
    ar = {"capacity": getattr(np, dtype_name)(cap_rev_val), "flow": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sat = _augment_residual_edge(af, ar, 0.5)
    assert sat is False
    assert type(sat) is bool
    assert af["flow"] == Fraction(1, 2)
    assert ar["flow"] == Fraction(-1, 2)
    assert int(ar["capacity"]) - ar["flow"] == Fraction(2 * cap_rev_val + 1, 2)


def test_augment_residual_edge_exact_saturation_preserves_large_rev_cap_precision():
    af = {"capacity": 10, "flow": 0}
    ar = {"capacity": (1 << 55) + 1, "flow": 0}
    sat = _augment_residual_edge(af, ar, 10.0)
    assert sat is True
    assert type(sat) is bool
    assert isinstance(af["flow"], Integral)
    assert af["flow"] == 10
    assert isinstance(ar["flow"], Integral)
    assert ar["flow"] == -10
    assert ar["capacity"] - ar["flow"] == (1 << 55) + 11


def test_augment_residual_edge_float_saturation_preserves_large_rev_cap_precision():
    np = pytest.importorskip("numpy")

    for cap_rev, check_direct in (
        ((1 << 55) + 5, True),
        (np.int64((1 << 55) + 5), True),
        (np.uint64((1 << 63) + 1025), False),
    ):
        af = {"capacity": 0.5, "flow": 0}
        ar = {"capacity": cap_rev, "flow": 0}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sat = _augment_residual_edge(af, ar, 0.5)
            assert sat is True
            assert type(sat) is bool
            assert af["capacity"] - af["flow"] == 0
            expected_rem = Fraction(2 * int(cap_rev) + 1, 2)
            assert int(ar["capacity"]) - ar["flow"] == expected_rem
            if check_direct:
                assert ar["capacity"] - ar["flow"] == expected_rem

    af_int_flt = {"capacity": 10.0, "flow": 0}
    ar_int_flt = {"capacity": (1 << 55) + 5, "flow": 0}
    sat = _augment_residual_edge(af_int_flt, ar_int_flt, 10.0)
    assert sat is True
    assert type(sat) is bool
    assert isinstance(af_int_flt["flow"], Integral)
    assert af_int_flt["flow"] == 10
    assert isinstance(ar_int_flt["flow"], Integral)
    assert ar_int_flt["flow"] == -10
    assert ar_int_flt["capacity"] - ar_int_flt["flow"] == (1 << 55) + 15

    af_zero = {"capacity": 0.0, "flow": -1.0}
    ar_zero = {"capacity": (1 << 55) + 5, "flow": 1.0}
    sat = _augment_residual_edge(af_zero, ar_zero, 1.0)
    assert sat is True
    assert type(sat) is bool
    assert isinstance(af_zero["flow"], Integral)
    assert af_zero["flow"] == 0
    assert isinstance(ar_zero["flow"], Integral)
    assert ar_zero["flow"] == 0
    assert ar_zero["capacity"] - ar_zero["flow"] == (1 << 55) + 5


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_float_saturation_antiparallel_large_int_conservation(
    monkeypatch, flow_func, kwargs
):
    big = (1 << 55) + 5
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.5}),
            ("a", "b", {"capacity": 0.5}),
            ("b", "t", {"capacity": 0.5}),
            ("b", "a", {"capacity": big}),
            ("s", "x1", {"capacity": big + 10}),
            ("x1", "x2", {"capacity": big + 10}),
            ("x2", "b", {"capacity": big + 10}),
            ("a", "y1", {"capacity": big + 10}),
            ("y1", "y2", {"capacity": big + 10}),
            ("y2", "t", {"capacity": big + 10}),
        ]
    )
    _guard_augment_residual_edge(monkeypatch)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t", **kwargs)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]

    fd = build_flow_dict(G, R)
    for u, v, d in G.edges(data=True):
        f = _exact_fraction(fd[u][v])
        assert 0 <= f <= _exact_fraction(d["capacity"])
    for node in ("a", "b", "x1", "x2", "y1", "y2"):
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(f) for f in fd[node].values())
        assert inflow == outflow
    assert sum(_exact_fraction(f) for f in fd["s"].values()) == Fraction(big + 1)
    assert sum(_exact_fraction(fd[u]["t"]) for u in G.predecessors("t")) == Fraction(
        big + 1
    )


class TestCutoff:
    def test_cutoff(self):
        k = 5
        p = 1000
        G = nx.DiGraph()
        for i in range(k):
            G.add_edge("s", (i, 0), capacity=2)
            nx.add_path(G, ((i, j) for j in range(p)), capacity=2)
            G.add_edge((i, p - 1), "t", capacity=2)
        R = shortest_augmenting_path(G, "s", "t", two_phase=True, cutoff=k)
        assert k <= R.graph["flow_value"] <= (2 * k)
        R = shortest_augmenting_path(G, "s", "t", two_phase=False, cutoff=k)
        assert k <= R.graph["flow_value"] <= (2 * k)
        R = edmonds_karp(G, "s", "t", cutoff=k)
        assert k <= R.graph["flow_value"] <= (2 * k)
        R = dinitz(G, "s", "t", cutoff=k)
        assert k <= R.graph["flow_value"] <= (2 * k)
        R = boykov_kolmogorov(G, "s", "t", cutoff=k)
        assert k <= R.graph["flow_value"] <= (2 * k)

    def test_complete_graph_cutoff(self):
        G = nx.complete_graph(5)
        nx.set_edge_attributes(G, {(u, v): 1 for u, v in G.edges()}, "capacity")
        for flow_func in [
            shortest_augmenting_path,
            edmonds_karp,
            dinitz,
            boykov_kolmogorov,
        ]:
            for cutoff in [3, 2, 1]:
                result = nx.maximum_flow_value(
                    G, 0, 4, flow_func=flow_func, cutoff=cutoff
                )
                assert cutoff == result, f"cutoff error in {flow_func.__name__}"
