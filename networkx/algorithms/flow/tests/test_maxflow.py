"""Maximum flow algorithms test suite."""

import decimal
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
from networkx.algorithms.flow.utils import (
    _add_sub_residual,
    _augment_residual_edge,
    _capacity_function,
    _eq_residual,
    _lt_residual,
    _min_residual,
)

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
    as_ratio = getattr(val, "as_integer_ratio", None)
    if callable(as_ratio):
        return Fraction(*as_ratio())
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


def _assert_preflow_push_float_invariants(G, s, t, expected_value, **kwargs):
    R = preflow_push(G, s, t, **kwargs)
    assert R.graph["flow_value"] == pytest.approx(expected_value, rel=0, abs=1e-12)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]
    for node in R:
        if node not in (s, t):
            assert R.nodes[node]["excess"] == 0

    flow_val_pub, flow_dict = nx.maximum_flow(G, s, t, flow_func=preflow_push, **kwargs)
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
def test_preflow_push_float_capacity_overshoot(graph_cls):
    G = graph_cls(
        [
            ("s", "a", {"capacity": 0.45}),
            ("a", "t", {"capacity": 0.15}),
            ("a", "b", {"capacity": 1.0}),
            ("b", "t", {"capacity": 1.0}),
        ]
    )
    _assert_preflow_push_float_invariants(G, "s", "t", expected_value=0.45)


def test_preflow_push_float_opposite_sign_overshoot_and_undershoot():
    # Opposite-sign +1 ULP overshoot on ("b", "a"): -0.1 + (0.3 - (-0.1)) > 0.3.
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
    R_over = _assert_preflow_push_float_invariants(G_over, "s", "t", expected_value=0.5)
    assert R_over["b"]["a"]["flow"] == R_over["b"]["a"]["capacity"]

    # Opposite-sign -1 ULP undershoot on ("b", "a"): -0.6 + (0.1 - (-0.6)) < 0.1.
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
    R_under = _assert_preflow_push_float_invariants(
        G_under, "s", "t", expected_value=1.3
    )
    assert R_under["b"]["a"]["flow"] == R_under["b"]["a"]["capacity"]

    # Extreme +11% relative overshoot on ("b", "a") with capacity 1e-16:
    # -0.9 + (1e-16 - (-0.9)) == 1.1102230246251565e-16 > 1e-16.
    G_extreme = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.9}),
            ("a", "b", {"capacity": 0.9}),
            ("b", "t", {"capacity": 0.9}),
            ("s", "x", {"capacity": 1.0}),
            ("x", "b", {"capacity": 1.0}),
            ("b", "a", {"capacity": 1e-16}),
            ("a", "y", {"capacity": 1.0}),
            ("y", "t", {"capacity": 1.0}),
        ]
    )
    R_extreme = _assert_preflow_push_float_invariants(
        G_extreme, "s", "t", expected_value=1.8
    )
    assert R_extreme["b"]["a"]["flow"] == R_extreme["b"]["a"]["capacity"]


def test_preflow_push_stranded_float_excess_relabel_empty():
    # 0.1 + 0.2 + 0.3 == 0.6000000000000001; pushing 1e-18 to t leaves stranded
    # excess at u after returning 0.1, 0.2, 0.3, exhausting all residual edges.
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.1}),
            ("s", "b", {"capacity": 0.2}),
            ("s", "c", {"capacity": 0.3}),
            ("a", "u", {"capacity": 0.1}),
            ("b", "u", {"capacity": 0.2}),
            ("c", "u", {"capacity": 0.3}),
            ("u", "t", {"capacity": 1e-18}),
        ]
    )
    R = _assert_preflow_push_float_invariants(G, "s", "t", expected_value=1e-18)
    assert R.graph["flow_value"] == 1e-18


def test_preflow_push_stranded_float_excess_phase2_height_bound():
    # Without global relabeling, stranded excess bouncing between u and x must
    # deactivate instead of indexing levels[2 * n] (IndexError).
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.1}),
            ("s", "b", {"capacity": 0.2}),
            ("a", "u", {"capacity": 0.1}),
            ("b", "u", {"capacity": 0.2}),
            ("u", "x", {"capacity": 1.0}),
            ("x", "t", {"capacity": 1e-18}),
        ]
    )
    R = _assert_preflow_push_float_invariants(
        G, "s", "t", expected_value=1e-18, global_relabel_freq=None
    )
    assert R.graph["flow_value"] == 1e-18


def test_preflow_push_stranded_float_excess_global_relabel_unreachable_sink():
    # Float absorption of 1e-18 at b causes b->a to saturate during Phase 2
    # before global_relabel(False), making t unreachable from s (KeyError: 't').
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1.0}),
            ("a", "b", {"capacity": 1.0}),
            ("b", "t", {"capacity": 1e-18}),
        ]
    )
    G.add_nodes_from(["p", "q"])
    R = _assert_preflow_push_float_invariants(G, "s", "t", expected_value=1e-18)
    assert R.graph["flow_value"] == 1e-18


@pytest.mark.parametrize("big_cap", [(1 << 54) + 3, 1 << 54])
def test_preflow_push_mixed_large_int_and_float_exact_conservation(big_cap):
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": big_cap}),
            ("a", "t", {"capacity": 0.5}),
        ]
    )
    R = preflow_push(G, "s", "t")
    assert R.graph["flow_value"] == 0.5
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]
    assert R.nodes["a"]["excess"] == 0
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["s"]["a"]) == Fraction(1, 2)
    assert _exact_fraction(fd["a"]["t"]) == Fraction(1, 2)

    # Multi-step excess subtraction must keep >2**53 exactness across pushes.
    G_multi = nx.DiGraph(
        [
            ("s", "a", {"capacity": big_cap + 4}),
            ("a", "t1", {"capacity": 4.0}),
            ("a", "t2", {"capacity": 0.5}),
            ("t1", "t", {"capacity": 10.0}),
            ("t2", "t", {"capacity": 10.0}),
        ]
    )
    R_multi = preflow_push(G_multi, "s", "t")
    assert R_multi.graph["flow_value"] == 4.5
    fd_multi = build_flow_dict(G_multi, R_multi)
    assert _exact_fraction(fd_multi["s"]["a"]) == Fraction(9, 2)
    assert _exact_fraction(fd_multi["a"]["t1"]) + _exact_fraction(
        fd_multi["a"]["t2"]
    ) == Fraction(9, 2)


def test_preflow_push_multitype_numpy_decimal_fraction():
    # Decimal reverse-cancel and mixed int/Decimal preserve Decimal.
    G_dec = nx.DiGraph(
        [
            ("s", "a", {"capacity": Decimal("0.5")}),
            ("a", "b", {"capacity": Decimal("1.0")}),
            ("b", "t", {"capacity": Decimal("0.5")}),
            ("s", "x", {"capacity": Decimal("0.5")}),
            ("x", "b", {"capacity": Decimal("0.5")}),
            ("a", "y", {"capacity": Decimal("0.5")}),
            ("y", "t", {"capacity": Decimal("0.5")}),
        ]
    )
    R_dec = preflow_push(G_dec, "s", "t")
    assert R_dec.graph["flow_value"] == Decimal("1.0")
    assert type(R_dec.graph["flow_value"]) is Decimal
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
    R_frac = preflow_push(G_frac, "s", "t")
    assert R_frac.graph["flow_value"] == Fraction(1, 1)
    assert type(R_frac.graph["flow_value"]) is Fraction
    assert type(R_frac["a"]["b"]["flow"]) is Fraction
    assert type(R_frac["b"]["a"]["flow"]) is Fraction

    np = pytest.importorskip("numpy")

    # np.uint8 undirected & antiparallel cancellation without overflow warnings.
    G_u8 = nx.Graph(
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
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_u8 = preflow_push(G_u8, "s", "t")
    assert R_u8.graph["flow_value"] == 6

    # np.int8 excess sum > 127 (both built and prebuilt residual) without overflow.
    G_i8 = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.int8(100)}),
            ("s", "b", {"capacity": np.int8(100)}),
            ("a", "c", {"capacity": np.int8(100)}),
            ("b", "c", {"capacity": np.int8(100)}),
            ("c", "t", {"capacity": np.int8(120)}),
        ]
    )
    R_i8_raw = nx.DiGraph()
    for u, v, d in G_i8.edges(data=True):
        R_i8_raw.add_edge(u, v, capacity=d["capacity"])
        R_i8_raw.add_edge(v, u, capacity=np.int8(0))
    R_i8_raw.graph["inf"] = 1000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_i8 = preflow_push(G_i8, "s", "t")
        R_i8_pre = preflow_push(G_i8, "s", "t", residual=R_i8_raw)
    assert R_i8.graph["flow_value"] == 120
    assert R_i8_pre.graph["flow_value"] == 120

    # np.int64 > 2**53 preserves exact precision and dtype.
    big_i64 = np.int64((1 << 55) + 1)
    G_i64 = nx.DiGraph(
        [
            ("s", "a", {"capacity": big_i64}),
            ("a", "b", {"capacity": np.int64(2) * big_i64}),
            ("b", "t", {"capacity": big_i64}),
            ("s", "x", {"capacity": big_i64}),
            ("x", "b", {"capacity": big_i64}),
            ("a", "y", {"capacity": big_i64}),
            ("y", "t", {"capacity": big_i64}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_i64 = preflow_push(G_i64, "s", "t")
    assert R_i64.graph["flow_value"] == np.int64(2) * big_i64
    assert type(R_i64.graph["flow_value"]) is np.int64
    assert type(R_i64["a"]["b"]["flow"]) is np.int64

    # np.int64 > 2**53 mixed with float 0.5 preserves exact conservation.
    G_i64_flt = nx.DiGraph(
        [
            ("s", "a", {"capacity": big_i64}),
            ("a", "t", {"capacity": 0.5}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_i64_flt = preflow_push(G_i64_flt, "s", "t")
    assert R_i64_flt.graph["flow_value"] == 0.5
    fd_i64_flt = build_flow_dict(G_i64_flt, R_i64_flt)
    assert _exact_fraction(fd_i64_flt["s"]["a"]) == Fraction(1, 2)
    assert _exact_fraction(fd_i64_flt["a"]["t"]) == Fraction(1, 2)

    # np.float32 mixed with large int > 2**24 preserves exactness.
    big_25 = (1 << 25) + 3
    G_f32 = nx.DiGraph(
        [
            ("s", "a", {"capacity": big_25}),
            ("a", "t", {"capacity": np.float32(0.5)}),
            ("a", "b", {"capacity": 1 << 25}),
            ("b", "t", {"capacity": 1 << 25}),
            ("a", "c", {"capacity": np.float32(10.0)}),
            ("c", "t", {"capacity": np.float32(10.0)}),
        ]
    )
    R_f32_raw = nx.DiGraph()
    for u, v, d in G_f32.edges(data=True):
        R_f32_raw.add_edge(u, v, capacity=d["capacity"])
        R_f32_raw.add_edge(v, u, capacity=0)
    R_f32_raw.graph["inf"] = 3 * (big_25 + (1 << 25) + 21)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_f32 = preflow_push(G_f32, "s", "t")
        R_f32_pre = preflow_push(G_f32, "s", "t", residual=R_f32_raw)
    for R_cur in (R_f32, R_f32_pre):
        assert R_cur.graph["flow_value"] == big_25
        fd_cur = build_flow_dict(G_f32, R_cur)
        assert _exact_fraction(fd_cur["s"]["a"]) == Fraction(big_25)
        assert _exact_fraction(fd_cur["a"]["c"]) == Fraction(5, 2)


def test_preflow_push_prebuilt_residual_narrow_float_comparison():
    np = pytest.importorskip("numpy")

    # Prebuilt residual mixing int > narrow-float exact int limit with exact
    # power-of-two narrow float capacity must not over-push via lossy min().
    for limit_bits, dtype in ((24, np.float32), (11, np.float16)):
        cap_f = dtype(1 << limit_bits)
        cap_i = (1 << limit_bits) + 1
        G = nx.DiGraph(
            [("s", "a", {"capacity": cap_i}), ("a", "t", {"capacity": cap_f})]
        )
        R_raw = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_raw.add_edge(v, u, capacity=0, flow=0)
        R_raw.graph["inf"] = 1 << (limit_bits + 2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R = preflow_push(G, "s", "t", residual=R_raw)
        assert R.graph["flow_value"] == (1 << limit_bits)
        assert R["a"]["t"]["flow"] == cap_f
        assert R["s"]["a"]["flow"] == (1 << limit_bits)
        assert R.nodes["a"]["excess"] == 0

    # Prebuilt residual mixing int > 2**53 with narrow float capacities must
    # neither warn on overflow cast nor fail when excess becomes a Fraction.
    big = (1 << 54) + 3
    for dtype in (np.float32, np.float16):
        G = nx.DiGraph(
            [
                ("s", "a", {"capacity": big}),
                ("a", "t", {"capacity": dtype(0.5)}),
                ("a", "c", {"capacity": dtype(10.0)}),
                ("c", "t", {"capacity": dtype(10.0)}),
            ]
        )
        R_raw = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_raw.add_edge(v, u, capacity=0, flow=0)
        R_raw.graph["inf"] = 1 << 55
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R = preflow_push(G, "s", "t", residual=R_raw)
        assert R.graph["flow_value"] == 10.5
        assert R.nodes["a"]["excess"] == 0
        assert R.nodes["c"]["excess"] == 0
        fd = build_flow_dict(G, R)
        assert _exact_fraction(fd["s"]["a"]) == Fraction(21, 2)
        assert _exact_fraction(fd["a"]["t"]) == Fraction(1, 2)
        assert _exact_fraction(fd["a"]["c"]) == Fraction(10, 1)
        assert _exact_fraction(fd["c"]["t"]) == Fraction(10, 1)

    # Antiparallel prebuilt residual where a huge integer reverse flow is
    # compared against a narrow-float capacity must not warn on overflow cast.
    G_anti = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "b", {"capacity": big}),
            ("b", "a", {"capacity": np.float16(10.0)}),
            ("b", "t", {"capacity": np.float16(1.0)}),
        ]
    )
    R_anti_raw = nx.DiGraph()
    for u, v, d in G_anti.edges(data=True):
        if R_anti_raw.has_edge(u, v):
            R_anti_raw[u][v]["capacity"] = d["capacity"]
        else:
            R_anti_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
        if not R_anti_raw.has_edge(v, u):
            R_anti_raw.add_edge(v, u, capacity=0, flow=0)
    R_anti_raw.graph["inf"] = 1 << 55
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_anti = preflow_push(G_anti, "s", "t", residual=R_anti_raw)
    assert R_anti.graph["flow_value"] == 1.0
    assert R_anti.nodes["a"]["excess"] == 0
    assert R_anti.nodes["b"]["excess"] == 0
    fd_anti = build_flow_dict(G_anti, R_anti)
    assert _exact_fraction(fd_anti["s"]["a"]) == Fraction(1, 1)
    assert _exact_fraction(fd_anti["a"]["b"]) == Fraction(1, 1)
    assert _exact_fraction(fd_anti["b"]["a"]) == Fraction(0, 1)
    assert _exact_fraction(fd_anti["b"]["t"]) == Fraction(1, 1)

    # Partial-fill prebuilt residuals where flow < capacity would falsely look
    # saturated under narrow-float rounding (or compare Fraction vs float16).
    for first_cap, edge_cap, second_cap, expected_total in (
        ((1 << 25) - 1, np.float32(1 << 25), 1, Fraction((1 << 25) + 1, 1)),
        (
            Fraction((1 << 13) - 1, 2),
            np.float16(1 << 12),
            Fraction(1, 2),
            Fraction((1 << 12) + 1, 1),
        ),
        (Fraction(1, 3), np.float16(1.0), Fraction(1, 3), Fraction(5, 3)),
    ):
        G_part = nx.DiGraph(
            [
                ("s", "a", {"capacity": first_cap}),
                ("a", "d", {"capacity": edge_cap}),
                ("d", "t", {"capacity": edge_cap}),
                ("s", "b", {"capacity": 2}),
                ("b", "t", {"capacity": 1}),
                ("b", "a", {"capacity": second_cap}),
            ]
        )
        R_part_raw = nx.DiGraph()
        for u, v, d in G_part.edges(data=True):
            R_part_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_part_raw.add_edge(v, u, capacity=0, flow=0)
        R_part_raw.graph["inf"] = 1 << 27
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R_part = preflow_push(G_part, "s", "t", residual=R_part_raw)
        assert _exact_fraction(R_part.graph["flow_value"]) == expected_total
        assert R_part.nodes["a"]["excess"] == 0
        assert R_part.nodes["b"]["excess"] == 0
        assert R_part.nodes["d"]["excess"] == 0
        fd_part = build_flow_dict(G_part, R_part)
        assert _exact_fraction(fd_part["a"]["d"]) == first_cap + second_cap
        assert _exact_fraction(fd_part["d"]["t"]) == first_cap + second_cap


def test_preflow_push_mixed_narrow_float_and_builtin_float_or_int():
    np = pytest.importorskip("numpy")

    # Plain preflow_push mixing builtin float (10000.5) with np.float16(10.0)
    # must not demote 10000.5 to float16 and violate flow conservation.
    G_flt = nx.DiGraph(
        [
            ("s", "a", {"capacity": 10000.5}),
            ("a", "t", {"capacity": np.float16(10.0)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_flt = preflow_push(G_flt, "s", "t")
    assert R_flt.graph["flow_value"] == 10.0
    assert R_flt.nodes["a"]["excess"] == 0
    for u, v, d in R_flt.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R_flt[v][u]["flow"] == -d["flow"]
    fd_flt = build_flow_dict(G_flt, R_flt)
    assert _exact_fraction(fd_flt["s"]["a"]) == Fraction(10, 1)
    assert _exact_fraction(fd_flt["a"]["t"]) == Fraction(10, 1)

    # Plain preflow_push mixing small int (600 <= float16 exact limit) with
    # np.float16(0.125) must not drop 0.125 via float16 demotion.
    G_int = nx.DiGraph(
        [
            ("s", "a", {"capacity": 600}),
            ("a", "t", {"capacity": np.float16(0.125)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_int = preflow_push(G_int, "s", "t")
    assert R_int.graph["flow_value"] == 0.125
    assert R_int.nodes["a"]["excess"] == 0
    for u, v, d in R_int.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R_int[v][u]["flow"] == -d["flow"]
    fd_int = build_flow_dict(G_int, R_int)
    assert _exact_fraction(fd_int["s"]["a"]) == Fraction(1, 8)
    assert _exact_fraction(fd_int["a"]["t"]) == Fraction(1, 8)


def test_preflow_push_prebuilt_residual_narrow_float_mixed_wide_float():
    np = pytest.importorskip("numpy")

    # Prebuilt residual mixing wide builtin float with narrow NumPy float must
    # neither emit overflow RuntimeWarning nor produce NaN excess.
    for cap_sa, cap_at, inf_val, check_exact_conservation in (
        (100000.0, np.float16(10.0), 300030.0, True),
        (1e10, np.float32(0.5), 3e10, True),
        (1e40, np.float32(10.0), 3e40, False),
    ):
        G = nx.DiGraph(
            [
                ("s", "a", {"capacity": cap_sa}),
                ("a", "t", {"capacity": cap_at}),
            ]
        )
        R_raw = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_raw.add_edge(v, u, capacity=0, flow=0)
        R_raw.graph["inf"] = inf_val
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R = preflow_push(G, "s", "t", residual=R_raw)
        assert R.graph["flow_value"] == float(cap_at)
        assert R.nodes["a"]["excess"] == 0
        for u, v, d in R.edges(data=True):
            assert math.isfinite(float(d["flow"]))
            assert d["flow"] <= d["capacity"]
            assert R[v][u]["flow"] == -d["flow"]
        if check_exact_conservation:
            fd = build_flow_dict(G, R)
            expected = _exact_fraction(cap_at)
            assert _exact_fraction(fd["s"]["a"]) == expected
            assert _exact_fraction(fd["a"]["t"]) == expected


def test_preflow_push_prebuilt_residual_narrow_float_mixed_exact_int_boundary():
    np = pytest.importorskip("numpy")

    # Prebuilt residual mixing int == narrow-float exact int limit with a
    # narrow float must not silently drop 1 unit via narrow-float rounding.
    for limit_bits, dtype in ((24, np.float32), (11, np.float16)):
        cap_i = 1 << limit_bits
        G = nx.DiGraph(
            [
                ("s", "a", {"capacity": cap_i}),
                ("s", "b", {"capacity": dtype(1.0)}),
                ("a", "c", {"capacity": cap_i}),
                ("b", "c", {"capacity": dtype(1.0)}),
                ("c", "t", {"capacity": cap_i + 1}),
            ]
        )
        R_raw = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_raw.add_edge(v, u, capacity=0, flow=0)
        R_raw.graph["inf"] = 1 << (limit_bits + 3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R = preflow_push(G, "s", "t", residual=R_raw)
        assert _exact_fraction(R.graph["flow_value"]) == Fraction(cap_i + 1)
        for node in ("a", "b", "c"):
            assert R.nodes[node]["excess"] == 0
        fd = build_flow_dict(G, R)
        assert _exact_fraction(fd["s"]["a"]) == Fraction(cap_i)
        assert _exact_fraction(fd["s"]["b"]) == Fraction(1)
        assert _exact_fraction(fd["c"]["t"]) == Fraction(cap_i + 1)

    # Prebuilt residual summing int <= float16 exact limit (2000) with
    # np.float16(65000.0) (== 64992.0) must not overflow float16 (max 65504) or warn.
    cap_f16 = np.float16(65000.0)
    expected_ovf = 2000 + int(cap_f16)
    G_ovf = nx.DiGraph(
        [
            ("s", "a", {"capacity": 2000}),
            ("s", "b", {"capacity": cap_f16}),
            ("a", "c", {"capacity": 2000}),
            ("b", "c", {"capacity": cap_f16}),
            ("c", "t", {"capacity": expected_ovf}),
        ]
    )
    R_ovf_raw = nx.DiGraph()
    for u, v, d in G_ovf.edges(data=True):
        R_ovf_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
        R_ovf_raw.add_edge(v, u, capacity=0, flow=0)
    R_ovf_raw.graph["inf"] = 3 * (2 * expected_ovf)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_ovf = preflow_push(G_ovf, "s", "t", residual=R_ovf_raw)
    assert _exact_fraction(R_ovf.graph["flow_value"]) == Fraction(expected_ovf)
    for node in ("a", "b", "c"):
        assert R_ovf.nodes[node]["excess"] == 0
    fd_ovf = build_flow_dict(G_ovf, R_ovf)
    assert _exact_fraction(fd_ovf["s"]["a"]) == Fraction(2000)
    assert _exact_fraction(fd_ovf["s"]["b"]) == Fraction(int(cap_f16))
    assert _exact_fraction(fd_ovf["c"]["t"]) == Fraction(expected_ovf)


def test_preflow_push_prebuilt_residual_float_cap_narrow_partial_flow():
    np = pytest.importorskip("numpy")

    # Direct helper check: cap = 100.001 (float) with partial flow np.float16(100.0)
    # must agree between _lt_residual, _add_sub_residual, and _augment_residual_edge
    # without zero-flow push or false saturation.
    cap = 100.001
    part = np.float16(100.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _lt_residual(part, cap) is True
        rem = _add_sub_residual(cap, part, subtract=True)
        assert rem > 0
        assert rem == pytest.approx(0.001, rel=0, abs=1e-12)

        af = {"capacity": cap, "flow": part}
        ar = {"capacity": 0, "flow": -part}
        assert _augment_residual_edge(af, ar, 0.0005) is False
        assert af["flow"] == pytest.approx(100.0005, rel=0, abs=1e-12)
        assert ar["flow"] == -af["flow"]
        rem2 = _add_sub_residual(cap, af["flow"], subtract=True)
        assert _augment_residual_edge(af, ar, rem2) is True
        assert af["flow"] == cap
        assert ar["flow"] == -cap

    # End-to-end prebuilt residual reaching partial flow np.float16(100.0) on
    # float capacity 100.001.
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float16(100.0)}),
            ("a", "d", {"capacity": 100.001}),
            ("d", "t", {"capacity": 100.001}),
            ("s", "b", {"capacity": 1.0}),
            ("b", "t", {"capacity": 0.5}),
            ("b", "a", {"capacity": 0.5}),
        ]
    )
    R_raw = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
        R_raw.add_edge(v, u, capacity=0, flow=0)
    R_raw.graph["inf"] = 1000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = preflow_push(G, "s", "t", residual=R_raw)
    assert R.graph["flow_value"] == pytest.approx(100.501, rel=0, abs=1e-12)
    for node in ("a", "b", "d"):
        assert R.nodes[node]["excess"] == 0
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]
    fd = build_flow_dict(G, R)
    assert fd["s"]["a"] + fd["b"]["a"] == pytest.approx(100.001, rel=0, abs=1e-12)
    assert fd["b"]["t"] + fd["b"]["a"] == pytest.approx(fd["s"]["b"], rel=0, abs=1e-12)
    assert fd["a"]["d"] == pytest.approx(100.001, rel=0, abs=1e-12)
    assert fd["d"]["t"] == pytest.approx(100.001, rel=0, abs=1e-12)


@pytest.mark.parametrize("bad_freq", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
def test_preflow_push_global_relabel_freq_nan(bad_freq):
    G = nx.DiGraph([(1, 2, {"capacity": 1})])
    with pytest.raises(nx.NetworkXError, match="nonnegative"):
        preflow_push(G, 1, 2, global_relabel_freq=bad_freq)


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
def test_flow_large_fraction_mixed_float_conservation(flow_func):
    big_frac = Fraction((1 << 55) + 1, 2)
    cap_bt = Fraction(18014398509481985)
    G = nx.DiGraph(
        [
            ("s", "x", {"capacity": big_frac}),
            ("x", "a", {"capacity": big_frac}),
            ("s", "c", {"capacity": 1.6}),
            ("c", "t", {"capacity": 1.0}),
            ("c", "a", {"capacity": 0.6}),
            ("a", "b", {"capacity": Fraction(1 << 55)}),
            ("b", "t", {"capacity": cap_bt}),
        ]
    )
    R = flow_func(G, "s", "t")
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["a"]["b"]) == Fraction(18014398509481985)
    for node in G:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(fd[node][v]) for v in G.successors(node))
        assert inflow == outflow

    # Also cover float push arriving before large Fraction push on a large-Fraction edge.
    G_aug = nx.DiGraph(
        [
            ("s", "a", {"capacity": 0.6}),
            ("s", "c", {"capacity": big_frac}),
            ("c", "a", {"capacity": big_frac}),
            ("a", "b", {"capacity": cap_bt}),
            ("b", "t", {"capacity": cap_bt}),
            ("a", "d", {"capacity": 1}),
            ("d", "t", {"capacity": 1}),
        ]
    )
    R_aug = flow_func(G_aug, "s", "t")
    fd_aug = build_flow_dict(G_aug, R_aug)
    for node in G_aug:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd_aug[u][node]) for u in G_aug.predecessors(node))
        outflow = sum(_exact_fraction(fd_aug[node][v]) for v in G_aug.successors(node))
        assert inflow == outflow
    assert _exact_fraction(fd_aug["a"]["b"]) + _exact_fraction(
        fd_aug["a"]["d"]
    ) == big_frac + Fraction(0.6)


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
def test_flow_float_cap_large_fraction_subsequent_unit_push_conservation(flow_func):
    for big, flt, cap_at in (
        (Fraction(1 << 54), 4.0, float(1 << 55)),
        (Fraction((1 << 53) + 2), 2.0, float(1 << 54)),
    ):
        G = nx.DiGraph(
            [
                ("s", "x", {"capacity": big}),
                ("x", "a", {"capacity": big}),
                ("s", "y", {"capacity": flt}),
                ("y", "a", {"capacity": flt}),
                ("s", "z", {"capacity": 1}),
                ("z", "a", {"capacity": 1}),
                ("a", "t", {"capacity": cap_at}),
            ]
        )
        R = flow_func(G, "s", "t")
        flow_dict = build_flow_dict(G, R)
        expected = big + Fraction(flt) + 1
        assert _exact_fraction(flow_dict["a"]["t"]) == expected
        if flow_func is preflow_push:
            assert _exact_fraction(R.graph["flow_value"]) == expected
        for node in G:
            if node in ("s", "t"):
                continue
            inflow = sum(
                _exact_fraction(flow_dict[u][node]) for u in G.predecessors(node)
            )
            outflow = sum(
                _exact_fraction(flow_dict[node][v]) for v in G.successors(node)
            )
            assert inflow == outflow


def test_augment_residual_edge_float_cap_no_large_float_demotion():
    for big, flt, cap in (
        (Fraction(1 << 54), 4.0, float(1 << 55)),
        (Fraction((1 << 53) + 2), 2.0, float(1 << 54)),
    ):
        attr_fwd = {"capacity": cap, "flow": 0}
        attr_rev = {"capacity": 0, "flow": 0}
        assert not _augment_residual_edge(attr_fwd, attr_rev, big)
        assert not _augment_residual_edge(attr_fwd, attr_rev, flt)
        assert isinstance(attr_fwd["flow"], (Integral, Fraction))
        assert isinstance(attr_rev["flow"], (Integral, Fraction))
        assert not _augment_residual_edge(attr_fwd, attr_rev, 1)
        expected = big + Fraction(flt) + 1
        assert _exact_fraction(attr_fwd["flow"]) == expected
        assert _exact_fraction(attr_rev["flow"]) == -expected


def test_augment_residual_edge_numpy_float_cap_no_large_float_demotion():
    np = pytest.importorskip("numpy")
    for cap, flt in (
        (np.float64(1 << 55), np.float64(4.0)),
        (np.float32(1 << 55), np.float32(4.0)),
    ):
        attr_fwd = {"capacity": cap, "flow": 0}
        attr_rev = {"capacity": 0, "flow": 0}
        assert not _augment_residual_edge(attr_fwd, attr_rev, Fraction(1 << 54))
        assert not _augment_residual_edge(attr_fwd, attr_rev, flt)
        assert isinstance(attr_fwd["flow"], (Integral, Fraction))
        assert isinstance(attr_rev["flow"], (Integral, Fraction))
        assert not _augment_residual_edge(attr_fwd, attr_rev, 1)
        assert _exact_fraction(attr_fwd["flow"]) == Fraction((1 << 54) + 5)
        assert _exact_fraction(attr_rev["flow"]) == Fraction(-((1 << 54) + 5))


def test_augment_residual_edge_saturated_no_large_float_demotion():
    for cap, push in (
        (float(1 << 54), Fraction(1 << 54)),
        (float(1 << 54), 1 << 54),
        (1 << 54, float(1 << 54)),
    ):
        attr_fwd = {"capacity": cap, "flow": 0}
        attr_rev = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(attr_fwd, attr_rev, push) is True
        assert isinstance(attr_fwd["flow"], (Integral, Fraction))
        assert isinstance(attr_rev["flow"], (Integral, Fraction))
        assert _exact_fraction(attr_fwd["flow"]) == Fraction(1 << 54)
        assert _exact_fraction(attr_rev["flow"]) == Fraction(-(1 << 54))
        assert _augment_residual_edge(attr_rev, attr_fwd, 1) is False
        assert _exact_fraction(attr_fwd["flow"]) == Fraction((1 << 54) - 1)
        assert _exact_fraction(attr_rev["flow"]) == Fraction(-((1 << 54) - 1))


def test_augment_residual_edge_numpy_saturated_no_large_float_demotion():
    np = pytest.importorskip("numpy")
    for cap, push in (
        (np.float64(1 << 54), Fraction(1 << 54)),
        (np.float64(1 << 54), 1 << 54),
        (np.float32(1 << 54), Fraction(1 << 54)),
        (np.float32(1 << 54), 1 << 54),
        (1 << 54, np.float64(1 << 54)),
        (1 << 54, np.float32(1 << 54)),
    ):
        attr_fwd = {"capacity": cap, "flow": 0}
        attr_rev = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(attr_fwd, attr_rev, push) is True
        assert isinstance(attr_fwd["flow"], (Integral, Fraction))
        assert isinstance(attr_rev["flow"], (Integral, Fraction))
        assert _exact_fraction(attr_fwd["flow"]) == Fraction(1 << 54)
        assert _exact_fraction(attr_rev["flow"]) == Fraction(-(1 << 54))
        assert _augment_residual_edge(attr_rev, attr_fwd, 1) is False
        assert _exact_fraction(attr_fwd["flow"]) == Fraction((1 << 54) - 1)
        assert _exact_fraction(attr_rev["flow"]) == Fraction(-((1 << 54) - 1))

    # Narrow float32 at 1 << 25 mixed with exact int/Fraction also preserves exact reverse cancel.
    for cap, push in (
        (np.float32(1 << 25), Fraction(1 << 25)),
        (np.float32(1 << 25), 1 << 25),
        (1 << 25, np.float32(1 << 25)),
    ):
        attr_fwd = {"capacity": cap, "flow": 0}
        attr_rev = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(attr_fwd, attr_rev, push) is True
        assert _augment_residual_edge(attr_rev, attr_fwd, 1) is False
        assert _exact_fraction(attr_fwd["flow"]) == Fraction((1 << 25) - 1)
        assert _exact_fraction(attr_rev["flow"]) == Fraction(-((1 << 25) - 1))


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
@pytest.mark.parametrize("cap_kind", ["float", "np_float64", "np_float32", "int_cap"])
def test_flow_saturated_large_float_reverse_cancel_conservation(flow_func, cap_kind):
    if cap_kind.startswith("np_"):
        np = pytest.importorskip("numpy")
    if cap_kind == "float":
        cap_sa, cap_ab, cap_bt = Fraction(1 << 54), float(1 << 54), Fraction(1 << 54)
    elif cap_kind == "np_float64":
        cap_sa, cap_ab, cap_bt = (
            Fraction(1 << 54),
            np.float64(1 << 54),
            Fraction(1 << 54),
        )
    elif cap_kind == "np_float32":
        cap_sa, cap_ab, cap_bt = (
            Fraction(1 << 54),
            np.float32(1 << 54),
            Fraction(1 << 54),
        )
    else:
        cap_sa, cap_ab, cap_bt = float(1 << 54), 1 << 54, float(1 << 54)

    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": cap_sa}),
            ("a", "b", {"capacity": cap_ab}),
            ("b", "t", {"capacity": cap_bt}),
            ("s", "x", {"capacity": 1}),
            ("x", "b", {"capacity": 1}),
            ("a", "y", {"capacity": 1}),
            ("y", "t", {"capacity": 1}),
        ]
    )
    R = flow_func(G, "s", "t")
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["a"]["b"]) == Fraction((1 << 54) - 1)
    assert _exact_fraction(fd["s"]["x"]) == Fraction(1)
    assert _exact_fraction(fd["a"]["y"]) == Fraction(1)
    for node in G:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(fd[node][v]) for v in G.successors(node))
        assert inflow == outflow


def test_minimum_cut_prebuilt_residual_narrow_float_precision():
    np = pytest.importorskip("numpy")

    cap_sa = (1 << 25) - 1
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": cap_sa}),
            ("a", "d", {"capacity": np.float32(1 << 25)}),
            ("d", "t", {"capacity": np.float32(1 << 25)}),
        ]
    )
    R_raw = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
        R_raw.add_edge(v, u, capacity=0, flow=0)
    R_raw.graph["inf"] = 1 << 27

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cut_val, part = nx.minimum_cut(
            G, "s", "t", residual=R_raw, flow_func=preflow_push
        )
    assert cut_val == cap_sa
    assert part == ({"s"}, {"a", "d", "t"})
    cut_cap = sum(G[u][v]["capacity"] for u, v in compute_cutset(G, part))
    assert cut_cap == cut_val


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
@pytest.mark.parametrize(
    ("big_cap", "extra_cap"),
    [
        pytest.param(1 << 54, 0.5, id="int_and_small_float"),
        pytest.param(1 << 54, float(1 << 54), id="int_and_large_float"),
        pytest.param(Fraction(1 << 54), 0.5, id="fraction_and_small_float"),
        pytest.param(1 << 53, 0.5, id="int_2p53_and_small_float"),
        pytest.param(1 << 52, 0.5, id="int_2p52_and_small_float"),
        pytest.param(Fraction(1 << 52), 0.5, id="fraction_2p52_and_small_float"),
        pytest.param(100, float(1 << 54), id="small_int_and_large_float"),
        pytest.param(1 << 54, 1e308, id="int_and_huge_float"),
    ],
)
def test_flow_infinite_edge_large_exact_mixed_float_conservation(
    flow_func, big_cap, extra_cap
):
    G = nx.DiGraph(
        [
            ("s", "x", {"capacity": 1}),
            ("x", "b", {"capacity": 1}),
            ("s", "b"),  # default infinite capacity
            ("b", "t", {"capacity": big_cap}),
            ("u", "v", {"capacity": extra_cap}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        R = flow_func(G, "s", "t")
    expected = Fraction(big_cap)
    assert _exact_fraction(R.graph["flow_value"]) == expected
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["b"]["t"]) == expected
    for node in G:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(fd[node][v]) for v in G.successors(node))
        assert inflow == outflow
    assert isinstance(R.graph["inf"], (Integral, Fraction))


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
def test_flow_infinite_edge_large_exact_mixed_numpy_float64_huge_no_warning(flow_func):
    np = pytest.importorskip("numpy")

    big_cap = 1 << 54
    G = nx.DiGraph(
        [
            ("s", "x", {"capacity": 1}),
            ("x", "b", {"capacity": 1}),
            ("s", "b"),  # default infinite capacity
            ("b", "t", {"capacity": big_cap}),
            ("u", "v", {"capacity": np.float64(1e308)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t")
    expected = Fraction(big_cap)
    assert _exact_fraction(R.graph["flow_value"]) == expected
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["b"]["t"]) == expected
    for node in G:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(fd[node][v]) for v in G.successors(node))
        assert inflow == outflow
    assert isinstance(R.graph["inf"], (Integral, Fraction))


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
def test_flow_large_int_float_mixed_numpy_float16_no_warning(flow_func):
    np = pytest.importorskip("numpy")

    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1 << 54}),
            ("a", "b", {"capacity": float(1 << 54)}),
            ("b", "t", {"capacity": np.float16(100.0)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t")
    assert R.graph["flow_value"] == 100.0
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["s"]["a"]) == Fraction(100)
    assert _exact_fraction(fd["a"]["b"]) == Fraction(100)
    assert _exact_fraction(fd["b"]["t"]) == Fraction(100)


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
@pytest.mark.parametrize("small_cap", [1, Fraction(1, 3)])
@pytest.mark.parametrize("prebuilt", [False, True])
def test_flow_large_float_mixed_small_exact_conservation_and_mincut(
    flow_func, small_cap, prebuilt
):
    big = float(1 << 54)
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "b", {"capacity": big}),
            ("b", "t", {"capacity": big}),
            ("s", "x", {"capacity": small_cap}),
            ("x", "b", {"capacity": small_cap}),
            ("a", "y", {"capacity": small_cap}),
            ("y", "t", {"capacity": small_cap}),
        ]
    )
    kwargs = {}
    if prebuilt:
        R_raw = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_raw.add_edge(v, u, capacity=0, flow=0)
        R_raw.graph["inf"] = 1 << 58
        kwargs["residual"] = R_raw

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        R = flow_func(G, "s", "t", **kwargs)
    expected = Fraction(1 << 54) + Fraction(small_cap)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["a"]["b"]) == Fraction(1 << 54) - Fraction(small_cap)
    if not prebuilt or flow_func is preflow_push:
        assert _exact_fraction(R.graph["flow_value"]) == expected
    for node in G:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(fd[node][v]) for v in G.successors(node))
        assert inflow == outflow

    if not prebuilt:
        cut_val, part = nx.minimum_cut(G, "s", "t", flow_func=flow_func)
        cut_cap = sum(
            _exact_fraction(G[u][v]["capacity"]) for u, v in compute_cutset(G, part)
        )
        assert _exact_fraction(cut_val) == expected
        assert cut_cap == _exact_fraction(cut_val)


def test_augment_residual_edge_large_float_mixed_small_exact():
    for small in (1, Fraction(1, 3)):
        attr_fwd = {"capacity": 0, "flow": -float(1 << 54)}
        attr_rev = {"capacity": float(1 << 54), "flow": float(1 << 54)}
        assert _augment_residual_edge(attr_fwd, attr_rev, small) is False
        assert _exact_fraction(attr_rev["flow"]) == Fraction(1 << 54) - Fraction(small)
        assert _exact_fraction(attr_fwd["flow"]) == -_exact_fraction(attr_rev["flow"])


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
def test_flow_numpy_float64_huge_capacity_no_warning(flow_func):
    np = pytest.importorskip("numpy")

    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float64(1e308)}),
            ("a", "t", {"capacity": np.float64(1e308)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        R = flow_func(G, "s", "t")
    assert R.graph["flow_value"] == 1e308


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
@pytest.mark.parametrize("directed", [True, False])
def test_flow_numpy_float64_finite_inf_overflow_no_warning(flow_func, directed):
    np = pytest.importorskip("numpy")

    if directed:
        G = nx.DiGraph(
            [
                ("s", "a", {"capacity": np.float64(5.0e307)}),
                ("s", "b", {"capacity": float("inf")}),
                ("b", "a", {"capacity": float("inf")}),
                ("a", "t", {"capacity": np.float64(1.0)}),
            ]
        )
    else:
        G = nx.Graph(
            [
                ("s", "a", {"capacity": np.float64(5.0e307)}),
                ("a", "b", {"capacity": float("inf")}),
                ("s", "b", {"capacity": np.float64(1.0)}),
                ("b", "t", {"capacity": np.float64(1.0)}),
            ]
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t")
    assert R.graph["flow_value"] == 1.0
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
@pytest.mark.parametrize(
    ("big", "small_cap"),
    [
        pytest.param(float(1 << 53), 1, id="2p53_int1"),
        pytest.param(float(1 << 53), Fraction(1, 3), id="2p53_frac1_3"),
        pytest.param(float((1 << 53) - 1), 2, id="2p53_minus_1_int2"),
    ],
)
@pytest.mark.parametrize("prebuilt", [False, True])
def test_flow_float_2p53_boundary_exact_conservation_and_mincut(
    flow_func, big, small_cap, prebuilt
):
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "b", {"capacity": big}),
            ("b", "t", {"capacity": big}),
            ("s", "x", {"capacity": small_cap}),
            ("x", "b", {"capacity": small_cap}),
            ("a", "y", {"capacity": small_cap}),
            ("y", "t", {"capacity": small_cap}),
        ]
    )
    kwargs = {}
    if prebuilt:
        R_raw = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_raw.add_edge(v, u, capacity=0, flow=0)
        R_raw.graph["inf"] = 1 << 58
        kwargs["residual"] = R_raw

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        R = flow_func(G, "s", "t", **kwargs)
    expected = Fraction(big) + Fraction(small_cap)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["a"]["b"]) == Fraction(big) - Fraction(small_cap)
    if not prebuilt or flow_func is preflow_push:
        assert _exact_fraction(R.graph["flow_value"]) == expected
    for node in G:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(fd[node][v]) for v in G.successors(node))
        assert inflow == outflow

    if not prebuilt:
        cut_val, part = nx.minimum_cut(G, "s", "t", flow_func=flow_func)
        cut_cap = sum(
            _exact_fraction(G[u][v]["capacity"]) for u, v in compute_cutset(G, part)
        )
        assert _exact_fraction(cut_val) == expected
        assert cut_cap == _exact_fraction(cut_val)


@pytest.mark.parametrize(
    "flow_func",
    [preflow_push, edmonds_karp, dinitz, shortest_augmenting_path, boykov_kolmogorov],
)
@pytest.mark.parametrize("prebuilt", [False, True])
def test_flow_float_sum_crossing_2p53_merge_exact_conservation(flow_func, prebuilt):
    big = float((1 << 53) - 1)
    small_cap = 2
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("s", "x", {"capacity": small_cap}),
            ("x", "a", {"capacity": small_cap}),
            ("a", "t", {"capacity": float(1 << 54)}),
        ]
    )
    kwargs = {}
    if prebuilt:
        R_raw = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            R_raw.add_edge(u, v, capacity=d["capacity"], flow=0)
            R_raw.add_edge(v, u, capacity=0, flow=0)
        R_raw.graph["inf"] = 1 << 58
        kwargs["residual"] = R_raw

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        R = flow_func(G, "s", "t", **kwargs)
    expected = Fraction((1 << 53) - 1) + Fraction(2)
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["a"]["t"]) == expected
    if not prebuilt or flow_func is preflow_push:
        assert _exact_fraction(R.graph["flow_value"]) == expected
    for node in G:
        if node in ("s", "t"):
            continue
        inflow = sum(_exact_fraction(fd[u][node]) for u in G.predecessors(node))
        outflow = sum(_exact_fraction(fd[node][v]) for v in G.successors(node))
        assert inflow == outflow

    if not prebuilt:
        cut_val, part = nx.minimum_cut(G, "s", "t", flow_func=flow_func)
        cut_cap = sum(
            _exact_fraction(G[u][v]["capacity"]) for u, v in compute_cutset(G, part)
        )
        assert _exact_fraction(cut_val) == expected
        assert cut_cap == _exact_fraction(cut_val)


def test_augment_and_add_sub_residual_2p53_boundary_exact():
    from networkx.algorithms.flow.utils import _add_sub_residual

    # At exactly 2**53, float64 ULP is already 2.0.
    assert _add_sub_residual(float(1 << 53), 1) == (1 << 53) + 1
    assert _add_sub_residual(float(1 << 53), 1, subtract=True) == (1 << 53) - 1
    assert _add_sub_residual(float(1 << 53), Fraction(1, 3), subtract=True) == (
        Fraction(1 << 53) - Fraction(1, 3)
    )
    # Sum crossing 2**53 from below: (2**53 - 1) + 2 == 2**53 + 1.
    assert _add_sub_residual(float((1 << 53) - 1), 2) == (1 << 53) + 1
    assert _add_sub_residual(2, float((1 << 53) - 1)) == (1 << 53) + 1

    for small in (1, Fraction(1, 3)):
        attr_fwd = {"capacity": 0, "flow": -float(1 << 53)}
        attr_rev = {"capacity": float(1 << 53), "flow": float(1 << 53)}
        assert _augment_residual_edge(attr_fwd, attr_rev, small) is False
        assert _exact_fraction(attr_rev["flow"]) == Fraction(1 << 53) - Fraction(small)
        assert _exact_fraction(attr_fwd["flow"]) == -_exact_fraction(attr_rev["flow"])

    attr_fwd = {"capacity": float(1 << 54), "flow": float((1 << 53) - 1)}
    attr_rev = {"capacity": 0, "flow": -float((1 << 53) - 1)}
    assert _augment_residual_edge(attr_fwd, attr_rev, 2) is False
    assert _exact_fraction(attr_fwd["flow"]) == Fraction((1 << 53) + 1)
    assert _exact_fraction(attr_rev["flow"]) == Fraction(-((1 << 53) + 1))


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


_ALL_FLOW_SOLVERS = [
    pytest.param(preflow_push, {}, id="preflow_push"),
    *_AUGMENTING_FLOW_FUNCS,
]


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize("cap", [6e307, 1e308])
@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
def test_flow_inf_sentinel_no_overflow_at_huge_float_capacity(
    flow_func, kwargs, cap, graph_cls
):
    G = graph_cls()
    G.add_edge("s", "a")
    G.add_edge("a", "t", capacity=cap)

    R = flow_func(G, "s", "t", **kwargs)
    assert isinstance(R.graph["inf"], (Integral, Fraction)) or math.isfinite(
        R.graph["inf"]
    )
    assert _exact_fraction(R.graph["flow_value"]) == Fraction(cap)
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["s"]["a"]) == Fraction(cap)
    assert _exact_fraction(fd["a"]["t"]) == Fraction(cap)
    for u, v, d in R.edges(data=True):
        assert d["flow"] <= d["capacity"]
        assert R[v][u]["flow"] == -d["flow"]


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize("cap", [6e307, 1e308])
def test_flow_unbounded_with_huge_unrelated_float_capacity(flow_func, kwargs, cap):
    G = nx.DiGraph()
    G.add_edge("s", "t")
    G.add_edge("a", "b", capacity=cap)

    with pytest.raises(nx.NetworkXUnbounded):
        flow_func(G, "s", "t", **kwargs)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_parallel_huge_float_paths_finite_sum_no_false_unbounded(
    flow_func, kwargs
):
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e308}),
            ("a", "t", {"capacity": 1e308}),
            ("s", "b", {"capacity": 1e308}),
            ("b", "t", {"capacity": 1e308}),
        ]
    )
    R = flow_func(G, "s", "t", **kwargs)
    expected = Fraction(1e308) * 2
    assert _exact_fraction(R.graph["flow_value"]) == expected
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["s"]["a"]) == Fraction(1e308)
    assert _exact_fraction(fd["s"]["b"]) == Fraction(1e308)
    assert _exact_fraction(fd["a"]["t"]) == Fraction(1e308)
    assert _exact_fraction(fd["b"]["t"]) == Fraction(1e308)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize(
    "edges",
    [
        [("s", "a", {"capacity": 10**400}), ("a", "t", {"capacity": 1.5})],
        [("a", "t", {"capacity": 1.5}), ("s", "a", {"capacity": 10**400})],
        [("s", "a", {"capacity": Fraction(10**400, 3)}), ("a", "t", {"capacity": 1.5})],
    ],
    ids=["huge_int_then_float", "float_then_huge_int", "huge_fraction_then_float"],
)
def test_flow_huge_exact_mixed_float_no_overflow(flow_func, kwargs, edges):
    G = nx.DiGraph(edges)
    R = flow_func(G, "s", "t", **kwargs)
    assert _exact_fraction(R.graph["flow_value"]) == Fraction(3, 2)
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["s"]["a"]) == Fraction(3, 2)
    assert _exact_fraction(fd["a"]["t"]) == Fraction(3, 2)


@pytest.mark.parametrize(
    "cap",
    [Decimal("1.5"), 10**400, Fraction(10**400, 3)],
    ids=["decimal", "huge_int", "huge_fraction"],
)
@pytest.mark.parametrize("cutoff", [None, float("inf")])
def test_shortest_augmenting_path_two_phase_non_float_types(cap, cutoff):
    # Direct edge s->t triggers Phase 2 immediately (n=2, m=1, d=1, height[s]=1 >= d).
    G_direct = nx.DiGraph([("s", "t", {"capacity": cap})])
    R_direct = shortest_augmenting_path(
        G_direct, "s", "t", two_phase=True, cutoff=cutoff
    )
    assert R_direct.graph["flow_value"] == cap

    # Multi-path graph exercising both Phase 1 and Phase 2 transition.
    G_multi = nx.DiGraph(
        [
            ("s", "t", {"capacity": cap}),
            ("s", "a", {"capacity": cap}),
            ("a", "b", {"capacity": cap}),
            ("b", "c", {"capacity": cap}),
            ("c", "t", {"capacity": cap}),
        ]
    )
    R_multi = shortest_augmenting_path(G_multi, "s", "t", two_phase=True, cutoff=cutoff)
    assert R_multi.graph["flow_value"] == 2 * cap


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
@pytest.mark.parametrize(
    "cutoff",
    [0, -1, -0.5, float("-inf"), float("nan"), Decimal("NaN"), Decimal("sNaN")],
    ids=["zero", "neg_int", "neg_float", "neg_inf", "float_nan", "dec_nan", "dec_snan"],
)
def test_augmenting_flow_nonpositive_or_nan_cutoff_returns_zero(
    flow_func, kwargs, cutoff
):
    G = nx.DiGraph([("s", "a", {"capacity": 5}), ("a", "t", {"capacity": 5})])
    R = flow_func(G, "s", "t", cutoff=cutoff, **kwargs)
    assert R.graph["flow_value"] == 0
    if flow_func is boykov_kolmogorov:
        assert R.graph["trees"] == ({"s": None}, {"t": None})
    for _, _, d in R.edges(data=True):
        assert d["flow"] == 0


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_numpy_narrow_scalar_cutoff(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    G_large = nx.DiGraph(
        [("s", "a", {"capacity": 70000}), ("a", "t", {"capacity": 70000})]
    )
    G_staged = nx.DiGraph(
        [
            ("s", "t", {"capacity": 1}),
            ("s", "a", {"capacity": 1}),
            ("a", "t", {"capacity": 1}),
            ("s", "b", {"capacity": 1}),
            ("b", "c", {"capacity": 1}),
            ("c", "t", {"capacity": 1}),
            ("s", "d", {"capacity": 1}),
            ("d", "e", {"capacity": 1}),
            ("e", "f", {"capacity": 1}),
            ("f", "t", {"capacity": 1}),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for cutoff in (
            np.float16(1.5),
            np.uint8(2),
            np.int8(2),
            np.float16("inf"),
            np.array(1.5, dtype=np.float16),
            np.array(2, dtype=np.uint8),
        ):
            R = flow_func(G_large, "s", "t", cutoff=cutoff, **kwargs)
            assert R.graph["flow_value"] == 70000

        for cutoff in (
            np.float16(1.5),
            np.uint8(2),
            np.array(1.5, dtype=np.float16),
        ):
            R_staged = flow_func(G_staged, "s", "t", cutoff=cutoff, **kwargs)
            assert R_staged.graph["flow_value"] == 2

        for cutoff in (
            np.float16("nan"),
            np.float16(0.0),
            np.float16(-1.5),
            np.float16("-inf"),
            np.uint8(0),
            np.int8(-1),
            np.array(float("nan"), dtype=np.float16),
        ):
            R_zero = flow_func(G_large, "s", "t", cutoff=cutoff, **kwargs)
            assert R_zero.graph["flow_value"] == 0
            if flow_func is boykov_kolmogorov:
                assert R_zero.graph["trees"] == ({"s": None}, {"t": None})
            for _, _, d in R_zero.edges(data=True):
                assert d["flow"] == 0

        G_dec = nx.DiGraph(
            [
                ("s", "t", {"capacity": Decimal("1.5")}),
                ("s", "a", {"capacity": Decimal("1.5")}),
                ("a", "b", {"capacity": Decimal("1.5")}),
                ("b", "t", {"capacity": Decimal("1.5")}),
            ]
        )
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            R_dec = flow_func(G_dec, "s", "t", cutoff=np.uint8(2), **kwargs)
            assert R_dec.graph["flow_value"] == Decimal("3.0")


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
def test_flow_decimal_under_float_operation_trap(flow_func, kwargs, graph_cls):
    G_finite = graph_cls(
        [
            ("s", "a", {"capacity": Decimal("1.5")}),
            ("a", "t", {"capacity": Decimal("2.5")}),
            ("s", "b", {"capacity": Decimal("1.0")}),
            ("b", "t", {"capacity": Decimal("1.0")}),
        ]
    )
    G_uncap = graph_cls()
    G_uncap.add_edge("s", "a")
    G_uncap.add_edge("a", "t", capacity=Decimal("1.5"))

    G_unbounded = graph_cls()
    G_unbounded.add_edge("s", "a")
    G_unbounded.add_edge("a", "t")
    G_unbounded.add_edge("s", "b", capacity=Decimal("1.5"))

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        R_finite = flow_func(G_finite, "s", "t", **kwargs)
        assert R_finite.graph["flow_value"] == Decimal("2.5")

        R_uncap = flow_func(G_uncap, "s", "t", **kwargs)
        assert R_uncap.graph["flow_value"] == Decimal("1.5")
        assert isinstance(R_uncap.graph["inf"], Decimal)
        fd = build_flow_dict(G_uncap, R_uncap)
        assert fd["s"]["a"] == Decimal("1.5")
        assert fd["a"]["t"] == Decimal("1.5")

        with pytest.raises(nx.NetworkXUnbounded):
            flow_func(G_unbounded, "s", "t", **kwargs)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_value_exact_mixed_large_int_and_float(flow_func, kwargs):
    G = nx.DiGraph(
        [
            ("s", "a", {"capacity": (1 << 60) + 1}),
            ("a", "t", {"capacity": 1.5}),
            ("a", "b", {"capacity": 1 << 60}),
            ("b", "t", {"capacity": 1 << 60}),
        ]
    )
    R = flow_func(G, "s", "t", **kwargs)
    expected = (1 << 60) + 1
    assert R.graph["flow_value"] == expected
    assert isinstance(R.graph["flow_value"], (Integral, Fraction))
    assert R["s"]["a"]["flow"] == expected
    fd = build_flow_dict(G, R)
    assert _exact_fraction(fd["s"]["a"]) == Fraction(expected)
    assert _exact_fraction(fd["a"]["t"]) + _exact_fraction(fd["a"]["b"]) == Fraction(
        expected
    )
    assert _exact_fraction(fd["a"]["b"]) == _exact_fraction(fd["b"]["t"])


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_zero_d_tensor_like_cutoff(flow_func, kwargs):
    class _TensorLikeDtype:
        itemsize = 4

    class _TensorLike0D:
        ndim = 0
        dtype = _TensorLikeDtype()

        def __init__(self, value):
            self._value = value

        def item(self):
            return self._value

    G = nx.DiGraph(
        [
            ("s", "t", {"capacity": 1}),
            ("s", "a", {"capacity": 1}),
            ("a", "t", {"capacity": 1}),
            ("s", "b", {"capacity": 1}),
            ("b", "c", {"capacity": 1}),
            ("c", "t", {"capacity": 1}),
            ("s", "d", {"capacity": 1}),
            ("d", "e", {"capacity": 1}),
            ("e", "f", {"capacity": 1}),
            ("f", "t", {"capacity": 1}),
        ]
    )

    assert (
        flow_func(G, "s", "t", cutoff=_TensorLike0D(2), **kwargs).graph["flow_value"]
        == 2
    )
    assert (
        flow_func(G, "s", "t", cutoff=_TensorLike0D(float("inf")), **kwargs).graph[
            "flow_value"
        ]
        == 4
    )
    for zero_cutoff in (_TensorLike0D(0), _TensorLike0D(float("nan"))):
        R_zero = flow_func(G, "s", "t", cutoff=zero_cutoff, **kwargs)
        assert R_zero.graph["flow_value"] == 0


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_numpy_1elem_array_cutoff(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    G = nx.DiGraph(
        [
            ("s", "t", {"capacity": 1}),
            ("s", "a", {"capacity": 1}),
            ("a", "t", {"capacity": 1}),
            ("s", "b", {"capacity": 1}),
            ("b", "c", {"capacity": 1}),
            ("c", "t", {"capacity": 1}),
            ("s", "d", {"capacity": 1}),
            ("d", "e", {"capacity": 1}),
            ("e", "f", {"capacity": 1}),
            ("f", "t", {"capacity": 1}),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for cutoff in (np.array([2]), np.array([2.0])):
            assert (
                flow_func(G, "s", "t", cutoff=cutoff, **kwargs).graph["flow_value"] == 2
            )
        assert (
            flow_func(
                G, "s", "t", cutoff=np.array([3], dtype=np.uint8), **kwargs
            ).graph["flow_value"]
            == 3
        )
        assert (
            flow_func(G, "s", "t", cutoff=np.array([float("inf")]), **kwargs).graph[
                "flow_value"
            ]
            == 4
        )
        for zero_cutoff in (np.array([0]), np.array([float("nan")])):
            R_zero = flow_func(G, "s", "t", cutoff=zero_cutoff, **kwargs)
            assert R_zero.graph["flow_value"] == 0


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_huge_fraction_subclass_and_decimal_cutoff(flow_func, kwargs):
    from networkx.algorithms.flow.utils import _is_unbounded_flow

    class _MyFraction(Fraction):
        def __add__(self, other):
            res = super().__add__(other)
            return type(self)(res) if isinstance(res, Fraction) else res

        def __radd__(self, other):
            res = super().__radd__(other)
            return type(self)(res) if isinstance(res, Fraction) else res

        def __sub__(self, other):
            res = super().__sub__(other)
            return type(self)(res) if isinstance(res, Fraction) else res

        def __rsub__(self, other):
            res = super().__rsub__(other)
            return type(self)(res) if isinstance(res, Fraction) else res

        def __neg__(self):
            return type(self)(super().__neg__())

    huge = _MyFraction(10**400, 3)
    G_huge = nx.DiGraph(
        [
            ("s", "t", {"capacity": huge}),
            ("s", "a", {"capacity": huge}),
            ("a", "t", {"capacity": huge}),
        ]
    )
    assert flow_func(G_huge, "s", "t", **kwargs).graph["flow_value"] == 2 * huge
    assert (
        flow_func(G_huge, "s", "t", cutoff=huge, **kwargs).graph["flow_value"] == huge
    )
    assert _is_unbounded_flow(huge, 3 * huge) is False

    G_dec = nx.DiGraph(
        [
            ("s", "t", {"capacity": Decimal("1.0")}),
            ("s", "a", {"capacity": Decimal("1.0")}),
            ("a", "t", {"capacity": Decimal("1.0")}),
            ("s", "b", {"capacity": Decimal("1.0")}),
            ("b", "c", {"capacity": Decimal("1.0")}),
            ("c", "t", {"capacity": Decimal("1.0")}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert _is_unbounded_flow(Decimal("Infinity"), Decimal("10")) is True
        assert _is_unbounded_flow(Decimal("sNaN"), Decimal("10")) is True
        assert flow_func(G_dec, "s", "t", cutoff=Decimal("1.5"), **kwargs).graph[
            "flow_value"
        ] == Decimal("2.0")
        assert flow_func(G_dec, "s", "t", cutoff=Decimal("Infinity"), **kwargs).graph[
            "flow_value"
        ] == Decimal("3.0")
        assert (
            flow_func(G_dec, "s", "t", cutoff=Decimal("sNaN"), **kwargs).graph[
                "flow_value"
            ]
            == 0
        )


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
def test_flow_numpy_longdouble_huge_capacity_no_warning(flow_func, kwargs, graph_cls):
    np = pytest.importorskip("numpy")

    cap = np.longdouble(1e308)
    G_one = graph_cls([("s", "t", {"capacity": cap})])
    G_two = graph_cls([("s", "a", {"capacity": cap}), ("a", "t", {"capacity": cap})])
    G_par = graph_cls(
        [
            ("s", "a", {"capacity": cap}),
            ("a", "t", {"capacity": cap}),
            ("s", "b", {"capacity": cap}),
            ("b", "t", {"capacity": cap}),
        ]
    )
    G_inf = graph_cls(
        [
            ("s", "a", {"capacity": np.longdouble(5e307)}),
            ("s", "b", {"capacity": float("inf")}),
            ("b", "a", {"capacity": float("inf")}),
            ("a", "t", {"capacity": np.longdouble(1.0)}),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R_one = flow_func(G_one, "s", "t", **kwargs)
        R_two = flow_func(G_two, "s", "t", **kwargs)
        R_par = flow_func(G_par, "s", "t", **kwargs)
        R_inf = flow_func(G_inf, "s", "t", **kwargs)

    assert _exact_fraction(R_one.graph["flow_value"]) == Fraction(1e308)
    assert isinstance(R_one.graph["inf"], (Integral, Fraction)) or math.isfinite(
        R_one.graph["inf"]
    )
    assert _exact_fraction(R_two.graph["flow_value"]) == Fraction(1e308)
    assert _exact_fraction(R_par.graph["flow_value"]) == Fraction(1e308) * 2
    assert _exact_fraction(R_inf.graph["flow_value"]) == Fraction(1)
    for R in (R_one, R_two, R_par, R_inf):
        for u, v, d in R.edges(data=True):
            assert d["flow"] <= d["capacity"]
            assert R[v][u]["flow"] == -d["flow"]


def test_preflow_push_global_relabel_freq_numpy_narrow_and_decimal():
    from networkx.algorithms.flow.utils import GlobalRelabelThreshold

    np = pytest.importorskip("numpy")

    G = nx.complete_graph(40, create_using=nx.DiGraph)
    nx.set_edge_attributes(G, 1, "capacity")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for freq in (
            np.float16(0.01),
            np.array(0.01, dtype=np.float16),
            np.array([0.01], dtype=np.float16),
            np.uint8(1),
        ):
            grt = GlobalRelabelThreshold(len(G), G.size(), freq)
            assert math.isfinite(grt._threshold)
            expected = (len(G) + G.size()) / float(np.asarray(freq).item())
            assert grt._threshold == pytest.approx(expected, rel=1e-12, abs=0)
            R = preflow_push(G, 0, 39, global_relabel_freq=freq)
            assert R.graph["flow_value"] == 39

        for bad_freq in (
            np.float16("nan"),
            np.array([float("nan")], dtype=np.float16),
            np.float16(-1.0),
            np.array([-1.0], dtype=np.float16),
        ):
            with pytest.raises(nx.NetworkXError, match="nonnegative"):
                preflow_push(G, 0, 39, global_relabel_freq=bad_freq)

    G_dec = nx.DiGraph(
        [
            ("s", "a", {"capacity": Decimal("2.5")}),
            ("a", "t", {"capacity": Decimal("2.5")}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        grt_dec = GlobalRelabelThreshold(10, 20, Decimal("0.01"))
        assert grt_dec._threshold == Decimal("3000")
        R_dec = preflow_push(G_dec, "s", "t", global_relabel_freq=Decimal("0.01"))
        assert R_dec.graph["flow_value"] == Decimal("2.5")
        R_dec_zero = preflow_push(G_dec, "s", "t", global_relabel_freq=Decimal("0"))
        assert R_dec_zero.graph["flow_value"] == Decimal("2.5")


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_augmenting_flow_numpy_1elem_float16_array_cutoff(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    G_large = nx.DiGraph(
        [("s", "a", {"capacity": 70000}), ("a", "t", {"capacity": 70000})]
    )
    G_staged = nx.DiGraph(
        [
            ("s", "t", {"capacity": 1}),
            ("s", "a", {"capacity": 1}),
            ("a", "t", {"capacity": 1}),
            ("s", "b", {"capacity": 1}),
            ("b", "c", {"capacity": 1}),
            ("c", "t", {"capacity": 1}),
            ("s", "d", {"capacity": 1}),
            ("d", "e", {"capacity": 1}),
            ("e", "f", {"capacity": 1}),
            ("f", "t", {"capacity": 1}),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for cutoff in (
            np.array([1.5], dtype=np.float16),
            np.array([[1.5]], dtype=np.float16),
            np.array([float("inf")], dtype=np.float16),
        ):
            R = flow_func(G_large, "s", "t", cutoff=cutoff, **kwargs)
            assert R.graph["flow_value"] == 70000

        for cutoff in (
            np.array([1.5], dtype=np.float16),
            np.array([[1.5]], dtype=np.float16),
        ):
            R_staged = flow_func(G_staged, "s", "t", cutoff=cutoff, **kwargs)
            assert R_staged.graph["flow_value"] == 2

        for zero_cutoff in (
            np.array([0.0], dtype=np.float16),
            np.array([-1.5], dtype=np.float16),
            np.array([float("nan")], dtype=np.float16),
            np.array([float("-inf")], dtype=np.float16),
        ):
            R_zero = flow_func(G_large, "s", "t", cutoff=zero_cutoff, **kwargs)
            assert R_zero.graph["flow_value"] == 0
            if flow_func is boykov_kolmogorov:
                assert R_zero.graph["trees"] == ({"s": None}, {"t": None})
            for _, _, d in R_zero.edges(data=True):
                assert d["flow"] == 0


def test_edge_connectivity_numpy_1elem_float16_array_cutoff():
    np = pytest.importorskip("numpy")

    G = nx.MultiGraph()
    G.add_edges_from([(0, 1)] * 70000)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert (
            nx.edge_connectivity(G, 0, 1, cutoff=np.array([1.5], dtype=np.float16))
            == 70000
        )
        assert nx.edge_connectivity(G, cutoff=np.array([1.5], dtype=np.float16)) == 2
        assert (
            nx.edge_connectivity(
                G, 0, 1, cutoff=np.array([float("nan")], dtype=np.float16)
            )
            == 0
        )


class _WideFloat16Dtype:
    kind = "f"
    itemsize = 16


class _WideFloat16Base:
    """Realistic 16-byte extended-precision float stub mimicking Linux np.longdouble."""

    dtype = _WideFloat16Dtype()
    ndim = 0
    _maxexp = 16384
    _max_finite_dec = +Decimal(((1 << 64) - 1) << (16384 - 64))
    _max_finite: "_WideFloat16Base"

    def __init__(self, value):
        if isinstance(value, _WideFloat16Base):
            self._val = value._val
        elif isinstance(value, Decimal):
            self._val = value
        elif isinstance(value, float):
            self._val = Decimal.from_float(value)
        elif isinstance(value, int):
            if abs(value) > self._max_finite_dec:
                warnings.warn(
                    "overflow encountered in conversion from python long",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._val = Decimal("Infinity") if value > 0 else Decimal("-Infinity")
            else:
                self._val = Decimal(value)
        elif isinstance(value, str):
            val = Decimal(value)
            if val.is_finite() and val.copy_abs() > self._max_finite_dec:
                warnings.warn(
                    "overflow encountered in scalar conversion",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._val = Decimal("Infinity") if val > 0 else Decimal("-Infinity")
            else:
                self._val = val
        else:
            raise TypeError(f"unsupported initializer type: {type(value).__name__}")

    @classmethod
    def _wrap(cls, val, op_name):
        if val.is_finite() and val.copy_abs() > cls._max_finite_dec:
            warnings.warn(
                f"overflow encountered in {op_name}",
                RuntimeWarning,
                stacklevel=3,
            )
            return cls(Decimal("Infinity") if val > 0 else Decimal("-Infinity"))
        return cls(val)

    @classmethod
    def _coerce(cls, other):
        if isinstance(other, _WideFloat16Base):
            return other._val
        if type(other) is int:
            if abs(other) > cls._max_finite_dec:
                warnings.warn(
                    "overflow encountered in conversion from python long",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return Decimal("Infinity") if other > 0 else Decimal("-Infinity")
            return Decimal(other)
        if type(other) is float:
            return Decimal.from_float(other)
        return None

    def __float__(self):
        return float(self._val)

    def __int__(self):
        return int(self._val)

    def __bool__(self):
        return bool(self._val)

    def __repr__(self):
        return f"{type(self).__name__}({str(self._val)!r})"

    def __neg__(self):
        return type(self)(self._val.copy_negate())

    def __pos__(self):
        return self

    def __abs__(self):
        return type(self)(self._val.copy_abs())

    def __add__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented if ov is None else self._wrap(self._val + ov, "scalar add")
        )

    def __radd__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented if ov is None else self._wrap(ov + self._val, "scalar add")
        )

    def __sub__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented
            if ov is None
            else self._wrap(self._val - ov, "scalar subtract")
        )

    def __rsub__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented
            if ov is None
            else self._wrap(ov - self._val, "scalar subtract")
        )

    def __mul__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented
            if ov is None
            else self._wrap(self._val * ov, "scalar multiply")
        )

    def __rmul__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented
            if ov is None
            else self._wrap(ov * self._val, "scalar multiply")
        )

    def __truediv__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented
            if ov is None
            else self._wrap(self._val / ov, "scalar divide")
        )

    def __rtruediv__(self, other):
        ov = self._coerce(other)
        return (
            NotImplemented
            if ov is None
            else self._wrap(ov / self._val, "scalar divide")
        )

    def __pow__(self, other):
        if type(other) is int:
            try:
                val = self._val**other
            except decimal.Overflow:
                warnings.warn(
                    "overflow encountered in scalar power",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return type(self)(Decimal("Infinity"))
            return self._wrap(val, "scalar power")
        return NotImplemented

    def __eq__(self, other):
        ov = self._coerce(other)
        if ov is None:
            return NotImplemented
        if self._val.is_nan() or ov.is_nan():
            return False
        return bool(self._val == ov)

    def __lt__(self, other):
        ov = self._coerce(other)
        if ov is None:
            return NotImplemented
        if self._val.is_nan() or ov.is_nan():
            return False
        return bool(self._val < ov)

    def __le__(self, other):
        ov = self._coerce(other)
        if ov is None:
            return NotImplemented
        if self._val.is_nan() or ov.is_nan():
            return False
        return bool(self._val <= ov)

    def __gt__(self, other):
        ov = self._coerce(other)
        if ov is None:
            return NotImplemented
        if self._val.is_nan() or ov.is_nan():
            return False
        return bool(self._val > ov)

    def __ge__(self, other):
        ov = self._coerce(other)
        if ov is None:
            return NotImplemented
        if self._val.is_nan() or ov.is_nan():
            return False
        return bool(self._val >= ov)


class _WideFloat16(_WideFloat16Base):
    """Wide float stub with as_integer_ratio()."""

    def as_integer_ratio(self):
        return self._val.as_integer_ratio()


_WideFloat16._max_finite = _WideFloat16(_WideFloat16._max_finite_dec)


class _WideFloat16NoRatio(_WideFloat16Base):
    """Wide float stub without as_integer_ratio()."""


_WideFloat16NoRatio._max_finite = _WideFloat16NoRatio(_WideFloat16._max_finite_dec)


class _LinuxLongDouble80Base:
    """Bit-accurate 64-bit binary extended-precision simulator of Linux x86-64 np.longdouble."""

    dtype = _WideFloat16Dtype()
    ndim = 0
    _maxexp = 16384
    _max_finite_int = ((1 << 64) - 1) << (16384 - 64)
    _max_finite: "_LinuxLongDouble80Base"

    @classmethod
    def _round_fraction(cls, frac, op_name="scalar op"):
        p = frac.numerator
        if p == 0:
            return Fraction(0)
        sign = -1 if p < 0 else 1
        p = abs(p)
        q = frac.denominator
        bit_diff = p.bit_length() - q.bit_length()
        e = bit_diff - 64
        if e >= 0:
            den = q << e
            m, rem = divmod(p, den)
        else:
            m, rem = divmod(p << (-e), q)
            den = q
        if m >= (1 << 64):
            e += 1
            if e >= 0:
                den = q << e
                m, rem = divmod(p, den)
            else:
                m, rem = divmod(p << (-e), q)
                den = q
        elif m < (1 << 63):
            e -= 1
            if e >= 0:
                den = q << e
                m, rem = divmod(p, den)
            else:
                m, rem = divmod(p << (-e), q)
                den = q
        twice_rem = rem << 1
        if twice_rem > den or (twice_rem == den and (m & 1)):
            m += 1
            if m == (1 << 64):
                m >>= 1
                e += 1
        if e + 64 > cls._maxexp:
            warnings.warn(
                f"overflow encountered in {op_name}",
                RuntimeWarning,
                stacklevel=3,
            )
            return float("inf") if sign > 0 else float("-inf")
        if e < -16445:
            return Fraction(0)
        if e >= 0:
            return Fraction(sign * (m << e))
        return Fraction(sign * m, 1 << (-e))

    def __init__(self, value, *, _raw=False):
        if _raw:
            self._val = value
            return
        if isinstance(value, _LinuxLongDouble80Base):
            self._val = value._val
        elif isinstance(value, float):
            if not math.isfinite(value):
                self._val = value
            else:
                self._val = Fraction(value)
        elif isinstance(value, int):
            if abs(value) > self._max_finite_int:
                warnings.warn(
                    "overflow encountered in conversion from python long",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._val = float("inf") if value > 0 else float("-inf")
            else:
                self._val = self._round_fraction(
                    Fraction(value), "conversion from python long"
                )
        elif isinstance(value, str):
            d = Decimal(value)
            if not d.is_finite():
                self._val = float(d)
            else:
                self._val = self._round_fraction(Fraction(d), "scalar conversion")
        else:
            raise TypeError(f"unsupported initializer type: {type(value).__name__}")

    @classmethod
    def _coerce(cls, other):
        if isinstance(other, _LinuxLongDouble80Base):
            return other._val
        if type(other) is int:
            if abs(other) > cls._max_finite_int:
                warnings.warn(
                    "overflow encountered in conversion from python long",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return float("inf") if other > 0 else float("-inf")
            return cls._round_fraction(Fraction(other), "conversion from python long")
        if type(other) is float:
            return other if not math.isfinite(other) else Fraction(other)
        return None

    def _is_special(self):
        return isinstance(self._val, float)

    def __float__(self):
        if self._is_special():
            return self._val
        try:
            return float(self._val)
        except OverflowError:
            return float("inf") if self._val > 0 else float("-inf")

    def __int__(self):
        return int(self._val)

    def __bool__(self):
        return bool(self._val)

    def __repr__(self):
        return f"{type(self).__name__}({self._val!r})"

    def __neg__(self):
        return type(self)(-self._val, _raw=True)

    def __pos__(self):
        return self

    def __abs__(self):
        return type(self)(abs(self._val), _raw=True)

    def _binop(self, other, op, op_name, *, reverse=False):
        ov = self._coerce(other)
        if ov is None:
            return NotImplemented
        lhs, rhs = (ov, self._val) if reverse else (self._val, ov)
        if isinstance(lhs, float) or isinstance(rhs, float):
            fl = lhs if isinstance(lhs, float) else (1.0 if lhs >= 0 else -1.0)
            fr = rhs if isinstance(rhs, float) else (1.0 if rhs >= 0 else -1.0)
            return type(self)(op(fl, fr), _raw=True)
        return type(self)(self._round_fraction(op(lhs, rhs), op_name), _raw=True)

    def __add__(self, other):
        return self._binop(other, lambda a, b: a + b, "scalar add")

    def __radd__(self, other):
        return self._binop(other, lambda a, b: a + b, "scalar add", reverse=True)

    def __sub__(self, other):
        return self._binop(other, lambda a, b: a - b, "scalar subtract")

    def __rsub__(self, other):
        return self._binop(other, lambda a, b: a - b, "scalar subtract", reverse=True)

    def __mul__(self, other):
        return self._binop(other, lambda a, b: a * b, "scalar multiply")

    def __rmul__(self, other):
        return self._binop(other, lambda a, b: a * b, "scalar multiply", reverse=True)

    def __truediv__(self, other):
        return self._binop(other, lambda a, b: a / b, "scalar divide")

    def __rtruediv__(self, other):
        return self._binop(other, lambda a, b: a / b, "scalar divide", reverse=True)

    def __pow__(self, other):
        if type(other) is int:
            if self._is_special():
                return type(self)(self._val**other, _raw=True)
            if self._val == 2:
                if other >= self._maxexp:
                    warnings.warn(
                        "overflow encountered in scalar power",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return type(self)(float("inf"), _raw=True)
                val = Fraction(1 << other) if other >= 0 else Fraction(1, 1 << (-other))
                return type(self)(val, _raw=True)
            return type(self)(
                self._round_fraction(self._val**other, "scalar power"), _raw=True
            )
        return NotImplemented

    def _cmp(self, other, op):
        ov = self._coerce(other)
        if ov is None:
            return NotImplemented
        return bool(op(self._val, ov))

    def __eq__(self, other):
        return self._cmp(other, lambda a, b: a == b)

    def __lt__(self, other):
        return self._cmp(other, lambda a, b: a < b)

    def __le__(self, other):
        return self._cmp(other, lambda a, b: a <= b)

    def __gt__(self, other):
        return self._cmp(other, lambda a, b: a > b)

    def __ge__(self, other):
        return self._cmp(other, lambda a, b: a >= b)


class _LinuxLongDouble80(_LinuxLongDouble80Base):
    """64-bit binary extended-precision simulator with as_integer_ratio()."""

    def as_integer_ratio(self):
        if self._is_special():
            raise OverflowError("cannot convert non-finite float to integer ratio")
        return self._val.as_integer_ratio()


_LinuxLongDouble80._max_finite = _LinuxLongDouble80(
    Fraction(_LinuxLongDouble80._max_finite_int), _raw=True
)


class _LinuxLongDouble80NoExact(_LinuxLongDouble80Base):
    """64-bit binary wide float without as_integer_ratio() or __int__()."""

    def __int__(self):
        raise TypeError("int() disabled to exercise 159-bit fallback")


_LinuxLongDouble80NoExact._max_finite = _LinuxLongDouble80NoExact(
    Fraction(_LinuxLongDouble80._max_finite_int), _raw=True
)


def test_add_finite_cap_wide_float_fraction_combinations():
    from networkx.algorithms.flow.utils import _add_finite_cap

    class _SubFraction(Fraction):
        pass

    wide_1e400 = _WideFloat16("1e400")
    assert not math.isfinite(float(wide_1e400))

    big_frac = Fraction(2 * int(1e308))
    sub_frac = _SubFraction(2 * int(1e308))
    huge_frac = Fraction(10**400)
    neg_huge = Fraction(-5 * 10**399)

    for lhs, rhs in (
        (big_frac, wide_1e400),
        (wide_1e400, big_frac),
        (sub_frac, wide_1e400),
        (wide_1e400, sub_frac),
        (Fraction(0), wide_1e400),
        (wide_1e400, Fraction(0)),
        (Fraction(1, 3), wide_1e400),
        (wide_1e400, Fraction(1, 3)),
        (-big_frac, wide_1e400),
        (wide_1e400, -big_frac),
        (Fraction(-1, 3), wide_1e400),
        (wide_1e400, Fraction(-1, 3)),
    ):
        res = _add_finite_cap(lhs, rhs)
        assert isinstance(res, _WideFloat16)
        assert res != float("inf")
        assert res > _WideFloat16("9e399")
        assert res < _WideFloat16("1.1e400")

    res_double = _add_finite_cap(huge_frac, wide_1e400)
    assert isinstance(res_double, _WideFloat16)
    assert _WideFloat16("1.99e400") < res_double < _WideFloat16("2.01e400")
    assert _add_finite_cap(wide_1e400, huge_frac) == res_double

    res_half = _add_finite_cap(neg_huge, wide_1e400)
    assert isinstance(res_half, _WideFloat16)
    assert _WideFloat16("4.99e399") < res_half < _WideFloat16("5.01e399")
    assert _add_finite_cap(wide_1e400, neg_huge) == res_half

    try:
        import numpy as np
    except ImportError:
        return

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _add_finite_cap(Fraction(1, 3), np.longdouble(1.0)) == pytest.approx(
            4 / 3
        )
        assert _add_finite_cap(np.longdouble(1.0), Fraction(1, 3)) == pytest.approx(
            4 / 3
        )
        assert _add_finite_cap(big_frac, np.longdouble(1e308)) == Fraction(
            3 * int(1e308)
        )
        if np.finfo(np.longdouble).maxexp > 1024:
            ld_1e400 = np.longdouble("1e400")
            for frac in (
                big_frac,
                sub_frac,
                Fraction(0),
                Fraction(1, 3),
                -big_frac,
                Fraction(-1, 3),
            ):
                r1 = _add_finite_cap(frac, ld_1e400)
                r2 = _add_finite_cap(ld_1e400, frac)
                assert isinstance(r1, np.longdouble)
                assert isinstance(r2, np.longdouble)
                assert np.isfinite(r1) and np.isfinite(r2)
                assert r1 == r2
            r_huge = _add_finite_cap(Fraction(10**10000), ld_1e400)
            assert isinstance(r_huge, Fraction)
            assert r_huge > Fraction(10**10000)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
def test_flow_wide_longdouble_mixed_and_order_independent(flow_func, kwargs, graph_cls):
    from networkx.algorithms.flow.utils import _eq_residual

    def _assert_residual_invariants(R):
        assert R.graph["inf"] != float("inf")
        for u, v, d in R.edges(data=True):
            assert d["flow"] != float("inf")
            assert d["flow"] != float("-inf")
            assert _lt_residual(d["flow"], d["capacity"]) or _eq_residual(
                d["flow"], d["capacity"]
            )
            assert _eq_residual(R[v][u]["flow"], -d["flow"])

    w_1e308 = _WideFloat16(1e308)
    w_1e400 = _WideFloat16("1e400")

    G_order1 = graph_cls(
        [
            ("s", "a", {"capacity": w_1e308}),
            ("a", "b", {"capacity": w_1e308}),
            ("b", "t", {"capacity": w_1e400}),
        ]
    )
    G_order2 = graph_cls(
        [
            ("b", "t", {"capacity": w_1e400}),
            ("a", "b", {"capacity": w_1e308}),
            ("s", "a", {"capacity": w_1e308}),
        ]
    )
    G_float64_wide = graph_cls(
        [
            ("s", "a", {"capacity": 1e308}),
            ("a", "b", {"capacity": 1e308}),
            ("b", "t", {"capacity": w_1e400}),
        ]
    )
    G_frac_wide = graph_cls(
        [
            ("s", "a", {"capacity": Fraction(1, 3)}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )
    G_wide_frac = graph_cls(
        [
            ("s", "a", {"capacity": w_1e400}),
            ("a", "t", {"capacity": Fraction(1, 3)}),
        ]
    )
    G_parallel_frac_wide = graph_cls(
        [
            ("s", "a", {"capacity": Fraction(1, 3)}),
            ("s", "b", {"capacity": w_1e400}),
            ("b", "a", {"capacity": w_1e400}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )
    G_huge_frac_wide = graph_cls(
        [
            ("s", "a", {"capacity": Fraction(10**401)}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )

    R_o1 = flow_func(G_order1, "s", "t", **kwargs)
    R_o2 = flow_func(G_order2, "s", "t", **kwargs)
    R_fw = flow_func(G_float64_wide, "s", "t", **kwargs)
    R_qf = flow_func(G_frac_wide, "s", "t", **kwargs)
    R_fq = flow_func(G_wide_frac, "s", "t", **kwargs)
    R_par = flow_func(G_parallel_frac_wide, "s", "t", **kwargs)
    R_hq = flow_func(G_huge_frac_wide, "s", "t", **kwargs)

    assert _exact_fraction(R_o1.graph["flow_value"]) == Fraction(1e308)
    assert _exact_fraction(R_o2.graph["flow_value"]) == Fraction(1e308)
    assert _exact_fraction(R_fw.graph["flow_value"]) == Fraction(1e308)
    assert _exact_fraction(R_qf.graph["flow_value"]) == Fraction(1, 3)
    assert _exact_fraction(R_fq.graph["flow_value"]) == Fraction(1, 3)
    assert _exact_fraction(R_par.graph["flow_value"]) == _exact_fraction(w_1e400)
    assert _exact_fraction(R_hq.graph["flow_value"]) == _exact_fraction(w_1e400)

    for R in (R_o1, R_o2, R_fw, R_qf, R_fq, R_par, R_hq):
        _assert_residual_invariants(R)

    try:
        import numpy as np
    except ImportError:
        return

    if np.finfo(np.longdouble).maxexp > 1024:
        ld_1e308 = np.longdouble(1e308)
        ld_1e400 = np.longdouble("1e400")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R_ld1 = flow_func(
                graph_cls(
                    [
                        ("s", "a", {"capacity": ld_1e308}),
                        ("a", "b", {"capacity": ld_1e308}),
                        ("b", "t", {"capacity": ld_1e400}),
                    ]
                ),
                "s",
                "t",
                **kwargs,
            )
            R_ld2 = flow_func(
                graph_cls(
                    [
                        ("b", "t", {"capacity": ld_1e400}),
                        ("a", "b", {"capacity": ld_1e308}),
                        ("s", "a", {"capacity": ld_1e308}),
                    ]
                ),
                "s",
                "t",
                **kwargs,
            )
            R_ld_f = flow_func(
                graph_cls(
                    [
                        ("s", "a", {"capacity": 1e308}),
                        ("a", "b", {"capacity": 1e308}),
                        ("b", "t", {"capacity": ld_1e400}),
                    ]
                ),
                "s",
                "t",
                **kwargs,
            )
            R_ld_q = flow_func(
                graph_cls(
                    [
                        ("s", "a", {"capacity": Fraction(1, 3)}),
                        ("a", "t", {"capacity": ld_1e400}),
                    ]
                ),
                "s",
                "t",
                **kwargs,
            )
            R_ld_qr = flow_func(
                graph_cls(
                    [
                        ("s", "a", {"capacity": ld_1e400}),
                        ("a", "t", {"capacity": Fraction(1, 3)}),
                    ]
                ),
                "s",
                "t",
                **kwargs,
            )
        assert _exact_fraction(R_ld1.graph["flow_value"]) == Fraction(1e308)
        assert _exact_fraction(R_ld2.graph["flow_value"]) == Fraction(1e308)
        assert _exact_fraction(R_ld_f.graph["flow_value"]) == Fraction(1e308)
        assert _exact_fraction(R_ld_q.graph["flow_value"]) == Fraction(1, 3)
        assert _exact_fraction(R_ld_qr.graph["flow_value"]) == Fraction(1, 3)
        for R in (R_ld1, R_ld2, R_ld_f, R_ld_q, R_ld_qr):
            _assert_residual_invariants(R)


def _wide_exact_fraction(val):
    """Exact Fraction for test verification, supporting wide stubs without ratio/int."""
    if isinstance(val, _WideFloat16Base):
        return Fraction(val._val)
    if isinstance(val, _LinuxLongDouble80Base):
        return val._val
    return _exact_fraction(val)


def _assert_exact_flow_solution(
    G, R, s, t, expected_flow, *, expected_cut=None, flow_func=None, kwargs=None
):
    from networkx.algorithms.flow.utils import _eq_residual

    assert R.graph["inf"] != float("inf")
    assert R.graph["inf"] != float("-inf")
    assert _wide_exact_fraction(R.graph["flow_value"]) == expected_flow

    for u, v, d in R.edges(data=True):
        assert d["flow"] != float("inf")
        assert d["flow"] != float("-inf")
        assert _lt_residual(d["flow"], d["capacity"]) or _eq_residual(
            d["flow"], d["capacity"]
        )
        assert _eq_residual(R[v][u]["flow"], -d["flow"])
        assert _wide_exact_fraction(d["flow"]) <= _wide_exact_fraction(d["capacity"])
        assert _wide_exact_fraction(R[v][u]["flow"]) == -_wide_exact_fraction(d["flow"])

    # Exact flow conservation at every node (inflow == outflow for intermediate nodes,
    # net outflow at s == net inflow at t == expected_flow) unless value_only=True.
    if not (kwargs and kwargs.get("value_only")):
        for node in R:
            net_out = sum(
                _wide_exact_fraction(d["flow"])
                for _, _, d in R.out_edges(node, data=True)
            )
            if node == s:
                assert net_out == expected_flow
            elif node == t:
                assert net_out == -expected_flow
            else:
                assert net_out == 0

    if (
        expected_cut is not None
        and flow_func is not None
        and not (kwargs and kwargs.get("value_only"))
    ):
        cut_val, partition = nx.minimum_cut(G, s, t, flow_func=flow_func)
        assert _wide_exact_fraction(cut_val) == expected_flow
        assert partition == expected_cut


@pytest.mark.parametrize(
    "wide_cls",
    [
        pytest.param(_WideFloat16, id="wide_decimal_ratio"),
        pytest.param(_WideFloat16NoRatio, id="wide_decimal_noratio"),
        pytest.param(_LinuxLongDouble80, id="linux_ld80"),
    ],
)
def test_wide_float_precision_and_overflow_helpers(wide_cls):
    from networkx.algorithms.flow.utils import (
        _add_finite_cap,
        _add_sub_residual,
        _eq_residual,
        _fraction_as_float_like,
        _min_residual,
    )

    w_1e400 = wide_cls("1e400")
    w_exact = _wide_exact_fraction(w_1e400)
    fmax = wide_cls._max_finite
    fmax_exact = _wide_exact_fraction(fmax)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Defect 1: no 53-bit truncation in comparisons and _fraction_as_float_like.
        assert _eq_residual(w_exact, w_1e400)
        assert _eq_residual(w_1e400, w_exact)
        assert not _lt_residual(w_1e400, w_exact)
        assert not _lt_residual(w_exact, w_1e400)

        larger = Fraction(10**400 + 10**382)
        assert _lt_residual(w_1e400, larger)
        assert not _lt_residual(larger, w_1e400)
        assert _wide_exact_fraction(_min_residual(larger, w_1e400)) == w_exact
        assert _wide_exact_fraction(_min_residual(w_1e400, larger)) == w_exact

        # Verify exact reproducer offset 10**400 + 10**380 (larger than _WideFloat16("1e400"),
        # smaller than 64-bit binary ld80("1e400") which rounds up by ~2.82e380).
        near = Fraction(10**400 + 10**380)
        if w_exact < near:
            assert _lt_residual(w_1e400, near)
            assert _wide_exact_fraction(_min_residual(near, w_1e400)) == w_exact
        else:
            assert _lt_residual(near, w_1e400)
            assert _wide_exact_fraction(_min_residual(near, w_1e400)) == near

        # Consistency: a < b <=> (b - a) > 0 for 64-bit binary wide float vs exact 10**400.
        frac_10_400 = Fraction(10**400)
        if w_exact < frac_10_400:
            assert _lt_residual(w_1e400, frac_10_400)
            assert _add_sub_residual(frac_10_400, w_1e400, subtract=True) > 0
        elif frac_10_400 < w_exact:
            assert _lt_residual(frac_10_400, w_1e400)
            assert _add_sub_residual(w_1e400, frac_10_400, subtract=True) > 0
        else:
            assert _eq_residual(frac_10_400, w_1e400)
            assert _add_sub_residual(w_1e400, frac_10_400, subtract=True) == 0

        # Exact 1-unit separation when as_integer_ratio() is available.
        if callable(getattr(w_1e400, "as_integer_ratio", None)):
            assert _lt_residual(w_1e400, w_exact + 1)
            assert _add_sub_residual(w_exact + 1, w_1e400, subtract=True) == 1

        # 3-chunk 159-bit _fraction_as_float_like accuracy & boundary overflow guard.
        conv_exact = _fraction_as_float_like(w_exact, w_1e400)
        if issubclass(wide_cls, _LinuxLongDouble80Base):
            assert conv_exact == w_1e400
        else:
            # Decimal-backed wide float rounds 2**k in base 10 by at most 1 ULP (~1e-27),
            # over 10 orders of magnitude more accurate than 53-bit float64 truncation.
            assert abs(_wide_exact_fraction(conv_exact) - w_exact) <= w_exact // (
                10**27
            )
        assert _fraction_as_float_like(fmax_exact, w_1e400) == fmax
        assert _fraction_as_float_like(fmax_exact + 1, w_1e400) == float("inf")
        assert _fraction_as_float_like(Fraction((1 << 16384) - 1), w_1e400) == float(
            "inf"
        )
        assert _fraction_as_float_like(Fraction(-(1 << 16384)), w_1e400) == float(
            "-inf"
        )
        conv_third = _fraction_as_float_like(Fraction(1, 3), w_1e400)
        assert abs(_wide_exact_fraction(conv_third) - Fraction(1, 3)) < Fraction(
            1, 1 << 62
        )

        # Defect 2: huge int / Fraction (> maxexp) with wide float without RuntimeWarning.
        huge_int = 10**10000
        huge_frac = Fraction(huge_int)
        for huge in (huge_int, huge_frac):
            assert _lt_residual(w_1e400, huge)
            assert not _lt_residual(huge, w_1e400)
            assert not _eq_residual(w_1e400, huge)
            assert _min_residual(w_1e400, huge) == w_1e400
            assert _min_residual(huge, w_1e400) == w_1e400
            s1 = _add_finite_cap(huge, w_1e400)
            s2 = _add_finite_cap(w_1e400, huge)
            assert _wide_exact_fraction(s1) == Fraction(huge_int) + w_exact
            assert _wide_exact_fraction(s2) == Fraction(huge_int) + w_exact
            d1 = _add_sub_residual(huge, w_1e400, subtract=True)
            assert _wide_exact_fraction(d1) == Fraction(huge_int) - w_exact

        # Defect 3: near-max (~1e4932) scalar overflow guarded without RuntimeWarning.
        w_huge = wide_cls("1e4932")
        w_huge_exact = _wide_exact_fraction(w_huge)
        s_ovf = _add_finite_cap(w_huge, w_huge)
        assert _wide_exact_fraction(s_ovf) == 2 * w_huge_exact
        r_ovf = _add_sub_residual(w_huge, w_huge)
        assert _wide_exact_fraction(r_ovf) == 2 * w_huge_exact
        r_sub_ovf = _add_sub_residual(w_huge, -w_huge, subtract=True)
        assert _wide_exact_fraction(r_sub_ovf) == 2 * w_huge_exact


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
@pytest.mark.parametrize(
    "wide_cls",
    [
        pytest.param(_WideFloat16, id="wide_decimal_ratio"),
        pytest.param(_WideFloat16NoRatio, id="wide_decimal_noratio"),
        pytest.param(_LinuxLongDouble80, id="linux_ld80"),
    ],
)
def test_flow_wide_float_defects_all_solvers(flow_func, kwargs, graph_cls, wide_cls):
    w_1e400 = wide_cls("1e400")
    w_1e400_exact = _wide_exact_fraction(w_1e400)
    w_1e4932 = wide_cls("1e4932")
    w_1e4932_exact = _wide_exact_fraction(w_1e4932)
    w_5e4931 = wide_cls("5e4931")
    w_fmax = wide_cls._max_finite
    w_fmax_exact = _wide_exact_fraction(w_fmax)

    # Defect 1 reproducer 1: differs above 53-bit precision (10**380 and 10**382 << 3.084e383).
    cap_d1_a_exact = Fraction(10**400 + 10**380)
    G_d1_a = graph_cls(
        [
            ("s", "a", {"capacity": cap_d1_a_exact}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )
    G_d1_a_wide = graph_cls(
        [
            ("s", "a", {"capacity": Fraction(10**400 + 10**382)}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )
    # Defect 1 reproducer 2: parallel supply into bottleneck wide edge.
    G_d1_b = graph_cls(
        [
            ("s", "a", {"capacity": Fraction(10**400)}),
            ("s", "b", {"capacity": Fraction(10**400)}),
            ("b", "a", {"capacity": Fraction(10**400)}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )

    # Defect 2 reproducers: huge Fraction(10**10000) and int(10**10000) + wide float.
    G_d2_frac = graph_cls(
        [
            ("s", "a", {"capacity": Fraction(10**10000)}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )
    G_d2_int = graph_cls(
        [
            ("s", "a", {"capacity": 10**10000}),
            ("a", "t", {"capacity": w_1e400}),
        ]
    )
    G_d2_int_rev = graph_cls(
        [
            ("s", "a", {"capacity": w_1e400}),
            ("a", "t", {"capacity": 10**10000}),
        ]
    )

    # Defect 3 reproducers: near-max (~1e4932) single, series, parallel, inf, reroute, fmax.
    G_d3_one = graph_cls([("s", "t", {"capacity": w_1e4932})])
    G_d3_two = graph_cls(
        [
            ("s", "a", {"capacity": w_1e4932}),
            ("a", "t", {"capacity": w_1e4932}),
        ]
    )
    G_d3_par = graph_cls(
        [
            ("s", "a", {"capacity": w_1e4932}),
            ("a", "t", {"capacity": w_1e4932}),
            ("s", "b", {"capacity": w_1e4932}),
            ("b", "t", {"capacity": w_1e4932}),
        ]
    )
    G_d3_inf = graph_cls(
        [
            ("s", "a", {"capacity": w_5e4931}),
            ("s", "b", {"capacity": float("inf")}),
            ("b", "a", {"capacity": float("inf")}),
            ("a", "t", {"capacity": wide_cls(1.0)}),
        ]
    )
    # Rerouting graph that pushes flow back across a saturated 1e4932 edge (cap - (-cap)).
    G_d3_reroute = graph_cls(
        [
            ("s", "a", {"capacity": w_1e4932}),
            ("a", "b", {"capacity": w_1e4932}),
            ("b", "t", {"capacity": w_1e4932}),
            ("s", "x", {"capacity": w_1e4932}),
            ("x", "y", {"capacity": w_1e4932}),
            ("y", "b", {"capacity": w_1e4932}),
            ("a", "z", {"capacity": w_1e4932}),
            ("z", "w", {"capacity": w_1e4932}),
            ("w", "t", {"capacity": w_1e4932}),
        ]
    )
    G_d3_fmax = graph_cls([("s", "t", {"capacity": w_fmax})])

    d1_a_flow = min(cap_d1_a_exact, w_1e400_exact)
    d1_a_cut = (
        ({"s", "a"}, {"t"}) if w_1e400_exact < cap_d1_a_exact else ({"s"}, {"a", "t"})
    )
    cases = [
        (G_d1_a, d1_a_flow, d1_a_cut),
        (G_d1_a_wide, w_1e400_exact, ({"s", "a"}, {"t"})),
        (G_d1_b, w_1e400_exact, ({"s", "a", "b"}, {"t"})),
        (G_d2_frac, w_1e400_exact, ({"s", "a"}, {"t"})),
        (G_d2_int, w_1e400_exact, ({"s", "a"}, {"t"})),
        (G_d2_int_rev, w_1e400_exact, ({"s"}, {"a", "t"})),
        (G_d3_one, w_1e4932_exact, ({"s"}, {"t"})),
        (G_d3_two, w_1e4932_exact, None),
        (G_d3_par, 2 * w_1e4932_exact, None),
        (G_d3_inf, Fraction(1), ({"s", "a", "b"}, {"t"})),
        (G_d3_reroute, 2 * w_1e4932_exact, None),
        (G_d3_fmax, w_fmax_exact, ({"s"}, {"t"})),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for G, expected_flow, expected_cut in cases:
            R = flow_func(G, "s", "t", **kwargs)
            _assert_exact_flow_solution(
                G,
                R,
                "s",
                "t",
                expected_flow,
                expected_cut=expected_cut,
                flow_func=flow_func,
                kwargs=kwargs,
            )


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
def test_flow_real_linux_longdouble_extended_range(flow_func, kwargs, graph_cls):
    np = pytest.importorskip("numpy")
    if np.finfo(np.longdouble).maxexp <= 1024:
        pytest.skip("requires extended-range np.longdouble (maxexp > 1024)")

    ld_1e400 = np.longdouble("1e400")
    ld_1e400_exact = _exact_fraction(ld_1e400)
    ld_1e4932 = np.longdouble("1e4932")
    ld_1e4932_exact = _exact_fraction(ld_1e4932)
    ld_5e4931 = np.longdouble("5e4931")

    cap_d1_exact = Fraction(10**400 + 10**380)
    d1_flow = min(cap_d1_exact, ld_1e400_exact)
    d1_cut = (
        ({"s", "a"}, {"t"}) if ld_1e400_exact < cap_d1_exact else ({"s"}, {"a", "t"})
    )

    cases = [
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": cap_d1_exact}),
                    ("a", "t", {"capacity": ld_1e400}),
                ]
            ),
            d1_flow,
            d1_cut,
        ),
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": Fraction(10**400 + 10**382)}),
                    ("a", "t", {"capacity": ld_1e400}),
                ]
            ),
            ld_1e400_exact,
            ({"s", "a"}, {"t"}),
        ),
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": Fraction(10**400)}),
                    ("s", "b", {"capacity": Fraction(10**400)}),
                    ("b", "a", {"capacity": Fraction(10**400)}),
                    ("a", "t", {"capacity": ld_1e400}),
                ]
            ),
            ld_1e400_exact,
            ({"s", "a", "b"}, {"t"}),
        ),
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": Fraction(10**10000)}),
                    ("a", "t", {"capacity": ld_1e400}),
                ]
            ),
            ld_1e400_exact,
            ({"s", "a"}, {"t"}),
        ),
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": 10**10000}),
                    ("a", "t", {"capacity": ld_1e400}),
                ]
            ),
            ld_1e400_exact,
            ({"s", "a"}, {"t"}),
        ),
        (
            graph_cls([("s", "t", {"capacity": ld_1e4932})]),
            ld_1e4932_exact,
            ({"s"}, {"t"}),
        ),
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": ld_1e4932}),
                    ("a", "t", {"capacity": ld_1e4932}),
                ]
            ),
            ld_1e4932_exact,
            None,
        ),
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": ld_1e4932}),
                    ("a", "t", {"capacity": ld_1e4932}),
                    ("s", "b", {"capacity": ld_1e4932}),
                    ("b", "t", {"capacity": ld_1e4932}),
                ]
            ),
            2 * ld_1e4932_exact,
            None,
        ),
        (
            graph_cls(
                [
                    ("s", "a", {"capacity": ld_5e4931}),
                    ("s", "b", {"capacity": float("inf")}),
                    ("b", "a", {"capacity": float("inf")}),
                    ("a", "t", {"capacity": np.longdouble(1.0)}),
                ]
            ),
            Fraction(1),
            ({"s", "a", "b"}, {"t"}),
        ),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for G, expected_flow, expected_cut in cases:
            R = flow_func(G, "s", "t", **kwargs)
            _assert_exact_flow_solution(
                G,
                R,
                "s",
                "t",
                expected_flow,
                expected_cut=expected_cut,
                flow_func=flow_func,
                kwargs=kwargs,
            )


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_wide_float_159bit_fallback_and_64bit_unit_precision(flow_func, kwargs):
    # Exercises 3-chunk 159-bit _fraction_as_float_like fallback end-to-end when neither
    # as_integer_ratio() nor __int__() is available on the wide binary float.
    w_noexact = _LinuxLongDouble80NoExact("1e400")
    w_noexact_val = _wide_exact_fraction(w_noexact)
    G_fallback_a = nx.DiGraph(
        [
            ("s", "a", {"capacity": Fraction(10**400 + 10**382)}),
            ("a", "t", {"capacity": w_noexact}),
        ]
    )
    G_fallback_b = nx.DiGraph(
        [
            ("s", "a", {"capacity": w_noexact_val}),
            ("s", "b", {"capacity": w_noexact_val}),
            ("b", "a", {"capacity": w_noexact_val}),
            ("a", "t", {"capacity": w_noexact}),
        ]
    )
    # Exercises 64-bit precision preservation inside float64 range (bits 54..64).
    ld_unit = _LinuxLongDouble80(1.0) + _LinuxLongDouble80(2.0) ** (-63)
    G_unit_64 = nx.DiGraph(
        [
            ("s", "a", {"capacity": Fraction(1) + Fraction(1, 1 << 62)}),
            ("a", "t", {"capacity": ld_unit}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for G, expected_flow, expected_cut in (
            (G_fallback_a, w_noexact_val, ({"s", "a"}, {"t"})),
            (G_fallback_b, w_noexact_val, ({"s", "a", "b"}, {"t"})),
            (G_unit_64, _wide_exact_fraction(ld_unit), ({"s", "a"}, {"t"})),
        ):
            R = flow_func(G, "s", "t", **kwargs)
            _assert_exact_flow_solution(
                G,
                R,
                "s",
                "t",
                expected_flow,
                expected_cut=expected_cut,
                flow_func=flow_func,
                kwargs=kwargs,
            )


def _floor_ld80(wide_cls, exact_frac):
    """Return the largest 64-bit extended-precision value <= `exact_frac`."""
    cand = wide_cls(wide_cls._round_fraction(exact_frac), _raw=True)
    if cand._val > exact_frac:
        p = cand._val.numerator
        assert cand._val.denominator == 1
        e = p.bit_length() - 64
        ulp = 1 << (e - 1) if p == (1 << (p.bit_length() - 1)) else 1 << e
        cand = wide_cls(Fraction(p - ulp), _raw=True)
    assert cand._val <= exact_frac
    return cand


def _make_wide_inf_boundary_graph(graph_cls, cap, n_inf_edges):
    G = graph_cls([("s", "t", {"capacity": cap})])
    for i in range(n_inf_edges):
        G.add_edge("s", f"b{i}", capacity=float("inf"))
    return G


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize(
    ("graph_cls", "n_inf_edges"),
    [
        pytest.param(nx.DiGraph, 3, id="digraph_ninf_3"),
        pytest.param(nx.Graph, 24, id="graph_ninf_24"),
    ],
)
def test_flow_wide_float_safe_bound_rounding_margin(
    flow_func, kwargs, graph_cls, n_inf_edges
):
    # Regression test for 4-op upward-rounding overflow in build_residual_network's
    # safe_bound = 2 * (finite_sum + edge_mult * n_inf_edges * (3 * finite_sum))
    # when exact fs_q * mult <= fmax_exact.
    fmax_int = _LinuxLongDouble80._max_finite_int
    edge_mult = 1 if graph_cls is nx.DiGraph else 2
    mult = 6 * edge_mult * n_inf_edges + 2
    x = _floor_ld80(_LinuxLongDouble80, Fraction(fmax_int, mult))
    assert x._val * mult <= fmax_int
    assert x._val * (mult + 1) > fmax_int

    G = _make_wide_inf_boundary_graph(graph_cls, x, n_inf_edges)
    expected_cut = ({"s"} | {f"b{i}" for i in range(n_inf_edges)}, {"t"})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = flow_func(G, "s", "t", **kwargs)
        assert type(R.graph["inf"]) is int
        _assert_exact_flow_solution(
            G,
            R,
            "s",
            "t",
            x._val,
            expected_cut=expected_cut,
            flow_func=flow_func,
            kwargs=kwargs,
        )


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_wide_float_safe_bound_elif_fallback_boundary(
    monkeypatch, flow_func, kwargs
):
    # Exercises the `elif (fmax := _float_like_max(finite_sum)) is not None:` branch
    # at upward-rounded `fmax / mult` (mult=14 -> fmax/14 rounds up, so `==` bypassed
    # strict `>`), 4-op rounding boundaries (DiGraph n_inf=3, Graph n_inf=24), and
    # the exact `>= fmax / (mult + 1)` promotion boundary.
    fmax_ld = _LinuxLongDouble80._max_finite
    fmax_int = _LinuxLongDouble80._max_finite_int
    q_up_14 = fmax_ld / 14
    assert q_up_14._val * 14 > fmax_int
    q_eq_15 = fmax_ld / 15
    x_dg3 = _floor_ld80(_LinuxLongDouble80, Fraction(fmax_int, 20))
    x_g24 = _floor_ld80(_LinuxLongDouble80, Fraction(fmax_int, 290))

    monkeypatch.setattr(
        "networkx.algorithms.flow.utils._exact_wide_fraction", lambda _: None
    )
    cases = [
        (nx.DiGraph, 2, q_up_14),
        (nx.DiGraph, 2, q_eq_15),
        (nx.DiGraph, 3, x_dg3),
        (nx.Graph, 24, x_g24),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for graph_cls, n_inf_edges, cap in cases:
            G = _make_wide_inf_boundary_graph(graph_cls, cap, n_inf_edges)
            expected_cut = ({"s"} | {f"b{i}" for i in range(n_inf_edges)}, {"t"})
            R = flow_func(G, "s", "t", **kwargs)
            assert type(R.graph["inf"]) is int
            _assert_exact_flow_solution(
                G,
                R,
                "s",
                "t",
                cap._val,
                expected_cut=expected_cut,
                flow_func=flow_func,
                kwargs=kwargs,
            )


def test_build_residual_network_noexact_elif_fallback_boundary():
    # Directly exercises _LinuxLongDouble80NoExact (naturally _exact_wide_fraction -> None):
    # - At upward-rounded fmax/14 (mult=14) and 4-op rounding boundaries (mult=20, 290),
    #   must enter promotion path (TypeError from disabled __int__) with zero RuntimeWarning
    #   overflow in safe_bound.
    # - Safely below fmax / (mult + 1), must stay _LinuxLongDouble80NoExact with zero warnings.
    fmax_noexact = _LinuxLongDouble80NoExact._max_finite
    fmax_int = _LinuxLongDouble80NoExact._max_finite_int
    q_up_14 = fmax_noexact / 14
    assert q_up_14._val * 14 > fmax_int
    x_dg3 = _floor_ld80(_LinuxLongDouble80NoExact, Fraction(fmax_int, 20))
    x_g24 = _floor_ld80(_LinuxLongDouble80NoExact, Fraction(fmax_int, 290))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for graph_cls, n_inf_edges, cap in (
            (nx.DiGraph, 2, q_up_14),
            (nx.DiGraph, 3, x_dg3),
            (nx.Graph, 24, x_g24),
        ):
            G = _make_wide_inf_boundary_graph(graph_cls, cap, n_inf_edges)
            with pytest.raises(TypeError, match=r"int\(\) disabled"):
                build_residual_network(G, "capacity")

        safe_cap = fmax_noexact / 16
        G_safe = _make_wide_inf_boundary_graph(nx.DiGraph, safe_cap, 2)
        R_safe = build_residual_network(G_safe, "capacity")
        assert isinstance(R_safe.graph["inf"], _LinuxLongDouble80NoExact)
        assert R_safe.graph["inf"] == 3 * safe_cap


def _assert_exact_conservation(G, fd, s, t, expected_value, *, exact_type=None):
    if exact_type is Decimal:
        with decimal.localcontext() as ctx:
            ctx.prec = 6000
            ctx.Emax = 100000
            ctx.Emin = -100000
            cons = {
                u: sum((Decimal(fd[v].get(u, 0)) for v in G), Decimal(0))
                - sum((Decimal(x) for x in fd[u].values()), Decimal(0))
                for u in G
            }
            assert cons[s] == -expected_value
            assert cons[t] == expected_value
            for u in G:
                if u not in (s, t):
                    assert cons[u] == 0
    else:
        exp = _exact_fraction(expected_value)
        cons = {
            u: sum((_exact_fraction(fd[v].get(u, 0)) for v in G), Fraction(0))
            - sum((_exact_fraction(x) for x in fd[u].values()), Fraction(0))
            for u in G
        }
        assert cons[s] == -exp
        assert cons[t] == exp
        for u in G:
            if u not in (s, t):
                assert cons[u] == 0


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_multiscale_float_absorption_exact_conservation(flow_func, kwargs):
    # Reproducer 1A: 1e18 alongside 50.0 / 100.0 (preflow_push dropped 28.0).
    G_1a = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e18}),
            ("s", "b", {"capacity": 50.0}),
            ("a", "b", {"capacity": 1e18}),
            ("b", "t", {"capacity": 100.0}),
            ("a", "a", {"capacity": 1e18}),
        ]
    )
    # Reproducer 1B: augmenting 1.0 before 1e18 across all 6 solvers.
    G_1b = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e18}),
            ("a", "t", {"capacity": 1.0}),
            ("a", "b", {"capacity": 1e18}),
            ("b", "t", {"capacity": 1e18}),
        ]
    )
    # Partial float64 rounding violation where scale + min != scale yet ULP > min.
    G_partial = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e18}),
            ("s", "b", {"capacity": 600.0}),
            ("a", "b", {"capacity": 1e18}),
            ("b", "t", {"capacity": 700.0}),
        ]
    )
    # Suite #12 1e16 + 1.0 regime (directed & undirected).
    G_1e16_dir = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e16}),
            ("s", "b", {"capacity": 1.0}),
            ("a", "b", {"capacity": 1e16}),
            ("b", "t", {"capacity": 7.0}),
        ]
    )
    G_1e16_undir = nx.Graph(
        [
            ("s", "a", {"capacity": 1e16}),
            ("s", "b", {"capacity": 1.0}),
            ("a", "b", {"capacity": 1e16}),
            ("b", "t", {"capacity": 7.0}),
        ]
    )
    # Sub-2**53 multi-scale float absorption (1e15 + 0.01 and 1.0 + 1e-18).
    G_small_a = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e15}),
            ("s", "b", {"capacity": 0.01}),
            ("a", "b", {"capacity": 1e15}),
            ("b", "t", {"capacity": 0.05}),
        ]
    )
    G_small_b = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1.0}),
            ("a", "t", {"capacity": 1e-18}),
            ("a", "b", {"capacity": 1.0}),
            ("b", "t", {"capacity": 1.0}),
        ]
    )
    # Extreme 1e308 + 1.0 and 1e308 + 1e-308 (dyadic Fractions, zero overflow/warnings).
    G_308_a = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e308}),
            ("s", "b", {"capacity": 1.0}),
            ("a", "b", {"capacity": 1e308}),
            ("b", "t", {"capacity": 5.0}),
        ]
    )
    G_308_b = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e308}),
            ("a", "t", {"capacity": 1e-308}),
            ("a", "b", {"capacity": 1e308}),
            ("b", "t", {"capacity": 1e308}),
        ]
    )
    # Multi-scale float with infinite-capacity edges + disconnected node.
    G_inf = nx.DiGraph(
        [
            ("s", "a", {"capacity": float("inf")}),
            ("s", "b", {"capacity": 1.0}),
            ("a", "b", {"capacity": float("inf")}),
            ("b", "t", {"capacity": 5.0}),
            ("x", "y", {"capacity": 4e15}),
        ]
    )
    G_inf.add_node("iso")

    cases = [
        (G_1a, Fraction(100)),
        (G_1b, Fraction(10**18)),
        (G_partial, Fraction(700)),
        (G_1e16_dir, Fraction(7)),
        (G_1e16_undir, Fraction(7)),
        (G_small_a, Fraction(0.05)),
        (G_small_b, Fraction(1)),
        (G_308_a, Fraction(5)),
        (G_308_b, Fraction(1e308)),
        (G_inf, Fraction(5)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for G, expected in cases:
            if kwargs.get("value_only"):
                fv = nx.maximum_flow_value(G, "s", "t", flow_func=flow_func, **kwargs)
                assert _exact_fraction(fv) == expected
            else:
                fv, fd = nx.maximum_flow(G, "s", "t", flow_func=flow_func, **kwargs)
                assert _exact_fraction(fv) == expected
                _assert_exact_conservation(G, fd, "s", "t", expected)
                cv, (cs, ct) = nx.minimum_cut(
                    G, "s", "t", flow_func=flow_func, **kwargs
                )
                assert _exact_fraction(cv) == expected
                assert "s" in cs and "t" in ct and (cs | ct) == set(G)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_multiscale_narrow_numpy_float_absorption(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    G_f16 = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float16(2048.0)}),
            ("s", "b", {"capacity": np.float16(0.5)}),
            ("a", "b", {"capacity": np.float16(2048.0)}),
            ("b", "t", {"capacity": np.float16(3.5)}),
        ]
    )
    G_f32 = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float32(1e10)}),
            ("s", "b", {"capacity": np.float32(1.0)}),
            ("a", "b", {"capacity": np.float32(1e10)}),
            ("b", "t", {"capacity": np.float32(5.0)}),
        ]
    )
    G_f32_huge = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float32(1e38)}),
            ("a", "t", {"capacity": np.float32(1.0)}),
            ("a", "b", {"capacity": np.float32(1e38)}),
            ("b", "t", {"capacity": np.float32(1e38)}),
        ]
    )
    cases = [
        (G_f16, Fraction(7, 2)),
        (G_f32, Fraction(5)),
        (G_f32_huge, Fraction(float(np.float32(1e38)))),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for G, expected in cases:
            if kwargs.get("value_only"):
                fv = nx.maximum_flow_value(G, "s", "t", flow_func=flow_func, **kwargs)
                assert _exact_fraction(fv) == expected
            else:
                fv, fd = nx.maximum_flow(G, "s", "t", flow_func=flow_func, **kwargs)
                assert _exact_fraction(fv) == expected
                _assert_exact_conservation(G, fd, "s", "t", expected)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
@pytest.mark.parametrize(
    ("big_str", "small_str", "sink_str"),
    [
        ("1e30", "1", "5"),
        ("1e5000", "1", "5"),
        ("1e30", "0.25", "1.5"),
    ],
    ids=["dec_1e30", "dec_1e5000", "dec_1e30_frac"],
)
def test_flow_multiscale_decimal_absorption_under_float_op_trap(
    flow_func, kwargs, big_str, small_str, sink_str
):
    # Reproducer 1C (1e30 + 1) and huge-exponent 1e5000 + 1 under FloatOperation trap.
    big = Decimal(big_str)
    small = Decimal(small_str)
    sink = Decimal(sink_str)

    G_dir = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("s", "b", {"capacity": small}),
            ("a", "b", {"capacity": big}),
            ("b", "t", {"capacity": sink}),
        ]
    )
    G_aug = nx.DiGraph(
        [
            ("s", "a", {"capacity": big}),
            ("a", "t", {"capacity": small}),
            ("a", "b", {"capacity": big}),
            ("b", "t", {"capacity": big}),
        ]
    )
    G_undir = nx.Graph(
        [
            ("s", "a", {"capacity": big}),
            ("s", "b", {"capacity": small}),
            ("a", "b", {"capacity": big}),
            ("b", "t", {"capacity": sink}),
        ]
    )

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        for G, exp in ((G_dir, sink), (G_aug, big), (G_undir, sink)):
            if kwargs.get("value_only"):
                fv = nx.maximum_flow_value(G, "s", "t", flow_func=flow_func, **kwargs)
                assert fv == exp
                assert isinstance(fv, Decimal)
            else:
                fv, fd = nx.maximum_flow(G, "s", "t", flow_func=flow_func, **kwargs)
                assert fv == exp
                assert isinstance(fv, Decimal)
                _assert_exact_conservation(G, fd, "s", "t", exp, exact_type=Decimal)
                cv, (cs, ct) = nx.minimum_cut(
                    G, "s", "t", flow_func=flow_func, **kwargs
                )
                assert cv == exp
                assert isinstance(cv, Decimal)
                assert "s" in cs and "t" in ct and (cs | ct) == set(G)


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_multiscale_cutoffs_float_decimal_fraction(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    # Multi-scale float graph with float, int, Fraction, Decimal, and narrow NumPy cutoffs.
    G_flt = nx.DiGraph(
        [
            ("s", "a", {"capacity": 1e18}),
            ("a", "t", {"capacity": 0.5}),
            ("s", "b", {"capacity": 1e18}),
            ("b", "t", {"capacity": 2.0}),
        ]
    )
    for cutoff in (1.0, 1, Fraction(3, 4), Decimal("0.75"), np.float16(1.0)):
        R = flow_func(G_flt, "s", "t", cutoff=cutoff, **kwargs)
        fv = _exact_fraction(R.graph["flow_value"])
        assert _exact_fraction(cutoff) <= fv <= Fraction(5, 2)

    # Multi-scale Decimal graph with Decimal cutoff under FloatOperation trap.
    G_dec = nx.DiGraph(
        [
            ("s", "a", {"capacity": Decimal("1e30")}),
            ("a", "t", {"capacity": Decimal("1")}),
            ("s", "b", {"capacity": Decimal("1e30")}),
            ("b", "t", {"capacity": Decimal("2")}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        R_dec = flow_func(G_dec, "s", "t", cutoff=Decimal("1.5"), **kwargs)
        assert isinstance(R_dec.graph["flow_value"], Decimal)
        assert Decimal("1.5") <= R_dec.graph["flow_value"] <= Decimal("3")

    # Fraction graph with Decimal cutoff under FloatOperation trap (including sap two_phase=True).
    G_frac = nx.DiGraph(
        [
            ("s", "t", {"capacity": Fraction(1, 2)}),
            ("s", "a", {"capacity": Fraction(1, 2)}),
            ("a", "b", {"capacity": Fraction(1, 2)}),
            ("b", "t", {"capacity": Fraction(1, 2)}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        R_frac = flow_func(G_frac, "s", "t", cutoff=Decimal("0.75"), **kwargs)
        assert R_frac.graph["flow_value"] == 1


def test_gomory_hu_tree_multiscale_float_and_decimal():
    G_flt = nx.Graph(
        [
            ("s", "a", {"capacity": 1e18}),
            ("s", "b", {"capacity": 50.0}),
            ("a", "b", {"capacity": 1e18}),
            ("b", "t", {"capacity": 100.0}),
        ]
    )
    G_1b_flt = nx.Graph(
        [
            ("s", "a", {"capacity": 1e18}),
            ("a", "t", {"capacity": 1.0}),
            ("a", "b", {"capacity": 1e18}),
            ("b", "t", {"capacity": 1e18}),
        ]
    )
    for ff in (None, preflow_push):
        T_flt = nx.gomory_hu_tree(G_flt, flow_func=ff)
        path = nx.shortest_path(T_flt, "s", "t")
        min_cut_st = min(T_flt[u][v]["weight"] for u, v in zip(path, path[1:]))
        assert _exact_fraction(min_cut_st) == Fraction(100)

        T_1b = nx.gomory_hu_tree(G_1b_flt, flow_func=ff)
        path_at = nx.shortest_path(T_1b, "a", "t")
        min_cut_at = min(T_1b[u][v]["weight"] for u, v in zip(path_at, path_at[1:]))
        assert _exact_fraction(min_cut_at) == Fraction(10**18 + 1)

    G_dec = nx.Graph(
        [
            ("s", "a", {"capacity": Decimal("1e30")}),
            ("s", "b", {"capacity": Decimal("1")}),
            ("a", "b", {"capacity": Decimal("1e30")}),
            ("b", "t", {"capacity": Decimal("5")}),
        ]
    )
    G_1b_dec = nx.Graph(
        [
            ("s", "a", {"capacity": Decimal("1e30")}),
            ("a", "t", {"capacity": Decimal("1")}),
            ("a", "b", {"capacity": Decimal("1e30")}),
            ("b", "t", {"capacity": Decimal("1e30")}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        for ff in (None, preflow_push):
            T_dec = nx.gomory_hu_tree(G_dec, flow_func=ff)
            path_d = nx.shortest_path(T_dec, "s", "t")
            min_cut_d = min(T_dec[u][v]["weight"] for u, v in zip(path_d, path_d[1:]))
            assert min_cut_d == Decimal("5")
            assert isinstance(min_cut_d, Decimal)

            T_1b_dec = nx.gomory_hu_tree(G_1b_dec, flow_func=ff)
            path_at_d = nx.shortest_path(T_1b_dec, "a", "t")
            min_cut_at_d = min(
                T_1b_dec[u][v]["weight"] for u, v in zip(path_at_d, path_at_d[1:])
            )
            assert min_cut_at_d == Decimal("1000000000000000000000000000001")
            assert isinstance(min_cut_at_d, Decimal)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_multiscale_numpy_int_exact_promotion(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    cases = []
    for int_cls in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint64):
        cases.append(
            (
                nx.Graph(
                    [
                        ("s", "a", {"capacity": int_cls(1)}),
                        ("a", "t", {"capacity": 1e-20}),
                    ]
                ),
                Fraction(1e-20),
            )
        )
        cases.append(
            (
                nx.DiGraph(
                    [
                        ("s", "a", {"capacity": int_cls(1)}),
                        ("a", "t", {"capacity": 1e-20}),
                    ]
                ),
                Fraction(1e-20),
            )
        )
        cases.append(
            (
                nx.DiGraph(
                    [
                        ("s", "a", {"capacity": int_cls(1)}),
                        ("a", "t", {"capacity": 1e-20}),
                        ("a", "b", {"capacity": int_cls(1)}),
                        ("b", "t", {"capacity": int_cls(1)}),
                    ]
                ),
                Fraction(1),
            )
        )
        cases.append(
            (
                nx.Graph(
                    [
                        ("s", "a", {"capacity": int_cls(1)}),
                        ("a", "t", {"capacity": Fraction(1, 10**30)}),
                    ]
                ),
                Fraction(1, 10**30),
            )
        )
        cases.append(
            (
                nx.DiGraph(
                    [
                        ("s", "a", {"capacity": int_cls(1)}),
                        ("a", "t", {"capacity": Fraction(1, 10**30)}),
                    ]
                ),
                Fraction(1, 10**30),
            )
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for G, expected in cases:
            fv, fd = nx.maximum_flow(G, "s", "t", flow_func=flow_func, **kwargs)
            assert _exact_fraction(fv) == expected
            _assert_exact_conservation(G, fd, "s", "t", expected)
            cv, (cs, ct) = nx.minimum_cut(G, "s", "t", flow_func=flow_func, **kwargs)
            assert _exact_fraction(cv) == expected
            assert "s" in cs and "t" in ct and (cs | ct) == set(G)


@pytest.mark.parametrize(("flow_func", "kwargs"), _ALL_FLOW_SOLVERS)
def test_flow_mixed_narrow_numpy_float_absorption(flow_func, kwargs):
    np = pytest.importorskip("numpy")

    G_f16_then_f32 = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float16(2048.0)}),
            ("a", "t", {"capacity": np.float16(0.5)}),
            ("a", "b", {"capacity": np.float32(2048.0)}),
            ("b", "t", {"capacity": np.float16(2048.0)}),
        ]
    )
    G_f32_then_f16 = nx.DiGraph(
        [
            ("s", "a", {"capacity": np.float32(2048.0)}),
            ("a", "t", {"capacity": np.float16(0.5)}),
            ("a", "b", {"capacity": np.float16(2048.0)}),
            ("b", "t", {"capacity": np.float16(2048.0)}),
        ]
    )
    G_undir = nx.Graph(
        [
            ("s", "a", {"capacity": np.float16(2048.0)}),
            ("a", "t", {"capacity": np.float16(0.5)}),
            ("a", "b", {"capacity": np.float32(2048.0)}),
            ("b", "t", {"capacity": np.float16(2048.0)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for G in (G_f16_then_f32, G_f32_then_f16, G_undir):
            fv, fd = nx.maximum_flow(G, "s", "t", flow_func=flow_func, **kwargs)
            assert _exact_fraction(fv) == Fraction(2048)
            _assert_exact_conservation(G, fd, "s", "t", Fraction(2048))
            cv, (cs, ct) = nx.minimum_cut(G, "s", "t", flow_func=flow_func, **kwargs)
            assert _exact_fraction(cv) == Fraction(2048)
            assert "s" in cs and "t" in ct and (cs | ct) == set(G)


@pytest.mark.parametrize(("flow_func", "kwargs"), _AUGMENTING_FLOW_FUNCS)
def test_flow_decimal_cutoff_on_int_residual_precision(flow_func, kwargs):
    G = nx.DiGraph(
        [
            ("s", "t", {"capacity": 1}),
            ("s", "a", {"capacity": 10**30}),
            ("a", "b", {"capacity": 10**30}),
            ("b", "c", {"capacity": 10**30}),
            ("c", "t", {"capacity": 10**30}),
            ("s", "d", {"capacity": 1}),
            ("d", "e", {"capacity": 1}),
            ("e", "f", {"capacity": 1}),
            ("f", "t", {"capacity": 1}),
        ]
    )
    for cutoff in (
        Decimal("1000000000000000000000000000002"),
        Decimal("1000000000000000000000000000001.5"),
    ):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            R = flow_func(G, "s", "t", cutoff=cutoff, **kwargs)
            assert R.graph["flow_value"] == 10**30 + 2
            assert R.graph["flow_value"] >= cutoff


@pytest.mark.parametrize(
    ("flow_func", "kwargs"),
    [
        *_ALL_FLOW_SOLVERS,
        pytest.param(preflow_push, {"value_only": True}, id="preflow_push_value_only"),
    ],
)
@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
def test_flow_decimal_mixed_numpy_int_all_solvers(flow_func, kwargs, graph_cls):
    np = pytest.importorskip("numpy")

    with (
        warnings.catch_warnings(),
        decimal.localcontext() as ctx,
    ):
        warnings.simplefilter("error", RuntimeWarning)
        ctx.traps[decimal.FloatOperation] = True
        for int_cls in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint64):
            G_int_bottleneck = graph_cls(
                [
                    ("s", "a", {"capacity": Decimal("10")}),
                    ("a", "b", {"capacity": int_cls(1)}),
                    ("b", "t", {"capacity": Decimal("10")}),
                ]
            )
            G_dec_bottleneck = graph_cls(
                [
                    ("s", "a", {"capacity": int_cls(10)}),
                    ("a", "b", {"capacity": Decimal("0.5")}),
                    ("b", "t", {"capacity": int_cls(10)}),
                ]
            )
            G_multiscale = graph_cls(
                [
                    ("s", "a", {"capacity": Decimal("1e5000")}),
                    ("a", "b", {"capacity": int_cls(1)}),
                    ("b", "t", {"capacity": Decimal("1e5000")}),
                    ("s", "c", {"capacity": int_cls(1)}),
                    ("c", "t", {"capacity": Decimal("0.25")}),
                ]
            )
            for G, expected in (
                (G_int_bottleneck, Decimal("1")),
                (G_dec_bottleneck, Decimal("0.5")),
                (G_multiscale, Decimal("1.25")),
            ):
                if kwargs.get("value_only"):
                    R_vo = flow_func(G, "s", "t", **kwargs)
                    assert R_vo.graph["flow_value"] == expected
                    fv = nx.maximum_flow_value(G, "s", "t", flow_func=flow_func)
                    assert fv == expected
                else:
                    fv, fd = nx.maximum_flow(G, "s", "t", flow_func=flow_func, **kwargs)
                    assert fv == expected
                    _assert_exact_conservation(
                        G, fd, "s", "t", expected, exact_type=Decimal
                    )
                    cv, (cs, ct) = nx.minimum_cut(
                        G, "s", "t", flow_func=flow_func, **kwargs
                    )
                    assert cv == expected
                    assert "s" in cs and "t" in ct and (cs | ct) == set(G)


@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph])
@pytest.mark.parametrize("trap_float_op", [False, True], ids=["no_trap", "float_trap"])
def test_flow_decimal_float_cutoff_two_phase_and_all_solvers(graph_cls, trap_float_op):
    np = pytest.importorskip("numpy")

    G_dec = graph_cls(
        [
            ("s", "t", {"capacity": Decimal("0.5")}),
            ("s", "a", {"capacity": Decimal("0.5")}),
            ("a", "b", {"capacity": Decimal("0.5")}),
            ("b", "t", {"capacity": Decimal("0.5")}),
        ]
    )
    G_flt = graph_cls(
        [
            ("s", "t", {"capacity": 0.5}),
            ("s", "a", {"capacity": 0.5}),
            ("a", "b", {"capacity": 0.5}),
            ("b", "t", {"capacity": 0.5}),
        ]
    )
    G_dec_big = graph_cls(
        [
            ("s", "t", {"capacity": Decimal("0.5")}),
            ("s", "a", {"capacity": Decimal("1e5000")}),
            ("a", "b", {"capacity": Decimal("1e5000")}),
            ("b", "t", {"capacity": Decimal("1e5000")}),
        ]
    )
    G_dec_tiny = graph_cls(
        [
            ("s", "t", {"capacity": Decimal("1e-5000")}),
            ("s", "a", {"capacity": Decimal("1")}),
            ("a", "b", {"capacity": Decimal("1")}),
            ("b", "t", {"capacity": Decimal("1")}),
        ]
    )

    with (
        warnings.catch_warnings(),
        decimal.localcontext() as ctx,
    ):
        warnings.simplefilter("error", RuntimeWarning)
        ctx.traps[decimal.FloatOperation] = trap_float_op

        # Uncapped reference from preflow_push agrees with all augmenting solvers.
        ref_dec = preflow_push(G_dec, "s", "t").graph["flow_value"]
        ref_flt = preflow_push(G_flt, "s", "t").graph["flow_value"]
        ref_big = preflow_push(G_dec_big, "s", "t").graph["flow_value"]
        ref_tiny = preflow_push(G_dec_tiny, "s", "t").graph["flow_value"]
        assert ref_dec == Decimal("1.0")
        assert ref_flt == 1.0

        with decimal.localcontext() as exact_ctx:
            exact_ctx.prec = 6000
            exact_ctx.Emax = 100000
            exact_ctx.Emin = -100000
            expected_big = Decimal("1e5000") + Decimal("0.5")
            expected_tiny = Decimal("1") + Decimal("1e-5000")
        assert ref_big == expected_big
        assert ref_tiny == expected_tiny

        for flow_func, kwargs in (
            (edmonds_karp, {}),
            (dinitz, {}),
            (boykov_kolmogorov, {}),
            (shortest_augmenting_path, {"two_phase": False}),
            (shortest_augmenting_path, {"two_phase": True}),
        ):
            for cutoff in (0.75, np.float16(0.75), np.float32(0.75)):
                R_dec = flow_func(G_dec, "s", "t", cutoff=cutoff, **kwargs)
                assert R_dec.graph["flow_value"] == ref_dec
                assert isinstance(R_dec.graph["flow_value"], Decimal)

            for cutoff in (Decimal("0.75"), Decimal("1e5000")):
                R_flt = flow_func(G_flt, "s", "t", cutoff=cutoff, **kwargs)
                assert R_flt.graph["flow_value"] == ref_flt
                assert isinstance(R_flt.graph["flow_value"], float)

            for cutoff in (0.75, 1e308):
                R_big = flow_func(G_dec_big, "s", "t", cutoff=cutoff, **kwargs)
                assert R_big.graph["flow_value"] == ref_big
                assert isinstance(R_big.graph["flow_value"], Decimal)

            R_tiny = flow_func(G_dec_tiny, "s", "t", cutoff=0.75, **kwargs)
            assert R_tiny.graph["flow_value"] == ref_tiny
            assert isinstance(R_tiny.graph["flow_value"], Decimal)

        # Verify sap two_phase=True actually stops early at rem_cutoff on extra path.
        G_extra = graph_cls(
            [
                ("s", "t", {"capacity": Decimal("0.5")}),
                ("s", "a", {"capacity": Decimal("0.25")}),
                ("a", "b", {"capacity": Decimal("0.25")}),
                ("b", "t", {"capacity": Decimal("0.25")}),
                ("s", "c", {"capacity": Decimal("1.0")}),
                ("c", "d", {"capacity": Decimal("1.0")}),
                ("d", "t", {"capacity": Decimal("1.0")}),
            ]
        )
        R_stop = shortest_augmenting_path(
            G_extra, "s", "t", two_phase=True, cutoff=0.75
        )
        assert R_stop.graph["flow_value"] == Decimal("0.75")


def test_add_sub_and_cmp_residual_decimal_mixed_under_float_op_trap():
    np = pytest.importorskip("numpy")

    with (
        warnings.catch_warnings(),
        decimal.localcontext() as ctx,
    ):
        warnings.simplefilter("error", RuntimeWarning)
        ctx.traps[decimal.FloatOperation] = True

        # Finite Decimal + float / narrow NumPy float / signed NumPy int.
        assert _add_sub_residual(Decimal("0.5"), 0.75) == Decimal("1.25")
        assert _add_sub_residual(0.5, Decimal("0.75")) == Decimal("1.25")
        assert _add_sub_residual(0.75, Decimal("0.5"), subtract=True) == Decimal("0.25")
        assert _add_sub_residual(Decimal("0.75"), 0.5, subtract=True) == Decimal("0.25")
        assert _add_sub_residual(Decimal("0.5"), np.float16(0.75)) == Decimal("1.25")
        assert _add_sub_residual(
            np.float32(0.75), Decimal("0.5"), subtract=True
        ) == Decimal("0.25")
        assert _add_sub_residual(Decimal("10"), np.int64(1)) == Decimal("11")
        assert _add_sub_residual(
            np.int64(10), Decimal("0.5"), subtract=True
        ) == Decimal("9.5")

        # Extreme Decimal("1e5000") mixed with float must preserve exact precision.
        big = Decimal("1e5000")
        assert Fraction(_add_sub_residual(big, 0.75)) == Fraction(big) + Fraction(0.75)
        assert Fraction(_add_sub_residual(big, 0.75, subtract=True)) == Fraction(
            big
        ) - Fraction(0.75)
        assert Fraction(_add_sub_residual(0.75, big, subtract=True)) == Fraction(
            0.75
        ) - Fraction(big)
        assert Fraction(_add_sub_residual(big, 1e308, subtract=True)) == Fraction(
            big
        ) - Fraction(1e308)

        # Non-finite Decimal / float / Fraction combinations stay clean & trap-safe.
        assert _add_sub_residual(Decimal("Infinity"), 0.75, subtract=True) == Decimal(
            "Infinity"
        )
        assert _add_sub_residual(0.75, Decimal("Infinity"), subtract=True) == Decimal(
            "-Infinity"
        )
        assert _add_sub_residual(Decimal("0.5"), float("inf")) == Decimal("Infinity")
        assert _add_sub_residual(
            Decimal("0.5"), float("inf"), subtract=True
        ) == Decimal("-Infinity")
        assert _add_sub_residual(Decimal("0.5"), float("nan")).is_nan()
        assert _add_sub_residual(Decimal("NaN"), 0.5).is_nan()
        assert _add_sub_residual(
            Decimal("Infinity"), Fraction(1, 2), subtract=True
        ) == Decimal("Infinity")
        assert _add_sub_residual(
            Fraction(1, 2), Decimal("Infinity"), subtract=True
        ) == Decimal("-Infinity")

        # Residual comparison helpers must be exact and FloatOperation-trap safe.
        assert _lt_residual(Decimal("0.5"), 0.75) is True
        assert _lt_residual(0.5, Decimal("0.75")) is True
        assert _lt_residual(Decimal("0.5"), np.float16(0.75)) is True
        assert _lt_residual(Decimal("0.5"), np.int64(1)) is True
        assert _lt_residual(1e308, big) is True
        assert _lt_residual(big, 1e308) is False
        assert _eq_residual(Decimal("0.5"), 0.5) is True
        assert _eq_residual(Decimal("1"), np.int64(1)) is True
        assert _min_residual(Decimal("0.5"), 0.75) == Decimal("0.5")
        assert _min_residual(0.5, Decimal("0.75")) == 0.5
        assert _min_residual(Decimal("10"), np.int64(1)) == 1

        # Prebuilt/direct residual edge augmentation mixing Decimal and signed NumPy int.
        af = {"capacity": Decimal("10"), "flow": 0}
        ar = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(af, ar, np.int64(1)) is False
        assert af["flow"] == 1
        assert ar["flow"] == -1
        af2 = {"capacity": np.int64(1), "flow": 0}
        ar2 = {"capacity": 0, "flow": 0}
        assert _augment_residual_edge(af2, ar2, Decimal("1")) is True
        assert af2["flow"] == Decimal("1")
        assert ar2["flow"] == Decimal("-1")
