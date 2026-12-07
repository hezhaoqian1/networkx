"""Unit tests for the :mod:`networkx.algorithms.structuralholes` module."""

import math
import warnings
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx
from networkx.algorithms.structuralholes import (
    mutual_weight,
    normalized_mutual_weight,
)
from networkx.classes.tests import dispatch_interface


class TestStructuralHolesNoScipy:
    """Unit tests for computing measures of structural holes.

    The expected values for these functions were originally computed using the
    proprietary software `UCINET`_ and the free software `IGraph`_ , and then
    computed by hand to make sure that the results are correct.

    .. _UCINET: https://sites.google.com/site/ucinetsoftware/home
    .. _IGraph: http://igraph.org/

    """

    def setup_method(self):
        self.D = nx.DiGraph()
        self.D.add_edges_from([(0, 1), (0, 2), (1, 0), (2, 1)])
        self.D_weights = {(0, 1): 2, (0, 2): 2, (1, 0): 1, (2, 1): 1}
        # Example from http://www.analytictech.com/connections/v20(1)/holes.htm
        self.G = nx.Graph()
        self.G.add_edges_from(
            [
                ("A", "B"),
                ("A", "F"),
                ("A", "G"),
                ("A", "E"),
                ("E", "G"),
                ("F", "G"),
                ("B", "G"),
                ("B", "D"),
                ("D", "G"),
                ("G", "C"),
            ]
        )
        self.G_weights = {
            ("A", "B"): 2,
            ("A", "F"): 3,
            ("A", "G"): 5,
            ("A", "E"): 2,
            ("E", "G"): 8,
            ("F", "G"): 3,
            ("B", "G"): 4,
            ("B", "D"): 1,
            ("D", "G"): 3,
            ("G", "C"): 10,
        }
        self.Dnodes = list(self.D)
        self.Gnodes = list(self.G)

    def test_constraint_directed(self):
        constraint = nx.constraint(self.D, nodes=self.Dnodes)
        assert constraint[0] == pytest.approx(1.003, abs=1e-3)
        assert constraint[1] == pytest.approx(1.003, abs=1e-3)
        assert constraint[2] == pytest.approx(1.389, abs=1e-3)

    def test_effective_size_directed(self):
        effective_size = nx.effective_size(self.D, nodes=self.Dnodes)
        assert effective_size[0] == pytest.approx(1.167, abs=1e-3)
        assert effective_size[1] == pytest.approx(1.167, abs=1e-3)
        assert effective_size[2] == pytest.approx(1, abs=1e-3)

    def test_constraint_weighted_directed(self):
        D = self.D.copy()
        nx.set_edge_attributes(D, self.D_weights, "weight")
        constraint = nx.constraint(D, weight="weight", nodes=self.Dnodes)
        assert constraint[0] == pytest.approx(0.840, abs=1e-3)
        assert constraint[1] == pytest.approx(1.143, abs=1e-3)
        assert constraint[2] == pytest.approx(1.378, abs=1e-3)

    def test_effective_size_weighted_directed(self):
        D = self.D.copy()
        nx.set_edge_attributes(D, self.D_weights, "weight")
        effective_size = nx.effective_size(D, weight="weight", nodes=self.Dnodes)
        assert effective_size[0] == pytest.approx(1.567, abs=1e-3)
        assert effective_size[1] == pytest.approx(1.083, abs=1e-3)
        assert effective_size[2] == pytest.approx(1, abs=1e-3)

    def test_constraint_undirected(self):
        constraint = nx.constraint(self.G, nodes=self.Gnodes)
        assert constraint["G"] == pytest.approx(0.400, abs=1e-3)
        assert constraint["A"] == pytest.approx(0.595, abs=1e-3)
        assert constraint["C"] == pytest.approx(1, abs=1e-3)

    def test_effective_size_undirected_borgatti(self):
        effective_size = nx.effective_size(self.G, nodes=self.Gnodes)
        assert effective_size["G"] == pytest.approx(4.67, abs=1e-2)
        assert effective_size["A"] == pytest.approx(2.50, abs=1e-2)
        assert effective_size["C"] == pytest.approx(1, abs=1e-2)

    def test_effective_size_undirected(self):
        G = self.G.copy()
        nx.set_edge_attributes(G, 1, "weight")
        effective_size = nx.effective_size(G, weight="weight", nodes=self.Gnodes)
        assert effective_size["G"] == pytest.approx(4.67, abs=1e-2)
        assert effective_size["A"] == pytest.approx(2.50, abs=1e-2)
        assert effective_size["C"] == pytest.approx(1, abs=1e-2)

    def test_constraint_weighted_undirected(self):
        G = self.G.copy()
        nx.set_edge_attributes(G, self.G_weights, "weight")
        constraint = nx.constraint(G, weight="weight", nodes=self.Gnodes)
        assert constraint["G"] == pytest.approx(0.299, abs=1e-3)
        assert constraint["A"] == pytest.approx(0.795, abs=1e-3)
        assert constraint["C"] == pytest.approx(1, abs=1e-3)

    def test_effective_size_weighted_undirected(self):
        G = self.G.copy()
        nx.set_edge_attributes(G, self.G_weights, "weight")
        effective_size = nx.effective_size(G, weight="weight", nodes=self.Gnodes)
        assert effective_size["G"] == pytest.approx(5.47, abs=1e-2)
        assert effective_size["A"] == pytest.approx(2.47, abs=1e-2)
        assert effective_size["C"] == pytest.approx(1, abs=1e-2)

    def test_constraint_isolated(self):
        G = self.G.copy()
        G.add_node(1)
        nodes = None if self.Gnodes is None else self.Gnodes + [1]
        constraint = nx.constraint(G, nodes=nodes)
        assert math.isnan(constraint[1])

    def test_effective_size_isolated(self):
        G = self.G.copy()
        G.add_node(1)
        nx.set_edge_attributes(G, self.G_weights, "weight")
        nodes = None if self.Gnodes is None else self.Gnodes + [1]
        effective_size = nx.effective_size(G, weight="weight", nodes=nodes)
        assert math.isnan(effective_size[1])

    def test_effective_size_borgatti_isolated(self):
        G = self.G.copy()
        G.add_node(1)
        nodes = None if self.Gnodes is None else self.Gnodes + [1]
        effective_size = nx.effective_size(G, nodes=nodes)
        assert math.isnan(effective_size[1])


class TestStructuralHoles(TestStructuralHolesNoScipy):
    """Same tests, but with ``nodes=None`` so the vectorized code paths run."""

    pytest.importorskip("scipy")

    def setup_method(self):
        super().setup_method()
        self.Dnodes = None
        self.Gnodes = None


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph))
@pytest.mark.parametrize("nodes", (None, [0]))
def test_effective_size_isolated_node_with_selfloop(graph, nodes):
    """Behavior consistent with isolated node without self-loop. See gh-6916"""
    G = graph([(0, 0)])  # Single node with one self-edge
    assert math.isnan(nx.effective_size(G, nodes=nodes)[0])


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph))
@pytest.mark.parametrize("nodes", (None, [0]))
def test_effective_size_isolated_node_with_selfloop_weighted(graph, nodes):
    """Weighted self-loop. See gh-6916"""
    G = graph()
    G.add_weighted_edges_from([(0, 0, 10)])
    assert math.isnan(nx.effective_size(G, nodes=nodes)[0])


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph))
def test_constraint_isolated_node_with_selfloop(graph):
    """Behavior consistent with isolated node without self-loop. See gh-6916"""
    G = graph([(0, 0)])  # Single node with one self-edge
    assert math.isnan(nx.constraint(G)[0])


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph))
def test_constraint_isolated_node_with_selfloop_using_nodes_kwarg(graph):
    """Behavior consistent with isolated node without self-loop. See gh-6916"""
    G = graph([(0, 0)])  # Single node with one self-edge
    assert nx.constraint(G, nodes=[0])[0] == 4


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph))
def test_constraint_isolated_node_with_selfloop_weighted(graph):
    """Weighted self-loop. See gh-6916"""
    G = graph()
    G.add_weighted_edges_from([(0, 0, 10)])
    assert math.isnan(nx.constraint(G)[0])


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph))
def test_constraint_isolated_node_with_selfloop_weighted_using_nodes_kwarg(graph):
    G = graph()
    G.add_weighted_edges_from([(0, 0, 10)])
    assert nx.constraint(G, nodes=[0])[0] == 4


def test_digraph_sink_parity():
    D = nx.DiGraph([(0, 1)])
    assert nx.effective_size(D) == {0: 1.0, 1: 1.0}
    assert nx.effective_size(D, nodes=[0, 1]) == {0: 1.0, 1: 1.0}
    assert nx.constraint(D) == {0: 1.0, 1: 1.0}
    assert nx.constraint(D, nodes=[0, 1]) == {0: 1.0, 1: 1.0}


def test_constraint_weighted_selfloop_with_neighbor():
    G = nx.Graph([(0, 0, {"weight": 0.25}), (0, 1, {"weight": 0.25})])
    expected = {0: pytest.approx(2.125), 1: pytest.approx(2.25)}
    assert nx.constraint(G, weight="weight") == expected
    assert nx.constraint(G, nodes=[0, 1], weight="weight") == expected


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph))
def test_constraint_isolated_node_with_selfloop_explicit_weight(graph):
    G = graph()
    G.add_weighted_edges_from([(0, 0, 10)])
    assert math.isnan(nx.constraint(G, weight="weight")[0])
    assert nx.constraint(G, nodes=[0], weight="weight")[0] == 4


def test_multigraph_parity_and_key_equals_weight():
    MG = nx.MultiGraph([(0, 1), (0, 1), (0, 2), (1, 2)])
    expected_es = {
        0: pytest.approx(7 / 6),
        1: pytest.approx(7 / 6),
        2: pytest.approx(1.0),
    }
    assert nx.effective_size(MG) == expected_es
    assert nx.effective_size(MG, nodes=[0, 1, 2]) == expected_es

    c_none = nx.constraint(MG)
    c_nodes = nx.constraint(MG, nodes=[0, 1, 2])
    assert c_nodes == pytest.approx(c_none)

    MGk = nx.MultiGraph()
    MGk.add_edge(0, 1, key="w", w=5)
    MGk.add_edge(0, 2, key="w", w=5)
    MGk.add_edge(1, 2, key="w", w=5)
    assert nx.local_constraint(MGk, 0, 1, weight="w") == pytest.approx(0.5625)
    assert nx.constraint(MGk, weight="w") == pytest.approx(
        nx.constraint(MGk, nodes=[0, 1, 2], weight="w")
    )
    assert nx.effective_size(MGk, weight="w") == pytest.approx(
        nx.effective_size(MGk, nodes=[0, 1, 2], weight="w")
    )


def test_effective_size_selfloop_with_neighbors_no_negative():
    G = nx.Graph([(0, 1), (0, 2), (0, 0)])
    expected = {0: pytest.approx(4 / 3), 1: pytest.approx(0.0), 2: pytest.approx(0.0)}
    assert nx.effective_size(G) == expected
    assert nx.effective_size(G, nodes=[0, 1, 2]) == expected


def test_weight_none_ignores_none_attribute():
    G = nx.Graph([(0, 1, {None: 999}), (0, 2), (1, 2)])
    assert mutual_weight(G, 0, 1, weight=None) == 2
    expected_es = {0: pytest.approx(1.0), 1: pytest.approx(1.0), 2: pytest.approx(1.0)}
    expected_c = {
        0: pytest.approx(1.125),
        1: pytest.approx(1.125),
        2: pytest.approx(1.125),
    }
    assert nx.effective_size(G, weight=None) == expected_es
    assert nx.effective_size(G, nodes=[0, 1, 2], weight=None) == expected_es
    assert nx.constraint(G, weight=None) == expected_c
    assert nx.constraint(G, nodes=[0, 1, 2], weight=None) == expected_c


@pytest.mark.parametrize("graph", (nx.Graph, nx.DiGraph, nx.MultiGraph))
def test_empty_graph(graph):
    G = graph()
    assert nx.effective_size(G) == {}
    assert nx.effective_size(G, nodes=[]) == {}
    assert nx.constraint(G) == {}
    assert nx.constraint(G, nodes=[]) == {}


@pytest.mark.parametrize("w", [1e308, 5e-324])
def test_extreme_float_weights(w):
    G = nx.complete_graph(3)
    nx.set_edge_attributes(G, w, "weight")
    expected_es = {0: pytest.approx(1.0), 1: pytest.approx(1.0), 2: pytest.approx(1.0)}
    expected_c = {
        0: pytest.approx(1.125),
        1: pytest.approx(1.125),
        2: pytest.approx(1.125),
    }
    assert nx.effective_size(G, weight="weight") == expected_es
    assert nx.effective_size(G, nodes=[0, 1, 2], weight="weight") == expected_es
    assert nx.constraint(G, weight="weight") == expected_c
    assert nx.constraint(G, nodes=[0, 1, 2], weight="weight") == expected_c

    MG = nx.MultiGraph([(0, 1), (0, 1), (0, 2), (0, 2), (1, 2), (1, 2)])
    nx.set_edge_attributes(MG, w, "weight")
    assert nx.effective_size(MG, weight="weight") == expected_es
    assert nx.effective_size(MG, nodes=[0, 1, 2], weight="weight") == expected_es
    assert nx.constraint(MG, weight="weight") == expected_c
    assert nx.constraint(MG, nodes=[0, 1, 2], weight="weight") == expected_c


def test_uint8_weights():
    np = pytest.importorskip("numpy")
    G = nx.complete_graph(3)
    nx.set_edge_attributes(G, np.uint8(200), "weight")
    expected_es = {0: pytest.approx(1.0), 1: pytest.approx(1.0), 2: pytest.approx(1.0)}
    expected_c = {
        0: pytest.approx(1.125),
        1: pytest.approx(1.125),
        2: pytest.approx(1.125),
    }
    assert nx.effective_size(G, weight="weight") == expected_es
    assert nx.effective_size(G, nodes=[0, 1, 2], weight="weight") == expected_es
    assert nx.constraint(G, weight="weight") == expected_c
    assert nx.constraint(G, nodes=[0, 1, 2], weight="weight") == expected_c


@pytest.mark.parametrize("cls", [Decimal, Fraction])
def test_decimal_and_fraction_weights(cls):
    G = nx.complete_graph(3)
    nx.set_edge_attributes(G, cls(3) / cls(2), "weight")
    expected_es = {0: pytest.approx(1.0), 1: pytest.approx(1.0), 2: pytest.approx(1.0)}
    expected_c = {
        0: pytest.approx(1.125),
        1: pytest.approx(1.125),
        2: pytest.approx(1.125),
    }
    assert nx.effective_size(G, weight="weight") == expected_es
    assert nx.effective_size(G, nodes=[0, 1, 2], weight="weight") == expected_es
    assert nx.constraint(G, weight="weight") == expected_c
    assert nx.constraint(G, nodes=[0, 1, 2], weight="weight") == expected_c


def test_mixed_scale_components_parity():
    G = nx.Graph()
    G.add_weighted_edges_from(
        [
            (0, 1, 1e160),
            (1, 2, 1e160),
            (0, 2, 1e160),
            (3, 4, 1e-170),
            (4, 5, 1e-170),
            (3, 5, 1e-170),
        ]
    )
    expected_es = {n: pytest.approx(1.0) for n in range(6)}
    expected_c = {n: pytest.approx(1.125) for n in range(6)}
    assert nx.effective_size(G, weight="weight") == expected_es
    assert nx.effective_size(G, nodes=list(G), weight="weight") == expected_es
    assert nx.constraint(G, weight="weight") == expected_c
    assert nx.constraint(G, nodes=list(G), weight="weight") == expected_c

    D = nx.DiGraph()
    D.add_weighted_edges_from(
        [
            (0, 1, 1e160),
            (1, 2, 1e160),
            (2, 0, 1e160),
            (3, 4, 1e-170),
            (4, 5, 1e-170),
            (5, 3, 1e-170),
        ]
    )
    assert nx.effective_size(D, weight="weight") == expected_es
    assert nx.effective_size(D, nodes=list(D), weight="weight") == expected_es
    assert nx.constraint(D, weight="weight") == expected_c
    assert nx.constraint(D, nodes=list(D), weight="weight") == expected_c

    D_conn = nx.DiGraph()
    D_conn.add_weighted_edges_from(
        [
            (0, 1, 1e160),
            (1, 2, 1e-100),
            (2, 3, 1e-170),
            (3, 2, 1e-170),
        ]
    )
    assert nx.effective_size(D_conn, weight="weight") == pytest.approx(
        nx.effective_size(D_conn, nodes=list(D_conn), weight="weight")
    )
    assert nx.constraint(D_conn, weight="weight") == pytest.approx(
        nx.constraint(D_conn, nodes=list(D_conn), weight="weight")
    )

    MG = nx.MultiGraph()
    MG.add_weighted_edges_from(
        [
            (0, 1, 1e308),
            (0, 1, 1e308),
            (1, 2, 1e308),
            (1, 2, 1e308),
            (0, 2, 1e308),
            (0, 2, 1e308),
            (3, 4, 1e-170),
            (4, 5, 1e-170),
            (3, 5, 1e-170),
            (6, 7, 1.0),
            (7, 8, 1.0),
            (6, 8, 5e-324),
        ]
    )
    assert nx.effective_size(MG, weight="weight") == pytest.approx(
        nx.effective_size(MG, nodes=list(MG), weight="weight")
    )
    assert nx.constraint(MG, weight="weight") == pytest.approx(
        nx.constraint(MG, nodes=list(MG), weight="weight")
    )


def test_normal_and_subnormal_triangle_parity():
    G = nx.Graph(
        [
            (0, 1, {"weight": 1.0}),
            (1, 2, {"weight": 1.0}),
            (0, 2, {"weight": 5e-324}),
        ]
    )
    assert normalized_mutual_weight(G, 0, 2, weight="weight") == 5e-324
    expected_es = {0: pytest.approx(1.0), 1: pytest.approx(2.0), 2: pytest.approx(1.0)}
    expected_c = {0: pytest.approx(1.25), 1: pytest.approx(0.5), 2: pytest.approx(1.25)}
    assert nx.effective_size(G, weight="weight") == expected_es
    assert nx.effective_size(G, nodes=[0, 1, 2], weight="weight") == expected_es
    assert nx.constraint(G, weight="weight") == expected_c
    assert nx.constraint(G, nodes=[0, 1, 2], weight="weight") == expected_c


def test_nan_weights_propagate():
    G_single = nx.Graph([(0, 1, {"weight": float("nan")})])
    assert math.isnan(normalized_mutual_weight(G_single, 0, 1, weight="weight"))
    assert math.isnan(
        normalized_mutual_weight(G_single, 0, 1, norm=max, weight="weight")
    )
    es_single = nx.effective_size(G_single, nodes=[0, 1], weight="weight")
    assert all(math.isnan(v) for v in es_single.values())
    c_single_py = nx.constraint(G_single, nodes=[0, 1], weight="weight")
    assert all(math.isnan(v) for v in c_single_py.values())
    c_single_sp = nx.constraint(G_single, weight="weight")
    assert all(math.isnan(v) for v in c_single_sp.values())

    G_mixed = nx.Graph(
        [
            (0, 1, {"weight": 1.0}),
            (0, 2, {"weight": float("nan")}),
            (1, 2, {"weight": 1.0}),
        ]
    )
    assert math.isnan(normalized_mutual_weight(G_mixed, 0, 1, weight="weight"))
    es_mixed_py = nx.effective_size(G_mixed, nodes=[0, 1, 2], weight="weight")
    assert all(math.isnan(v) for v in es_mixed_py.values())
    c_mixed_py = nx.constraint(G_mixed, nodes=[0, 1, 2], weight="weight")
    assert all(math.isnan(v) for v in c_mixed_py.values())
    c_mixed_sp = nx.constraint(G_mixed, weight="weight")
    assert all(math.isnan(v) for v in c_mixed_sp.values())


def test_effective_size_distant_selfloop_local_check(monkeypatch):
    G = nx.path_graph(6)
    G.add_edge(0, 0)
    G.add_edge(3, 5)
    expected = nx.effective_size(G)

    def _forbid_global_scan(*args, **kwargs):
        raise AssertionError("global number_of_selfloops scan should not be called")

    monkeypatch.setattr(nx, "number_of_selfloops", _forbid_global_scan)
    assert nx.effective_size(G, nodes=[4]) == {4: pytest.approx(expected[4])}
    assert nx.effective_size(G, nodes=list(G)) == pytest.approx(expected)


def test_negative_mixed_zero_and_cancelling_weights_parity():
    pytest.importorskip("scipy")

    graphs = [
        # All-negative triangle (undirected and directed)
        nx.Graph([(0, 1, {"w": -2}), (1, 2, {"w": -1}), (0, 2, {"w": -3})]),
        nx.DiGraph([(0, 1, {"w": -2}), (1, 2, {"w": -1}), (2, 0, {"w": -3})]),
        # Mixed-sign triangle (undirected and directed)
        nx.Graph([(0, 1, {"w": -1}), (1, 2, {"w": 2}), (0, 2, {"w": 3})]),
        nx.DiGraph([(0, 1, {"w": -1}), (1, 2, {"w": 2}), (0, 2, {"w": 3})]),
        # Negative + zero-weight neighbor (row max must include structural 0)
        nx.Graph([(0, 1, {"w": -2}), (0, 2, {"w": 0}), (1, 2, {"w": -1})]),
        # Zero-weight edge in triangle
        nx.Graph([(0, 1, {"w": 0}), (0, 2, {"w": 1}), (1, 2, {"w": 1})]),
        # All-zero weights (non-isolated nodes must not become NaN)
        nx.Graph([(0, 1, {"w": 0}), (1, 2, {"w": 0})]),
        # Cancelling parallel MultiGraph edges
        nx.MultiGraph(
            [
                (0, 1, {"w": 1}),
                (0, 1, {"w": -1}),
                (0, 2, {"w": 1}),
                (1, 2, {"w": 1}),
            ]
        ),
        # Cancelling opposing DiGraph edges
        nx.DiGraph(
            [
                (0, 1, {"w": 1}),
                (1, 0, {"w": -1}),
                (0, 2, {"w": 1}),
                (1, 2, {"w": 1}),
            ]
        ),
        # Zero-weight self-loop with positive neighbor
        nx.Graph([(0, 0, {"w": 0}), (0, 1, {"w": 1})]),
    ]

    for G in graphs:
        es_py = nx.effective_size(G, nodes=list(G), weight="w")
        es_sp = nx.effective_size(G, weight="w")
        assert es_sp == pytest.approx(es_py)

        c_py = nx.constraint(G, nodes=list(G), weight="w")
        c_sp = nx.constraint(G, weight="w")
        assert c_sp == pytest.approx(c_py)


def test_nan_and_inf_weights_scipy_parity():
    pytest.importorskip("scipy")

    def assert_dict_parity(sp_res, py_res):
        assert sp_res.keys() == py_res.keys()
        for k in py_res:
            if math.isnan(py_res[k]):
                assert math.isnan(sp_res[k])
            else:
                assert sp_res[k] == pytest.approx(py_res[k])

    G_single = nx.Graph([(0, 1, {"w": float("nan")})])
    es_single_sp = nx.effective_size(G_single, weight="w")
    assert all(math.isnan(v) for v in es_single_sp.values())
    assert_dict_parity(
        es_single_sp, nx.effective_size(G_single, nodes=list(G_single), weight="w")
    )

    G_mixed = nx.Graph(
        [
            (0, 1, {"w": 1.0}),
            (0, 2, {"w": float("nan")}),
            (1, 2, {"w": 1.0}),
        ]
    )
    es_mixed_sp = nx.effective_size(G_mixed, weight="w")
    assert all(math.isnan(v) for v in es_mixed_sp.values())
    assert_dict_parity(
        es_mixed_sp, nx.effective_size(G_mixed, nodes=list(G_mixed), weight="w")
    )

    # Order-independent NaN propagation across distance-1 and distance-2 nodes
    G_path4 = nx.Graph(
        [(3, 1, {"w": 1.0}), (1, 0, {"w": 1.0}), (0, 2, {"w": float("nan")})]
    )
    G_path4_swapped = nx.Graph(
        [(3, 2, {"w": 1.0}), (2, 0, {"w": 1.0}), (0, 1, {"w": float("nan")})]
    )
    for G in (G_path4, G_path4_swapped):
        es_py = nx.effective_size(G, nodes=list(G), weight="w")
        es_sp = nx.effective_size(G, weight="w")
        assert_dict_parity(es_sp, es_py)
        assert es_sp[3] == pytest.approx(1.0)
        assert all(math.isnan(es_sp[n]) for n in (0, 1, 2))

        c_py = nx.constraint(G, nodes=list(G), weight="w")
        c_sp = nx.constraint(G, weight="w")
        assert_dict_parity(c_sp, c_py)
        assert c_sp[3] == pytest.approx(1.0)
        assert all(math.isnan(c_sp[n]) for n in (0, 1, 2))

    # Infinite weights must not leak NaN from non-neighbors or emit warnings
    G_inf = nx.Graph(
        [
            (0, 1, {"w": 1.0}),
            (0, 2, {"w": float("inf")}),
            (0, 3, {"w": float("inf")}),
        ]
    )
    es_inf_py = nx.effective_size(G_inf, nodes=list(G_inf), weight="w")
    es_inf_sp = nx.effective_size(G_inf, weight="w")
    assert_dict_parity(es_inf_sp, es_inf_py)
    assert es_inf_sp[1] == pytest.approx(1.0)

    c_inf_py = nx.constraint(G_inf, nodes=list(G_inf), weight="w")
    c_inf_sp = nx.constraint(G_inf, weight="w")
    assert_dict_parity(c_inf_sp, c_inf_py)
    assert c_inf_sp[1] == pytest.approx(1.0)

    # Mixed +inf/-inf weights must not emit RuntimeWarning during row sums or
    # effective_size accumulation across any graph class
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            G1 = graph_cls(
                [
                    (0, 1, {"w": float("inf")}),
                    (0, 2, {"w": float("-inf")}),
                    (0, 3, {"w": 1.0}),
                ]
            )
            es1_py = nx.effective_size(G1, nodes=list(G1), weight="w")
            es1_sp = nx.effective_size(G1, weight="w")
            assert_dict_parity(es1_sp, es1_py)
            assert es1_sp[3] == pytest.approx(1.0)
            assert all(math.isnan(es1_sp[n]) for n in (0, 1, 2))

            c1_py = nx.constraint(G1, nodes=list(G1), weight="w")
            c1_sp = nx.constraint(G1, weight="w")
            assert_dict_parity(c1_sp, c1_py)
            assert all(math.isnan(c1_sp[n]) for n in (0, 1, 2, 3))

        G2 = nx.Graph(
            [
                (2, 0, {"w": 1.0}),
                (2, 1, {"w": 1.0}),
                (2, 3, {"w": -1.0}),
                (2, 4, {"w": 1.0}),
                (0, 1, {"w": float("-inf")}),
                (0, 5, {"w": 1.0}),
                (4, 3, {"w": float("-inf")}),
                (4, 6, {"w": 1.0}),
            ]
        )
        es2_py = nx.effective_size(G2, nodes=list(G2), weight="w")
        es2_sp = nx.effective_size(G2, weight="w")
        assert_dict_parity(es2_sp, es2_py)
        assert es2_sp[5] == pytest.approx(1.0)
        assert es2_sp[6] == pytest.approx(1.0)
        assert all(math.isnan(es2_sp[n]) for n in (0, 1, 2, 3, 4))


def _assert_structuralholes_parity(sp_res, py_res):
    assert sp_res.keys() == py_res.keys()
    for k, py_val in py_res.items():
        sp_val = sp_res[k]
        if math.isnan(py_val):
            assert math.isnan(sp_val)
        elif math.isinf(py_val):
            assert sp_val == py_val
        else:
            assert sp_val == pytest.approx(py_val)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_overflow_normalize_csr_rows_divide_no_warnings_parity(graph_cls):
    pytest.importorskip("scipy")
    G = graph_cls([(0, 1, {"w": -1e140}), (0, 2, {"w": -1e-200})])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        es_sp = nx.effective_size(G, weight="w")
        es_py = nx.effective_size(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(es_sp, es_py)
        assert es_sp == {
            0: pytest.approx(2.0),
            1: pytest.approx(1.0),
            2: pytest.approx(1.0),
        }

        c_sp = nx.constraint(G, weight="w")
        c_py = nx.constraint(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(c_sp, c_py)
        assert c_sp == {
            0: pytest.approx(1.0),
            1: pytest.approx(1.0),
            2: pytest.approx(1.0),
        }


@pytest.mark.parametrize("graph_cls", (nx.DiGraph, nx.MultiDiGraph))
def test_overflow_row_sum_reduceat_no_warnings_parity(graph_cls):
    pytest.importorskip("scipy")
    G = graph_cls(
        [
            (0, 1, {"w": 1e308}),
            (0, 2, {"w": 1e308}),
            (0, 3, {"w": 1e308}),
            (0, 4, {"w": float("nan")}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        es_sp = nx.effective_size(G, weight="w")
        es_py = nx.effective_size(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(es_sp, es_py)
        assert all(math.isnan(v) for v in es_sp.values())

        c_sp = nx.constraint(G, weight="w")
        c_py = nx.constraint(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(c_sp, c_py)
        assert all(math.isnan(v) for v in c_sp.values())


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_overflow_effective_size_add_no_warnings_parity(graph_cls):
    pytest.importorskip("scipy")
    G = graph_cls(
        [
            (0, 1, {"w": -1e154}),
            (0, 2, {"w": 1e-154}),
            (1, 2, {"w": 1.0}),
            (3, 1, {"w": -1e154}),
            (3, 2, {"w": 1e-154}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        es_sp = nx.effective_size(G, weight="w")
        es_py = nx.effective_size(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(es_sp, es_py)
        assert es_sp[2] == float("inf")
        assert es_sp[0] == pytest.approx(1.0)
        assert es_sp[1] == pytest.approx(3.0)
        assert es_sp[3] == pytest.approx(1.0)

        c_sp = nx.constraint(G, weight="w")
        c_py = nx.constraint(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(c_sp, c_py)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize("tiny_w", (1e-154, 1e-160))
def test_overflow_constraint_add_and_square_no_warnings_parity(graph_cls, tiny_w):
    pytest.importorskip("scipy")
    G = graph_cls(
        [
            (0, 1, {"w": tiny_w}),
            (0, 2, {"w": 1.0}),
            (0, 3, {"w": -1.0}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c_sp = nx.constraint(G, weight="w")
        c_py = nx.constraint(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(c_sp, c_py)
        assert c_sp[0] == float("inf")
        assert c_sp[1] == pytest.approx(1.0)
        assert c_sp[2] == pytest.approx(1.0)
        assert c_sp[3] == pytest.approx(1.0)

        es_sp = nx.effective_size(G, weight="w")
        es_py = nx.effective_size(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(es_sp, es_py)
        assert es_sp == {
            0: pytest.approx(3.0),
            1: pytest.approx(1.0),
            2: pytest.approx(1.0),
            3: pytest.approx(1.0),
        }


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_catastrophic_cancellation_and_extreme_cancel_parity(graph_cls):
    pytest.importorskip("scipy")

    # 1. Catastrophic cancellation: 1.0 + 1e-20 - 1.0 == 1e-20
    G = graph_cls(
        [
            (0, 1, {"w": 1.0}),
            (0, 2, {"w": 1e-20}),
            (0, 3, {"w": -1.0}),
            (1, 2, {"w": 1.0}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert normalized_mutual_weight(G, 0, 2, weight="w") == pytest.approx(1.0)
        assert normalized_mutual_weight(G, 0, 1, weight="w") == pytest.approx(1e20)

        es_sp = nx.effective_size(G, weight="w")
        es_py = nx.effective_size(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(es_sp, es_py)
        assert es_sp[0] == pytest.approx(-1e20)

        c_sp = nx.constraint(G, weight="w")
        c_py = nx.constraint(G, nodes=list(G), weight="w")
        _assert_structuralholes_parity(c_sp, c_py)
        assert c_sp[0] == pytest.approx(2.25e40)

    # 2. Cancelling +/-1e308 + 1e-20 (ldexp pre-scaling must not flush 1e-20 to 0)
    G_ext = graph_cls(
        [
            (0, 1, {"w": 1e308}),
            (0, 2, {"w": -1e308}),
            (0, 3, {"w": 1e-20}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert normalized_mutual_weight(G_ext, 0, 3, weight="w") == pytest.approx(1.0)
        assert normalized_mutual_weight(G_ext, 0, 1, weight="w") == float("inf")
        assert normalized_mutual_weight(G_ext, 0, 2, weight="w") == float("-inf")

        es_sp = nx.effective_size(G_ext, weight="w")
        es_py = nx.effective_size(G_ext, nodes=list(G_ext), weight="w")
        _assert_structuralholes_parity(es_sp, es_py)
        assert es_sp == {
            0: pytest.approx(3.0),
            1: pytest.approx(1.0),
            2: pytest.approx(1.0),
            3: pytest.approx(1.0),
        }

        c_sp = nx.constraint(G_ext, weight="w")
        c_py = nx.constraint(G_ext, nodes=list(G_ext), weight="w")
        _assert_structuralholes_parity(c_sp, c_py)
        assert c_sp[0] == float("inf")
        assert c_sp[1] == pytest.approx(1.0)
        assert c_sp[2] == pytest.approx(1.0)
        assert c_sp[3] == pytest.approx(1.0)


@pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
def test_multigraph_parallel_edge_cancellation_parity(graph_cls):
    pytest.importorskip("scipy")

    MG = graph_cls(
        [
            (0, 1, {"w": 1.0}),
            (0, 1, {"w": 1e-20}),
            (0, 1, {"w": -1.0}),
            (0, 2, {"w": 1e-20}),
            (1, 2, {"w": 1e-20}),
        ]
    )
    expected_mw = 1e-20 if MG.is_directed() else 2e-20
    assert mutual_weight(MG, 0, 1, weight="w") == pytest.approx(expected_mw)
    expected_es = {0: pytest.approx(1.0), 1: pytest.approx(1.0), 2: pytest.approx(1.0)}
    expected_c = {
        0: pytest.approx(1.125),
        1: pytest.approx(1.125),
        2: pytest.approx(1.125),
    }
    assert nx.effective_size(MG, weight="w") == expected_es
    assert nx.effective_size(MG, nodes=[0, 1, 2], weight="w") == expected_es
    assert nx.constraint(MG, weight="w") == expected_c
    assert nx.constraint(MG, nodes=[0, 1, 2], weight="w") == expected_c


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize(
    "w",
    (
        10**400,
        Fraction(10**400, 1),
        Fraction(1, 10**400),
        Decimal("1e400"),
        Decimal("1e-400"),
        Decimal("1e50000"),
    ),
)
def test_large_exact_types_no_overflow_or_scale_loss(graph_cls, w):
    import decimal

    pytest.importorskip("scipy")

    G = graph_cls([(0, 1, {"w": w}), (1, 2, {"w": w}), (0, 2, {"w": w})])
    G.add_node(99)  # disconnected node

    G_loop = graph_cls([(0, 0, {"w": w})])

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            mw = mutual_weight(G, 0, 1, weight="w")
            assert mw != 0
            assert normalized_mutual_weight(G, 0, 1, weight="w") == pytest.approx(0.5)
            assert normalized_mutual_weight(
                G, 0, 1, norm=max, weight="w"
            ) == pytest.approx(1.0)
            assert nx.local_constraint(G, 0, 1, weight="w") == pytest.approx(0.5625)

            es_sp = nx.effective_size(G, weight="w")
            es_py = nx.effective_size(G, nodes=list(G), weight="w")
            _assert_structuralholes_parity(es_sp, es_py)
            assert es_sp[0] == pytest.approx(1.0)
            assert es_sp[1] == pytest.approx(1.0)
            assert es_sp[2] == pytest.approx(1.0)
            assert math.isnan(es_sp[99])

            c_sp = nx.constraint(G, weight="w")
            c_py = nx.constraint(G, nodes=list(G), weight="w")
            _assert_structuralholes_parity(c_sp, c_py)
            assert c_sp[0] == pytest.approx(1.125)
            assert c_sp[1] == pytest.approx(1.125)
            assert c_sp[2] == pytest.approx(1.125)
            assert math.isnan(c_sp[99])

            # Preserve gh-6916 single-node self-loop contract
            assert math.isnan(nx.effective_size(G_loop, weight="w")[0])
            assert math.isnan(nx.effective_size(G_loop, nodes=[0], weight="w")[0])
            assert math.isnan(nx.constraint(G_loop, weight="w")[0])
            assert nx.constraint(G_loop, nodes=[0], weight="w")[0] == pytest.approx(4.0)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_decimal_snan_weights_propagate_no_valueerror(graph_cls):
    import decimal

    pytest.importorskip("scipy")

    G = graph_cls(
        [
            (0, 1, {"w": Decimal("1.0")}),
            (0, 2, {"w": Decimal("sNaN")}),
            (1, 2, {"w": Decimal("1.0")}),
        ]
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            assert math.isnan(mutual_weight(G, 0, 2, weight="w"))
            assert math.isnan(normalized_mutual_weight(G, 0, 1, weight="w"))
            assert math.isnan(normalized_mutual_weight(G, 0, 1, norm=max, weight="w"))
            assert math.isnan(nx.local_constraint(G, 0, 1, weight="w"))

            es_sp = nx.effective_size(G, weight="w")
            es_py = nx.effective_size(G, nodes=list(G), weight="w")
            _assert_structuralholes_parity(es_sp, es_py)
            assert all(math.isnan(v) for v in es_sp.values())

            c_sp = nx.constraint(G, weight="w")
            c_py = nx.constraint(G, nodes=list(G), weight="w")
            _assert_structuralholes_parity(c_sp, c_py)
            assert all(math.isnan(v) for v in c_sp.values())


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_zero_times_nan_triangle_propagation_parity(graph_cls):
    import decimal

    pytest.importorskip("scipy")

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. Dropped 0.0 edge multiplying NaN in +inf triangle
        G_pos = graph_cls(
            [
                (0, 3, {"w": 1.0}),
                (0, 1, {"w": 0.0}),
                (0, 2, {"w": 0.0}),
                (1, 2, {"w": float("inf")}),
            ]
        )
        es_sp = nx.effective_size(G_pos, weight="w")
        es_py = nx.effective_size(G_pos, nodes=list(G_pos), weight="w")
        _assert_structuralholes_parity(es_sp, es_py)
        assert math.isnan(es_sp[0])

        c_sp = nx.constraint(G_pos, weight="w")
        c_py = nx.constraint(G_pos, nodes=list(G_pos), weight="w")
        _assert_structuralholes_parity(c_sp, c_py)
        assert math.isnan(c_sp[0])

        # 2. Dropped 0.0 edge in -inf triangle with finite neighbor on node 1
        G_neg = graph_cls(
            [
                (0, 3, {"w": 1.0}),
                (0, 1, {"w": 0.0}),
                (0, 2, {"w": 0.0}),
                (1, 2, {"w": float("-inf")}),
                (1, 4, {"w": 1.0}),
            ]
        )
        es_sp_n = nx.effective_size(G_neg, weight="w")
        es_py_n = nx.effective_size(G_neg, nodes=list(G_neg), weight="w")
        _assert_structuralholes_parity(es_sp_n, es_py_n)
        assert es_sp_n[0] == pytest.approx(3.0)

        c_sp_n = nx.constraint(G_neg, weight="w")
        c_py_n = nx.constraint(G_neg, nodes=list(G_neg), weight="w")
        _assert_structuralholes_parity(c_sp_n, c_py_n)
        assert math.isnan(c_sp_n[0])

        # 3. Decimal("Infinity") / Decimal("-Infinity") under FloatOperation trap
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            for inf_val in (Decimal("Infinity"), Decimal("-Infinity")):
                G_dec = graph_cls(
                    [
                        (0, 3, {"w": Decimal("1")}),
                        (0, 1, {"w": Decimal("0")}),
                        (0, 2, {"w": Decimal("0")}),
                        (1, 2, {"w": inf_val}),
                        (1, 4, {"w": Decimal("1")}),
                    ]
                )
                _assert_structuralholes_parity(
                    nx.effective_size(G_dec, weight="w"),
                    nx.effective_size(G_dec, nodes=list(G_dec), weight="w"),
                )
                _assert_structuralholes_parity(
                    nx.constraint(G_dec, weight="w"),
                    nx.constraint(G_dec, nodes=list(G_dec), weight="w"),
                )

        # 4. Self-loop +inf coupled with 0.0 edge to neighbor
        G_loop = graph_cls(
            [
                (0, 0, {"w": float("inf")}),
                (0, 1, {"w": 0.0}),
                (1, 2, {"w": 1.0}),
            ]
        )
        es_sp_l = nx.effective_size(G_loop, weight="w")
        es_py_l = nx.effective_size(G_loop, nodes=list(G_loop), weight="w")
        _assert_structuralholes_parity(es_sp_l, es_py_l)
        assert math.isnan(es_sp_l[1])

        c_sp_l = nx.constraint(G_loop, weight="w")
        c_py_l = nx.constraint(G_loop, nodes=list(G_loop), weight="w")
        _assert_structuralholes_parity(c_sp_l, c_py_l)
        assert math.isnan(c_sp_l[1])

        # 5. Cancelling multigraph edges creating 0.0 + +inf triangle
        if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
            MG = graph_cls(
                [
                    (0, 1, {"w": 1.0}),
                    (0, 1, {"w": -1.0}),
                    (0, 2, {"w": 0.0}),
                    (0, 3, {"w": 1.0}),
                    (1, 2, {"w": float("inf")}),
                ]
            )
            es_sp_m = nx.effective_size(MG, weight="w")
            es_py_m = nx.effective_size(MG, nodes=list(MG), weight="w")
            _assert_structuralholes_parity(es_sp_m, es_py_m)
            assert math.isnan(es_sp_m[0])

            c_sp_m = nx.constraint(MG, weight="w")
            c_py_m = nx.constraint(MG, nodes=list(MG), weight="w")
            _assert_structuralholes_parity(c_sp_m, c_py_m)
            assert math.isnan(c_sp_m[0])


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_numpy_scalar_weights_hit_fast_scipy_path(graph_cls, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    import networkx.algorithms.structuralholes as sh_mod

    slow_calls = 0
    orig_row_norm = sh_mod._row_normalized_weights

    def spy_row_norm(*args, **kwargs):
        nonlocal slow_calls
        slow_calls += 1
        return orig_row_norm(*args, **kwargs)

    monkeypatch.setattr(sh_mod, "_row_normalized_weights", spy_row_norm)

    safe_weights = (
        np.float64(1.5),
        np.float32(1.5),
        np.float16(60000),
        np.int64(3),
        np.int32(3),
        np.int8(100),
        np.uint8(200),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for w in safe_weights:
            assert sh_mod._is_fast_float_weight(w)
            G = graph_cls([(0, 1, {"w": w}), (1, 2, {"w": w}), (0, 2, {"w": w})])
            if G.is_multigraph():
                # Parallel narrow NumPy scalars must not overflow/wrap in fast path
                G.add_edge(0, 1, w=w)

            slow_calls = 0
            es_sp = nx.effective_size(G, weight="w")
            c_sp = nx.constraint(G, weight="w")
            assert slow_calls == 0

            es_py = nx.effective_size(G, nodes=list(G), weight="w")
            c_py = nx.constraint(G, nodes=list(G), weight="w")
            _assert_structuralholes_parity(es_sp, es_py)
            _assert_structuralholes_parity(c_sp, c_py)

        # Unsafe NumPy scalars must still reject fast path and retain full parity
        for bad_w in (
            np.float64(-1.0),
            np.float64("nan"),
            np.float64("inf"),
            np.int8(-5),
            np.uint64(2**60),
        ):
            assert not sh_mod._is_fast_float_weight(bad_w)
            G_bad = graph_cls(
                [
                    (0, 1, {"w": bad_w}),
                    (1, 2, {"w": np.float64(1.0)}),
                    (0, 2, {"w": np.float64(2.0)}),
                ]
            )
            _assert_structuralholes_parity(
                nx.effective_size(G_bad, weight="w"),
                nx.effective_size(G_bad, nodes=list(G_bad), weight="w"),
            )
            _assert_structuralholes_parity(
                nx.constraint(G_bad, weight="w"),
                nx.constraint(G_bad, nodes=list(G_bad), weight="w"),
            )


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_decimal_weights_hit_fast_scipy_and_fsum_paths(graph_cls, monkeypatch):
    import decimal

    pytest.importorskip("scipy")

    import networkx.algorithms.structuralholes as sh_mod

    slow_calls = 0
    orig_row_norm = sh_mod._row_normalized_weights

    def spy_row_norm(*args, **kwargs):
        nonlocal slow_calls
        slow_calls += 1
        return orig_row_norm(*args, **kwargs)

    monkeypatch.setattr(sh_mod, "_row_normalized_weights", spy_row_norm)

    safe_weights = (
        Decimal("0"),
        Decimal("-0"),
        Decimal("1.2345"),
        Decimal("1e-150"),
        Decimal("1e150"),
        Decimal("1000000000000000000000000000001"),  # Decimal("1e30") + Decimal("1")
    )

    for prec in (28, 6):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            ctx.prec = prec
            with warnings.catch_warnings():
                warnings.simplefilter("error")

                for w in safe_weights:
                    assert sh_mod._is_fast_float_weight(w)
                    G = graph_cls(
                        [
                            (0, 1, {"w": w}),
                            (1, 2, {"w": Decimal("1.2345")}),
                            (0, 2, {"w": Decimal("1")}),
                        ]
                    )
                    if G.is_multigraph():
                        G.add_edge(0, 1, w=w)

                    slow_calls = 0
                    es_sp = nx.effective_size(G, weight="w")
                    c_sp = nx.constraint(G, weight="w")
                    assert slow_calls == 0

                    es_py = nx.effective_size(G, nodes=list(G), weight="w")
                    c_py = nx.constraint(G, nodes=list(G), weight="w")
                    _assert_structuralholes_parity(es_sp, es_py)
                    _assert_structuralholes_parity(c_sp, c_py)

                # All-negative-zero Decimal graph hits fast path and matches pure Python
                G_neg_zero = graph_cls(
                    [
                        (0, 1, {"w": Decimal("-0")}),
                        (1, 2, {"w": Decimal("-0")}),
                    ]
                )
                slow_calls = 0
                es_nz_sp = nx.effective_size(G_neg_zero, weight="w")
                c_nz_sp = nx.constraint(G_neg_zero, weight="w")
                assert slow_calls == 0
                _assert_structuralholes_parity(
                    es_nz_sp,
                    nx.effective_size(G_neg_zero, nodes=list(G_neg_zero), weight="w"),
                )
                _assert_structuralholes_parity(
                    c_nz_sp,
                    nx.constraint(G_neg_zero, nodes=list(G_neg_zero), weight="w"),
                )

                # Mixed ordinary Decimal + float + int hits fast path under FloatOperation trap
                G_mix = graph_cls(
                    [
                        (0, 1, {"w": Decimal("1.2345")}),
                        (1, 2, {"w": 2.5}),
                        (0, 2, {"w": 3}),
                    ]
                )
                if G_mix.is_multigraph():
                    G_mix.add_edge(0, 1, w=Decimal("0.7655"))
                    G_mix.add_edge(0, 1, w=1.5)
                slow_calls = 0
                es_m_sp = nx.effective_size(G_mix, weight="w")
                c_m_sp = nx.constraint(G_mix, weight="w")
                assert slow_calls == 0
                _assert_structuralholes_parity(
                    es_m_sp, nx.effective_size(G_mix, nodes=list(G_mix), weight="w")
                )
                _assert_structuralholes_parity(
                    c_m_sp, nx.constraint(G_mix, nodes=list(G_mix), weight="w")
                )

                # gh-6916 single-node self-loop with ordinary Decimal preserves contract
                G_loop = graph_cls([(0, 0, {"w": Decimal("10.25")})])
                slow_calls = 0
                assert math.isnan(nx.effective_size(G_loop, weight="w")[0])
                assert math.isnan(nx.constraint(G_loop, weight="w")[0])
                assert slow_calls == 0
                assert math.isnan(nx.effective_size(G_loop, nodes=[0], weight="w")[0])
                assert nx.constraint(G_loop, nodes=[0], weight="w")[0] == pytest.approx(
                    4.0
                )

    # Pure-Python _row_normalized_weights uses math.fsum (not Fraction) on safe Decimal rows
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        ctx.prec = 6
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            def _forbid_fraction(*args, **kwargs):
                raise AssertionError(
                    "Fraction should not be constructed for safe non-negative Decimal rows"
                )

            monkeypatch.setattr(sh_mod, "Fraction", _forbid_fraction)
            G_fast_row = graph_cls(
                [
                    (0, 1, {"w": Decimal("1.2345")}),
                    (1, 2, {"w": Decimal("1000000000000000000000000000001")}),
                    (0, 2, {"w": Decimal("1")}),
                    (0, 3, {"w": Decimal("-0")}),
                ]
            )
            es_py = nx.effective_size(G_fast_row, nodes=list(G_fast_row), weight="w")
            c_py = nx.constraint(G_fast_row, nodes=list(G_fast_row), weight="w")
            es_sp = nx.effective_size(G_fast_row, weight="w")
            c_sp = nx.constraint(G_fast_row, weight="w")
            _assert_structuralholes_parity(es_sp, es_py)
            _assert_structuralholes_parity(c_sp, c_py)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_decimal_huge_exp_uses_widened_decimal(graph_cls, monkeypatch):
    import decimal

    pytest.importorskip("scipy")

    import networkx.algorithms.structuralholes as sh_mod

    assert sh_mod._MAX_EXACT_DEC_EXP == 1000

    def _forbid_fraction(*args, **kwargs):
        raise AssertionError(
            "Fraction should not be constructed for huge-exponent Decimal rows"
        )

    monkeypatch.setattr(sh_mod, "Fraction", _forbid_fraction)

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            G_huge = graph_cls(
                [
                    (0, 1, {"w": Decimal("1e9000")}),
                    (1, 2, {"w": Decimal("1e9000")}),
                    (0, 2, {"w": Decimal("1e-9000")}),
                ]
            )
            es_h_sp = nx.effective_size(G_huge, weight="w")
            es_h_py = nx.effective_size(G_huge, nodes=list(G_huge), weight="w")
            _assert_structuralholes_parity(es_h_sp, es_h_py)
            c_h_sp = nx.constraint(G_huge, weight="w")
            c_h_py = nx.constraint(G_huge, nodes=list(G_huge), weight="w")
            _assert_structuralholes_parity(c_h_sp, c_h_py)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_decimal_unsafe_and_cancelling_weights_exact_parity(graph_cls):
    import decimal

    pytest.importorskip("scipy")

    import networkx.algorithms.structuralholes as sh_mod

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            for bad_w in (
                Decimal("-1"),
                Decimal("-1e-150"),
                Decimal("1e151"),
                Decimal("1e-151"),
                Decimal("NaN"),
                Decimal("sNaN"),
                Decimal("Infinity"),
                Decimal("-Infinity"),
                Decimal("1e9000"),
                Decimal("1e-9000"),
            ):
                assert not sh_mod._is_fast_float_weight(bad_w)
                G_bad = graph_cls(
                    [
                        (0, 1, {"w": bad_w}),
                        (1, 2, {"w": Decimal("1")}),
                        (0, 2, {"w": Decimal("2")}),
                    ]
                )
                _assert_structuralholes_parity(
                    nx.effective_size(G_bad, weight="w"),
                    nx.effective_size(G_bad, nodes=list(G_bad), weight="w"),
                )
                _assert_structuralholes_parity(
                    nx.constraint(G_bad, weight="w"),
                    nx.constraint(G_bad, nodes=list(G_bad), weight="w"),
                )

            # High-precision Decimal cancelling against negative Decimal or negative int
            for cancel_edges in (
                [
                    (0, 1, {"w": Decimal("1000000000000000000000000000001")}),
                    (0, 2, {"w": Decimal("-1e30")}),
                    (0, 3, {"w": Decimal("1")}),
                ],
                [
                    (0, 1, {"w": Decimal("10000000000.0000000001")}),
                    (0, 2, {"w": -10000000000}),
                    (0, 3, {"w": Decimal("1e-10")}),
                ],
            ):
                G_cancel = graph_cls(cancel_edges)
                assert normalized_mutual_weight(
                    G_cancel, 0, 3, weight="w"
                ) == pytest.approx(0.5)
                _assert_structuralholes_parity(
                    nx.effective_size(G_cancel, weight="w"),
                    nx.effective_size(G_cancel, nodes=list(G_cancel), weight="w"),
                )
                _assert_structuralholes_parity(
                    nx.constraint(G_cancel, weight="w"),
                    nx.constraint(G_cancel, nodes=list(G_cancel), weight="w"),
                )


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_mutual_weight_preserves_exact_int_and_float_types(graph_cls, monkeypatch):
    G = graph_cls(
        [
            (0, 1),
            (0, 2, {"w": 3}),
            (0, 3, {"w": True}),
            (0, 4, {"w": 1.5}),
            (0, 5, {"w": 10**400}),
        ]
    )
    G.add_node(6)
    mult = 1 if G.is_directed() else 2

    fsum_calls = 0
    orig_fsum = math.fsum

    def spy_fsum(vals):
        nonlocal fsum_calls
        fsum_calls += 1
        return orig_fsum(vals)

    monkeypatch.setattr(math, "fsum", spy_fsum)

    mw_default = mutual_weight(G, 0, 1, weight="w")
    assert type(mw_default) is int
    assert mw_default == mult

    mw_int = mutual_weight(G, 0, 2, weight="w")
    assert type(mw_int) is int
    assert mw_int == 3 * mult

    mw_bool = mutual_weight(G, 0, 3, weight="w")
    assert type(mw_bool) is int
    assert mw_bool == mult

    mw_absent = mutual_weight(G, 0, 6, weight="w")
    assert type(mw_absent) is int
    assert mw_absent == 0

    mw_large = mutual_weight(G, 0, 5, weight="w")
    assert type(mw_large) is int
    assert mw_large == mult * 10**400
    assert fsum_calls == 0

    mw_float = mutual_weight(G, 0, 4, weight="w")
    assert type(mw_float) is float
    assert mw_float == 1.5 * mult
    assert fsum_calls == 1

    if G.is_multigraph():
        G_exact = graph_cls([(0, 1, {"w": 1 << 53}), (0, 1, {"w": 1})])
        mw_exact = mutual_weight(G_exact, 0, 1, weight="w")
        assert type(mw_exact) is int
        assert mw_exact == mult * ((1 << 53) + 1)

        G_mix = graph_cls([(0, 1, {"w": 1}), (0, 1, {"w": 1e-20}), (0, 1, {"w": -1.0})])
        mw_mix = mutual_weight(G_mix, 0, 1, weight="w")
        assert type(mw_mix) is float
        assert mw_mix == pytest.approx(mult * 1e-20, rel=1e-12, abs=0)
        assert fsum_calls == 2
    elif G.is_directed():
        G_exact = graph_cls([(0, 1, {"w": 1 << 53}), (1, 0, {"w": 1})])
        mw_exact = mutual_weight(G_exact, 0, 1, weight="w")
        assert type(mw_exact) is int
        assert mw_exact == (1 << 53) + 1

        G_mix = graph_cls([(0, 1, {"w": 1}), (1, 0, {"w": 0.5})])
        mw_mix = mutual_weight(G_mix, 0, 1, weight="w")
        assert type(mw_mix) is float
        assert mw_mix == 1.5
        assert fsum_calls == 2


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize("other_edge", ((0, 2), (0, 2, {"w": 1})))
def test_mutual_weight_exact_int_interop_with_decimal_and_fraction(
    graph_cls, other_edge
):
    import decimal

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        G_dec = graph_cls([(0, 1, {"w": Decimal("1.5")}), other_edge])
        mult = 1 if G_dec.is_directed() else 2

        total_dec = sum(
            mutual_weight(G_dec, 0, w, weight="w")
            for w in set(nx.all_neighbors(G_dec, 0))
        )
        assert type(total_dec) is Decimal
        assert total_dec == Decimal("2.5") * mult

        nmw_dec_min = normalized_mutual_weight(G_dec, 0, 1, norm=min, weight="w")
        assert type(nmw_dec_min) is Decimal
        assert nmw_dec_min == Decimal("1.5")

        nmw_dec_sum = normalized_mutual_weight(
            G_dec, 0, 1, norm=lambda xs: sum(xs), weight="w"
        )
        assert type(nmw_dec_sum) is Decimal
        assert nmw_dec_sum == Decimal("0.6")

    big = 10**400
    G_frac = graph_cls([(0, 1, {"w": Fraction(big, 1)}), other_edge])
    mult = 1 if G_frac.is_directed() else 2

    total_frac = sum(
        mutual_weight(G_frac, 0, w, weight="w")
        for w in set(nx.all_neighbors(G_frac, 0))
    )
    assert type(total_frac) is Fraction
    assert total_frac == Fraction(mult * (big + 1), 1)

    nmw_frac_min = normalized_mutual_weight(G_frac, 0, 1, norm=min, weight="w")
    assert type(nmw_frac_min) is Fraction
    assert nmw_frac_min == Fraction(big, 1)

    nmw_frac_sum = normalized_mutual_weight(
        G_frac, 0, 1, norm=lambda xs: sum(xs), weight="w"
    )
    assert type(nmw_frac_sum) is Fraction
    assert nmw_frac_sum == Fraction(big, big + 1)


def test_signed_weight_cancellation_and_order_invariance(monkeypatch):
    from networkx.algorithms import structuralholes as sh_mod

    # 1. local_constraint: direct (+1e18) cancels with indirect (-1e18) leaving 0.5 -> 0.25.
    G_lc = nx.DiGraph(
        [
            (0, 1, {"w": 10**18}),
            (0, 2, {"w": -(10**18)}),
            (0, 3, {"w": 1}),
            (2, 1, {"w": 1}),
            (2, 5, {"w": 10**18}),
            (3, 1, {"w": 1}),
        ]
    )
    assert nx.local_constraint(G_lc, 0, 1, weight="w") == pytest.approx(
        0.25, rel=1e-12, abs=0
    )
    _assert_structuralholes_parity(
        nx.constraint(G_lc, weight="w"),
        nx.constraint(G_lc, nodes=list(G_lc), weight="w"),
    )

    # 2. effective_size: avoid losing +1 against large signed redundancies.
    G_es = nx.Graph(
        [
            (0, 1, {"w": 1}),
            (0, 2, {"w": 10**17}),
            (0, 3, {"w": -(10**17)}),
            (0, 4, {"w": 1}),
            (0, 5, {"w": 1}),
            (1, 2, {"w": 1}),
            (4, 3, {"w": 1}),
            (1, 5, {"w": 1}),
            (2, 6, {"w": 10**17}),
        ]
    )
    es_none = nx.effective_size(G_es, weight="w")
    es_nodes = nx.effective_size(G_es, nodes=list(G_es), weight="w")
    assert es_none[0] == pytest.approx(4.0, rel=1e-12, abs=0)
    assert es_nodes[0] == pytest.approx(4.0, rel=1e-12, abs=0)
    _assert_structuralholes_parity(es_none, es_nodes)

    # Self-loop on ego alongside signed cancelling neighbors keeps parity.
    G_es_loop = G_es.copy()
    G_es_loop.add_edge(0, 0, w=1)
    _assert_structuralholes_parity(
        nx.effective_size(G_es_loop, weight="w"),
        nx.effective_size(G_es_loop, nodes=list(G_es_loop), weight="w"),
    )

    # All-negative weights (m_{vw} > 1) stay accurate and match nodes=None vs nodes=.
    G_neg = nx.Graph(
        [
            (0, 1, {"w": -1.0}),
            (0, 2, {"w": -10.0}),
            (1, 2, {"w": -100.0}),
            (0, 3, {"w": -1.0}),
        ]
    )
    _assert_structuralholes_parity(
        nx.effective_size(G_neg, weight="w"),
        nx.effective_size(G_neg, nodes=list(G_neg), weight="w"),
    )

    # 3. constraint: SciPy signed matmul must not drop terms or depend on node order.
    edges_con = [
        (0, 1, {"w": 1}),
        (0, 2, {"w": 1}),
        (0, 3, {"w": 1}),
        (0, 4, {"w": 1}),
        (2, 1, {"w": 10**18}),
        (2, 5, {"w": -(10**18)}),
        (3, 1, {"w": -(10**18)}),
        (3, 6, {"w": 10**18}),
        (1, 7, {"w": 10**18}),
        (4, 1, {"w": 1}),
        (4, 8, {"w": 1}),
    ]
    expected_c0 = 61 / 144
    for order in (
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [0, 2, 4, 3, 1, 5, 6, 7, 8],
        list(reversed(range(9))),
    ):
        H = nx.Graph()
        H.add_nodes_from(order)
        H.add_edges_from(edges_con)
        c_none = nx.constraint(H, weight="w")
        c_nodes = nx.constraint(H, nodes=list(H), weight="w")
        assert c_none[0] == pytest.approx(expected_c0, rel=1e-12, abs=0)
        assert c_nodes[0] == pytest.approx(expected_c0, rel=1e-12, abs=0)
        _assert_structuralholes_parity(c_none, c_nodes)

    # Self-loop-only node with negative weight keeps existing upstream semantics.
    G_sl = nx.Graph([(0, 0, {"w": -1.0})])
    assert math.isnan(nx.constraint(G_sl, weight="w")[0])
    assert nx.constraint(G_sl, nodes=[0], weight="w")[0] == 4

    # NaN and +/-inf semantics with signed cancellation.
    G_inf = nx.DiGraph(
        [
            (0, 1, {"w": float("inf")}),
            (0, 2, {"w": -1.0}),
            (1, 2, {"w": 1.0}),
        ]
    )
    assert math.isnan(nx.local_constraint(G_inf, 0, 1, weight="w"))
    _assert_structuralholes_parity(
        nx.effective_size(G_inf, weight="w"),
        nx.effective_size(G_inf, nodes=list(G_inf), weight="w"),
    )
    _assert_structuralholes_parity(
        nx.constraint(G_inf, weight="w"),
        nx.constraint(G_inf, nodes=list(G_inf), weight="w"),
    )

    # All-non-negative weights keep using the fast SciPy matmul path.
    def _forbid_csr_row_dicts(M):
        raise AssertionError("fast SciPy matmul path should be used")

    monkeypatch.setattr(sh_mod, "_csr_row_dicts", _forbid_csr_row_dicts)
    G_pos = nx.Graph(
        [(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (0, 2, {"w": 3.0}), (2, 3, {"w": 0.5})]
    )
    _assert_structuralholes_parity(
        nx.effective_size(G_pos, weight="w"),
        nx.effective_size(G_pos, nodes=list(G_pos), weight="w"),
    )
    _assert_structuralholes_parity(
        nx.constraint(G_pos, weight="w"),
        nx.constraint(G_pos, nodes=list(G_pos), weight="w"),
    )


@pytest.mark.parametrize("rev_w", (10.0, -5.0, float("nan")))
def test_to_undirected_as_view_parity(rev_w):
    D = nx.DiGraph(
        [
            (0, 1, {"w": 1.0}),
            (1, 0, {"w": rev_w}),
            (0, 2, {"w": 1.0}),
            (1, 2, {"w": 2.0}),
        ]
    )
    V = D.to_undirected(as_view=True)
    SV = nx.subgraph_view(V)

    MD = nx.MultiDiGraph(
        [
            (0, 1, 0, {"w": 1.0}),
            (1, 0, 0, {"w": rev_w}),
            (0, 2, 0, {"w": 1.0}),
            (1, 2, 0, {"w": 2.0}),
        ]
    )
    MV = MD.to_undirected(as_view=True)
    SMV = nx.subgraph_view(MV)

    for view in (V, SV, MV, SMV):
        _assert_structuralholes_parity(
            nx.constraint(view, weight="w"),
            nx.constraint(view, nodes=list(view), weight="w"),
        )
        _assert_structuralholes_parity(
            nx.effective_size(view, weight="w"),
            nx.effective_size(view, nodes=list(view), weight="w"),
        )

    # Confirm reverse-edge weight actually contributes on native undirected views.
    if rev_w == 10.0 and not hasattr(V, "__networkx_backend__"):
        assert nx.constraint(V, weight="w", backend="networkx")[0] == pytest.approx(
            nx.constraint(V, nodes=[0], weight="w", backend="networkx")[0],
            rel=1e-12,
            abs=0,
        )
        D_wedge = nx.DiGraph(
            [(0, 1, {"w": 1.0}), (1, 0, {"w": 10.0}), (0, 2, {"w": 1.0})]
        )
        V_wedge = D_wedge.to_undirected(as_view=True)
        expected_0 = (11 / 13) ** 2 + (2 / 13) ** 2
        assert nx.constraint(V_wedge, weight="w", backend="networkx")[
            0
        ] == pytest.approx(expected_0, rel=1e-12, abs=0)
    elif math.isnan(rev_w):
        assert math.isnan(nx.constraint(V, weight="w", backend="networkx")[0])
        assert math.isnan(nx.effective_size(V, weight="w", backend="networkx")[0])
        assert math.isnan(nx.constraint(MV, weight="w", backend="networkx")[0])
        assert math.isnan(nx.effective_size(MV, weight="w", backend="networkx")[0])
