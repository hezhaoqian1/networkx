from decimal import Decimal

import pytest

import networkx as nx
from networkx.algorithms.approximation.steinertree import (
    _remove_nonterminal_leaves,
    metric_closure,
    steiner_tree,
)
from networkx.utils import edges_equal


@pytest.fixture(params=["kou", "mehlhorn"])
def method(request):
    return request.param


class TestSteinerTree:
    @classmethod
    def setup_class(cls):
        G1 = nx.Graph()
        G1.add_edge(1, 2, weight=10)
        G1.add_edge(2, 3, weight=10)
        G1.add_edge(3, 4, weight=10)
        G1.add_edge(4, 5, weight=10)
        G1.add_edge(5, 6, weight=10)
        G1.add_edge(2, 7, weight=1)
        G1.add_edge(7, 5, weight=1)

        G2 = nx.Graph()
        G2.add_edge(0, 5, weight=6)
        G2.add_edge(1, 2, weight=2)
        G2.add_edge(1, 5, weight=3)
        G2.add_edge(2, 4, weight=4)
        G2.add_edge(3, 5, weight=5)
        G2.add_edge(4, 5, weight=1)

        G3 = nx.Graph()
        G3.add_edge(1, 2, weight=8)
        G3.add_edge(1, 9, weight=3)
        G3.add_edge(1, 8, weight=6)
        G3.add_edge(1, 10, weight=2)
        G3.add_edge(1, 14, weight=3)
        G3.add_edge(2, 3, weight=6)
        G3.add_edge(3, 4, weight=3)
        G3.add_edge(3, 10, weight=2)
        G3.add_edge(3, 11, weight=1)
        G3.add_edge(4, 5, weight=1)
        G3.add_edge(4, 11, weight=1)
        G3.add_edge(5, 6, weight=4)
        G3.add_edge(5, 11, weight=2)
        G3.add_edge(5, 12, weight=1)
        G3.add_edge(5, 13, weight=3)
        G3.add_edge(6, 7, weight=2)
        G3.add_edge(6, 12, weight=3)
        G3.add_edge(6, 13, weight=1)
        G3.add_edge(7, 8, weight=3)
        G3.add_edge(7, 9, weight=3)
        G3.add_edge(7, 11, weight=5)
        G3.add_edge(7, 13, weight=2)
        G3.add_edge(7, 14, weight=4)
        G3.add_edge(8, 9, weight=2)
        G3.add_edge(9, 14, weight=1)
        G3.add_edge(10, 11, weight=2)
        G3.add_edge(10, 14, weight=1)
        G3.add_edge(11, 12, weight=1)
        G3.add_edge(11, 14, weight=7)
        G3.add_edge(12, 14, weight=3)
        G3.add_edge(12, 15, weight=1)
        G3.add_edge(13, 14, weight=4)
        G3.add_edge(13, 15, weight=1)
        G3.add_edge(14, 15, weight=2)

        G4 = nx.Graph()
        G4.add_edge(0, 2, my_weight=2)
        G4.add_edge(0, 1, my_weight=0.1)
        G4.add_edge(1, 2, my_weight=0.1)
        G4.add_edge(2, 3, my_weight=1)
        G4.add_edge(2, 4)

        cls.G1 = G1
        cls.G2 = G2
        cls.G3 = G3
        cls.G4 = G4

        cls.G1_term_nodes = [1, 2, 3, 4, 5]
        cls.G2_term_nodes = [0, 2, 3]
        cls.G3_term_nodes = [1, 3, 5, 6, 8, 10, 11, 12, 13]
        cls.G4_term_nodes = [0, 3, 4]

    def test_connected_metric_closure(self):
        G = self.G1.copy()
        G.add_node(100)
        with pytest.raises(nx.NetworkXError):
            with pytest.deprecated_call():
                metric_closure(G)

    def test_metric_closure(self):
        with pytest.deprecated_call():
            M = metric_closure(self.G1)
        mc = [
            (1, 2, {"distance": 10, "path": [1, 2]}),
            (1, 3, {"distance": 20, "path": [1, 2, 3]}),
            (1, 4, {"distance": 22, "path": [1, 2, 7, 5, 4]}),
            (1, 5, {"distance": 12, "path": [1, 2, 7, 5]}),
            (1, 6, {"distance": 22, "path": [1, 2, 7, 5, 6]}),
            (1, 7, {"distance": 11, "path": [1, 2, 7]}),
            (2, 3, {"distance": 10, "path": [2, 3]}),
            (2, 4, {"distance": 12, "path": [2, 7, 5, 4]}),
            (2, 5, {"distance": 2, "path": [2, 7, 5]}),
            (2, 6, {"distance": 12, "path": [2, 7, 5, 6]}),
            (2, 7, {"distance": 1, "path": [2, 7]}),
            (3, 4, {"distance": 10, "path": [3, 4]}),
            (3, 5, {"distance": 12, "path": [3, 2, 7, 5]}),
            (3, 6, {"distance": 22, "path": [3, 2, 7, 5, 6]}),
            (3, 7, {"distance": 11, "path": [3, 2, 7]}),
            (4, 5, {"distance": 10, "path": [4, 5]}),
            (4, 6, {"distance": 20, "path": [4, 5, 6]}),
            (4, 7, {"distance": 11, "path": [4, 5, 7]}),
            (5, 6, {"distance": 10, "path": [5, 6]}),
            (5, 7, {"distance": 1, "path": [5, 7]}),
            (6, 7, {"distance": 11, "path": [6, 5, 7]}),
        ]
        assert edges_equal(list(M.edges(data=True)), mc)

    def test_steiner_tree(self, method):
        valid_steiner_trees = [
            [
                [
                    (1, 2, {"weight": 10}),
                    (2, 3, {"weight": 10}),
                    (2, 7, {"weight": 1}),
                    (3, 4, {"weight": 10}),
                    (5, 7, {"weight": 1}),
                ],
                [
                    (1, 2, {"weight": 10}),
                    (2, 7, {"weight": 1}),
                    (3, 4, {"weight": 10}),
                    (4, 5, {"weight": 10}),
                    (5, 7, {"weight": 1}),
                ],
                [
                    (1, 2, {"weight": 10}),
                    (2, 3, {"weight": 10}),
                    (2, 7, {"weight": 1}),
                    (4, 5, {"weight": 10}),
                    (5, 7, {"weight": 1}),
                ],
            ],
            [
                [
                    (0, 5, {"weight": 6}),
                    (1, 2, {"weight": 2}),
                    (1, 5, {"weight": 3}),
                    (3, 5, {"weight": 5}),
                ],
                [
                    (0, 5, {"weight": 6}),
                    (4, 2, {"weight": 4}),
                    (4, 5, {"weight": 1}),
                    (3, 5, {"weight": 5}),
                ],
            ],
            [
                [
                    (1, 10, {"weight": 2}),
                    (3, 10, {"weight": 2}),
                    (3, 11, {"weight": 1}),
                    (5, 12, {"weight": 1}),
                    (6, 13, {"weight": 1}),
                    (8, 9, {"weight": 2}),
                    (9, 14, {"weight": 1}),
                    (10, 14, {"weight": 1}),
                    (11, 12, {"weight": 1}),
                    (12, 15, {"weight": 1}),
                    (13, 15, {"weight": 1}),
                ]
            ],
        ]
        for G, term_nodes, valid_trees in zip(
            [self.G1, self.G2, self.G3],
            [self.G1_term_nodes, self.G2_term_nodes, self.G3_term_nodes],
            valid_steiner_trees,
        ):
            S = steiner_tree(G, term_nodes, method=method)
            assert any(
                edges_equal(list(S.edges(data=True)), valid_tree)
                for valid_tree in valid_trees
            )

    def test_multigraph_steiner_tree(self, method):
        G = nx.MultiGraph()
        G.add_edges_from(
            [
                (1, 2, 0, {"weight": 1}),
                (2, 3, 0, {"weight": 999}),
                (2, 3, 1, {"weight": 1}),
                (3, 4, 0, {"weight": 1}),
                (3, 5, 0, {"weight": 1}),
            ]
        )
        terminal_nodes = [2, 4, 5]
        expected_edges = [
            (2, 3, 1, {"weight": 1}),  # edge with key 1 has lower weight
            (3, 4, 0, {"weight": 1}),
            (3, 5, 0, {"weight": 1}),
        ]
        S = steiner_tree(G, terminal_nodes, method=method)
        assert edges_equal(S.edges(data=True, keys=True), expected_edges)

    def test_remove_nonterminal_leaves(self):
        G = nx.path_graph(10)
        _remove_nonterminal_leaves(G, [4, 5, 6])

        assert list(G) == [4, 5, 6]  # only the terminal nodes are left

    @pytest.mark.parametrize(
        ("weight", "expected_edges"),
        [
            (
                None,
                [
                    (0, 2, {"my_weight": 2}),
                    (2, 3, {"my_weight": 1}),
                    (2, 4, {}),
                ],
            ),
            (
                "my_weight",
                [
                    (0, 1, {"my_weight": 0.1}),
                    (1, 2, {"my_weight": 0.1}),
                    (2, 3, {"my_weight": 1}),
                    (2, 4, {}),
                ],
            ),
        ],
    )
    def test_weighted(self, method, weight, expected_edges):
        G = self.G4
        terminal_nodes = self.G4_term_nodes

        S = steiner_tree(G, terminal_nodes, method=method, weight=weight)
        assert edges_equal(list(S.edges(data=True)), expected_edges)


def test_steiner_tree_weight_attribute(method):
    G = nx.star_graph(4)
    # Add an edge attribute that is named something other than "weight"
    nx.set_edge_attributes(G, {e: 10 for e in G.edges}, name="distance")
    H = nx.approximation.steiner_tree(G, [1, 3], method=method, weight="distance")
    assert nx.utils.edges_equal(H.edges, [(0, 1), (0, 3)])


def test_steiner_tree_multigraph_weight_attribute(method):
    G = nx.cycle_graph(3, create_using=nx.MultiGraph)
    nx.set_edge_attributes(G, {e: 10 for e in G.edges}, name="distance")
    G.add_edge(2, 0, distance=5)
    H = nx.approximation.steiner_tree(G, list(G), method=method, weight="distance")
    assert len(H.edges) == 2 and H.has_edge(2, 0, key=1)
    assert sum(dist for *_, dist in H.edges(data="distance")) == 15


@pytest.mark.parametrize("method", (None, "mehlhorn", "kou"))
def test_steiner_tree_methods(method):
    G = nx.star_graph(4)
    expected = nx.Graph([(0, 1), (0, 3)])
    st = nx.approximation.steiner_tree(G, [1, 3], method=method)
    assert nx.utils.edges_equal(st.edges, expected.edges)


def test_steiner_tree_method_invalid():
    G = nx.star_graph(4)
    with pytest.raises(
        ValueError, match="invalid_method is not a valid choice for an algorithm."
    ):
        nx.approximation.steiner_tree(G, terminal_nodes=[1, 3], method="invalid_method")


def test_steiner_tree_remove_non_terminal_leaves_self_loop_edges():
    # To verify that the last step of the steiner tree approximation
    # behaves in the case where a non-terminal leaf has a self loop edge
    G = nx.path_graph(10)

    # Add self loops to the terminal nodes
    G.add_edges_from([(2, 2), (3, 3), (4, 4), (7, 7), (8, 8)])

    # Remove non-terminal leaves
    _remove_nonterminal_leaves(G, [4, 5, 6, 7])

    # The terminal nodes should be left
    assert list(G) == [4, 5, 6, 7]  # only the terminal nodes are left


def test_steiner_tree_non_terminal_leaves_multigraph_self_loop_edges():
    # To verify that the last step of the steiner tree approximation
    # behaves in the case where a non-terminal leaf has a self loop edge
    G = nx.MultiGraph()
    G.add_edges_from([(i, i + 1) for i in range(10)])
    G.add_edges_from([(2, 2), (3, 3), (4, 4), (4, 4), (7, 7)])

    # Remove non-terminal leaves
    _remove_nonterminal_leaves(G, [4, 5, 6, 7])

    # Only the terminal nodes should be left
    assert list(G) == [4, 5, 6, 7]


def test_steiner_tree_custom_weight_second_mst(method):
    # Graph where the 2nd MST must break cycle 3-4-1-5-3 using custom "cost"
    # rather than decoy "weight" (or unweighted default 1).
    G = nx.Graph()
    G.add_edge(0, 3, cost=7, weight=10)
    G.add_edge(5, 3, cost=3, weight=100)
    G.add_edge(3, 4, cost=5, weight=1)
    G.add_edge(4, 1, cost=1, weight=100)
    G.add_edge(1, 5, cost=3, weight=100)
    G.add_edge(2, 3, cost=6.5, weight=10)
    G.add_edge(6, 4, cost=10, weight=10)
    G.add_edge(7, 5, cost=10, weight=10)
    terms = [0, 1, 2, 6, 7]

    S = steiner_tree(G, terms, weight="cost", method=method)
    assert not S.has_edge(3, 4)
    assert sum(d["cost"] for _, _, d in S.edges(data=True)) == pytest.approx(40.5)

    # Same graph as a MultiGraph with a decoy heavy parallel edge on (3, 4)
    MG = nx.MultiGraph()
    for u, v, d in G.edges(data=True):
        MG.add_edge(u, v, **d)
    MG.add_edge(3, 4, cost=50, weight=0.1)
    SM = steiner_tree(MG, terms, weight="cost", method=method)
    assert not SM.has_edge(3, 4)
    assert sum(d["cost"] for _, _, d in SM.edges(data=True)) == pytest.approx(40.5)


def test_steiner_tree_multigraph_missing_weight_and_weight_key(method):
    # Missing weight attribute on MultiGraph parallel edges defaults to 1.
    G = nx.MultiGraph()
    G.add_edge(0, 1, key=0, weight=5)
    G.add_edge(0, 1, key=1)
    G.add_edge(1, 2, key=0)
    S = steiner_tree(G, [0, 2], method=method)
    assert edges_equal(S.edges(keys=True), [(0, 1, 1), (1, 2, 0)])

    # Edge key equal to the weight attribute name must not collide with AtlasView.
    G_key = nx.MultiGraph()
    G_key.add_edge(0, 1, key="weight", weight=2)
    G_key.add_edge(1, 2, key="weight", weight=2)
    S_key = steiner_tree(G_key, [0, 2], method=method)
    assert edges_equal(S_key.edges(keys=True), [(0, 1, "weight"), (1, 2, "weight")])

    # weight=None treats every edge as unweighted (weight 1).
    G_none = nx.MultiGraph()
    G_none.add_edge(0, 1, key=0, weight=1)
    G_none.add_edge(1, 2, key=0, weight=1)
    G_none.add_edge(0, 2, key=0, weight=100)
    S_none = steiner_tree(G_none, [0, 2], weight=None, method=method)
    assert edges_equal(S_none.edges(keys=True), [(0, 2, 0)])


def test_steiner_tree_terminal_nodes_generator(method):
    G = nx.path_graph(4)
    S = steiner_tree(G, (n for n in [0, 3]), method=method)
    assert edges_equal(S.edges(), [(0, 1), (1, 2), (2, 3)])


def test_steiner_tree_empty_single_and_missing_terminals(method):
    G = nx.path_graph(4)

    S_empty = steiner_tree(G, [], method=method)
    assert len(S_empty) == 0
    assert len(S_empty.edges) == 0

    S_one = steiner_tree(G, [0], method=method)
    assert list(S_one.nodes) == [0]
    assert len(S_one.edges) == 0

    S_dup = steiner_tree(G, [0, 0], method=method)
    assert list(S_dup.nodes) == [0]
    assert len(S_dup.edges) == 0

    G_loop = nx.Graph([(0, 0), (0, 1)])
    S_loop = steiner_tree(G_loop, [0], method=method)
    assert list(S_loop.nodes) == [0]
    assert len(S_loop.edges) == 0

    with pytest.raises(nx.NodeNotFound):
        steiner_tree(G, [99], method=method)

    G_disc = nx.Graph()
    G_disc.add_edge(0, 1)
    G_disc.add_edge(2, 3)
    if method == "kou":
        with pytest.raises(nx.NetworkXError):
            steiner_tree(G_disc, [0], method=method)


def test_steiner_tree_hidden_none_weight_edge(method):
    # Simple graph with hidden weight=None edge
    G = nx.Graph()
    G.add_edge(0, 1, weight=1)
    G.add_edge(1, 2, weight=1)
    G.add_edge(0, 2, weight=None)
    S = steiner_tree(G, [0, 2], method=method)
    assert edges_equal(S.edges(), [(0, 1), (1, 2)])

    # MultiGraph with hidden weight=None parallel edge alongside finite edge
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, key=0, weight=None)
    MG.add_edge(0, 1, key=1, weight=2)
    MG.add_edge(1, 2, key=0, weight=2)
    SM = steiner_tree(MG, [0, 2], method=method)
    assert edges_equal(SM.edges(keys=True), [(0, 1, 1), (1, 2, 0)])


def test_steiner_tree_terminal_nodes_order_deterministic():
    G = nx.Graph(
        [
            (-1, 10, {"weight": 1}),
            (0, 10, {"weight": 1}),
            (10, 2, {"weight": 5}),
            (-1, 2, {"weight": 7}),
            (0, 2, {"weight": 7}),
            (-1, 0, {"weight": 2}),
        ]
    )
    S1 = steiner_tree(G, [-1, 0, 2], method="mehlhorn")
    assert edges_equal(S1.edges(), [(-1, 0), (-1, 10), (10, 2)])

    S1_dup = steiner_tree(G, [-1, 0, -1, 2], method="mehlhorn")
    assert edges_equal(S1_dup.edges(), [(-1, 0), (-1, 10), (10, 2)])

    S2 = steiner_tree(G, [0, -1, 2], method="mehlhorn")
    assert edges_equal(S2.edges(), [(-1, 0), (0, 10), (10, 2)])


@pytest.mark.parametrize("nan_val", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
def test_steiner_tree_multigraph_nan_parallel_edge(method, nan_val):
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, key=0, weight=nan_val)
    MG.add_edge(0, 1, key=1, weight=2)
    MG.add_edge(1, 2, key=0, weight=2)
    SM = steiner_tree(MG, [0, 2], method=method)
    assert edges_equal(SM.edges(keys=True), [(0, 1, 1), (1, 2, 0)])

    # Reversed key order: finite parallel edge first, NaN/sNaN parallel edge second
    MG_rev = nx.MultiGraph()
    MG_rev.add_edge(0, 1, key=0, weight=2)
    MG_rev.add_edge(0, 1, key=1, weight=nan_val)
    MG_rev.add_edge(1, 2, key=0, weight=2)
    SM_rev = steiner_tree(MG_rev, [0, 2], method=method)
    assert edges_equal(SM_rev.edges(keys=True), [(0, 1, 0), (1, 2, 0)])


def test_steiner_tree_mehlhorn_preserves_isolated_terminal_components():
    # Component {0, 1} with 2 terminals + isolated terminal 2 with attrs
    G = nx.Graph(tag="multi")
    G.add_node(0, color="blue")
    G.add_node(1, color="green")
    G.add_node(2, color="red")
    G.add_edge(0, 1, weight=3, label="e01")
    S = steiner_tree(G, [0, 1, 2], method="mehlhorn")
    assert set(S.nodes) == {0, 1, 2}
    assert edges_equal(S.edges(data=True), [(0, 1, {"weight": 3, "label": "e01"})])
    assert S.graph["tag"] == "multi"
    assert S.nodes[2]["color"] == "red"
    assert S.nodes[0]["color"] == "blue"

    # Component {2, 3} with only 1 terminal (2) alongside component {0, 1}
    G2 = nx.Graph(tag="single_in_comp")
    G2.add_edge(0, 1, weight=2)
    G2.add_edge(2, 3, weight=5)
    G2.nodes[2]["role"] = "solo"
    S2 = steiner_tree(G2, [0, 1, 2], method="mehlhorn")
    assert set(S2.nodes) == {0, 1, 2}
    assert edges_equal(S2.edges(), [(0, 1)])
    assert S2.nodes[2]["role"] == "solo"
    assert S2.graph["tag"] == "single_in_comp"

    # Two isolated single-node terminal components (0 edges total)
    G_iso = nx.Graph(name="isolated")
    G_iso.add_node(0, k="a")
    G_iso.add_node(1, k="b")
    S_iso = steiner_tree(G_iso, [0, 1], method="mehlhorn")
    assert set(S_iso.nodes) == {0, 1}
    assert len(S_iso.edges) == 0
    assert S_iso.nodes[0]["k"] == "a" and S_iso.nodes[1]["k"] == "b"
    assert S_iso.graph["name"] == "isolated"

    # MultiGraph with isolated terminal + subgraph view
    MG = nx.MultiGraph(tag="mg")
    MG.add_edge(0, 1, key="slow", weight=10)
    MG.add_edge(0, 1, key="fast", weight=1)
    MG.add_node(2, flag=True)
    for graph in (MG, nx.subgraph_view(MG)):
        SM = steiner_tree(graph, [0, 1, 2], method="mehlhorn")
        assert isinstance(SM, nx.MultiGraph)
        assert set(SM.nodes) == {0, 1, 2}
        assert edges_equal(SM.edges(keys=True), [(0, 1, "fast")])
        assert SM.nodes[2]["flag"] is True
        assert SM.graph["tag"] == "mg"


@pytest.mark.parametrize(
    "hidden_w", [None, float("nan"), Decimal("NaN"), Decimal("sNaN")]
)
def test_steiner_tree_mehlhorn_hidden_edge_isolated_nonterminal(hidden_w):
    # Connected component with terminals 0, 2 and non-terminals 3, 4 isolated
    # only by a hidden (weight=None / NaN) edge (1, 3), with normal edge (3, 4).
    G = nx.Graph()
    G.add_edge(0, 1, weight=1)
    G.add_edge(1, 2, weight=1)
    G.add_edge(1, 3, weight=hidden_w)
    G.add_edge(3, 4, weight=1)
    S = steiner_tree(G, [0, 2], method="mehlhorn")
    assert edges_equal(S.edges(), [(0, 1), (1, 2)])

    # Same on a MultiGraph where all parallel edges to 3 are hidden/NaN
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, key=0, weight=1)
    MG.add_edge(1, 2, key=0, weight=1)
    MG.add_edge(1, 3, key=0, weight=hidden_w)
    MG.add_edge(3, 4, key=0, weight=1)
    SM = steiner_tree(MG, [0, 2], method="mehlhorn")
    assert edges_equal(SM.edges(keys=True), [(0, 1, 0), (1, 2, 0)])


def test_steiner_tree_mehlhorn_component_without_terminal_still_raises_keyerror():
    G = nx.Graph()
    G.add_edge(0, 1, weight=1)
    G.add_edge(2, 3, weight=1)
    with pytest.raises(KeyError):
        steiner_tree(G, [0, 1], method="mehlhorn")


@pytest.mark.parametrize(
    ("dtype_name", "w_leg", "w_direct"),
    [
        ("uint8", 200, 250),
        ("int8", 100, 120),
        ("uint16", 40000, 50000),
        ("int16", 20000, 25000),
        ("float16", 40000.0, 50000.0),
    ],
)
def test_steiner_tree_narrow_numpy_weights(method, dtype_name, w_leg, w_direct):
    import warnings

    np = pytest.importorskip("numpy")
    dtype = getattr(np, dtype_name)

    # Path 0-1-2-3-4 (4 * w_leg) vs direct shortcut 0-4 (w_direct):
    # Exercises both scalar-add wraparound (w_leg + w_leg) and NEP 50 OverflowError
    # when multi-hop Python int distance d_1 > dtype max is added to narrow scalar w.
    G = nx.Graph()
    G.add_edge(0, 1, weight=dtype(w_leg))
    G.add_edge(1, 2, weight=dtype(w_leg))
    G.add_edge(2, 3, weight=dtype(w_leg))
    G.add_edge(3, 4, weight=dtype(w_leg))
    G.add_edge(0, 4, weight=dtype(w_direct))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        S = steiner_tree(G, [0, 4], weight="weight", method=method)
        assert edges_equal(S.edges(), [(0, 4)])

        # MultiGraph with parallel narrow NumPy weights + float16 NaN edge
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, key=0, weight=dtype(w_leg))
        MG.add_edge(1, 2, key=0, weight=dtype(w_leg))
        MG.add_edge(2, 3, key=0, weight=dtype(w_leg))
        MG.add_edge(0, 3, key=0, weight=np.float16("nan"))
        MG.add_edge(0, 3, key=1, weight=dtype(w_direct))
        SM = steiner_tree(MG, [0, 3], weight="weight", method=method)
        assert edges_equal(SM.edges(keys=True), [(0, 3, 1)])


def test_steiner_tree_mehlhorn_multicomp_narrow_numpy():
    import warnings

    np = pytest.importorskip("numpy")

    G = nx.Graph()
    G.add_edge(0, 1, weight=np.uint8(200))
    G.add_edge(1, 2, weight=np.uint8(200))
    G.add_edge(2, 3, weight=np.uint8(200))
    G.add_edge(0, 3, weight=np.uint8(250))
    G.add_node(4)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        S = steiner_tree(G, [0, 3, 4], weight="weight", method="mehlhorn")
    assert set(S.nodes) == {0, 3, 4}
    assert edges_equal(S.edges(), [(0, 3)])


def test_steiner_tree_decimal_and_fraction_weights(method):
    from fractions import Fraction

    for num_cls in (Decimal, Fraction):
        G = nx.Graph()
        G.add_edge(0, 1, weight=num_cls(2))
        G.add_edge(1, 2, weight=num_cls(2))
        G.add_edge(0, 2, weight=num_cls(3))
        S = steiner_tree(G, [0, 2], weight="weight", method=method)
        assert edges_equal(S.edges(), [(0, 2)])
