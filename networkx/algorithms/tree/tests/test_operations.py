from itertools import chain

import pytest

import networkx as nx
from networkx.utils import edges_equal, nodes_equal


def _check_custom_label_attribute(input_trees, res_tree, label_attribute):
    res_attr_dict = nx.get_node_attributes(res_tree, label_attribute)
    res_attr_set = set(res_attr_dict.values())
    input_label = (tree for tree, root in input_trees)
    input_label_set = set(chain.from_iterable(input_label))
    return res_attr_set == input_label_set


def test_empty_sequence():
    """Joining the empty sequence results in the tree with one node."""
    T = nx.join_trees([])
    assert len(T) == 1
    assert T.number_of_edges() == 0


def test_single():
    """Joining just one tree yields a tree with one more node."""
    T = nx.empty_graph(1)
    trees = [(T, 0)]
    actual_with_label = nx.join_trees(trees, label_attribute="custom_label")
    expected = nx.path_graph(2)
    assert nodes_equal(list(expected), list(actual_with_label))
    assert edges_equal(list(expected.edges()), list(actual_with_label.edges()))


def test_basic():
    """Joining multiple subtrees at a root node."""
    trees = [(nx.full_rary_tree(2, 2**2 - 1), 0) for i in range(2)]
    expected = nx.full_rary_tree(2, 2**3 - 1)
    actual = nx.join_trees(trees, label_attribute="old_labels")
    assert nx.is_isomorphic(actual, expected)
    assert _check_custom_label_attribute(trees, actual, "old_labels")

    actual_without_label = nx.join_trees(trees)
    assert nx.is_isomorphic(actual_without_label, expected)
    # check that no labels were stored
    assert all(not data for _, data in actual_without_label.nodes(data=True))


def test_first_label():
    """Test the functionality of the first_label argument."""
    T1 = nx.path_graph(3)
    T2 = nx.path_graph(2)
    actual = nx.join_trees([(T1, 0), (T2, 0)], first_label=10)
    expected_nodes = set(range(10, 16))
    assert set(actual.nodes()) == expected_nodes
    assert set(actual.neighbors(10)) == {11, 14}


def test_empty_sequence_first_label_and_iterator():
    """Empty sequences and iterators respect first_label and do not crash."""
    T = nx.join_trees([], first_label=5)
    assert list(T.nodes()) == [5]
    assert T.number_of_edges() == 0

    T_attr = nx.join_trees([], first_label=5, label_attribute="old")
    assert list(T_attr.nodes()) == [5]
    assert T_attr.number_of_edges() == 0
    assert nx.get_node_attributes(T_attr, "old") == {}

    T_gen = nx.join_trees(t for t in [])
    assert list(T_gen.nodes()) == [0]
    assert T_gen.number_of_edges() == 0

    T_gen_label = nx.join_trees((t for t in []), first_label=7)
    assert list(T_gen_label.nodes()) == [7]
    assert T_gen_label.number_of_edges() == 0

    T_nonempty_gen = nx.join_trees(
        ((nx.path_graph(2), 0) for _ in range(2)), first_label=3
    )
    assert set(T_nonempty_gen.nodes()) == {3, 4, 5, 6, 7}
    assert set(T_nonempty_gen.neighbors(3)) == {4, 6}


def test_narrow_numpy_first_label():
    """Narrow NumPy integer first_label must not wrap, overflow, or leak non-int nodes."""
    np = pytest.importorskip("numpy")

    T = nx.join_trees(
        [(nx.path_graph(120), 0), (nx.path_graph(120), 0), (nx.path_graph(5), 0)],
        first_label=np.uint8(20),
    )
    assert len(T) == 246
    assert nx.is_tree(T)
    assert set(T.nodes()) == set(range(20, 266))
    assert all(type(u) is int for u in T.nodes())
    assert set(T.neighbors(20)) == {21, 141, 261}

    T_int8 = nx.join_trees(
        [(nx.path_graph(10), 0), (nx.path_graph(10), 0)],
        first_label=np.int8(120),
    )
    assert len(T_int8) == 21
    assert nx.is_tree(T_int8)
    assert set(T_int8.nodes()) == set(range(120, 141))
    assert all(type(u) is int for u in T_int8.nodes())

    T_max = nx.join_trees([(nx.path_graph(2), 0)], first_label=np.uint8(255))
    assert nx.is_tree(T_max)
    assert set(T_max.nodes()) == {255, 256, 257}
    assert all(type(u) is int for u in T_max.nodes())

    T_empty = nx.join_trees([], first_label=np.uint8(5))
    assert list(T_empty.nodes()) == [5]
    assert type(next(iter(T_empty.nodes()))) is int

    with pytest.raises(TypeError):
        nx.join_trees([], first_label=1.5)


def test_multigraph_preserves_custom_edge_keys():
    """MultiGraph and MultiDiGraph custom edge keys and parallel edges are preserved."""
    T1 = nx.MultiGraph(a=1, b=2)
    T1.add_node("a", tag="r1")
    T1.add_edge("a", "b", key="k1", weight=3)
    T1.add_edge("b", "c", key="k2", weight=4)

    T2 = nx.MultiGraph(b=9, c=5)
    T2.add_edge("x", "y", key="k3", weight=5)
    T2.add_edge("x", "y", key="k4", weight=6)

    R = nx.join_trees([(T1, "a"), (T2, "x")], label_attribute="old")
    assert isinstance(R, nx.MultiGraph)
    assert not R.is_directed()
    assert R.graph == {"a": 1, "b": 9, "c": 5}
    assert R.nodes[1] == {"tag": "r1", "old": "a"}
    assert R.has_edge(1, 2, key="k1")
    assert R[1][2]["k1"] == {"weight": 3}
    assert R.has_edge(2, 3, key="k2")
    assert R[2][3]["k2"] == {"weight": 4}
    assert R.has_edge(4, 5, key="k3")
    assert R[4][5]["k3"] == {"weight": 5}
    assert R.has_edge(4, 5, key="k4")
    assert R[4][5]["k4"] == {"weight": 6}
    assert set(R.neighbors(0)) == {1, 4}

    D1 = nx.MultiDiGraph()
    D1.add_edge("a", "b", key="dk1", w=1)
    D2 = nx.MultiDiGraph()
    D2.add_edge("x", "y", key="dk2", w=2)
    D2.add_edge("x", "y", key="dk3", w=3)

    RD = nx.join_trees([(D1, "a"), (D2, "x")])
    assert isinstance(RD, nx.MultiDiGraph)
    assert set(RD.edges(keys=True)) == {
        (0, 1, 0),
        (0, 3, 0),
        (1, 2, "dk1"),
        (3, 4, "dk2"),
        (3, 4, "dk3"),
    }
    assert RD[1][2]["dk1"] == {"w": 1}
    assert RD[3][4]["dk2"] == {"w": 2}
    assert RD[3][4]["dk3"] == {"w": 3}

    # Mixed MultiGraph + Graph and Graph + MultiGraph
    M = nx.MultiGraph()
    M.add_edge("a", "b", key="mk1", w=1)
    G = nx.Graph()
    G.add_edge("x", "y", w=2)

    RM = nx.join_trees([(M, "a"), (G, "x")])
    assert isinstance(RM, nx.MultiGraph)
    assert RM.has_edge(1, 2, key="mk1")
    assert RM[1][2]["mk1"] == {"w": 1}
    assert RM[3][4][0] == {"w": 2}

    RG = nx.join_trees([(G, "x"), (M, "a")])
    assert type(RG) is nx.Graph
    assert RG[1][2] == {"w": 2}
    assert RG[3][4] == {"w": 1}
    assert set(RG.neighbors(0)) == {1, 3}
