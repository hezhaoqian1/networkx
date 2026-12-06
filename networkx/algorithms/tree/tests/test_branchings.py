import decimal
import itertools
import math
import random
import warnings
from decimal import Decimal
from fractions import Fraction
from operator import itemgetter

import pytest

import networkx as nx
from networkx.algorithms.tree import branchings, recognition

np = pytest.importorskip("numpy")

#
# Explicitly discussed examples from Edmonds paper.
#

# Used in Figures A-F.
#
# fmt: off
G_array = np.array([
    # 0   1   2   3   4   5   6   7   8
    [0, 0, 12, 0, 12, 0, 0, 0, 0],  # 0
    [4, 0, 0, 0, 0, 13, 0, 0, 0],  # 1
    [0, 17, 0, 21, 0, 12, 0, 0, 0],  # 2
    [5, 0, 0, 0, 17, 0, 18, 0, 0],  # 3
    [0, 0, 0, 0, 0, 0, 0, 12, 0],  # 4
    [0, 0, 0, 0, 0, 0, 14, 0, 12],  # 5
    [0, 0, 21, 0, 0, 0, 0, 0, 15],  # 6
    [0, 0, 0, 19, 0, 0, 15, 0, 0],  # 7
    [0, 0, 0, 0, 0, 0, 0, 18, 0],  # 8
], dtype=int)

# Two copies of the graph from the original paper as disconnected components
G_big_array = np.zeros(np.array(G_array.shape) * 2, dtype=int)
G_big_array[:G_array.shape[0], :G_array.shape[1]] = G_array
G_big_array[G_array.shape[0]:, G_array.shape[1]:] = G_array

# fmt: on


def G1():
    G = nx.from_numpy_array(G_array, create_using=nx.MultiDiGraph)
    return G


def G2():
    # Now we shift all the weights by -10.
    # Should not affect optimal arborescence, but does affect optimal branching.
    Garr = G_array.copy()
    Garr[np.nonzero(Garr)] -= 10
    G = nx.from_numpy_array(Garr, create_using=nx.MultiDiGraph)
    return G


# An optimal branching for G1 that is also a spanning arborescence. So it is
# also an optimal spanning arborescence.
#
optimal_arborescence_1 = [
    (0, 2, 12),
    (2, 1, 17),
    (2, 3, 21),
    (1, 5, 13),
    (3, 4, 17),
    (3, 6, 18),
    (6, 8, 15),
    (8, 7, 18),
]

# For G2, the optimal branching of G1 (with shifted weights) is no longer
# an optimal branching, but it is still an optimal spanning arborescence
# (just with shifted weights). An optimal branching for G2 is similar to what
# appears in figure G (this is greedy_subopt_branching_1a below), but with the
# edge (3, 0, 5), which is now (3, 0, -5), removed. Thus, the optimal branching
# is not a spanning arborescence. The code finds optimal_branching_2a.
# An alternative and equivalent branching is optimal_branching_2b. We would
# need to modify the code to iterate through all equivalent optimal branchings.
#
# These are maximal branchings or arborescences.
optimal_branching_2a = [
    (5, 6, 4),
    (6, 2, 11),
    (6, 8, 5),
    (8, 7, 8),
    (2, 1, 7),
    (2, 3, 11),
    (3, 4, 7),
]
optimal_branching_2b = [
    (8, 7, 8),
    (7, 3, 9),
    (3, 4, 7),
    (3, 6, 8),
    (6, 2, 11),
    (2, 1, 7),
    (1, 5, 3),
]
optimal_arborescence_2 = [
    (0, 2, 2),
    (2, 1, 7),
    (2, 3, 11),
    (1, 5, 3),
    (3, 4, 7),
    (3, 6, 8),
    (6, 8, 5),
    (8, 7, 8),
]

# Two suboptimal maximal branchings on G1 obtained from a greedy algorithm.
# 1a matches what is shown in Figure G in Edmonds's paper.
greedy_subopt_branching_1a = [
    (5, 6, 14),
    (6, 2, 21),
    (6, 8, 15),
    (8, 7, 18),
    (2, 1, 17),
    (2, 3, 21),
    (3, 0, 5),
    (3, 4, 17),
]
greedy_subopt_branching_1b = [
    (8, 7, 18),
    (7, 6, 15),
    (6, 2, 21),
    (2, 1, 17),
    (2, 3, 21),
    (1, 5, 13),
    (3, 0, 5),
    (3, 4, 17),
]


def build_branching(edges, double=False):
    G = nx.DiGraph()
    for u, v, weight in edges:
        G.add_edge(u, v, weight=weight)
        if double:
            G.add_edge(u + 9, v + 9, weight=weight)
    return G


def sorted_edges(G, attr="weight", default=1):
    edges = [(u, v, data.get(attr, default)) for (u, v, data) in G.edges(data=True)]
    edges = sorted(edges, key=lambda x: (x[2], x[1], x[0]))
    return edges


def assert_equal_branchings(G1, G2, attr="weight", default=1):
    edges1 = list(G1.edges(data=True))
    edges2 = list(G2.edges(data=True))
    assert len(edges1) == len(edges2)

    # Grab the weights only.
    e1 = sorted_edges(G1, attr, default)
    e2 = sorted_edges(G2, attr, default)

    for a, b in zip(e1, e2):
        assert a[:2] == b[:2]
        np.testing.assert_almost_equal(a[2], b[2])


################


def test_optimal_branching1():
    G = build_branching(optimal_arborescence_1)
    assert recognition.is_arborescence(G), True
    assert branchings.branching_weight(G) == 131


def test_optimal_branching2a():
    G = build_branching(optimal_branching_2a)
    assert recognition.is_arborescence(G), True
    assert branchings.branching_weight(G) == 53


def test_optimal_branching2b():
    G = build_branching(optimal_branching_2b)
    assert recognition.is_arborescence(G), True
    assert branchings.branching_weight(G) == 53


def test_optimal_arborescence2():
    G = build_branching(optimal_arborescence_2)
    assert recognition.is_arborescence(G), True
    assert branchings.branching_weight(G) == 51


def test_greedy_suboptimal_branching1a():
    G = build_branching(greedy_subopt_branching_1a)
    assert recognition.is_arborescence(G), True
    assert branchings.branching_weight(G) == 128


def test_greedy_suboptimal_branching1b():
    G = build_branching(greedy_subopt_branching_1b)
    assert recognition.is_arborescence(G), True
    assert branchings.branching_weight(G) == 127


def test_greedy_max1():
    # Standard test.
    #
    G = G1()
    B = branchings.greedy_branching(G)
    # There are only two possible greedy branchings. The sorting is such
    # that it should equal the second suboptimal branching: 1b.
    B_ = build_branching(greedy_subopt_branching_1b)
    assert_equal_branchings(B, B_)


def test_greedy_branching_kwarg_kind():
    G = G1()
    with pytest.raises(nx.NetworkXException, match="Unknown value for `kind`."):
        B = branchings.greedy_branching(G, kind="lol")


def test_greedy_branching_for_unsortable_nodes():
    G = nx.DiGraph()
    G.add_weighted_edges_from([((2, 3), 5, 1), (3, "a", 1), (2, 4, 5)])
    edges = [(u, v, data.get("weight", 1)) for (u, v, data) in G.edges(data=True)]
    with pytest.raises(TypeError):
        edges.sort(key=itemgetter(2, 0, 1), reverse=True)
    B = branchings.greedy_branching(G, kind="max").edges(data=True)
    assert list(B) == [
        ((2, 3), 5, {"weight": 1}),
        (3, "a", {"weight": 1}),
        (2, 4, {"weight": 5}),
    ]


def test_greedy_max2():
    # Different default weight.
    #
    G = G1()
    del G[1][0][0]["weight"]
    B = branchings.greedy_branching(G, default=6)
    # Chosen so that edge (3,0,5) is not selected and (1,0,6) is instead.

    edges = [
        (1, 0, 6),
        (1, 5, 13),
        (7, 6, 15),
        (2, 1, 17),
        (3, 4, 17),
        (8, 7, 18),
        (2, 3, 21),
        (6, 2, 21),
    ]
    B_ = build_branching(edges)
    assert_equal_branchings(B, B_)


def test_greedy_max3():
    # All equal weights.
    #
    G = G1()
    B = branchings.greedy_branching(G, attr=None)

    # This is mostly arbitrary...the output was generated by running the algo.
    edges = [
        (2, 1, 1),
        (3, 0, 1),
        (3, 4, 1),
        (5, 8, 1),
        (6, 2, 1),
        (7, 3, 1),
        (7, 6, 1),
        (8, 7, 1),
    ]
    B_ = build_branching(edges)
    assert_equal_branchings(B, B_, default=1)


def test_greedy_min():
    G = G1()
    B = branchings.greedy_branching(G, kind="min")

    edges = [
        (1, 0, 4),
        (0, 2, 12),
        (0, 4, 12),
        (2, 5, 12),
        (4, 7, 12),
        (5, 8, 12),
        (5, 6, 14),
        (7, 3, 19),
    ]
    B_ = build_branching(edges)
    assert_equal_branchings(B, B_)


def test_edmonds1_maxbranch():
    G = G1()
    x = branchings.maximum_branching(G)
    x_ = build_branching(optimal_arborescence_1)
    assert_equal_branchings(x, x_)


def test_edmonds1_maxarbor():
    G = G1()
    x = branchings.maximum_spanning_arborescence(G)
    x_ = build_branching(optimal_arborescence_1)
    assert_equal_branchings(x, x_)


def test_edmonds1_minimal_branching():
    # graph will have something like a minimum arborescence but no spanning one
    G = nx.from_numpy_array(G_big_array, create_using=nx.DiGraph)
    B = branchings.minimal_branching(G)
    edges = [
        (3, 0, 5),
        (0, 2, 12),
        (0, 4, 12),
        (2, 5, 12),
        (4, 7, 12),
        (5, 8, 12),
        (5, 6, 14),
        (2, 1, 17),
    ]
    B_ = build_branching(edges, double=True)
    assert_equal_branchings(B, B_)


def test_edmonds2_maxbranch():
    G = G2()
    x = branchings.maximum_branching(G)
    x_ = build_branching(optimal_branching_2a)
    assert_equal_branchings(x, x_)


def test_edmonds2_maxarbor():
    G = G2()
    x = branchings.maximum_spanning_arborescence(G)
    x_ = build_branching(optimal_arborescence_2)
    assert_equal_branchings(x, x_)


def test_edmonds2_minarbor():
    G = G1()
    x = branchings.minimum_spanning_arborescence(G)
    # This was obtained from algorithm. Need to verify it independently.
    # Branch weight is: 96
    edges = [
        (3, 0, 5),
        (0, 2, 12),
        (0, 4, 12),
        (2, 5, 12),
        (4, 7, 12),
        (5, 8, 12),
        (5, 6, 14),
        (2, 1, 17),
    ]
    x_ = build_branching(edges)
    assert_equal_branchings(x, x_)


def test_edmonds3_minbranch1():
    G = G1()
    x = branchings.minimum_branching(G)
    edges = []
    x_ = build_branching(edges)
    assert_equal_branchings(x, x_)


def test_edmonds3_minbranch2():
    G = G1()
    G.add_edge(8, 9, weight=-10)
    x = branchings.minimum_branching(G)
    edges = [(8, 9, -10)]
    x_ = build_branching(edges)
    assert_equal_branchings(x, x_)


# Need more tests


def test_mst():
    # Make sure we get the same results for undirected graphs.
    # Example from: https://en.wikipedia.org/wiki/Kruskal's_algorithm
    G = nx.Graph()
    edgelist = [
        (0, 3, [("weight", 5)]),
        (0, 1, [("weight", 7)]),
        (1, 3, [("weight", 9)]),
        (1, 2, [("weight", 8)]),
        (1, 4, [("weight", 7)]),
        (3, 4, [("weight", 15)]),
        (3, 5, [("weight", 6)]),
        (2, 4, [("weight", 5)]),
        (4, 5, [("weight", 8)]),
        (4, 6, [("weight", 9)]),
        (5, 6, [("weight", 11)]),
    ]
    G.add_edges_from(edgelist)
    G = G.to_directed()
    x = branchings.minimum_spanning_arborescence(G)

    edges = [
        ({0, 1}, 7),
        ({0, 3}, 5),
        ({3, 5}, 6),
        ({1, 4}, 7),
        ({4, 2}, 5),
        ({4, 6}, 9),
    ]

    assert x.number_of_edges() == len(edges)
    for u, v, d in x.edges(data=True):
        assert ({u, v}, d["weight"]) in edges


def test_mixed_nodetypes():
    # Smoke test to make sure no TypeError is raised for mixed node types.
    G = nx.Graph()
    edgelist = [(0, 3, [("weight", 5)]), (0, "1", [("weight", 5)])]
    G.add_edges_from(edgelist)
    G = G.to_directed()
    x = branchings.minimum_spanning_arborescence(G)


def test_edmonds1_minbranch():
    # Using -G_array and min should give the same as optimal_arborescence_1,
    # but with all edges negative.
    edges = [(u, v, -w) for (u, v, w) in optimal_arborescence_1]

    G = nx.from_numpy_array(-G_array, create_using=nx.DiGraph)

    # Quickly make sure max branching is empty.
    x = branchings.maximum_branching(G)
    x_ = build_branching([])
    assert_equal_branchings(x, x_)

    # Now test the min branching.
    x = branchings.minimum_branching(G)
    x_ = build_branching(edges)
    assert_equal_branchings(x, x_)


def test_edge_attribute_preservation_normal_graph():
    # Test that edge attributes are preserved when finding an optimum graph
    # using the Edmonds class for normal graphs.
    G = nx.Graph()

    edgelist = [
        (0, 1, [("weight", 5), ("otherattr", 1), ("otherattr2", 3)]),
        (0, 2, [("weight", 5), ("otherattr", 2), ("otherattr2", 2)]),
        (1, 2, [("weight", 6), ("otherattr", 3), ("otherattr2", 1)]),
    ]
    G.add_edges_from(edgelist)

    B = branchings.maximum_branching(G, preserve_attrs=True)

    assert B[0][1]["otherattr"] == 1
    assert B[0][1]["otherattr2"] == 3


def test_edge_attribute_preservation_multigraph():
    # Test that edge attributes are preserved when finding an optimum graph
    # using the Edmonds class for multigraphs.
    G = nx.MultiGraph()

    edgelist = [
        (0, 1, [("weight", 5), ("otherattr", 1), ("otherattr2", 3)]),
        (0, 2, [("weight", 5), ("otherattr", 2), ("otherattr2", 2)]),
        (1, 2, [("weight", 6), ("otherattr", 3), ("otherattr2", 1)]),
    ]
    G.add_edges_from(edgelist * 2)  # Make sure we have duplicate edge paths

    B = branchings.maximum_branching(G, preserve_attrs=True)

    assert B[0][1][0]["otherattr"] == 1
    assert B[0][1][0]["otherattr2"] == 3


def test_edge_attribute_discard():
    # Test that edge attributes are discarded if we do not specify to keep them
    G = nx.Graph()

    edgelist = [
        (0, 1, [("weight", 5), ("otherattr", 1), ("otherattr2", 3)]),
        (0, 2, [("weight", 5), ("otherattr", 2), ("otherattr2", 2)]),
        (1, 2, [("weight", 6), ("otherattr", 3), ("otherattr2", 1)]),
    ]
    G.add_edges_from(edgelist)

    B = branchings.maximum_branching(G, preserve_attrs=False)

    edge_dict = B[0][1]
    with pytest.raises(KeyError):
        _ = edge_dict["otherattr"]


def test_partition_spanning_arborescence():
    """
    Test that we can generate minimum spanning arborescences which respect the
    given partition.
    """
    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    G[3][0]["partition"] = nx.EdgePartition.EXCLUDED
    G[2][3]["partition"] = nx.EdgePartition.INCLUDED
    G[7][3]["partition"] = nx.EdgePartition.EXCLUDED
    G[0][2]["partition"] = nx.EdgePartition.EXCLUDED
    G[6][2]["partition"] = nx.EdgePartition.INCLUDED

    actual_edges = [
        (0, 4, 12),
        (1, 0, 4),
        (1, 5, 13),
        (2, 3, 21),
        (4, 7, 12),
        (5, 6, 14),
        (5, 8, 12),
        (6, 2, 21),
    ]

    B = branchings.minimum_spanning_arborescence(G, partition="partition")
    assert_equal_branchings(build_branching(actual_edges), B)


def test_arborescence_iterator_min():
    """
    Tests the arborescence iterator.

    A brute force method found 680 arborescences in this graph.
    This test will not verify all of them individually, but will check two
    things

    * The iterator returns 680 arborescences
    * The weight of the arborescences is non-strictly increasing

    for more information please visit
    https://mjschwenne.github.io/2021/06/10/implementing-the-iterators.html
    """
    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)

    arborescence_count = 0
    arborescence_weight = -math.inf
    for B in branchings.ArborescenceIterator(G):
        arborescence_count += 1
        new_arborescence_weight = B.size(weight="weight")
        assert new_arborescence_weight >= arborescence_weight
        arborescence_weight = new_arborescence_weight

    assert arborescence_count == 680


def test_arborescence_iterator_max():
    """
    Tests the arborescence iterator.

    A brute force method found 680 arborescences in this graph.
    This test will not verify all of them individually, but will check two
    things

    * The iterator returns 680 arborescences
    * The weight of the arborescences is non-strictly decreasing

    for more information please visit
    https://mjschwenne.github.io/2021/06/10/implementing-the-iterators.html
    """
    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)

    arborescence_count = 0
    arborescence_weight = math.inf
    for B in branchings.ArborescenceIterator(G, minimum=False):
        arborescence_count += 1
        new_arborescence_weight = B.size(weight="weight")
        assert new_arborescence_weight <= arborescence_weight
        arborescence_weight = new_arborescence_weight

    assert arborescence_count == 680


def test_arborescence_iterator_initial_partition():
    """
    Tests the arborescence iterator with three included edges and three excluded
    in the initial partition.

    A brute force method similar to the one used in the above tests found that
    there are 16 arborescences which contain the included edges and not the
    excluded edges.
    """
    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    included_edges = [(1, 0), (5, 6), (8, 7)]
    excluded_edges = [(0, 2), (3, 6), (1, 5)]

    arborescence_count = 0
    arborescence_weight = -math.inf
    for B in branchings.ArborescenceIterator(
        G, init_partition=(included_edges, excluded_edges)
    ):
        arborescence_count += 1
        new_arborescence_weight = B.size(weight="weight")
        assert new_arborescence_weight >= arborescence_weight
        arborescence_weight = new_arborescence_weight
        for e in included_edges:
            assert e in B.edges
        for e in excluded_edges:
            assert e not in B.edges
    assert arborescence_count == 16


def test_branchings_with_default_weights():
    """
    Tests that various branching algorithms work on graphs without weights.
    For more information, see issue #7279.
    """
    graph = nx.erdos_renyi_graph(10, p=0.2, directed=True, seed=123)

    assert all("weight" not in d for (u, v, d) in graph.edges(data=True)), (
        "test is for graphs without a weight attribute"
    )

    # Calling these functions will modify graph inplace to add weights
    # copy the graph to avoid this.
    nx.minimum_spanning_arborescence(graph.copy())
    nx.maximum_spanning_arborescence(graph.copy())
    nx.minimum_branching(graph.copy())
    nx.maximum_branching(graph.copy())
    nx.algorithms.tree.minimal_branching(graph.copy())
    nx.algorithms.tree.branching_weight(graph.copy())
    nx.algorithms.tree.greedy_branching(graph.copy())

    assert all("weight" not in d for (u, v, d) in graph.edges(data=True)), (
        "The above calls should not modify the initial graph in-place"
    )


def test_nested_cycle_contractions():
    G_max = nx.DiGraph(
        [
            (0, 1, {"weight": 100}),
            (1, 0, {"weight": 0}),
            (1, 2, {"weight": 100}),
            (2, 1, {"weight": 0}),
            (3, 2, {"weight": 0}),
        ]
    )
    B_max = branchings.maximum_spanning_arborescence(G_max)
    assert set(B_max.edges()) == {(3, 2), (2, 1), (1, 0)}
    assert branchings.branching_weight(B_max) == 0

    G_min = nx.DiGraph(
        [
            (0, 1, {"weight": 0}),
            (1, 0, {"weight": 100}),
            (1, 2, {"weight": 0}),
            (2, 1, {"weight": 100}),
            (3, 2, {"weight": 100}),
        ]
    )
    B_min = branchings.minimum_spanning_arborescence(G_min)
    assert set(B_min.edges()) == {(3, 2), (2, 1), (1, 0)}
    assert branchings.branching_weight(B_min) == 300

    B_minimal = branchings.minimal_branching(G_min)
    assert set(B_minimal.edges()) == {(3, 2), (2, 1), (1, 0)}
    assert branchings.branching_weight(B_minimal) == 300

    G_deep = nx.DiGraph(
        [
            (0, 1, {"weight": 100}),
            (1, 0, {"weight": 0}),
            (1, 2, {"weight": 100}),
            (2, 1, {"weight": 0}),
            (2, 3, {"weight": 100}),
            (3, 2, {"weight": 0}),
            (4, 3, {"weight": 0}),
        ]
    )
    B_deep = branchings.maximum_spanning_arborescence(G_deep)
    assert set(B_deep.edges()) == {(4, 3), (3, 2), (2, 1), (1, 0)}
    assert branchings.branching_weight(B_deep) == 0


def test_arborescence_iterator_multidigraph():
    G = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 2, {"weight": 1}),
            (1, 2, {"weight": 5}),
        ]
    )
    G.add_edge(0, 1, weight=3)
    orig_edges = set(G.edges(keys=True))

    min_trees = list(
        itertools.islice(branchings.ArborescenceIterator(G, minimum=True), 20)
    )
    assert len(min_trees) == 4
    assert [t.size(weight="weight") for t in min_trees] == [2, 4, 6, 8]
    assert len({frozenset(t.edges(keys=True)) for t in min_trees}) == 4
    for t in min_trees:
        assert recognition.is_arborescence(t)
        assert set(t.edges(keys=True)) <= orig_edges

    max_trees = list(
        itertools.islice(branchings.ArborescenceIterator(G, minimum=False), 20)
    )
    assert len(max_trees) == 4
    assert [t.size(weight="weight") for t in max_trees] == [8, 6, 4, 2]
    assert len({frozenset(t.edges(keys=True)) for t in max_trees}) == 4
    for t in max_trees:
        assert recognition.is_arborescence(t)
        assert set(t.edges(keys=True)) <= orig_edges

    # Custom string keys + init_partition (3-tuples and 2-tuples)
    G_str = nx.MultiDiGraph()
    G_str.add_edge(0, 1, key="fast", weight=1)
    G_str.add_edge(0, 1, key="slow", weight=3)
    G_str.add_edge(0, 2, key="direct", weight=1)
    G_str.add_edge(1, 2, key="via1", weight=5)
    str_orig_edges = set(G_str.edges(keys=True))

    str_min = list(
        itertools.islice(branchings.ArborescenceIterator(G_str, minimum=True), 20)
    )
    assert len(str_min) == 4
    assert [t.size(weight="weight") for t in str_min] == [2, 4, 6, 8]
    assert len({frozenset(t.edges(keys=True)) for t in str_min}) == 4
    for t in str_min:
        assert set(t.edges(keys=True)) <= str_orig_edges

    str_max = list(
        itertools.islice(branchings.ArborescenceIterator(G_str, minimum=False), 20)
    )
    assert len(str_max) == 4
    assert [t.size(weight="weight") for t in str_max] == [8, 6, 4, 2]
    assert len({frozenset(t.edges(keys=True)) for t in str_max}) == 4
    for t in str_max:
        assert set(t.edges(keys=True)) <= str_orig_edges

    # 3-tuple init_partition
    part_3 = list(
        itertools.islice(
            branchings.ArborescenceIterator(
                G_str,
                init_partition=([(0, 1, "slow")], [(0, 2, "direct")]),
            ),
            20,
        )
    )
    assert len(part_3) == 1
    assert set(part_3[0].edges(keys=True)) == {(0, 1, "slow"), (1, 2, "via1")}

    part_3_excl = list(
        itertools.islice(
            branchings.ArborescenceIterator(
                G_str,
                init_partition=([], [(0, 1, "fast")]),
            ),
            20,
        )
    )
    assert len(part_3_excl) == 2
    assert [t.size(weight="weight") for t in part_3_excl] == [4, 8]
    for t in part_3_excl:
        assert (0, 1, "fast") not in set(t.edges(keys=True))

    # 2-tuple init_partition (included single edge & excluded parallel edges)
    part_2_incl = list(
        itertools.islice(
            branchings.ArborescenceIterator(
                G_str,
                init_partition=([(0, 2)], []),
            ),
            20,
        )
    )
    assert len(part_2_incl) == 2
    assert [t.size(weight="weight") for t in part_2_incl] == [2, 4]
    for t in part_2_incl:
        assert (0, 2, "direct") in set(t.edges(keys=True))

    G_str2 = G_str.copy()
    G_str2.add_edge(2, 1, key="rev", weight=10)
    part_2_excl = list(
        itertools.islice(
            branchings.ArborescenceIterator(
                G_str2,
                init_partition=([], [(0, 1)]),
            ),
            20,
        )
    )
    assert len(part_2_excl) == 1
    assert set(part_2_excl[0].edges(keys=True)) == {(0, 2, "direct"), (2, 1, "rev")}


def test_branchings_do_not_mutate_input():
    funcs = [
        branchings.minimum_branching,
        branchings.minimal_branching,
        branchings.maximum_spanning_arborescence,
        branchings.minimum_spanning_arborescence,
    ]

    # 1. Unweighted graph must not get "weight" injected
    G_unw = nx.DiGraph([(0, 1), (1, 2)])
    for fn in funcs:
        fn(G_unw)
        assert all("weight" not in d for _, _, d in G_unw.edges(data=True))

    # 2. Small float weight 1e-16 stays bit-exact on both G and B
    G_eps = nx.DiGraph([(0, 1, {"weight": 1e-16}), (1, 2, {"weight": 1.0})])
    for fn in funcs:
        B = fn(G_eps)
        assert G_eps[0][1]["weight"] == 1e-16
        assert G_eps[1][2]["weight"] == 1.0
        if B.has_edge(0, 1):
            assert B[0][1]["weight"] == 1e-16
        if B.has_edge(1, 2):
            assert B[1][2]["weight"] == 1.0

    # 3. -math.inf weight must not turn into NaN on G or B
    G_inf = nx.DiGraph([(0, 1, {"weight": -math.inf}), (1, 2, {"weight": 1.0})])
    for fn in funcs:
        B = fn(G_inf)
        assert G_inf[0][1]["weight"] == -math.inf
        assert G_inf[1][2]["weight"] == 1.0
        assert B.has_edge(0, 1)
        assert B[0][1]["weight"] == -math.inf
        for _, _, d in B.edges(data=True):
            assert not math.isnan(d["weight"])

    # 4. Failing spanning arborescence on disconnected graph leaves G untouched
    G_disc = nx.DiGraph([(0, 1), (2, 3)])
    for fn in (
        branchings.maximum_spanning_arborescence,
        branchings.minimum_spanning_arborescence,
    ):
        with pytest.raises(nx.NetworkXException):
            fn(G_disc)
        assert all(d == {} for _, _, d in G_disc.edges(data=True))


def test_infinite_weights_and_self_loops():
    # +inf self-loop -> empty 0-edge branching (no bare Exception)
    B_loop = branchings.maximum_branching(nx.DiGraph([(0, 0, {"weight": math.inf})]))
    assert set(B_loop.nodes()) == {0}
    assert len(B_loop.edges()) == 0

    B_min_loop = branchings.minimum_branching(
        nx.DiGraph([(0, 0, {"weight": -math.inf})])
    )
    assert set(B_min_loop.nodes()) == {0}
    assert len(B_min_loop.edges()) == 0

    # +inf cycle + finite incoming edge: no bare Exception, no inf - inf -> NaN
    G_inf_cycle = nx.DiGraph(
        [
            (0, 1, {"weight": math.inf}),
            (1, 0, {"weight": math.inf}),
            (2, 0, {"weight": 5.0}),
        ]
    )
    B_arb = branchings.maximum_spanning_arborescence(G_inf_cycle)
    assert set(B_arb.edges()) == {(2, 0), (0, 1)}
    assert B_arb[2][0]["weight"] == 5.0
    assert B_arb[0][1]["weight"] == math.inf

    B_br = branchings.maximum_branching(G_inf_cycle)
    assert set(B_br.edges()) == {(2, 0), (0, 1)}

    # All-INCLUDED cycle raises NetworkXException (not bare Exception)
    G_inc_cycle = nx.DiGraph(
        [
            (0, 1, {"weight": 1, "p": nx.EdgePartition.INCLUDED}),
            (1, 0, {"weight": 2, "p": nx.EdgePartition.INCLUDED}),
        ]
    )
    with pytest.raises(nx.NetworkXException):
        branchings.maximum_branching(G_inc_cycle, partition="p")

    G_inc_loop = nx.DiGraph([(0, 0, {"weight": 1, "p": nx.EdgePartition.INCLUDED})])
    with pytest.raises(nx.NetworkXException):
        branchings.maximum_branching(G_inc_loop, partition="p")


def test_numpy_integer_weights_no_wraparound():
    numpy = pytest.importorskip("numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        G_u8 = nx.DiGraph(
            [
                (0, 1, {"weight": numpy.uint8(200)}),
                (0, 2, {"weight": numpy.uint8(50)}),
            ]
        )
        assert len(branchings.minimum_branching(G_u8).edges()) == 0
        assert set(branchings.maximum_branching(G_u8).edges()) == {(0, 1), (0, 2)}
        assert set(branchings.minimal_branching(G_u8).edges()) == {(0, 1), (0, 2)}
        assert set(branchings.minimum_spanning_arborescence(G_u8).edges()) == {
            (0, 1),
            (0, 2),
        }
        assert set(branchings.maximum_spanning_arborescence(G_u8).edges()) == {
            (0, 1),
            (0, 2),
        }

        G_u8_cycle = nx.DiGraph(
            [
                (0, 1, {"weight": numpy.uint8(200)}),
                (0, 2, {"weight": numpy.uint8(50)}),
                (2, 1, {"weight": numpy.uint8(10)}),
                (1, 2, {"weight": numpy.uint8(250)}),
            ]
        )
        assert len(branchings.minimum_branching(G_u8_cycle).edges()) == 0
        assert set(branchings.maximum_branching(G_u8_cycle).edges()) == {(0, 1), (1, 2)}
        assert set(branchings.minimal_branching(G_u8_cycle).edges()) == {(0, 2), (2, 1)}
        assert set(branchings.minimum_spanning_arborescence(G_u8_cycle).edges()) == {
            (0, 2),
            (2, 1),
        }
        assert set(branchings.maximum_spanning_arborescence(G_u8_cycle).edges()) == {
            (0, 1),
            (1, 2),
        }

        G_i8 = nx.DiGraph(
            [
                (0, 1, {"weight": numpy.int8(-128)}),
                (0, 2, {"weight": numpy.int8(50)}),
                (2, 1, {"weight": numpy.int8(10)}),
                (1, 2, {"weight": numpy.int8(-100)}),
            ]
        )
        assert set(branchings.minimum_branching(G_i8).edges()) == {(0, 1), (1, 2)}
        assert set(branchings.maximum_branching(G_i8).edges()) == {(0, 2), (2, 1)}
        assert set(branchings.minimal_branching(G_i8).edges()) == {(0, 1), (1, 2)}
        assert set(branchings.minimum_spanning_arborescence(G_i8).edges()) == {
            (0, 1),
            (1, 2),
        }
        assert set(branchings.maximum_spanning_arborescence(G_i8).edges()) == {
            (0, 2),
            (2, 1),
        }


def test_arborescence_iterator_invalid_init_partitions():
    G_multi = nx.MultiDiGraph()
    G_multi.add_edge(0, 1, key="fast", weight=1)
    G_multi.add_edge(0, 1, key="slow", weight=3)
    G_multi.add_edge(0, 2, key="direct", weight=1)
    G_multi.add_edge(1, 2, key="via1", weight=5)

    # Ambiguous 2-tuple INCLUDED on multigraph with parallel edges
    with pytest.raises(nx.NetworkXError, match="Ambiguous 2-tuple"):
        branchings.ArborescenceIterator(G_multi, init_partition=([(0, 1)], []))

    # Conflicting 3-tuple INCLUDED parallel edges into the same node
    with pytest.raises(nx.NetworkXException):
        list(
            branchings.ArborescenceIterator(
                G_multi,
                init_partition=([(0, 1, "fast"), (0, 1, "slow")], []),
            )
        )

    # Conflicting INCLUDED edges into the same node on DiGraph
    G_di = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 2, {"weight": 2}),
            (1, 2, {"weight": 3}),
        ]
    )
    with pytest.raises(nx.NetworkXException):
        list(
            branchings.ArborescenceIterator(
                G_di,
                init_partition=([(0, 2), (1, 2)], []),
            )
        )

    # Direct spanning arborescence call with two INCLUDED edges into the same node
    G_di_p = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 2, {"weight": 2, "p": nx.EdgePartition.INCLUDED}),
            (1, 2, {"weight": 3, "p": nx.EdgePartition.INCLUDED}),
        ]
    )
    with pytest.raises(nx.NetworkXException):
        branchings.minimum_spanning_arborescence(G_di_p, partition="p")


def test_arborescence_iterator_protocol_and_empty_or_disconnected():
    G = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (1, 2, {"weight": 1}),
            (0, 2, {"weight": 2}),
        ]
    )
    # next() before iter() works; repeated iter() returns self without resetting
    it = branchings.ArborescenceIterator(G)
    first = next(it)
    assert set(first.edges()) == {(0, 1), (1, 2)}
    assert iter(it) is it
    second = next(it)
    assert set(second.edges()) == {(0, 1), (0, 2)}
    # Repeated next() and iter() after exhaustion conform to PEP 234
    with pytest.raises(StopIteration):
        next(it)
    with pytest.raises(StopIteration):
        next(it)
    assert iter(it) is it
    with pytest.raises(StopIteration):
        next(it)

    # Single-node graph yields one 0-edge arborescence
    G_one = nx.DiGraph()
    G_one.add_node(0)
    one_trees = list(branchings.ArborescenceIterator(G_one))
    assert len(one_trees) == 1
    assert list(one_trees[0].nodes()) == [0]
    assert list(one_trees[0].edges()) == []

    # Empty, disconnected, and unreachable-root graphs yield [] and stay exhausted
    no_arb_graphs = [
        nx.DiGraph(),
        nx.MultiDiGraph(),
        nx.DiGraph([(0, 1), (2, 3)]),
        nx.MultiDiGraph([(0, 1), (2, 3)]),
        nx.DiGraph([(0, 2), (1, 2)]),
    ]
    for H in no_arb_graphs:
        for minimum in (True, False):
            it_empty = branchings.ArborescenceIterator(H, minimum=minimum)
            assert list(it_empty) == []
            with pytest.raises(StopIteration):
                next(it_empty)
            with pytest.raises(StopIteration):
                next(it_empty)


def test_arborescence_iterator_init_partition_validation():
    G = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (1, 2, {"weight": 1}),
            (0, 2, {"weight": 2}),
        ]
    )
    # Missing included edge on DiGraph (and wrong tuple length)
    for bad_inc in ([(2, 0)], [(0, 9)], [(0, 1, 0)]):
        with pytest.raises(nx.NetworkXError):
            branchings.ArborescenceIterator(G, init_partition=(bad_inc, []))

    # Contradicting included and excluded edge on DiGraph
    with pytest.raises(nx.NetworkXError):
        branchings.ArborescenceIterator(G, init_partition=([(0, 2)], [(0, 2)]))

    # Missing excluded edge on DiGraph is a no-op
    arbs = list(branchings.ArborescenceIterator(G, init_partition=([], [(2, 0)])))
    assert [set(t.edges()) for t in arbs] == [{(0, 1), (1, 2)}, {(0, 1), (0, 2)}]

    # Self-loop in included (both missing and present) rejected on DiGraph
    with pytest.raises(nx.NetworkXError):
        branchings.ArborescenceIterator(G, init_partition=([(0, 0)], []))
    G_loop = G.copy()
    G_loop.add_edge(0, 0, weight=1)
    with pytest.raises(nx.NetworkXError):
        branchings.ArborescenceIterator(G_loop, init_partition=([(0, 0)], []))
    # Self-loop in excluded is a harmless no-op
    arbs_loop = list(
        branchings.ArborescenceIterator(G_loop, init_partition=([], [(0, 0)]))
    )
    assert len(arbs_loop) == 2

    # MultiDiGraph missing included (2-tuple, 3-tuple, absent key, absent key=None)
    MG = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 1}),
            (1, 2, {"weight": 1}),
            (0, 2, {"weight": 2}),
        ]
    )
    MG.add_edge(0, 1, key="alt", weight=4)
    for bad_inc in ([(2, 0)], [(2, 0, 0)], [(0, 1, "missing")], [(0, 1, None)]):
        with pytest.raises(nx.NetworkXError):
            branchings.ArborescenceIterator(MG, init_partition=(bad_inc, []))

    # MultiDiGraph contradicting included & excluded across 2-tuple/3-tuple forms
    for inc, exc in (
        ([(0, 2, 0)], [(0, 2, 0)]),
        ([(0, 2)], [(0, 2)]),
        ([(0, 2)], [(0, 2, 0)]),
        ([(0, 2, 0)], [(0, 2)]),
        ([(0, 1, "alt")], [(0, 1)]),
    ):
        with pytest.raises(nx.NetworkXError):
            branchings.ArborescenceIterator(MG, init_partition=(inc, exc))

    # Distinct parallel edges in included & excluded remain valid
    mg_distinct = list(
        branchings.ArborescenceIterator(
            MG, init_partition=([(0, 1, "alt")], [(0, 1, 0)])
        )
    )
    assert [set(t.edges(keys=True)) for t in mg_distinct] == [
        {(0, 1, "alt"), (1, 2, 0)},
        {(0, 1, "alt"), (0, 2, 0)},
    ]

    # Missing excluded edges on MultiDiGraph (2-tuple, 3-tuple, absent key=None) are no-ops
    mg_all = list(
        branchings.ArborescenceIterator(
            MG, init_partition=([], [(2, 0), (2, 0, 0), (0, 1, None)])
        )
    )
    assert len(mg_all) == 4

    # Present self-loop in included rejected on MultiDiGraph (2-tuple and 3-tuple)
    MG_loop = MG.copy()
    MG_loop.add_edge(0, 0, key="self", weight=1)
    for bad_loop in ([(0, 0)], [(0, 0, "self")]):
        with pytest.raises(nx.NetworkXError):
            branchings.ArborescenceIterator(MG_loop, init_partition=(bad_loop, []))


def test_arborescence_iterator_undirected_not_implemented():
    for G in (nx.Graph(), nx.Graph([(0, 1)]), nx.MultiGraph([(0, 1)])):
        for minimum in (True, False):
            with pytest.raises(nx.NetworkXNotImplemented):
                branchings.ArborescenceIterator(G, minimum=minimum)

    # Lazy init must not swallow NetworkXNotImplemented from self.method
    it = branchings.ArborescenceIterator(nx.DiGraph([(0, 1)]))

    def _not_impl(*args, **kwargs):
        raise nx.NetworkXNotImplemented("backend unsupported")

    it.method = _not_impl
    with pytest.raises(nx.NetworkXNotImplemented):
        next(it)


def test_arborescence_iterator_init_partition_unhashable():
    G = nx.DiGraph(
        [(0, 1, {"weight": 1}), (1, 2, {"weight": 1}), (0, 2, {"weight": 2})]
    )
    bad_di = [([0], 1), (0, [1]), ([0], [1]), (0, 1, [0]), (0, 1, {"weight": 1})]
    for bad in bad_di:
        with pytest.raises(nx.NetworkXError):
            branchings.ArborescenceIterator(G, init_partition=([bad], []))
    assert (
        len(list(branchings.ArborescenceIterator(G, init_partition=([], bad_di)))) == 2
    )

    MG = nx.MultiDiGraph(G)
    MG.add_edge(0, 1, key="alt", weight=4)
    bad_multi = [
        ([0], 1),
        (0, [1]),
        ([0], 1, 0),
        (0, [1], 0),
        (0, 1, [0]),
        (0, 1, {"weight": 1}),
    ]
    for bad in bad_multi:
        with pytest.raises(nx.NetworkXError):
            branchings.ArborescenceIterator(MG, init_partition=([bad], []))
    assert (
        len(list(branchings.ArborescenceIterator(MG, init_partition=([], bad_multi))))
        == 4
    )


def test_arborescence_iterator_init_partition_edge_cases():
    G = nx.DiGraph(
        [(0, 1, {"weight": 1}), (1, 2, {"weight": 1}), (0, 2, {"weight": 2})]
    )

    # Duplicate edges in included (DiGraph & MultiDiGraph 2/3-tuple)
    arbs_dup = list(
        branchings.ArborescenceIterator(G, init_partition=([(0, 1), (0, 1)], []))
    )
    assert [set(t.edges()) for t in arbs_dup] == [{(0, 1), (1, 2)}, {(0, 1), (0, 2)}]

    MG = nx.MultiDiGraph(G)
    MG.add_edge(0, 1, key="alt", weight=4)
    mg_dup = list(
        branchings.ArborescenceIterator(
            MG, init_partition=([(0, 2), (0, 2, 0), (0, 1, "alt"), (0, 1, "alt")], [])
        )
    )
    assert [set(t.edges(keys=True)) for t in mg_dup] == [{(0, 1, "alt"), (0, 2, 0)}]

    # Single-pass generator init_partition and inner iterables
    gen_part = (part for part in ((e for e in [(0, 1)]), (e for e in [(0, 2)])))
    arbs_gen = list(branchings.ArborescenceIterator(G, init_partition=gen_part))
    assert [set(t.edges()) for t in arbs_gen] == [{(0, 1), (1, 2)}]

    # Unsatisfiable included cycle yields [] and remains exhausted
    G_cyc = nx.DiGraph(
        [(0, 1, {"weight": 1}), (1, 0, {"weight": 1}), (1, 2, {"weight": 1})]
    )
    it_cyc = branchings.ArborescenceIterator(
        G_cyc, init_partition=([(0, 1), (1, 0)], [])
    )
    assert list(it_cyc) == []
    with pytest.raises(StopIteration):
        next(it_cyc)

    # Repeated next() after lazy-init errors keeps raising (not silent StopIteration)
    G_nan = nx.DiGraph([(0, 1, {"weight": float("nan")})])
    it_nan = branchings.ArborescenceIterator(G_nan, init_partition=([(0, 1)], []))
    with pytest.raises(ValueError):
        next(it_nan)
    with pytest.raises(ValueError):
        next(it_nan)

    it_conflict = branchings.ArborescenceIterator(
        G, init_partition=([(0, 2), (1, 2)], [])
    )
    with pytest.raises(nx.NetworkXException):
        next(it_conflict)
    with pytest.raises(nx.NetworkXException):
        next(it_conflict)


def test_arborescence_iterator_init_partition_malformed_items():
    G = nx.DiGraph(
        [(0, 1, {"weight": 1}), (1, 2, {"weight": 1}), (0, 2, {"weight": 2})]
    )
    MG = nx.MultiDiGraph(G)
    MG.add_edge(0, 1, key="alt", weight=4)

    # Non-sized and unsubscriptable elements raise TypeError consistently on both types
    for H in (G, MG):
        bad_partitions = [
            ([], (0, 1)),
            ((0, 1), []),
            ([None], []),
            ([], [None]),
            ([(x for x in (0, 1))], []),
            ([], [(x for x in (0, 1))]),
            ([frozenset({0, 1})], []),
            ([], [frozenset({0, 1})]),
            ([{0, 1}], []),
            ([], [{0, 1}]),
        ]
        for part in bad_partitions:
            with pytest.raises(TypeError):
                branchings.ArborescenceIterator(H, init_partition=part)

    # 3-element unsubscriptable items also raise TypeError on MultiDiGraph
    for bad3 in (frozenset({0, 1, 2}), {0, 1, 2}):
        for part in (([bad3], []), ([], [bad3])):
            with pytest.raises(TypeError):
                branchings.ArborescenceIterator(MG, init_partition=part)


def test_arborescence_iterator_init_partition_mapping_consistency():
    # Mapping {0: 1, 1: 2} must resolve via indexing (1, 2), never tuple-key (0, 1)
    G_map = nx.DiGraph(
        [(1, 2, {"weight": 2}), (2, 0, {"weight": 1}), (2, 1, {"weight": 1})]
    )
    MG_map = nx.MultiDiGraph(G_map)

    arbs_inc = list(
        branchings.ArborescenceIterator(G_map, init_partition=([{0: 1, 1: 2}], []))
    )
    assert [set(t.edges()) for t in arbs_inc] == [{(1, 2), (2, 0)}]
    arbs_exc = list(
        branchings.ArborescenceIterator(G_map, init_partition=([], [{0: 1, 1: 2}]))
    )
    assert [set(t.edges()) for t in arbs_exc] == [{(2, 0), (2, 1)}]
    with pytest.raises(nx.NetworkXError):
        branchings.ArborescenceIterator(
            G_map, init_partition=([{0: 1, 1: 2}], [(1, 2)])
        )

    mg_inc = list(
        branchings.ArborescenceIterator(MG_map, init_partition=([{0: 1, 1: 2}], []))
    )
    assert [set(t.edges(keys=True)) for t in mg_inc] == [{(1, 2, 0), (2, 0, 0)}]
    mg_exc = list(
        branchings.ArborescenceIterator(MG_map, init_partition=([], [{0: 1, 1: 2}]))
    )
    assert [set(t.edges(keys=True)) for t in mg_exc] == [{(2, 0, 0), (2, 1, 0)}]
    with pytest.raises(nx.NetworkXError):
        branchings.ArborescenceIterator(
            MG_map, init_partition=([{0: 1, 1: 2}], [(1, 2)])
        )

    # 3-element mapping on MultiDiGraph resolves (1, 2, 0), never (0, 1, 2)
    mg_inc3 = list(
        branchings.ArborescenceIterator(
            MG_map, init_partition=([{0: 1, 1: 2, 2: 0}], [])
        )
    )
    assert [set(t.edges(keys=True)) for t in mg_inc3] == [{(1, 2, 0), (2, 0, 0)}]
    mg_exc3 = list(
        branchings.ArborescenceIterator(
            MG_map, init_partition=([], [{0: 1, 1: 2, 2: 0}])
        )
    )
    assert [set(t.edges(keys=True)) for t in mg_exc3] == [{(2, 0, 0), (2, 1, 0)}]
    with pytest.raises(nx.NetworkXError):
        branchings.ArborescenceIterator(
            MG_map, init_partition=([{0: 1, 1: 2, 2: 0}], [(1, 2, 0)])
        )

    # When (0, 1) exists but (1, 2) does not, {0: 1, 1: 2} is rejected on both types
    G_no_12 = nx.DiGraph([(0, 1, {"weight": 1}), (0, 2, {"weight": 1})])
    MG_no_12 = nx.MultiDiGraph(G_no_12)
    for H in (G_no_12, MG_no_12):
        with pytest.raises(nx.NetworkXError):
            branchings.ArborescenceIterator(H, init_partition=([{0: 1, 1: 2}], []))


def test_numpy_bool_weights():
    numpy = pytest.importorskip("numpy")

    bool_adj = numpy.array(
        [
            [False, True, False],
            [False, False, True],
            [False, True, False],
        ],
        dtype=bool,
    )
    G_bool = nx.from_numpy_array(bool_adj, create_using=nx.DiGraph)
    orig_bool_w = G_bool[0][1]["weight"]
    assert isinstance(orig_bool_w, (bool, numpy.bool_))

    B_max = branchings.maximum_branching(G_bool)
    assert set(B_max.edges()) == {(0, 1), (1, 2)}
    for _, _, d in B_max.edges(data=True):
        assert type(d["weight"]) is type(orig_bool_w)
        assert d["weight"] == orig_bool_w

    assert len(branchings.minimum_branching(G_bool).edges()) == 0

    for fn in (
        branchings.minimal_branching,
        branchings.maximum_spanning_arborescence,
        branchings.minimum_spanning_arborescence,
    ):
        B = fn(G_bool)
        assert set(B.edges()) == {(0, 1), (1, 2)}
        for _, _, d in B.edges(data=True):
            assert type(d["weight"]) is type(orig_bool_w)
            assert d["weight"] == orig_bool_w

    # Mixed True/False weights with cycle contraction subtraction
    G_mixed = nx.DiGraph(
        [
            (0, 1, {"weight": numpy.bool_(True)}),
            (0, 2, {"weight": numpy.bool_(False)}),
            (1, 2, {"weight": numpy.bool_(True)}),
            (2, 1, {"weight": numpy.bool_(False)}),
        ]
    )
    B_max_m = branchings.maximum_branching(G_mixed)
    assert set(B_max_m.edges()) == {(0, 1), (1, 2)}
    assert isinstance(B_max_m[0][1]["weight"], numpy.bool_)
    assert B_max_m[0][1]["weight"] == numpy.bool_(True)

    assert set(branchings.maximum_spanning_arborescence(G_mixed).edges()) == {
        (0, 1),
        (1, 2),
    }
    assert len(branchings.minimum_branching(G_mixed).edges()) == 0

    for fn in (
        branchings.minimal_branching,
        branchings.minimum_spanning_arborescence,
    ):
        B = fn(G_mixed)
        assert set(B.edges()) == {(0, 2), (2, 1)}
        for _, _, d in B.edges(data=True):
            assert isinstance(d["weight"], numpy.bool_)
            assert d["weight"] == numpy.bool_(False)

    # Force cycle contraction arithmetic with distinct minweight and q_in
    G_cycle_bool = nx.DiGraph(
        [
            (0, 1, {"weight": numpy.bool_(True)}),
            (2, 1, {"weight": numpy.bool_(False)}),
            (1, 2, {"weight": numpy.bool_(True)}),
        ]
    )
    for fn in (
        branchings.minimal_branching,
        branchings.minimum_spanning_arborescence,
        branchings.maximum_spanning_arborescence,
        branchings.maximum_branching,
    ):
        B = fn(G_cycle_bool)
        assert set(B.edges()) == {(0, 1), (1, 2)}
        for _, _, d in B.edges(data=True):
            assert isinstance(d["weight"], numpy.bool_)
            assert d["weight"] == numpy.bool_(True)
    assert len(branchings.minimum_branching(G_cycle_bool).edges()) == 0


def test_nan_edge_weights():
    nan_cases = [
        (float("nan"), 5.0, -5.0),
        (Decimal("NaN"), Decimal("5"), Decimal("-5")),
        (Decimal("sNaN"), Decimal("5"), Decimal("-5")),
    ]
    for nan_val, pos_val, neg_val in nan_cases:
        # NaN edge inserted first before valid positive edge
        G_pos = nx.DiGraph(
            [
                (0, 1, {"weight": nan_val}),
                (2, 1, {"weight": pos_val}),
                (2, 0, {"weight": pos_val}),
            ]
        )
        for fn in (
            branchings.maximum_branching,
            branchings.minimal_branching,
            branchings.maximum_spanning_arborescence,
            branchings.minimum_spanning_arborescence,
        ):
            B = fn(G_pos)
            assert set(B.edges()) == {(2, 0), (2, 1)}
            assert B[2][1]["weight"] == pos_val

        assert len(branchings.minimum_branching(G_pos).edges()) == 0

        # NaN edge inserted first before valid negative edge
        G_neg = nx.DiGraph(
            [
                (0, 1, {"weight": nan_val}),
                (2, 1, {"weight": neg_val}),
                (2, 0, {"weight": neg_val}),
            ]
        )
        for fn in (
            branchings.minimum_branching,
            branchings.minimal_branching,
            branchings.maximum_spanning_arborescence,
            branchings.minimum_spanning_arborescence,
        ):
            B = fn(G_neg)
            assert set(B.edges()) == {(2, 0), (2, 1)}
            assert B[2][1]["weight"] == neg_val

        assert len(branchings.maximum_branching(G_neg).edges()) == 0

        # NaN edge alone
        G_alone = nx.DiGraph([(0, 1, {"weight": nan_val})])
        for fn in (
            branchings.maximum_branching,
            branchings.minimum_branching,
            branchings.minimal_branching,
        ):
            B = fn(G_alone)
            assert set(B.nodes()) == {0, 1}
            assert len(B.edges()) == 0

        for fn in (
            branchings.maximum_spanning_arborescence,
            branchings.minimum_spanning_arborescence,
        ):
            with pytest.raises(nx.NetworkXException):
                fn(G_alone)

        # INCLUDED edge with NaN weight raises ValueError
        G_inc_nan = nx.DiGraph(
            [(0, 1, {"weight": nan_val, "p": nx.EdgePartition.INCLUDED})]
        )
        with pytest.raises(ValueError, match="NaN"):
            branchings.maximum_branching(G_inc_nan, partition="p")
        with pytest.raises(ValueError, match="NaN"):
            branchings.minimum_branching(G_inc_nan, partition="p")


def test_partition_included_preserved_across_cycle_contraction():
    # DiGraph: cycle {0, 1, 2} with INCLUDED (1, 2) and competing external OPEN (3, 2).
    # For min: (3, 2) has much lower weight than (3, 0), so without excluding competing
    # edges into included targets, contraction picks (3, 2) and drops INCLUDED (1, 2).
    G_min = nx.DiGraph(
        [
            (0, 1, {"weight": 100}),
            (1, 2, {"weight": 100, "p": nx.EdgePartition.INCLUDED}),
            (2, 0, {"weight": 1}),
            (3, 2, {"weight": 1}),
            (3, 0, {"weight": 50}),
        ]
    )
    for fn in (
        branchings.minimal_branching,
        branchings.minimum_spanning_arborescence,
    ):
        B = fn(G_min, partition="p")
        assert (1, 2) in B.edges()
        assert set(B.edges()) == {(3, 0), (0, 1), (1, 2)}
        assert branchings.branching_weight(B) == 250

    # Same for max: cycle {0, 1, 2} with INCLUDED (1, 2) and high-weight competing (3, 2).
    G_max = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (1, 2, {"weight": 1, "p": nx.EdgePartition.INCLUDED}),
            (2, 0, {"weight": 100}),
            (3, 2, {"weight": 100}),
            (3, 0, {"weight": 50}),
        ]
    )
    B_max_arb = branchings.maximum_spanning_arborescence(G_max, partition="p")
    assert (1, 2) in B_max_arb.edges()
    assert set(B_max_arb.edges()) == {(3, 0), (0, 1), (1, 2)}
    assert branchings.branching_weight(B_max_arb) == 52

    B_max_br = branchings.maximum_branching(G_max, partition="p")
    assert (1, 2) in B_max_br.edges()
    assert set(B_max_br.edges()) == {(1, 2), (2, 0)}
    assert branchings.branching_weight(B_max_br) == 101

    # Max where entering contracted cycle via (3, 0) beats staying root in maximum_branching
    G_max2 = nx.DiGraph(
        [
            (0, 1, {"weight": 10}),
            (1, 2, {"weight": 10, "p": nx.EdgePartition.INCLUDED}),
            (2, 0, {"weight": 100}),
            (3, 2, {"weight": 200}),
            (3, 0, {"weight": 150}),
        ]
    )
    for fn in (
        branchings.maximum_branching,
        branchings.maximum_spanning_arborescence,
    ):
        B = fn(G_max2, partition="p")
        assert (1, 2) in B.edges()
        assert set(B.edges()) == {(3, 0), (0, 1), (1, 2)}
        assert branchings.branching_weight(B) == 170

    # MultiDiGraph with competing parallel OPEN edge on same target as INCLUDED edge
    M = nx.MultiDiGraph()
    M.add_edge(0, 1, key="c01", weight=100)
    M.add_edge(1, 2, key="inc", weight=100, p=nx.EdgePartition.INCLUDED)
    M.add_edge(1, 2, key="open_par", weight=1)
    M.add_edge(2, 0, key="c20", weight=1)
    M.add_edge(3, 2, key="ext2", weight=1)
    M.add_edge(3, 0, key="ext0", weight=50)
    B_m = branchings.minimum_spanning_arborescence(M, partition="p")
    assert set(B_m.edges(keys=True)) == {(3, 0, "ext0"), (0, 1, "c01"), (1, 2, "inc")}


def test_partition_included_nonpositive_weights_require_positive():
    # Negative and zero INCLUDED edges must be kept in maximum_branching
    G_neg = nx.DiGraph(
        [
            (0, 1, {"weight": -10, "p": nx.EdgePartition.INCLUDED}),
            (1, 2, {"weight": 0, "p": nx.EdgePartition.INCLUDED}),
            (2, 3, {"weight": 5}),
            (3, 4, {"weight": -3}),
        ]
    )
    B_max = branchings.maximum_branching(G_neg, partition="p")
    assert set(B_max.edges()) == {(0, 1), (1, 2), (2, 3)}
    assert branchings.branching_weight(B_max) == -5

    # Positive and zero INCLUDED edges must be kept in minimum_branching
    G_pos = nx.DiGraph(
        [
            (0, 1, {"weight": 10, "p": nx.EdgePartition.INCLUDED}),
            (1, 2, {"weight": 0, "p": nx.EdgePartition.INCLUDED}),
            (2, 3, {"weight": -5}),
            (3, 4, {"weight": 3}),
        ]
    )
    B_min = branchings.minimum_branching(G_pos, partition="p")
    assert set(B_min.edges()) == {(0, 1), (1, 2), (2, 3)}
    assert branchings.branching_weight(B_min) == 5

    # Negative INCLUDED edge in cycle with positive OPEN edge in maximum_branching
    G_cyc = nx.DiGraph(
        [
            (0, 1, {"weight": -100, "p": nx.EdgePartition.INCLUDED}),
            (1, 0, {"weight": 10}),
            (2, 0, {"weight": 5}),
        ]
    )
    B_cyc = branchings.maximum_branching(G_cyc, partition="p")
    assert set(B_cyc.edges()) == {(2, 0), (0, 1)}
    assert branchings.branching_weight(B_cyc) == -95

    # All-INCLUDED cycle with non-positive weights must raise NetworkXException
    G_inc_neg_cycle = nx.DiGraph(
        [
            (0, 1, {"weight": -5, "p": nx.EdgePartition.INCLUDED}),
            (1, 0, {"weight": -3, "p": nx.EdgePartition.INCLUDED}),
        ]
    )
    with pytest.raises(nx.NetworkXException):
        branchings.maximum_branching(G_inc_neg_cycle, partition="p")

    G_inc_pos_cycle = nx.DiGraph(
        [
            (0, 1, {"weight": 5, "p": nx.EdgePartition.INCLUDED}),
            (1, 0, {"weight": 3, "p": nx.EdgePartition.INCLUDED}),
        ]
    )
    with pytest.raises(nx.NetworkXException):
        branchings.minimum_branching(G_inc_pos_cycle, partition="p")

    # Non-positive INCLUDED self-loop must raise NetworkXException
    G_neg_loop = nx.DiGraph([(0, 0, {"weight": -5, "p": nx.EdgePartition.INCLUDED})])
    with pytest.raises(nx.NetworkXException):
        branchings.maximum_branching(G_neg_loop, partition="p")

    G_pos_loop = nx.DiGraph([(0, 0, {"weight": 5, "p": nx.EdgePartition.INCLUDED})])
    with pytest.raises(nx.NetworkXException):
        branchings.minimum_branching(G_pos_loop, partition="p")


def test_partition_bruteforce_oracle_fuzz():
    rng = random.Random(202601)
    statuses = (
        nx.EdgePartition.OPEN,
        nx.EdgePartition.OPEN,
        nx.EdgePartition.OPEN,
        nx.EdgePartition.INCLUDED,
        nx.EdgePartition.EXCLUDED,
    )

    def enumerate_valid_branchings(G, is_multi):
        nodes = list(G.nodes())
        all_edges = (
            list(G.edges(keys=True, data=True))
            if is_multi
            else [(u, v, None, d) for u, v, d in G.edges(data=True)]
        )
        included = [e for e in all_edges if e[3].get("p") == nx.EdgePartition.INCLUDED]
        open_edges = [e for e in all_edges if e[3].get("p") == nx.EdgePartition.OPEN]

        # Check quick infeasibility: included self-loop or >1 included per target
        seen_t = set()
        for u, v, _, _ in included:
            if u == v or v in seen_t:
                return [], []
            seen_t.add(v)

        valid_branchings = []
        valid_arbs = []
        for mask in range(1 << len(open_edges)):
            chosen = list(included)
            for idx, e in enumerate(open_edges):
                if (mask >> idx) & 1:
                    chosen.append(e)
            # Check in-degree <= 1 and acyclicity
            H = nx.MultiDiGraph() if is_multi else nx.DiGraph()
            H.add_nodes_from(nodes)
            ok = True
            targets = set()
            total_w = 0
            for u, v, k, d in chosen:
                if u == v or v in targets:
                    ok = False
                    break
                targets.add(v)
                total_w += d["weight"]
                if is_multi:
                    H.add_edge(u, v, key=k, weight=d["weight"])
                else:
                    H.add_edge(u, v, weight=d["weight"])
            if not ok or not recognition.is_branching(H):
                continue
            valid_branchings.append((len(chosen), total_w))
            if recognition.is_arborescence(H):
                valid_arbs.append((len(chosen), total_w))
        return valid_branchings, valid_arbs

    for trial in range(100):
        is_multi = trial >= 60
        n = rng.choice([3, 4])
        G = nx.MultiDiGraph() if is_multi else nx.DiGraph()
        G.add_nodes_from(range(n))
        m_target = rng.randint(2, 8 if is_multi else 7)
        for idx in range(m_target):
            u = rng.randrange(n)
            v = rng.randrange(n)
            w = rng.randint(-6, 6)
            p = rng.choice(statuses)
            if is_multi:
                G.add_edge(u, v, key=f"k{idx}", weight=w, p=p)
            else:
                if not G.has_edge(u, v):
                    G.add_edge(u, v, weight=w, p=p)

        valid_br, valid_arb = enumerate_valid_branchings(G, is_multi)
        included_set = (
            {
                (u, v, k)
                for u, v, k, d in G.edges(keys=True, data=True)
                if d.get("p") == nx.EdgePartition.INCLUDED
            }
            if is_multi
            else {
                (u, v)
                for u, v, d in G.edges(data=True)
                if d.get("p") == nx.EdgePartition.INCLUDED
            }
        )
        excluded_set = (
            {
                (u, v, k)
                for u, v, k, d in G.edges(keys=True, data=True)
                if d.get("p") == nx.EdgePartition.EXCLUDED
            }
            if is_multi
            else {
                (u, v)
                for u, v, d in G.edges(data=True)
                if d.get("p") == nx.EdgePartition.EXCLUDED
            }
        )

        def check_result(B, expected_weight, *, require_arb=False, expected_edges=None):
            assert recognition.is_branching(B)
            if require_arb:
                assert recognition.is_arborescence(B)
            b_edges = set(B.edges(keys=True)) if is_multi else set(B.edges())
            assert included_set <= b_edges
            assert b_edges.isdisjoint(excluded_set)
            assert branchings.branching_weight(B) == expected_weight
            if expected_edges is not None:
                assert B.number_of_edges() == expected_edges

        # 1. maximum_branching
        if not valid_br:
            with pytest.raises(nx.NetworkXException):
                branchings.maximum_branching(G, partition="p")
        else:
            opt = max(w for _, w in valid_br)
            check_result(branchings.maximum_branching(G, partition="p"), opt)

        # 2. minimum_branching
        if not valid_br:
            with pytest.raises(nx.NetworkXException):
                branchings.minimum_branching(G, partition="p")
        else:
            opt = min(w for _, w in valid_br)
            check_result(branchings.minimum_branching(G, partition="p"), opt)

        # 3. minimal_branching (max edge count, then min weight)
        if not valid_br:
            with pytest.raises(nx.NetworkXException):
                branchings.minimal_branching(G, partition="p")
        else:
            max_m = max(m for m, _ in valid_br)
            opt = min(w for m, w in valid_br if m == max_m)
            check_result(
                branchings.minimal_branching(G, partition="p"),
                opt,
                expected_edges=max_m,
            )

        # 4. maximum_spanning_arborescence
        if not valid_arb:
            with pytest.raises(nx.NetworkXException):
                branchings.maximum_spanning_arborescence(G, partition="p")
        else:
            opt = max(w for _, w in valid_arb)
            check_result(
                branchings.maximum_spanning_arborescence(G, partition="p"),
                opt,
                require_arb=True,
            )

        # 5. minimum_spanning_arborescence
        if not valid_arb:
            with pytest.raises(nx.NetworkXException):
                branchings.minimum_spanning_arborescence(G, partition="p")
        else:
            opt = min(w for _, w in valid_arb)
            check_result(
                branchings.minimum_spanning_arborescence(G, partition="p"),
                opt,
                require_arb=True,
            )


def test_narrow_numpy_float_contraction():
    # Narrow NumPy floating dtypes (float16, float32) must not overflow in cycle
    # contraction and must preserve original scalar dtype on returned edges.
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for dtype, big, med, low in [
            (np.float16, 40000.0, 30000.0, -55000.0),
            (np.float32, 2e38, 1.5e38, -3e38),
        ]:
            G = nx.DiGraph(
                [
                    (1, 2, {"weight": dtype(big)}),
                    (2, 1, {"weight": dtype(-big)}),
                    (0, 2, {"weight": dtype(med)}),
                    (0, 1, {"weight": dtype(low)}),
                ]
            )
            B_max = branchings.maximum_spanning_arborescence(G)
            assert set(B_max.edges()) == {(0, 2), (2, 1)}
            for _, _, d in B_max.edges(data=True):
                assert type(d["weight"]) is dtype

            # Negated weights for minimum_spanning_arborescence
            G_neg = nx.DiGraph(
                [
                    (1, 2, {"weight": dtype(-big)}),
                    (2, 1, {"weight": dtype(big)}),
                    (0, 2, {"weight": dtype(-med)}),
                    (0, 1, {"weight": dtype(-low)}),
                ]
            )
            B_min = branchings.minimum_spanning_arborescence(G_neg)
            assert set(B_min.edges()) == {(0, 2), (2, 1)}
            for _, _, d in B_min.edges(data=True):
                assert type(d["weight"]) is dtype


def test_extreme_float64_and_exact_decimal_fraction_contraction():
    # 1. Extreme float64: case w >= minweight where w + (minweight - q_in) overflows
    G_f64_a = nx.DiGraph(
        [
            (1, 2, {"weight": 1e308}),
            (2, 1, {"weight": -1e308}),
            (0, 2, {"weight": 0.9e308}),
            (0, 1, {"weight": -1.5e308}),
        ]
    )
    B_a = branchings.maximum_spanning_arborescence(G_f64_a)
    assert set(B_a.edges()) == {(0, 2), (2, 1)}

    G_f64_a_min = nx.DiGraph(
        [
            (1, 2, {"weight": -1e308}),
            (2, 1, {"weight": 1e308}),
            (0, 2, {"weight": -0.9e308}),
            (0, 1, {"weight": 1.5e308}),
        ]
    )
    B_a_min = branchings.minimum_spanning_arborescence(G_f64_a_min)
    assert set(B_a_min.edges()) == {(0, 2), (2, 1)}

    # 2. Extreme float64: symmetric case w < minweight where (w - q_in) + minweight overflows
    G_f64_b = nx.DiGraph(
        [
            (1, 2, {"weight": 1e308}),
            (2, 1, {"weight": 0.5e308}),
            (0, 2, {"weight": -1e308}),
            (0, 1, {"weight": -1.7e308}),
        ]
    )
    B_b = branchings.maximum_spanning_arborescence(G_f64_b)
    assert set(B_b.edges()) == {(0, 2), (2, 1)}

    # 3. Exact Decimal under FloatOperation trap & exact Fraction with cycle contraction
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        G_dec = nx.DiGraph(
            [
                (1, 2, {"weight": Decimal("10.5")}),
                (2, 1, {"weight": Decimal("2.25")}),
                (0, 2, {"weight": Decimal("9.5")}),
                (0, 1, {"weight": Decimal("1.0")}),
            ]
        )
        B_dec_max = branchings.maximum_spanning_arborescence(G_dec)
        assert set(B_dec_max.edges()) == {(0, 2), (2, 1)}
        assert branchings.branching_weight(B_dec_max) == Decimal("11.75")
        assert isinstance(branchings.branching_weight(B_dec_max), Decimal)

        B_dec_min = branchings.minimum_spanning_arborescence(G_dec)
        assert set(B_dec_min.edges()) == {(0, 1), (0, 2)}
        assert branchings.branching_weight(B_dec_min) == Decimal("10.5")

        arbs_dec = list(branchings.ArborescenceIterator(G_dec, minimum=True))
        assert [branchings.branching_weight(t) for t in arbs_dec] == [
            Decimal("10.5"),
            Decimal("11.5"),
            Decimal("11.75"),
        ]

    G_frac = nx.DiGraph(
        [
            (1, 2, {"weight": Fraction(10, 3)}),
            (2, 1, {"weight": Fraction(1, 3)}),
            (0, 2, {"weight": Fraction(9, 3)}),
            (0, 1, {"weight": Fraction(1, 6)}),
        ]
    )
    B_frac = branchings.maximum_spanning_arborescence(G_frac)
    assert set(B_frac.edges()) == {(0, 1), (1, 2)}
    assert branchings.branching_weight(B_frac) == Fraction(7, 2)
    assert isinstance(branchings.branching_weight(B_frac), Fraction)

    B_frac_min = branchings.minimum_spanning_arborescence(G_frac)
    assert set(B_frac_min.edges()) == {(0, 1), (0, 2)}
    assert branchings.branching_weight(B_frac_min) == Fraction(19, 6)
    assert isinstance(branchings.branching_weight(B_frac_min), Fraction)


def test_branching_weight_numpy_dtypes():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # uint8 sum overflow (200 + 200 == 400, not 144)
        G_u8 = nx.DiGraph(
            [
                (0, 1, {"weight": np.uint8(200)}),
                (1, 2, {"weight": np.uint8(200)}),
            ]
        )
        w_u8 = branchings.branching_weight(G_u8)
        assert w_u8 == 400
        assert type(w_u8) is int

        # int8 sum overflow (-128 + -128 == -256)
        G_i8 = nx.DiGraph(
            [
                (0, 1, {"weight": np.int8(-128)}),
                (1, 2, {"weight": np.int8(-128)}),
            ]
        )
        w_i8 = branchings.branching_weight(G_i8)
        assert w_i8 == -256
        assert type(w_i8) is int

        # float16 sum overflow (49152 + 49152 == 98304.0, not inf)
        G_f16 = nx.DiGraph(
            [
                (0, 1, {"weight": np.float16(49152)}),
                (1, 2, {"weight": np.float16(49152)}),
            ]
        )
        w_f16 = branchings.branching_weight(G_f16)
        assert w_f16 == 98304.0
        assert type(w_f16) is float

        # bool_ sum returns Python int 2
        G_b = nx.DiGraph(
            [
                (0, 1, {"weight": np.bool_(True)}),
                (1, 2, {"weight": np.bool_(True)}),
            ]
        )
        w_b = branchings.branching_weight(G_b)
        assert w_b == 2
        assert type(w_b) is int

        # default scalar of narrow NumPy dtype
        G_def = nx.DiGraph([(0, 1), (1, 2)])
        assert branchings.branching_weight(G_def, default=np.uint8(200)) == 400


def test_arborescence_iterator_numpy_dtypes():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # ArborescenceIterator on uint8 graph with arborescence weights 200, 250, 400
        # Spanning arborescences from root 0:
        #   {(0, 1), (0, 2)}: 200 + 0 = 200
        #   {(0, 2), (2, 1)}: 0 + 250 = 250
        #   {(0, 1), (1, 2)}: 200 + 200 = 400 (wraps to 144 in uint8!)
        G_iter_u8 = nx.DiGraph(
            [
                (0, 1, {"weight": np.uint8(200)}),
                (0, 2, {"weight": np.uint8(0)}),
                (1, 2, {"weight": np.uint8(200)}),
                (2, 1, {"weight": np.uint8(250)}),
            ]
        )
        min_arbs = list(branchings.ArborescenceIterator(G_iter_u8, minimum=True))
        assert [branchings.branching_weight(t) for t in min_arbs] == [200, 250, 400]

        max_arbs = list(branchings.ArborescenceIterator(G_iter_u8, minimum=False))
        assert [branchings.branching_weight(t) for t in max_arbs] == [400, 250, 200]

        # ArborescenceIterator on int8(-128) (negation in minimum=False must not overflow)
        G_iter_i8 = nx.DiGraph([(0, 1, {"weight": np.int8(-128)})])
        assert [
            branchings.branching_weight(t)
            for t in branchings.ArborescenceIterator(G_iter_i8, minimum=True)
        ] == [-128]
        assert [
            branchings.branching_weight(t)
            for t in branchings.ArborescenceIterator(G_iter_i8, minimum=False)
        ] == [-128]

        # ArborescenceIterator on float16(49152) + float16(49152)
        G_iter_f16 = nx.DiGraph(
            [
                (0, 1, {"weight": np.float16(49152)}),
                (0, 2, {"weight": np.float16(16384)}),
                (1, 2, {"weight": np.float16(49152)}),
            ]
        )
        assert [
            branchings.branching_weight(t)
            for t in branchings.ArborescenceIterator(G_iter_f16, minimum=True)
        ] == [65536.0, 98304.0]
        assert [
            branchings.branching_weight(t)
            for t in branchings.ArborescenceIterator(G_iter_f16, minimum=False)
        ] == [98304.0, 65536.0]


def test_branching_weight_attr_none():
    # branching_weight with attr=None ignores {None: 99} and default=5
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=10)
    G[0][1][None] = 99
    G.add_edge(1, 2, weight=20)
    assert branchings.branching_weight(G, attr=None) == 2
    assert branchings.branching_weight(G, attr=None, default=5) == 2

    M = nx.MultiDiGraph()
    M.add_edge(0, 1, key="a")
    M[0][1]["a"][None] = 99
    M.add_edge(0, 1, key="b", weight=10)
    M.add_edge(1, 2, key="c")
    assert branchings.branching_weight(M, attr=None) == 3
    assert branchings.branching_weight(M, attr=None, default=7) == 3


def test_greedy_branching_attr_none():
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=10)
    G[0][1][None] = 99
    G.add_edge(1, 2, weight=20)

    M = nx.MultiDiGraph()
    M.add_edge(0, 1, key="a")
    M[0][1]["a"][None] = 99
    M.add_edge(0, 1, key="b", weight=10)
    M.add_edge(1, 2, key="c")

    # greedy_branching with attr=None must not inject random edge attribute keys
    for graph in (G, M):
        for kind in ("max", "min"):
            B = branchings.greedy_branching(
                graph, attr=None, default=5, kind=kind, seed=42
            )
            assert recognition.is_branching(B)
            assert B.number_of_edges() == 2
            assert all(d == {} for _, _, d in B.edges(data=True))
            assert branchings.branching_weight(B, attr=None) == 2


def test_edmonds_preserve_attrs_reserved_kwarg_names():
    reserved = {
        "key": "edge-id",
        "u": "src-meta",
        "v": "dst-meta",
        "G": "graph-meta",
        "edge_index": "idx-meta",
        "u_for_edge": "u-for",
        "v_for_edge": "v-for",
    }

    # DiGraph with cycle contraction so edmonds_add_edge runs in Step 0 and Step I2
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=1)
    G.add_edge(1, 2, weight=10)
    G.add_edge(2, 1, weight=5)
    G.add_edge(0, 2, weight=2)
    for u, v, d in G.edges(data=True):
        d.update(reserved)

    for fn in (
        branchings.maximum_branching,
        branchings.minimum_branching,
        branchings.minimal_branching,
        branchings.maximum_spanning_arborescence,
        branchings.minimum_spanning_arborescence,
    ):
        B = fn(G, preserve_attrs=True)
        for _, _, d in B.edges(data=True):
            for k, val in reserved.items():
                assert d[k] == val
        B_no = fn(G, preserve_attrs=False)
        for _, _, d in B_no.edges(data=True):
            assert set(d) == {"weight"}

    # ArborescenceIterator always sets preserve_attrs=True
    for minimum in (True, False):
        arbs = list(branchings.ArborescenceIterator(G, minimum=minimum))
        assert len(arbs) == 3
        for arb in arbs:
            assert recognition.is_arborescence(arb)
            for _, _, d in arb.edges(data=True):
                for k, val in reserved.items():
                    assert d[k] == val

    # MultiDiGraph with custom string keys and reserved attrs
    M = nx.MultiDiGraph()
    M.add_edge(0, 1, key="e01", weight=1)
    M.add_edge(0, 1, key="e01_alt", weight=4)
    M.add_edge(1, 2, key="e12", weight=2)
    M.add_edge(2, 1, key="e21", weight=3)
    for _, _, _, d in M.edges(keys=True, data=True):
        d.update(reserved)

    B_m = branchings.minimum_spanning_arborescence(M, preserve_attrs=True)
    assert set(B_m.edges(keys=True)) == {(0, 1, "e01"), (1, 2, "e12")}
    for _, _, _, d in B_m.edges(keys=True, data=True):
        for k, val in reserved.items():
            assert d[k] == val

    arbs_m = list(branchings.ArborescenceIterator(M, minimum=True))
    assert len(arbs_m) == 2
    for arb in arbs_m:
        for _, _, _, d in arb.edges(keys=True, data=True):
            for k, val in reserved.items():
                assert d[k] == val

    # Undirected Graph, MultiGraph, and GraphView
    U = nx.Graph([(0, 1, {"weight": 5}), (1, 2, {"weight": 6})])
    for _, _, d in U.edges(data=True):
        d.update(reserved)
    B_u = branchings.maximum_branching(U, preserve_attrs=True)
    for _, _, d in B_u.edges(data=True):
        for k, val in reserved.items():
            assert d[k] == val

    MU = nx.MultiGraph()
    MU.add_edge(0, 1, key="k0", weight=5)
    MU.add_edge(1, 2, key="k1", weight=6)
    for _, _, _, d in MU.edges(keys=True, data=True):
        d.update(reserved)
    B_mu = branchings.maximum_branching(MU, preserve_attrs=True)
    for _, _, _, d in B_mu.edges(keys=True, data=True):
        for k, val in reserved.items():
            assert d[k] == val

    G_view = G.subgraph([0, 1, 2])
    B_view = branchings.minimum_spanning_arborescence(G_view, preserve_attrs=True)
    for _, _, d in B_view.edges(data=True):
        for k, val in reserved.items():
            assert d[k] == val

    # greedy_branching with reserved attr names
    G_kw = nx.DiGraph([(0, 1, {"u_for_edge": 3, "key": 2})])
    B_g1 = branchings.greedy_branching(G_kw, attr="u_for_edge")
    assert B_g1[0][1]["u_for_edge"] == 3
    B_g2 = branchings.greedy_branching(G_kw, attr="key")
    assert B_g2[0][1]["key"] == 2


def test_edmonds_and_arborescence_iterator_attr_none():
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=10, color="red")
    G[0][1][None] = 99
    G.add_edge(1, 2, weight=20, color="blue")
    G.add_edge(0, 2, weight=100, color="green")
    G.add_edge(2, 2, weight=50)  # self-loop

    for fn in (
        branchings.maximum_branching,
        branchings.minimal_branching,
        branchings.maximum_spanning_arborescence,
        branchings.minimum_spanning_arborescence,
    ):
        B = fn(G, attr=None, default=5, preserve_attrs=False)
        assert recognition.is_branching(B)
        assert B.number_of_edges() == 2
        assert all(d == {} for _, _, d in B.edges(data=True))

        B_p = fn(G, attr=None, default=5, preserve_attrs=True)
        assert recognition.is_branching(B_p)
        assert B_p.number_of_edges() == 2
        for _, _, d in B_p.edges(data=True):
            assert None not in d
            assert "color" in d

    # minimum_branching requires negative weights; with attr=None all weights are 1 > 0
    B_min = branchings.minimum_branching(G, attr=None, default=-5)
    assert B_min.number_of_edges() == 0

    # Disconnected graph with attr=None
    G_disc = nx.DiGraph([(0, 1), (2, 3)])
    B_disc = branchings.maximum_branching(G_disc, attr=None)
    assert set(B_disc.edges()) == {(0, 1), (2, 3)}
    assert all(d == {} for _, _, d in B_disc.edges(data=True))

    # ArborescenceIterator with weight=None on DiGraph and MultiDiGraph
    G_chain = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    G_chain[0][1][None] = 99
    for minimum in (True, False):
        arbs = list(
            branchings.ArborescenceIterator(G_chain, weight=None, minimum=minimum)
        )
        assert len(arbs) == 2
        for arb in arbs:
            assert recognition.is_arborescence(arb)
            assert all(None not in d for _, _, d in arb.edges(data=True))

    M = nx.MultiDiGraph()
    M.add_edge(0, 1, key="a", label="x")
    M[0][1]["a"][None] = 99
    M.add_edge(0, 1, key="b", label="y")
    M.add_edge(1, 2, key="c", label="z")
    B_m = branchings.minimum_spanning_arborescence(M, attr=None, preserve_attrs=True)
    assert recognition.is_arborescence(B_m)
    for _, _, _, d in B_m.edges(keys=True, data=True):
        assert None not in d
        assert "label" in d
    arbs_m = list(branchings.ArborescenceIterator(M, weight=None))
    assert len(arbs_m) == 2


def test_edmonds_contraction_overflow_and_absorption():
    def exact_weight(G, attr="weight"):
        return sum(
            (Fraction(d[attr]) for _, _, d in G.edges(data=True)),
            Fraction(0),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Float64 overflow in cycle contraction
        G_ovf = nx.DiGraph(
            [
                (0, 2, {"weight": -1e308}),
                (0, 1, {"weight": -1e308}),
                (1, 2, {"weight": 9e307}),
                (2, 3, {"weight": -1e308}),
                (3, 1, {"weight": 8e307}),
            ]
        )
        B_ovf = branchings.maximum_spanning_arborescence(G_ovf)
        assert set(B_ovf.edges()) == {(0, 1), (1, 2), (2, 3)}
        assert exact_weight(B_ovf) == Fraction(-1e308) + Fraction(9e307) + Fraction(
            -1e308
        )

        # Negated weights for minimum_spanning_arborescence and minimal_branching
        G_ovf_min = nx.DiGraph(
            [(u, v, {"weight": -d["weight"]}) for u, v, d in G_ovf.edges(data=True)]
        )
        for fn in (
            branchings.minimum_spanning_arborescence,
            branchings.minimal_branching,
        ):
            B_min = fn(G_ovf_min)
            assert set(B_min.edges()) == {(0, 1), (1, 2), (2, 3)}

        # ArborescenceIterator ordering under float64 overflow
        ovf_max_arbs = list(branchings.ArborescenceIterator(G_ovf, minimum=False))
        ovf_max_weights = [exact_weight(t) for t in ovf_max_arbs]
        assert ovf_max_weights == sorted(ovf_max_weights, reverse=True)
        assert set(ovf_max_arbs[0].edges()) == {(0, 1), (1, 2), (2, 3)}

        # 2. Float64 absorption in cycle contraction + ArborescenceIterator
        G_abs = nx.DiGraph(
            [
                (0, 2, {"weight": 0.0}),
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1e16}),
                (2, 3, {"weight": 1.0}),
                (3, 1, {"weight": 1e16}),
            ]
        )
        B_abs = branchings.maximum_spanning_arborescence(G_abs)
        assert set(B_abs.edges()) == {(0, 1), (1, 2), (2, 3)}
        assert exact_weight(B_abs) == Fraction(10**16) + 2

        B_abs_br = branchings.maximum_branching(G_abs)
        assert set(B_abs_br.edges()) == {(1, 2), (3, 1)}
        assert exact_weight(B_abs_br) == Fraction(2 * 10**16)

        # maximum_branching where entering contracted cycle beats dropping min edge:
        # Cycle 1->2 (1e16), 2->3 (1e16 - 4), 3->1 (1e16); in float64 6.0 - 1e16 == -1e16
        G_abs_br = nx.DiGraph(
            [
                (0, 2, {"weight": 5.0}),
                (0, 1, {"weight": 6.0}),
                (1, 2, {"weight": 1e16}),
                (2, 3, {"weight": 1e16 - 4.0}),
                (3, 1, {"weight": 1e16}),
            ]
        )
        B_abs_br2 = branchings.maximum_branching(G_abs_br)
        assert set(B_abs_br2.edges()) == {(0, 1), (1, 2), (2, 3)}
        assert exact_weight(B_abs_br2) == Fraction(2 * 10**16) + 2

        arbs_max = list(branchings.ArborescenceIterator(G_abs, minimum=False))
        assert [exact_weight(t) for t in arbs_max] == [
            Fraction(10**16) + 2,
            Fraction(10**16) + 1,
            Fraction(2),
        ]
        arbs_min = list(branchings.ArborescenceIterator(G_abs, minimum=True))
        assert [exact_weight(t) for t in arbs_min] == [
            Fraction(2),
            Fraction(10**16) + 1,
            Fraction(10**16) + 2,
        ]

        # MultiDiGraph with absorption, self-loop, NaN, and graph view
        M_abs = nx.MultiDiGraph()
        M_abs.add_edge(0, 2, key="a", weight=0.0)
        M_abs.add_edge(0, 1, key="b", weight=1.0)
        M_abs.add_edge(0, 1, key="nan_edge", weight=float("nan"))
        M_abs.add_edge(1, 2, key="c", weight=1e16)
        M_abs.add_edge(2, 3, key="d", weight=1.0)
        M_abs.add_edge(3, 1, key="e", weight=1e16)
        M_abs.add_edge(1, 1, key="loop", weight=1e16)
        B_m_abs = branchings.maximum_spanning_arborescence(M_abs)
        assert set(B_m_abs.edges(keys=True)) == {
            (0, 1, "b"),
            (1, 2, "c"),
            (2, 3, "d"),
        }

        # Mixed huge int + float and float + Fraction
        G_mix_int = nx.DiGraph(
            [
                (0, 2, {"weight": 0.0}),
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 10**400}),
                (2, 3, {"weight": 1.0}),
                (3, 1, {"weight": 10**400}),
            ]
        )
        B_mix_int = branchings.maximum_spanning_arborescence(G_mix_int)
        assert set(B_mix_int.edges()) == {(0, 1), (1, 2), (2, 3)}
        assert type(B_mix_int[1][2]["weight"]) is int
        assert type(B_mix_int[0][1]["weight"]) is float

        G_mix_frac = nx.DiGraph(
            [
                (0, 2, {"weight": 0.0}),
                (0, 1, {"weight": Fraction(1, 2)}),
                (1, 2, {"weight": 1e16}),
                (2, 3, {"weight": 1.0}),
                (3, 1, {"weight": 1e16}),
            ]
        )
        B_mix_frac = branchings.maximum_spanning_arborescence(G_mix_frac)
        assert set(B_mix_frac.edges()) == {(0, 1), (1, 2), (2, 3)}
        assert isinstance(B_mix_frac[0][1]["weight"], Fraction)

        # Extreme float64 mixed with +inf
        G_ovf_inf = G_ovf.copy()
        G_ovf_inf.add_edge(3, 4, weight=math.inf)
        B_ovf_inf = branchings.maximum_spanning_arborescence(G_ovf_inf)
        assert set(B_ovf_inf.edges()) == {(0, 1), (1, 2), (2, 3), (3, 4)}
        assert B_ovf_inf[3][4]["weight"] == math.inf

    # 3. Decimal absorption under FloatOperation trap (normal & extreme exponent)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        G_dec = nx.DiGraph(
            [
                (0, 2, {"weight": Decimal("0")}),
                (0, 1, {"weight": Decimal("1")}),
                (1, 2, {"weight": Decimal("1e30")}),
                (2, 3, {"weight": Decimal("1")}),
                (3, 1, {"weight": Decimal("1e30")}),
            ]
        )
        B_dec = branchings.maximum_spanning_arborescence(G_dec)
        assert set(B_dec.edges()) == {(0, 1), (1, 2), (2, 3)}
        assert isinstance(B_dec[1][2]["weight"], Decimal)

        arbs_dec_max = list(branchings.ArborescenceIterator(G_dec, minimum=False))
        assert [exact_weight(t) for t in arbs_dec_max] == [
            Fraction(10**30) + 2,
            Fraction(10**30) + 1,
            Fraction(2),
        ]

        # Extreme Decimal exponent (>1000) widens localcontext without OOM
        G_dec_huge = nx.DiGraph(
            [
                (0, 2, {"weight": Decimal("0")}),
                (0, 1, {"weight": Decimal("1")}),
                (1, 2, {"weight": Decimal("1e5000")}),
                (2, 3, {"weight": Decimal("1")}),
                (3, 1, {"weight": Decimal("1e5000")}),
            ]
        )
        B_dec_huge = branchings.maximum_spanning_arborescence(G_dec_huge)
        assert set(B_dec_huge.edges()) == {(0, 1), (1, 2), (2, 3)}
        arbs_dec_huge = list(branchings.ArborescenceIterator(G_dec_huge, minimum=False))
        assert [set(t.edges()) for t in arbs_dec_huge] == [
            {(0, 1), (1, 2), (2, 3)},
            {(0, 2), (2, 3), (3, 1)},
            {(0, 1), (0, 2), (2, 3)},
        ]


def test_edmonds_decimal_min_copy_negate_precision_and_exponent_bounds():
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # >28-digit Decimal weights in kind="min" must not round before precision planning
        G_prec = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1000000000000000000000000000002")}),
                (0, 2, {"weight": Decimal("1000000000000000000000000000001")}),
                (1, 2, {"weight": Decimal("1000000000000000000000000000002")}),
                (2, 1, {"weight": Decimal("1000000000000000000000000000001")}),
            ]
        )
        for fn in (
            branchings.minimum_spanning_arborescence,
            branchings.minimal_branching,
        ):
            B_prec = fn(G_prec)
            assert set(B_prec.edges()) == {(0, 2), (2, 1)}
        arbs_prec = list(branchings.ArborescenceIterator(G_prec, minimum=True))
        assert [set(t.edges()) for t in arbs_prec] == [
            {(0, 2), (2, 1)},
            {(0, 1), (0, 2)},
            {(0, 1), (1, 2)},
        ]

        # Decimal exponent > default Emax (999999) in kind="min" must not raise Overflow
        G_emax = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("2e1000005")}),
                (0, 2, {"weight": Decimal("1e1000005")}),
                (1, 2, {"weight": Decimal("2e1000005")}),
                (2, 1, {"weight": Decimal("1e1000005")}),
            ]
        )
        for fn in (
            branchings.minimum_spanning_arborescence,
            branchings.minimal_branching,
        ):
            B_emax = fn(G_emax)
            assert set(B_emax.edges()) == {(0, 2), (2, 1)}
        arbs_emax = list(branchings.ArborescenceIterator(G_emax, minimum=True))
        assert [set(t.edges()) for t in arbs_emax] == [
            {(0, 2), (2, 1)},
            {(0, 1), (0, 2)},
            {(0, 1), (1, 2)},
        ]

        # Decimal exponent < default Emin (-999999) in kind="min" must not underflow to 0
        G_emin = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("2e-1000050")}),
                (0, 2, {"weight": Decimal("1e-1000050")}),
                (1, 2, {"weight": Decimal("2e-1000050")}),
                (2, 1, {"weight": Decimal("1e-1000050")}),
            ]
        )
        for fn in (
            branchings.minimum_spanning_arborescence,
            branchings.minimal_branching,
        ):
            B_emin = fn(G_emin)
            assert set(B_emin.edges()) == {(0, 2), (2, 1)}
        arbs_emin = list(branchings.ArborescenceIterator(G_emin, minimum=True))
        assert [set(t.edges()) for t in arbs_emin] == [
            {(0, 2), (2, 1)},
            {(0, 1), (0, 2)},
            {(0, 1), (1, 2)},
        ]


def test_edmonds_and_arborescence_iterator_infinite_with_finite_weights():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # float("inf") cycle + finite incoming weights: inf + 210 beats inf + 110
        G_max_inf = nx.DiGraph(
            [
                (1, 2, {"weight": math.inf}),
                (2, 3, {"weight": math.inf}),
                (3, 1, {"weight": 10.0}),
                (0, 2, {"weight": 100.0}),
                (0, 3, {"weight": 200.0}),
            ]
        )
        B_max = branchings.maximum_spanning_arborescence(G_max_inf)
        assert set(B_max.edges()) == {(0, 3), (3, 1), (1, 2)}
        assert set(branchings.maximum_branching(G_max_inf).edges()) == {(1, 2), (2, 3)}

        arbs_max = list(branchings.ArborescenceIterator(G_max_inf, minimum=False))
        assert [set(t.edges()) for t in arbs_max] == [
            {(0, 3), (3, 1), (1, 2)},
            {(0, 2), (2, 3), (3, 1)},
            {(0, 2), (0, 3), (3, 1)},
        ]
        arbs_min = list(branchings.ArborescenceIterator(G_max_inf, minimum=True))
        assert [set(t.edges()) for t in arbs_min] == [
            {(0, 2), (0, 3), (3, 1)},
            {(0, 2), (2, 3), (3, 1)},
            {(0, 3), (3, 1), (1, 2)},
        ]

        # minimum_spanning_arborescence with float("inf"): inf + 1 beats inf + 5
        G_min_inf = nx.DiGraph(
            [
                (1, 2, {"weight": 1.0}),
                (2, 1, {"weight": math.inf}),
                (0, 2, {"weight": 5.0}),
                (0, 1, {"weight": math.inf}),
            ]
        )
        B_min = branchings.minimum_spanning_arborescence(G_min_inf)
        assert set(B_min.edges()) == {(0, 1), (1, 2)}
        arbs_min_inf = list(branchings.ArborescenceIterator(G_min_inf, minimum=True))
        assert set(arbs_min_inf[0].edges()) == {(0, 1), (1, 2)}
        assert len(arbs_min_inf) == 3

    # Same with Decimal("Infinity") + finite Decimal under FloatOperation trap
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        G_dec_max_inf = nx.DiGraph(
            [
                (1, 2, {"weight": Decimal("Infinity")}),
                (2, 3, {"weight": Decimal("Infinity")}),
                (3, 1, {"weight": Decimal("10")}),
                (0, 2, {"weight": Decimal("100")}),
                (0, 3, {"weight": Decimal("200")}),
            ]
        )
        B_dec_max = branchings.maximum_spanning_arborescence(G_dec_max_inf)
        assert set(B_dec_max.edges()) == {(0, 3), (3, 1), (1, 2)}
        arbs_dec_max = list(
            branchings.ArborescenceIterator(G_dec_max_inf, minimum=False)
        )
        assert [set(t.edges()) for t in arbs_dec_max] == [
            {(0, 3), (3, 1), (1, 2)},
            {(0, 2), (2, 3), (3, 1)},
            {(0, 2), (0, 3), (3, 1)},
        ]

        G_dec_min_inf = nx.DiGraph(
            [
                (1, 2, {"weight": Decimal("1")}),
                (2, 1, {"weight": Decimal("Infinity")}),
                (0, 2, {"weight": Decimal("5")}),
                (0, 1, {"weight": Decimal("Infinity")}),
            ]
        )
        B_dec_min = branchings.minimum_spanning_arborescence(G_dec_min_inf)
        assert set(B_dec_min.edges()) == {(0, 1), (1, 2)}
        arbs_dec_min = list(
            branchings.ArborescenceIterator(G_dec_min_inf, minimum=True)
        )
        assert set(arbs_dec_min[0].edges()) == {(0, 1), (1, 2)}

        # Extreme Decimal exponent (>1000) mixed with Decimal("Infinity")
        G_dec_huge_inf = nx.DiGraph(
            [
                (1, 2, {"weight": Decimal("Infinity")}),
                (2, 3, {"weight": Decimal("Infinity")}),
                (3, 1, {"weight": Decimal("1e5000")}),
                (0, 2, {"weight": Decimal("2e5000")}),
                (0, 3, {"weight": Decimal("3e5000")}),
            ]
        )
        B_dec_huge_inf = branchings.maximum_spanning_arborescence(G_dec_huge_inf)
        assert set(B_dec_huge_inf.edges()) == {(0, 3), (3, 1), (1, 2)}
        arbs_dec_huge_inf = list(
            branchings.ArborescenceIterator(G_dec_huge_inf, minimum=False)
        )
        assert [set(t.edges()) for t in arbs_dec_huge_inf] == [
            {(0, 3), (3, 1), (1, 2)},
            {(0, 2), (2, 3), (3, 1)},
            {(0, 2), (0, 3), (3, 1)},
        ]


def test_edmonds_and_iterator_mixed_decimal_float_and_huge_int():
    # Mixed Decimal + float with cycle contraction under FloatOperation trap
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # Cycle (1 -> 2, 2 -> 1) contracts in both min and max arborescence
        G_mix = nx.DiGraph(
            [
                (0, 1, {"weight": 10.0}),
                (0, 2, {"weight": Decimal("5.0")}),
                (1, 2, {"weight": Decimal("1.5")}),
                (2, 1, {"weight": 2.0}),
            ]
        )
        B_min = branchings.minimum_spanning_arborescence(G_mix)
        assert set(B_min.edges()) == {(0, 2), (2, 1)}
        assert isinstance(B_min[0][2]["weight"], Decimal)
        assert isinstance(B_min[2][1]["weight"], float)
        assert branchings.branching_weight(B_min) == Decimal("7.0")

        B_minimal = branchings.minimal_branching(G_mix)
        assert set(B_minimal.edges()) == {(0, 2), (2, 1)}

        B_max = branchings.maximum_spanning_arborescence(G_mix)
        assert set(B_max.edges()) == {(0, 1), (0, 2)}

        B_max_br = branchings.maximum_branching(G_mix)
        assert set(B_max_br.edges()) == {(0, 1), (0, 2)}

        arbs_min = list(branchings.ArborescenceIterator(G_mix, minimum=True))
        assert [set(t.edges()) for t in arbs_min] == [
            {(0, 2), (2, 1)},
            {(0, 1), (1, 2)},
            {(0, 1), (0, 2)},
        ]
        arbs_max = list(branchings.ArborescenceIterator(G_mix, minimum=False))
        assert [set(t.edges()) for t in arbs_max] == [
            {(0, 1), (0, 2)},
            {(0, 1), (1, 2)},
            {(0, 2), (2, 1)},
        ]

        # Exact binary vs decimal discrimination: 0.1 (float) > Decimal("0.1")
        G_exact = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("10")}),
                (0, 2, {"weight": 10.0}),
                (1, 2, {"weight": Decimal("0.1")}),
                (2, 1, {"weight": 0.1}),
            ]
        )
        B_ex_min = branchings.minimum_spanning_arborescence(G_exact)
        assert set(B_ex_min.edges()) == {(0, 1), (1, 2)}

        # Mixed Decimal("1e500") + float (exact Fraction path)
        G_dec500 = nx.DiGraph(
            [
                (0, 2, {"weight": 0.0}),
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": Decimal("1e500")}),
                (2, 3, {"weight": 1.0}),
                (3, 1, {"weight": Decimal("1e500")}),
            ]
        )
        B_dec500 = branchings.maximum_spanning_arborescence(G_dec500)
        assert set(B_dec500.edges()) == {(0, 1), (1, 2), (2, 3)}

        # Mixed Decimal("1e5000") + float (widened dec_localctx path)
        G_dec5000 = nx.DiGraph(
            [
                (0, 2, {"weight": 0.0}),
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": Decimal("1e5000")}),
                (2, 3, {"weight": 1.0}),
                (3, 1, {"weight": Decimal("1e5000")}),
            ]
        )
        B_dec5000 = branchings.maximum_spanning_arborescence(G_dec5000)
        assert set(B_dec5000.edges()) == {(0, 1), (1, 2), (2, 3)}
        arbs_dec5000 = list(branchings.ArborescenceIterator(G_dec5000, minimum=False))
        assert [set(t.edges()) for t in arbs_dec5000] == [
            {(0, 1), (1, 2), (2, 3)},
            {(0, 2), (2, 3), (3, 1)},
            {(0, 1), (0, 2), (2, 3)},
        ]

        # Mixed Decimal("Infinity") + float and Decimal("1e5000") + float("inf")
        G_inf_mix1 = nx.DiGraph(
            [
                (1, 2, {"weight": Decimal("Infinity")}),
                (2, 3, {"weight": math.inf}),
                (3, 1, {"weight": 10.0}),
                (0, 2, {"weight": Decimal("100")}),
                (0, 3, {"weight": 200.0}),
            ]
        )
        B_inf_mix1 = branchings.maximum_spanning_arborescence(G_inf_mix1)
        assert set(B_inf_mix1.edges()) == {(0, 3), (3, 1), (1, 2)}

        G_inf_mix2 = nx.DiGraph(
            [
                (1, 2, {"weight": math.inf}),
                (2, 3, {"weight": Decimal("Infinity")}),
                (3, 1, {"weight": Decimal("1e5000")}),
                (0, 2, {"weight": Decimal("2e5000")}),
                (0, 3, {"weight": Decimal("3e5000")}),
            ]
        )
        B_inf_mix2 = branchings.maximum_spanning_arborescence(G_inf_mix2)
        assert set(B_inf_mix2.edges()) == {(0, 3), (3, 1), (1, 2)}

    # Mixed 10**400 + float for both min and max spanning arborescence + iterator
    G_big_min = nx.DiGraph(
        [
            (0, 2, {"weight": 2 * 10**400}),
            (0, 1, {"weight": 10**400}),
            (1, 2, {"weight": 1.0}),
            (2, 1, {"weight": 2.0}),
        ]
    )
    B_big_min = branchings.minimum_spanning_arborescence(G_big_min)
    assert set(B_big_min.edges()) == {(0, 1), (1, 2)}
    arbs_big_min = list(branchings.ArborescenceIterator(G_big_min, minimum=True))
    assert [set(t.edges()) for t in arbs_big_min] == [
        {(0, 1), (1, 2)},
        {(0, 2), (2, 1)},
        {(0, 1), (0, 2)},
    ]

    # Ordinary homogeneous float64 graphs stay on "fast" plan (0% fallback)
    plan = branchings._compute_precision_plan(
        n=50,
        edge_count=200,
        has_float=True,
        has_inf_float=False,
        max_abs_float=100.0,
        min_pos_float=0.01,
        has_int=False,
        max_abs_int=0,
        min_pos_int=None,
        has_fraction=False,
        has_decimal=False,
        has_inf_decimal=False,
        dec_max_adj=None,
        dec_min_exp=None,
        dec_max_abs_exp=0,
        has_other=False,
    )
    assert plan[0] == "fast"
