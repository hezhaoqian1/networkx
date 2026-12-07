"""Unit tests for the :mod:`networkx.algorithms.tree.mst` module."""

import math
import warnings
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx
from networkx.algorithms.tree.mst import EdgePartition, kruskal_mst_edges
from networkx.utils import edges_equal, nodes_equal


def test_unknown_algorithm():
    with pytest.raises(ValueError):
        nx.minimum_spanning_tree(nx.Graph(), algorithm="random")
    with pytest.raises(
        ValueError, match="random is not a valid choice for an algorithm."
    ):
        nx.maximum_spanning_edges(nx.Graph(), algorithm="random")


class MinimumSpanningTreeTestBase:
    """Base class for test classes for minimum spanning tree algorithms.
    This class contains some common tests that will be inherited by
    subclasses. Each subclass must have a class attribute
    :data:`algorithm` that is a string representing the algorithm to
    run, as described under the ``algorithm`` keyword argument for the
    :func:`networkx.minimum_spanning_edges` function.  Subclasses can
    then implement any algorithm-specific tests.
    """

    def setup_method(self, method):
        """Creates an example graph and stores the expected minimum and
        maximum spanning tree edges.
        """
        # This stores the class attribute `algorithm` in an instance attribute.
        self.algo = self.algorithm
        # This example graph comes from Wikipedia:
        # https://en.wikipedia.org/wiki/Kruskal's_algorithm
        edges = [
            (0, 1, 7),
            (0, 3, 5),
            (1, 2, 8),
            (1, 3, 9),
            (1, 4, 7),
            (2, 4, 5),
            (3, 4, 15),
            (3, 5, 6),
            (4, 5, 8),
            (4, 6, 9),
            (5, 6, 11),
        ]
        self.G = nx.Graph()
        self.G.add_weighted_edges_from(edges)
        self.minimum_spanning_edgelist = [
            (0, 1, {"weight": 7}),
            (0, 3, {"weight": 5}),
            (1, 4, {"weight": 7}),
            (2, 4, {"weight": 5}),
            (3, 5, {"weight": 6}),
            (4, 6, {"weight": 9}),
        ]
        self.maximum_spanning_edgelist = [
            (0, 1, {"weight": 7}),
            (1, 2, {"weight": 8}),
            (1, 3, {"weight": 9}),
            (3, 4, {"weight": 15}),
            (4, 6, {"weight": 9}),
            (5, 6, {"weight": 11}),
        ]

    def test_minimum_edges(self):
        edges = nx.minimum_spanning_edges(self.G, algorithm=self.algo)
        # Edges from the spanning edges functions don't come in sorted
        # orientation, so we need to sort each edge individually.
        actual = sorted((min(u, v), max(u, v), d) for u, v, d in edges)
        assert edges_equal(actual, self.minimum_spanning_edgelist)

    def test_maximum_edges(self):
        edges = nx.maximum_spanning_edges(self.G, algorithm=self.algo)
        # Edges from the spanning edges functions don't come in sorted
        # orientation, so we need to sort each edge individually.
        actual = sorted((min(u, v), max(u, v), d) for u, v, d in edges)
        assert edges_equal(actual, self.maximum_spanning_edgelist)

    def test_without_data(self):
        edges = nx.minimum_spanning_edges(self.G, algorithm=self.algo, data=False)
        # Edges from the spanning edges functions don't come in sorted
        # orientation, so we need to sort each edge individually.
        actual = sorted((min(u, v), max(u, v)) for u, v in edges)
        expected = [(u, v) for u, v, d in self.minimum_spanning_edgelist]
        assert edges_equal(actual, expected)

    def test_nan_weights(self):
        # Edge weights NaN never appear in the spanning tree. see #2164
        G = self.G
        G.add_edge(0, 12, weight=float("nan"))
        edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, data=False, ignore_nan=True
        )
        actual = sorted((min(u, v), max(u, v)) for u, v in edges)
        expected = [(u, v) for u, v, d in self.minimum_spanning_edgelist]
        assert edges_equal(actual, expected)
        # Now test for raising exception
        edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, data=False, ignore_nan=False
        )
        with pytest.raises(ValueError):
            list(edges)
        # test default for ignore_nan as False
        edges = nx.minimum_spanning_edges(G, algorithm=self.algo, data=False)
        with pytest.raises(ValueError):
            list(edges)

    def test_nan_weights_MultiGraph(self):
        G = nx.MultiGraph()
        G.add_edge(0, 12, weight=float("nan"))
        edges = nx.minimum_spanning_edges(
            G, algorithm="prim", data=False, ignore_nan=False
        )
        with pytest.raises(ValueError):
            list(edges)
        # test default for ignore_nan as False
        edges = nx.minimum_spanning_edges(G, algorithm="prim", data=False)
        with pytest.raises(ValueError):
            list(edges)

    def test_nan_weights_order(self):
        # now try again with a nan edge at the beginning of G.nodes
        edges = [
            (0, 1, 7),
            (0, 3, 5),
            (1, 2, 8),
            (1, 3, 9),
            (1, 4, 7),
            (2, 4, 5),
            (3, 4, 15),
            (3, 5, 6),
            (4, 5, 8),
            (4, 6, 9),
            (5, 6, 11),
        ]
        G = nx.Graph()
        G.add_weighted_edges_from([(u + 1, v + 1, wt) for u, v, wt in edges])
        G.add_edge(0, 7, weight=float("nan"))
        edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, data=False, ignore_nan=True
        )
        actual = sorted((min(u, v), max(u, v)) for u, v in edges)
        shift = [(u + 1, v + 1) for u, v, d in self.minimum_spanning_edgelist]
        assert edges_equal(actual, shift)

    def test_isolated_node(self):
        # now try again with an isolated node
        edges = [
            (0, 1, 7),
            (0, 3, 5),
            (1, 2, 8),
            (1, 3, 9),
            (1, 4, 7),
            (2, 4, 5),
            (3, 4, 15),
            (3, 5, 6),
            (4, 5, 8),
            (4, 6, 9),
            (5, 6, 11),
        ]
        G = nx.Graph()
        G.add_weighted_edges_from([(u + 1, v + 1, wt) for u, v, wt in edges])
        G.add_node(0)
        edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, data=False, ignore_nan=True
        )
        actual = sorted((min(u, v), max(u, v)) for u, v in edges)
        shift = [(u + 1, v + 1) for u, v, d in self.minimum_spanning_edgelist]
        assert edges_equal(actual, shift)

    def test_minimum_tree(self):
        T = nx.minimum_spanning_tree(self.G, algorithm=self.algo)
        actual = sorted(T.edges(data=True))
        assert edges_equal(actual, self.minimum_spanning_edgelist)

    def test_maximum_tree(self):
        T = nx.maximum_spanning_tree(self.G, algorithm=self.algo)
        actual = sorted(T.edges(data=True))
        assert edges_equal(actual, self.maximum_spanning_edgelist)

    def test_disconnected(self):
        G = nx.Graph([(0, 1, {"weight": 1}), (2, 3, {"weight": 2})])
        T = nx.minimum_spanning_tree(G, algorithm=self.algo)
        assert nodes_equal(list(T), list(range(4)))
        assert edges_equal(list(T.edges()), [(0, 1), (2, 3)])

    def test_empty_graph(self):
        G = nx.empty_graph(3)
        T = nx.minimum_spanning_tree(G, algorithm=self.algo)
        assert nodes_equal(sorted(T), list(range(3)))
        assert T.number_of_edges() == 0

    def test_attributes(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=1, color="red", distance=7)
        G.add_edge(2, 3, weight=1, color="green", distance=2)
        G.add_edge(1, 3, weight=10, color="blue", distance=1)
        G.graph["foo"] = "bar"
        T = nx.minimum_spanning_tree(G, algorithm=self.algo)
        assert T.graph == G.graph
        assert nodes_equal(T, G)
        for u, v in T.edges():
            assert T.adj[u][v] == G.adj[u][v]

    def test_weight_attribute(self):
        G = nx.Graph()
        G.add_edge(0, 1, weight=1, distance=7)
        G.add_edge(0, 2, weight=30, distance=1)
        G.add_edge(1, 2, weight=1, distance=1)
        G.add_node(3)
        T = nx.minimum_spanning_tree(G, algorithm=self.algo, weight="distance")
        assert nodes_equal(sorted(T), list(range(4)))
        assert edges_equal(sorted(T.edges()), [(0, 2), (1, 2)])
        T = nx.maximum_spanning_tree(G, algorithm=self.algo, weight="distance")
        assert nodes_equal(sorted(T), list(range(4)))
        assert edges_equal(sorted(T.edges()), [(0, 1), (0, 2)])

    def test_minimum_spanning_edges_directed_raises(self):
        DG = nx.DiGraph()
        DG.add_edge(0, 1, weight=1)
        with pytest.raises(nx.NetworkXNotImplemented):
            list(nx.minimum_spanning_edges(DG, algorithm=self.algo))
        with pytest.raises(nx.NetworkXNotImplemented):
            list(nx.maximum_spanning_edges(DG, algorithm=self.algo))


class TestBoruvka(MinimumSpanningTreeTestBase):
    """Unit tests for computing a minimum (or maximum) spanning tree
    using Borůvka's algorithm.
    """

    algorithm = "boruvka"

    def test_unicode_name(self):
        """Tests that using a Unicode string can correctly indicate
        Borůvka's algorithm.
        """
        edges = nx.minimum_spanning_edges(self.G, algorithm="borůvka")
        # Edges from the spanning edges functions don't come in sorted
        # orientation, so we need to sort each edge individually.
        actual = sorted((min(u, v), max(u, v), d) for u, v, d in edges)
        assert edges_equal(actual, self.minimum_spanning_edgelist)

    def test_minimum_spanning_edges_multigraph_raises(self):
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, weight=1)
        with pytest.raises(nx.NetworkXNotImplemented):
            list(nx.minimum_spanning_edges(MG, algorithm=self.algo))
        with pytest.raises(nx.NetworkXNotImplemented):
            list(nx.maximum_spanning_edges(MG, algorithm=self.algo))


class MultigraphMSTTestBase(MinimumSpanningTreeTestBase):
    # Abstract class

    def test_multigraph_keys_min(self):
        """Tests that the minimum spanning edges of a multigraph
        preserves edge keys.
        """
        G = nx.MultiGraph()
        G.add_edge(0, 1, key="a", weight=2)
        G.add_edge(0, 1, key="b", weight=1)
        min_edges = nx.minimum_spanning_edges
        mst_edges = min_edges(G, algorithm=self.algo, data=False)
        assert edges_equal([(0, 1, "b")], list(mst_edges))

    def test_multigraph_keys_max(self):
        """Tests that the maximum spanning edges of a multigraph
        preserves edge keys.
        """
        G = nx.MultiGraph()
        G.add_edge(0, 1, key="a", weight=2)
        G.add_edge(0, 1, key="b", weight=1)
        max_edges = nx.maximum_spanning_edges
        mst_edges = max_edges(G, algorithm=self.algo, data=False)
        assert edges_equal([(0, 1, "a")], list(mst_edges))


class TestKruskal(MultigraphMSTTestBase):
    """Unit tests for computing a minimum (or maximum) spanning tree
    using Kruskal's algorithm.
    """

    algorithm = "kruskal"

    def test_key_data_bool(self):
        """Tests that the keys and data values are included in
        MST edges based on whether keys and data parameters are
        true or false"""
        G = nx.MultiGraph()
        G.add_edge(1, 2, key=1, weight=2)
        G.add_edge(1, 2, key=2, weight=3)
        G.add_edge(3, 2, key=1, weight=2)
        G.add_edge(3, 1, key=1, weight=4)

        # keys are included and data is not included
        mst_edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, keys=True, data=False
        )
        assert edges_equal([(1, 2, 1), (2, 3, 1)], list(mst_edges))

        # keys are not included and data is included
        mst_edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, keys=False, data=True
        )
        assert edges_equal(
            [(1, 2, {"weight": 2}), (2, 3, {"weight": 2})], list(mst_edges)
        )

        # both keys and data are not included
        mst_edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, keys=False, data=False
        )
        assert edges_equal([(1, 2), (2, 3)], list(mst_edges))

        # both keys and data are included
        mst_edges = nx.minimum_spanning_edges(
            G, algorithm=self.algo, keys=True, data=True
        )
        assert edges_equal(
            [(1, 2, 1, {"weight": 2}), (2, 3, 1, {"weight": 2})], list(mst_edges)
        )


class TestPrim(MultigraphMSTTestBase):
    """Unit tests for computing a minimum (or maximum) spanning tree
    using Prim's algorithm.
    """

    algorithm = "prim"

    def test_prim_mst_edges_simple_graph(self):
        H = nx.Graph()
        H.add_edge(1, 2, key=2, weight=3)
        H.add_edge(3, 2, key=1, weight=2)
        H.add_edge(3, 1, key=1, weight=4)

        mst_edges = nx.minimum_spanning_edges(H, algorithm=self.algo, ignore_nan=True)
        assert edges_equal(
            [(1, 2, {"key": 2, "weight": 3}), (2, 3, {"key": 1, "weight": 2})],
            list(mst_edges),
        )

    def test_ignore_nan(self):
        """Tests that the edges with NaN weights are ignored or
        raise an Error based on ignore_nan is true or false"""
        H = nx.MultiGraph()
        H.add_edge(1, 2, key=1, weight=float("nan"))
        H.add_edge(1, 2, key=2, weight=3)
        H.add_edge(3, 2, key=1, weight=2)
        H.add_edge(3, 1, key=1, weight=4)

        # NaN weight edges are ignored when ignore_nan=True
        mst_edges = nx.minimum_spanning_edges(H, algorithm=self.algo, ignore_nan=True)
        assert edges_equal(
            [(1, 2, 2, {"weight": 3}), (2, 3, 1, {"weight": 2})], list(mst_edges)
        )

        # NaN weight edges raise Error when ignore_nan=False
        with pytest.raises(ValueError):
            list(nx.minimum_spanning_edges(H, algorithm=self.algo, ignore_nan=False))

    def test_multigraph_keys_tree(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1, key="a", weight=2)
        G.add_edge(0, 1, key="b", weight=1)
        T = nx.minimum_spanning_tree(G, algorithm=self.algo)
        assert edges_equal([(0, 1, 1)], list(T.edges(data="weight")))

    def test_multigraph_keys_tree_max(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1, key="a", weight=2)
        G.add_edge(0, 1, key="b", weight=1)
        T = nx.maximum_spanning_tree(G, algorithm=self.algo)
        assert edges_equal([(0, 1, 2)], list(T.edges(data="weight")))


class TestSpanningTreeIterator:
    """
    Tests the spanning tree iterator on the example graph in the 2005 Sörensen
    and Janssens paper An Algorithm to Generate all Spanning Trees of a Graph in
    Order of Increasing Cost
    """

    def setup_method(self):
        # Original Graph
        edges = [(0, 1, 5), (1, 2, 4), (1, 4, 6), (2, 3, 5), (2, 4, 7), (3, 4, 3)]
        self.G = nx.Graph()
        self.G.add_weighted_edges_from(edges)
        # List of lists of spanning trees in increasing order
        self.spanning_trees = [
            # 1, MST, cost = 17
            [
                (0, 1, {"weight": 5}),
                (1, 2, {"weight": 4}),
                (2, 3, {"weight": 5}),
                (3, 4, {"weight": 3}),
            ],
            # 2, cost = 18
            [
                (0, 1, {"weight": 5}),
                (1, 2, {"weight": 4}),
                (1, 4, {"weight": 6}),
                (3, 4, {"weight": 3}),
            ],
            # 3, cost = 19
            [
                (0, 1, {"weight": 5}),
                (1, 4, {"weight": 6}),
                (2, 3, {"weight": 5}),
                (3, 4, {"weight": 3}),
            ],
            # 4, cost = 19
            [
                (0, 1, {"weight": 5}),
                (1, 2, {"weight": 4}),
                (2, 4, {"weight": 7}),
                (3, 4, {"weight": 3}),
            ],
            # 5, cost = 20
            [
                (0, 1, {"weight": 5}),
                (1, 2, {"weight": 4}),
                (1, 4, {"weight": 6}),
                (2, 3, {"weight": 5}),
            ],
            # 6, cost = 21
            [
                (0, 1, {"weight": 5}),
                (1, 4, {"weight": 6}),
                (2, 4, {"weight": 7}),
                (3, 4, {"weight": 3}),
            ],
            # 7, cost = 21
            [
                (0, 1, {"weight": 5}),
                (1, 2, {"weight": 4}),
                (2, 3, {"weight": 5}),
                (2, 4, {"weight": 7}),
            ],
            # 8, cost = 23
            [
                (0, 1, {"weight": 5}),
                (1, 4, {"weight": 6}),
                (2, 3, {"weight": 5}),
                (2, 4, {"weight": 7}),
            ],
        ]

    def test_minimum_spanning_tree_iterator(self):
        """
        Tests that the spanning trees are correctly returned in increasing order
        """
        tree_index = 0
        for tree in nx.SpanningTreeIterator(self.G):
            actual = sorted(tree.edges(data=True))
            assert edges_equal(actual, self.spanning_trees[tree_index])
            tree_index += 1

    def test_maximum_spanning_tree_iterator(self):
        """
        Tests that the spanning trees are correctly returned in decreasing order
        """
        tree_index = 7
        for tree in nx.SpanningTreeIterator(self.G, minimum=False):
            actual = sorted(tree.edges(data=True))
            assert edges_equal(actual, self.spanning_trees[tree_index])
            tree_index -= 1

    def test_next_without_iter(self):
        """Iteration error. See gh-8563"""
        G = nx.cycle_graph(3)
        spanning_trees = nx.SpanningTreeIterator(G)
        tree = next(spanning_trees)  # must not raise AttributeError
        assert isinstance(tree, nx.Graph)
        assert nx.is_tree(tree)


class TestSpanningTreeMultiGraphIterator:
    """
    Uses the same graph as the above class but with an added edge of twice the weight.
    """

    def setup_method(self):
        # New graph
        edges = [
            (0, 1, 5),
            (0, 1, 10),
            (1, 2, 4),
            (1, 2, 8),
            (1, 4, 6),
            (1, 4, 12),
            (2, 3, 5),
            (2, 3, 10),
            (2, 4, 7),
            (2, 4, 14),
            (3, 4, 3),
            (3, 4, 6),
        ]
        self.G = nx.MultiGraph()
        self.G.add_weighted_edges_from(edges)

        # There are 128 trees. I'd rather not list all 128 here, and computing them
        # on such a small graph actually doesn't take that long.
        from itertools import combinations

        self.spanning_trees = []
        for e in combinations(self.G.edges, 4):
            tree = self.G.edge_subgraph(e)
            if nx.is_tree(tree):
                self.spanning_trees.append(sorted(tree.edges(keys=True, data=True)))

    def test_minimum_spanning_tree_iterator_multigraph(self):
        """
        Tests that the spanning trees are correctly returned in increasing order
        """
        tree_index = 0
        last_weight = 0
        for tree in nx.SpanningTreeIterator(self.G):
            actual = sorted(tree.edges(keys=True, data=True))
            weight = sum([e[3]["weight"] for e in actual])
            assert actual in self.spanning_trees
            assert weight >= last_weight
            tree_index += 1

    def test_maximum_spanning_tree_iterator_multigraph(self):
        """
        Tests that the spanning trees are correctly returned in decreasing order
        """
        tree_index = 127
        # Maximum weight tree is 46
        last_weight = 50
        for tree in nx.SpanningTreeIterator(self.G, minimum=False):
            actual = sorted(tree.edges(keys=True, data=True))
            weight = sum([e[3]["weight"] for e in actual])
            assert actual in self.spanning_trees
            assert weight <= last_weight
            tree_index -= 1


def test_random_spanning_tree_multiplicative_small():
    """
    Using a fixed seed, sample one tree for repeatability.
    """
    from math import exp

    pytest.importorskip("scipy")

    gamma = {
        (0, 1): -0.6383,
        (0, 2): -0.6827,
        (0, 5): 0,
        (1, 2): -1.0781,
        (1, 4): 0,
        (2, 3): 0,
        (5, 3): -0.2820,
        (5, 4): -0.3327,
        (4, 3): -0.9927,
    }

    # The undirected support of gamma
    G = nx.Graph()
    for u, v in gamma:
        G.add_edge(u, v, lambda_key=exp(gamma[(u, v)]))

    solution_edges = [(2, 3), (3, 4), (0, 5), (5, 4), (4, 1)]
    solution = nx.Graph()
    solution.add_edges_from(solution_edges)

    sampled_tree = nx.random_spanning_tree(G, "lambda_key", seed=42)

    assert nx.utils.edges_equal(solution.edges, sampled_tree.edges)


@pytest.mark.slow
def test_random_spanning_tree_multiplicative_large():
    """
    Sample many trees from the distribution created in the last test
    """
    from math import exp
    from random import Random

    pytest.importorskip("numpy")
    stats = pytest.importorskip("scipy.stats")

    gamma = {
        (0, 1): -0.6383,
        (0, 2): -0.6827,
        (0, 5): 0,
        (1, 2): -1.0781,
        (1, 4): 0,
        (2, 3): 0,
        (5, 3): -0.2820,
        (5, 4): -0.3327,
        (4, 3): -0.9927,
    }

    # The undirected support of gamma
    G = nx.Graph()
    for u, v in gamma:
        G.add_edge(u, v, lambda_key=exp(gamma[(u, v)]))

    # Find the multiplicative weight for each tree.
    total_weight = 0
    tree_expected = {}
    for t in nx.SpanningTreeIterator(G):
        # Find the multiplicative weight of the spanning tree
        weight = 1
        for u, v, d in t.edges(data="lambda_key"):
            weight *= d
        tree_expected[t] = weight
        total_weight += weight

    # Assert that every tree has an entry in the expected distribution
    assert len(tree_expected) == 75

    # Set the sample size and then calculate the expected number of times we
    # expect to see each tree. This test uses a near minimum sample size where
    # the most unlikely tree has an expected frequency of 5.15.
    # (Minimum required is 5)
    #
    # Here we also initialize the tree_actual dict so that we know the keys
    # match between the two. We will later take advantage of the fact that since
    # python 3.7 dict order is guaranteed so the expected and actual data will
    # have the same order.
    sample_size = 1200
    tree_actual = {}
    for t in tree_expected:
        tree_expected[t] = (tree_expected[t] / total_weight) * sample_size
        tree_actual[t] = 0

    # Sample the spanning trees
    #
    # Assert that they are actually trees and record which of the 75 trees we
    # have sampled.
    #
    # For repeatability, we want to take advantage of the decorators in NetworkX
    # to randomly sample the same sample each time. However, if we pass in a
    # constant seed to sample_spanning_tree we will get the same tree each time.
    # Instead, we can create our own random number generator with a fixed seed
    # and pass those into sample_spanning_tree.
    rng = Random(37)
    for _ in range(sample_size):
        sampled_tree = nx.random_spanning_tree(G, "lambda_key", seed=rng)
        assert nx.is_tree(sampled_tree)

        for t in tree_expected:
            if nx.utils.edges_equal(t.edges, sampled_tree.edges):
                tree_actual[t] += 1
                break

    # Conduct a Chi squared test to see if the actual distribution matches the
    # expected one at an alpha = 0.05 significance level.
    #
    # H_0: The distribution of trees in tree_actual matches the normalized product
    # of the edge weights in the tree.
    #
    # H_a: The distribution of trees in tree_actual follows some other
    # distribution of spanning trees.
    _, p = stats.chisquare(list(tree_actual.values()), list(tree_expected.values()))

    # Assert that p is greater than the significance level so that we do not
    # reject the null hypothesis
    assert not p < 0.05


def test_random_spanning_tree_additive_small():
    """
    Sample a single spanning tree from the additive method.
    """
    pytest.importorskip("scipy")

    edges = {
        (0, 1): 1,
        (0, 2): 1,
        (0, 5): 3,
        (1, 2): 2,
        (1, 4): 3,
        (2, 3): 3,
        (5, 3): 4,
        (5, 4): 5,
        (4, 3): 4,
    }

    # Build the graph
    G = nx.Graph()
    for u, v in edges:
        G.add_edge(u, v, weight=edges[(u, v)])

    solution_edges = [(0, 2), (1, 2), (2, 3), (3, 4), (3, 5)]
    solution = nx.Graph()
    solution.add_edges_from(solution_edges)

    sampled_tree = nx.random_spanning_tree(
        G, weight="weight", multiplicative=False, seed=37
    )

    assert nx.utils.edges_equal(solution.edges, sampled_tree.edges)


@pytest.mark.slow
def test_random_spanning_tree_additive_large():
    """
    Sample many spanning trees from the additive method.
    """
    from random import Random

    pytest.importorskip("numpy")
    stats = pytest.importorskip("scipy.stats")

    edges = {
        (0, 1): 1,
        (0, 2): 1,
        (0, 5): 3,
        (1, 2): 2,
        (1, 4): 3,
        (2, 3): 3,
        (5, 3): 4,
        (5, 4): 5,
        (4, 3): 4,
    }

    # Build the graph
    G = nx.Graph()
    for u, v in edges:
        G.add_edge(u, v, weight=edges[(u, v)])

    # Find the additive weight for each tree.
    total_weight = 0
    tree_expected = {}
    for t in nx.SpanningTreeIterator(G):
        # Find the multiplicative weight of the spanning tree
        weight = 0
        for u, v, d in t.edges(data="weight"):
            weight += d
        tree_expected[t] = weight
        total_weight += weight

    # Assert that every tree has an entry in the expected distribution
    assert len(tree_expected) == 75

    # Set the sample size and then calculate the expected number of times we
    # expect to see each tree. This test uses a near minimum sample size where
    # the most unlikely tree has an expected frequency of 5.07.
    # (Minimum required is 5)
    #
    # Here we also initialize the tree_actual dict so that we know the keys
    # match between the two. We will later take advantage of the fact that since
    # python 3.7 dict order is guaranteed so the expected and actual data will
    # have the same order.
    sample_size = 500
    tree_actual = {}
    for t in tree_expected:
        tree_expected[t] = (tree_expected[t] / total_weight) * sample_size
        tree_actual[t] = 0

    # Sample the spanning trees
    #
    # Assert that they are actually trees and record which of the 75 trees we
    # have sampled.
    #
    # For repeatability, we want to take advantage of the decorators in NetworkX
    # to randomly sample the same sample each time. However, if we pass in a
    # constant seed to sample_spanning_tree we will get the same tree each time.
    # Instead, we can create our own random number generator with a fixed seed
    # and pass those into sample_spanning_tree.
    rng = Random(37)
    for _ in range(sample_size):
        sampled_tree = nx.random_spanning_tree(
            G, "weight", multiplicative=False, seed=rng
        )
        assert nx.is_tree(sampled_tree)

        for t in tree_expected:
            if nx.utils.edges_equal(t.edges, sampled_tree.edges):
                tree_actual[t] += 1
                break

    # Conduct a Chi squared test to see if the actual distribution matches the
    # expected one at an alpha = 0.05 significance level.
    #
    # H_0: The distribution of trees in tree_actual matches the normalized product
    # of the edge weights in the tree.
    #
    # H_a: The distribution of trees in tree_actual follows some other
    # distribution of spanning trees.
    _, p = stats.chisquare(list(tree_actual.values()), list(tree_expected.values()))

    # Assert that p is greater than the significance level so that we do not
    # reject the null hypothesis
    assert not p < 0.05


def test_random_spanning_tree_empty_graph():
    G = nx.Graph()
    rst = nx.tree.random_spanning_tree(G)
    assert len(rst.nodes) == 0
    assert len(rst.edges) == 0


def test_random_spanning_tree_single_node_graph():
    G = nx.Graph()
    G.add_node(0)
    rst = nx.tree.random_spanning_tree(G)
    assert len(rst.nodes) == 1
    assert len(rst.edges) == 0


def test_random_spanning_tree_single_node_loop():
    G = nx.Graph()
    G.add_node(0)
    G.add_edge(0, 0)
    rst = nx.tree.random_spanning_tree(G)
    assert len(rst.nodes) == 1
    assert len(rst.edges) == 0


class TestNumberSpanningTrees:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        sp = pytest.importorskip("scipy")

    def test_nst_disconnected(self):
        G = nx.empty_graph(2)
        assert np.isclose(nx.number_of_spanning_trees(G), 0)

    def test_nst_no_nodes(self):
        G = nx.Graph()
        with pytest.raises(nx.NetworkXPointlessConcept):
            nx.number_of_spanning_trees(G)

    def test_nst_weight(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=1)
        G.add_edge(1, 3, weight=1)
        G.add_edge(2, 3, weight=2)
        # weights are ignored
        assert np.isclose(nx.number_of_spanning_trees(G), 3)
        # including weight
        assert np.isclose(nx.number_of_spanning_trees(G, weight="weight"), 5)

    def test_nst_negative_weight(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=1)
        G.add_edge(1, 3, weight=-1)
        G.add_edge(2, 3, weight=-2)
        # weights are ignored
        assert np.isclose(nx.number_of_spanning_trees(G), 3)
        # including weight
        assert np.isclose(nx.number_of_spanning_trees(G, weight="weight"), -1)

    def test_nst_selfloop(self):
        # self-loops are ignored
        G = nx.complete_graph(3)
        G.add_edge(1, 1)
        assert np.isclose(nx.number_of_spanning_trees(G), 3)

    def test_nst_multigraph(self):
        G = nx.MultiGraph()
        G.add_edge(1, 2)
        G.add_edge(1, 2)
        G.add_edge(1, 3)
        G.add_edge(2, 3)
        assert np.isclose(nx.number_of_spanning_trees(G), 5)

    def test_nst_complete_graph(self):
        # this is known as Cayley's formula
        N = 5
        G = nx.complete_graph(N)
        assert np.isclose(nx.number_of_spanning_trees(G), N ** (N - 2))

    def test_nst_path_graph(self):
        G = nx.path_graph(5)
        assert np.isclose(nx.number_of_spanning_trees(G), 1)

    def test_nst_cycle_graph(self):
        G = nx.cycle_graph(5)
        assert np.isclose(nx.number_of_spanning_trees(G), 5)

    def test_nst_directed_noroot(self):
        G = nx.empty_graph(3, create_using=nx.MultiDiGraph)
        with pytest.raises(nx.NetworkXError):
            nx.number_of_spanning_trees(G)

    def test_nst_directed_root_not_exist(self):
        G = nx.empty_graph(3, create_using=nx.MultiDiGraph)
        with pytest.raises(nx.NetworkXError):
            nx.number_of_spanning_trees(G, root=42)

    def test_nst_directed_not_weak_connected(self):
        G = nx.DiGraph()
        G.add_edge(1, 2)
        G.add_edge(3, 4)
        assert np.isclose(nx.number_of_spanning_trees(G, root=1), 0)

    def test_nst_directed_cycle_graph(self):
        G = nx.DiGraph()
        G = nx.cycle_graph(7, G)
        assert np.isclose(nx.number_of_spanning_trees(G, root=0), 1)

    def test_nst_directed_complete_graph(self):
        G = nx.DiGraph()
        G = nx.complete_graph(7, G)
        assert np.isclose(nx.number_of_spanning_trees(G, root=0), 7**5)

    def test_nst_directed_multi(self):
        G = nx.MultiDiGraph()
        G = nx.cycle_graph(3, G)
        G.add_edge(1, 2)
        assert np.isclose(nx.number_of_spanning_trees(G, root=0), 2)

    def test_nst_directed_selfloop(self):
        G = nx.MultiDiGraph()
        G = nx.cycle_graph(3, G)
        G.add_edge(1, 1)
        assert np.isclose(nx.number_of_spanning_trees(G, root=0), 1)

    def test_nst_directed_weak_connected(self):
        G = nx.MultiDiGraph()
        G = nx.cycle_graph(3, G)
        G.remove_edge(1, 2)
        assert np.isclose(nx.number_of_spanning_trees(G, root=0), 0)

    def test_nst_directed_weighted(self):
        # from root=1:
        # arborescence 1: 1->2, 1->3, weight=2*1
        # arborescence 2: 1->2, 2->3, weight=2*3
        G = nx.DiGraph()
        G.add_edge(1, 2, weight=2)
        G.add_edge(1, 3, weight=1)
        G.add_edge(2, 3, weight=3)
        Nst = nx.number_of_spanning_trees(G, root=1, weight="weight")
        assert np.isclose(Nst, 8)
        Nst = nx.number_of_spanning_trees(G, root=2, weight="weight")
        assert np.isclose(Nst, 0)
        Nst = nx.number_of_spanning_trees(G, root=3, weight="weight")
        assert np.isclose(Nst, 0)

    def test_nst_weight_none_ignores_none_attr(self):
        G = nx.cycle_graph(3)
        G[0][1][None] = 100
        G[1][2][None] = math.nan
        G[0][2][None] = "bad"
        assert np.isclose(nx.number_of_spanning_trees(G, weight=None), 3)

        D = nx.DiGraph([(0, 1), (0, 2), (1, 2)])
        D[0][1][None] = 100
        D[0][2][None] = math.nan
        D[1][2][None] = "bad"
        assert np.isclose(nx.number_of_spanning_trees(D, root=0, weight=None), 2)

        MG = nx.MultiGraph([(0, 1), (0, 1), (1, 2), (0, 2)])
        MG[0][1][0][None] = 100
        MG[0][1][1][None] = math.nan
        MG[1][2][0][None] = "bad"
        MG[0][2][0][None] = 0
        assert np.isclose(nx.number_of_spanning_trees(MG, weight=None), 5)

        MD = nx.MultiDiGraph([(0, 1), (0, 1), (0, 2), (1, 2)])
        MD[0][1][0][None] = 100
        MD[0][1][1][None] = math.nan
        MD[0][2][0][None] = "bad"
        MD[1][2][0][None] = 0
        assert np.isclose(nx.number_of_spanning_trees(MD, root=0, weight=None), 4)

    def test_nst_selfloop_extreme_weights(self):
        extreme_weights = [1e20, math.inf, -math.inf, math.nan]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for w in extreme_weights:
                for cls in (nx.Graph, nx.MultiGraph):
                    G = cls([(0, 1, {"w": 1.0}), (1, 2, {"w": 1.0}), (1, 1, {"w": w})])
                    assert np.isclose(nx.number_of_spanning_trees(G, weight="w"), 1.0)

                    G1 = cls()
                    G1.add_edge(0, 0, w=w)
                    assert np.isclose(nx.number_of_spanning_trees(G1, weight="w"), 1.0)

                for cls in (nx.DiGraph, nx.MultiDiGraph):
                    D = cls([(0, 1, {"w": 1.0}), (1, 2, {"w": 1.0}), (1, 1, {"w": w})])
                    assert np.isclose(
                        nx.number_of_spanning_trees(D, root=0, weight="w"), 1.0
                    )

                    D1 = cls()
                    D1.add_edge(0, 0, w=w)
                    assert np.isclose(
                        nx.number_of_spanning_trees(D1, root=0, weight="w"), 1.0
                    )

    def test_nst_numpy_narrow_and_exact_weight_types(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Unsigned integer weights on Graph and DiGraph with bidirectional cycle
            G_u8 = nx.cycle_graph(3)
            nx.set_edge_attributes(G_u8, np.uint8(1), "w")
            assert np.isclose(nx.number_of_spanning_trees(G_u8, weight="w"), 3.0)

            D_u8 = nx.DiGraph(
                [
                    (0, 1, {"w": np.uint8(1)}),
                    (0, 2, {"w": np.uint8(1)}),
                    (1, 2, {"w": np.uint8(1)}),
                    (2, 1, {"w": np.uint8(1)}),
                ]
            )
            assert np.isclose(
                nx.number_of_spanning_trees(D_u8, root=0, weight="w"), 3.0
            )

            # Narrow integer parallel edge summation without wraparound
            MG_i8 = nx.MultiGraph(
                [
                    (0, 1, {"w": np.int8(100)}),
                    (0, 1, {"w": np.int8(100)}),
                    (1, 2, {"w": np.int8(10)}),
                ]
            )
            assert np.isclose(nx.number_of_spanning_trees(MG_i8, weight="w"), 2000.0)

            MG_u8 = nx.MultiGraph(
                [
                    (0, 1, {"w": np.uint8(200)}),
                    (0, 1, {"w": np.uint8(200)}),
                    (1, 2, {"w": np.uint8(10)}),
                ]
            )
            assert np.isclose(nx.number_of_spanning_trees(MG_u8, weight="w"), 4000.0)

            MD_u8 = nx.MultiDiGraph(
                [
                    (0, 1, {"w": np.uint8(200)}),
                    (0, 1, {"w": np.uint8(200)}),
                    (1, 2, {"w": np.uint8(10)}),
                ]
            )
            assert np.isclose(
                nx.number_of_spanning_trees(MD_u8, root=0, weight="w"), 4000.0
            )

            # float16, Decimal, and Fraction weights on all 4 graph classes
            for val, expected in (
                (np.float16(2.0), 4.0),
                (Decimal("2"), 4.0),
                (Fraction(3, 2), 2.25),
            ):
                for cls in (nx.Graph, nx.MultiGraph):
                    G = cls([(0, 1, {"w": val}), (1, 2, {"w": val})])
                    assert np.isclose(
                        nx.number_of_spanning_trees(G, weight="w"), expected
                    )
                for cls in (nx.DiGraph, nx.MultiDiGraph):
                    D = cls([(0, 1, {"w": val}), (1, 2, {"w": val})])
                    assert np.isclose(
                        nx.number_of_spanning_trees(D, root=0, weight="w"), expected
                    )

    def test_nst_extreme_1e308_parallel_edges_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            MG = nx.MultiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": 1e308}),
                    (2, 0, {"weight": 1e308}),
                ]
            )
            assert nx.number_of_spanning_trees(MG, weight="weight") == math.inf

            MD = nx.MultiDiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": 1e308}),
                ]
            )
            assert nx.number_of_spanning_trees(MD, root=0, weight="weight") == math.inf

            # True weighted count is finite despite parallel 1e308 edges
            MG_fin = nx.MultiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": 1e-100}),
                    (2, 0, {"weight": 1e-100}),
                ]
            )
            assert math.isclose(
                nx.number_of_spanning_trees(MG_fin, weight="weight"),
                4e208,
                rel_tol=1e-12,
            )

            # Parallel cancellation of 1e308 + 1e308 - 1e308 = 1e308
            MG_cancel = nx.MultiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (0, 1, {"weight": 1e308}),
                    (0, 1, {"weight": -1e308}),
                    (1, 2, {"weight": 1.0}),
                ]
            )
            assert math.isclose(
                nx.number_of_spanning_trees(MG_cancel, weight="weight"),
                1e308,
                rel_tol=1e-12,
            )

            # Unweighted K_200 overflows float64 cleanly to inf without RuntimeWarning
            assert nx.number_of_spanning_trees(nx.complete_graph(200)) == math.inf

    def test_nst_and_random_spanning_tree_node_order_pivot_conditioning(self):
        # Dropping nodelist[0] unconditionally lost small weights to float64
        # absorption in heavy clusters, yielding 0 or negative spanning-tree
        # counts and crashing random_spanning_tree depending on node order.
        heavy_edges = [
            (1, 2, 1.3),
            (1, 3, 1.7),
            (1, 4, 0.9),
            (2, 3, 1.1),
            (2, 4, 1.5),
            (3, 4, 0.7),
        ]
        tiny_edges = [(0, 1, 1e-18), (0, 2, 2e-18)]

        G_ref = nx.Graph()
        G_ref.add_nodes_from([1, 2, 3, 4, 0])
        G_ref.add_weighted_edges_from(heavy_edges + tiny_edges)
        expected = nx.number_of_spanning_trees(G_ref, weight="weight")
        assert expected > 0

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for node_order in ([0, 1, 2, 3, 4], [0, 4, 3, 2, 1], [3, 0, 1, 2, 4]):
                G = nx.Graph()
                G.add_nodes_from(node_order)
                G.add_weighted_edges_from(heavy_edges + tiny_edges)
                got = nx.number_of_spanning_trees(G, weight="weight")
                assert got > 0
                assert math.isclose(got, expected, rel_tol=1e-12)

                for multiplicative in (True, False):
                    t = nx.random_spanning_tree(
                        G, weight="weight", multiplicative=multiplicative, seed=0
                    )
                    assert nx.is_tree(t)
                    assert nodes_equal(t.nodes, G.nodes)

            # Signed cancellation at a high-magnitude node: deg[0] == 0,
            # while abs-degree is maximized at node 0.
            G_signed = nx.Graph()
            G_signed.add_nodes_from([3, 0, 1, 2])
            G_signed.add_weighted_edges_from(
                [
                    (0, 1, 1e16),
                    (0, 2, -1e16),
                    (0, 3, 1.0),
                    (1, 3, 1.0),
                    (2, 3, 1.0),
                ]
            )
            # Trees containing both (0,1) and (0,2):
            # {(0,1),(0,2),(0,3)}, {(0,1),(0,2),(1,3)}, {(0,1),(0,2),(2,3)} => -3e32
            # Remaining terms are O(1e16) and cancel symmetrically to 0.
            assert math.isclose(
                nx.number_of_spanning_trees(G_signed, weight="weight"),
                -3e32,
                rel_tol=1e-12,
            )


def test_boruvka_inf_bridge_and_disconnected_selfloop():
    G_min = nx.Graph()
    G_min.add_weighted_edges_from([(0, 1, 1.0), (1, 2, math.inf), (0, 0, 0.0)])
    G_min.add_node(99)

    G_max = nx.Graph()
    G_max.add_weighted_edges_from([(0, 1, 1.0), (1, 2, -math.inf), (0, 0, 0.0)])
    G_max.add_node(99)

    for algo in ("boruvka", "kruskal", "prim"):
        T_min = nx.minimum_spanning_tree(G_min, algorithm=algo)
        assert nodes_equal(T_min.nodes(), [0, 1, 2, 99])
        assert edges_equal(T_min.edges(), [(0, 1), (1, 2)])

        T_max = nx.maximum_spanning_tree(G_max, algorithm=algo)
        assert nodes_equal(T_max.nodes(), [0, 1, 2, 99])
        assert edges_equal(T_max.edges(), [(0, 1), (1, 2)])


def test_large_int_and_fraction_weights():
    for base in (10**400, Fraction(10**400, 1)):
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, base), (1, 2, base + 1), (0, 2, base + 2)])
        for algo in ("kruskal", "prim", "boruvka"):
            T_min = nx.minimum_spanning_tree(G, algorithm=algo)
            assert edges_equal(T_min.edges(), [(0, 1), (1, 2)])
            T_max = nx.maximum_spanning_tree(G, algorithm=algo)
            assert edges_equal(T_max.edges(), [(1, 2), (0, 2)])

        MG = nx.MultiGraph()
        MG.add_edge(0, 1, key="lo", weight=base)
        MG.add_edge(0, 1, key="hi", weight=base + 2)
        MG.add_edge(1, 2, key="mid", weight=base + 1)
        for algo in ("kruskal", "prim"):
            min_edges = list(nx.minimum_spanning_edges(MG, algorithm=algo, data=False))
            assert edges_equal(min_edges, [(0, 1, "lo"), (1, 2, "mid")])
            max_edges = list(nx.maximum_spanning_edges(MG, algorithm=algo, data=False))
            assert edges_equal(max_edges, [(0, 1, "hi"), (1, 2, "mid")])


def test_numpy_fixed_width_int_max_spanning_tree():
    np = pytest.importorskip("numpy")

    cases = [
        (np.int64(-(2**63)), np.int64(0), np.int64(5)),
        (np.int8(-128), np.int8(0), np.int8(10)),
        (np.uint64(1), np.uint64(5), np.uint64(10)),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for w_lo, w_mid, w_hi in cases:
            G = nx.Graph()
            G.add_weighted_edges_from([(0, 1, w_lo), (1, 2, w_mid), (0, 2, w_hi)])
            for algo in ("boruvka", "kruskal", "prim"):
                min_wts = sorted(
                    d["weight"]
                    for _, _, d in nx.minimum_spanning_edges(G, algorithm=algo)
                )
                assert min_wts == [w_lo, w_mid]
                max_wts = sorted(
                    d["weight"]
                    for _, _, d in nx.maximum_spanning_edges(G, algorithm=algo)
                )
                assert max_wts == [w_mid, w_hi]


def test_numpy_bool_weights():
    np = pytest.importorskip("numpy")

    G_bool = nx.Graph()
    G_bool.add_weighted_edges_from(
        [
            (0, 1, np.bool_(False)),
            (1, 2, np.bool_(False)),
            (0, 2, np.bool_(True)),
        ]
    )
    G_adj = nx.from_numpy_array(np.array([[False, True], [True, False]], dtype=bool))

    for algo in ("boruvka", "kruskal", "prim"):
        min_edges = list(nx.minimum_spanning_edges(G_bool, algorithm=algo, data=False))
        assert edges_equal(min_edges, [(0, 1), (1, 2)])

        max_edges = list(nx.maximum_spanning_edges(G_bool, algorithm=algo))
        assert sorted(d["weight"] for _, _, d in max_edges) == [
            np.bool_(False),
            np.bool_(True),
        ]

        for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
            adj_edges = list(fn(G_adj, algorithm=algo, data=False))
            assert edges_equal(adj_edges, [(0, 1)])

    MG = nx.MultiGraph()
    MG.add_edge(0, 1, key="lo", weight=np.bool_(False))
    MG.add_edge(0, 1, key="hi", weight=np.bool_(True))
    MG.add_edge(1, 2, key="mid", weight=np.bool_(True))

    MG_adj = nx.from_numpy_array(
        np.array([[False, True], [True, False]], dtype=bool),
        create_using=nx.MultiGraph,
    )

    for algo in ("kruskal", "prim"):
        min_edges = list(nx.minimum_spanning_edges(MG, algorithm=algo, data=False))
        assert edges_equal(min_edges, [(0, 1, "lo"), (1, 2, "mid")])

        max_edges = list(nx.maximum_spanning_edges(MG, algorithm=algo, data=False))
        assert edges_equal(max_edges, [(0, 1, "hi"), (1, 2, "mid")])

        for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
            adj_edges = list(fn(MG_adj, algorithm=algo, keys=False, data=False))
            assert edges_equal(adj_edges, [(0, 1)])


def test_decimal_snan_and_qnan_weights():
    for nan_val in (Decimal("sNaN"), Decimal("NaN")):
        G = nx.Graph()
        G.add_weighted_edges_from(
            [(0, 1, Decimal("1")), (1, 2, Decimal("2")), (0, 2, nan_val)]
        )
        for algo in ("boruvka", "kruskal", "prim"):
            for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
                edges = list(fn(G, algorithm=algo, data=False, ignore_nan=True))
                assert edges_equal(edges, [(0, 1), (1, 2)])
                with pytest.raises(ValueError):
                    list(fn(G, algorithm=algo, data=False, ignore_nan=False))

        MG = nx.MultiGraph()
        MG.add_edge(0, 1, key="good", weight=Decimal("1"))
        MG.add_edge(0, 1, key="bad", weight=nan_val)
        MG.add_edge(1, 2, key="mid", weight=Decimal("2"))
        for algo in ("kruskal", "prim"):
            for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
                edges = list(fn(MG, algorithm=algo, data=False, ignore_nan=True))
                assert edges_equal(edges, [(0, 1, "good"), (1, 2, "mid")])
                with pytest.raises(ValueError):
                    list(fn(MG, algorithm=algo, data=False, ignore_nan=False))


def test_nan_selfloop_order_independence():
    for cls, algos in (
        (nx.Graph, ("boruvka", "kruskal", "prim")),
        (nx.MultiGraph, ("kruskal", "prim")),
    ):
        for node_order in ([0, 1], [1, 0]):
            for loop_node in (1, 0):
                G = cls()
                G.add_nodes_from(node_order)
                G.add_weighted_edges_from(
                    [(0, 1, 1.0), (loop_node, loop_node, math.nan)]
                )
                for algo in algos:
                    for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
                        edges = list(
                            fn(
                                G,
                                algorithm=algo,
                                keys=False,
                                data=False,
                                ignore_nan=False,
                            )
                        )
                        assert edges_equal(edges, [(0, 1)])

        G_iso = cls()
        G_iso.add_edge(0, 0, weight=math.nan)
        for algo in algos:
            for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
                edges = list(
                    fn(G_iso, algorithm=algo, keys=False, data=False, ignore_nan=False)
                )
                assert edges == []


def test_kruskal_partition_none_literal_key():
    G = nx.Graph()
    G.add_edge(0, 1, weight=1)
    G[0][1][None] = EdgePartition.EXCLUDED
    edges = list(kruskal_mst_edges(G, minimum=True, partition=None, data=False))
    assert edges_equal(edges, [(0, 1)])

    G2 = nx.Graph()
    G2.add_weighted_edges_from([(0, 1, 1), (1, 2, 2), (0, 2, 10)])
    G2[0][2][None] = EdgePartition.INCLUDED
    edges2 = list(kruskal_mst_edges(G2, minimum=True, partition=None, data=False))
    assert edges_equal(edges2, [(0, 1), (1, 2)])


def test_weight_none_param_and_none_attr():
    # (a) weight=None must not read edge attribute key None
    G = nx.Graph()
    G.add_edge(0, 1)
    G.add_edge(1, 2)
    G.add_edge(0, 2)
    G[0][1][None] = 100

    G_nan = nx.Graph()
    G_nan.add_edge(0, 1)
    G_nan[0][1][None] = math.nan

    for algo in ("boruvka", "kruskal", "prim"):
        edges = list(
            nx.minimum_spanning_edges(G, algorithm=algo, weight=None, data=False)
        )
        normalized = {(min(u, v), max(u, v)) for u, v in edges}
        assert len(normalized) == 2
        assert (0, 1) in normalized

        for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
            edges_nan = list(
                fn(G_nan, algorithm=algo, weight=None, data=False, ignore_nan=False)
            )
            assert edges_equal(edges_nan, [(0, 1)])

    # (b) {"weight": None} must consistently raise TypeError
    G_single = nx.Graph([(0, 1, {"weight": None})])
    G_p3 = nx.Graph([(0, 1, {"weight": 1}), (1, 2, {"weight": None})])
    for graph in (G_single, G_p3):
        for algo in ("boruvka", "kruskal", "prim"):
            for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
                with pytest.raises(TypeError):
                    list(fn(graph, algorithm=algo))

    MG = nx.MultiGraph()
    MG.add_edge(0, 1, key="a", weight=1)
    MG.add_edge(0, 1, key="b", weight=None)
    for algo in ("kruskal", "prim"):
        for fn in (nx.minimum_spanning_edges, nx.maximum_spanning_edges):
            with pytest.raises(TypeError):
                list(fn(MG, algorithm=algo))


def test_random_spanning_tree_selfloops_excluded():
    pytest.importorskip("scipy")

    G2 = nx.Graph()
    G2.add_weighted_edges_from([(0, 1, 2.0), (0, 0, 100.0), (1, 1, 100.0)])

    G3 = nx.Graph()
    G3.add_weighted_edges_from(
        [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (0, 2, 1.0),
            (0, 0, 50.0),
            (1, 1, 50.0),
            (2, 2, 50.0),
        ]
    )

    for multiplicative in (True, False):
        for seed in range(10):
            t2 = nx.random_spanning_tree(
                G2, weight="weight", multiplicative=multiplicative, seed=seed
            )
            assert nx.is_tree(t2)
            assert nodes_equal(t2.nodes, G2.nodes)
            assert edges_equal(t2.edges, [(0, 1)])
            assert list(nx.selfloop_edges(t2)) == []

            t3 = nx.random_spanning_tree(
                G3, weight="weight", multiplicative=multiplicative, seed=seed
            )
            assert nx.is_tree(t3)
            assert nodes_equal(t3.nodes, G3.nodes)
            assert len(t3.edges) == 2
            assert list(nx.selfloop_edges(t3)) == []


def test_random_spanning_tree_additive_weight_none_and_missing():
    pytest.importorskip("scipy")

    # (a) weight=None with multiplicative=False on 2-node and 3-node graphs
    for G in (nx.path_graph(2), nx.cycle_graph(3)):
        for seed in range(5):
            t = nx.random_spanning_tree(G, weight=None, multiplicative=False, seed=seed)
            assert nx.is_tree(t)
            assert nodes_equal(t.nodes, G.nodes)

    # (b) missing weight attribute defaults to 1 (both multiplicative modes)
    G_missing = nx.Graph()
    G_missing.add_edge(0, 1, weight=3.0)
    G_missing.add_edge(1, 2)
    G_missing.add_edge(0, 2)
    for multiplicative in (True, False):
        for seed in range(5):
            t = nx.random_spanning_tree(
                G_missing, weight="weight", multiplicative=multiplicative, seed=seed
            )
            assert nx.is_tree(t)
            assert nodes_equal(t.nodes, G_missing.nodes)

    G_missing_2 = nx.path_graph(2)
    for multiplicative in (True, False):
        t = nx.random_spanning_tree(
            G_missing_2, weight="weight", multiplicative=multiplicative, seed=0
        )
        assert nx.is_tree(t)
        assert edges_equal(t.edges, [(0, 1)])

    # (c) literal None attribute key must not leak when weight=None
    G_none_attr = nx.cycle_graph(3)
    G_none_attr[0][1][None] = 100
    G_none_attr[1][2][None] = math.nan
    G_none_attr[0][2][None] = -50
    for multiplicative in (True, False):
        for seed in range(5):
            t = nx.random_spanning_tree(
                G_none_attr, weight=None, multiplicative=multiplicative, seed=seed
            )
            assert nx.is_tree(t)
            assert nodes_equal(t.nodes, G_none_attr.nodes)


def test_random_spanning_tree_multigraph_and_directed_rejection():
    pytest.importorskip("scipy")

    # Directed graphs must raise NetworkXNotImplemented
    for cls in (nx.DiGraph, nx.MultiDiGraph):
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.random_spanning_tree(cls())
        D = cls([(0, 1), (1, 2)])
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.random_spanning_tree(D)

    # Trivial MultiGraphs preserve type
    mg_empty = nx.random_spanning_tree(nx.MultiGraph())
    assert isinstance(mg_empty, nx.MultiGraph)
    assert len(mg_empty) == 0

    mg_one_in = nx.MultiGraph()
    mg_one_in.add_node("x")
    mg_one_in.add_edge("x", "x", key="loop", weight=5.0)
    mg_one = nx.random_spanning_tree(mg_one_in, weight="weight")
    assert isinstance(mg_one, nx.MultiGraph)
    assert nodes_equal(mg_one.nodes, ["x"])
    assert len(mg_one.edges) == 0

    # MultiGraph with parallel edges, custom keys, missing weight attr, and self-loop
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, key="a", weight=2.0)
    MG.add_edge(0, 1, key="b", weight=5.0)
    MG.add_edge(1, 2, key="c")
    MG.add_edge(0, 2, key="d", weight=3.0)
    MG.add_edge(0, 0, key="loop", weight=10.0)

    valid_keys = {
        (min(u, v), max(u, v), k) for u, v, k in MG.edges(keys=True) if u != v
    }
    for weight in (None, "weight"):
        for multiplicative in (True, False):
            seen_keys = set()
            for seed in range(12):
                t = nx.random_spanning_tree(
                    MG, weight=weight, multiplicative=multiplicative, seed=seed
                )
                assert isinstance(t, nx.MultiGraph)
                assert nx.is_tree(t)
                assert nodes_equal(t.nodes, MG.nodes)
                assert len(t.edges) == 2
                for u, v, k, d in t.edges(keys=True, data=True):
                    assert (min(u, v), max(u, v), k) in valid_keys
                    assert d == {}
                    seen_keys.add(k)
            assert len(seen_keys) >= 2

    # Zero-weight parallel edge must never be chosen in multiplicative mode
    MG_zero = nx.MultiGraph()
    MG_zero.add_edge(0, 1, key="heavy", weight=10.0)
    MG_zero.add_edge(0, 1, key="zero", weight=0.0)
    MG_zero.add_edge(1, 2, key="bridge", weight=3.0)
    for seed in range(10):
        t = nx.random_spanning_tree(
            MG_zero, weight="weight", multiplicative=True, seed=seed
        )
        assert isinstance(t, nx.MultiGraph)
        assert nx.is_tree(t)
        chosen = {(min(u, v), max(u, v), k) for u, v, k in t.edges(keys=True)}
        assert chosen == {(0, 1, "heavy"), (1, 2, "bridge")}


def test_random_spanning_tree_disconnected_and_invalid_weights():
    pytest.importorskip("scipy")

    # Disconnected graphs -> NetworkXError
    for G in (
        nx.empty_graph(2),
        nx.Graph([(0, 1), (2, 3)]),
        nx.MultiGraph([(0, 1), (2, 3)]),
    ):
        for multiplicative in (True, False):
            with pytest.raises(nx.NetworkXError):
                nx.random_spanning_tree(G, multiplicative=multiplicative, seed=0)

    # {"weight": None} and string/bytes/buffer weights -> TypeError
    np = pytest.importorskip("numpy")
    for cls in (nx.Graph, nx.MultiGraph):
        for bad_type_w in (
            None,
            "2.5",
            "1",
            b"2.5",
            bytearray(b"2.5"),
            memoryview(b"2.5"),
            np.str_("2.5"),
            np.bytes_(b"2.5"),
            "abc",
        ):
            G_bad_type = cls()
            G_bad_type.add_edge(0, 1, weight=bad_type_w)
            G_bad_type.add_edge(1, 2, weight=1.0)
            for multiplicative in (True, False):
                with pytest.raises(TypeError):
                    nx.random_spanning_tree(
                        G_bad_type,
                        weight="weight",
                        multiplicative=multiplicative,
                        seed=0,
                    )

    # Negative, NaN, sNaN, +inf, -inf -> ValueError
    for bad_w in (-1, -0.5, math.nan, Decimal("sNaN"), math.inf, -math.inf):
        G_bad = nx.Graph([(0, 1, {"weight": bad_w}), (1, 2, {"weight": 1.0})])
        for multiplicative in (True, False):
            with pytest.raises(ValueError):
                nx.random_spanning_tree(
                    G_bad, weight="weight", multiplicative=multiplicative, seed=0
                )

    # All-zero weights -> ValueError (both modes)
    G_all_zero = nx.Graph([(0, 1, {"weight": 0.0}), (1, 2, {"weight": 0.0})])
    for multiplicative in (True, False):
        with pytest.raises(ValueError):
            nx.random_spanning_tree(
                G_all_zero, weight="weight", multiplicative=multiplicative, seed=0
            )

    # Zero-weight bridge -> ValueError in multiplicative mode, succeeds in additive mode
    G_zero_bridge = nx.Graph([(0, 1, {"weight": 0.0}), (1, 2, {"weight": 5.0})])
    with pytest.raises(ValueError):
        nx.random_spanning_tree(
            G_zero_bridge, weight="weight", multiplicative=True, seed=0
        )
    t_add = nx.random_spanning_tree(
        G_zero_bridge, weight="weight", multiplicative=False, seed=0
    )
    assert nx.is_tree(t_add)
    assert edges_equal(t_add.edges, [(0, 1), (1, 2)])

    # Non-bridge 0.0 edge succeeds cleanly in both modes
    G_zero_nonbridge = nx.Graph()
    G_zero_nonbridge.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 1.0), (0, 2, 0.0)])
    for seed in range(10):
        t_mult = nx.random_spanning_tree(
            G_zero_nonbridge, weight="weight", multiplicative=True, seed=seed
        )
        assert nx.is_tree(t_mult)
        assert edges_equal(t_mult.edges, [(0, 1), (1, 2)])

        t_add2 = nx.random_spanning_tree(
            G_zero_nonbridge, weight="weight", multiplicative=False, seed=seed
        )
        assert nx.is_tree(t_add2)

    # Zero-probability edge must not be picked even if RNG draws exact 0.0
    from random import Random

    class ZeroUniformRNG(Random):
        def shuffle(self, x):
            pass

        def uniform(self, a, b):
            return 0.0

    G_zero_first = nx.Graph()
    G_zero_first.add_weighted_edges_from([(0, 2, 0.0), (0, 1, 1.0), (1, 2, 1.0)])
    t_zero_rng = nx.random_spanning_tree(
        G_zero_first, weight="weight", multiplicative=True, seed=ZeroUniformRNG()
    )
    assert nx.is_tree(t_zero_rng)
    assert edges_equal(t_zero_rng.edges, [(0, 1), (1, 2)])


def test_random_spanning_tree_numeric_weight_promotion_and_overflow():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    valid_weights = [
        np.uint8(200),
        np.int8(100),
        np.float16(2.0),
        Decimal("2.5"),
        Fraction(3, 2),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for w in valid_weights:
            G = nx.Graph()
            G.add_weighted_edges_from([(0, 1, w), (1, 2, w), (0, 2, w)])
            for multiplicative in (True, False):
                t = nx.random_spanning_tree(
                    G, weight="weight", multiplicative=multiplicative, seed=0
                )
                assert nx.is_tree(t)
                assert nodes_equal(t.nodes, G.nodes)
                assert len(t.edges) == 2

    for big_w in (10**400, Fraction(10**400, 1)):
        G_big = nx.Graph([(0, 1, {"weight": big_w}), (1, 2, {"weight": 1.0})])
        for multiplicative in (True, False):
            with pytest.raises(ValueError):
                nx.random_spanning_tree(
                    G_big, weight="weight", multiplicative=multiplicative, seed=0
                )

    # Overflowing Decimal must preserve original value in ValueError message
    G_big_dec = nx.Graph(
        [(0, 1, {"weight": Decimal("1e400")}), (1, 2, {"weight": 1.0})]
    )
    for multiplicative in (True, False):
        with pytest.raises(ValueError, match=r"Decimal\('1E\+400'\)"):
            nx.random_spanning_tree(
                G_big_dec, weight="weight", multiplicative=multiplicative, seed=0
            )


def test_random_spanning_tree_extreme_scales_no_underflow_or_overflow():
    pytest.importorskip("numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. Underflow on normal probability weights (C_120 with w=0.001)
        G_small_prob = nx.cycle_graph(120)
        nx.set_edge_attributes(G_small_prob, 0.001, "w")
        t_prob = nx.random_spanning_tree(
            G_small_prob, weight="w", multiplicative=True, seed=0
        )
        assert nx.is_tree(t_prob)
        assert nodes_equal(t_prob.nodes, G_small_prob.nodes)

        # 2. Extreme underflow on small cycle (C_5 with w=1e-100) in both modes
        G_tiny = nx.cycle_graph(5)
        nx.set_edge_attributes(G_tiny, 1e-100, "w")
        for multiplicative in (True, False):
            t_tiny = nx.random_spanning_tree(
                G_tiny, weight="w", multiplicative=multiplicative, seed=0
            )
            assert nx.is_tree(t_tiny)
            assert nodes_equal(t_tiny.nodes, G_tiny.nodes)

        # 3. Overflow on large weights must preserve sampling distribution (no NaN)
        G_huge = nx.cycle_graph(5)
        nx.set_edge_attributes(G_huge, 1e100, "w")
        G_huge[0][1]["w"] = 1e96  # P(exclude (0,1)) = 10000 / 10004 = 99.96%
        excl = 0
        for s in range(200):
            t_huge = nx.random_spanning_tree(
                G_huge, weight="w", multiplicative=True, seed=s
            )
            assert nx.is_tree(t_huge)
            if not t_huge.has_edge(0, 1):
                excl += 1
        assert excl >= 195

        # 4. Near-max float64 weights (1e308) on C_5 and K_4 in both modes
        for G_max in (nx.cycle_graph(5), nx.complete_graph(4)):
            nx.set_edge_attributes(G_max, 1e308, "w")
            for multiplicative in (True, False):
                t_max = nx.random_spanning_tree(
                    G_max, weight="w", multiplicative=multiplicative, seed=0
                )
                assert nx.is_tree(t_max)
                assert nodes_equal(t_max.nodes, G_max.nodes)


def test_spanning_tree_iterator_disconnected_empty_and_directed():
    # Empty graphs yield nothing
    for cls in (nx.Graph, nx.MultiGraph):
        assert list(nx.SpanningTreeIterator(cls())) == []

    # Single-node graph still yields the single-node tree
    G1 = nx.Graph()
    G1.add_node(0)
    trees_1 = list(nx.SpanningTreeIterator(G1))
    assert len(trees_1) == 1
    assert nodes_equal(trees_1[0].nodes, [0])
    assert len(trees_1[0].edges) == 0

    # Disconnected graphs yield nothing (minimum=True and False)
    for G in (nx.empty_graph(3), nx.Graph([(0, 1), (2, 3)])):
        for minimum in (True, False):
            assert list(nx.SpanningTreeIterator(G, minimum=minimum)) == []

    # Disconnected graph with NaN still raises when ignore_nan=False, yields [] when True
    G_disc_nan = nx.Graph([(0, 1, {"weight": math.nan}), (2, 3, {"weight": 1.0})])
    with pytest.raises(ValueError):
        list(nx.SpanningTreeIterator(G_disc_nan, ignore_nan=False))
    assert list(nx.SpanningTreeIterator(G_disc_nan, ignore_nan=True)) == []

    # Connected graph disconnected after ignore_nan=True yields []
    G_nan_bridge = nx.Graph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": math.nan})])
    with pytest.raises(ValueError):
        list(nx.SpanningTreeIterator(G_nan_bridge, ignore_nan=False))
    assert list(nx.SpanningTreeIterator(G_nan_bridge, ignore_nan=True)) == []

    # Directed graphs raise NetworkXNotImplemented on both iterator and partition_spanning_tree
    for cls in (nx.DiGraph, nx.MultiDiGraph):
        for D in (cls(), cls([(0, 1), (1, 2)])):
            with pytest.raises(nx.NetworkXNotImplemented):
                nx.SpanningTreeIterator(D)
            with pytest.raises(nx.NetworkXNotImplemented):
                nx.partition_spanning_tree(D)

    # PEP 234: repeated next() after exhaustion raises StopIteration (not AttributeError)
    for G in (nx.cycle_graph(3), nx.Graph(), nx.empty_graph(2)):
        it = nx.SpanningTreeIterator(G)
        list(it)
        with pytest.raises(StopIteration):
            next(it)
        with pytest.raises(StopIteration):
            next(it)


def test_spanning_tree_iterator_exact_weights_and_inf_ordering():
    # (a) Huge integer weights (10**400) must not raise OverflowError
    base = 10**400
    G_big = nx.Graph()
    G_big.add_weighted_edges_from([(0, 1, base), (1, 2, base + 1), (0, 2, base + 2)])
    min_big_sums = [
        sum(d["weight"] for _, _, d in t.edges(data=True))
        for t in nx.SpanningTreeIterator(G_big, minimum=True)
    ]
    max_big_sums = [
        sum(d["weight"] for _, _, d in t.edges(data=True))
        for t in nx.SpanningTreeIterator(G_big, minimum=False)
    ]
    assert min_big_sums == [2 * base + 1, 2 * base + 2, 2 * base + 3]
    assert max_big_sums == [2 * base + 3, 2 * base + 2, 2 * base + 1]

    # (b) Mixed +inf / -inf / finite float weights on K4 (16 spanning trees)
    G_inf = nx.Graph()
    G_inf.add_weighted_edges_from(
        [
            (0, 1, math.inf),
            (1, 2, -math.inf),
            (2, 3, 1.0),
            (0, 3, 2.0),
            (1, 3, 4.0),
            (0, 2, 8.0),
        ]
    )
    for minimum in (True, False):
        trees = list(nx.SpanningTreeIterator(G_inf, minimum=minimum))
        assert len(trees) == 16
        assert all(nx.is_tree(t) and len(t) == 4 for t in trees)
        finite_sums = []
        for t in trees:
            s = sum(d["weight"] for _, _, d in t.edges(data=True))
            if math.isfinite(s):
                finite_sums.append(s)
        assert len(finite_sums) > 1
        assert finite_sums == sorted(finite_sums, reverse=not minimum)

    # (c) Decimal("Infinity") / Decimal("-Infinity") must not raise InvalidOperation
    G_dec = nx.Graph()
    G_dec.add_weighted_edges_from(
        [
            (0, 1, Decimal("Infinity")),
            (1, 2, Decimal("-Infinity")),
            (2, 3, Decimal("1")),
            (0, 3, Decimal("2")),
            (1, 3, Decimal("4")),
            (0, 2, Decimal("8")),
        ]
    )
    for minimum in (True, False):
        trees = list(nx.SpanningTreeIterator(G_dec, minimum=minimum))
        assert len(trees) == 16
        assert all(nx.is_tree(t) and len(t) == 4 for t in trees)
        finite_dec_sums = []
        for t in trees:
            wts = [d["weight"] for _, _, d in t.edges(data=True)]
            if all(w.is_finite() for w in wts):
                finite_dec_sums.append(sum(wts, Decimal("0")))
        assert len(finite_dec_sums) > 1
        assert finite_dec_sums == sorted(finite_dec_sums, reverse=not minimum)

    # (d) NumPy uint8 overflow & int8 negation overflow: zero warnings + exact ordering
    np = pytest.importorskip("numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        G_u8 = nx.Graph()
        G_u8.add_weighted_edges_from(
            [(0, 1, np.uint8(200)), (1, 2, np.uint8(100)), (0, 2, np.uint8(10))]
        )
        u8_min = [
            sum(int(d["weight"]) for _, _, d in t.edges(data=True))
            for t in nx.SpanningTreeIterator(G_u8, minimum=True)
        ]
        u8_max = [
            sum(int(d["weight"]) for _, _, d in t.edges(data=True))
            for t in nx.SpanningTreeIterator(G_u8, minimum=False)
        ]
        assert u8_min == [110, 210, 300]
        assert u8_max == [300, 210, 110]

        G_i8 = nx.Graph()
        G_i8.add_weighted_edges_from(
            [(0, 1, np.int8(-128)), (1, 2, np.int8(0)), (0, 2, np.int8(10))]
        )
        i8_min = [
            sum(int(d["weight"]) for _, _, d in t.edges(data=True))
            for t in nx.SpanningTreeIterator(G_i8, minimum=True)
        ]
        i8_max = [
            sum(int(d["weight"]) for _, _, d in t.edges(data=True))
            for t in nx.SpanningTreeIterator(G_i8, minimum=False)
        ]
        assert i8_min == [-128, -118, 10]
        assert i8_max == [10, -118, -128]
