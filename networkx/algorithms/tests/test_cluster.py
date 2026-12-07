import math
import warnings
from decimal import Decimal, FloatOperation, localcontext
from fractions import Fraction

import pytest

import networkx as nx


def test_square_clustering_adjacent_squares():
    G = nx.Graph([(1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 6), (5, 6)])
    # Corner nodes: C_4 == 0.5, central face nodes: C_4 = 1 / 3
    expected = {1: 0.5, 2: 0.5, 3: 1 / 3, 4: 1 / 3, 5: 0.5, 6: 0.5}
    assert nx.square_clustering(G) == expected


def test_square_clustering_2d_grid():
    G = nx.grid_2d_graph(3, 3)
    # Central node: 4 squares out of 20 potential
    expected = {
        (0, 0): 1 / 3,
        (0, 1): 0.25,
        (0, 2): 1 / 3,
        (1, 0): 0.25,
        (1, 1): 0.2,
        (1, 2): 0.25,
        (2, 0): 1 / 3,
        (2, 1): 0.25,
        (2, 2): 1 / 3,
    }
    assert nx.square_clustering(G) == expected


def test_square_clustering_multiple_squares_non_complete():
    """An example where all nodes are part of all squares, but not every node
    is connected to every other."""
    G = nx.Graph([(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (2, 4), (1, 5), (2, 5)])
    expected = {n: 1 for n in G}
    assert nx.square_clustering(G) == expected


class TestTriangles:
    def test_empty(self):
        G = nx.Graph()
        assert list(nx.triangles(G).values()) == []

    def test_path(self):
        G = nx.path_graph(10)
        assert list(nx.triangles(G).values()) == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        assert nx.triangles(G) == {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 0,
            5: 0,
            6: 0,
            7: 0,
            8: 0,
            9: 0,
        }

    def test_cubical(self):
        G = nx.cubical_graph()
        assert list(nx.triangles(G).values()) == [0, 0, 0, 0, 0, 0, 0, 0]
        assert nx.triangles(G, 1) == 0
        assert list(nx.triangles(G, [1, 2]).values()) == [0, 0]
        assert nx.triangles(G, 1) == 0
        assert nx.triangles(G, [1, 2]) == {1: 0, 2: 0}

    def test_k5(self):
        G = nx.complete_graph(5)
        assert list(nx.triangles(G).values()) == [6, 6, 6, 6, 6]
        assert sum(nx.triangles(G).values()) / 3 == 10
        assert nx.triangles(G, 1) == 6
        G.remove_edge(1, 2)
        assert list(nx.triangles(G).values()) == [5, 3, 3, 5, 5]
        assert nx.triangles(G, 1) == 3
        G.add_edge(3, 3)  # ignore self-edges
        assert list(nx.triangles(G).values()) == [5, 3, 3, 5, 5]
        assert nx.triangles(G, 3) == 5


def test_all_triangles_non_integer_nodes():
    G = nx.Graph()
    G.add_edges_from(
        [
            ("a", "b"),
            ("b", "c"),
            ("c", "a"),  # triangle: a-b-c
        ]
    )
    expected = {frozenset({"a", "b", "c"})}
    assert {frozenset(t) for t in nx.all_triangles(G)} == expected


def test_all_triangles_overlapping():
    G = nx.Graph()
    G.add_edges_from(
        [
            (0, 1),
            (1, 2),
            (2, 0),  # triangle: 0-1-2
            (0, 2),
            (2, 3),
            (3, 0),  # triangle: 0-2-3
        ]
    )
    expected = {frozenset({0, 1, 2}), frozenset({0, 2, 3})}
    assert {frozenset(t) for t in nx.all_triangles(G)} == expected


def test_all_triangles_subset():
    G = nx.Graph()
    G.add_edges_from(
        [
            (0, 1),
            (1, 2),
            (2, 0),  # triangle: 0-1-2
            (2, 3),
            (3, 4),
            (4, 2),  # triangle: 2-3-4
        ]
    )
    assert {frozenset(t) for t in nx.all_triangles(G, nbunch=[0, 1])} == {
        frozenset({0, 1, 2})
    }


def test_all_triangles_subset_empty():
    G = nx.Graph()
    G.add_edges_from(
        [
            (0, 1),
            (1, 2),
            (2, 0),  # triangle: 0-1-2
            (2, 3),
            (3, 4),
            (4, 2),  # triangle: 2-3-4
            (5, 2),
        ]
    )
    assert list(nx.all_triangles(G, nbunch=[5])) == []


def test_all_triangles_no_triangles():
    G = nx.path_graph(4)
    assert list(nx.all_triangles(G)) == []


def test_all_triangles_complete_graph_exact():
    G = nx.complete_graph(4)

    expected = {
        frozenset({0, 1, 2}),
        frozenset({0, 1, 3}),
        frozenset({0, 2, 3}),
        frozenset({1, 2, 3}),
    }

    assert {frozenset(t) for t in nx.all_triangles(G)} == expected


def test_all_triangles_directed_graph():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0)])
    with pytest.raises(nx.NetworkXNotImplemented):
        list(nx.all_triangles(G))


@pytest.mark.parametrize("graph_type", [nx.Graph, nx.MultiGraph])
def test_all_triangles_multiedges(graph_type):
    G = graph_type()
    G.add_edges_from([(0, 1), (0, 2), (1, 2), (1, 2)])
    assert {frozenset(t) for t in nx.all_triangles(G)} == {frozenset({0, 1, 2})}


class TestDirectedClustering:
    def test_clustering(self):
        G = nx.DiGraph()
        assert list(nx.clustering(G).values()) == []
        assert nx.clustering(G) == {}

    def test_path(self):
        G = nx.path_graph(10, create_using=nx.DiGraph())
        assert list(nx.clustering(G).values()) == [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert nx.clustering(G) == {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 0,
            5: 0,
            6: 0,
            7: 0,
            8: 0,
            9: 0,
        }
        assert nx.clustering(G, 0) == 0

    def test_k5(self):
        G = nx.complete_graph(5, create_using=nx.DiGraph())
        assert list(nx.clustering(G).values()) == [1, 1, 1, 1, 1]
        assert nx.average_clustering(G) == 1
        G.remove_edge(1, 2)
        assert list(nx.clustering(G).values()) == [
            11 / 12,
            1,
            1,
            11 / 12,
            11 / 12,
        ]
        assert nx.clustering(G, [1, 4]) == {1: 1, 4: 11 / 12}
        G.remove_edge(2, 1)
        assert list(nx.clustering(G).values()) == [
            5 / 6,
            1,
            1,
            5 / 6,
            5 / 6,
        ]
        assert nx.clustering(G, [1, 4]) == {1: 1, 4: 0.83333333333333337}
        assert nx.clustering(G, 4) == 5 / 6

    def test_triangle_and_edge(self):
        G = nx.cycle_graph(3, create_using=nx.DiGraph())
        G.add_edge(0, 4)
        assert nx.clustering(G)[0] == 1 / 6


class TestDirectedWeightedClustering:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")

    def test_clustering(self):
        G = nx.DiGraph()
        assert list(nx.clustering(G, weight="weight").values()) == []
        assert nx.clustering(G) == {}

    def test_path(self):
        G = nx.path_graph(10, create_using=nx.DiGraph())
        assert list(nx.clustering(G, weight="weight").values()) == [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert nx.clustering(G, weight="weight") == {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 0,
            5: 0,
            6: 0,
            7: 0,
            8: 0,
            9: 0,
        }

    def test_k5(self):
        G = nx.complete_graph(5, create_using=nx.DiGraph())
        assert list(nx.clustering(G, weight="weight").values()) == [1, 1, 1, 1, 1]
        assert nx.average_clustering(G, weight="weight") == 1
        G.remove_edge(1, 2)
        assert list(nx.clustering(G, weight="weight").values()) == [
            11 / 12,
            1,
            1,
            11 / 12,
            11 / 12,
        ]
        assert nx.clustering(G, [1, 4], weight="weight") == {1: 1, 4: 11 / 12}
        G.remove_edge(2, 1)
        assert list(nx.clustering(G, weight="weight").values()) == [
            5 / 6,
            1,
            1,
            5 / 6,
            5 / 6,
        ]
        assert nx.clustering(G, [1, 4], weight="weight") == {
            1: 1,
            4: 0.83333333333333337,
        }

    def test_triangle_and_edge(self):
        G = nx.cycle_graph(3, create_using=nx.DiGraph())
        G.add_edge(0, 4, weight=2)
        assert nx.clustering(G)[0] == 1 / 6
        # Relaxed comparisons to allow graphblas-algorithms to pass tests
        np.testing.assert_allclose(nx.clustering(G, weight="weight")[0], 1 / 12)
        np.testing.assert_allclose(nx.clustering(G, 0, weight="weight"), 1 / 12)


class TestWeightedClustering:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")

    def test_clustering(self):
        G = nx.Graph()
        assert list(nx.clustering(G, weight="weight").values()) == []
        assert nx.clustering(G) == {}

    def test_path(self):
        G = nx.path_graph(10)
        assert list(nx.clustering(G, weight="weight").values()) == [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert nx.clustering(G, weight="weight") == {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 0,
            5: 0,
            6: 0,
            7: 0,
            8: 0,
            9: 0,
        }

    def test_cubical(self):
        G = nx.cubical_graph()
        assert list(nx.clustering(G, weight="weight").values()) == [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert nx.clustering(G, 1) == 0
        assert list(nx.clustering(G, [1, 2], weight="weight").values()) == [0, 0]
        assert nx.clustering(G, 1, weight="weight") == 0
        assert nx.clustering(G, [1, 2], weight="weight") == {1: 0, 2: 0}

    def test_k5(self):
        G = nx.complete_graph(5)
        assert list(nx.clustering(G, weight="weight").values()) == [1, 1, 1, 1, 1]
        assert nx.average_clustering(G, weight="weight") == 1
        G.remove_edge(1, 2)
        assert list(nx.clustering(G, weight="weight").values()) == [
            5 / 6,
            1,
            1,
            5 / 6,
            5 / 6,
        ]
        assert nx.clustering(G, [1, 4], weight="weight") == {
            1: 1,
            4: 0.83333333333333337,
        }

    def test_triangle_and_edge(self):
        G = nx.cycle_graph(3)
        G.add_edge(0, 4, weight=2)
        assert nx.clustering(G)[0] == 1 / 3
        np.testing.assert_allclose(nx.clustering(G, weight="weight")[0], 1 / 6)
        np.testing.assert_allclose(nx.clustering(G, 0, weight="weight"), 1 / 6)

    def test_triangle_and_signed_edge(self):
        G = nx.cycle_graph(3)
        G.add_edge(0, 1, weight=-1)
        G.add_edge(3, 0, weight=0)
        assert nx.clustering(G)[0] == 1 / 3
        assert nx.clustering(G, weight="weight")[0] == -1 / 3


class TestClustering:
    @classmethod
    def setup_class(cls):
        pytest.importorskip("numpy")

    def test_clustering(self):
        G = nx.Graph()
        assert list(nx.clustering(G).values()) == []
        assert nx.clustering(G) == {}

    def test_path(self):
        G = nx.path_graph(10)
        assert list(nx.clustering(G).values()) == [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert nx.clustering(G) == {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 0,
            5: 0,
            6: 0,
            7: 0,
            8: 0,
            9: 0,
        }

    def test_cubical(self):
        G = nx.cubical_graph()
        assert list(nx.clustering(G).values()) == [0, 0, 0, 0, 0, 0, 0, 0]
        assert nx.clustering(G, 1) == 0
        assert list(nx.clustering(G, [1, 2]).values()) == [0, 0]
        assert nx.clustering(G, 1) == 0
        assert nx.clustering(G, [1, 2]) == {1: 0, 2: 0}

    def test_k5(self):
        G = nx.complete_graph(5)
        assert list(nx.clustering(G).values()) == [1, 1, 1, 1, 1]
        assert nx.average_clustering(G) == 1
        G.remove_edge(1, 2)
        assert list(nx.clustering(G).values()) == [
            5 / 6,
            1,
            1,
            5 / 6,
            5 / 6,
        ]
        assert nx.clustering(G, [1, 4]) == {1: 1, 4: 0.83333333333333337}

    def test_k5_signed(self):
        G = nx.complete_graph(5)
        assert list(nx.clustering(G).values()) == [1, 1, 1, 1, 1]
        assert nx.average_clustering(G) == 1
        G.remove_edge(1, 2)
        G.add_edge(0, 1, weight=-1)
        assert list(nx.clustering(G, weight="weight").values()) == [
            1 / 6,
            -1 / 3,
            1,
            3 / 6,
            3 / 6,
        ]


class TestTransitivity:
    def test_transitivity(self):
        G = nx.Graph()
        assert nx.transitivity(G) == 0

    def test_path(self):
        G = nx.path_graph(10)
        assert nx.transitivity(G) == 0

    def test_cubical(self):
        G = nx.cubical_graph()
        assert nx.transitivity(G) == 0

    def test_k5(self):
        G = nx.complete_graph(5)
        assert nx.transitivity(G) == 1
        G.remove_edge(1, 2)
        assert nx.transitivity(G) == 0.875

    def test_directed_and_multigraph_not_implemented(self):
        DG = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 1)])
        DG_cycle = nx.cycle_graph(3, create_using=nx.DiGraph)
        MG = nx.MultiGraph([(0, 1), (1, 2), (2, 0)])
        MDG = nx.MultiDiGraph([(0, 1), (1, 2), (2, 0)])
        for invalid in (
            nx.DiGraph(),
            DG,
            DG.reverse(),
            DG.reverse(copy=False),
            DG.subgraph([0, 1, 2]),
            DG_cycle,
            nx.MultiGraph(),
            MG,
            MG.subgraph([0, 1, 2]),
            nx.MultiDiGraph(),
            MDG,
            MDG.reverse(copy=False),
        ):
            with pytest.raises(nx.NetworkXNotImplemented):
                nx.transitivity(invalid)

        # Undirected views and self-loops remain supported
        assert nx.transitivity(DG.to_undirected(as_view=True)) == 1.0
        G = nx.complete_graph(4)
        G.add_edge(0, 0)
        assert nx.transitivity(G.subgraph([0, 1, 2])) == 1.0


class TestSquareClustering:
    def test_clustering(self):
        G = nx.Graph()
        assert list(nx.square_clustering(G).values()) == []
        assert nx.square_clustering(G) == {}

    def test_path(self):
        G = nx.path_graph(10)
        assert list(nx.square_clustering(G).values()) == [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert nx.square_clustering(G) == {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 0,
            5: 0,
            6: 0,
            7: 0,
            8: 0,
            9: 0,
        }

    def test_cubical(self):
        G = nx.cubical_graph()
        assert list(nx.square_clustering(G).values()) == [
            1 / 3,
            1 / 3,
            1 / 3,
            1 / 3,
            1 / 3,
            1 / 3,
            1 / 3,
            1 / 3,
        ]
        assert list(nx.square_clustering(G, [1, 2]).values()) == [1 / 3, 1 / 3]
        assert nx.square_clustering(G, [1])[1] == 1 / 3
        assert nx.square_clustering(G, 1) == 1 / 3
        assert nx.square_clustering(G, [1, 2]) == {1: 1 / 3, 2: 1 / 3}

    def test_k5(self):
        G = nx.complete_graph(5)
        assert list(nx.square_clustering(G).values()) == [1, 1, 1, 1, 1]

    def test_bipartite_k5(self):
        G = nx.complete_bipartite_graph(5, 5)
        assert list(nx.square_clustering(G).values()) == [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

    def test_lind_square_clustering(self):
        """Test C4 for figure 1 Lind et al (2005)"""
        G = nx.Graph(
            [
                (1, 2),
                (1, 3),
                (1, 6),
                (1, 7),
                (2, 4),
                (2, 5),
                (3, 4),
                (3, 5),
                (6, 7),
                (7, 8),
                (6, 8),
                (7, 9),
                (7, 10),
                (6, 11),
                (6, 12),
                (2, 13),
                (2, 14),
                (3, 15),
                (3, 16),
            ]
        )
        G1 = G.subgraph([1, 2, 3, 4, 5, 13, 14, 15, 16])
        G2 = G.subgraph([1, 6, 7, 8, 9, 10, 11, 12])
        assert nx.square_clustering(G, [1])[1] == 3 / 43
        assert nx.square_clustering(G1, [1])[1] == 2 / 6
        assert nx.square_clustering(G2, [1])[1] == 1 / 5

    def test_peng_square_clustering(self):
        """Test eq2 for figure 1 Peng et al (2008)"""
        # Example graph from figure 1b
        G = nx.Graph([(1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (3, 6)])
        # From table 1, row 2
        expected = {1: 1 / 3, 2: 1, 3: 0.2, 4: 1 / 3, 5: 0, 6: 0}
        assert nx.square_clustering(G) == expected

    def test_self_loops_square_clustering(self):
        G = nx.path_graph(5)
        assert nx.square_clustering(G) == {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
        G.add_edges_from([(0, 0), (1, 1), (2, 2)])
        assert nx.square_clustering(G) == {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}


class TestAverageClustering:
    @classmethod
    def setup_class(cls):
        pytest.importorskip("numpy")

    def test_empty(self):
        G = nx.Graph()
        with pytest.raises(ZeroDivisionError):
            nx.average_clustering(G)

    def test_average_clustering(self):
        G = nx.cycle_graph(3)
        G.add_edge(2, 3)
        assert nx.average_clustering(G) == (1 + 1 + 1 / 3) / 4
        assert nx.average_clustering(G, count_zeros=True) == (1 + 1 + 1 / 3) / 4
        assert nx.average_clustering(G, count_zeros=False) == (1 + 1 + 1 / 3) / 3
        assert nx.average_clustering(G, [1, 2, 3]) == (1 + 1 / 3) / 3
        assert nx.average_clustering(G, [1, 2, 3], count_zeros=True) == (1 + 1 / 3) / 3
        assert nx.average_clustering(G, [1, 2, 3], count_zeros=False) == (1 + 1 / 3) / 2

    def test_average_clustering_signed(self):
        G = nx.cycle_graph(3)
        G.add_edge(2, 3)
        G.add_edge(0, 1, weight=-1)
        assert nx.average_clustering(G, weight="weight") == (-1 - 1 - 1 / 3) / 4
        assert (
            nx.average_clustering(G, weight="weight", count_zeros=True)
            == (-1 - 1 - 1 / 3) / 4
        )
        assert (
            nx.average_clustering(G, weight="weight", count_zeros=False)
            == (-1 - 1 - 1 / 3) / 3
        )


class TestDirectedAverageClustering:
    @classmethod
    def setup_class(cls):
        pytest.importorskip("numpy")

    def test_empty(self):
        G = nx.DiGraph()
        with pytest.raises(ZeroDivisionError):
            nx.average_clustering(G)

    def test_average_clustering(self):
        G = nx.cycle_graph(3, create_using=nx.DiGraph())
        G.add_edge(2, 3)
        assert nx.average_clustering(G) == (1 + 1 + 1 / 3) / 8
        assert nx.average_clustering(G, count_zeros=True) == (1 + 1 + 1 / 3) / 8
        assert nx.average_clustering(G, count_zeros=False) == (1 + 1 + 1 / 3) / 6
        assert nx.average_clustering(G, [1, 2, 3]) == (1 + 1 / 3) / 6
        assert nx.average_clustering(G, [1, 2, 3], count_zeros=True) == (1 + 1 / 3) / 6
        assert nx.average_clustering(G, [1, 2, 3], count_zeros=False) == (1 + 1 / 3) / 4


class TestGeneralizedDegree:
    def test_generalized_degree(self):
        G = nx.Graph()
        assert nx.generalized_degree(G) == {}

    def test_path(self):
        G = nx.path_graph(5)
        assert nx.generalized_degree(G, 0) == {0: 1}
        assert nx.generalized_degree(G, 1) == {0: 2}

    def test_cubical(self):
        G = nx.cubical_graph()
        assert nx.generalized_degree(G, 0) == {0: 3}

    def test_k5(self):
        G = nx.complete_graph(5)
        assert nx.generalized_degree(G, 0) == {3: 4}
        G.remove_edge(0, 1)
        assert nx.generalized_degree(G, 0) == {2: 3}
        assert nx.generalized_degree(G, [1, 2]) == {1: {2: 3}, 2: {2: 2, 3: 2}}
        assert nx.generalized_degree(G) == {
            0: {2: 3},
            1: {2: 3},
            2: {2: 2, 3: 2},
            3: {2: 2, 3: 2},
            4: {2: 2, 3: 2},
        }


def test_triangles_multigraph_nodes_parity():
    MG = nx.MultiGraph()
    MG.add_edges_from(
        [
            (0, 1),
            (0, 1),
            (1, 2),
            (1, 2),
            (1, 2),
            (0, 2),
            (0, 3),
            (0, 3),
            (1, 3),
            (0, 0),
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
        ]
    )
    MG.add_node(5)

    expected = nx.triangles(MG)
    assert expected == {0: 2, 1: 2, 2: 1, 3: 1, 4: 0, 5: 0}

    for n, count in expected.items():
        assert nx.triangles(MG, n) == count
    assert nx.triangles(MG, [0, 1, 4]) == {0: 2, 1: 2, 4: 0}
    assert nx.triangles(MG, (n for n in [0, 2, 5])) == {0: 2, 2: 1, 5: 0}
    assert nx.triangles(MG, []) == {}

    with pytest.raises(nx.NetworkXNotImplemented):
        nx.clustering(MG)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.transitivity(MG)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.generalized_degree(MG)


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_zero_weights(graph_cls):
    G = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G.edges(data=True):
        d["weight"] = 0
    assert nx.clustering(G, weight="weight") == {0: 0, 1: 0, 2: 0}
    assert nx.clustering(G, 0, weight="weight") == 0

    G_single = graph_cls()
    G_single.add_edge(0, 1, weight=0)
    assert nx.clustering(G_single, weight="weight") == {0: 0, 1: 0}

    G_bool = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_bool.edges(data=True):
        d["weight"] = False
    assert nx.clustering(G_bool, weight="weight") == {0: 0, 1: 0, 2: 0}

    G_signed_zero = graph_cls()
    G_signed_zero.add_edge(0, 1, weight=-2)
    G_signed_zero.add_edge(1, 2, weight=-1)
    G_signed_zero.add_edge(2, 0, weight=0)
    assert nx.clustering(G_signed_zero, weight="weight") == {0: 0, 1: 0, 2: 0}


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_signed_normalization(graph_cls):
    for val in (-1, -2):
        G = nx.complete_graph(3, create_using=graph_cls)
        for _, _, d in G.edges(data=True):
            d["weight"] = val
        assert nx.clustering(G, weight="weight") == {0: -1.0, 1: -1.0, 2: -1.0}

    G_mixed = graph_cls()
    G_mixed.add_edge(0, 1, weight=-2)
    G_mixed.add_edge(1, 2, weight=1)
    G_mixed.add_edge(2, 0, weight=1)
    expected = -math.cbrt(0.25) if graph_cls is nx.Graph else -0.5 * math.cbrt(0.25)
    res = nx.clustering(G_mixed, weight="weight")
    for n in (0, 1, 2):
        assert res[n] == pytest.approx(expected)
        assert -1.0 <= res[n] <= 1.0

    np = pytest.importorskip("numpy")
    G_int8 = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_int8.edges(data=True):
        d["weight"] = np.int8(-128)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert nx.clustering(G_int8, weight="weight") == {0: -1.0, 1: -1.0, 2: -1.0}


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    "loop_weight", [1000, float("inf"), None, Decimal("NaN"), Decimal("sNaN")]
)
def test_weighted_clustering_ignores_self_loop_weights(graph_cls, loop_weight):
    G = nx.complete_graph(3, create_using=graph_cls)
    G.add_edge(0, 0, weight=loop_weight)
    assert nx.clustering(G, weight="weight") == {0: 1.0, 1: 1.0, 2: 1.0}

    G_only_loop = graph_cls()
    G_only_loop.add_edge(0, 0, weight=loop_weight)
    assert nx.clustering(G_only_loop, weight="weight") == {0: 0}


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_decimal_fraction_and_underflow(graph_cls):
    G_dec = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_dec.edges(data=True):
        d["weight"] = Decimal("3.0")
    G_dec[0][1]["weight"] = Decimal("1.5")
    if graph_cls is nx.DiGraph:
        G_dec[1][0]["weight"] = Decimal("1.5")
    expected_dec = math.cbrt(0.5)
    assert nx.clustering(G_dec, 0, weight="weight") == pytest.approx(expected_dec)

    G_frac = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_frac.edges(data=True):
        d["weight"] = Fraction(2, 3)
    G_frac[0][1]["weight"] = Fraction(1, 3)
    if graph_cls is nx.DiGraph:
        G_frac[1][0]["weight"] = Fraction(1, 3)
    assert nx.clustering(G_frac, 0, weight="weight") == pytest.approx(expected_dec)

    G_huge = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_huge.edges(data=True):
        d["weight"] = 10**400
    assert nx.clustering(G_huge, weight="weight") == {0: 1.0, 1: 1.0, 2: 1.0}
    G_huge.add_edge(3, 4, weight=1.0)
    assert nx.clustering(G_huge, 0, weight="weight") == 1.0

    G_underflow = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_underflow.edges(data=True):
        d["weight"] = 1e-120
    G_underflow.add_edge(3, 4, weight=1.0)
    assert nx.clustering(G_underflow, 0, weight="weight") == pytest.approx(
        1e-120, rel=1e-12, abs=0
    )

    np = pytest.importorskip("numpy")
    G_f16 = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_f16.edges(data=True):
        d["weight"] = np.float16(1e-3)
    G_f16.add_edge(3, 4, weight=np.float16(1.0))
    assert nx.clustering(G_f16, 0, weight="weight") == pytest.approx(
        float(np.float16(1e-3)), rel=1e-12, abs=0
    )

    G_f32 = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_f32.edges(data=True):
        d["weight"] = np.float32(1e-20)
    G_f32.add_edge(3, 4, weight=np.float32(1.0))
    assert nx.clustering(G_f32, 0, weight="weight") == pytest.approx(
        float(np.float32(1e-20)), rel=1e-12, abs=0
    )


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_subnormal_precision(graph_cls):
    for w in (2e-108, -2e-108):
        G_sub = nx.complete_graph(3, create_using=graph_cls)
        for _, _, d in G_sub.edges(data=True):
            d["weight"] = w
        G_sub.add_edge(2, 3, weight=1.0)
        assert nx.clustering(G_sub, 0, weight="weight") == pytest.approx(
            w, rel=1e-12, abs=0
        )

    G_asym = nx.complete_graph(3, create_using=graph_cls)
    for u, v in [(0, 1), (1, 2)]:
        G_asym[u][v]["weight"] = 1e-160
        if graph_cls is nx.DiGraph:
            G_asym[v][u]["weight"] = 1e-160
    G_asym[2][0]["weight"] = 1.0
    if graph_cls is nx.DiGraph:
        G_asym[0][2]["weight"] = 1.0
    assert nx.clustering(G_asym, 0, weight="weight") == pytest.approx(
        10.0 ** (-320 / 3), rel=1e-12, abs=0
    )


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_mixed_decimal_fraction_float(graph_cls):
    for first, rest in [
        (Decimal("1e400"), Fraction(10**400, 1)),
        (Fraction(10**400, 1), Decimal("1e400")),
    ]:
        G = graph_cls()
        G.add_edge(0, 1, weight=first)
        G.add_edge(1, 2, weight=rest)
        G.add_edge(2, 0, weight=rest)
        if graph_cls is nx.DiGraph:
            G.add_edge(1, 0, weight=first)
            G.add_edge(2, 1, weight=rest)
            G.add_edge(0, 2, weight=rest)
        assert nx.clustering(G, weight="weight") == {0: 1.0, 1: 1.0, 2: 1.0}

    G_large_dec = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_large_dec.edges(data=True):
        d["weight"] = 1e308
    G_large_dec.add_edge(2, 3, weight=Decimal("1e400"))
    assert nx.clustering(G_large_dec, 0, weight="weight") == pytest.approx(
        1e-92, rel=1e-12, abs=0
    )

    G_tiny_subnormal = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_tiny_subnormal.edges(data=True):
        d["weight"] = Decimal("1e-400")
    G_tiny_subnormal.add_edge(2, 3, weight=1e-320)
    res_tiny = nx.clustering(G_tiny_subnormal, 0, weight="weight")
    expected_tiny = float(Decimal("1e-400") / Decimal.from_float(1e-320))
    assert res_tiny == pytest.approx(expected_tiny, rel=1e-12, abs=0)
    assert res_tiny == pytest.approx(1e-80, rel=1e-4, abs=0)

    G_tiny_normal = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_tiny_normal.edges(data=True):
        d["weight"] = Decimal("1e-400")
    G_tiny_normal.add_edge(2, 3, weight=1e-300)
    assert nx.clustering(G_tiny_normal, 0, weight="weight") == pytest.approx(
        1e-100, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("zero_weight", [0.0, -0.0])
def test_weighted_clustering_fraction_underflow_with_zero_float(graph_cls, zero_weight):
    G = graph_cls()
    tiny = Fraction(1, 10**400)
    G.add_edge(0, 1, weight=tiny)
    G.add_edge(1, 2, weight=tiny)
    G.add_edge(2, 0, weight=zero_weight)
    if graph_cls is nx.DiGraph:
        G.add_edge(1, 0, weight=tiny)
        G.add_edge(2, 1, weight=tiny)
        G.add_edge(0, 2, weight=zero_weight)
    assert nx.clustering(G, weight="weight") == {0: 0.0, 1: 0.0, 2: 0.0}


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_mixed_fraction_float_precision(graph_cls):
    G_tiny = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_tiny.edges(data=True):
        d["weight"] = Fraction(1, 10**400)
    G_tiny.add_edge(2, 3, weight=1e-300)
    expected_tiny = float(Fraction(1, 10**400) / Fraction(1e-300))
    assert nx.clustering(G_tiny, 0, weight="weight") == pytest.approx(
        expected_tiny, rel=1e-12, abs=0
    )

    G_sub_max = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_sub_max.edges(data=True):
        d["weight"] = Fraction(1, 10**324)
    G_sub_max.add_edge(2, 3, weight=5e-324)
    expected_sub_max = float(Fraction(1, 10**324) / Fraction(5e-324))
    assert nx.clustering(G_sub_max, 0, weight="weight") == pytest.approx(
        expected_sub_max, rel=1e-12, abs=0
    )

    G_frac_max = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_frac_max.edges(data=True):
        d["weight"] = 5e-324
    G_frac_max.add_edge(2, 3, weight=Fraction(1, 10**323))
    expected_frac_max = float(Fraction(5e-324) / Fraction(1, 10**323))
    assert nx.clustering(G_frac_max, 0, weight="weight") == pytest.approx(
        expected_frac_max, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    ("small", "big", "expected"),
    [
        # int ratios that underflow float64 before cube root
        pytest.param(1, 10**350, 10.0 ** (-350 / 3), id="int-1e-350"),
        pytest.param(-1, 10**350, -(10.0 ** (-350 / 3)), id="int-neg-1e-350"),
        pytest.param(1, 10**800, 10.0 ** (-800 / 3), id="int-1e-800"),
        pytest.param(1, 10**5000, 0.0, id="int-1e-5000"),
        # Decimal ratios that underflow float64 before cube root
        pytest.param(
            Decimal("1e-350"), Decimal("1"), 10.0 ** (-350 / 3), id="dec-1e-350"
        ),
        pytest.param(
            Decimal("-1e-800"), Decimal("1"), -(10.0 ** (-800 / 3)), id="dec-neg-1e-800"
        ),
        pytest.param(Decimal("1e-999999"), Decimal("1"), 0.0, id="dec-1e-999999"),
        pytest.param(Decimal("1e-400"), 1.0, 10.0 ** (-400 / 3), id="dec-float-1e-400"),
        # Fraction ratios that underflow float64 before cube root
        pytest.param(
            Fraction(1, 10**350), Fraction(1), 10.0 ** (-350 / 3), id="frac-1e-350"
        ),
        pytest.param(
            Fraction(-1, 10**800),
            Fraction(1),
            -(10.0 ** (-800 / 3)),
            id="frac-neg-1e-800",
        ),
        pytest.param(
            Fraction(1, 10**400), 1.0, 10.0 ** (-400 / 3), id="frac-float-1e-400"
        ),
        # Mixed Decimal/Fraction and extreme float/float ratios
        pytest.param(
            Decimal("1e-400"), Fraction(1), 10.0 ** (-400 / 3), id="dec-frac-1e-400"
        ),
        pytest.param(
            Fraction(1, 10**400),
            Decimal("1"),
            10.0 ** (-400 / 3),
            id="frac-dec-1e-400",
        ),
        pytest.param(Decimal("1e-999999"), Fraction(1), 0.0, id="dec-frac-1e-999999"),
        pytest.param(1e-300, 1e300, 1e-200, id="float-1e-600"),
        pytest.param(-1e-300, 1e300, -1e-200, id="float-neg-1e-600"),
    ],
)
def test_weighted_clustering_ratio_underflow_before_cbrt(
    graph_cls, small, big, expected
):
    G = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G.edges(data=True):
        d["weight"] = big
    G[0][2]["weight"] = small
    if graph_cls is nx.DiGraph:
        G[2][0]["weight"] = small
    res = nx.clustering(G, weight="weight")
    for n in (0, 1, 2):
        assert res[n] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_multi_tiny_edges_underflow(graph_cls):
    # Two tiny edges + one max edge: (1e-400 * 1e-400 * 1)**(1/3) = 10**(-800/3)
    G_two = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_two.edges(data=True):
        d["weight"] = 10**400
    for u, v in [(0, 1), (1, 2)]:
        G_two[u][v]["weight"] = 1
        if graph_cls is nx.DiGraph:
            G_two[v][u]["weight"] = 1
    assert nx.clustering(G_two, 0, weight="weight") == pytest.approx(
        10.0 ** (-800 / 3), rel=1e-12, abs=0
    )

    # All three edges tiny (1 vs 10**600 on disconnected edge): genuinely underflows to 0.0
    G_all = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_all.edges(data=True):
        d["weight"] = 1
    G_all.add_edge(3, 4, weight=10**600)
    assert nx.clustering(G_all, 0, weight="weight") == 0.0


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    ("small", "big", "expected"),
    [
        pytest.param(3, 2**3226, 5e-324, id="int-3-div-2p3226"),
        pytest.param(-3, 2**3226, -5e-324, id="int-neg3-div-2p3226"),
        pytest.param(Decimal("1e-970"), Decimal("1"), 5e-324, id="dec-1e-970"),
        pytest.param(Decimal("-1e-970"), Decimal("1"), -5e-324, id="dec-neg-1e-970"),
        pytest.param(Decimal("1e-970"), Fraction(1), 5e-324, id="dec-frac-1e-970"),
        pytest.param(Decimal("2e-971"), Decimal("1"), 5e-324, id="dec-2e-971"),
    ],
)
def test_weighted_clustering_subnormal_cbrt_no_flush(graph_cls, small, big, expected):
    G = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G.edges(data=True):
        d["weight"] = big
    G[0][2]["weight"] = small
    if graph_cls is nx.DiGraph:
        G[2][0]["weight"] = small
    res = nx.clustering(G, weight="weight")
    for n in (0, 1, 2):
        assert res[n] == expected


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_custom_numeric_extreme_weights(graph_cls):
    class _CustomNum:
        def __init__(self, value):
            self.value = value

        def __abs__(self):
            return _CustomNum(abs(self.value))

        def __neg__(self):
            return _CustomNum(-self.value)

        def __float__(self):
            return float(self.value)

        def __eq__(self, other):
            rhs = other.value if isinstance(other, _CustomNum) else other
            return self.value == rhs

        def __lt__(self, other):
            rhs = other.value if isinstance(other, _CustomNum) else other
            return self.value < rhs

        def __gt__(self, other):
            rhs = other.value if isinstance(other, _CustomNum) else other
            return self.value > rhs

    G_overflow = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_overflow.edges(data=True):
        d["weight"] = 10**400
    G_overflow[0][2]["weight"] = _CustomNum(1.0)
    if graph_cls is nx.DiGraph:
        G_overflow[2][0]["weight"] = _CustomNum(1.0)
    res_overflow = nx.clustering(G_overflow, weight="weight")
    for n in (0, 1, 2):
        assert math.isfinite(res_overflow[n])
        assert res_overflow[n] == pytest.approx(10.0 ** (-400 / 3), rel=1e-12, abs=0)

    G_zero = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G_zero.edges(data=True):
        d["weight"] = Decimal("1e-350")
    G_zero[0][2]["weight"] = _CustomNum(Fraction(1, 10**400))
    if graph_cls is nx.DiGraph:
        G_zero[2][0]["weight"] = _CustomNum(Fraction(1, 10**400))
    assert nx.clustering(G_zero, weight="weight") == {0: 0.0, 1: 0.0, 2: 0.0}


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_mixed_decimal_float_with_float_operation_trap(graph_cls):
    cases = [
        (Decimal("2.0"), 1.0, math.cbrt(0.5)),
        (1.0, Decimal("2.0"), math.cbrt(0.25)),
        (Decimal("1.0"), 2.0, math.cbrt(0.25)),
        (2.0, Decimal("1.0"), math.cbrt(0.5)),
        (Decimal("2.0"), -2.0, -1.0),
        (-2.0, Decimal("2.0"), 1.0),
    ]
    with localcontext() as ctx:
        ctx.traps[FloatOperation] = True
        for first, other, expected in cases:
            G = graph_cls()
            G.add_edge(0, 1, weight=first)
            G.add_edge(1, 2, weight=other)
            G.add_edge(2, 0, weight=first)
            if graph_cls is nx.DiGraph:
                G.add_edge(1, 0, weight=first)
                G.add_edge(2, 1, weight=other)
                G.add_edge(0, 2, weight=first)
            res = nx.clustering(G, 0, weight="weight")
            assert res == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_empty_string_weight_attr(graph_cls):
    G = nx.complete_graph(3, create_using=graph_cls)
    for _, _, d in G.edges(data=True):
        d[""] = 1.0
    G[0][1][""] = 2.0
    if graph_cls is nx.DiGraph:
        G[1][0][""] = 2.0
    expected = math.cbrt(0.25)
    assert nx.clustering(G, 0, weight="") == pytest.approx(expected, rel=1e-12, abs=0)
    assert nx.average_clustering(G, weight="") == pytest.approx(
        expected, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    "bad_weight",
    [
        None,
        float("nan"),
        Decimal("NaN"),
        Decimal("sNaN"),
        float("inf"),
        float("-inf"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
@pytest.mark.parametrize("bad_first", [True, False])
def test_weighted_clustering_none_nan_inf(graph_cls, bad_weight, bad_first):
    G = graph_cls()
    edges = [(0, 1, bad_weight), (1, 2, 1.0), (2, 0, 1.0)]
    if not bad_first:
        edges = [(1, 2, 1.0), (2, 0, 1.0), (0, 1, bad_weight)]
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)
    with pytest.raises(nx.NetworkXError):
        nx.clustering(G, weight="weight")


def test_average_clustering_singleton_and_nan_count_zeros(monkeypatch):
    G = nx.cycle_graph(3)
    assert nx.average_clustering(G, 0) == 1.0
    assert nx.average_clustering(G, 0, count_zeros=False) == 1.0

    DG = nx.complete_graph(3, create_using=nx.DiGraph)
    assert nx.average_clustering(DG, 0) == 1.0

    P = nx.path_graph(3)
    assert nx.average_clustering(P, 0) == 0.0
    with pytest.raises(ZeroDivisionError):
        nx.average_clustering(P, 0, count_zeros=False)

    monkeypatch.setattr(
        nx.algorithms.cluster,
        "clustering",
        lambda G, nodes=None, weight=None: {0: 1.0, 1: float("nan"), 2: 0.0},
    )
    assert math.isnan(nx.average_clustering(G, count_zeros=False))


@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
def test_square_clustering_directed_raises(graph_cls):
    G = graph_cls([(0, 1), (0, 2), (1, 3), (2, 3), (1, 0), (2, 0), (3, 1), (3, 2)])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.square_clustering(G)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.square_clustering(graph_cls())


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_weighted_clustering_signed_cancellation(graph_cls):
    G = graph_cls()
    triangles = [
        ((0, 1), (1, 2), (2, 0), 1.0),
        ((0, 3), (3, 4), (4, 0), 1e-20),
        ((0, 5), (5, 6), (6, 0), -1.0),
    ]
    for e1, e2, e3, w in triangles:
        for u, v in (e1, e2, e3):
            G.add_edge(u, v, weight=w)
            if graph_cls is nx.DiGraph:
                G.add_edge(v, u, weight=w)

    expected = (2 * 1e-20 / 30) if graph_cls is nx.Graph else (1e-20 / 15)
    assert nx.clustering(G, 0, weight="weight") == pytest.approx(
        expected, rel=1e-12, abs=0
    )

    if graph_cls is nx.DiGraph:
        # Cancellation spanning incoming-only (ipreds) and outgoing-only (isuccs) triangles
        DG = nx.DiGraph()
        DG.add_weighted_edges_from(
            [
                (1, 0, 1.0),
                (2, 0, 1.0),
                (1, 2, 1.0),
                (3, 0, 1e-20),
                (4, 0, 1e-20),
                (3, 4, 1e-20),
                (0, 5, -1.0),
                (0, 6, -1.0),
                (5, 6, -1.0),
            ]
        )
        # 2 directed triangles per motif, total_degree=6, bidirectional=0 -> denom = 60
        assert nx.clustering(DG, 0, weight="weight") == pytest.approx(
            2 * 1e-20 / 60, rel=1e-12, abs=0
        )


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    "weights",
    [
        (1.0, 1e-20, 1e-40, -1.0, -1e-20),
        (1.0, 1e-20, 1e-40, -1e-20, -1.0),
    ],
)
def test_average_clustering_signed_three_scale_cancellation(graph_cls, weights):
    G = graph_cls()
    for idx, w in enumerate(weights):
        a, b, c = 3 * idx, 3 * idx + 1, 3 * idx + 2
        for u, v in ((a, b), (b, c), (c, a)):
            G.add_edge(u, v, weight=w)
            if graph_cls is nx.DiGraph:
                G.add_edge(v, u, weight=w)

    expected = 2e-41
    assert nx.average_clustering(G, weight="weight") == pytest.approx(
        expected, rel=1e-12, abs=0
    )
    G.add_node("isolated")
    assert nx.average_clustering(
        G, weight="weight", count_zeros=False
    ) == pytest.approx(expected, rel=1e-12, abs=0)


def test_average_clustering_nonfinite_fallback(monkeypatch):
    G = nx.cycle_graph(3)
    monkeypatch.setattr(
        nx.algorithms.cluster,
        "clustering",
        lambda G, nodes=None, weight=None: {0: float("inf"), 1: float("-inf")},
    )
    assert math.isnan(nx.average_clustering(G))

    monkeypatch.setattr(
        nx.algorithms.cluster,
        "clustering",
        lambda G, nodes=None, weight=None: {0: float("inf"), 1: 1.0},
    )
    assert math.isinf(nx.average_clustering(G)) and nx.average_clustering(G) > 0
