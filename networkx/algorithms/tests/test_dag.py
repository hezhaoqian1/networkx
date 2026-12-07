from collections import deque
from itertools import combinations, permutations

import pytest

import networkx as nx
from networkx.utils import edges_equal, pairwise


# Recipe from the itertools documentation.
def _consume(iterator):
    "Consume the iterator entirely."
    # Feed the entire iterator into a zero-length deque.
    deque(iterator, maxlen=0)


class TestDagLongestPath:
    """Unit tests computing the longest path in a directed acyclic graph."""

    def test_empty(self):
        G = nx.DiGraph()
        assert nx.dag_longest_path(G) == []

    def test_unweighted1(self):
        edges = [(1, 2), (2, 3), (2, 4), (3, 5), (5, 6), (3, 7)]
        G = nx.DiGraph(edges)
        assert nx.dag_longest_path(G) == [1, 2, 3, 5, 6]

    def test_unweighted2(self):
        edges = [(1, 2), (2, 3), (3, 4), (4, 5), (1, 3), (1, 5), (3, 5)]
        G = nx.DiGraph(edges)
        assert nx.dag_longest_path(G) == [1, 2, 3, 4, 5]

    def test_weighted(self):
        G = nx.DiGraph()
        edges = [(1, 2, -5), (2, 3, 1), (3, 4, 1), (4, 5, 0), (3, 5, 4), (1, 6, 2)]
        G.add_weighted_edges_from(edges)
        assert nx.dag_longest_path(G) == [2, 3, 5]

    def test_undirected_not_implemented(self):
        G = nx.Graph()
        pytest.raises(nx.NetworkXNotImplemented, nx.dag_longest_path, G)

    def test_unorderable_nodes(self):
        """Tests that computing the longest path does not depend on
        nodes being orderable.

        For more information, see issue #1989.

        """
        # Create the directed path graph on four nodes in a diamond shape,
        # with nodes represented as (unorderable) Python objects.
        nodes = [object() for n in range(4)]
        G = nx.DiGraph()
        G.add_edge(nodes[0], nodes[1])
        G.add_edge(nodes[0], nodes[2])
        G.add_edge(nodes[2], nodes[3])
        G.add_edge(nodes[1], nodes[3])

        # this will raise NotImplementedError when nodes need to be ordered
        nx.dag_longest_path(G)

    def test_multigraph_unweighted(self):
        edges = [(1, 2), (2, 3), (2, 3), (3, 4), (4, 5), (1, 3), (1, 5), (3, 5)]
        G = nx.MultiDiGraph(edges)
        assert nx.dag_longest_path(G) == [1, 2, 3, 4, 5]

    def test_multigraph_weighted(self):
        G = nx.MultiDiGraph()
        edges = [
            (1, 2, 2),
            (2, 3, 2),
            (1, 3, 1),
            (1, 3, 5),
            (1, 3, 2),
        ]
        G.add_weighted_edges_from(edges)
        assert nx.dag_longest_path(G) == [1, 3]

    def test_multigraph_weighted_default_weight(self):
        G = nx.MultiDiGraph([(1, 2), (2, 3)])  # Unweighted edges
        G.add_weighted_edges_from([(1, 3, 1), (1, 3, 5), (1, 3, 2)])

        # Default value for default weight is 1
        assert nx.dag_longest_path(G) == [1, 3]
        assert nx.dag_longest_path(G, default_weight=3) == [1, 2, 3]


class TestDagLongestPathLength:
    """Unit tests for computing the length of a longest path in a
    directed acyclic graph.

    """

    def test_unweighted(self):
        edges = [(1, 2), (2, 3), (2, 4), (3, 5), (5, 6), (5, 7)]
        G = nx.DiGraph(edges)
        assert nx.dag_longest_path_length(G) == 4

        edges = [(1, 2), (2, 3), (3, 4), (4, 5), (1, 3), (1, 5), (3, 5)]
        G = nx.DiGraph(edges)
        assert nx.dag_longest_path_length(G) == 4

        # test degenerate graphs
        G = nx.DiGraph()
        G.add_node(1)
        assert nx.dag_longest_path_length(G) == 0

    def test_undirected_not_implemented(self):
        G = nx.Graph()
        pytest.raises(nx.NetworkXNotImplemented, nx.dag_longest_path_length, G)

    def test_weighted(self):
        edges = [(1, 2, -5), (2, 3, 1), (3, 4, 1), (4, 5, 0), (3, 5, 4), (1, 6, 2)]
        G = nx.DiGraph()
        G.add_weighted_edges_from(edges)
        assert nx.dag_longest_path_length(G) == 5

    def test_multigraph_unweighted(self):
        edges = [(1, 2), (2, 3), (2, 3), (3, 4), (4, 5), (1, 3), (1, 5), (3, 5)]
        G = nx.MultiDiGraph(edges)
        assert nx.dag_longest_path_length(G) == 4

    def test_multigraph_weighted(self):
        G = nx.MultiDiGraph()
        edges = [
            (1, 2, 2),
            (2, 3, 2),
            (1, 3, 1),
            (1, 3, 5),
            (1, 3, 2),
        ]
        G.add_weighted_edges_from(edges)
        assert nx.dag_longest_path_length(G) == 5


class TestDAG:
    @classmethod
    def setup_class(cls):
        pass

    def test_topological_sort1(self):
        DG = nx.DiGraph([(1, 2), (1, 3), (2, 3)])

        for algorithm in [nx.topological_sort, nx.lexicographical_topological_sort]:
            assert tuple(algorithm(DG)) == (1, 2, 3)

        DG.add_edge(3, 2)

        for algorithm in [nx.topological_sort, nx.lexicographical_topological_sort]:
            pytest.raises(nx.NetworkXUnfeasible, _consume, algorithm(DG))

        DG.remove_edge(2, 3)

        for algorithm in [nx.topological_sort, nx.lexicographical_topological_sort]:
            assert tuple(algorithm(DG)) == (1, 3, 2)

        DG.remove_edge(3, 2)

        assert tuple(nx.topological_sort(DG)) in {(1, 2, 3), (1, 3, 2)}
        assert tuple(nx.lexicographical_topological_sort(DG)) == (1, 2, 3)

    def test_is_directed_acyclic_graph(self):
        G = nx.generators.complete_graph(2)
        assert not nx.is_directed_acyclic_graph(G)
        assert not nx.is_directed_acyclic_graph(G.to_directed())
        assert not nx.is_directed_acyclic_graph(nx.Graph([(3, 4), (4, 5)]))
        assert nx.is_directed_acyclic_graph(nx.DiGraph([(3, 4), (4, 5)]))

    def test_topological_sort2(self):
        DG = nx.DiGraph(
            {
                1: [2],
                2: [3],
                3: [4],
                4: [5],
                5: [1],
                11: [12],
                12: [13],
                13: [14],
                14: [15],
            }
        )
        pytest.raises(nx.NetworkXUnfeasible, _consume, nx.topological_sort(DG))

        assert not nx.is_directed_acyclic_graph(DG)

        DG.remove_edge(1, 2)
        _consume(nx.topological_sort(DG))
        assert nx.is_directed_acyclic_graph(DG)

    def test_topological_sort3(self):
        DG = nx.DiGraph()
        DG.add_edges_from([(1, i) for i in range(2, 5)])
        DG.add_edges_from([(2, i) for i in range(5, 9)])
        DG.add_edges_from([(6, i) for i in range(9, 12)])
        DG.add_edges_from([(4, i) for i in range(12, 15)])

        def validate(order):
            assert isinstance(order, list)
            assert set(order) == set(DG)
            for u, v in combinations(order, 2):
                assert not nx.has_path(DG, v, u)

        validate(list(nx.topological_sort(DG)))

        DG.add_edge(14, 1)
        pytest.raises(nx.NetworkXUnfeasible, _consume, nx.topological_sort(DG))

    def test_topological_sort4(self):
        G = nx.Graph()
        G.add_edge(1, 2)
        # Only directed graphs can be topologically sorted.
        pytest.raises(nx.NetworkXError, _consume, nx.topological_sort(G))

    def test_topological_sort5(self):
        G = nx.DiGraph()
        G.add_edge(0, 1)
        assert list(nx.topological_sort(G)) == [0, 1]

    def test_topological_sort6(self):
        for algorithm in [nx.topological_sort, nx.lexicographical_topological_sort]:

            def runtime_error():
                DG = nx.DiGraph([(1, 2), (2, 3), (3, 4)])
                first = True
                for x in algorithm(DG):
                    if first:
                        first = False
                        DG.add_edge(5 - x, 5)

            def unfeasible_error():
                DG = nx.DiGraph([(1, 2), (2, 3), (3, 4)])
                first = True
                for x in algorithm(DG):
                    if first:
                        first = False
                        DG.remove_node(4)

            def runtime_error2():
                DG = nx.DiGraph([(1, 2), (2, 3), (3, 4)])
                first = True
                for x in algorithm(DG):
                    if first:
                        first = False
                        DG.remove_node(2)

            pytest.raises(RuntimeError, runtime_error)
            pytest.raises(RuntimeError, runtime_error2)
            pytest.raises(nx.NetworkXUnfeasible, unfeasible_error)

    def test_all_topological_sorts_1(self):
        DG = nx.DiGraph([(1, 2), (2, 3), (3, 4), (4, 5)])
        assert list(nx.all_topological_sorts(DG)) == [[1, 2, 3, 4, 5]]

    def test_all_topological_sorts_2(self):
        DG = nx.DiGraph([(1, 3), (2, 1), (2, 4), (4, 3), (4, 5)])
        assert sorted(nx.all_topological_sorts(DG)) == [
            [2, 1, 4, 3, 5],
            [2, 1, 4, 5, 3],
            [2, 4, 1, 3, 5],
            [2, 4, 1, 5, 3],
            [2, 4, 5, 1, 3],
        ]

    def test_all_topological_sorts_3(self):
        def unfeasible():
            DG = nx.DiGraph([(1, 2), (2, 3), (3, 4), (4, 2), (4, 5)])
            # convert to list to execute generator
            list(nx.all_topological_sorts(DG))

        def not_implemented():
            G = nx.Graph([(1, 2), (2, 3)])
            # convert to list to execute generator
            list(nx.all_topological_sorts(G))

        def not_implemented_2():
            G = nx.MultiGraph([(1, 2), (1, 2), (2, 3)])
            list(nx.all_topological_sorts(G))

        pytest.raises(nx.NetworkXUnfeasible, unfeasible)
        pytest.raises(nx.NetworkXNotImplemented, not_implemented)
        pytest.raises(nx.NetworkXNotImplemented, not_implemented_2)

    def test_all_topological_sorts_4(self):
        DG = nx.DiGraph()
        for i in range(7):
            DG.add_node(i)
        assert sorted(map(list, permutations(DG.nodes))) == sorted(
            nx.all_topological_sorts(DG)
        )

    def test_all_topological_sorts_multigraph_1(self):
        DG = nx.MultiDiGraph([(1, 2), (1, 2), (2, 3), (3, 4), (3, 5), (3, 5), (3, 5)])
        assert sorted(nx.all_topological_sorts(DG)) == sorted(
            [[1, 2, 3, 4, 5], [1, 2, 3, 5, 4]]
        )

    def test_all_topological_sorts_multigraph_2(self):
        N = 9
        edges = []
        for i in range(1, N):
            edges.extend([(i, i + 1)] * i)
        DG = nx.MultiDiGraph(edges)
        assert list(nx.all_topological_sorts(DG)) == [list(range(1, N + 1))]

    def test_ancestors(self):
        G = nx.DiGraph()
        ancestors = nx.algorithms.dag.ancestors
        G.add_edges_from([(1, 2), (1, 3), (4, 2), (4, 3), (4, 5), (2, 6), (5, 6)])
        assert ancestors(G, 6) == {1, 2, 4, 5}
        assert ancestors(G, 3) == {1, 4}
        assert ancestors(G, 1) == set()
        pytest.raises(nx.NetworkXError, ancestors, G, 8)

    def test_descendants(self):
        G = nx.DiGraph()
        descendants = nx.algorithms.dag.descendants
        G.add_edges_from([(1, 2), (1, 3), (4, 2), (4, 3), (4, 5), (2, 6), (5, 6)])
        assert descendants(G, 1) == {2, 3, 6}
        assert descendants(G, 4) == {2, 3, 5, 6}
        assert descendants(G, 3) == set()
        pytest.raises(nx.NetworkXError, descendants, G, 8)

    def test_transitive_closure(self):
        G = nx.DiGraph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        assert edges_equal(nx.transitive_closure(G).edges(), solution, directed=True)
        G = nx.DiGraph([(1, 2), (2, 3), (2, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4)]
        assert edges_equal(nx.transitive_closure(G).edges(), solution, directed=True)
        G = nx.DiGraph([(1, 2), (2, 3), (3, 1)])
        solution = [(1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1)]
        soln = sorted(solution + [(n, n) for n in G])
        assert edges_equal(
            sorted(nx.transitive_closure(G).edges()), soln, directed=True
        )

        G = nx.Graph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        assert edges_equal(sorted(nx.transitive_closure(G).edges()), solution)

        G = nx.MultiGraph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        assert edges_equal(sorted(nx.transitive_closure(G).edges()), solution)

        G = nx.MultiDiGraph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        assert edges_equal(
            sorted(nx.transitive_closure(G).edges()), solution, directed=True
        )

        # test if edge data is copied
        G = nx.DiGraph([(1, 2, {"a": 3}), (2, 3, {"b": 0}), (3, 4)])
        H = nx.transitive_closure(G)
        for u, v in G.edges():
            assert G.get_edge_data(u, v) == H.get_edge_data(u, v)

        k = 10
        G = nx.DiGraph((i, i + 1, {"f": "b", "weight": i}) for i in range(k))
        H = nx.transitive_closure(G)
        for u, v in G.edges():
            assert G.get_edge_data(u, v) == H.get_edge_data(u, v)

        G = nx.Graph()
        with pytest.raises(nx.NetworkXError):
            nx.transitive_closure(G, reflexive="wrong input")

    def test_reflexive_transitive_closure(self):
        G = nx.DiGraph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        soln = sorted(solution + [(n, n) for n in G])
        assert edges_equal(nx.transitive_closure(G).edges(), solution, directed=True)
        assert edges_equal(
            nx.transitive_closure(G, False).edges(), solution, directed=True
        )
        assert edges_equal(nx.transitive_closure(G, True).edges(), soln, directed=True)
        assert edges_equal(
            nx.transitive_closure(G, None).edges(), solution, directed=True
        )

        G = nx.DiGraph([(1, 2), (2, 3), (2, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4)]
        soln = sorted(solution + [(n, n) for n in G])
        assert edges_equal(nx.transitive_closure(G).edges(), solution, directed=True)
        assert edges_equal(
            nx.transitive_closure(G, False).edges(), solution, directed=True
        )
        assert edges_equal(nx.transitive_closure(G, True).edges(), soln, directed=True)
        assert edges_equal(
            nx.transitive_closure(G, None).edges(), solution, directed=True
        )

        G = nx.DiGraph([(1, 2), (2, 3), (3, 1)])
        solution = sorted([(1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1)])
        soln = sorted(solution + [(n, n) for n in G])
        assert edges_equal(
            sorted(nx.transitive_closure(G).edges()), soln, directed=True
        )
        assert edges_equal(
            sorted(nx.transitive_closure(G, False).edges()), soln, directed=True
        )
        assert edges_equal(
            sorted(nx.transitive_closure(G, None).edges()), solution, directed=True
        )
        assert edges_equal(
            sorted(nx.transitive_closure(G, True).edges()), soln, directed=True
        )

        G = nx.Graph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        soln = sorted(solution + [(n, n) for n in G])
        assert edges_equal(nx.transitive_closure(G).edges(), solution)
        assert edges_equal(nx.transitive_closure(G, False).edges(), solution)
        assert edges_equal(nx.transitive_closure(G, True).edges(), soln)
        assert edges_equal(nx.transitive_closure(G, None).edges(), solution)

        G = nx.MultiGraph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        soln = sorted(solution + [(n, n) for n in G])
        assert edges_equal(nx.transitive_closure(G).edges(), solution)
        assert edges_equal(nx.transitive_closure(G, False).edges(), solution)
        assert edges_equal(nx.transitive_closure(G, True).edges(), soln)
        assert edges_equal(nx.transitive_closure(G, None).edges(), solution)

        G = nx.MultiDiGraph([(1, 2), (2, 3), (3, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        soln = sorted(solution + [(n, n) for n in G])
        assert edges_equal(nx.transitive_closure(G).edges(), solution, directed=True)
        assert edges_equal(
            nx.transitive_closure(G, False).edges(), solution, directed=True
        )
        assert edges_equal(nx.transitive_closure(G, True).edges(), soln, directed=True)
        assert edges_equal(
            nx.transitive_closure(G, None).edges(), solution, directed=True
        )

    def test_transitive_closure_dag(self):
        G = nx.DiGraph([(1, 2), (2, 3), (3, 4)])
        transitive_closure = nx.algorithms.dag.transitive_closure_dag
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        assert edges_equal(transitive_closure(G).edges(), solution, directed=True)
        G = nx.DiGraph([(1, 2), (2, 3), (2, 4)])
        solution = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4)]
        assert edges_equal(transitive_closure(G).edges(), solution, directed=True)
        G = nx.Graph([(1, 2), (2, 3), (3, 4)])
        pytest.raises(nx.NetworkXNotImplemented, transitive_closure, G)

        # test if edge data is copied
        G = nx.DiGraph([(1, 2, {"a": 3}), (2, 3, {"b": 0}), (3, 4)])
        H = transitive_closure(G)
        for u, v in G.edges():
            assert G.get_edge_data(u, v) == H.get_edge_data(u, v)

        k = 10
        G = nx.DiGraph((i, i + 1, {"foo": "bar", "weight": i}) for i in range(k))
        H = transitive_closure(G)
        for u, v in G.edges():
            assert G.get_edge_data(u, v) == H.get_edge_data(u, v)

    def test_transitive_reduction(self):
        G = nx.DiGraph([(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)])
        transitive_reduction = nx.algorithms.dag.transitive_reduction
        solution = [(1, 2), (2, 3), (3, 4)]
        assert edges_equal(transitive_reduction(G).edges(), solution, directed=True)
        G = nx.DiGraph([(1, 2), (1, 3), (1, 4), (2, 3), (2, 4)])
        transitive_reduction = nx.algorithms.dag.transitive_reduction
        solution = [(1, 2), (2, 3), (2, 4)]
        assert edges_equal(transitive_reduction(G).edges(), solution, directed=True)
        G = nx.Graph([(1, 2), (2, 3), (3, 4)])
        pytest.raises(nx.NetworkXNotImplemented, transitive_reduction, G)

    def test_antichain_width(self):
        G = nx.DiGraph()
        assert nx.dag.antichain_width(G) == 0

        G.add_nodes_from([0, 1, 2])
        assert nx.dag.antichain_width(G) == 3

        G = nx.path_graph(4, create_using=nx.DiGraph)
        assert nx.dag.antichain_width(G) == 1

        G = nx.DiGraph([(1, 2), (1, 3), (2, 4), (3, 4)])
        assert nx.dag.antichain_width(G) == 2

        G = nx.DiGraph([(1, 3), (2, 3), (3, 4), (3, 5)])
        assert nx.dag.antichain_width(G) == 2

    def test_antichain_width_multidigraph(self):
        G = nx.MultiDiGraph([(1, 2), (1, 2), (1, 3), (2, 4), (3, 4)])
        assert nx.dag.antichain_width(G) == 2

    def test_antichain_width_exceptions(self):
        G = nx.Graph([(1, 2), (2, 3)])
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.dag.antichain_width(G)

        G = nx.DiGraph([(1, 2), (2, 3), (3, 1)])
        with pytest.raises(nx.NetworkXUnfeasible, match="Graph contains a cycle"):
            nx.dag.antichain_width(G)

    def _check_antichains(self, solution, result):
        sol = [frozenset(a) for a in solution]
        res = [frozenset(a) for a in result]
        assert set(sol) == set(res)

    def test_antichains(self):
        antichains = nx.algorithms.dag.antichains
        G = nx.DiGraph([(1, 2), (2, 3), (3, 4)])
        solution = [[], [4], [3], [2], [1]]
        self._check_antichains(list(antichains(G)), solution)
        G = nx.DiGraph([(1, 2), (2, 3), (2, 4), (3, 5), (5, 6), (5, 7)])
        solution = [
            [],
            [4],
            [7],
            [7, 4],
            [6],
            [6, 4],
            [6, 7],
            [6, 7, 4],
            [5],
            [5, 4],
            [3],
            [3, 4],
            [2],
            [1],
        ]
        self._check_antichains(list(antichains(G)), solution)
        G = nx.DiGraph([(1, 2), (1, 3), (3, 4), (3, 5), (5, 6)])
        solution = [
            [],
            [6],
            [5],
            [4],
            [4, 6],
            [4, 5],
            [3],
            [2],
            [2, 6],
            [2, 5],
            [2, 4],
            [2, 4, 6],
            [2, 4, 5],
            [2, 3],
            [1],
        ]
        self._check_antichains(list(antichains(G)), solution)
        G = nx.DiGraph({0: [1, 2], 1: [4], 2: [3], 3: [4]})
        solution = [[], [4], [3], [2], [1], [1, 3], [1, 2], [0]]
        self._check_antichains(list(antichains(G)), solution)
        G = nx.DiGraph()
        self._check_antichains(list(antichains(G)), [[]])
        G = nx.DiGraph()
        G.add_nodes_from([0, 1, 2])
        solution = [[], [0], [1], [1, 0], [2], [2, 0], [2, 1], [2, 1, 0]]
        self._check_antichains(list(antichains(G)), solution)

        def f(x):
            return list(antichains(x))

        G = nx.Graph([(1, 2), (2, 3), (3, 4)])
        pytest.raises(nx.NetworkXNotImplemented, f, G)
        G = nx.DiGraph([(1, 2), (2, 3), (3, 1)])
        pytest.raises(nx.NetworkXUnfeasible, f, G)

    def test_lexicographical_topological_sort(self):
        G = nx.DiGraph([(1, 2), (2, 3), (1, 4), (1, 5), (2, 6)])
        assert list(nx.lexicographical_topological_sort(G)) == [1, 2, 3, 4, 5, 6]
        assert list(nx.lexicographical_topological_sort(G, key=lambda x: x)) == [
            1,
            2,
            3,
            4,
            5,
            6,
        ]
        assert list(nx.lexicographical_topological_sort(G, key=lambda x: -x)) == [
            1,
            5,
            4,
            2,
            6,
            3,
        ]

    def test_lexicographical_topological_sort2(self):
        """
        Check the case of two or more nodes with same key value.
        Want to avoid exception raised due to comparing nodes directly.
        See Issue #3493
        """

        class Test_Node:
            def __init__(self, n):
                self.label = n
                self.priority = 1

            def __repr__(self):
                return f"Node({self.label})"

        def sorting_key(node):
            return node.priority

        test_nodes = [Test_Node(n) for n in range(4)]
        G = nx.DiGraph()
        edges = [(0, 1), (0, 2), (0, 3), (2, 3)]
        G.add_edges_from((test_nodes[a], test_nodes[b]) for a, b in edges)

        sorting = list(nx.lexicographical_topological_sort(G, key=sorting_key))
        assert sorting == test_nodes


def test_topological_generations():
    G = nx.DiGraph(
        {1: [2, 3], 2: [4, 5], 3: [7], 4: [], 5: [6, 7], 6: [], 7: []}
    ).reverse()
    # order within each generation is inconsequential
    generations = [sorted(gen) for gen in nx.topological_generations(G)]
    expected = [[4, 6, 7], [3, 5], [2], [1]]
    assert generations == expected

    MG = nx.MultiDiGraph(G.edges)
    MG.add_edge(2, 1)
    generations = [sorted(gen) for gen in nx.topological_generations(MG)]
    assert generations == expected


def test_topological_generations_empty():
    G = nx.DiGraph()
    assert list(nx.topological_generations(G)) == []


def test_topological_generations_cycle():
    G = nx.DiGraph([[2, 1], [3, 1], [1, 2]])
    with pytest.raises(nx.NetworkXUnfeasible):
        list(nx.topological_generations(G))


def test_is_aperiodic_cycle():
    G = nx.DiGraph()
    nx.add_cycle(G, [1, 2, 3, 4])
    assert not nx.is_aperiodic(G)


def test_is_aperiodic_cycle2():
    G = nx.DiGraph()
    nx.add_cycle(G, [1, 2, 3, 4])
    nx.add_cycle(G, [3, 4, 5, 6, 7])
    assert nx.is_aperiodic(G)


def test_is_aperiodic_cycle3():
    G = nx.DiGraph()
    nx.add_cycle(G, [1, 2, 3, 4])
    nx.add_cycle(G, [3, 4, 5, 6])
    assert not nx.is_aperiodic(G)


def test_is_aperiodic_cycle4():
    G = nx.DiGraph()
    nx.add_cycle(G, [1, 2, 3, 4])
    G.add_edge(1, 3)
    assert nx.is_aperiodic(G)


def test_is_aperiodic_selfloop():
    G = nx.DiGraph()
    nx.add_cycle(G, [1, 2, 3, 4])
    G.add_edge(1, 1)
    assert nx.is_aperiodic(G)


def test_is_aperiodic_forward_edge():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 0)])
    assert not nx.is_aperiodic(G)


def test_is_aperiodic_multiedge():
    G = nx.MultiDiGraph()
    nx.add_cycle(G, [0, 1, 2])
    G.add_edge(0, 1)
    assert not nx.is_aperiodic(G)
    G.add_edge(1, 0)
    assert nx.is_aperiodic(G)


def test_is_aperiodic_two_cycles1():
    G = nx.DiGraph()
    nx.add_cycle(G, [0, 1, 2, 3])
    nx.add_cycle(G, [0, 4, 2])
    assert nx.is_aperiodic(G)


def test_is_aperiodic_two_cycles2():
    G = nx.DiGraph()
    nx.add_cycle(G, [0, 1, 2])
    nx.add_cycle(G, [0, 4, 2])
    assert not nx.is_aperiodic(G)


@pytest.mark.parametrize("graph_type", (nx.Graph, nx.MultiGraph))
def test_is_aperiodic_undirected_raises(graph_type):
    G = graph_type([(1, 2), (2, 3), (3, 1)])
    with pytest.raises(
        nx.NetworkXNotImplemented, match="not implemented for undirected"
    ):
        nx.is_aperiodic(G)


@pytest.mark.parametrize(
    "G",
    [
        nx.DiGraph([(1, 2), (2, 3)]),
        nx.DiGraph([(0, 1), (1, 0), (2, 2)]),
        nx.DiGraph([(0, 1), (1, 2), (0, 3), (3, 4), (4, 0)]),
        nx.DiGraph([(0, 1), (1, 2), (2, 1)]),
        nx.empty_graph(3, create_using=nx.DiGraph),
    ],
)
def test_is_aperiodic_not_sc_raises(G):
    with pytest.raises(nx.NetworkXError, match="not strongly connected"):
        nx.is_aperiodic(G)


def test_is_aperiodic_null_graph():
    G = nx.DiGraph()
    with pytest.raises(nx.NetworkXPointlessConcept, match="Graph has no nodes."):
        nx.is_aperiodic(G)


def test_is_aperiodic_bipartite():
    # Bipartite graph
    G = nx.DiGraph(nx.davis_southern_women_graph())
    assert not nx.is_aperiodic(G)


def test_is_aperiodic_single_node():
    G = nx.DiGraph()
    G.add_node(0)
    assert not nx.is_aperiodic(G)
    G.add_edge(0, 0)
    assert nx.is_aperiodic(G)


class TestDagToBranching:
    """Unit tests for the :func:`networkx.dag_to_branching` function."""

    def test_single_root(self):
        """Tests that a directed acyclic graph with a single degree
        zero node produces an arborescence.

        """
        G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])
        B = nx.dag_to_branching(G)
        expected = nx.DiGraph([(0, 1), (1, 3), (0, 2), (2, 4)])
        assert nx.is_arborescence(B)
        assert nx.is_isomorphic(B, expected)

    def test_multiple_roots(self):
        """Tests that a directed acyclic graph with multiple degree zero
        nodes creates an arborescence with multiple (weakly) connected
        components.

        """
        G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (5, 2)])
        B = nx.dag_to_branching(G)
        expected = nx.DiGraph([(0, 1), (1, 3), (0, 2), (2, 4), (5, 6), (6, 7)])
        assert nx.is_branching(B)
        assert not nx.is_arborescence(B)
        assert nx.is_isomorphic(B, expected)

    # # Attributes are not copied by this function. If they were, this would
    # # be a good test to uncomment.
    # def test_copy_attributes(self):
    #     """Tests that node attributes are copied in the branching."""
    #     G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])
    #     for v in G:
    #         G.node[v]['label'] = str(v)
    #     B = nx.dag_to_branching(G)
    #     # Determine the root node of the branching.
    #     root = next(v for v, d in B.in_degree() if d == 0)
    #     assert_equal(B.node[root]['label'], '0')
    #     children = B[root]
    #     # Get the left and right children, nodes 1 and 2, respectively.
    #     left, right = sorted(children, key=lambda v: B.node[v]['label'])
    #     assert_equal(B.node[left]['label'], '1')
    #     assert_equal(B.node[right]['label'], '2')
    #     # Get the left grandchild.
    #     children = B[left]
    #     assert_equal(len(children), 1)
    #     left_grandchild = arbitrary_element(children)
    #     assert_equal(B.node[left_grandchild]['label'], '3')
    #     # Get the right grandchild.
    #     children = B[right]
    #     assert_equal(len(children), 1)
    #     right_grandchild = arbitrary_element(children)
    #     assert_equal(B.node[right_grandchild]['label'], '3')

    def test_already_arborescence(self):
        """Tests that a directed acyclic graph that is already an
        arborescence produces an isomorphic arborescence as output.

        """
        A = nx.balanced_tree(2, 2, create_using=nx.DiGraph())
        B = nx.dag_to_branching(A)
        assert nx.is_isomorphic(A, B)

    def test_already_branching(self):
        """Tests that a directed acyclic graph that is already a
        branching produces an isomorphic branching as output.

        """
        T1 = nx.balanced_tree(2, 2, create_using=nx.DiGraph())
        T2 = nx.balanced_tree(2, 2, create_using=nx.DiGraph())
        G = nx.disjoint_union(T1, T2)
        B = nx.dag_to_branching(G)
        assert nx.is_isomorphic(G, B)

    def test_not_acyclic(self):
        """Tests that a non-acyclic graph causes an exception."""
        with pytest.raises(nx.HasACycle):
            G = nx.DiGraph(pairwise("abc", cyclic=True))
            nx.dag_to_branching(G)

    def test_undirected(self):
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.dag_to_branching(nx.Graph())

    def test_multigraph(self):
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.dag_to_branching(nx.MultiGraph())

    def test_multidigraph(self):
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.dag_to_branching(nx.MultiDiGraph())


def test_ancestors_descendants_undirected():
    """Regression test to ensure ancestors and descendants work as expected on
    undirected graphs."""
    G = nx.path_graph(5)
    assert nx.ancestors(G, 2) == nx.descendants(G, 2) == {0, 1, 3, 4}


def test_v_structures_raise():
    G = nx.Graph()
    with pytest.raises(nx.NetworkXNotImplemented, match="for undirected type"):
        nx.dag.v_structures(G)


@pytest.mark.parametrize(
    ("edgelist", "expected"),
    (
        (
            [(0, 1), (0, 2), (3, 2)],
            {(0, 2, 3)},
        ),
        (
            [("A", "B"), ("C", "B"), ("D", "G"), ("D", "E"), ("G", "E")],
            {("A", "B", "C")},
        ),
        ([(0, 1), (2, 1), (0, 2)], set()),  # adjacent parents case: see gh-7385
    ),
)
def test_v_structures(edgelist, expected):
    G = nx.DiGraph(edgelist)
    v_structs = set(nx.dag.v_structures(G))
    assert v_structs == expected


def test_colliders_raise():
    G = nx.Graph()
    with pytest.raises(nx.NetworkXNotImplemented, match="for undirected type"):
        nx.dag.colliders(G)


@pytest.mark.parametrize(
    ("edgelist", "expected"),
    (
        (
            [(0, 1), (0, 2), (3, 2)],
            {(0, 2, 3)},
        ),
        (
            [("A", "B"), ("C", "B"), ("D", "G"), ("D", "E"), ("G", "E")],
            {("A", "B", "C"), ("D", "E", "G")},
        ),
    ),
)
def test_colliders(edgelist, expected):
    G = nx.DiGraph(edgelist)
    colliders = set(nx.dag.colliders(G))
    assert colliders == expected


def test_colliders_and_v_structures_selfloops():
    D = nx.DiGraph([(0, 1), (1, 1), (2, 1)])
    assert list(nx.dag.colliders(D)) == [(0, 1, 2)]
    assert list(nx.dag.v_structures(D)) == [(0, 1, 2)]

    for edges in ([(1, 1)], [(0, 1), (1, 1)]):
        G_loop = nx.DiGraph(edges)
        assert list(nx.dag.colliders(G_loop)) == []
        assert list(nx.dag.v_structures(G_loop)) == []

    MD = nx.MultiDiGraph([(0, 1), (0, 1), (1, 1), (2, 1)])
    assert list(nx.dag.colliders(MD)) == [(0, 1, 2)]

    # Non-self-loop cycles remain supported
    D_cyc = nx.DiGraph([(0, 1), (1, 0), (2, 1)])
    assert list(nx.dag.colliders(D_cyc)) == [(0, 1, 2)]


def test_transitive_closure_reflexive_int_and_bool_like():
    from decimal import Decimal

    class _BoolLike:
        def __init__(self, value):
            self._value = bool(value)

        def __bool__(self):
            return self._value

        def __eq__(self, other):
            return isinstance(other, bool) and other == self._value

        def __hash__(self):
            return hash(self._value)

    dag = nx.DiGraph([(1, 2), (2, 3)])
    dag_false = nx.transitive_closure(dag, reflexive=False).edges()
    dag_true = nx.transitive_closure(dag, reflexive=True).edges()

    cycle = nx.DiGraph([(1, 2), (2, 3), (3, 1)])
    cycle_false = nx.transitive_closure(cycle, reflexive=False).edges()
    cycle_true = nx.transitive_closure(cycle, reflexive=True).edges()

    false_like = [0, 0.0, _BoolLike(False)]
    true_like = [1, 1.0, _BoolLike(True)]
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        false_like.append(np.bool_(False))
        true_like.append(np.bool_(True))

    for val in false_like:
        assert edges_equal(
            nx.transitive_closure(dag, reflexive=val).edges(),
            dag_false,
            directed=True,
        )
        assert edges_equal(
            nx.transitive_closure(cycle, reflexive=val).edges(),
            cycle_false,
            directed=True,
        )

    for val in true_like:
        assert edges_equal(
            nx.transitive_closure(dag, reflexive=val).edges(),
            dag_true,
            directed=True,
        )
        assert edges_equal(
            nx.transitive_closure(cycle, reflexive=val).edges(),
            cycle_true,
            directed=True,
        )

    for G in (dag, nx.DiGraph()):
        for bad in ([], {}, Decimal("sNaN"), Decimal("NaN"), float("nan"), 2, -1):
            with pytest.raises(nx.NetworkXError):
                nx.transitive_closure(G, reflexive=bad)


def test_dag_longest_path_nan_none_inf_and_decimal():
    from decimal import Decimal
    from fractions import Fraction

    # NaN and None weights are ignored on DiGraph
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=float("nan"))
    G.add_edge(0, 2, weight=3)
    G.add_edge(2, 1, weight=4)
    G.add_edge(1, 3, weight=None)
    assert nx.dag_longest_path(G) == [0, 2, 1]
    assert nx.dag_longest_path_length(G) == 7

    # All NaN/None edges yield single-node path of length 0
    G_nan = nx.DiGraph([(0, 1, {"weight": float("nan")}), (1, 2, {"weight": None})])
    assert nx.dag_longest_path(G_nan) == [0]
    assert nx.dag_longest_path_length(G_nan) == 0

    # weight=None uses default_weight and ignores edge attributes
    G_w = nx.DiGraph(
        [(0, 1, {"weight": 100}), (1, 2, {"weight": 100}), (0, 2, {"weight": 1})]
    )
    assert nx.dag_longest_path(G_w, weight=None, default_weight=2) == [0, 1, 2]
    assert nx.dag_longest_path_length(G_w, weight=None, default_weight=2) == 4

    # MultiDiGraph skips NaN and None among parallel edges
    MG = nx.MultiDiGraph()
    MG.add_edge(0, 1, weight=float("nan"))
    MG.add_edge(0, 1, weight=None)
    MG.add_edge(0, 1, weight=2)
    MG.add_edge(0, 1, weight=5)
    MG.add_edge(1, 2, weight=float("nan"))
    MG.add_edge(1, 2, weight=None)
    assert nx.dag_longest_path(MG) == [0, 1]
    assert nx.dag_longest_path_length(MG) == 5

    # +inf followed by -inf produces NaN candidate and is skipped
    G_inf = nx.DiGraph()
    G_inf.add_edge(0, 1, weight=float("inf"))
    G_inf.add_edge(1, 2, weight=float("-inf"))
    G_inf.add_edge(0, 2, weight=3)
    assert nx.dag_longest_path(G_inf) == [0, 1]
    assert nx.dag_longest_path_length(G_inf) == float("inf")

    # Leading -inf terminates so path starts at node 1
    G_neginf = nx.DiGraph([(0, 1, {"weight": float("-inf")}), (1, 2, {"weight": 4})])
    assert nx.dag_longest_path(G_neginf) == [1, 2]
    assert nx.dag_longest_path_length(G_neginf) == 4

    # Decimal weights including NaN, sNaN, and +inf + -inf InvalidOperation
    G_dec = nx.DiGraph()
    G_dec.add_edge(0, 1, weight=Decimal("1.5"))
    G_dec.add_edge(1, 2, weight=Decimal("2.5"))
    G_dec.add_edge(0, 2, weight=Decimal("NaN"))
    G_dec.add_edge(2, 3, weight=Decimal("sNaN"))
    assert nx.dag_longest_path(G_dec) == [0, 1, 2]
    length = nx.dag_longest_path_length(G_dec)
    assert isinstance(length, Decimal)
    assert length == Decimal("4.0")

    G_dec_inf = nx.DiGraph()
    G_dec_inf.add_edge(0, 1, weight=Decimal("Infinity"))
    G_dec_inf.add_edge(1, 2, weight=Decimal("-Infinity"))
    G_dec_inf.add_edge(0, 2, weight=Decimal("3"))
    assert nx.dag_longest_path(G_dec_inf) == [0, 1]
    assert nx.dag_longest_path_length(G_dec_inf) == Decimal("Infinity")

    # Exact Fraction weights are preserved
    G_frac = nx.DiGraph(
        [(0, 1, {"weight": Fraction(1, 3)}), (1, 2, {"weight": Fraction(2, 3)})]
    )
    assert nx.dag_longest_path(G_frac) == [0, 1, 2]
    frac_len = nx.dag_longest_path_length(G_frac)
    assert isinstance(frac_len, Fraction)
    assert frac_len == Fraction(1, 1)


def test_dag_longest_path_numpy_int_and_bool():
    np = pytest.importorskip("numpy")

    G_i8 = nx.DiGraph(
        [(0, 1, {"weight": np.int8(100)}), (1, 2, {"weight": np.int8(100)})]
    )
    assert nx.dag_longest_path(G_i8) == [0, 1, 2]
    assert nx.dag_longest_path_length(G_i8) == 200

    G_u8 = nx.DiGraph(
        [(0, 1, {"weight": np.uint8(200)}), (1, 2, {"weight": np.uint8(100)})]
    )
    assert nx.dag_longest_path(G_u8) == [0, 1, 2]
    assert nx.dag_longest_path_length(G_u8) == 300

    G_bool = nx.DiGraph(
        [
            (0, 1, {"weight": np.bool_(True)}),
            (1, 2, {"weight": np.bool_(True)}),
            (2, 3, {"weight": np.bool_(True)}),
            (0, 3, {"weight": np.bool_(True)}),
        ]
    )
    assert nx.dag_longest_path(G_bool) == [0, 1, 2, 3]
    assert nx.dag_longest_path_length(G_bool) == 3

    MG = nx.MultiDiGraph()
    MG.add_edge(0, 1, weight=np.float64("nan"))
    MG.add_edge(0, 1, weight=np.int8(100))
    MG.add_edge(0, 1, weight=np.int8(120))
    MG.add_edge(1, 2, weight=np.int8(120))
    assert nx.dag_longest_path(MG) == [0, 1, 2]
    assert nx.dag_longest_path_length(MG) == 240


def test_dag_longest_path_numpy_float64_promotion_no_warning():
    import warnings

    np = pytest.importorskip("numpy")

    G = nx.DiGraph(
        [
            (0, 1, {"weight": np.float64("inf")}),
            (1, 2, {"weight": np.float64("-inf")}),
            (0, 2, {"weight": np.float64(3.0)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert nx.dag_longest_path(G) == [0, 1]
        res_inf = nx.dag_longest_path_length(G)
    assert res_inf == float("inf")
    assert type(res_inf) is float

    G_fin = nx.DiGraph(
        [
            (0, 1, {"weight": np.float64(1.5)}),
            (1, 2, {"weight": np.float64(2.5)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert nx.dag_longest_path(G_fin) == [0, 1, 2]
        res_fin = nx.dag_longest_path_length(G_fin)
    assert res_fin == 4.0
    assert type(res_fin) is float

    # Python bool weights continue to work cleanly alongside np.bool_.
    G_pybool = nx.DiGraph([(0, 1, {"weight": True}), (1, 2, {"weight": True})])
    assert nx.dag_longest_path(G_pybool) == [0, 1, 2]
    assert nx.dag_longest_path_length(G_pybool) == 2


def test_dag_longest_path_float64_overflow():
    import math

    # 1.5e308 + 1.5e308 == 3e308 > 1e308 + 1e308 == 2e308,
    # but both overflow float64 to inf.
    G = nx.DiGraph(
        [
            (0, 1, {"weight": 1e308}),
            (1, 2, {"weight": 1e308}),
            (0, 3, {"weight": 1.5e308}),
            (3, 4, {"weight": 1.5e308}),
        ]
    )
    assert nx.dag_longest_path(G) == [0, 3, 4]
    assert nx.dag_longest_path_length(G) == math.inf

    # Generator topo_order must work without double-iterating an exhausted iterator
    topo_gen = (node for node in [0, 1, 2, 3, 4])
    assert nx.dag_longest_path(G, topo_order=topo_gen) == [0, 3, 4]

    # Overflow followed by negative edge: 1e308 + 1e308 - 1.5e308 == 0.5e308 < 2e308
    G_cancel = nx.DiGraph(
        [
            (0, 1, {"weight": 1e308}),
            (1, 2, {"weight": 1e308}),
            (2, 3, {"weight": -1.5e308}),
            (3, 4, {"weight": 1e308}),
        ]
    )
    assert nx.dag_longest_path(G_cancel) == [0, 1, 2]

    # Overflow followed by cancellation then larger edge:
    # 1e308 + 1e308 - 1.5e308 + 1.6e308 == 2.1e308 > 2e308
    G_cancel_longer = nx.DiGraph(
        [
            (0, 1, {"weight": 1e308}),
            (1, 2, {"weight": 1e308}),
            (2, 3, {"weight": -1.5e308}),
            (3, 4, {"weight": 1.6e308}),
        ]
    )
    assert nx.dag_longest_path(G_cancel_longer) == [0, 1, 2, 3, 4]
    assert nx.dag_longest_path_length(G_cancel_longer) == math.inf

    # Explicit +inf edge still beats finite overflowing paths, and +inf + -inf is skipped
    G_inf = G.copy()
    G_inf.add_edge(0, 5, weight=math.inf)
    G_inf.add_edge(5, 6, weight=-math.inf)
    assert nx.dag_longest_path(G_inf) == [0, 5]
    assert nx.dag_longest_path_length(G_inf) == math.inf

    # MultiDiGraph with overflowing parallel edge weights
    MG = nx.MultiDiGraph()
    MG.add_edge(0, 1, weight=1e308)
    MG.add_edge(1, 2, weight=1e308)
    MG.add_edge(0, 3, weight=0.5e308)
    MG.add_edge(0, 3, weight=1.5e308)
    MG.add_edge(3, 4, weight=1.5e308)
    assert nx.dag_longest_path(MG) == [0, 3, 4]
    assert nx.dag_longest_path_length(MG) == math.inf


def test_dag_longest_path_huge_int_and_fraction_mixed_float_overflow():
    import math
    from decimal import Decimal
    from fractions import Fraction

    huge_int = 10**400
    huge_frac = Fraction(10**400, 1)

    for w1, w2 in (
        (huge_int, 1.0),
        (1.0, huge_int),
        (huge_frac, 1.0),
        (1.0, huge_frac),
    ):
        G = nx.DiGraph([(0, 1, {"weight": w1}), (1, 2, {"weight": w2})])
        assert nx.dag_longest_path(G) == [0, 1, 2]
        length = nx.dag_longest_path_length(G)
        assert length == math.inf
        assert type(length) is float

    # Competing overflowing mixed int/float branches
    G_cmp = nx.DiGraph(
        [
            (0, 1, {"weight": huge_int}),
            (1, 2, {"weight": 1.0}),
            (0, 3, {"weight": huge_int}),
            (3, 4, {"weight": 2.0}),
        ]
    )
    assert nx.dag_longest_path(G_cmp) == [0, 3, 4]
    assert nx.dag_longest_path_length(G_cmp) == math.inf

    # Exact int, Fraction, and Decimal remain unchanged when no OverflowError occurs
    G_int = nx.DiGraph([(0, 1, {"weight": huge_int}), (1, 2, {"weight": 1})])
    int_len = nx.dag_longest_path_length(G_int)
    assert type(int_len) is int and int_len == huge_int + 1

    G_frac = nx.DiGraph(
        [(0, 1, {"weight": huge_frac}), (1, 2, {"weight": Fraction(1, 2)})]
    )
    frac_len = nx.dag_longest_path_length(G_frac)
    assert isinstance(frac_len, Fraction) and frac_len == huge_frac + Fraction(1, 2)

    G_dec = nx.DiGraph(
        [(0, 1, {"weight": Decimal("1.5")}), (1, 2, {"weight": Decimal("2.5")})]
    )
    dec_len = nx.dag_longest_path_length(G_dec)
    assert isinstance(dec_len, Decimal) and dec_len == Decimal("4.0")


def test_dag_longest_path_absorption_cancellation_and_decimal_overflow():
    import decimal
    import math
    from decimal import Decimal
    from time import perf_counter

    big_f = float(2**53)

    # 1. Float64 chain truncation: 2**53 + 1.0 * 4 absorbs each +1.0 in float64
    G_chain = nx.DiGraph(
        [
            (0, 1, {"weight": big_f}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": 1.0}),
            (3, 4, {"weight": 1.0}),
            (4, 5, {"weight": 1.0}),
        ]
    )
    assert nx.dag_longest_path(G_chain) == [0, 1, 2, 3, 4, 5]
    assert nx.dag_longest_path(G_chain, topo_order=(n for n in range(6))) == [
        0,
        1,
        2,
        3,
        4,
        5,
    ]
    chain_len = nx.dag_longest_path_length(G_chain)
    assert type(chain_len) is float
    assert chain_len == big_f + 4.0

    # 2. Float64 branch reversal: 2**53 + 5 * 0.5 > 2**53 + 1.5
    for graph_cls in (nx.DiGraph, nx.MultiDiGraph):
        G_branch = graph_cls()
        G_branch.add_edge(0, 1, weight=big_f)
        G_branch.add_edge(1, 2, weight=0.5)
        G_branch.add_edge(2, 3, weight=0.5)
        G_branch.add_edge(3, 4, weight=0.5)
        G_branch.add_edge(4, 5, weight=0.5)
        G_branch.add_edge(5, 6, weight=0.5)
        G_branch.add_edge(0, 7, weight=big_f)
        G_branch.add_edge(7, 6, weight=1.5)
        if G_branch.is_multigraph():
            G_branch.add_edge(7, 6, weight=0.25)
        assert nx.dag_longest_path(G_branch) == [0, 1, 2, 3, 4, 5, 6]
        assert nx.dag_longest_path_length(G_branch) == math.fsum(
            [big_f, 0.5, 0.5, 0.5, 0.5, 0.5]
        )

    # 3. Negative-sum prefix included via float64 absorption/cancellation
    G_neg_prefix = nx.DiGraph(
        [
            (0, 1, {"weight": 1e20}),
            (1, 2, {"weight": -1.0}),
            (2, 3, {"weight": -1e20}),
            (3, 4, {"weight": 2e20}),
        ]
    )
    assert nx.dag_longest_path(G_neg_prefix) == [3, 4]
    assert nx.dag_longest_path_length(G_neg_prefix) == 2e20

    # Positive-sum prefix via cancellation must still be retained
    G_pos_prefix = nx.DiGraph(
        [
            (0, 1, {"weight": 1e20}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": -1e20}),
            (3, 4, {"weight": 2e20}),
        ]
    )
    assert nx.dag_longest_path(G_pos_prefix) == [0, 1, 2, 3, 4]

    # 4. Decimal branch reversal & negative prefix under FloatOperation trap
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        G_dec = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1e27")}),
                (1, 2, {"weight": Decimal("0.4")}),
                (2, 3, {"weight": Decimal("0.4")}),
                (3, 4, {"weight": Decimal("0.4")}),
                (0, 5, {"weight": Decimal("1e27")}),
                (5, 4, {"weight": Decimal("0.6")}),
            ]
        )
        assert nx.dag_longest_path(G_dec) == [0, 1, 2, 3, 4]
        dec_len = nx.dag_longest_path_length(G_dec)
        assert isinstance(dec_len, Decimal)
        assert dec_len == Decimal("1000000000000000000000000001.2")

        G_dec_neg = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1e30")}),
                (1, 2, {"weight": Decimal("-1")}),
                (2, 3, {"weight": Decimal("-1e30")}),
                (3, 4, {"weight": Decimal("2e30")}),
            ]
        )
        assert nx.dag_longest_path(G_dec_neg) == [3, 4]
        assert nx.dag_longest_path_length(G_dec_neg) == Decimal("2e30")

        # 5. decimal.Overflow on huge Decimal exponents (trapped and untrapped)
        for trap_ovf in (True, False):
            with decimal.localcontext() as ovf_ctx:
                ovf_ctx.traps[decimal.FloatOperation] = True
                ovf_ctx.traps[decimal.Overflow] = trap_ovf

                for graph_cls in (nx.DiGraph, nx.MultiDiGraph):
                    G_ovf = graph_cls()
                    G_ovf.add_edge(0, 1, weight=Decimal("6e999999"))
                    G_ovf.add_edge(1, 2, weight=Decimal("6e999999"))
                    G_ovf.add_edge(0, 3, weight=Decimal("7e999999"))
                    G_ovf.add_edge(3, 2, weight=Decimal("6e999999"))
                    G_ovf.add_node(99)  # disconnected node
                    if G_ovf.is_multigraph():
                        G_ovf.add_edge(0, 3, weight=Decimal("5e999999"))

                    t0 = perf_counter()
                    assert nx.dag_longest_path(G_ovf) == [0, 3, 2]
                    assert nx.dag_longest_path(
                        G_ovf, topo_order=(n for n in [0, 1, 3, 2, 99])
                    ) == [0, 3, 2]
                    ovf_len = nx.dag_longest_path_length(G_ovf)
                    assert perf_counter() - t0 < 1.0
                    assert isinstance(ovf_len, Decimal)
                    assert ovf_len == Decimal("1.3E+1000000")


def test_dag_longest_path_ordinary_floats_avoid_exact_fallback(monkeypatch):
    import random
    from decimal import Decimal

    import networkx.algorithms.dag as dag_mod

    fallback_calls = 0
    orig_exact = dag_mod._dag_longest_path_exact_dist
    orig_dec = dag_mod._dag_longest_path_decimal_dist

    def spy_exact(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return orig_exact(*args, **kwargs)

    def spy_dec(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return orig_dec(*args, **kwargs)

    monkeypatch.setattr(dag_mod, "_dag_longest_path_exact_dist", spy_exact)
    monkeypatch.setattr(dag_mod, "_dag_longest_path_decimal_dist", spy_dec)

    # 100 random ordinary float64 DAGs (0% fallback rate)
    rng = random.Random(42)
    for _ in range(100):
        G = nx.DiGraph()
        for i in range(20):
            for j in range(i + 1, 20):
                if rng.random() < 0.25:
                    G.add_edge(i, j, weight=rng.uniform(0.1, 10.0))
        nx.dag_longest_path(G)

    # Ordinary signed float DAG, 0.3 + 0.6 float DAG, and ordinary Decimal DAG
    G_signed = nx.DiGraph(
        [
            (0, 1, {"weight": 0.5}),
            (1, 2, {"weight": -0.5}),
            (2, 3, {"weight": 0.3}),
            (3, 4, {"weight": 0.6}),
        ]
    )
    assert nx.dag_longest_path(G_signed) == [0, 1, 2, 3, 4]

    G_signed_reset = nx.DiGraph(
        [
            (0, 1, {"weight": 0.5}),
            (1, 2, {"weight": -0.6}),
            (2, 3, {"weight": 0.3}),
            (3, 4, {"weight": 0.6}),
        ]
    )
    assert nx.dag_longest_path(G_signed_reset) == [2, 3, 4]

    G_dec = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("0.3")}),
            (1, 2, {"weight": Decimal("0.6")}),
        ]
    )
    assert nx.dag_longest_path(G_dec) == [0, 1, 2]
    assert fallback_calls == 0

    # Mixed large int (> 2**53) + float and mild severe-cancellation still trigger exact
    G_mixed = nx.DiGraph(
        [
            (0, 1, {"weight": (1 << 53) + 1}),
            (1, 2, {"weight": 0.0}),
            (2, 4, {"weight": 1.0}),
            (0, 3, {"weight": 1 << 53}),
            (3, 4, {"weight": 1.5}),
        ]
    )
    assert nx.dag_longest_path(G_mixed) == [0, 1, 2, 4]

    G_mild_cancel = nx.DiGraph(
        [
            (0, 1, {"weight": 1e14}),
            (1, 2, {"weight": -0.3}),
            (2, 3, {"weight": -1e14}),
            (3, 4, {"weight": 2e14}),
        ]
    )
    assert nx.dag_longest_path(G_mild_cancel) == [3, 4]
    assert fallback_calls >= 2


def test_transitive_reduction_multidigraph_and_edge_cases():
    import tracemalloc

    # Empty graphs and isolated nodes
    for cls in (nx.DiGraph, nx.MultiDiGraph):
        empty_tr = nx.transitive_reduction(cls())
        assert isinstance(empty_tr, nx.DiGraph)
        assert len(empty_tr) == 0

        iso = cls()
        iso.add_nodes_from([1, 2, 3])
        iso_tr = nx.transitive_reduction(iso)
        assert set(iso_tr.nodes()) == {1, 2, 3}
        assert len(iso_tr.edges()) == 0

    # Cycles and self-loops raise NetworkXError
    for cls in (nx.DiGraph, nx.MultiDiGraph):
        with pytest.raises(nx.NetworkXError):
            nx.transitive_reduction(cls([(1, 2), (2, 1)]))
        with pytest.raises(nx.NetworkXError):
            nx.transitive_reduction(cls([(1, 1)]))

    # Undirected MultiGraph raises NetworkXNotImplemented
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.transitive_reduction(nx.MultiGraph([(1, 2), (2, 3)]))

    # MultiDiGraph parallel edges and transitive shortcuts
    MG = nx.MultiDiGraph([(1, 2), (1, 2), (2, 3), (2, 3), (1, 3), (1, 3)])
    TR = nx.transitive_reduction(MG)
    assert isinstance(TR, nx.DiGraph)
    assert edges_equal(TR.edges(), [(1, 2), (2, 3)], directed=True)

    # Verify descendants cache is freed on MultiDiGraph with parallel edges
    n = 250
    chain_edges = [(i, i + 1) for i in range(n)]
    DG_chain = nx.DiGraph(chain_edges)
    MG_chain = nx.MultiDiGraph(chain_edges + chain_edges)

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        di_base, _ = tracemalloc.get_traced_memory()
        nx.transitive_reduction(DG_chain)
        _, di_peak = tracemalloc.get_traced_memory()

        tracemalloc.reset_peak()
        multi_base, _ = tracemalloc.get_traced_memory()
        nx.transitive_reduction(MG_chain)
        _, multi_peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert (multi_peak - multi_base) < 4 * (di_peak - di_base)


def test_transitive_closure_undirected_cycles():
    # Simple undirected cycles: reflexive=False (default & 0) adds cycle self-loops
    for n in (3, 4):
        C = nx.cycle_graph(n)
        complete_edges = [(u, v) for u in range(n) for v in range(u + 1, n)]
        loop_edges = [(v, v) for v in range(n)]
        for ref in (False, 0):
            tc = nx.transitive_closure(C, reflexive=ref)
            assert edges_equal(tc.edges(), complete_edges + loop_edges)
        assert edges_equal(
            nx.transitive_closure(C).edges(), complete_edges + loop_edges
        )
        assert edges_equal(
            nx.transitive_closure(C, reflexive=True).edges(),
            complete_edges + loop_edges,
        )
        assert edges_equal(
            nx.transitive_closure(C, reflexive=None).edges(), complete_edges
        )

    # Pure path (all bridges): no self-loops when reflexive=False
    P = nx.path_graph(4)
    assert list(nx.selfloop_edges(nx.transitive_closure(P, reflexive=False))) == []

    # Lollipop (triangle 0-1-2 with pendant tail 2-3-4): loops only on {0, 1, 2}
    L = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)])
    tc_L = nx.transitive_closure(L, reflexive=False)
    expected_L = [(u, v) for u in range(5) for v in range(u + 1, 5)] + [
        (0, 0),
        (1, 1),
        (2, 2),
    ]
    assert edges_equal(tc_L.edges(), expected_L)

    # Barbell with intermediate bridge vertex 6: loops on both triangles, not on 6
    B = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 6), (6, 3), (3, 4), (4, 5), (5, 3)])
    tc_B = nx.transitive_closure(B, reflexive=False)
    assert set(nx.nodes_with_selfloops(tc_B)) == {0, 1, 2, 3, 4, 5}
    assert tc_B.number_of_edges() == 7 * 6 // 2 + 6

    # MultiGraph parallel edges form 2-cycles; pendant vertex gets no self-loop
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, tag="a")
    MG.add_edge(0, 1, tag="b")
    MG.add_edge(1, 2, tag="c")
    tc_MG = nx.transitive_closure(MG, reflexive=False)
    assert set(nx.nodes_with_selfloops(tc_MG)) == {0, 1}
    assert tc_MG.number_of_edges(0, 1) == 2
    assert {d["tag"] for d in tc_MG[0][1].values()} == {"a", "b"}
    assert tc_MG.number_of_edges(0, 2) == 1
    assert tc_MG.number_of_edges(1, 2) == 1
    assert (
        set(nx.nodes_with_selfloops(nx.transitive_closure(MG, reflexive=None))) == set()
    )
    assert set(nx.nodes_with_selfloops(nx.transitive_closure(MG, reflexive=True))) == {
        0,
        1,
        2,
    }

    # MultiGraph with triangle + parallel bridge to node 3 + single edge to node 4
    MG2 = nx.MultiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (2, 3), (3, 4)])
    tc_MG2 = nx.transitive_closure(MG2, reflexive=False)
    assert set(nx.nodes_with_selfloops(tc_MG2)) == {0, 1, 2, 3}

    # MultiGraph parallel edges with distinct falsy keys (0 and "")
    MG_falsy = nx.MultiGraph()
    MG_falsy.add_edge(0, 1, key=0)
    MG_falsy.add_edge(0, 1, key="")
    assert MG_falsy.number_of_edges(0, 1) == 2
    assert set(nx.nodes_with_selfloops(nx.transitive_closure(MG_falsy))) == {0, 1}

    # Existing self-loops are preserved without duplicating
    MG_loop = nx.MultiGraph([(0, 1), (1, 2), (2, 0)])
    MG_loop.add_edge(0, 0, tag="orig")
    tc_loop = nx.transitive_closure(MG_loop, reflexive=False)
    assert tc_loop.number_of_edges(0, 0) == 1
    assert next(iter(tc_loop[0][0].values())) == {"tag": "orig"}
    assert tc_loop.number_of_edges(1, 1) == 1
    assert tc_loop.number_of_edges(2, 2) == 1

    # Self-loop on path node does not leak self-loops to non-cyclic neighbors
    P_loop = nx.Graph([(0, 0), (0, 1), (1, 2)])
    assert set(nx.nodes_with_selfloops(nx.transitive_closure(P_loop))) == {0}

    # Disconnected components: cycle + path + isolated node
    D = nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4)])
    D.add_node(5)
    tc_D = nx.transitive_closure(D, reflexive=False)
    assert edges_equal(
        tc_D.edges(), [(0, 1), (1, 2), (0, 2), (0, 0), (1, 1), (2, 2), (3, 4)]
    )
    assert set(tc_D.nodes()) == {0, 1, 2, 3, 4, 5}

    # Empty undirected graphs
    for cls in (nx.Graph, nx.MultiGraph):
        tc_empty = nx.transitive_closure(cls(), reflexive=False)
        assert len(tc_empty) == 0 and tc_empty.number_of_edges() == 0

    # Filtered views on Graph and MultiGraph
    C3 = nx.cycle_graph(3)
    broken_cycle = nx.subgraph_view(C3, filter_edge=lambda u, v: {u, v} != {0, 2})
    assert list(nx.selfloop_edges(nx.transitive_closure(broken_cycle))) == []

    MG3 = nx.MultiGraph()
    MG3.add_edge(0, 1, key=0)
    MG3.add_edge(0, 1, key=1)
    MG3.add_edge(0, 1, key=2)
    MG3.add_edge(1, 2, key=0)
    one_edge = nx.subgraph_view(
        MG3, filter_edge=lambda u, v, k: {u, v} != {0, 1} or k == 0
    )
    assert list(nx.selfloop_edges(nx.transitive_closure(one_edge))) == []
    two_edges = nx.subgraph_view(
        MG3, filter_edge=lambda u, v, k: {u, v} != {0, 1} or k in (0, 1)
    )
    assert set(nx.nodes_with_selfloops(nx.transitive_closure(two_edges))) == {0, 1}
    no_edges = nx.subgraph_view(MG3, filter_edge=lambda u, v, k: {u, v} != {0, 1})
    tc_no = nx.transitive_closure(no_edges)
    assert edges_equal(tc_no.edges(), [(1, 2)])
