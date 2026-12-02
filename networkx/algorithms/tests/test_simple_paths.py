import random

import pytest

import networkx as nx
from networkx import convert_node_labels_to_integers as cnlti
from networkx.algorithms.simple_paths import (
    _bidirectional_dijkstra,
    _bidirectional_shortest_path,
)
from networkx.utils import arbitrary_element, pairwise


class TestIsSimplePath:
    """Unit tests for the
    :func:`networkx.algorithms.simple_paths.is_simple_path` function.

    """

    def test_empty_list(self):
        """Tests that the empty list is not a valid path, since there
        should be a one-to-one correspondence between paths as lists of
        nodes and paths as lists of edges.

        """
        G = nx.trivial_graph()
        assert not nx.is_simple_path(G, [])

    def test_trivial_path(self):
        """Tests that the trivial path, a path of length one, is
        considered a simple path in a graph.

        """
        G = nx.trivial_graph()
        assert nx.is_simple_path(G, [0])

    def test_trivial_nonpath(self):
        """Tests that a list whose sole element is an object not in the
        graph is not considered a simple path.

        """
        G = nx.trivial_graph()
        assert not nx.is_simple_path(G, ["not a node"])

    def test_simple_path(self):
        G = nx.path_graph(2)
        assert nx.is_simple_path(G, [0, 1])

    def test_non_simple_path(self):
        G = nx.path_graph(2)
        assert not nx.is_simple_path(G, [0, 1, 0])

    def test_cycle(self):
        G = nx.cycle_graph(3)
        assert not nx.is_simple_path(G, [0, 1, 2, 0])

    def test_missing_node(self):
        G = nx.path_graph(2)
        assert not nx.is_simple_path(G, [0, 2])

    def test_missing_starting_node(self):
        G = nx.path_graph(2)
        assert not nx.is_simple_path(G, [2, 0])

    def test_directed_path(self):
        G = nx.DiGraph([(0, 1), (1, 2)])
        assert nx.is_simple_path(G, [0, 1, 2])

    def test_directed_non_path(self):
        G = nx.DiGraph([(0, 1), (1, 2)])
        assert not nx.is_simple_path(G, [2, 1, 0])

    def test_directed_cycle(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        assert not nx.is_simple_path(G, [0, 1, 2, 0])

    def test_multigraph(self):
        G = nx.MultiGraph([(0, 1), (0, 1)])
        assert nx.is_simple_path(G, [0, 1])

    def test_multidigraph(self):
        G = nx.MultiDiGraph([(0, 1), (0, 1), (1, 0), (1, 0)])
        assert nx.is_simple_path(G, [0, 1])


# Tests for all_simple_paths
def test_all_simple_paths():
    G = nx.path_graph(4)
    paths = nx.all_simple_paths(G, 0, 3)
    assert {tuple(p) for p in paths} == {(0, 1, 2, 3)}


def test_all_simple_paths_with_two_targets_emits_two_paths():
    G = nx.path_graph(4)
    G.add_edge(2, 4)
    paths = nx.all_simple_paths(G, 0, [3, 4])
    assert {tuple(p) for p in paths} == {(0, 1, 2, 3), (0, 1, 2, 4)}


def test_digraph_all_simple_paths_with_two_targets_emits_two_paths():
    G = nx.path_graph(4, create_using=nx.DiGraph())
    G.add_edge(2, 4)
    paths = nx.all_simple_paths(G, 0, [3, 4])
    assert {tuple(p) for p in paths} == {(0, 1, 2, 3), (0, 1, 2, 4)}


def test_all_simple_paths_with_two_targets_cutoff():
    G = nx.path_graph(4)
    G.add_edge(2, 4)
    paths = nx.all_simple_paths(G, 0, [3, 4], cutoff=3)
    assert {tuple(p) for p in paths} == {(0, 1, 2, 3), (0, 1, 2, 4)}


def test_digraph_all_simple_paths_with_two_targets_cutoff():
    G = nx.path_graph(4, create_using=nx.DiGraph())
    G.add_edge(2, 4)
    paths = nx.all_simple_paths(G, 0, [3, 4], cutoff=3)
    assert {tuple(p) for p in paths} == {(0, 1, 2, 3), (0, 1, 2, 4)}


def test_all_simple_paths_with_two_targets_in_line_emits_two_paths():
    G = nx.path_graph(4)
    paths = nx.all_simple_paths(G, 0, [2, 3])
    assert {tuple(p) for p in paths} == {(0, 1, 2), (0, 1, 2, 3)}


def test_all_simple_paths_ignores_cycle():
    G = nx.cycle_graph(3, create_using=nx.DiGraph())
    G.add_edge(1, 3)
    paths = nx.all_simple_paths(G, 0, 3)
    assert {tuple(p) for p in paths} == {(0, 1, 3)}


def test_all_simple_paths_with_two_targets_inside_cycle_emits_two_paths():
    G = nx.cycle_graph(3, create_using=nx.DiGraph())
    G.add_edge(1, 3)
    paths = nx.all_simple_paths(G, 0, [2, 3])
    assert {tuple(p) for p in paths} == {(0, 1, 2), (0, 1, 3)}


def test_all_simple_paths_source_target():
    G = nx.path_graph(4)
    assert list(nx.all_simple_paths(G, 1, 1)) == [[1]]


def test_all_simple_paths_cutoff():
    G = nx.complete_graph(4)
    paths = nx.all_simple_paths(G, 0, 1, cutoff=1)
    assert {tuple(p) for p in paths} == {(0, 1)}
    paths = nx.all_simple_paths(G, 0, 1, cutoff=2)
    assert {tuple(p) for p in paths} == {(0, 1), (0, 2, 1), (0, 3, 1)}


def test_all_simple_paths_on_non_trivial_graph():
    """you may need to draw this graph to make sure it is reasonable"""
    G = nx.path_graph(5, create_using=nx.DiGraph())
    G.add_edges_from([(0, 5), (1, 5), (1, 3), (5, 4), (4, 2), (4, 3)])
    paths = nx.all_simple_paths(G, 1, [2, 3])
    assert {tuple(p) for p in paths} == {
        (1, 2),
        (1, 3, 4, 2),
        (1, 5, 4, 2),
        (1, 3),
        (1, 2, 3),
        (1, 5, 4, 3),
        (1, 5, 4, 2, 3),
    }
    paths = nx.all_simple_paths(G, 1, [2, 3], cutoff=3)
    assert {tuple(p) for p in paths} == {
        (1, 2),
        (1, 3, 4, 2),
        (1, 5, 4, 2),
        (1, 3),
        (1, 2, 3),
        (1, 5, 4, 3),
    }
    paths = nx.all_simple_paths(G, 1, [2, 3], cutoff=2)
    assert {tuple(p) for p in paths} == {(1, 2), (1, 3), (1, 2, 3)}


def test_all_simple_paths_multigraph():
    G = nx.MultiGraph([(1, 2), (1, 2)])
    assert list(nx.all_simple_paths(G, 1, 1)) == [[1]]
    nx.add_path(G, [3, 1, 10, 2])
    paths = list(nx.all_simple_paths(G, 1, 2))
    assert len(paths) == 3
    assert {tuple(p) for p in paths} == {(1, 2), (1, 2), (1, 10, 2)}


def test_all_simple_paths_multigraph_with_cutoff():
    G = nx.MultiGraph([(1, 2), (1, 2), (1, 10), (10, 2)])
    paths = list(nx.all_simple_paths(G, 1, 2, cutoff=1))
    assert len(paths) == 2
    assert {tuple(p) for p in paths} == {(1, 2), (1, 2)}

    # See GitHub issue #6732.
    G = nx.MultiGraph([(0, 1), (0, 2)])
    assert list(nx.all_simple_paths(G, 0, {1, 2}, cutoff=1)) == [[0, 1], [0, 2]]


def test_all_simple_paths_directed():
    G = nx.DiGraph()
    nx.add_path(G, [1, 2, 3])
    nx.add_path(G, [3, 2, 1])
    paths = nx.all_simple_paths(G, 1, 3)
    assert {tuple(p) for p in paths} == {(1, 2, 3)}


def test_all_simple_paths_empty():
    G = nx.path_graph(4)
    paths = nx.all_simple_paths(G, 0, 3, cutoff=2)
    assert list(paths) == []


def test_all_simple_paths_corner_cases():
    assert list(nx.all_simple_paths(nx.empty_graph(2), 0, 0)) == [[0]]
    assert list(nx.all_simple_paths(nx.empty_graph(2), 0, 1)) == []
    assert list(nx.all_simple_paths(nx.path_graph(9), 0, 8, 0)) == []


def test_all_simple_paths_source_in_targets():
    # See GitHub issue #6690.
    G = nx.path_graph(3)
    assert list(nx.all_simple_paths(G, 0, {0, 1, 2})) == [[0], [0, 1], [0, 1, 2]]


def hamiltonian_path(G, source):
    source = arbitrary_element(G)
    neighbors = set(G[source]) - {source}
    n = len(G)
    for target in neighbors:
        for path in nx.all_simple_paths(G, source, target):
            if len(path) == n:
                yield path


def test_hamiltonian_path():
    from itertools import permutations

    G = nx.complete_graph(4)
    paths = [list(p) for p in hamiltonian_path(G, 0)]
    exact = [[0] + list(p) for p in permutations([1, 2, 3], 3)]
    assert sorted(paths) == sorted(exact)


def test_cutoff_zero():
    G = nx.complete_graph(4)
    paths = nx.all_simple_paths(G, 0, 3, cutoff=0)
    assert [list(p) for p in paths] == []
    paths = nx.all_simple_paths(nx.MultiGraph(G), 0, 3, cutoff=0)
    assert [list(p) for p in paths] == []


def test_source_missing():
    with pytest.raises(nx.NodeNotFound):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        list(nx.all_simple_paths(nx.MultiGraph(G), 0, 3))


def test_target_missing():
    with pytest.raises(nx.NodeNotFound):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        list(nx.all_simple_paths(nx.MultiGraph(G), 1, 4))


# Tests for all_simple_edge_paths
def test_all_simple_edge_paths():
    G = nx.path_graph(4)
    paths = nx.all_simple_edge_paths(G, 0, 3)
    assert {tuple(p) for p in paths} == {((0, 1), (1, 2), (2, 3))}


def test_all_simple_edge_paths_empty_path():
    G = nx.empty_graph(1)
    assert list(nx.all_simple_edge_paths(G, 0, 0)) == [[]]


def test_all_simple_edge_paths_with_two_targets_emits_two_paths():
    G = nx.path_graph(4)
    G.add_edge(2, 4)
    paths = nx.all_simple_edge_paths(G, 0, [3, 4])
    assert {tuple(p) for p in paths} == {
        ((0, 1), (1, 2), (2, 3)),
        ((0, 1), (1, 2), (2, 4)),
    }


def test_digraph_all_simple_edge_paths_with_two_targets_emits_two_paths():
    G = nx.path_graph(4, create_using=nx.DiGraph())
    G.add_edge(2, 4)
    paths = nx.all_simple_edge_paths(G, 0, [3, 4])
    assert {tuple(p) for p in paths} == {
        ((0, 1), (1, 2), (2, 3)),
        ((0, 1), (1, 2), (2, 4)),
    }


def test_all_simple_edge_paths_with_two_targets_cutoff():
    G = nx.path_graph(4)
    G.add_edge(2, 4)
    paths = nx.all_simple_edge_paths(G, 0, [3, 4], cutoff=3)
    assert {tuple(p) for p in paths} == {
        ((0, 1), (1, 2), (2, 3)),
        ((0, 1), (1, 2), (2, 4)),
    }


def test_digraph_all_simple_edge_paths_with_two_targets_cutoff():
    G = nx.path_graph(4, create_using=nx.DiGraph())
    G.add_edge(2, 4)
    paths = nx.all_simple_edge_paths(G, 0, [3, 4], cutoff=3)
    assert {tuple(p) for p in paths} == {
        ((0, 1), (1, 2), (2, 3)),
        ((0, 1), (1, 2), (2, 4)),
    }


def test_all_simple_edge_paths_with_two_targets_in_line_emits_two_paths():
    G = nx.path_graph(4)
    paths = nx.all_simple_edge_paths(G, 0, [2, 3])
    assert {tuple(p) for p in paths} == {((0, 1), (1, 2)), ((0, 1), (1, 2), (2, 3))}


def test_all_simple_edge_paths_ignores_cycle():
    G = nx.cycle_graph(3, create_using=nx.DiGraph())
    G.add_edge(1, 3)
    paths = nx.all_simple_edge_paths(G, 0, 3)
    assert {tuple(p) for p in paths} == {((0, 1), (1, 3))}


def test_all_simple_edge_paths_with_two_targets_inside_cycle_emits_two_paths():
    G = nx.cycle_graph(3, create_using=nx.DiGraph())
    G.add_edge(1, 3)
    paths = nx.all_simple_edge_paths(G, 0, [2, 3])
    assert {tuple(p) for p in paths} == {((0, 1), (1, 2)), ((0, 1), (1, 3))}


def test_all_simple_edge_paths_source_target():
    G = nx.path_graph(4)
    paths = nx.all_simple_edge_paths(G, 1, 1)
    assert list(paths) == [[]]


def test_all_simple_edge_paths_cutoff():
    G = nx.complete_graph(4)
    paths = nx.all_simple_edge_paths(G, 0, 1, cutoff=1)
    assert {tuple(p) for p in paths} == {((0, 1),)}
    paths = nx.all_simple_edge_paths(G, 0, 1, cutoff=2)
    assert {tuple(p) for p in paths} == {((0, 1),), ((0, 2), (2, 1)), ((0, 3), (3, 1))}


def test_all_simple_edge_paths_on_non_trivial_graph():
    """you may need to draw this graph to make sure it is reasonable"""
    G = nx.path_graph(5, create_using=nx.DiGraph())
    G.add_edges_from([(0, 5), (1, 5), (1, 3), (5, 4), (4, 2), (4, 3)])
    paths = nx.all_simple_edge_paths(G, 1, [2, 3])
    assert {tuple(p) for p in paths} == {
        ((1, 2),),
        ((1, 3), (3, 4), (4, 2)),
        ((1, 5), (5, 4), (4, 2)),
        ((1, 3),),
        ((1, 2), (2, 3)),
        ((1, 5), (5, 4), (4, 3)),
        ((1, 5), (5, 4), (4, 2), (2, 3)),
    }
    paths = nx.all_simple_edge_paths(G, 1, [2, 3], cutoff=3)
    assert {tuple(p) for p in paths} == {
        ((1, 2),),
        ((1, 3), (3, 4), (4, 2)),
        ((1, 5), (5, 4), (4, 2)),
        ((1, 3),),
        ((1, 2), (2, 3)),
        ((1, 5), (5, 4), (4, 3)),
    }
    paths = nx.all_simple_edge_paths(G, 1, [2, 3], cutoff=2)
    assert {tuple(p) for p in paths} == {((1, 2),), ((1, 3),), ((1, 2), (2, 3))}


def test_all_simple_edge_paths_multigraph():
    G = nx.MultiGraph([(1, 2), (1, 2)])
    paths = nx.all_simple_edge_paths(G, 1, 1)
    assert list(paths) == [[]]
    nx.add_path(G, [3, 1, 10, 2])
    paths = list(nx.all_simple_edge_paths(G, 1, 2))
    assert len(paths) == 3
    assert {tuple(p) for p in paths} == {
        ((1, 2, 0),),
        ((1, 2, 1),),
        ((1, 10, 0), (10, 2, 0)),
    }


def test_all_simple_edge_paths_multigraph_with_cutoff():
    G = nx.MultiGraph([(1, 2), (1, 2), (1, 10), (10, 2)])
    paths = list(nx.all_simple_edge_paths(G, 1, 2, cutoff=1))
    assert len(paths) == 2
    assert {tuple(p) for p in paths} == {((1, 2, 0),), ((1, 2, 1),)}


def test_all_simple_edge_paths_directed():
    G = nx.DiGraph()
    nx.add_path(G, [1, 2, 3])
    nx.add_path(G, [3, 2, 1])
    paths = nx.all_simple_edge_paths(G, 1, 3)
    assert {tuple(p) for p in paths} == {((1, 2), (2, 3))}


def test_all_simple_edge_paths_empty():
    G = nx.path_graph(4)
    paths = nx.all_simple_edge_paths(G, 0, 3, cutoff=2)
    assert list(paths) == []


def test_all_simple_edge_paths_corner_cases():
    assert list(nx.all_simple_edge_paths(nx.empty_graph(2), 0, 0)) == [[]]
    assert list(nx.all_simple_edge_paths(nx.empty_graph(2), 0, 1)) == []
    assert list(nx.all_simple_edge_paths(nx.path_graph(9), 0, 8, 0)) == []


def test_all_simple_edge_paths_ignores_self_loop():
    G = nx.Graph([(0, 0), (0, 1), (1, 1), (1, 2)])
    assert list(nx.all_simple_edge_paths(G, 0, 2)) == [[(0, 1), (1, 2)]]


def hamiltonian_edge_path(G, source):
    source = arbitrary_element(G)
    neighbors = set(G[source]) - {source}
    n = len(G)
    for target in neighbors:
        for path in nx.all_simple_edge_paths(G, source, target):
            if len(path) == n - 1:
                yield path


def test_hamiltonian__edge_path():
    from itertools import permutations

    G = nx.complete_graph(4)
    paths = hamiltonian_edge_path(G, 0)
    exact = [list(pairwise([0] + list(p))) for p in permutations([1, 2, 3], 3)]
    assert sorted(exact) == sorted(paths)


def test_edge_cutoff_zero():
    G = nx.complete_graph(4)
    paths = nx.all_simple_edge_paths(G, 0, 3, cutoff=0)
    assert [list(p) for p in paths] == []
    paths = nx.all_simple_edge_paths(nx.MultiGraph(G), 0, 3, cutoff=0)
    assert [list(p) for p in paths] == []


def test_edge_source_missing():
    with pytest.raises(nx.NodeNotFound):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        list(nx.all_simple_edge_paths(nx.MultiGraph(G), 0, 3))


def test_edge_target_missing():
    with pytest.raises(nx.NodeNotFound):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        list(nx.all_simple_edge_paths(nx.MultiGraph(G), 1, 4))


@pytest.mark.parametrize("func", [nx.all_simple_paths, nx.all_simple_edge_paths])
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_all_simple_paths_missing_str_and_bytes_target(func, graph_cls):
    G = graph_cls([("a", "b"), ("b", "c")])
    with pytest.raises(nx.NodeNotFound):
        list(func(G, "a", "bc"))
    with pytest.raises(nx.NodeNotFound):
        list(func(G, "a", ""))

    G_bytes = graph_cls([(b"a", b"b"), (b"b", b"c")])
    with pytest.raises(nx.NodeNotFound):
        list(func(G_bytes, b"a", b"bc"))

    # bytes iterates to ints (ord('b')=98, ord('c')=99); must not match int nodes
    G_ints = graph_cls([(97, 98), (98, 99)])
    with pytest.raises(nx.NodeNotFound):
        list(func(G_ints, 97, b"bc"))

    # Present str and bytes nodes still work normally
    G_present_str = graph_cls([("ab", "cd")])
    assert len(list(func(G_present_str, "ab", "cd"))) == 1
    G_present_bytes = graph_cls([(b"ab", b"cd")])
    assert len(list(func(G_present_bytes, b"ab", b"cd"))) == 1

    # Unhashable elements inside target iterable still raise NodeNotFound
    with pytest.raises(nx.NodeNotFound):
        list(func(G_ints, 97, [[98]]))


class _CountingEdgeView:
    def __init__(self, view, calls):
        self._view = view
        self._calls = calls

    def __call__(self, nbunch=None, *args, **kwargs):
        if nbunch is not None:
            self._calls.append(nbunch)
        return self._view(nbunch, *args, **kwargs)

    def __iter__(self):
        return iter(self._view)

    def __len__(self):
        return len(self._view)

    def __contains__(self, item):
        return item in self._view

    def __getattr__(self, name):
        return getattr(self._view, name)


@pytest.mark.parametrize("func", [nx.all_simple_paths, nx.all_simple_edge_paths])
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_all_simple_paths_missing_target_list_no_exploration(
    func, graph_cls, monkeypatch
):
    G = nx.complete_graph(6, create_using=graph_cls())
    calls = []
    monkeypatch.setattr(G, "edges", _CountingEdgeView(G.edges, calls))
    assert list(func(G, 0, [999])) == []
    assert calls == []


@pytest.mark.parametrize("func", [nx.all_simple_paths, nx.all_simple_edge_paths])
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_all_simple_paths_mixed_target_list_stops_at_present_targets(
    func, graph_cls, monkeypatch
):
    # Attach a K_6 clique behind node 1: 0 -> 1 -> 2 -> K_6(2..7)
    G = graph_cls()
    G.add_edges_from([(0, 1), (1, 2)])
    if G.is_multigraph():
        G.add_edge(0, 1)
    clique = nx.complete_graph(range(2, 8), create_using=graph_cls())
    G.add_edges_from(clique.edges())

    calls = []
    monkeypatch.setattr(G, "edges", _CountingEdgeView(G.edges, calls))
    paths = list(func(G, 0, [1, 999]))
    expected_count = 2 if G.is_multigraph() else 1
    assert len(paths) == expected_count
    assert set(calls) <= {0}

    calls.clear()
    self_paths = list(func(G, 0, [0, 999]))
    assert len(self_paths) == 1
    assert calls == []


@pytest.mark.parametrize("func", [nx.all_simple_paths, nx.all_simple_edge_paths])
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_all_simple_paths_missing_targets_no_factorial_blowup(func, graph_cls):
    # Complete graph K_15 would take O(15!) if missing target 999 were retained
    K15 = nx.complete_graph(15, create_using=graph_cls())
    assert list(func(K15, 0, [999])) == []

    # 0 -> 1 -> 2 -> K_15(2..16): stops at 1 instead of entering the K_15 clique
    G = graph_cls()
    G.add_edges_from([(0, 1), (1, 2)])
    if G.is_multigraph():
        G.add_edge(0, 1)
    clique = nx.complete_graph(range(2, 17), create_using=graph_cls())
    G.add_edges_from(clique.edges())

    paths = list(func(G, 0, [1, 999]))
    if func is nx.all_simple_paths:
        assert paths == ([[0, 1], [0, 1]] if G.is_multigraph() else [[0, 1]])
    else:
        assert paths == (
            [[(0, 1, 0)], [(0, 1, 1)]] if G.is_multigraph() else [[(0, 1)]]
        )
    assert list(func(G, 0, [0, 999])) == (
        [[0]] if func is nx.all_simple_paths else [[]]
    )


# Tests for shortest_simple_paths
def test_shortest_simple_paths():
    G = cnlti(nx.grid_2d_graph(4, 4), first_label=1, ordering="sorted")
    paths = nx.shortest_simple_paths(G, 1, 12)
    assert next(paths) == [1, 2, 3, 4, 8, 12]
    assert next(paths) == [1, 5, 6, 7, 8, 12]
    assert [len(path) for path in nx.shortest_simple_paths(G, 1, 12)] == sorted(
        len(path) for path in nx.all_simple_paths(G, 1, 12)
    )


def test_shortest_simple_paths_singleton_path():
    G = nx.empty_graph(3)
    assert list(nx.shortest_simple_paths(G, 0, 0)) == [[0]]


def test_shortest_simple_paths_directed():
    G = nx.cycle_graph(7, create_using=nx.DiGraph())
    paths = nx.shortest_simple_paths(G, 0, 3)
    assert list(paths) == [[0, 1, 2, 3]]


def test_shortest_simple_paths_directed_with_weight_function():
    def cost(u, v, x):
        return 1

    G = cnlti(nx.grid_2d_graph(4, 4), first_label=1, ordering="sorted")
    paths = nx.shortest_simple_paths(G, 1, 12)
    assert next(paths) == [1, 2, 3, 4, 8, 12]
    assert next(paths) == [1, 5, 6, 7, 8, 12]
    assert [
        len(path) for path in nx.shortest_simple_paths(G, 1, 12, weight=cost)
    ] == sorted(len(path) for path in nx.all_simple_paths(G, 1, 12))


def test_shortest_simple_paths_with_weight_function():
    def cost(u, v, x):
        return 1

    G = nx.cycle_graph(7, create_using=nx.DiGraph())
    paths = nx.shortest_simple_paths(G, 0, 3, weight=cost)
    assert list(paths) == [[0, 1, 2, 3]]


def test_shortest_simple_paths_with_none_weight_function():
    def cost(u, v, x):
        delta = abs(u - v)
        # ignore interior edges
        return 1 if (delta == 1 or delta == 4) else None

    G = nx.complete_graph(5)
    paths = nx.shortest_simple_paths(G, 0, 2, weight=cost)
    assert list(paths) == [[0, 1, 2], [0, 4, 3, 2]]


def test_Greg_Bernstein():
    g1 = nx.Graph()
    g1.add_nodes_from(["N0", "N1", "N2", "N3", "N4"])
    g1.add_edge("N4", "N1", weight=10.0, capacity=50, name="L5")
    g1.add_edge("N4", "N0", weight=7.0, capacity=40, name="L4")
    g1.add_edge("N0", "N1", weight=10.0, capacity=45, name="L1")
    g1.add_edge("N3", "N0", weight=10.0, capacity=50, name="L0")
    g1.add_edge("N2", "N3", weight=12.0, capacity=30, name="L2")
    g1.add_edge("N1", "N2", weight=15.0, capacity=42, name="L3")
    solution = [["N1", "N0", "N3"], ["N1", "N2", "N3"], ["N1", "N4", "N0", "N3"]]
    result = list(nx.shortest_simple_paths(g1, "N1", "N3", weight="weight"))
    assert result == solution


def test_weighted_shortest_simple_path():
    def cost_func(path):
        return sum(G.adj[u][v]["weight"] for (u, v) in zip(path, path[1:]))

    G = nx.complete_graph(5)
    weight = {(u, v): random.randint(1, 100) for (u, v) in G.edges()}
    nx.set_edge_attributes(G, weight, "weight")
    cost = 0
    for path in nx.shortest_simple_paths(G, 0, 3, weight="weight"):
        this_cost = cost_func(path)
        assert cost <= this_cost
        cost = this_cost


def test_directed_weighted_shortest_simple_path():
    def cost_func(path):
        return sum(G.adj[u][v]["weight"] for (u, v) in zip(path, path[1:]))

    G = nx.complete_graph(5)
    G = G.to_directed()
    weight = {(u, v): random.randint(1, 100) for (u, v) in G.edges()}
    nx.set_edge_attributes(G, weight, "weight")
    cost = 0
    for path in nx.shortest_simple_paths(G, 0, 3, weight="weight"):
        this_cost = cost_func(path)
        assert cost <= this_cost
        cost = this_cost


def test_weighted_shortest_simple_path_issue2427():
    G = nx.Graph()
    G.add_edge("IN", "OUT", weight=2)
    G.add_edge("IN", "A", weight=1)
    G.add_edge("IN", "B", weight=2)
    G.add_edge("B", "OUT", weight=2)
    assert list(nx.shortest_simple_paths(G, "IN", "OUT", weight="weight")) == [
        ["IN", "OUT"],
        ["IN", "B", "OUT"],
    ]
    G = nx.Graph()
    G.add_edge("IN", "OUT", weight=10)
    G.add_edge("IN", "A", weight=1)
    G.add_edge("IN", "B", weight=1)
    G.add_edge("B", "OUT", weight=1)
    assert list(nx.shortest_simple_paths(G, "IN", "OUT", weight="weight")) == [
        ["IN", "B", "OUT"],
        ["IN", "OUT"],
    ]


def test_directed_weighted_shortest_simple_path_issue2427():
    G = nx.DiGraph()
    G.add_edge("IN", "OUT", weight=2)
    G.add_edge("IN", "A", weight=1)
    G.add_edge("IN", "B", weight=2)
    G.add_edge("B", "OUT", weight=2)
    assert list(nx.shortest_simple_paths(G, "IN", "OUT", weight="weight")) == [
        ["IN", "OUT"],
        ["IN", "B", "OUT"],
    ]
    G = nx.DiGraph()
    G.add_edge("IN", "OUT", weight=10)
    G.add_edge("IN", "A", weight=1)
    G.add_edge("IN", "B", weight=1)
    G.add_edge("B", "OUT", weight=1)
    assert list(nx.shortest_simple_paths(G, "IN", "OUT", weight="weight")) == [
        ["IN", "B", "OUT"],
        ["IN", "OUT"],
    ]


def test_weight_name():
    G = nx.cycle_graph(7)
    nx.set_edge_attributes(G, 1, "weight")
    nx.set_edge_attributes(G, 1, "foo")
    G.adj[1][2]["foo"] = 7
    paths = list(nx.shortest_simple_paths(G, 0, 3, weight="foo"))
    solution = [[0, 6, 5, 4, 3], [0, 1, 2, 3]]
    assert paths == solution


def test_ssp_source_missing():
    with pytest.raises(nx.NodeNotFound):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        list(nx.shortest_simple_paths(G, 0, 3))


def test_ssp_target_missing():
    with pytest.raises(nx.NodeNotFound):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        list(nx.shortest_simple_paths(G, 1, 4))


def test_ssp_multigraph():
    with pytest.raises(nx.NetworkXNotImplemented):
        G = nx.MultiGraph()
        nx.add_path(G, [1, 2, 3])
        list(nx.shortest_simple_paths(G, 1, 4))


def test_ssp_source_missing2():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2])
        nx.add_path(G, [3, 4, 5])
        list(nx.shortest_simple_paths(G, 0, 3))


def test_bidirectional_shortest_path_restricted_cycle():
    cycle = nx.cycle_graph(7)
    length, path = _bidirectional_shortest_path(cycle, 0, 3)
    assert path == [0, 1, 2, 3]
    length, path = _bidirectional_shortest_path(cycle, 0, 3, ignore_nodes=[1])
    assert path == [0, 6, 5, 4, 3]


def test_bidirectional_shortest_path_restricted_wheel():
    wheel = nx.wheel_graph(6)
    length, path = _bidirectional_shortest_path(wheel, 1, 3)
    assert path in [[1, 0, 3], [1, 2, 3]]
    length, path = _bidirectional_shortest_path(wheel, 1, 3, ignore_nodes=[0])
    assert path == [1, 2, 3]
    length, path = _bidirectional_shortest_path(wheel, 1, 3, ignore_nodes=[0, 2])
    assert path == [1, 5, 4, 3]
    length, path = _bidirectional_shortest_path(
        wheel, 1, 3, ignore_edges=[(1, 0), (5, 0), (2, 3)]
    )
    assert path in [[1, 2, 0, 3], [1, 5, 4, 3]]


def test_bidirectional_shortest_path_restricted_directed_cycle():
    directed_cycle = nx.cycle_graph(7, create_using=nx.DiGraph())
    length, path = _bidirectional_shortest_path(directed_cycle, 0, 3)
    assert path == [0, 1, 2, 3]
    pytest.raises(
        nx.NetworkXNoPath,
        _bidirectional_shortest_path,
        directed_cycle,
        0,
        3,
        ignore_nodes=[1],
    )
    length, path = _bidirectional_shortest_path(
        directed_cycle, 0, 3, ignore_edges=[(2, 1)]
    )
    assert path == [0, 1, 2, 3]
    pytest.raises(
        nx.NetworkXNoPath,
        _bidirectional_shortest_path,
        directed_cycle,
        0,
        3,
        ignore_edges=[(1, 2)],
    )


def test_bidirectional_shortest_path_ignore():
    G = nx.Graph()
    nx.add_path(G, [1, 2])
    nx.add_path(G, [1, 3])
    nx.add_path(G, [1, 4])
    pytest.raises(
        nx.NetworkXNoPath, _bidirectional_shortest_path, G, 1, 2, ignore_nodes=[1]
    )
    pytest.raises(
        nx.NetworkXNoPath, _bidirectional_shortest_path, G, 1, 2, ignore_nodes=[2]
    )
    G = nx.Graph()
    nx.add_path(G, [1, 3])
    nx.add_path(G, [1, 4])
    nx.add_path(G, [3, 2])
    pytest.raises(
        nx.NetworkXNoPath, _bidirectional_shortest_path, G, 1, 2, ignore_nodes=[1, 2]
    )


def validate_path(G, s, t, soln_len, path):
    assert path[0] == s
    assert path[-1] == t
    assert soln_len == sum(
        G[u][v].get("weight", 1) for u, v in zip(path[:-1], path[1:])
    )


def validate_length_path(G, s, t, soln_len, length, path):
    assert soln_len == length
    validate_path(G, s, t, length, path)


def test_bidirectional_dijkstra_restricted():
    XG = nx.DiGraph()
    XG.add_weighted_edges_from(
        [
            ("s", "u", 10),
            ("s", "x", 5),
            ("u", "v", 1),
            ("u", "x", 2),
            ("v", "y", 1),
            ("x", "u", 3),
            ("x", "v", 5),
            ("x", "y", 2),
            ("y", "s", 7),
            ("y", "v", 6),
        ]
    )

    XG3 = nx.Graph()
    XG3.add_weighted_edges_from(
        [[0, 1, 2], [1, 2, 12], [2, 3, 1], [3, 4, 5], [4, 5, 1], [5, 0, 10]]
    )
    validate_length_path(XG, "s", "v", 9, *_bidirectional_dijkstra(XG, "s", "v"))
    validate_length_path(
        XG, "s", "v", 10, *_bidirectional_dijkstra(XG, "s", "v", ignore_nodes=["u"])
    )
    validate_length_path(
        XG,
        "s",
        "v",
        11,
        *_bidirectional_dijkstra(XG, "s", "v", ignore_edges=[("s", "x")]),
    )
    pytest.raises(
        nx.NetworkXNoPath,
        _bidirectional_dijkstra,
        XG,
        "s",
        "v",
        ignore_nodes=["u"],
        ignore_edges=[("s", "x")],
    )
    validate_length_path(XG3, 0, 3, 15, *_bidirectional_dijkstra(XG3, 0, 3))
    validate_length_path(
        XG3, 0, 3, 16, *_bidirectional_dijkstra(XG3, 0, 3, ignore_nodes=[1])
    )
    validate_length_path(
        XG3, 0, 3, 16, *_bidirectional_dijkstra(XG3, 0, 3, ignore_edges=[(2, 3)])
    )
    pytest.raises(
        nx.NetworkXNoPath,
        _bidirectional_dijkstra,
        XG3,
        0,
        3,
        ignore_nodes=[1],
        ignore_edges=[(5, 4)],
    )


def test_bidirectional_dijkstra_no_path():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        nx.add_path(G, [4, 5, 6])
        _bidirectional_dijkstra(G, 1, 6)


def test_bidirectional_dijkstra_ignore():
    G = nx.Graph()
    nx.add_path(G, [1, 2, 10])
    nx.add_path(G, [1, 3, 10])
    pytest.raises(nx.NetworkXNoPath, _bidirectional_dijkstra, G, 1, 2, ignore_nodes=[1])
    pytest.raises(nx.NetworkXNoPath, _bidirectional_dijkstra, G, 1, 2, ignore_nodes=[2])
    pytest.raises(
        nx.NetworkXNoPath, _bidirectional_dijkstra, G, 1, 2, ignore_nodes=[1, 2]
    )


def test_shortest_simple_paths_narrow_numpy_weights():
    np = pytest.importorskip("numpy")

    # uint8 wrap-around: 200+200 wraps to 144 < 150+50=200 without unwrapping
    G_u8 = nx.Graph(
        [
            (0, 1, {"w": np.uint8(200)}),
            (1, 3, {"w": np.uint8(200)}),
            (0, 2, {"w": np.uint8(150)}),
            (2, 3, {"w": np.uint8(50)}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_u8, 0, 3, weight="w")) == [
        [0, 2, 3],
        [0, 1, 3],
    ]
    assert list(
        nx.shortest_simple_paths(G_u8, 0, 3, weight=lambda u, v, d: d["w"])
    ) == [[0, 2, 3], [0, 1, 3]]
    assert _bidirectional_dijkstra(G_u8, 0, 3, weight="w") == (200, [0, 2, 3])

    # Multi-hop uint8 root exercises length_func(root)
    G_u8_root = nx.DiGraph(
        [
            (0, 1, {"w": np.uint8(200)}),
            (1, 2, {"w": np.uint8(200)}),
            (2, 4, {"w": np.uint8(10)}),
            (2, 3, {"w": np.uint8(20)}),
            (3, 4, {"w": np.uint8(20)}),
            (0, 5, {"w": np.uint8(210)}),
            (5, 4, {"w": np.uint8(210)}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_u8_root, 0, 4, weight="w")) == [
        [0, 1, 2, 4],
        [0, 5, 4],
        [0, 1, 2, 3, 4],
    ]

    # int8 wrap-around: 100+100 wraps to -56
    G_i8 = nx.Graph(
        [
            (0, 1, {"w": np.int8(100)}),
            (1, 3, {"w": np.int8(100)}),
            (0, 2, {"w": np.int8(60)}),
            (2, 3, {"w": np.int8(60)}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_i8, 0, 3, weight="w")) == [
        [0, 2, 3],
        [0, 1, 3],
    ]

    # float16 and float32 overflow to inf
    G_f16 = nx.Graph(
        [
            (0, 1, {"w": np.float16(40000)}),
            (1, 3, {"w": np.float16(40000)}),
            (0, 2, {"w": np.float16(35000)}),
            (2, 3, {"w": np.float16(35000)}),
            (0, 4, {"w": np.float16(10000)}),
            (4, 3, {"w": np.float16(10000)}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_f16, 0, 3, weight="w")) == [
        [0, 4, 3],
        [0, 2, 3],
        [0, 1, 3],
    ]

    G_f32 = nx.Graph(
        [
            (0, 1, {"w": np.float32(3e38)}),
            (1, 3, {"w": np.float32(3e38)}),
            (0, 2, {"w": np.float32(2e38)}),
            (2, 3, {"w": np.float32(2e38)}),
            (0, 4, {"w": np.float32(1e38)}),
            (4, 3, {"w": np.float32(1e38)}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_f32, 0, 3, weight="w")) == [
        [0, 4, 3],
        [0, 2, 3],
        [0, 1, 3],
    ]


@pytest.mark.parametrize("nan_val", [float("nan")])
def test_shortest_simple_paths_nan_and_decimal_nan(nan_val):
    from decimal import Decimal

    G_nan = nx.Graph([(0, 1, {"w": nan_val}), (0, 2, {"w": 1.0}), (2, 1, {"w": 1.0})])
    assert list(nx.shortest_simple_paths(G_nan, 0, 1, weight="w")) == [[0, 2, 1]]
    assert list(
        nx.shortest_simple_paths(G_nan, 0, 1, weight=lambda u, v, d: d["w"])
    ) == [[0, 2, 1]]
    assert _bidirectional_dijkstra(G_nan, 0, 1, weight="w") == (2.0, [0, 2, 1])

    G_nan_only = nx.Graph([(0, 1, {"w": nan_val})])
    with pytest.raises(nx.NetworkXNoPath):
        list(nx.shortest_simple_paths(G_nan_only, 0, 1, weight="w"))

    for d_nan in (Decimal("NaN"), Decimal("sNaN")):
        G_dec = nx.Graph(
            [
                (0, 1, {"w": d_nan}),
                (0, 2, {"w": Decimal(1)}),
                (2, 1, {"w": Decimal(1)}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_dec, 0, 1, weight="w")) == [[0, 2, 1]]
        assert _bidirectional_dijkstra(G_dec, 0, 1, weight="w") == (
            Decimal(2),
            [0, 2, 1],
        )

        G_dec_only = nx.Graph([(0, 1, {"w": d_nan})])
        with pytest.raises(nx.NetworkXNoPath):
            list(nx.shortest_simple_paths(G_dec_only, 0, 1, weight="w"))


@pytest.mark.parametrize("func", [nx.all_simple_paths, nx.all_simple_edge_paths])
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_all_simple_paths_fractional_and_special_cutoff(func, graph_cls):
    import decimal
    import math
    from decimal import Decimal
    from fractions import Fraction
    from time import perf_counter

    G = graph_cls([(0, 1), (1, 2), (2, 3), (0, 3), (0, 0), (1, 1)])
    if G.is_multigraph():
        G.add_edge(0, 3)

    def path_len(p):
        return len(p) - 1 if func is nx.all_simple_paths else len(p)

    # Non-integer positive cutoffs must strictly enforce edge_len <= cutoff
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        for cutoff, int_cutoff in (
            (0.5, 0),
            (1.5, 1),
            (2.5, 2),
            (Decimal("0.5"), 0),
            (Decimal("1.5"), 1),
            (Decimal("2.5"), 2),
            (Fraction(1, 2), 0),
            (Fraction(3, 2), 1),
            (Fraction(5, 2), 2),
        ):
            got = list(func(G, 0, 3, cutoff=cutoff))
            expected = list(func(G, 0, 3, cutoff=int_cutoff))
            assert got == expected
            assert all(path_len(p) <= cutoff for p in got)

        # Source == target with fractional cutoff in (0, 1) still yields trivial path
        assert list(func(G, 0, 0, cutoff=0.5)) == (
            [[0]] if func is nx.all_simple_paths else [[]]
        )
        assert list(func(G, 0, 0, cutoff=Decimal("0.5"))) == (
            [[0]] if func is nx.all_simple_paths else [[]]
        )

        # +inf and huge cutoffs return all simple paths quickly
        all_paths = list(func(G, 0, 3))
        t0 = perf_counter()
        assert list(func(G, 0, 3, cutoff=math.inf)) == all_paths
        assert list(func(G, 0, 3, cutoff=Decimal("Infinity"))) == all_paths
        assert list(func(G, 0, 3, cutoff=Decimal("1e10000000"))) == all_paths
        assert list(func(G, 0, 3, cutoff=Fraction(10**400, 1))) == all_paths
        assert perf_counter() - t0 < 0.2

        # NaN and negative cutoffs yield empty sequence
        for bad_cutoff in (
            float("nan"),
            -0.5,
            -math.inf,
            Decimal("NaN"),
            Decimal("sNaN"),
            Decimal("-0.5"),
            Decimal("-Infinity"),
            Fraction(-1, 2),
        ):
            assert list(func(G, 0, 3, cutoff=bad_cutoff)) == []
            assert list(func(G, 0, 0, cutoff=bad_cutoff)) == []

    # Graph view and NumPy scalar cutoffs
    np = pytest.importorskip("numpy")
    G_view = G.subgraph([0, 1, 2, 3])
    assert list(func(G_view, 0, 3, cutoff=np.float64(1.5))) == list(
        func(G_view, 0, 3, cutoff=1)
    )
    assert list(func(G_view, 0, 3, cutoff=np.int64(1))) == list(
        func(G_view, 0, 3, cutoff=1)
    )
    assert list(func(G_view, 0, 3, cutoff=np.float64("nan"))) == []


def test_shortest_simple_paths_absorption_overflow_and_mixed_weights():
    import decimal
    import math
    import warnings
    from decimal import Decimal
    from fractions import Fraction
    from time import perf_counter

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Float64 multi-scale absorption (1e16 + 0.5 < 1e16 + 1.0)
        for graph_cls in (nx.Graph, nx.DiGraph):
            G_abs = graph_cls(
                [
                    (0, 1, {"w": 1e16}),
                    (1, 3, {"w": 1.0}),
                    (0, 2, {"w": 1e16}),
                    (2, 3, {"w": 0.5}),
                    (0, 0, {"w": 1e16}),  # self-loop ignored
                ]
            )
            assert list(nx.shortest_simple_paths(G_abs, 0, 3, weight="w")) == [
                [0, 2, 3],
                [0, 1, 3],
            ]
            assert list(
                nx.shortest_simple_paths(G_abs.subgraph([0, 1, 2, 3]), 0, 3, weight="w")
            ) == [[0, 2, 3], [0, 1, 3]]

        # Multi-hop Yen spur with float64 absorption in root_length + spur_length
        G_yen = nx.DiGraph(
            [
                (0, 1, {"w": 1e16}),
                (1, 2, {"w": 0.25}),
                (2, 4, {"w": 0.25}),
                (1, 3, {"w": 0.5}),
                (3, 4, {"w": 0.5}),
                (0, 5, {"w": 1e16}),
                (5, 4, {"w": 0.75}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_yen, 0, 4, weight="w")) == [
            [0, 1, 2, 4],
            [0, 5, 4],
            [0, 1, 3, 4],
        ]

        # 2. Float64 overflow (2.5e308 < 3.0e308)
        for graph_cls in (nx.Graph, nx.DiGraph):
            G_ovf = graph_cls(
                [
                    (0, 1, {"w": 1.5e308}),
                    (1, 3, {"w": 1.5e308}),
                    (0, 2, {"w": 1.2e308}),
                    (2, 3, {"w": 1.3e308}),
                ]
            )
            assert list(nx.shortest_simple_paths(G_ovf, 0, 3, weight="w")) == [
                [0, 2, 3],
                [0, 1, 3],
            ]

        # 3. Mixed huge int + float (10**400 + 1.0 < 10**400 + 2.0, no OverflowError)
        G_mix = nx.DiGraph(
            [
                (0, 1, {"w": 10**400}),
                (1, 3, {"w": 2.0}),
                (0, 2, {"w": 10**400}),
                (2, 3, {"w": 1.0}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_mix, 0, 3, weight="w")) == [
            [0, 2, 3],
            [0, 1, 3],
        ]
        # Direct _bidirectional_dijkstra must not crash with OverflowError
        dist_mix, path_mix = _bidirectional_dijkstra(G_mix, 0, 3, weight="w")
        assert dist_mix == math.inf
        assert path_mix in ([0, 1, 3], [0, 2, 3])

        # Callable weight returning mixed 10**400 and 1.0 must not crash with OverflowError
        calls = 0

        def mix_wt(u, v, d):
            nonlocal calls
            calls += 1
            return d["w"]

        G_call = nx.DiGraph([(0, 1, {"w": 10**400}), (1, 2, {"w": 1.0})])
        assert list(nx.shortest_simple_paths(G_call, 0, 2, weight=mix_wt)) == [
            [0, 1, 2]
        ]

        # Mixed float + Fraction
        G_frac = nx.DiGraph(
            [
                (0, 1, {"w": 1e16}),
                (1, 3, {"w": Fraction(2, 3)}),
                (0, 2, {"w": 1e16}),
                (2, 3, {"w": Fraction(1, 3)}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_frac, 0, 3, weight="w")) == [
            [0, 2, 3],
            [0, 1, 3],
        ]

        # +inf mixed with extreme float64 and multiple +inf edges
        G_inf = nx.DiGraph(
            [
                (0, 1, {"w": math.inf}),
                (1, 3, {"w": math.inf}),
                (0, 2, {"w": math.inf}),
                (2, 3, {"w": 1.0}),
                (0, 4, {"w": 1.5e308}),
                (4, 3, {"w": 1.5e308}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_inf, 0, 3, weight="w")) == [
            [0, 4, 3],
            [0, 2, 3],
            [0, 1, 3],
        ]

    # 4. Multi-scale Decimal absorption under FloatOperation trap + context isolation
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        orig_prec = ctx.prec

        G_dec = nx.DiGraph(
            [
                (0, 1, {"w": Decimal("1e30")}),
                (1, 3, {"w": Decimal("2")}),
                (0, 2, {"w": Decimal("1e30")}),
                (2, 3, {"w": Decimal("1")}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_dec, 0, 3, weight="w")) == [
            [0, 2, 3],
            [0, 1, 3],
        ]

        # Extreme Decimal exponent (>1000): widened localcontext, must not leak across yield
        G_dec_huge = nx.DiGraph(
            [
                (0, 1, {"w": Decimal("1e5000")}),
                (1, 3, {"w": Decimal("2")}),
                (0, 2, {"w": Decimal("1e5000")}),
                (2, 3, {"w": Decimal("1")}),
            ]
        )
        t0 = perf_counter()
        gen = nx.shortest_simple_paths(G_dec_huge, 0, 3, weight="w")
        first = next(gen)
        assert first == [0, 2, 3]
        assert decimal.getcontext().prec == orig_prec
        second = next(gen)
        assert second == [0, 1, 3]
        assert decimal.getcontext().prec == orig_prec
        assert list(gen) == []
        assert perf_counter() - t0 < 1.0


def test_shortest_simple_paths_self_loops_in_exact_modes():
    import decimal
    import math
    from decimal import Decimal
    from time import perf_counter

    # -inf self-loop on float64 absorption graph must raise ValueError, not TypeError
    G_neg_inf_loop = nx.DiGraph(
        [
            (0, 0, {"w": -math.inf}),
            (0, 1, {"w": 1e16}),
            (1, 2, {"w": 1.0}),
            (0, 3, {"w": 1e16}),
            (3, 2, {"w": 0.5}),
        ]
    )
    with pytest.raises(ValueError, match="Contradictory paths found"):
        list(nx.shortest_simple_paths(G_neg_inf_loop, 0, 2, weight="w"))

    # +inf self-loop on float64 absorption graph must be skipped cleanly
    G_pos_inf_loop = nx.DiGraph(
        [
            (0, 0, {"w": math.inf}),
            (0, 1, {"w": 1e16}),
            (1, 2, {"w": 1.0}),
            (0, 3, {"w": 1e16}),
            (3, 2, {"w": 0.5}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_pos_inf_loop, 0, 2, weight="w")) == [
        [0, 3, 2],
        [0, 1, 2],
    ]

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # Decimal("-Infinity") self-loop on Decimal("1e30")/Decimal("1") graph
        G_dec_neg_inf_loop = nx.DiGraph(
            [
                (0, 0, {"w": Decimal("-Infinity")}),
                (0, 1, {"w": Decimal("1e30")}),
                (1, 2, {"w": Decimal("2")}),
                (0, 3, {"w": Decimal("1e30")}),
                (3, 2, {"w": Decimal("1")}),
            ]
        )
        with pytest.raises(ValueError, match="Contradictory paths found"):
            list(nx.shortest_simple_paths(G_dec_neg_inf_loop, 0, 2, weight="w"))

        # Huge positive Decimal("1e10000000") self-loop must not OOM in Fraction(...)
        G_dec_huge_loop = nx.DiGraph(
            [
                (0, 0, {"w": Decimal("1e10000000")}),
                (0, 1, {"w": Decimal("1e30")}),
                (1, 2, {"w": Decimal("2")}),
                (0, 3, {"w": Decimal("1e30")}),
                (3, 2, {"w": Decimal("1")}),
            ]
        )
        t0 = perf_counter()
        assert list(nx.shortest_simple_paths(G_dec_huge_loop, 0, 2, weight="w")) == [
            [0, 3, 2],
            [0, 1, 2],
        ]
        assert perf_counter() - t0 < 0.5

        # Huge negative Decimal("-1e10000000") self-loop must raise ValueError fast
        G_dec_neg_huge_loop = nx.DiGraph(
            [
                (0, 0, {"w": Decimal("-1e10000000")}),
                (0, 1, {"w": Decimal("1e30")}),
                (1, 2, {"w": Decimal("2")}),
                (0, 3, {"w": Decimal("1e30")}),
                (3, 2, {"w": Decimal("1")}),
            ]
        )
        t0 = perf_counter()
        with pytest.raises(ValueError, match="Contradictory paths found"):
            list(nx.shortest_simple_paths(G_dec_neg_huge_loop, 0, 2, weight="w"))
        assert perf_counter() - t0 < 0.5

        # Self-loops in dec_localctx mode (with and without non-loop Infinity)
        G_dec_ctx_loop = nx.DiGraph(
            [
                (0, 0, {"w": Decimal("1e10000000")}),
                (0, 1, {"w": Decimal("1e5000")}),
                (1, 2, {"w": Decimal("2")}),
                (0, 3, {"w": Decimal("1e5000")}),
                (3, 2, {"w": Decimal("1")}),
                (0, 4, {"w": Decimal("Infinity")}),
                (4, 2, {"w": Decimal("1")}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_dec_ctx_loop, 0, 2, weight="w")) == [
            [0, 3, 2],
            [0, 1, 2],
            [0, 4, 2],
        ]

        G_dec_ctx_neg_loop = nx.DiGraph(
            [
                (1, 1, {"w": Decimal("-1")}),
                (0, 1, {"w": Decimal("1e1000005")}),
                (1, 2, {"w": Decimal("1e1000005")}),
                (0, 3, {"w": Decimal("1e1000005")}),
                (3, 2, {"w": Decimal("2e1000005")}),
            ]
        )
        with pytest.raises(ValueError, match="Contradictory paths found"):
            list(nx.shortest_simple_paths(G_dec_ctx_neg_loop, 0, 2, weight="w"))


def test_shortest_simple_paths_bool_and_numpy_bool_weights():
    import decimal
    from decimal import Decimal

    G_bool = nx.DiGraph(
        [
            (0, 1, {"w": 1e16}),
            (1, 3, {"w": True}),
            (0, 2, {"w": 1e16}),
            (2, 3, {"w": 0.5}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_bool, 0, 3, weight="w")) == [
        [0, 2, 3],
        [0, 1, 3],
    ]

    G_false = nx.DiGraph(
        [
            (0, 1, {"w": 1e16}),
            (1, 3, {"w": 0.5}),
            (0, 2, {"w": 1e16}),
            (2, 3, {"w": False}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_false, 0, 3, weight="w")) == [
        [0, 2, 3],
        [0, 1, 3],
    ]

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        G_dec_bool = nx.DiGraph(
            [
                (0, 1, {"w": Decimal("1e30")}),
                (1, 3, {"w": True}),
                (0, 2, {"w": Decimal("1e30")}),
                (2, 3, {"w": Decimal("0.5")}),
            ]
        )
        assert list(nx.shortest_simple_paths(G_dec_bool, 0, 3, weight="w")) == [
            [0, 2, 3],
            [0, 1, 3],
        ]

    np = pytest.importorskip("numpy")
    G_np_bool = nx.DiGraph(
        [
            (0, 1, {"w": 1e16}),
            (1, 3, {"w": np.bool_(True)}),
            (0, 2, {"w": 1e16}),
            (2, 3, {"w": 0.5}),
        ]
    )
    assert list(nx.shortest_simple_paths(G_np_bool, 0, 3, weight="w")) == [
        [0, 2, 3],
        [0, 1, 3],
    ]
