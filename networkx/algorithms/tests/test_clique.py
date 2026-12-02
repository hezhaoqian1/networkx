import pytest

import networkx as nx
from networkx import convert_node_labels_to_integers as cnlti


@pytest.fixture(params=[nx.find_cliques, nx.find_cliques_recursive])
def find_clique_fn(request):
    return request.param


@pytest.fixture
def G():
    z = [3, 4, 3, 4, 2, 4, 2, 1, 1, 1, 1]
    return cnlti(nx.generators.havel_hakimi_graph(z), first_label=1)


@pytest.mark.parametrize(
    ("nodes", "expected"),
    [
        (None, [[2, 6, 1, 3], [2, 6, 4], [5, 4, 7], [8, 9], [10, 11]]),
        ([2], [[2, 6, 1, 3], [2, 6, 4]]),
        ([2, 3], [[2, 6, 1, 3]]),
        ([2, 6, 4], [[2, 6, 4]]),
    ],
)
def test_find_cliques(G, find_clique_fn, nodes, expected):
    cl = list(find_clique_fn(G, nodes))
    assert sorted(map(sorted, cl)) == sorted(map(sorted, expected))


def test_selfloops(G, find_clique_fn):
    G.add_edge(1, 1)
    cl = list(find_clique_fn(G))
    expected = [[2, 6, 1, 3], [2, 6, 4], [5, 4, 7], [8, 9], [10, 11]]
    assert sorted(map(sorted, cl)) == sorted(map(sorted, expected))


def test_find_cliques2(find_clique_fn):
    H = nx.relabel_nodes(nx.complete_graph(6), {i: i + 1 for i in range(6)})
    H.remove_edges_from([(2, 6), (2, 5), (2, 4), (1, 3), (5, 3)])
    hcl = list(find_clique_fn(H))
    expected = [[1, 2], [1, 4, 5, 6], [2, 3], [3, 4, 6]]
    assert sorted(map(sorted, hcl)) == expected


def test_find_cliques_null(find_clique_fn):
    assert list(find_clique_fn(nx.null_graph())) == []


def test_find_cliques_not_clique(G, find_clique_fn):
    with pytest.raises(ValueError, match="do not form a clique"):
        list(find_clique_fn(G, [2, 6, 4, 1]))


@pytest.mark.parametrize("graph_type", [nx.Graph, nx.MultiGraph])
def test_find_cliques_non_list_nodes_iterables(G, find_clique_fn, graph_type):
    H = graph_type(G)
    H.add_edge(2, 2)  # self-loop ignored
    H.add_node(99)  # disconnected node
    if H.is_multigraph():
        H.add_edge(2, 3)  # parallel edge ignored

    expected_all = [[2, 6, 1, 3], [2, 6, 4], [5, 4, 7], [8, 9], [10, 11], [99]]
    expected_23 = [[2, 6, 1, 3]]
    expected_264 = [[2, 6, 4]]

    for nodes in ((), set(), (v for v in [])):
        cl = list(find_clique_fn(H, nodes))
        assert all(type(c) is list for c in cl)
        assert sorted(map(sorted, cl)) == sorted(map(sorted, expected_all))

    for nodes in ((2, 3), {2, 3}, (v for v in [2, 3])):
        cl = list(find_clique_fn(H, nodes))
        assert all(type(c) is list for c in cl)
        assert sorted(map(sorted, cl)) == sorted(map(sorted, expected_23))

    # Already-maximal clique passed as tuple/set/generator must still yield list
    for nodes in ((2, 6, 4), {2, 6, 4}, (v for v in [2, 6, 4])):
        cl = list(find_clique_fn(H, nodes))
        assert all(type(c) is list for c in cl)
        assert sorted(map(sorted, cl)) == sorted(map(sorted, expected_264))

    # Invalid non-clique iterables (non-adjacent, duplicate, missing node) raise ValueError
    for bad_nodes in (
        (2, 6, 4, 1),
        {2, 6, 4, 1},
        (v for v in [2, 6, 4, 1]),
        (2, 2),
        (999,),
    ):
        with pytest.raises(ValueError, match="do not form a clique"):
            list(find_clique_fn(H, bad_nodes))


@pytest.mark.parametrize("graph_type", [nx.Graph, nx.MultiGraph])
def test_find_cliques_empty_graph_nodes(find_clique_fn, graph_type):
    empty = graph_type()
    for empty_nodes in (None, [], (), set(), (v for v in [])):
        assert list(find_clique_fn(empty, empty_nodes)) == []

    for nonempty_nodes in ([0], (0,), {0}, (v for v in [0])):
        with pytest.raises(ValueError, match="do not form a clique"):
            list(find_clique_fn(empty, nonempty_nodes))


@pytest.mark.parametrize("graph_type", [nx.DiGraph, nx.MultiDiGraph])
def test_find_cliques_directed(find_clique_fn, graph_type):
    DG = nx.path_graph(4, create_using=graph_type)
    msg = "not implemented for directed"
    with pytest.raises(nx.NetworkXNotImplemented, match=msg):
        list(find_clique_fn(DG))


@pytest.fixture
def cl(G):
    return list(nx.find_cliques(G))


def test_number_of_cliques_default_args(G, cl):
    expected = {
        1: 1,
        2: 2,
        3: 1,
        4: 2,
        5: 1,
        6: 2,
        7: 1,
        8: 1,
        9: 1,
        10: 1,
        11: 1,
    }
    assert nx.number_of_cliques(G) == expected
    assert nx.number_of_cliques(G, nodes=list(G)) == expected
    assert nx.number_of_cliques(G, cliques=cl) == expected
    assert nx.number_of_cliques(G, nodes=list(G), cliques=cl) == expected


@pytest.mark.parametrize(
    ("nodes", "expected"),
    [
        (1, 1),
        ([1], {1: 1}),
        ([1, 2], {1: 1, 2: 2}),
        (2, 2),
        (
            [2, 3, 4],
            {2: 2, 3: 1, 4: 2},
        ),
    ],
)
def test_number_of_cliques_nodes(G, cl, nodes, expected):
    assert nx.number_of_cliques(G, nodes=nodes) == expected
    assert nx.number_of_cliques(G, nodes=nodes, cliques=cl) == expected


def test_node_clique_number_default_args(G, cl):
    expected = {
        1: 4,
        2: 4,
        3: 4,
        4: 3,
        5: 3,
        6: 4,
        7: 3,
        8: 2,
        9: 2,
        10: 2,
        11: 2,
    }
    assert nx.node_clique_number(G) == expected
    assert nx.node_clique_number(G, nodes=list(G)) == expected
    assert nx.node_clique_number(G, cliques=cl) == expected
    assert nx.node_clique_number(G, nodes=list(G), cliques=cl) == expected


@pytest.mark.parametrize(
    ("nodes", "expected"), [(1, 4), ([1], {1: 4}), ([1, 2], {1: 4, 2: 4}), (2, 4)]
)
def test_node_clique_number_nodes(G, cl, nodes, expected):
    assert nx.node_clique_number(G, nodes=nodes) == expected
    assert nx.node_clique_number(G, nodes=nodes, cliques=cl) == expected


def test_make_clique_bipartite(G):
    B = nx.make_clique_bipartite(G)
    assert sorted(B) == [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    # Project onto the nodes of the original graph.
    H = nx.projected_graph(B, range(1, 12))
    assert H.adj == G.adj
    # Project onto the nodes representing the cliques.
    H1 = nx.projected_graph(B, range(-5, 0))
    # Relabel the negative numbers as positive ones.
    H1 = nx.relabel_nodes(H1, {-v: v for v in range(1, 6)})
    assert sorted(H1) == [1, 2, 3, 4, 5]


def test_make_max_clique_graph(G):
    """Tests that the maximal clique graph is the same as the bipartite
    clique graph after being projected onto the nodes representing the
    cliques.

    """
    B = nx.make_clique_bipartite(G)
    # Project onto the nodes representing the cliques.
    H1 = nx.projected_graph(B, range(-5, 0))
    # Relabel the negative numbers as nonnegative ones, starting at
    # 0.
    H1 = nx.relabel_nodes(H1, {-v: v - 1 for v in range(1, 6)})
    H2 = nx.make_max_clique_graph(G)
    assert H1.adj == H2.adj


def test_make_max_clique_graph_create_using():
    G = nx.Graph([(1, 2), (3, 1), (4, 1), (5, 6)])
    E = nx.Graph([(0, 1), (0, 2), (1, 2)])
    E.add_node(3)
    assert nx.is_isomorphic(nx.make_max_clique_graph(G, create_using=nx.Graph), E)


def test_enumerate_all_cliques():
    # Same graph as given in Fig. 4 of paper enumerate_all_cliques is
    # based on.
    # http://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=1559964&isnumber=33129
    G = nx.Graph()
    edges_fig_4 = [
        ("a", "b"),
        ("a", "c"),
        ("a", "d"),
        ("a", "e"),
        ("b", "c"),
        ("b", "d"),
        ("b", "e"),
        ("c", "d"),
        ("c", "e"),
        ("d", "e"),
        ("f", "b"),
        ("f", "c"),
        ("f", "g"),
        ("g", "f"),
        ("g", "c"),
        ("g", "d"),
        ("g", "e"),
    ]
    G.add_edges_from(edges_fig_4)

    cliques = list(nx.enumerate_all_cliques(G))
    clique_sizes = list(map(len, cliques))
    assert sorted(clique_sizes) == clique_sizes

    expected_cliques = [
        ["a"],
        ["b"],
        ["c"],
        ["d"],
        ["e"],
        ["f"],
        ["g"],
        ["a", "b"],
        ["a", "b", "d"],
        ["a", "b", "d", "e"],
        ["a", "b", "e"],
        ["a", "c"],
        ["a", "c", "d"],
        ["a", "c", "d", "e"],
        ["a", "c", "e"],
        ["a", "d"],
        ["a", "d", "e"],
        ["a", "e"],
        ["b", "c"],
        ["b", "c", "d"],
        ["b", "c", "d", "e"],
        ["b", "c", "e"],
        ["b", "c", "f"],
        ["b", "d"],
        ["b", "d", "e"],
        ["b", "e"],
        ["b", "f"],
        ["c", "d"],
        ["c", "d", "e"],
        ["c", "d", "e", "g"],
        ["c", "d", "g"],
        ["c", "e"],
        ["c", "e", "g"],
        ["c", "f"],
        ["c", "f", "g"],
        ["c", "g"],
        ["d", "e"],
        ["d", "e", "g"],
        ["d", "g"],
        ["e", "g"],
        ["f", "g"],
        ["a", "b", "c"],
        ["a", "b", "c", "d"],
        ["a", "b", "c", "d", "e"],
        ["a", "b", "c", "e"],
    ]

    assert sorted(map(sorted, cliques)) == sorted(map(sorted, expected_cliques))


def test_make_clique_bipartite_negative_nodes():
    G = nx.Graph([(-1, -2), (-2, -3)])
    B = nx.make_clique_bipartite(G)
    assert nx.is_bipartite(B)
    assert nx.number_of_selfloops(B) == 0
    for n in G:
        assert B.nodes[n]["bipartite"] == 1
    clique_nodes = {n for n, d in B.nodes(data=True) if d["bipartite"] == 0}
    assert clique_nodes.isdisjoint(G.nodes)
    assert clique_nodes == {-4, -5}
    assert nx.projected_graph(B, G.nodes).adj == G.adj

    G_float = nx.Graph([(-1.0, 0.0)])
    B_float = nx.make_clique_bipartite(G_float)
    assert nx.is_bipartite(B_float)
    assert nx.number_of_selfloops(B_float) == 0
    assert B_float.nodes[-1.0]["bipartite"] == 1
    assert B_float.nodes[0.0]["bipartite"] == 1
    assert B_float.nodes[-2]["bipartite"] == 0
    assert len(B_float) == 3


def test_number_of_cliques_iterables_and_edge_cases(G, cl):
    assert nx.number_of_cliques(G, nodes={1, 2}) == {1: 1, 2: 2}
    assert nx.number_of_cliques(G, nodes=(1, 2)) == {1: 1, 2: 2}
    assert nx.number_of_cliques(G, nodes=G.nodes) == nx.number_of_cliques(G)
    assert nx.number_of_cliques(G, nodes=(v for v in [1, 2])) == {1: 1, 2: 2}
    assert nx.number_of_cliques(G, nodes=(v for v in [1, 2]), cliques=cl) == {
        1: 1,
        2: 2,
    }
    assert nx.number_of_cliques(G, nodes=99) == 0

    H = nx.grid_2d_graph(2, 2)
    assert nx.number_of_cliques(H, nodes=(0, 0)) == 2
    assert nx.number_of_cliques(H, nodes=[(0, 0), (1, 1)]) == {(0, 0): 2, (1, 1): 2}
    assert nx.number_of_cliques(H, nodes=((0, 0), (1, 1))) == {(0, 0): 2, (1, 1): 2}


def test_number_of_cliques_string_and_bytes_nodes():
    G = nx.Graph([("alice", "bob")])
    assert nx.number_of_cliques(G, nodes="alice") == 1
    assert nx.number_of_cliques(G, nodes="charlie") == 0
    assert nx.number_of_cliques(G, nodes=["alice", "charlie"]) == {
        "alice": 1,
        "charlie": 0,
    }

    H = nx.Graph([("a", "b"), ("b", "c")])
    hcl = list(nx.find_cliques(H))
    assert nx.number_of_cliques(H, nodes="ab") == 0
    assert nx.number_of_cliques(H, nodes="ab", cliques=hcl) == 0
    assert nx.number_of_cliques(H, nodes=["a", "b", "ab"]) == {"a": 1, "b": 2, "ab": 0}

    B = nx.Graph([(b"a", b"b"), (b"b", b"c")])
    assert nx.number_of_cliques(B, nodes=b"a") == 1
    assert nx.number_of_cliques(B, nodes=b"ab") == 0
    assert nx.number_of_cliques(B, nodes=[b"a", b"ab"]) == {b"a": 1, b"ab": 0}


@pytest.mark.parametrize("graph_type", [nx.DiGraph, nx.MultiDiGraph])
def test_node_clique_number_and_number_of_cliques_directed(graph_type):
    DG = graph_type([(0, 1)])
    msg = "not implemented for directed"
    with pytest.raises(nx.NetworkXNotImplemented, match=msg):
        nx.node_clique_number(DG)
    with pytest.raises(nx.NetworkXNotImplemented, match=msg):
        nx.node_clique_number(DG, cliques=[[0, 1]])
    with pytest.raises(nx.NetworkXNotImplemented, match=msg):
        nx.node_clique_number(DG, nodes=[])
    with pytest.raises(nx.NetworkXNotImplemented, match=msg):
        nx.number_of_cliques(DG)
    with pytest.raises(nx.NetworkXNotImplemented, match=msg):
        nx.number_of_cliques(DG, cliques=[[0, 1]])
    with pytest.raises(nx.NetworkXNotImplemented, match=msg):
        nx.number_of_cliques(DG, nodes=[])


def test_node_clique_number_string_bytes_and_missing_nodes():
    H = nx.Graph([("a", "b"), ("b", "c")])
    hcl = list(nx.find_cliques(H))
    assert nx.node_clique_number(H, nodes="a") == 2
    assert nx.node_clique_number(H, nodes="a", cliques=hcl) == 2
    with pytest.raises(nx.NodeNotFound):
        nx.node_clique_number(H, nodes="ab")
    with pytest.raises(nx.NodeNotFound):
        nx.node_clique_number(H, nodes="")
    assert nx.node_clique_number(H, nodes="ab", cliques=hcl) == 0
    assert nx.node_clique_number(H, nodes="", cliques=hcl) == 0
    assert nx.node_clique_number(H, nodes=["a", "ab"], cliques=hcl) == {
        "a": 2,
        "ab": 0,
    }

    # bytes iterates to ints (ord('a')=97, ord('b')=98); must not match int nodes
    G_int = nx.Graph([(97, 98), (98, 99)])
    icl = list(nx.find_cliques(G_int))
    with pytest.raises(nx.NodeNotFound):
        nx.node_clique_number(G_int, nodes=b"ab")
    assert nx.node_clique_number(G_int, nodes=b"ab", cliques=icl) == 0
    with pytest.raises(nx.NodeNotFound):
        nx.node_clique_number(G_int, nodes=999)
    assert nx.node_clique_number(G_int, nodes=999, cliques=icl) == 0

    B = nx.Graph([(b"a", b"b"), (b"b", b"c")])
    bcl = list(nx.find_cliques(B))
    assert nx.node_clique_number(B, nodes=b"a") == 2
    assert nx.node_clique_number(B, nodes=b"a", cliques=bcl) == 2
    with pytest.raises(nx.NodeNotFound):
        nx.node_clique_number(B, nodes=b"ab")
    assert nx.node_clique_number(B, nodes=b"ab", cliques=bcl) == 0

    # Iterables and tuple nodes still work cleanly
    assert nx.node_clique_number(G_int, nodes=(v for v in [97, 98])) == {97: 2, 98: 2}
    assert nx.node_clique_number(G_int, nodes=(v for v in [97, 98]), cliques=icl) == {
        97: 2,
        98: 2,
    }
    G_grid = nx.grid_2d_graph(2, 2)
    gcl = list(nx.find_cliques(G_grid))
    assert nx.node_clique_number(G_grid, nodes=(0, 0)) == 2
    assert nx.node_clique_number(G_grid, nodes=(0, 0), cliques=gcl) == 2
    assert nx.node_clique_number(G_grid, nodes=[(0, 0), (1, 1)], cliques=gcl) == {
        (0, 0): 2,
        (1, 1): 2,
    }
