"""Tests for the :mod:`networkx.algorithms.triads` module."""

import itertools
from collections import defaultdict
from random import sample

import pytest

import networkx as nx


def test_triadic_census():
    """Tests the triadic_census function."""
    G = nx.DiGraph()
    G.add_edges_from(["01", "02", "03", "04", "05", "12", "16", "51", "56", "65"])
    expected = {
        "030T": 2,
        "120C": 1,
        "210": 0,
        "120U": 0,
        "012": 9,
        "102": 3,
        "021U": 0,
        "111U": 0,
        "003": 8,
        "030C": 0,
        "021D": 9,
        "201": 0,
        "111D": 1,
        "300": 0,
        "120D": 0,
        "021C": 2,
    }
    actual = nx.triadic_census(G)
    assert expected == actual


def test_is_triad():
    """Tests the is_triad function"""
    G = nx.karate_club_graph()
    G = G.to_directed()
    for i in range(100):
        nodes = sample(sorted(G.nodes()), 3)
        G2 = G.subgraph(nodes)
        assert nx.is_triad(G2)


def test_all_triads():
    """Tests the all_triads function."""
    G = nx.DiGraph()
    G.add_edges_from(["01", "02", "03", "04", "05", "12", "16", "51", "56", "65"])
    expected = [
        f"{i},{j},{k}"
        for i in range(7)
        for j in range(i + 1, 7)
        for k in range(j + 1, 7)
    ]
    expected = [G.subgraph(x.split(",")) for x in expected]
    actual = list(nx.all_triads(G))
    assert all(any(nx.is_isomorphic(G1, G2) for G1 in expected) for G2 in actual)


def test_triad_type():
    """Tests the triad_type function."""
    # 0 edges (1 type)
    G = nx.DiGraph({0: [], 1: [], 2: []})
    assert nx.triad_type(G) == "003"
    # 1 edge (1 type)
    G = nx.DiGraph({0: [1], 1: [], 2: []})
    assert nx.triad_type(G) == "012"
    # 2 edges (4 types)
    G = nx.DiGraph([(0, 1), (0, 2)])
    assert nx.triad_type(G) == "021D"
    G = nx.DiGraph({0: [1], 1: [0], 2: []})
    assert nx.triad_type(G) == "102"
    G = nx.DiGraph([(0, 1), (2, 1)])
    assert nx.triad_type(G) == "021U"
    G = nx.DiGraph([(0, 1), (1, 2)])
    assert nx.triad_type(G) == "021C"
    # 3 edges (4 types)
    G = nx.DiGraph([(0, 1), (1, 0), (2, 1)])
    assert nx.triad_type(G) == "111D"
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    assert nx.triad_type(G) == "111U"
    G = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    assert nx.triad_type(G) == "030T"
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    assert nx.triad_type(G) == "030C"
    # 4 edges (4 types)
    G = nx.DiGraph([(0, 1), (1, 0), (2, 0), (0, 2)])
    assert nx.triad_type(G) == "201"
    G = nx.DiGraph([(0, 1), (1, 0), (2, 0), (2, 1)])
    assert nx.triad_type(G) == "120D"
    G = nx.DiGraph([(0, 1), (1, 0), (0, 2), (1, 2)])
    assert nx.triad_type(G) == "120U"
    G = nx.DiGraph([(0, 1), (1, 0), (0, 2), (2, 1)])
    assert nx.triad_type(G) == "120C"
    # 5 edges (1 type)
    G = nx.DiGraph([(0, 1), (1, 0), (2, 1), (1, 2), (0, 2)])
    assert nx.triad_type(G) == "210"
    # 6 edges (1 type)
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)])
    assert nx.triad_type(G) == "300"


@pytest.mark.parametrize("num_nodes", (0, 1, 2, 4))
def test_triad_type_non_order_3(num_nodes):
    """triad_by_type fails as expected when len(G) != 3"""
    # Test on graph with no edges
    G = nx.empty_graph(num_nodes, create_using=nx.DiGraph)
    with pytest.raises(nx.NetworkXAlgorithmError, match="G is not a triad"):
        nx.triad_type(G)
    # Graph with some edges
    G = nx.path_graph(num_nodes, create_using=nx.DiGraph)
    with pytest.raises(nx.NetworkXAlgorithmError, match="G is not a triad"):
        nx.triad_type(G)


def test_triads_by_type():
    G = nx.DiGraph()
    G.add_edges_from(["01", "02", "03", "04", "05", "12", "16", "51", "56", "65"])
    all_triads = nx.all_triads(G)
    expected = defaultdict(list)
    for triad in all_triads:
        name = nx.triad_type(triad)
        expected[name].append(triad)
    actual = nx.triads_by_type(G)
    assert set(actual.keys()) == set(expected.keys())
    for tri_type, actual_Gs in actual.items():
        expected_Gs = expected[tri_type]
        for a in actual_Gs:
            assert any(nx.is_isomorphic(a, e) for e in expected_Gs)


def test_triadic_census_short_path_nodelist():
    G = nx.path_graph("abc", create_using=nx.DiGraph)
    expected = {"021C": 1}
    for nl in ["a", "b", "c", "ab", "ac", "bc", "abc"]:
        triad_census = nx.triadic_census(G, nodelist=nl)
        assert expected == {typ: cnt for typ, cnt in triad_census.items() if cnt > 0}


def test_triadic_census_correct_nodelist_values():
    G = nx.path_graph(5, create_using=nx.DiGraph)
    msg = r"nodelist includes duplicate nodes or nodes not in G"
    with pytest.raises(ValueError, match=msg):
        nx.triadic_census(G, [1, 2, 2, 3])
    with pytest.raises(ValueError, match=msg):
        nx.triadic_census(G, [1, 2, "a", 3])


def test_triadic_census_tiny_graphs():
    tc = nx.triadic_census(nx.empty_graph(0, create_using=nx.DiGraph))
    assert {} == {typ: cnt for typ, cnt in tc.items() if cnt > 0}
    tc = nx.triadic_census(nx.empty_graph(1, create_using=nx.DiGraph))
    assert {} == {typ: cnt for typ, cnt in tc.items() if cnt > 0}
    tc = nx.triadic_census(nx.empty_graph(2, create_using=nx.DiGraph))
    assert {} == {typ: cnt for typ, cnt in tc.items() if cnt > 0}
    tc = nx.triadic_census(nx.DiGraph([(1, 2)]))
    assert {} == {typ: cnt for typ, cnt in tc.items() if cnt > 0}


def test_triadic_census_selfloops():
    GG = nx.path_graph("abc", create_using=nx.DiGraph)
    expected = {"021C": 1}
    for n in GG:
        G = GG.copy()
        G.add_edge(n, n)
        tc = nx.triadic_census(G)
        assert expected == {typ: cnt for typ, cnt in tc.items() if cnt > 0}

    GG = nx.path_graph("abcde", create_using=nx.DiGraph)
    tbt = nx.triads_by_type(GG)
    for n in GG:
        GG.add_edge(n, n)
    tc = nx.triadic_census(GG)
    assert tc == {tt: len(tbt[tt]) for tt in tc}


def test_triadic_census_four_path():
    G = nx.path_graph("abcd", create_using=nx.DiGraph)
    expected = {"012": 2, "021C": 2}
    triad_census = nx.triadic_census(G)
    assert expected == {typ: cnt for typ, cnt in triad_census.items() if cnt > 0}


def test_triadic_census_four_path_nodelist():
    G = nx.path_graph("abcd", create_using=nx.DiGraph)
    expected_end = {"012": 2, "021C": 1}
    expected_mid = {"012": 1, "021C": 2}
    a_triad_census = nx.triadic_census(G, nodelist=["a"])
    assert expected_end == {typ: cnt for typ, cnt in a_triad_census.items() if cnt > 0}
    b_triad_census = nx.triadic_census(G, nodelist=["b"])
    assert expected_mid == {typ: cnt for typ, cnt in b_triad_census.items() if cnt > 0}
    c_triad_census = nx.triadic_census(G, nodelist=["c"])
    assert expected_mid == {typ: cnt for typ, cnt in c_triad_census.items() if cnt > 0}
    d_triad_census = nx.triadic_census(G, nodelist=["d"])
    assert expected_end == {typ: cnt for typ, cnt in d_triad_census.items() if cnt > 0}


def test_triadic_census_nodelist():
    """Tests the triadic_census function."""
    G = nx.DiGraph()
    G.add_edges_from(["01", "02", "03", "04", "05", "12", "16", "51", "56", "65"])
    expected = {
        "030T": 2,
        "120C": 1,
        "210": 0,
        "120U": 0,
        "012": 9,
        "102": 3,
        "021U": 0,
        "111U": 0,
        "003": 8,
        "030C": 0,
        "021D": 9,
        "201": 0,
        "111D": 1,
        "300": 0,
        "120D": 0,
        "021C": 2,
    }
    actual = {k: 0 for k in expected}
    for node in G.nodes():
        node_triad_census = nx.triadic_census(G, nodelist=[node])
        for triad_key in expected:
            actual[triad_key] += node_triad_census[triad_key]
    # Divide all counts by 3
    for k, v in actual.items():
        actual[k] //= 3
    assert expected == actual


@pytest.mark.parametrize("N", [5, 10])
def test_triadic_census_on_random_graph(N):
    G = nx.binomial_graph(N, 0.3, directed=True, seed=42)
    tc1 = nx.triadic_census(G)
    tbt = nx.triads_by_type(G)
    tc2 = {tt: len(tbt[tt]) for tt in tc1}
    assert tc1 == tc2

    for n in G:
        tc1 = nx.triadic_census(G, nodelist={n})
        tc2 = {tt: sum(1 for t in tbt.get(tt, []) if n in t) for tt in tc1}
        assert tc1 == tc2

    for ns in itertools.combinations(G, 2):
        ns = set(ns)
        tc1 = nx.triadic_census(G, nodelist=ns)
        tc2 = {
            tt: sum(1 for t in tbt.get(tt, []) if any(n in ns for n in t)) for tt in tc1
        }
        assert tc1 == tc2

    for ns in itertools.combinations(G, 3):
        ns = set(ns)
        tc1 = nx.triadic_census(G, nodelist=ns)
        tc2 = {
            tt: sum(1 for t in tbt.get(tt, []) if any(n in ns for n in t)) for tt in tc1
        }
        assert tc1 == tc2


def test_triadic_census_selfloops_with_nodelist():
    G = nx.DiGraph([(0, 1), (1, 1), (2, 2)])
    tc = nx.triadic_census(G, nodelist=[0])
    assert tc["012"] == 1
    assert tc["102"] == 0
    assert tc["003"] == 0
    assert all(v >= 0 for v in tc.values())

    H = nx.binomial_graph(6, 0.35, directed=True, seed=7)
    H_loops = H.copy()
    H_loops.add_edges_from((n, n) for n in H_loops)
    for n in H:
        assert nx.triadic_census(H_loops, nodelist=[n]) == nx.triadic_census(
            H, nodelist=[n]
        )
    for pair in itertools.combinations(H, 2):
        assert nx.triadic_census(H_loops, nodelist=pair) == nx.triadic_census(
            H, nodelist=pair
        )


def test_triads_reject_multigraphs():
    MDG = nx.MultiDiGraph([(0, 1), (0, 1)])
    MDG.add_node(2)
    assert not nx.is_triad(MDG)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.triad_type(MDG)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.triads_by_type(MDG)
    with pytest.raises(nx.NetworkXNotImplemented):
        list(nx.all_triads(MDG))

    MDG_many = nx.MultiDiGraph([(0, 1)] * 7)
    MDG_many.add_node(2)
    assert not nx.is_triad(MDG_many)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.triad_type(MDG_many)

    MG = nx.MultiGraph([(0, 1), (1, 2)])
    assert not nx.is_triad(MG)


def test_triadic_census_nodelist_single_node_and_iterators():
    G = nx.path_graph(4, create_using=nx.DiGraph)
    expected_0 = nx.triadic_census(G, nodelist=[0])
    expected_01 = nx.triadic_census(G, nodelist=[0, 1])
    expected_empty = nx.triadic_census(G, nodelist=[])

    # Single node in G
    assert nx.triadic_census(G, nodelist=0) == expected_0

    # Single-pass generators and iterators
    assert nx.triadic_census(G, nodelist=(n for n in [0, 1])) == expected_01
    assert nx.triadic_census(G, nodelist=iter([0, 1])) == expected_01
    assert nx.triadic_census(G, nodelist=(n for n in ())) == expected_empty
    assert nx.triadic_census(G, nodelist={0, 1}) == expected_01

    # Multi-character string node and tuple node as single nodelist
    G_str = nx.DiGraph([("ab", "cd"), ("cd", "ef")])
    assert nx.triadic_census(G_str, nodelist="ab") == nx.triadic_census(
        G_str, nodelist=["ab"]
    )
    G_tup = nx.DiGraph([((0, 1), (1, 2)), ((1, 2), (2, 0))])
    assert nx.triadic_census(G_tup, nodelist=(0, 1)) == nx.triadic_census(
        G_tup, nodelist=[(0, 1)]
    )

    # String container still iterates characters on single-character graph
    G_chr = nx.path_graph("abcd", create_using=nx.DiGraph)
    assert nx.triadic_census(G_chr, nodelist="ab") == nx.triadic_census(
        G_chr, nodelist=["a", "b"]
    )

    # Duplicates and missing nodes in generators still raise ValueError
    msg = r"nodelist includes duplicate nodes or nodes not in G"
    with pytest.raises(ValueError, match=msg):
        nx.triadic_census(G, nodelist=(n for n in [0, 1, 0]))
    with pytest.raises(ValueError, match=msg):
        nx.triadic_census(G, nodelist=(n for n in [0, 99]))

    # Non-iterable missing node and unhashable element raise NetworkXError
    with pytest.raises(nx.NetworkXError):
        nx.triadic_census(G, nodelist=99)
    with pytest.raises(nx.NetworkXError):
        nx.triadic_census(G, nodelist=[[0]])

    # Graph views (subgraph, restricted_view, reverse_view)
    G5 = nx.path_graph(5, create_using=nx.DiGraph)
    views = [
        G5.subgraph([0, 1, 2, 3]),
        nx.restricted_view(G5, [4], []),
        G5.reverse(copy=False),
    ]
    for view in views:
        expected_full = nx.triadic_census(view.copy())
        assert nx.triadic_census(view) == expected_full
        assert nx.triadic_census(view, nodelist=0) == nx.triadic_census(
            view.copy(), nodelist=[0]
        )
        assert nx.triadic_census(
            view, nodelist=(n for n in [0, 1])
        ) == nx.triadic_census(view.copy(), nodelist=[0, 1])


def test_all_triads_and_triads_by_type_selfloops():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 0)])
    # Explicit 3-node DiGraph with self-loop is still rejected by is_triad / triad_type
    assert not nx.is_triad(G)
    with pytest.raises(nx.NetworkXAlgorithmError, match="G is not a triad"):
        nx.triad_type(G)

    # all_triads strips self-loops from yielded copies without mutating G
    triads = list(nx.all_triads(G))
    assert len(triads) == 1
    assert all(nx.is_triad(t) for t in triads)
    assert nx.triad_type(triads[0]) == "030C"
    assert G.has_edge(0, 0)

    # triads_by_type matches triadic_census even with self-loops
    tbt = nx.triads_by_type(G)
    tc = nx.triadic_census(G)
    assert {tt: len(tbt[tt]) for tt in tc} == tc

    # Larger graph with self-loops on every node and its views
    GG = nx.path_graph("abcde", create_using=nx.DiGraph)
    GG.add_edges_from((n, n) for n in GG)
    for graph in (
        GG,
        GG.subgraph(["a", "b", "c", "d"]),
        nx.restricted_view(GG, ["e"], []),
        GG.reverse(copy=False),
    ):
        yielded = list(nx.all_triads(graph))
        assert all(nx.is_triad(t) for t in yielded)
        assert all(nx.number_of_selfloops(t) == 0 for t in yielded)
        by_type = nx.triads_by_type(graph)
        census = nx.triadic_census(graph)
        assert {tt: len(by_type[tt]) for tt in census} == census
    assert all(GG.has_edge(n, n) for n in GG)
