import pytest

import networkx as nx


def test_greedy_source_expansion_karate_club():
    G = nx.karate_club_graph()

    community = nx.community.greedy_source_expansion(G, source=16)

    expected = {0, 4, 5, 6, 10, 16}

    assert community == expected


def test_greedy_source_expansion_cutoff():
    G = nx.karate_club_graph()

    community = nx.community.greedy_source_expansion(G, source=16, cutoff=3)

    assert community == {5, 6, 16}


def test_greedy_source_expansion_invalid_method():
    G = nx.karate_club_graph()

    with pytest.raises(ValueError):
        nx.community.greedy_source_expansion(G, source=16, cutoff=3, method="invalid")


def test_greedy_source_expansion_connected_component():
    G_edges = [(0, 2), (0, 1), (1, 0), (2, 1), (2, 0), (3, 4), (4, 3)]
    G = nx.Graph(G_edges)
    expected = {0, 1, 2}
    community = nx.community.greedy_source_expansion(G, source=0)
    assert community == expected


def test_greedy_source_expansion_directed_graph():
    G_edges = [
        (0, 2),
        (0, 1),
        (1, 0),
        (2, 1),
        (2, 0),
        (3, 4),
        (4, 3),
        (4, 5),
        (5, 3),
        (5, 6),
        (0, 6),
    ]
    G = nx.DiGraph(G_edges)

    expected = {0, 1, 2, 6}
    community = nx.community.greedy_source_expansion(G, source=0)
    assert community == expected


def test_greedy_source_expansion_multigraph():
    G = nx.MultiGraph(nx.karate_club_graph())
    G.add_edge(0, 1)
    G.add_edge(0, 9)

    expected = {0, 4, 5, 6, 10, 16}

    community = nx.community.greedy_source_expansion(G, source=16)

    assert community == expected


def test_greedy_source_expansion_empty_graph():
    G = nx.Graph()
    G.add_nodes_from(range(5))
    expected = {0}
    assert nx.community.greedy_source_expansion(G, source=0) == expected


@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
def test_greedy_source_expansion_directed_zero_gain_candidates(graph_cls):
    for edges in [
        [(0, 1)],
        [(0, 1), (0, 2), (1, 3)],
        [(0, 1), (2, 3)],
    ]:
        G = graph_cls(edges)
        if G.is_multigraph():
            G.add_edge(0, 1)
        assert nx.community.greedy_source_expansion(G, source=0) == {0}


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_greedy_source_expansion_selfloops_local_modularity_invariants(graph_cls):
    from networkx.algorithms.community.local import (
        _calculate_local_modularity_for_candidate,
    )

    Gs = graph_cls([(0, 1), (1, 1), (0, 2), (2, 2), (0, 3)])
    C = {0}
    B = {0}
    T = {frozenset([0, nbr]) for nbr in Gs.neighbors(0) if nbr != 0}
    I = {edge for edge in T if all(node in C for node in edge)}

    R1, B1, T1, I1 = _calculate_local_modularity_for_candidate(Gs, 1, C, B, T, I)
    assert I1 <= T1
    assert 0 <= R1 <= 1

    R2, B2, T2, I2 = _calculate_local_modularity_for_candidate(
        Gs, 2, C | {1}, B1, T1, I1
    )
    assert I2 <= T2
    assert 0 <= R2 <= 1

    # Self-loop on source should not alter local modularity invariants or absorb sinks
    G_src_loop = graph_cls([(0, 0), (0, 1)])
    comm_src = nx.community.greedy_source_expansion(G_src_loop, source=0)
    if G_src_loop.is_directed():
        assert comm_src == {0}
    else:
        assert comm_src == {0, 1}


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.MultiGraph])
def test_greedy_source_expansion_selfloop_does_not_beat_triangle(graph_cls):
    base_edges = [(0, 2), (0, 3), (2, 3), (0, 1), (1, 4), (1, 5)]
    G_base = graph_cls(base_edges)
    Gb = graph_cls([*base_edges, (1, 1)])

    comm_base = nx.community.greedy_source_expansion(G_base, source=0, cutoff=2)
    comm_loop = nx.community.greedy_source_expansion(Gb, source=0, cutoff=2)

    assert comm_base in ({0, 2}, {0, 3})
    assert comm_loop in ({0, 2}, {0, 3})
    assert 1 not in comm_loop


def test_greedy_source_expansion_directed_interior_back_edges_invariant():
    from networkx.algorithms.community.local import (
        _calculate_local_modularity_for_candidate,
    )

    G = nx.DiGraph([(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 1), (3, 2), (0, 9)])
    C = {0, 1, 2}
    B = {0}
    T = {frozenset([0, nbr]) for nbr in G.neighbors(0)}
    I = {edge for edge in T if all(node in C for node in edge)}

    R_tmp, _, T_tmp, I_tmp = _calculate_local_modularity_for_candidate(G, 3, C, B, T, I)
    assert I_tmp <= T_tmp
    assert 0 <= R_tmp <= 1


@pytest.mark.parametrize(
    "v_out_edges",
    [
        [(3, 1), (3, 2), (3, 8)],
        [(3, 8), (3, 1), (3, 2)],
    ],
)
def test_calculate_local_modularity_directed_boundary_back_edges(v_out_edges):
    from networkx.algorithms.community.local import (
        _calculate_local_modularity_for_candidate,
    )

    G = nx.DiGraph([(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), *v_out_edges, (0, 9)])
    C = {0, 1, 2}
    B = {0}
    T = {frozenset([0, nbr]) for nbr in G.neighbors(0)}
    I = {edge for edge in T if all(node in C for node in edge)}

    R_tmp, B_tmp, T_tmp, I_tmp = _calculate_local_modularity_for_candidate(
        G, 3, C, B, T, I
    )
    assert B_tmp == {0, 3}
    for edge in (frozenset({3, 1}), frozenset({3, 2})):
        assert edge in T_tmp
        assert edge in I_tmp
    assert I_tmp <= T_tmp
    assert R_tmp == 4 / 7


def test_calculate_local_modularity_directed_boundary_cleanup_keeps_candidate_edges():
    from networkx.algorithms.community.local import (
        _calculate_local_modularity_for_candidate,
    )

    G = nx.DiGraph([(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0), (3, 1), (3, 8)])
    C = {0, 1, 2}
    B = {0}
    T = {frozenset([0, nbr]) for nbr in G.neighbors(0)}
    I = {edge for edge in T if all(node in C for node in edge)}

    R_tmp, B_tmp, T_tmp, I_tmp = _calculate_local_modularity_for_candidate(
        G, 3, C, B, T, I
    )
    assert B_tmp == {3}
    assert T_tmp == {frozenset({3, 0}), frozenset({3, 1}), frozenset({3, 8})}
    assert I_tmp == {frozenset({3, 0}), frozenset({3, 1})}
    assert R_tmp == 2 / 3


@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
def test_greedy_source_expansion_directed_boundary_back_edges_cutoff(graph_cls):
    edges = [
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
        (0, 3),
        (3, 1),
        (3, 2),
        (3, 8),
        (0, 9),
        (9, 0),
        (9, 10),
        (9, 11),
    ]
    G = graph_cls(edges)
    if G.is_multigraph():
        G.add_edge(3, 1)
    assert nx.community.greedy_source_expansion(G, source=0, cutoff=4) == {0, 1, 2, 3}
