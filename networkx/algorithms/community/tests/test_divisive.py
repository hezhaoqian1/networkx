import pytest

import networkx as nx


def test_edge_betweenness_partition():
    G = nx.barbell_graph(3, 0)
    C = nx.community.edge_betweenness_partition(G, 2)
    answer = [{0, 1, 2}, {3, 4, 5}]
    assert len(C) == len(answer)
    for s in answer:
        assert s in C

    G = nx.barbell_graph(3, 1)
    C = nx.community.edge_betweenness_partition(G, 3)
    answer = [{0, 1, 2}, {4, 5, 6}, {3}]
    assert len(C) == len(answer)
    for s in answer:
        assert s in C

    C = nx.community.edge_betweenness_partition(G, 7)
    answer = [{n} for n in G]
    assert len(C) == len(answer)
    for s in answer:
        assert s in C

    C = nx.community.edge_betweenness_partition(G, 1)
    assert C == [set(G)]

    C = nx.community.edge_betweenness_partition(G, 1, weight="weight")
    assert C == [set(G)]

    with pytest.raises(nx.NetworkXError):
        nx.community.edge_betweenness_partition(G, 0)

    with pytest.raises(nx.NetworkXError):
        nx.community.edge_betweenness_partition(G, -1)

    with pytest.raises(nx.NetworkXError):
        nx.community.edge_betweenness_partition(G, 10)


def test_edge_current_flow_betweenness_partition():
    pytest.importorskip("scipy")

    G = nx.barbell_graph(3, 0)
    C = nx.community.edge_current_flow_betweenness_partition(G, 2)
    answer = [{0, 1, 2}, {3, 4, 5}]
    assert len(C) == len(answer)
    for s in answer:
        assert s in C

    G = nx.barbell_graph(3, 1)
    C = nx.community.edge_current_flow_betweenness_partition(G, 2)
    answers = [[{0, 1, 2, 3}, {4, 5, 6}], [{0, 1, 2}, {3, 4, 5, 6}]]
    assert len(C) == len(answers[0])
    assert any(all(s in answer for s in C) for answer in answers)

    C = nx.community.edge_current_flow_betweenness_partition(G, 3)
    answer = [{0, 1, 2}, {4, 5, 6}, {3}]
    assert len(C) == len(answer)
    for s in answer:
        assert s in C

    C = nx.community.edge_current_flow_betweenness_partition(G, 4)
    answers = [[{1, 2}, {4, 5, 6}, {3}, {0}], [{0, 1, 2}, {5, 6}, {3}, {4}]]
    assert len(C) == len(answers[0])
    assert any(all(s in answer for s in C) for answer in answers)

    C = nx.community.edge_current_flow_betweenness_partition(G, 5)
    answer = [{1, 2}, {5, 6}, {3}, {0}, {4}]
    assert len(C) == len(answer)
    for s in answer:
        assert s in C

    C = nx.community.edge_current_flow_betweenness_partition(G, 6)
    answers = [[{2}, {5, 6}, {3}, {0}, {4}, {1}], [{1, 2}, {6}, {3}, {0}, {4}, {5}]]
    assert len(C) == len(answers[0])
    assert any(all(s in answer for s in C) for answer in answers)

    C = nx.community.edge_current_flow_betweenness_partition(G, 7)
    answer = [{n} for n in G]
    assert len(C) == len(answer)
    for s in answer:
        assert s in C

    C = nx.community.edge_current_flow_betweenness_partition(G, 1)
    assert C == [set(G)]

    C = nx.community.edge_current_flow_betweenness_partition(G, 1, weight="weight")
    assert C == [set(G)]

    with pytest.raises(nx.NetworkXError):
        nx.community.edge_current_flow_betweenness_partition(G, 0)

    with pytest.raises(nx.NetworkXError):
        nx.community.edge_current_flow_betweenness_partition(G, -1)

    with pytest.raises(nx.NetworkXError):
        nx.community.edge_current_flow_betweenness_partition(G, 10)

    N = 10
    G = nx.empty_graph(N)
    for i in range(2, N - 1):
        C = nx.community.edge_current_flow_betweenness_partition(G, i)
        assert C == [{n} for n in G]


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_edge_betweenness_partition_empty_graph(graph_cls):
    G = graph_cls()
    with pytest.raises(nx.NetworkXError, match="number_of_sets must be <= len"):
        nx.community.edge_betweenness_partition(G, 1)
    with pytest.raises(nx.NetworkXError, match="number_of_sets must be >0"):
        nx.community.edge_betweenness_partition(G, 0)


def test_edge_betweenness_partition_directed_and_multigraph():
    # Directed barbell: two complete directed 3-cliques connected by a directed bridge.
    DG = nx.DiGraph(
        [
            (0, 1),
            (1, 0),
            (1, 2),
            (2, 1),
            (0, 2),
            (2, 0),
            (2, 3),
            (3, 4),
            (4, 3),
            (4, 5),
            (5, 4),
            (3, 5),
            (5, 3),
        ]
    )
    C = nx.community.edge_betweenness_partition(DG, 2)
    assert len(C) == 2
    assert {0, 1, 2} in C and {3, 4, 5} in C
    # Subgraph view of DiGraph
    C_view = nx.community.edge_betweenness_partition(DG.subgraph(DG), 2)
    assert len(C_view) == 2
    assert {0, 1, 2} in C_view and {3, 4, 5} in C_view

    # Bidirectional bridge between two complete directed 3-cliques
    DG_bidir = DG.copy()
    DG_bidir.add_edge(3, 2)
    C_bidir = nx.community.edge_betweenness_partition(DG_bidir, 2)
    assert len(C_bidir) == 2
    assert {0, 1, 2} in C_bidir and {3, 4, 5} in C_bidir

    # MultiGraph and MultiDiGraph with parallel bridge edges
    MG = nx.MultiGraph(nx.barbell_graph(3, 0).edges())
    MG.add_edge(2, 3)
    C_mg = nx.community.edge_betweenness_partition(MG, 2)
    assert len(C_mg) == 2
    assert {0, 1, 2} in C_mg and {3, 4, 5} in C_mg

    MDG = nx.MultiDiGraph(DG.edges())
    MDG.add_edge(2, 3)
    C_mdg = nx.community.edge_betweenness_partition(MDG, 2)
    assert len(C_mdg) == 2
    assert {0, 1, 2} in C_mdg and {3, 4, 5} in C_mdg

    # Disconnected DiGraph with 2 weakly connected components
    DG_disc = nx.DiGraph([(0, 1), (1, 2), (3, 4)])
    C_disc = nx.community.edge_betweenness_partition(DG_disc, 2)
    assert len(C_disc) == 2
    assert {0, 1, 2} in C_disc and {3, 4} in C_disc


def test_edge_current_flow_betweenness_partition_empty_and_directed():
    for graph_cls in (nx.Graph, nx.MultiGraph):
        with pytest.raises(nx.NetworkXError, match="number_of_sets must be <= len"):
            nx.community.edge_current_flow_betweenness_partition(graph_cls(), 1)

    for G in (
        nx.DiGraph(),
        nx.DiGraph([(0, 1)]),
        nx.DiGraph([(0, 1), (1, 2), (2, 3)]),
        nx.MultiDiGraph([(0, 1), (1, 2)]),
    ):
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.community.edge_current_flow_betweenness_partition(G, 1)
        if len(G) >= 2:
            with pytest.raises(nx.NetworkXNotImplemented):
                nx.community.edge_current_flow_betweenness_partition(G, len(G))
            with pytest.raises(nx.NetworkXNotImplemented):
                nx.community.edge_current_flow_betweenness_partition(G, 2)


def test_edge_current_flow_betweenness_partition_zero_weights_and_errors():
    pytest.importorskip("scipy")

    # Zero-weight chord on a connected positive path splits cleanly.
    G_chord = nx.Graph(
        [
            (0, 1, {"weight": 1.0}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": 1.0}),
            (0, 3, {"weight": 0.0}),
        ]
    )
    C = nx.community.edge_current_flow_betweenness_partition(
        G_chord, 2, weight="weight"
    )
    assert len(C) == 2
    assert {0, 1} in C and {2, 3} in C
    # Subgraph view with zero-weight chord
    C_view = nx.community.edge_current_flow_betweenness_partition(
        G_chord.subgraph(G_chord), 2, weight="weight"
    )
    assert len(C_view) == 2
    assert {0, 1} in C_view and {2, 3} in C_view

    # Barbell graph with zero-weight chord between cliques splits cleanly.
    G_barbell = nx.barbell_graph(3, 0)
    for _, _, d in G_barbell.edges(data=True):
        d["weight"] = 1.0
    G_barbell.add_edge(0, 5, weight=0.0)
    C_barbell = nx.community.edge_current_flow_betweenness_partition(
        G_barbell, 2, weight="weight"
    )
    assert len(C_barbell) == 2
    assert {0, 1, 2} in C_barbell and {3, 4, 5} in C_barbell

    # Disconnected components where one component has a zero-weight chord.
    G_disc = G_chord.copy()
    G_disc.add_edge(4, 5, weight=1.0)
    C_disc = nx.community.edge_current_flow_betweenness_partition(
        G_disc, 3, weight="weight"
    )
    assert len(C_disc) == 3
    assert {0, 1} in C_disc and {2, 3} in C_disc and {4, 5} in C_disc

    # Existing error behavior is preserved for disconnected-by-zero, negative, non-finite.
    G_zero_bridge = nx.Graph(
        [
            (0, 1, {"weight": 1.0}),
            (1, 2, {"weight": 0.0}),
            (2, 3, {"weight": 1.0}),
        ]
    )
    with pytest.raises(nx.NetworkXError, match="Graph not connected"):
        nx.community.edge_current_flow_betweenness_partition(
            G_zero_bridge, 2, weight="weight"
        )

    G_neg = nx.Graph(
        [(0, 1, {"weight": -1.0}), (1, 2, {"weight": 1.0}), (2, 0, {"weight": 1.0})]
    )
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        nx.community.edge_current_flow_betweenness_partition(G_neg, 2, weight="weight")

    for bad_w in (float("nan"), float("inf")):
        G_bad = nx.Graph(
            [
                (0, 1, {"weight": bad_w}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        with pytest.raises(nx.NetworkXError, match="finite"):
            nx.community.edge_current_flow_betweenness_partition(
                G_bad, 2, weight="weight"
            )


def test_edge_current_flow_betweenness_partition_zero_parallel_edges():
    from decimal import Decimal

    pytest.importorskip("scipy")

    # MultiGraph with zero + positive parallel edges (both insertion orders).
    for parallel_weights in ((0.0, 1.0), (1.0, 0.0), (Decimal("0"), Decimal("1"))):
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, weight=1.0)
        for w in parallel_weights:
            MG.add_edge(1, 2, weight=w)
        MG.add_edge(2, 3, weight=1.0)
        C_mg = nx.community.edge_current_flow_betweenness_partition(
            MG, 2, weight="weight"
        )
        assert len(C_mg) == 2
        assert {0, 1} in C_mg and {2, 3} in C_mg

    # MultiGraph with canceling (+1, -1) parallel chord splits cleanly.
    MG_cancel = nx.MultiGraph(
        [
            (0, 1, {"weight": 1.0}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": 1.0}),
            (0, 3, {"weight": 1.0}),
            (0, 3, {"weight": -1.0}),
        ]
    )
    C_cancel = nx.community.edge_current_flow_betweenness_partition(
        MG_cancel, 2, weight="weight"
    )
    assert len(C_cancel) == 2
    assert {0, 1} in C_cancel and {2, 3} in C_cancel

    # Positive-sum bundle containing a 0.0 parallel edge inside a cycle removes
    # the entire bundle cleanly without leaving behind a zero-weight edge.
    MG_zero_in_cycle = nx.MultiGraph(
        [
            (0, 1, {"weight": 0.0}),
            (0, 1, {"weight": 5.0}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": 1.0}),
            (3, 0, {"weight": 1.0}),
        ]
    )
    G_cycle_equiv = nx.Graph(
        [
            (0, 1, {"weight": 5.0}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": 1.0}),
            (3, 0, {"weight": 1.0}),
        ]
    )
    C_zcycle = nx.community.edge_current_flow_betweenness_partition(
        MG_zero_in_cycle, 2, weight="weight"
    )
    C_equiv = nx.community.edge_current_flow_betweenness_partition(
        G_cycle_equiv, 2, weight="weight"
    )
    assert {frozenset(s) for s in C_zcycle} == {frozenset(s) for s in C_equiv}


def test_edge_current_flow_betweenness_partition_multigraph_bundle_removal():
    pytest.importorskip("scipy")

    # Positive-sum signed parallel bridge (-1.0, +2.0) removes the whole bundle
    # instead of popping only +2.0 and leaving a negative edge.
    for bridge_weights in ((-1.0, 2.0), (2.0, -1.0)):
        MG_neg = nx.MultiGraph()
        MG_neg.add_edge(0, 1, weight=1.0)
        for w in bridge_weights:
            MG_neg.add_edge(1, 2, weight=w)
        MG_neg.add_edge(2, 3, weight=1.0)
        for G in (MG_neg, MG_neg.subgraph(MG_neg)):
            C_neg = nx.community.edge_current_flow_betweenness_partition(
                G, 2, weight="weight"
            )
            assert len(C_neg) == 2
            assert {0, 1} in C_neg and {2, 3} in C_neg

    # Positive-sum signed parallel bridge (-1.0, +1.0, +1.0) removes the whole
    # bundle instead of popping +1.0 and leaving a zero-sum disconnected pair.
    for bridge_weights in ((-1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, -1.0)):
        MG_zero = nx.MultiGraph()
        MG_zero.add_edge(0, 1, weight=1.0)
        for w in bridge_weights:
            MG_zero.add_edge(1, 2, weight=w)
        MG_zero.add_edge(2, 3, weight=1.0)
        C_zero = nx.community.edge_current_flow_betweenness_partition(
            MG_zero, 2, weight="weight"
        )
        assert len(C_zero) == 2
        assert {0, 1} in C_zero and {2, 3} in C_zero

    # All-positive weighted parallel bundle must be invariant to parallel-edge
    # insertion order and match the equivalent simple Graph with summed weights.
    base_edges = [
        (0, 2, {"weight": 5.0}),
        (1, 2, {"weight": 1.0}),
        (0, 3, {"weight": 1.0}),
        (2, 3, {"weight": 5.0}),
    ]
    G_simple = nx.Graph([(0, 1, {"weight": 10.01}), *base_edges])
    expected = {
        frozenset(s)
        for s in nx.community.edge_current_flow_betweenness_partition(
            G_simple, 2, weight="weight"
        )
    }
    partitions = []
    for order in ((0.01, 10.0), (10.0, 0.01)):
        MG = nx.MultiGraph()
        for w in order:
            MG.add_edge(0, 1, weight=w)
        MG.add_edges_from(base_edges)
        C = nx.community.edge_current_flow_betweenness_partition(MG, 2, weight="weight")
        part = {frozenset(s) for s in C}
        assert part == expected
        partitions.append(part)
    assert partitions[0] == partitions[1]
