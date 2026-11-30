"""
Threshold Graphs
================
"""

import itertools

import pytest

import networkx as nx
import networkx.algorithms.threshold as nxt

cnlti = nx.convert_node_labels_to_integers


def test_threshold_graph_invalid_creation_sequence():
    bad_creation_sequence = [2.0, 2, 1, 0]  # floats are not allowed
    with pytest.raises(ValueError, match="not a valid creation sequence"):
        nxt.threshold_graph(bad_creation_sequence)


class TestGeneratorThreshold:
    def test_threshold_sequence_graph_test(self):
        G = nx.star_graph(10)
        assert nxt.is_threshold_graph(G)
        assert nxt.is_threshold_sequence([d for n, d in G.degree()])

        G = nx.complete_graph(10)
        assert nxt.is_threshold_graph(G)
        assert nxt.is_threshold_sequence([d for n, d in G.degree()])

        deg = [3, 2, 2, 1, 1, 1]
        assert not nxt.is_threshold_sequence(deg)

        deg = [3, 2, 2, 1]
        assert nxt.is_threshold_sequence(deg)

        G = nx.generators.havel_hakimi_graph(deg)
        assert nxt.is_threshold_graph(G)

    def test_creation_sequences(self):
        deg = [3, 2, 2, 1]
        G = nx.generators.havel_hakimi_graph(deg)

        with pytest.raises(ValueError):
            nxt.creation_sequence(deg, with_labels=True, compact=True)

        cs0 = nxt.creation_sequence(deg)
        H0 = nxt.threshold_graph(cs0)
        assert "".join(cs0) == "ddid"

        cs1 = nxt.creation_sequence(deg, with_labels=True)
        H1 = nxt.threshold_graph(cs1)
        assert cs1 == [(1, "d"), (2, "d"), (3, "i"), (0, "d")]

        cs2 = nxt.creation_sequence(deg, compact=True)
        H2 = nxt.threshold_graph(cs2)
        assert cs2 == [2, 1, 1]
        assert "".join(nxt.uncompact(cs2)) == "ddid"
        assert nx.could_be_isomorphic(H0, G)
        assert nx.could_be_isomorphic(H0, H1)
        assert nx.could_be_isomorphic(H0, H2)

    def test_make_compact(self):
        assert nxt.make_compact(["d", "d", "d", "i", "d", "d"]) == [3, 1, 2]
        assert nxt.make_compact([3, 1, 2]) == [3, 1, 2]
        pytest.raises(TypeError, nxt.make_compact, [3.0, 1.0, 2.0])

    def test_uncompact(self):
        assert nxt.uncompact([3, 1, 2]) == ["d", "d", "d", "i", "d", "d"]
        assert nxt.uncompact(["d", "d", "i", "d"]) == ["d", "d", "i", "d"]
        assert nxt.uncompact(
            nxt.uncompact([(1, "d"), (2, "d"), (3, "i"), (0, "d")])
        ) == nxt.uncompact([(1, "d"), (2, "d"), (3, "i"), (0, "d")])
        pytest.raises(TypeError, nxt.uncompact, [3.0, 1.0, 2.0])

    def test_creation_sequence_to_weights(self):
        assert nxt.creation_sequence_to_weights([3, 1, 2]) == [
            0.5,
            0.5,
            0.5,
            0.25,
            0.75,
            0.75,
        ]
        pytest.raises(TypeError, nxt.creation_sequence_to_weights, [3.0, 1.0, 2.0])

    def test_weights_to_creation_sequence(self):
        deg = [3, 2, 2, 1]
        with pytest.raises(ValueError):
            nxt.weights_to_creation_sequence(deg, with_labels=True, compact=True)
        assert nxt.weights_to_creation_sequence(deg, with_labels=True) == [
            (3, "d"),
            (1, "d"),
            (2, "d"),
            (0, "d"),
        ]
        assert nxt.weights_to_creation_sequence(deg, compact=True) == [4]

    def test_find_alternating_4_cycle(self):
        G = nx.Graph()
        G.add_edge(1, 2)
        assert not nxt.find_alternating_4_cycle(G)

    def test_shortest_path(self):
        deg = [3, 2, 2, 1]
        G = nx.generators.havel_hakimi_graph(deg)
        cs1 = nxt.creation_sequence(deg, with_labels=True)
        for n, m in [(3, 0), (0, 3), (0, 2), (0, 1), (1, 3), (3, 1), (1, 2), (2, 3)]:
            assert nxt.shortest_path(cs1, n, m) == nx.shortest_path(G, n, m)

        spl = nxt.shortest_path_length(cs1, 3)
        spl2 = nxt.shortest_path_length([t for v, t in cs1], 2)
        assert spl == spl2

        spld = {}
        for j, pl in enumerate(spl):
            n = cs1[j][0]
            spld[n] = pl
        assert spld == nx.single_source_shortest_path_length(G, 3)

        assert nxt.shortest_path(["d", "d", "d", "i", "d", "d"], 1, 2) == [1, 2]
        assert nxt.shortest_path([3, 1, 2], 1, 2) == [1, 2]
        pytest.raises(TypeError, nxt.shortest_path, [3.0, 1.0, 2.0], 1, 2)
        pytest.raises(ValueError, nxt.shortest_path, [3, 1, 2], "a", 2)
        pytest.raises(ValueError, nxt.shortest_path, [3, 1, 2], 1, "b")
        assert nxt.shortest_path([3, 1, 2], 1, 1) == [1]

    def test_shortest_path_length(self):
        assert nxt.shortest_path_length([3, 1, 2], 1) == [1, 0, 1, 2, 1, 1]
        assert nxt.shortest_path_length(["d", "d", "d", "i", "d", "d"], 1) == [
            1,
            0,
            1,
            2,
            1,
            1,
        ]
        assert nxt.shortest_path_length(("d", "d", "d", "i", "d", "d"), 1) == [
            1,
            0,
            1,
            2,
            1,
            1,
        ]
        pytest.raises(TypeError, nxt.shortest_path, [3.0, 1.0, 2.0], 1)

    def test_random_threshold_sequence(self):
        assert len(nxt.random_threshold_sequence(10, 0.5)) == 10
        assert nxt.random_threshold_sequence(10, 0.5, seed=42) == [
            "d",
            "i",
            "d",
            "d",
            "d",
            "i",
            "i",
            "i",
            "d",
            "d",
        ]
        pytest.raises(ValueError, nxt.random_threshold_sequence, 10, 1.5)

    def test_right_d_threshold_sequence(self):
        assert nxt.right_d_threshold_sequence(3, 2) == ["d", "i", "d"]
        pytest.raises(ValueError, nxt.right_d_threshold_sequence, 2, 3)

    def test_left_d_threshold_sequence(self):
        assert nxt.left_d_threshold_sequence(3, 2) == ["d", "i", "d"]
        pytest.raises(ValueError, nxt.left_d_threshold_sequence, 2, 3)

    def test_weights_thresholds(self):
        wseq = [3, 4, 3, 3, 5, 6, 5, 4, 5, 6]
        cs = nxt.weights_to_creation_sequence(wseq, threshold=10)
        wseq = nxt.creation_sequence_to_weights(cs)
        cs2 = nxt.weights_to_creation_sequence(wseq)
        assert cs == cs2

        wseq = nxt.creation_sequence_to_weights(nxt.uncompact([3, 1, 2, 3, 3, 2, 3]))
        assert wseq == [
            s * 0.125 for s in [4, 4, 4, 3, 5, 5, 2, 2, 2, 6, 6, 6, 1, 1, 7, 7, 7]
        ]

        wseq = nxt.creation_sequence_to_weights([3, 1, 2, 3, 3, 2, 3])
        assert wseq == [
            s * 0.125 for s in [4, 4, 4, 3, 5, 5, 2, 2, 2, 6, 6, 6, 1, 1, 7, 7, 7]
        ]

        wseq = nxt.creation_sequence_to_weights(list(enumerate("ddidiiidididi")))
        assert wseq == [s * 0.1 for s in [5, 5, 4, 6, 3, 3, 3, 7, 2, 8, 1, 9, 0]]

        wseq = nxt.creation_sequence_to_weights("ddidiiidididi")
        assert wseq == [s * 0.1 for s in [5, 5, 4, 6, 3, 3, 3, 7, 2, 8, 1, 9, 0]]

        wseq = nxt.creation_sequence_to_weights("ddidiiidididid")
        ws = [s / 12 for s in [6, 6, 5, 7, 4, 4, 4, 8, 3, 9, 2, 10, 1, 11]]
        assert sum(abs(c - d) for c, d in zip(wseq, ws)) < 1e-14

    def test_finding_routines(self):
        G = nx.Graph({1: [2], 2: [3], 3: [4], 4: [5], 5: [6]})
        G.add_edge(2, 4)
        G.add_edge(2, 5)
        G.add_edge(2, 7)
        G.add_edge(3, 6)
        G.add_edge(4, 6)

        # Alternating 4 cycle
        assert nxt.find_alternating_4_cycle(G) == [1, 2, 3, 6]

        # Threshold graph
        TG = nxt.find_threshold_graph(G)
        assert nxt.is_threshold_graph(TG)
        assert sorted(TG.nodes()) == [1, 2, 3, 4, 5, 7]

        cs = nxt.creation_sequence(dict(TG.degree()), with_labels=True)
        assert nxt.find_creation_sequence(G) == cs

    def test_fast_versions_properties_threshold_graphs(self):
        cs = "ddiiddid"
        G = nxt.threshold_graph(cs)
        assert nxt.density("ddiiddid") == nx.density(G)
        assert sorted(nxt.degree_sequence(cs)) == sorted(d for n, d in G.degree())

        ts = nxt.triangle_sequence(cs)
        assert ts == list(nx.triangles(G).values())
        assert sum(ts) // 3 == nxt.triangles(cs)

        c1 = nxt.cluster_sequence(cs)
        c2 = list(nx.clustering(G).values())
        assert sum(abs(c - d) for c, d in zip(c1, c2)) == pytest.approx(0, abs=1e-7)

        b1 = nx.betweenness_centrality(G).values()
        b2 = nxt.betweenness_sequence(cs)
        assert sum(abs(c - d) for c, d in zip(b1, b2)) < 1e-7

        assert nxt.eigenvalues(cs) == [0, 1, 3, 3, 5, 7, 7, 8]

        # Degree Correlation
        assert abs(nxt.degree_correlation(cs) + 0.593038821954) < 1e-12
        assert nxt.degree_correlation("diiiddi") == -0.8
        assert nxt.degree_correlation("did") == -1.0
        assert nxt.degree_correlation("ddd") == 1.0
        assert nxt.eigenvalues("dddiii") == [0, 0, 0, 0, 3, 3]
        assert nxt.eigenvalues("dddiiid") == [0, 1, 1, 1, 4, 4, 7]

    def test_tg_creation_routines(self):
        s = nxt.left_d_threshold_sequence(5, 7)
        s = nxt.right_d_threshold_sequence(5, 7)

    def test_eigenvectors(self):
        np = pytest.importorskip("numpy")
        eigenval = np.linalg.eigvals
        pytest.importorskip("scipy")

        cs = "ddiiddid"
        G = nxt.threshold_graph(cs)
        (tgeval, tgevec) = nxt.eigenvectors(cs)
        np.testing.assert_allclose([np.dot(lv, lv) for lv in tgevec], 1.0, rtol=1e-9)
        lapl = nx.laplacian_matrix(G)

    def test_create_using(self):
        cs = "ddiiddid"
        G = nxt.threshold_graph(cs)
        pytest.raises(
            nx.NetworkXError,
            nxt.threshold_graph,
            cs,
            create_using=nx.DiGraph(),
        )
        MG = nxt.threshold_graph(cs, create_using=nx.MultiGraph())
        assert sorted(MG.edges()) == sorted(G.edges())


def test_find_creation_sequence_and_threshold_graph_self_loops():
    G = nx.star_graph(4)
    G.add_edge(0, 0)
    cs = nxt.find_creation_sequence(G)
    assert len(cs) == 5
    T = nxt.find_threshold_graph(G)
    assert nxt.is_threshold_graph(T)
    assert set(T) == set(G)
    assert T.number_of_edges() == 4
    assert nx.number_of_selfloops(T) == 0

    G_loops = nx.Graph([(0, 0), (1, 1)])
    T_loops = nxt.find_threshold_graph(G_loops)
    assert set(T_loops) == {0, 1}
    assert T_loops.number_of_edges() == 0
    assert nxt.is_threshold_graph(T_loops)


def test_empty_and_single_node_threshold_routines():
    T = nxt.find_threshold_graph(nx.Graph())
    assert len(T) == 0
    assert T.number_of_edges() == 0

    T2 = nxt.threshold_graph([])
    assert len(T2) == 0
    assert T2.number_of_edges() == 0

    with pytest.raises(nx.NetworkXError):
        nxt.threshold_graph([], create_using=nx.DiGraph())

    assert nxt.weights_to_creation_sequence([1]) == ["d"]
    assert nxt.weights_to_creation_sequence([0], threshold=1) == ["d"]
    assert nxt.weights_to_creation_sequence([1], with_labels=True) == [(0, "d")]
    assert nxt.weights_to_creation_sequence({"a": 1}, with_labels=True) == [("a", "d")]
    assert nxt.weights_to_creation_sequence([1], compact=True) == [1]
    assert nxt.weights_to_creation_sequence([]) == []


def test_mixed_type_node_labels():
    G = nx.Graph([(0, "a")])
    cs = nxt.find_creation_sequence(G)
    assert len(cs) == 2
    T = nxt.find_threshold_graph(G)
    assert set(T) == {0, "a"}
    assert T.has_edge(0, "a")

    cs_deg = nxt.creation_sequence({0: 1, "a": 1}, with_labels=True)
    assert {v for v, _ in cs_deg} == {0, "a"}
    assert nxt.threshold_graph(cs_deg).has_edge(0, "a")

    cs_w = nxt.weights_to_creation_sequence({0: 1, "a": 1}, with_labels=True)
    assert {v for v, _ in cs_w} == {0, "a"}
    assert [t for _, t in cs_w] == ["d", "d"]


def test_is_threshold_graph_rejects_loops_parallel_and_directed():
    assert not nxt.is_threshold_graph(nx.Graph([(0, 0), (1, 1), (2, 2)]))
    assert not nxt.is_threshold_graph(nx.Graph([(0, 0), (1, 2)]))
    assert not nxt.is_threshold_graph(nx.MultiGraph([(0, 1), (0, 1), (0, 2), (2, 3)]))
    assert nxt.is_threshold_graph(nx.MultiGraph([(0, 1), (0, 2)]))
    assert not nxt.is_threshold_graph(nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3)]))
    assert not nxt.is_threshold_graph(nx.DiGraph([(0, 1)]))
    assert not nxt.is_threshold_graph(nx.DiGraph())
    assert nxt.is_threshold_graph(nx.Graph())


def test_shortest_path_length_trailing_isolated_and_exhaustive():
    assert nxt.shortest_path_length(["d", "d", "i"], 2) == [-1, -1, 0]
    assert nxt.shortest_path_length(["d", "i", "i"], 0) == [0, -1, -1]
    assert nxt.shortest_path_length(["d", "i", "i"], 1) == [-1, 0, -1]
    assert nxt.shortest_path_length(["d"], 0) == [0]

    for n in range(1, 8):
        for cs in itertools.product(("d", "i"), repeat=n):
            G = nxt.threshold_graph(list(cs))
            for i in range(n):
                expected_map = nx.single_source_shortest_path_length(G, i)
                expected = [expected_map.get(j, -1) for j in range(n)]
                assert nxt.shortest_path_length(list(cs), i) == expected


def test_find_creation_sequence_directed_and_multidigraph():
    # Single directed edge: sink node 1 has in-degree 1, not degree 0
    assert nxt.find_creation_sequence(nx.DiGraph([(0, 1)])) == [(1, "d")]

    # Directed star with two sinks (and isolated node variant)
    D2 = nx.DiGraph([(0, 1), (0, 2)])
    assert nxt.find_creation_sequence(D2) == [(2, "d"), (1, "i"), (0, "d")]
    T2 = nxt.find_threshold_graph(D2)
    assert nxt.is_threshold_graph(T2)
    assert set(T2) == {0, 1, 2}

    D2_iso = nx.DiGraph([(0, 1), (0, 2)])
    D2_iso.add_node(3)
    assert nxt.find_creation_sequence(D2_iso) == [
        (2, "d"),
        (1, "i"),
        (0, "d"),
        (3, "i"),
    ]

    # 5-node transitive tournament DAG
    G5 = nx.DiGraph((i, j) for i in range(5) for j in range(i + 1, 5))
    cs5 = nxt.find_creation_sequence(G5)
    assert cs5 == [(4, "d")]
    assert len(cs5) <= len(G5)
    assert len({v for v, _ in cs5}) == len(cs5)

    # 40-node DAG: 20-node tournament pointing to 20 sinks
    dag40 = nx.DiGraph()
    dag40.add_edges_from((i, j) for i in range(20) for j in range(i + 1, 20))
    dag40.add_edges_from((i, j) for i in range(20) for j in range(20, 40))
    cs40 = nxt.find_creation_sequence(dag40)
    assert len(cs40) <= 40
    assert len({v for v, _ in cs40}) == len(cs40)
    assert cs40 == [(39, "d"), *((i, "i") for i in range(38, 19, -1)), (19, "d")]

    # MultiDiGraph with parallel edges and self-loops
    M = nx.MultiDiGraph([(0, 1), (0, 1), (0, 2), (0, 0), (1, 1), (2, 2)])
    cs_m = nxt.find_creation_sequence(M)
    assert len(cs_m) <= len(M)
    assert len({v for v, _ in cs_m}) == len(cs_m)
    assert cs_m == [(2, "d"), (1, "i"), (0, "d")]
    T_m = nxt.find_threshold_graph(M)
    assert nxt.is_threshold_graph(T_m)
    assert nx.number_of_selfloops(T_m) == 0

    M_loops = nx.MultiDiGraph([(0, 0), (0, 0), (1, 1)])
    cs_loops = nxt.find_creation_sequence(M_loops)
    assert len(cs_loops) == 2
    assert {v for v, _ in cs_loops} == {0, 1}
    assert nxt.is_threshold_graph(nxt.find_threshold_graph(M_loops))


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        pytest.param(
            nx.MultiGraph([(0, 1), (0, 2), (1, 2)]).edge_subgraph(
                [(0, 1, 0), (0, 2, 0)]
            ),
            [(2, "d"), (1, "i"), (0, "d")],
            id="mg-edge_subgraph",
        ),
        pytest.param(
            nx.MultiGraph(
                [(0, 1), (0, 1), (0, 2), (1, 2), (0, 0), (1, 1), (2, 2)]
            ).edge_subgraph([(0, 1, 1), (0, 2, 0)]),
            [(2, "d"), (1, "i"), (0, "d")],
            id="mg-edge_subgraph-parallel-and-loops",
        ),
        pytest.param(
            nx.restricted_view(
                nx.MultiGraph([(0, 1), (0, 2), (2, 3)]), [], [(0, 2, 0), (2, 3, 0)]
            ),
            [(0, "d"), (1, "d"), (3, "i"), (2, "i")],
            id="mg-restricted_view",
        ),
        pytest.param(
            nx.restricted_view(
                nx.MultiGraph([(0, 0), (0, 1), (1, 1)]),
                [],
                [(0, 0, 0), (0, 1, 0), (1, 1, 0)],
            ),
            [(1, "d"), (0, "i")],
            id="mg-restricted_view-all-hidden-loops",
        ),
        pytest.param(
            nx.subgraph_view(
                nx.MultiGraph([(0, 1), (0, 1), (0, 2), (1, 2), (0, 0), (1, 1), (2, 2)]),
                filter_edge=lambda u, v, k: u != v and {u, v} != {1, 2},
            ),
            [(2, "d"), (1, "i"), (0, "d")],
            id="mg-subgraph_view-filter_edge",
        ),
        pytest.param(
            nx.MultiDiGraph(
                [(0, 1), (0, 2), (1, 2), (2, 1), (0, 0), (2, 2)]
            ).edge_subgraph([(0, 1, 0), (0, 2, 0)]),
            [(2, "d"), (1, "i"), (0, "d")],
            id="mdg-edge_subgraph",
        ),
        pytest.param(
            nx.restricted_view(
                nx.MultiDiGraph([(0, 1), (0, 2), (2, 3), (2, 2), (3, 3)]),
                [],
                [(0, 2, 0), (2, 3, 0), (2, 2, 0), (3, 3, 0)],
            ),
            [(1, "d"), (3, "i"), (2, "i")],
            id="mdg-restricted_view",
        ),
        pytest.param(
            nx.subgraph_view(
                nx.MultiDiGraph(
                    [(0, 1), (0, 1), (0, 2), (1, 2), (2, 1), (0, 0), (1, 1), (2, 2)]
                ),
                filter_edge=lambda u, v, k: (u, v) in {(0, 1), (0, 2)},
            ),
            [(2, "d"), (1, "i"), (0, "d")],
            id="mdg-subgraph_view-filter_edge",
        ),
        pytest.param(
            nx.restricted_view(
                nx.MultiGraph([(0, 1), (0, 2), (2, 3), (2, 2)]),
                [],
                [(0, 2, 0), (2, 3, 0), (2, 2, 0)],
            ).to_directed(as_view=True),
            [(0, "d"), (1, "d"), (3, "i"), (2, "i")],
            id="mg-restricted_view-to_directed",
        ),
        pytest.param(
            nx.restricted_view(
                nx.MultiDiGraph([(0, 1), (0, 2), (2, 3), (2, 2), (3, 3)]),
                [],
                [(0, 2, 0), (2, 3, 0), (2, 2, 0), (3, 3, 0)],
            ).to_directed(as_view=True),
            [(1, "d"), (3, "i"), (2, "i")],
            id="mdg-restricted_view-to_directed",
        ),
    ],
)
def test_find_creation_sequence_filtered_multigraph_views(view, expected):
    assert nxt.find_creation_sequence(view) == expected
    T = nxt.find_threshold_graph(view)
    assert nxt.is_threshold_graph(T)
    assert set(T) == {v for v, _ in expected}
    assert nx.number_of_selfloops(T) == 0
