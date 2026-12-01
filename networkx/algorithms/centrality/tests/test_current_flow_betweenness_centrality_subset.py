import warnings

import pytest

import networkx as nx
from networkx import edge_current_flow_betweenness_centrality as edge_current_flow
from networkx import (
    edge_current_flow_betweenness_centrality_subset as edge_current_flow_subset,
)

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestFlowBetweennessCentrality:
    def test_K4_normalized(self):
        """Betweenness centrality: K4"""
        G = nx.complete_graph(4)
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True
        )
        b_answer = nx.current_flow_betweenness_centrality(G, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_K4(self):
        """Betweenness centrality: K4"""
        G = nx.complete_graph(4)
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True
        )
        b_answer = nx.current_flow_betweenness_centrality(G, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        # test weighted network
        G.add_edge(0, 1, weight=0.5, other=0.3)
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True, weight=None
        )
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True
        )
        b_answer = nx.current_flow_betweenness_centrality(G, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True, weight="other"
        )
        b_answer = nx.current_flow_betweenness_centrality(
            G, normalized=True, weight="other"
        )
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P4_normalized(self):
        """Betweenness centrality: P4 normalized"""
        G = nx.path_graph(4)
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True
        )
        b_answer = nx.current_flow_betweenness_centrality(G, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P4(self):
        """Betweenness centrality: P4"""
        G = nx.path_graph(4)
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True
        )
        b_answer = nx.current_flow_betweenness_centrality(G, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_star(self):
        """Betweenness centrality: star"""
        G = nx.Graph()
        nx.add_star(G, ["a", "b", "c", "d"])
        b = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=True
        )
        b_answer = nx.current_flow_betweenness_centrality(G, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)


# class TestWeightedFlowBetweennessCentrality():
#     pass


class TestEdgeFlowBetweennessCentrality:
    def test_K4_normalized(self):
        """Betweenness centrality: K4"""
        G = nx.complete_graph(4)
        b = edge_current_flow_subset(G, list(G), list(G), normalized=True)
        b_answer = edge_current_flow(G, normalized=True)
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

    def test_K4(self):
        """Betweenness centrality: K4"""
        G = nx.complete_graph(4)
        b = edge_current_flow_subset(G, list(G), list(G), normalized=False)
        b_answer = edge_current_flow(G, normalized=False)
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)
        # test weighted network
        G.add_edge(0, 1, weight=0.5, other=0.3)
        b = edge_current_flow_subset(G, list(G), list(G), normalized=False, weight=None)
        # weight is None => same as unweighted network
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

        b = edge_current_flow_subset(G, list(G), list(G), normalized=False)
        b_answer = edge_current_flow(G, normalized=False)
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

        b = edge_current_flow_subset(
            G, list(G), list(G), normalized=False, weight="other"
        )
        b_answer = edge_current_flow(G, normalized=False, weight="other")
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

    def test_C4(self):
        """Edge betweenness centrality: C4"""
        G = nx.cycle_graph(4)
        b = edge_current_flow_subset(G, list(G), list(G), normalized=True)
        b_answer = edge_current_flow(G, normalized=True)
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

    def test_P4(self):
        """Edge betweenness centrality: P4"""
        G = nx.path_graph(4)
        b = edge_current_flow_subset(G, list(G), list(G), normalized=True)
        b_answer = edge_current_flow(G, normalized=True)
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)


def test_subset_small_graphs():
    G0 = nx.Graph()
    with pytest.raises(nx.NetworkXPointlessConcept):
        nx.current_flow_betweenness_centrality_subset(G0, [], [])
    with pytest.raises(nx.NetworkXPointlessConcept):
        edge_current_flow_subset(G0, [], [])

    G1 = nx.empty_graph(1)
    G1_loop = nx.Graph([(0, 0)])
    G2 = nx.path_graph(2)

    for solver in ("full", "lu", "cg"):
        for normalized in (True, False):
            assert nx.current_flow_betweenness_centrality_subset(
                G1, [0], [0], normalized=normalized, solver=solver
            ) == {0: 0.0}
            assert nx.current_flow_betweenness_centrality_subset(
                G1_loop, [0], [0], normalized=normalized, solver=solver
            ) == {0: 0.0}
            assert nx.current_flow_betweenness_centrality_subset(
                G2, [0], [1], normalized=normalized, solver=solver
            ) == {0: 0.0, 1: 0.0}
            assert nx.current_flow_betweenness_centrality_subset(
                G2, [0, 1], [0, 1], normalized=normalized, solver=solver
            ) == {0: 0.0, 1: 0.0}

            assert (
                edge_current_flow_subset(
                    G1, [0], [0], normalized=normalized, solver=solver
                )
                == {}
            )
            assert edge_current_flow_subset(
                G1_loop, [0], [0], normalized=normalized, solver=solver
            ) == {(0, 0): 0.0}

            got_e2_sub = edge_current_flow_subset(
                G2, [0], [1], normalized=normalized, solver=solver
            )
            expected_e2_sub = 0.5 if normalized else 0.25
            assert len(got_e2_sub) == 1
            assert got_e2_sub.get((0, 1), got_e2_sub.get((1, 0))) == pytest.approx(
                expected_e2_sub, abs=1e-7
            )

            got_e2_full = edge_current_flow_subset(
                G2, [0, 1], [0, 1], normalized=normalized, solver=solver
            )
            expected_e2_full = 1.0 if normalized else 0.5
            assert len(got_e2_full) == 1
            assert got_e2_full.get((0, 1), got_e2_full.get((1, 0))) == pytest.approx(
                expected_e2_full, abs=1e-7
            )


def test_subset_proper_subsets_and_unnormalized():
    P3 = nx.path_graph(3)
    for normalized in (False, True):
        got = nx.current_flow_betweenness_centrality_subset(
            P3, [0], [2], normalized=normalized
        )
        expected = nx.betweenness_centrality_subset(P3, [0], [2], normalized=normalized)
        assert got == pytest.approx(expected, abs=1e-7)
        assert all(v >= 0.0 for v in got.values())

    assert nx.current_flow_betweenness_centrality_subset(
        P3, [0, 2], [0, 2], normalized=False
    ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)

    # Generator inputs for sources and targets must not be exhausted after 1st edge
    got_gen = nx.current_flow_betweenness_centrality_subset(
        P3, (x for x in [0]), (x for x in [2]), normalized=False
    )
    assert got_gen == pytest.approx({0: 0.0, 1: 0.5, 2: 0.0}, abs=1e-7)
    got_edge_gen = edge_current_flow_subset(
        P3, (x for x in [0]), (x for x in [2]), normalized=False
    )
    for e in ((0, 1), (1, 2)):
        assert got_edge_gen.get(e, got_edge_gen.get((e[1], e[0]))) == pytest.approx(
            0.25, abs=1e-7
        )

    # Proper subset on P5 and C4 matches shortest-path subset betweenness
    P5 = nx.path_graph(5)
    for normalized in (False, True):
        assert nx.current_flow_betweenness_centrality_subset(
            P5, [0], [3], normalized=normalized
        ) == pytest.approx(
            nx.betweenness_centrality_subset(P5, [0], [3], normalized=normalized),
            abs=1e-7,
        )

    C4 = nx.cycle_graph(4)
    assert nx.current_flow_betweenness_centrality_subset(
        C4, [0], [2], normalized=False
    ) == pytest.approx({0: 0.0, 1: 0.25, 2: 0.0, 3: 0.25}, abs=1e-7)

    # Full S=T=V matches current_flow_betweenness_centrality for normalized=False too
    for G in (nx.path_graph(4), nx.complete_graph(4), nx.cycle_graph(4)):
        got = nx.current_flow_betweenness_centrality_subset(
            G, list(G), list(G), normalized=False
        )
        expected = nx.current_flow_betweenness_centrality(G, normalized=False)
        assert got == pytest.approx(expected, abs=1e-7)


def test_subset_zero_and_cancelling_weight_disconnected():
    G_zero = nx.Graph([(0, 1, {"weight": 0}), (1, 2, {"weight": 1})])
    G_zero_n2 = nx.Graph([(0, 1, {"weight": 0})])
    MG_cancel = nx.MultiGraph(
        [(0, 1, {"weight": 1}), (0, 1, {"weight": -1}), (1, 2, {"weight": 1})]
    )

    for G, sources, targets in [
        (G_zero, [0], [2]),
        (G_zero_n2, [0], [1]),
        (MG_cancel, [0], [2]),
    ]:
        for solver in ("full", "lu", "cg"):
            with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                nx.current_flow_betweenness_centrality_subset(
                    G, sources, targets, weight="weight", solver=solver
                )
            with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                edge_current_flow_subset(
                    G, sources, targets, weight="weight", solver=solver
                )

    # Zero-weight edge with a positive-weight bypass stays connected
    G_bypass = nx.Graph(
        [
            (0, 1, {"weight": 0}),
            (0, 2, {"weight": 1}),
            (2, 1, {"weight": 1}),
        ]
    )
    got_node = nx.current_flow_betweenness_centrality_subset(
        G_bypass, [0], [1], normalized=False, weight="weight"
    )
    assert got_node == pytest.approx({0: 0.0, 1: 0.0, 2: 0.5}, abs=1e-7)
    got_edge = edge_current_flow_subset(
        G_bypass, [0], [1], normalized=False, weight="weight"
    )
    assert got_edge.get((0, 1), got_edge.get((1, 0))) == pytest.approx(0.0, abs=1e-7)


def test_subset_selfloops_multigraph_and_weight_none(monkeypatch):
    # Self-loops (including inf/nan weights) do not corrupt values
    base = nx.path_graph(4)
    expected_node = nx.current_flow_betweenness_centrality_subset(
        base, [0], [3], normalized=False
    )
    assert expected_node == pytest.approx({0: 0.0, 1: 0.5, 2: 0.5, 3: 0.0}, abs=1e-7)
    expected_edge = edge_current_flow_subset(base, [0], [3], normalized=False)

    for weight_arg, attrs in [
        (None, {}),
        ("weight", {"weight": 10.0}),
        ("weight", {"weight": float("inf")}),
        ("weight", {"weight": float("nan")}),
    ]:
        G = nx.path_graph(4)
        G.add_edge(1, 1, **attrs)
        got_node = nx.current_flow_betweenness_centrality_subset(
            G, [0], [3], normalized=False, weight=weight_arg
        )
        assert got_node == pytest.approx(expected_node, abs=1e-7)

        got_edge = edge_current_flow_subset(
            G, [0], [3], normalized=False, weight=weight_arg
        )
        assert got_edge[(1, 1)] == 0.0
        assert len(got_edge) == len(expected_edge) + 1
        for (u, v), val in expected_edge.items():
            assert got_edge.get((u, v), got_edge.get((v, u))) == pytest.approx(
                val, abs=1e-7
            )

    # MultiGraph parallel edges match summed simple Graph
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, weight=2.0)
    MG.add_edge(0, 1, weight=3.0)
    MG.add_edge(1, 2, weight=4.0)
    MG.add_edge(2, 3, weight=1.0)
    MG.add_edge(2, 3, weight=2.0)
    MG.add_edge(3, 0, weight=1.5)
    MG.add_edge(0, 2, weight=2.5)
    MG.add_edge(1, 1, weight=float("inf"))

    S_w = nx.Graph(
        [
            (0, 1, {"weight": 5.0}),
            (1, 2, {"weight": 4.0}),
            (2, 3, {"weight": 3.0}),
            (3, 0, {"weight": 1.5}),
            (0, 2, {"weight": 2.5}),
        ]
    )
    S_u = nx.Graph(
        [
            (0, 1, {"weight": 2.0}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": 2.0}),
            (3, 0, {"weight": 1.0}),
            (0, 2, {"weight": 1.0}),
        ]
    )
    for mg_w, simple_G in (("weight", S_w), (None, S_u)):
        exp_n = nx.current_flow_betweenness_centrality_subset(
            simple_G, [0, 1], [2, 3], normalized=False, weight="weight"
        )
        exp_e = edge_current_flow_subset(
            simple_G, [0, 1], [2, 3], normalized=False, weight="weight"
        )
        got_n = nx.current_flow_betweenness_centrality_subset(
            MG, [0, 1], [2, 3], normalized=False, weight=mg_w
        )
        got_e = edge_current_flow_subset(
            MG, [0, 1], [2, 3], normalized=False, weight=mg_w
        )
        assert got_n == pytest.approx(exp_n, abs=1e-7)
        assert got_e[(1, 1)] == 0.0
        assert len(got_e) == len(exp_e) + 1
        for (u, v), val in exp_e.items():
            assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(val, abs=1e-7)

    # weight=None passes genuine None to laplacian_matrix and ignores None-keyed attr
    orig = nx.laplacian_matrix
    seen_weights = []

    def spy(G, nodelist=None, weight="weight"):
        seen_weights.append(weight)
        return orig(G, nodelist=nodelist, weight=weight)

    monkeypatch.setattr(nx, "laplacian_matrix", spy)

    G_none = nx.cycle_graph(4)
    G_none[0][1]["weight"] = 100.0
    G_none[0][1][None] = 100.0
    C4 = nx.cycle_graph(4)
    exp_c4_n = nx.current_flow_betweenness_centrality_subset(
        C4, [0], [2], normalized=False, weight=None
    )
    exp_c4_e = edge_current_flow_subset(C4, [0], [2], normalized=False, weight=None)
    seen_weights.clear()

    got_c4_n = nx.current_flow_betweenness_centrality_subset(
        G_none, [0], [2], normalized=False, weight=None
    )
    got_c4_e = edge_current_flow_subset(G_none, [0], [2], normalized=False, weight=None)
    assert seen_weights == [None, None]
    assert got_c4_n == pytest.approx(exp_c4_n, abs=1e-7)
    for (u, v), val in exp_c4_e.items():
        assert got_c4_e.get((u, v), got_c4_e.get((v, u))) == pytest.approx(
            val, abs=1e-7
        )


def test_subset_duplicate_sources_targets():
    P3 = nx.path_graph(3)
    got_dup_t = nx.current_flow_betweenness_centrality_subset(
        P3, [0], [2, 2], normalized=False
    )
    assert got_dup_t == pytest.approx({0: 0.0, 1: 0.5, 2: 0.0}, abs=1e-7)
    assert got_dup_t == pytest.approx(
        nx.betweenness_centrality_subset(P3, [0], [2], normalized=False), abs=1e-7
    )

    got_dup_st = nx.current_flow_betweenness_centrality_subset(
        P3, [0, 0], [2, 2], normalized=False
    )
    assert got_dup_st == pytest.approx({0: 0.0, 1: 0.5, 2: 0.0}, abs=1e-7)

    got_dup_gen = nx.current_flow_betweenness_centrality_subset(
        P3, (x for x in [0, 0]), (x for x in [2, 2]), normalized=False
    )
    assert got_dup_gen == pytest.approx({0: 0.0, 1: 0.5, 2: 0.0}, abs=1e-7)

    got_norm = nx.current_flow_betweenness_centrality_subset(
        P3, [0, 0, 2, 2], [0, 0, 2, 2], normalized=True
    )
    assert all(v <= 1.0 + 1e-12 for v in got_norm.values())
    assert got_norm == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)

    got_edge = edge_current_flow_subset(P3, [0, 0], [2, 2], normalized=False)
    for e in ((0, 1), (1, 2)):
        assert got_edge.get(e, got_edge.get((e[1], e[0]))) == pytest.approx(
            0.25, abs=1e-7
        )

    got_edge_norm = edge_current_flow_subset(
        P3, [0, 0, 2, 2], [0, 0, 2, 2], normalized=True
    )
    assert all(v <= 1.0 + 1e-12 for v in got_edge_norm.values())
    for e in ((0, 1), (1, 2)):
        assert got_edge_norm.get(e, got_edge_norm.get((e[1], e[0]))) == pytest.approx(
            0.5, abs=1e-7
        )

    got_edge_diag = edge_current_flow_subset(P3, [1, 1], [1, 1], normalized=False)
    assert all(v == 0.0 for v in got_edge_diag.values())

    G2 = nx.path_graph(2)
    got_e2 = edge_current_flow_subset(G2, [0, 0], [1, 1], normalized=False)
    assert got_e2.get((0, 1), got_e2.get((1, 0))) == pytest.approx(0.25, abs=1e-7)
    got_e2_norm = edge_current_flow_subset(
        G2, [0, 0, 1, 1], [0, 0, 1, 1], normalized=True
    )
    assert got_e2_norm.get((0, 1), got_e2_norm.get((1, 0))) == pytest.approx(
        1.0, abs=1e-7
    )

    # Membership validation preserved for N == 1, N == 2, and N >= 3
    for G in (nx.empty_graph(1), G2, P3):
        for bad_s, bad_t in (([99], [0]), ([0], [99]), ([0, 0, 99], [0])):
            with pytest.raises(KeyError):
                nx.current_flow_betweenness_centrality_subset(G, bad_s, bad_t)
            with pytest.raises(KeyError):
                edge_current_flow_subset(G, bad_s, bad_t)


@pytest.mark.parametrize(
    ("parallel_weights", "expected_sum"),
    [
        ([np.int8(64)] * 4, 256.0),
        ([np.uint8(128)] * 2, 256.0),
        ([np.int8(100)] * 2, 200.0),
    ],
)
def test_subset_narrow_numpy_multigraph_weights(parallel_weights, expected_sum):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # N == 2: parallel narrow-integer weights on the sole edge
        MG2 = nx.MultiGraph()
        for w in parallel_weights:
            MG2.add_edge(0, 1, weight=w)
        G2 = nx.Graph([(0, 1, {"weight": expected_sum})])

        for normalized in (False, True):
            got_n2 = nx.current_flow_betweenness_centrality_subset(
                MG2, [0], [1], normalized=normalized, weight="weight"
            )
            exp_n2 = nx.current_flow_betweenness_centrality_subset(
                G2, [0], [1], normalized=normalized, weight="weight"
            )
            assert got_n2 == pytest.approx(exp_n2, abs=1e-7)

            got_e2 = edge_current_flow_subset(
                MG2, [0], [1], normalized=normalized, weight="weight"
            )
            exp_e2 = edge_current_flow_subset(
                G2, [0], [1], normalized=normalized, weight="weight"
            )
            for (u, v), val in exp_e2.items():
                assert got_e2.get((u, v), got_e2.get((v, u))) == pytest.approx(
                    val, abs=1e-7
                )

        # N == 3 (both bridge P3 and cycle K3 where conductance affects flow)
        for extra_edges in ([], [(0, 2, {"weight": 64.0})]):
            MG3 = nx.MultiGraph()
            for w in parallel_weights:
                MG3.add_edge(0, 1, weight=w)
            MG3.add_edge(1, 2, weight=64.0)
            MG3.add_edges_from(extra_edges)

            G3 = nx.Graph(
                [(0, 1, {"weight": expected_sum}), (1, 2, {"weight": 64.0})]
                + extra_edges
            )

            for normalized in (False, True):
                got_n3 = nx.current_flow_betweenness_centrality_subset(
                    MG3, [0], [1], normalized=normalized, weight="weight"
                )
                exp_n3 = nx.current_flow_betweenness_centrality_subset(
                    G3, [0], [1], normalized=normalized, weight="weight"
                )
                assert got_n3 == pytest.approx(exp_n3, abs=1e-7)

                got_e3 = edge_current_flow_subset(
                    MG3, [0], [1], normalized=normalized, weight="weight"
                )
                exp_e3 = edge_current_flow_subset(
                    G3, [0], [1], normalized=normalized, weight="weight"
                )
                for (u, v), val in exp_e3.items():
                    assert got_e3.get((u, v), got_e3.get((v, u))) == pytest.approx(
                        val, abs=1e-7
                    )


def test_subset_invalid_and_negative_weights():
    from decimal import Decimal

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for bad_w in (
            float("nan"),
            float("inf"),
            float("-inf"),
            None,
            Decimal("sNaN"),
        ):
            for G, sources, targets in [
                (
                    nx.Graph([(0, 1, {"weight": bad_w}), (1, 2, {"weight": 1.0})]),
                    [0],
                    [2],
                ),
                (
                    nx.Graph(
                        [
                            (0, 1, {"weight": 1.0}),
                            (1, 2, {"weight": 1.0}),
                            (0, 2, {"weight": bad_w}),
                        ]
                    ),
                    [0],
                    [2],
                ),
                (nx.Graph([(0, 1, {"weight": bad_w})]), [0], [1]),
            ]:
                for solver in ("full", "lu", "cg"):
                    with pytest.raises(
                        nx.NetworkXError, match="Edge weights must be finite numbers"
                    ):
                        nx.current_flow_betweenness_centrality_subset(
                            G, sources, targets, weight="weight", solver=solver
                        )
                    with pytest.raises(
                        nx.NetworkXError, match="Edge weights must be finite numbers"
                    ):
                        edge_current_flow_subset(
                            G, sources, targets, weight="weight", solver=solver
                        )

        for G, sources, targets in [
            (nx.Graph([(0, 1, {"weight": -1.0}), (1, 2, {"weight": 1.0})]), [0], [2]),
            (
                nx.Graph(
                    [
                        (0, 1, {"weight": 1.0}),
                        (1, 2, {"weight": 1.0}),
                        (0, 2, {"weight": -0.5}),
                    ]
                ),
                [0],
                [2],
            ),
            (nx.Graph([(0, 1, {"weight": -1.0})]), [0], [1]),
            (
                nx.MultiGraph(
                    [
                        (0, 1, {"weight": 1.0}),
                        (0, 1, {"weight": -3.0}),
                        (1, 2, {"weight": 1.0}),
                    ]
                ),
                [0],
                [2],
            ),
        ]:
            for solver in ("full", "lu", "cg"):
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    nx.current_flow_betweenness_centrality_subset(
                        G, sources, targets, weight="weight", solver=solver
                    )
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    edge_current_flow_subset(
                        G, sources, targets, weight="weight", solver=solver
                    )

        # MultiGraph parallel positive + negative net positive succeeds
        MG_net_pos = nx.MultiGraph(
            [
                (0, 1, {"weight": 5.0}),
                (0, 1, {"weight": -2.0}),
                (1, 2, {"weight": 1.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        S_ref = nx.Graph(
            [(0, 1, {"weight": 3.0}), (1, 2, {"weight": 1.0}), (0, 2, {"weight": 1.0})]
        )
        assert nx.current_flow_betweenness_centrality_subset(
            MG_net_pos, [0], [2], weight="weight"
        ) == pytest.approx(
            nx.current_flow_betweenness_centrality_subset(
                S_ref, [0], [2], weight="weight"
            ),
            abs=1e-7,
        )

        # Self-loops with None, negative, and sNaN weights remain ignored
        base = nx.path_graph(4)
        exp_base = nx.current_flow_betweenness_centrality_subset(
            base, [0], [3], weight="weight"
        )
        for loop_w in (None, -5.0, Decimal("sNaN")):
            G_loop = nx.path_graph(4)
            G_loop.add_edge(1, 1, weight=loop_w)
            assert nx.current_flow_betweenness_centrality_subset(
                G_loop, [0], [3], weight="weight"
            ) == pytest.approx(exp_base, abs=1e-7)


def test_subset_extreme_and_exact_weights_scale_invariance():
    from decimal import Decimal
    from fractions import Fraction

    G_ref = nx.Graph(
        [
            (0, 1, {"w": 1.0}),
            (1, 2, {"w": 2.0}),
            (2, 3, {"w": 3.0}),
            (3, 0, {"w": 1.0}),
        ]
    )
    exp_node = nx.current_flow_betweenness_centrality_subset(
        G_ref, [0], [2], normalized=False, weight="w"
    )
    exp_edge = edge_current_flow_subset(G_ref, [0], [2], normalized=False, weight="w")

    G_unit = nx.cycle_graph(4)
    exp_unit_node = nx.current_flow_betweenness_centrality_subset(
        G_unit, [0], [2], normalized=False
    )
    exp_unit_edge = edge_current_flow_subset(G_unit, [0], [2], normalized=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Uniform 1e308 / 1e-308 / 5e-324
        for w in (1e308, 1e-308, 5e-324):
            G = nx.Graph([(u, v, {"w": w}) for u, v in G_unit.edges()])
            for solver in ("full", "lu", "cg"):
                assert nx.current_flow_betweenness_centrality_subset(
                    G, [0], [2], normalized=False, weight="w", solver=solver
                ) == pytest.approx(exp_unit_node, abs=1e-7)
                got_e = edge_current_flow_subset(
                    G, [0], [2], normalized=False, weight="w", solver=solver
                )
                for (u, v), val in exp_unit_edge.items():
                    assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                        val, abs=1e-7
                    )

        # Non-uniform scaled by extreme floats and exact big/tiny types
        for scale in (
            1e307,
            1e-307,
            10**400,
            Decimal("1e400"),
            Decimal("1e-400"),
            Fraction(10**400, 1),
            Fraction(1, 10**400),
        ):
            G = nx.Graph(
                [
                    (0, 1, {"w": 1 * scale}),
                    (1, 2, {"w": 2 * scale}),
                    (2, 3, {"w": 3 * scale}),
                    (3, 0, {"w": 1 * scale}),
                ]
            )
            for solver in ("full", "lu", "cg"):
                assert nx.current_flow_betweenness_centrality_subset(
                    G, [0], [2], normalized=False, weight="w", solver=solver
                ) == pytest.approx(exp_node, abs=1e-7)
                got_e = edge_current_flow_subset(
                    G, [0], [2], normalized=False, weight="w", solver=solver
                )
                for (u, v), val in exp_edge.items():
                    assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                        val, abs=1e-7
                    )

        # MultiGraph parallel 1e308 + 1e308
        MG = nx.MultiGraph(
            [
                (0, 1, {"w": 1e308}),
                (1, 2, {"w": 1e308}),
                (1, 2, {"w": 1e308}),
                (2, 3, {"w": 1e308}),
                (2, 3, {"w": 1e308}),
                (2, 3, {"w": 1e308}),
                (3, 0, {"w": 1e308}),
            ]
        )
        for solver in ("full", "lu", "cg"):
            assert nx.current_flow_betweenness_centrality_subset(
                MG, [0], [2], normalized=False, weight="w", solver=solver
            ) == pytest.approx(exp_node, abs=1e-7)
            got_e = edge_current_flow_subset(
                MG, [0], [2], normalized=False, weight="w", solver=solver
            )
            for (u, v), val in exp_edge.items():
                assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                    val, abs=1e-7
                )


def test_subset_extreme_decimal_strict_context_and_exact_cancellation():
    from decimal import (
        Context,
        Decimal,
        Inexact,
        InvalidOperation,
        Overflow,
        localcontext,
    )

    G_ref = nx.Graph(
        [
            (0, 1, {"w": 1.0}),
            (1, 2, {"w": 2.0}),
            (2, 3, {"w": 3.0}),
            (3, 0, {"w": 1.0}),
        ]
    )
    exp_node = nx.current_flow_betweenness_centrality_subset(
        G_ref, [0], [2], normalized=False, weight="w"
    )

    strict = Context(
        prec=10,
        Emax=50,
        Emin=-50,
        traps=[Inexact, Overflow, InvalidOperation],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for exp_str in ("-1000100", "1000000", "20000"):
            G = nx.Graph(
                [
                    (0, 1, {"w": Decimal(f"1e{exp_str}")}),
                    (1, 2, {"w": Decimal(f"2e{exp_str}")}),
                    (2, 3, {"w": Decimal(f"3e{exp_str}")}),
                    (3, 0, {"w": Decimal(f"1e{exp_str}")}),
                ]
            )
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality_subset(
                    G, [0], [2], normalized=False, weight="w"
                ) == pytest.approx(exp_node, abs=1e-7)

        for bundle in (
            [Decimal("1"), Decimal("1e20000"), Decimal("-1e20000")],
            [Decimal("1e20000"), Decimal("-1e20000"), Decimal("1")],
            [10**400, -(10**400), 1],
        ):
            MG = nx.MultiGraph()
            for w in bundle:
                MG.add_edge(0, 1, w=w)
            MG.add_edge(1, 2, w=2)
            MG.add_edge(2, 3, w=3)
            MG.add_edge(3, 0, w=1)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality_subset(
                    MG, [0], [2], normalized=False, weight="w"
                ) == pytest.approx(exp_node, abs=1e-7)
