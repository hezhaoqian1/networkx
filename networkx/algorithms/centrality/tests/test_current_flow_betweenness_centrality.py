import pytest

import networkx as nx
from networkx import approximate_current_flow_betweenness_centrality as approximate_cfbc
from networkx import edge_current_flow_betweenness_centrality as edge_current_flow

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestFlowBetweennessCentrality:
    def test_K4_normalized(self):
        """Betweenness centrality: K4"""
        G = nx.complete_graph(4)
        b = nx.current_flow_betweenness_centrality(G, normalized=True)
        b_answer = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        G.add_edge(0, 1, weight=0.5, other=0.3)
        b = nx.current_flow_betweenness_centrality(G, normalized=True, weight=None)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        wb_answer = {0: 0.2222222, 1: 0.2222222, 2: 0.30555555, 3: 0.30555555}
        b = nx.current_flow_betweenness_centrality(G, normalized=True, weight="weight")
        for n in sorted(G):
            assert b[n] == pytest.approx(wb_answer[n], abs=1e-7)
        wb_answer = {0: 0.2051282, 1: 0.2051282, 2: 0.33974358, 3: 0.33974358}
        b = nx.current_flow_betweenness_centrality(G, normalized=True, weight="other")
        for n in sorted(G):
            assert b[n] == pytest.approx(wb_answer[n], abs=1e-7)

    def test_K4(self):
        """Betweenness centrality: K4"""
        G = nx.complete_graph(4)
        for solver in ["full", "lu", "cg"]:
            b = nx.current_flow_betweenness_centrality(
                G, normalized=False, solver=solver
            )
            b_answer = {0: 0.75, 1: 0.75, 2: 0.75, 3: 0.75}
            for n in sorted(G):
                assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P4_normalized(self):
        """Betweenness centrality: P4 normalized"""
        G = nx.path_graph(4)
        b = nx.current_flow_betweenness_centrality(G, normalized=True)
        b_answer = {0: 0, 1: 2.0 / 3, 2: 2.0 / 3, 3: 0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P4(self):
        """Betweenness centrality: P4"""
        G = nx.path_graph(4)
        b = nx.current_flow_betweenness_centrality(G, normalized=False)
        b_answer = {0: 0, 1: 2, 2: 2, 3: 0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_star(self):
        """Betweenness centrality: star"""
        G = nx.Graph()
        nx.add_star(G, ["a", "b", "c", "d"])
        b = nx.current_flow_betweenness_centrality(G, normalized=True)
        b_answer = {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_solvers2(self):
        """Betweenness centrality: alternate solvers"""
        G = nx.complete_graph(4)
        for solver in ["full", "lu", "cg"]:
            b = nx.current_flow_betweenness_centrality(
                G, normalized=False, solver=solver
            )
            b_answer = {0: 0.75, 1: 0.75, 2: 0.75, 3: 0.75}
            for n in sorted(G):
                assert b[n] == pytest.approx(b_answer[n], abs=1e-7)


class TestApproximateFlowBetweennessCentrality:
    def test_K4_normalized(self):
        "Approximate current-flow betweenness centrality: K4 normalized"
        G = nx.complete_graph(4)
        b = nx.current_flow_betweenness_centrality(G, normalized=True)
        epsilon = 0.1
        ba = approximate_cfbc(G, normalized=True, epsilon=0.5 * epsilon)
        for n in sorted(G):
            np.testing.assert_allclose(b[n], ba[n], atol=epsilon)

    def test_K4(self):
        "Approximate current-flow betweenness centrality: K4"
        G = nx.complete_graph(4)
        b = nx.current_flow_betweenness_centrality(G, normalized=False)
        epsilon = 0.1
        ba = approximate_cfbc(G, normalized=False, epsilon=0.5 * epsilon)
        for n in sorted(G):
            np.testing.assert_allclose(b[n], ba[n], atol=epsilon * len(G) ** 2)

    def test_star(self):
        "Approximate current-flow betweenness centrality: star"
        G = nx.Graph()
        nx.add_star(G, ["a", "b", "c", "d"])
        b = nx.current_flow_betweenness_centrality(G, normalized=True)
        epsilon = 0.1
        ba = approximate_cfbc(G, normalized=True, epsilon=0.5 * epsilon)
        for n in sorted(G):
            np.testing.assert_allclose(b[n], ba[n], atol=epsilon)

    def test_grid(self):
        "Approximate current-flow betweenness centrality: 2d grid"
        G = nx.grid_2d_graph(4, 4)
        b = nx.current_flow_betweenness_centrality(G, normalized=True)
        epsilon = 0.1
        ba = approximate_cfbc(G, normalized=True, epsilon=0.5 * epsilon)
        for n in sorted(G):
            np.testing.assert_allclose(b[n], ba[n], atol=epsilon)

    def test_seed(self):
        G = nx.complete_graph(4)
        b = approximate_cfbc(G, normalized=False, epsilon=0.05, seed=1)
        b_answer = {0: 0.75, 1: 0.75, 2: 0.75, 3: 0.75}
        for n in sorted(G):
            np.testing.assert_allclose(b[n], b_answer[n], atol=0.1)

    def test_solvers(self):
        "Approximate current-flow betweenness centrality: solvers"
        G = nx.complete_graph(4)
        epsilon = 0.1
        for solver in ["full", "lu", "cg"]:
            b = approximate_cfbc(
                G, normalized=False, solver=solver, epsilon=0.5 * epsilon
            )
            b_answer = {0: 0.75, 1: 0.75, 2: 0.75, 3: 0.75}
            for n in sorted(G):
                np.testing.assert_allclose(b[n], b_answer[n], atol=epsilon)

    def test_lower_kmax(self):
        G = nx.complete_graph(4)
        with pytest.raises(nx.NetworkXError, match="Increase kmax or epsilon"):
            nx.approximate_current_flow_betweenness_centrality(G, kmax=4)

    def test_sample_weight_positive_effect(self):
        G = nx.complete_graph(4)
        b1 = approximate_cfbc(G, epsilon=0.1, seed=42)
        b2 = approximate_cfbc(G, epsilon=0.1, sample_weight=2.0, seed=42)
        assert len(b1) == len(b2) == 4
        for node in G.nodes():
            assert node in b1 and node in b2
            assert isinstance(b1[node], float) and isinstance(b2[node], float)

    def test_sample_weight_validation(self):
        G = nx.complete_graph(4)

        with pytest.raises(
            nx.NetworkXError,
            match="Sample weight must be positive. Got sample_weight=-1.0",
        ):
            approximate_cfbc(G, sample_weight=-1.0)

        with pytest.raises(
            nx.NetworkXError,
            match="Sample weight must be positive. Got sample_weight=0.0",
        ):
            approximate_cfbc(G, sample_weight=0.0)

        result = approximate_cfbc(G, sample_weight=0.1, seed=42)
        assert len(result) == 4

    def test_epsilon_validation(self):
        G = nx.complete_graph(4)

        with pytest.raises(
            nx.NetworkXError, match="Epsilon must be positive. Got epsilon=-0.1"
        ):
            approximate_cfbc(G, epsilon=-0.1)

        with pytest.raises(
            nx.NetworkXError, match="Epsilon must be positive. Got epsilon=0.0"
        ):
            approximate_cfbc(G, epsilon=0.0)

    def test_normalization_edge_case_small_graph(self):
        G = nx.path_graph(2)

        result_norm = approximate_cfbc(G, normalized=True, seed=42)
        result_unnorm = approximate_cfbc(G, normalized=False, seed=42)

        assert len(result_norm) == 2
        assert len(result_unnorm) == 2
        assert all(v == 0.0 for v in result_norm.values())
        assert all(v == 0.0 for v in result_unnorm.values())

        G1 = nx.Graph()
        G1.add_node(0)
        result1 = approximate_cfbc(G1, normalized=True, seed=42)
        assert result1 == {0: 0.0}

    def test_sample_weight_interaction_with_kmax(self):
        G = nx.complete_graph(4)

        with pytest.raises(nx.NetworkXError, match="Number random pairs k>kmax"):
            approximate_cfbc(G, sample_weight=10.0, epsilon=0.01, kmax=10)


class TestWeightedFlowBetweennessCentrality:
    pass


class TestEdgeFlowBetweennessCentrality:
    def test_K4(self):
        """Edge flow betweenness centrality: K4"""
        G = nx.complete_graph(4)
        b = edge_current_flow(G, normalized=True)
        b_answer = dict.fromkeys(G.edges(), 0.25)
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

    def test_K4_normalized(self):
        """Edge flow betweenness centrality: K4"""
        G = nx.complete_graph(4)
        b = edge_current_flow(G, normalized=False)
        b_answer = dict.fromkeys(G.edges(), 0.75)
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

    def test_C4(self):
        """Edge flow betweenness centrality: C4"""
        G = nx.cycle_graph(4)
        b = edge_current_flow(G, normalized=False)
        b_answer = {(0, 1): 1.25, (0, 3): 1.25, (1, 2): 1.25, (2, 3): 1.25}
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)

    def test_P4(self):
        """Edge betweenness centrality: P4"""
        G = nx.path_graph(4)
        b = edge_current_flow(G, normalized=False)
        b_answer = {(0, 1): 1.5, (1, 2): 2.0, (2, 3): 1.5}
        for (s, t), v1 in b_answer.items():
            v2 = b.get((s, t), b.get((t, s)))
            assert v1 == pytest.approx(v2, abs=1e-7)


@pytest.mark.parametrize(
    "centrality_func",
    (
        nx.current_flow_betweenness_centrality,
        nx.edge_current_flow_betweenness_centrality,
        nx.approximate_current_flow_betweenness_centrality,
    ),
)
def test_unconnected_graphs_betweenness_centrality(centrality_func):
    G = nx.Graph([(1, 2), (3, 4)])
    G.add_node(5)
    with pytest.raises(nx.NetworkXError, match="Graph not connected"):
        centrality_func(G)


def test_cfbc_selfloops():
    base = nx.path_graph(4)
    expected_node = nx.current_flow_betweenness_centrality(base, normalized=True)
    expected_edge = edge_current_flow(base, normalized=True)

    for weight_arg, loop_attrs in [
        (None, {}),
        ("weight", {"weight": 10.0}),
        ("weight", {"weight": float("inf")}),
        ("weight", {"weight": float("nan")}),
    ]:
        G = nx.path_graph(4)
        G.add_edge(1, 1, **loop_attrs)

        got_node = nx.current_flow_betweenness_centrality(
            G, normalized=True, weight=weight_arg
        )
        assert got_node == pytest.approx(expected_node, abs=1e-7)

        got_approx = approximate_cfbc(
            G, normalized=True, weight=weight_arg, epsilon=0.05, seed=42
        )
        for n in G:
            assert got_approx[n] == pytest.approx(expected_node[n], abs=0.1)

        got_edge = edge_current_flow(G, normalized=True, weight=weight_arg)
        assert got_edge[(1, 1)] == 0.0
        assert len(got_edge) == len(expected_edge) + 1
        for (u, v), val in expected_edge.items():
            assert got_edge.get((u, v), got_edge.get((v, u))) == pytest.approx(
                val, abs=1e-7
            )

    # Single node with self-loop must not raise ZeroDivisionError
    G_loop = nx.Graph([(0, 0)])
    assert nx.current_flow_betweenness_centrality(G_loop, normalized=True) == {0: 0.0}
    assert nx.current_flow_betweenness_centrality(G_loop, normalized=False) == {0: 0.0}
    assert approximate_cfbc(G_loop, normalized=True, seed=42) == {0: 0.0}
    assert edge_current_flow(G_loop, normalized=True) == {(0, 0): 0.0}
    assert edge_current_flow(G_loop, normalized=False) == {(0, 0): 0.0}


def test_cfbc_multigraph():
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, key="weight", weight=2.0)
    MG.add_edge(0, 1, key="second", weight=3.0)
    MG.add_edge(1, 2, weight=4.0)
    MG.add_edge(2, 3)
    MG.add_edge(2, 3, weight=2.0)
    MG.add_edge(3, 0, weight=1.5)
    MG.add_edge(0, 2, weight=2.5)

    S_weighted = nx.Graph(
        [
            (0, 1, {"weight": 5.0}),
            (1, 2, {"weight": 4.0}),
            (2, 3, {"weight": 3.0}),
            (3, 0, {"weight": 1.5}),
            (0, 2, {"weight": 2.5}),
        ]
    )
    S_unweighted = nx.Graph(
        [
            (0, 1, {"weight": 2.0}),
            (1, 2, {"weight": 1.0}),
            (2, 3, {"weight": 2.0}),
            (3, 0, {"weight": 1.0}),
            (0, 2, {"weight": 1.0}),
        ]
    )

    for mg_weight, simple_G in (("weight", S_weighted), (None, S_unweighted)):
        expected_node = nx.current_flow_betweenness_centrality(
            simple_G, normalized=True, weight="weight"
        )
        expected_edge = edge_current_flow(simple_G, normalized=True, weight="weight")
        for solver in ("full", "lu", "cg"):
            got_node = nx.current_flow_betweenness_centrality(
                MG, normalized=True, weight=mg_weight, solver=solver
            )
            assert got_node == pytest.approx(expected_node, abs=1e-7)

            got_edge = edge_current_flow(
                MG, normalized=True, weight=mg_weight, solver=solver
            )
            assert len(got_edge) == len(expected_edge)
            for (u, v), val in expected_edge.items():
                assert got_edge.get((u, v), got_edge.get((v, u))) == pytest.approx(
                    val, abs=1e-7
                )

            got_approx = approximate_cfbc(
                MG,
                normalized=True,
                weight=mg_weight,
                solver=solver,
                epsilon=0.05,
                seed=42,
            )
            for n in MG:
                assert got_approx[n] == pytest.approx(expected_node[n], abs=0.1)


def test_cfbc_none_key_attr_weight_none():
    base = nx.cycle_graph(4)
    G = nx.cycle_graph(4)
    G[0][1][None] = 5.0

    expected_node = nx.current_flow_betweenness_centrality(base, weight=None)
    expected_edge = edge_current_flow(base, weight=None)
    expected_approx = approximate_cfbc(base, weight=None, epsilon=0.05, seed=42)

    assert nx.current_flow_betweenness_centrality(G, weight=None) == pytest.approx(
        expected_node, abs=1e-7
    )
    got_edge = edge_current_flow(G, weight=None)
    for (u, v), val in expected_edge.items():
        assert got_edge.get((u, v), got_edge.get((v, u))) == pytest.approx(
            val, abs=1e-7
        )
    assert approximate_cfbc(G, weight=None, epsilon=0.05, seed=42) == pytest.approx(
        expected_approx, abs=1e-7
    )


def test_cfbc_small_graphs():
    G1 = nx.empty_graph(1)
    G1_loop = nx.Graph([(0, 0)])
    G2 = nx.path_graph(2)

    for solver in ("full", "lu", "cg"):
        for normalized in (True, False):
            assert nx.current_flow_betweenness_centrality(
                G1, normalized=normalized, solver=solver
            ) == {0: 0.0}
            assert nx.current_flow_betweenness_centrality(
                G1_loop, normalized=normalized, solver=solver
            ) == {0: 0.0}
            assert nx.current_flow_betweenness_centrality(
                G2, normalized=normalized, solver=solver
            ) == {0: 0.0, 1: 0.0}

            assert edge_current_flow(G1, normalized=normalized, solver=solver) == {}
            assert edge_current_flow(G1_loop, normalized=normalized, solver=solver) == {
                (0, 0): 0.0
            }

            got_e2 = edge_current_flow(G2, normalized=normalized, solver=solver)
            expected_e2 = 1.0 if normalized else 0.5
            assert len(got_e2) == 1
            assert got_e2.get((0, 1), got_e2.get((1, 0))) == pytest.approx(
                expected_e2, abs=1e-7
            )


def test_cfbc_weight_none_passes_genuine_none_to_laplacian(monkeypatch):
    from networkx.algorithms.centrality.flow_matrix import flow_matrix_row

    orig = nx.laplacian_matrix
    seen_weights = []

    def spy(G, nodelist=None, weight="weight"):
        seen_weights.append(weight)
        return orig(G, nodelist=nodelist, weight=weight)

    monkeypatch.setattr(nx, "laplacian_matrix", spy)

    # Simple graph with both "weight" and None-keyed edge attributes
    base = nx.cycle_graph(4)
    expected_rows = list(flow_matrix_row(base, weight=None))
    expected_node = nx.current_flow_betweenness_centrality(base, weight=None)
    expected_edge = edge_current_flow(base, weight=None)
    expected_approx = approximate_cfbc(base, weight=None, epsilon=0.05, seed=42)

    G = nx.cycle_graph(4)
    G[0][1]["weight"] = 100.0
    G[1][2]["weight"] = 50.0

    for add_none_key in (False, True):
        if add_none_key:
            G[0][1][None] = 100.0

        seen_weights.clear()
        got_rows = list(flow_matrix_row(G, weight=None))
        got_node = nx.current_flow_betweenness_centrality(G, weight=None)
        got_edge = edge_current_flow(G, weight=None)
        got_approx = approximate_cfbc(G, weight=None, epsilon=0.05, seed=42)

        assert len(seen_weights) == 4
        assert all(w is None for w in seen_weights)
        for (r_got, e_got), (r_exp, e_exp) in zip(got_rows, expected_rows):
            assert e_got == e_exp
            assert r_got == pytest.approx(r_exp, abs=1e-7)
        assert got_node == pytest.approx(expected_node, abs=1e-7)
        for (u, v), val in expected_edge.items():
            assert got_edge.get((u, v), got_edge.get((v, u))) == pytest.approx(
                val, abs=1e-7
            )
        assert got_approx == pytest.approx(expected_approx, abs=1e-7)

    # MultiGraph with parallel edges carrying both "weight" and None-keyed attributes
    MG_clean = nx.MultiGraph([(0, 1), (0, 1), (1, 2), (2, 3), (3, 0)])
    exp_mg_rows = list(flow_matrix_row(MG_clean, weight=None))
    exp_mg_node = nx.current_flow_betweenness_centrality(MG_clean, weight=None)
    exp_mg_edge = edge_current_flow(MG_clean, weight=None)
    exp_mg_approx = approximate_cfbc(MG_clean, weight=None, epsilon=0.05, seed=42)

    MG = nx.MultiGraph()
    MG.add_edge(0, 1, weight=100.0)
    MG[0][1][0][None] = 100.0
    MG.add_edge(0, 1, weight=50.0)
    MG.add_edge(1, 2, weight=100.0)
    MG.add_edge(2, 3, weight=100.0)
    MG.add_edge(3, 0, weight=100.0)

    seen_weights.clear()
    got_mg_rows = list(flow_matrix_row(MG, weight=None))
    got_mg_node = nx.current_flow_betweenness_centrality(MG, weight=None)
    got_mg_edge = edge_current_flow(MG, weight=None)
    got_mg_approx = approximate_cfbc(MG, weight=None, epsilon=0.05, seed=42)

    assert len(seen_weights) == 4
    assert all(w is None for w in seen_weights)
    for (r_got, e_got), (r_exp, e_exp) in zip(got_mg_rows, exp_mg_rows):
        assert e_got == e_exp
        assert r_got == pytest.approx(r_exp, abs=1e-7)
    assert got_mg_node == pytest.approx(exp_mg_node, abs=1e-7)
    for (u, v), val in exp_mg_edge.items():
        assert got_mg_edge.get((u, v), got_mg_edge.get((v, u))) == pytest.approx(
            val, abs=1e-7
        )
    assert got_mg_approx == pytest.approx(exp_mg_approx, abs=1e-7)


def test_cfbc_multigraph_narrow_numpy_weights():
    import warnings

    cases = [
        (
            nx.MultiGraph(
                [
                    (0, 1, {"weight": np.int8(100)}),
                    (0, 1, {"weight": np.int8(100)}),
                    (1, 2, {"weight": 1.0}),
                    (2, 0, {"weight": 1.0}),
                ]
            ),
            nx.Graph(
                [
                    (0, 1, {"weight": 200.0}),
                    (1, 2, {"weight": 1.0}),
                    (2, 0, {"weight": 1.0}),
                ]
            ),
        ),
        (
            nx.MultiGraph(
                [
                    (0, 1, {"weight": np.int8(100)}),
                    (0, 1, {"weight": np.int8(100)}),
                    (1, 2, {"weight": np.int8(50)}),
                    (2, 0, {"weight": np.int8(50)}),
                ]
            ),
            nx.Graph(
                [
                    (0, 1, {"weight": 200.0}),
                    (1, 2, {"weight": 50.0}),
                    (2, 0, {"weight": 50.0}),
                ]
            ),
        ),
        (
            nx.MultiGraph(
                [
                    (0, 1, {"weight": np.float32(3e38)}),
                    (0, 1, {"weight": np.float32(3e38)}),
                    (1, 2, {"weight": np.float32(1e38)}),
                    (2, 0, {"weight": np.float32(1e38)}),
                ]
            ),
            nx.Graph(
                [
                    (0, 1, {"weight": 2.0 * float(np.float32(3e38))}),
                    (1, 2, {"weight": float(np.float32(1e38))}),
                    (2, 0, {"weight": float(np.float32(1e38))}),
                ]
            ),
        ),
        (
            nx.MultiGraph(
                [
                    (0, 1, {"weight": np.float16(50000)}),
                    (0, 1, {"weight": np.float16(50000)}),
                    (1, 2, {"weight": np.float16(10000)}),
                    (2, 0, {"weight": np.float16(10000)}),
                ]
            ),
            nx.Graph(
                [
                    (0, 1, {"weight": 2.0 * float(np.float16(50000))}),
                    (1, 2, {"weight": float(np.float16(10000))}),
                    (2, 0, {"weight": float(np.float16(10000))}),
                ]
            ),
        ),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for MG, S_ref in cases:
            exp_node = nx.current_flow_betweenness_centrality(S_ref, weight="weight")
            exp_edge = edge_current_flow(S_ref, weight="weight")
            exp_close = nx.current_flow_closeness_centrality(S_ref, weight="weight")

            got_node = nx.current_flow_betweenness_centrality(MG, weight="weight")
            assert all(np.isfinite(v) and v >= -1e-12 for v in got_node.values())
            assert got_node == pytest.approx(exp_node, abs=1e-7)

            got_edge = edge_current_flow(MG, weight="weight")
            for (u, v), val in exp_edge.items():
                assert got_edge.get((u, v), got_edge.get((v, u))) == pytest.approx(
                    val, abs=1e-7
                )

            got_close = nx.current_flow_closeness_centrality(MG, weight="weight")
            assert got_close == pytest.approx(exp_close, rel=1e-7, abs=1e-7)

            got_approx = approximate_cfbc(MG, weight="weight", epsilon=0.05, seed=42)
            for n in MG:
                assert got_approx[n] == pytest.approx(exp_node[n], abs=0.1)


def test_cfbc_zero_and_cancelling_weight_disconnected():
    G_zero = nx.Graph([(0, 1, {"weight": 0}), (1, 2, {"weight": 1})])
    G_zero_n2 = nx.Graph([(0, 1, {"weight": 0})])
    MG_cancel = nx.MultiGraph(
        [(0, 1, {"weight": 2}), (0, 1, {"weight": -2}), (1, 2, {"weight": 1})]
    )

    for G in (G_zero, G_zero_n2, MG_cancel):
        for solver in ("full", "lu", "cg"):
            with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                nx.current_flow_betweenness_centrality(
                    G, weight="weight", solver=solver
                )
            with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                edge_current_flow(G, weight="weight", solver=solver)
            with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                approximate_cfbc(G, weight="weight", solver=solver, seed=42)

    # Zero-weight edge with a positive-weight bypass stays connected
    G_bypass = nx.Graph(
        [
            (0, 1, {"weight": 0}),
            (0, 2, {"weight": 1}),
            (2, 1, {"weight": 1}),
        ]
    )
    G_ref = nx.Graph([(0, 2, {"weight": 1}), (2, 1, {"weight": 1})])
    exp_node = nx.current_flow_betweenness_centrality(G_ref, weight="weight")
    exp_edge = edge_current_flow(G_ref, weight="weight")
    for solver in ("full", "lu", "cg"):
        assert nx.current_flow_betweenness_centrality(
            G_bypass, weight="weight", solver=solver
        ) == pytest.approx(exp_node, abs=1e-7)
        got_edge = edge_current_flow(G_bypass, weight="weight", solver=solver)
        assert got_edge.get((0, 1), got_edge.get((1, 0))) == pytest.approx(
            0.0, abs=1e-7
        )
        for (u, v), val in exp_edge.items():
            assert got_edge.get((u, v), got_edge.get((v, u))) == pytest.approx(
                val, abs=1e-7
            )
        got_approx = approximate_cfbc(
            G_bypass, weight="weight", solver=solver, epsilon=0.05, seed=42
        )
        for n in G_bypass:
            assert got_approx[n] == pytest.approx(exp_node[n], abs=0.1)

    # N == 1 graphs with weight="weight" still succeed
    for G1 in (nx.empty_graph(1), nx.Graph([(0, 0, {"weight": 0})])):
        assert nx.current_flow_betweenness_centrality(G1, weight="weight") == {0: 0.0}
        assert approximate_cfbc(G1, weight="weight", seed=42) == {0: 0.0}
        assert edge_current_flow(G1, weight="weight") == {
            (u, v): 0.0 for u, v in G1.edges()
        }


def test_cfbc_invalid_and_negative_weights():
    import warnings
    from decimal import Decimal

    bad_nonfinite = [
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "bad",
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        1 + 2j,
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Non-finite weights on bridge, chord (between already-visited nodes), and N == 2
        for bad_w in bad_nonfinite:
            graphs = [
                nx.Graph([(0, 1, {"weight": bad_w}), (1, 2, {"weight": 1.0})]),
                nx.Graph(
                    [
                        (0, 1, {"weight": 1.0}),
                        (1, 2, {"weight": 1.0}),
                        (0, 2, {"weight": bad_w}),
                    ]
                ),
                nx.Graph([(0, 1, {"weight": bad_w})]),
            ]
            for G in graphs:
                for solver in ("full", "lu", "cg"):
                    with pytest.raises(
                        nx.NetworkXError, match="Edge weights must be finite numbers"
                    ):
                        nx.current_flow_betweenness_centrality(
                            G, weight="weight", solver=solver
                        )
                    with pytest.raises(
                        nx.NetworkXError, match="Edge weights must be finite numbers"
                    ):
                        edge_current_flow(G, weight="weight", solver=solver)
                    with pytest.raises(
                        nx.NetworkXError, match="Edge weights must be finite numbers"
                    ):
                        approximate_cfbc(G, weight="weight", solver=solver, seed=42)

        # MultiGraph parallel non-finite weights raise NetworkXError
        MG_inf_cancel = nx.MultiGraph(
            [
                (0, 1, {"weight": float("inf")}),
                (0, 1, {"weight": float("-inf")}),
                (1, 2, {"weight": 1.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        with pytest.raises(
            nx.NetworkXError, match="Edge weights must be finite numbers"
        ):
            nx.current_flow_betweenness_centrality(MG_inf_cancel, weight="weight")
        with pytest.raises(
            nx.NetworkXError, match="Edge weights must be finite numbers"
        ):
            edge_current_flow(MG_inf_cancel, weight="weight")
        with pytest.raises(
            nx.NetworkXError, match="Edge weights must be finite numbers"
        ):
            approximate_cfbc(MG_inf_cancel, weight="weight", seed=42)

        # MultiGraph parallel 1e308 + 1e308 succeeds cleanly via exponent scaling
        MG_overflow = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        for solver in ("full", "lu", "cg"):
            assert nx.current_flow_betweenness_centrality(
                MG_overflow, weight="weight", solver=solver
            ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)
            got_e = edge_current_flow(MG_overflow, weight="weight", solver=solver)
            for edge in ((0, 1), (1, 2)):
                assert got_e.get(edge, got_e.get((edge[1], edge[0]))) == pytest.approx(
                    1.0, abs=1e-7
                )
            got_a = approximate_cfbc(
                MG_overflow, weight="weight", solver=solver, epsilon=0.05, seed=42
            )
            assert got_a == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=0.1)

        # Strictly negative net conductance (bridge, chord, N == 2, MultiGraph net < 0)
        neg_graphs = [
            nx.Graph([(0, 1, {"weight": -1.0}), (1, 2, {"weight": 1.0})]),
            nx.Graph(
                [
                    (0, 1, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                    (0, 2, {"weight": -0.5}),
                ]
            ),
            nx.Graph([(0, 1, {"weight": -2.0})]),
            nx.MultiGraph(
                [
                    (0, 1, {"weight": 1.0}),
                    (0, 1, {"weight": -3.0}),
                    (1, 2, {"weight": 1.0}),
                ]
            ),
        ]
        for G in neg_graphs:
            for solver in ("full", "lu", "cg"):
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    nx.current_flow_betweenness_centrality(
                        G, weight="weight", solver=solver
                    )
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    edge_current_flow(G, weight="weight", solver=solver)
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    approximate_cfbc(G, weight="weight", solver=solver, seed=42)

        # MultiGraph parallel positive + negative with strictly positive net conductance
        MG_net_pos = nx.MultiGraph(
            [
                (0, 1, {"weight": 5.0}),
                (0, 1, {"weight": -2.0}),
                (1, 2, {"weight": 1.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        S_ref = nx.Graph(
            [
                (0, 1, {"weight": 3.0}),
                (1, 2, {"weight": 1.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        assert nx.current_flow_betweenness_centrality(
            MG_net_pos, weight="weight"
        ) == pytest.approx(
            nx.current_flow_betweenness_centrality(S_ref, weight="weight"), abs=1e-7
        )
        got_e = edge_current_flow(MG_net_pos, weight="weight")
        exp_e = edge_current_flow(S_ref, weight="weight")
        for (u, v), val in exp_e.items():
            assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(val, abs=1e-7)

        # Self-loops with None, negative, and sNaN weights remain ignored
        base = nx.path_graph(4)
        exp_base = nx.current_flow_betweenness_centrality(base, weight="weight")
        for loop_w in (None, -5.0, Decimal("sNaN")):
            G_loop = nx.path_graph(4)
            G_loop.add_edge(1, 1, weight=loop_w)
            assert nx.current_flow_betweenness_centrality(
                G_loop, weight="weight"
            ) == pytest.approx(exp_base, abs=1e-7)


def test_cfbc_extreme_and_exact_weights_scale_invariance():
    import warnings
    from decimal import Decimal
    from fractions import Fraction

    G_unit = nx.complete_graph(3)
    exp_u_node = nx.current_flow_betweenness_centrality(G_unit)
    exp_u_edge = edge_current_flow(G_unit)
    exp_u_approx = approximate_cfbc(G_unit, epsilon=0.05, seed=42)

    G_ref = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})])
    exp_node = nx.current_flow_betweenness_centrality(G_ref, weight="w")
    exp_edge = edge_current_flow(G_ref, weight="w")
    exp_approx = approximate_cfbc(G_ref, weight="w", epsilon=0.05, seed=42)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Uniform 1e308, 1e-308, 5e-324 across all 3 solvers
        for w in (1e308, 1e-308, 5e-324):
            G = nx.Graph([(0, 1, {"w": w}), (1, 2, {"w": w}), (2, 0, {"w": w})])
            for solver in ("full", "lu", "cg"):
                assert nx.current_flow_betweenness_centrality(
                    G, weight="w", solver=solver
                ) == pytest.approx(exp_u_node, abs=1e-7)
                got_e = edge_current_flow(G, weight="w", solver=solver)
                for (u, v), val in exp_u_edge.items():
                    assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                        val, abs=1e-7
                    )
                got_a = approximate_cfbc(
                    G, weight="w", solver=solver, epsilon=0.05, seed=42
                )
                assert got_a == pytest.approx(exp_u_approx, abs=1e-6)

        # Non-uniform scaled by extreme floats and exact types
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
                    (2, 0, {"w": 3 * scale}),
                ]
            )
            for solver in ("full", "lu", "cg"):
                assert nx.current_flow_betweenness_centrality(
                    G, weight="w", solver=solver
                ) == pytest.approx(exp_node, abs=1e-7)
                got_e = edge_current_flow(G, weight="w", solver=solver)
                for (u, v), val in exp_edge.items():
                    assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                        val, abs=1e-7
                    )
                got_a = approximate_cfbc(
                    G, weight="w", solver=solver, epsilon=0.05, seed=42
                )
                assert got_a == pytest.approx(exp_approx, abs=1e-6)

        # MultiGraph parallel 1e308 edges matching 1:2:3 ratio
        MG = nx.MultiGraph(
            [
                (0, 1, {"w": 1e308}),
                (1, 2, {"w": 1e308}),
                (1, 2, {"w": 1e308}),
                (2, 0, {"w": 1e308}),
                (2, 0, {"w": 1e308}),
                (2, 0, {"w": 1e308}),
            ]
        )
        for solver in ("full", "lu", "cg"):
            assert nx.current_flow_betweenness_centrality(
                MG, weight="w", solver=solver
            ) == pytest.approx(exp_node, abs=1e-7)
            got_e = edge_current_flow(MG, weight="w", solver=solver)
            for (u, v), val in exp_edge.items():
                assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                    val, abs=1e-7
                )
            got_a = approximate_cfbc(
                MG, weight="w", solver=solver, epsilon=0.05, seed=42
            )
            assert got_a == pytest.approx(exp_approx, abs=1e-6)

        # Mixed-scale (1e150, 1e-150) cycle across all 3 solvers with 0 warnings
        G_mix = nx.Graph(
            [
                (0, 1, {"w": 1e150}),
                (1, 2, {"w": 1e-150}),
                (2, 3, {"w": 1e-150}),
                (3, 0, {"w": 1e-150}),
            ]
        )
        for solver in ("full", "lu", "cg"):
            got_n = nx.current_flow_betweenness_centrality(
                G_mix, weight="w", solver=solver
            )
            assert all(np.isfinite(v) for v in got_n.values())
            got_e = edge_current_flow(G_mix, weight="w", solver=solver)
            assert all(np.isfinite(v) for v in got_e.values())

        # float32 dtype at 1e38 does not overflow
        G_f32 = nx.Graph(
            [(0, 1, {"w": 1e38}), (1, 2, {"w": 1e38}), (2, 0, {"w": 1e38})]
        )
        assert nx.current_flow_betweenness_centrality(
            G_f32, weight="w", dtype=np.float32
        ) == pytest.approx(exp_u_node, abs=1e-5)


def test_cfbc_extreme_decimal_beyond_default_emax_and_strict_context():
    import math
    import warnings
    from decimal import (
        Context,
        Decimal,
        Inexact,
        InvalidOperation,
        Overflow,
        localcontext,
    )

    from networkx.algorithms.centrality.flow_matrix import _weight_to_frexp

    strict = Context(
        prec=10,
        Emax=50,
        Emin=-50,
        traps=[Inexact, Overflow, InvalidOperation],
    )
    # Default context: 1e-1000100 and 1e1000000 exceed default Emax=999999 / Emin=-999999
    for exp_str in ("-1000100", "1000000", "20000"):
        m1, e1 = _weight_to_frexp(Decimal(f"1e{exp_str}"))
        m2, e2 = _weight_to_frexp(Decimal(f"2e{exp_str}"))
        mn, en = _weight_to_frexp(Decimal(f"-1e{exp_str}"))
        assert m1 > 0.0
        assert mn == -m1 and en == e1
        assert math.ldexp(m2, e2 - e1) / m1 == pytest.approx(2.0, rel=1e-12)

    with localcontext(strict):
        assert _weight_to_frexp(Decimal("0")) == (0.0, 0)
        assert _weight_to_frexp(Decimal("-0")) == (0.0, 0)
        for exp_str in ("-1000100", "1000000", "20000"):
            m1, e1 = _weight_to_frexp(Decimal(f"1e{exp_str}"))
            m2, e2 = _weight_to_frexp(Decimal(f"2e{exp_str}"))
            mn, en = _weight_to_frexp(Decimal(f"-1e{exp_str}"))
            assert m1 > 0.0
            assert mn == -m1 and en == e1
            assert math.ldexp(m2, e2 - e1) / m1 == pytest.approx(2.0, rel=1e-12)

    G_ref = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})])
    exp_node = nx.current_flow_betweenness_centrality(G_ref, weight="w")
    exp_edge = edge_current_flow(G_ref, weight="w")
    exp_approx = approximate_cfbc(G_ref, weight="w", epsilon=0.05, seed=42)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for exp_str in ("-1000100", "1000000", "20000"):
            G = nx.Graph(
                [
                    (0, 1, {"w": Decimal(f"1e{exp_str}")}),
                    (1, 2, {"w": Decimal(f"2e{exp_str}")}),
                    (2, 0, {"w": Decimal(f"3e{exp_str}")}),
                ]
            )
            with localcontext(strict):
                for solver in ("full", "lu", "cg"):
                    assert nx.current_flow_betweenness_centrality(
                        G, weight="w", solver=solver
                    ) == pytest.approx(exp_node, abs=1e-7)
                    got_e = edge_current_flow(G, weight="w", solver=solver)
                    for (u, v), val in exp_edge.items():
                        assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                            val, abs=1e-7
                        )
                    assert approximate_cfbc(
                        G, weight="w", solver=solver, epsilon=0.05, seed=42
                    ) == pytest.approx(exp_approx, abs=1e-6)


def test_cfbc_multigraph_exact_cancellation_order_independent():
    import warnings
    from decimal import (
        Context,
        Decimal,
        Inexact,
        InvalidOperation,
        Overflow,
        localcontext,
    )
    from fractions import Fraction

    G_ref = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})])
    exp_node = nx.current_flow_betweenness_centrality(G_ref, weight="w")
    exp_edge = edge_current_flow(G_ref, weight="w")

    G_ref_third = nx.Graph(
        [(0, 1, {"w": 1.0 / 3.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})]
    )
    exp_third = nx.current_flow_betweenness_centrality(G_ref_third, weight="w")

    strict = Context(
        prec=10,
        Emax=50,
        Emin=-50,
        traps=[Inexact, Overflow, InvalidOperation],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Positive net +1 parallel bundles must be order-independent on both bridge & cycle
        pos_bundles = [
            [Decimal("1"), Decimal("1e20000"), Decimal("-1e20000")],
            [Decimal("1e20000"), Decimal("-1e20000"), Decimal("1")],
            [1, 10**400, -(10**400)],
            [10**400, -(10**400), 1],
            [Decimal("1" + "0" * 19999 + "3"), Decimal("-1e20000"), Decimal("-2")],
        ]
        for bundle in pos_bundles:
            # Bridge graph P3: losing the +1 would raise "Graph not connected."
            MG_path = nx.MultiGraph()
            for w in bundle:
                MG_path.add_edge(0, 1, w=w)
            MG_path.add_edge(1, 2, w=1)
            assert nx.current_flow_betweenness_centrality(
                MG_path, weight="w"
            ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_path, weight="w"
                ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)

            # Cycle graph K3 with 1:2:3 weights
            MG_tri = nx.MultiGraph()
            for w in bundle:
                MG_tri.add_edge(0, 1, w=w)
            MG_tri.add_edge(1, 2, w=2)
            MG_tri.add_edge(2, 0, w=3)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_tri, weight="w"
                ) == pytest.approx(exp_node, abs=1e-7)
                got_e = edge_current_flow(MG_tri, weight="w")
                for (u, v), val in exp_edge.items():
                    assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                        val, abs=1e-7
                    )

        # Negative net parallel bundles must raise non-negative error in all orders
        neg_bundles = [
            [Decimal("-1"), Decimal("1e20000"), Decimal("-1e20000")],
            [Decimal("1e20000"), Decimal("-1e20000"), Decimal("-1")],
            [-1, 10**400, -(10**400)],
            [10**400, -(10**400), -1],
            [Decimal("1e20000"), Decimal("-1e20000"), Fraction(-1, 3)],
            [Decimal("1" + "0" * 19999 + "1"), Decimal("-1e20000"), Decimal("-2")],
        ]
        for bundle in neg_bundles:
            MG_neg = nx.MultiGraph()
            for w in bundle:
                MG_neg.add_edge(0, 1, w=w)
            MG_neg.add_edge(1, 2, w=2)
            MG_neg.add_edge(2, 0, w=3)
            with localcontext(strict):
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    nx.current_flow_betweenness_centrality(MG_neg, weight="w")

        # Mixed extreme Decimal cancellation + Fraction(+1/3)
        MG_frac = nx.MultiGraph()
        for w in (Decimal("1e20000"), Decimal("-1e20000"), Fraction(1, 3)):
            MG_frac.add_edge(0, 1, w=w)
        MG_frac.add_edge(1, 2, w=2)
        MG_frac.add_edge(2, 0, w=3)
        with localcontext(strict):
            assert nx.current_flow_betweenness_centrality(
                MG_frac, weight="w"
            ) == pytest.approx(exp_third, abs=1e-7)

        # Exact cancellation on bridge raises Graph not connected
        MG_zero = nx.MultiGraph(
            [
                (0, 1, {"w": Decimal("1e1000000")}),
                (0, 1, {"w": Decimal("-1e1000000")}),
                (1, 2, {"w": Decimal("1")}),
            ]
        )
        with localcontext(strict):
            with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                nx.current_flow_betweenness_centrality(MG_zero, weight="w")

        # Extreme cancellation leaving 1e-1000100 inside strict context
        MG_tiny = nx.MultiGraph(
            [
                (0, 1, {"w": Decimal("1e-1000100")}),
                (0, 1, {"w": Decimal("1e1000000")}),
                (0, 1, {"w": Decimal("-1e1000000")}),
                (1, 2, {"w": Decimal("2e-1000100")}),
                (2, 0, {"w": Decimal("3e-1000100")}),
            ]
        )
        with localcontext(strict):
            assert nx.current_flow_betweenness_centrality(
                MG_tiny, weight="w"
            ) == pytest.approx(exp_node, abs=1e-7)


def test_cfbc_multigraph_float_and_mixed_cancellation():
    import warnings
    from decimal import (
        Context,
        Decimal,
        Inexact,
        InvalidOperation,
        Overflow,
        localcontext,
    )
    from fractions import Fraction

    G_ref = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})])
    exp_node = nx.current_flow_betweenness_centrality(G_ref, weight="w")
    exp_edge = edge_current_flow(G_ref, weight="w")

    G_ref_third = nx.Graph(
        [(0, 1, {"w": 1.0 / 3.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})]
    )
    exp_third = nx.current_flow_betweenness_centrality(G_ref_third, weight="w")

    strict = Context(
        prec=10,
        Emax=50,
        Emin=-50,
        traps=[Inexact, Overflow, InvalidOperation],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Pure-float and mixed float/Decimal net-negative bundles raise non-negative error
        neg_bundles = [
            [1e200, -1e200, -1e-200],
            [-1e-200, 1e200, -1e200],
            [1e308, -1e308, -1e-308],
            [-1e-308, 1e308, -1e308],
            [Decimal("1e20000"), Decimal("-1e20000"), -1.0],
            [-1.0, Decimal("1e20000"), Decimal("-1e20000")],
            [Decimal("1e20000"), Decimal("-1e20000"), -1e-200],
            [Decimal("1e20000"), Decimal("-1e20000"), Fraction(-1e-200)],
        ]
        for bundle in neg_bundles:
            MG_neg = nx.MultiGraph()
            for w in bundle:
                MG_neg.add_edge(0, 1, w=w)
            MG_neg.add_edge(1, 2, w=2.0)
            MG_neg.add_edge(2, 0, w=3.0)
            with localcontext(strict):
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    nx.current_flow_betweenness_centrality(MG_neg, weight="w")

        # Pure-float extreme positive cancellation stays connected & finite on P3 and K3
        for big, tiny in ((1e200, 1e-200), (1e308, 1e-308)):
            for bundle in ([big, -big, tiny], [tiny, big, -big]):
                MG_path = nx.MultiGraph()
                for w in bundle:
                    MG_path.add_edge(0, 1, w=w)
                MG_path.add_edge(1, 2, w=tiny)
                got_p = nx.current_flow_betweenness_centrality(MG_path, weight="w")
                assert all(np.isfinite(v) for v in got_p.values())
                assert got_p == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)

                MG_tri = nx.MultiGraph()
                for w in bundle:
                    MG_tri.add_edge(0, 1, w=w)
                MG_tri.add_edge(1, 2, w=2.0 * tiny)
                MG_tri.add_edge(2, 0, w=3.0 * tiny)
                assert nx.current_flow_betweenness_centrality(
                    MG_tri, weight="w"
                ) == pytest.approx(exp_node, abs=1e-7)
                got_e = edge_current_flow(MG_tri, weight="w")
                for (u, v), val in exp_edge.items():
                    assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                        val, abs=1e-7
                    )

        # Mixed float +1.0 + cancelling Decimal(±1e20000)
        for bundle in (
            [Decimal("1e20000"), Decimal("-1e20000"), 1.0],
            [1.0, Decimal("1e20000"), Decimal("-1e20000")],
        ):
            MG_path = nx.MultiGraph()
            for w in bundle:
                MG_path.add_edge(0, 1, w=w)
            MG_path.add_edge(1, 2, w=1.0)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_path, weight="w"
                ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)

            MG_tri = nx.MultiGraph()
            for w in bundle:
                MG_tri.add_edge(0, 1, w=w)
            MG_tri.add_edge(1, 2, w=2.0)
            MG_tri.add_edge(2, 0, w=3.0)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_tri, weight="w"
                ) == pytest.approx(exp_node, abs=1e-7)

        # Mixed float 1e-200 / Fraction(float(1e-200)) + cancelling Decimal(±1e20000)
        for bundle in (
            [Decimal("1e20000"), Decimal("-1e20000"), 1e-200],
            [1e-200, Decimal("1e20000"), Decimal("-1e20000")],
            [Decimal("1e20000"), Decimal("-1e20000"), Fraction(1e-200)],
            [Fraction(1e-200), Decimal("1e20000"), Decimal("-1e20000")],
        ):
            MG_tri = nx.MultiGraph()
            for w in bundle:
                MG_tri.add_edge(0, 1, w=w)
            MG_tri.add_edge(1, 2, w=2e-200)
            MG_tri.add_edge(2, 0, w=3e-200)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_tri, weight="w"
                ) == pytest.approx(exp_node, abs=1e-7)

        # Mixed Fraction(1, 3) + cancelling Decimal(±1e20000) in both orders
        for bundle in (
            [Decimal("1e20000"), Decimal("-1e20000"), Fraction(1, 3)],
            [Fraction(1, 3), Decimal("1e20000"), Decimal("-1e20000")],
        ):
            MG_tri = nx.MultiGraph()
            for w in bundle:
                MG_tri.add_edge(0, 1, w=w)
            MG_tri.add_edge(1, 2, w=2.0)
            MG_tri.add_edge(2, 0, w=3.0)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_tri, weight="w"
                ) == pytest.approx(exp_third, abs=1e-7)

        # Missing-weight {} edge + cancelling Decimal(±1e20000) keeps default weight 1
        for edge_attrs in (
            [{"w": Decimal("1e20000")}, {"w": Decimal("-1e20000")}, {}],
            [{}, {"w": Decimal("1e20000")}, {"w": Decimal("-1e20000")}],
        ):
            MG_path = nx.MultiGraph()
            for attrs in edge_attrs:
                MG_path.add_edge(0, 1, **attrs)
            MG_path.add_edge(1, 2, w=1.0)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_path, weight="w"
                ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0}, abs=1e-7)

            MG_tri = nx.MultiGraph()
            for attrs in edge_attrs:
                MG_tri.add_edge(0, 1, **attrs)
            MG_tri.add_edge(1, 2, w=2.0)
            MG_tri.add_edge(2, 0, w=3.0)
            with localcontext(strict):
                assert nx.current_flow_betweenness_centrality(
                    MG_tri, weight="w"
                ) == pytest.approx(exp_node, abs=1e-7)


def test_cfbc_multigraph_numpy_int64_uint64_and_wide_float_cancellation():
    import warnings
    from fractions import Fraction

    class _WideFloat:
        """Finite extended-precision scalar exposing as_integer_ratio()."""

        def __init__(self, value):
            self._frac = Fraction(value)

        def as_integer_ratio(self):
            return self._frac.as_integer_ratio()

        def __float__(self):
            return float(self._frac)

    G_ref_p3 = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 1.0})])
    exp_p3_node = nx.current_flow_betweenness_centrality(G_ref_p3, weight="w")
    exp_p3_edge = edge_current_flow(G_ref_p3, weight="w")
    exp_p3_sub = nx.current_flow_betweenness_centrality_subset(
        G_ref_p3, [0], [2], weight="w"
    )
    exp_p3_esub = nx.edge_current_flow_betweenness_centrality_subset(
        G_ref_p3, [0], [2], weight="w"
    )
    exp_p3_close = nx.current_flow_closeness_centrality(G_ref_p3, weight="w")

    G_ref_k3 = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})])
    exp_k3_node = nx.current_flow_betweenness_centrality(G_ref_k3, weight="w")
    exp_k3_close = nx.current_flow_closeness_centrality(G_ref_k3, weight="w")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Positive +1 parallel bundles above 2**53 must stay connected with exact scores
        pos_bundles = [
            [np.int64(2**60 + 1), np.int64(-(2**60))],
            [np.int64(-(2**60)), np.int64(2**60 + 1)],
            [np.uint64(2**63 + 1), -(2**63)],
            [-(2**63), np.uint64(2**63 + 1)],
            [np.int64(-(2**63)), np.uint64(2**63 + 1)],
            [_WideFloat(2**60 + 1), _WideFloat(-(2**60))],
            [_WideFloat(-(2**60)), _WideFloat(2**60 + 1)],
            [_WideFloat(10**400), _WideFloat(-(10**400)), _WideFloat(1)],
        ]
        if np.finfo(np.longdouble).nmant >= 63:
            pos_bundles.append([np.longdouble(2**60 + 1), np.longdouble(-(2**60))])

        for bundle in pos_bundles:
            MG_bridge = nx.MultiGraph()
            for w in bundle:
                MG_bridge.add_edge(0, 1, w=w)
            MG_bridge.add_edge(1, 2, w=np.int64(1))
            assert nx.current_flow_betweenness_centrality(
                MG_bridge, weight="w"
            ) == pytest.approx(exp_p3_node, abs=1e-7)
            got_e = edge_current_flow(MG_bridge, weight="w")
            for (u, v), val in exp_p3_edge.items():
                assert got_e.get((u, v), got_e.get((v, u))) == pytest.approx(
                    val, abs=1e-7
                )
            assert nx.current_flow_betweenness_centrality_subset(
                MG_bridge, [0], [2], weight="w"
            ) == pytest.approx(exp_p3_sub, abs=1e-7)
            got_es = nx.edge_current_flow_betweenness_centrality_subset(
                MG_bridge, [0], [2], weight="w"
            )
            for (u, v), val in exp_p3_esub.items():
                assert got_es.get((u, v), got_es.get((v, u))) == pytest.approx(
                    val, abs=1e-7
                )
            assert nx.current_flow_closeness_centrality(
                MG_bridge, weight="w"
            ) == pytest.approx(exp_p3_close, abs=1e-7)
            got_approx = approximate_cfbc(MG_bridge, weight="w", seed=42)
            assert all(np.isfinite(v) for v in got_approx.values())

            MG_tri = nx.MultiGraph()
            for w in bundle:
                MG_tri.add_edge(0, 1, w=w)
            MG_tri.add_edge(1, 2, w=np.int64(2))
            MG_tri.add_edge(2, 0, w=np.int64(3))
            assert nx.current_flow_betweenness_centrality(
                MG_tri, weight="w"
            ) == pytest.approx(exp_k3_node, abs=1e-7)
            assert nx.current_flow_closeness_centrality(
                MG_tri, weight="w"
            ) == pytest.approx(exp_k3_close, abs=1e-7)

        # Self-loops with np.int64 weights do not disrupt exact bridge cancellation
        MG_selfloop = nx.MultiGraph(
            [
                (0, 1, {"w": np.int64(2**60 + 1)}),
                (0, 1, {"w": np.int64(-(2**60))}),
                (1, 2, {"w": np.int64(1)}),
                (1, 1, {"w": np.int64(2**60)}),
                (1, 1, {"w": np.int64(-(2**60 + 1))}),
            ]
        )
        assert nx.current_flow_betweenness_centrality(
            MG_selfloop, weight="w"
        ) == pytest.approx(exp_p3_node, abs=1e-7)

        # Negative -1 parallel bundles above 2**53 must raise non-negative error
        neg_bundles = [
            [np.int64(2**60), np.int64(-(2**60 + 1))],
            [np.int64(-(2**60 + 1)), np.int64(2**60)],
            [np.uint64(2**63), -(2**63 + 1)],
            [-(2**63 + 1), np.uint64(2**63)],
            [np.int64(-(2**63)), np.uint64(2**63 - 1)],
            [_WideFloat(2**60), _WideFloat(-(2**60 + 1))],
            [_WideFloat(-(2**60 + 1)), _WideFloat(2**60)],
            [_WideFloat(10**400), _WideFloat(-(10**400)), _WideFloat(-1)],
        ]
        if np.finfo(np.longdouble).nmant >= 63:
            neg_bundles.append([np.longdouble(2**60), np.longdouble(-(2**60 + 1))])

        for bundle in neg_bundles:
            MG_neg = nx.MultiGraph()
            for w in bundle:
                MG_neg.add_edge(0, 1, w=w)
            MG_neg.add_edge(1, 2, w=np.int64(2))
            MG_neg.add_edge(2, 0, w=np.int64(3))
            for fn in (
                lambda G: nx.current_flow_betweenness_centrality(G, weight="w"),
                lambda G: edge_current_flow(G, weight="w"),
                lambda G: nx.current_flow_closeness_centrality(G, weight="w"),
            ):
                with pytest.raises(
                    nx.NetworkXError, match="Edge weights must be non-negative"
                ):
                    fn(MG_neg)

        # Exact 0 cancellation on bridge and structurally disconnected graph both raise
        for bundle in (
            [np.int64(2**60 + 1), np.int64(-(2**60 + 1))],
            [np.uint64(2**63 + 1), -(2**63 + 1)],
        ):
            MG_zero = nx.MultiGraph()
            for w in bundle:
                MG_zero.add_edge(0, 1, w=w)
            MG_zero.add_edge(1, 2, w=np.int64(1))
            with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                nx.current_flow_betweenness_centrality(MG_zero, weight="w")

        MG_disc = nx.MultiGraph(
            [
                (0, 1, {"w": np.int64(2**60 + 1)}),
                (0, 1, {"w": np.int64(-(2**60))}),
            ]
        )
        MG_disc.add_node(2)
        with pytest.raises(nx.NetworkXError, match="Graph not connected"):
            nx.current_flow_betweenness_centrality(MG_disc, weight="w")
