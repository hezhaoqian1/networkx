import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import networkx as nx


class TestFlowClosenessCentrality:
    def test_K4(self):
        """Closeness centrality: K4"""
        G = nx.complete_graph(4)
        b = nx.current_flow_closeness_centrality(G)
        b_answer = {0: 2.0 / 3, 1: 2.0 / 3, 2: 2.0 / 3, 3: 2.0 / 3}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P4(self):
        """Closeness centrality: P4"""
        G = nx.path_graph(4)
        b = nx.current_flow_closeness_centrality(G)
        b_answer = {0: 1.0 / 6, 1: 1.0 / 4, 2: 1.0 / 4, 3: 1.0 / 6}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_star(self):
        """Closeness centrality: star"""
        G = nx.Graph()
        nx.add_star(G, ["a", "b", "c", "d"])
        b = nx.current_flow_closeness_centrality(G)
        b_answer = {"a": 1.0 / 3, "b": 0.6 / 3, "c": 0.6 / 3, "d": 0.6 / 3}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_current_flow_closeness_centrality_not_connected(self):
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3])
        with pytest.raises(nx.NetworkXError):
            nx.current_flow_closeness_centrality(G)

    @pytest.mark.parametrize(
        ("G", "answer"),
        [
            (nx.Graph(), {}),
            (nx.empty_graph(1), {0: 1.0}),
            (nx.Graph([(0, 0)]), {0: 1.0}),
            (nx.path_graph(2), {0: 1.0, 1: 1.0}),
        ],
    )
    def test_current_flow_closeness_centrality_small_graphs(self, G, answer):
        b = nx.current_flow_closeness_centrality(G)
        assert b == pytest.approx(answer, abs=1e-7)

    def test_cfc_selfloop_inf_nan_and_none_key(self):
        # P3 with inf/nan weighted self-loops should match loopless P3
        base_p3 = nx.path_graph(3)
        expected_p3 = nx.current_flow_closeness_centrality(base_p3)
        for bad_w in (float("inf"), float("nan")):
            G = nx.path_graph(3)
            G.add_edge(1, 1, weight=bad_w)
            for weight in (None, "weight"):
                for solver in ("full", "lu", "cg"):
                    got = nx.current_flow_closeness_centrality(
                        G, weight=weight, solver=solver
                    )
                    assert got == pytest.approx(expected_p3, abs=1e-7)

        # C4 with None-keyed edge attribute must ignore it when weight=None
        base_c4 = nx.cycle_graph(4)
        expected_c4 = nx.current_flow_closeness_centrality(base_c4, weight=None)
        G_none = nx.cycle_graph(4)
        G_none[0][1][None] = 5.0
        for solver in ("full", "lu", "cg"):
            got = nx.current_flow_closeness_centrality(
                G_none, weight=None, solver=solver
            )
            assert got == pytest.approx(expected_c4, abs=1e-7)

        # MultiGraph parallel weights should match summed simple Graph
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, weight=2.0)
        MG.add_edge(0, 1, weight=3.0)
        MG.add_edge(1, 2, weight=4.0)
        MG.add_edge(2, 0, weight=1.0)
        MG.add_edge(1, 1, weight=float("inf"))
        S_w = nx.Graph(
            [(0, 1, {"weight": 5.0}), (1, 2, {"weight": 4.0}), (2, 0, {"weight": 1.0})]
        )
        S_u = nx.Graph(
            [(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0}), (2, 0, {"weight": 1.0})]
        )
        assert nx.current_flow_closeness_centrality(
            MG, weight="weight"
        ) == pytest.approx(
            nx.current_flow_closeness_centrality(S_w, weight="weight"), abs=1e-7
        )
        assert nx.current_flow_closeness_centrality(MG, weight=None) == pytest.approx(
            nx.current_flow_closeness_centrality(S_u, weight="weight"), abs=1e-7
        )

    def test_cfc_weight_none_passes_genuine_none_to_laplacian(self, monkeypatch):
        orig = nx.laplacian_matrix
        seen_weights = []

        def spy(G, nodelist=None, weight="weight"):
            seen_weights.append(weight)
            return orig(G, nodelist=nodelist, weight=weight)

        monkeypatch.setattr(nx, "laplacian_matrix", spy)

        base = nx.cycle_graph(4)
        expected = nx.current_flow_closeness_centrality(base, weight=None)
        seen_weights.clear()

        G = nx.cycle_graph(4)
        G[0][1]["weight"] = 100.0
        got_w = nx.current_flow_closeness_centrality(G, weight=None)
        assert got_w == pytest.approx(expected, abs=1e-7)
        assert seen_weights == [None]

        seen_weights.clear()
        G[0][1][None] = 100.0
        got = nx.current_flow_closeness_centrality(G, weight=None)
        assert got == pytest.approx(expected, abs=1e-7)
        assert seen_weights == [None]

        seen_weights.clear()
        MG_clean = nx.MultiGraph([(0, 1), (0, 1), (1, 2), (2, 3), (3, 0)])
        expected_mg = nx.current_flow_closeness_centrality(MG_clean, weight=None)
        seen_weights.clear()

        MG = nx.MultiGraph()
        MG.add_edge(0, 1, weight=100.0)
        MG[0][1][0][None] = 100.0
        MG.add_edge(0, 1, weight=50.0)
        MG.add_edge(1, 2, weight=100.0)
        MG.add_edge(2, 3, weight=100.0)
        MG.add_edge(3, 0, weight=100.0)
        got_mg = nx.current_flow_closeness_centrality(MG, weight=None)
        assert got_mg == pytest.approx(expected_mg, abs=1e-7)
        assert seen_weights == [None]

    def test_cfc_zero_and_cancelling_weight_disconnected(self):
        G_zero = nx.Graph([(0, 1, {"weight": 0}), (1, 2, {"weight": 1})])
        G_zero_n2 = nx.Graph([(0, 1, {"weight": 0})])
        MG_cancel = nx.MultiGraph(
            [(0, 1, {"weight": 2}), (0, 1, {"weight": -2}), (1, 2, {"weight": 1})]
        )

        for G in (G_zero, G_zero_n2, MG_cancel):
            for solver in ("full", "lu", "cg"):
                with pytest.raises(nx.NetworkXError, match="Graph not connected"):
                    nx.current_flow_closeness_centrality(
                        G, weight="weight", solver=solver
                    )

        # weight=None ignores zero-weight attributes and stays connected
        assert nx.current_flow_closeness_centrality(
            G_zero, weight=None
        ) == pytest.approx(nx.current_flow_closeness_centrality(nx.path_graph(3)))

        # Zero-weight edge with a positive-weight bypass stays connected
        G_bypass = nx.Graph(
            [
                (0, 1, {"weight": 0}),
                (0, 2, {"weight": 1}),
                (2, 1, {"weight": 1}),
            ]
        )
        G_ref = nx.Graph([(0, 2, {"weight": 1}), (2, 1, {"weight": 1})])
        expected = nx.current_flow_closeness_centrality(G_ref, weight="weight")
        for solver in ("full", "lu", "cg"):
            got = nx.current_flow_closeness_centrality(
                G_bypass, weight="weight", solver=solver
            )
            assert got == pytest.approx(expected, abs=1e-7)

        # N == 1 graphs with weight="weight" still return {0: 1.0}
        assert nx.current_flow_closeness_centrality(
            nx.empty_graph(1), weight="weight"
        ) == {0: 1.0}
        assert nx.current_flow_closeness_centrality(
            nx.Graph([(0, 0, {"weight": 0})]), weight="weight"
        ) == {0: 1.0}

    def test_cfc_invalid_and_negative_weights(self):
        import warnings
        from decimal import Decimal

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            for bad_w in (
                float("nan"),
                float("inf"),
                float("-inf"),
                None,
                "bad",
                Decimal("sNaN"),
            ):
                for G in [
                    nx.Graph([(0, 1, {"weight": bad_w}), (1, 2, {"weight": 1.0})]),
                    nx.Graph(
                        [
                            (0, 1, {"weight": 1.0}),
                            (1, 2, {"weight": 1.0}),
                            (0, 2, {"weight": bad_w}),
                        ]
                    ),
                    nx.Graph([(0, 1, {"weight": bad_w})]),
                ]:
                    for solver in ("full", "lu", "cg"):
                        with pytest.raises(
                            nx.NetworkXError,
                            match="Edge weights must be finite numbers",
                        ):
                            nx.current_flow_closeness_centrality(
                                G, weight="weight", solver=solver
                            )

            MG_inf_cancel = nx.MultiGraph(
                [
                    (0, 1, {"weight": float("inf")}),
                    (0, 1, {"weight": float("-inf")}),
                    (1, 2, {"weight": 1.0}),
                ]
            )
            with pytest.raises(
                nx.NetworkXError, match="Edge weights must be finite numbers"
            ):
                nx.current_flow_closeness_centrality(MG_inf_cancel, weight="weight")

            MG_overflow = nx.MultiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": 1.0}),
                ]
            )
            for solver in ("full", "lu", "cg"):
                assert nx.current_flow_closeness_centrality(
                    MG_overflow, weight="weight", solver=solver
                ) == pytest.approx({0: 1.0, 1: 1.0, 2: 0.5}, rel=1e-7, abs=1e-7)

            for G in [
                nx.Graph([(0, 1, {"weight": -1.0}), (1, 2, {"weight": 1.0})]),
                nx.Graph(
                    [
                        (0, 1, {"weight": 1.0}),
                        (1, 2, {"weight": 1.0}),
                        (0, 2, {"weight": -0.5}),
                    ]
                ),
                nx.Graph([(0, 1, {"weight": -1.0})]),
                nx.MultiGraph(
                    [
                        (0, 1, {"weight": 1.0}),
                        (0, 1, {"weight": -3.0}),
                        (1, 2, {"weight": 1.0}),
                    ]
                ),
            ]:
                for solver in ("full", "lu", "cg"):
                    with pytest.raises(
                        nx.NetworkXError, match="Edge weights must be non-negative"
                    ):
                        nx.current_flow_closeness_centrality(
                            G, weight="weight", solver=solver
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
                [
                    (0, 1, {"weight": 3.0}),
                    (1, 2, {"weight": 1.0}),
                    (0, 2, {"weight": 1.0}),
                ]
            )
            assert nx.current_flow_closeness_centrality(
                MG_net_pos, weight="weight"
            ) == pytest.approx(
                nx.current_flow_closeness_centrality(S_ref, weight="weight"), abs=1e-7
            )

            # Self-loops with None, negative, and sNaN weights remain ignored
            base = nx.path_graph(3)
            exp_base = nx.current_flow_closeness_centrality(base, weight="weight")
            for loop_w in (None, -5.0, Decimal("sNaN")):
                G_loop = nx.path_graph(3)
                G_loop.add_edge(1, 1, weight=loop_w)
                assert nx.current_flow_closeness_centrality(
                    G_loop, weight="weight"
                ) == pytest.approx(exp_base, abs=1e-7)

    def test_cfc_extreme_and_exact_weights_homogeneity(self):
        import math
        import warnings
        from decimal import Decimal
        from fractions import Fraction

        G_k3 = nx.complete_graph(3)
        exp_k3 = nx.current_flow_closeness_centrality(G_k3)  # {0: 0.75, ...}

        G_ref = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})])
        exp_ref = nx.current_flow_closeness_centrality(G_ref, weight="w")

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Uniform 1e308 and 1e-308: strict degree +1 homogeneity, finite results
            for scale in (1e308, 1e-308):
                G = nx.Graph(
                    [(0, 1, {"w": scale}), (1, 2, {"w": scale}), (2, 0, {"w": scale})]
                )
                expected = {u: v * scale for u, v in exp_k3.items()}
                for solver in ("full", "lu", "cg"):
                    got = nx.current_flow_closeness_centrality(
                        G, weight="w", solver=solver
                    )
                    assert got == pytest.approx(expected, rel=1e-7, abs=0.0)

            # Non-uniform (1, 2, 3) * scale at 1e307 and 1e-307
            for scale in (1e307, 1e-307):
                G = nx.Graph(
                    [
                        (0, 1, {"w": 1.0 * scale}),
                        (1, 2, {"w": 2.0 * scale}),
                        (2, 0, {"w": 3.0 * scale}),
                    ]
                )
                expected = {u: v * scale for u, v in exp_ref.items()}
                for solver in ("full", "lu", "cg"):
                    got = nx.current_flow_closeness_centrality(
                        G, weight="w", solver=solver
                    )
                    assert got == pytest.approx(expected, rel=1e-7, abs=0.0)

            # MultiGraph parallel 5e307 + 5e307 == 1e308 on K3
            MG = nx.MultiGraph(
                [
                    (0, 1, {"w": 5e307}),
                    (0, 1, {"w": 5e307}),
                    (1, 2, {"w": 5e307}),
                    (1, 2, {"w": 5e307}),
                    (2, 0, {"w": 5e307}),
                    (2, 0, {"w": 5e307}),
                ]
            )
            expected_1e308 = {u: v * 1e308 for u, v in exp_k3.items()}
            for solver in ("full", "lu", "cg"):
                assert nx.current_flow_closeness_centrality(
                    MG, weight="w", solver=solver
                ) == pytest.approx(expected_1e308, rel=1e-7, abs=0.0)

            # Exact Decimal / Fraction normal scale
            for w in (Decimal("1.5"), Fraction(3, 2)):
                G = nx.Graph([(0, 1, {"w": w}), (1, 2, {"w": w}), (2, 0, {"w": w})])
                assert nx.current_flow_closeness_centrality(
                    G, weight="w"
                ) == pytest.approx({u: v * 1.5 for u, v in exp_k3.items()}, rel=1e-7)

            # True mathematical closeness > DBL_MAX returns float('inf') cleanly
            for huge_w in (10**400, Decimal("1e400"), Fraction(10**400, 1)):
                G_huge = nx.Graph([(0, 1, {"w": huge_w})])
                for solver in ("full", "lu", "cg"):
                    got = nx.current_flow_closeness_centrality(
                        G_huge, weight="w", solver=solver
                    )
                    assert got == {0: float("inf"), 1: float("inf")}

            MG_2e308 = nx.MultiGraph([(0, 1, {"w": 1e308}), (0, 1, {"w": 1e308})])
            assert nx.current_flow_closeness_centrality(MG_2e308, weight="w") == {
                0: float("inf"),
                1: float("inf"),
            }

            # True mathematical closeness < 5e-324 underflows cleanly to 0.0
            for tiny_w in (Decimal("1e-400"), Fraction(1, 10**400)):
                G_tiny = nx.Graph([(0, 1, {"w": tiny_w})])
                for solver in ("full", "lu", "cg"):
                    got = nx.current_flow_closeness_centrality(
                        G_tiny, weight="w", solver=solver
                    )
                    assert got == {0: 0.0, 1: 0.0}
                    assert all(math.isfinite(v) for v in got.values())

    def test_cfc_extreme_decimal_strict_context_and_exact_cancellation(self):
        import warnings
        from decimal import (
            Context,
            Decimal,
            Inexact,
            InvalidOperation,
            Overflow,
            localcontext,
        )

        G_ref = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 2.0}), (2, 0, {"w": 3.0})])
        exp_ref = nx.current_flow_closeness_centrality(G_ref, weight="w")

        strict = Context(
            prec=10,
            Emax=50,
            Emin=-50,
            traps=[Inexact, Overflow, InvalidOperation],
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Extreme Decimals beyond default Emax/Emin inside strict caller context
            G_huge = nx.Graph([(0, 1, {"w": Decimal("1e1000000")})])
            G_tiny = nx.Graph([(0, 1, {"w": Decimal("1e-1000100")})])
            with localcontext(strict):
                assert nx.current_flow_closeness_centrality(G_huge, weight="w") == {
                    0: float("inf"),
                    1: float("inf"),
                }
                assert nx.current_flow_closeness_centrality(G_tiny, weight="w") == {
                    0: 0.0,
                    1: 0.0,
                }

            # Order-independent multigraph exact cancellation
            for bundle in (
                [Decimal("1"), Decimal("1e20000"), Decimal("-1e20000")],
                [Decimal("1e20000"), Decimal("-1e20000"), Decimal("1")],
                [1, 10**400, -(10**400)],
                [10**400, -(10**400), 1],
            ):
                MG = nx.MultiGraph()
                for w in bundle:
                    MG.add_edge(0, 1, w=w)
                MG.add_edge(1, 2, w=2)
                MG.add_edge(2, 0, w=3)
                with localcontext(strict):
                    assert nx.current_flow_closeness_centrality(
                        MG, weight="w"
                    ) == pytest.approx(exp_ref, rel=1e-7, abs=1e-7)

            for bundle in (
                [Decimal("-1"), Decimal("1e20000"), Decimal("-1e20000")],
                [10**400, -(10**400), -1],
            ):
                MG_neg = nx.MultiGraph()
                for w in bundle:
                    MG_neg.add_edge(0, 1, w=w)
                MG_neg.add_edge(1, 2, w=2)
                MG_neg.add_edge(2, 0, w=3)
                with localcontext(strict):
                    with pytest.raises(
                        nx.NetworkXError, match="Edge weights must be non-negative"
                    ):
                        nx.current_flow_closeness_centrality(MG_neg, weight="w")


class TestWeightedFlowClosenessCentrality:
    pass
