import math

import pytest

pytest.importorskip("scipy")

import networkx as nx
from networkx.algorithms.bipartite import spectral_bipartivity as sb

# Examples from Figure 1
# E. Estrada and J. A. Rodríguez-Velázquez, "Spectral measures of
# bipartivity in complex networks", PhysRev E 72, 046105 (2005)


class TestSpectralBipartivity:
    def test_star_like(self):
        # star-like

        G = nx.star_graph(2)
        G.add_edge(1, 2)
        assert sb(G) == pytest.approx(0.843, abs=1e-3)

        G = nx.star_graph(3)
        G.add_edge(1, 2)
        assert sb(G) == pytest.approx(0.871, abs=1e-3)

        G = nx.star_graph(4)
        G.add_edge(1, 2)
        assert sb(G) == pytest.approx(0.890, abs=1e-3)

    def test_k23_like(self):
        # K2,3-like
        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(0, 1)
        assert sb(G) == pytest.approx(0.769, abs=1e-3)

        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(2, 4)
        assert sb(G) == pytest.approx(0.829, abs=1e-3)

        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(2, 4)
        G.add_edge(3, 4)
        assert sb(G) == pytest.approx(0.731, abs=1e-3)

        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(0, 1)
        G.add_edge(2, 4)
        assert sb(G) == pytest.approx(0.692, abs=1e-3)

        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(2, 4)
        G.add_edge(3, 4)
        G.add_edge(0, 1)
        assert sb(G) == pytest.approx(0.645, abs=1e-3)

        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(2, 4)
        G.add_edge(3, 4)
        G.add_edge(2, 3)
        assert sb(G) == pytest.approx(0.645, abs=1e-3)

        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(2, 4)
        G.add_edge(3, 4)
        G.add_edge(2, 3)
        G.add_edge(0, 1)
        assert sb(G) == pytest.approx(0.597, abs=1e-3)

    def test_single_nodes(self):
        # single nodes
        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(2, 4)
        sbn = sb(G, nodes=[1, 2])
        assert sbn[1] == pytest.approx(0.85, abs=1e-2)
        assert sbn[2] == pytest.approx(0.77, abs=1e-2)

        G = nx.complete_bipartite_graph(2, 3)
        G.add_edge(0, 1)
        sbn = sb(G, nodes=[1, 2])
        assert sbn[1] == pytest.approx(0.73, abs=1e-2)
        assert sbn[2] == pytest.approx(0.82, abs=1e-2)

    def test_large_weights_no_overflow(self):
        for w in (1000.0, 1e308):
            G = nx.Graph([(0, 1, {"weight": w})])
            assert sb(G) == 1.0
            assert sb(G, nodes=[0, 1]) == {0: 1.0, 1: 1.0}

            K23 = nx.complete_bipartite_graph(2, 3)
            for u, v in K23.edges():
                K23[u][v]["weight"] = w
            assert sb(K23) == 1.0
            assert sb(K23, nodes=(n for n in [0, 2])) == {0: 1.0, 2: 1.0}

            K3 = nx.complete_graph(3)
            for u, v in K3.edges():
                K3[u][v]["weight"] = w
            assert sb(K3) == pytest.approx(0.5)
            assert sb(K3, nodes=[0, 1, 2]) == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})

    def test_disconnected_mixed_scale_nodes(self):
        G = nx.Graph(
            [
                (0, 2, {"weight": 1000.0}),
                (1, 3, {"weight": 1.0}),
                (3, 4, {"weight": 1.0}),
                (4, 1, {"weight": 1.0}),
            ]
        )
        k3_val = sb(nx.complete_graph(3))
        assert sb(G, nodes=[1, 3, 4]) == pytest.approx(
            {1: k3_val, 3: k3_val, 4: k3_val}
        )
        assert sb(G, nodes=[0, 2]) == {0: 1.0, 2: 1.0}
        assert sb(G) == 1.0

    def test_empty_and_zero_weight_graphs(self):
        assert math.isnan(sb(nx.Graph()))
        assert sb(nx.Graph(), nodes=[]) == {}
        with pytest.raises(KeyError):
            sb(nx.Graph(), nodes=[0])

        assert sb(nx.empty_graph(3)) == 1.0
        assert sb(nx.empty_graph(3), nodes=[0, 2]) == {0: 1.0, 2: 1.0}

        G = nx.Graph([(0, 1, {"weight": 0.0})])
        assert sb(G) == 1.0
        assert sb(G, nodes=[0, 1]) == {0: 1.0, 1: 1.0}

    def test_weight_none_ignores_none_attr(self):
        K3 = nx.complete_graph(3)
        expected = sb(K3, weight=None)

        G = nx.complete_graph(3)
        G[0][1][None] = 0
        assert sb(G, weight=None) == pytest.approx(expected)

        G_str = nx.Graph([(0, 1, {None: "abc"})])
        assert sb(G_str, weight=None) == 1.0

        M_clean = nx.MultiGraph([(0, 1), (0, 1), (1, 2), (2, 0)])
        M_dirty = nx.MultiGraph([(0, 1, {None: "abc"}), (0, 1), (1, 2), (2, 0)])
        assert sb(M_dirty, weight=None) == pytest.approx(sb(M_clean, weight=None))

    def test_directed_graph_preserved(self):
        D = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        expected = sb(D)
        assert expected == pytest.approx(0.8573107005953784)

        D_none = nx.DiGraph([(0, 1, {None: "abc"}), (1, 2), (2, 0)])
        assert sb(D_none, weight=None) == pytest.approx(expected)

    def test_weak_bridge_subnormal_weight(self):
        # Node 3 on bipartite edge (3, 4) weakly coupled by 1e-155 to triangle
        # (0, 1, 2) of weight 1000.0 yields subnormal s_pos (~1e-317) while
        # s_neg ~ 0.5, which overflows s_neg / s_pos in linear space.
        vals = {}
        for w2 in (1000.0, 1200.0, 1270.0, 1275.0):
            G = nx.Graph(
                [
                    (0, 1, {"weight": 1000.0}),
                    (1, 2, {"weight": 1000.0}),
                    (2, 0, {"weight": 1000.0}),
                    (3, 4, {"weight": w2}),
                    (0, 3, {"weight": 1e-155}),
                ]
            )
            vals[w2] = sb(G, nodes=[3])[3]

        # Exact 500-digit values are 0.5 for W2=1000.0 and W2=1200.0.
        assert vals[1000.0] == pytest.approx(0.5, rel=1e-12, abs=0)
        assert vals[1200.0] == pytest.approx(0.5, rel=1e-12, abs=0)

        # For W2=1270.0 and W2=1275.0, the ~1e-159 eigenvector component is far
        # below eps_mach and LAPACK implementations (or permuted node orders)
        # may either produce intermediate values or deflate the bridge to 0.0
        # (sb == 1.0); both must stay finite within [0.5, 1.0] rather than inf.
        for w2 in (1270.0, 1275.0):
            assert math.isfinite(vals[w2]) and 0.5 <= vals[w2] <= 1.0
        assert vals[1270.0] <= vals[1275.0]

    def test_bipartivity_from_spectrum_subnormal_log_space(self):
        import numpy as np

        from networkx.algorithms.bipartite.spectral import _bipartivity_from_spectrum

        p_sub = 3.3333334435542634e-317
        # delta < 0 with subnormal s_pos: exact finite values (no inf * 0 = nan or inf)
        assert _bipartivity_from_spectrum(
            np.array([-1000.0, 1000.0, 2000.0]),
            np.array([0.5, 0.5, p_sub]),
            1.0,
        ) == pytest.approx(0.5, rel=1e-12, abs=0)

        for w2 in (1270.0, 1275.0):
            s_pos = p_sub + 0.5 * math.exp(w2 - 2000.0)
            expected = 0.5 * (
                1.0 + math.exp(math.log(0.5) - math.log(s_pos) + (w2 - 2000.0))
            )
            got = _bipartivity_from_spectrum(
                np.array([-w2, w2, 2000.0]),
                np.array([0.5, 0.5, p_sub]),
                1.0,
            )
            assert got == pytest.approx(expected, rel=1e-12, abs=0)

        # delta <= 0 where log_s dominates and overflows to inf cleanly
        assert math.isinf(
            _bipartivity_from_spectrum(
                np.array([-1999.0, 2000.0]),
                np.array([0.5, p_sub]),
                1.0,
            )
        )
        assert math.isinf(
            _bipartivity_from_spectrum(
                np.array([-2000.0, 2000.0]),
                np.array([0.5, p_sub]),
                1.0,
            )
        )
        # scale > 1.0 guards prevent delta * scale overflow in both signs
        assert (
            _bipartivity_from_spectrum(
                np.array([-1.0, 2.0]),
                np.array([0.5, p_sub]),
                1e305,
            )
            == 0.5
        )
        assert math.isinf(
            _bipartivity_from_spectrum(
                np.array([-2.0, 1.0]),
                np.array([0.5, 0.5]),
                1e305,
            )
        )

    def test_directed_large_weights_no_overflow(self):
        # Bipartite non-symmetric DiGraph and MultiDiGraph
        for w1, w2 in ((1000.0, 600.0), (1e308, 1e307)):
            D_bip = nx.DiGraph([(0, 1, {"weight": w1}), (1, 0, {"weight": w2})])
            assert sb(D_bip) == 1.0
            assert sb(D_bip, nodes=[0, 1]) == {0: 1.0, 1: 1.0}
            assert sb(D_bip, nodes=(n for n in [0, 1])) == {0: 1.0, 1: 1.0}

            MD_bip = nx.MultiDiGraph(
                [
                    (0, 1, {"weight": w1}),
                    (0, 1, {"weight": w2}),
                    (1, 0, {"weight": w2}),
                ]
            )
            assert sb(MD_bip) == 1.0
            assert sb(MD_bip, nodes=[0, 1]) == {0: 1.0, 1: 1.0}

        # DAGs with extreme positive and negative weights
        DAG = nx.DiGraph([(0, 1, {"weight": 1e200}), (1, 2, {"weight": -1e200})])
        assert sb(DAG) == 1.0
        assert sb(DAG, nodes=[0, 1, 2]) == {0: 1.0, 1: 1.0, 2: 1.0}

        MDAG = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e200}),
            ]
        )
        assert sb(MDAG) == 1.0
        assert sb(MDAG, nodes=[0, 1, 2]) == {0: 1.0, 1: 1.0, 2: 1.0}

        # Directed 3-cycles across scales
        for w in (1000.0, 1e6, 1e50, 1e308):
            C3 = nx.DiGraph(
                [
                    (0, 1, {"weight": w}),
                    (1, 2, {"weight": w}),
                    (2, 0, {"weight": w}),
                ]
            )
            assert sb(C3) == pytest.approx(0.5)
            assert sb(C3, nodes=[0, 1, 2]) == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})

        # 1-node self-loop SCCs (positive and negative, attached to DAG edge)
        for w in (1000.0, 1e308):
            D_sl = nx.DiGraph([(0, 0, {"weight": w}), (0, 1, {"weight": 1e200})])
            assert sb(D_sl) == pytest.approx(0.5)
            assert sb(D_sl, nodes=[0, 1]) == pytest.approx({0: 0.5, 1: 1.0})

        D_sl_mod = nx.DiGraph([(0, 0, {"weight": 2.0}), (0, 1, {"weight": 1000.0})])
        assert sb(D_sl_mod, nodes=[0, 1]) == pytest.approx(
            {0: 0.5 * (1.0 + math.exp(-4.0)), 1: 1.0}
        )

        D_sl_neg_mod = nx.DiGraph([(0, 0, {"weight": -2.0}), (0, 1, {"weight": 10.0})])
        assert sb(D_sl_neg_mod, nodes=[0, 1]) == pytest.approx(
            {0: 0.5 * (1.0 + math.exp(4.0)), 1: 1.0}
        )

        for w in (-1000.0, -1e308):
            D_sl_neg = nx.DiGraph([(0, 0, {"weight": w}), (0, 1, {"weight": 1.0})])
            res_nodes = sb(D_sl_neg, nodes=[0, 1])
            assert math.isinf(res_nodes[0]) and res_nodes[0] > 0
            assert res_nodes[1] == 1.0
            res_all = sb(D_sl_neg)
            assert math.isinf(res_all) and res_all > 0

    def test_directed_scc_invariance_signed_and_views(self):
        # Cross-SCC DAG edge of weight 1e200 does not affect SCC diagonals
        C3_ref = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        c3_val = sb(C3_ref)

        D = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
                (0, 3, {"weight": 1e200}),
                (3, 4, {"weight": 1000.0}),
                (4, 3, {"weight": 600.0}),
            ]
        )
        assert sb(D, nodes=[0, 1, 2]) == pytest.approx(
            {0: c3_val, 1: c3_val, 2: c3_val}
        )
        assert sb(D, nodes=[3, 4]) == {3: 1.0, 4: 1.0}
        assert sb(D) == pytest.approx(1.0)

        # subgraph_view on directed graph
        D_view = nx.subgraph_view(D, filter_node=lambda n: n in {0, 1, 2, 3})
        assert sb(D_view, nodes=[0, 3]) == pytest.approx({0: c3_val, 3: 1.0})

        # Equal spectral radius mixed SCCs at 1e308 -> analytical limit 0.75
        D_mix = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 0, {"weight": 1e308}),
                (2, 3, {"weight": 1e308}),
                (3, 4, {"weight": 1e308}),
                (4, 2, {"weight": 1e308}),
            ]
        )
        assert sb(D_mix) == pytest.approx(0.75)
        assert sb(D_mix, nodes=[0, 2]) == pytest.approx({0: 1.0, 2: 0.5})

        # Signed directed 3-cycle where exp(A) diagonal is negative (w = -5.0)
        w = -5.0
        C3_neg = nx.DiGraph(
            [(0, 1, {"weight": w}), (1, 2, {"weight": w}), (2, 0, {"weight": w})]
        )
        ep_exact = (
            math.exp(w)
            + 2.0 * math.exp(-w / 2.0) * math.cos(math.sqrt(3) * abs(w) / 2.0)
        ) / 3.0
        em_exact = (
            math.exp(-w)
            + 2.0 * math.exp(w / 2.0) * math.cos(math.sqrt(3) * abs(w) / 2.0)
        ) / 3.0
        expected_neg = 0.5 * (1.0 + em_exact / ep_exact)
        assert sb(C3_neg) == pytest.approx(expected_neg, rel=1e-12)
        assert sb(C3_neg, nodes=[0, 1]) == pytest.approx(
            {0: expected_neg, 1: expected_neg}, rel=1e-12
        )

        # Large negative directed 3-cycle must match exact shifted value without warning
        C3_neg_big = nx.DiGraph(
            [
                (0, 1, {"weight": -1000.0}),
                (1, 2, {"weight": -1000.0}),
                (2, 0, {"weight": -1000.0}),
            ]
        )
        expected_neg_big = 0.5 * (
            1.0 + math.exp(500.0) / (2.0 * math.cos(500.0 * math.sqrt(3.0)))
        )
        assert sb(C3_neg_big) == pytest.approx(expected_neg_big, rel=1e-11)

        C3_neg_inf = nx.DiGraph(
            [
                (0, 1, {"weight": -2000.0}),
                (1, 2, {"weight": -2000.0}),
                (2, 0, {"weight": -2000.0}),
            ]
        )
        assert math.isinf(sb(C3_neg_inf))

        # Empty nodes and missing node KeyError on DiGraph
        assert sb(D, nodes=[]) == {}
        with pytest.raises(KeyError):
            sb(D, nodes=[999])

    def test_extreme_exact_weights_multigraph_int_decimal_fraction(self):
        import decimal
        from decimal import Decimal
        from fractions import Fraction

        # MultiGraph 1e308 + 1e308 (finite sum overflows float64)
        MG_bip = nx.MultiGraph([(0, 1, {"weight": 1e308}), (0, 1, {"weight": 1e308})])
        assert sb(MG_bip) == 1.0
        assert sb(MG_bip, nodes=[0, 1]) == {0: 1.0, 1: 1.0}

        MG_k3 = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (2, 0, {"weight": 1e308}),
            ]
        )
        assert sb(MG_k3) == pytest.approx(0.5)
        assert sb(MG_k3, nodes=[0, 2]) == pytest.approx({0: 0.5, 2: 0.5})

        # MultiDiGraph 1e308 + 1e308 on directed 3-cycle
        MD_c3 = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (2, 0, {"weight": 1e308}),
            ]
        )
        assert sb(MD_c3) == pytest.approx(0.5)
        assert sb(MD_c3, nodes=[0, 1, 2]) == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})

        # Huge exact weights: int 10**400, Decimal("1e400"), Fraction(10**400, 1)
        for wt in (10**400, Decimal("1e400"), Fraction(10**400, 1)):
            G_bip = nx.Graph([(0, 1, {"weight": wt})])
            assert sb(G_bip) == 1.0
            assert sb(G_bip, nodes=[0, 1]) == {0: 1.0, 1: 1.0}

            G_k3 = nx.Graph(
                [
                    (0, 1, {"weight": wt}),
                    (1, 2, {"weight": wt}),
                    (2, 0, {"weight": wt}),
                ]
            )
            assert sb(G_k3) == pytest.approx(0.5)
            assert sb(G_k3, nodes=[0, 1]) == pytest.approx({0: 0.5, 1: 0.5})

            D_c3 = nx.DiGraph(
                [
                    (0, 1, {"weight": wt}),
                    (1, 2, {"weight": wt}),
                    (2, 0, {"weight": wt}),
                ]
            )
            assert sb(D_c3) == pytest.approx(0.5)
            assert sb(D_c3, nodes=[0, 2]) == pytest.approx({0: 0.5, 2: 0.5})

        # Disconnected mixed scale: 10**400 bipartite edge + unit K3
        k3_val = sb(nx.complete_graph(3))
        G_disc = nx.Graph(
            [
                (0, 1, {"weight": 10**400}),
                (2, 3, {"weight": 1}),
                (3, 4, {"weight": 1}),
                (4, 2, {"weight": 1}),
            ]
        )
        assert sb(G_disc) == 1.0
        assert sb(G_disc, nodes=[0, 1]) == {0: 1.0, 1: 1.0}
        assert sb(G_disc, nodes=[2, 3, 4]) == pytest.approx(
            {2: k3_val, 3: k3_val, 4: k3_val}
        )

        # Cancelling extreme parallel weights in MultiGraph recover exact unit K3
        MG_cancel_int = nx.MultiGraph(
            [
                (0, 1, {"weight": 10**400}),
                (0, 1, {"weight": -(10**400)}),
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 1}),
            ]
        )
        assert sb(MG_cancel_int) == pytest.approx(k3_val)

        MG_cancel_flt = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": -1e308}),
                (0, 1, {"weight": -1e308}),
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        assert sb(MG_cancel_flt) == pytest.approx(k3_val)

        # Strict Decimal traps enabled must not break Decimal("1e400") or MultiGraph sums
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.Inexact] = True
            ctx.traps[decimal.Rounded] = True
            ctx.traps[decimal.Overflow] = True
            ctx.traps[decimal.Underflow] = True
            G_dec = nx.Graph(
                [
                    (0, 1, {"weight": Decimal("1e400")}),
                    (1, 2, {"weight": Decimal("1e400")}),
                    (2, 0, {"weight": Decimal("1e400")}),
                ]
            )
            assert sb(G_dec) == pytest.approx(0.5)
            MG_dec = nx.MultiGraph(
                [
                    (0, 1, {"weight": Decimal("1e400")}),
                    (0, 1, {"weight": Decimal("1.0")}),
                ]
            )
            assert sb(MG_dec) == 1.0

        # Asymmetric extreme cycles balanced by exact power-of-2 similarity
        c3_val = sb(nx.DiGraph([(0, 1), (1, 2), (2, 0)]))
        D_bal = nx.DiGraph(
            [
                (0, 1, {"weight": 1e200}),
                (1, 2, {"weight": 1e-200}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        assert sb(D_bal) == pytest.approx(c3_val, rel=1e-12)
        assert sb(D_bal, nodes=[0, 1, 2]) == pytest.approx(
            {0: c3_val, 1: c3_val, 2: c3_val}, rel=1e-12
        )

        D_asym = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        assert sb(D_asym) == pytest.approx(0.5)
        assert sb(D_asym, nodes=[0, 1, 2]) == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})

        # Signed bipartite non-symmetric SCC (standalone and mixed with 3-cycle)
        D_sbip = nx.DiGraph([(0, 1, {"weight": 1000.0}), (1, 0, {"weight": -1000.0})])
        assert sb(D_sbip) == 1.0
        assert sb(D_sbip, nodes=[0, 1]) == {0: 1.0, 1: 1.0}

        # Truly non-finite weights remain NaN (not silently turned into finite)
        for bad_w in (float("inf"), float("nan"), Decimal("Infinity")):
            G_bad = nx.Graph([(0, 1, {"weight": bad_w})])
            assert math.isnan(sb(G_bad))

    def test_nearly_bipartite_large_scale_no_false_half(self):
        # At W=1e30, chord perturbations are far below LAPACK eigvals noise;
        # mu_pos - mu_neg rounding error must not trigger a false 0.5.
        W = 1e30
        for chord in (1e-5, 1.0):
            D = nx.DiGraph(
                [
                    (0, 1, {"weight": W}),
                    (1, 2, {"weight": 1.3 * W}),
                    (2, 3, {"weight": 0.7 * W}),
                    (3, 0, {"weight": 1.1 * W}),
                    (0, 2, {"weight": chord}),
                ]
            )
            assert math.isnan(sb(D))
            assert math.isnan(sb(D, nodes=[0])[0])

        # At moderate scale W=2e6 with well-conditioned spectrum, recover exact value.
        W_mod = 2e6
        D_mod = nx.DiGraph(
            [
                (0, 1, {"weight": W_mod}),
                (1, 2, {"weight": 1.3 * W_mod}),
                (2, 3, {"weight": 0.7 * W_mod}),
                (3, 0, {"weight": 1.1 * W_mod}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        expected_mod = 0.5 * (1.0 + math.exp(-0.77 / (2.0 * math.sqrt(1.001))))
        assert sb(D_mod) == pytest.approx(expected_mod, rel=1e-6)

        # Near-Jordan 3x chained 2-cycles with tiny feedback at 1e30 must not fake 1.0/0.5.
        D_jord = nx.DiGraph(
            [
                (0, 1, {"weight": W}),
                (1, 0, {"weight": W}),
                (1, 2, {"weight": W}),
                (2, 3, {"weight": W}),
                (3, 2, {"weight": W}),
                (3, 4, {"weight": W}),
                (4, 5, {"weight": W}),
                (5, 4, {"weight": W}),
                (5, 0, {"weight": 1e-100}),
                (6, 7, {"weight": W}),
                (7, 8, {"weight": W}),
                (8, 6, {"weight": W}),
            ]
        )
        assert math.isnan(sb(D_jord))

    def test_signed_bipartite_scc_large_scale_no_fabrication(self):
        # Signed skew-symmetric bipartite SCCs at 1e7 must match exact oscillatory
        # trace (not a fabricated Perron term); unresolved scales/non-skew must return NaN.
        c3_ep = math.exp(1.0) + 2.0 * math.exp(-0.5) * math.cos(math.sqrt(3.0) / 2.0)
        c3_em = math.exp(-1.0) + 2.0 * math.exp(0.5) * math.cos(math.sqrt(3.0) / 2.0)

        D1 = nx.DiGraph(
            [
                (0, 1, {"weight": 1e7}),
                (1, 0, {"weight": -1e7}),
                (2, 3, {"weight": 1.0}),
                (3, 4, {"weight": 1.0}),
                (4, 2, {"weight": 1.0}),
            ]
        )
        t1 = 2.0 * math.cos(1e7)
        expected_d1 = 0.5 * (1.0 + (t1 + c3_em) / (t1 + c3_ep))
        assert sb(D1) == pytest.approx(expected_d1, rel=1e-7)

        w = (2 * round(1e7 / (2 * math.pi)) + 1) * math.pi
        D2 = nx.DiGraph(
            [
                (0, 1, {"weight": w}),
                (1, 0, {"weight": -w}),
                (2, 2, {"weight": 1.0}),
            ]
        )
        t2 = 2.0 * math.cos(w)
        expected_d2 = 0.5 * (1.0 + (t2 + math.exp(-1.0)) / (t2 + math.exp(1.0)))
        assert sb(D2) == pytest.approx(expected_d2, rel=1e-7)

        D3 = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        for i in range(3):
            for j in range(3):
                wt = 1e30 * (1.0 + 0.1 * i + 0.05 * j)
                D3.add_edge(10 + i, 20 + j, weight=wt)
                D3.add_edge(20 + j, 10 + i, weight=-wt)
        assert math.isnan(sb(D3))

        # Unresolvable skew-symmetric scale (1e10) and non-skew signed bipartite (3e7/-1e7)
        D4 = nx.DiGraph(
            [
                (0, 1, {"weight": 1e10}),
                (1, 0, {"weight": -1e10}),
                (2, 3, {"weight": 1.0}),
                (3, 4, {"weight": 1.0}),
                (4, 2, {"weight": 1.0}),
            ]
        )
        assert math.isnan(sb(D4))

        D5 = nx.DiGraph(
            [
                (0, 1, {"weight": 3e7}),
                (1, 0, {"weight": -1e7}),
                (2, 3, {"weight": 1.0}),
                (3, 4, {"weight": 1.0}),
                (4, 2, {"weight": 1.0}),
            ]
        )
        assert math.isnan(sb(D5))

    def test_exact_unbalanced_directed_cycle_no_underflow(self):
        from decimal import Decimal
        from fractions import Fraction

        # Exact bit-exponent balancing prevents small cycle edges from underflowing
        # and corrupting structural bipartiteness before float conversion.
        for wt in (10**400, Decimal("1e400"), Fraction(10**400, 1)):
            D = nx.DiGraph(
                [
                    (0, 1, {"weight": wt}),
                    (1, 2, {"weight": 1}),
                    (2, 0, {"weight": 1}),
                ]
            )
            assert sb(D) == pytest.approx(0.5)
            assert sb(D, nodes=[0, 1, 2]) == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})

        MD = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e-20}),
                (2, 0, {"weight": 1e-20}),
            ]
        )
        assert sb(MD) == pytest.approx(0.5)
        assert sb(MD, nodes=[0, 1, 2]) == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})

        # Extreme reciprocal weights balance to exact unit 3-cycle.
        c3_val = sb(nx.DiGraph([(0, 1), (1, 2), (2, 0)]))
        D_unit = nx.DiGraph(
            [
                (0, 1, {"weight": 10**400}),
                (1, 2, {"weight": Fraction(1, 10**400)}),
                (2, 0, {"weight": 1}),
            ]
        )
        assert sb(D_unit) == pytest.approx(c3_val, rel=1e-12)
        assert sb(D_unit, nodes=[0, 1, 2]) == pytest.approx(
            {0: c3_val, 1: c3_val, 2: c3_val}, rel=1e-12
        )

        # Support underflow on a non-bipartite exact SCC must not fake symmetry -> 1.0.
        D_uf = nx.DiGraph(
            [
                (0, 1, {"weight": 10**400}),
                (1, 0, {"weight": 10**400}),
                (0, 2, {"weight": 1}),
                (2, 1, {"weight": 1}),
            ]
        )
        assert math.isnan(sb(D_uf))
        assert math.isnan(sb(D_uf, nodes=[2])[2])

    def test_weakly_coupled_multi_eigenvalue_sccs(self):
        W = 2e6
        # Two weakly-coupled 2-cycles + 3-cycle -> true sb = 5/6 (not 0.75).
        D_two_c2 = nx.DiGraph(
            [
                (0, 1, {"weight": W}),
                (1, 0, {"weight": W}),
                (2, 3, {"weight": W}),
                (3, 2, {"weight": W}),
                (1, 2, {"weight": 1e-6}),
                (3, 0, {"weight": 1e-6}),
                (4, 5, {"weight": W}),
                (5, 6, {"weight": W}),
                (6, 4, {"weight": W}),
            ]
        )
        assert sb(D_two_c2) == pytest.approx(5.0 / 6.0, rel=1e-6)

        # Two weakly-coupled 3-cycles + 2-cycle -> true sb = 2/3 (not 0.75).
        D_two_c3 = nx.DiGraph(
            [
                (0, 1, {"weight": W}),
                (1, 2, {"weight": W}),
                (2, 0, {"weight": W}),
                (3, 4, {"weight": W}),
                (4, 5, {"weight": W}),
                (5, 3, {"weight": W}),
                (2, 3, {"weight": 1e-6}),
                (5, 0, {"weight": 1e-6}),
                (6, 7, {"weight": W}),
                (7, 6, {"weight": W}),
            ]
        )
        assert sb(D_two_c3) == pytest.approx(2.0 / 3.0, rel=1e-6)

        # At unresolved huge scale W=1e30, both must return NaN (never 0.75).
        W_huge = 1e30
        D_two_c2_huge = nx.DiGraph(
            [
                (0, 1, {"weight": W_huge}),
                (1, 0, {"weight": W_huge}),
                (2, 3, {"weight": W_huge}),
                (3, 2, {"weight": W_huge}),
                (1, 2, {"weight": 1e-6}),
                (3, 0, {"weight": 1e-6}),
                (4, 5, {"weight": W_huge}),
                (5, 6, {"weight": W_huge}),
                (6, 4, {"weight": W_huge}),
            ]
        )
        assert math.isnan(sb(D_two_c2_huge))

        D_two_c3_huge = nx.DiGraph(
            [
                (0, 1, {"weight": W_huge}),
                (1, 2, {"weight": W_huge}),
                (2, 0, {"weight": W_huge}),
                (3, 4, {"weight": W_huge}),
                (4, 5, {"weight": W_huge}),
                (5, 3, {"weight": W_huge}),
                (2, 3, {"weight": 1e-6}),
                (5, 0, {"weight": 1e-6}),
                (6, 7, {"weight": W_huge}),
                (7, 6, {"weight": W_huge}),
            ]
        )
        assert math.isnan(sb(D_two_c3_huge))

        # Near-Jordan weakly coupled 2-cycles at W=2e6 must return NaN (not corrupted).
        D_near_jord = nx.DiGraph(
            [
                (0, 1, {"weight": W}),
                (1, 0, {"weight": W}),
                (1, 2, {"weight": W}),
                (2, 3, {"weight": W}),
                (3, 2, {"weight": W}),
                (3, 0, {"weight": 1e-12}),
                (4, 5, {"weight": W}),
                (5, 6, {"weight": W}),
                (6, 4, {"weight": W}),
            ]
        )
        assert math.isnan(sb(D_near_jord))

    def test_diagonally_symmetrizable_digraph(self):
        D = nx.DiGraph(
            [
                (0, 1, {"weight": 4e6}),
                (1, 0, {"weight": 1e6}),
                (0, 0, {"weight": 1.0}),
            ]
        )
        disc = math.hypot(1.0, 4e6)
        exp_diff = math.exp(-1.0)
        expected_all = 0.5 * (1.0 + exp_diff)
        ratio_0 = (disc - 1.0) / (disc + 1.0)
        expected_0 = 0.5 * (1.0 + ratio_0 * exp_diff)
        expected_1 = 0.5 * (1.0 + (1.0 / ratio_0) * exp_diff)
        assert sb(D) == pytest.approx(expected_all, rel=1e-9)
        assert sb(D, nodes=[0, 1]) == pytest.approx(
            {0: expected_0, 1: expected_1}, rel=1e-9
        )

    def test_asymptotic_node_residue_conditioned_bound(self):
        # Node 3 on the (3, 4) 2-cycle is only linked back to the dominant
        # (0, 1, 2) 3-cycle via 1e-200 edges, so its true bipartivity is 1.0.
        # Ill-conditioned eigenvector rounding noise must not fabricate 0.5.
        for W in (2e6, 1e8):
            D6 = nx.DiGraph(
                [
                    (0, 1, {"weight": W}),
                    (1, 2, {"weight": W}),
                    (2, 0, {"weight": W}),
                    (3, 4, {"weight": W - 800.0}),
                    (4, 3, {"weight": W - 800.0}),
                    (0, 3, {"weight": W}),
                    (3, 5, {"weight": 1e-200}),
                    (5, 0, {"weight": 1e-200}),
                ]
            )
            assert sb(D6) == pytest.approx(0.5)
            node_res = sb(D6, nodes=[3, 4, 5])
            assert math.isnan(node_res[3])
            assert math.isnan(node_res[4])
            assert math.isnan(node_res[5])
            if W == 2e6:
                assert sb(D6, nodes=[0])[0] == pytest.approx(0.5)

    def test_moderate_scale_imbalanced_expm_d9(self):
        # 9-node imbalanced directed cycle + 2-cycle (w=1e5): exact balancing
        # avoids expm blowup and matches 80-digit Taylor ground truth.
        D9 = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 0, {"weight": 1.0}),
                (0, 2, {"weight": 1e-20}),
            ]
            + [(u, u + 1, {"weight": 1e5}) for u in range(2, 8)]
            + [(8, 1, {"weight": 1e5})]
        )
        assert sb(D9) == pytest.approx(0.43999163278295067, rel=1e-11)
        assert sb(D9, nodes=[0, 1, 2]) == pytest.approx(
            {
                0: 0.4399943644513528,
                1: 0.4399943644513528,
                2: 0.4399908519438819,
            },
            rel=1e-11,
        )

    def test_moderate_scale_imbalanced_expm_d21(self):
        # 21-node imbalanced cycles at w=1e6 and w=5e5: exact ground truth,
        # no negative or > 1.0 corrupted expm traces.
        D21_1e6 = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 0, {"weight": 1.0}),
                (0, 2, {"weight": 1e-100}),
            ]
            + [(u, u + 1, {"weight": 1e6}) for u in range(2, 20)]
            + [(20, 1, {"weight": 1e6})]
        )
        assert sb(D21_1e6) == pytest.approx(0.9999981349303648, rel=1e-11)
        assert sb(D21_1e6, nodes=[0, 1, 2]) == pytest.approx(
            {
                0: 0.9999987265426851,
                1: 0.9999987265426851,
                2: 0.9999980388351135,
            },
            rel=1e-11,
        )

        D21_5e5 = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 0, {"weight": 1.0}),
                (0, 2, {"weight": 1e-100}),
            ]
            + [(u, u + 1, {"weight": 5e5}) for u in range(2, 20)]
            + [(20, 1, {"weight": 5e5})]
        )
        assert sb(D21_5e5) == pytest.approx(0.9999999999964426, rel=1e-11)
        assert sb(D21_5e5, nodes=[0, 1, 2]) == pytest.approx(
            {
                0: 0.999999999997571,
                1: 0.999999999997571,
                2: 0.9999999999962593,
            },
            rel=1e-11,
        )

    def test_extreme_imbalanced_chain_and_underflow_guards(self):
        import numpy as np

        from networkx.algorithms.bipartite.spectral import _safe_expm

        # 63-node extreme-scale imbalanced graph: must not blow up to -4197.
        D_uf_big = nx.DiGraph(
            [
                (0, 1, {"weight": 1e180}),
                (1, 0, {"weight": 1e-180}),
                (0, 2, {"weight": 1e-150}),
            ]
            + [(u, u + 1, {"weight": 1e6}) for u in range(2, 62)]
            + [(62, 1, {"weight": 1e6})]
        )
        assert sb(D_uf_big) == pytest.approx(1.0, rel=1e-12)
        assert sb(D_uf_big, nodes=[0, 1, 2]) == pytest.approx(
            {0: 1.0, 1: 1.0, 2: 1.0}, rel=1e-12
        )

        # Genuine float64 balancing support underflow must return NaN cleanly.
        D_uf_real = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 0, {"weight": 1e-308}),
                (0, 2, {"weight": 1e-250}),
                (2, 1, {"weight": 1e-250}),
            ]
        )
        assert math.isnan(sb(D_uf_real))
        uf_nodes = sb(D_uf_real, nodes=[0, 1, 2])
        assert all(math.isnan(v) for v in uf_nodes.values())

        # _safe_expm rejects shifted-trace violations and non-positive diagonals
        # when positivity is required.
        assert _safe_expm(np.diag([2.0, 2.0])) is None
        assert (
            _safe_expm(
                np.array([[0.0, math.pi], [-math.pi, 0.0]]), require_pos_diag=True
            )
            is None
        )
