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
        # below eps_mach so eigh (~0.5608 / ~0.9768) differs slightly from the
        # 500-digit analytical values (~0.5823 / ~0.9833); both are strictly
        # finite inside (0.5, 1.0) rather than inf.
        assert math.isfinite(vals[1270.0]) and 0.55 < vals[1270.0] < 0.60
        assert math.isfinite(vals[1275.0]) and 0.97 < vals[1275.0] < 0.99
        assert vals[1270.0] < vals[1275.0]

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
