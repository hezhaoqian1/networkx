import warnings
from decimal import Decimal

import pytest

import networkx as nx

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy")


def test_laplacian_centrality_null_graph():
    G = nx.Graph()
    with pytest.raises(nx.NetworkXPointlessConcept):
        d = nx.laplacian_centrality(G, normalized=False)


def test_laplacian_centrality_single_node():
    """See gh-6571"""
    G = nx.empty_graph(1)
    assert nx.laplacian_centrality(G, normalized=False) == {0: 0}
    with pytest.raises(ZeroDivisionError):
        nx.laplacian_centrality(G, normalized=True)


def test_laplacian_centrality_unconnected_nodes():
    """laplacian_centrality on a unconnected node graph should return 0

    For graphs without edges, the Laplacian energy is 0 and is unchanged with
    node removal, so::

        LC(v) = LE(G) - LE(G - v) = 0 - 0 = 0
    """
    G = nx.empty_graph(3)
    assert nx.laplacian_centrality(G, normalized=False) == {0: 0, 1: 0, 2: 0}


def test_laplacian_centrality_empty_graph():
    G = nx.empty_graph(3)
    with pytest.raises(ZeroDivisionError):
        d = nx.laplacian_centrality(G, normalized=True)


def test_laplacian_centrality_E():
    E = nx.Graph()
    E.add_weighted_edges_from(
        [(0, 1, 4), (4, 5, 1), (0, 2, 2), (2, 1, 1), (1, 3, 2), (1, 4, 2)]
    )
    d = nx.laplacian_centrality(E)
    exact = {
        0: 0.700000,
        1: 0.900000,
        2: 0.280000,
        3: 0.220000,
        4: 0.260000,
        5: 0.040000,
    }

    for n, dc in d.items():
        assert exact[n] == pytest.approx(dc, abs=1e-7)

    # Check not normalized
    full_energy = 200
    dnn = nx.laplacian_centrality(E, normalized=False)
    for n, dc in dnn.items():
        assert exact[n] * full_energy == pytest.approx(dc, abs=1e-7)

    # Check unweighted not-normalized version
    duw_nn = nx.laplacian_centrality(E, normalized=False, weight=None)
    exact_uw_nn = {
        0: 18,
        1: 34,
        2: 18,
        3: 10,
        4: 16,
        5: 6,
    }
    for n, dc in duw_nn.items():
        assert exact_uw_nn[n] == pytest.approx(dc, abs=1e-7)

    # Check unweighted version
    duw = nx.laplacian_centrality(E, weight=None)
    full_energy = 42
    for n, dc in duw.items():
        assert exact_uw_nn[n] / full_energy == pytest.approx(dc, abs=1e-7)


def test_laplacian_centrality_KC():
    KC = nx.karate_club_graph()
    d = nx.laplacian_centrality(KC)
    exact = {
        0: 0.2543593,
        1: 0.1724524,
        2: 0.2166053,
        3: 0.0964646,
        4: 0.0350344,
        5: 0.0571109,
        6: 0.0540713,
        7: 0.0788674,
        8: 0.1222204,
        9: 0.0217565,
        10: 0.0308751,
        11: 0.0215965,
        12: 0.0174372,
        13: 0.118861,
        14: 0.0366341,
        15: 0.0548712,
        16: 0.0172772,
        17: 0.0191969,
        18: 0.0225564,
        19: 0.0331147,
        20: 0.0279955,
        21: 0.0246361,
        22: 0.0382339,
        23: 0.1294193,
        24: 0.0227164,
        25: 0.0644697,
        26: 0.0281555,
        27: 0.075188,
        28: 0.0364742,
        29: 0.0707087,
        30: 0.0708687,
        31: 0.131019,
        32: 0.2370821,
        33: 0.3066709,
    }
    for n, dc in d.items():
        assert exact[n] == pytest.approx(dc, abs=1e-7)

    # Check not normalized
    full_energy = 12502
    dnn = nx.laplacian_centrality(KC, normalized=False)
    for n, dc in dnn.items():
        assert exact[n] * full_energy == pytest.approx(dc, abs=1e-3)


def test_laplacian_centrality_K():
    K = nx.krackhardt_kite_graph()
    d = nx.laplacian_centrality(K)
    exact = {
        0: 0.3010753,
        1: 0.3010753,
        2: 0.2258065,
        3: 0.483871,
        4: 0.2258065,
        5: 0.3870968,
        6: 0.3870968,
        7: 0.1935484,
        8: 0.0752688,
        9: 0.0322581,
    }
    for n, dc in d.items():
        assert exact[n] == pytest.approx(dc, abs=1e-7)

    # Check not normalized
    full_energy = 186
    dnn = nx.laplacian_centrality(K, normalized=False)
    for n, dc in dnn.items():
        assert exact[n] * full_energy == pytest.approx(dc, abs=1e-3)


def test_laplacian_centrality_P3():
    P3 = nx.path_graph(3)
    d = nx.laplacian_centrality(P3)
    exact = {0: 0.6, 1: 1.0, 2: 0.6}
    for n, dc in d.items():
        assert exact[n] == pytest.approx(dc, abs=1e-7)


def test_laplacian_centrality_K5():
    K5 = nx.complete_graph(5)
    d = nx.laplacian_centrality(K5)
    exact = {0: 0.52, 1: 0.52, 2: 0.52, 3: 0.52, 4: 0.52}
    for n, dc in d.items():
        assert exact[n] == pytest.approx(dc, abs=1e-7)


def test_laplacian_centrality_FF():
    FF = nx.florentine_families_graph()
    d = nx.laplacian_centrality(FF)
    exact = {
        "Acciaiuoli": 0.0804598,
        "Medici": 0.4022989,
        "Castellani": 0.1724138,
        "Peruzzi": 0.183908,
        "Strozzi": 0.2528736,
        "Barbadori": 0.137931,
        "Ridolfi": 0.2183908,
        "Tornabuoni": 0.2183908,
        "Albizzi": 0.1954023,
        "Salviati": 0.1149425,
        "Pazzi": 0.0344828,
        "Bischeri": 0.1954023,
        "Guadagni": 0.2298851,
        "Ginori": 0.045977,
        "Lamberteschi": 0.0574713,
    }
    for n, dc in d.items():
        assert exact[n] == pytest.approx(dc, abs=1e-7)


def test_laplacian_centrality_DG():
    DG = nx.DiGraph([(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 6), (5, 7), (5, 8)])
    d = nx.laplacian_centrality(DG)
    exact = {
        0: 0.2123352,
        5: 0.515391,
        1: 0.2123352,
        2: 0.2123352,
        3: 0.2123352,
        4: 0.2123352,
        6: 0.2952031,
        7: 0.2952031,
        8: 0.2952031,
    }
    for n, dc in d.items():
        assert exact[n] == pytest.approx(dc, abs=1e-7)

    # Check not normalized
    full_energy = 9.50704
    dnn = nx.laplacian_centrality(DG, normalized=False)
    for n, dc in dnn.items():
        assert exact[n] * full_energy == pytest.approx(dc, abs=1e-4)


def test_laplacian_centrality_self_loops_only():
    G = nx.Graph([(0, 0), (1, 1)])
    with pytest.raises(ZeroDivisionError):
        nx.laplacian_centrality(G, normalized=True)
    assert nx.laplacian_centrality(G, normalized=False) == {0: 0.0, 1: 0.0}


def test_laplacian_centrality_cancelling_multigraph_weights():
    MG = nx.MultiGraph([(0, 1, {"weight": 1}), (0, 1, {"weight": -1})])
    with pytest.raises(ZeroDivisionError):
        nx.laplacian_centrality(MG, normalized=True)
    assert nx.laplacian_centrality(MG, normalized=False) == {0: 0.0, 1: 0.0}

    # With a self-loop so G.size(weight="weight") != 0 while full Laplacian energy == 0
    MG.add_edge(0, 0, weight=1)
    with pytest.raises(ZeroDivisionError):
        nx.laplacian_centrality(MG, normalized=True)
    assert nx.laplacian_centrality(MG, normalized=False) == {0: 0.0, 1: 0.0}


def test_laplacian_centrality_zero_sum_nonzero_energy():
    # Edge weights sum to 0 globally, but Laplacian matrix is non-zero (full_energy = 6)
    G = nx.Graph([(0, 1, {"weight": 1}), (1, 2, {"weight": -1})])
    unnorm = nx.laplacian_centrality(G, normalized=False)
    norm = nx.laplacian_centrality(G, normalized=True)
    assert unnorm[0] == pytest.approx(2.0, abs=1e-12)
    assert unnorm[1] == pytest.approx(6.0, abs=1e-12)
    assert unnorm[2] == pytest.approx(2.0, abs=1e-12)
    for node in G:
        assert norm[node] == pytest.approx(unnorm[node] / 6.0, abs=1e-12)


def test_laplacian_centrality_nodelist_and_invalid_weights():
    G_empty = nx.empty_graph(3)
    assert nx.laplacian_centrality(G_empty, normalized=False, nodelist=[0, 1]) == {
        0: 0.0,
        1: 0.0,
    }
    with pytest.raises(nx.NetworkXError):
        nx.laplacian_centrality(G_empty, normalized=False, nodelist=[99])

    # Large integer weights must not overflow int64 when squared
    G_big = nx.Graph([(0, 1, {"weight": 10**10})])
    assert nx.laplacian_centrality(G_big, normalized=True) == {
        0: pytest.approx(1.0, abs=1e-12),
        1: pytest.approx(1.0, abs=1e-12),
    }

    for bad_weight in (
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        Decimal("sNaN"),
        Decimal("NaN"),
        Decimal("Infinity"),
        "2.5",
    ):
        G_bad = nx.Graph([(0, 1, {"weight": bad_weight})])
        with pytest.raises(nx.NetworkXError):
            nx.laplacian_centrality(G_bad)
        DG_bad = nx.DiGraph([(0, 1, {"weight": bad_weight})])
        with pytest.raises(nx.NetworkXError):
            nx.laplacian_centrality(DG_bad)


def test_laplacian_centrality_narrow_dtypes_decimal_and_extreme_scales():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # uint8 must not wrap around when computing Laplacian diagonal/squares
        G_u8 = nx.Graph(
            [
                (0, 1, {"weight": np.uint8(10)}),
                (1, 2, {"weight": np.uint8(10)}),
            ]
        )
        assert nx.laplacian_centrality(G_u8, normalized=True) == {
            0: pytest.approx(0.6, abs=1e-12),
            1: pytest.approx(1.0, abs=1e-12),
            2: pytest.approx(0.6, abs=1e-12),
        }
        assert nx.laplacian_centrality(G_u8, normalized=False) == {
            0: pytest.approx(600.0, abs=1e-12),
            1: pytest.approx(1000.0, abs=1e-12),
            2: pytest.approx(600.0, abs=1e-12),
        }

        # MultiGraph int8 parallel edges must not wrap (100 + 100 == 200, not -56)
        MG_i8 = nx.MultiGraph(
            [
                (0, 1, {"weight": np.int8(100)}),
                (0, 1, {"weight": np.int8(100)}),
                (1, 2, {"weight": np.int8(100)}),
            ]
        )
        G_ref = nx.Graph([(0, 1, {"weight": 200.0}), (1, 2, {"weight": 100.0})])
        for normalized in (True, False):
            expected = nx.laplacian_centrality(G_ref, normalized=normalized)
            actual = nx.laplacian_centrality(MG_i8, normalized=normalized)
            for node in G_ref:
                assert actual[node] == pytest.approx(expected[node], rel=1e-12)

        # float16, 10**19, and Decimal weights on undirected graphs
        for val in (np.float16(1.5), 10**19, Decimal("1.5")):
            G = nx.Graph([(0, 1, {"weight": val}), (1, 2, {"weight": val})])
            assert nx.laplacian_centrality(G, normalized=True) == {
                0: pytest.approx(0.6, abs=1e-12),
                1: pytest.approx(1.0, abs=1e-12),
                2: pytest.approx(0.6, abs=1e-12),
            }
            unnorm = nx.laplacian_centrality(G, normalized=False)
            scale2 = float(val) ** 2
            assert unnorm[0] == pytest.approx(6.0 * scale2, rel=1e-12)
            assert unnorm[1] == pytest.approx(10.0 * scale2, rel=1e-12)
            assert unnorm[2] == pytest.approx(6.0 * scale2, rel=1e-12)

        # Extreme scales (1e308 and 1e-200) must not overflow/underflow when normalized
        for val in (1e308, 1e-200):
            G2 = nx.Graph([(0, 1, {"weight": val})])
            assert nx.laplacian_centrality(G2, normalized=True) == {
                0: pytest.approx(1.0, abs=1e-12),
                1: pytest.approx(1.0, abs=1e-12),
            }
            G3 = nx.Graph([(0, 1, {"weight": val}), (1, 2, {"weight": val})])
            assert nx.laplacian_centrality(G3, normalized=True) == {
                0: pytest.approx(0.6, abs=1e-12),
                1: pytest.approx(1.0, abs=1e-12),
                2: pytest.approx(0.6, abs=1e-12),
            }

        # Unnormalized 1e308 overflows Laplacian energy cleanly without RuntimeWarning/NaN
        with pytest.raises(nx.NetworkXError):
            nx.laplacian_centrality(
                nx.Graph([(0, 1, {"weight": 1e308})]), normalized=False
            )

        # Directed branch: narrow dtypes, Decimal, 10**19, and extreme scales
        edges = [(0, 1), (0, 2), (1, 2), (2, 0)]
        DG_ref = nx.DiGraph([(u, v, {"weight": 1.0}) for u, v in edges])
        for normalized in (True, False):
            expected_dg = nx.laplacian_centrality(DG_ref, normalized=normalized)
            for val in (
                np.uint8(10),
                np.float16(1.5),
                10**19,
                Decimal("1.5"),
                1e308,
                1e-200,
            ):
                DG = nx.DiGraph([(u, v, {"weight": val}) for u, v in edges])
                actual_dg = nx.laplacian_centrality(DG, normalized=normalized)
                for node in DG_ref:
                    assert actual_dg[node] == pytest.approx(expected_dg[node], abs=1e-7)


def test_laplacian_centrality_subnormal_and_mixed_row_scales():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Subnormal weights (< 2**-1024) must not raise OverflowError in ldexp scaling
        for val in (1e-320, 5e-324):
            G2 = nx.Graph([(0, 1, {"weight": val})])
            assert nx.laplacian_centrality(G2, normalized=True) == {
                0: pytest.approx(1.0, abs=1e-12),
                1: pytest.approx(1.0, abs=1e-12),
            }
            G3 = nx.Graph([(0, 1, {"weight": val}), (1, 2, {"weight": val})])
            assert nx.laplacian_centrality(G3, normalized=True) == {
                0: pytest.approx(0.6, abs=1e-12),
                1: pytest.approx(1.0, abs=1e-12),
                2: pytest.approx(0.6, abs=1e-12),
            }

        edges = [(0, 1), (0, 2), (1, 2), (2, 0)]
        DG_ref = nx.DiGraph([(u, v, {"weight": 1.0}) for u, v in edges])
        for normalized in (True, False):
            expected_dg = nx.laplacian_centrality(DG_ref, normalized=normalized)
            for val in (1e-320, 5e-324):
                DG = nx.DiGraph([(u, v, {"weight": val}) for u, v in edges])
                actual_dg = nx.laplacian_centrality(DG, normalized=normalized)
                for node in DG_ref:
                    assert actual_dg[node] == pytest.approx(expected_dg[node], abs=1e-7)

        # Mixed-scale rows in a strongly connected directed graph must scale per row
        cycle_ref = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        for small_val in (1e-100, 5e-324):
            cycle_mixed = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": small_val}),
                    (2, 0, {"weight": small_val}),
                ]
            )
            for normalized in (True, False):
                expected = nx.laplacian_centrality(cycle_ref, normalized=normalized)
                actual = nx.laplacian_centrality(cycle_mixed, normalized=normalized)
                for node in cycle_ref:
                    assert actual[node] == pytest.approx(expected[node], abs=1e-7)


def test_laplacian_centrality_weight_none_ignores_none_key_attr():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        G_plain = nx.path_graph(4)
        G_none = nx.Graph(
            [
                (0, 1, {None: 0}),
                (1, 2, {None: 5}),
                (2, 3, {None: "ignored"}),
            ]
        )
        for normalized in (True, False):
            expected = nx.laplacian_centrality(
                G_plain, normalized=normalized, weight=None
            )
            actual = nx.laplacian_centrality(G_none, normalized=normalized, weight=None)
            for node in G_plain:
                assert actual[node] == pytest.approx(expected[node], abs=1e-12)

        # Parallel edge multiplicity must be preserved on MultiGraph
        MG_plain = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
        MG_none = nx.MultiGraph(
            [
                (0, 1, {None: 5}),
                (0, 1, {None: "ignored"}),
                (1, 2, {None: 0}),
            ]
        )
        for normalized in (True, False):
            expected_mg = nx.laplacian_centrality(
                MG_plain, normalized=normalized, weight=None
            )
            actual_mg = nx.laplacian_centrality(
                MG_none, normalized=normalized, weight=None
            )
            for node in MG_plain:
                assert actual_mg[node] == pytest.approx(expected_mg[node], abs=1e-12)

        # Directed graph with {None: ...} attributes
        DG_plain = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)])
        DG_none = nx.DiGraph(
            [
                (0, 1, {None: 5}),
                (1, 2, {None: 0}),
                (2, 0, {None: "ignored"}),
                (2, 3, {None: float("nan")}),
            ]
        )
        for normalized in (True, False):
            expected_dg = nx.laplacian_centrality(
                DG_plain, normalized=normalized, weight=None
            )
            actual_dg = nx.laplacian_centrality(
                DG_none, normalized=normalized, weight=None
            )
            for node in DG_plain:
                assert actual_dg[node] == pytest.approx(expected_dg[node], abs=1e-7)


def test_laplacian_centrality_small_directed_graphs():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        G1_loop = nx.DiGraph([(0, 0)])
        assert nx.laplacian_centrality(G1_loop, normalized=False) == {0: 0.0}
        with pytest.raises(ZeroDivisionError):
            nx.laplacian_centrality(G1_loop, normalized=True)

        G2_cycle = nx.DiGraph([(0, 1), (1, 0)])
        assert nx.laplacian_centrality(G2_cycle, normalized=True) == pytest.approx(
            {0: 1.0, 1: 1.0}, abs=1e-12
        )
        assert nx.laplacian_centrality(G2_cycle, normalized=False) == pytest.approx(
            {0: 1.0, 1: 1.0}, abs=1e-12
        )

        G2_one = nx.DiGraph([(0, 1)])
        res = nx.laplacian_centrality(G2_one, normalized=True)
        assert all(np.isfinite(v) for v in res.values())


def test_laplacian_centrality_multidigraph():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        MDG = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 2.0, "custom": 4.0}),
                (0, 1, {"weight": 3.0}),
                (0, 2, {"weight": 1.0, "custom": 2.0}),
                (1, 2, {"weight": 2.5, "custom": 1.5}),
                (2, 0, {"weight": 1.5, "custom": 3.0}),
            ]
        )
        # directed_laplacian_matrix still rejects multigraphs
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.directed_laplacian_matrix(MDG)

        DG_w = nx.DiGraph(
            [
                (0, 1, {"weight": 5.0}),
                (0, 2, {"weight": 1.0}),
                (1, 2, {"weight": 2.5}),
                (2, 0, {"weight": 1.5}),
            ]
        )
        DG_c = nx.DiGraph(
            [
                (0, 1, {"custom": 5.0}),
                (0, 2, {"custom": 2.0}),
                (1, 2, {"custom": 1.5}),
                (2, 0, {"custom": 3.0}),
            ]
        )
        DG_u = nx.DiGraph(
            [
                (0, 1, {"weight": 2.0}),
                (0, 2, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )

        for normalized in (True, False):
            assert nx.laplacian_centrality(
                MDG, normalized=normalized, weight="weight"
            ) == pytest.approx(
                nx.laplacian_centrality(DG_w, normalized=normalized, weight="weight"),
                abs=1e-7,
            )
            assert nx.laplacian_centrality(
                MDG, normalized=normalized, weight="custom"
            ) == pytest.approx(
                nx.laplacian_centrality(DG_c, normalized=normalized, weight="custom"),
                abs=1e-7,
            )
            assert nx.laplacian_centrality(
                MDG, normalized=normalized, weight=None
            ) == pytest.approx(
                nx.laplacian_centrality(DG_u, normalized=normalized, weight="weight"),
                abs=1e-7,
            )

        # weight=None ignores None-keyed edge attributes on MultiDiGraph
        MDG_none = nx.MultiDiGraph(
            [
                (0, 1, {None: 5}),
                (0, 1, {None: "ignored"}),
                (0, 2, {None: 0}),
                (1, 2, {None: float("nan")}),
                (2, 0, {None: 9}),
            ]
        )
        assert nx.laplacian_centrality(MDG_none, weight=None) == pytest.approx(
            nx.laplacian_centrality(DG_u, weight="weight"), abs=1e-7
        )

        # Narrow int8 parallel edges must not wrap (100 + 100 == 200)
        MDG_i8 = nx.MultiDiGraph(
            [
                (0, 1, {"weight": np.int8(100)}),
                (0, 1, {"weight": np.int8(100)}),
                (0, 2, {"weight": np.int8(100)}),
                (1, 2, {"weight": np.int8(100)}),
                (2, 0, {"weight": np.int8(100)}),
            ]
        )
        assert nx.laplacian_centrality(MDG_i8, weight="weight") == pytest.approx(
            nx.laplacian_centrality(DG_u, weight="weight"), abs=1e-7
        )

        # Cancelling parallel edges (+2, -2) on MultiDiGraph fall back to pagerank cleanly
        MDG_cancel = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 2.0}),
                (0, 1, {"weight": -2.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        DG_cancel_ref = nx.DiGraph([(1, 2, {"weight": 1.0}), (2, 0, {"weight": 1.0})])
        assert nx.laplacian_centrality(
            MDG_cancel, nodelist=[0, 1, 2], weight="weight"
        ) == pytest.approx(
            nx.laplacian_centrality(DG_cancel_ref, nodelist=[0, 1, 2], weight="weight"),
            abs=1e-7,
        )

        # Small MultiDiGraphs (N=1 self-loop, N=2 cycle)
        MDG1 = nx.MultiDiGraph([(0, 0), (0, 0)])
        assert nx.laplacian_centrality(MDG1, normalized=False) == {0: 0.0}
        with pytest.raises(ZeroDivisionError):
            nx.laplacian_centrality(MDG1, normalized=True)

        MDG2 = nx.MultiDiGraph([(0, 1), (0, 1), (1, 0)])
        assert nx.laplacian_centrality(MDG2, normalized=True) == pytest.approx(
            {0: 1.0, 1: 1.0}, abs=1e-12
        )


def test_laplacian_centrality_directed_zero_weight_disconnected():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Dangling row created by weight=0
        G_z1 = nx.DiGraph(
            [
                (0, 1, {"weight": 0}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 1}),
            ]
        )
        G_z1_ref = nx.DiGraph([(1, 2, {"weight": 1}), (2, 0, {"weight": 1})])
        for normalized in (True, False):
            assert nx.laplacian_centrality(
                G_z1, nodelist=[0, 1, 2], normalized=normalized
            ) == pytest.approx(
                nx.laplacian_centrality(
                    G_z1_ref, nodelist=[0, 1, 2], normalized=normalized
                ),
                abs=1e-7,
            )

        # Sink component created by weight=0 (no dangling rows, breaks strong connectivity)
        G_z2 = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 1, {"weight": 1}),
                (2, 0, {"weight": 0}),
            ]
        )
        G_z2_ref = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 1, {"weight": 1}),
            ]
        )
        for normalized in (True, False):
            assert nx.laplacian_centrality(
                G_z2, nodelist=[0, 1, 2], normalized=normalized
            ) == pytest.approx(
                nx.laplacian_centrality(
                    G_z2_ref, nodelist=[0, 1, 2], normalized=normalized
                ),
                abs=1e-7,
            )


def test_laplacian_centrality_multigraph_extreme_weights():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Undirected MultiGraph with parallel 1e308, 5e-324, and Decimal("1e308")
        G_ref = nx.Graph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0})])
        expected_mg = nx.laplacian_centrality(G_ref, normalized=True)
        for val in (1e308, 5e-324, Decimal("1e308")):
            MG = nx.MultiGraph(
                [
                    (0, 1, {"weight": val}),
                    (0, 1, {"weight": val}),
                    (1, 2, {"weight": val}),
                ]
            )
            assert nx.laplacian_centrality(MG, normalized=True) == pytest.approx(
                expected_mg, abs=1e-12
            )

            # With extreme self-loop (must be ignored without overflow)
            MG_loop = MG.copy()
            MG_loop.add_edge(0, 0, weight=val)
            assert nx.laplacian_centrality(MG_loop, normalized=True) == pytest.approx(
                expected_mg, abs=1e-12
            )

        # Unnormalized MultiGraph with overflowing parallel 1e308 still raises cleanly
        MG_unnorm = nx.MultiGraph(
            [(0, 1, {"weight": 1e308}), (0, 1, {"weight": 1e308})]
        )
        with pytest.raises(nx.NetworkXError):
            nx.laplacian_centrality(MG_unnorm, normalized=False)

        # Discarded extreme self-loop must not crush tiny off-diagonal edges
        MG1 = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e-20}),
                (1, 2, {"weight": 1e-20}),
                (0, 0, {"weight": 1e308}),
            ]
        )
        assert nx.laplacian_centrality(MG1, normalized=True) == pytest.approx(
            {0: 0.6, 1: 1.0, 2: 0.6}, abs=1e-12
        )

        # Discarded extreme self-loop must not degrade off-diagonal float64 precision
        MG2 = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e-10}),
                (1, 2, {"weight": 2e-10}),
                (0, 0, {"weight": 1e308}),
            ]
        )
        assert nx.laplacian_centrality(MG2, normalized=True) == pytest.approx(
            {0: 1 / 3, 1: 1.0, 2: 5 / 6}, abs=1e-14
        )

        # Cancelling parallel (+1e308, -1e308) pair must not crush tiny edges
        MG3 = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": -1e308}),
                (1, 2, {"weight": 1e-20}),
                (2, 3, {"weight": 1e-20}),
            ]
        )
        assert nx.laplacian_centrality(MG3, normalized=True) == pytest.approx(
            {0: 0.0, 1: 0.6, 2: 1.0, 3: 0.6}, abs=1e-12
        )

        # Parallel overflowing self-loops are discarded cleanly for both normalized modes
        MG4 = nx.MultiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (0, 0, {"weight": 1e308}),
                (0, 0, {"weight": 1e308}),
            ]
        )
        assert nx.laplacian_centrality(MG4, normalized=True) == pytest.approx(
            {0: 0.6, 1: 1.0, 2: 0.6}, abs=1e-12
        )
        assert nx.laplacian_centrality(MG4, normalized=False) == pytest.approx(
            {0: 6.0, 1: 10.0, 2: 6.0}, abs=1e-12
        )

        # Same-pair overflowing cancellation with tiny residual preserves exact weight
        MG_cancel_same = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": -1e308}),
                (0, 1, {"weight": -1e308}),
                (0, 1, {"weight": 1e-20}),
                (1, 2, {"weight": 1e-20}),
            ]
        )
        assert nx.laplacian_centrality(
            MG_cancel_same, normalized=True
        ) == pytest.approx({0: 0.6, 1: 1.0, 2: 0.6}, abs=1e-12)

        # weight=None uses parallel multiplicity, skips self-loops, ignores None attr key
        MG_unweighted = nx.MultiGraph()
        MG_unweighted.add_edges_from([(0, 1, {None: "ignored"})])
        MG_unweighted.add_edge(0, 1)
        MG_unweighted.add_edge(1, 2)
        MG_unweighted.add_edge(0, 0)
        assert nx.laplacian_centrality(
            MG_unweighted, normalized=True, weight=None
        ) == pytest.approx(expected_mg, abs=1e-12)

        # Non-finite weight on a discarded self-loop still raises NetworkXError
        for bad_w in (float("nan"), float("inf"), None):
            MG_bad_loop = nx.MultiGraph(
                [(0, 1, {"weight": 1.0}), (0, 0, {"weight": bad_w})]
            )
            with pytest.raises(nx.NetworkXError):
                nx.laplacian_centrality(MG_bad_loop, normalized=True)


def test_laplacian_centrality_directed_alpha_coercion_and_validation():
    from fractions import Fraction

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Directed branch: alpha=Decimal/Fraction/float32 on DiGraph & MultiDiGraph
        for graph_cls in (nx.DiGraph, nx.MultiDiGraph):
            DG = graph_cls([(0, 1), (1, 2)])
            if DG.is_multigraph():
                DG.add_edge(0, 1)
            for alpha_val in (Decimal("0.95"), Fraction(19, 20), np.float32(0.95)):
                expected_dg = nx.laplacian_centrality(DG, alpha=float(alpha_val))
                for walk_type in (None, "pagerank"):
                    assert nx.laplacian_centrality(
                        DG, walk_type=walk_type, alpha=alpha_val
                    ) == pytest.approx(expected_dg, abs=1e-7)

            for bad_alpha in (
                float("nan"),
                float("inf"),
                float("-inf"),
                Decimal("NaN"),
                Decimal("sNaN"),
                Decimal("Infinity"),
                0.0,
                1.0,
                -0.1,
                1.5,
                Decimal("0"),
                Decimal("1.5"),
                None,
                "0.95",
            ):
                with pytest.raises(nx.NetworkXError):
                    nx.laplacian_centrality(DG, walk_type="pagerank", alpha=bad_alpha)


def test_laplacian_centrality_directed_negative_weights():
    DG = nx.DiGraph(
        [
            (0, 1, {"weight": 2.0}),
            (1, 2, {"weight": -1.0}),
            (2, 0, {"weight": 1.0}),
        ]
    )
    MDG_neg = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 1.0}),
            (0, 1, {"weight": -3.0}),
            (1, 2, {"weight": 1.0}),
            (2, 0, {"weight": 1.0}),
        ]
    )
    for G in (DG, MDG_neg):
        for walk_type in (None, "random", "lazy", "pagerank"):
            for normalized in (True, False):
                with pytest.raises(nx.NetworkXError, match="negative edge weights"):
                    nx.laplacian_centrality(
                        G, normalized=normalized, walk_type=walk_type
                    )

    # Parallel edges with positive net weight (+3, -1 -> +2) still succeed
    MDG_pos = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 3.0}),
            (0, 1, {"weight": -1.0}),
            (1, 2, {"weight": 1.0}),
            (2, 0, {"weight": 1.0}),
        ]
    )
    DG_ref = nx.DiGraph(
        [
            (0, 1, {"weight": 2.0}),
            (1, 2, {"weight": 1.0}),
            (2, 0, {"weight": 1.0}),
        ]
    )
    assert nx.laplacian_centrality(MDG_pos, nodelist=[0, 1, 2]) == pytest.approx(
        nx.laplacian_centrality(DG_ref, nodelist=[0, 1, 2]), abs=1e-7
    )
