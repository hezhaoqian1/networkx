import math

import pytest

import networkx as nx

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestEigenvectorCentrality:
    def test_K5(self):
        """Eigenvector centrality: K5"""
        G = nx.complete_graph(5)
        b = nx.eigenvector_centrality(G)
        v = math.sqrt(1 / 5.0)
        b_answer = dict.fromkeys(G, v)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        nstart = {n: 1 for n in G}
        b = nx.eigenvector_centrality(G, nstart=nstart)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

        b = nx.eigenvector_centrality_numpy(G)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_P3(self):
        """Eigenvector centrality: P3"""
        G = nx.path_graph(3)
        b_answer = {0: 0.5, 1: 0.7071, 2: 0.5}
        b = nx.eigenvector_centrality_numpy(G)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)
        b = nx.eigenvector_centrality(G)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_P3_unweighted(self):
        """Eigenvector centrality: P3"""
        G = nx.path_graph(3)
        b_answer = {0: 0.5, 1: 0.7071, 2: 0.5}
        b = nx.eigenvector_centrality_numpy(G, weight=None)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_maxiter(self):
        with pytest.raises(nx.PowerIterationFailedConvergence):
            G = nx.path_graph(3)
            nx.eigenvector_centrality(G, max_iter=0)


class TestEigenvectorCentralityDirected:
    @classmethod
    def setup_class(cls):
        G = nx.DiGraph()

        edges = [
            (1, 2),
            (1, 3),
            (2, 4),
            (3, 2),
            (3, 5),
            (4, 2),
            (4, 5),
            (4, 6),
            (5, 6),
            (5, 7),
            (5, 8),
            (6, 8),
            (7, 1),
            (7, 5),
            (7, 8),
            (8, 6),
            (8, 7),
        ]

        G.add_edges_from(edges, weight=2.0)
        cls.G = G.reverse()
        cls.G.evc = [
            0.25368793,
            0.19576478,
            0.32817092,
            0.40430835,
            0.48199885,
            0.15724483,
            0.51346196,
            0.32475403,
        ]

        H = nx.DiGraph()

        edges = [
            (1, 2),
            (1, 3),
            (2, 4),
            (3, 2),
            (3, 5),
            (4, 2),
            (4, 5),
            (4, 6),
            (5, 6),
            (5, 7),
            (5, 8),
            (6, 8),
            (7, 1),
            (7, 5),
            (7, 8),
            (8, 6),
            (8, 7),
        ]

        G.add_edges_from(edges)
        cls.H = G.reverse()
        cls.H.evc = [
            0.25368793,
            0.19576478,
            0.32817092,
            0.40430835,
            0.48199885,
            0.15724483,
            0.51346196,
            0.32475403,
        ]

    def test_eigenvector_centrality_weighted(self):
        G = self.G
        p = nx.eigenvector_centrality(G)
        for a, b in zip(list(p.values()), self.G.evc):
            assert a == pytest.approx(b, abs=1e-4)

    def test_eigenvector_centrality_weighted_numpy(self):
        G = self.G
        p = nx.eigenvector_centrality_numpy(G)
        for a, b in zip(list(p.values()), self.G.evc):
            assert a == pytest.approx(b, abs=1e-7)

    def test_eigenvector_centrality_unweighted(self):
        G = self.H
        p = nx.eigenvector_centrality(G)
        for a, b in zip(list(p.values()), self.G.evc):
            assert a == pytest.approx(b, abs=1e-4)

    def test_eigenvector_centrality_unweighted_numpy(self):
        G = self.H
        p = nx.eigenvector_centrality_numpy(G)
        for a, b in zip(list(p.values()), self.G.evc):
            assert a == pytest.approx(b, abs=1e-7)


class TestEigenvectorCentralityExceptions:
    def test_multigraph(self):
        with pytest.raises(nx.NetworkXException):
            nx.eigenvector_centrality(nx.MultiGraph())

    def test_multigraph_numpy(self):
        with pytest.raises(nx.NetworkXException):
            nx.eigenvector_centrality_numpy(nx.MultiGraph())

    def test_null(self):
        with pytest.raises(nx.NetworkXException):
            nx.eigenvector_centrality(nx.Graph())

    def test_null_numpy(self):
        with pytest.raises(nx.NetworkXException):
            nx.eigenvector_centrality_numpy(nx.Graph())

    @pytest.mark.parametrize(
        "G",
        [
            nx.empty_graph(3),
            nx.DiGraph([(0, 1), (1, 2)]),
        ],
    )
    def test_disconnected_numpy(self, G):
        msg = "does not give consistent results for disconnected"
        with pytest.raises(nx.AmbiguousSolution, match=msg):
            nx.eigenvector_centrality_numpy(G)

    def test_zero_nstart(self):
        G = nx.Graph([(1, 2), (1, 3), (2, 3)])
        with pytest.raises(
            nx.NetworkXException, match="initial vector cannot have all zero values"
        ):
            nx.eigenvector_centrality(G, nstart={v: 0 for v in G})

    def test_zero_sum_nstart(self):
        G = nx.path_graph(2)
        with pytest.raises(
            nx.NetworkXError, match="initial vector cannot have zero sum"
        ):
            nx.eigenvector_centrality(G, nstart={0: 1, 1: -1})


def test_small_graphs_numpy():
    # K_1 without edges
    G1 = nx.complete_graph(1)
    assert nx.eigenvector_centrality_numpy(G1) == {0: pytest.approx(1.0)}

    # K_1 with self-loop
    G1_loop = nx.Graph([(0, 0)])
    assert nx.eigenvector_centrality_numpy(G1_loop) == {0: pytest.approx(1.0)}

    # K_2
    G2 = nx.complete_graph(2)
    expected_k2 = {0: math.sqrt(0.5), 1: math.sqrt(0.5)}
    assert nx.eigenvector_centrality_numpy(G2) == pytest.approx(expected_k2, abs=1e-7)

    # Directed weighted 2-cycle
    D2 = nx.DiGraph()
    D2.add_weighted_edges_from([(0, 1, 4.0), (1, 0, 1.0)])
    expected_d2 = {0: 1.0 / math.sqrt(5.0), 1: 2.0 / math.sqrt(5.0)}
    assert nx.eigenvector_centrality_numpy(D2, weight="weight") == pytest.approx(
        expected_d2, abs=1e-7
    )

    # 2-node MultiGraph
    MG2 = nx.MultiGraph([(0, 1), (0, 1)])
    assert nx.eigenvector_centrality_numpy(MG2) == pytest.approx(expected_k2, abs=1e-7)


@pytest.mark.parametrize("dtype_name", ["float16", "float32", "int8"])
def test_narrow_numpy_weights_precision(dtype_name):
    import warnings

    dtype = getattr(np, dtype_name)
    G_narrow = nx.path_graph(4)
    G_ref = nx.path_graph(4)
    for u, v in G_narrow.edges():
        G_narrow[u][v]["weight"] = dtype(1)
        G_ref[u][v]["weight"] = 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got_py = nx.eigenvector_centrality(
            G_narrow, weight="weight", tol=1e-10, max_iter=1000
        )
        got_np = nx.eigenvector_centrality_numpy(G_narrow, weight="weight")
    expected = nx.eigenvector_centrality_numpy(G_ref, weight="weight")
    for n in G_ref:
        assert type(got_py[n]) is float
        assert got_py[n] == pytest.approx(expected[n], abs=1e-8)
        assert got_np[n] == pytest.approx(expected[n], abs=1e-12)


def test_multigraph_narrow_weights_numpy():
    import warnings

    MG = nx.MultiGraph(
        [
            (0, 1, {"weight": np.int8(100)}),
            (0, 1, {"weight": np.int8(100)}),
            (1, 2, {"weight": np.int8(100)}),
        ]
    )
    MG_ref = nx.MultiGraph(
        [
            (0, 1, {"weight": 100.0}),
            (0, 1, {"weight": 100.0}),
            (1, 2, {"weight": 100.0}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = nx.eigenvector_centrality_numpy(MG, weight="weight")
    expected = nx.eigenvector_centrality_numpy(MG_ref, weight="weight")
    assert got == pytest.approx(expected, abs=1e-12)

    MG16 = nx.MultiGraph(
        [
            (0, 1, {"weight": np.float16(40000)}),
            (0, 1, {"weight": np.float16(40000)}),
            (1, 2, {"weight": np.float16(40000)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got16 = nx.eigenvector_centrality_numpy(MG16, weight="weight")
    assert got16 == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "bad_weight",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
        None,
        "bad",
    ],
)
def test_nonfinite_and_invalid_weights(bad_weight):
    import warnings

    for G in (
        nx.Graph([(0, 1, {"weight": bad_weight}), (1, 2, {"weight": 1})]),
        nx.Graph([(0, 1, {"weight": bad_weight})]),
        nx.DiGraph(
            [
                (0, 1, {"weight": bad_weight}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 1}),
            ]
        ),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(nx.NetworkXError):
                nx.eigenvector_centrality(G, weight="weight")
            with pytest.raises(nx.NetworkXError):
                nx.eigenvector_centrality_numpy(G, weight="weight")


def test_decimal_and_multigraph_nonfinite_weights():
    import warnings
    from decimal import Decimal

    for bad_dec in (
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        G = nx.Graph([(0, 1, {"weight": bad_dec}), (1, 2, {"weight": 1})])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(nx.NetworkXError):
                nx.eigenvector_centrality(G, weight="weight")
            with pytest.raises(nx.NetworkXError):
                nx.eigenvector_centrality_numpy(G, weight="weight")

    G_dec = nx.Graph([(0, 1, {"weight": Decimal("1.5")}), (1, 2, {"weight": 1})])
    G_flt = nx.Graph([(0, 1, {"weight": 1.5}), (1, 2, {"weight": 1.0})])
    expected = nx.eigenvector_centrality_numpy(G_flt, weight="weight")
    assert nx.eigenvector_centrality(
        G_dec, weight="weight", tol=1e-10, max_iter=1000
    ) == pytest.approx(expected, abs=1e-8)
    assert nx.eigenvector_centrality_numpy(G_dec, weight="weight") == pytest.approx(
        expected, abs=1e-12
    )

    # MultiGraph parallel +inf/-inf and overflow summation must raise without RuntimeWarning
    for w1, w2 in [(float("inf"), float("-inf")), (1e308, 1e308)]:
        MG = nx.MultiGraph(
            [
                (0, 1, {"weight": w1}),
                (0, 1, {"weight": w2}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(nx.NetworkXError):
                nx.eigenvector_centrality_numpy(MG, weight="weight")


def test_eigenvector_centrality_weight_scaling_and_zero_collapse():
    import warnings
    from decimal import Decimal
    from fractions import Fraction

    G_ref = nx.path_graph(3)
    expected_p3 = {0: 0.5, 1: math.sqrt(0.5), 2: 0.5}

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Extreme positive weight scales must converge to the dominant eigenvector
        # at default max_iter without uniform premature stopping or zero collapse.
        for w in (
            5e-324,
            1e-200,
            1e-6,
            1e200,
            1e308,
            Decimal("1e-6"),
            Fraction(1, 10**6),
        ):
            G = nx.path_graph(3)
            for u, v in G.edges():
                G[u][v]["weight"] = w
            got = nx.eigenvector_centrality(G, weight="weight")
            assert got == pytest.approx(expected_p3, abs=1e-4)

        # Normal-range weights on bipartite P_3 are not rescaled and converge
        # accurately with sufficient iterations.
        for w, max_iter in ((0.01, 1000), (100.0, 2000)):
            G = nx.path_graph(3)
            for u, v in G.edges():
                G[u][v]["weight"] = w
            got = nx.eigenvector_centrality(G, weight="weight", max_iter=max_iter)
            assert got == pytest.approx(expected_p3, abs=1e-4)

        # Parity between weight=None and unit weight="weight" on path graphs.
        for n in (15, 16):
            P = nx.path_graph(n)
            for u, v in P.edges():
                P[u][v]["weight"] = 1.0
            got_none = nx.eigenvector_centrality(P, weight=None)
            got_unit = nx.eigenvector_centrality(P, weight="weight")
            expected_p = nx.eigenvector_centrality_numpy(P)
            assert got_unit == got_none
            assert got_unit == pytest.approx(expected_p, abs=1e-4)

        # Ordinary positive-weight graphs must not have their spectral gap
        # degraded by unnecessary rescaling.
        for w in (2.0, 10.0, 100.0):
            P_chord = nx.path_graph(15)
            P_chord.add_edge(0, 2)
            for u, v in P_chord.edges():
                P_chord[u][v]["weight"] = w
            expected_pc = nx.eigenvector_centrality_numpy(P_chord, weight="weight")
            got_pc = nx.eigenvector_centrality(P_chord, weight="weight")
            assert got_pc == pytest.approx(expected_pc, abs=1e-4)

        D_skew = nx.DiGraph(
            [
                (0, 1, {"weight": 1000}),
                (1, 2, {"weight": 1}),
                (2, 3, {"weight": 1}),
                (3, 0, {"weight": 1}),
                (2, 0, {"weight": 1}),
            ]
        )
        expected_skew = nx.eigenvector_centrality_numpy(D_skew, weight="weight")
        got_skew = nx.eigenvector_centrality(D_skew, weight="weight")
        assert got_skew == pytest.approx(expected_skew, abs=1e-4)

        # Strongly connected weighted DiGraph with wide dynamic range (1e6 vs 1e-8)
        # must converge accurately without premature stopping.
        D_wide = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 0, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 1, {"weight": 1.0}),
                (3, 0, {"weight": 1e6}),
                (0, 3, {"weight": 1e-8}),
            ]
        )
        expected_wide = nx.eigenvector_centrality_numpy(D_wide, weight="weight")
        got_wide = nx.eigenvector_centrality(D_wide, max_iter=1000, weight="weight")
        assert got_wide == pytest.approx(expected_wide, abs=1e-5)

        # Complete graph with 1e308 weights must not collapse to all zeros.
        K5 = nx.complete_graph(5)
        for u, v in K5.edges():
            K5[u][v]["weight"] = 1e308
        got_k5 = nx.eigenvector_centrality(K5, weight="weight")
        assert got_k5 == pytest.approx(dict.fromkeys(K5, math.sqrt(0.2)), abs=1e-6)

        # Weighted strongly connected DiGraph across extreme weight scales.
        D_ref = nx.DiGraph(
            [
                (0, 1, {"weight": 2.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 3.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        expected_d = nx.eigenvector_centrality_numpy(D_ref, weight="weight")
        for scale in (1e-6, 1e307, 1e-300):
            D = nx.DiGraph(
                [
                    (u, v, {"weight": d["weight"] * scale})
                    for u, v, d in D_ref.edges(data=True)
                ]
            )
            got_d = nx.eigenvector_centrality(
                D, weight="weight", tol=1e-9, max_iter=500
            )
            assert got_d == pytest.approx(expected_d, abs=1e-6)

        # Negative-weight cancellation where (A' + I)x == 0 must raise
        # PowerIterationFailedConvergence instead of silently returning all zeros.
        for w in (-0.5, -1.0, -2.0):
            K3_neg = nx.Graph(
                [
                    (0, 1, {"weight": w}),
                    (1, 2, {"weight": w}),
                    (2, 0, {"weight": w}),
                ]
            )
            with pytest.raises(nx.PowerIterationFailedConvergence):
                nx.eigenvector_centrality(K3_neg, weight="weight")

        # K2 with weight=-1.0 cancels (A + I)x == 0 and must raise
        # PowerIterationFailedConvergence (consistent with K3_neg).
        K2_neg = nx.Graph([(0, 1, {"weight": -1.0})])
        with pytest.raises(nx.PowerIterationFailedConvergence):
            nx.eigenvector_centrality(K2_neg, weight="weight")

        # Finite iterate whose Euclidean norm overflows hypot must rescale cleanly.
        S3 = nx.star_graph(3)
        expected_s3 = nx.eigenvector_centrality_numpy(S3)
        got_s3 = nx.eigenvector_centrality(
            S3,
            nstart={0: 1.5e308, 1: -1.5e308, 2: 1.0, 3: 0.0},
            weight=None,
            max_iter=200,
        )
        assert got_s3 == pytest.approx(expected_s3, abs=1e-4)

        # max_iter=0 contract preserved for both weighted and unweighted paths.
        for w_arg in (None, "weight"):
            with pytest.raises(nx.PowerIterationFailedConvergence):
                nx.eigenvector_centrality(G_ref, max_iter=0, weight=w_arg)

        # All-zero weights remain finite and L2-normalized.
        G_zero = nx.Graph([(0, 1, {"weight": 0.0}), (1, 2, {"weight": 0.0})])
        got_zero = nx.eigenvector_centrality(G_zero, weight="weight")
        assert got_zero == pytest.approx(
            dict.fromkeys(G_zero, 1.0 / math.sqrt(3.0)), abs=1e-6
        )


def test_eigenvector_centrality_numpy_zero_support_and_extreme_weights():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Graphs whose nonzero adjacency support is disconnected / not strongly
        # connected must raise AmbiguousSolution (never ArpackError or garbage).
        disconnected_support = [
            nx.Graph(
                [
                    (0, 1, {"weight": 1.0}),
                    (1, 2, {"weight": 0.0}),
                    (2, 3, {"weight": 1.0}),
                ]
            ),
            nx.Graph([(0, 1, {"weight": 0.0}), (1, 2, {"weight": 0.0})]),
            nx.Graph([(0, 1, {"weight": 0.0})]),
            nx.DiGraph(
                [
                    (0, 1, {"weight": 1.0}),
                    (1, 2, {"weight": 0.0}),
                    (2, 0, {"weight": 1.0}),
                ]
            ),
            nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 0, {"weight": 0.0})]),
            nx.MultiGraph(
                [
                    (0, 1, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                    (1, 2, {"weight": -1.0}),
                    (2, 3, {"weight": 1.0}),
                ]
            ),
            nx.MultiGraph(
                [
                    (0, 1, {"weight": 1.0}),
                    (0, 1, {"weight": -1.0}),
                    (1, 2, {"weight": 0.0}),
                ]
            ),
            nx.MultiDiGraph(
                [
                    (0, 1, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                    (1, 2, {"weight": -1.0}),
                    (2, 0, {"weight": 1.0}),
                ]
            ),
        ]
        for G in disconnected_support:
            with pytest.raises(
                nx.AmbiguousSolution,
                match="does not give consistent results for disconnected",
            ):
                nx.eigenvector_centrality_numpy(G, weight="weight")

        # 1-node graphs (including zero-weight self-loop) keep returning {0: 1.0}.
        assert nx.eigenvector_centrality_numpy(
            nx.Graph([(0, 0, {"weight": 0.0})]), weight="weight"
        ) == {0: pytest.approx(1.0)}
        assert nx.eigenvector_centrality_numpy(
            nx.Graph([(0, 0, {"weight": 1e308})]), weight="weight"
        ) == {0: pytest.approx(1.0)}

        # Extreme positive weights on undirected, directed, and multigraphs.
        expected_p3 = {0: 0.5, 1: math.sqrt(0.5), 2: 0.5}
        for w in (5e-324, 1e-200, 1e200, 1e308):
            G = nx.path_graph(3)
            for u, v in G.edges():
                G[u][v]["weight"] = w
            assert nx.eigenvector_centrality_numpy(G, weight="weight") == pytest.approx(
                expected_p3, abs=1e-7
            )

        D_ref = nx.DiGraph(
            [
                (0, 1, {"weight": 4.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 2.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        expected_d = nx.eigenvector_centrality_numpy(D_ref, weight="weight")
        for scale in (1e307, 1e-300, 1e-320):
            D = nx.DiGraph(
                [
                    (u, v, {"weight": d["weight"] * scale})
                    for u, v, d in D_ref.edges(data=True)
                ]
            )
            assert nx.eigenvector_centrality_numpy(D, weight="weight") == pytest.approx(
                expected_d, abs=1e-7
            )

        # 2-node directed weighted 2-cycle at extreme scales.
        expected_d2 = {0: 1.0 / math.sqrt(5.0), 1: 2.0 / math.sqrt(5.0)}
        for scale in (1e307, 1e-320):
            D2 = nx.DiGraph(
                [
                    (0, 1, {"weight": 4.0 * scale}),
                    (1, 0, {"weight": 1.0 * scale}),
                ]
            )
            assert nx.eigenvector_centrality_numpy(
                D2, weight="weight"
            ) == pytest.approx(expected_d2, abs=1e-7)

        # MultiGraph and MultiDiGraph at extreme non-overflowing scales.
        MG_ref = nx.MultiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        expected_mg = nx.eigenvector_centrality_numpy(MG_ref, weight="weight")
        for w in (5e307, 1e-320):
            MG = nx.MultiGraph(
                [
                    (0, 1, {"weight": w}),
                    (0, 1, {"weight": w}),
                    (1, 2, {"weight": w}),
                ]
            )
            assert nx.eigenvector_centrality_numpy(
                MG, weight="weight"
            ) == pytest.approx(expected_mg, abs=1e-7)

        MDG_ref = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        expected_mdg = nx.eigenvector_centrality_numpy(MDG_ref, weight="weight")
        for w in (5e307, 1e-320):
            MDG = nx.MultiDiGraph(
                [
                    (0, 1, {"weight": w}),
                    (0, 1, {"weight": w}),
                    (1, 2, {"weight": w}),
                    (2, 0, {"weight": w}),
                ]
            )
            assert nx.eigenvector_centrality_numpy(
                MDG, weight="weight"
            ) == pytest.approx(expected_mdg, abs=1e-7)


def test_eigenvector_centrality_ordinary_weight_scale_invariance():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Ordinary weight scales (0.001, 0.01, 1.0, 100.0) on bipartite star/path
        # must converge accurately at default max_iter=100, tol=1e-6.
        for G_base in (nx.star_graph(4), nx.path_graph(4)):
            expected = nx.eigenvector_centrality_numpy(G_base)
            for w in (1e-6, 0.001, 0.01, 1.0, 100.0, 1e6):
                G = G_base.copy()
                for u, v in G.edges():
                    G[u][v]["weight"] = w
                got = nx.eigenvector_centrality(G, weight="weight")
                assert got == pytest.approx(expected, abs=1e-5)

        # Skewed / wide-dynamic-range directed graphs remain scale-invariant.
        D_skew = nx.DiGraph(
            [
                (0, 1, {"weight": 1000.0}),
                (1, 2, {"weight": 1.0}),
                (2, 3, {"weight": 1.0}),
                (3, 0, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        expected_skew = nx.eigenvector_centrality_numpy(D_skew, weight="weight")
        for scale in (0.01, 1.0, 100.0):
            D_s = nx.DiGraph(
                [
                    (u, v, {"weight": d["weight"] * scale})
                    for u, v, d in D_skew.edges(data=True)
                ]
            )
            assert nx.eigenvector_centrality(D_s, weight="weight") == pytest.approx(
                expected_skew, abs=1e-4
            )

        # Cancelling nstart with tiny positive sum must not overflow during scaling.
        P3 = nx.path_graph(3)
        expected_p3 = nx.eigenvector_centrality_numpy(P3)
        got_cancel = nx.eigenvector_centrality(
            P3, nstart={0: -1.0, 1: 1.0, 2: 1e-320}, max_iter=200
        )
        assert got_cancel == pytest.approx(expected_p3, abs=1e-4)


def test_eigenvector_centrality_numpy_rejects_negative_net_weights():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Signed DiGraph with complex dominant eigenvalues (+/- i)
        D_signed = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 0, {"weight": -1.0})])
        with pytest.raises(nx.NetworkXError, match="negative"):
            nx.eigenvector_centrality_numpy(D_signed, weight="weight")

        # Negative K_3 (where dominant eigenvalue is -2, non-dominant is +1)
        K3_neg = nx.Graph(
            [
                (0, 1, {"weight": -1.0}),
                (1, 2, {"weight": -1.0}),
                (2, 0, {"weight": -1.0}),
            ]
        )
        with pytest.raises(nx.NetworkXError, match="negative"):
            nx.eigenvector_centrality_numpy(K3_neg, weight="weight")

        # 1-node negative self-loop
        G1_neg = nx.Graph([(0, 0, {"weight": -1.0})])
        with pytest.raises(nx.NetworkXError, match="negative"):
            nx.eigenvector_centrality_numpy(G1_neg, weight="weight")

        # MultiGraph / MultiDiGraph with net-negative parallel edges
        MG_neg = nx.MultiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (0, 1, {"weight": -3.0}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        with pytest.raises(nx.NetworkXError, match="negative"):
            nx.eigenvector_centrality_numpy(MG_neg, weight="weight")

        MDG_neg = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (0, 1, {"weight": -3.0}),
                (1, 0, {"weight": 1.0}),
            ]
        )
        with pytest.raises(nx.NetworkXError, match="negative"):
            nx.eigenvector_centrality_numpy(MDG_neg, weight="weight")

        # MultiGraph with mixed-sign parallel edges summing to strictly positive succeeds
        MG_pos = nx.MultiGraph(
            [
                (0, 1, {"weight": 3.0}),
                (0, 1, {"weight": -1.0}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        G_ref = nx.Graph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0})])
        assert nx.eigenvector_centrality_numpy(
            MG_pos, weight="weight"
        ) == pytest.approx(
            nx.eigenvector_centrality_numpy(G_ref, weight="weight"), abs=1e-12
        )


def test_eigenvector_centrality_nstart_validation():
    # Missing isolated node must raise NetworkXError rather than silently dropping it
    G_iso = nx.Graph([(0, 1)])
    G_iso.add_node(2)
    with pytest.raises(nx.NetworkXError, match="nstart"):
        nx.eigenvector_centrality(G_iso, nstart={0: 1, 1: 1})

    # Missing connected node, extra node, and non-mapping must raise NetworkXError
    P2 = nx.path_graph(2)
    for bad_nstart in ({0: 1}, {0: 1, 1: 1, 99: 1}, [1, 1], 1.0):
        with pytest.raises(nx.NetworkXError, match="nstart"):
            nx.eigenvector_centrality(P2, nstart=bad_nstart)

    # Reordered keys succeed and preserve G's node order
    P3 = nx.path_graph(3)
    got = nx.eigenvector_centrality(P3, nstart={2: 1, 0: 1, 1: 1})
    assert list(got) == list(P3)
    assert got == pytest.approx(nx.eigenvector_centrality(P3), abs=1e-7)
