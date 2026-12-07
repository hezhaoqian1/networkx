import math

import pytest

import networkx as nx


class TestKatzCentrality:
    def test_K5(self):
        """Katz centrality: K5"""
        G = nx.complete_graph(5)
        alpha = 0.1
        b = nx.katz_centrality(G, alpha)
        v = math.sqrt(1 / 5.0)
        b_answer = dict.fromkeys(G, v)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        nstart = {n: 1 for n in G}
        b = nx.katz_centrality(G, alpha, nstart=nstart)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P3(self):
        """Katz centrality: P3"""
        alpha = 0.1
        G = nx.path_graph(3)
        b_answer = {0: 0.5598852584152165, 1: 0.6107839182711449, 2: 0.5598852584152162}
        b = nx.katz_centrality(G, alpha)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_maxiter(self):
        with pytest.raises(nx.PowerIterationFailedConvergence):
            nx.katz_centrality(nx.path_graph(3), 0.1, max_iter=0)

    def test_beta_as_scalar(self):
        alpha = 0.1
        beta = 0.1
        b_answer = {0: 0.5598852584152165, 1: 0.6107839182711449, 2: 0.5598852584152162}
        G = nx.path_graph(3)
        b = nx.katz_centrality(G, alpha, beta)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_beta_as_dict(self):
        alpha = 0.1
        beta = {0: 1.0, 1: 1.0, 2: 1.0}
        b_answer = {0: 0.5598852584152165, 1: 0.6107839182711449, 2: 0.5598852584152162}
        G = nx.path_graph(3)
        b = nx.katz_centrality(G, alpha, beta)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_multiple_alpha(self):
        alpha_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        for alpha in alpha_list:
            b_answer = {
                0.1: {
                    0: 0.5598852584152165,
                    1: 0.6107839182711449,
                    2: 0.5598852584152162,
                },
                0.2: {
                    0: 0.5454545454545454,
                    1: 0.6363636363636365,
                    2: 0.5454545454545454,
                },
                0.3: {
                    0: 0.5333964609104419,
                    1: 0.6564879518897746,
                    2: 0.5333964609104419,
                },
                0.4: {
                    0: 0.5232045649263551,
                    1: 0.6726915834767423,
                    2: 0.5232045649263551,
                },
                0.5: {
                    0: 0.5144957746691622,
                    1: 0.6859943117075809,
                    2: 0.5144957746691622,
                },
                0.6: {
                    0: 0.5069794004195823,
                    1: 0.6970966755769258,
                    2: 0.5069794004195823,
                },
            }
            G = nx.path_graph(3)
            b = nx.katz_centrality(G, alpha)
            for n in sorted(G):
                assert b[n] == pytest.approx(b_answer[alpha][n], abs=1e-4)

    def test_multigraph(self):
        with pytest.raises(nx.NetworkXException):
            nx.katz_centrality(nx.MultiGraph(), 0.1)

    def test_empty(self):
        e = nx.katz_centrality(nx.Graph(), 0.1)
        assert e == {}

    def test_bad_beta(self):
        with pytest.raises(nx.NetworkXException):
            G = nx.Graph([(0, 1)])
            beta = {0: 77}
            nx.katz_centrality(G, 0.1, beta=beta)

    def test_bad_beta_number(self):
        with pytest.raises(nx.NetworkXException):
            G = nx.Graph([(0, 1)])
            nx.katz_centrality(G, 0.1, beta="foo")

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
    def test_nonfinite_and_invalid_weights(self, bad_weight):
        import warnings

        for G_cls in (nx.Graph, nx.DiGraph):
            G = G_cls([(0, 1, {"weight": bad_weight}), (1, 2, {"weight": 1})])
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with pytest.raises(nx.NetworkXError):
                    nx.katz_centrality(G, alpha=0.1, weight="weight")

    def test_decimal_weights(self):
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
                    nx.katz_centrality(G, alpha=0.1, weight="weight")

        G_dec = nx.Graph([(0, 1, {"weight": Decimal("1.5")}), (1, 2, {"weight": 1})])
        G_flt = nx.Graph([(0, 1, {"weight": 1.5}), (1, 2, {"weight": 1.0})])
        got = nx.katz_centrality(G_dec, alpha=0.1, weight="weight", tol=1e-10)
        expected = nx.katz_centrality(G_flt, alpha=0.1, weight="weight", tol=1e-10)
        assert got == pytest.approx(expected, abs=1e-9)

        # Unweighted ignores bad edge attributes
        G_unw = nx.Graph([(0, 1, {"weight": float("nan")}), (1, 2, {"weight": 1})])
        assert nx.katz_centrality(G_unw, alpha=0.1, weight=None) == pytest.approx(
            nx.katz_centrality(nx.path_graph(3), alpha=0.1)
        )

    @pytest.mark.parametrize("dtype_name", ["float16", "float32", "int8"])
    def test_narrow_numpy_weights_precision(self, dtype_name):
        import warnings

        np = pytest.importorskip("numpy")
        dtype = getattr(np, dtype_name)

        G_narrow = nx.path_graph(4)
        G_ref = nx.path_graph(4)
        for u, v in G_narrow.edges():
            G_narrow[u][v]["weight"] = dtype(1)
            G_ref[u][v]["weight"] = 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            got = nx.katz_centrality(
                G_narrow, alpha=0.1, weight="weight", tol=1e-10, max_iter=1000
            )
        expected = nx.katz_centrality(
            G_ref, alpha=0.1, weight="weight", tol=1e-10, max_iter=1000
        )
        for n in G_ref:
            assert type(got[n]) is float
            assert got[n] == pytest.approx(expected[n], abs=1e-9)


class TestKatzCentralityNumpy:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        pytest.importorskip("scipy")

    def test_K5(self):
        """Katz centrality: K5"""
        G = nx.complete_graph(5)
        alpha = 0.1
        b = nx.katz_centrality(G, alpha)
        v = math.sqrt(1 / 5.0)
        b_answer = dict.fromkeys(G, v)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        b = nx.eigenvector_centrality_numpy(G)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_P3(self):
        """Katz centrality: P3"""
        alpha = 0.1
        G = nx.path_graph(3)
        b_answer = {0: 0.5598852584152165, 1: 0.6107839182711449, 2: 0.5598852584152162}
        b = nx.katz_centrality_numpy(G, alpha)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_beta_as_scalar(self):
        alpha = 0.1
        beta = 0.1
        b_answer = {0: 0.5598852584152165, 1: 0.6107839182711449, 2: 0.5598852584152162}
        G = nx.path_graph(3)
        b = nx.katz_centrality_numpy(G, alpha, beta)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_beta_as_dict(self):
        alpha = 0.1
        beta = {0: 1.0, 1: 1.0, 2: 1.0}
        b_answer = {0: 0.5598852584152165, 1: 0.6107839182711449, 2: 0.5598852584152162}
        G = nx.path_graph(3)
        b = nx.katz_centrality_numpy(G, alpha, beta)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    def test_single_node(self):
        G = nx.complete_graph(1)
        assert nx.katz_centrality_numpy(G) == {0: pytest.approx(1.0)}
        assert nx.katz_centrality_numpy(G, beta={0: 2.0}) == {0: pytest.approx(1.0)}
        assert nx.katz_centrality_numpy(G, beta=2.0, normalized=False) == {
            0: pytest.approx(2.0)
        }
        G.add_edge(0, 0)
        expected = nx.katz_centrality(G, alpha=0.1, normalized=False)
        got = nx.katz_centrality_numpy(G, alpha=0.1, normalized=False)
        assert got == pytest.approx(expected, abs=1e-6)

    def test_beta_zero(self):
        import warnings

        G = nx.path_graph(3)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for beta in (0, 0.0, {0: 0.0, 1: 0.0, 2: 0.0}):
                for normalized in (True, False):
                    got = nx.katz_centrality_numpy(
                        G, alpha=0.1, beta=beta, normalized=normalized
                    )
                    assert got == {0: 0.0, 1: 0.0, 2: 0.0}

    def test_beta_negative_and_mixed_sign(self):
        import warnings

        G3 = nx.path_graph(3)
        alpha = 0.1
        expected_neg = nx.katz_centrality(G3, alpha=alpha, beta=-1.0)
        got_neg = nx.katz_centrality_numpy(G3, alpha=alpha, beta=-1.0)
        assert got_neg == pytest.approx(expected_neg, abs=1e-6)
        assert all(v < 0 for v in got_neg.values())

        G2 = nx.path_graph(2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for beta in ({0: 1.0, 1: -1.0}, {0: 1.0, 1: -2.0}):
                expected = nx.katz_centrality(G2, alpha=alpha, beta=beta)
                got = nx.katz_centrality_numpy(G2, alpha=alpha, beta=beta)
                assert got == pytest.approx(expected, abs=1e-6)

    def test_multiple_alpha(self):
        alpha_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        for alpha in alpha_list:
            b_answer = {
                0.1: {
                    0: 0.5598852584152165,
                    1: 0.6107839182711449,
                    2: 0.5598852584152162,
                },
                0.2: {
                    0: 0.5454545454545454,
                    1: 0.6363636363636365,
                    2: 0.5454545454545454,
                },
                0.3: {
                    0: 0.5333964609104419,
                    1: 0.6564879518897746,
                    2: 0.5333964609104419,
                },
                0.4: {
                    0: 0.5232045649263551,
                    1: 0.6726915834767423,
                    2: 0.5232045649263551,
                },
                0.5: {
                    0: 0.5144957746691622,
                    1: 0.6859943117075809,
                    2: 0.5144957746691622,
                },
                0.6: {
                    0: 0.5069794004195823,
                    1: 0.6970966755769258,
                    2: 0.5069794004195823,
                },
            }
            G = nx.path_graph(3)
            b = nx.katz_centrality_numpy(G, alpha)
            for n in sorted(G):
                assert b[n] == pytest.approx(b_answer[alpha][n], abs=1e-4)

    def test_multigraph(self):
        with pytest.raises(nx.NetworkXException):
            nx.katz_centrality(nx.MultiGraph(), 0.1)

    def test_empty(self):
        e = nx.katz_centrality(nx.Graph(), 0.1)
        assert e == {}

    def test_bad_beta(self):
        with pytest.raises(nx.NetworkXException):
            G = nx.Graph([(0, 1)])
            beta = {0: 77}
            nx.katz_centrality_numpy(G, 0.1, beta=beta)

    def test_bad_beta_numbe(self):
        with pytest.raises(nx.NetworkXException):
            G = nx.Graph([(0, 1)])
            nx.katz_centrality_numpy(G, 0.1, beta="foo")

    def test_K5_unweighted(self):
        """Katz centrality: K5"""
        G = nx.complete_graph(5)
        alpha = 0.1
        b = nx.katz_centrality(G, alpha, weight=None)
        v = math.sqrt(1 / 5.0)
        b_answer = dict.fromkeys(G, v)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        b = nx.eigenvector_centrality_numpy(G, weight=None)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_P3_unweighted(self):
        """Katz centrality: P3"""
        alpha = 0.1
        G = nx.path_graph(3)
        b_answer = {0: 0.5598852584152165, 1: 0.6107839182711449, 2: 0.5598852584152162}
        b = nx.katz_centrality_numpy(G, alpha, weight=None)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-4)

    @pytest.mark.parametrize("dtype_name", ["float16", "float32", "int8"])
    def test_narrow_numpy_weights(self, dtype_name):
        import warnings

        dtype = getattr(np, dtype_name)
        G_narrow = nx.path_graph(4)
        G_ref = nx.path_graph(4)
        val = 1 if dtype_name != "int8" else 2
        for u, v in G_narrow.edges():
            G_narrow[u][v]["weight"] = dtype(val)
            G_ref[u][v]["weight"] = float(val)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            got = nx.katz_centrality_numpy(G_narrow, alpha=0.1, weight="weight")
        expected = nx.katz_centrality_numpy(G_ref, alpha=0.1, weight="weight")
        assert got == pytest.approx(expected, abs=1e-12)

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
    def test_nonfinite_and_invalid_weights(self, bad_weight):
        import warnings

        for G_cls in (nx.Graph, nx.DiGraph):
            G = G_cls([(0, 1, {"weight": bad_weight}), (1, 2, {"weight": 1})])
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with pytest.raises(nx.NetworkXError):
                    nx.katz_centrality_numpy(G, alpha=0.1, weight="weight")

    def test_decimal_weights(self):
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
                    nx.katz_centrality_numpy(G, alpha=0.1, weight="weight")

        G_dec = nx.Graph([(0, 1, {"weight": Decimal("1.5")}), (1, 2, {"weight": 1})])
        G_flt = nx.Graph([(0, 1, {"weight": 1.5}), (1, 2, {"weight": 1.0})])
        assert nx.katz_centrality_numpy(
            G_dec, alpha=0.1, weight="weight"
        ) == pytest.approx(
            nx.katz_centrality_numpy(G_flt, alpha=0.1, weight="weight"), abs=1e-12
        )


class TestKatzCentralityDirected:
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
        cls.G.alpha = 0.1
        cls.G.evc = [
            0.3289589783189635,
            0.2832077296243516,
            0.3425906003685471,
            0.3970420865198392,
            0.41074871061646284,
            0.272257430756461,
            0.4201989685435462,
            0.34229059218038554,
        ]

        H = nx.DiGraph(edges)
        cls.H = G.reverse()
        cls.H.alpha = 0.1
        cls.H.evc = [
            0.3289589783189635,
            0.2832077296243516,
            0.3425906003685471,
            0.3970420865198392,
            0.41074871061646284,
            0.272257430756461,
            0.4201989685435462,
            0.34229059218038554,
        ]

    def test_katz_centrality_weighted(self):
        G = self.G
        alpha = self.G.alpha
        p = nx.katz_centrality(G, alpha, weight="weight")
        for a, b in zip(list(p.values()), self.G.evc):
            assert a == pytest.approx(b, abs=1e-7)

    def test_katz_centrality_unweighted(self):
        H = self.H
        alpha = self.H.alpha
        p = nx.katz_centrality(H, alpha, weight="weight")
        for a, b in zip(list(p.values()), self.H.evc):
            assert a == pytest.approx(b, abs=1e-7)


class TestKatzCentralityDirectedNumpy(TestKatzCentralityDirected):
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        pytest.importorskip("scipy")
        super().setup_class()

    def test_katz_centrality_weighted(self):
        G = self.G
        alpha = self.G.alpha
        p = nx.katz_centrality_numpy(G, alpha, weight="weight")
        for a, b in zip(list(p.values()), self.G.evc):
            assert a == pytest.approx(b, abs=1e-7)

    def test_katz_centrality_unweighted(self):
        H = self.H
        alpha = self.H.alpha
        p = nx.katz_centrality_numpy(H, alpha, weight="weight")
        for a, b in zip(list(p.values()), self.H.evc):
            assert a == pytest.approx(b, abs=1e-7)


class TestKatzEigenvectorVKatz:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        pytest.importorskip("scipy")

    def test_eigenvector_v_katz_random(self):
        G = nx.gnp_random_graph(10, 0.5, seed=1234)
        l = max(np.linalg.eigvals(nx.adjacency_matrix(G).todense()))
        e = nx.eigenvector_centrality_numpy(G)
        k = nx.katz_centrality_numpy(G, 1.0 / l)
        for n in G:
            assert e[n] == pytest.approx(k[n], abs=1e-7)


def test_katz_centrality_extreme_beta_and_alpha_scaling():
    import warnings
    from decimal import Decimal
    from fractions import Fraction

    G = nx.path_graph(3)
    alpha = 0.1
    expected_p3 = nx.katz_centrality(G, alpha=alpha, beta=1.0, tol=1e-12)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Extreme small/subnormal and huge beta with normalized=True must match
        # the unit-beta solution instead of prematurely stopping or overflowing.
        for beta in (
            5e-324,
            1e-300,
            1e-10,
            1e-6,
            1e-4,
            1e200,
            1e308,
            Decimal("1e-10"),
            Fraction(1, 10**10),
        ):
            got = nx.katz_centrality(G, alpha=alpha, beta=beta, normalized=True)
            assert got == pytest.approx(expected_p3, abs=1e-5)

        # Dict beta (including negative / mixed-sign and subnormal with zero entries)
        beta_mix_ref = {0: 1.0, 1: -2.0, 2: 0.5}
        expected_mix = nx.katz_centrality(G, alpha=alpha, beta=beta_mix_ref, tol=1e-12)
        for scale in (1e-10, 1e-300, 1e200):
            beta_mix = {k: v * scale for k, v in beta_mix_ref.items()}
            got = nx.katz_centrality(G, alpha=alpha, beta=beta_mix, normalized=True)
            assert got == pytest.approx(expected_mix, abs=1e-5)

        # Explicit nstart with subnormal beta must normalize without 1/subnormal inf/nan.
        beta_sub_zero = {0: 5e-324, 1: 0.0, 2: 5e-324}
        got_sub = nx.katz_centrality(
            G,
            alpha=0.0,
            beta=beta_sub_zero,
            nstart=beta_sub_zero,
            normalized=True,
        )
        assert got_sub == pytest.approx(
            {0: math.sqrt(0.5), 1: 0.0, 2: math.sqrt(0.5)}, abs=1e-7
        )

        # Deferred alpha folding: tiny alpha * huge weight and huge alpha * tiny weight.
        G_huge = nx.Graph([(0, 1, {"weight": 1e308}), (1, 2, {"weight": 1e308})])
        got_fold_huge = nx.katz_centrality(G_huge, alpha=1e-309, weight="weight")
        assert got_fold_huge == pytest.approx(expected_p3, abs=1e-5)

        G_tiny = nx.Graph([(0, 1, {"weight": 1e-308}), (1, 2, {"weight": 1e-308})])
        got_fold_tiny = nx.katz_centrality(G_tiny, alpha=1e307, weight="weight")
        assert got_fold_tiny == pytest.approx(expected_p3, abs=1e-5)

        # alpha == 0.0 short-circuit avoids 0.0 * inf with huge weights or nstart,
        # while still validating non-finite weights.
        got_a0 = nx.katz_centrality(
            G_huge,
            alpha=0.0,
            beta={0: 1.0, 1: 2.0, 2: 2.0},
            nstart={0: 1e308, 1: 1e308, 2: 1e308},
            weight="weight",
        )
        assert got_a0 == pytest.approx({0: 1 / 3, 1: 2 / 3, 2: 2 / 3}, abs=1e-7)

        G_bad = nx.Graph([(0, 1, {"weight": float("nan")}), (1, 2, {"weight": 1.0})])
        with pytest.raises(nx.NetworkXError):
            nx.katz_centrality(G_bad, alpha=0.0, weight="weight")


def test_katz_centrality_numpy_extreme_beta_and_alpha_overflow():
    import warnings

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G = nx.path_graph(3)
    alpha = 0.1
    expected_p3 = nx.katz_centrality_numpy(G, alpha=alpha, beta=1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Extreme small/subnormal and huge beta must normalize accurately with no warnings.
        for beta in (5e-324, 1e-200, 1e200, 1e308):
            got = nx.katz_centrality_numpy(G, alpha=alpha, beta=beta, normalized=True)
            assert got == pytest.approx(expected_p3, abs=1e-7)

        # Negative and mixed-sign extreme beta must preserve exact signs.
        beta_mix_ref = {0: 1.0, 1: -2.0, 2: 0.5}
        expected_mix = nx.katz_centrality_numpy(G, alpha=alpha, beta=beta_mix_ref)
        for scale in (1e-200, 1e200, -1e-200, -1e200):
            beta_mix = {k: v * scale for k, v in beta_mix_ref.items()}
            got = nx.katz_centrality_numpy(
                G, alpha=alpha, beta=beta_mix, normalized=True
            )
            sign = -1.0 if scale < 0 else 1.0
            assert got == pytest.approx(
                {k: sign * v for k, v in expected_mix.items()}, abs=1e-7
            )

        # alpha=1e-309 * weight=1e308 works cleanly without overflow.
        G_huge = nx.Graph([(0, 1, {"weight": 1e308}), (1, 2, {"weight": 1e308})])
        got_fold = nx.katz_centrality_numpy(G_huge, alpha=1e-309, weight="weight")
        assert got_fold == pytest.approx(expected_p3, abs=1e-7)

        # alpha * A overflow raises NetworkXError without RuntimeWarning.
        G_over = nx.Graph([(0, 1, {"weight": 1e200}), (1, 2, {"weight": 1e200})])
        for bad_alpha in (1e200, complex(1e200, 1e200)):
            with pytest.raises(nx.NetworkXError):
                nx.katz_centrality_numpy(G_over, alpha=bad_alpha, weight="weight")


def test_katz_centrality_nstart_validation():
    # Missing isolated node must raise NetworkXError rather than silently dropping it
    G_iso = nx.Graph([(0, 1)])
    G_iso.add_node(2)
    with pytest.raises(nx.NetworkXError, match="nstart"):
        nx.katz_centrality(G_iso, alpha=0.1, nstart={0: 1, 1: 1})

    # Missing connected node, extra node, and non-mapping must raise NetworkXError
    P2 = nx.path_graph(2)
    for bad_nstart in ({0: 1}, {0: 1, 1: 1, 99: 1}, [1, 1], 1.0):
        with pytest.raises(nx.NetworkXError, match="nstart"):
            nx.katz_centrality(P2, alpha=0.1, nstart=bad_nstart)

    # Reordered keys succeed and preserve G's node order
    P3 = nx.path_graph(3)
    got = nx.katz_centrality(P3, alpha=0.1, nstart={2: 1.0, 0: 1.0, 1: 1.0})
    assert list(got) == list(P3)
    assert got == pytest.approx(nx.katz_centrality(P3, alpha=0.1), abs=1e-5)
