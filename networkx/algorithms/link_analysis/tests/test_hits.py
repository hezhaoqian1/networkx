import math
import warnings
from decimal import Decimal
from functools import partial

import pytest

import networkx as nx
from networkx.algorithms.link_analysis.hits_alg import (
    _hits_numpy,
    _hits_python,
    _hits_svd,
)

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy")

# Example from
# A. Langville and C. Meyer, "A survey of eigenvector methods of web
# information retrieval."  http://citeseer.ist.psu.edu/713792.html


class TestHITS:
    @classmethod
    def setup_class(cls):
        G = nx.DiGraph()

        edges = [(1, 3), (1, 5), (2, 1), (3, 5), (5, 4), (5, 3), (6, 5)]

        G.add_edges_from(edges, weight=1)
        cls.G = G
        cls.G.a = dict(
            zip(sorted(G), [0.000000, 0.000000, 0.366025, 0.133975, 0.500000, 0.000000])
        )
        cls.G.h = dict(
            zip(sorted(G), [0.366025, 0.000000, 0.211325, 0.000000, 0.211325, 0.211325])
        )

    def test_hits_numpy(self):
        G = self.G
        h, a = _hits_numpy(G)
        for n in G:
            assert h[n] == pytest.approx(G.h[n], abs=1e-4)
        for n in G:
            assert a[n] == pytest.approx(G.a[n], abs=1e-4)

    def test_hits_numpy_normalized_false_finite(self):
        # Regression for gh-8898: eigh can return a negated dominant
        # eigenvector; scaling by max() must not produce inf/NaN.
        G = nx.path_graph(3)
        hubs, authorities = _hits_numpy(G, normalized=False)
        assert all(np.isfinite(v) for v in hubs.values())
        assert all(np.isfinite(v) for v in authorities.values())
        assert all(v >= 0 for v in hubs.values())
        assert all(v >= 0 for v in authorities.values())

    @pytest.mark.parametrize(
        "hits_alg",
        (nx.hits, partial(nx.hits, method="svd"), _hits_python, _hits_svd),
    )
    def test_hits(self, hits_alg):
        G = self.G
        h, a = hits_alg(G, tol=1.0e-08)
        for n in G:
            assert h[n] == pytest.approx(G.h[n], abs=1e-4)
        for n in G:
            assert a[n] == pytest.approx(G.a[n], abs=1e-4)
        nstart = {i: 1.0 / 2 for i in G}
        h, a = hits_alg(G, nstart=nstart)
        for n in G:
            assert h[n] == pytest.approx(G.h[n], abs=1e-4)
        for n in G:
            assert a[n] == pytest.approx(G.a[n], abs=1e-4)

    def test_empty(self):
        G = nx.Graph()
        assert nx.hits(G) == ({}, {})
        assert _hits_numpy(G) == ({}, {})
        assert _hits_python(G) == ({}, {})

    def test_hits_not_convergent(self):
        G = nx.path_graph(50)
        with pytest.raises(nx.PowerIterationFailedConvergence):
            _hits_python(G, max_iter=1)
        with pytest.raises(nx.PowerIterationFailedConvergence):
            _hits_python(G, max_iter=0)
        with pytest.raises(nx.PowerIterationFailedConvergence):
            nx.hits(G, max_iter=0)
        with pytest.raises(nx.PowerIterationFailedConvergence):
            nx.hits(G, max_iter=1)

    @pytest.mark.parametrize("hits_alg", (nx.hits, _hits_python))
    def test_hits_gh6289_star_graph(self, hits_alg):
        G = nx.star_graph(9)
        h, a = hits_alg(G)
        assert all(v >= 0 for v in h.values())
        assert all(v >= 0 for v in a.values())

    def test_hits_invalid_method(self):
        with pytest.raises(ValueError, match="method not supported"):
            nx.hits(self.G, method="spam")


def test_hits_svd_nstart_key_order_and_validation(monkeypatch):
    nstart_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python)
    G_ord = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 0), (2, 3), (3, 1)])

    seen_v0 = []
    real_svds = sp.sparse.linalg.svds

    def spy_svds(*args, **kwargs):
        if kwargs.get("v0") is not None:
            seen_v0.append(np.array(kwargs["v0"], copy=True))
        return real_svds(*args, **kwargs)

    monkeypatch.setattr(sp.sparse.linalg, "svds", spy_svds)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        h_ord, a_ord = _hits_svd(G_ord, nstart={0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0})
        h_rev, a_rev = _hits_svd(G_ord, nstart={3: 4.0, 1: 2.0, 0: 1.0, 2: 3.0})
        assert len(seen_v0) == 2
        np.testing.assert_allclose(seen_v0[0], [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(seen_v0[1], seen_v0[0])
        for n in G_ord:
            assert h_rev[n] == pytest.approx(h_ord[n], abs=1e-7)
            assert a_rev[n] == pytest.approx(a_ord[n], abs=1e-7)

        G = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 0)])
        nstart_int = {0: 1, 1: 2, 2: 3}
        nstart_extra = {2: 3.0, 0: 1.0, 1: 2.0, 99: 100.0}
        for alg in nstart_algs:
            ns_int_copy = dict(nstart_int)
            h_i, a_i = alg(G, nstart=nstart_int)
            assert nstart_int == ns_int_copy
            assert all(math.isfinite(v) for v in h_i.values())
            assert all(math.isfinite(v) for v in a_i.values())

            ns_ext_copy = dict(nstart_extra)
            h_e, a_e = alg(G, nstart=nstart_extra)
            assert nstart_extra == ns_ext_copy
            for n in G:
                assert h_e[n] == pytest.approx(h_i[n], abs=1e-6)
                assert a_e[n] == pytest.approx(a_i[n], abs=1e-6)

            with pytest.raises(nx.NetworkXError):
                alg(G, nstart={0: 1.0, 1: 1.0})
            with pytest.raises(nx.NetworkXError):
                alg(G, nstart={0: 0.0, 1: 0.0, 2: 0.0})
            with pytest.raises(nx.NetworkXError):
                alg(G, nstart={0: 1.0, 1: -1.0, 2: 0.0})
            for bad in (float("nan"), float("inf"), float("-inf"), Decimal("sNaN")):
                with pytest.raises(ValueError):
                    alg(G, nstart={0: bad, 1: 1.0, 2: 1.0})
            with pytest.raises(ValueError):
                alg(G, nstart={0: 1e308, 1: 1e308, 2: 1.0})
            with pytest.raises(TypeError):
                alg(G, nstart={0: None, 1: 1.0, 2: 1.0})


def test_hits_single_node_and_edgeless_graphs():
    all_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python, _hits_numpy)
    iter_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python)

    G1_no_loop = nx.DiGraph()
    G1_no_loop.add_node("a")
    G1_loop = nx.DiGraph([("a", "a", {"weight": 3.0})])
    G1_undir_loop = nx.Graph([("a", "a", {"weight": 2.0})])
    G_edgeless = nx.empty_graph(4)
    G_zero_w = nx.DiGraph([(0, 1, {"weight": 0.0}), (1, 2, {"weight": 0.0})])

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for alg in all_algs:
            for normalized in (True, False):
                assert alg(G1_no_loop, normalized=normalized) == (
                    {"a": 0.0},
                    {"a": 0.0},
                )
                assert alg(G1_loop, normalized=normalized) == ({"a": 1.0}, {"a": 1.0})
                assert alg(G1_undir_loop, normalized=normalized) == (
                    {"a": 1.0},
                    {"a": 1.0},
                )
                for G_zero in (G_edgeless, G_zero_w):
                    expected = (dict.fromkeys(G_zero, 0.0), dict.fromkeys(G_zero, 0.0))
                    assert alg(G_zero, normalized=normalized) == expected

        for alg in iter_algs:
            for G_case in (G1_no_loop, G1_loop, G_edgeless, G_zero_w):
                with pytest.raises(nx.PowerIterationFailedConvergence):
                    alg(G_case, max_iter=0)
            with pytest.raises(nx.NetworkXError):
                alg(G1_loop, nstart={"a": 0.0})
            with pytest.raises(nx.NetworkXError):
                alg(G1_no_loop, nstart={})

        # Nullspace nstart on a nonzero graph must fail cleanly without RuntimeWarnings
        G_ns = nx.DiGraph([(0, 1)])
        for alg in (nx.hits, _hits_python):
            with pytest.raises(nx.PowerIterationFailedConvergence):
                alg(G_ns, nstart={0: 0.0, 1: 1.0})


def test_hits_python_multigraph_parity():
    all_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python, _hits_numpy)

    MDG = nx.MultiDiGraph()
    MDG.add_edge(0, 1, weight=2.0)
    MDG.add_edge(0, 1, weight=3.0)
    MDG.add_edge(0, 2)
    MDG.add_edge(1, 2, weight=1.5)
    MDG.add_edge(2, 0, weight=2.5)
    MDG.add_edge(2, 2, weight=0.5)
    MDG.add_edge(2, 2, weight=1.0)

    MG = nx.MultiGraph()
    MG.add_edge(0, 1, weight=2.0)
    MG.add_edge(0, 1, weight=3.0)
    MG.add_edge(1, 2, weight=1.5)
    MG.add_edge(1, 2)
    MG.add_edge(2, 0, weight=2.0)
    MG.add_edge(0, 0, weight=1.0)
    MG.add_edge(0, 0, weight=2.0)

    MG_cancel = nx.MultiDiGraph()
    MG_cancel.add_edge(0, 1, weight=1.0)
    MG_cancel.add_edge(0, 1, weight=-1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for G in (MDG, MG):
            h_ref, a_ref = nx.hits(G, tol=1e-10)
            for alg in all_algs:
                h, a = alg(G)
                for n in G:
                    assert h[n] == pytest.approx(h_ref[n], abs=1e-5)
                    assert a[n] == pytest.approx(a_ref[n], abs=1e-5)

        for alg in all_algs:
            assert alg(MG_cancel) == ({0: 0.0, 1: 0.0}, {0: 0.0, 1: 0.0})


def test_hits_negative_nonfinite_and_none_weights():
    all_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python, _hits_numpy)
    iter_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Negative weight where max(a) == 0.0 must not divide by zero
        G_neg = nx.DiGraph([(0, 1, {"weight": -2.0})])
        for alg in all_algs:
            h, a = alg(G_neg, normalized=True)
            assert h[0] == pytest.approx(1.0, abs=1e-7)
            assert h[1] == pytest.approx(0.0, abs=1e-7)
            assert a[0] == pytest.approx(0.0, abs=1e-7)
            assert a[1] == pytest.approx(1.0, abs=1e-7)

            h_u, a_u = alg(G_neg, normalized=False)
            assert all(math.isfinite(v) for v in h_u.values())
            assert all(math.isfinite(v) for v in a_u.values())

        # Zero-sum nonzero authority/hub vectors on normalized=True raise ZeroDivisionError
        G_cancel_a = nx.DiGraph([(0, 1, {"weight": 1.0}), (0, 2, {"weight": -1.0})])
        G_cancel_h = nx.DiGraph([(0, 2, {"weight": 1.0}), (1, 2, {"weight": -1.0})])
        for alg in (nx.hits, _hits_python):
            with pytest.raises(ZeroDivisionError):
                alg(G_cancel_a, normalized=True)
        for alg in iter_algs:
            h_u, a_u = alg(G_cancel_a, normalized=False)
            assert all(math.isfinite(v) for v in h_u.values())
            assert all(math.isfinite(v) for v in a_u.values())

            with pytest.raises(ZeroDivisionError):
                alg(G_cancel_h, nstart={0: 0.7, 1: 0.2, 2: 0.1}, normalized=True)

        # Non-finite weights raise ValueError across all 4 backends
        for bad_w in (float("nan"), float("inf"), float("-inf"), Decimal("sNaN")):
            for cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph):
                G_bad = cls()
                G_bad.add_edge(0, 1, weight=bad_w)
                G_bad.add_edge(1, 2, weight=1.0)
                G_bad.add_edge(2, 0, weight=1.0)
                for alg in all_algs:
                    with pytest.raises(ValueError):
                        alg(G_bad)

            G_loop = nx.Graph()
            G_loop.add_edge(0, 0, weight=bad_w)
            G_loop.add_edge(0, 1, weight=1.0)
            for alg in all_algs:
                with pytest.raises(ValueError):
                    alg(G_loop)

        # Parallel edge overflow (1e308 + 1e308) and inf + -inf on Multi(Di)Graph
        for cls in (nx.MultiDiGraph, nx.MultiGraph):
            for w1, w2 in ((1e308, 1e308), (float("inf"), float("-inf"))):
                G_par = cls()
                G_par.add_edge(0, 1, weight=w1)
                G_par.add_edge(0, 1, weight=w2)
                G_par.add_edge(1, 0, weight=1.0)
                for alg in all_algs:
                    with pytest.raises(ValueError):
                        alg(G_par)

        # None weights raise TypeError across all 4 backends
        for cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph):
            G_none = cls()
            G_none.add_edge(0, 1, weight=None)
            G_none.add_edge(1, 2, weight=1.0)
            G_none.add_edge(2, 0, weight=1.0)
            for alg in all_algs:
                with pytest.raises(TypeError):
                    alg(G_none)

        G_loop_none = nx.Graph()
        G_loop_none.add_edge(0, 0, weight=None)
        for alg in all_algs:
            with pytest.raises(TypeError):
                alg(G_loop_none)


def test_hits_multigraph_narrow_numpy_and_float64_overflow():
    all_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python, _hits_numpy)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for cls in (nx.MultiDiGraph, nx.MultiGraph):
            cases = [
                (
                    cls(
                        [
                            (0, 1, {"weight": np.float32(3e38)}),
                            (0, 1, {"weight": np.float32(3e38)}),
                            (1, 2, {"weight": np.float32(1e38)}),
                            (2, 0, {"weight": np.float32(2e38)}),
                            (0, 0, {"weight": np.float32(2e38)}),
                        ]
                    ),
                    cls(
                        [
                            (0, 1, {"weight": float(np.float32(3e38))}),
                            (0, 1, {"weight": float(np.float32(3e38))}),
                            (1, 2, {"weight": float(np.float32(1e38))}),
                            (2, 0, {"weight": float(np.float32(2e38))}),
                            (0, 0, {"weight": float(np.float32(2e38))}),
                        ]
                    ),
                ),
                (
                    cls(
                        [
                            (0, 1, {"weight": np.int8(100)}),
                            (0, 1, {"weight": np.int8(100)}),
                            (1, 2, {"weight": np.int8(50)}),
                            (2, 0, {"weight": np.int8(75)}),
                            (0, 0, {"weight": np.int8(50)}),
                        ]
                    ),
                    cls(
                        [
                            (0, 1, {"weight": 100.0}),
                            (0, 1, {"weight": 100.0}),
                            (1, 2, {"weight": 50.0}),
                            (2, 0, {"weight": 75.0}),
                            (0, 0, {"weight": 50.0}),
                        ]
                    ),
                ),
                (
                    cls(
                        [
                            (0, 1, {"weight": Decimal("1.5")}),
                            (0, 1, {"weight": 0.5}),
                            (1, 2, {"weight": 0.5}),
                            (2, 0, {"weight": 1.0}),
                            (0, 0, {"weight": 1.0}),
                        ]
                    ),
                    cls(
                        [
                            (0, 1, {"weight": 1.5}),
                            (0, 1, {"weight": 0.5}),
                            (1, 2, {"weight": 0.5}),
                            (2, 0, {"weight": 1.0}),
                            (0, 0, {"weight": 1.0}),
                        ]
                    ),
                ),
            ]
            for G_case, G_ref in cases:
                h_ref, a_ref = nx.hits(G_ref, tol=1e-10)
                for alg in all_algs:
                    h, a = alg(G_case)
                    for n in G_case:
                        assert h[n] == pytest.approx(h_ref[n], abs=1e-5)
                        assert a[n] == pytest.approx(a_ref[n], abs=1e-5)

            G_over64 = cls(
                [
                    (0, 1, {"weight": np.float64(1e308)}),
                    (0, 1, {"weight": np.float64(1e308)}),
                    (1, 0, {"weight": 1.0}),
                ]
            )
            for alg in all_algs:
                with pytest.raises(ValueError):
                    alg(G_over64)

        # Undirected large self-loop (> sys.float_info.max / 2) in _hits_svd
        G_sl = nx.Graph([(0, 0, {"weight": 1e308})])
        assert nx.hits(G_sl, method="svd") == ({0: 1.0}, {0: 1.0})


def test_hits_nstart_signed_cancellation_overflow():
    iter_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python)
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    nstart_cancel = {0: 1e308, 1: -1e308, 2: 1e-300}

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for alg in iter_algs:
            with pytest.raises(ValueError):
                alg(G, nstart=nstart_cancel)
            with pytest.raises(TypeError):
                alg(G, nstart={0: float("nan"), 1: None, 2: 1.0})


def test_hits_svd_single_node_negative_and_zero_selfloop():
    iter_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python)
    all_algs = (*iter_algs, _hits_numpy)

    G_neg_di = nx.DiGraph([("a", "a", {"weight": -2.0})])
    G_neg_undir = nx.Graph([("a", "a", {"weight": -2.0})])
    G_neg_multi = nx.MultiDiGraph(
        [("a", "a", {"weight": -3.0}), ("a", "a", {"weight": 1.0})]
    )
    G_zero_di = nx.DiGraph([("a", "a", {"weight": 0.0})])
    G_zero_multi = nx.MultiDiGraph(
        [("a", "a", {"weight": 2.0}), ("a", "a", {"weight": -2.0})]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for G_neg in (G_neg_di, G_neg_undir, G_neg_multi):
            for alg in iter_algs:
                assert alg(G_neg, normalized=True) == ({"a": 1.0}, {"a": 1.0})
                assert alg(G_neg, normalized=False) == ({"a": 1.0}, {"a": -1.0})

        for G_zero in (G_zero_di, G_zero_multi):
            for alg in all_algs:
                for normalized in (True, False):
                    assert alg(G_zero, normalized=normalized) == (
                        {"a": 0.0},
                        {"a": 0.0},
                    )


def test_hits_none_precedence_over_nonfinite():
    all_algs = (nx.hits, partial(nx.hits, method="svd"), _hits_python, _hits_numpy)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for bad_w in (float("nan"), float("inf"), float("-inf")):
            for cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph):
                G = cls()
                G.add_edge(0, 1, weight=bad_w)
                G.add_edge(1, 2, weight=None)
                G.add_edge(2, 0, weight=1.0)
                for alg in all_algs:
                    with pytest.raises(TypeError):
                        alg(G)

        for cls in (nx.MultiDiGraph, nx.MultiGraph):
            G_over_none = cls(
                [
                    (0, 1, {"weight": 1e308}),
                    (0, 1, {"weight": 1e308}),
                    (1, 0, {"weight": None}),
                ]
            )
            for alg in all_algs:
                with pytest.raises(TypeError):
                    alg(G_over_none)


def test_hits_overflow_power_iteration_and_svd_no_warning(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        G_over = nx.DiGraph([(0, 1, {"weight": 1e200}), (1, 0, {"weight": 1e200})])
        G_over308 = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (1, 0, {"weight": 1.0}),
            ]
        )
        for G in (G_over, G_over308):
            for alg in (nx.hits, _hits_python):
                with pytest.raises(nx.PowerIterationFailedConvergence):
                    alg(G)

        # _hits_svd: h.sum() overflow must not warn or silently return all zeros.
        G_svd = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 1, {"weight": 1.0})])

        def fake_svds(*args, **kwargs):
            return (
                np.array([[1.0 / np.sqrt(2)], [1.0 / np.sqrt(2)]]),
                np.array([np.sqrt(2)]),
                np.array([[0.0, 1e308]]),
            )

        monkeypatch.setattr(sp.sparse.linalg, "svds", fake_svds)
        with pytest.raises(ValueError):
            _hits_svd(G_svd, normalized=True)


def test_hits_numpy_negative_weights_eigenvector_and_singular_pair():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Mixed-sign graph where Perron-Frobenius fails; np.abs breaks eigenvector/singular pair
        G = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (0, 2, {"weight": 1}),
                (1, 2, {"weight": -2}),
                (2, 1, {"weight": 1}),
            ]
        )
        A = nx.to_numpy_array(G)
        H = A @ A.T
        M = A.T @ A
        h_ref, a_ref = nx.hits(G, normalized=True, tol=1e-12)

        for normalized in (True, False):
            h, a = _hits_numpy(G, normalized=normalized)
            hv = np.array([h[n] for n in G])
            av = np.array([a[n] for n in G])

            # True eigenvectors of H = A @ A.T and M = A.T @ A
            Hh = H @ hv
            lam_h = (hv @ Hh) / (hv @ hv)
            assert np.linalg.norm(Hh - lam_h * hv) / np.linalg.norm(hv) < 1e-12

            Ma = M @ av
            lam_a = (av @ Ma) / (av @ av)
            assert np.linalg.norm(Ma - lam_a * av) / np.linalg.norm(av) < 1e-12

            # Consistent singular pair: A @ a || h and A.T @ h || a
            Aa = A @ av
            s1 = (hv @ Aa) / (hv @ hv)
            assert np.linalg.norm(Aa - s1 * hv) / np.linalg.norm(hv) < 1e-12

            ATh = A.T @ hv
            s2 = (av @ ATh) / (av @ av)
            assert np.linalg.norm(ATh - s2 * av) / np.linalg.norm(av) < 1e-12

            if normalized:
                for n in G:
                    assert h[n] == pytest.approx(h_ref[n], abs=1e-7)
                    assert a[n] == pytest.approx(a_ref[n], abs=1e-7)

        # N=1 negative self-loop must match power/svd/python for normalized=True and False
        for G_neg in (
            nx.DiGraph([("a", "a", {"weight": -2.0})]),
            nx.Graph([("a", "a", {"weight": -2.0})]),
            nx.MultiDiGraph(
                [("a", "a", {"weight": -3.0}), ("a", "a", {"weight": 1.0})]
            ),
        ):
            assert _hits_numpy(G_neg, normalized=True) == ({"a": 1.0}, {"a": 1.0})
            assert _hits_numpy(G_neg, normalized=False) == ({"a": 1.0}, {"a": -1.0})

        # Zero-sum authority/hub vectors raise ZeroDivisionError when normalized=True
        G_cancel_a = nx.DiGraph([(0, 1, {"weight": 1.0}), (0, 2, {"weight": -1.0})])
        G_cancel_h = nx.DiGraph([(0, 2, {"weight": 1.0}), (1, 2, {"weight": -1.0})])
        for G_cancel in (G_cancel_a, G_cancel_h):
            with pytest.raises(ZeroDivisionError):
                _hits_numpy(G_cancel, normalized=True)
            h_u, a_u = _hits_numpy(G_cancel, normalized=False)
            assert all(math.isfinite(v) for v in h_u.values())
            assert all(math.isfinite(v) for v in a_u.values())

        # Degenerate singular value with negative weights still produces a consistent pair
        G_deg = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 0, {"weight": -1.0})])
        A_deg = nx.to_numpy_array(G_deg)
        h_d, a_d = _hits_numpy(G_deg, normalized=False)
        hv_d = np.array([h_d[n] for n in G_deg])
        av_d = np.array([a_d[n] for n in G_deg])
        Aa_d = A_deg @ av_d
        s_d = (hv_d @ Aa_d) / (hv_d @ hv_d)
        assert np.linalg.norm(Aa_d - s_d * hv_d) / np.linalg.norm(hv_d) < 1e-12


def test_hits_svd_extreme_weights():
    base_edges = [(0, 1), (0, 2), (1, 2), (2, 0), (2, 2)]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph):
            G_ref = cls()
            for u, v in base_edges:
                G_ref.add_edge(u, v, weight=1.0)
            if G_ref.is_multigraph():
                G_ref.add_edge(0, 1, weight=1.0)
            h_ref, a_ref = _hits_svd(G_ref, normalized=True)

            for w in (1e154, 1e200, 1e-200, 5e-324, -1e154, -1e-200, -5e-324):
                G = cls()
                for u, v in base_edges:
                    G.add_edge(u, v, weight=w)
                if G.is_multigraph():
                    G.add_edge(0, 1, weight=w)
                for alg in (_hits_svd, partial(nx.hits, method="svd")):
                    h, a = alg(G, normalized=True)
                    for n in G:
                        assert h[n] == pytest.approx(h_ref[n], abs=1e-5)
                        assert a[n] == pytest.approx(a_ref[n], abs=1e-5)

        # Unnormalized extreme scales keep exact singular-pair relation h == A @ a.
        for w in (1e154, 1e200, 1e-200):
            G = nx.DiGraph([(u, v, {"weight": w}) for u, v in base_edges])
            A = nx.adjacency_matrix(G, nodelist=list(G), dtype=float)
            h_u, a_u = _hits_svd(G, normalized=False)
            hv = np.array([h_u[n] for n in G], dtype=float)
            av = np.array([a_u[n] for n in G], dtype=float)
            assert np.all(np.isfinite(hv))
            assert np.all(np.isfinite(av))
            assert np.linalg.norm(av) == pytest.approx(1.0, abs=1e-6)
            np.testing.assert_allclose(hv, A @ av, rtol=1e-6)


def test_hits_svd_1e308_normalized_no_overflow():
    base_edges = [(0, 1), (0, 2), (1, 2), (2, 0), (2, 2)]

    cases = []
    for cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph):
        G_ref = cls()
        G_big = cls()
        G_neg = cls()
        for u, v in base_edges:
            G_ref.add_edge(u, v, weight=1.0)
            G_big.add_edge(u, v, weight=1e308)
            G_neg.add_edge(u, v, weight=-1e308)
        cases.append((G_ref, G_big, G_neg))

    # MultiDiGraph with parallel edges summing cleanly to 1e308
    MDG_ref = nx.MultiDiGraph()
    MDG_big = nx.MultiDiGraph()
    MDG_neg = nx.MultiDiGraph()
    for u, v in base_edges:
        if (u, v) == (0, 1):
            for _ in range(2):
                MDG_ref.add_edge(u, v, weight=0.5)
                MDG_big.add_edge(u, v, weight=5e307)
                MDG_neg.add_edge(u, v, weight=-5e307)
        else:
            MDG_ref.add_edge(u, v, weight=1.0)
            MDG_big.add_edge(u, v, weight=1e308)
            MDG_neg.add_edge(u, v, weight=-1e308)
    cases.append((MDG_ref, MDG_big, MDG_neg))

    G_k5_ref = nx.complete_graph(5)
    nx.set_edge_attributes(G_k5_ref, 1.0, "weight")
    G_k5_big = nx.complete_graph(5)
    nx.set_edge_attributes(G_k5_big, 1e308, "weight")
    G_k5_neg = nx.complete_graph(5)
    nx.set_edge_attributes(G_k5_neg, -1e308, "weight")
    cases.append((G_k5_ref, G_k5_big, G_k5_neg))

    G_dstar_ref = nx.DiGraph([(0, i, {"weight": 1.0}) for i in range(1, 5)])
    G_dstar_big = nx.DiGraph([(0, i, {"weight": 1e308}) for i in range(1, 5)])
    G_dstar_neg = nx.DiGraph([(0, i, {"weight": -1e308}) for i in range(1, 5)])
    cases.append((G_dstar_ref, G_dstar_big, G_dstar_neg))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G_ref, G_big, G_neg in cases:
            h_ref, a_ref = nx.hits(G_ref, method="svd", normalized=True)
            for G_case in (G_big, G_neg):
                for alg in (_hits_svd, partial(nx.hits, method="svd")):
                    h, a = alg(G_case, normalized=True)
                    assert all(math.isfinite(v) for v in h.values())
                    assert all(math.isfinite(v) for v in a.values())
                    for n in G_case:
                        assert h[n] == pytest.approx(h_ref[n], abs=1e-5)
                        assert a[n] == pytest.approx(a_ref[n], abs=1e-5)

        # Undirected star_graph(4) has degenerate top singular value (sigma=2, mult 2);
        # verify finite normalized singular pair in the exact sigma=2 subspace.
        G_star_ref = nx.star_graph(4)
        nx.set_edge_attributes(G_star_ref, 1.0, "weight")
        A_star = nx.to_numpy_array(G_star_ref, nodelist=list(G_star_ref))
        nstart_star = {0: 2.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
        for w in (1e308, -1e308):
            G_star = nx.star_graph(4)
            nx.set_edge_attributes(G_star, w, "weight")
            for alg in (_hits_svd, partial(nx.hits, method="svd")):
                h, a = alg(G_star, nstart=nstart_star, normalized=True)
                hv = np.array([h[n] for n in G_star], dtype=float)
                av = np.array([a[n] for n in G_star], dtype=float)
                assert np.all(np.isfinite(hv))
                assert np.all(np.isfinite(av))
                assert hv.sum() == pytest.approx(1.0, abs=1e-10)
                assert av.sum() == pytest.approx(1.0, abs=1e-10)
                assert np.allclose(hv[1:], hv[1], atol=1e-10)
                assert np.allclose(av[1:], av[1], atol=1e-10)
                assert (
                    np.linalg.norm((A_star @ A_star.T) @ hv - 4.0 * hv)
                    / np.linalg.norm(hv)
                    < 1e-10
                )
                assert (
                    np.linalg.norm((A_star.T @ A_star) @ av - 4.0 * av)
                    / np.linalg.norm(av)
                    < 1e-10
                )
                Aa = A_star @ av
                scale = (hv @ Aa) / (hv @ hv)
                assert np.linalg.norm(Aa - scale * hv) / np.linalg.norm(hv) < 1e-10

        # Unnormalized 1e308 where A @ a overflows float64 still fails cleanly without warning
        G_k6_big = nx.complete_graph(6)
        nx.set_edge_attributes(G_k6_big, 1e308, "weight")
        for G_over in (G_dstar_big, G_k6_big):
            with pytest.raises(ValueError, match="finite"):
                nx.hits(G_over, method="svd", normalized=False)


def test_hits_svd_degenerate_uniform_nstart():
    """Uniform nstart on degenerate graphs must not raise ZeroDivisionError or explode."""
    regular_cases = [
        nx.path_graph(2),
        nx.cycle_graph(4),
        nx.complete_bipartite_graph(2, 2),
        nx.Graph([(0, 1), (2, 3)]),
        nx.MultiGraph(nx.cycle_graph(4)),
        nx.cycle_graph(3, create_using=nx.DiGraph),
        nx.Graph([(0, 0), (1, 1), (2, 2)]),
        nx.Graph([(0, 0), (1, 2)]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G in regular_cases:
            ns = dict.fromkeys(G, 1.0)
            expected = 1.0 / len(G)
            for _ in range(5):
                for alg in (partial(nx.hits, method="svd"), _hits_svd):
                    h, a = alg(G, nstart=ns, normalized=True)
                    for n in G:
                        assert math.isfinite(h[n])
                        assert math.isfinite(a[n])
                        assert h[n] == pytest.approx(expected, abs=1e-10)
                        assert a[n] == pytest.approx(expected, abs=1e-10)

        # Non-regular degenerate graphs with explicit uniform nstart remain
        # finite, non-negative, normalized, and deterministic across runs.
        for G in (nx.star_graph(4), nx.star_graph(9), nx.balanced_tree(2, 4)):
            ns = dict.fromkeys(G, 1.0)
            h_ref, a_ref = nx.hits(G, nstart=ns, method="svd")
            assert all(math.isfinite(v) and v >= 0.0 for v in h_ref.values())
            assert all(math.isfinite(v) and v >= 0.0 for v in a_ref.values())
            assert sum(h_ref.values()) == pytest.approx(1.0, abs=1e-12)
            assert sum(a_ref.values()) == pytest.approx(1.0, abs=1e-12)
            for _ in range(10):
                h, a = nx.hits(G, nstart=ns, method="svd")
                for n in G:
                    assert h[n] == pytest.approx(h_ref[n], abs=1e-12)
                    assert a[n] == pytest.approx(a_ref[n], abs=1e-12)


def test_hits_svd_bipartite_default_nstart_nonnegative_and_deterministic():
    """Repeated default nstart=None runs on bipartite/degenerate graphs match power_iteration."""
    cases = [
        (nx.path_graph(2), 100),
        (nx.path_graph(10), 100),
        (nx.path_graph(20), 2000),
        (nx.grid_2d_graph(5, 5), 500),
        (nx.balanced_tree(2, 4), 500),
        (nx.cycle_graph(20), 100),
        (nx.star_graph(9), 100),
        (nx.cycle_graph(3, create_using=nx.DiGraph), 100),
        (nx.Graph([(0, 1), (2, 3)]), 100),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G, pi_max_iter in cases:
            hp, ap = nx.hits(
                G, max_iter=pi_max_iter, tol=1e-12, method="power_iteration"
            )
            for _ in range(20):
                h, a = nx.hits(G, method="svd")
                assert all(math.isfinite(v) and v >= 0.0 for v in h.values())
                assert all(math.isfinite(v) and v >= 0.0 for v in a.values())
                assert sum(h.values()) == pytest.approx(1.0, abs=1e-12)
                assert sum(a.values()) == pytest.approx(1.0, abs=1e-12)
                for n in G:
                    assert h[n] == pytest.approx(hp[n], abs=1e-6)
                    assert a[n] == pytest.approx(ap[n], abs=1e-6)


def test_hits_svd_degenerate_edge_cases_and_fast_path(monkeypatch):
    from networkx.algorithms.link_analysis import hits_alg

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # MultiGraph with cancelling parallel edges plus zero-weight edge
        MG = nx.MultiGraph(nx.cycle_graph(4))
        MG.add_edge(0, 2, weight=5.0)
        MG.add_edge(0, 2, weight=-5.0)
        MG.add_edge(1, 3, weight=0.0)
        MDG = nx.MultiDiGraph(nx.cycle_graph(3, create_using=nx.DiGraph))
        MDG.add_edge(0, 2, weight=3.0)
        MDG.add_edge(0, 2, weight=-3.0)
        for G in (MG, MDG):
            expected = 1.0 / len(G)
            A = nx.adjacency_matrix(G, nodelist=list(G), dtype=float)
            for ns in (None, dict.fromkeys(G, 1.0)):
                h, a = nx.hits(G, nstart=ns, method="svd", normalized=True)
                for n in G:
                    assert h[n] == pytest.approx(expected, abs=1e-10)
                    assert a[n] == pytest.approx(expected, abs=1e-10)
                hu, au = nx.hits(G, nstart=ns, method="svd", normalized=False)
                hv = np.array([hu[n] for n in G], dtype=float)
                av = np.array([au[n] for n in G], dtype=float)
                assert np.all(hv >= 0.0)
                assert np.all(av >= 0.0)
                assert np.linalg.norm(av) == pytest.approx(1.0, abs=1e-12)
                np.testing.assert_allclose(hv, A @ av, atol=1e-12)

        # Disconnected components with equal top singular value (sigma=2) and isolated nodes
        G_iso = nx.disjoint_union(nx.cycle_graph(4), nx.star_graph(4))
        G_iso.add_nodes_from(["iso1", "iso2"])
        hp, ap = nx.hits(G_iso, tol=1e-12, method="power_iteration")
        h, a = nx.hits(G_iso, method="svd")
        for n in G_iso:
            assert h[n] == pytest.approx(hp[n], abs=1e-6)
            assert a[n] == pytest.approx(ap[n], abs=1e-6)
        assert h["iso1"] == 0.0 and a["iso1"] == 0.0
        assert h["iso2"] == 0.0 and a["iso2"] == 0.0

        # Explicit nstart supported only on a subdominant component still returns
        # a valid non-negative normalized singular pair in the top sigma=2 subspace.
        G_cp = nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(2))
        ns_sub = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: 1.0}
        for _ in range(10):
            h_cp, a_cp = nx.hits(G_cp, nstart=ns_sub, method="svd")
            assert all(math.isfinite(v) and v >= 0.0 for v in h_cp.values())
            assert all(math.isfinite(v) and v >= 0.0 for v in a_cp.values())
            assert sum(h_cp.values()) == pytest.approx(1.0, abs=1e-12)
            assert sum(a_cp.values()) == pytest.approx(1.0, abs=1e-12)
            assert h_cp[0] == pytest.approx(h_cp[2], abs=1e-10)
            assert h_cp[1] == pytest.approx(h_cp[3], abs=1e-10)
            assert a_cp[0] == pytest.approx(h_cp[1], abs=1e-10)
            assert a_cp[1] == pytest.approx(h_cp[0], abs=1e-10)
            assert a_cp[2] == pytest.approx(h_cp[1], abs=1e-10)
            assert a_cp[3] == pytest.approx(h_cp[0], abs=1e-10)
            for n in (4, 5):
                assert h_cp[n] == pytest.approx(0.0, abs=1e-12)
                assert a_cp[n] == pytest.approx(0.0, abs=1e-12)

        # Reordered asymmetric nstart keys on a degenerate graph yield identical output
        G_c4 = nx.cycle_graph(4)
        ns_a = {0: 4.0, 1: 1.0, 2: 2.0, 3: 3.0}
        ns_b = {3: 3.0, 1: 1.0, 2: 2.0, 0: 4.0}
        ha, aa = nx.hits(G_c4, nstart=ns_a, method="svd")
        hb, ab = nx.hits(G_c4, nstart=ns_b, method="svd")
        for n in G_c4:
            assert ha[n] == pytest.approx(hb[n], abs=1e-12)
            assert aa[n] == pytest.approx(ab[n], abs=1e-12)

        # Boundary and extreme same-sign weights (including all-negative) on cycle_graph(4)
        for w in (
            -1.0,
            1e149,
            1e-149,
            -1e149,
            -1e-149,
            1e150,
            1e-150,
            1e308,
            -1e308,
            5e-324,
        ):
            Gw = nx.Graph([(u, v, {"weight": w}) for u, v in G_c4.edges()])
            for ns in (None, dict.fromkeys(Gw, 1.0)):
                hw, aw = nx.hits(Gw, nstart=ns, method="svd", normalized=True)
                for n in Gw:
                    assert hw[n] == pytest.approx(0.25, abs=1e-10)
                    assert aw[n] == pytest.approx(0.25, abs=1e-10)

        # All-negative weights with normalized=False keep h >= 0, a <= 0, and h == A @ a
        G_allneg = nx.Graph([(u, v, {"weight": -2.0}) for u, v in G_c4.edges()])
        A_neg = nx.adjacency_matrix(G_allneg, nodelist=list(G_allneg), dtype=float)
        hn, an = nx.hits(G_allneg, method="svd", normalized=False)
        hvn = np.array([hn[n] for n in G_allneg], dtype=float)
        avn = np.array([an[n] for n in G_allneg], dtype=float)
        assert np.all(hvn >= 0.0)
        assert np.all(avn <= 0.0)
        assert np.linalg.norm(avn) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(hvn, A_neg @ avn, atol=1e-12)

        # Non-degenerate graph stays on the single svds fast path without Lanczos fallback
        G_nd = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 0), (2, 3), (3, 1), (3, 3)])
        hp_nd, ap_nd = nx.hits(G_nd, tol=1e-12, method="power_iteration")

        def fail_fallback(*args, **kwargs):
            raise AssertionError(
                "Lanczos fallback should not run on non-degenerate graph"
            )

        monkeypatch.setattr(hits_alg, "_lanczos_right_singular", fail_fallback)
        h_nd, a_nd = nx.hits(G_nd, method="svd", tol=1e-10)
        for n in G_nd:
            assert h_nd[n] == pytest.approx(hp_nd[n], abs=1e-8)
            assert a_nd[n] == pytest.approx(ap_nd[n], abs=1e-8)

        # tol=0 (machine precision) works without error on degenerate graphs
        monkeypatch.undo()
        h_t0, a_t0 = nx.hits(G_c4, tol=0, method="svd")
        for n in G_c4:
            assert h_t0[n] == pytest.approx(0.25, abs=1e-12)
            assert a_t0[n] == pytest.approx(0.25, abs=1e-12)


def test_hits_svd_small_gap_and_quadratic_lanczos_tol(monkeypatch):
    """Small-gap graphs stay accurate without false-positive degeneracy fallbacks."""
    from networkx.algorithms.link_analysis import hits_alg

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # P120 + P120 (gap=1e-6, self-loops 0.01 / 0.009): must not regress to
        # PowerIterationFailedConvergence across tight tolerances including tol=0.
        G1 = nx.path_graph(120)
        nx.set_edge_attributes(G1, 1.0 + 1e-6, "weight")
        G1.add_edge(0, 0, weight=0.01)
        G2 = nx.path_graph(120)
        nx.set_edge_attributes(G2, 1.0, "weight")
        G2.add_edge(0, 0, weight=0.009)
        G_p120 = nx.disjoint_union(G1, G2)
        for tol in (0, 1e-12, 1e-10, 1e-8):
            h, a = nx.hits(G_p120, method="svd", tol=tol, max_iter=100)
            assert sum(h[i] for i in range(120, 240)) < 1e-8
            assert sum(a[i] for i in range(120, 240)) < 1e-8
            assert all(
                math.isfinite(v) and v >= 0.0 for v in (*h.values(), *a.values())
            )

        # K5 + K5(1 - 1e-9): subdominant mass must stay tiny (not 0.500 from j=0 exit).
        K1 = nx.complete_graph(5)
        nx.set_edge_attributes(K1, 1.0, "weight")
        K2 = nx.complete_graph(5)
        nx.set_edge_attributes(K2, 1.0 - 1e-9, "weight")
        G_k5 = nx.disjoint_union(K1, K2)
        hk, ak = nx.hits(G_k5, method="svd", tol=1e-8, max_iter=100)
        assert sum(hk[i] for i in range(5, 10)) < 1e-6
        assert sum(ak[i] for i in range(5, 10)) < 1e-6
        # Direct Lanczos call must also avoid premature j == 0 exit.
        A_k5 = nx.adjacency_matrix(G_k5, nodelist=list(G_k5), dtype=float)
        v0_k5 = hits_alg._default_svd_v0(A_k5, len(G_k5))
        a_l = hits_alg._lanczos_right_singular(A_k5, v0_k5, 4.0, 100, 1e-8)
        assert a_l is not None
        assert np.abs(a_l[5:]).sum() / np.abs(a_l).sum() < 1e-6

        # Connected bipartite P100 -- P100 (gap=1e-4, bridge=1e-6): stays accurate
        # at coarse and tight tolerances, and normalized=False is oriented >= 0.
        P1 = nx.path_graph(100)
        nx.set_edge_attributes(P1, 1.0 + 1e-4, "weight")
        P2 = nx.path_graph(100)
        nx.set_edge_attributes(P2, 1.0, "weight")
        G_p100 = nx.disjoint_union(P1, P2)
        G_p100.add_edge(99, 100, weight=1e-6)
        A_p100 = nx.adjacency_matrix(G_p100, nodelist=list(G_p100), dtype=float)
        for tol, max_sub in ((1e-3, 2e-5), (1e-4, 1e-6)):
            hp, ap = nx.hits(G_p100, method="svd", tol=tol, max_iter=100)
            assert sum(hp[i] for i in range(100, 200)) < max_sub
            assert sum(ap[i] for i in range(100, 200)) < max_sub
            assert all(v >= 0.0 for v in (*hp.values(), *ap.values()))
            hu, au = nx.hits(
                G_p100, method="svd", tol=tol, max_iter=100, normalized=False
            )
            hv = np.array([hu[i] for i in range(200)], dtype=float)
            av = np.array([au[i] for i in range(200)], dtype=float)
            assert np.all(hv >= 0.0)
            assert np.all(av >= 0.0)
            assert np.linalg.norm(av) == pytest.approx(1.0, abs=1e-12)
            np.testing.assert_allclose(hv, A_p100 @ av, atol=1e-12)

        # P150 + P150 (gap=1e-4, tol=1e-6, max_iter=300)
        Q1 = nx.path_graph(150)
        nx.set_edge_attributes(Q1, 1.0 + 1e-4, "weight")
        Q2 = nx.path_graph(150)
        nx.set_edge_attributes(Q2, 1.0, "weight")
        G_p150 = nx.disjoint_union(Q1, Q2)
        hq, aq = nx.hits(G_p150, method="svd", tol=1e-6, max_iter=300)
        assert sum(hq[i] for i in range(150, 300)) < 1e-9
        assert sum(aq[i] for i in range(150, 300)) < 1e-9

        # Power-iteration fallback converges at tol=0 (no strict `< 0` stall).
        monkeypatch.setattr(
            hits_alg, "_lanczos_right_singular", lambda *args, **kwargs: None
        )
        G_c4 = nx.cycle_graph(4)
        hc, ac = nx.hits(G_c4, method="svd", tol=0, max_iter=20)
        for n in G_c4:
            assert hc[n] == pytest.approx(0.25, abs=1e-12)
            assert ac[n] == pytest.approx(0.25, abs=1e-12)

        # Small caller max_iter (< 20) is forwarded to Lanczos without inflating to 20.
        seen_steps = []
        monkeypatch.undo()
        real_lanczos = hits_alg._lanczos_right_singular

        def spy_lanczos(A, v0, sigma, max_steps, tol):
            seen_steps.append(max_steps)
            return real_lanczos(A, v0, sigma, max_steps, tol)

        def fake_svds_mixed(*args, **kwargs):
            return (
                np.zeros((4, 1)),
                np.array([2.0]),
                np.array([[0.5, -0.5, 0.5, -0.5]]),
            )

        monkeypatch.setattr(sp.sparse.linalg, "svds", fake_svds_mixed)
        monkeypatch.setattr(hits_alg, "_lanczos_right_singular", spy_lanczos)
        nx.hits(G_c4, method="svd", max_iter=5, nstart=dict.fromkeys(G_c4, 1.0))
        assert seen_steps == [5]

        # Single-sign-dominant svds solution is retained if fallback fails to converge
        # or yields a materially worse eigenresidual.
        G_pair = nx.Graph([(0, 1), (2, 3)])
        a_dom = np.array([0.707, 0.707, -0.002, -0.002], dtype=float)
        a_dom /= np.linalg.norm(a_dom)

        def fake_svds_dom(*args, **kwargs):
            return np.zeros((4, 1)), np.array([1.0]), a_dom.reshape(1, 4)

        monkeypatch.setattr(sp.sparse.linalg, "svds", fake_svds_dom)
        monkeypatch.setattr(
            hits_alg, "_lanczos_right_singular", lambda *args, **kwargs: None
        )
        h_keep, a_keep = nx.hits(G_pair, method="svd", max_iter=1, tol=1e-12)
        expected_keep = a_dom / a_dom.sum()
        assert all(math.isfinite(v) for v in (*h_keep.values(), *a_keep.values()))
        for i in range(4):
            assert a_keep[i] == pytest.approx(expected_keep[i], abs=1e-12)

        # Worse residual fallback on single-sign-dominant svds (|sum|/l1 > 0.99)
        bad_fb = np.array([0.8, 0.5, 0.2, 0.1], dtype=float)
        bad_fb /= np.linalg.norm(bad_fb)
        G_skew = nx.Graph([(0, 1, {"weight": 1.0}), (2, 3, {"weight": 0.5})])
        monkeypatch.setattr(
            hits_alg, "_lanczos_right_singular", lambda *args, **kwargs: bad_fb
        )
        _, a_res = nx.hits(G_skew, method="svd", max_iter=10, tol=1e-8)
        for i in range(4):
            assert a_res[i] == pytest.approx(expected_keep[i], abs=1e-12)


def test_hits_svd_mixed_sign_nstart_and_signed_zeros():
    """Mixed-sign nstart on degenerate graphs retries default v0 and avoids -0.0."""
    cases = [
        (nx.DiGraph([(0, 1), (2, 3)]), {0: 1, 1: 1, 2: -1, 3: -0.999999999999}),
        (nx.DiGraph([(0, 1), (2, 3)]), {0: 2, 1: 1, 2: -1, 3: -1}),
        (nx.Graph([(0, 1), (2, 3)]), {0: 1, 1: 1, 2: -1, 3: -0.999999999999}),
        (nx.cycle_graph(4), {0: 1, 1: -1, 2: 1, 3: 0}),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G, ns in cases:
            for _ in range(20):
                for normalized in (True, False):
                    h, a = nx.hits(G, method="svd", nstart=ns, normalized=normalized)
                    for val in (*h.values(), *a.values()):
                        assert math.isfinite(val)
                        assert val >= 0.0
                        if val == 0.0:
                            assert math.copysign(1.0, val) > 0.0
                    if normalized:
                        assert sum(h.values()) == pytest.approx(1.0, abs=1e-12)
                        assert sum(a.values()) == pytest.approx(1.0, abs=1e-12)

        # Verify no negative zeros on DiGraph([(0, 1), (2, 3)]) for +/- weights.
        for w in (1.0, -1.0):
            DG = nx.DiGraph([(0, 1, {"weight": w}), (2, 3, {"weight": w})])
            for ns in (None, dict.fromkeys(DG, 1.0)):
                for normalized in (True, False):
                    h, a = nx.hits(DG, method="svd", nstart=ns, normalized=normalized)
                    for val in (*h.values(), *a.values()):
                        if val == 0.0:
                            assert math.copysign(1.0, val) > 0.0
