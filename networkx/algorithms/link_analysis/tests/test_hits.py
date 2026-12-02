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
