import random
import warnings
from decimal import Decimal

import pytest

import networkx as nx
from networkx.algorithms.link_analysis.pagerank_alg import (
    _pagerank_numpy,
    _pagerank_python,
    _pagerank_scipy,
)
from networkx.classes.tests import dispatch_interface

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

# Example from
# A. Langville and C. Meyer, "A survey of eigenvector methods of web
# information retrieval."  http://citeseer.ist.psu.edu/713792.html


class TestPageRank:
    @classmethod
    def setup_class(cls):
        G = nx.DiGraph()
        edges = [
            (1, 2),
            (1, 3),
            # 2 is a dangling node
            (3, 1),
            (3, 2),
            (3, 5),
            (4, 5),
            (4, 6),
            (5, 4),
            (5, 6),
            (6, 4),
        ]
        G.add_edges_from(edges)
        cls.G = G
        cls.G.pagerank = dict(
            zip(
                sorted(G),
                [
                    0.03721197,
                    0.05395735,
                    0.04150565,
                    0.37508082,
                    0.20599833,
                    0.28624589,
                ],
            )
        )
        cls.dangling_node_index = 1
        cls.dangling_edges = {1: 2, 2: 3, 3: 0, 4: 0, 5: 0, 6: 0}
        cls.G.dangling_pagerank = dict(
            zip(
                sorted(G),
                [0.10844518, 0.18618601, 0.0710892, 0.2683668, 0.15919783, 0.20671497],
            )
        )

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python))
    def test_pagerank(self, alg):
        G = self.G
        p = alg(G, alpha=0.9, tol=1.0e-08)
        for n in G:
            assert p[n] == pytest.approx(G.pagerank[n], abs=1e-4)

        nstart = {n: random.random() for n in G}
        p = alg(G, alpha=0.9, tol=1.0e-08, nstart=nstart)
        for n in G:
            assert p[n] == pytest.approx(G.pagerank[n], abs=1e-4)

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python))
    def test_pagerank_max_iter(self, alg):
        with pytest.raises(nx.PowerIterationFailedConvergence):
            alg(self.G, max_iter=0)

    def test_numpy_pagerank(self):
        G = self.G
        p = _pagerank_numpy(G, alpha=0.9)
        for n in G:
            assert p[n] == pytest.approx(G.pagerank[n], abs=1e-4)

    def test_google_matrix(self):
        G = self.G
        M = nx.google_matrix(G, alpha=0.9, nodelist=sorted(G))
        _, ev = np.linalg.eig(M.T)
        p = ev[:, 0] / ev[:, 0].sum()
        for a, b in zip(p, self.G.pagerank.values()):
            assert a == pytest.approx(b, abs=1e-7)

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python, _pagerank_numpy))
    def test_personalization(self, alg):
        G = nx.complete_graph(4)
        personalize = {0: 1, 1: 1, 2: 4, 3: 4}
        answer = {
            0: 0.23246732615667579,
            1: 0.23246732615667579,
            2: 0.267532673843324,
            3: 0.2675326738433241,
        }
        p = alg(G, alpha=0.85, personalization=personalize)
        for n in G:
            assert p[n] == pytest.approx(answer[n], abs=1e-4)

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python, nx.google_matrix))
    def test_zero_personalization_vector(self, alg):
        G = nx.complete_graph(4)
        personalize = {0: 0, 1: 0, 2: 0, 3: 0}
        pytest.raises(ZeroDivisionError, alg, G, personalization=personalize)

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python))
    def test_one_nonzero_personalization_value(self, alg):
        G = nx.complete_graph(4)
        personalize = {0: 0, 1: 0, 2: 0, 3: 1}
        answer = {
            0: 0.22077931820379187,
            1: 0.22077931820379187,
            2: 0.22077931820379187,
            3: 0.3376620453886241,
        }
        p = alg(G, alpha=0.85, personalization=personalize)
        for n in G:
            assert p[n] == pytest.approx(answer[n], abs=1e-4)

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python))
    def test_incomplete_personalization(self, alg):
        G = nx.complete_graph(4)
        personalize = {3: 1}
        answer = {
            0: 0.22077931820379187,
            1: 0.22077931820379187,
            2: 0.22077931820379187,
            3: 0.3376620453886241,
        }
        p = alg(G, alpha=0.85, personalization=personalize)
        for n in G:
            assert p[n] == pytest.approx(answer[n], abs=1e-4)

    def test_dangling_matrix(self):
        """
        Tests that the google_matrix doesn't change except for the dangling
        nodes.
        """
        G = self.G
        dangling = self.dangling_edges
        dangling_sum = sum(dangling.values())
        M1 = nx.google_matrix(G, personalization=dangling)
        M2 = nx.google_matrix(G, personalization=dangling, dangling=dangling)
        for i in range(len(G)):
            for j in range(len(G)):
                if i == self.dangling_node_index and (j + 1) in dangling:
                    assert M2[i, j] == pytest.approx(
                        dangling[j + 1] / dangling_sum, abs=1e-4
                    )
                else:
                    assert M2[i, j] == pytest.approx(M1[i, j], abs=1e-4)

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python, _pagerank_numpy))
    def test_dangling_pagerank(self, alg):
        pr = alg(self.G, dangling=self.dangling_edges)
        for n in self.G:
            assert pr[n] == pytest.approx(self.G.dangling_pagerank[n], abs=1e-4)

    def test_empty(self):
        G = nx.Graph()
        assert nx.pagerank(G) == {}
        assert _pagerank_python(G) == {}
        assert _pagerank_numpy(G) == {}
        assert nx.google_matrix(G).shape == (0, 0)

    @pytest.mark.parametrize("alg", (nx.pagerank, _pagerank_python))
    def test_multigraph(self, alg):
        G = nx.MultiGraph()
        G.add_edges_from([(1, 2), (1, 2), (1, 2), (2, 3), (2, 3), ("3", 3), ("3", 3)])
        answer = {
            1: 0.21066048614468322,
            2: 0.3395308825985378,
            3: 0.28933951385531687,
            "3": 0.16046911740146227,
        }
        p = alg(G)
        for n in G:
            assert p[n] == pytest.approx(answer[n], abs=1e-4)


class TestPageRankScipy(TestPageRank):
    def test_scipy_pagerank(self):
        G = self.G
        p = _pagerank_scipy(G, alpha=0.9, tol=1.0e-08)
        for n in G:
            assert p[n] == pytest.approx(G.pagerank[n], abs=1e-4)
        personalize = {n: random.random() for n in G}
        p = _pagerank_scipy(G, alpha=0.9, tol=1.0e-08, personalization=personalize)

        nstart = {n: random.random() for n in G}
        p = _pagerank_scipy(G, alpha=0.9, tol=1.0e-08, nstart=nstart)
        for n in G:
            assert p[n] == pytest.approx(G.pagerank[n], abs=1e-4)

    def test_scipy_pagerank_max_iter(self):
        with pytest.raises(nx.PowerIterationFailedConvergence):
            _pagerank_scipy(self.G, max_iter=0)

    def test_dangling_scipy_pagerank(self):
        pr = _pagerank_scipy(self.G, dangling=self.dangling_edges)
        for n in self.G:
            assert pr[n] == pytest.approx(self.G.dangling_pagerank[n], abs=1e-4)

    def test_empty_scipy(self):
        G = nx.Graph()
        assert _pagerank_scipy(G) == {}


def test_google_matrix_subset_and_empty_nodelist():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        M_empty = nx.google_matrix(G, nodelist=[])
        assert M_empty.shape == (0, 0)
        assert np.issubdtype(M_empty.dtype, np.floating)

        subset = [0, 1]
        M_sub = nx.google_matrix(G, alpha=0.85, nodelist=subset)
        M_expected = nx.google_matrix(G.subgraph(subset), alpha=0.85, nodelist=subset)
        assert M_sub.shape == (2, 2)
        np.testing.assert_allclose(M_sub, M_expected)

        M_sub_vec = nx.google_matrix(
            G,
            alpha=0.85,
            nodelist=subset,
            personalization={0: 3, 1: 1, 2: 100},
            dangling={0: 1, 1: 3, 2: 50},
        )
        M_vec_expected = nx.google_matrix(
            G.subgraph(subset),
            alpha=0.85,
            nodelist=subset,
            personalization={0: 3, 1: 1},
            dangling={0: 1, 1: 3},
        )
        np.testing.assert_allclose(M_sub_vec, M_vec_expected)


def test_pagerank_weight_none_ignores_none_attr():
    all_pr_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python, _pagerank_numpy)
    base_edges = [(0, 1), (0, 2), (1, 2), (2, 0)]

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for cls in (nx.DiGraph, nx.Graph, nx.MultiDiGraph, nx.MultiGraph):
            G = cls(base_edges)
            if G.is_multigraph():
                G.add_edge(0, 1)
            G_poison = G.copy()
            G_poison_nan = G.copy()
            if G.is_multigraph():
                G_poison[0][1][0][None] = 999.0
                G_poison_nan[0][1][0][None] = float("nan")
            else:
                G_poison[0][1][None] = 999.0
                G_poison_nan[0][1][None] = float("nan")

            for alg in all_pr_algs:
                expected = alg(G, weight=None)
                for poisoned in (G_poison, G_poison_nan):
                    got = alg(poisoned, weight=None)
                    for n in G:
                        assert got[n] == pytest.approx(expected[n], abs=1e-7)

            M_expected = nx.google_matrix(G, weight=None)
            for poisoned in (G_poison, G_poison_nan):
                np.testing.assert_allclose(
                    nx.google_matrix(poisoned, weight=None), M_expected
                )

        # Empty string weight key "" must still be looked up, not treated as None
        G_empty_key = nx.DiGraph(
            [
                (0, 1, {"": 5.0}),
                (0, 2, {"": 1.0}),
                (1, 2, {"": 1.0}),
                (2, 0, {"": 1.0}),
            ]
        )
        G_std_key = nx.DiGraph(
            [
                (0, 1, {"weight": 5.0}),
                (0, 2, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        for alg in all_pr_algs:
            got = alg(G_empty_key, weight="")
            expected = alg(G_std_key, weight="weight")
            unweighted = alg(G_empty_key, weight=None)
            for n in G_empty_key:
                assert got[n] == pytest.approx(expected[n], abs=1e-7)
            assert any(abs(got[n] - unweighted[n]) > 1e-2 for n in G_empty_key)
        np.testing.assert_allclose(
            nx.google_matrix(G_empty_key, weight=""),
            nx.google_matrix(G_std_key, weight="weight"),
        )


def test_pagerank_zero_sum_dangling_and_nstart():
    G = nx.DiGraph([(0, 1), (1, 2)])
    zero_vecs = [
        {0: 0, 1: 0, 2: 0},
        {},
        {0: 1, 1: -1, 2: 0},
        {99: 5},
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for vec in zero_vecs:
            for alg in (
                nx.pagerank,
                _pagerank_scipy,
                _pagerank_python,
                _pagerank_numpy,
                nx.google_matrix,
            ):
                with pytest.raises(ZeroDivisionError):
                    alg(G, dangling=vec)

            for alg in (nx.pagerank, _pagerank_scipy, _pagerank_python):
                with pytest.raises(ZeroDivisionError):
                    alg(G, nstart=vec)


def test_pagerank_python_vector_projection_and_decimal_parity():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (1, 3)])
    p_extra = {0: 1, 2: 3, 999: 1000}
    d_extra = {1: 2, 3: 4, 999: 1000}

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for nstart in ({0: 2}, {0: 2, 999: 500}):
            pr_py = _pagerank_python(
                G, personalization=p_extra, dangling=d_extra, nstart=nstart, tol=1e-9
            )
            pr_sp = nx.pagerank(
                G, personalization=p_extra, dangling=d_extra, nstart=nstart, tol=1e-9
            )
            pr_np = _pagerank_numpy(G, personalization=p_extra, dangling=d_extra)
            for n in G:
                assert pr_py[n] == pytest.approx(pr_sp[n], abs=1e-6)
                assert pr_py[n] == pytest.approx(pr_np[n], abs=1e-6)

        for alg in (
            nx.pagerank,
            _pagerank_scipy,
            _pagerank_python,
            _pagerank_numpy,
            nx.google_matrix,
        ):
            with pytest.raises(ZeroDivisionError):
                alg(G, personalization={999: 1})

        Gd = nx.DiGraph()
        Gd.add_edge(0, 1, weight=Decimal("1.5"))
        Gd.add_edge(0, 2, weight=Decimal("0.5"))
        Gd.add_edge(1, 2, weight=Decimal("2.0"))
        Gd.add_edge(2, 0, weight=Decimal("1.0"))
        Gd.add_edge(2, 3, weight=Decimal("3.0"))

        p_dec = {0: Decimal("1.5"), 2: Decimal("0.5")}
        d_dec = {1: Decimal("2.0"), 3: Decimal("1.0")}
        ns_dec = {0: Decimal("1.0"), 1: Decimal("2.0")}

        pr_py_d = _pagerank_python(
            Gd, personalization=p_dec, dangling=d_dec, nstart=ns_dec, tol=1e-9
        )
        pr_sp_d = nx.pagerank(
            Gd, personalization=p_dec, dangling=d_dec, nstart=ns_dec, tol=1e-9
        )
        pr_np_d = _pagerank_numpy(Gd, personalization=p_dec, dangling=d_dec)
        for n in Gd:
            assert pr_py_d[n] == pytest.approx(pr_sp_d[n], abs=1e-6)
            assert pr_py_d[n] == pytest.approx(pr_np_d[n], abs=1e-6)


def test_pagerank_nonfinite_and_none_weights():
    all_algs = (
        nx.pagerank,
        _pagerank_scipy,
        _pagerank_python,
        _pagerank_numpy,
        nx.google_matrix,
    )
    iter_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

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

        # Duplicate/subset nodelist cold error path must only inspect subgraph edges
        G_sub_err = nx.DiGraph(
            [
                (0, 1, {"weight": float("nan")}),
                (2, 3, {"weight": None}),
            ]
        )
        with pytest.raises(ValueError):
            nx.google_matrix(G_sub_err, nodelist=[0, 1])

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

        G_ok = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
        for bad_val in (float("nan"), float("inf"), float("-inf"), Decimal("sNaN")):
            for alg in all_algs:
                with pytest.raises(ValueError):
                    alg(G_ok, alpha=bad_val)
                with pytest.raises(ValueError):
                    alg(G_ok, personalization={0: bad_val, 1: 1.0})
                with pytest.raises(ValueError):
                    alg(G_ok, dangling={0: bad_val, 1: 1.0})
            for alg in iter_algs:
                with pytest.raises(ValueError):
                    alg(G_ok, nstart={0: bad_val, 1: 1.0})

        for alg in all_algs:
            with pytest.raises(TypeError):
                alg(G_ok, personalization={0: None, 1: 1.0})
            with pytest.raises(TypeError):
                alg(G_ok, dangling={0: None, 1: 1.0})
        for alg in iter_algs:
            with pytest.raises(TypeError):
                alg(G_ok, nstart={0: None, 1: 1.0})

        # Finite negative weights and negative vectors with non-zero sum must remain valid
        G_neg = nx.DiGraph(
            [
                (0, 1, {"weight": -2.0}),
                (0, 2, {"weight": -1.0}),
                (1, 0, {"weight": -1.0}),
                (1, 2, {"weight": -1.0}),
                (2, 0, {"weight": -1.0}),
                (2, 3, {"weight": -1.0}),
            ]
        )
        p_neg = {0: -3.0, 1: 1.0, 2: -2.0, 3: 0.0}
        d_neg = {0: -2.0, 1: -1.0, 2: 0.0, 3: 0.0}
        pr_sp = nx.pagerank(G_neg, personalization=p_neg, dangling=d_neg, tol=1e-9)
        pr_py = _pagerank_python(G_neg, personalization=p_neg, dangling=d_neg, tol=1e-9)
        pr_np = _pagerank_numpy(G_neg, personalization=p_neg, dangling=d_neg)
        M_neg = nx.google_matrix(G_neg, personalization=p_neg, dangling=d_neg)
        assert np.all(np.isfinite(M_neg))
        for n in G_neg:
            assert pr_py[n] == pytest.approx(pr_sp[n], abs=1e-6)
            assert pr_np[n] == pytest.approx(pr_sp[n], abs=1e-6)


@pytest.mark.parametrize(
    "alg",
    (nx.pagerank, _pagerank_scipy, _pagerank_python, _pagerank_numpy, nx.google_matrix),
)
def test_pagerank_overflow_vectors_and_weights(alg):
    G_ok = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Finite vectors whose sum overflows to +-inf must raise ValueError without RuntimeWarning
        for over_vec in ({0: 1e308, 1: 1e308}, {0: -1e308, 1: -1e308}):
            with pytest.raises(ValueError):
                alg(G_ok, personalization=over_vec)
            with pytest.raises(ValueError):
                alg(G_ok, dangling=over_vec)
            if alg in (nx.pagerank, _pagerank_scipy, _pagerank_python):
                with pytest.raises(ValueError):
                    alg(G_ok, nstart=over_vec)

        # Parallel edge overflow (1e308 + 1e308) and inf + -inf on Multi(Di)Graph
        for cls in (nx.MultiDiGraph, nx.MultiGraph):
            for w1, w2 in ((1e308, 1e308), (float("inf"), float("-inf"))):
                G_par = cls()
                G_par.add_edge(0, 1, weight=w1)
                G_par.add_edge(0, 1, weight=w2)
                G_par.add_edge(1, 0, weight=1.0)
                with pytest.raises(ValueError):
                    alg(G_par)

        # Parallel overflow masked by negative neighbor edge on MultiDiGraph
        G_par_cancel = nx.MultiDiGraph(
            [
                (0, 2, {"weight": -1e308}),
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (1, 0, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        with pytest.raises(ValueError):
            alg(G_par_cancel)

        # Simple DiGraph/Graph row-sum overflow (1e308 + 1e308)
        G_di_over = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (1, 0, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        G_undir_over = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        for G_row_over in (G_di_over, G_undir_over):
            with pytest.raises(ValueError):
                alg(G_row_over)


def test_pagerank_narrow_numpy_mixed_decimal_and_extreme_weights():
    all_pr_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python, _pagerank_numpy)
    all_algs = (*all_pr_algs, nx.google_matrix)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Narrow NumPy scalars and mixed Decimal/float weights on simple DiGraph
        cases = [
            (
                nx.DiGraph(
                    [
                        (0, 1, {"weight": np.float32(3e38)}),
                        (0, 2, {"weight": np.float32(3e38)}),
                        (1, 0, {"weight": 1.0}),
                        (2, 0, {"weight": 1.0}),
                    ]
                ),
                nx.DiGraph(
                    [
                        (0, 1, {"weight": float(np.float32(3e38))}),
                        (0, 2, {"weight": float(np.float32(3e38))}),
                        (1, 0, {"weight": 1.0}),
                        (2, 0, {"weight": 1.0}),
                    ]
                ),
            ),
            (
                nx.DiGraph(
                    [
                        (0, 1, {"weight": np.int8(100)}),
                        (0, 2, {"weight": np.int8(100)}),
                        (1, 0, {"weight": 1}),
                        (2, 0, {"weight": 1}),
                    ]
                ),
                nx.DiGraph(
                    [
                        (0, 1, {"weight": 100.0}),
                        (0, 2, {"weight": 100.0}),
                        (1, 0, {"weight": 1.0}),
                        (2, 0, {"weight": 1.0}),
                    ]
                ),
            ),
            (
                nx.DiGraph(
                    [
                        (0, 1, {"weight": Decimal("1.5")}),
                        (0, 2, {"weight": 0.5}),
                        (1, 0, {"weight": 1.0}),
                        (2, 0, {"weight": 1.0}),
                    ]
                ),
                nx.DiGraph(
                    [
                        (0, 1, {"weight": 1.5}),
                        (0, 2, {"weight": 0.5}),
                        (1, 0, {"weight": 1.0}),
                        (2, 0, {"weight": 1.0}),
                    ]
                ),
            ),
        ]

        # Narrow NumPy scalars and mixed Decimal/float parallel edges on Multi(Di)Graph
        for cls in (nx.MultiDiGraph, nx.MultiGraph):
            cases.extend(
                [
                    (
                        cls(
                            [
                                (0, 1, {"weight": np.float32(3e38)}),
                                (0, 1, {"weight": np.float32(3e38)}),
                                (1, 0, {"weight": 1.0}),
                                (1, 2, {"weight": 1.0}),
                                (2, 0, {"weight": 1.0}),
                            ]
                        ),
                        cls(
                            [
                                (0, 1, {"weight": float(np.float32(3e38))}),
                                (0, 1, {"weight": float(np.float32(3e38))}),
                                (1, 0, {"weight": 1.0}),
                                (1, 2, {"weight": 1.0}),
                                (2, 0, {"weight": 1.0}),
                            ]
                        ),
                    ),
                    (
                        cls(
                            [
                                (0, 1, {"weight": np.int8(100)}),
                                (0, 1, {"weight": np.int8(100)}),
                                (1, 0, {"weight": 1}),
                                (1, 2, {"weight": 1}),
                                (2, 0, {"weight": 1}),
                            ]
                        ),
                        cls(
                            [
                                (0, 1, {"weight": 100.0}),
                                (0, 1, {"weight": 100.0}),
                                (1, 0, {"weight": 1.0}),
                                (1, 2, {"weight": 1.0}),
                                (2, 0, {"weight": 1.0}),
                            ]
                        ),
                    ),
                    (
                        cls(
                            [
                                (0, 1, {"weight": Decimal("1.5")}),
                                (0, 1, {"weight": 0.5}),
                                (1, 0, {"weight": 1.0}),
                                (1, 2, {"weight": 1.0}),
                                (2, 0, {"weight": 1.0}),
                            ]
                        ),
                        cls(
                            [
                                (0, 1, {"weight": 1.5}),
                                (0, 1, {"weight": 0.5}),
                                (1, 0, {"weight": 1.0}),
                                (1, 2, {"weight": 1.0}),
                                (2, 0, {"weight": 1.0}),
                            ]
                        ),
                    ),
                ]
            )

        for G_case, G_ref in cases:
            M_ref = nx.google_matrix(G_ref)
            np.testing.assert_allclose(nx.google_matrix(G_case), M_ref)
            pr_ref = nx.pagerank(G_ref, max_iter=200, tol=1e-9)
            for alg in all_pr_algs:
                pr = (
                    alg(G_case)
                    if alg is _pagerank_numpy
                    else alg(G_case, max_iter=200, tol=1e-9)
                )
                for n in G_case:
                    assert pr[n] == pytest.approx(pr_ref[n], abs=1e-6)

        # Parallel np.float64(1e308) overflow must raise ValueError warning-free
        for cls in (nx.MultiDiGraph, nx.MultiGraph):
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

        # Undirected large self-loop (> sys.float_info.max / 2) must not overflow
        G_sl = nx.Graph([(0, 0, {"weight": 1e308})])
        np.testing.assert_allclose(nx.google_matrix(G_sl), np.array([[1.0]]))
        for alg in all_pr_algs:
            pr = alg(G_sl)
            assert pr[0] == pytest.approx(1.0, abs=1e-9)

        # Subnormal row sum must not overflow during row normalization
        G_sub = nx.DiGraph([(0, 1, {"weight": 1e-320}), (1, 0, {"weight": 1.0})])
        np.testing.assert_allclose(
            nx.google_matrix(G_sub),
            nx.google_matrix(nx.DiGraph([(0, 1), (1, 0)])),
        )
        for alg in all_pr_algs:
            pr = alg(G_sub)
            assert pr[0] == pytest.approx(0.5, abs=1e-6)
            assert pr[1] == pytest.approx(0.5, abs=1e-6)


def test_pagerank_signed_cancellation_overflow():
    all_algs = (
        nx.pagerank,
        _pagerank_scipy,
        _pagerank_python,
        _pagerank_numpy,
        nx.google_matrix,
    )
    iter_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python)

    G_ok = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    vec_cancel = {0: 1e308, 1: -1e308, 2: 1e-300}

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for alg in all_algs:
            with pytest.raises(ValueError):
                alg(G_ok, personalization=vec_cancel)
            with pytest.raises(ValueError):
                alg(G_ok, dangling=vec_cancel)
        for alg in iter_algs:
            with pytest.raises(ValueError):
                alg(G_ok, nstart=vec_cancel)

        # Row-sum signed cancellation across all backends
        G_rc4 = nx.DiGraph(
            [
                (0, 0, {"weight": 1e-300}),
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": -1e308}),
                (0, 3, {"weight": 1e-300}),
                (1, 0),
                (2, 0),
                (3, 0),
            ]
        )
        G_rc4_multi = nx.MultiDiGraph(G_rc4.edges(data=True))
        for G_rc in (G_rc4, G_rc4_multi):
            for alg in all_algs:
                with pytest.raises(ValueError):
                    alg(G_rc)

        G_rc_py_np = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": -1e308}),
                (0, 3, {"weight": 1e-300}),
                (1, 0),
                (2, 0),
                (3, 0),
            ]
        )
        for alg in (_pagerank_python, _pagerank_numpy, nx.google_matrix):
            with pytest.raises(ValueError):
                alg(G_rc_py_np)

        G_rc_sp = nx.DiGraph(
            [
                (0, 1, {"weight": 1e-300}),
                (0, 2, {"weight": 1e308}),
                (0, 3, {"weight": -1e308}),
                (1, 0),
                (2, 0),
                (3, 0),
            ]
        )
        for alg in (nx.pagerank, _pagerank_scipy):
            with pytest.raises(ValueError):
                alg(G_rc_sp)


def test_pagerank_invalid_errstate_warning_free():
    all_algs = (
        nx.pagerank,
        _pagerank_scipy,
        _pagerank_python,
        _pagerank_numpy,
        nx.google_matrix,
    )
    iter_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # (+inf) + (-inf) in google_matrix (alpha * A + (1 - alpha) * p)
        G_gm = nx.DiGraph(
            [
                (0, 1, {"weight": 2.0}),
                (0, 2, {"weight": -1.0}),
                (1, 0),
                (2, 0),
            ]
        )
        p_gm = {0: 2.0, 1: 2.0, 2: -3.0}
        for alg in (nx.google_matrix, _pagerank_numpy):
            with pytest.raises(ValueError):
                alg(G_gm, alpha=1e308, personalization=p_gm)

        # N >= 256 pairwise-reduction cancellation: (+inf) + (-inf) -> nan
        G_256 = nx.DiGraph([(i, (i + 1) % 256) for i in range(256)])
        vec_256 = {i: 1e308 if i < 128 else -1e308 for i in range(256)}
        for alg in all_algs:
            with pytest.raises(ValueError):
                alg(G_256, personalization=vec_256)
            with pytest.raises(ValueError):
                alg(G_256, dangling=vec_256)
        for alg in iter_algs:
            with pytest.raises(ValueError):
                alg(G_256, nstart=vec_256)

        G_row256 = nx.DiGraph(
            [(0, i, {"weight": 1e308 if i < 128 else -1e308}) for i in range(256)]
            + [(i, 0) for i in range(1, 256)]
        )
        for alg in all_algs:
            with pytest.raises(ValueError):
                alg(G_row256)


def test_pagerank_none_precedence_over_nonfinite():
    all_algs = (
        nx.pagerank,
        _pagerank_scipy,
        _pagerank_python,
        _pagerank_numpy,
        nx.google_matrix,
    )
    iter_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python)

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

        G_ok = nx.DiGraph([(0, 1), (1, 0)])
        bad_vec = {0: float("nan"), 1: None}
        for alg in all_algs:
            with pytest.raises(TypeError):
                alg(G_ok, personalization=bad_vec)
            with pytest.raises(TypeError):
                alg(G_ok, dangling=bad_vec)
        for alg in iter_algs:
            with pytest.raises(TypeError):
                alg(G_ok, nstart=bad_vec)


def test_pagerank_weight_none_dispatch_edge_attrs_is_none(monkeypatch):
    seen = []
    for func_name in ("to_scipy_sparse_array", "to_numpy_array"):
        orig = getattr(nx, func_name)

        def make_spy(orig_fn, name):
            def spy(*args, **kwargs):
                captured = []

                def fake_convert_graph(backend_name, graph, *, edge_attrs=None, **kw):
                    captured.append(edge_attrs)
                    return graph

                disp = orig_fn.__wrapped__
                with monkeypatch.context() as mp:
                    mp.setattr(disp, "_convert_graph", fake_convert_graph)
                    disp._convert_arguments(
                        "spy", args, kwargs, use_cache=False, mutations=None
                    )
                seen.append((name, kwargs.get("weight", "<missing>"), captured))
                return orig_fn(*args, **kwargs)

            return spy

        monkeypatch.setattr(nx, func_name, make_spy(orig, func_name))

    for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        base = graph_cls([(0, 1), (1, 2), (2, 0)])
        if base.is_multigraph():
            base.add_edge(0, 1)
        ref_pr = nx.pagerank(base, weight=None)
        ref_gm = nx.google_matrix(base, weight=None)

        G = graph_cls([(0, 1, {None: 5.0}), (1, 2, {None: -5.0}), (2, 0)])
        if G.is_multigraph():
            G.add_edges_from([(0, 1, {None: -5.0})])

        seen.clear()
        got_pr = nx.pagerank(G, weight=None)
        assert got_pr == pytest.approx(ref_pr)
        assert seen == [("to_scipy_sparse_array", None, [None])]

        seen.clear()
        got_gm = nx.google_matrix(G, weight=None)
        np.testing.assert_allclose(got_gm, ref_gm)
        assert seen == [("to_numpy_array", None, [None])]


def test_pagerank_scipy_divergent_alpha_no_warning():
    iter_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python)
    G_cyc = nx.DiGraph([(0, 1), (1, 0)])
    G_dang = nx.DiGraph([(0, 1), (1, 2)])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G in (G_cyc, G_dang):
            for alpha in (1e308, -1e308):
                for alg in iter_algs:
                    with pytest.raises(nx.PowerIterationFailedConvergence):
                        alg(G, alpha=alpha)


def test_pagerank_alpha_numeric_types_and_validation():
    from fractions import Fraction

    pr_algs = (nx.pagerank, _pagerank_scipy, _pagerank_python, _pagerank_numpy)
    all_algs = (*pr_algs, nx.google_matrix)

    graphs = [
        nx.DiGraph([(0, 1), (1, 2), (2, 0), (1, 3)]),
        nx.Graph([(0, 1), (1, 2), (2, 3)]),
        nx.MultiDiGraph([(0, 1), (0, 1), (1, 2), (2, 0)]),
        nx.MultiGraph([(0, 1), (0, 1), (1, 2)]),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G in graphs:
            for alpha in (
                Decimal("0.85"),
                Fraction(17, 20),
                np.float16(0.85),
                np.float32(0.85),
                np.float64(0.85),
                np.int8(0),
            ):
                alpha_f = float(alpha)
                M_ref = nx.google_matrix(G, alpha=alpha_f)
                M_got = nx.google_matrix(G, alpha=alpha)
                assert M_got.dtype == np.float64
                np.testing.assert_allclose(M_got, M_ref, atol=1e-12)

                pr_ref = _pagerank_numpy(G, alpha=alpha_f)
                for alg in pr_algs:
                    got = (
                        alg(G, alpha=alpha)
                        if alg is _pagerank_numpy
                        else alg(G, alpha=alpha, tol=1e-10, max_iter=500)
                    )
                    for n in G:
                        assert type(got[n]) is float
                        assert got[n] == pytest.approx(pr_ref[n], abs=1e-6)

        G_ok = nx.DiGraph([(0, 1), (1, 0)])
        G_empty = nx.DiGraph()
        for G in (G_ok, G_empty):
            for bad_alpha in (
                float("nan"),
                float("inf"),
                float("-inf"),
                Decimal("NaN"),
                Decimal("sNaN"),
                Decimal("Infinity"),
                Decimal("-Infinity"),
                Decimal("1e400"),
                np.float16("nan"),
                np.float16("inf"),
                np.float64("nan"),
                np.float64("inf"),
                np.float64("-inf"),
                10**400,
                Fraction(10**400, 1),
            ):
                for alg in all_algs:
                    with pytest.raises(ValueError):
                        alg(G, alpha=bad_alpha)

            for bad_type in (None, "bad"):
                for alg in all_algs:
                    with pytest.raises(TypeError):
                        alg(G, alpha=bad_type)

        # NumPy float64 scalar alpha must be coerced to Python float so
        # divergent extreme values raise cleanly with zero RuntimeWarnings.
        for alpha in (np.float64(1e308), np.float64(-1e308)):
            for alg in (nx.pagerank, _pagerank_scipy, _pagerank_python):
                with pytest.raises(nx.PowerIterationFailedConvergence):
                    alg(G_ok, alpha=alpha)


def test_pagerank_numpy_signed_weights_stationary_eigenvalue(monkeypatch):
    G_signed = nx.DiGraph(
        [
            (0, 1, {"weight": 3.0}),
            (0, 2, {"weight": -2.0}),
            (1, 0, {"weight": 3.0}),
            (1, 2, {"weight": -2.0}),
            (2, 0, {"weight": -2.0}),
            (2, 1, {"weight": 3.0}),
        ]
    )
    MG_signed = nx.MultiDiGraph(G_signed.edges(data=True))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G in (G_signed, MG_signed):
            M = nx.google_matrix(G, alpha=0.85)
            eigvals = np.linalg.eigvals(M.T)
            # Confirm another real eigenvalue exceeds 1.0 (triggers argmax bug).
            assert np.max(eigvals.real) > 1.5

            pr = _pagerank_numpy(G, alpha=0.85)
            x = np.array([pr[n] for n in G], dtype=float)
            assert np.all(np.isfinite(x))
            assert x.sum() == pytest.approx(1.0, abs=1e-12)
            assert np.linalg.norm(x @ M - x) < 1e-12

        # Zero-sum stationary eigenvector must raise ValueError cleanly without warnings.
        def fake_eig(mat):
            return (
                np.array([1.0, 0.5]),
                np.array([[1.0, 0.0], [-1.0, 1.0]]),
            )

        monkeypatch.setattr(np.linalg, "eig", fake_eig)
        with pytest.raises(ValueError):
            _pagerank_numpy(nx.DiGraph([(0, 1), (1, 0)]), alpha=0.85)
