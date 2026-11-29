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
