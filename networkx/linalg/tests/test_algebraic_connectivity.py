from math import sqrt

import pytest

import networkx as nx

np = pytest.importorskip("numpy")
methods = ("tracemin_pcg", "tracemin_lu", "lanczos", "lobpcg")


def test_algebraic_connectivity_tracemin_chol():
    """Test that "tracemin_chol" raises an exception."""
    pytest.importorskip("scipy")
    G = nx.barbell_graph(5, 4)
    with pytest.raises(nx.NetworkXError):
        nx.algebraic_connectivity(G, method="tracemin_chol")


def test_fiedler_vector_tracemin_chol():
    """Test that "tracemin_chol" raises an exception."""
    pytest.importorskip("scipy")
    G = nx.barbell_graph(5, 4)
    with pytest.raises(nx.NetworkXError):
        nx.fiedler_vector(G, method="tracemin_chol")


def test_spectral_ordering_tracemin_chol():
    """Test that "tracemin_chol" raises an exception."""
    pytest.importorskip("scipy")
    G = nx.barbell_graph(5, 4)
    with pytest.raises(nx.NetworkXError):
        nx.spectral_ordering(G, method="tracemin_chol")


def test_fiedler_vector_tracemin_unknown():
    """Test that "tracemin_unknown" raises an exception."""
    pytest.importorskip("scipy")
    G = nx.barbell_graph(5, 4)
    L = nx.laplacian_matrix(G)
    X = np.asarray(np.random.normal(size=(1, L.shape[0]))).T
    with pytest.raises(nx.NetworkXError, match="Unknown linear system solver"):
        nx.linalg.algebraicconnectivity._tracemin_fiedler(
            L, X, normalized=False, tol=1e-8, method="tracemin_unknown"
        )


def test_spectral_bisection():
    pytest.importorskip("scipy")
    G = nx.barbell_graph(3, 0)
    C = nx.spectral_bisection(G)
    assert C == ({0, 1, 2}, {3, 4, 5})

    mapping = dict(enumerate("badfec"))
    G = nx.relabel_nodes(G, mapping)
    C = nx.spectral_bisection(G)
    assert C == (
        {mapping[0], mapping[1], mapping[2]},
        {mapping[3], mapping[4], mapping[5]},
    )


def test_spectral_bisection_tuple_and_mixed_nodes():
    pytest.importorskip("scipy")
    G_grid = nx.grid_2d_graph(2, 2)
    s1, s2 = nx.spectral_bisection(G_grid, seed=1)
    assert s1 and s2
    assert s1.isdisjoint(s2)
    assert s1 | s2 == set(G_grid)
    assert all(isinstance(n, tuple) for n in s1 | s2)

    G_mixed = nx.path_graph([0, "a", 1, "b"])
    m1, m2 = nx.spectral_bisection(G_mixed, seed=1)
    assert m1.isdisjoint(m2)
    assert m1 | m2 == {0, "a", 1, "b"}
    assert {frozenset(m1), frozenset(m2)} == {frozenset({0, "a"}), frozenset({1, "b"})}


def test_weight_none_ignores_none_edge_attr():
    pytest.importorskip("scipy")
    G = nx.Graph([(0, 1, {None: 0}), (1, 2, {None: 0})])
    assert nx.algebraic_connectivity(G, weight=None, seed=1) == pytest.approx(
        1.0, abs=1e-7
    )
    x = nx.fiedler_vector(G, weight=None, seed=1)
    check_eigenvector(nx.laplacian_matrix(G, weight=None), 1.0, x)
    assert nx.spectral_ordering(G, weight=None, seed=1) in ([0, 1, 2], [2, 1, 0])

    MG = nx.MultiGraph([(0, 1, {None: 0}), (0, 1, {None: 0}), (1, 2, {None: 0})])
    G_ref = nx.Graph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0})])
    assert nx.algebraic_connectivity(MG, weight=None, seed=1) == pytest.approx(
        nx.algebraic_connectivity(G_ref, seed=1), abs=1e-7
    )

    for cls in (nx.DiGraph, nx.MultiDiGraph):
        DG = cls([(0, 1, {None: 0}), (1, 2, {None: 0})])
        assert nx.spectral_ordering(DG, weight=None, seed=1) in ([0, 1, 2], [2, 1, 0])


@pytest.mark.parametrize(
    "weight_val",
    [
        np.uint8(2),
        np.uint16(2),
        np.int8(-128),
        np.float16(2.5),
    ],
)
def test_nonfloat_numpy_edge_weights(weight_val):
    pytest.importorskip("scipy")
    G = nx.path_graph(4)
    for u, v in G.edges():
        G[u][v]["weight"] = weight_val
    expected = abs(float(weight_val)) * (2.0 - sqrt(2.0))
    assert nx.algebraic_connectivity(G, seed=1) == pytest.approx(expected, rel=1e-6)
    x = nx.fiedler_vector(G, seed=1)
    assert len(x) == 4


def test_decimal_and_fraction_edge_weights():
    from decimal import Decimal
    from fractions import Fraction

    pytest.importorskip("scipy")
    for w in (Decimal("1.5"), Fraction(3, 2)):
        G = nx.path_graph(4)
        for u, v in G.edges():
            G[u][v]["weight"] = w
        expected = 1.5 * (2.0 - sqrt(2.0))
        assert nx.algebraic_connectivity(G, seed=1) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("normalized", (False, True))
@pytest.mark.parametrize("exp", (-307, -300, -160, 160, 300, 307))
def test_extreme_weight_scales(method, normalized, exp):
    pytest.importorskip("scipy")
    G_unit = nx.path_graph(12)
    G = nx.path_graph(12)
    w = 10.0**exp
    for u, v in G.edges():
        G[u][v]["weight"] = w
    unit_ac = nx.algebraic_connectivity(
        G_unit, normalized=normalized, tol=1e-12, method="tracemin_lu", seed=1
    )
    expected = unit_ac if normalized else unit_ac * w
    ac = nx.algebraic_connectivity(
        G, normalized=normalized, tol=1e-8, method=method, seed=1
    )
    assert ac == pytest.approx(expected, rel=1e-6, abs=0)


def _make_multiscale_barbell(w_heavy, w_odd, w_even):
    # 10-node graph (so lobpcg runs rather than falling back to lanczos)
    # joining a heavy K_5 and a light K_5 via a single light bridge edge.
    G = nx.Graph()
    for i in range(5):
        for j in range(i + 1, 5):
            G.add_edge(i, j, weight=w_heavy)
    G.add_edge(4, 5, weight=w_odd)
    k = 0
    for i in range(5, 10):
        for j in range(i + 1, 10):
            G.add_edge(i, j, weight=w_odd if k % 2 == 0 else w_even)
            k += 1
    return G


@pytest.mark.parametrize("method", methods)
def test_normalized_multiscale_underflow(method):
    pytest.importorskip("scipy")
    # Extreme scale separation (1e200 vs 1e-160): pre-dividing L by max(diag)
    # would underflow small weights to 0 and disconnect the graph.
    G = _make_multiscale_barbell(1e200, 1e-160, 1e-160)
    G_ref = _make_multiscale_barbell(1e20, 1.0, 1.0)
    expected = nx.algebraic_connectivity(
        G_ref, normalized=True, tol=1e-12, method="tracemin_lu", seed=1
    )
    ac = nx.algebraic_connectivity(G, normalized=True, tol=1e-8, method=method, seed=1)
    assert ac == pytest.approx(expected, rel=1e-7, abs=0)


@pytest.mark.parametrize("method", methods)
def test_normalized_multiscale_subnormal_precision(method):
    pytest.importorskip("scipy")
    # Subnormal-threshold separation (1e160 vs 1.3e-160 / 1.7e-160): pre-dividing
    # L by max(diag) would push small weights into subnormals and lose ~11+ digits.
    G = _make_multiscale_barbell(1e160, 1.3e-160, 1.7e-160)
    G_ref = _make_multiscale_barbell(1e20, 1.3, 1.7)
    expected = nx.algebraic_connectivity(
        G_ref, normalized=True, tol=1e-12, method="tracemin_lu", seed=1
    )
    ac = nx.algebraic_connectivity(G, normalized=True, tol=1e-8, method=method, seed=1)
    assert ac == pytest.approx(expected, rel=1e-7, abs=0)


def test_multigraph_preprocess_linear_time():
    import time

    pytest.importorskip("scipy")
    k = 3000
    MG = nx.MultiGraph()
    MG.add_edges_from([(0, 1)] * k + [(1, 2)] * k)
    t0 = time.perf_counter()
    H = nx.linalg.algebraicconnectivity._preprocess_graph(MG, "weight")
    elapsed = time.perf_counter() - t0
    assert H[0][1]["weight"] == float(k)
    assert H[1][2]["weight"] == float(k)
    assert elapsed < 0.5
    assert nx.algebraic_connectivity(MG, seed=1) == pytest.approx(float(k), rel=1e-6)

    MDG = nx.MultiDiGraph()
    MDG.add_edges_from([(0, 1)] * k + [(1, 2)] * k)
    t0 = time.perf_counter()
    H_dir = nx.linalg.algebraicconnectivity._preprocess_graph(MDG, "weight")
    elapsed_dir = time.perf_counter() - t0
    assert H_dir[0][1]["weight"] == float(k)
    assert H_dir[1][2]["weight"] == float(k)
    assert elapsed_dir < 0.5


def check_eigenvector(A, l, x):
    nx = np.linalg.norm(x)
    # Check zeroness.
    assert nx != pytest.approx(0, abs=1e-07)
    y = A @ x
    ny = np.linalg.norm(y)
    # Check collinearity.
    assert x @ y == pytest.approx(nx * ny, abs=1e-7)
    # Check eigenvalue.
    assert ny == pytest.approx(l * nx, abs=1e-7)


class TestAlgebraicConnectivity:
    @pytest.mark.parametrize("method", methods)
    def test_directed(self, method):
        G = nx.DiGraph()
        pytest.raises(
            nx.NetworkXNotImplemented, nx.algebraic_connectivity, G, method=method
        )
        pytest.raises(nx.NetworkXNotImplemented, nx.fiedler_vector, G, method=method)

    @pytest.mark.parametrize("method", methods)
    def test_null_and_singleton(self, method):
        G = nx.Graph()
        pytest.raises(nx.NetworkXError, nx.algebraic_connectivity, G, method=method)
        pytest.raises(nx.NetworkXError, nx.fiedler_vector, G, method=method)
        G.add_edge(0, 0)
        pytest.raises(nx.NetworkXError, nx.algebraic_connectivity, G, method=method)
        pytest.raises(nx.NetworkXError, nx.fiedler_vector, G, method=method)

    @pytest.mark.parametrize("method", methods)
    def test_disconnected(self, method):
        G = nx.Graph()
        G.add_nodes_from(range(2))
        assert nx.algebraic_connectivity(G) == 0
        pytest.raises(nx.NetworkXError, nx.fiedler_vector, G, method=method)
        G.add_edge(0, 1, weight=0)
        assert nx.algebraic_connectivity(G) == 0
        pytest.raises(nx.NetworkXError, nx.fiedler_vector, G, method=method)

    def test_unrecognized_method(self):
        pytest.importorskip("scipy")
        G = nx.path_graph(4)
        pytest.raises(nx.NetworkXError, nx.algebraic_connectivity, G, method="unknown")
        pytest.raises(nx.NetworkXError, nx.fiedler_vector, G, method="unknown")

    @pytest.mark.parametrize("method", methods)
    def test_two_nodes(self, method):
        pytest.importorskip("scipy")
        G = nx.Graph()
        G.add_edge(0, 1, weight=1)
        A = nx.laplacian_matrix(G)
        assert nx.algebraic_connectivity(G, tol=1e-12, method=method) == pytest.approx(
            2, abs=1e-7
        )
        x = nx.fiedler_vector(G, tol=1e-12, method=method)
        check_eigenvector(A, 2, x)

    @pytest.mark.parametrize("method", methods)
    def test_two_nodes_multigraph(self, method):
        pytest.importorskip("scipy")
        G = nx.MultiGraph()
        G.add_edge(0, 0, spam=1e8)
        G.add_edge(0, 1, spam=1)
        G.add_edge(0, 1, spam=-2)
        A = -3 * nx.laplacian_matrix(G, weight="spam")
        assert nx.algebraic_connectivity(
            G, weight="spam", tol=1e-12, method=method
        ) == pytest.approx(6, abs=1e-7)
        x = nx.fiedler_vector(G, weight="spam", tol=1e-12, method=method)
        check_eigenvector(A, 6, x)

    def test_abbreviation_of_method(self):
        pytest.importorskip("scipy")
        G = nx.path_graph(8)
        A = nx.laplacian_matrix(G)
        sigma = 2 - sqrt(2 + sqrt(2))
        ac = nx.algebraic_connectivity(G, tol=1e-12, method="tracemin")
        assert ac == pytest.approx(sigma, abs=1e-7)
        x = nx.fiedler_vector(G, tol=1e-12, method="tracemin")
        check_eigenvector(A, sigma, x)

    @pytest.mark.parametrize("method", methods)
    def test_path(self, method):
        pytest.importorskip("scipy")
        G = nx.path_graph(8)
        A = nx.laplacian_matrix(G)
        sigma = 2 - sqrt(2 + sqrt(2))
        ac = nx.algebraic_connectivity(G, tol=1e-12, method=method)
        assert ac == pytest.approx(sigma, abs=1e-7)
        x = nx.fiedler_vector(G, tol=1e-12, method=method)
        check_eigenvector(A, sigma, x)

    @pytest.mark.parametrize("method", methods)
    def test_problematic_graph_issue_2381(self, method):
        pytest.importorskip("scipy")
        G = nx.path_graph(4)
        G.add_edges_from([(4, 2), (5, 1)])
        A = nx.laplacian_matrix(G)
        sigma = 0.438447187191
        ac = nx.algebraic_connectivity(G, tol=1e-12, method=method)
        assert ac == pytest.approx(sigma, abs=1e-7)
        x = nx.fiedler_vector(G, tol=1e-12, method=method)
        check_eigenvector(A, sigma, x)

    @pytest.mark.parametrize("method", methods)
    def test_cycle(self, method):
        pytest.importorskip("scipy")
        G = nx.cycle_graph(8)
        A = nx.laplacian_matrix(G)
        sigma = 2 - sqrt(2)
        ac = nx.algebraic_connectivity(G, tol=1e-12, method=method)
        assert ac == pytest.approx(sigma, abs=1e-7)
        x = nx.fiedler_vector(G, tol=1e-12, method=method)
        check_eigenvector(A, sigma, x)

    @pytest.mark.parametrize("method", methods)
    def test_seed_argument(self, method):
        pytest.importorskip("scipy")
        G = nx.cycle_graph(8)
        A = nx.laplacian_matrix(G)
        sigma = 2 - sqrt(2)
        ac = nx.algebraic_connectivity(G, tol=1e-12, method=method, seed=1)
        assert ac == pytest.approx(sigma, abs=1e-7)
        x = nx.fiedler_vector(G, tol=1e-12, method=method, seed=1)
        check_eigenvector(A, sigma, x)

    @pytest.mark.parametrize(
        ("normalized", "sigma", "laplacian_fn"),
        (
            (False, 0.2434017461399311, nx.laplacian_matrix),
            (True, 0.08113391537997749, nx.normalized_laplacian_matrix),
        ),
    )
    @pytest.mark.parametrize("method", methods)
    def test_buckminsterfullerene(self, normalized, sigma, laplacian_fn, method):
        pytest.importorskip("scipy")
        G = nx.Graph(
            [
                (1, 10),
                (1, 41),
                (1, 59),
                (2, 12),
                (2, 42),
                (2, 60),
                (3, 6),
                (3, 43),
                (3, 57),
                (4, 8),
                (4, 44),
                (4, 58),
                (5, 13),
                (5, 56),
                (5, 57),
                (6, 10),
                (6, 31),
                (7, 14),
                (7, 56),
                (7, 58),
                (8, 12),
                (8, 32),
                (9, 23),
                (9, 53),
                (9, 59),
                (10, 15),
                (11, 24),
                (11, 53),
                (11, 60),
                (12, 16),
                (13, 14),
                (13, 25),
                (14, 26),
                (15, 27),
                (15, 49),
                (16, 28),
                (16, 50),
                (17, 18),
                (17, 19),
                (17, 54),
                (18, 20),
                (18, 55),
                (19, 23),
                (19, 41),
                (20, 24),
                (20, 42),
                (21, 31),
                (21, 33),
                (21, 57),
                (22, 32),
                (22, 34),
                (22, 58),
                (23, 24),
                (25, 35),
                (25, 43),
                (26, 36),
                (26, 44),
                (27, 51),
                (27, 59),
                (28, 52),
                (28, 60),
                (29, 33),
                (29, 34),
                (29, 56),
                (30, 51),
                (30, 52),
                (30, 53),
                (31, 47),
                (32, 48),
                (33, 45),
                (34, 46),
                (35, 36),
                (35, 37),
                (36, 38),
                (37, 39),
                (37, 49),
                (38, 40),
                (38, 50),
                (39, 40),
                (39, 51),
                (40, 52),
                (41, 47),
                (42, 48),
                (43, 49),
                (44, 50),
                (45, 46),
                (45, 54),
                (46, 55),
                (47, 54),
                (48, 55),
            ]
        )
        A = laplacian_fn(G)
        try:
            assert nx.algebraic_connectivity(
                G, normalized=normalized, tol=1e-12, method=method
            ) == pytest.approx(sigma, abs=1e-7)
            x = nx.fiedler_vector(G, normalized=normalized, tol=1e-12, method=method)
            check_eigenvector(A, sigma, x)
        except nx.NetworkXError as err:
            if err.args not in (
                ("Cholesky solver unavailable.",),
                ("LU solver unavailable.",),
            ):
                raise


class TestSpectralOrdering:
    _graphs = (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)

    @pytest.mark.parametrize("graph", _graphs)
    def test_nullgraph(self, graph):
        G = graph()
        pytest.raises(nx.NetworkXError, nx.spectral_ordering, G)

    @pytest.mark.parametrize("graph", _graphs)
    def test_singleton(self, graph):
        G = graph()
        G.add_node("x")
        assert nx.spectral_ordering(G) == ["x"]
        G.add_edge("x", "x", weight=33)
        G.add_edge("x", "x", weight=33)
        assert nx.spectral_ordering(G) == ["x"]

    def test_unrecognized_method(self):
        G = nx.path_graph(4)
        pytest.raises(nx.NetworkXError, nx.spectral_ordering, G, method="unknown")

    @pytest.mark.parametrize("method", methods)
    def test_three_nodes(self, method):
        pytest.importorskip("scipy")
        G = nx.Graph()
        G.add_weighted_edges_from([(1, 2, 1), (1, 3, 2), (2, 3, 1)], weight="spam")
        order = nx.spectral_ordering(G, weight="spam", method=method)
        assert set(order) == set(G)
        assert {1, 3} in (set(order[:-1]), set(order[1:]))

    @pytest.mark.parametrize("method", methods)
    def test_three_nodes_multigraph(self, method):
        pytest.importorskip("scipy")
        G = nx.MultiDiGraph()
        G.add_weighted_edges_from([(1, 2, 1), (1, 3, 2), (2, 3, 1), (2, 3, 2)])
        order = nx.spectral_ordering(G, method=method)
        assert set(order) == set(G)
        assert {2, 3} in (set(order[:-1]), set(order[1:]))

    @pytest.mark.parametrize("method", methods)
    def test_path(self, method):
        pytest.importorskip("scipy")
        path = list(range(10))
        np.random.shuffle(path)
        G = nx.Graph()
        nx.add_path(G, path)
        order = nx.spectral_ordering(G, method=method)
        assert order in [path, list(reversed(path))]

    @pytest.mark.parametrize("method", methods)
    def test_seed_argument(self, method):
        pytest.importorskip("scipy")
        path = list(range(10))
        np.random.shuffle(path)
        G = nx.Graph()
        nx.add_path(G, path)
        order = nx.spectral_ordering(G, method=method, seed=1)
        assert order in [path, list(reversed(path))]

    @pytest.mark.parametrize("method", methods)
    def test_disconnected(self, method):
        pytest.importorskip("scipy")
        G = nx.Graph()
        nx.add_path(G, range(0, 10, 2))
        nx.add_path(G, range(1, 10, 2))
        order = nx.spectral_ordering(G, method=method)
        assert set(order) == set(G)
        seqs = [
            list(range(0, 10, 2)),
            list(range(8, -1, -2)),
            list(range(1, 10, 2)),
            list(range(9, -1, -2)),
        ]
        assert order[:5] in seqs
        assert order[5:] in seqs

    @pytest.mark.parametrize(
        ("normalized", "expected_order"),
        (
            (False, [[1, 2, 0, 3, 4, 5, 6, 9, 7, 8], [8, 7, 9, 6, 5, 4, 3, 0, 2, 1]]),
            (True, [[1, 2, 3, 0, 4, 5, 9, 6, 7, 8], [8, 7, 6, 9, 5, 4, 0, 3, 2, 1]]),
        ),
    )
    @pytest.mark.parametrize("method", methods)
    def test_cycle(self, normalized, expected_order, method):
        pytest.importorskip("scipy")
        path = list(range(10))
        G = nx.Graph()
        nx.add_path(G, path, weight=5)
        G.add_edge(path[-1], path[0], weight=1)
        A = nx.laplacian_matrix(G).todense()
        order = nx.spectral_ordering(G, normalized=normalized, method=method)
        assert order in expected_order
