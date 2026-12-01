import pytest

import networkx as nx

np = pytest.importorskip("numpy")


def test_attr_matrix():
    G = nx.Graph()
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 2, thickness=2)
    G.add_edge(1, 2, thickness=3)

    def node_attr(u):
        return G.nodes[u].get("size", 0.5) * 3

    def edge_attr(u, v):
        return G[u][v].get("thickness", 0.5)

    M = nx.attr_matrix(G, edge_attr=edge_attr, node_attr=node_attr)
    np.testing.assert_equal(M[0], np.array([[6.0]]))
    assert M[1] == [1.5]


def test_attr_matrix_directed():
    G = nx.DiGraph()
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 2, thickness=2)
    G.add_edge(1, 2, thickness=3)
    M = nx.attr_matrix(G, rc_order=[0, 1, 2])
    # fmt: off
    data = np.array(
        [[0., 1., 1.],
         [0., 0., 1.],
         [0., 0., 0.]]
    )
    # fmt: on
    np.testing.assert_equal(M, np.array(data))


def test_attr_matrix_multigraph():
    G = nx.MultiGraph()
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 2, thickness=2)
    G.add_edge(1, 2, thickness=3)
    M = nx.attr_matrix(G, rc_order=[0, 1, 2])
    # fmt: off
    data = np.array(
        [[0., 3., 1.],
         [3., 0., 1.],
         [1., 1., 0.]]
    )
    # fmt: on
    np.testing.assert_equal(M, np.array(data))
    M = nx.attr_matrix(G, edge_attr="weight", rc_order=[0, 1, 2])
    # fmt: off
    data = np.array(
        [[0., 9., 1.],
         [9., 0., 1.],
         [1., 1., 0.]]
    )
    # fmt: on
    np.testing.assert_equal(M, np.array(data))
    M = nx.attr_matrix(G, edge_attr="thickness", rc_order=[0, 1, 2])
    # fmt: off
    data = np.array(
        [[0., 3., 2.],
         [3., 0., 3.],
         [2., 3., 0.]]
    )
    # fmt: on
    np.testing.assert_equal(M, np.array(data))


def test_attr_sparse_matrix():
    pytest.importorskip("scipy")
    G = nx.Graph()
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 2, thickness=2)
    G.add_edge(1, 2, thickness=3)
    M = nx.attr_sparse_matrix(G)
    mtx = M[0]
    data = np.ones((3, 3), float)
    np.fill_diagonal(data, 0)
    np.testing.assert_equal(mtx.todense(), np.array(data))
    assert M[1] == [0, 1, 2]


def test_attr_sparse_matrix_directed():
    pytest.importorskip("scipy")
    G = nx.DiGraph()
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 1, thickness=1, weight=3)
    G.add_edge(0, 2, thickness=2)
    G.add_edge(1, 2, thickness=3)
    M = nx.attr_sparse_matrix(G, rc_order=[0, 1, 2])
    # fmt: off
    data = np.array(
        [[0., 1., 1.],
         [0., 0., 1.],
         [0., 0., 0.]]
    )
    # fmt: on
    np.testing.assert_equal(M.todense(), np.array(data))


def test_attr_matrix_preserves_node_order():
    pytest.importorskip("scipy")
    G = nx.Graph()
    nodes = [2, -1, 10, 0]
    G.add_nodes_from(nodes)
    G.add_edge(2, 10)
    M_dense, order_dense = nx.attr_matrix(G)
    M_sparse, order_sparse = nx.attr_sparse_matrix(G)
    assert order_dense == nodes
    assert order_sparse == nodes
    expected = np.zeros((4, 4))
    expected[0, 2] = expected[2, 0] = 1.0
    np.testing.assert_equal(M_dense, expected)
    np.testing.assert_equal(M_sparse.toarray(), expected)

    G_attr = nx.Graph()
    G_attr.add_node(0, color="red")
    G_attr.add_node(1, color="blue")
    G_attr.add_node(2, color="red")
    G_attr.add_node(3, color="green")
    G_attr.add_edge(0, 1)
    _, order_d = nx.attr_matrix(G_attr, node_attr="color")
    _, order_s = nx.attr_sparse_matrix(G_attr, node_attr="color")
    assert order_d == ["red", "blue", "green"]
    assert order_s == ["red", "blue", "green"]


def test_attr_matrix_normalized_zero_sum_rows():
    pytest.importorskip("scipy")
    # Undirected graph with isolated node
    G = nx.Graph([(0, 1)])
    G.add_node(2)
    expected = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    M_dense = nx.attr_matrix(G, normalized=True, rc_order=[0, 1, 2])
    M_sparse = nx.attr_sparse_matrix(G, normalized=True, rc_order=[0, 1, 2])
    np.testing.assert_equal(M_dense, expected)
    np.testing.assert_equal(M_sparse.toarray(), expected)

    # Directed graph with sink node
    DG = nx.DiGraph([(0, 1), (0, 2), (1, 2)])
    expected_dg = np.array([[0.0, 0.5, 0.5], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    M_dg_dense = nx.attr_matrix(DG, normalized=True, rc_order=[0, 1, 2])
    M_dg_sparse = nx.attr_sparse_matrix(DG, normalized=True, rc_order=[0, 1, 2])
    np.testing.assert_allclose(M_dg_dense, expected_dg)
    np.testing.assert_allclose(M_dg_sparse.toarray(), expected_dg)


@pytest.mark.parametrize("dtype", (np.float32, np.complex64))
def test_attr_sparse_matrix_normalized_preserves_inexact_dtype(dtype):
    pytest.importorskip("scipy")
    DG = nx.DiGraph([(0, 1), (0, 2), (1, 2)])
    expected = np.array(
        [[0.0, 0.5, 0.5], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=dtype
    )
    M_sparse = nx.attr_sparse_matrix(
        DG, normalized=True, rc_order=[0, 1, 2], dtype=dtype
    )
    assert M_sparse.dtype == dtype
    np.testing.assert_allclose(M_sparse.toarray(), expected)


@pytest.mark.parametrize("dtype", (int, np.uint8, bool, np.float32, np.complex64))
def test_attr_matrix_normalized_dtypes_match_sparse(dtype):
    pytest.importorskip("scipy")
    G = nx.path_graph(3)
    M_dense = nx.attr_matrix(G, normalized=True, dtype=dtype, rc_order=[0, 1, 2])
    M_sparse = nx.attr_sparse_matrix(
        G, normalized=True, dtype=dtype, rc_order=[0, 1, 2]
    )
    assert M_dense.dtype == M_sparse.dtype
    expected_dtype = (
        np.dtype(dtype) if np.issubdtype(dtype, np.inexact) else np.dtype(float)
    )
    assert M_dense.dtype == expected_dtype
    expected = np.array(
        [[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.0, 1.0, 0.0]], dtype=expected_dtype
    )
    np.testing.assert_allclose(M_dense, expected)
    np.testing.assert_allclose(M_sparse.toarray(), expected)


@pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
@pytest.mark.parametrize("edge_attr", ("weight", "cost"))
def test_attr_matrix_multigraph_narrow_numpy_no_overflow(graph_cls, edge_attr):
    pytest.importorskip("scipy")
    for w1, w2, expected in (
        (np.uint8(200), np.uint8(100), 300.0),
        (np.int8(80), np.int8(80), 160.0),
        (np.float16(60000), np.float16(60000), 120000.0),
    ):
        MG = graph_cls([(0, 1, {edge_attr: w1}), (0, 1, {edge_attr: w2})])
        M_dense = nx.attr_matrix(MG, edge_attr=edge_attr, rc_order=[0, 1])
        M_sparse = nx.attr_sparse_matrix(MG, edge_attr=edge_attr, rc_order=[0, 1])
        assert M_dense[0, 1] == pytest.approx(expected)
        np.testing.assert_allclose(M_dense, M_sparse.toarray())


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize("dtype", (None, float, complex))
@pytest.mark.parametrize("normalized", (False, True))
def test_attr_matrix_decimal_and_fraction_weights(graph_cls, dtype, normalized):
    pytest.importorskip("scipy")
    from decimal import Decimal
    from fractions import Fraction

    for wt in (Decimal("1.5"), Fraction(3, 2)):
        G = graph_cls([(0, 1, {"weight": wt}), (1, 2, {"weight": wt})])
        M_dense = nx.attr_matrix(
            G,
            edge_attr="weight",
            normalized=normalized,
            dtype=dtype,
            rc_order=[0, 1, 2],
        )
        M_sparse = nx.attr_sparse_matrix(
            G,
            edge_attr="weight",
            normalized=normalized,
            dtype=dtype,
            rc_order=[0, 1, 2],
        )
        G_ref = graph_cls(
            [(0, 1, {"weight": float(wt)}), (1, 2, {"weight": float(wt)})]
        )
        expected = nx.attr_matrix(
            G_ref,
            edge_attr="weight",
            normalized=normalized,
            dtype=dtype,
            rc_order=[0, 1, 2],
        )
        np.testing.assert_allclose(M_dense, expected)
        np.testing.assert_allclose(M_sparse.toarray(), expected)

    if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
        MG = graph_cls([(0, 1, {"weight": Decimal("1.5")}), (0, 1, {"weight": 2.0})])
        M_d = nx.attr_matrix(
            MG, edge_attr="weight", normalized=normalized, dtype=dtype, rc_order=[0, 1]
        )
        M_s = nx.attr_sparse_matrix(
            MG, edge_attr="weight", normalized=normalized, dtype=dtype, rc_order=[0, 1]
        )
        expected_val = 1.0 if normalized else 3.5
        assert M_d[0, 1] == pytest.approx(expected_val)
        np.testing.assert_allclose(M_d, M_s.toarray())


def test_attr_matrix_extreme_1e308_weights():
    pytest.importorskip("scipy")
    G = nx.Graph([(0, 1, {"weight": 1e308}), (0, 2, {"weight": 1e308})])
    expected = np.array([[0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    M_dense = nx.attr_matrix(G, edge_attr="weight", normalized=True, rc_order=[0, 1, 2])
    M_sparse = nx.attr_sparse_matrix(
        G, edge_attr="weight", normalized=True, rc_order=[0, 1, 2]
    )
    np.testing.assert_allclose(M_dense, expected)
    np.testing.assert_allclose(M_sparse.toarray(), expected)

    G_grp = nx.Graph([(0, 2, {"weight": 1e308}), (1, 2, {"weight": 1e308})])
    G_grp.nodes[0]["lbl"] = "a"
    G_grp.nodes[1]["lbl"] = "a"
    G_grp.nodes[2]["lbl"] = "b"
    Mg_dense = nx.attr_matrix(
        G_grp, edge_attr="weight", node_attr="lbl", rc_order=["a", "b"]
    )
    Mg_sparse = nx.attr_sparse_matrix(
        G_grp, edge_attr="weight", node_attr="lbl", rc_order=["a", "b"]
    )
    assert np.isinf(Mg_dense[0, 1]) and Mg_dense[0, 1] > 0
    np.testing.assert_array_equal(Mg_dense, Mg_sparse.toarray())


def test_attr_sparse_matrix_normalized_mixed_scale_and_inf_parity():
    import warnings

    pytest.importorskip("scipy")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        G1 = nx.Graph([(0, 1, {"weight": 1.0}), (0, 2, {"weight": 1e-320})])
        M1_dense = nx.attr_matrix(
            G1, edge_attr="weight", normalized=True, rc_order=[0, 1, 2]
        )
        M1_sparse = nx.attr_sparse_matrix(
            G1, edge_attr="weight", normalized=True, rc_order=[0, 1, 2]
        )
        assert M1_sparse.toarray()[2, 0] == pytest.approx(1.0)
        np.testing.assert_allclose(M1_sparse.toarray(), M1_dense)

        G2 = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (2, 3, {"weight": np.inf}),
            ]
        )
        M2_dense = nx.attr_matrix(
            G2, edge_attr="weight", normalized=True, rc_order=[0, 1, 2, 3]
        )
        M2_sparse = nx.attr_sparse_matrix(
            G2, edge_attr="weight", normalized=True, rc_order=[0, 1, 2, 3]
        )
        np.testing.assert_allclose(M2_sparse.toarray()[0], [0.0, 0.5, 0.5, 0.0])
        np.testing.assert_allclose(M2_sparse.toarray(), M2_dense, equal_nan=True)


def test_attr_matrix_normalized_complex_subnormal_parity():
    import warnings

    pytest.importorskip("scipy")
    G64 = nx.Graph(
        [
            (0, 1, {"weight": np.complex64(1.0)}),
            (0, 2, {"weight": np.complex64(1e-40j)}),
        ]
    )
    G128 = nx.Graph(
        [
            (0, 1, {"weight": 1.0}),
            (0, 2, {"weight": 1e-315j}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        M64_dense = nx.attr_matrix(
            G64,
            edge_attr="weight",
            normalized=True,
            dtype=np.complex64,
            rc_order=[0, 1, 2],
        )
        M64_sparse = nx.attr_sparse_matrix(
            G64,
            edge_attr="weight",
            normalized=True,
            dtype=np.complex64,
            rc_order=[0, 1, 2],
        )
        assert M64_dense.dtype == np.complex64
        assert M64_sparse.dtype == np.complex64
        assert np.all(np.isfinite(M64_dense))
        expected64 = np.array(
            [
                [0.0, 1.0 - 1e-40j, 1e-40j],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.complex64,
        )
        np.testing.assert_allclose(M64_dense, expected64)
        np.testing.assert_allclose(M64_sparse.toarray(), M64_dense)

        M128_dense = nx.attr_matrix(
            G128,
            edge_attr="weight",
            normalized=True,
            dtype=complex,
            rc_order=[0, 1, 2],
        )
        M128_sparse = nx.attr_sparse_matrix(
            G128,
            edge_attr="weight",
            normalized=True,
            dtype=complex,
            rc_order=[0, 1, 2],
        )
        assert M128_dense.dtype == np.complex128
        assert M128_sparse.dtype == np.complex128
        assert np.all(np.isfinite(M128_dense))
        expected128 = np.array(
            [
                [0.0, 1.0 - 1e-315j, 1e-315j],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.complex128,
        )
        np.testing.assert_allclose(M128_dense, expected128)
        np.testing.assert_allclose(M128_sparse.toarray(), M128_dense)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize(
    ("dtype", "weight"),
    [
        (np.complex128, 1.5e308 + 1.5e308j),
        (np.complex64, np.complex64(3e38 + 3e38j)),
    ],
)
def test_attr_matrix_normalized_complex_hypot_overflow(graph_cls, dtype, weight):
    import warnings

    pytest.importorskip("scipy")
    G = graph_cls([(0, 1, {"weight": weight}), (0, 2, {"weight": weight})])
    if G.is_directed():
        expected = np.array(
            [[0.0, 0.5, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=dtype
        )
    else:
        expected = np.array(
            [[0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=dtype
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        M_dense = nx.attr_matrix(
            G, edge_attr="weight", normalized=True, dtype=dtype, rc_order=[0, 1, 2]
        )
        M_sparse = nx.attr_sparse_matrix(
            G, edge_attr="weight", normalized=True, dtype=dtype, rc_order=[0, 1, 2]
        )
        assert M_dense.dtype == dtype
        assert M_sparse.dtype == dtype
        np.testing.assert_allclose(M_dense, expected)
        np.testing.assert_allclose(M_sparse.toarray(), expected)
