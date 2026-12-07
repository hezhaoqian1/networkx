import pytest

import networkx as nx
from networkx.utils import graphs_equal

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy")


class TestConvertScipy:
    def setup_method(self):
        self.G1 = nx.barbell_graph(10, 3)
        self.G2 = nx.cycle_graph(10, create_using=nx.DiGraph)

        self.G3 = self.create_weighted(nx.Graph())
        self.G4 = self.create_weighted(nx.DiGraph())

    def test_exceptions(self):
        class G:
            format = None

        pytest.raises(nx.NetworkXError, nx.to_networkx_graph, G)

    def create_weighted(self, G):
        g = nx.cycle_graph(4)
        e = list(g.edges())
        source = [u for u, v in e]
        dest = [v for u, v in e]
        weight = [s + 10 for s in source]
        ex = zip(source, dest, weight)
        G.add_weighted_edges_from(ex)
        return G

    def identity_conversion(self, G, A, create_using):
        GG = nx.from_scipy_sparse_array(A, create_using=create_using)
        assert nx.is_isomorphic(G, GG)

        GW = nx.to_networkx_graph(A, create_using=create_using)
        assert nx.is_isomorphic(G, GW)

        GI = nx.empty_graph(0, create_using).__class__(A)
        assert nx.is_isomorphic(G, GI)

        ACSR = A.tocsr()
        GI = nx.empty_graph(0, create_using).__class__(ACSR)
        assert nx.is_isomorphic(G, GI)

        ACOO = A.tocoo()
        GI = nx.empty_graph(0, create_using).__class__(ACOO)
        assert nx.is_isomorphic(G, GI)

        ACSC = A.tocsc()
        GI = nx.empty_graph(0, create_using).__class__(ACSC)
        assert nx.is_isomorphic(G, GI)

        AD = A.todense()
        GI = nx.empty_graph(0, create_using).__class__(AD)
        assert nx.is_isomorphic(G, GI)

        AA = A.toarray()
        GI = nx.empty_graph(0, create_using).__class__(AA)
        assert nx.is_isomorphic(G, GI)

    def test_shape(self):
        "Conversion from non-square sparse array."
        A = sp.sparse.lil_array([[1, 2, 3], [4, 5, 6]])
        pytest.raises(nx.NetworkXError, nx.from_scipy_sparse_array, A)

    def test_identity_graph_matrix(self):
        "Conversion from graph to sparse matrix to graph."
        A = nx.to_scipy_sparse_array(self.G1)
        self.identity_conversion(self.G1, A, nx.Graph())

    def test_identity_digraph_matrix(self):
        "Conversion from digraph to sparse matrix to digraph."
        A = nx.to_scipy_sparse_array(self.G2)
        self.identity_conversion(self.G2, A, nx.DiGraph())

    def test_identity_weighted_graph_matrix(self):
        """Conversion from weighted graph to sparse matrix to weighted graph."""
        A = nx.to_scipy_sparse_array(self.G3)
        self.identity_conversion(self.G3, A, nx.Graph())

    def test_identity_weighted_digraph_matrix(self):
        """Conversion from weighted digraph to sparse matrix to weighted digraph."""
        A = nx.to_scipy_sparse_array(self.G4)
        self.identity_conversion(self.G4, A, nx.DiGraph())

    def test_nodelist(self):
        """Conversion from graph to sparse matrix to graph with nodelist."""
        P4 = nx.path_graph(4)
        P3 = nx.path_graph(3)
        nodelist = list(P3.nodes())
        A = nx.to_scipy_sparse_array(P4, nodelist=nodelist)
        GA = nx.Graph(A)
        assert nx.is_isomorphic(GA, P3)

        pytest.raises(nx.NetworkXError, nx.to_scipy_sparse_array, P3, nodelist=[])
        # Test nodelist duplicates.
        long_nl = nodelist + [0]
        pytest.raises(nx.NetworkXError, nx.to_scipy_sparse_array, P3, nodelist=long_nl)

        # Test nodelist contains non-nodes
        non_nl = [-1, 0, 1, 2]
        pytest.raises(nx.NetworkXError, nx.to_scipy_sparse_array, P3, nodelist=non_nl)

    def test_weight_keyword(self):
        WP4 = nx.Graph()
        WP4.add_edges_from((n, n + 1, {"weight": 0.5, "other": 0.3}) for n in range(3))
        P4 = nx.path_graph(4)
        A = nx.to_scipy_sparse_array(P4)
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )
        np.testing.assert_equal(
            0.5 * A.todense(), nx.to_scipy_sparse_array(WP4).todense()
        )
        np.testing.assert_equal(
            0.3 * A.todense(), nx.to_scipy_sparse_array(WP4, weight="other").todense()
        )

    def test_format_keyword(self):
        WP4 = nx.Graph()
        WP4.add_edges_from((n, n + 1, {"weight": 0.5, "other": 0.3}) for n in range(3))
        P4 = nx.path_graph(4)
        A = nx.to_scipy_sparse_array(P4, format="csr")
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )

        A = nx.to_scipy_sparse_array(P4, format="csc")
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )

        A = nx.to_scipy_sparse_array(P4, format="coo")
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )

        A = nx.to_scipy_sparse_array(P4, format="bsr")
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )

        A = nx.to_scipy_sparse_array(P4, format="lil")
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )

        A = nx.to_scipy_sparse_array(P4, format="dia")
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )

        A = nx.to_scipy_sparse_array(P4, format="dok")
        np.testing.assert_equal(
            A.todense(), nx.to_scipy_sparse_array(WP4, weight=None).todense()
        )

    def test_format_keyword_raise(self):
        with pytest.raises(nx.NetworkXError):
            WP4 = nx.Graph()
            WP4.add_edges_from(
                (n, n + 1, {"weight": 0.5, "other": 0.3}) for n in range(3)
            )
            P4 = nx.path_graph(4)
            nx.to_scipy_sparse_array(P4, format="any_other")

    def test_null_raise(self):
        with pytest.raises(nx.NetworkXError):
            nx.to_scipy_sparse_array(nx.Graph())

    def test_empty(self):
        G = nx.Graph()
        G.add_node(1)
        M = nx.to_scipy_sparse_array(G)
        np.testing.assert_equal(M.toarray(), np.array([[0]]))

    def test_ordering(self):
        G = nx.DiGraph()
        G.add_edge(1, 2)
        G.add_edge(2, 3)
        G.add_edge(3, 1)
        M = nx.to_scipy_sparse_array(G, nodelist=[3, 2, 1])
        np.testing.assert_equal(
            M.toarray(), np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        )

    def test_selfloop_graph(self):
        G = nx.Graph([(1, 1)])
        M = nx.to_scipy_sparse_array(G)
        np.testing.assert_equal(M.toarray(), np.array([[1]]))

        G.add_edges_from([(2, 3), (3, 4)])
        M = nx.to_scipy_sparse_array(G, nodelist=[2, 3, 4])
        np.testing.assert_equal(
            M.toarray(), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        )

    def test_selfloop_digraph(self):
        G = nx.DiGraph([(1, 1)])
        M = nx.to_scipy_sparse_array(G)
        np.testing.assert_equal(M.toarray(), np.array([[1]]))

        G.add_edges_from([(2, 3), (3, 4)])
        M = nx.to_scipy_sparse_array(G, nodelist=[2, 3, 4])
        np.testing.assert_equal(
            M.toarray(), np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        )

    def test_from_scipy_sparse_array_parallel_edges(self):
        """Tests that the :func:`networkx.from_scipy_sparse_array` function
        interprets integer weights as the number of parallel edges when
        creating a multigraph.

        """
        A = sp.sparse.csr_array([[1, 1], [1, 2]])
        # First, with a simple graph, each integer entry in the adjacency
        # matrix is interpreted as the weight of a single edge in the graph.
        expected = nx.DiGraph()
        edges = [(0, 0), (0, 1), (1, 0)]
        expected.add_weighted_edges_from([(u, v, 1) for (u, v) in edges])
        expected.add_edge(1, 1, weight=2)
        actual = nx.from_scipy_sparse_array(
            A, parallel_edges=True, create_using=nx.DiGraph
        )
        assert graphs_equal(actual, expected)
        actual = nx.from_scipy_sparse_array(
            A, parallel_edges=False, create_using=nx.DiGraph
        )
        assert graphs_equal(actual, expected)
        # Now each integer entry in the adjacency matrix is interpreted as the
        # number of parallel edges in the graph if the appropriate keyword
        # argument is specified.
        edges = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 1)]
        expected = nx.MultiDiGraph()
        expected.add_weighted_edges_from([(u, v, 1) for (u, v) in edges])
        actual = nx.from_scipy_sparse_array(
            A, parallel_edges=True, create_using=nx.MultiDiGraph
        )
        assert graphs_equal(actual, expected)
        expected = nx.MultiDiGraph()
        expected.add_edges_from(set(edges), weight=1)
        # The sole self-loop (edge 0) on vertex 1 should have weight 2.
        expected[1][1][0]["weight"] = 2
        actual = nx.from_scipy_sparse_array(
            A, parallel_edges=False, create_using=nx.MultiDiGraph
        )
        assert graphs_equal(actual, expected)

    def test_symmetric(self):
        """Tests that a symmetric matrix has edges added only once to an
        undirected multigraph when using
        :func:`networkx.from_scipy_sparse_array`.

        """
        A = sp.sparse.csr_array([[0, 1], [1, 0]])
        G = nx.from_scipy_sparse_array(A, create_using=nx.MultiGraph)
        expected = nx.MultiGraph()
        expected.add_edge(0, 1, weight=1)
        assert graphs_equal(G, expected)


@pytest.mark.parametrize("sparse_format", ("csr", "csc", "dok"))
def test_from_scipy_sparse_array_formats(sparse_format):
    """Test all formats supported by _generate_weighted_edges."""
    # trinode complete graph with non-uniform edge weights
    expected = nx.Graph()
    expected.add_edges_from(
        [
            (0, 1, {"weight": 3}),
            (0, 2, {"weight": 2}),
            (1, 0, {"weight": 3}),
            (1, 2, {"weight": 1}),
            (2, 0, {"weight": 2}),
            (2, 1, {"weight": 1}),
        ]
    )
    A = sp.sparse.coo_array([[0, 3, 2], [3, 0, 1], [2, 1, 0]]).asformat(sparse_format)
    assert graphs_equal(expected, nx.from_scipy_sparse_array(A))


@pytest.mark.parametrize("sparse_format", ("csr", "csc", "coo"))
def test_to_scipy_sparse_array_undirected_selfloop_no_overflow(sparse_format):
    G_single = nx.Graph([(0, 0, {"weight": 1e308})])
    A_single = nx.to_scipy_sparse_array(G_single, dtype=float, format=sparse_format)
    np.testing.assert_array_equal(A_single.toarray(), np.array([[1e308]]))
    if sparse_format == "coo":
        assert A_single.nnz == 1

    G_mixed = nx.Graph(
        [
            (0, 0, {"weight": -1e308}),
            (0, 1, {"weight": 1e308}),
            (1, 1, {"weight": 1e308}),
        ]
    )
    A_mixed = nx.to_scipy_sparse_array(G_mixed, dtype=float, format=sparse_format)
    np.testing.assert_array_equal(
        A_mixed.toarray(), np.array([[-1e308, 1e308], [1e308, 1e308]])
    )

    MG = nx.MultiGraph(
        [
            (0, 0, {"weight": 6e307}),
            (0, 0, {"weight": 6e307}),
            (0, 1, {"weight": 5e307}),
            (0, 1, {"weight": 5e307}),
        ]
    )
    A_mg = nx.to_scipy_sparse_array(MG, dtype=float, format=sparse_format)
    np.testing.assert_array_equal(
        A_mg.toarray(), np.array([[1.2e308, 1.0e308], [1.0e308, 0.0]])
    )


@pytest.mark.parametrize("dtype", (int, float, bool, np.uint8))
def test_to_scipy_sparse_array_undirected_selfloop_dtypes(dtype):
    G = nx.Graph([(0, 0), (0, 1)])
    A = nx.to_scipy_sparse_array(G, dtype=dtype)
    expected = np.array([[1, 1], [1, 0]], dtype=dtype)
    assert A.dtype == expected.dtype
    np.testing.assert_array_equal(A.toarray(), expected)

    G_weighted = nx.Graph([(0, 0, {"weight": 5}), (0, 1, {"weight": 3})])
    A_unweighted = nx.to_scipy_sparse_array(G_weighted, weight=None, dtype=dtype)
    np.testing.assert_array_equal(A_unweighted.toarray(), expected)

    G_empty = nx.Graph()
    G_empty.add_nodes_from([0, 1])
    A_empty = nx.to_scipy_sparse_array(G_empty, dtype=dtype)
    np.testing.assert_array_equal(A_empty.toarray(), np.zeros((2, 2), dtype=dtype))


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_to_scipy_sparse_array_weight_none_ignores_none_attr(graph_cls):
    G = graph_cls([(0, 1, {None: 5.0}), (0, 0, {None: -3.0})])
    A = nx.to_scipy_sparse_array(G, weight=None)
    expected = (
        np.array([[1, 1], [0, 0]]) if G.is_directed() else np.array([[1, 1], [1, 0]])
    )
    np.testing.assert_array_equal(A.toarray(), expected)

    if G.is_multigraph():
        MG = graph_cls([(0, 1, {None: 5.0}), (0, 1, {None: -5.0})])
        A_mg = nx.to_scipy_sparse_array(MG, weight=None)
        expected_mg = (
            np.array([[0, 2], [0, 0]])
            if MG.is_directed()
            else np.array([[0, 2], [2, 0]])
        )
        np.testing.assert_array_equal(A_mg.toarray(), expected_mg)


@pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
def test_to_scipy_sparse_array_multigraph_coo_sums_duplicates(graph_cls):
    MG = graph_cls([(0, 1, {"weight": 2}), (0, 1, {"weight": 3})])
    A = nx.to_scipy_sparse_array(MG, format="coo")
    assert A.has_canonical_format
    expected_nnz = 1 if MG.is_directed() else 2
    assert A.nnz == expected_nnz
    np.testing.assert_array_equal(A.data, [5] * expected_nnz)

    target_cls = nx.DiGraph if MG.is_directed() else nx.Graph
    H = nx.from_scipy_sparse_array(A, create_using=target_cls)
    assert H[0][1]["weight"] == 5


def test_from_scipy_sparse_array_unsummed_duplicates_no_mutation():
    A_coo = sp.sparse.coo_array(([2, 3], ([0, 0], [1, 1])), shape=(2, 2))
    assert not A_coo.has_canonical_format
    G_coo = nx.from_scipy_sparse_array(A_coo, create_using=nx.DiGraph)
    assert G_coo[0][1]["weight"] == 5
    # Must not mutate caller's sparse array
    assert A_coo.nnz == 2
    assert not A_coo.has_canonical_format

    A_csr = sp.sparse.csr_array(([2, 3], [1, 1], [0, 2, 2]), shape=(2, 2))
    assert not A_csr.has_canonical_format
    G_csr = nx.from_scipy_sparse_array(A_csr, create_using=nx.DiGraph)
    assert G_csr[0][1]["weight"] == 5
    assert A_csr.nnz == 2
    assert not A_csr.has_canonical_format


@pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
@pytest.mark.parametrize(
    "sparse_format", ("coo", "csr", "csc", "bsr", "lil", "dia", "dok")
)
def test_to_scipy_sparse_array_multigraph_nonfinite_sum_no_warning(
    graph_cls, sparse_format
):
    MG_nan = graph_cls([(0, 1, {"weight": np.inf}), (0, 1, {"weight": -np.inf})])
    A_nan = nx.to_scipy_sparse_array(MG_nan, format=sparse_format)
    arr_nan = A_nan.toarray()
    assert np.isnan(arr_nan[0, 1])
    if not MG_nan.is_directed():
        assert np.isnan(arr_nan[1, 0])
    if sparse_format == "coo":
        assert A_nan.has_canonical_format
        assert A_nan.nnz == (1 if MG_nan.is_directed() else 2)

    MG_over = graph_cls([(0, 1, {"weight": 1e308}), (0, 1, {"weight": 1e308})])
    A_over = nx.to_scipy_sparse_array(MG_over, format=sparse_format)
    arr_over = A_over.toarray()
    assert arr_over[0, 1] == np.inf
    if not MG_over.is_directed():
        assert arr_over[1, 0] == np.inf
    if sparse_format == "coo":
        assert A_over.has_canonical_format
        assert A_over.nnz == (1 if MG_over.is_directed() else 2)

    MG_cplx = graph_cls(
        [
            (0, 1, {"weight": complex(np.inf, 0.0)}),
            (0, 1, {"weight": complex(-np.inf, 0.0)}),
        ]
    )
    A_cplx = nx.to_scipy_sparse_array(MG_cplx, format=sparse_format)
    assert np.isnan(A_cplx.toarray()[0, 1].real)


def test_from_scipy_sparse_array_unsummed_nonfinite_duplicates_no_warning():
    A_nan = sp.sparse.coo_array(([np.inf, -np.inf], ([0, 0], [1, 1])), shape=(2, 2))
    assert not A_nan.has_canonical_format
    G_nan = nx.from_scipy_sparse_array(A_nan, create_using=nx.DiGraph)
    assert np.isnan(G_nan[0][1]["weight"])
    assert A_nan.nnz == 2
    assert not A_nan.has_canonical_format

    A_over = sp.sparse.coo_array(([1e308, 1e308], ([0, 0], [1, 1])), shape=(2, 2))
    assert not A_over.has_canonical_format
    G_over = nx.from_scipy_sparse_array(A_over, create_using=nx.DiGraph)
    assert G_over[0][1]["weight"] == np.inf
    assert A_over.nnz == 2
    assert not A_over.has_canonical_format

    A_cplx = sp.sparse.coo_array(
        ([complex(1e308, 0.0), complex(1e308, 0.0)], ([0, 0], [1, 1])), shape=(2, 2)
    )
    assert not A_cplx.has_canonical_format
    G_cplx = nx.from_scipy_sparse_array(A_cplx, create_using=nx.DiGraph)
    assert G_cplx[0][1]["weight"].real == np.inf
    assert A_cplx.nnz == 2
    assert not A_cplx.has_canonical_format


@pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
@pytest.mark.parametrize("sparse_format", ("csr", "csc", "coo", "dok", "lil"))
def test_to_scipy_sparse_array_multigraph_narrow_numpy_no_overflow(
    graph_cls, sparse_format
):
    for w1, w2, expected in (
        (np.uint8(200), np.uint8(100), 300),
        (np.int8(80), np.int8(80), 160),
        (np.int8(-80), np.int8(-80), -160),
        (np.uint16(40000), np.uint16(40000), 80000),
        (np.int16(20000), np.int16(20000), 40000),
        (np.bool_(True), np.bool_(True), 2),
    ):
        MG = graph_cls([(0, 1, {"weight": w1}), (0, 1, {"weight": w2})])
        A = nx.to_scipy_sparse_array(MG, format=sparse_format)
        assert A.toarray()[0, 1] == expected
        np.testing.assert_allclose(A.toarray(), nx.to_numpy_array(MG))

    MG_sl = graph_cls(
        [(0, 0, {"weight": np.uint8(200)}), (0, 0, {"weight": np.uint8(200)})]
    )
    A_sl = nx.to_scipy_sparse_array(MG_sl, format=sparse_format)
    assert A_sl.toarray()[0, 0] == 400
    np.testing.assert_allclose(A_sl.toarray(), nx.to_numpy_array(MG_sl))

    MG_f32 = graph_cls(
        [(0, 1, {"weight": np.float32(3e38)}), (0, 1, {"weight": np.float32(3e38)})]
    )
    A_f32 = nx.to_scipy_sparse_array(MG_f32, format=sparse_format)
    assert np.isfinite(A_f32.toarray()[0, 1])
    np.testing.assert_allclose(A_f32.toarray(), nx.to_numpy_array(MG_f32))

    # Explicit dtype override must be respected
    MG_u8 = graph_cls(
        [(0, 1, {"weight": np.uint8(20)}), (0, 1, {"weight": np.uint8(30)})]
    )
    A_explicit = nx.to_scipy_sparse_array(MG_u8, dtype=np.uint8, format=sparse_format)
    assert A_explicit.dtype == np.uint8
    assert A_explicit.toarray()[0, 1] == 50


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize("sparse_format", ("csr", "csc", "coo", "dok", "lil"))
def test_to_scipy_sparse_array_float16_decimal_fraction(graph_cls, sparse_format):
    from decimal import Decimal
    from fractions import Fraction

    for wt in (np.float16(1.5), Decimal("1.5"), Fraction(1, 2)):
        G = graph_cls([(0, 1, {"weight": wt})])
        A = nx.to_scipy_sparse_array(G, format=sparse_format)
        np.testing.assert_allclose(A.toarray(), nx.to_numpy_array(G))
        assert A.toarray()[0, 1] == pytest.approx(float(wt))

    if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
        MG = graph_cls([(0, 1, {"weight": Decimal("1.5")}), (0, 1, {"weight": 2.0})])
        A_mix = nx.to_scipy_sparse_array(MG, format=sparse_format)
        np.testing.assert_allclose(A_mix.toarray(), nx.to_numpy_array(MG))
        assert A_mix.toarray()[0, 1] == pytest.approx(3.5)

    G_cplx_bool = graph_cls(
        [
            (0, 1, {"weight": Decimal("1.5")}),
            (1, 2, {"weight": 1j}),
            (2, 3, {"weight": np.bool_(True)}),
        ]
    )
    A_cb = nx.to_scipy_sparse_array(G_cplx_bool, format=sparse_format)
    assert A_cb.dtype == np.complex128
    assert A_cb.toarray()[0, 1] == pytest.approx(1.5 + 0j)
    assert A_cb.toarray()[1, 2] == pytest.approx(1j)
    assert A_cb.toarray()[2, 3] == pytest.approx(1.0 + 0j)


@pytest.mark.parametrize("sparse_format", ("csr", "csc", "coo", "lil", "dok", "bsr"))
def test_to_scipy_sparse_array_planar_embedding(sparse_format):
    G = nx.complete_graph(4)
    is_planar, P = nx.check_planarity(G)
    assert is_planar

    nodelist = list(G)
    A_G = nx.to_scipy_sparse_array(G, nodelist=nodelist, format=sparse_format)
    A_P = nx.to_scipy_sparse_array(P, nodelist=nodelist, format=sparse_format)
    np.testing.assert_array_equal(A_P.toarray(), A_G.toarray())
    if sparse_format == "coo":
        assert A_P.nnz == A_G.nnz

    # Views and subset nodelists must not double-count
    A_view = nx.to_scipy_sparse_array(
        P.copy(as_view=True), nodelist=nodelist, format=sparse_format
    )
    np.testing.assert_array_equal(A_view.toarray(), A_G.toarray())

    sub = [0, 1, 2]
    np.testing.assert_array_equal(
        nx.to_scipy_sparse_array(P, nodelist=sub, format=sparse_format).toarray(),
        nx.to_scipy_sparse_array(G, nodelist=sub, format=sparse_format).toarray(),
    )

    # weight=None and adjacency/laplacian matrices must match Graph
    np.testing.assert_array_equal(
        nx.to_scipy_sparse_array(
            P, nodelist=nodelist, weight=None, format=sparse_format
        ).toarray(),
        A_G.toarray(),
    )
    np.testing.assert_array_equal(
        nx.adjacency_matrix(P, nodelist=nodelist).toarray(),
        nx.adjacency_matrix(G, nodelist=nodelist).toarray(),
    )
    np.testing.assert_array_equal(
        nx.laplacian_matrix(P, nodelist=nodelist).toarray(),
        nx.laplacian_matrix(G, nodelist=nodelist).toarray(),
    )

    # Half-edge weights (symmetric and asymmetric) must not be doubled or summed across twins
    _, P_w = nx.check_planarity(nx.path_graph(3))
    P_w[0][1]["w"] = 3
    P_w[1][0]["w"] = 5
    A_w = nx.to_scipy_sparse_array(
        P_w, nodelist=[0, 1, 2], weight="w", format=sparse_format
    )
    expected_w = np.array([[0, 3, 0], [5, 0, 1], [0, 1, 0]])
    np.testing.assert_array_equal(A_w.toarray(), expected_w)

    # Edgeless PlanarEmbedding
    P_empty = nx.PlanarEmbedding()
    P_empty.add_nodes_from([0, 1])
    np.testing.assert_array_equal(
        nx.to_scipy_sparse_array(P_empty, format=sparse_format).toarray(),
        np.zeros((2, 2)),
    )
