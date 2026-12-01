import pytest

import networkx as nx
from networkx.algorithms import bipartite
from networkx.utils import edges_equal

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy")


class TestBiadjacencyMatrix:
    def test_biadjacency_matrix_weight(self):
        G = nx.path_graph(5)
        G.add_edge(0, 1, weight=2, other=4)
        X = [1, 3]
        Y = [0, 2, 4]
        M = bipartite.biadjacency_matrix(G, X, weight="weight")
        assert M[0, 0] == 2
        M = bipartite.biadjacency_matrix(G, X, weight="other")
        assert M[0, 0] == 4

    def test_biadjacency_matrix(self):
        tops = [2, 5, 10]
        bots = [5, 10, 15]
        for i in range(len(tops)):
            G = bipartite.random_graph(tops[i], bots[i], 0.2)
            top = [n for n, d in G.nodes(data=True) if d["bipartite"] == 0]
            M = bipartite.biadjacency_matrix(G, top)
            assert M.shape[0] == tops[i]
            assert M.shape[1] == bots[i]

    def test_biadjacency_matrix_order(self):
        G = nx.path_graph(5)
        G.add_edge(0, 1, weight=2)
        X = [3, 1]
        Y = [4, 2, 0]
        M = bipartite.biadjacency_matrix(G, X, Y, weight="weight")
        assert M[1, 2] == 2

    def test_biadjacency_matrix_empty_graph(self):
        G = nx.empty_graph(2)
        M = nx.bipartite.biadjacency_matrix(G, [0])
        assert np.array_equal(M.toarray(), np.array([[0]]))

    def test_null_graph(self):
        with pytest.raises(nx.NetworkXError):
            bipartite.biadjacency_matrix(nx.Graph(), [])

    def test_empty_graph(self):
        with pytest.raises(nx.NetworkXError):
            bipartite.biadjacency_matrix(nx.Graph([(1, 0)]), [])

    def test_duplicate_row(self):
        with pytest.raises(nx.NetworkXError):
            bipartite.biadjacency_matrix(nx.Graph([(1, 0)]), [1, 1])

    def test_duplicate_col(self):
        with pytest.raises(nx.NetworkXError):
            bipartite.biadjacency_matrix(nx.Graph([(1, 0)]), [0], [1, 1])

    def test_format_keyword(self):
        with pytest.raises(nx.NetworkXError):
            bipartite.biadjacency_matrix(nx.Graph([(1, 0)]), [0], format="foo")

    def test_from_biadjacency_roundtrip(self):
        B1 = nx.path_graph(5)
        M = bipartite.biadjacency_matrix(B1, [0, 2, 4])
        B2 = bipartite.from_biadjacency_matrix(M)
        assert nx.is_isomorphic(B1, B2)

    def test_from_biadjacency_weight(self):
        M = sp.sparse.csc_array([[1, 2], [0, 3]])
        B = bipartite.from_biadjacency_matrix(M)
        assert edges_equal(B.edges(), [(0, 2), (0, 3), (1, 3)])
        B = bipartite.from_biadjacency_matrix(M, edge_attribute="weight")
        e = [(0, 2, {"weight": 1}), (0, 3, {"weight": 2}), (1, 3, {"weight": 3})]
        assert edges_equal(B.edges(data=True), e)

    def test_from_biadjacency_multigraph(self):
        M = sp.sparse.csc_array([[1, 2], [0, 3]])
        B = bipartite.from_biadjacency_matrix(M, create_using=nx.MultiGraph())
        assert edges_equal(B.edges(), [(0, 2), (0, 3), (0, 3), (1, 3), (1, 3), (1, 3)])

    @pytest.mark.parametrize("row_order", [None, ("a", "b"), (25, (0, 5, 10))])
    @pytest.mark.parametrize("column_order", [None, ("c", "d"), (26, (0, 5, 10))])
    @pytest.mark.parametrize(
        "create_using", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_from_biadjacency_nodelist(self, row_order, column_order, create_using):
        M = sp.sparse.csc_array([[1, 2], [0, 3]])
        B_default = bipartite.from_biadjacency_matrix(M, create_using=create_using())
        B = bipartite.from_biadjacency_matrix(
            M,
            create_using=create_using(),
            row_order=row_order,
            column_order=column_order,
        )

        row_order = row_order if row_order else list(range(M.shape[0]))
        column_order = (
            column_order
            if column_order
            else list(range(M.shape[0], M.shape[0] + M.shape[1]))
        )

        top_map = dict(enumerate(row_order))

        bottom_map = {idx + M.shape[0]: node for idx, node in enumerate(column_order)}

        def map_edges(edges):
            return [(top_map[u], bottom_map[v]) for u, v in edges]

        mapped_edges = map_edges(B_default.edges())
        assert edges_equal(mapped_edges, B.edges())

    def test_invalid_from_biadjacency_nodelist(self):
        M = sp.sparse.csc_array([[1, 2], [0, 3]])
        # For when top nodelist has the wrong length
        row_order_invalid = ["a", "b", "c"]
        # For when bottom nodelist has the wrong length
        column_order_invalid = ["c", "d", "e"]
        with pytest.raises(ValueError):
            bipartite.from_biadjacency_matrix(
                M,
                create_using=nx.MultiGraph(),
                row_order=row_order_invalid,
            )
        with pytest.raises(ValueError):
            bipartite.from_biadjacency_matrix(
                M,
                create_using=nx.MultiGraph(),
                column_order=column_order_invalid,
            )

    def test_biadjacency_matrix_no_crossing_edges(self):
        D = nx.DiGraph([(1, 0)])
        M = bipartite.biadjacency_matrix(D, row_order=[0], column_order=[1])
        assert M.shape == (1, 1)
        assert M.nnz == 0
        assert np.array_equal(M.toarray(), np.array([[0]]))

        G = nx.Graph([(2, 3)])
        G.add_nodes_from([0, 1])
        M2 = bipartite.biadjacency_matrix(G, row_order=[0], column_order=[1])
        assert M2.shape == (1, 1)
        assert M2.nnz == 0
        assert np.array_equal(M2.toarray(), np.array([[0]]))

    def test_biadjacency_matrix_weight_none_ignores_none_key(self):
        G = nx.Graph()
        G.add_edge(0, 1, weight=5)
        G[0][1][None] = 99
        M = bipartite.biadjacency_matrix(
            G, row_order=[0], column_order=[1], weight=None
        )
        assert np.array_equal(M.toarray(), np.array([[1]]))

    def test_from_biadjacency_overlapping_default_nodelist_raises(self):
        A = sp.sparse.csr_array([[1, 0], [0, 1]])
        # Default column_order is [2, 3], which overlaps explicit row_order=[2, 3]
        with pytest.raises(ValueError, match="overlap"):
            bipartite.from_biadjacency_matrix(A, row_order=[2, 3])
        # Default row_order is [0, 1], which overlaps explicit column_order=[0, 1]
        with pytest.raises(ValueError, match="overlap"):
            bipartite.from_biadjacency_matrix(A, column_order=[0, 1])

    def test_from_biadjacency_duplicate_nodelist_raises(self):
        A = sp.sparse.csr_array([[1, 0], [0, 1]])
        with pytest.raises(ValueError, match="duplicate"):
            bipartite.from_biadjacency_matrix(A, row_order=[0, 0], column_order=[2, 3])
        with pytest.raises(ValueError, match="duplicate"):
            bipartite.from_biadjacency_matrix(A, row_order=[0, 1], column_order=[2, 2])

    @pytest.mark.parametrize(
        "create_using", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_from_biadjacency_permuted_default_labels(self, create_using):
        A = sp.sparse.csr_array([[1, 0], [0, 1]])
        # Swapping default row/col integer ranges previously crashed with NetworkXUnfeasible
        G = bipartite.from_biadjacency_matrix(
            A, create_using=create_using(), row_order=[2, 3], column_order=[0, 1]
        )
        assert set(G.nodes()) == {0, 1, 2, 3}
        assert G.nodes[2]["bipartite"] == 0
        assert G.nodes[3]["bipartite"] == 0
        assert G.nodes[0]["bipartite"] == 1
        assert G.nodes[1]["bipartite"] == 1
        assert edges_equal(G.edges(), [(2, 0), (3, 1)])

        G2 = bipartite.from_biadjacency_matrix(
            A, create_using=create_using(), row_order=[1, 0], column_order=[3, 2]
        )
        assert edges_equal(G2.edges(), [(1, 3), (0, 2)])

    def test_invalid_from_biadjacency_nodelist_error_message(self):
        M = sp.sparse.csc_array([[1, 2], [0, 3]])
        with pytest.raises(ValueError, match=r"\(2\)"):
            bipartite.from_biadjacency_matrix(M, row_order=["a", "b", "c"])
        with pytest.raises(ValueError, match=r"\(2\)"):
            bipartite.from_biadjacency_matrix(M, column_order=["c", "d", "e"])

    @pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
    @pytest.mark.parametrize(
        "sparse_format", ("csr", "csc", "coo", "dok", "lil", "dia", "bsr", "dense")
    )
    def test_biadjacency_matrix_multigraph_narrow_numpy_no_overflow(
        self, graph_cls, sparse_format
    ):
        for w1, w2, expected in (
            (np.uint8(200), np.uint8(200), 400),
            (np.int8(80), np.int8(80), 160),
            (np.int8(-80), np.int8(-80), -160),
            (np.uint16(40000), np.uint16(40000), 80000),
            (np.int16(20000), np.int16(20000), 40000),
            (np.bool_(True), np.bool_(True), 2),
        ):
            MG = graph_cls([(0, 1, {"weight": w1}), (0, 1, {"weight": w2})])
            M = bipartite.biadjacency_matrix(
                MG, row_order=[0], column_order=[1], format=sparse_format
            )
            arr = M if sparse_format == "dense" else M.toarray()
            assert arr[0, 0] == expected
            if sparse_format == "coo":
                assert M.nnz == 1
                assert M.has_canonical_format

        MG_f32 = graph_cls(
            [
                (0, 1, {"weight": np.float32(3e38)}),
                (0, 1, {"weight": np.float32(3e38)}),
            ]
        )
        M_f32 = bipartite.biadjacency_matrix(
            MG_f32, row_order=[0], column_order=[1], format=sparse_format
        )
        arr_f32 = M_f32 if sparse_format == "dense" else M_f32.toarray()
        assert np.isfinite(arr_f32[0, 0])
        assert arr_f32[0, 0] == pytest.approx(6e38, rel=1e-6)

        # Explicit dtype override must be preserved
        MG_u8 = graph_cls(
            [(0, 1, {"weight": np.uint8(20)}), (0, 1, {"weight": np.uint8(30)})]
        )
        M_explicit = bipartite.biadjacency_matrix(
            MG_u8,
            row_order=[0],
            column_order=[1],
            dtype=np.uint8,
            format=sparse_format,
        )
        assert M_explicit.dtype == np.uint8
        arr_explicit = M_explicit if sparse_format == "dense" else M_explicit.toarray()
        assert arr_explicit[0, 0] == 50

    @pytest.mark.parametrize(
        "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    @pytest.mark.parametrize("sparse_format", ("csr", "csc", "coo", "dok", "lil"))
    def test_biadjacency_matrix_float16_decimal_fraction(
        self, graph_cls, sparse_format
    ):
        from decimal import Decimal
        from fractions import Fraction

        for wt in (np.float16(1.5), Decimal("1.5"), Fraction(1, 2)):
            G = graph_cls([(0, 1, {"weight": wt})])
            M = bipartite.biadjacency_matrix(
                G, row_order=[0], column_order=[1], format=sparse_format
            )
            assert M.toarray()[0, 0] == pytest.approx(float(wt))

            G_view = nx.subgraph_view(G, filter_node=lambda n: n in {0, 1})
            M_view = bipartite.biadjacency_matrix(
                G_view, row_order=[0], column_order=[1], format=sparse_format
            )
            assert M_view.toarray()[0, 0] == pytest.approx(float(wt))

        if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
            MG = graph_cls(
                [(0, 1, {"weight": Decimal("1.5")}), (0, 1, {"weight": 2.0})]
            )
            M_mix = bipartite.biadjacency_matrix(
                MG, row_order=[0], column_order=[1], format=sparse_format
            )
            assert M_mix.toarray()[0, 0] == pytest.approx(3.5)

        G_cplx = graph_cls(
            [
                (0, 2, {"weight": Decimal("1.5")}),
                (1, 2, {"weight": 1j}),
                (1, 3, {"weight": np.bool_(True)}),
            ]
        )
        M_cplx = bipartite.biadjacency_matrix(
            G_cplx, row_order=[0, 1], column_order=[2, 3], format=sparse_format
        )
        assert M_cplx.dtype == np.complex128
        arr = M_cplx.toarray()
        assert arr[0, 0] == pytest.approx(1.5 + 0j)
        assert arr[1, 0] == pytest.approx(1j)
        assert arr[1, 1] == pytest.approx(1.0 + 0j)

    @pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
    @pytest.mark.parametrize(
        "sparse_format", ("csr", "csc", "coo", "dok", "lil", "dia", "bsr", "dense")
    )
    def test_biadjacency_matrix_multigraph_nonfinite_duplicates_no_warning(
        self, graph_cls, sparse_format
    ):
        MG_nan = graph_cls(
            [
                (0, 1, {"weight": float("inf")}),
                (0, 1, {"weight": float("-inf")}),
            ]
        )
        M_nan = bipartite.biadjacency_matrix(
            MG_nan, row_order=[0], column_order=[1], format=sparse_format
        )
        arr_nan = M_nan if sparse_format == "dense" else M_nan.toarray()
        assert np.isnan(arr_nan[0, 0])

        MG_inf = graph_cls([(0, 1, {"weight": 1e308}), (0, 1, {"weight": 1e308})])
        M_inf = bipartite.biadjacency_matrix(
            MG_inf, row_order=[0], column_order=[1], format=sparse_format
        )
        arr_inf = M_inf if sparse_format == "dense" else M_inf.toarray()
        assert np.isposinf(arr_inf[0, 0])

    def test_biadjacency_matrix_overlapping_order_undirected(self):
        G = nx.Graph([(0, 1)])
        G.add_node(2)

        M1 = bipartite.biadjacency_matrix(G, [1, 0], [1, 2]).toarray()
        assert np.array_equal(M1, np.array([[0, 0], [1, 0]]))

        M2 = bipartite.biadjacency_matrix(G, [0, 1], [1, 2]).toarray()
        assert np.array_equal(M2, np.array([[1, 0], [0, 0]]))

        M_sym = bipartite.biadjacency_matrix(G, [0, 1], [0, 1]).toarray()
        assert np.array_equal(M_sym, np.array([[0, 1], [1, 0]]))

        M_perm = bipartite.biadjacency_matrix(G, [1, 0], [0, 1]).toarray()
        assert np.array_equal(M_perm, np.array([[1, 0], [0, 1]]))

        # Self-loops must not be doubled; parallel edges must sum symmetrically
        MG = nx.MultiGraph(
            [
                (0, 0, {"weight": 5}),
                (0, 1, {"weight": 2}),
                (0, 1, {"weight": 3}),
                (1, 2, {"weight": 7}),
            ]
        )
        M_mg = bipartite.biadjacency_matrix(MG, [1, 0, 2], [0, 1, 2]).toarray()
        expected = np.array([[5, 0, 7], [5, 5, 0], [0, 7, 0]])
        assert np.array_equal(M_mg, expected)

        # Full overlap must match adjacency matrix on both Graph and subgraph_view
        M_full = bipartite.biadjacency_matrix(MG, [0, 1, 2], [0, 1, 2]).toarray()
        assert np.array_equal(
            M_full, nx.to_scipy_sparse_array(MG, nodelist=[0, 1, 2]).toarray()
        )
        MG_view = nx.subgraph_view(MG, filter_node=lambda n: n in {0, 1})
        M_view = bipartite.biadjacency_matrix(MG_view, [1, 0], [0, 1]).toarray()
        assert np.array_equal(M_view, np.array([[5, 0], [5, 5]]))

        # Directed graphs still only consider successors (u -> v)
        D = nx.DiGraph([(0, 1)])
        D.add_node(2)
        assert np.array_equal(
            bipartite.biadjacency_matrix(D, [0, 1], [0, 1]).toarray(),
            np.array([[0, 1], [0, 0]]),
        )
        assert np.array_equal(
            bipartite.biadjacency_matrix(D, [1, 0], [1, 2]).toarray(),
            np.array([[0, 0], [1, 0]]),
        )
        assert np.array_equal(
            bipartite.biadjacency_matrix(D, [1, 0], [0, 2]).toarray(),
            np.array([[0, 0], [0, 0]]),
        )

    @pytest.mark.parametrize("create_using", (nx.MultiGraph, nx.MultiDiGraph))
    @pytest.mark.parametrize("dtype", (np.int8, np.int16, np.int32, np.int64))
    @pytest.mark.parametrize("sparse_format", ("csr", "csc", "coo", "dok", "lil"))
    def test_from_biadjacency_negative_integer_multigraph_raises(
        self, create_using, dtype, sparse_format
    ):
        A = sp.sparse.csr_array(np.array([[1, -3], [0, 2]], dtype=dtype)).asformat(
            sparse_format
        )
        with pytest.raises(
            ValueError,
            match="Negative integer entries cannot be converted to parallel edges",
        ):
            bipartite.from_biadjacency_matrix(A, create_using=create_using())

    def test_from_biadjacency_negative_entries_contracts(self):
        # Unsummed COO duplicates summing to negative must raise on multigraph
        A_neg_dup = sp.sparse.coo_array(
            (np.array([2, -5], dtype=np.int64), ([0, 0], [0, 0])), shape=(1, 1)
        )
        with pytest.raises(
            ValueError,
            match="Negative integer entries cannot be converted to parallel edges",
        ):
            bipartite.from_biadjacency_matrix(A_neg_dup, create_using=nx.MultiGraph())

        # Unsummed COO duplicates summing to positive must succeed with 3 parallel edges
        A_pos_dup = sp.sparse.coo_array(
            (np.array([5, -2], dtype=np.int64), ([0, 0], [0, 0])), shape=(1, 1)
        )
        MG_pos = bipartite.from_biadjacency_matrix(
            A_pos_dup, create_using=nx.MultiGraph()
        )
        assert MG_pos.number_of_edges(0, 1) == 3

        # Explicit zero stored in integer sparse matrix yields 0 edges without error
        A_zero = sp.sparse.csr_array(
            (np.array([0, 2], dtype=np.int64), ([0, 0], [0, 1])), shape=(1, 2)
        )
        MG_zero = bipartite.from_biadjacency_matrix(
            A_zero, create_using=nx.MultiGraph()
        )
        assert MG_zero.number_of_edges(0, 1) == 0
        assert MG_zero.number_of_edges(0, 2) == 2

        # Simple Graph/DiGraph and float-dtype MultiGraph/MultiDiGraph remain unchanged
        A_int = sp.sparse.csr_array(np.array([[-3, 2]], dtype=np.int64))
        for cls in (nx.Graph, nx.DiGraph):
            G = bipartite.from_biadjacency_matrix(A_int, create_using=cls())
            assert G[0][1]["weight"] == -3
            assert G[0][2]["weight"] == 2

        A_flt = sp.sparse.csr_array(np.array([[-2.5, 1.5]], dtype=np.float64))
        for cls in (nx.MultiGraph, nx.MultiDiGraph):
            MG = bipartite.from_biadjacency_matrix(A_flt, create_using=cls())
            assert MG.number_of_edges(0, 1) == 1
            assert MG[0][1][0]["weight"] == pytest.approx(-2.5)
