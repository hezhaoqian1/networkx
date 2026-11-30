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
