import pytest

import networkx as nx

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestBetheHessian:
    @classmethod
    def setup_class(cls):
        deg = [3, 2, 2, 1, 0]
        cls.G = nx.havel_hakimi_graph(deg)
        cls.P = nx.path_graph(3)

    def test_bethe_hessian(self):
        "Bethe Hessian matrix"
        # fmt: off
        H = np.array([[4, -2, 0],
                      [-2, 5, -2],
                      [0, -2, 4]])
        # fmt: on
        permutation = [2, 0, 1]
        # Bethe Hessian gives expected form
        np.testing.assert_equal(nx.bethe_hessian_matrix(self.P, r=2).todense(), H)
        # nodelist is correctly implemented
        np.testing.assert_equal(
            nx.bethe_hessian_matrix(self.P, r=2, nodelist=permutation).todense(),
            H[np.ix_(permutation, permutation)],
        )
        # Equal to Laplacian matrix when r=1
        np.testing.assert_equal(
            nx.bethe_hessian_matrix(self.G, r=1).todense(),
            nx.laplacian_matrix(self.G).todense(),
        )
        # Correct default for the regularizer r
        np.testing.assert_equal(
            nx.bethe_hessian_matrix(self.G).todense(),
            nx.bethe_hessian_matrix(self.G, r=1.25).todense(),
        )

    def test_bethe_hessian_nodelist_default_r(self):
        K5 = nx.complete_graph(5)
        sub = [0, 1, 2]
        np.testing.assert_allclose(
            nx.bethe_hessian_matrix(K5, nodelist=sub).toarray(),
            nx.bethe_hessian_matrix(K5.subgraph(sub), nodelist=sub).toarray(),
        )
        np.testing.assert_allclose(
            nx.bethe_hessian_matrix(self.G, nodelist=sub).toarray(),
            nx.bethe_hessian_matrix(self.G.subgraph(sub), nodelist=sub).toarray(),
        )

    def test_bethe_hessian_weighted_default_r(self):
        G_w = nx.Graph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 2.0})])
        # Weighted degrees are [2, 4, 2], so r = (4 + 16 + 4) / 8 - 1 = 2.0
        np.testing.assert_allclose(
            nx.bethe_hessian_matrix(G_w).toarray(),
            nx.bethe_hessian_matrix(G_w, r=2.0).toarray(),
        )

    def test_bethe_hessian_edgeless_default_r(self):
        G_empty = nx.empty_graph(3)
        np.testing.assert_equal(
            nx.bethe_hessian_matrix(G_empty).toarray(), np.zeros((3, 3))
        )
        np.testing.assert_allclose(
            nx.bethe_hessian_spectrum(G_empty), np.zeros(3), atol=1e-12
        )

        G_iso = nx.path_graph(2)
        G_iso.add_nodes_from([2, 3])
        np.testing.assert_equal(
            nx.bethe_hessian_matrix(G_iso, nodelist=[2, 3]).toarray(), np.zeros((2, 2))
        )

    @pytest.mark.parametrize("r", (2, -1))
    @pytest.mark.parametrize(
        ("weight", "expected_val"),
        [(np.uint8(200), 200.0), (np.int8(100), 100.0)],
    )
    def test_bethe_hessian_narrow_int_weights(self, weight, expected_val, r):
        G = nx.Graph([(0, 1, {"weight": weight})])
        H = nx.bethe_hessian_matrix(G, r=r).toarray()
        diag = (r**2 - 1.0) + expected_val
        off = -r * expected_val
        expected = np.array([[diag, off], [off, diag]])
        np.testing.assert_allclose(H, expected)

    def test_bethe_hessian_large_weights_no_overflow(self):
        n = 200
        w = 1e151
        G = nx.complete_graph(n)
        for u, v in G.edges():
            G[u][v]["weight"] = w
        H = nx.bethe_hessian_matrix(G)
        assert np.all(np.isfinite(H.data))
        d = (n - 1) * w
        r = d - 1.0
        np.testing.assert_allclose(H.diagonal(), np.full(n, r**2 - 1.0 + d), rtol=1e-12)
        assert H[0, 1] == pytest.approx(-r * w, rel=1e-12)
