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

    def test_bethe_hessian_extreme_1e308_no_warning(self):
        import warnings

        G = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (0, 3, {"weight": 1e308}),
            ]
        )
        G_mid = nx.Graph(
            [
                (0, 1, {"weight": 1e155}),
                (0, 2, {"weight": 1e155}),
                (0, 3, {"weight": 1e155}),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            H1 = nx.bethe_hessian_matrix(G, r=1.0).toarray()
            L = nx.laplacian_matrix(G).toarray()
            np.testing.assert_array_equal(H1, L)

            H_def = nx.bethe_hessian_matrix(G).toarray()
            assert not np.any(np.isnan(H_def))
            np.testing.assert_array_equal(H_def, H_def.T)

            # Moderate-extreme weights where r^2 overflows Python float **
            H_mid = nx.bethe_hessian_matrix(G_mid).toarray()
            assert not np.any(np.isnan(H_mid))
            np.testing.assert_array_equal(H_mid, H_mid.T)

    def test_bethe_hessian_selfloop_extreme_and_complex_r(self):
        import warnings

        G_sl = nx.Graph([(0, 0, {"weight": 1e308}), (0, 1, {"weight": 1e308})])
        G_sl_unit = nx.Graph([(0, 0), (0, 1)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            H1 = nx.bethe_hessian_matrix(G_sl, r=1.0, nodelist=[0, 1]).toarray()
            L = nx.laplacian_matrix(G_sl, nodelist=[0, 1]).toarray()
            np.testing.assert_array_equal(H1, L)
            np.testing.assert_array_equal(
                H1, np.array([[1e308, -1e308], [-1e308, 1e308]])
            )

            H15 = nx.bethe_hessian_matrix(G_sl, r=1.5, nodelist=[0, 1]).toarray()
            np.testing.assert_allclose(
                H15, np.array([[0.5e308, -1.5e308], [-1.5e308, 1e308]]), rtol=1e-12
            )

            H2 = nx.bethe_hessian_matrix(G_sl, r=2.0, nodelist=[0, 1]).toarray()
            assert H2[0, 0] == 3.0
            assert H2[1, 1] == 1e308
            assert H2[0, 1] == -np.inf and H2[1, 0] == -np.inf

            r_c64 = np.complex64(1 + 2j)
            H_c64 = nx.bethe_hessian_matrix(self.P, r=r_c64).toarray()
            H_c128 = nx.bethe_hessian_matrix(self.P, r=complex(1, 2)).toarray()
            assert np.iscomplexobj(H_c64)
            np.testing.assert_allclose(H_c64, H_c128)

            H_sl_c64 = nx.bethe_hessian_matrix(
                G_sl_unit, r=r_c64, nodelist=[0, 1]
            ).toarray()
            H_sl_c128 = nx.bethe_hessian_matrix(
                G_sl_unit, r=complex(1, 2), nodelist=[0, 1]
            ).toarray()
            assert np.iscomplexobj(H_sl_c64)
            np.testing.assert_allclose(H_sl_c64, H_sl_c128)

    def test_bethe_hessian_selfloop_overflow_r_sq(self):
        import warnings

        G_sl = nx.Graph([(0, 0, {"weight": 1e308}), (0, 1, {"weight": 1e308})])
        G_sl_200 = nx.Graph([(0, 0, {"weight": 1e200}), (0, 1, {"weight": 1e200})])
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            H_def = nx.bethe_hessian_matrix(G_sl, nodelist=[0, 1]).toarray()
            assert not np.any(np.isnan(H_def))
            assert H_def[0, 0] == np.inf
            np.testing.assert_array_equal(H_def, H_def.T)

            H_200 = nx.bethe_hessian_matrix(
                G_sl_200, r=1e200, nodelist=[0, 1]
            ).toarray()
            assert np.isfinite(H_200[0, 0])
            assert H_200[0, 0] == pytest.approx(2e200, rel=1e-12)
            assert H_200[1, 1] == np.inf
            assert H_200[0, 1] == -np.inf and H_200[1, 0] == -np.inf

    def test_bethe_hessian_infinite_and_nan_selfloops(self):
        import warnings

        G_pos_inf = nx.Graph([(0, 0, {"weight": np.inf}), (0, 1, {"weight": 1.0})])
        G_neg_inf = nx.Graph([(0, 0, {"weight": -np.inf}), (0, 1, {"weight": 1.0})])
        G_nan = nx.Graph([(0, 0, {"weight": np.nan}), (0, 1, {"weight": 1.0})])

        with warnings.catch_warnings():
            warnings.simplefilter("error")

            # r = -1.0: (1 - (-1)) * (+inf) = +inf, no inf - inf NaN
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_pos_inf, r=-1.0, nodelist=[0, 1]).toarray(),
                np.array([[np.inf, 1.0], [1.0, 1.0]]),
            )
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_neg_inf, r=-1.0, nodelist=[0, 1]).toarray(),
                np.array([[-np.inf, 1.0], [1.0, 1.0]]),
            )

            # r = 0.0
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_pos_inf, r=0.0, nodelist=[0, 1]).toarray(),
                np.array([[np.inf, 0.0], [0.0, 0.0]]),
            )
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_neg_inf, r=0.0, nodelist=[0, 1]).toarray(),
                np.array([[-np.inf, 0.0], [0.0, 0.0]]),
            )

            # r = 1.0: matches laplacian_matrix (self-loop cancels, NaN propagates)
            for G_inf in (G_pos_inf, G_neg_inf):
                np.testing.assert_array_equal(
                    nx.bethe_hessian_matrix(G_inf, r=1.0, nodelist=[0, 1]).toarray(),
                    np.array([[1.0, -1.0], [-1.0, 1.0]]),
                )
                H_c1 = nx.bethe_hessian_matrix(
                    G_inf, r=1.0 + 0.0j, nodelist=[0, 1]
                ).toarray()
                assert np.iscomplexobj(H_c1)
                np.testing.assert_array_equal(
                    H_c1,
                    np.array([[1.0 + 0.0j, -1.0 + 0.0j], [-1.0 + 0.0j, 1.0 + 0.0j]]),
                )
            H_nan_1 = nx.bethe_hessian_matrix(G_nan, r=1.0, nodelist=[0, 1]).toarray()
            assert np.isnan(H_nan_1[0, 0])
            assert H_nan_1[0, 1] == -1.0 and H_nan_1[1, 0] == -1.0
            assert H_nan_1[1, 1] == 1.0
            H_nan_c1 = nx.bethe_hessian_matrix(
                G_nan, r=1.0 + 0.0j, nodelist=[0, 1]
            ).toarray()
            assert np.iscomplexobj(H_nan_c1)
            assert np.isnan(H_nan_c1[0, 0])
            assert H_nan_c1[0, 1] == -1.0 + 0.0j and H_nan_c1[1, 0] == -1.0 + 0.0j
            assert H_nan_c1[1, 1] == 1.0 + 0.0j

            # r = 2.0
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_pos_inf, r=2.0, nodelist=[0, 1]).toarray(),
                np.array([[-np.inf, -2.0], [-2.0, 4.0]]),
            )
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_neg_inf, r=2.0, nodelist=[0, 1]).toarray(),
                np.array([[np.inf, -2.0], [-2.0, 4.0]]),
            )

            # Overflowing r^2 with +-inf self-loops
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_pos_inf, r=1e200, nodelist=[0, 1]).toarray(),
                np.array([[-np.inf, -1e200], [-1e200, np.inf]]),
            )
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_neg_inf, r=1e200, nodelist=[0, 1]).toarray(),
                np.array([[np.inf, -1e200], [-1e200, np.inf]]),
            )
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_pos_inf, r=-1e200, nodelist=[0, 1]).toarray(),
                np.array([[np.inf, 1e200], [1e200, np.inf]]),
            )
            np.testing.assert_array_equal(
                nx.bethe_hessian_matrix(G_neg_inf, r=-1e200, nodelist=[0, 1]).toarray(),
                np.array([[-np.inf, 1e200], [1e200, np.inf]]),
            )

            # NaN self-loop propagates cleanly without corrupting other entries
            for r in (-1.0, 0.0, 2.0, 1e200):
                H_nan = nx.bethe_hessian_matrix(G_nan, r=r, nodelist=[0, 1]).toarray()
                assert np.isnan(H_nan[0, 0])
                assert H_nan[0, 1] == -r and H_nan[1, 0] == -r
                assert not np.isnan(H_nan[1, 1])
