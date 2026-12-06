import pytest

import networkx as nx

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestSpectrum:
    @classmethod
    def setup_class(cls):
        deg = [3, 2, 2, 1, 0]
        cls.G = nx.havel_hakimi_graph(deg)
        cls.P = nx.path_graph(3)
        cls.WG = nx.Graph(
            (u, v, {"weight": 0.5, "other": 0.3}) for (u, v) in cls.G.edges()
        )
        cls.WG.add_node(4)
        cls.DG = nx.DiGraph()
        nx.add_path(cls.DG, [0, 1, 2])
        cls.Dcycle = nx.DiGraph()
        cls.Dcycle.add_weighted_edges_from([(1, 2, 2), (2, 3, 2), (3, 4, 2), (4, 1, 2)])

    def test_laplacian_spectrum(self):
        "Laplacian eigenvalues"
        evals = np.array([0, 0, 1, 3, 4])
        e = sorted(nx.laplacian_spectrum(self.G))
        np.testing.assert_almost_equal(e, evals)
        e = sorted(nx.laplacian_spectrum(self.WG, weight=None))
        np.testing.assert_almost_equal(e, evals)
        e = sorted(nx.laplacian_spectrum(self.WG))
        np.testing.assert_almost_equal(e, 0.5 * evals)
        e = sorted(nx.laplacian_spectrum(self.WG, weight="other"))
        np.testing.assert_almost_equal(e, 0.3 * evals)

    def test_normalized_laplacian_spectrum(self):
        "Normalized Laplacian eigenvalues"
        evals = np.array([0, 0, 0.7712864461218, 1.5, 1.7287135538781])
        e = sorted(nx.normalized_laplacian_spectrum(self.G))
        np.testing.assert_almost_equal(e, evals)
        e = sorted(nx.normalized_laplacian_spectrum(self.WG, weight=None))
        np.testing.assert_almost_equal(e, evals)
        e = sorted(nx.normalized_laplacian_spectrum(self.WG))
        np.testing.assert_almost_equal(e, evals)
        e = sorted(nx.normalized_laplacian_spectrum(self.WG, weight="other"))
        np.testing.assert_almost_equal(e, evals)

    def test_magnetic_spectrum(self):
        "Magnetic Laplacian Eigenvalues"
        evals = np.array([0.0, 2.0, 2.0, 4.0])
        e = sorted(nx.magnetic_spectrum(self.Dcycle))
        np.testing.assert_allclose(e, evals, atol=1e-9)

    def test_normalized_magnetic_spectrum(self):
        "Normalized Magnetic Laplacian Eigenvalues"
        evals = np.array([0.0, 1.0, 1.0, 2.0])
        e = sorted(nx.magnetic_spectrum(self.Dcycle, normalized=True))
        np.testing.assert_allclose(e, evals, atol=1e-9)

    def test_normalized_magnetic_spectrum_isolated_and_selfloop(self):
        D = self.Dcycle.copy()
        D.add_node(5)  # isolated
        D.add_edge(6, 6)  # self-loop only
        e = sorted(nx.magnetic_spectrum(D, normalized=True))
        np.testing.assert_allclose(e, [0.0, 0.0, 0.0, 1.0, 1.0, 2.0], atol=1e-9)

        D_cancel = nx.DiGraph([(0, 1, {"weight": 2.0}), (1, 0, {"weight": -2.0})])
        np.testing.assert_allclose(
            sorted(nx.magnetic_spectrum(D_cancel, normalized=True)),
            [0.0, 0.0],
            atol=1e-12,
        )

    def test_magnetic_spectrum_raises(self):
        G = nx.cycle_graph(4)
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.magnetic_spectrum(G)
        MG = nx.MultiGraph(G)
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.magnetic_spectrum(MG)

    def test_adjacency_spectrum(self):
        "Adjacency eigenvalues"
        evals = np.array([-np.sqrt(2), 0, np.sqrt(2)])
        e = sorted(nx.adjacency_spectrum(self.P))
        np.testing.assert_almost_equal(e, evals)

    def test_modularity_spectrum(self):
        "Modularity eigenvalues"
        evals = np.array([-1.5, 0.0, 0.0])
        e = sorted(nx.modularity_spectrum(self.P))
        np.testing.assert_almost_equal(e, evals)
        # Directed modularity eigenvalues
        evals = np.array([-0.5, 0.0, 0.0])
        e = sorted(nx.modularity_spectrum(self.DG))
        np.testing.assert_almost_equal(e, evals)

    def test_bethe_hessian_spectrum(self):
        "Bethe Hessian eigenvalues"
        evals = np.array([0.5 * (9 - np.sqrt(33)), 4, 0.5 * (9 + np.sqrt(33))])
        e = sorted(nx.bethe_hessian_spectrum(self.P, r=2))
        np.testing.assert_almost_equal(e, evals)
        # Collapses back to Laplacian:
        e1 = sorted(nx.bethe_hessian_spectrum(self.P, r=1))
        e2 = sorted(nx.laplacian_spectrum(self.P))
        np.testing.assert_almost_equal(e1, e2)

    def test_directed_laplacian_spectrum_isomorphism_and_complex(self):
        DG1 = nx.DiGraph([(0, 1), (1, 2)])
        DG2 = nx.DiGraph([(2, 1), (1, 0)])

        def key(z):
            return (round(z.real, 8), round(z.imag, 8))

        expected_path = np.array([0.0, 1.0, 1.0])
        for fn in (nx.laplacian_spectrum, nx.normalized_laplacian_spectrum):
            e1 = sorted(fn(DG1), key=key)
            e2 = sorted(fn(DG2), key=key)
            np.testing.assert_allclose(e1, expected_path, atol=1e-12)
            np.testing.assert_allclose(e2, expected_path, atol=1e-12)

        C3 = nx.cycle_graph(3, create_using=nx.DiGraph)
        expected_c3 = np.array(
            [0.0, 1.5 - 0.5j * np.sqrt(3.0), 1.5 + 0.5j * np.sqrt(3.0)]
        )
        for fn in (nx.laplacian_spectrum, nx.normalized_laplacian_spectrum):
            e = sorted(fn(C3), key=key)
            np.testing.assert_allclose(e, expected_c3, atol=1e-12)

        MC3 = nx.MultiDiGraph([(0, 1), (0, 1), (1, 2), (1, 2), (2, 0), (2, 0)])
        np.testing.assert_allclose(
            sorted(nx.laplacian_spectrum(MC3), key=key), 2.0 * expected_c3, atol=1e-12
        )
        np.testing.assert_allclose(
            sorted(nx.normalized_laplacian_spectrum(MC3), key=key),
            expected_c3,
            atol=1e-12,
        )

    def test_laplacian_spectrum_unsigned_weights(self):
        G = nx.Graph([(0, 1, {"weight": np.uint8(1)}), (1, 2, {"weight": np.uint8(1)})])
        np.testing.assert_allclose(
            sorted(nx.laplacian_spectrum(G)), [0.0, 1.0, 3.0], atol=1e-12
        )
        np.testing.assert_allclose(
            sorted(nx.normalized_laplacian_spectrum(G)), [0.0, 1.0, 2.0], atol=1e-12
        )
