import pytest

import networkx as nx

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestLaplacian:
    @classmethod
    def setup_class(cls):
        deg = [3, 2, 2, 1, 0]
        cls.G = nx.havel_hakimi_graph(deg)
        cls.WG = nx.Graph(
            (u, v, {"weight": 0.5, "other": 0.3}) for (u, v) in cls.G.edges()
        )
        cls.WG.add_node(4)
        cls.MG = nx.MultiGraph(cls.G)

        # Graph with clsloops
        cls.Gsl = cls.G.copy()
        for node in cls.Gsl.nodes():
            cls.Gsl.add_edge(node, node)

        # Graph used as an example in Sec. 4.1 of Langville and Meyer,
        # "Google's PageRank and Beyond".
        cls.DiG = nx.DiGraph()
        cls.DiG.add_edges_from(
            (
                (1, 2),
                (1, 3),
                (3, 1),
                (3, 2),
                (3, 5),
                (4, 5),
                (4, 6),
                (5, 4),
                (5, 6),
                (6, 4),
            )
        )
        cls.DiMG = nx.MultiDiGraph(cls.DiG)
        cls.DiWG = nx.DiGraph(
            (u, v, {"weight": 0.5, "other": 0.3}) for (u, v) in cls.DiG.edges()
        )
        cls.DiGsl = cls.DiG.copy()
        for node in cls.DiGsl.nodes():
            cls.DiGsl.add_edge(node, node)

    def test_laplacian(self):
        "Graph Laplacian"
        # fmt: off
        NL = np.array([[ 3, -1, -1, -1,  0],
                       [-1,  2, -1,  0,  0],
                       [-1, -1,  2,  0,  0],
                       [-1,  0,  0,  1,  0],
                       [ 0,  0,  0,  0,  0]])
        # fmt: on
        WL = 0.5 * NL
        OL = 0.3 * NL
        # fmt: off
        DiNL = np.array([[ 2, -1, -1,  0,  0,  0],
                         [ 0,  0,  0,  0,  0,  0],
                         [-1, -1,  3, -1,  0,  0],
                         [ 0,  0,  0,  2, -1, -1],
                         [ 0,  0,  0, -1,  2, -1],
                         [ 0,  0,  0,  0, -1,  1]])
        # fmt: on
        DiWL = 0.5 * DiNL
        DiOL = 0.3 * DiNL
        np.testing.assert_equal(nx.laplacian_matrix(self.G).todense(), NL)
        np.testing.assert_equal(nx.laplacian_matrix(self.MG).todense(), NL)
        np.testing.assert_equal(
            nx.laplacian_matrix(self.G, nodelist=[0, 1]).todense(),
            np.array([[1, -1], [-1, 1]]),
        )
        np.testing.assert_equal(nx.laplacian_matrix(self.WG).todense(), WL)
        np.testing.assert_equal(nx.laplacian_matrix(self.WG, weight=None).todense(), NL)
        np.testing.assert_equal(
            nx.laplacian_matrix(self.WG, weight="other").todense(), OL
        )

        np.testing.assert_equal(nx.laplacian_matrix(self.DiG).todense(), DiNL)
        np.testing.assert_equal(nx.laplacian_matrix(self.DiMG).todense(), DiNL)
        np.testing.assert_equal(
            nx.laplacian_matrix(self.DiG, nodelist=[1, 2]).todense(),
            np.array([[1, -1], [0, 0]]),
        )
        np.testing.assert_equal(nx.laplacian_matrix(self.DiWG).todense(), DiWL)
        np.testing.assert_equal(
            nx.laplacian_matrix(self.DiWG, weight=None).todense(), DiNL
        )
        np.testing.assert_equal(
            nx.laplacian_matrix(self.DiWG, weight="other").todense(), DiOL
        )

    def test_normalized_laplacian(self):
        "Generalized Graph Laplacian"
        # fmt: off
        G = np.array([[ 1.   , -0.408, -0.408, -0.577,  0.],
                      [-0.408,  1.   , -0.5  ,  0.   ,  0.],
                      [-0.408, -0.5  ,  1.   ,  0.   ,  0.],
                      [-0.577,  0.   ,  0.   ,  1.   ,  0.],
                      [ 0.   ,  0.   ,  0.   ,  0.   ,  0.]])
        GL = np.array([[ 1.   , -0.408, -0.408, -0.577,  0.   ],
                       [-0.408,  1.   , -0.5  ,  0.   ,  0.   ],
                       [-0.408, -0.5  ,  1.   ,  0.   ,  0.   ],
                       [-0.577,  0.   ,  0.   ,  1.   ,  0.   ],
                       [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ]])
        Lsl = np.array([[ 0.75  , -0.2887, -0.2887, -0.3536,  0.    ],
                        [-0.2887,  0.6667, -0.3333,  0.    ,  0.    ],
                        [-0.2887, -0.3333,  0.6667,  0.    ,  0.    ],
                        [-0.3536,  0.    ,  0.    ,  0.5   ,  0.    ],
                        [ 0.    ,  0.    ,  0.    ,  0.    ,  0.    ]])

        DiG = np.array([[ 1.    ,  0.    , -0.4082,  0.    ,  0.    ,  0.    ],
                        [ 0.    ,  0.    ,  0.    ,  0.    ,  0.    ,  0.    ],
                        [-0.4082,  0.    ,  1.    ,  0.    , -0.4082,  0.    ],
                        [ 0.    ,  0.    ,  0.    ,  1.    , -0.5   , -0.7071],
                        [ 0.    ,  0.    ,  0.    , -0.5   ,  1.    , -0.7071],
                        [ 0.    ,  0.    ,  0.    , -0.7071,  0.     , 1.    ]])
        DiGL = np.array([[ 1.    ,  0.    , -0.4082,  0.    ,  0.    ,  0.    ],
                         [ 0.    ,  0.    ,  0.    ,  0.    ,  0.    ,  0.    ],
                         [-0.4082,  0.    ,  1.    , -0.4082,  0.    ,  0.    ],
                         [ 0.    ,  0.    ,  0.    ,  1.    , -0.5   , -0.7071],
                         [ 0.    ,  0.    ,  0.    , -0.5   ,  1.    , -0.7071],
                         [ 0.    ,  0.    ,  0.    ,  0.    , -0.7071,  1.    ]])
        DiLsl = np.array([[ 0.6667, -0.5774, -0.2887,  0.    ,  0.    ,  0.    ],
                          [ 0.    ,  0.    ,  0.    ,  0.    ,  0.    ,  0.    ],
                          [-0.2887, -0.5   ,  0.75  , -0.2887,  0.    ,  0.    ],
                          [ 0.    ,  0.    ,  0.    ,  0.6667, -0.3333, -0.4082],
                          [ 0.    ,  0.    ,  0.    , -0.3333,  0.6667, -0.4082],
                          [ 0.    ,  0.    ,  0.    ,  0.    , -0.4082,  0.5   ]])
        # fmt: on

        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.G, nodelist=range(5)).todense(),
            G,
            decimal=3,
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.G).todense(), GL, decimal=3
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.MG).todense(), GL, decimal=3
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.WG).todense(), GL, decimal=3
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.WG, weight="other").todense(),
            GL,
            decimal=3,
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.Gsl).todense(), Lsl, decimal=3
        )

        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(
                self.DiG,
                nodelist=range(1, 1 + 6),
            ).todense(),
            DiG,
            decimal=3,
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.DiG).todense(), DiGL, decimal=3
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.DiMG).todense(), DiGL, decimal=3
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.DiWG).todense(), DiGL, decimal=3
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.DiWG, weight="other").todense(),
            DiGL,
            decimal=3,
        )
        np.testing.assert_almost_equal(
            nx.normalized_laplacian_matrix(self.DiGsl).todense(), DiLsl, decimal=3
        )


class TestMagneticLaplacian:
    @classmethod
    def setup_class(cls):
        cls.G = nx.DiGraph([(1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 3)])
        cls.DiG = nx.DiGraph([(1, 2), (2, 1), (2, 3), (4, 3)])

        wt2 = {"weight": 2}
        wt3 = {"weight": 3}
        cls.DiGW = nx.DiGraph([(1, 2, wt2), (2, 1, wt3), (2, 3, wt2), (4, 3, wt2)])

    def test_inputs(self):
        with pytest.raises(ValueError, match="Parameter q"):
            nx.magnetic_laplacian_matrix(self.G, q=-0.1)
        with pytest.raises(ValueError, match="Parameter q"):
            nx.magnetic_laplacian_matrix(self.G, q=1.1)
        A = nx.magnetic_laplacian_matrix(self.G, nodelist=[1, 2])
        assert A.shape == (2, 2)

    def test_magnetic_laplacian(self):
        ML = nx.magnetic_laplacian_matrix(self.G).todense()
        GL = np.array([[1, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 1]])
        np.testing.assert_allclose(ML, GL)

        ML = nx.magnetic_laplacian_matrix(self.DiG, q=0.5).todense()
        DL_50 = np.array(
            [[1, -1, 0, 0], [-1, 1.5, 0.5, 0], [0, 0.5, 1, 0.5], [0, 0, 0.5, 0.5]]
        )
        np.testing.assert_allclose(ML, DL_50)

        ML = nx.magnetic_laplacian_matrix(self.DiG, q=0.25).todense()
        DL_25 = np.array(
            [[1, -1, 0, 0], [-1, 1.5, -0.5j, 0], [0, 0.5j, 1, 0.5j], [0, 0, -0.5j, 0.5]]
        )
        np.testing.assert_allclose(ML, DL_25)

        ML = nx.magnetic_laplacian_matrix(self.DiG, q=0).todense()
        DL_0 = np.array(
            [[1, -1, 0, 0], [-1, 1.5, -0.5, 0], [0, -0.5, 1, -0.5], [0, 0, -0.5, 0.5]]
        )
        np.testing.assert_allclose(ML, DL_0)

        ML = nx.magnetic_laplacian_matrix(self.DiGW, q=0.5).todense()
        DLW_50 = np.array(
            [[2.5, -2.5, 0, 0], [-2.5, 3.5, 1, 0], [0, 1, 2, 1], [0, 0, 1, 1]]
        )
        np.testing.assert_allclose(ML, DLW_50)

        ML = nx.magnetic_laplacian_matrix(self.DiGW, q=0.25).todense()
        DLW_25 = np.array(
            [[2.5, -2.5, 0, 0], [-2.5, 3.5, -1j, 0], [0, 1j, 2, 1j], [0, 0, -1j, 1]]
        )
        np.testing.assert_allclose(ML, DLW_25)

        ML = nx.magnetic_laplacian_matrix(self.DiGW, q=0).todense()
        DLW_0 = np.array(
            [[2.5, -2.5, 0, 0], [-2.5, 3.5, -1, 0], [0, -1, 2, -1], [0, 0, -1, 1]]
        )
        np.testing.assert_allclose(ML, DLW_0)

    def test_norm_mag_laplacian(self):
        NDL_50 = np.array(
            [
                [1, -1 / np.sqrt(1.5), 0, 0],
                [-1 / np.sqrt(1.5), 1, 0.5 / np.sqrt(1.5), 0],
                [0, 0.5 / np.sqrt(1.5), 1, 0.5 / np.sqrt(0.5)],
                [0, 0, 0.5 / np.sqrt(0.5), 1],
            ]
        )
        np.testing.assert_almost_equal(
            nx.magnetic_laplacian_matrix(self.DiG, normalized=True, q=0.5).todense(),
            NDL_50,
            decimal=3,
        )

        NML = nx.magnetic_laplacian_matrix(self.DiG, normalized=True, q=0.5).todense()
        assert np.allclose(NML, NDL_50)
        np.testing.assert_allclose(NML, NDL_50)

        NDL_25 = np.array(
            [
                [1, -1 / np.sqrt(1.5), 0, 0],
                [-1 / np.sqrt(1.5), 1, -0.5j / np.sqrt(1.5), 0],
                [0, 0.5j / np.sqrt(1.5), 1, 0.5j / np.sqrt(0.5)],
                [0, 0, -0.5j / np.sqrt(0.5), 1],
            ]
        )
        NML = nx.magnetic_laplacian_matrix(self.DiG, normalized=True, q=0.25).todense()
        np.testing.assert_allclose(NML, NDL_25)

        NDL_0 = np.array(
            [
                [1, -1 / np.sqrt(1.5), 0, 0],
                [-1 / np.sqrt(1.5), 1, -0.5 / np.sqrt(1.5), 0],
                [0, -0.5 / np.sqrt(1.5), 1, -0.5 / np.sqrt(0.5)],
                [0, 0, -0.5 / np.sqrt(0.5), 1],
            ]
        )
        NML = nx.magnetic_laplacian_matrix(self.DiG, normalized=True, q=0).todense()
        np.testing.assert_allclose(NML, NDL_0)

        NWDL_50 = np.array(
            [
                [1, -2.5 / np.sqrt(2.5 * 3.5), 0, 0],
                [-2.5 / np.sqrt(2.5 * 3.5), 1, 1 / np.sqrt(3.5 * 2), 0],
                [0, 1 / np.sqrt(3.5 * 2), 1, 1 / np.sqrt(2)],
                [0, 0, 1 / np.sqrt(2), 1],
            ]
        )
        NML = nx.magnetic_laplacian_matrix(self.DiGW, normalized=True, q=0.5).todense()
        np.testing.assert_allclose(NML, NWDL_50)

        NWDL_25 = np.array(
            [
                [1, -2.5 / np.sqrt(2.5 * 3.5), 0, 0],
                [-2.5 / np.sqrt(2.5 * 3.5), 1, -1j / np.sqrt(3.5 * 2), 0],
                [0, 1j / np.sqrt(3.5 * 2), 1, 1j / np.sqrt(2)],
                [0, 0, -1j / np.sqrt(2), 1],
            ]
        )
        NML = nx.magnetic_laplacian_matrix(self.DiGW, normalized=True, q=0.25).todense()
        np.testing.assert_allclose(NML, NWDL_25)

        NWDL_0 = np.array(
            [
                [1, -2.5 / np.sqrt(2.5 * 3.5), 0, 0],
                [-2.5 / np.sqrt(2.5 * 3.5), 1, -1 / np.sqrt(3.5 * 2), 0],
                [0, -1 / np.sqrt(3.5 * 2), 1, -1 / np.sqrt(2)],
                [0, 0, -1 / np.sqrt(2), 1],
            ]
        )
        NML = nx.magnetic_laplacian_matrix(self.DiGW, normalized=True, q=0).todense()
        np.testing.assert_allclose(NML, NWDL_0)

        NGL = np.array(
            [
                [1, -1 / np.sqrt(2), 0, 0],
                [-1 / np.sqrt(2), 1, -1 / 2, 0],
                [0, -1 / 2, 1, -1 / np.sqrt(2)],
                [0, 0, -1 / np.sqrt(2), 1],
            ]
        )
        NML = nx.magnetic_laplacian_matrix(self.G, normalized=True).todense()
        np.testing.assert_allclose(NML, NGL)


def test_directed_laplacian():
    "Directed Laplacian"
    # Graph used as an example in Sec. 4.1 of Langville and Meyer,
    # "Google's PageRank and Beyond". The graph contains dangling nodes, so
    # the pagerank random walk is selected by directed_laplacian
    G = nx.DiGraph()
    G.add_edges_from(
        (
            (1, 2),
            (1, 3),
            (3, 1),
            (3, 2),
            (3, 5),
            (4, 5),
            (4, 6),
            (5, 4),
            (5, 6),
            (6, 4),
        )
    )
    # fmt: off
    GL = np.array([[ 0.9833, -0.2941, -0.3882, -0.0291, -0.0231, -0.0261],
                   [-0.2941,  0.8333, -0.2339, -0.0536, -0.0589, -0.0554],
                   [-0.3882, -0.2339,  0.9833, -0.0278, -0.0896, -0.0251],
                   [-0.0291, -0.0536, -0.0278,  0.9833, -0.4878, -0.6675],
                   [-0.0231, -0.0589, -0.0896, -0.4878,  0.9833, -0.2078],
                   [-0.0261, -0.0554, -0.0251, -0.6675, -0.2078,  0.9833]])
    # fmt: on
    L = nx.directed_laplacian_matrix(G, alpha=0.9, nodelist=sorted(G))
    np.testing.assert_almost_equal(L, GL, decimal=3)

    # Make the graph strongly connected, so we can use a random and lazy walk
    G.add_edges_from(((2, 5), (6, 1)))
    # fmt: off
    GL = np.array([[ 1.    , -0.3062, -0.4714,  0.    ,  0.    , -0.3227],
                   [-0.3062,  1.    , -0.1443,  0.    , -0.3162,  0.    ],
                   [-0.4714, -0.1443,  1.    ,  0.    , -0.0913,  0.    ],
                   [ 0.    ,  0.    ,  0.    ,  1.    , -0.5   , -0.5   ],
                   [ 0.    , -0.3162, -0.0913, -0.5   ,  1.    , -0.25  ],
                   [-0.3227,  0.    ,  0.    , -0.5   , -0.25  ,  1.    ]])
    # fmt: on
    L = nx.directed_laplacian_matrix(
        G, alpha=0.9, nodelist=sorted(G), walk_type="random"
    )
    np.testing.assert_almost_equal(L, GL, decimal=3)

    # fmt: off
    GL = np.array([[ 0.5   , -0.1531, -0.2357,  0.    ,  0.    , -0.1614],
                   [-0.1531,  0.5   , -0.0722,  0.    , -0.1581,  0.    ],
                   [-0.2357, -0.0722,  0.5   ,  0.    , -0.0456,  0.    ],
                   [ 0.    ,  0.    ,  0.    ,  0.5   , -0.25  , -0.25  ],
                   [ 0.    , -0.1581, -0.0456, -0.25  ,  0.5   , -0.125 ],
                   [-0.1614,  0.    ,  0.    , -0.25  , -0.125 ,  0.5   ]])
    # fmt: on
    L = nx.directed_laplacian_matrix(G, alpha=0.9, nodelist=sorted(G), walk_type="lazy")
    np.testing.assert_almost_equal(L, GL, decimal=3)

    # Make a strongly connected periodic graph
    G = nx.DiGraph()
    G.add_edges_from(((1, 2), (2, 4), (4, 1), (1, 3), (3, 4)))
    # fmt: off
    GL = np.array([[ 0.5  , -0.176, -0.176, -0.25 ],
                   [-0.176,  0.5  ,  0.   , -0.176],
                   [-0.176,  0.   ,  0.5  , -0.176],
                   [-0.25 , -0.176, -0.176,  0.5  ]])
    # fmt: on
    L = nx.directed_laplacian_matrix(G, alpha=0.9, nodelist=sorted(G))
    np.testing.assert_almost_equal(L, GL, decimal=3)


def test_directed_combinatorial_laplacian():
    "Directed combinatorial Laplacian"
    # Graph used as an example in Sec. 4.1 of Langville and Meyer,
    # "Google's PageRank and Beyond". The graph contains dangling nodes, so
    # the pagerank random walk is selected by directed_laplacian
    G = nx.DiGraph()
    G.add_edges_from(
        (
            (1, 2),
            (1, 3),
            (3, 1),
            (3, 2),
            (3, 5),
            (4, 5),
            (4, 6),
            (5, 4),
            (5, 6),
            (6, 4),
        )
    )
    # fmt: off
    GL = np.array([[ 0.0366, -0.0132, -0.0153, -0.0034, -0.0020, -0.0027],
                   [-0.0132,  0.0450, -0.0111, -0.0076, -0.0062, -0.0069],
                   [-0.0153, -0.0111,  0.0408, -0.0035, -0.0083, -0.0027],
                   [-0.0034, -0.0076, -0.0035,  0.3688, -0.1356, -0.2187],
                   [-0.0020, -0.0062, -0.0083, -0.1356,  0.2026, -0.0505],
                   [-0.0027, -0.0069, -0.0027, -0.2187, -0.0505,  0.2815]])
    # fmt: on

    L = nx.directed_combinatorial_laplacian_matrix(G, alpha=0.9, nodelist=sorted(G))
    np.testing.assert_almost_equal(L, GL, decimal=3)

    # Make the graph strongly connected, so we can use a random and lazy walk
    G.add_edges_from(((2, 5), (6, 1)))

    # fmt: off
    GL = np.array([[ 0.1395, -0.0349, -0.0465,  0.    ,  0.    , -0.0581],
                   [-0.0349,  0.093 , -0.0116,  0.    , -0.0465,  0.    ],
                   [-0.0465, -0.0116,  0.0698,  0.    , -0.0116,  0.    ],
                   [ 0.    ,  0.    ,  0.    ,  0.2326, -0.1163, -0.1163],
                   [ 0.    , -0.0465, -0.0116, -0.1163,  0.2326, -0.0581],
                   [-0.0581,  0.    ,  0.    , -0.1163, -0.0581,  0.2326]])
    # fmt: on

    L = nx.directed_combinatorial_laplacian_matrix(
        G, alpha=0.9, nodelist=sorted(G), walk_type="random"
    )
    np.testing.assert_almost_equal(L, GL, decimal=3)

    # fmt: off
    GL = np.array([[ 0.0698, -0.0174, -0.0233,  0.    ,  0.    , -0.0291],
                   [-0.0174,  0.0465, -0.0058,  0.    , -0.0233,  0.    ],
                   [-0.0233, -0.0058,  0.0349,  0.    , -0.0058,  0.    ],
                   [ 0.    ,  0.    ,  0.    ,  0.1163, -0.0581, -0.0581],
                   [ 0.    , -0.0233, -0.0058, -0.0581,  0.1163, -0.0291],
                   [-0.0291,  0.    ,  0.    , -0.0581, -0.0291,  0.1163]])
    # fmt: on

    L = nx.directed_combinatorial_laplacian_matrix(
        G, alpha=0.9, nodelist=sorted(G), walk_type="lazy"
    )
    np.testing.assert_almost_equal(L, GL, decimal=3)

    E = nx.DiGraph(nx.margulis_gabber_galil_graph(2))
    L = nx.directed_combinatorial_laplacian_matrix(E)
    # fmt: off
    expected = np.array(
        [[ 0.16666667, -0.08333333, -0.08333333,  0.        ],
         [-0.08333333,  0.16666667,  0.        , -0.08333333],
         [-0.08333333,  0.        ,  0.16666667, -0.08333333],
         [ 0.        , -0.08333333, -0.08333333,  0.16666667]]
    )
    # fmt: on
    np.testing.assert_almost_equal(L, expected, decimal=6)

    with pytest.raises(nx.NetworkXError):
        nx.directed_combinatorial_laplacian_matrix(G, walk_type="pagerank", alpha=100)
    with pytest.raises(nx.NetworkXError):
        nx.directed_combinatorial_laplacian_matrix(G, walk_type="silly")


def test_directed_laplacian_small_graphs():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # N=1 with self-loop
        G1_loop = nx.DiGraph([(0, 0)])
        for walk_type in (None, "random", "lazy", "pagerank"):
            np.testing.assert_allclose(
                nx.directed_laplacian_matrix(G1_loop, walk_type=walk_type),
                np.array([[0.0]]),
                atol=1e-12,
            )
            np.testing.assert_allclose(
                nx.directed_combinatorial_laplacian_matrix(
                    G1_loop, walk_type=walk_type
                ),
                np.array([[0.0]]),
                atol=1e-12,
            )

        # N=1 without edges: default falls back to pagerank cleanly
        G1_empty = nx.empty_graph(1, create_using=nx.DiGraph)
        for walk_type in (None, "pagerank"):
            np.testing.assert_allclose(
                nx.directed_laplacian_matrix(G1_empty, walk_type=walk_type),
                np.array([[0.0]]),
                atol=1e-12,
            )
            np.testing.assert_allclose(
                nx.directed_combinatorial_laplacian_matrix(
                    G1_empty, walk_type=walk_type
                ),
                np.array([[0.0]]),
                atol=1e-12,
            )
        for walk_type in ("random", "lazy"):
            with pytest.raises(nx.NetworkXError):
                nx.directed_laplacian_matrix(G1_empty, walk_type=walk_type)

        # N=2 strongly connected periodic (2-cycle)
        G2_cycle = nx.DiGraph([(0, 1), (1, 0)])
        np.testing.assert_allclose(
            nx.directed_laplacian_matrix(G2_cycle),
            np.array([[0.5, -0.5], [-0.5, 0.5]]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            nx.directed_combinatorial_laplacian_matrix(G2_cycle),
            np.array([[0.25, -0.25], [-0.25, 0.25]]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            nx.directed_laplacian_matrix(G2_cycle, walk_type="random"),
            np.array([[1.0, -1.0], [-1.0, 1.0]]),
            atol=1e-12,
        )

        # N=2 strongly connected aperiodic (with self-loop on node 0)
        G2_aper = nx.DiGraph([(0, 1), (1, 0), (0, 0)])
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        np.testing.assert_allclose(
            nx.directed_laplacian_matrix(G2_aper, nodelist=[0, 1]),
            np.array([[0.5, -inv_sqrt2], [-inv_sqrt2, 1.0]]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            nx.directed_combinatorial_laplacian_matrix(G2_aper, nodelist=[0, 1]),
            np.array([[1.0 / 3, -1.0 / 3], [-1.0 / 3, 1.0 / 3]]),
            atol=1e-12,
        )

        # N=2 one-way edge (uses pagerank without k >= N - 1 RuntimeWarning)
        G2_one = nx.DiGraph([(0, 1)])
        L_one = nx.directed_laplacian_matrix(G2_one, nodelist=[0, 1], alpha=0.95)
        assert L_one.shape == (2, 2)
        np.testing.assert_allclose(L_one, L_one.T, atol=1e-12)
        assert np.all(np.isfinite(L_one))


def test_directed_laplacian_zero_weight_connectivity():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # weight=0 creates dangling row -> must fall back to pagerank matching edge removal
        G_z1 = nx.DiGraph(
            [
                (0, 1, {"weight": 0}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 1}),
            ]
        )
        G_z1_ref = nx.DiGraph([(1, 2, {"weight": 1}), (2, 0, {"weight": 1})])
        np.testing.assert_allclose(
            nx.directed_laplacian_matrix(G_z1, nodelist=[0, 1, 2]),
            nx.directed_laplacian_matrix(G_z1_ref, nodelist=[0, 1, 2]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            nx.directed_combinatorial_laplacian_matrix(G_z1, nodelist=[0, 1, 2]),
            nx.directed_combinatorial_laplacian_matrix(G_z1_ref, nodelist=[0, 1, 2]),
            atol=1e-12,
        )

        # weight=0 breaks strong connectivity without dangling rows (sink component)
        G_z2 = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 1, {"weight": 1}),
                (2, 0, {"weight": 0}),
            ]
        )
        G_z2_ref = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 1, {"weight": 1}),
            ]
        )
        np.testing.assert_allclose(
            nx.directed_laplacian_matrix(G_z2, nodelist=[0, 1, 2]),
            nx.directed_laplacian_matrix(G_z2_ref, nodelist=[0, 1, 2]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            nx.directed_combinatorial_laplacian_matrix(G_z2, nodelist=[0, 1, 2]),
            nx.directed_combinatorial_laplacian_matrix(G_z2_ref, nodelist=[0, 1, 2]),
            atol=1e-12,
        )

        # weight=0 on self-loop makes positive-weight graph periodic -> selects lazy walk
        G_z3 = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 1}),
                (0, 0, {"weight": 0}),
            ]
        )
        G_z3_ref = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 1}),
            ]
        )
        np.testing.assert_allclose(
            nx.directed_laplacian_matrix(G_z3, nodelist=[0, 1, 2]),
            nx.directed_laplacian_matrix(G_z3_ref, nodelist=[0, 1, 2]),
            atol=1e-12,
        )

        # Explicit random/lazy walk on dangling or non-strongly-connected graph raises NetworkXError
        for G_bad in (G_z1, G_z2):
            for walk_type in ("random", "lazy"):
                with pytest.raises(nx.NetworkXError):
                    nx.directed_laplacian_matrix(G_bad, walk_type=walk_type)
                with pytest.raises(nx.NetworkXError):
                    nx.directed_combinatorial_laplacian_matrix(
                        G_bad, walk_type=walk_type
                    )

        # nodelist subset breaking strong connectivity matches induced subgraph
        G_c4 = nx.cycle_graph(4, create_using=nx.DiGraph)
        G_sub = G_c4.subgraph([0, 1, 2]).copy()
        np.testing.assert_allclose(
            nx.directed_laplacian_matrix(G_c4, nodelist=[0, 1, 2]),
            nx.directed_laplacian_matrix(G_sub, nodelist=[0, 1, 2]),
            atol=1e-12,
        )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_laplacian_unsigned_integer_weights(dtype):
    G = nx.Graph([(0, 1, {"weight": dtype(2)}), (1, 2, {"weight": dtype(2)})])
    expected = np.array([[2, -2, 0], [-2, 4, -2], [0, -2, 2]])
    np.testing.assert_equal(nx.laplacian_matrix(G).toarray(), expected)

    G_ref = nx.Graph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 2.0})])
    np.testing.assert_allclose(
        nx.normalized_laplacian_matrix(G).toarray(),
        nx.normalized_laplacian_matrix(G_ref).toarray(),
    )

    DG = nx.DiGraph([(0, 1, {"weight": dtype(2)}), (1, 2, {"weight": dtype(2)})])
    expected_dg = np.array([[2, -2, 0], [0, 2, -2], [0, 0, 0]])
    np.testing.assert_equal(nx.laplacian_matrix(DG).toarray(), expected_dg)


def test_magnetic_laplacian_weight_none_ignores_none_attr():
    G = nx.DiGraph([(0, 1, {None: 0}), (1, 2, {None: 5})])
    G_ref = nx.DiGraph([(0, 1), (1, 2)])
    for normalized in (False, True):
        np.testing.assert_allclose(
            nx.magnetic_laplacian_matrix(
                G, normalized=normalized, weight=None
            ).toarray(),
            nx.magnetic_laplacian_matrix(
                G_ref, normalized=normalized, weight=None
            ).toarray(),
        )


def test_laplacian_multigraph_narrow_int_and_exact_weights():
    from decimal import Decimal
    from fractions import Fraction

    MG_i8 = nx.MultiGraph(
        [(0, 1, {"weight": np.int8(80)}), (0, 1, {"weight": np.int8(80)})]
    )
    np.testing.assert_equal(
        nx.laplacian_matrix(MG_i8).toarray(), np.array([[160, -160], [-160, 160]])
    )
    np.testing.assert_allclose(
        nx.normalized_laplacian_matrix(MG_i8).toarray(),
        np.array([[1.0, -1.0], [-1.0, 1.0]]),
    )

    MG_u8 = nx.MultiGraph(
        [(0, 1, {"weight": np.uint8(200)}), (0, 1, {"weight": np.uint8(100)})]
    )
    np.testing.assert_equal(
        nx.laplacian_matrix(MG_u8).toarray(), np.array([[300, -300], [-300, 300]])
    )

    for wt in (np.float16(1.5), Decimal("1.5"), Fraction(3, 2)):
        G = nx.Graph([(0, 1, {"weight": wt}), (1, 2, {"weight": wt})])
        G_ref = nx.Graph([(0, 1, {"weight": float(wt)}), (1, 2, {"weight": float(wt)})])
        np.testing.assert_allclose(
            nx.laplacian_matrix(G).toarray(), nx.laplacian_matrix(G_ref).toarray()
        )
        np.testing.assert_allclose(
            nx.normalized_laplacian_matrix(G).toarray(),
            nx.normalized_laplacian_matrix(G_ref).toarray(),
        )


def test_laplacian_extreme_1e308_no_warning():
    import warnings

    G_unit = nx.star_graph(3)
    G_big = nx.Graph(
        [
            (0, 1, {"weight": 1e308}),
            (0, 2, {"weight": 1e308}),
            (0, 3, {"weight": 1e308}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        L_big = nx.laplacian_matrix(G_big, nodelist=[0, 1, 2, 3]).toarray()
        assert np.isinf(L_big[0, 0]) and L_big[0, 0] > 0
        assert L_big[0, 1] == -1e308
        assert L_big[1, 1] == 1e308

        # Self-loop of 1e308 plus single edge of 1e308 must cancel to finite 1e308
        G_sl = nx.Graph([(0, 0, {"weight": 1e308}), (0, 1, {"weight": 1e308})])
        np.testing.assert_array_equal(
            nx.laplacian_matrix(G_sl, nodelist=[0, 1]).toarray(),
            np.array([[1e308, -1e308], [-1e308, 1e308]]),
        )

        # Normalized Laplacian is scale-invariant -> exact finite match with unit weights
        np.testing.assert_allclose(
            nx.normalized_laplacian_matrix(G_big, nodelist=[0, 1, 2, 3]).toarray(),
            nx.normalized_laplacian_matrix(G_unit, nodelist=[0, 1, 2, 3]).toarray(),
            rtol=1e-12,
        )

        # Directed Laplacians are scale-invariant -> exact finite match with unit weights
        D_unit = nx.DiGraph([(0, 1), (0, 2), (1, 0), (2, 0)])
        D_big = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (1, 0, {"weight": 1e308}),
                (2, 0, {"weight": 1e308}),
            ]
        )
        for walk_type in (None, "lazy", "pagerank"):
            np.testing.assert_allclose(
                nx.directed_laplacian_matrix(
                    D_big, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                nx.directed_laplacian_matrix(
                    D_unit, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                nx.directed_combinatorial_laplacian_matrix(
                    D_big, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                nx.directed_combinatorial_laplacian_matrix(
                    D_unit, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                rtol=1e-12,
            )

        M_big = nx.magnetic_laplacian_matrix(D_big, nodelist=[0, 1, 2]).toarray()
        assert np.isinf(M_big[0, 0].real) and M_big[0, 0].real > 0
        np.testing.assert_allclose(
            nx.magnetic_laplacian_matrix(
                D_big, nodelist=[0, 1, 2], normalized=True
            ).toarray(),
            nx.magnetic_laplacian_matrix(
                D_unit, nodelist=[0, 1, 2], normalized=True
            ).toarray(),
            rtol=1e-12,
        )


def test_normalized_laplacian_complex_extreme_weights():
    import warnings

    G_im = nx.Graph([(0, 1, {"weight": 1e200j}), (1, 2, {"weight": 1e200j})])
    G_im_ref = nx.Graph([(0, 1, {"weight": 1j}), (1, 2, {"weight": 1j})])

    G_mix = nx.Graph([(0, 1, {"weight": 1e200j}), (1, 2, {"weight": 1e200})])
    G_mix_ref = nx.Graph([(0, 1, {"weight": 1j}), (1, 2, {"weight": 1.0})])

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        L_im = nx.normalized_laplacian_matrix(G_im, nodelist=[0, 1, 2])
        L_im_ref = nx.normalized_laplacian_matrix(G_im_ref, nodelist=[0, 1, 2])
        assert L_im.dtype == np.complex128
        np.testing.assert_allclose(L_im.toarray(), L_im_ref.toarray(), rtol=1e-12)

        L_mix = nx.normalized_laplacian_matrix(G_mix, nodelist=[0, 1, 2])
        L_mix_ref = nx.normalized_laplacian_matrix(G_mix_ref, nodelist=[0, 1, 2])
        assert L_mix.dtype == np.complex128
        assert np.any(L_mix.toarray().imag != 0)
        np.testing.assert_allclose(L_mix.toarray(), L_mix_ref.toarray(), rtol=1e-12)


def test_directed_laplacian_mixed_scale_weights():
    import warnings

    from networkx.linalg.laplacianmatrix import _transition_matrix

    D_mix = nx.DiGraph(
        [
            (0, 1, {"weight": 1.0}),
            (0, 0, {"weight": 1.0}),
            (1, 2, {"weight": 1.0}),
            (2, 0, {"weight": 1e-315}),
        ]
    )
    D_ref = nx.DiGraph(
        [
            (0, 1, {"weight": 1.0}),
            (0, 0, {"weight": 1.0}),
            (1, 2, {"weight": 1.0}),
            (2, 0, {"weight": 1.0}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for walk_type in ("random", "lazy", "pagerank", None):
            np.testing.assert_allclose(
                nx.directed_laplacian_matrix(
                    D_mix, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                nx.directed_laplacian_matrix(
                    D_ref, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                nx.directed_combinatorial_laplacian_matrix(
                    D_mix, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                nx.directed_combinatorial_laplacian_matrix(
                    D_ref, nodelist=[0, 1, 2], walk_type=walk_type
                ),
                rtol=1e-12,
            )

        D_inf = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (1, 0, {"weight": 1.0}),
                (2, 0, {"weight": np.inf}),
            ]
        )
        P_inf = _transition_matrix(
            D_inf, nodelist=[0, 1, 2], walk_type="random"
        ).toarray()
        np.testing.assert_allclose(P_inf[0], [0.0, 0.5, 0.5])
        np.testing.assert_allclose(P_inf[1], [1.0, 0.0, 0.0])


def test_magnetic_laplacian_decimal_fraction_narrow_numpy():
    from decimal import Decimal
    from fractions import Fraction

    for wt in (
        Decimal("1.5"),
        Fraction(3, 2),
        np.uint8(200),
        np.int8(80),
        np.float16(1.5),
    ):
        G = nx.DiGraph([(0, 1, {"weight": wt}), (1, 2, {"weight": wt})])
        G_ref = nx.DiGraph(
            [(0, 1, {"weight": float(wt)}), (1, 2, {"weight": float(wt)})]
        )
        for normalized in (False, True):
            for q in (0.0, 0.25):
                np.testing.assert_allclose(
                    nx.magnetic_laplacian_matrix(
                        G, normalized=normalized, q=q
                    ).toarray(),
                    nx.magnetic_laplacian_matrix(
                        G_ref, normalized=normalized, q=q
                    ).toarray(),
                )


def test_magnetic_laplacian_subnormal_weights():
    import warnings

    D_unit = nx.DiGraph([(0, 1), (1, 2)])
    expected = nx.magnetic_laplacian_matrix(
        D_unit, nodelist=[0, 1, 2], normalized=True
    ).toarray()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for wt in (1e-308, 1e-315):
            D = nx.DiGraph([(0, 1, {"weight": wt}), (1, 2, {"weight": wt})])
            L = nx.magnetic_laplacian_matrix(D, nodelist=[0, 1, 2], normalized=True)
            assert L.dtype == np.complex128
            np.testing.assert_allclose(L.toarray(), expected, rtol=1e-12)


def test_normalized_laplacian_complex_subnormal_weights():
    import warnings

    G = nx.Graph([(0, 1, {"weight": 1e-315j}), (1, 2, {"weight": 1e-315j})])
    G_ref = nx.Graph([(0, 1, {"weight": 1j}), (1, 2, {"weight": 1j})])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        L = nx.normalized_laplacian_matrix(G, nodelist=[0, 1, 2])
        L_ref = nx.normalized_laplacian_matrix(G_ref, nodelist=[0, 1, 2])
        assert L.dtype == np.complex128
        np.testing.assert_allclose(L.toarray(), L_ref.toarray(), rtol=1e-12)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize(
    ("w_hi", "w_lo"),
    [(1e200, 1e-150), (1e151, 1e-175), (1e308, 1e-20)],
)
def test_normalized_laplacian_mixed_scale_components(graph_cls, w_hi, w_lo):
    import warnings

    edges = [(0, 1, {"weight": w_hi}), (2, 3, {"weight": w_lo})]
    if issubclass(graph_cls, nx.DiGraph):
        edges += [(1, 0, {"weight": w_hi}), (3, 2, {"weight": w_lo})]
    G = graph_cls(edges)
    expected = np.array(
        [
            [1.0, -1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, -1.0, 1.0],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        L = nx.normalized_laplacian_matrix(G, nodelist=[0, 1, 2, 3]).toarray()
        np.testing.assert_allclose(L, expected, rtol=1e-12, atol=1e-15)


def test_normalized_laplacian_mixed_scale_connected_and_dtypes():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Connected mixed-scale undirected: A[1,2] / sqrt(d1 * d2) = 1e-150 / sqrt(1e200 * 1e-150) = 1e-175
        G_conn = nx.Graph([(0, 1, {"weight": 1e200}), (1, 2, {"weight": 1e-150})])
        L_conn = nx.normalized_laplacian_matrix(G_conn, nodelist=[0, 1, 2]).toarray()
        assert L_conn[0, 1] == pytest.approx(-1.0, rel=1e-12)
        assert L_conn[1, 2] == pytest.approx(-1e-175, rel=1e-12)
        assert L_conn[2, 1] == pytest.approx(-1e-175, rel=1e-12)
        assert L_conn[2, 2] == pytest.approx(1.0, rel=1e-12)

        # Tiny cross-edge connecting a 1e308 node and a 1e-150 node must not underflow
        G_cross = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e-200}),
                (2, 3, {"weight": 1e-150}),
            ]
        )
        L_cross = nx.normalized_laplacian_matrix(
            G_cross, nodelist=[0, 1, 2, 3]
        ).toarray()
        assert L_cross[0, 2] == pytest.approx(-1e-279, rel=1e-12)
        assert L_cross[2, 0] == pytest.approx(-1e-279, rel=1e-12)

        # Asymmetric directed mixed-scale: A[0,1] / sqrt(d0 * d1) = 1e200 / sqrt(1e200 * 1e-150) = 1e175
        DG_asym = nx.DiGraph(
            [
                (0, 1, {"weight": 1e200}),
                (1, 2, {"weight": 1e-150}),
                (2, 0, {"weight": 1e-150}),
            ]
        )
        L_asym = nx.normalized_laplacian_matrix(DG_asym, nodelist=[0, 1, 2]).toarray()
        assert L_asym[0, 1] == pytest.approx(-1e175, rel=1e-12)
        assert L_asym[1, 2] == pytest.approx(-1.0, rel=1e-12)
        assert L_asym[2, 0] == pytest.approx(-1e-175, rel=1e-12)
        np.testing.assert_allclose(np.diag(L_asym), [1.0, 1.0, 1.0], rtol=1e-12)

        # Mixed unit + complex subnormal: diagonal [2,2] must retain full precision (no 8-digit loss)
        G_sub = nx.Graph([(0, 1, {"weight": 1.0}), (0, 2, {"weight": 1e-315j})])
        L_sub = nx.normalized_laplacian_matrix(G_sub, nodelist=[0, 1, 2]).toarray()
        assert L_sub.dtype == np.complex128
        assert L_sub[2, 2] == pytest.approx(1.0 + 0.0j, rel=1e-12, abs=1e-12)
        expected_02 = -np.sqrt(1e-315j)
        assert L_sub[0, 2] == pytest.approx(expected_02, rel=1e-7)
        assert L_sub[2, 0] == pytest.approx(expected_02, rel=1e-7)

        # float32 overflow prevention + mixed-scale float32
        G_f32 = nx.Graph(
            [
                (0, 1, {"weight": np.float32(3e38)}),
                (0, 2, {"weight": np.float32(3e38)}),
            ]
        )
        G_f32_ref = nx.Graph(
            [
                (0, 1, {"weight": np.float32(1.0)}),
                (0, 2, {"weight": np.float32(1.0)}),
            ]
        )
        L_f32 = nx.normalized_laplacian_matrix(G_f32, nodelist=[0, 1, 2])
        L_f32_ref = nx.normalized_laplacian_matrix(G_f32_ref, nodelist=[0, 1, 2])
        assert L_f32.dtype == np.float32
        np.testing.assert_allclose(L_f32.toarray(), L_f32_ref.toarray(), rtol=1e-6)

        # complex128 hypot overflow (1.5e308 + 1.5e308j)
        G_c128 = nx.Graph(
            [
                (0, 1, {"weight": 1.5e308 + 1.5e308j}),
                (0, 2, {"weight": 1.5e308 + 1.5e308j}),
            ]
        )
        G_c128_ref = nx.Graph(
            [(0, 1, {"weight": 1.0 + 1.0j}), (0, 2, {"weight": 1.0 + 1.0j})]
        )
        L_c128 = nx.normalized_laplacian_matrix(G_c128, nodelist=[0, 1, 2])
        L_c128_ref = nx.normalized_laplacian_matrix(G_c128_ref, nodelist=[0, 1, 2])
        assert L_c128.dtype == np.complex128
        np.testing.assert_allclose(L_c128.toarray(), L_c128_ref.toarray(), rtol=1e-12)

        # complex64 hypot overflow (3e38 + 3e38j) and mixed unit + subnormal
        G_c64 = nx.Graph(
            [
                (0, 1, {"weight": np.complex64(3e38 + 3e38j)}),
                (0, 2, {"weight": np.complex64(3e38 + 3e38j)}),
            ]
        )
        G_c64_ref = nx.Graph(
            [
                (0, 1, {"weight": np.complex64(1.0 + 1.0j)}),
                (0, 2, {"weight": np.complex64(1.0 + 1.0j)}),
            ]
        )
        L_c64 = nx.normalized_laplacian_matrix(G_c64, nodelist=[0, 1, 2])
        L_c64_ref = nx.normalized_laplacian_matrix(G_c64_ref, nodelist=[0, 1, 2])
        assert L_c64.dtype == np.complex64
        np.testing.assert_allclose(L_c64.toarray(), L_c64_ref.toarray(), rtol=1e-6)

        G_c64_sub = nx.Graph(
            [
                (0, 1, {"weight": np.complex64(1.0)}),
                (0, 2, {"weight": np.complex64(1e-40j)}),
            ]
        )
        L_c64_sub = nx.normalized_laplacian_matrix(G_c64_sub, nodelist=[0, 1, 2])
        assert L_c64_sub.dtype == np.complex64
        assert L_c64_sub.toarray()[2, 2] == pytest.approx(
            1.0 + 0.0j, rel=1e-6, abs=1e-6
        )

        # Extreme self-loop + isolated subnormal complex self-loop
        G_sl_big = nx.Graph([(0, 0, {"weight": 1e308}), (0, 1, {"weight": 1e308})])
        G_sl_unit = nx.Graph([(0, 0), (0, 1)])
        np.testing.assert_allclose(
            nx.normalized_laplacian_matrix(G_sl_big, nodelist=[0, 1]).toarray(),
            nx.normalized_laplacian_matrix(G_sl_unit, nodelist=[0, 1]).toarray(),
            rtol=1e-12,
        )
        G_sl_sub = nx.Graph([(0, 0, {"weight": 1e-315j})])
        np.testing.assert_array_equal(
            nx.normalized_laplacian_matrix(G_sl_sub, nodelist=[0]).toarray(),
            np.array([[0.0 + 0.0j]]),
        )


def test_magnetic_laplacian_mixed_scale_weights():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Disconnected mixed-scale edges must match unit-weight normalized magnetic Laplacian
        D_unit = nx.DiGraph([(0, 1), (2, 3)])
        for q in (0.0, 0.25, 0.5):
            expected = nx.magnetic_laplacian_matrix(
                D_unit, nodelist=[0, 1, 2, 3], normalized=True, q=q
            ).toarray()
            for w_hi, w_lo in (
                (1e200, 1e-150),
                (1e151, 1e-175),
                (1e308, 1e-20),
                (1.0, 1e-315),
                (np.float32(3e38), np.float32(1e-30)),
            ):
                D = nx.DiGraph([(0, 1, {"weight": w_hi}), (2, 3, {"weight": w_lo})])
                M = nx.magnetic_laplacian_matrix(
                    D, nodelist=[0, 1, 2, 3], normalized=True, q=q
                ).toarray()
                np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-15)

        # Connected mixed-scale edges: exact H[1,2] / sqrt(d1 * d2)
        for w_hi, w_lo, expected_mag in (
            (1e200, 1e-150, 1e-175),
            (1e308, 1e-20, 1e-164),
        ):
            D_conn = nx.DiGraph([(0, 1, {"weight": w_hi}), (1, 2, {"weight": w_lo})])
            M_conn = nx.magnetic_laplacian_matrix(
                D_conn, nodelist=[0, 1, 2], normalized=True, q=0.25
            ).toarray()
            np.testing.assert_allclose(np.diag(M_conn), [1.0, 1.0, 1.0], rtol=1e-12)
            assert M_conn[0, 1] == pytest.approx(-1j, rel=1e-12, abs=1e-12)
            assert M_conn[1, 0] == pytest.approx(1j, rel=1e-12, abs=1e-12)
            assert M_conn[1, 2] == pytest.approx(-expected_mag * 1j, rel=1e-12)
            assert M_conn[2, 1] == pytest.approx(expected_mag * 1j, rel=1e-12)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
def test_laplacian_infinite_and_nan_selfloops(graph_cls):
    import warnings

    G_ref = graph_cls([(0, 1, {"weight": 1.0})])
    L_ref = nx.laplacian_matrix(G_ref, nodelist=[0, 1]).toarray()

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for sl_w in (np.inf, -np.inf, complex(np.inf, 0.0), complex(1.0, np.inf)):
            G = graph_cls([(0, 0, {"weight": sl_w}), (0, 1, {"weight": 1.0})])
            L = nx.laplacian_matrix(G, nodelist=[0, 1]).toarray()
            np.testing.assert_array_equal(L, L_ref.astype(L.dtype))

        for sl_nan in (np.nan, np.nan + 1j):
            G_nan = graph_cls([(0, 0, {"weight": sl_nan}), (0, 1, {"weight": 1.0})])
            L_nan = nx.laplacian_matrix(G_nan, nodelist=[0, 1]).toarray()
            assert np.isnan(L_nan[0, 0])
            assert L_nan[0, 1] == -1.0
            assert L_nan[1, 1] == L_ref[1, 1]


def test_magnetic_laplacian_normalized_zero_degree_and_nonfinite():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Isolated node: (D^+)^0.5 L (D^+)^0.5 has 0 on isolated diagonal
        G_iso = nx.DiGraph([(0, 1)])
        G_iso.add_node(2)
        for q in (0.0, 0.25, 0.5):
            M = nx.magnetic_laplacian_matrix(
                G_iso, nodelist=[0, 1, 2], normalized=True, q=q
            ).toarray()
            assert M[2, 2] == 0.0
            np.testing.assert_array_equal(M[2, :], np.zeros(3, dtype=complex))
            np.testing.assert_array_equal(M[:, 2], np.zeros(3, dtype=complex))
            np.testing.assert_allclose(np.diag(M), [1.0, 1.0, 0.0], atol=1e-12)

        # Self-loop-only node has zero degree in magnetic Laplacian
        G_loop = nx.DiGraph([(0, 0), (1, 2)])
        M_loop = nx.magnetic_laplacian_matrix(
            G_loop, nodelist=[0, 1, 2], normalized=True, q=0.25
        ).toarray()
        np.testing.assert_allclose(np.diag(M_loop), [0.0, 1.0, 1.0], atol=1e-12)
        np.testing.assert_array_equal(M_loop[0, :], np.zeros(3, dtype=complex))
        np.testing.assert_array_equal(M_loop[:, 0], np.zeros(3, dtype=complex))

        # Zero-weight edge and canceling reciprocal weights (u, v, +w), (v, u, -w)
        G_zero = nx.DiGraph([(0, 1, {"weight": 0.0})])
        np.testing.assert_array_equal(
            nx.magnetic_laplacian_matrix(
                G_zero, nodelist=[0, 1], normalized=True
            ).toarray(),
            np.zeros((2, 2), dtype=complex),
        )
        G_cancel = nx.DiGraph(
            [
                (0, 1, {"weight": 2.0}),
                (1, 0, {"weight": -2.0}),
                (2, 3, {"weight": 1.0}),
            ]
        )
        M_cancel = nx.magnetic_laplacian_matrix(
            G_cancel, nodelist=[0, 1, 2, 3], normalized=True, q=0.25
        ).toarray()
        np.testing.assert_allclose(np.diag(M_cancel), [0.0, 0.0, 1.0, 1.0], atol=1e-12)
        np.testing.assert_array_equal(M_cancel[:2, :2], np.zeros((2, 2), dtype=complex))

        # Non-finite weights (NaN, +inf, -inf) preserve NaN on affected diagonals
        for bad_w in (np.nan, np.inf, -np.inf):
            G_bad = nx.DiGraph([(0, 1, {"weight": bad_w})])
            G_bad.add_node(2)
            M_bad = nx.magnetic_laplacian_matrix(
                G_bad, nodelist=[0, 1, 2], normalized=True
            ).toarray()
            assert np.isnan(M_bad[0, 0].real)
            assert np.isnan(M_bad[1, 1].real)
            assert M_bad[2, 2] == 0.0


def test_directed_laplacian_negative_weights():
    G_neg = nx.DiGraph(
        [
            (0, 1, {"weight": 2.0}),
            (1, 2, {"weight": -1.0}),
            (2, 0, {"weight": 1.0}),
            (0, 0, {"weight": 1.0}),
        ]
    )
    G_neg_inf = nx.DiGraph([(0, 1, {"weight": -np.inf}), (1, 0, {"weight": 1.0})])

    for G in (G_neg, G_neg_inf):
        for fn in (
            nx.directed_laplacian_matrix,
            nx.directed_combinatorial_laplacian_matrix,
        ):
            for walk_type in (None, "random", "lazy", "pagerank"):
                with pytest.raises(nx.NetworkXError, match="negative edge weights"):
                    fn(G, walk_type=walk_type)

    # nodelist excluding negative edges succeeds cleanly
    G_sub = nx.DiGraph(
        [
            (0, 1, {"weight": 1.0}),
            (1, 0, {"weight": 1.0}),
            (1, 2, {"weight": -5.0}),
        ]
    )
    np.testing.assert_allclose(
        nx.directed_laplacian_matrix(G_sub, nodelist=[0, 1]),
        np.array([[0.5, -0.5], [-0.5, 0.5]]),
        atol=1e-12,
    )

    # weight=None ignores negative 'weight' attribute
    L_unw = nx.directed_laplacian_matrix(G_neg, weight=None)
    assert np.all(np.isfinite(L_unw))
    np.testing.assert_allclose(L_unw, L_unw.T, atol=1e-12)
