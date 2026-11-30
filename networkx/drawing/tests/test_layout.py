"""Unit tests for layout functions."""

import itertools

import pytest

import networkx as nx

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestLayout:
    @classmethod
    def setup_class(cls):
        cls.Gi = nx.grid_2d_graph(5, 5)
        cls.Gs = nx.Graph()
        nx.add_path(cls.Gs, "abcdef")
        cls.bigG = nx.grid_2d_graph(25, 25)  # > 500 nodes for sparse

    def test_spring_fixed_without_pos(self):
        G = nx.path_graph(4)
        # No pos dict at all
        with pytest.raises(ValueError, match="nodes are fixed without positions"):
            nx.spring_layout(G, fixed=[0])

        pos = {0: (1, 1), 2: (0, 0)}
        # Node 1 not in pos dict
        with pytest.raises(ValueError, match="nodes are fixed without positions"):
            nx.spring_layout(G, fixed=[0, 1], pos=pos)

        # All fixed nodes in pos dict
        out = nx.spring_layout(G, fixed=[0, 2], pos=pos)  # No ValueError
        assert all(np.array_equal(out[n], pos[n]) for n in (0, 2))

    def test_spring_init_pos(self):
        # Tests GH #2448
        import math

        G = nx.Graph()
        G.add_edges_from([(0, 1), (1, 2), (2, 0), (2, 3)])

        init_pos = {0: (0.0, 0.0)}
        fixed_pos = [0]
        pos = nx.fruchterman_reingold_layout(G, pos=init_pos, fixed=fixed_pos)
        has_nan = any(math.isnan(c) for coords in pos.values() for c in coords)
        assert not has_nan, "values should not be nan"

    def test_smoke_empty_graph(self):
        G = []
        nx.random_layout(G)
        nx.circular_layout(G)
        nx.planar_layout(G)
        nx.spring_layout(G)
        nx.fruchterman_reingold_layout(G)
        nx.spectral_layout(G)
        nx.shell_layout(G)
        nx.bipartite_layout(G, G)
        nx.spiral_layout(G)
        nx.multipartite_layout(G)
        nx.kamada_kawai_layout(G)

    def test_smoke_int(self):
        G = self.Gi
        nx.random_layout(G)
        nx.circular_layout(G)
        nx.planar_layout(G)
        nx.spring_layout(G)
        nx.forceatlas2_layout(G)
        nx.fruchterman_reingold_layout(G)
        nx.fruchterman_reingold_layout(self.bigG)
        nx.spectral_layout(G)
        nx.spectral_layout(G.to_directed())
        nx.spectral_layout(self.bigG)
        nx.spectral_layout(self.bigG.to_directed())
        nx.shell_layout(G)
        nx.spiral_layout(G)
        nx.kamada_kawai_layout(G)
        nx.kamada_kawai_layout(G, dim=1)
        nx.kamada_kawai_layout(G, dim=3)
        nx.arf_layout(G)

    def test_smoke_string(self):
        G = self.Gs
        nx.random_layout(G)
        nx.circular_layout(G)
        nx.planar_layout(G)
        nx.spring_layout(G)
        nx.forceatlas2_layout(G)
        nx.fruchterman_reingold_layout(G)
        nx.spectral_layout(G)
        nx.shell_layout(G)
        nx.spiral_layout(G)
        nx.kamada_kawai_layout(G)
        nx.kamada_kawai_layout(G, dim=1)
        nx.kamada_kawai_layout(G, dim=3)
        nx.arf_layout(G)

    def check_scale_and_center(self, pos, scale, center):
        center = np.array(center)
        low = center - scale
        hi = center + scale
        vpos = np.array(list(pos.values()))
        length = vpos.max(0) - vpos.min(0)
        assert (length <= 2 * scale).all()
        assert (vpos >= low).all()
        assert (vpos <= hi).all()

    def test_scale_and_center_arg(self):
        sc = self.check_scale_and_center
        c = (4, 5)
        G = nx.complete_graph(9)
        G.add_node(9)
        sc(nx.random_layout(G, center=c), scale=0.5, center=(4.5, 5.5))
        # rest can have 2*scale length: [-scale, scale]
        sc(nx.spring_layout(G, scale=2, center=c), scale=2, center=c)
        sc(nx.spectral_layout(G, scale=2, center=c), scale=2, center=c)
        sc(nx.circular_layout(G, scale=2, center=c), scale=2, center=c)
        sc(nx.shell_layout(G, scale=2, center=c), scale=2, center=c)
        sc(nx.spiral_layout(G, scale=2, center=c), scale=2, center=c)
        sc(nx.kamada_kawai_layout(G, scale=2, center=c), scale=2, center=c)

        c = (2, 3, 5)
        sc(nx.kamada_kawai_layout(G, dim=3, scale=2, center=c), scale=2, center=c)

    def test_planar_layout_non_planar_input(self):
        G = nx.complete_graph(9)
        pytest.raises(nx.NetworkXException, nx.planar_layout, G)

    def test_smoke_planar_layout_embedding_input(self):
        embedding = nx.PlanarEmbedding()
        embedding.set_data({0: [1, 2], 1: [0, 2], 2: [0, 1]})
        nx.planar_layout(embedding)

    def test_default_scale_and_center(self):
        sc = self.check_scale_and_center
        c = (0, 0)
        G = nx.complete_graph(9)
        G.add_node(9)
        sc(nx.random_layout(G), scale=0.5, center=(0.5, 0.5))
        sc(nx.spring_layout(G), scale=1, center=c)
        sc(nx.spectral_layout(G), scale=1, center=c)
        sc(nx.circular_layout(G), scale=1, center=c)
        sc(nx.shell_layout(G), scale=1, center=c)
        sc(nx.spiral_layout(G), scale=1, center=c)
        sc(nx.kamada_kawai_layout(G), scale=1, center=c)

        c = (0, 0, 0)
        sc(nx.kamada_kawai_layout(G, dim=3), scale=1, center=c)

    def test_circular_planar_and_shell_dim_error(self):
        G = nx.path_graph(4)
        pytest.raises(ValueError, nx.circular_layout, G, dim=1)
        pytest.raises(ValueError, nx.shell_layout, G, dim=1)
        pytest.raises(ValueError, nx.shell_layout, G, dim=3)
        pytest.raises(ValueError, nx.planar_layout, G, dim=1)
        pytest.raises(ValueError, nx.planar_layout, G, dim=3)

    def test_adjacency_interface_numpy(self):
        A = nx.to_numpy_array(self.Gs)
        pos = nx.drawing.layout._fruchterman_reingold(A)
        assert pos.shape == (6, 2)
        pos = nx.drawing.layout._fruchterman_reingold(A, dim=3)
        assert pos.shape == (6, 3)
        pos = nx.drawing.layout._sparse_fruchterman_reingold(A)
        assert pos.shape == (6, 2)

    def test_adjacency_interface_scipy(self):
        A = nx.to_scipy_sparse_array(self.Gs, dtype="d")
        pos = nx.drawing.layout._sparse_fruchterman_reingold(A)
        assert pos.shape == (6, 2)
        pos = nx.drawing.layout._sparse_spectral(A)
        assert pos.shape == (6, 2)
        pos = nx.drawing.layout._sparse_fruchterman_reingold(A, dim=3)
        assert pos.shape == (6, 3)

    def test_single_nodes(self):
        G = nx.path_graph(1)
        vpos = nx.shell_layout(G)
        assert not vpos[0].any()
        G = nx.path_graph(4)
        vpos = nx.shell_layout(G, [[0], [1, 2], [3]])
        assert not vpos[0].any()
        assert vpos[3].any()  # ensure node 3 not at origin (#3188)
        assert np.linalg.norm(vpos[3]) <= 1  # ensure node 3 fits (#3753)
        vpos = nx.shell_layout(G, [[0], [1, 2], [3]], rotate=0)
        assert np.linalg.norm(vpos[3]) <= 1  # ensure node 3 fits (#3753)

    def test_smoke_initial_pos_forceatlas2(self):
        pos = nx.circular_layout(self.Gi)
        npos = nx.forceatlas2_layout(self.Gi, pos=pos)

    def test_smoke_initial_pos_nonarray_forceatlas2(self):
        # See gh-8451
        pos = nx.circular_layout(self.Gi)
        pos = {key: tuple(value) for key, value in pos.items()}
        npos = nx.forceatlas2_layout(self.Gi, pos=pos)

    def test_smoke_initial_pos_fruchterman_reingold(self):
        pos = nx.circular_layout(self.Gi)
        npos = nx.fruchterman_reingold_layout(self.Gi, pos=pos)

    def test_smoke_initial_pos_arf(self):
        pos = nx.circular_layout(self.Gi)
        npos = nx.arf_layout(self.Gi, pos=pos)

    @pytest.mark.parametrize("method", ("force", "energy"))
    @pytest.mark.parametrize(
        "layout_fn", (nx.spring_layout, nx.fruchterman_reingold_layout)
    )
    def test_zero_iterations_fruchterman_reingold(self, method, layout_fn):
        pos = nx.circular_layout(self.Gi)
        npos = layout_fn(self.Gi, pos=pos, method=method, iterations=0, scale=None)
        assert pos.keys() == npos.keys()
        for node, p in npos.items():
            assert np.allclose(pos[node], p)

    def test_zero_iterations_arf(self):
        pos = nx.circular_layout(self.Gi)
        npos = nx.arf_layout(self.Gi, pos=pos, max_iter=0)
        assert pos.keys() == npos.keys()
        for node, p in npos.items():
            assert np.allclose(pos[node], p)

    def test_fixed_node_fruchterman_reingold(self):
        # Dense version (numpy based)
        pos = nx.circular_layout(self.Gi)
        npos = nx.spring_layout(self.Gi, pos=pos, fixed=[(0, 0)])
        assert tuple(pos[(0, 0)]) == tuple(npos[(0, 0)])
        # Sparse version (scipy based)
        pos = nx.circular_layout(self.bigG)
        npos = nx.spring_layout(self.bigG, pos=pos, fixed=[(0, 0)])
        for axis in range(2):
            assert pos[(0, 0)][axis] == pytest.approx(npos[(0, 0)][axis], abs=1e-7)
        # Empty fixed list - see gh-8446
        pos = nx.circular_layout(self.Gi)
        npos = nx.spring_layout(self.Gi, pos=pos, fixed=[])
        assert len(npos) == len(pos)

    def test_center_parameter(self):
        G = nx.path_graph(1)
        nx.random_layout(G, center=(1, 1))
        vpos = nx.circular_layout(G, center=(1, 1))
        assert tuple(vpos[0]) == (1, 1)
        vpos = nx.planar_layout(G, center=(1, 1))
        assert tuple(vpos[0]) == (1, 1)
        vpos = nx.spring_layout(G, center=(1, 1))
        assert tuple(vpos[0]) == (1, 1)
        vpos = nx.fruchterman_reingold_layout(G, center=(1, 1))
        assert tuple(vpos[0]) == (1, 1)
        vpos = nx.spectral_layout(G, center=(1, 1))
        assert tuple(vpos[0]) == (1, 1)
        vpos = nx.shell_layout(G, center=(1, 1))
        assert tuple(vpos[0]) == (1, 1)
        vpos = nx.spiral_layout(G, center=(1, 1))
        assert tuple(vpos[0]) == (1, 1)

    def test_center_wrong_dimensions(self):
        G = nx.path_graph(1)
        assert id(nx.spring_layout) == id(nx.fruchterman_reingold_layout)
        pytest.raises(ValueError, nx.random_layout, G, center=(1, 1, 1))
        pytest.raises(ValueError, nx.circular_layout, G, center=(1, 1, 1))
        pytest.raises(ValueError, nx.planar_layout, G, center=(1, 1, 1))
        pytest.raises(ValueError, nx.spring_layout, G, center=(1, 1, 1))
        pytest.raises(ValueError, nx.spring_layout, G, dim=3, center=(1, 1))
        pytest.raises(ValueError, nx.spectral_layout, G, center=(1, 1, 1))
        pytest.raises(ValueError, nx.spectral_layout, G, dim=3, center=(1, 1))
        pytest.raises(ValueError, nx.shell_layout, G, center=(1, 1, 1))
        pytest.raises(ValueError, nx.spiral_layout, G, center=(1, 1, 1))
        pytest.raises(ValueError, nx.kamada_kawai_layout, G, center=(1, 1, 1))

    def test_empty_graph(self):
        G = nx.empty_graph()
        vpos = nx.random_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.circular_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.planar_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.bipartite_layout(G, G)
        assert vpos == {}
        vpos = nx.spring_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.fruchterman_reingold_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.spectral_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.shell_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.spiral_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.multipartite_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.kamada_kawai_layout(G, center=(1, 1))
        assert vpos == {}
        vpos = nx.forceatlas2_layout(G)
        assert vpos == {}
        vpos = nx.arf_layout(G)
        assert vpos == {}

    def test_bipartite_layout(self):
        G = nx.complete_bipartite_graph(3, 5)
        top, bottom = nx.bipartite.sets(G)

        vpos = nx.bipartite_layout(G, top)
        assert len(vpos) == len(G)

        top_x = vpos[list(top)[0]][0]
        bottom_x = vpos[list(bottom)[0]][0]
        for node in top:
            assert vpos[node][0] == top_x
        for node in bottom:
            assert vpos[node][0] == bottom_x

        vpos = nx.bipartite_layout(
            G, top, align="horizontal", center=(2, 2), scale=2, aspect_ratio=1
        )
        assert len(vpos) == len(G)

        top_y = vpos[list(top)[0]][1]
        bottom_y = vpos[list(bottom)[0]][1]
        for node in top:
            assert vpos[node][1] == top_y
        for node in bottom:
            assert vpos[node][1] == bottom_y

        pytest.raises(ValueError, nx.bipartite_layout, G, top, align="foo")

    def test_multipartite_layout(self):
        sizes = (0, 5, 7, 2, 8)
        G = nx.complete_multipartite_graph(*sizes)

        vpos = nx.multipartite_layout(G)
        assert len(vpos) == len(G)

        start = 0
        for n in sizes:
            end = start + n
            assert all(vpos[start][0] == vpos[i][0] for i in range(start + 1, end))
            start += n

        vpos = nx.multipartite_layout(G, align="horizontal", scale=2, center=(2, 2))
        assert len(vpos) == len(G)

        start = 0
        for n in sizes:
            end = start + n
            assert all(vpos[start][1] == vpos[i][1] for i in range(start + 1, end))
            start += n

        pytest.raises(ValueError, nx.multipartite_layout, G, align="foo")

    def test_kamada_kawai_costfn_1d(self):
        costfn = nx.drawing.layout._kamada_kawai_costfn

        pos = np.array([4.0, 7.0])
        invdist = 1 / np.array([[0.1, 2.0], [2.0, 0.3]])

        cost, grad = costfn(pos, np, invdist, meanweight=0, dim=1)

        assert cost == pytest.approx(((3 / 2.0 - 1) ** 2), abs=1e-7)
        assert grad[0] == pytest.approx((-0.5), abs=1e-7)
        assert grad[1] == pytest.approx(0.5, abs=1e-7)

    def check_kamada_kawai_costfn(self, pos, invdist, meanwt, dim):
        costfn = nx.drawing.layout._kamada_kawai_costfn

        cost, grad = costfn(pos.ravel(), np, invdist, meanweight=meanwt, dim=dim)

        expected_cost = 0.5 * meanwt * np.sum(np.sum(pos, axis=0) ** 2)
        for i in range(pos.shape[0]):
            for j in range(i + 1, pos.shape[0]):
                diff = np.linalg.norm(pos[i] - pos[j])
                expected_cost += (diff * invdist[i][j] - 1.0) ** 2

        assert cost == pytest.approx(expected_cost, abs=1e-7)

        dx = 1e-4
        for nd in range(pos.shape[0]):
            for dm in range(pos.shape[1]):
                idx = nd * pos.shape[1] + dm
                ps = pos.flatten()

                ps[idx] += dx
                cplus = costfn(ps, np, invdist, meanweight=meanwt, dim=pos.shape[1])[0]

                ps[idx] -= 2 * dx
                cminus = costfn(ps, np, invdist, meanweight=meanwt, dim=pos.shape[1])[0]

                assert grad[idx] == pytest.approx((cplus - cminus) / (2 * dx), abs=1e-5)

    def test_kamada_kawai_costfn(self):
        invdist = 1 / np.array([[0.1, 2.1, 1.7], [2.1, 0.2, 0.6], [1.7, 0.6, 0.3]])
        meanwt = 0.3

        # 2d
        pos = np.array([[1.3, -3.2], [2.7, -0.3], [5.1, 2.5]])

        self.check_kamada_kawai_costfn(pos, invdist, meanwt, 2)

        # 3d
        pos = np.array([[0.9, 8.6, -8.7], [-10, -0.5, -7.1], [9.1, -8.1, 1.6]])

        self.check_kamada_kawai_costfn(pos, invdist, meanwt, 3)

    def test_spiral_layout(self):
        G = self.Gs

        # a lower value of resolution should result in a more compact layout
        # intuitively, the total distance from the start and end nodes
        # via each node in between (transiting through each) will be less,
        # assuming rescaling does not occur on the computed node positions
        pos_standard = np.array(list(nx.spiral_layout(G, resolution=0.35).values()))
        pos_tighter = np.array(list(nx.spiral_layout(G, resolution=0.34).values()))
        distances = np.linalg.norm(pos_standard[:-1] - pos_standard[1:], axis=1)
        distances_tighter = np.linalg.norm(pos_tighter[:-1] - pos_tighter[1:], axis=1)
        assert sum(distances) > sum(distances_tighter)

        # return near-equidistant points after the first value if set to true
        pos_equidistant = np.array(list(nx.spiral_layout(G, equidistant=True).values()))
        distances_equidistant = np.linalg.norm(
            pos_equidistant[:-1] - pos_equidistant[1:], axis=1
        )
        assert np.allclose(
            distances_equidistant[1:], distances_equidistant[-1], atol=0.01
        )

    def test_spiral_layout_equidistant(self):
        G = nx.path_graph(10)
        nx.spiral_layout(G, equidistant=True, store_pos_as="pos")
        pos = nx.get_node_attributes(G, "pos")
        # Extract individual node positions as an array
        p = np.array(list(pos.values()))
        # Elementwise-distance between node positions
        dist = np.linalg.norm(p[1:] - p[:-1], axis=1)
        assert np.allclose(np.diff(dist), 0, atol=1e-3)

    def test_forceatlas2_layout_partial_input_test(self):
        # check whether partial pos input still returns a full proper position
        G = self.Gs
        node = nx.utils.arbitrary_element(G)
        pos = nx.circular_layout(G)
        del pos[node]
        pos = nx.forceatlas2_layout(G, pos=pos)
        assert len(pos) == len(G)

    def test_rescale_layout_dict(self):
        G = nx.empty_graph()
        vpos = nx.random_layout(G, center=(1, 1))
        assert nx.rescale_layout_dict(vpos) == {}

        G = nx.empty_graph(2)
        vpos = {0: (0.0, 0.0), 1: (1.0, 1.0)}
        s_vpos = nx.rescale_layout_dict(vpos)
        assert np.linalg.norm([sum(x) for x in zip(*s_vpos.values())]) < 1e-6

        G = nx.empty_graph(3)
        vpos = {0: (0, 0), 1: (1, 1), 2: (0.5, 0.5)}
        s_vpos = nx.rescale_layout_dict(vpos)

        expectation = {
            0: np.array((-1, -1)),
            1: np.array((1, 1)),
            2: np.array((0, 0)),
        }
        for k, v in expectation.items():
            assert (s_vpos[k] == v).all()
        s_vpos = nx.rescale_layout_dict(vpos, scale=2)
        expectation = {
            0: np.array((-2, -2)),
            1: np.array((2, 2)),
            2: np.array((0, 0)),
        }
        for k, v in expectation.items():
            assert (s_vpos[k] == v).all()

    def test_arf_layout_partial_input_test(self):
        # Checks whether partial pos input still returns a proper position.
        G = self.Gs
        node = nx.utils.arbitrary_element(G)
        pos = nx.circular_layout(G)
        del pos[node]
        pos = nx.arf_layout(G, pos=pos)
        assert len(pos) == len(G)

    def test_arf_layout_negative_a_check(self):
        """
        Checks input parameters correctly raises errors. For example,  `a` should be larger than 1
        """
        G = self.Gs
        pytest.raises(ValueError, nx.arf_layout, G=G, a=-1)

    def test_smoke_seed_input(self):
        G = self.Gs
        nx.random_layout(G, seed=42)
        nx.spring_layout(G, seed=42)
        nx.arf_layout(G, seed=42)
        nx.forceatlas2_layout(G, seed=42)

    def test_node_at_center(self):
        # see gh-7791 avoid divide by zero
        G = nx.path_graph(3)
        orig_pos = {i: [i - 1, 0.0] for i in range(3)}
        new_pos = nx.forceatlas2_layout(G, pos=orig_pos)

    def test_initial_only_some_pos(self):
        G = nx.path_graph(3)
        orig_pos = {i: [i - 1, 0.0] for i in range(2)}
        new_pos = nx.forceatlas2_layout(G, pos=orig_pos, seed=42)


def test_multipartite_layout_nonnumeric_partition_labels():
    """See gh-5123."""
    G = nx.Graph()
    G.add_node(0, subset="s0")
    G.add_node(1, subset="s0")
    G.add_node(2, subset="s1")
    G.add_node(3, subset="s1")
    G.add_edges_from([(0, 2), (0, 3), (1, 2)])
    pos = nx.multipartite_layout(G)
    assert len(pos) == len(G)


def test_multipartite_layout_layer_order():
    """Return the layers in sorted order if the layers of the multipartite
    graph are sortable. See gh-5691"""
    G = nx.Graph()
    node_group = dict(zip(("a", "b", "c", "d", "e"), (2, 3, 1, 2, 4)))
    for node, layer in node_group.items():
        G.add_node(node, subset=layer)

    # Horizontal alignment, therefore y-coord determines layers
    pos = nx.multipartite_layout(G, align="horizontal")

    layers = nx.utils.groups(node_group)
    pos_from_layers = nx.multipartite_layout(G, align="horizontal", subset_key=layers)
    for (n1, p1), (n2, p2) in zip(pos.items(), pos_from_layers.items()):
        assert n1 == n2 and (p1 == p2).all()

    # Nodes "a" and "d" are in the same layer
    assert pos["a"][-1] == pos["d"][-1]
    # positions should be sorted according to layer
    assert pos["c"][-1] < pos["a"][-1] < pos["b"][-1] < pos["e"][-1]

    # Make sure that multipartite_layout still works when layers are not sortable
    G.nodes["a"]["subset"] = "layer_0"  # Can't sort mixed strs/ints
    pos_nosort = nx.multipartite_layout(G)  # smoke test: this should not raise
    assert pos_nosort.keys() == pos.keys()


def _num_nodes_per_bfs_layer(pos):
    """Helper function to extract the number of nodes in each layer of bfs_layout"""
    x = np.array(list(pos.values()))[:, 0]  # node positions in layered dimension
    _, layer_count = np.unique(x, return_counts=True)
    return layer_count


@pytest.mark.parametrize("n", range(2, 7))
def test_bfs_layout_complete_graph(n):
    """The complete graph should result in two layers: the starting node and
    a second layer containing all neighbors."""
    G = nx.complete_graph(n)
    nx.bfs_layout(G, start=0, store_pos_as="pos")
    pos = nx.get_node_attributes(G, "pos")
    assert np.array_equal(_num_nodes_per_bfs_layer(pos), [1, n - 1])


def test_bfs_layout_barbell():
    G = nx.barbell_graph(5, 3)
    # Start in one of the "bells"
    pos = nx.bfs_layout(G, start=0)
    # start, bell-1, [1] * len(bar)+1, bell-1
    expected_nodes_per_layer = [1, 4, 1, 1, 1, 1, 4]
    assert np.array_equal(_num_nodes_per_bfs_layer(pos), expected_nodes_per_layer)
    # Start in the other "bell" - expect same layer pattern
    pos = nx.bfs_layout(G, start=12)
    assert np.array_equal(_num_nodes_per_bfs_layer(pos), expected_nodes_per_layer)
    # Starting in the center of the bar, expect layers to be symmetric
    pos = nx.bfs_layout(G, start=6)
    # Expected layers: {6 (start)}, {5, 7}, {4, 8}, {8 nodes from remainder of bells}
    expected_nodes_per_layer = [1, 2, 2, 8]
    assert np.array_equal(_num_nodes_per_bfs_layer(pos), expected_nodes_per_layer)


def test_bfs_layout_disconnected():
    G = nx.complete_graph(5)
    G.add_edges_from([(10, 11), (11, 12)])
    with pytest.raises(nx.NetworkXError, match="bfs_layout didn't include all nodes"):
        nx.bfs_layout(G, start=0)


def test_bipartite_layout_default_nodes_raises_non_bipartite_input():
    G = nx.complete_graph(5)
    with pytest.raises(nx.NetworkXError, match="Graph is not bipartite"):
        nx.bipartite_layout(G)
    # No exception if nodes are explicitly specified
    pos = nx.bipartite_layout(G, nodes=[2, 3])


@pytest.mark.parametrize("G", [nx.complete_bipartite_graph(3, 3), nx.path_graph(4)])
def test_bipartite_layout_default_nodes(G):
    pos = nx.bipartite_layout(G)  # no nodes specified
    # X coords of nodes should be the same within the bipartite sets
    for nodeset in nx.bipartite.sets(G):
        xs = [pos[k][0] for k in nodeset]
        assert all(x == pytest.approx(xs[0]) for x in xs)


def test_bipartite_layout_deterministic_order():
    """Ensure bipartite_layout places nodes the same way on every run."""
    G = nx.Graph([("a1", "b1"), ("a1", "b2"), ("a2", "b2"), ("a3", "b3")])
    top_nodes = ["a1", "a2", "a3"]
    pos = nx.bipartite_layout(G, nodes=top_nodes)
    xs = {n: pos[n][0] for n in G}
    # All top nodes share one x-coordinate (one column)
    assert all(xs[n] == pytest.approx(xs["a1"]) for n in top_nodes)


@pytest.mark.parametrize("nodes", [["a3", "a2", "a1"], {"a3", "a2", "a1"}])
def test_bipartite_layout_top_nodes_in_graph_order(nodes):
    """The top column follows G's node order, whatever the order of `nodes`."""
    G = nx.Graph([("a1", "b1"), ("a2", "b1"), ("a3", "b2")])
    pos = nx.bipartite_layout(G, nodes=nodes)
    assert list(pos)[:3] == ["a1", "a2", "a3"]
    assert pos["a1"][1] < pos["a2"][1] < pos["a3"][1]


def test_bipartite_layout_default_nodes_in_graph_order():
    """Node position follows node insertion order in G with default nodes=None"""
    G = nx.Graph([("a1", "b1"), ("a2", "b1"), ("a3", "b2"), ("a2", "b2"), ("a4", "b2")])
    pos = nx.bipartite_layout(G)
    # Unpack the x-y coordinates of the layout for convenience
    xs = {n: pos[n][0] for n in G}
    ys = {n: pos[n][1] for n in G}
    # Check the x-coordinate corresponds to the correct partition
    top, bottom = ("a1", "a2", "a3", "a4"), ("b1", "b2")
    assert all(xs[n] == xs["a1"] for n in top)
    assert all(xs[n] == xs["b1"] for n in bottom)
    # Check that the y-coordinate reflects node insertion order in G
    assert all(ys[n0] < ys[n1] for n0, n1 in itertools.pairwise(top))
    assert all(ys[n0] < ys[n1] for n0, n1 in itertools.pairwise(bottom))


@pytest.mark.parametrize(
    "layout",
    [
        nx.random_layout,
        nx.circular_layout,
        nx.shell_layout,
        nx.spring_layout,
        nx.kamada_kawai_layout,
        nx.spectral_layout,
        nx.planar_layout,
        nx.spiral_layout,
        nx.forceatlas2_layout,
    ],
)
def test_layouts_negative_dim(layout):
    """Test all layouts that support dim kwarg handle invalid inputs."""
    G = nx.path_graph(4)
    valid_err_msgs = "|".join(
        [
            "negative dimensions.*not allowed",
            "can only handle 2",
            "cannot handle.*2",
        ]
    )
    with pytest.raises(ValueError, match=valid_err_msgs):
        layout(G, dim=-1)


@pytest.mark.parametrize(
    "layout",
    [
        nx.random_layout,
        nx.circular_layout,
        nx.kamada_kawai_layout,
        nx.spring_layout,
        nx.spectral_layout,
    ],
)
@pytest.mark.parametrize("dim", [3, 4, 5])
def test_dim_parameter(layout, dim):
    """Test layouts that support unrestricted dim kwarg."""
    G = nx.path_graph(4)
    pos = layout(G, dim=dim)
    assert len(pos) == len(G)
    for coords in pos.values():
        assert len(coords) == dim


@pytest.mark.parametrize(
    ("num_nodes", "expected_method"), [(100, "force"), (501, "energy")]
)
@pytest.mark.parametrize(
    "extra_layout_kwargs",
    [
        {},  # No extra kwargs
        {"pos": {0: (0, 0)}, "fixed": [0]},  # Fixed node position
        {"dim": 3},  # 3D layout
    ],
)
def test_spring_layout_graph_size_heuristic(
    num_nodes, expected_method, extra_layout_kwargs
):
    """Expect 'force' layout for n < 500 and 'energy' for n >= 500"""
    G = nx.cycle_graph(num_nodes)
    # Seeded layout to compare explicit method to one determined by "auto"
    seed = 163674319

    # Compare explicit method to auto method
    expected = nx.spring_layout(
        G, method=expected_method, seed=seed, **extra_layout_kwargs
    )
    actual = nx.spring_layout(G, method="auto", seed=seed, **extra_layout_kwargs)
    assert np.allclose(list(expected.values()), list(actual.values()), atol=1e-5)


def test_bipartite_multipartite_bfs_horizontal_center():
    center = (10, 20)

    G_bip = nx.complete_bipartite_graph(2, 3)
    pos_bip = nx.bipartite_layout(G_bip, align="horizontal", center=center)
    assert np.allclose(np.mean(list(pos_bip.values()), axis=0), center)

    G_mp = nx.complete_multipartite_graph(2, 3, 1)
    pos_mp = nx.multipartite_layout(G_mp, align="horizontal", center=center)
    assert np.allclose(np.mean(list(pos_mp.values()), axis=0), center)

    G_bfs = nx.path_graph(4)
    pos_bfs = nx.bfs_layout(G_bfs, 0, align="horizontal", center=center)
    assert np.allclose(np.mean(list(pos_bfs.values()), axis=0), center)

    G1 = nx.path_graph(1)
    assert np.allclose(
        nx.bipartite_layout(G1, [0], align="horizontal", center=center)[0], center
    )
    assert np.allclose(
        nx.bfs_layout(G1, 0, align="horizontal", center=center)[0], center
    )


def test_spring_layout_dim_1():
    G = nx.path_graph(4)
    for method in ("force", "energy"):
        pos = nx.spring_layout(G, dim=1, method=method, seed=42)
        assert len(pos) == len(G)
        assert all(
            coords.shape == (1,) and np.all(np.isfinite(coords))
            for coords in pos.values()
        )

    A = nx.to_scipy_sparse_array(G, dtype="f")
    sparse_pos = nx.drawing.layout._sparse_fruchterman_reingold(
        A, dim=1, method="force", seed=42
    )
    assert sparse_pos.shape == (len(G), 1)
    assert np.all(np.isfinite(sparse_pos))


def test_spring_layout_dim3_temperature():
    G = nx.path_graph(4)
    init_pos = {
        0: (0.0, 0.0, 0.0),
        1: (0.0, 0.0, 1.0),
        2: (0.0, 0.0, 29.0),
        3: (0.0, 0.0, 30.0),
    }
    pos = nx.spring_layout(
        G, dim=3, pos=init_pos, fixed=[0, 3], method="force", seed=42
    )
    assert np.allclose(pos[0], (0.0, 0.0, 0.0))
    assert np.allclose(pos[3], (0.0, 0.0, 30.0))
    assert pos[1][2] > 1.0
    assert pos[2][2] < 29.0

    A = nx.to_scipy_sparse_array(G, dtype="f")
    pos_arr = np.array([init_pos[n] for n in G], dtype=float)
    sparse_pos = nx.drawing.layout._sparse_fruchterman_reingold(
        A, pos=pos_arr, fixed=[0, 3], dim=3, method="force", seed=42
    )
    assert sparse_pos[1, 2] > 1.0
    assert sparse_pos[2, 2] < 29.0


@pytest.mark.parametrize("method", ("force", "energy"))
def test_spring_layout_negative_and_empty_pos(method):
    G = nx.path_graph(4)

    pos_empty = nx.spring_layout(G, pos={}, method=method, seed=42)
    assert len(pos_empty) == len(G)
    assert all(np.all(np.isfinite(coords)) for coords in pos_empty.values())

    pos_neg = nx.spring_layout(
        G, pos={0: (-5.0, -5.0)}, fixed=[0], method=method, seed=42
    )
    assert np.allclose(pos_neg[0], (-5.0, -5.0))
    vals = np.array(list(pos_neg.values()))
    assert np.all(np.isfinite(vals))
    assert np.max(np.abs(vals)) < 100.0

    G2 = nx.path_graph(2)
    pos_pair = nx.spring_layout(
        G2,
        pos={0: (-10.0, -10.0), 1: (-1.0, -1.0)},
        fixed=[0],
        method=method,
        seed=42,
    )
    initial_dist = np.linalg.norm(np.array([-10.0, -10.0]) - np.array([-1.0, -1.0]))
    final_dist = np.linalg.norm(pos_pair[0] - pos_pair[1])
    assert final_dist < initial_dist


def test_spring_layout_single_node_fixed():
    G = nx.path_graph(1)
    pos = nx.spring_layout(
        G, pos={0: (5.0, 5.0)}, fixed=[0], center=(10.0, 20.0), store_pos_as="pos"
    )
    assert np.allclose(pos[0], (5.0, 5.0))
    assert np.allclose(G.nodes[0]["pos"], (5.0, 5.0))


def test_forceatlas2_layout_pos_edge_cases():
    G = nx.path_graph(4)

    pos_tuple = nx.forceatlas2_layout(G, pos={0: (0.0, 0.0), 1: (1.0, 1.0)}, seed=42)
    assert len(pos_tuple) == len(G)
    assert all(np.all(np.isfinite(v)) for v in pos_tuple.values())

    pos_int = nx.forceatlas2_layout(
        nx.path_graph(3), pos={0: (0, 0), 1: (1, 0), 2: (2, 1)}, seed=42
    )
    assert len(pos_int) == 3
    assert all(np.all(np.isfinite(v)) for v in pos_int.values())

    pos_extra_full = nx.forceatlas2_layout(
        nx.path_graph(2), pos={0: (0, 0), 1: (1, 0), 99: (5, 5)}, seed=42
    )
    assert set(pos_extra_full) == {0, 1}
    assert all(np.all(np.isfinite(v)) for v in pos_extra_full.values())

    pos_extra_same_len = nx.forceatlas2_layout(
        nx.path_graph(2), pos={0: (0, 0), 99: (5, 5)}, seed=42
    )
    assert set(pos_extra_same_len) == {0, 1}
    assert all(np.all(np.isfinite(v)) for v in pos_extra_same_len.values())

    pos_empty = nx.forceatlas2_layout(G, pos={}, seed=42)
    assert len(pos_empty) == len(G)
    assert all(np.all(np.isfinite(v)) for v in pos_empty.values())

    pos_single_partial = nx.forceatlas2_layout(G, pos={0: (1.0, 2.0)}, seed=42)
    assert len(pos_single_partial) == len(G)
    assert all(np.all(np.isfinite(v)) for v in pos_single_partial.values())


def test_forceatlas2_layout_no_nan_or_warnings():
    pos_single = nx.forceatlas2_layout(nx.path_graph(1), node_size={0: 1.0})
    assert np.all(np.isfinite(pos_single[0]))

    star_pos = {
        0: [0.0, 0.0],
        1: [1.0, 0.0],
        2: [-1.0, 0.0],
        3: [0.0, 1.0],
        4: [0.0, -1.0],
    }
    pos_star = nx.forceatlas2_layout(nx.star_graph(4), pos=star_pos, node_size={0: 1.0})
    assert all(np.all(np.isfinite(v)) for v in pos_star.values())

    pos_linlog = nx.forceatlas2_layout(nx.path_graph(4), linlog=True, seed=42)
    assert all(np.all(np.isfinite(v)) for v in pos_linlog.values())

    for linlog in (False, True):
        pos_coinc = nx.forceatlas2_layout(
            nx.path_graph(2),
            pos={0: [0.0, 0.0], 1: [0.0, 0.0]},
            linlog=linlog,
            seed=42,
        )
        assert all(np.all(np.isfinite(v)) for v in pos_coinc.values())

    pos_touching = nx.forceatlas2_layout(
        nx.path_graph(2),
        pos={0: [0.0, 0.0], 1: [2.0, 0.0]},
        node_size={0: 1.0, 1: 1.0},
        seed=42,
    )
    assert all(np.all(np.isfinite(v)) for v in pos_touching.values())


def test_arf_layout_pos_order_and_immutability():
    G2 = nx.path_graph(2)
    pos_swapped = nx.arf_layout(G2, pos={1: [10.0, 0.0], 0: [0.0, 0.0]}, max_iter=0)
    assert np.allclose(pos_swapped[0], [0.0, 0.0])
    assert np.allclose(pos_swapped[1], [10.0, 0.0])

    caller_pos = {0: (0.0, 0.0)}
    pos_partial = nx.arf_layout(nx.path_graph(3), pos=caller_pos, seed=42)
    assert caller_pos == {0: (0.0, 0.0)}
    assert set(pos_partial) == {0, 1, 2}

    pos_extra = nx.arf_layout(
        G2, pos={0: (0.0, 0.0), 1: (1.0, 0.0), 99: (5.0, 5.0)}, max_iter=5
    )
    assert set(pos_extra) == {0, 1}
    assert all(np.all(np.isfinite(v)) for v in pos_extra.values())

    pos_int = nx.arf_layout(G2, pos={0: (0, 0), 1: (1, 0)}, max_iter=5)
    assert all(np.all(np.isfinite(v)) for v in pos_int.values())

    assert nx.arf_layout(nx.empty_graph(), pos={99: (0.0, 0.0)}) == {}


def test_arf_layout_undirected_symmetry():
    G = nx.path_graph(2)
    pos = nx.arf_layout(G, pos={0: [0.0, 0.0], 1: [1.0, 0.0]}, max_iter=10)
    # Symmetric undirected spring forces preserve the center of mass (0.5, 0.0)
    assert np.allclose((pos[0] + pos[1]) / 2.0, [0.5, 0.0])


def test_rescale_layout_dict_int_coords():
    pos = {0: (0, 0), 1: (1, 1)}
    rescaled = nx.rescale_layout_dict(pos)
    assert np.allclose(rescaled[0], (-1.0, -1.0))
    assert np.allclose(rescaled[1], (1.0, 1.0))

    pos_arr = {0: np.array([0, 0]), 1: np.array([2, 0])}
    rescaled_scaled = nx.rescale_layout_dict(pos_arr, scale=3)
    assert np.allclose(rescaled_scaled[0], (-3.0, 0.0))
    assert np.allclose(rescaled_scaled[1], (3.0, 0.0))


def test_spectral_layout_two_nodes():
    G = nx.path_graph(2)

    pos = nx.spectral_layout(G)
    assert np.allclose(pos[0], [-1.0, 0.0])
    assert np.allclose(pos[1], [1.0, 0.0])

    pos_scaled = nx.spectral_layout(G, scale=2, center=(5, 10))
    assert np.allclose(pos_scaled[0], [3.0, 10.0])
    assert np.allclose(pos_scaled[1], [7.0, 10.0])

    pos_3d = nx.spectral_layout(G, dim=3, scale=2, center=(1, 2, 3))
    assert np.allclose(pos_3d[0], [-1.0, 2.0, 3.0])
    assert np.allclose(pos_3d[1], [3.0, 2.0, 3.0])


def test_spectral_and_shell_store_pos_as_small_graphs():
    G1 = nx.path_graph(1)
    pos1 = nx.spectral_layout(G1, store_pos_as="pos")
    assert "pos" in G1.nodes[0]
    assert np.array_equal(G1.nodes[0]["pos"], pos1[0])

    G2 = nx.path_graph(2)
    pos2 = nx.spectral_layout(G2, store_pos_as="pos")
    for n in G2:
        assert "pos" in G2.nodes[n]
        assert np.array_equal(G2.nodes[n]["pos"], pos2[n])

    G1_shell = nx.path_graph(1)
    pos_shell = nx.shell_layout(G1_shell, store_pos_as="pos")
    assert "pos" in G1_shell.nodes[0]
    assert np.array_equal(G1_shell.nodes[0]["pos"], pos_shell[0])


def test_spectral_layout_large_edgeless_and_zero_weight():
    G_empty = nx.empty_graph(500)
    pos_empty = nx.spectral_layout(G_empty)
    assert len(pos_empty) == 500
    assert all(np.allclose(v, [0.0, 0.0]) for v in pos_empty.values())

    G_zero = nx.empty_graph(500)
    G_zero.add_edge(0, 1, weight=0.0)
    pos_zero = nx.spectral_layout(G_zero)
    assert len(pos_zero) == 500
    assert all(np.allclose(v, [0.0, 0.0]) for v in pos_zero.values())


def test_kamada_kawai_layout_zero_weight_edge():
    G = nx.Graph([(0, 1, {"weight": 0}), (1, 2, {"weight": 1}), (2, 3, {"weight": 1})])
    pos = nx.kamada_kawai_layout(G)
    assert all(np.all(np.isfinite(v)) for v in pos.values())
    d01 = np.linalg.norm(pos[0] - pos[1])
    d12 = np.linalg.norm(pos[1] - pos[2])
    assert d01 < 0.05 * d12

    G_coinc = nx.path_graph(3)
    pos_coinc = nx.kamada_kawai_layout(
        G_coinc, pos={0: (0.0, 0.0), 1: (0.0, 0.0), 2: (1.0, 0.0)}
    )
    assert all(np.all(np.isfinite(v)) for v in pos_coinc.values())


def test_shell_layout_empty_nlist():
    with pytest.raises(ValueError, match="nlist"):
        nx.shell_layout(nx.path_graph(3), nlist=[])
    with pytest.raises(ValueError, match="nlist"):
        nx.shell_layout(nx.path_graph(1), nlist=[])


@pytest.mark.parametrize("resolution", [0, -0.5])
def test_spiral_layout_equidistant_nonpositive_resolution(resolution):
    with pytest.raises(ValueError, match="resolution"):
        nx.spiral_layout(nx.path_graph(4), equidistant=True, resolution=resolution)
