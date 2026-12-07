"""Unit tests for layout functions."""

import itertools
import warnings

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


def test_forceatlas2_layout_node_size_anti_overlap():
    G = nx.path_graph(10)
    pos_none = nx.forceatlas2_layout(G, seed=42)
    pos_empty = nx.forceatlas2_layout(G, node_size={}, seed=42)
    assert all(np.array_equal(pos_none[n], pos_empty[n]) for n in G)

    # Anti-overlap separates overlapping nodes (radius 5 -> min distance >= 10)
    pos_sized = nx.forceatlas2_layout(
        G, node_size=dict.fromkeys(G, 5.0), max_iter=200, seed=42
    )
    arr = np.array([pos_sized[n] for n in G], dtype=float)
    dists = np.linalg.norm(arr[:, None] - arr[None], axis=-1)
    np.fill_diagonal(dists, np.inf)
    assert np.all(np.isfinite(arr))
    assert dists.min() >= 10.0

    # Zero sizes yield the exact same pairwise forces as node_size=None (0.1 speed cap)
    G4 = nx.path_graph(4)
    init4 = {0: [0.0, 0.0], 1: [1.5, 0.2], 2: [3.0, -0.1], 3: [4.2, 0.5]}
    for linlog in (False, True):
        p_none = nx.forceatlas2_layout(G4, pos=init4, max_iter=1, linlog=linlog)
        p_zero = nx.forceatlas2_layout(
            G4, pos=init4, max_iter=1, linlog=linlog, node_size=dict.fromkeys(G4, 0.0)
        )
        d_none = np.array([p_none[n] - init4[n] for n in G4])
        d_zero = np.array([p_zero[n] - init4[n] for n in G4])
        assert np.allclose(d_zero, 0.1 * d_none, atol=1e-14)

    # Overlapping pairs have zero attraction and push apart identically with or without edge
    init_ov = {0: [0.0, 0.0], 1: [1.0, 0.0]}
    masses = {0: 2.0, 1: 2.0}
    sizes = {0: 3.0, 1: 3.0}
    for linlog in (False, True):
        p_edge = nx.forceatlas2_layout(
            nx.path_graph(2),
            pos=init_ov,
            node_mass=masses,
            node_size=sizes,
            gravity=0.0,
            linlog=linlog,
            max_iter=1,
        )
        p_no_edge = nx.forceatlas2_layout(
            nx.empty_graph(2),
            pos=init_ov,
            node_mass=masses,
            node_size=sizes,
            gravity=0.0,
            linlog=linlog,
            max_iter=1,
        )
        assert np.allclose(p_edge[0], p_no_edge[0], atol=1e-14)
        assert np.allclose(p_edge[1], p_no_edge[1], atol=1e-14)
        assert p_edge[0][0] < 0.0 and p_edge[1][0] > 1.0

    # Constant anti-overlap repulsion magnitude for 0 < dist <= s_i + s_j (incl. touching)
    disps = []
    for d in (0.1, 1.0, 6.0):
        p_ov = nx.forceatlas2_layout(
            nx.path_graph(2),
            pos={0: [0.0, 0.0], 1: [d, 0.0]},
            node_mass={0: 1.0, 1: 1.0},
            node_size={0: 3.0, 1: 3.0},
            gravity=0.0,
            max_iter=1,
        )
        disps.append(p_ov[1][0] - d)
        assert np.isclose(p_ov[0][0], -(p_ov[1][0] - d), atol=1e-14)
    assert disps[0] > 0.0
    assert np.allclose(disps, disps[0], atol=1e-14)

    # Zero sizes converge to the same pairwise distance equilibrium as node_size=None
    p_none_eq = nx.forceatlas2_layout(G, max_iter=300, seed=42)
    p_zero_eq = nx.forceatlas2_layout(
        G, node_size=dict.fromkeys(G, 0.0), max_iter=300, seed=42
    )
    a_none = np.array([p_none_eq[n] for n in G], dtype=float)
    a_zero = np.array([p_zero_eq[n] for n in G], dtype=float)
    d_none_eq = np.linalg.norm(a_none[:, None] - a_none[None], axis=-1)
    d_zero_eq = np.linalg.norm(a_zero[:, None] - a_zero[None], axis=-1)
    assert np.allclose(d_zero_eq, d_none_eq, atol=1e-4)


@pytest.mark.parametrize(
    "graph_factory",
    [
        lambda: nx.complete_graph(5),
        nx.karate_club_graph,
        lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 2)]),
        lambda: nx.Graph([(0, 1), (2, 3), (4, 5)]),
        lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
        lambda: nx.MultiGraph([(0, 1), (0, 1), (1, 2)]),
        lambda: nx.MultiDiGraph([(0, 1), (0, 1), (1, 0)]),
        lambda: nx.path_graph(6).subgraph([0, 1, 2, 4, 5]),
    ],
)
@pytest.mark.parametrize("linlog", [False, True])
@pytest.mark.parametrize("distributed_action", [False, True])
def test_forceatlas2_layout_node_size_graph_variants(
    graph_factory, linlog, distributed_action
):
    G = graph_factory()
    pos = nx.forceatlas2_layout(
        G,
        node_size=dict.fromkeys(G, 2.0),
        linlog=linlog,
        distributed_action=distributed_action,
        dim=3,
        max_iter=20,
        seed=7,
    )
    assert set(pos) == set(G)
    assert all(v.shape == (3,) and np.all(np.isfinite(v)) for v in pos.values())


@pytest.mark.parametrize("linlog", [False, True])
def test_forceatlas2_layout_coincident_and_touching_with_node_size(linlog):
    G = nx.path_graph(3)
    pos = nx.forceatlas2_layout(
        G,
        pos={0: [1.0, 1.0], 1: [1.0, 1.0], 2: [2.0, 1.0]},
        node_size={0: 3.0, 1: 3.0, 2: 3.0},
        linlog=linlog,
        max_iter=20,
    )
    assert all(np.all(np.isfinite(v)) for v in pos.values())

    pos_all_same = nx.forceatlas2_layout(
        nx.path_graph(2),
        pos={0: [1.0, 1.0], 1: [1.0, 1.0]},
        node_size={0: 3.0, 1: 3.0},
        linlog=linlog,
        max_iter=20,
    )
    assert all(np.all(np.isfinite(v)) for v in pos_all_same.values())


@pytest.mark.parametrize("gravity", [0.0, 1.0])
@pytest.mark.parametrize("use_size", [False, True])
def test_forceatlas2_layout_translation_invariance(gravity, use_size):
    G = nx.path_graph(5)
    shift = np.array([1e4, 1e4])
    init = {i: np.array([float(i), 0.1 * (i % 2)]) for i in G}
    init_shifted = {i: v + shift for i, v in init.items()}
    node_size = dict.fromkeys(G, 1.5) if use_size else None

    r1 = nx.forceatlas2_layout(G, pos=init, gravity=gravity, node_size=node_size)
    r2 = nx.forceatlas2_layout(
        G, pos=init_shifted, gravity=gravity, node_size=node_size
    )
    for n in G:
        assert np.allclose(r2[n] - shift, r1[n], atol=1e-5)


@pytest.mark.parametrize("bad_mass", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_forceatlas2_layout_invalid_node_mass(bad_mass):
    G = nx.path_graph(3)
    with pytest.raises(ValueError, match="node_mass"):
        nx.forceatlas2_layout(G, node_mass={0: bad_mass})


@pytest.mark.parametrize("bad_size", [-0.1, -5.0, np.nan, np.inf, -np.inf])
def test_forceatlas2_layout_invalid_node_size(bad_size):
    G = nx.path_graph(3)
    with pytest.raises(ValueError, match="node_size"):
        nx.forceatlas2_layout(G, node_size={0: bad_size})


@pytest.mark.parametrize(
    "G",
    [
        nx.Graph(),
        nx.empty_graph(3),
        nx.Graph([(0, 1), (2, 3)]),
        nx.Graph([(0, 1), (2, 3), (4, 5)]).subgraph([0, 1, 2, 3]),
        nx.DiGraph([(0, 1), (2, 3)]),
        nx.MultiGraph([(0, 1), (0, 1), (2, 3)]),
        nx.MultiDiGraph([(0, 1), (0, 1), (2, 3)]),
    ],
)
def test_bipartite_layout_disconnected_and_graph_types(G):
    pos = nx.bipartite_layout(G)
    assert set(pos) == set(G)
    assert all(np.all(np.isfinite(v)) for v in pos.values())
    for u, v in G.edges():
        assert pos[u][0] != pos[v][0]


def test_bipartite_layout_connected_matches_sets_and_rejects_nonbipartite():
    # Directed graph where sink precedes source in node order
    DG = nx.DiGraph()
    DG.add_nodes_from([1, 0, 3, 2])
    DG.add_edges_from([(0, 1), (2, 3)])
    dpos = nx.bipartite_layout(DG)
    assert dpos[0][0] != dpos[1][0] and dpos[2][0] != dpos[3][0]

    for G in [
        nx.path_graph(5),
        nx.complete_bipartite_graph(3, 4),
        nx.cycle_graph(6),
        nx.DiGraph([(1, 0), (1, 2), (3, 2)]),
        nx.MultiGraph([(0, 1), (0, 1), (1, 2)]),
    ]:
        top, _ = nx.bipartite.sets(G)
        p_default = nx.bipartite_layout(G)
        p_explicit = nx.bipartite_layout(G, nodes=top)
        assert list(p_default) == list(p_explicit)
        assert all(np.array_equal(p_default[n], p_explicit[n]) for n in G)

    for non_bip in [
        nx.Graph([(0, 0)]),
        nx.Graph([(0, 1), (2, 2)]),
        nx.Graph([(0, 1), (2, 3), (3, 4), (4, 2)]),
        nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
    ]:
        with pytest.raises(nx.NetworkXError, match="Graph is not bipartite"):
            nx.bipartite_layout(non_bip)


@pytest.mark.parametrize(
    "bad_subset_key",
    [
        {0: [0], 1: [0]},  # duplicate across layers, missing node 1
        {0: [0, 0]},  # duplicate within a layer, missing node 1
        {0: [99], 1: [100]},  # all foreign nodes
        {0: [0], 1: [99]},  # foreign node replacing valid node
        {0: [0]},  # missing node
        {0: [0, 1], 1: [99]},  # extra foreign node
        {0: [0, 1], 1: [0]},  # extra duplicate node
    ],
)
def test_multipartite_layout_invalid_subset_key_dict(bad_subset_key):
    G = nx.path_graph(2)
    with pytest.raises(nx.NetworkXError, match="all nodes must be in one subset"):
        nx.multipartite_layout(G, subset_key=bad_subset_key)


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph])
def test_multipartite_layout_valid_subset_key_variants(cls):
    G = cls([(0, 1), (1, 2)])
    # Single-pass generator values are not exhausted twice
    gen_layers = {0: (x for x in [0]), 1: (x for x in [1, 2])}
    pos = nx.multipartite_layout(G, subset_key=gen_layers)
    assert set(pos) == {0, 1, 2}
    assert pos[1][0] == pos[2][0] and pos[0][0] != pos[1][0]

    # Empty layer alongside valid partition; caller dict is not mutated
    layers = {0: [], 1: (0,), 2: [1, 2]}
    snapshot = dict(layers)
    pos_empty_layer = nx.multipartite_layout(G, subset_key=layers)
    assert set(pos_empty_layer) == {0, 1, 2}
    assert layers == snapshot

    # Subgraph view validation rejects nodes from parent graph not in view
    view = G.subgraph([0, 1])
    with pytest.raises(nx.NetworkXError, match="all nodes must be in one subset"):
        nx.multipartite_layout(view, subset_key={0: [0], 1: [2]})
    assert set(nx.multipartite_layout(view, subset_key={0: [0], 1: [1]})) == {0, 1}


def test_forceatlas2_layout_large_node_size_no_speed_cancellation():
    def min_pair_dist(pos):
        arr = np.array(list(pos.values()), dtype=float)
        assert np.all(np.isfinite(arr))
        dists = np.linalg.norm(arr[:, None] - arr[None], axis=-1)
        np.fill_diagonal(dists, np.inf)
        return dists.min()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        G_path = nx.path_graph(4)
        pos_path = {i: [float(i), 0.0] for i in G_path}
        p_path = nx.forceatlas2_layout(
            G_path,
            pos=pos_path,
            node_size=dict.fromkeys(G_path, 1500.0),
            max_iter=1000,
        )
        assert min_pair_dist(p_path) >= 3000.0

        G_grid = nx.grid_2d_graph(2, 2)
        pos_grid = {n: [float(n[0]), float(n[1])] for n in G_grid}
        p_grid = nx.forceatlas2_layout(
            G_grid,
            pos=pos_grid,
            node_size=dict.fromkeys(G_grid, 1500.0),
            max_iter=1000,
        )
        assert min_pair_dist(p_grid) >= 3000.0

        p_pair_big = nx.forceatlas2_layout(
            nx.path_graph(2),
            pos={0: [0.0, 0.0], 1: [1.0, 0.0]},
            node_size={0: 5000.0, 1: 5000.0},
            max_iter=1000,
        )
        assert min_pair_dist(p_pair_big) >= 10000.0

        p_pair_eq = nx.forceatlas2_layout(
            nx.path_graph(2),
            pos={0: [0.0, 0.0], 1: [1.0, 0.0]},
            node_size={0: 1050.0, 1: 1050.0},
            max_iter=2000,
        )
        assert min_pair_dist(p_pair_eq) == pytest.approx(2102.0, rel=1e-3)


def test_forceatlas2_layout_sustained_zero_swing_no_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pos = nx.forceatlas2_layout(
            nx.empty_graph(2),
            pos={0: [-50000.0, 0.0], 1: [50000.0, 0.0]},
            node_size={0: 1.0, 1: 1.0},
            scaling_ratio=0.0,
            gravity=1.0,
            max_iter=2000,
        )
    assert all(np.all(np.isfinite(v)) for v in pos.values())


def _assert_orthogonal_full_rank(pos_dict, nodes, expected_rank, dim):
    arr = np.array([pos_dict[n] for n in nodes], dtype=float)
    assert arr.shape == (len(nodes), dim)
    assert np.all(np.isfinite(arr))
    assert np.allclose(arr.mean(axis=0), 0.0, atol=1e-12)
    assert np.linalg.matrix_rank(arr, tol=1e-9) == expected_rank
    for i in range(expected_rank):
        for j in range(i + 1, expected_rank):
            cos = abs(
                np.dot(arr[:, i], arr[:, j])
                / (np.linalg.norm(arr[:, i]) * np.linalg.norm(arr[:, j]))
            )
            assert cos < 1e-10


def test_spectral_layout_symmetric_rank_and_orthogonality():
    # Repeated Laplacian eigenvalues previously collapsed rank or gave skewed axes
    # under non-symmetric np.linalg.eig.
    for G, dim in [
        (nx.cycle_graph(77), 2),
        (nx.cycle_graph(77, create_using=nx.DiGraph), 2),
        (nx.complete_graph(12), 3),
        (nx.petersen_graph(), 2),
    ]:
        pos = nx.spectral_layout(G, dim=dim)
        _assert_orthogonal_full_rank(pos, G, expected_rank=dim, dim=dim)

    for n in range(4, 40):
        pos = nx.spectral_layout(nx.cycle_graph(n))
        _assert_orthogonal_full_rank(pos, range(n), expected_rank=2, dim=2)

    # Disconnected cliques: 3 zero eigenvalues -> 2 orthogonal component axes.
    k3x4 = nx.disjoint_union_all([nx.complete_graph(4)] * 3)
    pos_k3x4 = nx.spectral_layout(k3x4)
    _assert_orthogonal_full_rank(pos_k3x4, k3x4, expected_rank=2, dim=2)
    for c in range(3):
        pts = np.array([pos_k3x4[4 * c + i] for i in range(4)])
        assert np.allclose(pts, pts[0], atol=1e-12)


@pytest.mark.parametrize("base_weight", [1e-12, 1.0, 100.0, 1e12])
def test_spectral_layout_sparse_weighted_path_convergence(base_weight):
    G = nx.path_graph(500)
    for u, v in G.edges():
        G[u][v]["weight"] = base_weight if u < 250 else 100.0 * base_weight
    pos = nx.spectral_layout(G)
    _assert_orthogonal_full_rank(pos, G, expected_rank=2, dim=2)


def test_spectral_layout_sparse_cancelling_and_structured_graphs():
    mg_all_cancel = nx.MultiGraph()
    mg_all_cancel.add_nodes_from(range(500))
    for i in range(499):
        mg_all_cancel.add_edge(i, i + 1, weight=2.5)
        mg_all_cancel.add_edge(i, i + 1, weight=-2.5)
    pos_cancel = nx.spectral_layout(mg_all_cancel)
    assert len(pos_cancel) == 500
    assert all(np.allclose(v, [0.0, 0.0]) for v in pos_cancel.values())

    mg_part_cancel = nx.MultiGraph()
    mg_part_cancel.add_nodes_from(range(500))
    for i in range(499):
        mg_part_cancel.add_edge(i, i + 1, weight=1.0)
    mg_part_cancel.add_edge(0, 1, weight=-1.0)
    _assert_orthogonal_full_rank(
        nx.spectral_layout(mg_part_cancel), mg_part_cancel, expected_rank=2, dim=2
    )

    for G in (nx.grid_2d_graph(25, 20), nx.complete_graph(500)):
        _assert_orthogonal_full_rank(nx.spectral_layout(G), G, expected_rank=2, dim=2)

    # Direct _sparse_spectral boundary cases: k >= nnodes and dense ndarray input.
    a4 = nx.to_scipy_sparse_array(nx.path_graph(4), dtype="d")
    assert nx.drawing.layout._sparse_spectral(a4, dim=2).shape == (4, 2)
    assert nx.drawing.layout._sparse_spectral(a4, dim=3).shape == (4, 3)
    assert nx.drawing.layout._sparse_spectral(a4, dim=5).shape == (4, 3)
    a6_dense = nx.to_numpy_array(nx.path_graph(6))
    assert nx.drawing.layout._sparse_spectral(a6_dense, dim=2).shape == (6, 2)


def test_spectral_layout_negative_weights_and_constant_mode_exclusion():
    mg_neg = nx.MultiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 1, {"weight": -2}),
            (1, 2, {"weight": 2}),
            (2, 3, {"weight": 1}),
        ]
    )
    dg_neg = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (1, 0, {"weight": -2}),
            (1, 2, {"weight": 2}),
            (2, 3, {"weight": 1}),
        ]
    )
    mdg_neg = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 1, {"weight": -3}),
            (1, 0, {"weight": 1}),
            (1, 2, {"weight": 2}),
            (2, 3, {"weight": 1}),
        ]
    )
    for G in (mg_neg, dg_neg, mdg_neg):
        _assert_orthogonal_full_rank(nx.spectral_layout(G), G, expected_rank=2, dim=2)

    p5_2neg = nx.path_graph(5)
    p5_2neg[0][1]["weight"] = -2.0
    p5_2neg[3][4]["weight"] = -1.5
    for dim in (2, 3):
        _assert_orthogonal_full_rank(
            nx.spectral_layout(p5_2neg, dim=dim), p5_2neg, expected_rank=dim, dim=dim
        )

    k4_neg = nx.complete_graph(4)
    for u, v in k4_neg.edges():
        k4_neg[u][v]["weight"] = -1.0
    for dim, exp_rank in ((2, 2), (3, 3), (4, 3)):
        _assert_orthogonal_full_rank(
            nx.spectral_layout(k4_neg, dim=dim), k4_neg, expected_rank=exp_rank, dim=dim
        )

    # Multiple zero eigenvalues alongside a negative eigenvalue.
    k2_neg_k3 = nx.disjoint_union(nx.path_graph(2), nx.complete_graph(3))
    k2_neg_k3[0][1]["weight"] = -1.0
    for dim in (2, 3):
        _assert_orthogonal_full_rank(
            nx.spectral_layout(k2_neg_k3, dim=dim),
            k2_neg_k3,
            expected_rank=dim,
            dim=dim,
        )

    # Sparse 500-node disconnected graph with negative edge and repeated zero mode.
    k2_neg = nx.path_graph(2)
    k2_neg[0][1]["weight"] = -1.0
    disc_500 = nx.disjoint_union_all(
        [k2_neg, nx.path_graph(100), nx.path_graph(100), nx.path_graph(298)]
    )
    _assert_orthogonal_full_rank(
        nx.spectral_layout(disc_500), disc_500, expected_rank=2, dim=2
    )


def test_spectral_layout_dense_sparse_consistency_at_500():
    # PSD weighted path at n=500.
    p500 = nx.path_graph(500)
    for u, v in p500.edges():
        p500[u][v]["weight"] = 1.0 if u < 250 else 100.0
    dense_p = nx.drawing.layout._spectral(nx.to_numpy_array(p500), dim=2)
    sparse_p = nx.drawing.layout._sparse_spectral(
        nx.to_scipy_sparse_array(p500, dtype="d"), dim=2
    )
    assert np.allclose(dense_p, sparse_p, atol=1e-6)

    # Indefinite weighted path at n=500: smallest algebraic ordering agrees.
    p500[0][1]["weight"] = -1.0
    dense_pn = nx.drawing.layout._spectral(nx.to_numpy_array(p500), dim=2)
    sparse_pn = nx.drawing.layout._sparse_spectral(
        nx.to_scipy_sparse_array(p500, dtype="d"), dim=2
    )
    assert np.allclose(dense_pn, sparse_pn, atol=1e-6)

    # Indefinite K_499 + pendant(-0.5) at n=500.
    k499_pend = nx.complete_graph(499)
    k499_pend.add_edge(498, 499, weight=-0.5)
    pos_kp = nx.spectral_layout(k499_pend)
    _assert_orthogonal_full_rank(pos_kp, k499_pend, expected_rank=2, dim=2)
    a_dense = nx.to_numpy_array(k499_pend)
    a_sparse = nx.to_scipy_sparse_array(k499_pend, dtype="d")
    dense_kp = nx.drawing.layout._spectral(a_dense, dim=2)
    sparse_kp = nx.drawing.layout._sparse_spectral(a_sparse, dim=2)
    lap = np.diag(a_dense.sum(axis=1)) - a_dense
    rq_dense = [float(dense_kp[:, i] @ lap @ dense_kp[:, i]) for i in range(2)]
    rq_sparse = [float(sparse_kp[:, i] @ lap @ sparse_kp[:, i]) for i in range(2)]
    assert np.allclose(rq_dense, rq_sparse, atol=1e-7)
    assert np.allclose(dense_kp, sparse_kp, atol=1e-7)


def test_spectral_layout_self_loops_and_zero_weights():
    base = nx.path_graph(4)
    with_loops = nx.path_graph(4)
    with_loops.add_edge(0, 0, weight=1e20)
    with_loops.add_edge(2, 2, weight=-1e20)
    pos_base = nx.spectral_layout(base)
    pos_loops = nx.spectral_layout(with_loops)
    for n in base:
        assert np.allclose(pos_loops[n], pos_base[n], atol=1e-14)

    loops_only = nx.Graph(
        [(0, 0, {"weight": 5.0}), (1, 1, {"weight": -3.0}), (2, 2, {"weight": 1.0})]
    )
    pos_lo = nx.spectral_layout(loops_only)
    assert all(np.allclose(v, [0.0, 0.0]) for v in pos_lo.values())

    p500_neg_loop = nx.path_graph(500)
    p500_neg_loop.add_edge(0, 0, weight=-1e20)
    _assert_orthogonal_full_rank(
        nx.spectral_layout(p500_neg_loop), p500_neg_loop, expected_rank=2, dim=2
    )

    all_zero_small = nx.Graph(
        [(0, 1, {"weight": 0.0}), (1, 2, {"weight": 0.0}), (2, 3, {"weight": 0.0})]
    )
    pos_az = nx.spectral_layout(all_zero_small)
    assert all(np.allclose(v, [0.0, 0.0]) for v in pos_az.values())

    mixed_zero = nx.Graph(
        [(0, 1, {"weight": 1.0}), (1, 2, {"weight": 0.0}), (2, 3, {"weight": 1.0})]
    )
    _assert_orthogonal_full_rank(
        nx.spectral_layout(mixed_zero), mixed_zero, expected_rank=2, dim=2
    )


def test_spectral_layout_extreme_finite_weights_no_overflow():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for G_base, w, atol in [
            (nx.path_graph(6), 1e308, 1e-14),
            (nx.path_graph(6), 5e-324, 1e-14),
            (nx.complete_graph(50), 1e307, 1e-14),
            (nx.path_graph(500), 1e308, 1e-10),
            (nx.path_graph(500), 5e-324, 1e-10),
        ]:
            G_scaled = G_base.copy()
            for u, v in G_scaled.edges():
                G_scaled[u][v]["weight"] = w
            pos_base = nx.spectral_layout(G_base)
            pos_scaled = nx.spectral_layout(G_scaled)
            for n in G_base:
                assert np.all(np.isfinite(pos_scaled[n]))
                assert np.allclose(pos_scaled[n], pos_base[n], atol=atol)

        # Complete graph at n=500 (repeated eigenvalue 500 -> exact eigenspace check).
        k500 = nx.complete_graph(500)
        for u, v in k500.edges():
            k500[u][v]["weight"] = 1e306
        pos_k500 = nx.spectral_layout(k500)
        _assert_orthogonal_full_rank(pos_k500, k500, expected_rank=2, dim=2)

        # Directed reciprocal 1e308 weights (dense and sparse) do not overflow on A + A.T.
        for n, atol in ((6, 1e-14), (500, 1e-10)):
            dg_base = nx.path_graph(n).to_directed()
            dg_big = dg_base.copy()
            for u, v in dg_big.edges():
                dg_big[u][v]["weight"] = 1e308
            pos_db = nx.spectral_layout(dg_base)
            pos_d = nx.spectral_layout(dg_big)
            for node in dg_base:
                assert np.all(np.isfinite(pos_d[node]))
                assert np.allclose(pos_d[node], pos_db[node], atol=atol)

        # Directed graph with 1e308 self-loop preserves subnormal 5e-324 off-diagonal edges.
        for n, atol in ((6, 1e-14), (500, 1e-10)):
            dg_sub_base = nx.path_graph(n, create_using=nx.DiGraph)
            dg_sub = dg_sub_base.copy()
            for u, v in dg_sub.edges():
                dg_sub[u][v]["weight"] = 5e-324
            dg_sub.add_edge(0, 0, weight=1e308)
            pos_sb = nx.spectral_layout(dg_sub_base)
            pos_s = nx.spectral_layout(dg_sub)
            for node in dg_sub_base:
                assert np.allclose(pos_s[node], pos_sb[node], atol=atol)


@pytest.mark.parametrize("bad_weight", [np.nan, np.inf, -np.inf])
def test_spectral_layout_nonfinite_weights(bad_weight, monkeypatch):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Off-diagonal non-finite weight raises LinAlgError on dense path.
        p6 = nx.path_graph(6)
        p6[0][1]["weight"] = bad_weight
        with pytest.raises(np.linalg.LinAlgError):
            nx.spectral_layout(p6)

        # Non-finite self-loops are ignored cleanly on both dense and sparse paths.
        p6_loop = nx.path_graph(6)
        pos_p6 = nx.spectral_layout(p6_loop)
        p6_loop.add_edge(0, 0, weight=bad_weight)
        pos_p6_loop = nx.spectral_layout(p6_loop)
        for n in p6_loop:
            assert np.allclose(pos_p6_loop[n], pos_p6[n], atol=1e-14)

        p500_loop = nx.path_graph(500)
        p500_loop.add_edge(0, 0, weight=bad_weight)
        _assert_orthogonal_full_rank(
            nx.spectral_layout(p500_loop), p500_loop, expected_rank=2, dim=2
        )

        # Off-diagonal non-finite weight on sparse path raises immediately without
        # falling back to nx.to_numpy_array.
        pytest.importorskip("scipy")

        def _forbid_dense(*args, **kwargs):
            raise AssertionError("to_numpy_array must not be called on LinAlgError")

        monkeypatch.setattr(nx, "to_numpy_array", _forbid_dense)
        p500 = nx.path_graph(500)
        p500[0][1]["weight"] = bad_weight
        with pytest.raises(np.linalg.LinAlgError):
            nx.spectral_layout(p500)

        # Direct _sparse_spectral dense ndarray input also rejects non-finite edges.
        a_bad = np.array(
            [[0.0, bad_weight, 0.0], [bad_weight, 0.0, 1.0], [0.0, 1.0, 0.0]]
        )
        with pytest.raises(np.linalg.LinAlgError):
            nx.drawing.layout._sparse_spectral(a_bad, dim=2)


def test_spectral_layout_cancelling_inf_parallel_and_directed_edges():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        mg = nx.MultiGraph(
            [
                (0, 1, {"weight": np.inf}),
                (0, 1, {"weight": -np.inf}),
                (1, 2, {"weight": 1.0}),
                (2, 3, {"weight": 1.0}),
            ]
        )
        with pytest.raises(np.linalg.LinAlgError):
            nx.spectral_layout(mg)

        dg = nx.DiGraph(
            [
                (0, 1, {"weight": np.inf}),
                (1, 0, {"weight": -np.inf}),
                (1, 2, {"weight": 1.0}),
                (2, 3, {"weight": 1.0}),
            ]
        )
        with pytest.raises(np.linalg.LinAlgError):
            nx.spectral_layout(dg)


def test_spectral_layout_sparse_prefers_unshifted_sa_before_shift_invert(monkeypatch):
    sp = pytest.importorskip("scipy")
    calls = []
    real_eigsh = sp.sparse.linalg.eigsh

    def _spy_eigsh(*args, **kwargs):
        calls.append((kwargs.get("which"), kwargs.get("sigma")))
        return real_eigsh(*args, **kwargs)

    monkeypatch.setattr(sp.sparse.linalg, "eigsh", _spy_eigsh)

    for G in (nx.erdos_renyi_graph(600, 0.02, seed=42), nx.complete_graph(500)):
        calls.clear()
        pos = nx.spectral_layout(G)
        _assert_orthogonal_full_rank(pos, G, expected_rank=2, dim=2)
        assert calls == [("SA", None)]

    p500 = nx.path_graph(500)
    for u, v in p500.edges():
        p500[u][v]["weight"] = 1.0 if u < 250 else 100.0
    calls.clear()
    pos_p500 = nx.spectral_layout(p500)
    _assert_orthogonal_full_rank(pos_p500, p500, expected_rank=2, dim=2)
    assert calls[0] == ("SA", None)
    assert len(calls) >= 2
    assert calls[1][0] == "LM" and calls[1][1] is not None
