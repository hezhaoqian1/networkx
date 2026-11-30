import pickle

import pytest

import networkx as nx


class TestAtlasView:
    # node->data
    def setup_method(self):
        self.d = {0: {"color": "blue", "weight": 1.2}, 1: {}, 2: {"color": 1}}
        self.av = nx.classes.coreviews.AtlasView(self.d)

    def test_pickle(self):
        view = self.av
        pview = pickle.loads(pickle.dumps(view, -1))
        assert view == pview
        assert view.__slots__ == pview.__slots__
        pview = pickle.loads(pickle.dumps(view))
        assert view == pview
        assert view.__slots__ == pview.__slots__

    def test_len(self):
        assert len(self.av) == len(self.d)

    def test_iter(self):
        assert list(self.av) == list(self.d)

    def test_getitem(self):
        assert self.av[1] is self.d[1]
        assert self.av[2]["color"] == 1
        pytest.raises(KeyError, self.av.__getitem__, 3)

    def test_copy(self):
        avcopy = self.av.copy()
        assert avcopy[0] == self.av[0]
        assert avcopy == self.av
        assert avcopy[0] is not self.av[0]
        assert avcopy is not self.av
        avcopy[5] = {}
        assert avcopy != self.av

        avcopy[0]["ht"] = 4
        assert avcopy[0] != self.av[0]
        self.av[0]["ht"] = 4
        assert avcopy[0] == self.av[0]
        del self.av[0]["ht"]

        assert not hasattr(self.av, "__setitem__")

    def test_items(self):
        assert sorted(self.av.items()) == sorted(self.d.items())

    def test_str(self):
        out = str(self.d)
        assert str(self.av) == out

    def test_repr(self):
        out = "AtlasView(" + str(self.d) + ")"
        assert repr(self.av) == out


class TestAdjacencyView:
    # node->nbr->data
    def setup_method(self):
        dd = {"color": "blue", "weight": 1.2}
        self.nd = {0: dd, 1: {}, 2: {"color": 1}}
        self.adj = {3: self.nd, 0: {3: dd}, 1: {}, 2: {3: {"color": 1}}}
        self.adjview = nx.classes.coreviews.AdjacencyView(self.adj)

    def test_pickle(self):
        view = self.adjview
        pview = pickle.loads(pickle.dumps(view, -1))
        assert view == pview
        assert view.__slots__ == pview.__slots__

    def test_len(self):
        assert len(self.adjview) == len(self.adj)

    def test_iter(self):
        assert list(self.adjview) == list(self.adj)

    def test_getitem(self):
        assert self.adjview[1] is not self.adj[1]
        assert self.adjview[3][0] is self.adjview[0][3]
        assert self.adjview[2][3]["color"] == 1
        pytest.raises(KeyError, self.adjview.__getitem__, 4)

    def test_copy(self):
        avcopy = self.adjview.copy()
        assert avcopy[0] == self.adjview[0]
        assert avcopy[0] is not self.adjview[0]

        avcopy[2][3]["ht"] = 4
        assert avcopy[2] != self.adjview[2]
        self.adjview[2][3]["ht"] = 4
        assert avcopy[2] == self.adjview[2]
        del self.adjview[2][3]["ht"]

        assert not hasattr(self.adjview, "__setitem__")

    def test_items(self):
        view_items = sorted((n, dict(d)) for n, d in self.adjview.items())
        assert view_items == sorted(self.adj.items())

    def test_str(self):
        out = str(dict(self.adj))
        assert str(self.adjview) == out

    def test_repr(self):
        out = self.adjview.__class__.__name__ + "(" + str(self.adj) + ")"
        assert repr(self.adjview) == out


class TestMultiAdjacencyView(TestAdjacencyView):
    # node->nbr->key->data
    def setup_method(self):
        dd = {"color": "blue", "weight": 1.2}
        self.kd = {0: dd, 1: {}, 2: {"color": 1}}
        self.nd = {3: self.kd, 0: {3: dd}, 1: {0: {}}, 2: {3: {"color": 1}}}
        self.adj = {3: self.nd, 0: {3: {3: dd}}, 1: {}, 2: {3: {8: {}}}}
        self.adjview = nx.classes.coreviews.MultiAdjacencyView(self.adj)

    def test_getitem(self):
        assert self.adjview[1] is not self.adj[1]
        assert self.adjview[3][0][3] is self.adjview[0][3][3]
        assert self.adjview[3][2][3]["color"] == 1
        pytest.raises(KeyError, self.adjview.__getitem__, 4)

    def test_copy(self):
        avcopy = self.adjview.copy()
        assert avcopy[0] == self.adjview[0]
        assert avcopy[0] is not self.adjview[0]

        avcopy[2][3][8]["ht"] = 4
        assert avcopy[2] != self.adjview[2]
        self.adjview[2][3][8]["ht"] = 4
        assert avcopy[2] == self.adjview[2]
        del self.adjview[2][3][8]["ht"]

        assert not hasattr(self.adjview, "__setitem__")


class TestUnionAtlas:
    # node->data
    def setup_method(self):
        self.s = {0: {"color": "blue", "weight": 1.2}, 1: {}, 2: {"color": 1}}
        self.p = {3: {"color": "blue", "weight": 1.2}, 4: {}, 2: {"watch": 2}}
        self.av = nx.classes.coreviews.UnionAtlas(self.s, self.p)

    def test_pickle(self):
        view = self.av
        pview = pickle.loads(pickle.dumps(view, -1))
        assert view == pview
        assert view.__slots__ == pview.__slots__

    def test_len(self):
        assert len(self.av) == len(self.s.keys() | self.p.keys()) == 5

    def test_iter(self):
        assert set(self.av) == set(self.s) | set(self.p)

    def test_getitem(self):
        assert self.av[0] is self.s[0]
        assert self.av[4] is self.p[4]
        assert self.av[2]["color"] == 1
        pytest.raises(KeyError, self.av[2].__getitem__, "watch")
        pytest.raises(KeyError, self.av.__getitem__, 8)

    def test_copy(self):
        avcopy = self.av.copy()
        assert avcopy[0] == self.av[0]
        assert avcopy[0] is not self.av[0]
        assert avcopy is not self.av
        avcopy[5] = {}
        assert avcopy != self.av

        avcopy[0]["ht"] = 4
        assert avcopy[0] != self.av[0]
        self.av[0]["ht"] = 4
        assert avcopy[0] == self.av[0]
        del self.av[0]["ht"]

        assert not hasattr(self.av, "__setitem__")

    def test_items(self):
        expected = dict(self.p.items())
        expected.update(self.s)
        assert sorted(self.av.items()) == sorted(expected.items())

    def test_str(self):
        out = str(dict(self.av))
        assert str(self.av) == out

    def test_repr(self):
        out = f"{self.av.__class__.__name__}({self.s}, {self.p})"
        assert repr(self.av) == out


class TestUnionAdjacency:
    # node->nbr->data
    def setup_method(self):
        dd = {"color": "blue", "weight": 1.2}
        self.nd = {0: dd, 1: {}, 2: {"color": 1}}
        self.s = {3: self.nd, 0: {}, 1: {}, 2: {3: {"color": 1}}}
        self.p = {3: {}, 0: {3: dd}, 1: {0: {}}, 2: {1: {"color": 1}}}
        self.adjview = nx.classes.coreviews.UnionAdjacency(self.s, self.p)

    def test_pickle(self):
        view = self.adjview
        pview = pickle.loads(pickle.dumps(view, -1))
        assert view == pview
        assert view.__slots__ == pview.__slots__

    def test_len(self):
        assert len(self.adjview) == len(self.s)

    def test_iter(self):
        assert sorted(self.adjview) == sorted(self.s)

    def test_getitem(self):
        assert self.adjview[1] is not self.s[1]
        assert self.adjview[3][0] is self.adjview[0][3]
        assert self.adjview[2][3]["color"] == 1
        pytest.raises(KeyError, self.adjview.__getitem__, 4)

    def test_copy(self):
        avcopy = self.adjview.copy()
        assert avcopy[0] == self.adjview[0]
        assert avcopy[0] is not self.adjview[0]

        avcopy[2][3]["ht"] = 4
        assert avcopy[2] != self.adjview[2]
        self.adjview[2][3]["ht"] = 4
        assert avcopy[2] == self.adjview[2]
        del self.adjview[2][3]["ht"]

        assert not hasattr(self.adjview, "__setitem__")

    def test_str(self):
        out = str(dict(self.adjview))
        assert str(self.adjview) == out

    def test_repr(self):
        clsname = self.adjview.__class__.__name__
        out = f"{clsname}({self.s}, {self.p})"
        assert repr(self.adjview) == out


class TestUnionMultiInner(TestUnionAdjacency):
    # nbr->key->data
    def setup_method(self):
        dd = {"color": "blue", "weight": 1.2}
        self.kd = {7: {}, "ekey": {}, 9: {"color": 1}}
        self.s = {3: self.kd, 0: {7: dd}, 1: {}, 2: {"key": {"color": 1}}}
        self.p = {3: {}, 0: {3: dd}, 1: {}, 2: {1: {"span": 2}}}
        self.adjview = nx.classes.coreviews.UnionMultiInner(self.s, self.p)

    def test_len(self):
        assert len(self.adjview) == len(self.s.keys() | self.p.keys()) == 4

    def test_getitem(self):
        assert self.adjview[1] is not self.s[1]
        assert self.adjview[0][7] is self.adjview[0][3]
        assert self.adjview[2]["key"]["color"] == 1
        assert self.adjview[2][1]["span"] == 2
        pytest.raises(KeyError, self.adjview.__getitem__, 4)
        pytest.raises(KeyError, self.adjview[1].__getitem__, "key")

    def test_copy(self):
        avcopy = self.adjview.copy()
        assert avcopy[0] == self.adjview[0]
        assert avcopy[0] is not self.adjview[0]

        avcopy[2][1]["width"] = 8
        assert avcopy[2] != self.adjview[2]
        self.adjview[2][1]["width"] = 8
        assert avcopy[2] == self.adjview[2]
        del self.adjview[2][1]["width"]

        assert not hasattr(self.adjview, "__setitem__")
        assert hasattr(avcopy, "__setitem__")


class TestUnionMultiAdjacency(TestUnionAdjacency):
    # node->nbr->key->data
    def setup_method(self):
        dd = {"color": "blue", "weight": 1.2}
        self.kd = {7: {}, 8: {}, 9: {"color": 1}}
        self.nd = {3: self.kd, 0: {9: dd}, 1: {8: {}}, 2: {9: {"color": 1}}}
        self.s = {3: self.nd, 0: {3: {7: dd}}, 1: {}, 2: {3: {8: {}}}}
        self.p = {3: {}, 0: {3: {9: dd}}, 1: {}, 2: {1: {8: {}}}}
        self.adjview = nx.classes.coreviews.UnionMultiAdjacency(self.s, self.p)

    def test_getitem(self):
        assert self.adjview[1] is not self.s[1]
        assert self.adjview[3][0][9] is self.adjview[0][3][9]
        assert self.adjview[3][2][9]["color"] == 1
        pytest.raises(KeyError, self.adjview.__getitem__, 4)

    def test_copy(self):
        avcopy = self.adjview.copy()
        assert avcopy[0] == self.adjview[0]
        assert avcopy[0] is not self.adjview[0]

        avcopy[2][3][8]["ht"] = 4
        assert avcopy[2] != self.adjview[2]
        self.adjview[2][3][8]["ht"] = 4
        assert avcopy[2] == self.adjview[2]
        del self.adjview[2][3][8]["ht"]

        assert not hasattr(self.adjview, "__setitem__")
        assert hasattr(avcopy, "__setitem__")


class TestFilteredGraphs:
    def setup_method(self):
        self.Graphs = [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]

    def test_hide_show_nodes(self):
        SubGraph = nx.subgraph_view
        for Graph in self.Graphs:
            G = nx.path_graph(4, Graph)
            SG = G.subgraph([2, 3])
            RG = SubGraph(G, filter_node=nx.filters.hide_nodes([0, 1]))
            assert SG.nodes == RG.nodes
            assert SG.edges == RG.edges
            SGC = SG.copy()
            RGC = RG.copy()
            assert SGC.nodes == RGC.nodes
            assert SGC.edges == RGC.edges

    def test_str_repr(self):
        SubGraph = nx.subgraph_view
        for Graph in self.Graphs:
            G = nx.path_graph(4, Graph)
            SG = G.subgraph([2, 3])
            RG = SubGraph(G, filter_node=nx.filters.hide_nodes([0, 1]))
            str(SG.adj)
            str(RG.adj)
            repr(SG.adj)
            repr(RG.adj)
            str(SG.adj[2])
            str(RG.adj[2])
            repr(SG.adj[2])
            repr(RG.adj[2])

    def test_copy(self):
        SubGraph = nx.subgraph_view
        for Graph in self.Graphs:
            G = nx.path_graph(4, Graph)
            SG = G.subgraph([2, 3])
            RG = SubGraph(G, filter_node=nx.filters.hide_nodes([0, 1]))
            RsG = SubGraph(G, filter_node=nx.filters.show_nodes([2, 3]))
            assert G.adj.copy() == G.adj
            assert G.adj[2].copy() == G.adj[2]
            assert SG.adj.copy() == SG.adj
            assert SG.adj[2].copy() == SG.adj[2]
            assert RG.adj.copy() == RG.adj
            assert RG.adj[2].copy() == RG.adj[2]
            assert RsG.adj.copy() == RsG.adj
            assert RsG.adj[2].copy() == RsG.adj[2]

    @pytest.mark.parametrize("graph_type", [nx.MultiGraph, nx.MultiDiGraph])
    def test_filter_multi_inner_len_and_keys_view(self, graph_type):
        G = graph_type()
        G.add_edge(0, 1, key="a")
        G.add_edge(0, 1, key="a2")
        G.add_edge(0, 2, key="b")
        G.add_edge(1, 2, key="c")

        # Partial edge filtering via restricted_view: hide only (0, 2, "b")
        H_res = nx.restricted_view(G, [], [(0, 2, "b")])
        assert list(H_res[0]) == [1]
        assert len(H_res[0]) == 1
        assert bool(H_res[0]) is True
        assert H_res[0].keys() == {1}
        assert H_res[0].keys() <= {1}
        assert {1} >= H_res[0].keys()
        assert H_res[0].keys() < {1, 2}

        # Hide only one of two parallel keys: neighbor 1 must still be counted
        H_par = nx.restricted_view(G, [], [(0, 1, "a"), (0, 2, "b")])
        assert list(H_par[0]) == [1]
        assert len(H_par[0]) == 1
        assert len(H_par[0][1]) == 1

        # Hide all edges: inner views must be empty with len == 0 and bool == False
        H_empty = nx.restricted_view(G, [], list(G.edges(keys=True)))
        for u in H_empty:
            assert list(H_empty[u]) == []
            assert len(H_empty[u]) == 0
            assert bool(H_empty[u]) is False
            assert H_empty[u].keys() == set()
            assert H_empty[u].keys() <= set()
            assert set() >= H_empty[u].keys()
            assert H_empty[u].keys() < {1}

        # edge_subgraph hiding (0, 2, "b")
        H_es = nx.edge_subgraph(G, [(0, 1, "a"), (1, 2, "c")])
        assert len(H_es[0]) == len(list(H_es[0])) == 1
        assert H_es[0].keys() == {1}

        # subgraph_view with filter_edge
        H_sv = nx.subgraph_view(G, filter_edge=lambda u, v, k: k == "a")
        assert len(H_sv[0]) == len(list(H_sv[0])) == 1
        assert len(H_sv[2]) == len(list(H_sv[2])) == 0
        assert bool(H_sv[2]) is False

        # Nested filtered views
        H_nested = nx.restricted_view(H_res, [], [(0, 1, "a"), (0, 1, "a2")])
        assert len(H_nested[0]) == 0
        assert bool(H_nested[0]) is False

    def test_filter_multi_inner_len_reverse_and_undirected_view(self):
        MDG = nx.MultiDiGraph([(0, 1, "a"), (0, 2, "b"), (1, 2, "c")])
        H = nx.restricted_view(MDG, [], [(0, 2, "b")])
        R = nx.reverse_view(H)
        assert len(R[2]) == len(list(R[2])) == 1
        assert R[2].keys() == {1}
        assert len(R.pred[0]) == len(list(R.pred[0])) == 1
        assert R.pred[0].keys() == {1}

        H_empty = nx.restricted_view(MDG, [], list(MDG.edges(keys=True)))
        R_empty = nx.reverse_view(H_empty)
        for u in R_empty:
            assert len(R_empty[u]) == 0
            assert bool(R_empty[u]) is False
            assert len(R_empty.pred[u]) == 0
            assert bool(R_empty.pred[u]) is False

        U = H.to_undirected(as_view=True)
        assert len(U[0]) == len(list(U[0])) == 1
        assert U[0].keys() == {1}

    @pytest.mark.parametrize("graph_type", [nx.MultiGraph, nx.MultiDiGraph])
    def test_filter_multi_inner_len_with_node_ok_length(self, graph_type):
        # Documented NODE_OK.length optimization (filters.py) must not leak
        # the graph-level node count into FilterMultiInner.__len__.
        class ShowWithLen:
            def __init__(self, nodes):
                self.nodes = set(nodes)
                self.length = len(self.nodes)

            def __call__(self, n):
                return n in self.nodes

        G = graph_type()
        G.add_nodes_from(range(5))
        G.add_edge(0, 1, key="k0")
        G.add_edge(0, 2, key="k1")

        H = nx.subgraph_view(G, filter_node=ShowWithLen(range(5)))
        assert len(H) == 5
        assert len(H[0]) == 2
        assert len(H[4]) == 0
        assert bool(H[4]) is False
        assert H[4].keys() == set()

        H_edge = nx.subgraph_view(
            G,
            filter_node=ShowWithLen(range(5)),
            filter_edge=lambda u, v, k: k != "k1",
        )
        assert len(H_edge[0]) == 1
        assert H_edge[0].keys() == {1}
        assert len(H_edge[4]) == 0
        assert bool(H_edge[4]) is False


def test_filter_multi_inner_len_downstream_algorithms():
    # label_propagation_communities & asyn_lpa_communities
    MG = nx.MultiGraph([(0, 1, "a"), (0, 2, "b"), (1, 2, "c"), (2, 3, "d")])
    H_lpa = nx.restricted_view(MG, [], [(0, 1, "a"), (0, 2, "b")])
    assert sorted(nx.community.label_propagation_communities(H_lpa), key=min) == [
        {0},
        {1, 2, 3},
    ]
    assert sorted(nx.community.asyn_lpa_communities(H_lpa, seed=42), key=min) == [
        {0},
        {1, 2, 3},
    ]

    MDG = nx.MultiDiGraph([(0, 1, "a"), (0, 2, "b"), (1, 2, "c"), (2, 3, "d")])
    H_lpa_di = nx.restricted_view(MDG, [], [(0, 1, "a"), (0, 2, "b")])
    assert sorted(
        nx.community.asyn_lpa_communities(H_lpa_di, seed=42), key=min
    ) == sorted(nx.community.asyn_lpa_communities(H_lpa_di.copy(), seed=42), key=min)

    # all_node_cuts on K3 minus 1 edge (path 0-1-2)
    K3 = nx.MultiGraph([(0, 1, "a"), (1, 2, "b"), (0, 2, "c")])
    H_p3 = nx.restricted_view(K3, [], [(0, 2, "c")])
    assert list(nx.all_node_cuts(H_p3)) == [{1}]

    # bipartite.node_redundancy
    B = nx.MultiGraph([(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)])
    H_b = nx.restricted_view(B, [], [(0, 4, 0)])
    assert nx.bipartite.node_redundancy(H_b, [0]) == {0: 1.0}
    H_b_deg1 = nx.restricted_view(B, [], [(0, 3, 0), (0, 4, 0)])
    with pytest.raises(nx.NetworkXError):
        nx.bipartite.node_redundancy(H_b_deg1, [0])

    # approximation.greedy_tsp on incomplete filtered K4 raises NetworkXError
    K4 = nx.complete_graph(4, create_using=nx.MultiGraph)
    H_k4 = nx.restricted_view(K4, [], [(0, 3, 0)])
    with pytest.raises(nx.NetworkXError):
        nx.approximation.greedy_tsp(H_k4)

    # dominating.connected_dominating_set
    G_dom = nx.MultiGraph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (2, 4)])
    H_dom = nx.restricted_view(G_dom, [], [(0, 2, 0), (0, 3, 0), (0, 4, 0)])
    assert nx.dominating.connected_dominating_set(
        H_dom
    ) == nx.dominating.connected_dominating_set(H_dom.copy())
    assert nx.dominating.connected_dominating_set(H_dom) == {1, 2}
