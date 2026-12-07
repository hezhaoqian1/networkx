from itertools import chain, combinations

import pytest

import networkx as nx


def test_directed_not_supported():
    with pytest.raises(nx.NetworkXNotImplemented):
        # not supported for directed graphs
        test = nx.DiGraph()
        test.add_edge("a", "b")
        test.add_edge("a", "c")
        test.add_edge("b", "d")
        result = nx.community.label_propagation_communities(test)


def test_iterator_vs_iterable():
    G = nx.empty_graph("a")
    assert list(nx.community.label_propagation_communities(G)) == [{"a"}]
    for community in nx.community.label_propagation_communities(G):
        assert community == {"a"}
    pytest.raises(TypeError, next, nx.community.label_propagation_communities(G))


def test_one_node():
    test = nx.Graph()
    test.add_node("a")

    # The expected communities are:
    ground_truth = {frozenset(["a"])}

    communities = nx.community.label_propagation_communities(test)
    result = {frozenset(c) for c in communities}
    assert result == ground_truth


def test_unconnected_communities():
    test = nx.Graph()
    # community 1
    test.add_edge("a", "c")
    test.add_edge("a", "d")
    test.add_edge("d", "c")
    # community 2
    test.add_edge("b", "e")
    test.add_edge("e", "f")
    test.add_edge("f", "b")

    # The expected communities are:
    ground_truth = {frozenset(["a", "c", "d"]), frozenset(["b", "e", "f"])}

    communities = nx.community.label_propagation_communities(test)
    result = {frozenset(c) for c in communities}
    assert result == ground_truth


def test_connected_communities():
    test = nx.Graph()
    # community 1
    test.add_edge("a", "b")
    test.add_edge("c", "a")
    test.add_edge("c", "b")
    test.add_edge("d", "a")
    test.add_edge("d", "b")
    test.add_edge("d", "c")
    test.add_edge("e", "a")
    test.add_edge("e", "b")
    test.add_edge("e", "c")
    test.add_edge("e", "d")
    # community 2
    test.add_edge("1", "2")
    test.add_edge("3", "1")
    test.add_edge("3", "2")
    test.add_edge("4", "1")
    test.add_edge("4", "2")
    test.add_edge("4", "3")
    test.add_edge("5", "1")
    test.add_edge("5", "2")
    test.add_edge("5", "3")
    test.add_edge("5", "4")
    # edge between community 1 and 2
    test.add_edge("a", "1")
    # community 3
    test.add_edge("x", "y")
    # community 4 with only a single node
    test.add_node("z")

    # The expected communities are:
    ground_truth1 = {
        frozenset(["a", "b", "c", "d", "e"]),
        frozenset(["1", "2", "3", "4", "5"]),
        frozenset(["x", "y"]),
        frozenset(["z"]),
    }
    ground_truth2 = {
        frozenset(["a", "b", "c", "d", "e", "1", "2", "3", "4", "5"]),
        frozenset(["x", "y"]),
        frozenset(["z"]),
    }
    ground_truth = (ground_truth1, ground_truth2)

    communities = nx.community.label_propagation_communities(test)
    result = {frozenset(c) for c in communities}
    assert result in ground_truth


def test_termination():
    # ensure termination of asyn_lpa_communities in two cases
    # that led to an endless loop in a previous version
    test1 = nx.karate_club_graph()
    test2 = nx.caveman_graph(2, 10)
    test2.add_edges_from([(0, 20), (20, 10)])
    nx.community.asyn_lpa_communities(test1)
    nx.community.asyn_lpa_communities(test2)


class TestAsynLpaCommunities:
    def _check_communities(self, G, expected):
        """Checks that the communities computed from the given graph ``G``
        using the :func:`~networkx.asyn_lpa_communities` function match
        the set of nodes given in ``expected``.

        ``expected`` must be a :class:`set` of :class:`frozenset`
        instances, each element of which is a node in the graph.

        """
        communities = nx.community.asyn_lpa_communities(G)
        result = {frozenset(c) for c in communities}
        assert result == expected

    def test_null_graph(self):
        G = nx.null_graph()
        ground_truth = set()
        self._check_communities(G, ground_truth)

    def test_single_node(self):
        G = nx.empty_graph(1)
        ground_truth = {frozenset([0])}
        self._check_communities(G, ground_truth)

    def test_simple_communities(self):
        # This graph is the disjoint union of two triangles.
        G = nx.Graph(["ab", "ac", "bc", "de", "df", "fe"])
        ground_truth = {frozenset("abc"), frozenset("def")}
        self._check_communities(G, ground_truth)

    def test_seed_argument(self):
        G = nx.Graph(["ab", "ac", "bc", "de", "df", "fe"])
        ground_truth = {frozenset("abc"), frozenset("def")}
        communities = nx.community.asyn_lpa_communities(G, seed=1)
        result = {frozenset(c) for c in communities}
        assert result == ground_truth

    def test_several_communities(self):
        # This graph is the disjoint union of five triangles.
        ground_truth = {frozenset(range(3 * i, 3 * (i + 1))) for i in range(5)}
        edges = chain.from_iterable(combinations(c, 2) for c in ground_truth)
        G = nx.Graph(edges)
        self._check_communities(G, ground_truth)


class TestFastLabelPropagationCommunities:
    N = 100  # number of nodes
    K = 15  # average node degree

    def _check_communities(self, G, truth, weight=None, seed=42):
        C = nx.community.fast_label_propagation_communities(G, weight=weight, seed=seed)
        assert {frozenset(c) for c in C} == truth

    def test_null_graph(self):
        G = nx.null_graph()
        truth = set()
        self._check_communities(G, truth)

    def test_empty_graph(self):
        G = nx.empty_graph(self.N)
        truth = {frozenset([i]) for i in G}
        self._check_communities(G, truth)

    def test_star_graph(self):
        G = nx.star_graph(self.N)
        truth = {frozenset(G)}
        self._check_communities(G, truth)

    def test_complete_graph(self):
        G = nx.complete_graph(self.N)
        truth = {frozenset(G)}
        self._check_communities(G, truth)

    def test_bipartite_graph(self):
        G = nx.complete_bipartite_graph(self.N // 2, self.N // 2)
        truth = {frozenset(G)}
        self._check_communities(G, truth)

    def test_random_graph(self):
        G = nx.gnm_random_graph(self.N, self.N * self.K // 2, seed=42)
        truth = {frozenset(G)}
        self._check_communities(G, truth)

    def test_disjoin_cliques(self):
        G = nx.Graph(["ab", "AB", "AC", "BC", "12", "13", "14", "23", "24", "34"])
        truth = {frozenset("ab"), frozenset("ABC"), frozenset("1234")}
        self._check_communities(G, truth)

    def test_ring_of_cliques(self):
        N, K = self.N, self.K
        G = nx.ring_of_cliques(N, K)
        truth = {frozenset([K * i + k for k in range(K)]) for i in range(N)}
        self._check_communities(G, truth)

    def test_larger_graph(self):
        G = nx.gnm_random_graph(100 * self.N, 50 * self.N * self.K, seed=42)
        nx.community.fast_label_propagation_communities(G)

    def test_graph_type(self):
        G1 = nx.complete_graph(self.N, nx.MultiDiGraph())
        G2 = nx.MultiGraph(G1)
        G3 = nx.DiGraph(G1)
        G4 = nx.Graph(G1)
        truth = {frozenset(G1)}
        self._check_communities(G1, truth)
        self._check_communities(G2, truth)
        self._check_communities(G3, truth)
        self._check_communities(G4, truth)

    def test_weight_argument(self):
        G = nx.MultiDiGraph()
        G.add_edge(1, 2, weight=1.41)
        G.add_edge(2, 1, weight=1.41)
        G.add_edge(2, 3)
        G.add_edge(3, 4, weight=3.14)
        truth = {frozenset({1, 2}), frozenset({3, 4})}
        self._check_communities(G, truth, weight="weight")

    def test_seed_argument(self):
        G = nx.karate_club_graph()
        C = nx.community.fast_label_propagation_communities(G, seed=2023)
        truth = {frozenset(c) for c in C}
        self._check_communities(G, truth, seed=2023)
        # smoke test that seed=None works
        C = nx.community.fast_label_propagation_communities(G, seed=None)

    def test_directed_selfloop_no_double_count(self):
        from networkx.algorithms.community.label_propagation import _fast_label_count

        comms = {0: 0, 1: 1}

        D = nx.DiGraph([(0, 0), (0, 1)])
        assert dict(_fast_label_count(D, comms, 0, weight=None)) == {0: 1, 1: 1}

        D_w = nx.DiGraph()
        D_w.add_edge(0, 0, weight=2.0)
        D_w.add_edge(0, 1, weight=3.0)
        assert dict(_fast_label_count(D_w, comms, 0, weight="weight")) == {
            0: 2.0,
            1: 3.0,
        }

        MD = nx.MultiDiGraph([(0, 0), (0, 0), (0, 1), (0, 1), (0, 1)])
        assert dict(_fast_label_count(MD, comms, 0, weight=None)) == {0: 2, 1: 3}
        assert dict(_fast_label_count(MD, comms, 0, weight="weight")) == {
            0: 2.0,
            1: 3.0,
        }

        # End-to-end deterministic community test on weighted DiGraph
        D_e2e = nx.complete_graph([1, 2, 3, 4], create_using=nx.DiGraph())
        for _, _, d in D_e2e.edges(data=True):
            d["weight"] = 10.0
        D_e2e.add_edge(0, 0, weight=2.0)
        D_e2e.add_edge(0, 1, weight=3.0)
        self._check_communities(D_e2e, {frozenset(range(5))}, weight="weight", seed=42)

        # End-to-end unweighted DiGraph across seeds
        D_unw = nx.complete_graph([1, 2, 3, 4], create_using=nx.DiGraph())
        D_unw.add_edges_from([(0, 0), (0, 1), (0, 2)])
        for seed in range(10):
            self._check_communities(D_unw, {frozenset(range(5))}, seed=seed)

        # End-to-end deterministic community test on MultiDiGraph (unweighted & weighted)
        MD_e2e = nx.MultiDiGraph()
        for u in range(1, 5):
            for v in range(1, 5):
                if u != v:
                    for _ in range(5):
                        MD_e2e.add_edge(u, v)
        for _ in range(2):
            MD_e2e.add_edge(0, 0)
        for _ in range(3):
            MD_e2e.add_edge(0, 1)
        self._check_communities(MD_e2e, {frozenset(range(5))}, weight=None, seed=42)
        self._check_communities(MD_e2e, {frozenset(range(5))}, weight="weight", seed=42)


def test_asyn_lpa_multigraph_multiplicity():
    MG = nx.MultiGraph()
    for clique in ((0, 1, 2), (4, 5, 6)):
        for u, v in combinations(clique, 2):
            for _ in range(10):
                MG.add_edge(u, v)
    for _ in range(4):
        MG.add_edge(2, 3)
    MG.add_edge(3, 4)
    MG.add_edge(3, 5)

    MDG = nx.MultiDiGraph()
    for clique in ((0, 1, 2), (4, 5, 6)):
        for u in clique:
            for v in clique:
                if u != v:
                    for _ in range(10):
                        MDG.add_edge(u, v)
    for _ in range(4):
        MDG.add_edge(3, 2)
    MDG.add_edge(3, 4)
    MDG.add_edge(3, 5)

    for G in (MG, MDG):
        for seed in range(10):
            unweighted = [
                frozenset(c)
                for c in nx.community.asyn_lpa_communities(G, weight=None, seed=seed)
            ]
            weighted = [
                frozenset(c)
                for c in nx.community.asyn_lpa_communities(
                    G, weight="weight", seed=seed
                )
            ]
            assert unweighted == weighted
            assert set(unweighted) == {frozenset({0, 1, 2, 3}), frozenset({4, 5, 6})}


def test_label_propagation_multigraph_multiplicity():
    M = nx.MultiGraph()
    for clique in ((0, 1, 2), (4, 5, 6)):
        for u, v in combinations(clique, 2):
            for _ in range(10):
                M.add_edge(u, v)
    for _ in range(4):
        M.add_edge(2, 3)
    M.add_edge(3, 4)
    M.add_edge(3, 5)

    result = {frozenset(c) for c in nx.community.label_propagation_communities(M)}
    assert result == {frozenset({0, 1, 2, 3}), frozenset({4, 5, 6})}


@pytest.mark.parametrize(
    "bad_weight",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "bad",
        pytest.param(10**400, id="huge-int"),
    ],
)
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_lpa_nonfinite_and_invalid_weights(bad_weight, graph_cls):
    import warnings

    G = graph_cls([(0, 1, {"weight": bad_weight}), (1, 2, {"weight": 1})])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(nx.NetworkXError):
            list(nx.community.asyn_lpa_communities(G, weight="weight", seed=1))
        with pytest.raises(nx.NetworkXError):
            list(
                nx.community.fast_label_propagation_communities(
                    G, weight="weight", seed=1
                )
            )


def test_lpa_decimal_and_special_weights():
    import warnings
    from decimal import Decimal

    for bad_dec in (
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        G = nx.Graph([(0, 1, {"weight": bad_dec}), (1, 2, {"weight": 1})])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(nx.NetworkXError):
                list(nx.community.asyn_lpa_communities(G, weight="weight", seed=1))
            with pytest.raises(nx.NetworkXError):
                list(
                    nx.community.fast_label_propagation_communities(
                        G, weight="weight", seed=1
                    )
                )

    # Valid Decimal, negative, zero, disconnected, and self-loops work cleanly
    G_dec = nx.MultiDiGraph()
    G_dec.add_edge(1, 2, weight=Decimal("1.41"))
    G_dec.add_edge(2, 1, weight=Decimal("1.41"))
    G_dec.add_edge(2, 3, weight=Decimal("1"))
    G_dec.add_edge(3, 4, weight=Decimal("3.14"))
    G_dec.add_node(99)  # disconnected
    assert {
        frozenset(c)
        for c in nx.community.fast_label_propagation_communities(
            G_dec, weight="weight", seed=42
        )
    } == {frozenset({1, 2}), frozenset({3, 4}), frozenset({99})}

    G_neg = nx.Graph(
        [
            (0, 1, {"weight": 0.0}),
            (1, 2, {"weight": -1.0}),
            (2, 2, {"weight": 1.0}),
        ]
    )
    res_asyn = list(nx.community.asyn_lpa_communities(G_neg, weight="weight", seed=1))
    assert nx.community.is_partition(G_neg, res_asyn)
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        list(
            nx.community.fast_label_propagation_communities(
                G_neg, weight="weight", seed=1
            )
        )

    G_zero_loop = nx.Graph(
        [
            (0, 1, {"weight": 0.0}),
            (1, 2, {"weight": -0.0}),
            (2, 2, {"weight": 1.0}),
        ]
    )
    res_fast = list(
        nx.community.fast_label_propagation_communities(
            G_zero_loop, weight="weight", seed=1
        )
    )
    assert nx.community.is_partition(G_zero_loop, res_fast)

    # Unweighted (weight=None) ignores NaN attributes
    G_unw = nx.Graph([(0, 1, {"weight": float("nan")}), (1, 2, {"weight": 1})])
    assert nx.community.is_partition(
        G_unw, list(nx.community.asyn_lpa_communities(G_unw, weight=None, seed=1))
    )
    assert nx.community.is_partition(
        G_unw,
        list(
            nx.community.fast_label_propagation_communities(G_unw, weight=None, seed=1)
        ),
    )


def test_lpa_narrow_numpy_weights():
    import warnings

    np = pytest.importorskip("numpy")

    for graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
        for wt in (np.int8(100), np.float16(40000)):
            G_narrow = graph_cls()
            G_ref = graph_cls()
            for u, v in [
                (0, 1),
                (0, 1),
                (1, 0),
                (1, 0),
                (2, 3),
                (2, 3),
                (3, 2),
                (3, 2),
            ]:
                G_narrow.add_edge(u, v, weight=wt)
                G_ref.add_edge(u, v, weight=float(wt))
            G_narrow.add_edge(1, 2, weight=type(wt)(1))
            G_ref.add_edge(1, 2, weight=1.0)

            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                got_asyn = [
                    frozenset(c)
                    for c in nx.community.asyn_lpa_communities(
                        G_narrow, weight="weight", seed=7
                    )
                ]
                got_fast = [
                    frozenset(c)
                    for c in nx.community.fast_label_propagation_communities(
                        G_narrow, weight="weight", seed=7
                    )
                ]
            exp_asyn = [
                frozenset(c)
                for c in nx.community.asyn_lpa_communities(
                    G_ref, weight="weight", seed=7
                )
            ]
            exp_fast = [
                frozenset(c)
                for c in nx.community.fast_label_propagation_communities(
                    G_ref, weight="weight", seed=7
                )
            ]
            assert got_asyn == exp_asyn
            assert got_fast == exp_fast


@pytest.mark.parametrize("scale", [1e308, 5e-324])
def test_lpa_extreme_float_weight_scaling_parity(scale):
    # Node 3 connects with 4 edges to clique {0,1,2} and 2 edges to clique {4,5,6}.
    # At 1e308, 2 * 1e308 and 4 * 1e308 both overflow to +inf without scaling.
    for graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
        G_ref = graph_cls()
        G_ext = graph_cls()
        for clique in ((0, 1, 2), (4, 5, 6)):
            for u in clique:
                for v in clique:
                    if u != v and (G_ref.is_directed() or u < v):
                        for _ in range(6):
                            G_ref.add_edge(u, v, weight=1.0)
                            G_ext.add_edge(u, v, weight=scale)
        for _ in range(4):
            G_ref.add_edge(3, 2, weight=1.0)
            G_ext.add_edge(3, 2, weight=scale)
        for _ in range(2):
            G_ref.add_edge(3, 4, weight=1.0)
            G_ext.add_edge(3, 4, weight=scale)

        for seed in range(10):
            got_asyn = [
                frozenset(c)
                for c in nx.community.asyn_lpa_communities(
                    G_ext, weight="weight", seed=seed
                )
            ]
            exp_asyn = [
                frozenset(c)
                for c in nx.community.asyn_lpa_communities(
                    G_ref, weight="weight", seed=seed
                )
            ]
            assert got_asyn == exp_asyn

            got_fast = [
                frozenset(c)
                for c in nx.community.fast_label_propagation_communities(
                    G_ext, weight="weight", seed=seed
                )
            ]
            exp_fast = [
                frozenset(c)
                for c in nx.community.fast_label_propagation_communities(
                    G_ref, weight="weight", seed=seed
                )
            ]
            assert got_fast == exp_fast

    # Simple Graph and DiGraph: 4 neighbors vs 2 neighbors at 1e308
    for graph_cls in (nx.Graph, nx.DiGraph):
        G_ref = graph_cls()
        G_ext = graph_cls()
        c1 = [0, 1, 2, 3, 4]
        c2 = [6, 7, 8, 9, 10]
        for clique in (c1, c2):
            for u in clique:
                for v in clique:
                    if u != v and (G_ref.is_directed() or u < v):
                        G_ref.add_edge(u, v, weight=1.0)
                        G_ext.add_edge(u, v, weight=scale)
        for dst in (0, 1, 2, 3):
            G_ref.add_edge(5, dst, weight=1.0)
            G_ext.add_edge(5, dst, weight=scale)
        for dst in (6, 7):
            G_ref.add_edge(5, dst, weight=1.0)
            G_ext.add_edge(5, dst, weight=scale)

        for seed in range(10):
            assert [
                frozenset(c)
                for c in nx.community.asyn_lpa_communities(
                    G_ext, weight="weight", seed=seed
                )
            ] == [
                frozenset(c)
                for c in nx.community.asyn_lpa_communities(
                    G_ref, weight="weight", seed=seed
                )
            ]
            assert [
                frozenset(c)
                for c in nx.community.fast_label_propagation_communities(
                    G_ext, weight="weight", seed=seed
                )
            ] == [
                frozenset(c)
                for c in nx.community.fast_label_propagation_communities(
                    G_ref, weight="weight", seed=seed
                )
            ]


@pytest.mark.parametrize(
    ("heavy_scale", "small_scale"),
    [
        (1e250, 1e-100),
        (1e308, 1e-20),
        (1.0, 5e-324),
    ],
)
def test_lpa_multiscale_components_preserve_local_weights(heavy_scale, small_scale):
    # Component 1: heavy triangle {10, 11, 12} at heavy_scale.
    # Component 2: cliques {0, 1, 2, 3} and {5, 6, 7, 8} joined via bridge node 4,
    # with edge (3, 4) weight 1*small_scale and edge (4, 5) weight 2*small_scale.
    # Global exponent shifting would underflow small_scale weights to 0.0 and
    # destroy the 2:1 preference placing node 4 in {4, 5, 6, 7, 8}.
    G = nx.Graph()
    for u, v in combinations((10, 11, 12), 2):
        G.add_edge(u, v, weight=heavy_scale)
    for clique in ((0, 1, 2, 3), (5, 6, 7, 8)):
        for u, v in combinations(clique, 2):
            G.add_edge(u, v, weight=10 * small_scale)
    G.add_edge(3, 4, weight=small_scale)
    G.add_edge(4, 5, weight=2 * small_scale)

    expected = {
        frozenset({10, 11, 12}),
        frozenset({0, 1, 2, 3}),
        frozenset({4, 5, 6, 7, 8}),
    }
    for seed in range(20):
        got_fast = {
            frozenset(c)
            for c in nx.community.fast_label_propagation_communities(
                G, weight="weight", seed=seed
            )
        }
        got_asyn = {
            frozenset(c)
            for c in nx.community.asyn_lpa_communities(G, weight="weight", seed=seed)
        }
        assert got_fast == expected
        assert got_asyn == expected


def test_fast_lpa_rejects_negative_weights():
    from decimal import Decimal

    # Minimal 4-node graph that previously hung in a deterministic infinite loop
    G_hang = nx.Graph(
        [
            (0, 1, {"weight": -1.0}),
            (0, 2, {"weight": -2.0}),
            (0, 3, {"weight": -1.0}),
            (1, 2, {"weight": -2.0}),
            (1, 3, {"weight": -2.0}),
        ]
    )
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        list(
            nx.community.fast_label_propagation_communities(
                G_hang, weight="weight", seed=1
            )
        )

    # All 4 graph classes reject negative edge weights (including Decimal & self-loops)
    for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        for bad_w in (-1.0, Decimal("-0.5")):
            G = graph_cls([(0, 1, {"weight": 2.0}), (0, 1, {"weight": bad_w})])
            with pytest.raises(nx.NetworkXError, match="non-negative"):
                list(
                    nx.community.fast_label_propagation_communities(
                        G, weight="weight", seed=1
                    )
                )
        G_loop = graph_cls([(0, 0, {"weight": -1.0}), (0, 1, {"weight": 1.0})])
        with pytest.raises(nx.NetworkXError, match="non-negative"):
            list(
                nx.community.fast_label_propagation_communities(
                    G_loop, weight="weight", seed=1
                )
            )

    # Unweighted (weight=None) ignores negative edge attributes
    res_unw = list(
        nx.community.fast_label_propagation_communities(G_hang, weight=None, seed=1)
    )
    assert nx.community.is_partition(G_hang, res_unw)

    # Subnormal-underflowing negative Decimal is still rejected; Decimal("-0.0") is allowed
    G_tiny_neg = nx.Graph([(0, 1, {"weight": Decimal("-1e-400")})])
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        list(
            nx.community.fast_label_propagation_communities(
                G_tiny_neg, weight="weight", seed=1
            )
        )
    G_neg_zero_dec = nx.Graph([(0, 1, {"weight": Decimal("-0.0")})])
    assert nx.community.is_partition(
        G_neg_zero_dec,
        list(
            nx.community.fast_label_propagation_communities(
                G_neg_zero_dec, weight="weight", seed=1
            )
        ),
    )

    # Undirected views (UnionAdjacency / UnionMultiAdjacency) expose asymmetric
    # reverse edge weights via G.adj / G.edges(node) even though G.edges() only
    # yields one direction. Reverse negative edges must fail fast (no bypass/hang).
    D_min = nx.DiGraph([(0, 1, {"weight": 2.0}), (1, 0, {"weight": -2.0})])
    U_min = D_min.to_undirected(as_view=True)
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        list(
            nx.community.fast_label_propagation_communities(
                U_min, weight="weight", seed=1
            )
        )

    MD_min = nx.MultiDiGraph()
    MD_min.add_edge(0, 1, key=0, weight=2.0)
    MD_min.add_edge(1, 0, key=0, weight=-2.0)
    UM_min = MD_min.to_undirected(as_view=True)
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        list(
            nx.community.fast_label_propagation_communities(
                UM_min, weight="weight", seed=1
            )
        )

    # Multi-edge view with separate reverse negative key in an isolated component
    MD_iso = nx.MultiDiGraph()
    MD_iso.add_edge(0, 1, key=0, weight=1.0)
    MD_iso.add_edge(2, 3, key=0, weight=2.0)
    MD_iso.add_edge(3, 2, key=1, weight=-3.0)
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        list(
            nx.community.fast_label_propagation_communities(
                MD_iso.to_undirected(as_view=True), weight="weight", seed=1
            )
        )

    # Asymmetric 4-node undirected view mirroring G_hang on reverse edges must not hang
    Dc = nx.DiGraph()
    for u, v, d in G_hang.edges(data=True):
        Dc.add_edge(u, v, weight=1.0)
        Dc.add_edge(v, u, weight=d["weight"])
    Uc = Dc.to_undirected(as_view=True)
    with pytest.raises(nx.NetworkXError, match="non-negative"):
        list(
            nx.community.fast_label_propagation_communities(Uc, weight="weight", seed=1)
        )

    # Direct _fast_label_count helper enforces non-negative weights in both paths
    from networkx.algorithms.community.label_propagation import _fast_label_count

    comms = {0: 0, 1: 1}
    for needs_scaling in (False, True):
        with pytest.raises(nx.NetworkXError, match="non-negative"):
            _fast_label_count(
                U_min, comms, 1, weight="weight", needs_scaling=needs_scaling
            )
        with pytest.raises(nx.NetworkXError, match="non-negative"):
            _fast_label_count(
                UM_min, comms, 1, weight="weight", needs_scaling=needs_scaling
            )
