from decimal import Decimal, Overflow, localcontext
from fractions import Fraction

import pytest

import networkx as nx
from networkx.algorithms.community import (
    greedy_modularity_communities,
    naive_greedy_modularity_communities,
)


@pytest.mark.parametrize(
    "func", (greedy_modularity_communities, naive_greedy_modularity_communities)
)
def test_modularity_communities(func):
    G = nx.karate_club_graph()
    john_a = frozenset(
        [8, 14, 15, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]
    )
    mr_hi = frozenset([0, 4, 5, 6, 10, 11, 16, 19])
    overlap = frozenset([1, 2, 3, 7, 9, 12, 13, 17, 21])
    expected = {john_a, overlap, mr_hi}
    assert set(func(G, weight=None)) == expected


@pytest.mark.parametrize(
    "func", (greedy_modularity_communities, naive_greedy_modularity_communities)
)
def test_modularity_communities_categorical_labels(func):
    # Using other than 0-starting contiguous integers as node-labels.
    G = nx.Graph(
        [
            ("a", "b"),
            ("a", "c"),
            ("b", "c"),
            ("b", "d"),  # inter-community edge
            ("d", "e"),
            ("d", "f"),
            ("d", "g"),
            ("f", "g"),
            ("d", "e"),
            ("f", "e"),
        ]
    )
    expected = {frozenset({"f", "g", "e", "d"}), frozenset({"a", "b", "c"})}
    assert set(func(G)) == expected


def test_greedy_modularity_communities_components():
    # Test for gh-5530
    G = nx.Graph([(0, 1), (2, 3), (4, 5), (5, 6)])
    # usual case with 3 components
    assert greedy_modularity_communities(G) == [{4, 5, 6}, {0, 1}, {2, 3}]
    # best_n can make the algorithm continue even when modularity goes down
    assert greedy_modularity_communities(G, best_n=3) == [{4, 5, 6}, {0, 1}, {2, 3}]
    assert greedy_modularity_communities(G, best_n=2) == [{0, 1, 4, 5, 6}, {2, 3}]
    assert greedy_modularity_communities(G, best_n=1) == [{0, 1, 2, 3, 4, 5, 6}]


def test_greedy_modularity_communities_relabeled():
    # Test for gh-4966
    G = nx.balanced_tree(2, 2)
    mapping = {0: "a", 1: "b", 2: "c", 3: "d", 4: "e", 5: "f", 6: "g", 7: "h"}
    G = nx.relabel_nodes(G, mapping)
    expected = [frozenset({"e", "d", "a", "b"}), frozenset({"c", "f", "g"})]
    assert greedy_modularity_communities(G) == expected


def test_greedy_modularity_communities_directed():
    G = nx.DiGraph(
        [
            ("a", "b"),
            ("a", "c"),
            ("b", "c"),
            ("b", "d"),  # inter-community edge
            ("d", "e"),
            ("d", "f"),
            ("d", "g"),
            ("f", "g"),
            ("d", "e"),
            ("f", "e"),
        ]
    )
    expected = [frozenset({"f", "g", "e", "d"}), frozenset({"a", "b", "c"})]
    assert greedy_modularity_communities(G) == expected

    # with loops
    G = nx.DiGraph()
    G.add_edges_from(
        [(1, 1), (1, 2), (1, 3), (2, 3), (1, 4), (4, 4), (5, 5), (4, 5), (4, 6), (5, 6)]
    )
    expected = [frozenset({1, 2, 3}), frozenset({4, 5, 6})]
    assert greedy_modularity_communities(G) == expected


@pytest.mark.parametrize(
    "func", (greedy_modularity_communities, naive_greedy_modularity_communities)
)
def test_modularity_communities_weighted(func):
    G = nx.balanced_tree(2, 3)
    for a, b in G.edges:
        if ((a == 1) or (a == 2)) and (b != 0):
            G[a][b]["weight"] = 10.0
        else:
            G[a][b]["weight"] = 1.0

    expected = [{0, 1, 3, 4, 7, 8, 9, 10}, {2, 5, 6, 11, 12, 13, 14}]

    assert func(G, weight="weight") == expected
    assert func(G, weight="weight", resolution=0.9) == expected
    assert func(G, weight="weight", resolution=0.3) == expected
    assert func(G, weight="weight", resolution=1.1) != expected


def test_modularity_communities_floating_point():
    # check for floating point error when used as key in the mapped_queue dict.
    # Test for gh-4992 and gh-5000
    G = nx.Graph()
    G.add_weighted_edges_from(
        [(0, 1, 12), (1, 4, 71), (2, 3, 15), (2, 4, 10), (3, 6, 13)]
    )
    expected = [{0, 1, 4}, {2, 3, 6}]
    assert greedy_modularity_communities(G, weight="weight") == expected
    assert (
        greedy_modularity_communities(G, weight="weight", resolution=0.99) == expected
    )


def test_modularity_communities_directed_weighted():
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (1, 2, 5),
            (1, 3, 3),
            (2, 3, 6),
            (2, 6, 1),
            (1, 4, 1),
            (4, 5, 3),
            (4, 6, 7),
            (5, 6, 2),
            (5, 7, 5),
            (5, 8, 4),
            (6, 8, 3),
        ]
    )
    expected = [frozenset({4, 5, 6, 7, 8}), frozenset({1, 2, 3})]
    assert greedy_modularity_communities(G, weight="weight") == expected

    # A large weight of the edge (2, 6) causes 6 to change group, even if it shares
    # only one connection with the new group and 3 with the old one.
    G[2][6]["weight"] = 20
    expected = [frozenset({1, 2, 3, 6}), frozenset({4, 5, 7, 8})]
    assert greedy_modularity_communities(G, weight="weight") == expected


def test_greedy_modularity_communities_multigraph():
    G = nx.MultiGraph()
    G.add_edges_from(
        [
            (1, 2),
            (1, 2),
            (1, 3),
            (2, 3),
            (1, 4),
            (2, 4),
            (4, 5),
            (5, 6),
            (5, 7),
            (5, 7),
            (6, 7),
            (7, 8),
            (5, 8),
        ]
    )
    expected = [frozenset({1, 2, 3, 4}), frozenset({5, 6, 7, 8})]
    assert greedy_modularity_communities(G) == expected

    # Converting (4, 5) into a multi-edge causes node 4 to change group.
    G.add_edge(4, 5)
    expected = [frozenset({4, 5, 6, 7, 8}), frozenset({1, 2, 3})]
    assert greedy_modularity_communities(G) == expected


def test_greedy_modularity_communities_multigraph_weighted():
    G = nx.MultiGraph()
    G.add_weighted_edges_from(
        [
            (1, 2, 5),
            (1, 2, 3),
            (1, 3, 6),
            (1, 3, 6),
            (2, 3, 4),
            (1, 4, 1),
            (1, 4, 1),
            (2, 4, 3),
            (2, 4, 3),
            (4, 5, 1),
            (5, 6, 3),
            (5, 6, 7),
            (5, 6, 4),
            (5, 7, 9),
            (5, 7, 9),
            (6, 7, 8),
            (7, 8, 2),
            (7, 8, 2),
            (5, 8, 6),
            (5, 8, 6),
        ]
    )
    expected = [frozenset({1, 2, 3, 4}), frozenset({5, 6, 7, 8})]
    assert greedy_modularity_communities(G, weight="weight") == expected

    # Adding multi-edge (4, 5, 16) causes node 4 to change group.
    G.add_edge(4, 5, weight=16)
    expected = [frozenset({4, 5, 6, 7, 8}), frozenset({1, 2, 3})]
    assert greedy_modularity_communities(G, weight="weight") == expected

    # Increasing the weight of edge (1, 4) causes node 4 to return to the former group.
    G[1][4][1]["weight"] = 3
    expected = [frozenset({1, 2, 3, 4}), frozenset({5, 6, 7, 8})]
    assert greedy_modularity_communities(G, weight="weight") == expected


def test_greed_modularity_communities_multidigraph():
    G = nx.MultiDiGraph()
    G.add_edges_from(
        [
            (1, 2),
            (1, 2),
            (3, 1),
            (2, 3),
            (2, 3),
            (3, 2),
            (1, 4),
            (2, 4),
            (4, 2),
            (4, 5),
            (5, 6),
            (5, 6),
            (6, 5),
            (5, 7),
            (6, 7),
            (7, 8),
            (5, 8),
            (8, 4),
        ]
    )
    expected = [frozenset({1, 2, 3, 4}), frozenset({5, 6, 7, 8})]
    assert greedy_modularity_communities(G, weight="weight") == expected


def test_greed_modularity_communities_multidigraph_weighted():
    G = nx.MultiDiGraph()
    G.add_weighted_edges_from(
        [
            (1, 2, 5),
            (1, 2, 3),
            (3, 1, 6),
            (1, 3, 6),
            (3, 2, 4),
            (1, 4, 2),
            (1, 4, 5),
            (2, 4, 3),
            (3, 2, 8),
            (4, 2, 3),
            (4, 3, 5),
            (4, 5, 2),
            (5, 6, 3),
            (5, 6, 7),
            (6, 5, 4),
            (5, 7, 9),
            (5, 7, 9),
            (7, 6, 8),
            (7, 8, 2),
            (8, 7, 2),
            (5, 8, 6),
            (5, 8, 6),
        ]
    )
    expected = [frozenset({1, 2, 3, 4}), frozenset({5, 6, 7, 8})]
    assert greedy_modularity_communities(G, weight="weight") == expected


def test_resolution_parameter_impact():
    G = nx.barbell_graph(5, 3)

    gamma = 1
    expected = [frozenset(range(5)), frozenset(range(8, 13)), frozenset(range(5, 8))]
    assert greedy_modularity_communities(G, resolution=gamma) == expected
    assert naive_greedy_modularity_communities(G, resolution=gamma) == expected

    gamma = 2.5
    expected = [{0, 1, 2, 3}, {9, 10, 11, 12}, {5, 6, 7}, {4}, {8}]
    assert greedy_modularity_communities(G, resolution=gamma) == expected
    assert naive_greedy_modularity_communities(G, resolution=gamma) == expected

    gamma = 0.3
    expected = [frozenset(range(8)), frozenset(range(8, 13))]
    assert greedy_modularity_communities(G, resolution=gamma) == expected
    assert naive_greedy_modularity_communities(G, resolution=gamma) == expected


def test_cutoff_parameter():
    G = nx.circular_ladder_graph(4)

    # No aggregation:
    expected = [{k} for k in range(8)]
    assert greedy_modularity_communities(G, cutoff=8) == expected

    # Aggregation to half order (number of nodes)
    expected = [{k, k + 1} for k in range(0, 8, 2)]
    assert greedy_modularity_communities(G, cutoff=4) == expected

    # Default aggregation case (here, 2 communities emerge)
    expected = [frozenset(range(4)), frozenset(range(4, 8))]
    assert greedy_modularity_communities(G, cutoff=1) == expected


def test_best_n():
    G = nx.barbell_graph(5, 3)

    # Same result as without enforcing cutoff:
    best_n = 3
    expected = [frozenset(range(5)), frozenset(range(8, 13)), frozenset(range(5, 8))]
    assert greedy_modularity_communities(G, best_n=best_n) == expected

    # One additional merging step:
    best_n = 2
    expected = [frozenset(range(8)), frozenset(range(8, 13))]
    assert greedy_modularity_communities(G, best_n=best_n) == expected

    # Two additional merging steps:
    best_n = 1
    expected = [frozenset(range(13))]
    assert greedy_modularity_communities(G, best_n=best_n) == expected


def test_greedy_modularity_communities_corner_cases():
    G = nx.empty_graph()
    assert nx.community.greedy_modularity_communities(G) == []
    G.add_nodes_from(range(3))
    assert nx.community.greedy_modularity_communities(G) == [{0}, {1}, {2}]


def test_greedy_modularity_communities_zero_and_canceling_weights():
    G_zero = nx.path_graph(3)
    for _, _, d in G_zero.edges(data=True):
        d["weight"] = 0.0
    res_zero = greedy_modularity_communities(G_zero, weight="weight")
    assert res_zero == [frozenset({0}), frozenset({1}), frozenset({2})]
    assert all(isinstance(c, frozenset) for c in res_zero)

    res_zero_b2 = greedy_modularity_communities(G_zero, weight="weight", best_n=2)
    assert len(res_zero_b2) == 2
    assert all(isinstance(c, frozenset) for c in res_zero_b2)
    assert nx.community.is_partition(G_zero, res_zero_b2)

    res_zero_b1 = greedy_modularity_communities(G_zero, weight="weight", best_n=1)
    assert res_zero_b1 == [frozenset({0, 1, 2})]
    assert all(isinstance(c, frozenset) for c in res_zero_b1)

    G_cancel = nx.Graph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": -1.0})])
    res_cancel = greedy_modularity_communities(G_cancel, weight="weight")
    assert res_cancel == [frozenset({0}), frozenset({1}), frozenset({2})]

    res_cancel_b2 = greedy_modularity_communities(G_cancel, weight="weight", best_n=2)
    assert len(res_cancel_b2) == 2
    assert all(isinstance(c, frozenset) for c in res_cancel_b2)
    assert nx.community.is_partition(G_cancel, res_cancel_b2)

    G_edgeless = nx.empty_graph(3)
    res_edgeless_b2 = greedy_modularity_communities(G_edgeless, best_n=2)
    assert len(res_edgeless_b2) == 2
    assert all(isinstance(c, frozenset) for c in res_edgeless_b2)
    assert nx.community.is_partition(G_edgeless, res_edgeless_b2)

    with pytest.raises(ValueError):
        greedy_modularity_communities(G_edgeless, cutoff=0)
    with pytest.raises(ValueError):
        greedy_modularity_communities(G_edgeless, best_n=4)


def test_greedy_modularity_communities_returns_frozenset():
    G_empty = nx.empty_graph(3)
    res_empty = greedy_modularity_communities(G_empty)
    assert res_empty == [frozenset({0}), frozenset({1}), frozenset({2})]
    assert all(isinstance(c, frozenset) for c in res_empty)

    G_barbell = nx.barbell_graph(3, 0)
    res_best1 = greedy_modularity_communities(G_barbell, best_n=1)
    assert res_best1 == [frozenset(range(6))]
    assert all(isinstance(c, frozenset) for c in res_best1)


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph])
def test_greedy_modularity_communities_non_comparable_nodes(graph_cls):
    G = graph_cls(
        [
            (0, "a"),
            ("a", 1),
            (1, 0),
            (1, 2),
            (2, "b"),
            ("b", 3),
            (3, 2),
        ]
    )
    res = greedy_modularity_communities(G)
    assert set(res) == {frozenset({0, "a", 1}), frozenset({2, "b", 3})}
    assert all(isinstance(c, frozenset) for c in res)


def test_greedy_modularity_communities_nan_and_inf_weights():
    G_nan = nx.barbell_graph(3, 0)
    G_nan[0][1]["weight"] = float("nan")
    res_nan = greedy_modularity_communities(G_nan, weight="weight")
    assert len(res_nan) == len(G_nan)
    assert set(res_nan) == {frozenset([n]) for n in G_nan}

    G_inf = nx.path_graph(3)
    for _, _, d in G_inf.edges(data=True):
        d["weight"] = float("inf")
    res_inf = greedy_modularity_communities(G_inf, weight="weight")
    assert len(res_inf) == len(G_inf)
    assert set(res_inf) == {frozenset([n]) for n in G_inf}


def test_greedy_modularity_communities_comparable_tie_break_order():
    G = nx.Graph([(4, 3), (3, 2), (2, 1), (1, 0)])
    assert greedy_modularity_communities(G) == [frozenset({0, 1, 2}), frozenset({3, 4})]

    D = nx.DiGraph([(4, 3), (3, 2), (2, 1), (1, 0)])
    assert greedy_modularity_communities(D) == [frozenset({0, 1, 2}), frozenset({3, 4})]

    MG = nx.MultiGraph([(4, 3), (3, 2), (2, 1), (1, 0)])
    assert greedy_modularity_communities(MG) == [
        frozenset({0, 1, 2}),
        frozenset({3, 4}),
    ]

    # Equal-length community tie order preserves graph node insertion order
    G_eq = nx.Graph([(3, 2), (1, 0)])
    assert greedy_modularity_communities(G_eq) == [
        frozenset({2, 3}),
        frozenset({0, 1}),
    ]


def test_greedy_modularity_communities_mixed_nonfinite_weights():
    # 9-node graph mixing an inf weight edge with finite 1.0 edges previously
    # caused NaN and 0.0 priorities to coexist in MappedQueue and raise KeyError.
    for bad_weight in (float("inf"), float("-inf"), float("nan")):
        G = nx.complete_graph(9)
        for _, _, d in G.edges(data=True):
            d["weight"] = 1.0
        G[0][1]["weight"] = bad_weight
        res = greedy_modularity_communities(G, weight="weight")
        assert res == [frozenset({n}) for n in G]
        assert all(isinstance(c, frozenset) for c in res)

    for bad_dec in (
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("NaN"),
        Decimal("sNaN"),
    ):
        G_dec = nx.complete_graph(4)
        for _, _, d in G_dec.edges(data=True):
            d["weight"] = Decimal("1")
        G_dec[0][1]["weight"] = bad_dec
        res_dec = greedy_modularity_communities(G_dec, weight="weight")
        assert res_dec == [frozenset({n}) for n in G_dec]
        assert all(isinstance(c, frozenset) for c in res_dec)


def test_greedy_modularity_communities_subnormal_and_overflow_weights():
    from networkx.algorithms.community.modularity_max import (
        _greedy_modularity_communities_generator,
    )

    for G in (nx.complete_graph(3), nx.path_graph(4), nx.DiGraph([(0, 1), (1, 2)])):
        for _, _, d in G.edges(data=True):
            d["weight"] = 1e-320
        steps = list(_greedy_modularity_communities_generator(G, weight="weight"))
        assert len(steps) == 1
        res = greedy_modularity_communities(G, weight="weight")
        assert res == [frozenset({n}) for n in G]
        assert all(isinstance(c, frozenset) for c in res)

    # Tiny Decimal weights where 1 / m overflows to Infinity (or raises Overflow)
    G_dec = nx.complete_graph(3)
    for _, _, d in G_dec.edges(data=True):
        d["weight"] = Decimal("1e-1000005")
    res_dec = greedy_modularity_communities(G_dec, weight="weight")
    assert res_dec == [frozenset({n}) for n in G_dec]
    with localcontext() as ctx:
        ctx.traps[Overflow] = True
        res_dec_trapped = greedy_modularity_communities(G_dec, weight="weight")
    assert res_dec_trapped == [frozenset({n}) for n in G_dec]

    # Mixed-sign weights with finite m and q0 where deg * q0 overflows to inf
    G_deg_overflow = nx.Graph(
        [
            (0, 1, {"weight": 10.0}),
            (1, 2, {"weight": -10.0}),
            (2, 0, {"weight": 1e-308}),
            (0, 3, {"weight": 1e-308}),
        ]
    )
    steps_deg = list(
        _greedy_modularity_communities_generator(G_deg_overflow, weight="weight")
    )
    assert len(steps_deg) == 1
    res_deg = greedy_modularity_communities(G_deg_overflow, weight="weight")
    assert res_deg == [frozenset({n}) for n in G_deg_overflow]


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_greedy_modularity_communities_decimal_and_fraction_weights(graph_cls):
    edges = [
        (0, 1, "2.5"),
        (1, 2, "2.5"),
        (2, 0, "2.5"),
        (2, 3, "0.25"),
        (3, 4, "2.5"),
        (4, 5, "2.5"),
        (5, 3, "2.5"),
    ]
    G_flt = graph_cls([(u, v, {"weight": float(w)}) for u, v, w in edges])
    G_dec = graph_cls([(u, v, {"weight": Decimal(w)}) for u, v, w in edges])
    G_frac = graph_cls([(u, v, {"weight": Fraction(w)}) for u, v, w in edges])

    expected = greedy_modularity_communities(G_flt, weight="weight")
    assert set(expected) == {frozenset({0, 1, 2}), frozenset({3, 4, 5})}
    assert greedy_modularity_communities(G_dec, weight="weight") == expected
    assert greedy_modularity_communities(G_frac, weight="weight") == expected


def test_greedy_modularity_communities_decimal_deg_and_dq_overflow():
    from networkx.algorithms.community.modularity_max import (
        _greedy_modularity_communities_generator,
    )

    # Mixed-sign Decimal weights with finite m and q0 where deg * q0 overflows.
    G_deg_overflow = nx.Graph(
        [
            (0, 1, {"weight": Decimal("1e500000")}),
            (2, 3, {"weight": Decimal("-1e500000")}),
            (4, 5, {"weight": Decimal("1e-500001")}),
        ]
    )
    expected_deg = [frozenset({n}) for n in G_deg_overflow]
    assert (
        len(
            list(
                _greedy_modularity_communities_generator(
                    G_deg_overflow, weight="weight"
                )
            )
        )
        == 1
    )
    assert (
        greedy_modularity_communities(G_deg_overflow, weight="weight") == expected_deg
    )
    with localcontext() as ctx:
        ctx.traps[Overflow] = True
        assert (
            greedy_modularity_communities(G_deg_overflow, weight="weight")
            == expected_deg
        )

    # Mixed-sign Decimal weights where a and b stay finite but a[u] * b[v] overflows in dq_dict.
    for graph_cls in (nx.Graph, nx.DiGraph):
        G_dq_overflow = graph_cls(
            [
                (0, 1, {"weight": Decimal("1e500001")}),
                (2, 3, {"weight": Decimal("-1e500001")}),
                (4, 5, {"weight": Decimal("1")}),
            ]
        )
        expected_dq = [frozenset({n}) for n in G_dq_overflow]
        assert (
            len(
                list(
                    _greedy_modularity_communities_generator(
                        G_dq_overflow, weight="weight"
                    )
                )
            )
            == 1
        )
        assert (
            greedy_modularity_communities(G_dq_overflow, weight="weight") == expected_dq
        )
        with localcontext() as ctx:
            ctx.traps[Overflow] = True
            assert (
                greedy_modularity_communities(G_dq_overflow, weight="weight")
                == expected_dq
            )


def test_greedy_modularity_communities_narrow_numpy_and_subnormal_float64():
    import warnings

    np = pytest.importorskip("numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Parallel np.int8 weights must not wrap in degree/size/dq_dict sums.
        MG_i8 = nx.MultiGraph(
            [
                (0, 1, {"weight": np.int8(100)}),
                (0, 1, {"weight": np.int8(100)}),
                (1, 2, {"weight": np.int8(1)}),
                (2, 3, {"weight": np.int8(100)}),
                (2, 3, {"weight": np.int8(100)}),
            ]
        )
        MG_ref = nx.MultiGraph(
            [
                (0, 1, {"weight": 100}),
                (0, 1, {"weight": 100}),
                (1, 2, {"weight": 1}),
                (2, 3, {"weight": 100}),
                (2, 3, {"weight": 100}),
            ]
        )
        expected = [frozenset({0, 1}), frozenset({2, 3})]
        assert greedy_modularity_communities(MG_ref, weight="weight") == expected
        assert greedy_modularity_communities(MG_i8, weight="weight") == expected

        MDG_i8 = nx.MultiDiGraph(
            [
                (0, 1, {"weight": np.int8(100)}),
                (0, 1, {"weight": np.int8(100)}),
                (1, 0, {"weight": np.int8(100)}),
                (1, 2, {"weight": np.int8(1)}),
                (2, 3, {"weight": np.int8(100)}),
                (2, 3, {"weight": np.int8(100)}),
                (3, 2, {"weight": np.int8(100)}),
            ]
        )
        assert greedy_modularity_communities(MDG_i8, weight="weight") == expected

        # Parallel np.float32 weights must not overflow to inf.
        MG_f32 = nx.MultiGraph(
            [
                (0, 1, {"weight": np.float32(3e38)}),
                (0, 1, {"weight": np.float32(3e38)}),
                (1, 2, {"weight": np.float32(1e36)}),
                (2, 3, {"weight": np.float32(3e38)}),
                (2, 3, {"weight": np.float32(3e38)}),
            ]
        )
        assert greedy_modularity_communities(MG_f32, weight="weight") == expected

        # Subnormal np.float64 weights must not emit RuntimeWarning on 1 / m.
        for cls in (nx.Graph, nx.DiGraph):
            G_sub = cls(
                [
                    (0, 1, {"weight": np.float64(1e-320)}),
                    (1, 2, {"weight": np.float64(1e-320)}),
                ]
            )
            assert greedy_modularity_communities(G_sub, weight="weight") == [
                frozenset({0}),
                frozenset({1}),
                frozenset({2}),
            ]

        # Undirected self-loops with narrow NumPy weights must match Python int.
        G_loop_i8 = nx.Graph(
            [
                (0, 0, {"weight": np.int8(100)}),
                (0, 1, {"weight": np.int8(100)}),
                (1, 2, {"weight": np.int8(1)}),
                (2, 3, {"weight": np.int8(100)}),
                (3, 3, {"weight": np.int8(100)}),
            ]
        )
        G_loop_py = nx.Graph(
            [
                (0, 0, {"weight": 100}),
                (0, 1, {"weight": 100}),
                (1, 2, {"weight": 1}),
                (2, 3, {"weight": 100}),
                (3, 3, {"weight": 100}),
            ]
        )
        assert greedy_modularity_communities(
            G_loop_i8, weight="weight"
        ) == greedy_modularity_communities(G_loop_py, weight="weight")


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_greedy_modularity_communities_decimal_float_resolution_interop(graph_cls):
    edges = [
        (0, 1, "2.5"),
        (1, 2, "2.5"),
        (2, 0, "2.5"),
        (2, 3, "0.25"),
        (3, 4, "2.5"),
        (4, 5, "2.5"),
        (5, 3, "2.5"),
    ]
    G_int = graph_cls([(u, v) for u, v, _ in edges])
    G_flt = graph_cls([(u, v, {"weight": float(w)}) for u, v, w in edges])
    G_dec = graph_cls([(u, v, {"weight": Decimal(w)}) for u, v, w in edges])
    G_frac = graph_cls([(u, v, {"weight": Fraction(w)}) for u, v, w in edges])

    for gamma_str in ("0.3", "1.5", "2.5"):
        gamma_flt = float(gamma_str)
        gamma_dec = Decimal(gamma_str)
        gamma_frac = Fraction(gamma_str)

        expected_w = greedy_modularity_communities(
            G_flt, weight="weight", resolution=gamma_flt
        )
        assert (
            greedy_modularity_communities(G_dec, weight="weight", resolution=gamma_flt)
            == expected_w
        )
        assert (
            greedy_modularity_communities(G_dec, weight="weight", resolution=gamma_frac)
            == expected_w
        )
        assert (
            greedy_modularity_communities(G_flt, weight="weight", resolution=gamma_dec)
            == expected_w
        )
        assert (
            greedy_modularity_communities(G_frac, weight="weight", resolution=gamma_dec)
            == expected_w
        )

        expected_unw = greedy_modularity_communities(G_int, resolution=gamma_flt)
        assert (
            greedy_modularity_communities(G_int, resolution=gamma_dec) == expected_unw
        )

        if graph_cls is nx.Graph:
            assert (
                naive_greedy_modularity_communities(
                    G_dec, weight="weight", resolution=gamma_flt
                )
                == expected_w
            )
            assert (
                naive_greedy_modularity_communities(G_int, resolution=gamma_dec)
                == expected_unw
            )

    # Mixed Decimal and float edge weights (Decimal-first and float-first)
    G_mix_df = graph_cls(
        [
            (u, v, {"weight": Decimal(w) if i % 2 == 0 else float(w)})
            for i, (u, v, w) in enumerate(edges)
        ]
    )
    G_mix_fd = graph_cls(
        [
            (u, v, {"weight": float(w) if i % 2 == 0 else Decimal(w)})
            for i, (u, v, w) in enumerate(edges)
        ]
    )
    expected_mix = greedy_modularity_communities(G_flt, weight="weight", resolution=1.5)
    assert (
        greedy_modularity_communities(G_mix_df, weight="weight", resolution=1.5)
        == expected_mix
    )
    assert (
        greedy_modularity_communities(
            G_mix_fd, weight="weight", resolution=Decimal("1.5")
        )
        == expected_mix
    )

    # Non-finite resolution values (float and Decimal including sNaN) return singletons
    singletons = [frozenset({n}) for n in G_dec]
    for bad_res in (
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        assert (
            greedy_modularity_communities(G_dec, weight="weight", resolution=bad_res)
            == singletons
        )
        assert (
            greedy_modularity_communities(G_flt, weight="weight", resolution=bad_res)
            == singletons
        )
        assert greedy_modularity_communities(G_int, resolution=bad_res) == singletons


@pytest.mark.parametrize(
    "bad_val",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_greedy_modularity_communities_invalid_nonfinite_cutoff_and_best_n(bad_val):
    G = nx.barbell_graph(3, 0)
    with pytest.raises(ValueError, match="cutoff must be between"):
        greedy_modularity_communities(G, cutoff=bad_val)
    with pytest.raises(ValueError, match="best_n must be between"):
        greedy_modularity_communities(G, best_n=bad_val)


def _assert_valid_mid_merge(G, *, best_n=None, min_steps=1):
    from networkx.algorithms.community.modularity_max import (
        _greedy_modularity_communities_generator,
        _is_finite,
    )

    steps = list(_greedy_modularity_communities_generator(G, weight="weight"))
    assert len(steps) >= min_steps
    assert len(steps) % 2 == 1
    assert all(_is_finite(dq) for dq in steps[1::2])
    res = greedy_modularity_communities(G, weight="weight", best_n=best_n)
    assert all(isinstance(c, frozenset) for c in res)
    assert nx.community.is_partition(G, res)
    if best_n is not None:
        assert len(res) <= best_n
    return res


def test_greedy_modularity_communities_mid_merge_decimal_overflow():
    # 4-node default-context Decimal("1e500005") mid-merge overflow reproducer
    dec_edges = [
        (0, 1, {"weight": Decimal("1e500005")}),
        (1, 2, {"weight": Decimal("-1e500005")}),
        (2, 3, {"weight": Decimal("1")}),
    ]
    for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        G_dec = graph_cls(dec_edges)
        _assert_valid_mid_merge(G_dec, best_n=None)
        _assert_valid_mid_merge(G_dec, best_n=2)
        _assert_valid_mid_merge(G_dec.subgraph(G_dec), best_n=None)
        with localcontext() as ctx:
            ctx.traps[Overflow] = False
            _assert_valid_mid_merge(G_dec, best_n=None)
            _assert_valid_mid_merge(G_dec, best_n=2)


def test_greedy_modularity_communities_mid_merge_float_mapped_queue():
    # 10-node float 1e160 mid-merge overflow reproducer that previously
    # injected inf/NaN into MappedQueue and crashed with KeyError (best_n=None).
    G_flt = nx.Graph()
    G_flt.add_nodes_from(range(10))
    G_flt.add_weighted_edges_from(
        [
            (0, 1, 1e160),
            (0, 2, -1e160),
            (0, 3, -1.0),
            (0, 7, 2.0),
            (0, 6, 2.0),
            (1, 3, 2.0),
            (2, 3, 1.0),
            (3, 4, 1e160),
            (3, 5, -1e160),
            (3, 7, 2.0),
            (5, 6, 2.0),
            (6, 7, 1e160),
            (6, 8, -1e160),
            (7, 9, -1.0),
            (8, 9, -1.0),
        ]
    )
    res_none = greedy_modularity_communities(G_flt, weight="weight")
    assert all(isinstance(c, frozenset) for c in res_none)
    assert nx.community.is_partition(G_flt, res_none)
    _assert_valid_mid_merge(G_flt, best_n=None)
    _assert_valid_mid_merge(G_flt, best_n=2)


def test_greedy_modularity_communities_mid_merge_directed_degree_overflow():
    # DiGraph mid-merge overflow in dq_vw and in a[v] + a[u] / b[v] + b[u].
    # Node order ensures (+w_big, -w_big) cancel before w_one is summed so m != 0
    # and the generator genuinely enters the merge loop (len(steps) >= 3).
    for w_big, w_one in ((1e308, 1.0), (Decimal("6e999999"), Decimal("1"))):
        DG_a = nx.DiGraph()
        DG_a.add_nodes_from([0, 4, 1, 5, 2, 3])
        DG_a.add_weighted_edges_from(
            [
                (0, 2, w_big),
                (4, 2, -w_big),
                (1, 3, w_big),
                (5, 3, -w_big),
                (2, 3, w_one),
                (0, 1, w_one),
            ]
        )
        _assert_valid_mid_merge(DG_a, best_n=None, min_steps=3)
        _assert_valid_mid_merge(DG_a, best_n=2, min_steps=3)
        _assert_valid_mid_merge(DG_a.reverse(copy=True), best_n=None, min_steps=3)
        _assert_valid_mid_merge(DG_a.reverse(copy=True), best_n=2, min_steps=3)

        # Direct a[v] + a[u] overflow on forward graph and b[v] + b[u] overflow
        # on reversed graph after a finite first merge step.
        zero = w_one - w_one
        DG_deg = nx.DiGraph()
        DG_deg.add_nodes_from([0, 4, 1, 5, 6, 8, 2, 3, 7])
        DG_deg.add_weighted_edges_from(
            [
                (0, 2, w_big),
                (4, 2, -w_big),
                (1, 2, w_big),
                (5, 2, -w_big),
                (6, 7, w_one),
                (8, 7, -w_one),
                (3, 2, w_one),
                (0, 1, zero),
            ]
        )
        _assert_valid_mid_merge(DG_deg, best_n=None, min_steps=3)
        _assert_valid_mid_merge(DG_deg, best_n=2, min_steps=3)
        _assert_valid_mid_merge(DG_deg.reverse(copy=True), best_n=None, min_steps=3)
        _assert_valid_mid_merge(DG_deg.reverse(copy=True), best_n=2, min_steps=3)
