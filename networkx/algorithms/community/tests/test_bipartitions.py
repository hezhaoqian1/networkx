import math
from itertools import permutations

import pytest

import networkx as nx
from networkx.algorithms.community import (
    greedy_node_swap_bipartition,
    kernighan_lin_bisection,
    spectral_modularity_bipartition,
)


def assert_partition_equal(x, y):
    assert set(map(frozenset, x)) == set(map(frozenset, y))


def test_partition():
    G = nx.barbell_graph(3, 0)
    split = kernighan_lin_bisection(G)
    assert_partition_equal(split, [{0, 1, 2}, {3, 4, 5}])


def test_partition_argument():
    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    split = kernighan_lin_bisection(G, partition)
    assert_partition_equal(split, partition)


def test_partition_argument_non_integer_nodes():
    G = nx.Graph([("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")])
    partition = ({"A", "B"}, {"C", "D"})
    split = kernighan_lin_bisection(G, partition)
    assert_partition_equal(split, partition)


def test_seed_argument():
    G = nx.barbell_graph(3, 0)
    split = kernighan_lin_bisection(G, seed=1)
    assert_partition_equal(split, [{0, 1, 2}, {3, 4, 5}])


def test_non_disjoint_partition():
    with pytest.raises(nx.NetworkXError):
        G = nx.barbell_graph(3, 0)
        partition = ({0, 1, 2}, {2, 3, 4, 5})
        kernighan_lin_bisection(G, partition)


def test_kernighan_lin_too_many_blocks():
    with pytest.raises(nx.NetworkXError):
        G = nx.barbell_graph(3, 0)
        partition = ({0, 1}, {2}, {3, 4, 5})
        kernighan_lin_bisection(G, partition)


def test_multigraph():
    G = nx.cycle_graph(4)
    M = nx.MultiGraph(G.edges())
    M.add_edges_from(G.edges())
    M.remove_edge(1, 2)
    for labels in permutations(range(4)):
        mapping = dict(zip(M, labels))
        A, B = kernighan_lin_bisection(nx.relabel_nodes(M, mapping), seed=0)
        assert_partition_equal(
            [A, B], [{mapping[0], mapping[1]}, {mapping[2], mapping[3]}]
        )


def test_max_iter_argument():
    G = nx.Graph(
        [
            ("A", "B", {"weight": 1}),
            ("A", "C", {"weight": 2}),
            ("A", "D", {"weight": 3}),
            ("A", "E", {"weight": 2}),
            ("A", "F", {"weight": 4}),
            ("B", "C", {"weight": 1}),
            ("B", "D", {"weight": 4}),
            ("B", "E", {"weight": 2}),
            ("B", "F", {"weight": 1}),
            ("C", "D", {"weight": 3}),
            ("C", "E", {"weight": 2}),
            ("C", "F", {"weight": 1}),
            ("D", "E", {"weight": 4}),
            ("D", "F", {"weight": 3}),
            ("E", "F", {"weight": 2}),
        ]
    )
    partition = ({"A", "B", "C"}, {"D", "E", "F"})
    split = kernighan_lin_bisection(G, partition, max_iter=1)
    assert_partition_equal(split, ({"A", "F", "C"}, {"D", "E", "B"}))


def test_weight_function():
    G = nx.cycle_graph(4)

    def my_weight(u, v, d):
        if u == 2 and v == 3:
            return None
        return u + v

    split = kernighan_lin_bisection(G, weight=my_weight)
    assert_partition_equal(split, ({1, 2}, {0, 3}))


## Test Spectral Modularity Bipartition


def test_spectral_bipartition():
    pytest.importorskip("scipy")
    G = nx.barbell_graph(3, 0)
    split = nx.community.spectral_modularity_bipartition(G)
    soln = ({3, 4, 5}, {0, 1, 2})
    assert set(map(frozenset, split)) == set(map(frozenset, soln))


def test_karate_club():
    pytest.importorskip("scipy")
    G = nx.karate_club_graph()
    MrHi = {v for v, club in G.nodes.data("club") if club == "Mr. Hi"}
    Officer = {v for v, club in G.nodes.data("club") if club == "Officer"}
    split = nx.community.spectral_modularity_bipartition(G)

    # spectral method misplaces member 8
    MrHi.remove(8)
    Officer.add(8)
    soln = (MrHi, Officer)
    assert set(map(frozenset, split)) == set(map(frozenset, soln))


## Test Node Swap Greedy Bipartition


def test_greedy_bipartition():
    G = nx.barbell_graph(3, 0)
    split = nx.community.greedy_node_swap_bipartition(G)
    soln = ({0, 1, 2}, {3, 4, 5})
    assert set(map(frozenset, split)) == set(map(frozenset, soln))


def test_greedy_non_disjoint_partition():
    G = nx.barbell_graph(3, 0)
    split = ({0, 1, 2}, {2, 3, 4, 5})
    with pytest.raises(nx.NetworkXError):
        nx.community.greedy_node_swap_bipartition(G, init_split=split)


def test_greedy_node_swap_too_many_blocks():
    G = nx.barbell_graph(3, 0)
    split = ({0, 1}, {2}, {3, 4, 5})
    with pytest.raises(nx.NetworkXError):
        nx.community.greedy_node_swap_bipartition(G, init_split=split)


def test_greedy_multigraph_disallowed():
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.community.greedy_node_swap_bipartition(nx.MultiGraph())


def test_kernighan_lin_empty_and_singleton():
    assert kernighan_lin_bisection(nx.empty_graph(0)) == (set(), set())
    assert kernighan_lin_bisection(nx.empty_graph(1)) == ({0}, set())

    G = nx.path_graph(3)
    assert_partition_equal(
        kernighan_lin_bisection(G, partition=(set(), {0, 1, 2})),
        [set(), {0, 1, 2}],
    )
    assert_partition_equal(
        kernighan_lin_bisection(G, partition=({0, 1, 2}, set())),
        [{0, 1, 2}, set()],
    )


def test_kernighan_lin_selfloops():
    G = nx.Graph()
    G.add_weighted_edges_from(
        [
            (0, 1, 10),
            (2, 3, 10),
            (0, 2, 1),
            (0, 0, 100),
            (1, 1, 100),
            (2, 2, 100),
            (3, 3, 100),
        ]
    )
    split = kernighan_lin_bisection(G, partition=({0, 2}, {1, 3}))
    assert_partition_equal(split, [{0, 1}, {2, 3}])

    M = nx.MultiGraph()
    for _ in range(3):
        M.add_edge(0, 1)
        M.add_edge(2, 3)
    M.add_edge(0, 2)
    for u in range(4):
        for _ in range(10):
            M.add_edge(u, u)
    split_m = kernighan_lin_bisection(M, partition=({0, 2}, {1, 3}))
    assert_partition_equal(split_m, [{0, 1}, {2, 3}])


def test_kernighan_lin_generator_partition():
    G = nx.barbell_graph(3, 0)
    gen_blocks = (iter(b) for b in ([0, 1, 2], [3, 4, 5]))
    assert_partition_equal(
        kernighan_lin_bisection(G, partition=gen_blocks),
        [{0, 1, 2}, {3, 4, 5}],
    )

    tuple_of_gens = ((n for n in [0, 1, 2]), (n for n in [3, 4, 5]))
    assert_partition_equal(
        kernighan_lin_bisection(G, partition=tuple_of_gens),
        [{0, 1, 2}, {3, 4, 5}],
    )

    dup_gen = ((n for n in [0, 0, 1]), (n for n in [2, 3, 4, 5]))
    with pytest.raises(nx.NetworkXError):
        kernighan_lin_bisection(G, partition=dup_gen)

    with pytest.raises(nx.NetworkXError):
        kernighan_lin_bisection(G, partition=(0, 1))


def test_kernighan_lin_multigraph_none_weights():
    M = nx.MultiGraph()
    M.add_edge(0, 1, weight=10)
    M.add_edge(0, 1, weight=None)
    M.add_edge(2, 3, weight=10)
    M.add_edge(2, 3, weight=None)
    M.add_edge(0, 2, weight=None)
    M.add_edge(0, 2, weight=None)
    M.add_edge(1, 3, weight=1)
    split = kernighan_lin_bisection(M, partition=({0, 2}, {1, 3}), weight="weight")
    assert_partition_equal(split, [{0, 1}, {2, 3}])

    M2 = nx.MultiGraph()
    for _ in range(3):
        M2.add_edges_from([(0, 1, {None: 0}), (2, 3, {None: 0})])
    M2.add_edges_from([(0, 2, {None: 1000})])
    split2 = kernighan_lin_bisection(M2, partition=({0, 2}, {1, 3}), weight=None)
    assert_partition_equal(split2, [{0, 1}, {2, 3}])

    G = nx.barbell_graph(3, 0)
    for _, _, d in G.edges(data=True):
        d[None] = "non_numeric"
    split_g = kernighan_lin_bisection(G, partition=({0, 1, 3}, {2, 4, 5}), weight=None)
    assert_partition_equal(split_g, [{0, 1, 2}, {3, 4, 5}])


def test_spectral_bipartition_empty_and_edgeless():
    assert spectral_modularity_bipartition(nx.empty_graph(0)) == (set(), set())
    assert spectral_modularity_bipartition(nx.empty_graph(4)) == (set(), {0, 1, 2, 3})


def test_greedy_node_swap_edgeless():
    assert greedy_node_swap_bipartition(nx.empty_graph(0)) == (set(), set())

    G = nx.empty_graph(4)
    split = greedy_node_swap_bipartition(G)
    assert len(split) == 2
    assert nx.community.is_partition(G, split)

    init = ({0, 1}, {2, 3})
    assert_partition_equal(greedy_node_swap_bipartition(G, init_split=init), init)

    with pytest.raises(nx.NetworkXError):
        greedy_node_swap_bipartition(G, init_split=({0}, {1}))


def test_greedy_node_swap_directed_disallowed():
    with pytest.raises(nx.NetworkXNotImplemented):
        greedy_node_swap_bipartition(nx.DiGraph([(0, 1), (1, 2)]))
    with pytest.raises(nx.NetworkXNotImplemented):
        greedy_node_swap_bipartition(nx.DiGraph())


def test_greedy_node_swap_init_split_types():
    G = nx.barbell_graph(3, 0)
    expected = [{0, 1, 2}, {3, 4, 5}]

    split_fs = greedy_node_swap_bipartition(
        G, init_split=(frozenset({0, 1, 3}), frozenset({2, 4, 5}))
    )
    assert all(isinstance(c, set) for c in split_fs)
    assert_partition_equal(split_fs, expected)

    split_list = greedy_node_swap_bipartition(G, init_split=[[0, 1, 3], [2, 4, 5]])
    assert_partition_equal(split_list, expected)

    gen_split = ((n for n in b) for b in ([0, 1, 3], [2, 4, 5]))
    assert_partition_equal(
        greedy_node_swap_bipartition(G, init_split=gen_split), expected
    )

    with pytest.raises(nx.NetworkXError):
        greedy_node_swap_bipartition(G, init_split=[[0, 0, 1], [2, 3, 4, 5]])

    with pytest.raises(nx.NetworkXError):
        greedy_node_swap_bipartition(G, init_split=42)

    with pytest.raises(nx.NetworkXError):
        greedy_node_swap_bipartition(G, init_split=(0, 1))


def test_greedy_node_swap_selfloops_and_weight_attr():
    G = nx.path_graph(4)
    G.add_edges_from([(u, u) for u in G])
    init = ({0, 2}, {1, 3})

    # Verify exact single-node swap delta modularity parity with self-loops
    m = G.number_of_edges()
    G_degree = dict(G.degree)
    left, right = init
    leftd = sum(G_degree[n] for n in left)
    rightd = sum(G_degree[n] for n in right)
    base_mod = nx.community.modularity(G, init, weight=None)
    for n in G:
        if n in left:
            in_comm, out_comm, in_deg, out_deg = left, right, leftd, rightd
        else:
            in_comm, out_comm, in_deg, out_deg = right, left, rightd, leftd
        d_eii = -(len(G[n].keys() & in_comm) - (n in G[n])) / m
        d_ejj = len(G[n].keys() & out_comm) / m
        deg = G_degree[n]
        d_sum_ai = (deg / (2 * m**2)) * (in_deg - out_deg - deg)
        swapped = (in_comm - {n}, out_comm | {n})
        exact_delta = nx.community.modularity(G, swapped, weight=None) - base_mod
        assert math.isclose(
            d_eii + d_ejj + d_sum_ai, exact_delta, rel_tol=0, abs_tol=1e-12
        )

    # Without the self-loop fix, d_eii drifts by -1/m and stays stuck at init
    split = greedy_node_swap_bipartition(G, init_split=init)
    assert_partition_equal(split, [{0, 1}, {2, 3}])

    # Unweighted greedy_node_swap_bipartition must ignore edge "weight" attributes
    H_nan = nx.barbell_graph(3, 0)
    for _, _, d in H_nan.edges(data=True):
        d["weight"] = float("nan")
    split_nan = greedy_node_swap_bipartition(H_nan, init_split=({0, 1, 3}, {2, 4, 5}))
    assert_partition_equal(split_nan, [{0, 1, 2}, {3, 4, 5}])

    H_str = nx.barbell_graph(3, 0)
    for _, _, d in H_str.edges(data=True):
        d["weight"] = "heavy"
    split_str = greedy_node_swap_bipartition(H_str, init_split=({0, 1, 3}, {2, 4, 5}))
    assert_partition_equal(split_str, [{0, 1, 2}, {3, 4, 5}])


@pytest.mark.parametrize(
    "bad_weight",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "bad",
    ],
)
def test_kernighan_lin_nonfinite_and_invalid_weights(bad_weight):
    import warnings

    G = nx.Graph([(0, 1, {"weight": bad_weight}), (1, 2, {"weight": 1})])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(nx.NetworkXError):
            kernighan_lin_bisection(G, seed=1)

    M = nx.MultiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 1, {"weight": bad_weight}),
            (1, 2, {"weight": 1}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(nx.NetworkXError):
            kernighan_lin_bisection(M, seed=1)

    # Callable returning non-finite must also raise NetworkXError
    G_call = nx.path_graph(4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(nx.NetworkXError):
            kernighan_lin_bisection(
                G_call,
                weight=lambda u, v, d: bad_weight if (u, v) in {(0, 1), (1, 0)} else 1,
                seed=1,
            )


def test_kernighan_lin_decimal_and_special_weights():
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
                kernighan_lin_bisection(G, seed=1)

    # Valid Decimal, negative, zero, disconnected, and self-loops work cleanly
    G_dec = nx.Graph(
        [
            (0, 1, {"weight": Decimal("10.5")}),
            (2, 3, {"weight": Decimal("10.5")}),
            (0, 2, {"weight": Decimal("0")}),
            (1, 3, {"weight": Decimal("-1.5")}),
            (0, 0, {"weight": Decimal("5")}),
        ]
    )
    split = kernighan_lin_bisection(G_dec, partition=({0, 2}, {1, 3}))
    assert_partition_equal(split, [{0, 1}, {2, 3}])

    # Unweighted (weight=None) ignores NaN attributes
    G_unw = nx.barbell_graph(3, 0)
    for _, _, d in G_unw.edges(data=True):
        d["weight"] = float("nan")
    split_unw = kernighan_lin_bisection(G_unw, weight=None, seed=1)
    assert_partition_equal(split_unw, [{0, 1, 2}, {3, 4, 5}])


def test_kernighan_lin_narrow_numpy_weights():
    import warnings

    np = pytest.importorskip("numpy")

    # Simple graph with int8(100): 2 * wt in swap update would wrap in int8
    G = nx.Graph(
        [
            (0, 1, {"weight": np.int8(100)}),
            (2, 3, {"weight": np.int8(100)}),
            (0, 2, {"weight": np.int8(1)}),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        split = kernighan_lin_bisection(G, partition=({0, 2}, {1, 3}))
    assert_partition_equal(split, [{0, 1}, {2, 3}])

    # MultiGraph with parallel int8(100) and float16(40000) must not wrap/overflow
    for wt in (np.int8(100), np.float16(40000)):
        M = nx.MultiGraph(
            [
                (0, 1, {"weight": wt}),
                (0, 1, {"weight": wt}),
                (2, 3, {"weight": wt}),
                (2, 3, {"weight": wt}),
                (0, 2, {"weight": type(wt)(1)}),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            split_m = kernighan_lin_bisection(M, partition=({0, 2}, {1, 3}))
        assert_partition_equal(split_m, [{0, 1}, {2, 3}])


def test_kernighan_lin_large_int_weights():
    edges = [
        (0, 1, {"weight": 10**400}),
        (2, 3, {"weight": 10**400}),
        (0, 2, {"weight": 1}),
    ]
    G = nx.Graph(edges)
    M = nx.MultiGraph(edges)
    split_g = kernighan_lin_bisection(G, partition=({0, 2}, {1, 3}))
    split_m = kernighan_lin_bisection(M, partition=({0, 2}, {1, 3}))
    assert_partition_equal(split_g, [{0, 1}, {2, 3}])
    assert_partition_equal(split_m, split_g)


@pytest.mark.parametrize(
    ("heavy", "light"),
    [
        ("1e400", "1e399"),
        ("1e-400", "1e-401"),
    ],
)
def test_kernighan_lin_extreme_decimal_weights(heavy, light):
    from decimal import Decimal

    w_heavy, w_light = Decimal(heavy), Decimal(light)
    edges = [
        (0, 1, {"weight": w_heavy}),
        (2, 3, {"weight": w_heavy}),
        (0, 2, {"weight": w_light}),
    ]
    G = nx.Graph(edges)
    M = nx.MultiGraph(
        edges + [(0, 1, {"weight": w_heavy}), (2, 3, {"weight": w_heavy})]
    )
    assert_partition_equal(
        kernighan_lin_bisection(G, partition=({0, 2}, {1, 3})), [{0, 1}, {2, 3}]
    )
    assert_partition_equal(
        kernighan_lin_bisection(M, partition=({0, 2}, {1, 3})), [{0, 1}, {2, 3}]
    )


def test_kernighan_lin_extreme_fraction_and_mixed_weights():
    from decimal import Decimal
    from fractions import Fraction

    for w_heavy, w_light in [
        (Fraction(10**400, 1), Fraction(10**399, 1)),
        (Fraction(1, 10**400), Fraction(1, 10**401)),
    ]:
        edges = [
            (0, 1, {"weight": w_heavy}),
            (2, 3, {"weight": w_heavy}),
            (0, 2, {"weight": w_light}),
        ]
        G = nx.Graph(edges)
        M = nx.MultiGraph(
            edges + [(0, 1, {"weight": w_heavy}), (2, 3, {"weight": w_heavy})]
        )
        assert_partition_equal(
            kernighan_lin_bisection(G, partition=({0, 2}, {1, 3})), [{0, 1}, {2, 3}]
        )
        assert_partition_equal(
            kernighan_lin_bisection(M, partition=({0, 2}, {1, 3})), [{0, 1}, {2, 3}]
        )

    # Mixed Decimal + float and Decimal + int (missing attr) must not crash
    for w_light in (1.5, 1):
        G_mix = nx.Graph(
            [
                (0, 1, {"weight": Decimal("10.5")}),
                (2, 3, {"weight": Decimal("10.5")}),
                (0, 2, {"weight": w_light}),
            ]
        )
        assert_partition_equal(
            kernighan_lin_bisection(G_mix, partition=({0, 2}, {1, 3})),
            [{0, 1}, {2, 3}],
        )

    G_mix_big = nx.Graph(
        [
            (0, 1, {"weight": Decimal("1e400")}),
            (2, 3, {"weight": Decimal("1e400")}),
            (0, 2, {"weight": 1.0}),
        ]
    )
    assert_partition_equal(
        kernighan_lin_bisection(G_mix_big, partition=({0, 2}, {1, 3})),
        [{0, 1}, {2, 3}],
    )

    M_mix = nx.MultiGraph(
        [
            (0, 1, {"weight": Decimal("10.5")}),
            (0, 1, {"weight": 1.5}),
            (2, 3, {"weight": Decimal("10.5")}),
            (2, 3, {"weight": 1.5}),
            (0, 2, {"weight": 1.0}),
        ]
    )
    assert_partition_equal(
        kernighan_lin_bisection(M_mix, partition=({0, 2}, {1, 3})),
        [{0, 1}, {2, 3}],
    )


@pytest.mark.parametrize("scale", [1e308, 5e-324])
def test_kernighan_lin_extreme_float_weights_parity(scale):
    G_ref = nx.barbell_graph(4, 0)
    G_ext = nx.barbell_graph(4, 0)
    for u, v in G_ref.edges():
        G_ref[u][v]["weight"] = 1.0
        G_ext[u][v]["weight"] = scale

    for seed in range(5):
        split_ref = kernighan_lin_bisection(G_ref, seed=seed)
        split_ext = kernighan_lin_bisection(G_ext, seed=seed)
        assert_partition_equal(split_ext, split_ref)

    # MultiGraph with parallel 1e308 edges summing above float max
    M = nx.MultiGraph(
        [
            (0, 1, {"weight": scale}),
            (0, 1, {"weight": scale}),
            (2, 3, {"weight": scale}),
            (2, 3, {"weight": scale}),
            (0, 2, {"weight": scale}),
        ]
    )
    assert_partition_equal(
        kernighan_lin_bisection(M, partition=({0, 2}, {1, 3})),
        [{0, 1}, {2, 3}],
    )


def test_kernighan_lin_all_zero_mixed_decimal_weights():
    from decimal import Decimal
    from fractions import Fraction

    # Mixed Decimal("0") with float 0.0 and Fraction(0, 1) must not raise TypeError
    for other_zero in (0.0, Fraction(0, 1)):
        G = nx.Graph(
            [
                (0, 1, {"weight": Decimal("0")}),
                (0, 2, {"weight": other_zero}),
                (1, 3, {"weight": Decimal("0")}),
                (2, 3, {"weight": other_zero}),
            ]
        )
        split = kernighan_lin_bisection(G, partition=({0, 2}, {1, 3}))
        assert nx.community.is_partition(G, split)

    # Cancelling MultiGraph 1e308 / -1e308 (both direct 0.0 and overflow-fallback Fraction(0))
    # combined with Decimal("0")
    M1 = nx.MultiGraph(
        [
            (0, 1, {"weight": 1e308}),
            (0, 1, {"weight": -1e308}),
            (0, 2, {"weight": Decimal("0")}),
            (2, 3, {"weight": Decimal("0")}),
        ]
    )
    split_m1 = kernighan_lin_bisection(M1, partition=({0, 2}, {1, 3}))
    assert nx.community.is_partition(M1, split_m1)

    M2 = nx.MultiGraph(
        [
            (0, 1, {"weight": 1e308}),
            (0, 1, {"weight": 1e308}),
            (0, 1, {"weight": -1e308}),
            (0, 1, {"weight": -1e308}),
            (0, 2, {"weight": Decimal("0")}),
            (2, 3, {"weight": Decimal("0")}),
        ]
    )
    split_m2 = kernighan_lin_bisection(M2, partition=({0, 2}, {1, 3}))
    assert nx.community.is_partition(M2, split_m2)


def test_bipartitions_decimal_float_operation_trap():
    import decimal
    from decimal import Decimal
    from fractions import Fraction

    # Pure Decimal (ordinary, 1e200, 1e-200) and mixed Decimal + int / Fraction / float
    # on Graph and MultiGraph with self-loops and disconnected nodes
    weight_cases = [
        (Decimal("10"), Decimal("1")),
        (Decimal("1e200"), Decimal("1e199")),
        (Decimal("1e-200"), Decimal("1e-201")),
        (Decimal("10"), 1),
        (Decimal("10"), Fraction(1, 2)),
        (Decimal("1e200"), Fraction(1, 2)),
        (Decimal("1e-200"), Fraction(1, 10**201)),
        (Decimal("10"), 1.5),
        (1.5, Decimal("10")),
        (Decimal("1e200"), 1.0),
        (1.0, Decimal("1e200")),
        (Decimal("1e-200"), 1e-201),
    ]
    for w_heavy, w_light in weight_cases:
        if w_heavy == 1.5 or w_heavy == 1.0:
            # Swapped order still keeps heavy edges inside {0, 1} and {2, 3}
            edges = [
                (0, 2, {"w": w_heavy}),
                (0, 1, {"w": w_light}),
                (2, 3, {"w": w_light}),
                (0, 0, {"w": w_light}),
            ]
        else:
            edges = [
                (0, 1, {"w": w_heavy}),
                (2, 3, {"w": w_heavy}),
                (0, 2, {"w": w_light}),
                (0, 0, {"w": w_heavy}),
            ]
        for graph_cls in (nx.Graph, nx.MultiGraph):
            G = graph_cls(edges)
            if graph_cls is nx.MultiGraph:
                G.add_edge(
                    0, 1, w=w_light if (w_heavy == 1.5 or w_heavy == 1.0) else w_heavy
                )
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                split = kernighan_lin_bisection(
                    G, partition=({0, 2}, {1, 3}), weight="w"
                )
            assert_partition_equal(split, [{0, 1}, {2, 3}])

    # Disconnected MultiGraph with parallel mixed Decimal + Fraction edge
    M_disc = nx.MultiGraph(
        [
            (0, 1, {"w": Decimal("10")}),
            (0, 1, {"w": Fraction(1, 2)}),
            (2, 3, {"w": Decimal("10")}),
            (2, 3, {"w": Fraction(1, 2)}),
            (0, 2, {"w": Decimal("1")}),
        ]
    )
    M_disc.add_nodes_from([4, 5])
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        split_d = kernighan_lin_bisection(
            M_disc, partition=({0, 2, 4}, {1, 3, 5}), weight="w"
        )
    assert nx.community.is_partition(M_disc, split_d)

    # greedy_node_swap_bipartition and spectral_modularity_bipartition with Decimal + Fraction attrs
    G_barbell = nx.barbell_graph(3, 0)
    for idx, (u, v) in enumerate(G_barbell.edges()):
        G_barbell[u][v]["weight"] = Decimal("2") if idx % 2 == 0 else Fraction(3, 2)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        split_g = greedy_node_swap_bipartition(
            G_barbell, init_split=({0, 1, 3}, {2, 4, 5})
        )
    assert_partition_equal(split_g, [{0, 1, 2}, {3, 4, 5}])

    pytest.importorskip("scipy")
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        split_s = spectral_modularity_bipartition(G_barbell)
    assert_partition_equal(split_s, [{0, 1, 2}, {3, 4, 5}])
