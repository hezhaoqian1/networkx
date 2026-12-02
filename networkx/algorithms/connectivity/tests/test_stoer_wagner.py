import decimal
from decimal import Decimal
from fractions import Fraction
from itertools import chain

import pytest

import networkx as nx


def _check_partition(G, cut_value, partition, weight):
    assert isinstance(partition, tuple)
    assert len(partition) == 2
    assert isinstance(partition[0], list)
    assert isinstance(partition[1], list)
    assert len(partition[0]) > 0
    assert len(partition[1]) > 0
    assert sum(map(len, partition)) == len(G)
    assert set(chain.from_iterable(partition)) == set(G)
    partition = tuple(map(set, partition))
    w = 0
    for u, v, e in G.edges(data=True):
        if (u in partition[0]) == (v in partition[1]):
            w += e.get(weight, 1)
    assert w == cut_value


def _test_stoer_wagner(G, answer, weight="weight"):
    cut_value, partition = nx.stoer_wagner(G, weight, heap=nx.utils.PairingHeap)
    assert cut_value == answer
    _check_partition(G, cut_value, partition, weight)
    cut_value, partition = nx.stoer_wagner(G, weight, heap=nx.utils.BinaryHeap)
    assert cut_value == answer
    _check_partition(G, cut_value, partition, weight)


def test_graph1():
    G = nx.Graph()
    G.add_edge("x", "a", weight=3)
    G.add_edge("x", "b", weight=1)
    G.add_edge("a", "c", weight=3)
    G.add_edge("b", "c", weight=5)
    G.add_edge("b", "d", weight=4)
    G.add_edge("d", "e", weight=2)
    G.add_edge("c", "y", weight=2)
    G.add_edge("e", "y", weight=3)
    _test_stoer_wagner(G, 4)


def test_graph2():
    G = nx.Graph()
    G.add_edge("x", "a")
    G.add_edge("x", "b")
    G.add_edge("a", "c")
    G.add_edge("b", "c")
    G.add_edge("b", "d")
    G.add_edge("d", "e")
    G.add_edge("c", "y")
    G.add_edge("e", "y")
    _test_stoer_wagner(G, 2)


def test_graph3():
    # Source:
    # Stoer, M. and Wagner, F. (1997). "A simple min-cut algorithm". Journal of
    # the ACM 44 (4), 585-591.
    G = nx.Graph()
    G.add_edge(1, 2, weight=2)
    G.add_edge(1, 5, weight=3)
    G.add_edge(2, 3, weight=3)
    G.add_edge(2, 5, weight=2)
    G.add_edge(2, 6, weight=2)
    G.add_edge(3, 4, weight=4)
    G.add_edge(3, 7, weight=2)
    G.add_edge(4, 7, weight=2)
    G.add_edge(4, 8, weight=2)
    G.add_edge(5, 6, weight=3)
    G.add_edge(6, 7, weight=1)
    G.add_edge(7, 8, weight=3)
    _test_stoer_wagner(G, 4)


def test_weight_name():
    G = nx.Graph()
    G.add_edge(1, 2, weight=1, cost=8)
    G.add_edge(1, 3, cost=2)
    G.add_edge(2, 3, cost=4)
    _test_stoer_wagner(G, 6, weight="cost")


def test_exceptions():
    G = nx.Graph()
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G.add_node(1)
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G.add_node(2)
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G.add_edge(1, 2, weight=-2)
    pytest.raises(nx.NetworkXError, nx.stoer_wagner, G)
    G = nx.DiGraph()
    pytest.raises(nx.NetworkXNotImplemented, nx.stoer_wagner, G)
    G = nx.MultiGraph()
    pytest.raises(nx.NetworkXNotImplemented, nx.stoer_wagner, G)
    G = nx.MultiDiGraph()
    pytest.raises(nx.NetworkXNotImplemented, nx.stoer_wagner, G)


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_inf_weights(heap):
    G = nx.Graph()
    G.add_edge(0, 1, weight=float("inf"))
    G.add_edge(1, 2, weight=float("inf"))
    G.add_edge(0, 2, weight=float("inf"))
    cut_value, partition = nx.stoer_wagner(G, heap=heap)
    assert cut_value == float("inf")
    _check_partition(G, cut_value, partition, "weight")

    G_mixed = nx.Graph()
    G_mixed.add_edge(0, 1, weight=float("inf"))
    G_mixed.add_edge(1, 2, weight=3)
    G_mixed.add_edge(0, 2, weight=4)
    cut_value, partition = nx.stoer_wagner(G_mixed, heap=heap)
    assert cut_value == 7
    _check_partition(G_mixed, cut_value, partition, "weight")


@pytest.mark.parametrize("nan_val", (float("nan"), Decimal("NaN"), Decimal("sNaN")))
def test_nan_weights(nan_val):
    G = nx.Graph()
    G.add_edge(0, 1, weight=nan_val)
    G.add_edge(1, 2, weight=1)
    with pytest.raises(nx.NetworkXError, match="NaN"):
        nx.stoer_wagner(G)


@pytest.mark.parametrize(
    ("dtype_name", "val", "expected"),
    [
        ("uint8", 200, 400),
        ("int8", 100, 200),
        ("bool_", True, 2),
    ],
)
def test_numpy_fixed_width_weights(dtype_name, val, expected):
    np = pytest.importorskip("numpy")
    dtype = getattr(np, dtype_name)
    G = nx.Graph()
    G.add_edge(0, 1, weight=dtype(val))
    G.add_edge(1, 2, weight=dtype(val))
    G.add_edge(0, 2, weight=dtype(val))
    for heap in (nx.utils.BinaryHeap, nx.utils.PairingHeap):
        cut_value, partition = nx.stoer_wagner(G, heap=heap)
        assert cut_value == expected
        assert len(partition) == 2
        assert set(chain.from_iterable(partition)) == {0, 1, 2}


def test_weight_none_and_zero_weights():
    G = nx.Graph([(0, 1), (1, 2), (0, 2)])
    for u, v in G.edges():
        G[u][v]["weight"] = 10
        G[u][v][None] = 10
    for heap in (nx.utils.BinaryHeap, nx.utils.PairingHeap):
        cut_value, partition = nx.stoer_wagner(G, weight=None, heap=heap)
        assert cut_value == 2
        assert set(chain.from_iterable(partition)) == {0, 1, 2}

    G_zero = nx.Graph()
    G_zero.add_edge(0, 1, weight=0)
    G_zero.add_edge(1, 2, weight=5)
    G_zero.add_edge(0, 2, weight=0)
    _test_stoer_wagner(G_zero, 0)

    G_none_single = nx.Graph()
    G_none_single.add_edge(0, 1, weight=None)
    with pytest.raises(nx.NetworkXError, match="None"):
        nx.stoer_wagner(G_none_single)

    G_none_val = nx.Graph([(0, 1, {"weight": None}), (1, 2, {"weight": 2})])
    with pytest.raises(nx.NetworkXError, match="None"):
        nx.stoer_wagner(G_none_val)
    for heap in (nx.utils.BinaryHeap, nx.utils.PairingHeap):
        cut_value, partition = nx.stoer_wagner(G_none_val, weight=None, heap=heap)
        assert cut_value == 1
        assert set(chain.from_iterable(partition)) == {0, 1, 2}


def _exact_cut_weight(G, partition, weight="weight"):
    s0, s1 = map(set, partition)
    assert s0 and s1 and s0.isdisjoint(s1) and (s0 | s1) == set(G)
    total = Fraction(0)
    for u, v, d in G.edges(data=True):
        if u != v and (u in s0) != (v in s0):
            w = d.get(weight, 1)
            total += Fraction(w)
    return total


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_extreme_float_overflow_min_cut(heap):
    # K4 minus (2, 3) with weight 1e308: optimal cuts are {2} or {3} (2 edges),
    # whereas {0}, {1}, and balanced cuts cross 3 edges.
    G = nx.Graph()
    G.add_weighted_edges_from(
        [
            (0, 1, 1e308),
            (0, 2, 1e308),
            (1, 2, 1e308),
            (0, 3, 1e308),
            (1, 3, 1e308),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G, heap=heap)
    expected = 2 * Fraction(1e308)
    assert isinstance(cut_value, int)
    assert cut_value == expected
    assert _exact_cut_weight(G, partition) == expected
    parts = {frozenset(p) for p in partition}
    assert parts in (
        {frozenset({2}), frozenset({0, 1, 3})},
        {frozenset({3}), frozenset({0, 1, 2})},
    )

    # Two 1e308 triangles linked by a single 1e308 bridge: total overflows float64,
    # while optimal cut is a single 1e308 edge that fits in float64.
    G_bridge = nx.Graph()
    G_bridge.add_weighted_edges_from(
        [
            (0, 1, 1e308),
            (1, 2, 1e308),
            (0, 2, 1e308),
            (2, 3, 1e308),
            (3, 4, 1e308),
            (4, 5, 1e308),
            (3, 5, 1e308),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G_bridge, heap=heap)
    assert isinstance(cut_value, float)
    assert cut_value == 1e308
    assert {frozenset(p) for p in partition} == {
        frozenset({0, 1, 2}),
        frozenset({3, 4, 5}),
    }


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_mixed_large_int_and_float_no_overflow_or_absorption(heap):
    # 10**400 + 1.0 must not raise OverflowError.
    G_ovf = nx.Graph(
        [
            (0, 1, {"weight": 10**400}),
            (1, 2, {"weight": 10**400}),
            (0, 2, {"weight": 1.0}),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G_ovf, heap=heap)
    assert cut_value == 10**400 + 1
    assert isinstance(cut_value, int)
    assert _exact_cut_weight(G_ovf, partition) == 10**400 + 1

    G_ovf_small_cut = nx.Graph(
        [
            (0, 1, {"weight": 10**400}),
            (1, 2, {"weight": 1.5}),
            (0, 2, {"weight": 0.5}),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G_ovf_small_cut, heap=heap)
    assert cut_value == 2.0
    assert _exact_cut_weight(G_ovf_small_cut, partition) == 2

    # 10**20 + 1.0 vs 10**20 + 2.0 must not absorb +1.0 / +2.0 in float64.
    G_abs = nx.Graph(
        [
            (0, 1, {"weight": 10**20}),
            (0, 2, {"weight": 10**20}),
            (1, 2, {"weight": 2.0}),
            (0, 3, {"weight": 10**20}),
            (1, 3, {"weight": 1.0}),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G_abs, heap=heap)
    assert cut_value == 10**20 + 1
    assert {frozenset(p) for p in partition} == {
        frozenset({3}),
        frozenset({0, 1, 2}),
    }

    # Mixed 10**20 + 0.5 vs 10**20 + 1.0 keeps exact fractional cut value.
    G_abs_half = nx.Graph(
        [
            (0, 1, {"weight": 10**20}),
            (0, 2, {"weight": 10**20}),
            (1, 2, {"weight": 1.0}),
            (0, 3, {"weight": 10**20}),
            (1, 3, {"weight": 0.5}),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G_abs_half, heap=heap)
    assert cut_value == Fraction(2 * 10**20 + 1, 2)
    assert {frozenset(p) for p in partition} == {
        frozenset({3}),
        frozenset({0, 1, 2}),
    }

    # Huge int mixed with +inf edge must not raise OverflowError.
    G_big_inf = nx.Graph(
        [
            (0, 1, {"weight": float("inf")}),
            (1, 2, {"weight": 10**400}),
            (0, 2, {"weight": 1}),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G_big_inf, heap=heap)
    assert cut_value == 10**400 + 1
    assert isinstance(cut_value, int)
    assert {frozenset(p) for p in partition} == {
        frozenset({2}),
        frozenset({0, 1}),
    }


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_decimal_multi_scale_and_float_operation_trap(heap):
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        G = nx.Graph(
            [
                (0, 1, {"weight": Decimal("1e30")}),
                (0, 2, {"weight": Decimal("1e30")}),
                (1, 2, {"weight": Decimal("2")}),
                (0, 3, {"weight": Decimal("1e30")}),
                (1, 3, {"weight": Decimal("1")}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G, heap=heap)
        assert isinstance(cut_value, Decimal)
        assert cut_value == Decimal("1000000000000000000000000000001")
        assert {frozenset(p) for p in partition} == {
            frozenset({3}),
            frozenset({0, 1, 2}),
        }

        # Decimal with Infinity edge alongside multi-scale finite Decimal edges.
        G_inf = nx.Graph(
            [
                (0, 1, {"weight": Decimal("Infinity")}),
                (0, 2, {"weight": Decimal("1e30")}),
                (1, 2, {"weight": Decimal("0.5")}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G_inf, heap=heap)
        assert isinstance(cut_value, Decimal)
        assert cut_value == Decimal("1000000000000000000000000000000.5")
        assert {frozenset(p) for p in partition} == {
            frozenset({2}),
            frozenset({0, 1}),
        }

        # All Decimal('Infinity') triangle.
        G_all_inf = nx.Graph(
            [
                (0, 1, {"weight": Decimal("Infinity")}),
                (1, 2, {"weight": Decimal("Infinity")}),
                (0, 2, {"weight": Decimal("Infinity")}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G_all_inf, heap=heap)
        assert isinstance(cut_value, Decimal)
        assert cut_value.is_infinite() and cut_value > 0

        # Ultra-huge Decimal exponent (>1000) handled without materializing giant Fraction.
        G_huge_exp = nx.Graph(
            [
                (0, 1, {"weight": Decimal("1e5000")}),
                (0, 2, {"weight": Decimal("1e5000")}),
                (1, 2, {"weight": Decimal("2")}),
                (0, 3, {"weight": Decimal("1e5000")}),
                (1, 3, {"weight": Decimal("1")}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G_huge_exp, heap=heap)
        assert isinstance(cut_value, Decimal)
        assert {frozenset(p) for p in partition} == {
            frozenset({3}),
            frozenset({0, 1, 2}),
        }
        assert cut_value == Decimal("1" + "0" * 4999 + "1")


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_numpy_longdouble_extreme_no_warning(heap):
    np = pytest.importorskip("numpy")
    w = np.longdouble(1e308)
    G = nx.Graph(
        [
            (0, 1, {"weight": w}),
            (0, 2, {"weight": w}),
            (1, 2, {"weight": w}),
            (0, 3, {"weight": w}),
            (1, 3, {"weight": w}),
        ]
    )
    cut_value, partition = nx.stoer_wagner(G, heap=heap)
    expected = 2 * Fraction(float(w))
    assert isinstance(cut_value, int)
    assert cut_value == expected
    parts = {frozenset(p) for p in partition}
    assert parts in (
        {frozenset({2}), frozenset({0, 1, 3})},
        {frozenset({3}), frozenset({0, 1, 2})},
    )


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_mixed_decimal_and_fraction_weights(heap):
    from time import perf_counter

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # Small-exponent Decimal mixed with Fraction (dec_needs_exact is False).
        G = nx.Graph(
            [
                (0, 1, {"weight": Decimal("1.5")}),
                (1, 2, {"weight": Fraction(1, 3)}),
                (0, 2, {"weight": Decimal("10")}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G, heap=heap)
        assert isinstance(cut_value, Fraction)
        assert cut_value == Fraction(11, 6)
        assert _exact_cut_weight(G, partition) == Fraction(11, 6)
        assert {frozenset(p) for p in partition} == {
            frozenset({1}),
            frozenset({0, 2}),
        }

        # Decimal('Infinity') mixed with Fraction (finite min-cut vs infinite min-cut).
        G_inf_fin = nx.Graph(
            [
                (0, 1, {"weight": Decimal("Infinity")}),
                (1, 2, {"weight": Fraction(1, 3)}),
                (0, 2, {"weight": Fraction(1, 2)}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G_inf_fin, heap=heap)
        assert isinstance(cut_value, Fraction)
        assert cut_value == Fraction(5, 6)
        assert {frozenset(p) for p in partition} == {
            frozenset({2}),
            frozenset({0, 1}),
        }

        G_inf_all = nx.Graph(
            [
                (0, 1, {"weight": Decimal("Infinity")}),
                (1, 2, {"weight": Decimal("Infinity")}),
                (0, 2, {"weight": Fraction(1, 3)}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G_inf_all, heap=heap)
        assert isinstance(cut_value, Decimal)
        assert cut_value.is_infinite() and cut_value > 0

        # Huge-exponent Decimal (>1000) mixed with Fraction must not materialize a giant Fraction.
        G_huge = nx.Graph(
            [
                (0, 1, {"weight": Decimal("1e5000")}),
                (1, 2, {"weight": Fraction(1, 3)}),
                (0, 2, {"weight": Decimal("1")}),
            ]
        )
        t0 = perf_counter()
        cut_value, partition = nx.stoer_wagner(G_huge, heap=heap)
        assert perf_counter() - t0 < 0.5
        assert isinstance(cut_value, Decimal)
        assert {frozenset(p) for p in partition} == {
            frozenset({2}),
            frozenset({0, 1}),
        }
        assert abs(cut_value - Decimal("1.333333333333333333333333333")) < Decimal(
            "1e-25"
        )

        # Huge Decimal("1e2000") mixed with terminating Fraction(1, 2).
        G_huge_half = nx.Graph(
            [
                (0, 1, {"weight": Decimal("1e2000")}),
                (1, 2, {"weight": Fraction(1, 2)}),
                (0, 2, {"weight": Decimal("1")}),
            ]
        )
        t0 = perf_counter()
        cv_h, part_h = nx.stoer_wagner(G_huge_half, heap=heap)
        assert perf_counter() - t0 < 0.5
        assert isinstance(cv_h, Decimal)
        assert cv_h == Decimal("1.5")
        assert {frozenset(p) for p in part_h} == {
            frozenset({2}),
            frozenset({0, 1}),
        }


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_mixed_decimal_and_float_weights(heap):
    from time import perf_counter

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # Small mixed Decimal + float (must not raise TypeError or FloatOperation)
        G = nx.Graph(
            [
                (0, 1, {"weight": Decimal("1.5")}),
                (1, 2, {"weight": 2.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        cut_value, partition = nx.stoer_wagner(G, heap=heap)
        assert isinstance(cut_value, Decimal)
        assert cut_value == Decimal("2.5")
        assert {frozenset(p) for p in partition} == {
            frozenset({0}),
            frozenset({1, 2}),
        }

        # Exact binary float vs Decimal discrimination: Decimal("0.1") < float(0.1)
        G_bin = nx.Graph(
            [
                (0, 1, {"weight": Decimal("10")}),
                (0, 2, {"weight": Decimal("0.1")}),
                (1, 2, {"weight": 10.0}),
                (0, 3, {"weight": 10.0}),
                (1, 3, {"weight": 0.1}),
            ]
        )
        cv_b, part_b = nx.stoer_wagner(G_bin, heap=heap)
        assert isinstance(cv_b, Decimal)
        assert cv_b == Decimal("10.1")
        assert {frozenset(p) for p in part_b} == {
            frozenset({2}),
            frozenset({0, 1, 3}),
        }

        # Huge Decimal("1e5000") + float under FloatOperation trap
        G_big_f = nx.Graph(
            [
                (0, 1, {"weight": Decimal("1e5000")}),
                (1, 2, {"weight": 2.0}),
                (0, 2, {"weight": Decimal("1")}),
            ]
        )
        t0 = perf_counter()
        cv_big, part_big = nx.stoer_wagner(G_big_f, heap=heap)
        assert perf_counter() - t0 < 0.5
        assert isinstance(cv_big, Decimal)
        assert cv_big == Decimal("3")
        assert {frozenset(p) for p in part_big} == {
            frozenset({2}),
            frozenset({0, 1}),
        }

        # Decimal("Infinity") + float and Decimal + float("inf")
        G_inf_df = nx.Graph(
            [
                (0, 1, {"weight": Decimal("Infinity")}),
                (1, 2, {"weight": 2.0}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        cv_idf, part_idf = nx.stoer_wagner(G_inf_df, heap=heap)
        assert isinstance(cv_idf, Decimal)
        assert cv_idf == Decimal("3")
        assert {frozenset(p) for p in part_idf} == {
            frozenset({2}),
            frozenset({0, 1}),
        }

        G_df_inf = nx.Graph(
            [
                (0, 1, {"weight": float("inf")}),
                (1, 2, {"weight": Decimal("1.5")}),
                (0, 2, {"weight": 1.0}),
            ]
        )
        cv_dfi, part_dfi = nx.stoer_wagner(G_df_inf, heap=heap)
        assert isinstance(cv_dfi, Decimal)
        assert cv_dfi == Decimal("2.5")
        assert {frozenset(p) for p in part_dfi} == {
            frozenset({2}),
            frozenset({0, 1}),
        }

        # Three-way mix: Decimal + float + Fraction (<= 1000 exp -> exact Fraction)
        G_3mix = nx.Graph(
            [
                (0, 1, {"weight": Decimal("10")}),
                (1, 2, {"weight": Fraction(1, 3)}),
                (0, 2, {"weight": 0.5}),
            ]
        )
        cv_3, part_3 = nx.stoer_wagner(G_3mix, heap=heap)
        assert isinstance(cv_3, Fraction)
        assert cv_3 == Fraction(5, 6)
        assert {frozenset(p) for p in part_3} == {
            frozenset({2}),
            frozenset({0, 1}),
        }


@pytest.mark.parametrize("heap", (nx.utils.BinaryHeap, nx.utils.PairingHeap))
def test_float_int_mixed_no_fraction_return_leak(heap):
    # Ordinary float + int (including default unit weight 1) graphs must return
    # float, never leak an internal Fraction when no Fraction weights were given.
    G_big_flt = nx.Graph(
        [(0, 1, {"weight": 1e16}), (1, 2, {"weight": 0.1}), (0, 2, {})]
    )
    cv, part = nx.stoer_wagner(G_big_flt, heap=heap)
    assert type(cv) is float
    assert isinstance(cv, (int, float))
    assert cv == 1.1
    assert {frozenset(p) for p in part} == {frozenset({2}), frozenset({0, 1})}

    G_tiny_flt = nx.Graph(
        [(0, 1, {"weight": 1e-18}), (1, 2, {"weight": 0.1}), (0, 2, {})]
    )
    cv2, part2 = nx.stoer_wagner(G_tiny_flt, heap=heap)
    assert type(cv2) is float
    assert isinstance(cv2, (int, float))
    assert cv2 == 0.1
    assert {frozenset(p) for p in part2} == {frozenset({1}), frozenset({0, 2})}

    G_tiny_offcut = nx.Graph(
        [
            (0, 1, {"weight": 1e-18}),
            (0, 2, {"weight": 10.0}),
            (1, 2, {"weight": 10.0}),
            (2, 3, {"weight": 0.1}),
            (0, 3, {}),
        ]
    )
    cv3, part3 = nx.stoer_wagner(G_tiny_offcut, heap=heap)
    assert type(cv3) is float
    assert cv3 == 1.1
    assert {frozenset(p) for p in part3} == {frozenset({3}), frozenset({0, 1, 2})}

    # Large int on a non-cut edge with ordinary float + int min-cut still returns float.
    G_huge_offcut = nx.Graph(
        [(0, 1, {"weight": 10**20}), (1, 2, {"weight": 0.1}), (0, 2, {})]
    )
    cv4, part4 = nx.stoer_wagner(G_huge_offcut, heap=heap)
    assert type(cv4) is float
    assert cv4 == 1.1
    assert {frozenset(p) for p in part4} == {frozenset({2}), frozenset({0, 1})}

    # Explicit Fraction weights still return exact Fraction.
    G_frac = nx.Graph(
        [
            (0, 1, {"weight": Fraction(10**16, 1)}),
            (1, 2, {"weight": Fraction(1, 10)}),
            (0, 2, {}),
        ]
    )
    cv_f, _ = nx.stoer_wagner(G_frac, heap=heap)
    assert type(cv_f) is Fraction
    assert cv_f == Fraction(11, 10)
