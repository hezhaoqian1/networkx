import math
from decimal import Decimal

import pytest

import networkx as nx


def example1a_G():
    G = nx.Graph()
    G.add_node(1, percolation=0.1)
    G.add_node(2, percolation=0.2)
    G.add_node(3, percolation=0.2)
    G.add_node(4, percolation=0.2)
    G.add_node(5, percolation=0.3)
    G.add_node(6, percolation=0.2)
    G.add_node(7, percolation=0.5)
    G.add_node(8, percolation=0.5)
    G.add_edges_from([(1, 4), (2, 4), (3, 4), (4, 5), (5, 6), (6, 7), (6, 8)])
    return G


def example1b_G():
    G = nx.Graph()
    G.add_node(1, percolation=0.3)
    G.add_node(2, percolation=0.5)
    G.add_node(3, percolation=0.5)
    G.add_node(4, percolation=0.2)
    G.add_node(5, percolation=0.3)
    G.add_node(6, percolation=0.2)
    G.add_node(7, percolation=0.1)
    G.add_node(8, percolation=0.1)
    G.add_edges_from([(1, 4), (2, 4), (3, 4), (4, 5), (5, 6), (6, 7), (6, 8)])
    return G


def test_percolation_example1a():
    """percolation centrality: example 1a"""
    G = example1a_G()
    p = nx.percolation_centrality(G)
    p_answer = {4: 0.625, 6: 0.667}
    for n, k in p_answer.items():
        assert p[n] == pytest.approx(k, abs=1e-3)


def test_percolation_example1b():
    """percolation centrality: example 1a"""
    G = example1b_G()
    p = nx.percolation_centrality(G)
    p_answer = {4: 0.825, 6: 0.4}
    for n, k in p_answer.items():
        assert p[n] == pytest.approx(k, abs=1e-3)


def test_converge_to_betweenness():
    """percolation centrality: should converge to betweenness
    centrality when all nodes are percolated the same"""
    # taken from betweenness test test_florentine_families_graph
    G = nx.florentine_families_graph()
    b_answer = {
        "Acciaiuoli": 0.000,
        "Albizzi": 0.212,
        "Barbadori": 0.093,
        "Bischeri": 0.104,
        "Castellani": 0.055,
        "Ginori": 0.000,
        "Guadagni": 0.255,
        "Lamberteschi": 0.000,
        "Medici": 0.522,
        "Pazzi": 0.000,
        "Peruzzi": 0.022,
        "Ridolfi": 0.114,
        "Salviati": 0.143,
        "Strozzi": 0.103,
        "Tornabuoni": 0.092,
    }

    # If no initial state is provided, state for
    # every node defaults to 1
    p_answer = nx.percolation_centrality(G)
    assert p_answer == pytest.approx(b_answer, abs=1e-3)

    p_states = {k: 0.3 for k, v in b_answer.items()}
    p_answer = nx.percolation_centrality(G, states=p_states)
    assert p_answer == pytest.approx(b_answer, abs=1e-3)


def test_default_percolation():
    G = nx.erdos_renyi_graph(42, 0.42, seed=42)
    assert nx.percolation_centrality(G) == pytest.approx(nx.betweenness_centrality(G))


def test_small_graphs():
    assert nx.percolation_centrality(nx.Graph()) == {}

    res1 = nx.percolation_centrality(nx.empty_graph(1))
    assert res1 == {0: 0.0}
    assert math.copysign(1.0, res1[0]) > 0

    assert nx.percolation_centrality(nx.path_graph(2)) == {0: 0.0, 1: 0.0}


def test_single_and_zero_percolated_states():
    G = nx.path_graph(3)
    assert nx.percolation_centrality(G, states={0: 0, 1: 0, 2: 0}) == {
        0: 0.0,
        1: 0.0,
        2: 0.0,
    }
    assert nx.percolation_centrality(G, states={0: 0, 1: 1, 2: 0}) == {
        0: 0.0,
        1: 0.0,
        2: 0.0,
    }
    assert nx.percolation_centrality(G, states={0: 1, 1: 0, 2: 0}) == {
        0: 0.0,
        1: 1.0,
        2: 0.0,
    }


def test_extra_keys_in_states_ignored():
    G = nx.path_graph(3)
    expected = nx.percolation_centrality(G, states={0: 1, 1: 1, 2: 1})
    actual = nx.percolation_centrality(G, states={0: 1, 1: 1, 2: 1, 99: 100})
    assert actual == pytest.approx(expected)


def test_decimal_states():
    G = nx.path_graph(3)
    expected = nx.percolation_centrality(G, states={0: 0.1, 1: 0.2, 2: 0.3})
    actual = nx.percolation_centrality(
        G, states={0: Decimal("0.1"), 1: Decimal("0.2"), 2: Decimal("0.3")}
    )
    assert actual == pytest.approx(expected)


def test_numpy_narrow_dtype_states():
    np = pytest.importorskip("numpy")
    G = nx.path_graph(3)
    expected = {0: 0.0, 1: 1.0, 2: 0.0}

    for val in (np.uint8(200), np.int8(100), np.float16(50000)):
        states = {0: val, 1: val, 2: val}
        assert nx.percolation_centrality(G, states=states) == pytest.approx(expected)

        H = G.copy()
        nx.set_node_attributes(H, states, "percolation")
        assert nx.percolation_centrality(H) == pytest.approx(expected)


def test_attribute_none_ignores_none_node_key():
    G = nx.path_graph(4)
    G.nodes[0][None] = 99
    assert nx.percolation_centrality(G, attribute=None) == pytest.approx(
        nx.betweenness_centrality(G)
    )


def test_extreme_finite_float_states_scale_invariance():
    G = nx.path_graph(4)
    expected_uniform = nx.betweenness_centrality(G)
    for scale in (1e308, 1e-308, 1e-320):
        got = nx.percolation_centrality(G, states={u: scale for u in G})
        assert got == pytest.approx(expected_uniform)

    expected_weighted = nx.percolation_centrality(
        G, states={0: 1.0, 1: 2.0, 2: 1.0, 3: 3.0}
    )
    for scale in (1e307, 1e-307):
        got = nx.percolation_centrality(
            G, states={0: 1.0 * scale, 1: 2.0 * scale, 2: 1.0 * scale, 3: 3.0 * scale}
        )
        assert got == pytest.approx(expected_weighted)


def test_exact_extreme_states_scale_invariance():
    from fractions import Fraction

    G = nx.cycle_graph(4)
    for u, v in G.edges():
        G[u][v]["w"] = float(u + v + 1)

    base_states = {i: i + 1 for i in range(4)}
    expected_unweighted = nx.percolation_centrality(G, states=base_states)
    expected_weighted = nx.percolation_centrality(G, states=base_states, weight="w")

    def weight_fn(u, v, d):
        return d.get("w", 1.0)

    expected_callable = nx.percolation_centrality(
        G, states=base_states, weight=weight_fn
    )

    state_variants = [
        {i: Decimal(i + 1) * Decimal("1e400") for i in range(4)},
        {i: Decimal(i + 1) * Decimal("1e-400") for i in range(4)},
        {i: (i + 1) * 10**400 for i in range(4)},
        {i: Fraction((i + 1) * 10**400, 1) for i in range(4)},
        {i: Fraction(i + 1, 10**400) for i in range(4)},
        {
            0: Decimal("1e400"),
            1: 2 * 10**400,
            2: Fraction(3 * 10**400, 1),
            3: Decimal("4e400"),
        },
    ]

    for states in state_variants:
        assert nx.percolation_centrality(G, states=states) == pytest.approx(
            expected_unweighted
        )
        assert nx.percolation_centrality(G, states=states, weight="w") == pytest.approx(
            expected_weighted
        )
        assert nx.percolation_centrality(
            G, states=states, weight=weight_fn
        ) == pytest.approx(expected_callable)

        H = G.copy()
        nx.set_node_attributes(H, states, "percolation")
        assert nx.percolation_centrality(H) == pytest.approx(expected_unweighted)

    # Mixed float + huge exact states: float becomes negligible compared to 1e400
    expected_zero3 = nx.percolation_centrality(G, states={0: 1, 1: 2, 2: 3, 3: 0})
    mixed_states = {
        0: Decimal("1e400"),
        1: 2 * 10**400,
        2: Fraction(3 * 10**400, 1),
        3: 4.0,
    }
    assert nx.percolation_centrality(G, states=mixed_states) == pytest.approx(
        expected_zero3
    )

    # Non-finite Decimal states (NaN, sNaN, +/-Infinity) must not crash
    for bad_val in (
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        res = nx.percolation_centrality(
            G, states={0: bad_val, 1: Decimal("1"), 2: Decimal("2"), 3: Decimal("3")}
        )
        assert set(res) == set(G)
        assert any(math.isnan(v) for v in res.values())


def test_extreme_decimal_beyond_default_emax_and_strict_context():
    from decimal import (
        Context,
        Inexact,
        InvalidOperation,
        Overflow,
        localcontext,
    )

    from networkx.algorithms.centrality.percolation import _state_to_frexp

    strict = Context(
        prec=10,
        Emax=50,
        Emin=-50,
        traps=[Inexact, Overflow, InvalidOperation],
    )
    # Default context: 1e-1000100 and 1e1000000 exceed default Emax/Emin
    for exp_str in ("-1000100", "1000000", "20000"):
        m1, e1 = _state_to_frexp(Decimal(f"1e{exp_str}"))
        m2, e2 = _state_to_frexp(Decimal(f"2e{exp_str}"))
        mn, en = _state_to_frexp(Decimal(f"-1e{exp_str}"))
        assert m1 > 0.0
        assert mn == -m1 and en == e1
        assert math.ldexp(m2, e2 - e1) / m1 == pytest.approx(2.0, rel=1e-12)

    with localcontext(strict):
        assert _state_to_frexp(Decimal("0")) == (0.0, 0)
        assert _state_to_frexp(Decimal("-0")) == (0.0, 0)
        for exp_str in ("-1000100", "1000000", "20000"):
            m1, e1 = _state_to_frexp(Decimal(f"1e{exp_str}"))
            m2, e2 = _state_to_frexp(Decimal(f"2e{exp_str}"))
            mn, en = _state_to_frexp(Decimal(f"-1e{exp_str}"))
            assert m1 > 0.0
            assert mn == -m1 and en == e1
            assert math.ldexp(m2, e2 - e1) / m1 == pytest.approx(2.0, rel=1e-12)

    G = nx.cycle_graph(4)
    expected = nx.percolation_centrality(G, states={0: 1, 1: 2, 2: 3, 3: 4})
    for exp_str in ("-1000100", "1000000", "20000"):
        states = {i: Decimal(f"{i + 1}e{exp_str}") for i in range(4)}
        with localcontext(strict):
            got = nx.percolation_centrality(G, states=states)
        assert got == pytest.approx(expected)


def test_percolation_integral_and_wide_float_states():
    from fractions import Fraction
    from numbers import Integral

    class _HugeIntegral(Integral):
        def __init__(self, v):
            self._v = int(v)

        def __int__(self):
            return self._v

        def __abs__(self):
            return _HugeIntegral(abs(self._v))

        def __add__(self, other):
            return self._v + other

        def __radd__(self, other):
            return other + self._v

        def __neg__(self):
            return _HugeIntegral(-self._v)

        def __pos__(self):
            return self

        def __mul__(self, other):
            return self._v * other

        def __rmul__(self, other):
            return other * self._v

        def __truediv__(self, other):
            return self._v / other

        def __rtruediv__(self, other):
            return other / self._v

        def __pow__(self, exponent, modulus=None):
            return pow(self._v, exponent, modulus)

        def __rpow__(self, base):
            return base**self._v

        def __trunc__(self):
            return self._v

        def __floor__(self):
            return self._v

        def __ceil__(self):
            return self._v

        def __round__(self, ndigits=None):
            return round(self._v, ndigits)

        def __floordiv__(self, other):
            return self._v // other

        def __rfloordiv__(self, other):
            return other // self._v

        def __mod__(self, other):
            return self._v % other

        def __rmod__(self, other):
            return other % self._v

        def __lt__(self, other):
            return self._v < other

        def __le__(self, other):
            return self._v <= other

        def __eq__(self, other):
            return self._v == other

        def __lshift__(self, other):
            return self._v << other

        def __rlshift__(self, other):
            return other << self._v

        def __rshift__(self, other):
            return self._v >> other

        def __rrshift__(self, other):
            return other >> self._v

        def __and__(self, other):
            return self._v & other

        def __rand__(self, other):
            return other & self._v

        def __xor__(self, other):
            return self._v ^ other

        def __rxor__(self, other):
            return other ^ self._v

        def __or__(self, other):
            return self._v | other

        def __ror__(self, other):
            return other | self._v

        def __invert__(self):
            return ~self._v

    class _WideFloat:
        def __init__(self, v):
            self._frac = Fraction(v)

        def as_integer_ratio(self):
            return self._frac.as_integer_ratio()

        def __float__(self):
            return float(self._frac)

    G = nx.cycle_graph(4)
    expected = nx.percolation_centrality(G, states={0: 1, 1: 2, 2: 3, 3: 4})

    huge_integral_states = {i: _HugeIntegral((i + 1) * 10**400) for i in range(4)}
    assert nx.percolation_centrality(G, states=huge_integral_states) == pytest.approx(
        expected
    )

    wide_float_states = {i: _WideFloat((i + 1) * 10**400) for i in range(4)}
    assert nx.percolation_centrality(G, states=wide_float_states) == pytest.approx(
        expected
    )

    np = pytest.importorskip("numpy")
    np_int_states = {
        0: np.int64(1),
        1: np.uint64(2),
        2: np.int64(3),
        3: np.uint64(4),
    }
    assert nx.percolation_centrality(G, states=np_int_states) == pytest.approx(expected)
    for bad in (np.float64("nan"), np.float64("inf"), np.float64("-inf")):
        res = nx.percolation_centrality(
            G, states={0: bad, 1: np.int64(1), 2: np.int64(2), 3: np.int64(3)}
        )
        assert any(math.isnan(v) for v in res.values())


def test_percolation_sigma_overflow():
    # 650-layer 3-wide directed graph: sigma(0, t) = 3**650 > DBL_MAX.
    L = 650
    s = 0
    t = 1 + 3 * L
    DG = nx.DiGraph()
    DG.add_nodes_from(range(t + 1))
    for j in range(3):
        DG.add_edge(s, 1 + j, weight=1.0)
        DG.add_edge(1 + 3 * (L - 1) + j, t, weight=1.0)
    for i in range(L - 1):
        base = 1 + 3 * i
        nxt = base + 3
        for j in range(3):
            for k in range(3):
                DG.add_edge(base + j, nxt + k, weight=1.0)

    n = len(DG)
    denom = (n - 1) * (n - 2)
    for weight in (None, "weight"):
        pc = nx.percolation_centrality(DG, weight=weight)
        assert all(math.isfinite(v) for v in pc.values())
        assert pc[s] == 0.0
        assert pc[t] == 0.0
        for layer in (0, 1, L // 2, L - 1):
            expected = (1 + 3 * layer) * (1 + 3 * (L - 1 - layer)) / (3 * denom)
            assert pc[1 + 3 * layer] == pytest.approx(expected)


@pytest.mark.parametrize("heavy", [1e17, float("inf")])
def test_percolation_settled_node_cycle_bounded(heavy):
    G = nx.Graph()
    G.add_edge(0, 1, weight=heavy)
    for u in range(1, 7):
        for v in range(u + 1, 7):
            G.add_edge(u, v, weight=1.0)
    pc = nx.percolation_centrality(G, weight="weight")
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12 for v in pc.values())
