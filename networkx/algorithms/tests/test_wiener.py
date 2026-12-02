import networkx as nx


def test_wiener_index_of_disconnected_graph():
    assert nx.wiener_index(nx.empty_graph(2)) == float("inf")


def test_wiener_index_of_directed_graph():
    G = nx.complete_graph(3)
    H = nx.DiGraph(G)
    assert (2 * nx.wiener_index(G)) == nx.wiener_index(H)


def test_wiener_index_of_complete_graph():
    n = 10
    G = nx.complete_graph(n)
    assert nx.wiener_index(G) == (n * (n - 1) / 2)


def test_wiener_index_of_path_graph():
    # In P_n, there are n - 1 pairs of vertices at distance one, n -
    # 2 pairs at distance two, n - 3 at distance three, ..., 1 at
    # distance n - 1, so the Wiener index should be
    #
    #     1 * (n - 1) + 2 * (n - 2) + ... + (n - 2) * 2 + (n - 1) * 1
    #
    # For example, in P_5,
    #
    #     1 * 4 + 2 * 3 + 3 * 2 + 4 * 1 = 2 (1 * 4 + 2 * 3)
    #
    # and in P_6,
    #
    #     1 * 5 + 2 * 4 + 3 * 3 + 4 * 2 + 5 * 1 = 2 (1 * 5 + 2 * 4) + 3 * 3
    #
    # assuming n is *odd*, this gives the formula
    #
    #     2 \sum_{i = 1}^{(n - 1) / 2} [i * (n - i)]
    #
    # assuming n is *even*, this gives the formula
    #
    #     2 \sum_{i = 1}^{n / 2} [i * (n - i)] - (n / 2) ** 2
    #
    n = 9
    G = nx.path_graph(n)
    expected = 2 * sum(i * (n - i) for i in range(1, (n // 2) + 1))
    actual = nx.wiener_index(G)
    assert expected == actual


def test_schultz_and_gutman_index_of_disconnected_graph():
    n = 4
    G = nx.Graph()
    G.add_nodes_from(list(range(1, n + 1)))
    expected = float("inf")

    G.add_edge(1, 2)
    G.add_edge(3, 4)

    actual_1 = nx.schultz_index(G)
    actual_2 = nx.gutman_index(G)

    assert expected == actual_1
    assert expected == actual_2


def test_schultz_and_gutman_index_of_complete_bipartite_graph_1():
    n = 3
    m = 3
    cbg = nx.complete_bipartite_graph(n, m)

    expected_1 = n * m * (n + m) + 2 * n * (n - 1) * m + 2 * m * (m - 1) * n
    actual_1 = nx.schultz_index(cbg)

    expected_2 = n * m * (n * m) + n * (n - 1) * m * m + m * (m - 1) * n * n
    actual_2 = nx.gutman_index(cbg)

    assert expected_1 == actual_1
    assert expected_2 == actual_2


def test_schultz_and_gutman_index_of_complete_bipartite_graph_2():
    n = 2
    m = 5
    cbg = nx.complete_bipartite_graph(n, m)

    expected_1 = n * m * (n + m) + 2 * n * (n - 1) * m + 2 * m * (m - 1) * n
    actual_1 = nx.schultz_index(cbg)

    expected_2 = n * m * (n * m) + n * (n - 1) * m * m + m * (m - 1) * n * n
    actual_2 = nx.gutman_index(cbg)

    assert expected_1 == actual_1
    assert expected_2 == actual_2


def test_schultz_and_gutman_index_of_complete_graph():
    n = 5
    cg = nx.complete_graph(n)

    expected_1 = n * (n - 1) * (n - 1)
    actual_1 = nx.schultz_index(cg)

    assert expected_1 == actual_1

    expected_2 = n * (n - 1) * (n - 1) * (n - 1) / 2
    actual_2 = nx.gutman_index(cg)

    assert expected_2 == actual_2


def test_schultz_and_gutman_index_of_odd_cycle_graph():
    k = 5
    n = 2 * k + 1
    ocg = nx.cycle_graph(n)

    expected_1 = 2 * n * k * (k + 1)
    actual_1 = nx.schultz_index(ocg)

    expected_2 = 2 * n * k * (k + 1)
    actual_2 = nx.gutman_index(ocg)

    assert expected_1 == actual_1
    assert expected_2 == actual_2


def test_hyper_wiener_of_complete_graph():
    # In a complete graph K_n, the distance is always 1.
    # For K_n, this term is always (1 + 1^2) = 2.
    #
    # The number of ordered pairs is n * (n - 1).
    # The total sum before division is (n * (n - 1)) * 2.
    # The final result is therefore ((n * (n - 1)) * 2) / 2, which
    # simplifies to n * (n - 1).
    n = 5
    G = nx.complete_graph(n)
    assert nx.hyper_wiener_index(G) == n * (n - 1)


def test_hyper_wiener_of_path_graph():
    G = nx.path_graph(4)
    assert nx.hyper_wiener_index(G) == 30.0


def test_hyper_wiener_of_cycle_graph():
    G = nx.cycle_graph(4)
    assert nx.hyper_wiener_index(G) == 20.0


def test_hyper_wiener_of_disconnected_graph():
    G = nx.Graph([(0, 1), (2, 3)])
    assert nx.hyper_wiener_index(G) == float("inf")


def test_hyper_wiener_of_weighted_graph():
    G = nx.path_graph(3)
    G.edges[0, 1]["weight"] = 2
    assert nx.hyper_wiener_index(G, weight="weight") == 20.0


def test_schultz_and_gutman_index_node_named_weight():
    G = nx.Graph([("weight", "a"), ("a", "b")])
    P = nx.path_graph(3)
    assert nx.schultz_index(G) == nx.schultz_index(P)
    assert nx.gutman_index(G) == nx.gutman_index(P)

    G.edges["weight", "a"]["w"] = 2
    G.edges["a", "b"]["w"] = 3
    P.edges[0, 1]["w"] = 2
    P.edges[1, 2]["w"] = 3
    assert nx.schultz_index(G, weight="w") == nx.schultz_index(P, weight="w")
    assert nx.gutman_index(G, weight="w") == nx.gutman_index(P, weight="w")


def test_wiener_family_none_weight_disconnect():
    G = nx.Graph([(0, 1, {"w": 1}), (1, 2, {"w": None})])
    assert nx.wiener_index(G, weight="w") == float("inf")
    assert nx.schultz_index(G, weight="w") == float("inf")
    assert nx.gutman_index(G, weight="w") == float("inf")
    assert nx.hyper_wiener_index(G, weight="w") == float("inf")

    DG = nx.DiGraph([(0, 1, {"w": 1}), (1, 0, {"w": None})])
    assert nx.wiener_index(DG, weight="w") == float("inf")

    MG_disc = nx.MultiGraph([(0, 1, {"w": 1}), (1, 2, {"w": None})])
    assert nx.wiener_index(MG_disc, weight="w") == float("inf")

    MG_conn = nx.MultiGraph([(0, 1, {"w": None}), (0, 1, {"w": 2}), (1, 2, {"w": 3})])
    assert nx.wiener_index(MG_conn, weight="w") == 10.0

    MDG = nx.MultiDiGraph([(0, 1, {"w": 1}), (1, 0, {"w": None})])
    assert nx.wiener_index(MDG, weight="w") == float("inf")


def test_wiener_family_narrow_numpy_weights():
    import warnings

    import pytest

    np = pytest.importorskip("numpy")

    cases = [
        (np.uint8, 10),
        (np.uint8, 100),
        (np.int8, 50),
        (np.float16, 100),
        (np.float16, 40000),
        (np.float32, 1e20),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for dtype, val in cases:
            G = nx.path_graph(4)
            G_ref = nx.path_graph(4)
            w = dtype(val)
            w_ref = w.item()
            for u, v in G.edges():
                G[u][v]["weight"] = w
                G_ref[u][v]["weight"] = w_ref

            for fn in (
                nx.wiener_index,
                nx.schultz_index,
                nx.gutman_index,
                nx.hyper_wiener_index,
            ):
                expected = fn(G_ref, weight="weight")
                got = fn(G, weight="weight")
                assert type(got) in (int, float)
                assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)

                # Callable weight returning narrow NumPy scalar
                got_call = fn(G, weight=lambda u, v, d: d["weight"])
                assert type(got_call) in (int, float)
                assert got_call == pytest.approx(expected, rel=1e-12, abs=1e-12)

            # Callable weight hiding an edge still returns inf
            def hide_12(u, v, d):
                return None if {u, v} == {1, 2} else d["weight"]

            for fn in (
                nx.wiener_index,
                nx.schultz_index,
                nx.gutman_index,
                nx.hyper_wiener_index,
            ):
                assert fn(G, weight=hide_12) == float("inf")

        # Directed and MultiGraph wiener_index with narrow NumPy weights
        DG = nx.cycle_graph(4, create_using=nx.DiGraph)
        DG_ref = nx.cycle_graph(4, create_using=nx.DiGraph)
        for u, v in DG.edges():
            DG[u][v]["weight"] = np.uint8(100)
            DG_ref[u][v]["weight"] = 100
        got_dg = nx.wiener_index(DG, weight="weight")
        assert type(got_dg) is int
        assert got_dg == nx.wiener_index(DG_ref, weight="weight")

        MG = nx.MultiGraph(
            [
                (0, 1, {"weight": None}),
                (0, 1, {"weight": np.uint8(100)}),
                (0, 1, {"weight": np.uint8(200)}),
                (1, 2, {"weight": np.uint8(100)}),
                (2, 3, {"weight": np.uint8(100)}),
            ]
        )
        got_mg = nx.wiener_index(MG, weight="weight")
        assert type(got_mg) is float
        assert got_mg == 1000.0


def test_wiener_family_extreme_finite_float_no_double_overflow():
    from decimal import Decimal
    from fractions import Fraction

    import pytest

    # Single edge of weight 1e308: true undirected Wiener/Gutman = 1e308 (< DBL_MAX),
    # whereas doubling before halving overflows float64 to inf.
    G2 = nx.Graph([(0, 1, {"weight": 1e308})])
    assert nx.wiener_index(G2, weight="weight") == pytest.approx(1e308)
    assert nx.wiener_index(G2, weight=lambda u, v, d: d["weight"]) == pytest.approx(
        1e308
    )
    assert nx.gutman_index(G2, weight="weight") == pytest.approx(1e308)
    assert nx.gutman_index(G2, weight=lambda u, v, d: d["weight"]) == pytest.approx(
        1e308
    )
    assert nx.closeness_vitality(G2, weight="weight") == pytest.approx(
        {0: 1e308, 1: 1e308}
    )

    # MultiGraph with 1e308 parallel edges
    MG2 = nx.MultiGraph([(0, 1, {"weight": 1e308}), (0, 1, {"weight": 1.2e308})])
    assert nx.wiener_index(MG2, weight="weight") == pytest.approx(1e308)
    assert nx.closeness_vitality(MG2, weight="weight") == pytest.approx(
        {0: 1e308, 1: 1e308}
    )

    # 3-node triangle with 5e307 edges: true W = 1.5e308 (< DBL_MAX), doubled = 3e308 (inf)
    G3_fin = nx.Graph(
        [
            (0, 1, {"weight": 5e307}),
            (1, 2, {"weight": 5e307}),
            (0, 2, {"weight": 5e307}),
        ]
    )
    assert nx.wiener_index(G3_fin, weight="weight") == pytest.approx(1.5e308)
    assert nx.closeness_vitality(G3_fin, weight="weight") == pytest.approx(
        {0: 1e308, 1: 1e308, 2: 1e308}
    )

    # 3-node triangle with 1e308 edges: W(G) = inf (> DBL_MAX), W(G - {v}) = 1e308 (finite),
    # so closeness_vitality must be +inf rather than NaN (inf - inf).
    G3_inf = nx.Graph(
        [
            (0, 1, {"weight": 1e308}),
            (1, 2, {"weight": 1e308}),
            (0, 2, {"weight": 1e308}),
        ]
    )
    assert nx.wiener_index(G3_inf, weight="weight") == float("inf")
    assert nx.closeness_vitality(G3_inf, weight="weight") == {
        0: float("inf"),
        1: float("inf"),
        2: float("inf"),
    }

    # 3-node path with 4e307 edges: d(0,1)=4e307, d(1,2)=4e307, d(0,2)=8e307 -> W=1.6e308
    P3 = nx.Graph([(0, 1, {"weight": 4e307}), (1, 2, {"weight": 4e307})])
    assert nx.wiener_index(P3, weight="weight") == pytest.approx(1.6e308)
    assert nx.wiener_index(P3, weight=lambda u, v, d: d["weight"]) == pytest.approx(
        1.6e308
    )

    # Schultz index on 2-node edge 6e307: 6e307 * (1 + 1) = 1.2e308 (< DBL_MAX)
    G2_sch = nx.Graph([(0, 1, {"weight": 6e307})])
    assert nx.schultz_index(G2_sch, weight="weight") == pytest.approx(1.2e308)
    assert nx.schultz_index(
        G2_sch, weight=lambda u, v, d: d["weight"]
    ) == pytest.approx(1.2e308)

    # Hyper-Wiener index on 2-node edge 1e154: 1e154 + (1e154)^2 = 1e308 (< DBL_MAX),
    # and on 1e200 saturates cleanly to inf instead of raising OverflowError.
    G2_hw = nx.Graph([(0, 1, {"weight": 1e154})])
    assert nx.hyper_wiener_index(G2_hw, weight="weight") == pytest.approx(1e308)
    assert nx.hyper_wiener_index(
        G2_hw, weight=lambda u, v, d: d["weight"]
    ) == pytest.approx(1e308)
    G2_hw_inf = nx.Graph([(0, 1, {"weight": 1e200})])
    assert nx.hyper_wiener_index(G2_hw_inf, weight="weight") == float("inf")

    # Asymmetric callable weight and subnormal float weights on undirected graph
    G_asym = nx.Graph([(0, 1)])
    assert nx.wiener_index(
        G_asym, weight=lambda u, v, d: 1 if u == 0 else 5
    ) == pytest.approx(3.0)
    G_sub = nx.Graph([(0, 1, {"weight": 1e-323})])
    assert nx.wiener_index(G_sub, weight="weight") == 1e-323
    assert nx.wiener_index(G_sub, weight=lambda u, v, d: d["weight"]) == 1e-323

    # Exact huge int (10**400), Decimal, and Fraction preserve exactness without OverflowError
    big = 10**400
    G_big = nx.Graph([(0, 1, {"weight": big})])
    assert nx.wiener_index(G_big, weight="weight") == big
    assert nx.wiener_index(G_big, weight=lambda u, v, d: d["weight"]) == big
    assert nx.schultz_index(G_big, weight="weight") == 2 * big
    assert nx.gutman_index(G_big, weight="weight") == big
    assert nx.hyper_wiener_index(G_big, weight="weight") == big + big * big

    G_dec = nx.Graph([(0, 1, {"weight": Decimal("1.5")})])
    w_dec = nx.wiener_index(G_dec, weight="weight")
    assert isinstance(w_dec, Decimal) and w_dec == Decimal("1.5")
    w_dec_call = nx.wiener_index(G_dec, weight=lambda u, v, d: d["weight"])
    assert isinstance(w_dec_call, Decimal) and w_dec_call == Decimal("1.5")

    G_frac = nx.Graph([(0, 1, {"weight": Fraction(3, 2)})])
    w_frac = nx.wiener_index(G_frac, weight="weight")
    assert isinstance(w_frac, Fraction) and w_frac == Fraction(3, 2)
    w_frac_call = nx.wiener_index(G_frac, weight=lambda u, v, d: d["weight"])
    assert isinstance(w_frac_call, Fraction) and w_frac_call == Fraction(3, 2)


def test_wiener_callable_mixed_int_and_small_float_no_overflow_error():
    # Reproducer 1: mixed huge int (1 << 1023), 1.0, and 0.5 must return inf
    # under both string and callable weights (no OverflowError in accumulator).
    G1 = nx.Graph()
    G1.add_nodes_from([2, 3, 0, 1])
    G1.add_edge(2, 3, w=1 << 1023)
    G1.add_edge(3, 1, w=1.0)
    G1.add_edge(1, 0, w=0.5)
    assert nx.wiener_index(G1, weight="w") == float("inf")
    assert nx.wiener_index(G1, weight=lambda u, v, d: d["w"]) == float("inf")


def test_wiener_callable_mixed_huge_int_and_float_finalize_inf():
    # Reproducer 2: mixed huge int (1 << 1023) and float (1.0 or 0.0) in finalization
    # must return inf under both string and callable weights (no OverflowError).
    G2 = nx.Graph(
        [(0, 1, {"w": 1 << 1023}), (1, 2, {"w": 1.0}), (0, 2, {"w": 1 << 1023})]
    )
    assert nx.wiener_index(G2, weight="w") == float("inf")
    assert nx.wiener_index(G2, weight=lambda u, v, d: d["w"]) == float("inf")

    G2_zero = nx.Graph(
        [(0, 1, {"w": 1 << 1023}), (1, 2, {"w": 0.0}), (0, 2, {"w": 1 << 1023})]
    )
    assert nx.wiener_index(G2_zero, weight="w") == float("inf")
    assert nx.wiener_index(G2_zero, weight=lambda u, v, d: d["w"]) == float("inf")


def test_schultz_gutman_hyper_wiener_callable_zero_float_no_spurious_overflow():
    import math

    import pytest

    # Reproducer 3: 0.0 float edge mixed with huge int edge must not coerce the
    # integer accumulator to float and cause spurious factor-of-2 overflow to inf.
    G3_sch = nx.Graph([(0, 1, {"w": 0.0}), (1, 2, {"w": 3 << 1020})])
    expected_sch = nx.schultz_index(G3_sch, weight="w")
    assert math.isfinite(expected_sch)
    assert expected_sch == pytest.approx(float(15 << 1020))
    assert nx.schultz_index(G3_sch, weight=lambda u, v, d: d["w"]) == pytest.approx(
        expected_sch
    )

    G3_gut = nx.Graph([(0, 1, {"w": 0.0}), (1, 2, {"w": 5 << 1020})])
    expected_gut = nx.gutman_index(G3_gut, weight="w")
    assert math.isfinite(expected_gut)
    assert expected_gut == pytest.approx(float(15 << 1020))
    assert nx.gutman_index(G3_gut, weight=lambda u, v, d: d["w"]) == pytest.approx(
        expected_gut
    )

    # Hyper-Wiener asymmetric mix of 0.0 and int whose square exceeds DBL_MAX
    # while half of (d + d^2) is finite.
    G3_hw = nx.Graph([(0, 1)])
    assert nx.hyper_wiener_index(
        G3_hw, weight=lambda u, v, d: (1 << 512) if u == 0 else 0.0
    ) == pytest.approx(float((1 << 511) + (1 << 1023)))


def test_wiener_family_callable_numeric_edge_cases():
    import math
    from decimal import Decimal
    from fractions import Fraction

    import pytest

    # Minimum positive subnormal float64 (5e-324) must not underflow to 0.0.
    sub = math.nextafter(0.0, 1.0)
    G_sub = nx.Graph([(0, 1, {"w": sub})])
    assert nx.wiener_index(G_sub, weight="w") == sub
    assert nx.wiener_index(G_sub, weight=lambda u, v, d: d["w"]) == sub

    # Zero float edge weights across all 4 indices preserve 0.0 parity.
    G_zero = nx.Graph([(0, 1, {"w": 0.0})])
    for fn in (
        nx.wiener_index,
        nx.schultz_index,
        nx.gutman_index,
        nx.hyper_wiener_index,
    ):
        assert fn(G_zero, weight="w") == 0.0
        assert fn(G_zero, weight=lambda u, v, d: d["w"]) == 0.0

    # 1-node graph across all 4 indices returns 0.0 for None, str, and callable weights.
    G_one = nx.Graph()
    G_one.add_node(0)
    for fn in (
        nx.wiener_index,
        nx.schultz_index,
        nx.gutman_index,
        nx.hyper_wiener_index,
    ):
        for w in (None, "w", lambda u, v, d: d.get("w", 1)):
            res = fn(G_one, weight=w)
            assert type(res) is float and res == 0.0

    # 1e308 mixed with 0.0 preserves 1e308 without factor-of-2 overflow.
    G_max = nx.Graph([(0, 1, {"w": 0.0}), (1, 2, {"w": 5e307})])
    assert nx.wiener_index(G_max, weight="w") == pytest.approx(1e308)
    assert nx.wiener_index(G_max, weight=lambda u, v, d: d["w"]) == pytest.approx(1e308)

    # Even and odd huge int (10**400) via asymmetric callable preserve exact int / Fraction.
    big = 10**400
    G_edge = nx.Graph([(0, 1)])
    even_res = nx.wiener_index(G_edge, weight=lambda u, v, d: big)
    assert type(even_res) is int and even_res == big

    odd_res = nx.wiener_index(
        G_edge, weight=lambda u, v, d: (big + 1) if u == 0 else big
    )
    assert isinstance(odd_res, Fraction) and odd_res == Fraction(2 * big + 1, 2)

    # Odd integer sum > 2 * DBL_MAX (producing Fraction half_total) mixed with
    # float (1.0, 0.5, 0.0) overflows cleanly to inf without OverflowError.
    G_tri = nx.Graph([(0, 1), (0, 2), (1, 2)])
    for small_f in (1.0, 0.5, 0.0):

        def odd_mix_weight(u, v, d, f=small_f):
            if {u, v} == {1, 2}:
                return f
            if (u, v) == (0, 1):
                return (1 << 1023) + 1
            return 1 << 1023

        assert nx.wiener_index(G_tri, weight=odd_mix_weight) == float("inf")

    # float("inf") combined with integer sum > 2 * DBL_MAX returns inf cleanly.
    G_inf_big = nx.Graph(
        [
            (0, 1, {"w": float("inf")}),
            (1, 2, {"w": 1 << 1023}),
            (2, 3, {"w": 1 << 1023}),
            (1, 3, {"w": 1 << 1023}),
        ]
    )
    assert nx.wiener_index(G_inf_big, weight="w") == float("inf")
    assert nx.wiener_index(G_inf_big, weight=lambda u, v, d: d["w"]) == float("inf")

    # Decimal mixed with float 0.0 still raises TypeError; Fraction mixed with float
    # preserves expected float or inf result.
    with pytest.raises(TypeError):
        nx.wiener_index(
            G_edge, weight=lambda u, v, d: Decimal("1.5") if u == 0 else 0.0
        )

    assert nx.wiener_index(
        G_edge, weight=lambda u, v, d: Fraction(1, 2) if u == 0 else 0.5
    ) == pytest.approx(0.5)
    assert nx.wiener_index(
        G_tri,
        weight=lambda u, v, d: 1.0 if {u, v} == {1, 2} else Fraction(1 << 1023, 1),
    ) == float("inf")


def test_finalize_undirected_total_nonfinite_and_overflow_edges():
    import math
    from decimal import Decimal
    from fractions import Fraction

    import pytest

    from networkx.algorithms.wiener import (
        _add_undirected_term,
        _finalize_undirected_total,
    )

    big = 10**400

    # float("inf") + 10**400 -> +inf
    total, float_small, float_half = 0, None, None
    total, float_small, float_half = _add_undirected_term(
        total, float_small, float_half, 2 * big
    )
    total, float_small, float_half = _add_undirected_term(
        total, float_small, float_half, float("inf")
    )
    assert _finalize_undirected_total(
        total, float_small, float_half, halved=True
    ) == float("inf")

    # float("-inf") + 10**400 -> -inf (non-finite float dominates)
    total, float_small, float_half = 0, None, None
    total, float_small, float_half = _add_undirected_term(
        total, float_small, float_half, 2 * big
    )
    total, float_small, float_half = _add_undirected_term(
        total, float_small, float_half, float("-inf")
    )
    assert _finalize_undirected_total(
        total, float_small, float_half, halved=True
    ) == float("-inf")

    # float("inf") + huge positive odd int (Fraction) -> +inf
    assert _finalize_undirected_total(
        2 * big + 1, float("inf"), None, halved=True
    ) == float("inf")

    # float("nan") + huge positive int -> nan
    assert math.isnan(
        _finalize_undirected_total(2 * big, float("nan"), None, halved=True)
    )

    # Finite float + huge negative even/odd int -> -inf
    assert _finalize_undirected_total(-2 * big, 0.5, None, halved=True) == float("-inf")
    assert _finalize_undirected_total(-(2 * big + 1), None, 1.0, halved=True) == float(
        "-inf"
    )

    # Decimal mixed with float_small=0.0 or canceled float_half=0.0 still raises TypeError
    with pytest.raises(TypeError):
        _finalize_undirected_total(Decimal("3"), 0.0, None, halved=True)

    total, float_small, float_half = 0, None, None
    for val in (Decimal("2"), 1.0, -1.0):
        total, float_small, float_half = _add_undirected_term(
            total, float_small, float_half, val
        )
    with pytest.raises(TypeError):
        _finalize_undirected_total(total, float_small, float_half, halved=True)

    # Pure odd huge int with no float returns exact Fraction
    res_frac = _finalize_undirected_total(2 * big + 1, None, None, halved=True)
    assert isinstance(res_frac, Fraction) and res_frac == Fraction(2 * big + 1, 2)

    # Same non-finite, overflow, and Decimal checks for halved=False
    assert _finalize_undirected_total(big, float_half=0.5) == float("inf")
    assert _finalize_undirected_total(-big, float_half=0.5) == float("-inf")
    assert _finalize_undirected_total(big, float_half=float("inf")) == float("inf")
    assert _finalize_undirected_total(big, float_half=float("-inf")) == float("-inf")
    assert math.isnan(_finalize_undirected_total(big, float_half=float("nan")))
    assert _finalize_undirected_total(Fraction(big, 1), float_half=0.5) == float("inf")
    with pytest.raises(TypeError):
        _finalize_undirected_total(Decimal("3"), float_half=0.0)
    with pytest.raises(TypeError):
        _finalize_undirected_total(Decimal("3"), float_small=0.0)


def test_wiener_family_undirected_string_weight_int_then_float_no_overflow_error():
    from decimal import Decimal

    import pytest

    def make_tri(w, tail=0.5):
        G = nx.Graph()
        G.add_nodes_from([0, 1, 2, 3])
        G.add_edge(0, 1, w=w)
        G.add_edge(0, 2, w=w)
        G.add_edge(1, 2, w=w)
        G.add_edge(0, 3, w=tail)
        return G

    cases = [
        (nx.wiener_index, 7 << 1020),
        (nx.schultz_index, 13 << 1017),
        (nx.gutman_index, 11 << 1017),
        (nx.hyper_wiener_index, 5 << 509),
    ]
    for fn, w in cases:
        for tail in (0.5, 0.0, float("inf")):
            G = make_tri(w, tail=tail)
            assert fn(G, weight="w") == float("inf")
            assert fn(G, weight=lambda u, v, d: d["w"]) == float("inf")

    # Decimal mixed with 0.0 float still raises TypeError under string weight
    G_dec_mix = nx.Graph([(0, 1, {"w": Decimal("1.5")}), (0, 2, {"w": 0.0})])
    for fn in (
        nx.wiener_index,
        nx.schultz_index,
        nx.gutman_index,
        nx.hyper_wiener_index,
    ):
        with pytest.raises(TypeError):
            fn(G_dec_mix, weight="w")


def test_wiener_index_directed_mixed_huge_int_fraction_and_float():
    import decimal
    import math
    import warnings
    from decimal import Decimal
    from fractions import Fraction

    import pytest

    big = 10**400

    for cls in (nx.DiGraph, nx.MultiDiGraph):
        if cls is nx.MultiDiGraph:

            def w_fn(u, v, d):
                return min(e["w"] for e in d.values())
        else:

            def w_fn(u, v, d):
                return d["w"]

        # 2-cycle with huge int / Fraction and float (0.5 and 0.0)
        for huge in (big, Fraction(big, 1)):
            for tail in (0.5, 0.0, float("inf")):
                DG = cls([(0, 1, {"w": huge}), (1, 0, {"w": tail})])
                DG.add_edge(0, 0, w=1)
                assert nx.wiener_index(DG, weight="w") == float("inf")
                assert nx.wiener_index(DG, weight=w_fn) == float("inf")
                assert nx.closeness_vitality(DG, weight="w") == {
                    0: float("inf"),
                    1: float("inf"),
                }

        # Multi-hop 1 << 1023 sum (> DBL_MAX) mixed with 0.5 / 0.0
        for tail in (0.5, 0.0):
            DG_tri = cls()
            for u, v in [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)]:
                DG_tri.add_edge(u, v, w=1 << 1023)
            DG_tri.add_edge(0, 3, w=tail)
            DG_tri.add_edge(3, 0, w=tail)
            assert nx.wiener_index(DG_tri, weight="w") == float("inf")
            assert nx.wiener_index(DG_tri, weight=w_fn) == float("inf")
            # Removing node 0 disconnects node 3 -> NaN (inf - inf); removing node 3
            # leaves finite pure-int triangle -> +inf.
            vit = nx.closeness_vitality(DG_tri, weight="w")
            assert math.isnan(vit[0])
            assert vit[3] == float("inf")

        # NaN edge weight is unreachable in Dijkstra -> returns inf; huge float sum
        # overflowing float_total to inf combined with huge int returns inf cleanly
        DG_nan = cls([(0, 1, {"w": big}), (1, 0, {"w": float("nan")})])
        assert nx.wiener_index(DG_nan, weight="w") == float("inf")
        DG_fin_inf = cls(
            [
                (0, 1, {"w": big}),
                (1, 2, {"w": 1e308}),
                (2, 0, {"w": 1e308}),
                (0, 2, {"w": 1e308}),
            ]
        )
        assert nx.wiener_index(DG_fin_inf, weight="w") == float("inf")

        # Critical contract: pure-int directed wiener_index MUST keep returning int
        DG_int = cls([(0, 1, {"w": 3}), (1, 0, {"w": 5})])
        res_int = nx.wiener_index(DG_int, weight="w")
        assert type(res_int) is int and res_int == 8

        DG_big = cls([(0, 1, {"w": big}), (1, 0, {"w": big})])
        res_big = nx.wiener_index(DG_big, weight="w")
        assert type(res_big) is int and res_big == 2 * big

        # Pure Fraction and pure Decimal (under FloatOperation trap) preserve exact types
        DG_frac = cls([(0, 1, {"w": Fraction(1, 3)}), (1, 0, {"w": Fraction(2, 3)})])
        res_frac = nx.wiener_index(DG_frac, weight="w")
        assert isinstance(res_frac, Fraction) and res_frac == Fraction(1, 1)

        DG_dec = cls([(0, 1, {"w": Decimal("1.5")}), (1, 0, {"w": Decimal("2.5")})])
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            res_dec = nx.wiener_index(DG_dec, weight="w")
            assert isinstance(res_dec, Decimal) and res_dec == Decimal("4.0")

        # Critical contract: Decimal mixed with float (0.5 or 0.0) MUST raise TypeError
        for fval in (0.5, 0.0):
            DG_dec_mix = cls([(0, 1, {"w": Decimal("1.5")}), (1, 0, {"w": fval})])
            with pytest.raises(TypeError):
                nx.wiener_index(DG_dec_mix, weight="w")
            with pytest.raises(TypeError):
                nx.wiener_index(DG_dec_mix, weight=w_fn)

        # Disconnected directed graph returns inf
        DG_disc = cls([(0, 1, {"w": big})])
        assert nx.wiener_index(DG_disc, weight="w") == float("inf")

    # Narrow NumPy weights on MultiDiGraph return exact int without RuntimeWarning
    np = pytest.importorskip("numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        MDG_np = nx.MultiDiGraph(
            [
                (0, 1, {"w": np.uint8(100)}),
                (0, 1, {"w": np.uint8(200)}),
                (1, 2, {"w": np.uint8(100)}),
                (2, 0, {"w": np.uint8(100)}),
            ]
        )
        got_mdg = nx.wiener_index(MDG_np, weight="w")
        assert type(got_mdg) is int
        assert got_mdg == 900
