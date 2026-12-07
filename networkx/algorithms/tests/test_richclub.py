import pytest

import networkx as nx


def test_richclub():
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (4, 5)])
    rc = nx.richclub.rich_club_coefficient(G, normalized=False)
    assert rc == {0: 12.0 / 30, 1: 8.0 / 12}

    # test single value
    rc0 = nx.richclub.rich_club_coefficient(G, normalized=False)[0]
    assert rc0 == 12.0 / 30.0


def test_richclub_seed():
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (4, 5)])
    rcNorm = nx.richclub.rich_club_coefficient(G, Q=2, seed=1)
    assert rcNorm == {0: 1.0, 1: 1.0}


def test_richclub_normalized():
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (4, 5)])
    rcNorm = nx.richclub.rich_club_coefficient(G, Q=2, seed=42)
    assert rcNorm == {0: 1.0, 1: 1.0}


def test_rich_club_invalid_n_samples():
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (4, 5)])
    with pytest.raises(ValueError):
        nx.rich_club_coefficient(G, normalized=True, n_samples=0)
    nx.rich_club_coefficient(G, normalized=False, n_samples=0)


def test_rich_club_invalid_q_and_nan_n_samples():
    import decimal
    import warnings
    from decimal import Decimal
    from fractions import Fraction

    G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (4, 5)])
    G_disc = nx.Graph([(0, 1), (0, 2), (1, 2), (3, 4), (4, 5)])

    for graph in (G, G_disc):
        for bad_q in (
            float("nan"),
            float("inf"),
            float("-inf"),
            1e308,
            -1,
            -0.5,
            Decimal("NaN"),
            Decimal("sNaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
            Decimal("-1"),
            Decimal("1e999999"),
            Fraction(-1, 2),
        ):
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                with pytest.raises(ValueError):
                    nx.rich_club_coefficient(graph, normalized=True, Q=bad_q, seed=42)

        # Decimal overflow also raises ValueError when Overflow trap is disabled
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.Overflow] = False
            ctx.traps[decimal.FloatOperation] = True
            with pytest.raises(ValueError):
                nx.rich_club_coefficient(
                    graph, normalized=True, Q=Decimal("1e999999"), seed=42
                )

        for bad_n in (0, -1, float("nan"), Decimal("NaN"), Decimal("sNaN")):
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                with pytest.raises(ValueError):
                    nx.rich_club_coefficient(
                        graph, normalized=True, Q=2, n_samples=bad_n, seed=42
                    )

    # normalized=False keeps ignoring Q and n_samples
    expected_unnorm = {0: 12.0 / 30, 1: 8.0 / 12}
    for ignored_q in (
        float("nan"),
        float("inf"),
        float("-inf"),
        -1,
        Decimal("NaN"),
        Decimal("sNaN"),
    ):
        assert (
            nx.rich_club_coefficient(G, normalized=False, Q=ignored_q)
            == expected_unnorm
        )
    for ignored_n in (0, -1, float("nan"), Decimal("sNaN")):
        assert (
            nx.rich_club_coefficient(G, normalized=False, n_samples=ignored_n)
            == expected_unnorm
        )

    # Valid Q=0 and fractional Q (float, Decimal under FloatOperation trap, Fraction) still work
    assert nx.rich_club_coefficient(G, normalized=True, Q=0, seed=42) == {
        0: 1.0,
        1: 1.0,
    }
    assert nx.rich_club_coefficient(G, normalized=True, Q=0.0, seed=42) == {
        0: 1.0,
        1: 1.0,
    }
    assert nx.rich_club_coefficient(G, normalized=True, Q=0.5, seed=42) == {
        0: 1.0,
        1: 1.0,
    }
    assert nx.rich_club_coefficient(G, normalized=True, Q=Fraction(1, 2), seed=42) == {
        0: 1.0,
        1: 1.0,
    }
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert nx.rich_club_coefficient(
            G, normalized=True, Q=Decimal("0"), seed=42
        ) == {
            0: 1.0,
            1: 1.0,
        }
        assert nx.rich_club_coefficient(
            G, normalized=True, Q=Decimal("0.5"), seed=42
        ) == {0: 1.0, 1: 1.0}

    # E == 0 with non-finite Q still raises ValueError
    for empty_g in (nx.empty_graph(4), nx.empty_graph(2)):
        for bad_empty_q in (float("inf"), float("nan"), Decimal("Infinity")):
            with pytest.raises(ValueError):
                nx.rich_club_coefficient(
                    empty_g, normalized=True, Q=bad_empty_q, seed=42
                )

    # Simulated wide Real whose float() raises OverflowError
    from numbers import Real

    class _OverflowReal(Real):
        def __float__(self):
            raise OverflowError("too large for float")

        def __trunc__(self):
            return 10**400

        def __floor__(self):
            return 10**400

        def __ceil__(self):
            return 10**400

        def __round__(self, ndigits=None):
            return 10**400

        def __abs__(self):
            return self

        def __pos__(self):
            return self

        def __neg__(self):
            return self

        def __add__(self, other):
            return NotImplemented

        def __radd__(self, other):
            return NotImplemented

        def __mul__(self, other):
            return NotImplemented

        def __rmul__(self, other):
            return NotImplemented

        def __truediv__(self, other):
            return NotImplemented

        def __rtruediv__(self, other):
            return NotImplemented

        def __floordiv__(self, other):
            return NotImplemented

        def __rfloordiv__(self, other):
            return NotImplemented

        def __mod__(self, other):
            return NotImplemented

        def __rmod__(self, other):
            return NotImplemented

        def __pow__(self, other):
            return NotImplemented

        def __rpow__(self, other):
            return NotImplemented

        def __eq__(self, other):
            return False

        def __lt__(self, other):
            return False

        def __le__(self, other):
            return False

    with pytest.raises(ValueError):
        nx.rich_club_coefficient(G, normalized=True, Q=_OverflowReal(), seed=42)

    # Narrow / non-finite NumPy Q and n_samples
    np = pytest.importorskip("numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for bad_np_q in (
            np.float64(np.nan),
            np.float64(np.inf),
            np.float64(-np.inf),
            np.float16(np.nan),
            np.float32(-1.0),
            np.longdouble(1e308),
            np.longdouble(1e307),
            np.array(np.longdouble(1e308), dtype=object),
            np.longdouble(np.nan),
            np.longdouble(np.inf),
            np.longdouble(-1.0),
            np.array(Decimal("1e999999")),
        ):
            with pytest.raises(ValueError):
                nx.rich_club_coefficient(G, normalized=True, Q=bad_np_q, seed=42)
        for bad_np_n in (
            np.float64(np.nan),
            np.longdouble(np.nan),
            np.array(Decimal("sNaN")),
            np.array(Decimal("NaN")),
            np.array(np.int8(-1), dtype=object),
        ):
            with pytest.raises(ValueError):
                nx.rich_club_coefficient(
                    G, normalized=True, Q=2, n_samples=bad_np_n, seed=42
                )
        for good_np_q in (
            np.float16(2.0),
            np.uint8(2),
            np.longdouble(2.0),
            np.array(np.uint8(2), dtype=object),
        ):
            rc_q = nx.rich_club_coefficient(G, normalized=True, Q=good_np_q, seed=42)
            assert rc_q == {0: 1.0, 1: 1.0}
            assert all(type(v) is float for v in rc_q.values())
        for good_np_n in (np.uint8(2), np.array(np.uint8(2), dtype=object)):
            rc_n = nx.rich_club_coefficient(
                G, normalized=True, Q=2, n_samples=good_np_n, seed=42
            )
            assert rc_n == {0: 1.0, 1: 1.0}
            assert all(type(v) is float for v in rc_n.values())


def test_richclub2():
    T = nx.balanced_tree(2, 10)
    rc = nx.richclub.rich_club_coefficient(T, normalized=False)
    assert rc == {
        0: 4092 / (2047 * 2046.0),
        1: (2044.0 / (1023 * 1022)),
        2: (2040.0 / (1022 * 1021)),
    }


def test_richclub3():
    # tests edgecase
    G = nx.karate_club_graph()
    rc = nx.rich_club_coefficient(G, normalized=False)
    assert rc == {
        0: 156.0 / 1122,
        1: 154.0 / 1056,
        2: 110.0 / 462,
        3: 78.0 / 240,
        4: 44.0 / 90,
        5: 22.0 / 42,
        6: 10.0 / 20,
        7: 10.0 / 20,
        8: 10.0 / 20,
        9: 6.0 / 12,
        10: 2.0 / 6,
        11: 2.0 / 6,
        12: 0.0,
        13: 0.0,
        14: 0.0,
        15: 0.0,
    }


def test_richclub4():
    G = nx.Graph()
    G.add_edges_from(
        [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (5, 9), (6, 9), (7, 9), (8, 9)]
    )
    rc = nx.rich_club_coefficient(G, normalized=False)
    assert rc == {0: 18 / 90.0, 1: 6 / 12.0, 2: 0.0, 3: 0.0}


def test_richclub_exception():
    with pytest.raises(nx.NetworkXNotImplemented):
        G = nx.DiGraph()
        nx.rich_club_coefficient(G)


def test_rich_club_exception2():
    with pytest.raises(nx.NetworkXNotImplemented):
        G = nx.MultiGraph()
        nx.rich_club_coefficient(G)


def test_rich_club_selfloop():
    G = nx.Graph()  # or DiGraph, MultiGraph, MultiDiGraph, etc
    G.add_edge(1, 1)  # self loop
    G.add_edge(1, 2)
    with pytest.raises(
        Exception,
        match="rich_club_coefficient is not implemented for graphs with self loops.",
    ):
        nx.rich_club_coefficient(G)


def test_rich_club_leq_3_nodes_unnormalized():
    # edgeless graphs upto 3 nodes
    G = nx.Graph()
    rc = nx.rich_club_coefficient(G, normalized=False)
    assert rc == {}

    for i in range(3):
        G.add_node(i)
        rc = nx.rich_club_coefficient(G, normalized=False)
        assert rc == {}

    # 2 nodes, single edge
    G = nx.Graph()
    G.add_edge(0, 1)
    rc = nx.rich_club_coefficient(G, normalized=False)
    assert rc == {0: 1}

    # 3 nodes, single edge
    G = nx.Graph()
    G.add_nodes_from([0, 1, 2])
    G.add_edge(0, 1)
    rc = nx.rich_club_coefficient(G, normalized=False)
    assert rc == {0: 1}

    # 3 nodes, 2 edges
    G.add_edge(1, 2)
    rc = nx.rich_club_coefficient(G, normalized=False)
    assert rc == {0: 2 / 3}

    # 3 nodes, 3 edges
    G.add_edge(0, 2)
    rc = nx.rich_club_coefficient(G, normalized=False)
    assert rc == {0: 1, 1: 1}


def test_rich_club_leq_3_nodes_normalized():
    G = nx.Graph()
    with pytest.raises(nx.NetworkXError, match="Graph has fewer than four nodes"):
        rc = nx.rich_club_coefficient(G, normalized=True)

    for i in range(3):
        G.add_node(i)
        with pytest.raises(nx.NetworkXError, match="Graph has fewer than four nodes"):
            rc = nx.rich_club_coefficient(G, normalized=True)


def test_rich_club_zero_division_error():
    # See gh-8485
    G = nx.Graph([(0, 1), (0, 2), (3, 4), (3, 5), (0, 3), (6, 7)])
    with pytest.raises(nx.NetworkXError):
        nx.rich_club_coefficient(G, normalized=True, Q=1, seed=4)
    # Increasing n_samples avoids the ZeroDivisionError
    rc = nx.rich_club_coefficient(G, normalized=True, Q=1, n_samples=2, seed=4)
    assert len(rc) > 0


def test_rich_club_fractional_q(monkeypatch):
    import decimal
    from decimal import Decimal
    from fractions import Fraction

    C6 = nx.cycle_graph(6)
    # Previously failed on seed=0 (59/100 seeds) due to max_tries = 0.6 < 1
    for seed in range(20):
        expected = nx.rich_club_coefficient(
            C6, normalized=True, Q=Fraction(1, 6), seed=seed
        )
        assert (
            nx.rich_club_coefficient(C6, normalized=True, Q=0.01, seed=seed) == expected
        )

    assert nx.rich_club_coefficient(
        C6, normalized=True, Q=Fraction(1, 100), seed=0
    ) == {0: 1.0, 1: 1.0}
    assert nx.rich_club_coefficient(C6, normalized=True, Q=5e-324, seed=0) == {
        0: 1.0,
        1: 1.0,
    }
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert nx.rich_club_coefficient(
            C6, normalized=True, Q=Decimal("0.01"), seed=0
        ) == {0: 1.0, 1: 1.0}

    # Subgraph view and MultiDiGraph guard
    sub = nx.disjoint_union(C6, nx.path_graph(2)).subgraph(range(6))
    assert nx.rich_club_coefficient(sub, normalized=True, Q=0.01, seed=0) == {
        0: 1.0,
        1: 1.0,
    }
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.rich_club_coefficient(nx.MultiDiGraph())

    # Petersen graph across 50 seeds with fractional Q=0.01
    P = nx.petersen_graph()
    for seed in range(50):
        rc_p = nx.rich_club_coefficient(P, normalized=True, Q=0.01, seed=seed)
        assert rc_p == {0: 1.0, 1: 1.0, 2: 1.0}

    # Large finite Q still hits double_edge_swap validation without overflow or hang
    with pytest.raises(nx.NetworkXError, match="Graph has fewer than four nodes"):
        nx.rich_club_coefficient(nx.path_graph(3), normalized=True, Q=1e306, seed=0)

    with decimal.localcontext() as ctx:
        for trap in (
            decimal.FloatOperation,
            decimal.Inexact,
            decimal.Rounded,
            decimal.Subnormal,
        ):
            ctx.traps[trap] = True
        with pytest.raises(nx.NetworkXError, match="Graph has fewer than four nodes"):
            nx.rich_club_coefficient(
                nx.path_graph(3), normalized=True, Q=Decimal("1e999997"), seed=0
            )

    with decimal.localcontext() as ctx:
        ctx.prec = 2000
        ctx.traps[decimal.FloatOperation] = True
        ctx.traps[decimal.Inexact] = True
        q_large_frac = Decimal("1" + "0" * 1001 + ".5")
        with pytest.raises(nx.NetworkXError, match="Graph has fewer than four nodes"):
            nx.rich_club_coefficient(
                nx.path_graph(2), normalized=True, Q=q_large_frac, seed=0
            )

    # Verify exact integer (nswap, max_tries) passed to double_edge_swap
    recorded = []
    orig_swap = nx.double_edge_swap

    def spy_swap(G, nswap=1, max_tries=100, seed=None):
        recorded.append((type(nswap), nswap, type(max_tries), max_tries))
        return orig_swap(G, nswap, max_tries=max_tries, seed=seed)

    monkeypatch.setattr(nx, "double_edge_swap", spy_swap)
    nx.rich_club_coefficient(C6, normalized=True, Q=0, seed=0)
    nx.rich_club_coefficient(C6, normalized=True, Q=0.0, seed=0)
    nx.rich_club_coefficient(C6, normalized=True, Q=0.01, seed=0)
    nx.rich_club_coefficient(
        nx.cycle_graph(5), normalized=True, Q=Fraction(3, 2), seed=0
    )
    assert recorded == [
        (int, 0, int, 0),
        (int, 0, int, 0),
        (int, 1, int, 10),
        (int, 8, int, 80),
    ]

    np = pytest.importorskip("numpy")
    for q_np in (np.float32(0.01), np.float16(0.01)):
        assert nx.rich_club_coefficient(C6, normalized=True, Q=q_np, seed=0) == {
            0: 1.0,
            1: 1.0,
        }


# def test_richclub2_normalized():
#    T = nx.balanced_tree(2,10)
#    rcNorm = nx.richclub.rich_club_coefficient(T,Q=2)
#    assert_true(rcNorm[0] ==1.0 and rcNorm[1] < 0.9 and rcNorm[2] < 0.9)
