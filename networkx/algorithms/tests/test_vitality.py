import math
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx


class TestClosenessVitality:
    def test_unweighted(self):
        G = nx.cycle_graph(3)
        vitality = nx.closeness_vitality(G)
        assert vitality == {0: 2, 1: 2, 2: 2}

    def test_weighted(self):
        G = nx.Graph()
        nx.add_cycle(G, [0, 1, 2], weight=2)
        vitality = nx.closeness_vitality(G, weight="weight")
        assert vitality == {0: 4, 1: 4, 2: 4}

    def test_unweighted_digraph(self):
        G = nx.DiGraph(nx.cycle_graph(3))
        vitality = nx.closeness_vitality(G)
        assert vitality == {0: 4, 1: 4, 2: 4}

    def test_weighted_digraph(self):
        G = nx.DiGraph()
        nx.add_cycle(G, [0, 1, 2], weight=2)
        nx.add_cycle(G, [2, 1, 0], weight=2)
        vitality = nx.closeness_vitality(G, weight="weight")
        assert vitality == {0: 8, 1: 8, 2: 8}

    def test_weighted_multidigraph(self):
        G = nx.MultiDiGraph()
        nx.add_cycle(G, [0, 1, 2], weight=2)
        nx.add_cycle(G, [2, 1, 0], weight=2)
        vitality = nx.closeness_vitality(G, weight="weight")
        assert vitality == {0: 8, 1: 8, 2: 8}

    def test_disconnecting_graph(self):
        """Tests that the closeness vitality of a node whose removal
        disconnects the graph is negative infinity.

        """
        G = nx.path_graph(3)
        assert nx.closeness_vitality(G, node=1) == -float("inf")

    @pytest.mark.parametrize(
        "cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    def test_empty_graph(self, cls):
        G = cls()
        assert nx.closeness_vitality(G) == {}
        with pytest.raises(nx.NodeNotFound):
            nx.closeness_vitality(G, node=0)

    @pytest.mark.parametrize(
        "cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    def test_single_node_graph(self, cls):
        G = nx.empty_graph(1, create_using=cls)
        assert nx.closeness_vitality(G) == {0: 0.0}
        assert nx.closeness_vitality(G, node=0) == 0.0

        G.add_edge(0, 0, weight=2.0)
        assert nx.closeness_vitality(G, weight="weight") == {0: 0.0}
        assert nx.closeness_vitality(G, node=0, weight="weight") == 0.0

    def test_node_not_found(self):
        for G in (
            nx.cycle_graph(3),
            nx.DiGraph(nx.cycle_graph(3)),
            nx.empty_graph(1),
        ):
            with pytest.raises(nx.NodeNotFound):
                nx.closeness_vitality(G, node=99)

    @pytest.mark.parametrize(
        "cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    def test_decimal_weights_connected_and_disconnecting(self, cls):
        G_dec = cls()
        G_flt = cls()
        edges = [(0, 1), (1, 2)]
        if G_dec.is_directed():
            edges += [(1, 0), (2, 1)]
        for u, v in edges:
            G_dec.add_edge(u, v, weight=Decimal("1.5"))
            G_flt.add_edge(u, v, weight=1.5)

        vit_dec = nx.closeness_vitality(G_dec, weight="weight")
        vit_flt = nx.closeness_vitality(G_flt, weight="weight")

        assert vit_dec[1] == -float("inf")
        assert isinstance(vit_dec[0], Decimal)
        assert isinstance(vit_dec[2], Decimal)
        assert float(vit_dec[0]) == pytest.approx(vit_flt[0])
        assert float(vit_dec[2]) == pytest.approx(vit_flt[2])

    def test_decimal_edge_cases(self):
        # Decimal("Infinity") wiener_index with disconnecting node -> NaN
        G_inf = nx.Graph()
        G_inf.add_edge(0, 1, weight=Decimal("Infinity"))
        G_inf.add_edge(1, 2, weight=Decimal("1"))
        assert math.isnan(nx.closeness_vitality(G_inf, node=1, weight="weight"))

        # Disconnected G (float("inf")) with connected Decimal subgraph G - {2}
        G_disc = nx.Graph()
        G_disc.add_edge(0, 1, weight=Decimal("1.5"))
        G_disc.add_node(2)
        assert nx.closeness_vitality(G_disc, node=2, weight="weight") == float("inf")
        assert math.isnan(nx.closeness_vitality(G_disc, node=0, weight="weight"))

        # Mixed Decimal + missing default weight (1): G - {0} has float wiener_index
        G_mix = nx.Graph()
        G_mix.add_edge(0, 1, weight=Decimal("2"))
        G_mix.add_edge(0, 2, weight=Decimal("2"))
        G_mix.add_edge(1, 2)
        vit_mix = nx.closeness_vitality(G_mix, node=0, weight="weight")
        assert isinstance(vit_mix, Decimal)
        assert vit_mix == Decimal("4")

        # 1-node graph with explicit Decimal wiener_index vs non-Decimal float return
        G1 = nx.empty_graph(1)
        v_dec = nx.closeness_vitality(G1, node=0, wiener_index=Decimal("0"))
        assert isinstance(v_dec, Decimal) and v_dec == Decimal("0")
        v_flt = nx.closeness_vitality(G1, node=0)
        assert isinstance(v_flt, float) and v_flt == 0.0

    def test_nonfinite_and_large_numeric_edge_cases(self):
        # Decimal sNaN/NaN wiener_index against int after=0 on 2-node DiGraph
        D2 = nx.DiGraph([(0, 1), (1, 0)])
        assert math.isnan(
            nx.closeness_vitality(D2, node=0, wiener_index=Decimal("sNaN"))
        )
        assert math.isnan(
            nx.closeness_vitality(D2, node=0, wiener_index=Decimal("NaN"))
        )

        # Disconnecting 10**400 DiGraph must return -inf without OverflowError
        big = 10**400
        G_big = nx.DiGraph(
            [
                (0, 1, {"w": big}),
                (1, 0, {"w": big}),
                (1, 2, {"w": big}),
                (2, 1, {"w": big}),
            ]
        )
        assert nx.closeness_vitality(G_big, node=1, weight="w") == -float("inf")
        assert nx.closeness_vitality(G_big, node=0, weight="w") == 6 * big

        G_big_disc = nx.DiGraph([(0, 1, {"w": big}), (1, 0, {"w": big})])
        G_big_disc.add_node(2)
        assert nx.closeness_vitality(G_big_disc, node=2, weight="w") == float("inf")

        # Disconnecting Fraction(10**400, 1) Graph must return -inf without OverflowError
        big_frac = Fraction(big, 1)
        G_frac = nx.path_graph(3)
        for u, v in G_frac.edges():
            G_frac[u][v]["w"] = big_frac
        assert nx.closeness_vitality(G_frac, node=1, weight="w") == -float("inf")
        assert nx.closeness_vitality(G_frac, node=0, weight="w") == 3 * big_frac

        G_frac_disc = nx.Graph([(0, 1, {"w": big_frac})])
        G_frac_disc.add_node(2)
        assert nx.closeness_vitality(G_frac_disc, node=2, weight="w") == float("inf")

        # 2-node undirected Fraction(10**400, 1) graph: 1-node subgraph has float 0.0
        G_frac2 = nx.Graph([(0, 1, {"w": big_frac})])
        vit_frac2 = nx.closeness_vitality(G_frac2, weight="w")
        assert vit_frac2 == {0: big_frac, 1: big_frac}
        assert isinstance(vit_frac2[0], Fraction) and isinstance(vit_frac2[1], Fraction)

        # Mixed Fraction(10**400, 1) + missing default weight edge (1, 2):
        # G - {0} has float wiener_index 1.0, must subtract exactly without OverflowError
        G_frac_mix = nx.Graph()
        G_frac_mix.add_edge(0, 1, w=big_frac)
        G_frac_mix.add_edge(0, 2, w=big_frac)
        G_frac_mix.add_edge(1, 2)
        vit_frac_mix = nx.closeness_vitality(G_frac_mix, node=0, weight="w")
        assert isinstance(vit_frac_mix, Fraction)
        assert vit_frac_mix == 2 * big_frac

        # Reverse (float, Fraction) direction via explicit float wiener_index
        vit_flt_frac = nx.closeness_vitality(
            G_frac, node=0, weight="w", wiener_index=1.0
        )
        assert isinstance(vit_flt_frac, Fraction)
        assert vit_flt_frac == Fraction(1, 1) - big_frac

        # 1-node graph with huge int wiener_index=10**400 against after=0.0
        vit_big1 = nx.closeness_vitality(nx.empty_graph(1), node=0, wiener_index=big)
        assert isinstance(vit_big1, Fraction)
        assert vit_big1 == big_frac
        # Normal 1-node int 0 against after=0.0 preserves float return
        vit_zero1 = nx.closeness_vitality(nx.empty_graph(1), node=0, wiener_index=0)
        assert isinstance(vit_zero1, float) and vit_zero1 == 0.0

    @pytest.mark.parametrize(
        "cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    def test_narrow_numpy_wiener_index_no_wrap_or_overflow(self, cls):
        import decimal
        import warnings

        np = pytest.importorskip("numpy")

        # Build a graph where removing node 0 leaves subgraph {1, 2} with exact
        # integer Wiener index 200 (directed) or float 200.0 (undirected).
        G = cls()
        G.add_edge(0, 1, w=10)
        G.add_edge(0, 2, w=10)
        G.add_edge(1, 2, w=100 if G.is_directed() else 200)
        G.add_edge(1, 1, w=5)  # self-loop must not affect distances
        if G.is_directed():
            G.add_edge(1, 0, w=10)
            G.add_edge(2, 0, w=10)
            G.add_edge(2, 1, w=100)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            for wi in (
                np.uint8(20),
                np.int8(20),
                np.array(20, dtype=np.uint8),
                np.array(20, dtype=np.int8),
                np.array(np.uint8(20), dtype=object),
            ):
                got = nx.closeness_vitality(G, node=0, weight="w", wiener_index=wi)
                assert type(got) is (int if G.is_directed() else float)
                assert got == -180

            for wi_ld in (
                np.longdouble(20.0),
                np.array(np.longdouble(20.0), dtype=object),
            ):
                got_ld = nx.closeness_vitality(
                    G, node=0, weight="w", wiener_index=wi_ld
                )
                assert type(got_ld) is float
                assert got_ld == -180.0

            # np.float16(10.0) against large after=100000.0 must not overflow to -inf
            G_large = cls()
            G_large.add_edge(0, 1, w=1.0)
            G_large.add_edge(0, 2, w=1.0)
            G_large.add_edge(1, 2, w=50000.0 if G_large.is_directed() else 100000.0)
            if G_large.is_directed():
                G_large.add_edge(1, 0, w=1.0)
                G_large.add_edge(2, 0, w=1.0)
                G_large.add_edge(2, 1, w=50000.0)

            for wi_f16 in (np.float16(10.0), np.array(10.0, dtype=np.float16)):
                got_f16 = nx.closeness_vitality(
                    G_large, node=0, weight="w", wiener_index=wi_f16
                )
                assert type(got_f16) is float
                assert math.isfinite(got_f16)
                assert got_f16 == -99990.0

            # Dict return (node=None) with narrow NumPy wiener_index
            vit_all = nx.closeness_vitality(G, weight="w", wiener_index=np.uint8(20))
            assert vit_all[0] == -180
            assert type(vit_all[0]) is (int if G.is_directed() else float)

            # Non-finite narrow NumPy wiener_index on connected and disconnected graphs
            assert nx.closeness_vitality(
                G, node=0, weight="w", wiener_index=np.float16(float("inf"))
            ) == float("inf")
            assert math.isnan(
                nx.closeness_vitality(
                    G, node=0, weight="w", wiener_index=np.float16(float("nan"))
                )
            )
            G_disc = cls()
            G_disc.add_edge(1, 2, w=10)
            if G_disc.is_directed():
                G_disc.add_edge(2, 1, w=10)
            G_disc.add_node(0)
            assert math.isnan(
                nx.closeness_vitality(
                    G_disc, node=1, weight="w", wiener_index=np.float16(float("inf"))
                )
            )

            # np.float32 wiener_index against Decimal-weighted subgraph under FloatOperation trap
            G_dec = cls()
            G_dec.add_edge(0, 1, w=Decimal("1.5"))
            G_dec.add_edge(0, 2, w=Decimal("1.5"))
            G_dec.add_edge(
                1, 2, w=Decimal("0.75") if G_dec.is_directed() else Decimal("1.5")
            )
            if G_dec.is_directed():
                G_dec.add_edge(1, 0, w=Decimal("1.5"))
                G_dec.add_edge(2, 0, w=Decimal("1.5"))
                G_dec.add_edge(2, 1, w=Decimal("0.75"))

            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                got_f32_dec = nx.closeness_vitality(
                    G_dec, node=0, weight="w", wiener_index=np.float32(4.5)
                )
                assert isinstance(got_f32_dec, Decimal)
                assert got_f32_dec == Decimal("3.0")

                got_ld_dec = nx.closeness_vitality(
                    G_dec, node=0, weight="w", wiener_index=np.longdouble(4.5)
                )
                assert isinstance(got_ld_dec, Decimal)
                assert got_ld_dec == Decimal("3.0")

            # np.longdouble against Fraction(1, 3), Fraction(10**400, 1), and 10**400
            big = 10**400
            G_frac = cls()
            G_frac.add_edge(0, 1, w=Fraction(1, 3))
            G_frac.add_edge(0, 2, w=Fraction(1, 3))
            G_frac.add_edge(
                1, 2, w=Fraction(1, 6) if G_frac.is_directed() else Fraction(1, 3)
            )
            if G_frac.is_directed():
                G_frac.add_edge(1, 0, w=Fraction(1, 3))
                G_frac.add_edge(2, 0, w=Fraction(1, 3))
                G_frac.add_edge(2, 1, w=Fraction(1, 6))

            got_ld_frac = nx.closeness_vitality(
                G_frac, node=0, weight="w", wiener_index=np.longdouble(4.5)
            )
            assert isinstance(got_ld_frac, Fraction)
            assert got_ld_frac == Fraction(25, 6)

            big_frac = Fraction(big, 1)
            G_frac_big = cls()
            G_frac_big.add_edge(0, 1, w=Fraction(1, 1))
            G_frac_big.add_edge(0, 2, w=Fraction(1, 1))
            G_frac_big.add_edge(
                1, 2, w=big_frac / 2 if G_frac_big.is_directed() else big_frac
            )
            if G_frac_big.is_directed():
                G_frac_big.add_edge(1, 0, w=Fraction(1, 1))
                G_frac_big.add_edge(2, 0, w=Fraction(1, 1))
                G_frac_big.add_edge(2, 1, w=big_frac / 2)

            got_ld_frac_big = nx.closeness_vitality(
                G_frac_big, node=0, weight="w", wiener_index=np.longdouble(4.5)
            )
            assert isinstance(got_ld_frac_big, Fraction)
            assert got_ld_frac_big == Fraction(9, 2) - big_frac

            G_big = cls()
            G_big.add_edge(0, 1, w=1)
            G_big.add_edge(0, 2, w=1)
            G_big.add_edge(1, 2, w=big // 2 if G_big.is_directed() else big)
            if G_big.is_directed():
                G_big.add_edge(1, 0, w=1)
                G_big.add_edge(2, 0, w=1)
                G_big.add_edge(2, 1, w=big // 2)

            got_ld_big = nx.closeness_vitality(
                G_big, node=0, weight="w", wiener_index=np.longdouble(10.0)
            )
            assert isinstance(got_ld_big, Fraction)
            assert got_ld_big == Fraction(10 - big, 1)

            # Non-finite np.longdouble
            assert nx.closeness_vitality(
                G, node=0, weight="w", wiener_index=np.longdouble(float("inf"))
            ) == float("inf")
            assert math.isnan(
                nx.closeness_vitality(
                    G, node=0, weight="w", wiener_index=np.longdouble(float("nan"))
                )
            )

            # Simulated >8-byte wide float (as on 16-byte longdouble platforms)
            class _WideFloat:
                class _DType:
                    kind = "f"
                    itemsize = 16

                dtype = _DType()

                def __init__(self, num, den=1):
                    self._num = num
                    self._den = den

                def as_integer_ratio(self):
                    return (self._num, self._den)

                def __float__(self):
                    return float(Fraction(self._num, self._den))

                def __eq__(self, other):
                    if isinstance(other, _WideFloat):
                        return self._num * other._den == other._num * self._den
                    if isinstance(other, float) and not math.isfinite(other):
                        return False
                    return Fraction(self._num, self._den) == other

            wide_huge = _WideFloat(big, 1)
            wide_prec = _WideFloat((1 << 60) + 1, 1 << 60)
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                got_wide_dec = nx.closeness_vitality(
                    G_dec, node=0, weight="w", wiener_index=wide_huge
                )
                assert isinstance(got_wide_dec, Fraction)
                assert got_wide_dec == Fraction(big, 1) - Fraction(3, 2)
            got_wide_prec = nx.closeness_vitality(
                G_frac, node=0, weight="w", wiener_index=wide_prec
            )
            assert isinstance(got_wide_prec, Fraction)
            assert got_wide_prec == Fraction((1 << 60) + 1, 1 << 60) - Fraction(1, 3)
            assert nx.closeness_vitality(
                G_disc, node=1, weight="w", wiener_index=wide_huge
            ) == float("-inf")

    @pytest.mark.parametrize(
        "cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    def test_decimal_fraction_bridging_under_float_operation_trap(self, cls):
        import decimal

        G_frac = cls()
        G_frac.add_edge(
            0, 1, w=Fraction(1, 6) if G_frac.is_directed() else Fraction(1, 3)
        )
        G_frac.add_edge(
            0, 2, w=Fraction(1, 6) if G_frac.is_directed() else Fraction(1, 3)
        )
        G_frac.add_edge(
            1, 2, w=Fraction(1, 6) if G_frac.is_directed() else Fraction(1, 3)
        )
        G_frac.add_edge(1, 1, w=Fraction(5, 1))
        if G_frac.is_directed():
            G_frac.add_edge(1, 0, w=Fraction(1, 6))
            G_frac.add_edge(2, 0, w=Fraction(1, 6))
            G_frac.add_edge(2, 1, w=Fraction(1, 6))

        G_dec = cls()
        G_dec.add_edge(
            0, 1, w=Decimal("1.25") if G_dec.is_directed() else Decimal("2.5")
        )
        G_dec.add_edge(
            0, 2, w=Decimal("1.25") if G_dec.is_directed() else Decimal("2.5")
        )
        G_dec.add_edge(
            1, 2, w=Decimal("1.25") if G_dec.is_directed() else Decimal("2.5")
        )
        if G_dec.is_directed():
            G_dec.add_edge(1, 0, w=Decimal("1.25"))
            G_dec.add_edge(2, 0, w=Decimal("1.25"))
            G_dec.add_edge(2, 1, w=Decimal("1.25"))

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            # Decimal - Fraction -> exact Fraction
            got_df = nx.closeness_vitality(
                G_frac, node=0, weight="w", wiener_index=Decimal("2.5")
            )
            assert isinstance(got_df, Fraction)
            assert got_df == Fraction(13, 6)

            # Fraction - Decimal -> exact Fraction
            got_fd = nx.closeness_vitality(
                G_dec, node=0, weight="w", wiener_index=Fraction(1, 3)
            )
            assert isinstance(got_fd, Fraction)
            assert got_fd == Fraction(-13, 6)

            # Huge Decimal("1e500") - Fraction(1, 3) and Decimal("1e5000") - Fraction(1, 2)
            got_big = nx.closeness_vitality(
                G_frac, node=0, weight="w", wiener_index=Decimal("1e500")
            )
            assert isinstance(got_big, Fraction)
            assert got_big == Fraction(10**500, 1) - Fraction(1, 3)

            G_half = cls()
            G_half.add_edge(
                0, 1, w=Fraction(1, 4) if G_half.is_directed() else Fraction(1, 2)
            )
            G_half.add_edge(
                0, 2, w=Fraction(1, 4) if G_half.is_directed() else Fraction(1, 2)
            )
            G_half.add_edge(
                1, 2, w=Fraction(1, 4) if G_half.is_directed() else Fraction(1, 2)
            )
            if G_half.is_directed():
                G_half.add_edge(1, 0, w=Fraction(1, 4))
                G_half.add_edge(2, 0, w=Fraction(1, 4))
                G_half.add_edge(2, 1, w=Fraction(1, 4))

            got_5000 = nx.closeness_vitality(
                G_half, node=0, weight="w", wiener_index=Decimal("1e5000")
            )
            assert isinstance(got_5000, Fraction)
            assert got_5000 == Fraction(10**5000, 1) - Fraction(1, 2)

            G_dec_5000 = cls()
            G_dec_5000.add_edge(0, 1, w=Decimal("1"))
            G_dec_5000.add_edge(0, 2, w=Decimal("1"))
            G_dec_5000.add_edge(
                1,
                2,
                w=Decimal("5e4999") if G_dec_5000.is_directed() else Decimal("1e5000"),
            )
            if G_dec_5000.is_directed():
                G_dec_5000.add_edge(1, 0, w=Decimal("1"))
                G_dec_5000.add_edge(2, 0, w=Decimal("1"))
                G_dec_5000.add_edge(2, 1, w=Decimal("5e4999"))

            got_5000_rev = nx.closeness_vitality(
                G_dec_5000, node=0, weight="w", wiener_index=Fraction(1, 2)
            )
            assert isinstance(got_5000_rev, Fraction)
            assert got_5000_rev == Fraction(1, 2) - Fraction(10**5000, 1)

            # Non-finite Decimal against Fraction subgraph
            assert nx.closeness_vitality(
                G_frac, node=0, weight="w", wiener_index=Decimal("Infinity")
            ) == float("inf")
            assert nx.closeness_vitality(
                G_frac, node=0, weight="w", wiener_index=Decimal("-Infinity")
            ) == float("-inf")
            assert math.isnan(
                nx.closeness_vitality(
                    G_frac, node=0, weight="w", wiener_index=Decimal("sNaN")
                )
            )

            # Disconnected Fraction graph with Decimal wiener_index
            G_disc = cls()
            G_disc.add_edge(0, 1, w=Fraction(1, 3))
            if G_disc.is_directed():
                G_disc.add_edge(1, 0, w=Fraction(1, 3))
            G_disc.add_node(2)
            assert nx.closeness_vitality(
                G_disc, node=0, weight="w", wiener_index=Decimal("2.5")
            ) == float("-inf")
