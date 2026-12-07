"""
Tests for degree centrality.
"""

import pytest

import networkx as nx
from networkx.algorithms.centrality import harmonic_centrality


class TestClosenessCentrality:
    @classmethod
    def setup_class(cls):
        cls.P3 = nx.path_graph(3)
        cls.P4 = nx.path_graph(4)
        cls.K5 = nx.complete_graph(5)

        cls.C4 = nx.cycle_graph(4)
        cls.C4_directed = nx.cycle_graph(4, create_using=nx.DiGraph)

        cls.C5 = nx.cycle_graph(5)

        cls.T = nx.balanced_tree(r=2, h=2)

        cls.Gb = nx.DiGraph()
        cls.Gb.add_edges_from([(0, 1), (0, 2), (0, 4), (2, 1), (2, 3), (4, 3)])

    def test_p3_harmonic(self):
        c = harmonic_centrality(self.P3)
        d = {0: 1.5, 1: 2, 2: 1.5}
        for n in sorted(self.P3):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_p4_harmonic(self):
        c = harmonic_centrality(self.P4)
        d = {0: 1.8333333, 1: 2.5, 2: 2.5, 3: 1.8333333}
        for n in sorted(self.P4):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_clique_complete(self):
        c = harmonic_centrality(self.K5)
        d = {0: 4, 1: 4, 2: 4, 3: 4, 4: 4}
        for n in sorted(self.P3):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_cycle_C4(self):
        c = harmonic_centrality(self.C4)
        d = {0: 2.5, 1: 2.5, 2: 2.5, 3: 2.5}
        for n in sorted(self.C4):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_cycle_C5(self):
        c = harmonic_centrality(self.C5)
        d = {0: 3, 1: 3, 2: 3, 3: 3, 4: 3, 5: 4}
        for n in sorted(self.C5):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_bal_tree(self):
        c = harmonic_centrality(self.T)
        d = {0: 4.0, 1: 4.1666, 2: 4.1666, 3: 2.8333, 4: 2.8333, 5: 2.8333, 6: 2.8333}
        for n in sorted(self.T):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_exampleGraph(self):
        c = harmonic_centrality(self.Gb)
        d = {0: 0, 1: 2, 2: 1, 3: 2.5, 4: 1}
        for n in sorted(self.Gb):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_weighted_harmonic(self):
        XG = nx.DiGraph()
        XG.add_weighted_edges_from(
            [
                ("a", "b", 10),
                ("d", "c", 5),
                ("a", "c", 1),
                ("e", "f", 2),
                ("f", "c", 1),
                ("a", "f", 3),
            ]
        )
        c = harmonic_centrality(XG, distance="weight")
        d = {"a": 0, "b": 0.1, "c": 2.533, "d": 0, "e": 0, "f": 0.83333}
        for n in sorted(XG):
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_empty(self):
        G = nx.DiGraph()
        c = harmonic_centrality(G, distance="weight")
        d = {}
        assert c == d

    def test_singleton(self):
        G = nx.DiGraph()
        G.add_node(0)
        c = harmonic_centrality(G, distance="weight")
        d = {0: 0}
        assert c == d

    def test_cycle_c4_directed(self):
        c = harmonic_centrality(self.C4_directed, nbunch=[0, 1], sources=[1, 2])
        d = {0: 0.833, 1: 0.333}
        for n in [0, 1]:
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_cycle_c4_directed_subset(self):
        c = harmonic_centrality(self.C4_directed, nbunch=[0, 1])
        d = 1.833
        for n in [0, 1]:
            assert c[n] == pytest.approx(d, abs=1e-3)

    def test_p3_harmonic_subset(self):
        c = harmonic_centrality(self.P3, sources=[0, 1])
        d = {0: 1, 1: 1, 2: 1.5}
        for n in self.P3:
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    def test_p4_harmonic_subset(self):
        c = harmonic_centrality(self.P4, nbunch=[2, 3], sources=[0, 1])
        d = {2: 1.5, 3: 0.8333333}
        for n in [2, 3]:
            assert c[n] == pytest.approx(d[n], abs=1e-3)

    @pytest.mark.parametrize(
        "graph_cls", [nx.DiGraph, nx.MultiDiGraph, nx.Graph, nx.MultiGraph]
    )
    def test_callable_distance_subset_nbunch(self, graph_cls):
        G = graph_cls()
        G.add_edge(0, 1, w=2)
        if G.is_multigraph():
            G.add_edge(0, 1, w=10)
        G.add_edge(1, 2, w=3)

        def weight(u, v, d):
            if G.is_multigraph():
                base = min(edge_attr["w"] for edge_attr in d.values())
            else:
                base = d["w"]
            return base if u < v else base * 10

        full = harmonic_centrality(G, distance=weight)
        for n in G:
            sub = harmonic_centrality(G, nbunch=[n], distance=weight)
            assert sub[n] == pytest.approx(full[n])

    def test_harmonic_centrality_narrow_numpy_weights(self):
        import warnings

        np = pytest.importorskip("numpy")

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # float16 and float32 weights must promote to float64 precision
            for dtype, val in (
                (np.float16, 0.75),
                (np.float32, 0.75),
                (np.float16, 0.1),
                (np.float16, 40000),
                (np.uint8, 100),
                (np.int8, 50),
            ):
                G = nx.path_graph(4)
                G_ref = nx.path_graph(4)
                w = dtype(val)
                w_ref = float(w)
                for u, v in G.edges():
                    G[u][v]["weight"] = w
                    G_ref[u][v]["weight"] = w_ref

                got = harmonic_centrality(G, distance="weight")
                expected = harmonic_centrality(G_ref, distance="weight")
                for n in G:
                    assert type(got[n]) is float
                    assert got[n] == pytest.approx(expected[n], rel=1e-12, abs=1e-12)

                # Transposed path (len(nbunch) < len(sources))
                got_sub = harmonic_centrality(G, nbunch=[0], distance="weight")
                assert type(got_sub[0]) is float
                assert got_sub[0] == pytest.approx(expected[0], rel=1e-12, abs=1e-12)

                # Callable distance returning narrow NumPy scalar
                got_call = harmonic_centrality(G, distance=lambda u, v, d: d["weight"])
                for n in G:
                    assert type(got_call[n]) is float
                    assert got_call[n] == pytest.approx(
                        expected[n], rel=1e-12, abs=1e-12
                    )

            # MultiGraph with narrow NumPy weights
            MG = nx.MultiGraph()
            MG.add_edge(0, 1, weight=np.float16(0.75))
            MG.add_edge(0, 1, weight=np.float16(2.0))
            MG.add_edge(1, 2, weight=np.float16(0.75))
            MG.add_edge(2, 3, weight=np.float16(0.75))
            got_mg = harmonic_centrality(MG, distance="weight")
            assert type(got_mg[0]) is float
            assert got_mg[0] == pytest.approx(
                1 / 0.75 + 1 / 1.5 + 1 / 2.25, rel=1e-12, abs=1e-12
            )

    def test_harmonic_centrality_decimal_fraction_and_special_distances(self):
        from decimal import Decimal
        from fractions import Fraction

        G_dec = nx.path_graph(4)
        for u, v in G_dec.edges():
            G_dec[u][v]["weight"] = Decimal("0.75")
        hc_dec = harmonic_centrality(G_dec, distance="weight")
        assert float(hc_dec[0]) == pytest.approx(1 / 0.75 + 1 / 1.5 + 1 / 2.25)

        G_frac = nx.path_graph(4)
        for u, v in G_frac.edges():
            G_frac[u][v]["weight"] = Fraction(3, 4)
        hc_frac = harmonic_centrality(G_frac, distance="weight")
        assert hc_frac[0] == Fraction(22, 9)

        G_inf = nx.path_graph(3)
        for u, v in G_inf.edges():
            G_inf[u][v]["weight"] = float("inf")
        assert harmonic_centrality(G_inf, distance="weight") == {
            0: 0.0,
            1: 0.0,
            2: 0.0,
        }

        G_zero = nx.Graph([(0, 1, {"weight": 0}), (1, 2, {"weight": 2})])
        assert harmonic_centrality(G_zero, distance="weight") == pytest.approx(
            {0: 0.5, 1: 0.5, 2: 1.0}
        )

    def test_harmonic_centrality_mixed_decimal_and_int_weights(self):
        from decimal import Decimal
        from fractions import Fraction

        # Pure Decimal and pure Fraction still preserve exact types
        G_pure_dec = nx.path_graph(4)
        for u, v in G_pure_dec.edges():
            G_pure_dec[u][v]["weight"] = Decimal("0.75")
        hc_pure_dec = harmonic_centrality(G_pure_dec, distance="weight")
        assert isinstance(hc_pure_dec[0], Decimal)

        G_pure_frac = nx.path_graph(4)
        for u, v in G_pure_frac.edges():
            G_pure_frac[u][v]["weight"] = Fraction(3, 4)
        hc_pure_frac = harmonic_centrality(G_pure_frac, distance="weight")
        assert isinstance(hc_pure_frac[0], Fraction)
        assert hc_pure_frac[0] == Fraction(22, 9)

        # Mixing Decimal with missing/default int(1) in both encounter orders
        for edges, ref_edges in [
            (
                [(0, 1, {"weight": Decimal("2.0")}), (1, 2)],
                [(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0})],
            ),
            (
                [(0, 1), (1, 2, {"weight": Decimal("2.0")})],
                [(0, 1, {"weight": 1.0}), (1, 2, {"weight": 2.0})],
            ),
        ]:
            G = nx.Graph(edges)
            G_ref = nx.Graph(ref_edges)
            expected = harmonic_centrality(G_ref, distance="weight")
            got = harmonic_centrality(G, distance="weight")
            for n in G:
                assert float(got[n]) == pytest.approx(expected[n], abs=1e-12)
                sub = harmonic_centrality(G, nbunch=[n], distance="weight")
                assert float(sub[n]) == pytest.approx(expected[n], abs=1e-12)

        # DiGraph with self-loop, disconnected node, Decimal + explicit int
        DG = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("2.0")}),
                (2, 1, {"weight": 1}),
                (1, 1, {"weight": Decimal("5.0")}),
            ]
        )
        DG.add_node(3)
        got_dg = harmonic_centrality(DG, distance="weight")
        assert {k: float(v) for k, v in got_dg.items()} == pytest.approx(
            {0: 0, 1: 1.5, 2: 0, 3: 0}, abs=1e-12
        )
        assert float(
            harmonic_centrality(DG, nbunch=[1], distance="weight")[1]
        ) == pytest.approx(1.5, abs=1e-12)

        # MultiGraph and MultiDiGraph mixing Decimal and missing/int edges
        for graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
            MG = graph_cls(
                [
                    (0, 1, {"weight": Decimal("2.0")}),
                    (0, 1),
                    (1, 2, {"weight": Decimal("0.5")}),
                ]
            )
            MG_ref = graph_cls(
                [
                    (0, 1, {"weight": 2.0}),
                    (0, 1, {"weight": 1.0}),
                    (1, 2, {"weight": 0.5}),
                ]
            )
            expected_mg = harmonic_centrality(MG_ref, distance="weight")
            got_mg = harmonic_centrality(MG, distance="weight")
            for n in MG:
                assert float(got_mg[n]) == pytest.approx(expected_mg[n], abs=1e-12)
                sub_mg = harmonic_centrality(MG, nbunch=[n], distance="weight")
                assert float(sub_mg[n]) == pytest.approx(expected_mg[n], abs=1e-12)

        # Callable distance returning mixed Decimal and int (normal + transposed)
        for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            GC = graph_cls()
            GC.add_edge(0, 1, w=Decimal("2.0"))
            if GC.is_multigraph():
                GC.add_edge(0, 1, w=Decimal("5.0"))
            GC.add_edge(1, 2, w=1)

            def dist_fn(u, v, d, is_multi=GC.is_multigraph()):
                if is_multi:
                    return min(attr["w"] for attr in d.values())
                return d["w"]

            def dist_ref(u, v, d, is_multi=GC.is_multigraph()):
                if is_multi:
                    return float(min(attr["w"] for attr in d.values()))
                return float(d["w"])

            expected_c = harmonic_centrality(GC, distance=dist_ref)
            got_c = harmonic_centrality(GC, distance=dist_fn)
            for n in GC:
                assert float(got_c[n]) == pytest.approx(expected_c[n], abs=1e-12)
                sub_c = harmonic_centrality(GC, nbunch=[n], distance=dist_fn)
                assert float(sub_c[n]) == pytest.approx(expected_c[n], abs=1e-12)

        # Mixing Decimal and Fraction into the same target node
        G_df = nx.DiGraph(
            [
                (1, 0, {"weight": Decimal("2")}),
                (2, 0, {"weight": Fraction(1, 2)}),
            ]
        )
        assert harmonic_centrality(G_df, distance="weight")[0] == pytest.approx(
            2.5, abs=1e-12
        )
        assert harmonic_centrality(G_df, nbunch=[0], distance="weight")[
            0
        ] == pytest.approx(2.5, abs=1e-12)

    def test_harmonic_centrality_negative_weights_consistent_across_nbunch(self):
        from decimal import Decimal
        from fractions import Fraction

        np = pytest.importorskip("numpy")

        # Negative-weight graphs that previously differed between full vs
        # transposed subset nbunch (one direction crashed while the other
        # returned negative centrality) must consistently raise ValueError
        # whenever the negative edge is traversed.
        DG_a = nx.DiGraph([(0, 1, {"w": 2}), (0, 2, {"w": 1}), (1, 2, {"w": -2})])
        DG_a_rev = DG_a.reverse(copy=True)
        DG_c = nx.DiGraph([(0, 2, {"w": 1}), (0, 1, {"w": -2}), (1, 2, {"w": 2})])
        DG_simple = nx.DiGraph([(0, 1, {"w": -1}), (1, 2, {"w": 1})])
        G_undir = nx.Graph([(0, 1, {"w": -1}), (1, 2, {"w": 2})])
        DG_loop = nx.DiGraph([(0, 0, {"w": -1}), (0, 1, {"w": 1})])
        MG_neg = nx.MultiGraph(
            [
                (0, 1, {"w": float("nan")}),
                (0, 1, {"w": -1}),
                (1, 2, {"w": 2}),
            ]
        )
        MDG_neg = nx.MultiDiGraph(
            [
                (0, 1, {"w": 5}),
                (0, 1, {"w": -1}),
                (1, 2, {"w": 2}),
            ]
        )
        for G in (DG_a, DG_a_rev, DG_c, DG_simple, G_undir, DG_loop, MG_neg, MDG_neg):
            with pytest.raises(ValueError, match="negative"):
                harmonic_centrality(G, distance="w")

        # DG_a and its transpose: targets with reachable incoming negative edge raise;
        # targets with no incoming negative edge succeed cleanly.
        with pytest.raises(ValueError, match="negative"):
            harmonic_centrality(DG_a, nbunch=[2], distance="w")
        with pytest.raises(ValueError, match="negative"):
            harmonic_centrality(DG_a, nbunch=[2], sources=[0], distance="w")
        with pytest.raises(ValueError, match="negative"):
            harmonic_centrality(DG_a, sources=[0], distance="w")
        assert harmonic_centrality(DG_a, nbunch=[1], distance="w") == pytest.approx(
            {1: 0.5}
        )
        assert harmonic_centrality(DG_a, nbunch=[0], distance="w") == {0: 0}

        for target in (0, 1):
            with pytest.raises(ValueError, match="negative"):
                harmonic_centrality(DG_a_rev, nbunch=[target], distance="w")
        with pytest.raises(ValueError, match="negative"):
            harmonic_centrality(DG_a_rev, sources=[2], distance="w")
        assert harmonic_centrality(DG_a_rev, nbunch=[2], distance="w") == {2: 0}

        for G in (DG_c, DG_simple, MDG_neg):
            for target in (1, 2):
                with pytest.raises(ValueError, match="negative"):
                    harmonic_centrality(G, nbunch=[target], distance="w")
            with pytest.raises(ValueError, match="negative"):
                harmonic_centrality(G, sources=[0], distance="w")
            assert harmonic_centrality(G, nbunch=[0], distance="w") == {0: 0}

        for G in (G_undir, DG_loop, MG_neg):
            for n in G:
                with pytest.raises(ValueError, match="negative"):
                    harmonic_centrality(G, nbunch=[n], distance="w")
            with pytest.raises(ValueError, match="negative"):
                harmonic_centrality(G, sources=[0], distance="w")

        # Callable distance returning negative values (including exact & NumPy types)
        for neg_val in (-1, -0.5, Decimal("-1"), Fraction(-1, 2), np.int8(-1)):
            for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
                GC = graph_cls([(0, 1), (1, 2)])

                def neg_dist(u, v, d, nv=neg_val):
                    return nv if (u, v) == (1, 2) else 1

                with pytest.raises(ValueError, match="negative"):
                    harmonic_centrality(GC, distance=neg_dist)
                with pytest.raises(ValueError, match="negative"):
                    harmonic_centrality(GC, nbunch=[2], distance=neg_dist)
                if GC.is_directed():
                    assert harmonic_centrality(GC, nbunch=[0], distance=neg_dist) == {
                        0: 0
                    }
                    assert harmonic_centrality(
                        GC, nbunch=[1], distance=neg_dist
                    ) == pytest.approx({1: 1.0})
                else:
                    for n in (0, 1):
                        with pytest.raises(ValueError, match="negative"):
                            harmonic_centrality(GC, nbunch=[n], distance=neg_dist)

        # Callable returning None (hidden edge) or NaN (skipped) alongside positive edges
        G_hide = nx.DiGraph([(0, 1, {"w": 2}), (1, 2, {"w": 3}), (0, 2, {"w": 10})])

        for skip_val in (None, float("nan"), Decimal("NaN")):

            def hide_dist(u, v, d, sv=skip_val):
                if (u, v) == (0, 2):
                    return sv
                return d["w"]

            full_hide = harmonic_centrality(G_hide, distance=hide_dist)
            for n in G_hide:
                assert harmonic_centrality(G_hide, nbunch=[n], distance=hide_dist)[
                    n
                ] == pytest.approx(full_hide[n])

        # Unweighted (distance=None) ignores negative edge attributes
        assert harmonic_centrality(DG_a, distance=None) == pytest.approx(
            {0: 0, 1: 1.0, 2: 2.0}
        )

    def test_harmonic_centrality_lazy_distance_validation(self):
        # (a) Unreachable edge missing the attribute accessed by callable distance
        G_missing = nx.Graph([(0, 1, {"cost": 2}), (2, 3)])
        assert harmonic_centrality(
            G_missing,
            nbunch=[0],
            sources=[0, 1],
            distance=lambda u, v, d: d["cost"],
        ) == pytest.approx({0: 0.5})

        # (b) Unreachable negative edge in disconnected component does not raise
        DG_disc = nx.DiGraph([(0, 1, {"w": 2}), (2, 3, {"w": -5})])
        assert harmonic_centrality(
            DG_disc, nbunch=[1], sources=[0], distance="w"
        ) == pytest.approx({1: 0.5})
        assert harmonic_centrality(
            DG_disc, nbunch=[1], sources=[0, 1], distance="w"
        ) == pytest.approx({1: 0.5})

        # (c) Empty nbunch / sources return immediately without scanning edges
        def fail_if_called(u, v, d):
            raise AssertionError("distance callable must not run for empty queries")

        assert harmonic_centrality(DG_disc, nbunch=[], distance="w") == {}
        assert harmonic_centrality(DG_disc, nbunch=[], distance=fail_if_called) == {}
        assert harmonic_centrality(
            DG_disc, nbunch=[0, 1], sources=[], distance="w"
        ) == {
            0: 0,
            1: 0,
        }
        assert harmonic_centrality(
            DG_disc, nbunch=[0, 1], sources=[], distance=fail_if_called
        ) == {0: 0, 1: 0}
        assert harmonic_centrality(DG_disc, sources=[], distance="w") == {
            u: 0 for u in DG_disc
        }

        # (d) Callable is only evaluated on traversed edges (no upfront full-graph scan)
        G_big = nx.disjoint_union(nx.path_graph(2), nx.complete_graph(20))
        calls = 0

        def counting_dist(u, v, d):
            nonlocal calls
            calls += 1
            return 1

        got = harmonic_centrality(
            G_big, nbunch=[0], sources=[0, 1], distance=counting_dist
        )
        assert got == pytest.approx({0: 1.0})
        assert calls == 2
