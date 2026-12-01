import pytest

import networkx as nx
from networkx.algorithms import bipartite

pytest.importorskip("scipy")


class TestBipartiteLinkAnalysis:
    @classmethod
    def setup_class(cls):
        cls.davis_southern_women_graph = nx.davis_southern_women_graph()
        cls.women_bipartite_set = {
            node
            for node, bipartite in cls.davis_southern_women_graph.nodes(
                data="bipartite"
            )
            if bipartite == 0
        }
        cls.gnmk_random_graph = nx.bipartite.generators.gnmk_random_graph(
            5 * 10**2, 10**2, 5 * 10**2, seed=27
        )
        cls.gnmk_random_graph_top_nodes = {
            node
            for node, bipartite in cls.gnmk_random_graph.nodes(data="bipartite")
            if bipartite == 0
        }

    def test_collaborative_filtering_birank(self):
        elist = [
            ("u1", "p1", 5),
            ("u2", "p1", 5),
            ("u2", "p2", 4),
            ("u3", "p1", 3),
            ("u3", "p3", 2),
        ]
        item_recommendation_graph = nx.DiGraph()
        item_recommendation_graph.add_weighted_edges_from(elist, weight="rating")
        product_nodes = ("p1", "p2", "p3")
        u1_query = {
            product: rating
            for _, product, rating in item_recommendation_graph.edges(
                nbunch="u1", data="rating"
            )
        }
        u1_birank_results = bipartite.birank(
            item_recommendation_graph,
            product_nodes,
            alpha=0.8,
            beta=1.0,
            top_personalization=u1_query,
            weight="rating",
        )

        assert u1_birank_results["p2"] > u1_birank_results["p3"]

        u1_birank_results_unweighted = bipartite.birank(
            item_recommendation_graph,
            product_nodes,
            alpha=0.8,
            beta=1.0,
            top_personalization=u1_query,
            weight=None,
        )

        assert u1_birank_results_unweighted["p2"] == pytest.approx(
            u1_birank_results_unweighted["p3"], rel=2e-6
        )

    def test_davis_birank(self):
        scores = bipartite.birank(
            self.davis_southern_women_graph, self.women_bipartite_set
        )
        answer = {
            "Laura Mandeville": 0.07,
            "Olivia Carleton": 0.04,
            "Frances Anderson": 0.05,
            "Pearl Oglethorpe": 0.04,
            "Katherina Rogers": 0.06,
            "Flora Price": 0.04,
            "Dorothy Murchison": 0.04,
            "Helen Lloyd": 0.06,
            "Theresa Anderson": 0.07,
            "Eleanor Nye": 0.05,
            "Evelyn Jefferson": 0.07,
            "Sylvia Avondale": 0.07,
            "Charlotte McDowd": 0.05,
            "Verne Sanderson": 0.05,
            "Myra Liddel": 0.05,
            "Brenda Rogers": 0.07,
            "Ruth DeSand": 0.05,
            "Nora Fayette": 0.07,
            "E8": 0.11,
            "E7": 0.09,
            "E10": 0.07,
            "E9": 0.1,
            "E13": 0.05,
            "E3": 0.07,
            "E12": 0.07,
            "E11": 0.06,
            "E2": 0.05,
            "E5": 0.08,
            "E6": 0.08,
            "E14": 0.05,
            "E4": 0.06,
            "E1": 0.05,
        }

        for node, value in answer.items():
            assert scores[node] == pytest.approx(value, abs=1e-2)

    def test_davis_birank_with_personalization(self):
        women_personalization = {"Laura Mandeville": 1}
        scores = bipartite.birank(
            self.davis_southern_women_graph,
            self.women_bipartite_set,
            top_personalization=women_personalization,
        )
        answer = {
            "Laura Mandeville": 0.29,
            "Olivia Carleton": 0.02,
            "Frances Anderson": 0.06,
            "Pearl Oglethorpe": 0.04,
            "Katherina Rogers": 0.04,
            "Flora Price": 0.02,
            "Dorothy Murchison": 0.03,
            "Helen Lloyd": 0.04,
            "Theresa Anderson": 0.08,
            "Eleanor Nye": 0.05,
            "Evelyn Jefferson": 0.09,
            "Sylvia Avondale": 0.05,
            "Charlotte McDowd": 0.06,
            "Verne Sanderson": 0.04,
            "Myra Liddel": 0.03,
            "Brenda Rogers": 0.08,
            "Ruth DeSand": 0.05,
            "Nora Fayette": 0.05,
            "E8": 0.11,
            "E7": 0.1,
            "E10": 0.04,
            "E9": 0.07,
            "E13": 0.03,
            "E3": 0.11,
            "E12": 0.04,
            "E11": 0.03,
            "E2": 0.1,
            "E5": 0.11,
            "E6": 0.1,
            "E14": 0.03,
            "E4": 0.06,
            "E1": 0.1,
        }

        for node, value in answer.items():
            assert scores[node] == pytest.approx(value, abs=1e-2)

    def test_birank_empty_bipartite_set(self):
        G = nx.Graph()
        all_nodes = [1, 2, 3]
        G.add_nodes_from(all_nodes)

        # Test with empty bipartite set
        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.birank(G, all_nodes)

    @pytest.mark.parametrize("damping_factor", ["alpha", "beta"])
    @pytest.mark.parametrize("value", [-0.1, 1.1])
    def test_birank_invalid_alpha_beta(self, damping_factor, value):
        kwargs = {damping_factor: value}
        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.birank(
                self.davis_southern_women_graph, self.women_bipartite_set, **kwargs
            )

    def test_birank_power_iteration_failed_convergence(self):
        with pytest.raises(nx.PowerIterationFailedConvergence):
            bipartite.birank(
                self.davis_southern_women_graph, self.women_bipartite_set, max_iter=1
            )

    @pytest.mark.parametrize(
        "personalization",
        [
            # Concentrated case
            lambda x: 1000 if x == 0 else 0,
            # Uniform case
            lambda x: 5,
            # Zero case
            lambda x: 0,
        ],
    )
    @pytest.mark.parametrize("alpha", [i / 2 for i in range(3)])
    @pytest.mark.parametrize("beta", [i / 2 for i in range(3)])
    def test_gnmk_convergence_birank(self, personalization, alpha, beta):
        top_personalization_dict = {
            node: personalization(node) for node in self.gnmk_random_graph_top_nodes
        }
        bipartite.birank(
            self.gnmk_random_graph,
            self.gnmk_random_graph_top_nodes,
            top_personalization=top_personalization_dict,
            alpha=alpha,
            beta=beta,
        )

    def test_negative_personalization(self):
        top_personalization_dict = {0: -1}
        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.birank(
                self.gnmk_random_graph,
                self.gnmk_random_graph_top_nodes,
                top_personalization=top_personalization_dict,
            )

    def test_birank_edgeless_and_no_crossing_edges(self):
        G0 = nx.Graph()
        G0.add_nodes_from(["p1", "u1"])
        assert bipartite.birank(G0, ["p1"]) == {"p1": 0.0, "u1": 0.0}

        # DiGraph with edges only top -> bottom produces empty biadjacency matrix
        D = nx.DiGraph([("p1", "u1")])
        assert bipartite.birank(D, ["p1"]) == {"p1": 0.0, "u1": 0.0}

    @pytest.mark.parametrize("damping_factor", ["alpha", "beta"])
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_birank_nonfinite_alpha_beta(self, damping_factor, value):
        G = nx.Graph([("u1", "p1", {"weight": 1}), ("u2", "p2", {"weight": 1})])
        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.birank(G, ["p1", "p2"], **{damping_factor: value})

    @pytest.mark.parametrize("param", ["top_personalization", "bottom_personalization"])
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -1.0])
    def test_birank_invalid_personalization_values(self, param, value):
        G = nx.Graph([("u1", "p1", {"weight": 1}), ("u2", "p2", {"weight": 1})])
        node = "p1" if param == "top_personalization" else "u1"
        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.birank(G, ["p1", "p2"], **{param: {node: value}})

    @pytest.mark.parametrize(
        "bad_weight", [-1.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_birank_invalid_edge_weights(self, bad_weight):
        G = nx.Graph(
            [("u1", "p1", {"weight": bad_weight}), ("u2", "p2", {"weight": 1.0})]
        )
        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.birank(G, ["p1", "p2"])

    def test_birank_nan_tol_does_not_falsely_converge(self):
        G = nx.Graph([("u1", "p1", {"weight": 1}), ("u2", "p2", {"weight": 1})])
        with pytest.raises(nx.PowerIterationFailedConvergence):
            bipartite.birank(G, ["p1", "p2"], tol=float("nan"), max_iter=5)

    def test_birank_weight_none_ignores_none_key(self):
        G1 = nx.Graph([("u1", "p1"), ("u2", "p1"), ("u2", "p2"), ("u3", "p3")])
        G2 = G1.copy()
        G2["u2"]["p2"][None] = 999
        r1 = bipartite.birank(G1, ["p1", "p2", "p3"], weight=None)
        r2 = bipartite.birank(G2, ["p1", "p2", "p3"], weight=None)
        assert r2 == pytest.approx(r1)

    def test_birank_extreme_float_and_exact_weights(self):
        import warnings
        from decimal import Decimal
        from fractions import Fraction

        np = pytest.importorskip("numpy")

        base_edges = [(0, "x", 1), (0, "y", 2), (1, "y", 3)]
        B_ref = nx.Graph()
        for u, v, w in base_edges:
            B_ref.add_edge(u, v, weight=float(w))
        expected_unpers = bipartite.birank(B_ref, [0, 1], weight="weight")
        expected_pers = bipartite.birank(
            B_ref,
            [0, 1],
            alpha=0.8,
            beta=0.8,
            top_personalization={0: 2.0},
            bottom_personalization={"x": 1.0},
            weight="weight",
        )

        scales = [
            1e308,
            1e-308,
            5e-324,
            10**400,
            Decimal("1e400"),
            Decimal("1e-400"),
            Fraction(10**400, 1),
            Fraction(1, 10**400),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for scale in scales:
                B = nx.Graph()
                for u, v, w in base_edges:
                    if isinstance(scale, float) and scale >= 1e308:
                        # Avoid overflowing edge weight itself; keep 1:1:1 test below
                        B.add_edge(u, v, weight=scale)
                    else:
                        B.add_edge(u, v, weight=w * scale)
                if isinstance(scale, float) and scale >= 1e308:
                    B_unit = nx.Graph([(0, "x"), (0, "y"), (1, "y")])
                    exp_u = bipartite.birank(B_unit, [0, 1], weight=None)
                    exp_p = bipartite.birank(
                        B_unit,
                        [0, 1],
                        alpha=0.8,
                        beta=0.8,
                        top_personalization={0: 2.0},
                        bottom_personalization={"x": 1.0},
                        weight=None,
                    )
                else:
                    exp_u, exp_p = expected_unpers, expected_pers
                assert bipartite.birank(B, [0, 1], weight="weight") == pytest.approx(
                    exp_u, rel=1e-5, abs=1e-6
                )
                assert bipartite.birank(
                    B,
                    [0, 1],
                    alpha=0.8,
                    beta=0.8,
                    top_personalization={0: 2.0},
                    bottom_personalization={"x": 1.0},
                    weight="weight",
                ) == pytest.approx(exp_p, rel=1e-5, abs=1e-6)

            # Non-uniform 1e307 weights preserve exact 1:2:3 ratio
            B_307 = nx.Graph([(u, v, {"weight": w * 1e307}) for u, v, w in base_edges])
            assert bipartite.birank(B_307, [0, 1], weight="weight") == pytest.approx(
                expected_unpers, rel=1e-5, abs=1e-6
            )

            # MultiGraph parallel 1e308 + 1e308, Decimal('1e400'), and narrow np.int8
            MG_308 = nx.MultiGraph(
                [
                    (0, "x", {"weight": 1e308}),
                    (0, "y", {"weight": 1e308}),
                    (0, "y", {"weight": 1e308}),
                    (1, "y", {"weight": 1e308}),
                    (1, "y", {"weight": 1e308}),
                    (1, "y", {"weight": 1e308}),
                ]
            )
            assert bipartite.birank(MG_308, [0, 1], weight="weight") == pytest.approx(
                expected_unpers, rel=1e-5, abs=1e-6
            )

            MG_dec = nx.MultiGraph(
                [
                    (0, "x", {"weight": Decimal("1e400")}),
                    (0, "y", {"weight": Decimal("1e400")}),
                    (0, "y", {"weight": Decimal("1e400")}),
                    (1, "y", {"weight": Decimal("3e400")}),
                ]
            )
            assert bipartite.birank(MG_dec, [0, 1], weight="weight") == pytest.approx(
                expected_unpers, rel=1e-5, abs=1e-6
            )

            MG_i8 = nx.MultiGraph(
                [
                    (0, "x", {"weight": np.int8(50)}),
                    (0, "y", {"weight": np.int8(50)}),
                    (0, "y", {"weight": np.int8(50)}),
                    (1, "y", {"weight": np.int8(75)}),
                    (1, "y", {"weight": np.int8(75)}),
                ]
            )
            assert bipartite.birank(MG_i8, [0, 1], weight="weight") == pytest.approx(
                expected_unpers, rel=1e-5, abs=1e-6
            )

            # Mixed-scale components (1e308 and 1e-308 in same graph)
            B_mix_ref = nx.Graph(
                [
                    (0, "x", {"weight": 1.0}),
                    (0, "y", {"weight": 2.0}),
                    (1, "y", {"weight": 3.0}),
                    (2, "z", {"weight": 1.0}),
                    (2, "w", {"weight": 2.0}),
                    (3, "w", {"weight": 3.0}),
                ]
            )
            B_mix = nx.Graph(
                [
                    (0, "x", {"weight": 1e307}),
                    (0, "y", {"weight": 2e307}),
                    (1, "y", {"weight": 3e307}),
                    (2, "z", {"weight": 1e-307}),
                    (2, "w", {"weight": 2e-307}),
                    (3, "w", {"weight": 3e-307}),
                ]
            )
            assert bipartite.birank(
                B_mix, [0, 1, 2, 3], weight="weight"
            ) == pytest.approx(
                bipartite.birank(B_mix_ref, [0, 1, 2, 3], weight="weight"),
                rel=1e-5,
                abs=1e-6,
            )

            # Invalid exact/non-numeric weights raise NetworkXAlgorithmError
            for bad_w in (
                Decimal("NaN"),
                Decimal("sNaN"),
                Decimal("Infinity"),
                Decimal("-Infinity"),
                Decimal("-1"),
                Fraction(-1, 2),
                None,
                "bad",
                1 + 2j,
            ):
                G_bad = nx.Graph(
                    [("u1", "p1", {"weight": bad_w}), ("u2", "p2", {"weight": 1.0})]
                )
                with pytest.raises(nx.NetworkXAlgorithmError):
                    bipartite.birank(G_bad, ["p1", "p2"], weight="weight")

            MG_inf_cancel = nx.MultiGraph(
                [
                    ("u1", "p1", {"weight": float("inf")}),
                    ("u1", "p1", {"weight": float("-inf")}),
                    ("u2", "p2", {"weight": 1.0}),
                ]
            )
            with pytest.raises(nx.NetworkXAlgorithmError):
                bipartite.birank(MG_inf_cancel, ["p1", "p2"], weight="weight")

    @pytest.mark.parametrize("param", ["top_personalization", "bottom_personalization"])
    def test_birank_overflowing_and_invalid_exact_personalization(self, param):
        import warnings
        from decimal import (
            Context,
            Decimal,
            Inexact,
            InvalidOperation,
            Overflow,
            localcontext,
        )
        from fractions import Fraction

        B = nx.Graph([("u1", "p1", {"weight": 1.0}), ("u2", "p2", {"weight": 1.0})])
        node = "p1" if param == "top_personalization" else "u1"
        bad_values = [
            Decimal("1e400"),
            Decimal("1e1000000"),
            Decimal("-1e400"),
            Decimal("sNaN"),
            Decimal("NaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
            Decimal("-1"),
            10**400,
            -(10**400),
            Fraction(10**400, 1),
            Fraction(-1, 2),
        ]
        strict = Context(
            prec=10,
            Emax=50,
            Emin=-50,
            traps=[Inexact, Overflow, InvalidOperation],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for val in bad_values:
                with pytest.raises(nx.NetworkXAlgorithmError):
                    bipartite.birank(B, ["p1", "p2"], **{param: {node: val}})
                with localcontext(strict):
                    with pytest.raises(nx.NetworkXAlgorithmError):
                        bipartite.birank(B, ["p1", "p2"], **{param: {node: val}})

    def test_birank_extreme_decimal_beyond_default_emax_and_strict_context(self):
        import math
        import warnings
        from decimal import (
            Context,
            Decimal,
            Inexact,
            InvalidOperation,
            Overflow,
            localcontext,
        )

        from networkx.algorithms.bipartite.link_analysis import _weight_to_frexp

        strict = Context(
            prec=10,
            Emax=50,
            Emin=-50,
            traps=[Inexact, Overflow, InvalidOperation],
        )
        # Default context fails on 1e-1000100 / 1e1000000 without isolated Context
        for exp_str in ("-1000100", "1000000", "20000"):
            m1, e1 = _weight_to_frexp(Decimal(f"1e{exp_str}"))
            m2, e2 = _weight_to_frexp(Decimal(f"2e{exp_str}"))
            mn, en = _weight_to_frexp(Decimal(f"-1e{exp_str}"))
            assert m1 > 0.0
            assert mn == -m1 and en == e1
            assert math.ldexp(m2, e2 - e1) / m1 == pytest.approx(2.0, rel=1e-12)

        with localcontext(strict):
            assert _weight_to_frexp(Decimal("0")) == (0.0, 0)
            assert _weight_to_frexp(Decimal("-0")) == (0.0, 0)
            for exp_str in ("-1000100", "1000000", "20000"):
                m1, e1 = _weight_to_frexp(Decimal(f"1e{exp_str}"))
                m2, e2 = _weight_to_frexp(Decimal(f"2e{exp_str}"))
                mn, en = _weight_to_frexp(Decimal(f"-1e{exp_str}"))
                assert m1 > 0.0
                assert mn == -m1 and en == e1
                assert math.ldexp(m2, e2 - e1) / m1 == pytest.approx(2.0, rel=1e-12)

        B_ref = nx.Graph(
            [
                (0, "x", {"weight": 1.0}),
                (0, "y", {"weight": 2.0}),
                (1, "y", {"weight": 3.0}),
            ]
        )
        expected = bipartite.birank(B_ref, [0, 1], weight="weight")

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for exp_str in ("-1000100", "1000000", "20000"):
                B = nx.Graph(
                    [
                        (0, "x", {"weight": Decimal(f"1e{exp_str}")}),
                        (0, "y", {"weight": Decimal(f"2e{exp_str}")}),
                        (1, "y", {"weight": Decimal(f"3e{exp_str}")}),
                    ]
                )
                with localcontext(strict):
                    got = bipartite.birank(B, [0, 1], weight="weight")
                assert got == pytest.approx(expected, rel=1e-5, abs=1e-6)

    def test_birank_multigraph_exact_cancellation_order_independent(self):
        import warnings
        from decimal import (
            Context,
            Decimal,
            Inexact,
            InvalidOperation,
            Overflow,
            localcontext,
        )
        from fractions import Fraction

        B_ref = nx.Graph(
            [
                (0, "x", {"weight": 1.0}),
                (0, "y", {"weight": 2.0}),
                (1, "y", {"weight": 3.0}),
            ]
        )
        expected = bipartite.birank(B_ref, [0, 1], weight="weight")

        B_ref_third = nx.Graph(
            [
                (0, "x", {"weight": 1.0 / 3.0}),
                (0, "y", {"weight": 2.0}),
                (1, "y", {"weight": 3.0}),
            ]
        )
        expected_third = bipartite.birank(B_ref_third, [0, 1], weight="weight")

        B_ref_zero = nx.Graph(
            [
                (0, "y", {"weight": 2.0}),
                (1, "y", {"weight": 3.0}),
            ]
        )
        B_ref_zero.add_node("x")
        expected_zero = bipartite.birank(B_ref_zero, [0, 1], weight="weight")

        strict = Context(
            prec=10,
            Emax=50,
            Emin=-50,
            traps=[Inexact, Overflow, InvalidOperation],
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Net-negative parallel exact edges raise NetworkXAlgorithmError in all orders
            neg_bundles = [
                [10**400, -(10**400), -1],
                [-1, 10**400, -(10**400)],
                [Decimal("1e20000"), Decimal("-1e20000"), Decimal("-1")],
                [Decimal("-1"), Decimal("1e20000"), Decimal("-1e20000")],
                [Decimal("1e20000"), Decimal("-1e20000"), Fraction(-1, 3)],
                [Decimal("1" + "0" * 19999 + "1"), Decimal("-1e20000"), Decimal("-2")],
            ]
            for bundle in neg_bundles:
                MG = nx.MultiGraph()
                for w in bundle:
                    MG.add_edge(0, "x", weight=w)
                MG.add_edge(0, "y", weight=2)
                MG.add_edge(1, "y", weight=3)
                with localcontext(strict):
                    with pytest.raises(nx.NetworkXAlgorithmError):
                        bipartite.birank(MG, [0, 1], weight="weight")

            # Net-positive +1 parallel exact edges match reference in all orders
            pos_bundles = [
                [10**400, -(10**400), 1],
                [1, 10**400, -(10**400)],
                [Decimal("1e20000"), Decimal("-1e20000"), Decimal("1")],
                [Decimal("1"), Decimal("1e20000"), Decimal("-1e20000")],
                [Decimal("1" + "0" * 19999 + "3"), Decimal("-1e20000"), Decimal("-2")],
            ]
            for bundle in pos_bundles:
                MG = nx.MultiGraph()
                for w in bundle:
                    MG.add_edge(0, "x", weight=w)
                MG.add_edge(0, "y", weight=2)
                MG.add_edge(1, "y", weight=3)
                with localcontext(strict):
                    got = bipartite.birank(MG, [0, 1], weight="weight")
                assert got == pytest.approx(expected, rel=1e-5, abs=1e-6)

            # Mixed extreme Decimal cancellation + Fraction(+1/3)
            MG_frac = nx.MultiGraph()
            for w in (Decimal("1e20000"), Decimal("-1e20000"), Fraction(1, 3)):
                MG_frac.add_edge(0, "x", weight=w)
            MG_frac.add_edge(0, "y", weight=2)
            MG_frac.add_edge(1, "y", weight=3)
            with localcontext(strict):
                assert bipartite.birank(
                    MG_frac, [0, 1], weight="weight"
                ) == pytest.approx(expected_third, rel=1e-5, abs=1e-6)

            # Exact cancellation to 0 omits the cancelled edge cleanly
            for bundle in (
                [10**400, -(10**400)],
                [Decimal("1e1000000"), Decimal("-1e1000000")],
            ):
                MG0 = nx.MultiGraph()
                for w in bundle:
                    MG0.add_edge(0, "x", weight=w)
                MG0.add_edge(0, "y", weight=2)
                MG0.add_edge(1, "y", weight=3)
                with localcontext(strict):
                    assert bipartite.birank(
                        MG0, [0, 1], weight="weight"
                    ) == pytest.approx(expected_zero, rel=1e-5, abs=1e-6)

            # Extreme cancellation leaving 1e-1000100 inside strict context
            MG_tiny = nx.MultiGraph(
                [
                    (0, "x", {"weight": Decimal("1e1000000")}),
                    (0, "x", {"weight": Decimal("-1e1000000")}),
                    (0, "x", {"weight": Decimal("1e-1000100")}),
                    (0, "y", {"weight": Decimal("2e-1000100")}),
                    (1, "y", {"weight": Decimal("3e-1000100")}),
                ]
            )
            with localcontext(strict):
                assert bipartite.birank(
                    MG_tiny, [0, 1], weight="weight"
                ) == pytest.approx(expected, rel=1e-5, abs=1e-6)

    def test_birank_multigraph_float_and_mixed_cancellation(self):
        import warnings
        from decimal import (
            Context,
            Decimal,
            Inexact,
            InvalidOperation,
            Overflow,
            localcontext,
        )
        from fractions import Fraction

        B_ref = nx.Graph(
            [
                (0, "x", {"weight": 1.0}),
                (0, "y", {"weight": 2.0}),
                (1, "y", {"weight": 3.0}),
            ]
        )
        expected = bipartite.birank(B_ref, [0, 1], weight="weight")

        B_ref_third = nx.Graph(
            [
                (0, "x", {"weight": 1.0 / 3.0}),
                (0, "y", {"weight": 2.0}),
                (1, "y", {"weight": 3.0}),
            ]
        )
        expected_third = bipartite.birank(B_ref_third, [0, 1], weight="weight")

        strict = Context(
            prec=10,
            Emax=50,
            Emin=-50,
            traps=[Inexact, Overflow, InvalidOperation],
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Pure-float and mixed float/Decimal net-negative bundles raise
            neg_bundles = [
                [1e200, -1e200, -1e-200],
                [-1e-200, 1e200, -1e200],
                [1e308, -1e308, -1e-308],
                [-1e-308, 1e308, -1e308],
                [Decimal("1e20000"), Decimal("-1e20000"), -1.0],
                [-1.0, Decimal("1e20000"), Decimal("-1e20000")],
                [Decimal("1e20000"), Decimal("-1e20000"), -1e-200],
                [Decimal("1e20000"), Decimal("-1e20000"), Fraction(-1e-200)],
            ]
            for bundle in neg_bundles:
                MG = nx.MultiGraph()
                for w in bundle:
                    MG.add_edge(0, "x", weight=w)
                MG.add_edge(0, "y", weight=2.0)
                MG.add_edge(1, "y", weight=3.0)
                with localcontext(strict):
                    with pytest.raises(nx.NetworkXAlgorithmError):
                        bipartite.birank(MG, [0, 1], weight="weight")

            # Pure-float extreme positive cancellation stays connected and matches 1:2:3
            for big, tiny in ((1e200, 1e-200), (1e308, 1e-308)):
                for bundle in ([big, -big, tiny], [tiny, big, -big]):
                    MG = nx.MultiGraph()
                    for w in bundle:
                        MG.add_edge(0, "x", weight=w)
                    MG.add_edge(0, "y", weight=2.0 * tiny)
                    MG.add_edge(1, "y", weight=3.0 * tiny)
                    got = bipartite.birank(MG, [0, 1], weight="weight")
                    assert got == pytest.approx(expected, rel=1e-5, abs=1e-6)

            # Mixed float +1.0 / Fraction(float(1e-200)) / Fraction(1, 3) + Decimal(±1e20000)
            for bundle in (
                [Decimal("1e20000"), Decimal("-1e20000"), 1.0],
                [1.0, Decimal("1e20000"), Decimal("-1e20000")],
            ):
                MG = nx.MultiGraph()
                for w in bundle:
                    MG.add_edge(0, "x", weight=w)
                MG.add_edge(0, "y", weight=2.0)
                MG.add_edge(1, "y", weight=3.0)
                with localcontext(strict):
                    assert bipartite.birank(
                        MG, [0, 1], weight="weight"
                    ) == pytest.approx(expected, rel=1e-5, abs=1e-6)

            for bundle in (
                [Decimal("1e20000"), Decimal("-1e20000"), 1e-200],
                [1e-200, Decimal("1e20000"), Decimal("-1e20000")],
                [Decimal("1e20000"), Decimal("-1e20000"), Fraction(1e-200)],
                [Fraction(1e-200), Decimal("1e20000"), Decimal("-1e20000")],
            ):
                MG = nx.MultiGraph()
                for w in bundle:
                    MG.add_edge(0, "x", weight=w)
                MG.add_edge(0, "y", weight=2e-200)
                MG.add_edge(1, "y", weight=3e-200)
                with localcontext(strict):
                    assert bipartite.birank(
                        MG, [0, 1], weight="weight"
                    ) == pytest.approx(expected, rel=1e-5, abs=1e-6)

            for bundle in (
                [Decimal("1e20000"), Decimal("-1e20000"), Fraction(1, 3)],
                [Fraction(1, 3), Decimal("1e20000"), Decimal("-1e20000")],
            ):
                MG = nx.MultiGraph()
                for w in bundle:
                    MG.add_edge(0, "x", weight=w)
                MG.add_edge(0, "y", weight=2.0)
                MG.add_edge(1, "y", weight=3.0)
                with localcontext(strict):
                    assert bipartite.birank(
                        MG, [0, 1], weight="weight"
                    ) == pytest.approx(expected_third, rel=1e-5, abs=1e-6)

            # Missing-weight {} edge + cancelling Decimal(±1e20000) keeps default weight 1
            for edge_attrs in (
                [
                    {"weight": Decimal("1e20000")},
                    {"weight": Decimal("-1e20000")},
                    {},
                ],
                [
                    {},
                    {"weight": Decimal("1e20000")},
                    {"weight": Decimal("-1e20000")},
                ],
            ):
                MG = nx.MultiGraph()
                for attrs in edge_attrs:
                    MG.add_edge(0, "x", **attrs)
                MG.add_edge(0, "y", weight=2.0)
                MG.add_edge(1, "y", weight=3.0)
                with localcontext(strict):
                    assert bipartite.birank(
                        MG, [0, 1], weight="weight"
                    ) == pytest.approx(expected, rel=1e-5, abs=1e-6)

    def test_birank_multigraph_numpy_int64_uint64_and_wide_float_cancellation(self):
        import warnings
        from fractions import Fraction

        np = pytest.importorskip("numpy")

        class _WideFloat:
            """Finite extended-precision scalar exposing as_integer_ratio()."""

            def __init__(self, value):
                self._frac = Fraction(value)

            def as_integer_ratio(self):
                return self._frac.as_integer_ratio()

            def __float__(self):
                return float(self._frac)

        B_ref = nx.Graph(
            [
                (0, "x", {"weight": 1.0}),
                (0, "y", {"weight": 2.0}),
                (1, "y", {"weight": 3.0}),
            ]
        )
        expected = bipartite.birank(B_ref, [0, 1], weight="weight")

        B_zero = nx.Graph([(0, "y", {"weight": 2.0}), (1, "y", {"weight": 3.0})])
        B_zero.add_node("x")
        expected_zero = bipartite.birank(B_zero, [0, 1], weight="weight")

        B_disc_ref = B_ref.copy()
        B_disc_ref.add_nodes_from([2, "z"])
        expected_disc = bipartite.birank(B_disc_ref, [0, 1, 2], weight="weight")

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Net -1 via np.int64 / np.uint64 / wide float (> 2**53) must raise
            neg_bundles = [
                [np.int64(2**60), np.int64(-(2**60 + 1))],
                [np.int64(-(2**60 + 1)), np.int64(2**60)],
                [np.uint64(2**63), -(2**63 + 1)],
                [-(2**63 + 1), np.uint64(2**63)],
                [np.int64(-(2**63)), np.uint64(2**63 - 1)],
                [_WideFloat(2**60), _WideFloat(-(2**60 + 1))],
                [_WideFloat(-(2**60 + 1)), _WideFloat(2**60)],
                [_WideFloat(10**400), _WideFloat(-(10**400)), _WideFloat(-1)],
            ]
            if np.finfo(np.longdouble).nmant >= 63:
                neg_bundles.append([np.longdouble(2**60), np.longdouble(-(2**60 + 1))])
            for bundle in neg_bundles:
                MG_neg = nx.MultiGraph()
                for w in bundle:
                    MG_neg.add_edge(0, "x", weight=w)
                MG_neg.add_edge(0, "y", weight=np.int64(2))
                MG_neg.add_edge(1, "y", weight=np.int64(3))
                with pytest.raises(nx.NetworkXAlgorithmError):
                    bipartite.birank(MG_neg, [0, 1], weight="weight")

            # Net +1 via np.int64 / np.uint64 / wide float (> 2**53) must preserve +1
            pos_bundles = [
                [np.int64(2**60 + 1), np.int64(-(2**60))],
                [np.int64(-(2**60)), np.int64(2**60 + 1)],
                [np.uint64(2**63 + 1), -(2**63)],
                [-(2**63), np.uint64(2**63 + 1)],
                [np.int64(-(2**63)), np.uint64(2**63 + 1)],
                [_WideFloat(2**60 + 1), _WideFloat(-(2**60))],
                [_WideFloat(-(2**60)), _WideFloat(2**60 + 1)],
                [_WideFloat(10**400), _WideFloat(-(10**400)), _WideFloat(1)],
            ]
            if np.finfo(np.longdouble).nmant >= 63:
                pos_bundles.append([np.longdouble(2**60 + 1), np.longdouble(-(2**60))])
            for bundle in pos_bundles:
                MG_pos = nx.MultiGraph()
                for w in bundle:
                    MG_pos.add_edge(0, "x", weight=w)
                MG_pos.add_edge(0, "y", weight=np.int64(2))
                MG_pos.add_edge(1, "y", weight=np.int64(3))
                got = bipartite.birank(MG_pos, [0, 1], weight="weight")
                assert got == pytest.approx(expected, rel=1e-5, abs=1e-6)
                assert got["x"] > 0.0

            # Exact 0 cancellation drops edge cleanly
            for bundle in (
                [np.int64(2**60 + 1), np.int64(-(2**60 + 1))],
                [np.uint64(2**63 + 1), -(2**63 + 1)],
            ):
                MG0 = nx.MultiGraph()
                for w in bundle:
                    MG0.add_edge(0, "x", weight=w)
                MG0.add_edge(0, "y", weight=np.int64(2))
                MG0.add_edge(1, "y", weight=np.int64(3))
                assert bipartite.birank(MG0, [0, 1], weight="weight") == pytest.approx(
                    expected_zero, rel=1e-5, abs=1e-6
                )

            # Disconnected bipartite MultiGraph with np.int64 cancellation
            MG_disc = nx.MultiGraph(
                [
                    (0, "x", {"weight": np.int64(2**60 + 1)}),
                    (0, "x", {"weight": np.int64(-(2**60))}),
                    (0, "y", {"weight": np.int64(2)}),
                    (1, "y", {"weight": np.int64(3)}),
                ]
            )
            MG_disc.add_nodes_from([2, "z"])
            assert bipartite.birank(
                MG_disc, [0, 1, 2], weight="weight"
            ) == pytest.approx(expected_disc, rel=1e-5, abs=1e-6)

            # MultiDiGraph (edges directed bottom -> top) with np.int64 cancellation
            DG_ref = nx.DiGraph(
                [
                    ("x", 0, {"weight": 1.0}),
                    ("y", 0, {"weight": 2.0}),
                    ("y", 1, {"weight": 3.0}),
                ]
            )
            expected_di = bipartite.birank(DG_ref, [0, 1], weight="weight")
            MDG_pos = nx.MultiDiGraph(
                [
                    ("x", 0, {"weight": np.int64(2**60 + 1)}),
                    ("x", 0, {"weight": np.int64(-(2**60))}),
                    ("y", 0, {"weight": np.int64(2)}),
                    ("y", 1, {"weight": np.int64(3)}),
                ]
            )
            assert bipartite.birank(MDG_pos, [0, 1], weight="weight") == pytest.approx(
                expected_di, rel=1e-5, abs=1e-6
            )
            MDG_neg = nx.MultiDiGraph(
                [
                    ("x", 0, {"weight": np.int64(2**60)}),
                    ("x", 0, {"weight": np.int64(-(2**60 + 1))}),
                    ("y", 0, {"weight": np.int64(2)}),
                    ("y", 1, {"weight": np.int64(3)}),
                ]
            )
            with pytest.raises(nx.NetworkXAlgorithmError):
                bipartite.birank(MDG_neg, [0, 1], weight="weight")
