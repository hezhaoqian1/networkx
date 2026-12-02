import decimal
import itertools
import math
import time
import warnings
from decimal import Decimal
from fractions import Fraction
from random import Random

import pytest

import networkx as nx
from networkx import convert_node_labels_to_integers as cnlti
from networkx.algorithms.distance_measures import _extrema_bounding


def test__extrema_bounding_invalid_compute_kwarg():
    G = nx.path_graph(3)
    with pytest.raises(ValueError, match="compute must be one of"):
        _extrema_bounding(G, compute="spam")


class TestDistance:
    def setup_method(self):
        self.G = cnlti(nx.grid_2d_graph(4, 4), first_label=1, ordering="sorted")

    @pytest.mark.parametrize("seed", list(range(10)))
    @pytest.mark.parametrize("n", list(range(10, 20)))
    @pytest.mark.parametrize("prob", [x / 10 for x in range(0, 10, 2)])
    def test_use_bounds_on_off_consistency(self, seed, n, prob):
        """Test for consistency of distance metrics when using usebounds=True.

        We validate consistency for `networkx.diameter`, `networkx.radius`, `networkx.periphery`
        and `networkx.center` when passing `usebounds=True`. Expectation is that method
        returns the same result whether we pass usebounds=True or not.

        For this we generate random connected graphs and validate method returns the same.
        """
        metrics = [nx.diameter, nx.radius, nx.periphery, nx.center]
        max_weight = [5, 10, 1000]
        rng = Random(seed)
        # we compose it with a random tree to ensure graph is connected
        G = nx.compose(
            nx.random_labeled_tree(n, seed=rng),
            nx.erdos_renyi_graph(n, prob, seed=rng),
        )
        for metric in metrics:
            # checking unweighted case
            assert metric(G) == metric(G, usebounds=True)
            for w in max_weight:
                for u, v in G.edges():
                    G[u][v]["w"] = rng.randint(0, w)
                # checking weighted case
                assert metric(G, weight="w") == metric(G, weight="w", usebounds=True)

    def test_eccentricity(self):
        assert nx.eccentricity(self.G, 1) == 6
        e = nx.eccentricity(self.G)
        assert e[1] == 6

        sp = dict(nx.shortest_path_length(self.G))
        e = nx.eccentricity(self.G, sp=sp)
        assert e[1] == 6

        e = nx.eccentricity(self.G, v=1)
        assert e == 6

        # This behavior changed in version 1.8 (ticket #739)
        e = nx.eccentricity(self.G, v=[1, 1])
        assert e[1] == 6
        e = nx.eccentricity(self.G, v=[1, 2])
        assert e[1] == 6

        # test against graph with one node
        G = nx.path_graph(1)
        e = nx.eccentricity(G)
        assert e[0] == 0
        e = nx.eccentricity(G, v=0)
        assert e == 0
        pytest.raises(nx.NetworkXError, nx.eccentricity, G, 1)

        # test against null graph
        G = nx.Graph()
        pytest.raises(nx.NetworkXPointlessConcept, nx.eccentricity, G)

    def test_diameter(self):
        assert nx.diameter(self.G) == 6

    def test_harmonic_diameter(self):
        assert nx.harmonic_diameter(self.G) == pytest.approx(2.0477815699658715)
        assert nx.harmonic_diameter(nx.star_graph(3)) == pytest.approx(1.333333)

    def test_harmonic_diameter_empty(self):
        assert math.isnan(nx.harmonic_diameter(nx.empty_graph()))

    def test_harmonic_diameter_single_node(self):
        assert math.isnan(nx.harmonic_diameter(nx.empty_graph(1)))

    def test_harmonic_diameter_discrete(self):
        assert math.isinf(nx.harmonic_diameter(nx.empty_graph(3)))

    def test_harmonic_diameter_not_strongly_connected(self):
        DG = nx.DiGraph()
        DG.add_edge(0, 1)
        assert nx.harmonic_diameter(DG) == 2

    def test_harmonic_diameter_weighted_paths(self):
        G = nx.star_graph(3)
        # check defaults
        G.add_weighted_edges_from([(*e, 1) for i, e in enumerate(G.edges)], "weight")
        assert nx.harmonic_diameter(G) == pytest.approx(1.333333)
        assert nx.harmonic_diameter(G, weight="weight") == pytest.approx(1.333333)

        # check impact of weights and alternate weight name
        G.add_weighted_edges_from([(*e, i) for i, e in enumerate(G.edges)], "dist")
        assert nx.harmonic_diameter(G, weight="dist") == pytest.approx(1.8)

    def test_harmonic_diameter_extreme_weights_and_exact_types(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Tiny positive weights must not overflow sum(1 / d) to inf -> 0.0
            for tiny_w in (1e-308, 5e-324):
                G2 = nx.Graph([(0, 1, {"w": tiny_w})])
                assert nx.harmonic_diameter(G2, weight="w") == pytest.approx(
                    tiny_w, rel=1e-12, abs=0
                )

            K50 = nx.complete_graph(50)
            for u, v in K50.edges():
                K50[u][v]["w"] = 1e-306
            assert nx.harmonic_diameter(K50, weight="w") == pytest.approx(
                1e-306, rel=1e-12, abs=0
            )

            # Mixed tiny and unit weights
            G_mix = nx.Graph([(0, 1, {"w": 1e-308}), (1, 2, {"w": 1.0})])
            assert nx.harmonic_diameter(G_mix, weight="w") == pytest.approx(
                3e-308, rel=1e-12, abs=0
            )

            # Large finite weights preserve precision and overflow to inf cleanly
            G_big = nx.Graph([(0, 1, {"w": 1.7e308})])
            assert nx.harmonic_diameter(G_big, weight="w") == pytest.approx(
                1.7e308, rel=1e-12, abs=0
            )
            G_big_iso = nx.Graph([(0, 1, {"w": 1.7e308})])
            G_big_iso.add_nodes_from(range(2, 10))
            assert math.isinf(nx.harmonic_diameter(G_big_iso, weight="w"))

            # Narrow NumPy float16 weights must not overflow intermediate reciprocals
            np = pytest.importorskip("numpy")
            K6 = nx.complete_graph(6)
            w16 = np.float16(1e-4)
            for u, v in K6.edges():
                K6[u][v]["w"] = w16
            assert nx.harmonic_diameter(K6, weight="w") == pytest.approx(
                float(w16), rel=1e-6, abs=0
            )

        # Exact Fraction and Decimal (under FloatOperation trap) preserve exact types
        G_frac = nx.Graph(
            [(0, 1, {"w": Fraction(1, 3)}), (1, 2, {"w": Fraction(1, 6)})]
        )
        hd_frac = nx.harmonic_diameter(G_frac, weight="w")
        assert isinstance(hd_frac, Fraction)
        assert hd_frac == Fraction(3, 11)

        G_dec = nx.Graph([(0, 1, {"w": Decimal("0.5")}), (1, 2, {"w": Decimal("0.5")})])
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            hd_dec = nx.harmonic_diameter(G_dec, weight="w")
            assert isinstance(hd_dec, Decimal)
            assert hd_dec == Decimal("0.6")

    def test_radius(self):
        assert nx.radius(self.G) == 4

    def test_periphery(self):
        assert set(nx.periphery(self.G)) == {1, 4, 13, 16}

    def test_center_simple_tree(self):
        G = nx.Graph([(1, 2), (1, 3), (2, 4), (2, 5)])
        assert nx.center(G) == [1, 2]

    @pytest.mark.parametrize("r", range(2, 5))
    @pytest.mark.parametrize("h", range(1, 5))
    def test_center_balanced_tree(self, r, h):
        G = nx.balanced_tree(r, h)
        assert nx.center(G) == [0]

    def test_center(self):
        assert set(nx.center(self.G)) == {6, 7, 10, 11}

    @pytest.mark.parametrize("n", [1, 2, 99, 100])
    def test_center_path_graphs(self, n):
        G = nx.path_graph(n)
        expected = {(n - 1) // 2, math.ceil((n - 1) / 2)}
        assert set(nx.center(G)) == expected

    def test_bound_diameter(self):
        assert nx.diameter(self.G, usebounds=True) == 6

    def test_bound_radius(self):
        assert nx.radius(self.G, usebounds=True) == 4

    def test_bound_periphery(self):
        result = {1, 4, 13, 16}
        assert set(nx.periphery(self.G, usebounds=True)) == result

    def test_bound_center(self):
        result = {6, 7, 10, 11}
        assert set(nx.center(self.G, usebounds=True)) == result

    def test_radius_exception(self):
        G = nx.Graph()
        G.add_edge(1, 2)
        G.add_edge(3, 4)
        pytest.raises(nx.NetworkXError, nx.diameter, G)

    def test_eccentricity_infinite(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph([(1, 2), (3, 4)])
            e = nx.eccentricity(G)

    def test_eccentricity_undirected_not_connected(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph([(1, 2), (3, 4)])
            e = nx.eccentricity(G, sp=1)

    def test_eccentricity_directed_weakly_connected(self):
        with pytest.raises(nx.NetworkXError):
            DG = nx.DiGraph([(1, 2), (1, 3)])
            nx.eccentricity(DG)

    def test_diameter_radius_empty_graph(self):
        G = nx.Graph()
        with pytest.raises(nx.NetworkXPointlessConcept, match="null graph"):
            nx.diameter(G)
        with pytest.raises(nx.NetworkXPointlessConcept, match="null graph"):
            nx.radius(G)

    def test_usebounds_empty_graph(self):
        for graph_cls in (nx.Graph, nx.MultiGraph):
            G = graph_cls()
            for func in (nx.diameter, nx.radius, nx.center, nx.periphery):
                with pytest.raises(nx.NetworkXPointlessConcept, match="null graph"):
                    func(G, usebounds=True)
            with pytest.raises(nx.NetworkXPointlessConcept, match="null graph"):
                _extrema_bounding(G, compute="eccentricities")


class TestWeightedDistance:
    def setup_method(self):
        G = nx.Graph()
        G.add_edge(0, 1, weight=0.6, cost=0.6, high_cost=6)
        G.add_edge(0, 2, weight=0.2, cost=0.2, high_cost=2)
        G.add_edge(2, 3, weight=0.1, cost=0.1, high_cost=1)
        G.add_edge(2, 4, weight=0.7, cost=0.7, high_cost=7)
        G.add_edge(2, 5, weight=0.9, cost=0.9, high_cost=9)
        G.add_edge(1, 5, weight=0.3, cost=0.3, high_cost=3)
        self.G = G
        self.weight_fn = lambda v, u, e: 2

    def test_eccentricity_weight_None(self):
        assert nx.eccentricity(self.G, 1, weight=None) == 3
        e = nx.eccentricity(self.G, weight=None)
        assert e[1] == 3

        e = nx.eccentricity(self.G, v=1, weight=None)
        assert e == 3

        # This behavior changed in version 1.8 (ticket #739)
        e = nx.eccentricity(self.G, v=[1, 1], weight=None)
        assert e[1] == 3
        e = nx.eccentricity(self.G, v=[1, 2], weight=None)
        assert e[1] == 3

    def test_eccentricity_weight_attr(self):
        assert nx.eccentricity(self.G, 1, weight="weight") == 1.5
        e = nx.eccentricity(self.G, weight="weight")
        assert (
            e
            == nx.eccentricity(self.G, weight="cost")
            != nx.eccentricity(self.G, weight="high_cost")
        )
        assert e[1] == 1.5

        e = nx.eccentricity(self.G, v=1, weight="weight")
        assert e == 1.5

        # This behavior changed in version 1.8 (ticket #739)
        e = nx.eccentricity(self.G, v=[1, 1], weight="weight")
        assert e[1] == 1.5
        e = nx.eccentricity(self.G, v=[1, 2], weight="weight")
        assert e[1] == 1.5

    def test_eccentricity_weight_fn(self):
        assert nx.eccentricity(self.G, 1, weight=self.weight_fn) == 6
        e = nx.eccentricity(self.G, weight=self.weight_fn)
        assert e[1] == 6

        e = nx.eccentricity(self.G, v=1, weight=self.weight_fn)
        assert e == 6

        # This behavior changed in version 1.8 (ticket #739)
        e = nx.eccentricity(self.G, v=[1, 1], weight=self.weight_fn)
        assert e[1] == 6
        e = nx.eccentricity(self.G, v=[1, 2], weight=self.weight_fn)
        assert e[1] == 6

    def test_diameter_weight_None(self):
        assert nx.diameter(self.G, weight=None) == 3

    def test_diameter_weight_attr(self):
        assert (
            nx.diameter(self.G, weight="weight")
            == nx.diameter(self.G, weight="cost")
            == 1.6
            != nx.diameter(self.G, weight="high_cost")
        )

    def test_diameter_weight_fn(self):
        assert nx.diameter(self.G, weight=self.weight_fn) == 6

    def test_radius_weight_None(self):
        assert pytest.approx(nx.radius(self.G, weight=None)) == 2

    def test_radius_weight_attr(self):
        assert (
            pytest.approx(nx.radius(self.G, weight="weight"))
            == pytest.approx(nx.radius(self.G, weight="cost"))
            == 0.9
            != nx.radius(self.G, weight="high_cost")
        )

    def test_radius_weight_fn(self):
        assert nx.radius(self.G, weight=self.weight_fn) == 4

    def test_periphery_weight_None(self):
        for v in set(nx.periphery(self.G, weight=None)):
            assert nx.eccentricity(self.G, v, weight=None) == nx.diameter(
                self.G, weight=None
            )

    def test_periphery_weight_attr(self):
        periphery = set(nx.periphery(self.G, weight="weight"))
        assert (
            periphery
            == set(nx.periphery(self.G, weight="cost"))
            == set(nx.periphery(self.G, weight="high_cost"))
        )
        for v in periphery:
            assert (
                nx.eccentricity(self.G, v, weight="high_cost")
                != nx.eccentricity(self.G, v, weight="weight")
                == nx.eccentricity(self.G, v, weight="cost")
                == nx.diameter(self.G, weight="weight")
                == nx.diameter(self.G, weight="cost")
                != nx.diameter(self.G, weight="high_cost")
            )
            assert nx.eccentricity(self.G, v, weight="high_cost") == nx.diameter(
                self.G, weight="high_cost"
            )

    def test_periphery_weight_fn(self):
        for v in set(nx.periphery(self.G, weight=self.weight_fn)):
            assert nx.eccentricity(self.G, v, weight=self.weight_fn) == nx.diameter(
                self.G, weight=self.weight_fn
            )

    def test_center_weight_None(self):
        for v in set(nx.center(self.G, weight=None)):
            assert pytest.approx(nx.eccentricity(self.G, v, weight=None)) == nx.radius(
                self.G, weight=None
            )

    def test_center_weight_attr(self):
        center = set(nx.center(self.G, weight="weight"))
        assert (
            center
            == set(nx.center(self.G, weight="cost"))
            != set(nx.center(self.G, weight="high_cost"))
        )
        for v in center:
            assert (
                nx.eccentricity(self.G, v, weight="high_cost")
                != pytest.approx(nx.eccentricity(self.G, v, weight="weight"))
                == pytest.approx(nx.eccentricity(self.G, v, weight="cost"))
                == nx.radius(self.G, weight="weight")
                == nx.radius(self.G, weight="cost")
                != nx.radius(self.G, weight="high_cost")
            )
            assert nx.eccentricity(self.G, v, weight="high_cost") == nx.radius(
                self.G, weight="high_cost"
            )

    def test_center_weight_fn(self):
        for v in set(nx.center(self.G, weight=self.weight_fn)):
            assert nx.eccentricity(self.G, v, weight=self.weight_fn) == nx.radius(
                self.G, weight=self.weight_fn
            )

    def test_bound_diameter_weight_None(self):
        assert nx.diameter(self.G, usebounds=True, weight=None) == 3

    def test_bound_diameter_weight_attr(self):
        assert (
            nx.diameter(self.G, usebounds=True, weight="high_cost")
            != nx.diameter(self.G, usebounds=True, weight="weight")
            == nx.diameter(self.G, usebounds=True, weight="cost")
            == 1.6
            != nx.diameter(self.G, usebounds=True, weight="high_cost")
        )
        assert nx.diameter(self.G, usebounds=True, weight="high_cost") == nx.diameter(
            self.G, usebounds=True, weight="high_cost"
        )

    def test_bound_diameter_weight_fn(self):
        assert nx.diameter(self.G, usebounds=True, weight=self.weight_fn) == 6

    def test_bound_radius_weight_None(self):
        assert pytest.approx(nx.radius(self.G, usebounds=True, weight=None)) == 2

    def test_bound_radius_weight_attr(self):
        assert (
            nx.radius(self.G, usebounds=True, weight="high_cost")
            != pytest.approx(nx.radius(self.G, usebounds=True, weight="weight"))
            == pytest.approx(nx.radius(self.G, usebounds=True, weight="cost"))
            == 0.9
            != nx.radius(self.G, usebounds=True, weight="high_cost")
        )
        assert nx.radius(self.G, usebounds=True, weight="high_cost") == nx.radius(
            self.G, usebounds=True, weight="high_cost"
        )

    def test_bound_radius_weight_fn(self):
        assert nx.radius(self.G, usebounds=True, weight=self.weight_fn) == 4

    def test_bound_periphery_weight_None(self):
        result = {1, 3, 4}
        assert set(nx.periphery(self.G, usebounds=True, weight=None)) == result

    def test_bound_periphery_weight_attr(self):
        result = {4, 5}
        assert (
            set(nx.periphery(self.G, usebounds=True, weight="weight"))
            == set(nx.periphery(self.G, usebounds=True, weight="cost"))
            == result
        )

    def test_bound_periphery_weight_fn(self):
        result = {1, 3, 4}
        assert (
            set(nx.periphery(self.G, usebounds=True, weight=self.weight_fn)) == result
        )

    def test_bound_center_weight_None(self):
        result = {0, 2, 5}
        assert set(nx.center(self.G, usebounds=True, weight=None)) == result

    def test_bound_center_weight_attr(self):
        result = {0}
        assert (
            set(nx.center(self.G, usebounds=True, weight="weight"))
            == set(nx.center(self.G, usebounds=True, weight="cost"))
            == result
        )

    def test_bound_center_weight_fn(self):
        result = {0, 2, 5}
        assert set(nx.center(self.G, usebounds=True, weight=self.weight_fn)) == result

    @pytest.mark.parametrize(
        ("weights", "exp_diam", "exp_rad", "exp_center", "exp_periphery"),
        [
            ([0.1, 0.1, 0.1, 0.1], 0.4, 0.2, {2}, {0, 4}),
            ([0.1, 0.1, 0.1], 0.3, 0.2, {1, 2}, {0, 3}),
        ],
    )
    def test_bound_uniform_float_path_terminates(
        self, monkeypatch, weights, exp_diam, exp_rad, exp_center, exp_periphery
    ):
        # Floating-point triangle-inequality rounding in _extrema_bounding must
        # not cause an infinite loop when usebounds=True.
        orig_spl = nx.shortest_path_length
        deadline = time.monotonic() + 2.0

        def guarded_spl(*args, **kwargs):
            if time.monotonic() > deadline:
                raise TimeoutError("_extrema_bounding timed out in infinite loop")
            return orig_spl(*args, **kwargs)

        monkeypatch.setattr(nx, "shortest_path_length", guarded_spl)

        G = nx.Graph([(i, i + 1, {"w": w}) for i, w in enumerate(weights)])
        diam = nx.diameter(G, usebounds=True, weight="w")
        rad = nx.radius(G, usebounds=True, weight="w")
        ctr = nx.center(G, usebounds=True, weight="w")
        per = nx.periphery(G, usebounds=True, weight="w")
        ecc = _extrema_bounding(G, compute="eccentricities", weight="w")
        ref_ecc = nx.eccentricity(G, weight="w")

        assert math.isclose(diam, exp_diam, rel_tol=0, abs_tol=1e-12)
        assert math.isclose(rad, exp_rad, rel_tol=0, abs_tol=1e-12)
        assert set(ctr) == exp_center
        assert set(per) == exp_periphery
        assert set(ecc) == set(ref_ecc)
        for u in ref_ecc:
            assert math.isclose(ecc[u], ref_ecc[u], rel_tol=0, abs_tol=1e-12)

    def test_bound_asymmetric_float_path_bounds(self, monkeypatch):
        # Asymmetric float paths and MultiGraphs with parallel edges/self-loops
        # must terminate and return valid non-empty center/periphery and bounds.
        orig_spl = nx.shortest_path_length
        deadline = time.monotonic() + 2.0

        def guarded_spl(*args, **kwargs):
            if time.monotonic() > deadline:
                raise TimeoutError("_extrema_bounding timed out in infinite loop")
            return orig_spl(*args, **kwargs)

        monkeypatch.setattr(nx, "shortest_path_length", guarded_spl)

        for weights, exp_diam, exp_rad, exp_center, exp_periph in [
            ([0.1, 0.1, 0.1, 0.2], 0.5, 0.3, {2, 3}, {0, 4}),
            ([0.1, 0.1, 0.1, 0.3], 0.6, 0.3, {3}, {0}),
        ]:
            G = nx.Graph([(i, i + 1, {"w": w}) for i, w in enumerate(weights)])
            diam = nx.diameter(G, usebounds=True, weight="w")
            rad = nx.radius(G, usebounds=True, weight="w")
            ctr = nx.center(G, usebounds=True, weight="w")
            per = nx.periphery(G, usebounds=True, weight="w")
            ref_ecc = nx.eccentricity(G, weight="w")

            assert math.isclose(diam, exp_diam, rel_tol=0, abs_tol=1e-12)
            assert math.isclose(rad, exp_rad, rel_tol=0, abs_tol=1e-12)
            assert diam == nx.diameter(G, weight="w")
            assert rad == nx.radius(G, weight="w")
            assert ctr == nx.center(G, weight="w")
            assert per == nx.periphery(G, weight="w")
            assert set(ctr) == exp_center
            assert set(per) == exp_periph
            for v in per:
                assert math.isclose(ref_ecc[v], exp_diam, rel_tol=0, abs_tol=1e-12)

        # MultiGraph with uniform float path, heavier parallel edge, and self-loop
        MG = nx.MultiGraph([(i, i + 1, {"w": 0.1}) for i in range(4)])
        MG.add_edge(1, 2, w=0.5)
        MG.add_edge(2, 2, w=0.05)
        assert math.isclose(
            nx.diameter(MG, usebounds=True, weight="w"), 0.4, rel_tol=0, abs_tol=1e-12
        )
        assert math.isclose(
            nx.radius(MG, usebounds=True, weight="w"), 0.2, rel_tol=0, abs_tol=1e-12
        )
        assert set(nx.center(MG, usebounds=True, weight="w")) == {2}
        assert set(nx.periphery(MG, usebounds=True, weight="w")) == {0, 4}

    def test_bound_float_parity_and_non_associativity(self):
        # 1-ULP upward rounding in current_ecc - d must not prune true centers
        G_center = nx.Graph(
            [
                (0, 2, {"w": 0.7}),
                (0, 4, {"w": 0.1}),
                (1, 3, {"w": 0.2}),
                (2, 3, {"w": 0.6}),
                (2, 4, {"w": 0.6}),
                (3, 4, {"w": 0.1}),
            ]
        )
        for metric in (nx.center, nx.periphery, nx.diameter, nx.radius):
            assert metric(G_center, usebounds=True, weight="w") == metric(
                G_center, usebounds=False, weight="w"
            )
        assert _extrema_bounding(
            G_center, compute="eccentricities", weight="w"
        ) == nx.eccentricity(G_center, weight="w")

        # Multi-hop float non-associativity: d_hat(0, 21) > d_hat(21, 0) by >1 ULP
        G_nonassoc = nx.Graph()
        for i in range(20):
            G_nonassoc.add_edge(i, i + 1, w=1e-16)
        G_nonassoc.add_edge(20, 21, w=1.0)
        G_nonassoc.add_edge(20, 22, w=1.0)
        for metric in (nx.center, nx.periphery, nx.diameter, nx.radius):
            assert metric(G_nonassoc, usebounds=True, weight="w") == metric(
                G_nonassoc, usebounds=False, weight="w"
            )

        # Randomized differential fuzz across float, int, Decimal, and Fraction
        rng = Random(2026)
        metrics = (nx.center, nx.periphery, nx.diameter, nx.radius)
        float_palette = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7]
        for trial in range(60):
            n = rng.randint(4, 12)
            G = nx.compose(
                nx.random_labeled_tree(n, seed=rng),
                nx.erdos_renyi_graph(n, 0.25, seed=rng),
            )
            for u, v in G.edges():
                G[u][v]["w"] = (
                    rng.choice(float_palette) if trial < 40 else rng.uniform(0.05, 1.5)
                )
            for metric in metrics:
                assert metric(G, usebounds=True, weight="w") == metric(
                    G, usebounds=False, weight="w"
                )

        # Exact int, Decimal, and Fraction parity
        for make_w in (
            lambda k: k,
            lambda k: Decimal(k) / Decimal(10),
            lambda k: Fraction(k, 10),
        ):
            for trial in range(15):
                n = rng.randint(4, 10)
                G = nx.compose(
                    nx.random_labeled_tree(n, seed=rng),
                    nx.erdos_renyi_graph(n, 0.25, seed=rng),
                )
                for u, v in G.edges():
                    G[u][v]["w"] = make_w(rng.randint(1, 7))
                for metric in metrics:
                    assert metric(G, usebounds=True, weight="w") == metric(
                        G, usebounds=False, weight="w"
                    )

    def test_bound_and_centroid_decimal_float_operation_trap(self):
        G = nx.Graph(
            [
                (0, 1, {"w": Decimal("0.1")}),
                (1, 2, {"w": Decimal("0.3")}),
                (2, 3, {"w": Decimal("0.2")}),
                (0, 3, {"w": Decimal("0.5")}),
            ]
        )
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            diam = nx.diameter(G, usebounds=True, weight="w")
            rad = nx.radius(G, usebounds=True, weight="w")
            ctr = nx.center(G, usebounds=True, weight="w")
            per = nx.periphery(G, usebounds=True, weight="w")
            ecc = _extrema_bounding(G, compute="eccentricities", weight="w")
            cen = nx.centroid(G, weight="w")
            cen_attr = nx.centroid(G, weight="w", attr="bary")

            assert isinstance(diam, Decimal)
            assert isinstance(rad, Decimal)
            assert diam == nx.diameter(G, usebounds=False, weight="w")
            assert rad == nx.radius(G, usebounds=False, weight="w")
            assert ctr == nx.center(G, usebounds=False, weight="w")
            assert per == nx.periphery(G, usebounds=False, weight="w")
            assert ecc == nx.eccentricity(G, weight="w")
            assert all(isinstance(v, Decimal) for v in ecc.values())
            assert cen == cen_attr
            assert all(isinstance(G.nodes[v]["bary"], Decimal) for v in G)

        # Zero-weight Decimal graph must also avoid FloatOperation and keep Decimal
        G_zero = nx.Graph([(0, 1, {"w": Decimal("0")}), (1, 2, {"w": Decimal("0")})])
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            assert nx.diameter(G_zero, usebounds=True, weight="w") == 0
            assert nx.radius(G_zero, usebounds=True, weight="w") == 0
            assert nx.centroid(G_zero, weight="w") == [0, 1, 2]

    @pytest.mark.parametrize(
        ("name", "budgets"),
        [
            ("path_200_float", (15, 15, 15, 15)),
            ("tree_200_dyadic", (25, 25, 25, 25)),
            ("grid_12x12_float", (35, 35, 35, 35)),
            # In barbell_graph(30, m2), 58 of 74-75 nodes are peripheral (both K_30
            # cliques), so periphery naturally evaluates one clique (~31-32 calls)
            # while diameter, radius, and center converge in <= 5 calls.
            ("barbell_30_15_unweighted", (10, 10, 10, 35)),
            ("barbell_30_14_unweighted", (10, 10, 10, 35)),
        ],
    )
    def test_bound_pruning_efficiency(self, monkeypatch, name, budgets):
        # _extrema_bounding must tighten global bound extremes across iterations
        # so usebounds=True prunes strongly on float-weighted and unweighted graphs.
        if name == "path_200_float":
            G = nx.path_graph(200)
            for u, v in G.edges():
                G[u][v]["w"] = 1.0
            weight = "w"
        elif name == "tree_200_dyadic":
            rng = Random(42)
            G = nx.random_labeled_tree(200, seed=42)
            for u, v in G.edges():
                G[u][v]["w"] = rng.choice([0.5, 1.0, 1.5, 2.0])
            weight = "w"
        elif name == "grid_12x12_float":
            rng = Random(42)
            G = nx.grid_2d_graph(12, 12)
            for u, v in G.edges():
                G[u][v]["w"] = rng.uniform(0.5, 2.0)
            weight = "w"
        elif name == "barbell_30_15_unweighted":
            G = nx.barbell_graph(30, 15)
            weight = None
        else:
            G = nx.barbell_graph(30, 14)
            weight = None

        metrics = (nx.diameter, nx.radius, nx.center, nx.periphery)
        orig_spl = nx.shortest_path_length
        ref_e = nx.eccentricity(G, weight=weight)
        for metric, max_calls in zip(metrics, budgets):
            calls = 0

            def counting_spl(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig_spl(*args, **kwargs)

            monkeypatch.setattr(nx, "shortest_path_length", counting_spl)
            got = metric(G, usebounds=True, weight=weight)
            monkeypatch.setattr(nx, "shortest_path_length", orig_spl)

            expected = metric(G, e=ref_e, weight=weight)
            assert got == expected, f"{name} {metric.__name__} mismatch"
            assert calls <= max_calls, (
                f"{name} {metric.__name__} made {calls}/{len(G)} calls "
                f"(budget <= {max_calls})"
            )

    def test_bound_mixed_and_narrow_weight_types(self, monkeypatch):
        metrics = (nx.diameter, nx.radius, nx.center, nx.periphery)

        def assert_all_modes_parity(G_test, weight):
            for metric in metrics:
                assert metric(G_test, usebounds=True, weight=weight) == metric(
                    G_test, usebounds=False, weight=weight
                )
            assert _extrema_bounding(
                G_test, compute="eccentricities", weight=weight
            ) == nx.eccentricity(G_test, weight=weight)

        # Mixed int + float reproducers where early shortest-path trees use only
        # int edges while float edges yield d_hat(v, u) < d_int(u, v) via
        # IEEE-754 non-associativity (catching premature minlower >= minupper
        # break, early rule-out into ro_*, and premature ecc_lower == ecc_upper).
        x = 0.3 + 0.3 + 0.3 + 0.1  # 0.9999999999999999
        G_min_rad = nx.Graph(
            [
                (0, 1, {"w": 1}),
                (0, 2, {"w": 2}),
                (0, 3, {"w": 3}),
                (0, 4, {"w": 4}),
                (0, 5, {"w": 4}),
                (1, 5, {"w": 4}),
                (2, 5, {"w": 4}),
                (3, 5, {"w": 4}),
                (4, 5, {"w": 3}),
                (1, 2, {"w": x}),
                (2, 3, {"w": x}),
                (3, 4, {"w": x}),
            ]
        )
        G_late_ro = nx.Graph(
            [
                (0, 1, {"w": 1}),
                (0, 2, {"w": 2}),
                (0, 3, {"w": 3}),
                (0, 4, {"w": 4}),
                (0, 5, {"w": 4}),
                (0, 6, {"w": 1}),
                (1, 2, {"w": x}),
                (2, 3, {"w": x}),
                (3, 4, {"w": x}),
                (5, 4, {"w": 1}),
                (5, 3, {"w": 2}),
                (5, 2, {"w": 3}),
                (5, 1, {"w": 4}),
                (5, 6, {"w": 3}),
                (4, 6, {"w": 3}),
                (1, 6, {"w": 2}),
                (2, 6, {"w": 2}),
                (3, 6, {"w": 3}),
                (0, 7, {"w": 4}),
                (5, 7, {"w": 4}),
                (6, 7, {"w": 3.5}),
                (4, 7, {"w": 3}),
                (1, 7, {"w": 4}),
                (2, 7, {"w": 4}),
                (3, 7, {"w": 4}),
                (0, 8, {"w": 4}),
                (5, 8, {"w": 4}),
                (6, 8, {"w": 4}),
                (4, 8, {"w": 3}),
                (1, 8, {"w": 4}),
                (2, 8, {"w": 4}),
                (3, 8, {"w": 4}),
                (7, 8, {"w": 4}),
            ]
        )
        G_per = nx.Graph(
            [
                (0, 1, {"w": 1}),
                (0, 2, {"w": 2}),
                (0, 3, {"w": 3}),
                (0, 4, {"w": 4}),
                (0, 5, {"w": 2}),
                (5, 4, {"w": 2}),
                (5, 1, {"w": 1}),
                (5, 2, {"w": 1}),
                (5, 3, {"w": 1}),
                (0, 6, {"w": 4}),
                (5, 6, {"w": 2}),
                (1, 6, {"w": 3}),
                (2, 6, {"w": 2}),
                (3, 6, {"w": 2}),
                (4, 6, {"w": 3}),
                (1, 2, {"w": x}),
                (2, 3, {"w": x}),
                (3, 4, {"w": x}),
                (0, 7, {"w": 1}),
                (5, 7, {"w": 2}),
                (6, 7, {"w": 3}),
                (4, 7, {"w": 3}),
                (0, 8, {"w": 1}),
                (5, 8, {"w": 2}),
                (6, 8, {"w": 3}),
                (4, 8, {"w": 3}),
            ]
        )

        def callable_attr_weight(u, v, d):
            return d["w"]

        for G_mixed in (G_min_rad, G_late_ro, G_per):
            for w in ("w", callable_attr_weight):
                assert_all_modes_parity(G_mixed, w)

        for w in ("w", callable_attr_weight):
            assert nx.radius(G_min_rad, usebounds=True, weight=w) < 4
            assert nx.radius(G_late_ro, usebounds=True, weight=w) < 4
            assert nx.periphery(G_per, usebounds=True, weight=w) == [0, 6]

        # MultiGraph with parallel edges, self-loops, exact/float/callable weights
        MG = nx.MultiGraph()
        MG.add_edge(0, 1, w=0.5)
        MG.add_edge(0, 1, w=2.5)
        MG.add_edge(1, 2, w=0.3)
        MG.add_edge(2, 3, w=0.7)
        MG.add_edge(2, 3, w=0.2)
        MG.add_edge(3, 4, w=0.4)
        MG.add_edge(1, 3, w=0.9)
        MG.add_edge(2, 2, w=0.1)
        assert_all_modes_parity(MG, "w")

        def callable_float_weight(u, v, d):
            if isinstance(d, dict) and "w" in d:
                return float(d["w"])
            return min(float(attr.get("w", 1.0)) for attr in d.values())

        assert_all_modes_parity(MG, callable_float_weight)

        # Callable returning Decimal under FloatOperation trap
        G_dec = nx.path_graph(8)
        for u, v in G_dec.edges():
            G_dec[u][v]["w"] = Decimal(u + 1) / Decimal(10)

        def callable_dec_weight(u, v, d):
            return d["w"]

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            assert_all_modes_parity(G_dec, callable_dec_weight)

        # Zero-weight float graph and single-node graph
        G_zero_f = nx.path_graph(6)
        for u, v in G_zero_f.edges():
            G_zero_f[u][v]["w"] = 0.0
        for G_edge in (G_zero_f, nx.path_graph(1)):
            assert_all_modes_parity(G_edge, "w")

        # Narrow NumPy float16/float32 and mixed float64+float16 graphs
        np = pytest.importorskip("numpy")
        rng = Random(123)
        for dtype in (np.float16, np.float32):
            G_np = nx.compose(
                nx.random_labeled_tree(12, seed=rng),
                nx.erdos_renyi_graph(12, 0.2, seed=rng),
            )
            for u, v in G_np.edges():
                G_np[u][v]["w"] = dtype(rng.choice([0.1, 0.3, 0.7, 1.1, 1.5]))
            assert_all_modes_parity(G_np, "w")

        # Mixed float64 + float16 where float16 appears on a non-eccentricity edge
        G_mix_np = nx.Graph(
            [
                (0, 1, {"w": 1.0}),
                (0, 2, {"w": 1.0}),
                (0, 3, {"w": 10.0}),
                (1, 2, {"w": np.float16(0.3)}),
                (2, 4, {"w": np.float16(0.7)}),
                (1, 4, {"w": np.float16(1.1)}),
            ]
        )
        assert_all_modes_parity(G_mix_np, "w")

        # Dijkstra unwraps NumPy float16 scalars to Python float64 via .item(),
        # so pre-scan should retain tight float64 pruning on float16 graphs.
        G_path_f16 = nx.path_graph(200)
        for u, v in G_path_f16.edges():
            G_path_f16[u][v]["w"] = np.float16(1.0)
        orig_spl = nx.shortest_path_length
        ref_e = nx.eccentricity(G_path_f16, weight="w")
        for metric in metrics:
            calls = 0

            def counting_spl(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig_spl(*args, **kwargs)

            monkeypatch.setattr(nx, "shortest_path_length", counting_spl)
            got = metric(G_path_f16, usebounds=True, weight="w")
            monkeypatch.setattr(nx, "shortest_path_length", orig_spl)
            assert got == metric(G_path_f16, e=ref_e, weight="w")
            assert calls <= 15

    def test_bound_float_exact_grid_and_uniform_pruning_efficiency(self, monkeypatch):
        # Exact binary-grid floats (1.0, 0.5, 2.0, mixed int+0.5) and uniform
        # positive non-dyadic floats (0.3, 0.1) must preserve O(N) peripheral
        # pruning on graphs with many tied peripheral nodes and match
        # usebounds=False bit-for-bit.
        metrics = (nx.diameter, nx.radius, nx.center, nx.periphery)
        orig_spl = nx.shortest_path_length

        def run_counted(G, metric, weight="w"):
            calls = 0

            def counting_spl(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig_spl(*args, **kwargs)

            monkeypatch.setattr(nx, "shortest_path_length", counting_spl)
            try:
                got = metric(G, usebounds=True, weight=weight)
            finally:
                monkeypatch.setattr(nx, "shortest_path_length", orig_spl)
            return calls, got

        for w_val in (1.0, 0.5, 2.0, 0.3, 0.1):
            for name, G_base, budgets in [
                ("star_200", nx.star_graph(200), (5, 5, 5, 5)),
                ("wheel_200", nx.wheel_graph(200), (5, 5, 5, 5)),
                ("barbell_30_15", nx.barbell_graph(30, 15), (10, 10, 10, 35)),
                ("balanced_tree_2_7", nx.balanced_tree(2, 7), (15, 15, 15, 150)),
            ]:
                G = G_base.copy()
                for u, v in G.edges():
                    G[u][v]["w"] = w_val
                ref_e = nx.eccentricity(G, weight="w")
                for metric, max_calls in zip(metrics, budgets):
                    calls, got = run_counted(G, metric, weight="w")
                    expected = metric(G, e=ref_e, weight="w")
                    assert got == expected, f"{name} w={w_val} {metric.__name__}"
                    assert calls <= max_calls, (
                        f"{name} w={w_val} {metric.__name__} made {calls}/{len(G)} "
                        f"calls (budget <= {max_calls})"
                    )
                if name == "star_200":
                    calls_e, got_e = run_counted(
                        G,
                        lambda g, usebounds=True, weight="w": _extrema_bounding(
                            g, compute="eccentricities", weight=weight
                        ),
                        weight="w",
                    )
                    assert got_e == ref_e
                    assert calls_e <= 5

        # Mixed exact binary-grid int + float (default 1 and 0.5) on star_200
        G_mix_grid = nx.star_graph(200)
        for idx, (u, v) in enumerate(G_mix_grid.edges()):
            if idx % 2 == 0:
                G_mix_grid[u][v]["w"] = 0.5
        ref_mix = nx.eccentricity(G_mix_grid, weight="w")
        for metric in metrics:
            calls, got = run_counted(G_mix_grid, metric, weight="w")
            assert got == metric(G_mix_grid, e=ref_mix, weight="w")
            assert calls <= 5

        # Callable weight returning exact binary-grid float on star_100
        G_call = nx.star_graph(100)
        calls_c, diam_c = run_counted(G_call, nx.diameter, weight=lambda u, v, d: 1.0)
        assert diam_c == 2.0
        assert calls_c <= 5

        # Uniform 0.3 graph with a hidden None edge must not collapse to unweighted BFS
        G_hidden = nx.Graph(
            [
                (0, 1, {"w": 0.3}),
                (1, 2, {"w": 0.3}),
                (2, 3, {"w": 0.3}),
                (0, 3, {"w": None}),
            ]
        )
        for metric in metrics:
            assert metric(G_hidden, usebounds=True, weight="w") == metric(
                G_hidden, usebounds=False, weight="w"
            )
        assert math.isclose(
            nx.diameter(G_hidden, usebounds=True, weight="w"), 0.9, abs_tol=1e-12
        )

        # Uniform 0.3 graph with a negative self-loop must still raise ValueError
        G_neg_loop = nx.star_graph(5)
        for u, v in G_neg_loop.edges():
            G_neg_loop[u][v]["w"] = 0.3
        G_neg_loop.add_edge(0, 0, w=-0.5)
        with pytest.raises(ValueError, match="negative weights"):
            nx.diameter(G_neg_loop, usebounds=True, weight="w")


class TestResistanceDistance:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        sp = pytest.importorskip("scipy")

    def setup_method(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=2)
        G.add_edge(2, 3, weight=4)
        G.add_edge(3, 4, weight=1)
        G.add_edge(1, 4, weight=3)
        self.G = G

    def test_resistance_distance_directed_graph(self):
        G = nx.DiGraph()
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.resistance_distance(G)

    def test_resistance_distance_empty(self):
        G = nx.Graph()
        with pytest.raises(nx.NetworkXError):
            nx.resistance_distance(G)

    def test_resistance_distance_not_connected(self):
        with pytest.raises(nx.NetworkXError):
            self.G.add_node(5)
            nx.resistance_distance(self.G, 1, 5)

    def test_resistance_distance_nodeA_not_in_graph(self):
        with pytest.raises(nx.NetworkXError):
            nx.resistance_distance(self.G, 9, 1)

    def test_resistance_distance_nodeB_not_in_graph(self):
        with pytest.raises(nx.NetworkXError):
            nx.resistance_distance(self.G, 1, 9)

    def test_resistance_distance(self):
        rd = nx.resistance_distance(self.G, 1, 3, "weight", True)
        test_data = 1 / (1 / (2 + 4) + 1 / (1 + 3))
        assert round(rd, 5) == round(test_data, 5)

    def test_resistance_distance_noinv(self):
        rd = nx.resistance_distance(self.G, 1, 3, "weight", False)
        test_data = 1 / (1 / (1 / 2 + 1 / 4) + 1 / (1 / 1 + 1 / 3))
        assert round(rd, 5) == round(test_data, 5)

    def test_resistance_distance_no_weight(self):
        rd = nx.resistance_distance(self.G, 1, 3)
        assert round(rd, 5) == 1

    def test_resistance_distance_neg_weight(self):
        self.G[2][3]["weight"] = -4
        rd = nx.resistance_distance(self.G, 1, 3, "weight", True)
        test_data = 1 / (1 / (2 + -4) + 1 / (1 + 3))
        assert round(rd, 5) == round(test_data, 5)

    def test_multigraph(self):
        G = nx.MultiGraph()
        G.add_edge(1, 2, weight=2)
        G.add_edge(2, 3, weight=4)
        G.add_edge(3, 4, weight=1)
        G.add_edge(1, 4, weight=3)
        rd = nx.resistance_distance(G, 1, 3, "weight", True)
        assert np.isclose(rd, 1 / (1 / (2 + 4) + 1 / (1 + 3)))

    def test_resistance_distance_div0(self):
        with pytest.raises(ZeroDivisionError):
            self.G[1][2]["weight"] = 0
            nx.resistance_distance(self.G, 1, 3, "weight")

    def test_resistance_distance_same_node(self):
        assert nx.resistance_distance(self.G, 1, 1) == 0

    def test_resistance_distance_only_nodeA(self):
        rd = nx.resistance_distance(self.G, nodeA=1)
        test_data = {}
        test_data[1] = 0
        test_data[2] = 0.75
        test_data[3] = 1
        test_data[4] = 0.75
        assert isinstance(rd, dict)
        assert sorted(rd.keys()) == sorted(test_data.keys())
        for key in rd:
            assert np.isclose(rd[key], test_data[key])

    def test_resistance_distance_only_nodeB(self):
        rd = nx.resistance_distance(self.G, nodeB=1)
        test_data = {}
        test_data[1] = 0
        test_data[2] = 0.75
        test_data[3] = 1
        test_data[4] = 0.75
        assert isinstance(rd, dict)
        assert sorted(rd.keys()) == sorted(test_data.keys())
        for key in rd:
            assert np.isclose(rd[key], test_data[key])

    def test_resistance_distance_all(self):
        rd = nx.resistance_distance(self.G)
        assert isinstance(rd, dict)
        assert round(rd[1][3], 5) == 1

    def test_resistance_and_egr_selfloops_and_missing_weight(self):
        for graph_cls in (nx.Graph, nx.MultiGraph):
            base = graph_cls(
                [
                    (0, 1, {"w": 2.0}),
                    (1, 2, {"w": 4.0}),
                    (0, 2, {"w": 1.0}),
                ]
            )
            for inv in (True, False):
                ref_rd = nx.resistance_distance(
                    base, 0, 2, weight="w", invert_weight=inv
                )
                ref_egr = nx.effective_graph_resistance(
                    base, weight="w", invert_weight=inv
                )
                G = base.copy()
                G.add_edge(0, 0, w=0.0)
                G.add_edge(1, 1)
                G.add_edge(2, 2, w=float("inf"))
                assert np.isclose(
                    nx.resistance_distance(G, 0, 2, weight="w", invert_weight=inv),
                    ref_rd,
                )
                assert np.isclose(
                    nx.effective_graph_resistance(G, weight="w", invert_weight=inv),
                    ref_egr,
                )
                # Caller graph is not mutated
                assert G.has_edge(0, 0)
                assert G.has_edge(1, 1)
                assert G.has_edge(2, 2)

            # Missing weight defaults to 1 when invert_weight=True
            H = graph_cls([(0, 1, {"w": 2.0}), (1, 2)])
            assert np.isclose(
                nx.resistance_distance(H, 0, 2, weight="w", invert_weight=True), 3.0
            )
            assert np.isclose(
                nx.effective_graph_resistance(H, weight="w", invert_weight=True), 6.0
            )

    def test_resistance_and_egr_zero_conductance_disconnect(self):
        # Zero conductance edge disconnects node 2
        G = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 0.0})])
        with pytest.raises(nx.NetworkXError, match="strongly connected"):
            nx.resistance_distance(G, 0, 2, weight="w", invert_weight=False)
        with pytest.raises(nx.NetworkXError, match="strongly connected"):
            nx.resistance_distance(G, weight="w", invert_weight=False)
        assert math.isinf(
            nx.effective_graph_resistance(G, weight="w", invert_weight=False)
        )

        # Zero conductance bridge
        G_bridge = nx.Graph(
            [(0, 1, {"w": 2.0}), (1, 2, {"w": 0.0}), (2, 3, {"w": 3.0})]
        )
        with pytest.raises(nx.NetworkXError, match="strongly connected"):
            nx.resistance_distance(G_bridge, 0, 3, weight="w", invert_weight=False)
        assert math.isinf(
            nx.effective_graph_resistance(G_bridge, weight="w", invert_weight=False)
        )

        # MultiGraph cancelling parallel conductances disconnect node 2
        MG = nx.MultiGraph(
            [(0, 1, {"w": 2.0}), (1, 2, {"w": 1.0}), (1, 2, {"w": -1.0})]
        )
        with pytest.raises(nx.NetworkXError, match="strongly connected"):
            nx.resistance_distance(MG, 0, 2, weight="w", invert_weight=False)
        assert math.isinf(
            nx.effective_graph_resistance(MG, weight="w", invert_weight=False)
        )

        # Non-bridge zero conductance preserves electrical connectivity
        G_tri = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 1.0}), (0, 2, {"w": 0.0})])
        assert np.isclose(
            nx.resistance_distance(G_tri, 0, 2, weight="w", invert_weight=False), 2.0
        )
        assert np.isclose(
            nx.effective_graph_resistance(G_tri, weight="w", invert_weight=False), 4.0
        )

    def test_matrix_distance_measures_ignore_none_edge_attr(self):
        K3 = nx.complete_graph(3)
        ref_rd = nx.resistance_distance(K3, 0, 1)
        ref_egr = nx.effective_graph_resistance(K3)
        ref_kc = nx.kemeny_constant(K3)

        for graph_cls in (nx.Graph, nx.MultiGraph):
            for val in (5.0, -5.0):
                G = graph_cls([(0, 1, {None: val}), (1, 2), (0, 2)])
                assert np.isclose(nx.resistance_distance(G, 0, 1, weight=None), ref_rd)
                assert np.isclose(
                    nx.effective_graph_resistance(G, weight=None), ref_egr
                )
                assert np.isclose(nx.kemeny_constant(G, weight=None), ref_kc)

    def test_matrix_distance_measures_weight_none_dispatch_edge_attrs(
        self, monkeypatch
    ):
        seen = []
        for func_name in ("laplacian_matrix", "adjacency_matrix"):
            orig = getattr(nx, func_name)

            def make_spy(orig_fn, name):
                def spy(*args, **kwargs):
                    captured = []

                    def fake_convert_graph(
                        backend_name, graph, *, edge_attrs=None, **kw
                    ):
                        captured.append(edge_attrs)
                        return graph

                    disp = orig_fn.__wrapped__
                    with monkeypatch.context() as mp:
                        mp.setattr(disp, "_convert_graph", fake_convert_graph)
                        disp._convert_arguments(
                            "spy", args, kwargs, use_cache=False, mutations=None
                        )
                    seen.append((name, kwargs.get("weight", "<missing>"), captured))
                    return orig_fn(*args, **kwargs)

                return spy

            monkeypatch.setattr(nx, func_name, make_spy(orig, func_name))

        for graph_cls in (nx.Graph, nx.MultiGraph):
            base = graph_cls([(0, 1), (1, 2), (0, 2)])
            if base.is_multigraph():
                base.add_edge(0, 1)
            ref_rd = nx.resistance_distance(base, 0, 1, weight=None)
            ref_egr = nx.effective_graph_resistance(base, weight=None)
            ref_kc = nx.kemeny_constant(base, weight=None)

            G = graph_cls([(0, 1, {None: 5.0}), (1, 2, {None: -5.0}), (0, 2)])
            if G.is_multigraph():
                G.add_edges_from([(0, 1, {None: -5.0})])

            for fn, ref in (
                (lambda g: nx.resistance_distance(g, 0, 1, weight=None), ref_rd),
                (lambda g: nx.effective_graph_resistance(g, weight=None), ref_egr),
                (lambda g: nx.kemeny_constant(g, weight=None), ref_kc),
            ):
                seen.clear()
                assert np.isclose(fn(G), ref)
                assert len(seen) >= 1
                assert all(w is None and attrs == [None] for _, w, attrs in seen)

    def test_resistance_and_egr_overflow_wraparound_and_nonfinite(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Narrow integer MultiGraph parallel weights must not wrap around
            for narrow_w, expected_sum in (
                (np.uint8(128), 256.0),
                (np.int8(100), 200.0),
            ):
                MG = nx.MultiGraph(
                    [
                        (0, 1, {"w": narrow_w}),
                        (0, 1, {"w": narrow_w}),
                        (1, 2, {"w": np.uint8(1)}),
                    ]
                )
                ref = nx.Graph([(0, 1, {"w": expected_sum}), (1, 2, {"w": 1.0})])
                assert np.isclose(
                    nx.resistance_distance(MG, 0, 2, weight="w", invert_weight=False),
                    nx.resistance_distance(ref, 0, 2, weight="w", invert_weight=False),
                )
                assert np.isclose(
                    nx.effective_graph_resistance(MG, weight="w", invert_weight=False),
                    nx.effective_graph_resistance(ref, weight="w", invert_weight=False),
                )

            # Large finite conductances must scale without overflow RuntimeWarning
            for large_w in (1e308, np.float32(3e38)):
                G_big = nx.Graph([(0, 1, {"w": large_w}), (1, 2, {"w": large_w})])
                fw = float(large_w)
                assert nx.resistance_distance(
                    G_big, 0, 2, weight="w", invert_weight=False
                ) == pytest.approx(2.0 / fw, rel=1e-12, abs=0)
                assert nx.effective_graph_resistance(
                    G_big, weight="w", invert_weight=False
                ) == pytest.approx(4.0 / fw, rel=1e-12, abs=0)

            # Narrow zero weight raises ZeroDivisionError cleanly; tiny float32 does not overflow
            for z in (np.float64(0.0), np.int8(0)):
                Gz = nx.Graph([(0, 1, {"w": z}), (1, 2, {"w": 1.0})])
                with pytest.raises(ZeroDivisionError):
                    nx.resistance_distance(Gz, 0, 2, weight="w", invert_weight=True)
                with pytest.raises(ZeroDivisionError):
                    nx.effective_graph_resistance(Gz, weight="w", invert_weight=True)

            G_f32 = nx.Graph(
                [(0, 1, {"w": np.float32(1e-39)}), (1, 2, {"w": np.float32(1.0)})]
            )
            assert np.isclose(
                nx.resistance_distance(G_f32, 0, 2, weight="w", invert_weight=True),
                1.0,
            )
            assert np.isclose(
                nx.effective_graph_resistance(G_f32, weight="w", invert_weight=True),
                2.0,
            )

            # Non-finite conductances raise NetworkXError warning-free
            for bad_w in (float("nan"), float("inf"), float("-inf")):
                G_bad = nx.Graph([(0, 1, {"w": bad_w}), (1, 2, {"w": 1.0})])
                with pytest.raises(nx.NetworkXError, match="finite"):
                    nx.resistance_distance(G_bad, 0, 2, weight="w", invert_weight=False)
                with pytest.raises(nx.NetworkXError, match="finite"):
                    nx.effective_graph_resistance(
                        G_bad, weight="w", invert_weight=False
                    )

            for bad_w in (float("nan"), 1e-320):
                G_bad_inv = nx.Graph([(0, 1, {"w": bad_w}), (1, 2, {"w": 1.0})])
                with pytest.raises(nx.NetworkXError, match="finite"):
                    nx.resistance_distance(
                        G_bad_inv, 0, 2, weight="w", invert_weight=True
                    )
                with pytest.raises(nx.NetworkXError, match="finite"):
                    nx.effective_graph_resistance(
                        G_bad_inv, weight="w", invert_weight=True
                    )

            MG_over = nx.MultiGraph(
                [
                    (0, 1, {"w": 1e308}),
                    (0, 1, {"w": 1e308}),
                    (1, 2, {"w": 1.0}),
                ]
            )
            with pytest.raises(nx.NetworkXError, match="finite"):
                nx.resistance_distance(MG_over, 0, 2, weight="w", invert_weight=False)
            with pytest.raises(nx.NetworkXError, match="finite"):
                nx.effective_graph_resistance(MG_over, weight="w", invert_weight=False)

            # Single-node graph returns 0.0
            G1 = nx.empty_graph(1)
            assert nx.resistance_distance(G1, 0, 0) == 0.0
            assert nx.effective_graph_resistance(G1) == 0.0

    def test_resistance_and_egr_subnormal_and_extreme_ratios(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Uniform tiny conductance below 1 / float_max (~5.56e-309) must not
            # overflow sparse division A / max_w
            K20 = nx.complete_graph(20)
            for u, v in K20.edges():
                K20[u][v]["w"] = 1e-309
            assert nx.resistance_distance(
                K20, 0, 1, weight="w", invert_weight=False
            ) == pytest.approx(1.0e308, rel=1e-12, abs=0)

            # Extreme mixed conductances spanning float64 range (1e308, 1e-309 / 1e-320)
            for small_w in (1e-309, 1e-320):
                G_mix = nx.Graph([(0, 1, {"w": 1e308}), (1, 2, {"w": small_w})])
                assert nx.resistance_distance(
                    G_mix, 0, 1, weight="w", invert_weight=False
                ) == pytest.approx(1e-308, rel=1e-12, abs=0)
                assert math.isinf(
                    nx.resistance_distance(G_mix, 1, 2, weight="w", invert_weight=False)
                )
                assert math.isinf(
                    nx.effective_graph_resistance(
                        G_mix, weight="w", invert_weight=False
                    )
                )

            # Ill-conditioned PSD resistance_distance must preserve tiny resistance 1e-18
            G_ill = nx.path_graph(6)
            for u, v in G_ill.edges():
                G_ill[u][v]["w"] = 1 / 3
            G_ill[0][1]["w"] = 1e-18
            assert nx.resistance_distance(G_ill, 0, 1, weight="w") == pytest.approx(
                1e-18, rel=1e-12, abs=0
            )
            assert nx.effective_graph_resistance(G_ill, weight="w") == pytest.approx(
                10.0, rel=1e-12, abs=0
            )
            rd_from_0 = nx.resistance_distance(G_ill, nodeA=0, weight="w")
            rd_to_1 = nx.resistance_distance(G_ill, nodeB=1, weight="w")
            rd_all = nx.resistance_distance(G_ill, weight="w")
            assert rd_from_0[1] == pytest.approx(1e-18, rel=1e-12, abs=0)
            assert rd_to_1[0] == pytest.approx(1e-18, rel=1e-12, abs=0)
            assert rd_all[0][1] == pytest.approx(1e-18, rel=1e-12, abs=0)
            assert type(rd_all[0][1]) is float
            assert list(rd_all.keys()) == list(G_ill)

            # (1e-320, 1.0) with invert_weight=False: R(1,2)=1.0 exact, R(0,1)=inf,
            # no NaN and no RuntimeWarning across all query modes
            G_tiny = nx.Graph([(0, 1, {"w": 1e-320}), (1, 2, {"w": 1.0})])
            assert nx.resistance_distance(
                G_tiny, 1, 2, weight="w", invert_weight=False
            ) == pytest.approx(1.0, rel=1e-12, abs=0)
            assert math.isinf(
                nx.resistance_distance(G_tiny, 0, 1, weight="w", invert_weight=False)
            )
            rd_tiny_all = nx.resistance_distance(
                G_tiny, weight="w", invert_weight=False
            )
            assert rd_tiny_all[1][2] == pytest.approx(1.0, rel=1e-12, abs=0)
            assert math.isinf(rd_tiny_all[0][1])
            assert rd_tiny_all[0][0] == 0.0
            assert nx.resistance_distance(
                G_tiny, nodeA=1, weight="w", invert_weight=False
            )[2] == pytest.approx(1.0, rel=1e-12, abs=0)
            assert nx.resistance_distance(
                G_tiny, nodeB=2, weight="w", invert_weight=False
            )[1] == pytest.approx(1.0, rel=1e-12, abs=0)

            # EGR on (1e-308, 1.0) is 2e308 + 2 -> inf with zero RuntimeWarning
            G_egr_inf = nx.Graph([(0, 1, {"w": 1e-308}), (1, 2, {"w": 1.0})])
            assert math.isinf(
                nx.effective_graph_resistance(
                    G_egr_inf, weight="w", invert_weight=False
                )
            )

            # Multi-scale barbell (condition number 1e600): two K5 cliques at 1e300
            # joined by a 1e-300 bridge -> R(0,1)=4e-301, R(4,5)=1e300, EGR=2.5e301
            G_barbell = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))
            for u, v in G_barbell.edges():
                G_barbell[u][v]["w"] = 1e300
            G_barbell.add_edge(4, 5, w=1e-300)
            assert nx.resistance_distance(
                G_barbell, 0, 1, weight="w", invert_weight=False
            ) == pytest.approx(4e-301, rel=1e-12, abs=0)
            assert nx.resistance_distance(
                G_barbell, 4, 5, weight="w", invert_weight=False
            ) == pytest.approx(1e300, rel=1e-12, abs=0)
            assert nx.effective_graph_resistance(
                G_barbell, weight="w", invert_weight=False
            ) == pytest.approx(2.5e301, rel=1e-12, abs=0)

    def test_resistance_and_egr_decimal_snan_and_none_weights(self):
        for bad_w in (Decimal("sNaN"), Decimal("NaN"), None):
            for graph_cls in (nx.Graph, nx.MultiGraph):
                G_bad = graph_cls([(0, 1, {"w": bad_w}), (1, 2, {"w": 1.0})])
                for invert_weight in (True, False):
                    with pytest.raises(nx.NetworkXError, match="finite"):
                        nx.resistance_distance(
                            G_bad, 0, 2, weight="w", invert_weight=invert_weight
                        )
                    with pytest.raises(nx.NetworkXError, match="finite"):
                        nx.effective_graph_resistance(
                            G_bad, weight="w", invert_weight=invert_weight
                        )


class TestEffectiveGraphResistance:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        sp = pytest.importorskip("scipy")

    def setup_method(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=2)
        G.add_edge(1, 3, weight=1)
        G.add_edge(2, 3, weight=4)
        self.G = G

    def test_effective_graph_resistance_directed_graph(self):
        G = nx.DiGraph()
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.effective_graph_resistance(G)

    def test_effective_graph_resistance_empty(self):
        G = nx.Graph()
        with pytest.raises(nx.NetworkXError):
            nx.effective_graph_resistance(G)

    def test_effective_graph_resistance_not_connected(self):
        G = nx.Graph([(1, 2), (3, 4)])
        RG = nx.effective_graph_resistance(G)
        assert np.isinf(RG)

    def test_effective_graph_resistance(self):
        RG = nx.effective_graph_resistance(self.G, "weight", True)
        rd12 = 1 / (1 / (1 + 4) + 1 / 2)
        rd13 = 1 / (1 / (1 + 2) + 1 / 4)
        rd23 = 1 / (1 / (2 + 4) + 1 / 1)
        assert np.isclose(RG, rd12 + rd13 + rd23)

    def test_effective_graph_resistance_noinv(self):
        RG = nx.effective_graph_resistance(self.G, "weight", False)
        rd12 = 1 / (1 / (1 / 1 + 1 / 4) + 1 / (1 / 2))
        rd13 = 1 / (1 / (1 / 1 + 1 / 2) + 1 / (1 / 4))
        rd23 = 1 / (1 / (1 / 2 + 1 / 4) + 1 / (1 / 1))
        assert np.isclose(RG, rd12 + rd13 + rd23)

    def test_effective_graph_resistance_no_weight(self):
        RG = nx.effective_graph_resistance(self.G)
        assert np.isclose(RG, 2)

    def test_effective_graph_resistance_neg_weight(self):
        self.G[2][3]["weight"] = -4
        RG = nx.effective_graph_resistance(self.G, "weight", True)
        rd12 = 1 / (1 / (1 + -4) + 1 / 2)
        rd13 = 1 / (1 / (1 + 2) + 1 / (-4))
        rd23 = 1 / (1 / (2 + -4) + 1 / 1)
        assert np.isclose(RG, rd12 + rd13 + rd23)

    def test_effective_graph_resistance_multigraph(self):
        G = nx.MultiGraph()
        G.add_edge(1, 2, weight=2)
        G.add_edge(1, 3, weight=1)
        G.add_edge(2, 3, weight=1)
        G.add_edge(2, 3, weight=3)
        RG = nx.effective_graph_resistance(G, "weight", True)
        edge23 = 1 / (1 / 1 + 1 / 3)
        rd12 = 1 / (1 / (1 + edge23) + 1 / 2)
        rd13 = 1 / (1 / (1 + 2) + 1 / edge23)
        rd23 = 1 / (1 / (2 + edge23) + 1 / 1)
        assert np.isclose(RG, rd12 + rd13 + rd23)

    def test_effective_graph_resistance_div0(self):
        with pytest.raises(ZeroDivisionError):
            self.G[1][2]["weight"] = 0
            nx.effective_graph_resistance(self.G, "weight")

    def test_effective_graph_resistance_complete_graph(self):
        N = 10
        G = nx.complete_graph(N)
        RG = nx.effective_graph_resistance(G)
        assert np.isclose(RG, N - 1)

    def test_effective_graph_resistance_path_graph(self):
        N = 10
        G = nx.path_graph(N)
        RG = nx.effective_graph_resistance(G)
        assert np.isclose(RG, (N - 1) * N * (N + 1) // 6)

    def test_effective_graph_resistance_negative_eigenvalue(self):
        G1 = nx.Graph([(0, 1, {"w": -2.0})])
        assert np.isclose(
            nx.effective_graph_resistance(G1, weight="w", invert_weight=True), -2.0
        )
        assert np.isclose(
            nx.effective_graph_resistance(G1, weight="w", invert_weight=False), -0.5
        )

        G2 = nx.Graph([(0, 1, {"w": 2.0}), (1, 2, {"w": 1.0}), (0, 2, {"w": -0.5})])
        assert np.isclose(
            nx.effective_graph_resistance(G2, weight="w", invert_weight=True), 0.4
        )
        rd_all = nx.resistance_distance(G2, weight="w", invert_weight=True)
        rd_sum = sum(rd_all[u][v] for u in G2 for v in G2 if u < v)
        assert np.isclose(
            nx.effective_graph_resistance(G2, weight="w", invert_weight=True), rd_sum
        )

    def test_effective_graph_resistance_ill_conditioned_positive_and_singular_negative(
        self,
    ):
        # Ill-conditioned positive-weighted path graph: exact EGR = 10.0 + 5e-16
        G_ill = nx.path_graph(6)
        for u, v in G_ill.edges():
            G_ill[u][v]["w"] = 1 / 3
        G_ill[0][1]["w"] = 1e-16
        assert nx.effective_graph_resistance(G_ill, weight="w") == pytest.approx(
            10.0, rel=1e-9
        )
        rd_ill = nx.resistance_distance(G_ill, weight="w")
        rd_ill_sum = sum(rd_ill[u][v] for u in G_ill for v in G_ill if u < v)
        assert rd_ill_sum == pytest.approx(10.0, rel=1e-9)

        # Connected negative-weighted graph with singular reduced Laplacian (spectrum [0, 0, 3])
        G_sing = nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 1.0}), (0, 2, {"w": -0.5})])
        rd_sing = nx.resistance_distance(G_sing, weight="w", invert_weight=False)
        rd_sing_sum = sum(rd_sing[u][v] for u in G_sing for v in G_sing if u < v)
        assert rd_sing_sum == pytest.approx(1.0)
        assert nx.effective_graph_resistance(
            G_sing, weight="w", invert_weight=False
        ) == pytest.approx(1.0)


class TestCentroid:
    """Test :func:`networkx.algorithms.distance_measures.centroid`."""

    def centroid_as_subgraph(self, g, **kwargs):
        """Return the subgraph induced on the centroid of g"""
        b = nx.centroid(g, **kwargs)
        assert isinstance(b, list)
        assert set(b) <= set(g)
        return g.subgraph(b)

    def test_must_be_connected(self):
        pytest.raises(nx.NetworkXNoPath, nx.centroid, nx.empty_graph(5))

    def test_barycenter_alias(self):
        assert nx.barycenter is nx.centroid

    def test_sp_kwarg(self):
        # Complete graph K_5. Normally it works...
        K_5 = nx.complete_graph(5)
        sp = dict(nx.shortest_path_length(K_5))
        assert nx.centroid(K_5, sp=sp) == list(K_5)

        # ...but not with the weight argument
        for u, v, data in K_5.edges.data():
            data["weight"] = 1
        pytest.raises(ValueError, nx.centroid, K_5, sp=sp, weight="weight")

        # ...and a corrupted sp can make it seem like K_5 is disconnected
        del sp[0][1]
        pytest.raises(nx.NetworkXNoPath, nx.centroid, K_5, sp=sp)

    def test_trees(self):
        """The centroid of a tree is a single vertex or an edge.

        See [West01]_, p. 78.
        """
        prng = Random(0xDEADBEEF)
        for i in range(50):
            RT = nx.random_labeled_tree(prng.randint(1, 75), seed=prng)
            b = self.centroid_as_subgraph(RT)
            if len(b) == 2:
                assert b.size() == 1
            else:
                assert len(b) == 1
                assert b.size() == 0

    def test_this_one_specific_tree(self):
        """Test the tree pictured at the bottom of [West01]_, p. 78."""
        g = nx.Graph(
            {
                "a": ["b"],
                "b": ["a", "x"],
                "x": ["b", "y"],
                "y": ["x", "z"],
                "z": ["y", 0, 1, 2, 3, 4],
                0: ["z"],
                1: ["z"],
                2: ["z"],
                3: ["z"],
                4: ["z"],
            }
        )
        b = self.centroid_as_subgraph(g, attr="barycentricity")
        assert list(b) == ["z"]
        assert not b.edges
        expected_barycentricity = {
            0: 23,
            1: 23,
            2: 23,
            3: 23,
            4: 23,
            "a": 35,
            "b": 27,
            "x": 21,
            "y": 17,
            "z": 15,
        }
        for node, barycentricity in expected_barycentricity.items():
            assert g.nodes[node]["barycentricity"] == barycentricity

        # Doubling weights should do nothing but double the barycentricities
        for edge in g.edges:
            g.edges[edge]["weight"] = 2
        b = self.centroid_as_subgraph(g, weight="weight", attr="barycentricity2")
        assert list(b) == ["z"]
        assert not b.edges
        for node, barycentricity in expected_barycentricity.items():
            assert g.nodes[node]["barycentricity2"] == barycentricity * 2

    def test_empty_graph_and_incomplete_sp(self):
        for graph_cls in (nx.Graph, nx.MultiGraph, nx.DiGraph):
            G = graph_cls()
            assert nx.centroid(G) == []
            assert nx.barycenter(G) == []
            assert nx.centroid(G, weight="weight") == []
            assert nx.centroid(G, attr="b") == []
            assert nx.centroid(G, sp={}) == []
        with pytest.raises(ValueError, match="Cannot use both sp, weight"):
            nx.centroid(nx.Graph(), sp={}, weight="weight")

        K_5 = nx.complete_graph(5)
        with pytest.raises(nx.NetworkXNoPath):
            nx.centroid(K_5, sp={})

        sp_missing_outer = dict(nx.shortest_path_length(K_5))
        del sp_missing_outer[0]
        with pytest.raises(nx.NetworkXNoPath):
            nx.centroid(K_5, sp=sp_missing_outer)

        for bad_sp in (1, []):
            with pytest.raises(nx.NetworkXError, match='Format of "sp" is invalid'):
                nx.centroid(K_5, sp=bad_sp)

    def test_centroid_invalid_inner_sp_and_no_partial_mutation(self):
        P2 = nx.path_graph(2)
        for bad_inner in ([0, 1], (0, 1), None, 42):
            with pytest.raises(nx.NetworkXError, match='Format of "sp" is invalid'):
                nx.centroid(P2, sp={0: bad_inner, 1: {0: 1, 1: 0}})

        # Incomplete sp after valid node must not partially mutate G.nodes
        P3 = nx.path_graph(3)
        sp_incomplete = {
            0: {0: 0, 1: 1, 2: 2},
            1: {1: 0, 2: 1},
            2: {0: 2, 1: 1, 2: 0},
        }
        with pytest.raises(nx.NetworkXNoPath):
            nx.centroid(P3, sp=sp_incomplete, attr="bary")
        assert all("bary" not in P3.nodes[n] for n in P3)

        # Invalid inner sp after valid node must not partially mutate G.nodes
        sp_bad_second = {
            0: {0: 0, 1: 1, 2: 2},
            1: [1, 0, 1],
            2: {0: 2, 1: 1, 2: 0},
        }
        with pytest.raises(nx.NetworkXError, match='Format of "sp" is invalid'):
            nx.centroid(P3, sp=sp_bad_second, attr="bary")
        assert all("bary" not in P3.nodes[n] for n in P3)

        # Weakly connected DiGraph must not partially mutate G.nodes on NetworkXNoPath
        DG = nx.DiGraph([(0, 1)])
        with pytest.raises(nx.NetworkXNoPath):
            nx.centroid(DG, attr="bary")
        assert all("bary" not in DG.nodes[n] for n in DG)


class TestKemenyConstant:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        sp = pytest.importorskip("scipy")

    def setup_method(self):
        G = nx.Graph()
        w12 = 2
        w13 = 3
        w23 = 4
        G.add_edge(1, 2, weight=w12)
        G.add_edge(1, 3, weight=w13)
        G.add_edge(2, 3, weight=w23)
        self.G = G

    def test_kemeny_constant_directed(self):
        G = nx.DiGraph()
        G.add_edge(1, 2)
        G.add_edge(1, 3)
        G.add_edge(2, 3)
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.kemeny_constant(G)

    def test_kemeny_constant_not_connected(self):
        self.G.add_node(5)
        with pytest.raises(nx.NetworkXError):
            nx.kemeny_constant(self.G)

    def test_kemeny_constant_no_nodes(self):
        G = nx.Graph()
        with pytest.raises(nx.NetworkXError):
            nx.kemeny_constant(G)

    def test_kemeny_constant_negative_weight(self):
        G = nx.Graph()
        w12 = 2
        w13 = 3
        w23 = -10
        G.add_edge(1, 2, weight=w12)
        G.add_edge(1, 3, weight=w13)
        G.add_edge(2, 3, weight=w23)
        with pytest.raises(nx.NetworkXError):
            nx.kemeny_constant(G, weight="weight")

    def test_kemeny_constant(self):
        K = nx.kemeny_constant(self.G, weight="weight")
        w12 = 2
        w13 = 3
        w23 = 4
        test_data = (
            3
            / 2
            * (w12 + w13)
            * (w12 + w23)
            * (w13 + w23)
            / (
                w12**2 * (w13 + w23)
                + w13**2 * (w12 + w23)
                + w23**2 * (w12 + w13)
                + 3 * w12 * w13 * w23
            )
        )
        assert np.isclose(K, test_data)

    def test_kemeny_constant_no_weight(self):
        K = nx.kemeny_constant(self.G)
        assert np.isclose(K, 4 / 3)

    def test_kemeny_constant_multigraph(self):
        G = nx.MultiGraph()
        w12_1 = 2
        w12_2 = 1
        w13 = 3
        w23 = 4
        G.add_edge(1, 2, weight=w12_1)
        G.add_edge(1, 2, weight=w12_2)
        G.add_edge(1, 3, weight=w13)
        G.add_edge(2, 3, weight=w23)
        K = nx.kemeny_constant(G, weight="weight")
        w12 = w12_1 + w12_2
        test_data = (
            3
            / 2
            * (w12 + w13)
            * (w12 + w23)
            * (w13 + w23)
            / (
                w12**2 * (w13 + w23)
                + w13**2 * (w12 + w23)
                + w23**2 * (w12 + w13)
                + 3 * w12 * w13 * w23
            )
        )
        assert np.isclose(K, test_data)

    def test_kemeny_constant_weight0(self):
        G = nx.Graph()
        w12 = 0
        w13 = 3
        w23 = 4
        G.add_edge(1, 2, weight=w12)
        G.add_edge(1, 3, weight=w13)
        G.add_edge(2, 3, weight=w23)
        K = nx.kemeny_constant(G, weight="weight")
        test_data = (
            3
            / 2
            * (w12 + w13)
            * (w12 + w23)
            * (w13 + w23)
            / (
                w12**2 * (w13 + w23)
                + w13**2 * (w12 + w23)
                + w23**2 * (w12 + w13)
                + 3 * w12 * w13 * w23
            )
        )
        assert np.isclose(K, test_data)

    def test_kemeny_constant_selfloop(self):
        G = nx.Graph()
        w11 = 1
        w12 = 2
        w13 = 3
        w23 = 4
        G.add_edge(1, 1, weight=w11)
        G.add_edge(1, 2, weight=w12)
        G.add_edge(1, 3, weight=w13)
        G.add_edge(2, 3, weight=w23)
        K = nx.kemeny_constant(G, weight="weight")
        test_data = (
            (2 * w11 + 3 * w12 + 3 * w13)
            * (w12 + w23)
            * (w13 + w23)
            / (
                (w12 * w13 + w12 * w23 + w13 * w23)
                * (w11 + 2 * w12 + 2 * w13 + 2 * w23)
            )
        )
        assert np.isclose(K, test_data)

    def test_kemeny_constant_complete_bipartite_graph(self):
        # Theorem 1 in https://www.sciencedirect.com/science/article/pii/S0166218X20302912
        n1 = 5
        n2 = 4
        G = nx.complete_bipartite_graph(n1, n2)
        K = nx.kemeny_constant(G)
        assert np.isclose(K, n1 + n2 - 3 / 2)

    def test_kemeny_constant_path_graph(self):
        # Theorem 2 in https://www.sciencedirect.com/science/article/pii/S0166218X20302912
        n = 10
        G = nx.path_graph(n)
        K = nx.kemeny_constant(G)
        assert np.isclose(K, n**2 / 3 - 2 * n / 3 + 1 / 2)

    def test_kemeny_constant_zero_disconnect_and_nonfinite(self):
        # Zero-weight disconnecting edges
        for G in (
            nx.Graph([(0, 1, {"w": 0.0})]),
            nx.Graph([(0, 1, {"w": 1.0}), (1, 2, {"w": 0.0}), (2, 3, {"w": 1.0})]),
            nx.Graph([(0, 0, {"w": 1.0}), (0, 1, {"w": 0.0}), (1, 1, {"w": 1.0})]),
        ):
            with pytest.raises(nx.NetworkXError, match="connected"):
                nx.kemeny_constant(G, weight="w")

        # Non-finite weights
        for bad_w in (float("inf"), float("nan")):
            G = nx.Graph([(0, 1, {"w": bad_w}), (1, 2, {"w": 1.0})])
            with pytest.raises(nx.NetworkXError, match="finite"):
                nx.kemeny_constant(G, weight="w")

        G_ninf = nx.Graph([(0, 1, {"w": float("-inf")}), (1, 2, {"w": 1.0})])
        with pytest.raises(nx.NetworkXError):
            nx.kemeny_constant(G_ninf, weight="w")

        # Single-node graphs still return 0.0
        assert nx.kemeny_constant(nx.empty_graph(1)) == 0.0
        assert nx.kemeny_constant(nx.Graph([(0, 0, {"w": 2.0})]), weight="w") == 0.0

    def test_kemeny_constant_wraparound_and_large_weight_overflow(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Narrow integer MultiGraph wraparound must not occur
            for narrow_w, expected_sum in (
                (np.uint8(128), 256.0),
                (np.int8(100), 200.0),
            ):
                MG = nx.MultiGraph(
                    [
                        (0, 1, {"w": narrow_w}),
                        (0, 1, {"w": narrow_w}),
                        (1, 2, {"w": np.uint8(1)}),
                    ]
                )
                ref = nx.Graph([(0, 1, {"w": expected_sum}), (1, 2, {"w": 1.0})])
                assert np.isclose(
                    nx.kemeny_constant(MG, weight="w"),
                    nx.kemeny_constant(ref, weight="w"),
                )

            # Extreme positive weights must not overflow row sums
            for large_w in (1e308, np.float32(3e38)):
                G_big = nx.Graph([(0, 1, {"w": large_w}), (1, 2, {"w": large_w})])
                assert nx.kemeny_constant(G_big, weight="w") == pytest.approx(1.5)

            # Tiny positive weights below 1 / float_max (~5.56e-309) must not
            # overflow sparse division A / max_w
            for tiny_w in (1e-320, 5e-309):
                G_tiny = nx.Graph([(0, 1, {"w": tiny_w}), (1, 2, {"w": tiny_w})])
                assert nx.kemeny_constant(G_tiny, weight="w") == pytest.approx(
                    1.5, rel=1e-12, abs=0
                )

    def test_kemeny_constant_mixed_extreme_scales_and_invalid_weights(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Mixed extreme scales must preserve local transition ratios via
            # per-node binary-exponent scaling (exact limit is 4.5, not 2.5)
            for big_w, small_w in (
                (1e200, 1e-200),
                (1e308, 1e-20),
                (1e308, 5e-324),
            ):
                G_mix = nx.Graph(
                    [
                        (0, 1, {"w": big_w}),
                        (1, 2, {"w": small_w}),
                        (2, 3, {"w": small_w}),
                    ]
                )
                assert nx.kemeny_constant(G_mix, weight="w") == pytest.approx(
                    4.5, rel=1e-12, abs=0
                )

            # Uniform extreme float64 limits (1e308 and 5e-324) on P3 -> 1.5
            for w in (1e308, 5e-324):
                G_unif = nx.Graph([(0, 1, {"w": w}), (1, 2, {"w": w})])
                assert nx.kemeny_constant(G_unif, weight="w") == pytest.approx(
                    1.5, rel=1e-12, abs=0
                )

            # Decimal("sNaN"), Decimal("NaN"), and None must raise NetworkXError
            for bad_w in (Decimal("sNaN"), Decimal("NaN"), None):
                for graph_cls in (nx.Graph, nx.MultiGraph):
                    G_bad = graph_cls([(0, 1, {"w": bad_w}), (1, 2, {"w": 1.0})])
                    with pytest.raises(nx.NetworkXError, match="finite"):
                        nx.kemeny_constant(G_bad, weight="w")

    def test_kemeny_constant_weak_bridges_and_dominant_selfloops(self):
        def exact_kemeny_fraction(G, weight="w"):
            """Exact rational Kemeny constant via Gaussian elimination on L."""
            nodes = list(G)
            n = len(nodes)
            idx = {u: i for i, u in enumerate(nodes)}
            A = [[Fraction(0) for _ in range(n)] for _ in range(n)]
            for u, v, data in G.edges(data=True):
                w = Fraction(1) if weight is None else Fraction(data.get(weight, 1))
                i, j = idx[u], idx[v]
                A[i][j] += w
                if i != j:
                    A[j][i] += w
            deg = [sum(row) for row in A]
            vol = sum(deg)
            # Ground last vertex (index n-1) and invert reduced Laplacian L_red
            m = n - 1
            L_red = [[Fraction(0) for _ in range(m)] for _ in range(m)]
            for i in range(m):
                L_red[i][i] = deg[i] - A[i][i]
                for j in range(m):
                    if i != j:
                        L_red[i][j] = -A[i][j]
            # Augmented matrix [L_red | I]
            aug = [
                L_red[i][:] + [Fraction(1 if i == j else 0) for j in range(m)]
                for i in range(m)
            ]
            for col in range(m):
                piv = next(r for r in range(col, m) if aug[r][col] != 0)
                aug[col], aug[piv] = aug[piv], aug[col]
                scale = aug[col][col]
                aug[col] = [x / scale for x in aug[col]]
                for r in range(m):
                    if r != col and aug[r][col] != 0:
                        factor = aug[r][col]
                        aug[r] = [
                            aug[r][c] - factor * aug[col][c] for c in range(2 * m)
                        ]
            G_inv = [row[m:] for row in aug]
            # K = (1 / (2V)) * sum_{i,j} d_i d_j R(i,j)
            total = Fraction(0)
            for i in range(n):
                for j in range(i + 1, n):
                    gii = G_inv[i][i] if i < m else Fraction(0)
                    gjj = G_inv[j][j] if j < m else Fraction(0)
                    gij = G_inv[i][j] if (i < m and j < m) else Fraction(0)
                    r_ij = gii + gjj - 2 * gij
                    total += deg[i] * deg[j] * r_ij
            return float(total / vol)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Dominant self-loops with tiny bridge
            for eps in (1e-14, 1e-15, 1e-16, 1e-50, 1e-100):
                G_sl = nx.Graph(
                    [(0, 0, {"w": 1.0}), (1, 1, {"w": 1.0}), (0, 1, {"w": eps})]
                )
                expected = (1.0 + eps) / (2.0 * eps)
                assert nx.kemeny_constant(G_sl, weight="w") == pytest.approx(
                    expected, rel=1e-12, abs=0
                )

                G_asym = nx.Graph(
                    [(0, 0, {"w": 2.0}), (1, 1, {"w": 5.0}), (0, 1, {"w": eps})]
                )
                expected_asym = (2.0 + eps) * (5.0 + eps) / (eps * (7.0 + 2.0 * eps))
                assert nx.kemeny_constant(G_asym, weight="w") == pytest.approx(
                    expected_asym, rel=1e-12, abs=0
                )

            # Weak-bridge barbell graphs (exact rational oracle)
            for eps in (1e-14, 1e-15, 1e-16, 1e-50, 1e-100):
                Gb = nx.barbell_graph(3, 0)
                for u, v in Gb.edges():
                    Gb[u][v]["w"] = 1.0
                Gb[2][3]["w"] = eps
                expected_b = exact_kemeny_fraction(Gb, weight="w")
                assert nx.kemeny_constant(Gb, weight="w") == pytest.approx(
                    expected_b, rel=1e-12, abs=0
                )

            # MultiGraph with parallel edges, parallel self-loops, and weak bridge
            MG = nx.MultiGraph(
                [
                    (0, 0, {"w": 1.0}),
                    (0, 0, {"w": 2.0}),
                    (0, 1, {"w": 0.5}),
                    (0, 1, {"w": 1.5}),
                    (1, 2, {"w": 1e-20}),
                    (1, 2, {"w": 3e-20}),
                    (2, 3, {"w": 2.0}),
                    (3, 3, {"w": 4.0}),
                ]
            )
            assert nx.kemeny_constant(MG, weight="w") == pytest.approx(
                exact_kemeny_fraction(MG, weight="w"), rel=1e-12, abs=0
            )

            # Extreme mixed scales inside fallback where pi_4 underflows float64
            G_ext = nx.Graph(
                [
                    (0, 1, {"w": 1e200}),
                    (1, 2, {"w": 1e190}),
                    (2, 3, {"w": 1e200}),
                    (3, 4, {"w": 1e-200}),
                ]
            )
            assert nx.kemeny_constant(G_ext, weight="w") == pytest.approx(
                exact_kemeny_fraction(G_ext, weight="w"), rel=1e-12, abs=0
            )

            # Subnormal edges with tiny dominant self-loops (0 RuntimeWarning)
            G_sub = nx.Graph(
                [(0, 0, {"w": 1e-308}), (1, 1, {"w": 1e-308}), (0, 1, {"w": 1e-323})]
            )
            assert nx.kemeny_constant(G_sub, weight="w") == pytest.approx(
                1e-308 / (2.0 * 1e-323), rel=1e-12, abs=0
            )

            # Legitimate overflow to +inf with 0 RuntimeWarning
            G_over = nx.Graph(
                [(0, 0, {"w": 1e308}), (1, 1, {"w": 1e308}), (0, 1, {"w": 1e-16})]
            )
            assert math.isinf(nx.kemeny_constant(G_over, weight="w"))

            # Unweighted path graph entering fallback (1 - cos(pi/200) < 1e-4 for n=250)
            n = 250
            assert nx.kemeny_constant(nx.path_graph(n)) == pytest.approx(
                n**2 / 3 - 2 * n / 3 + 0.5, rel=1e-11, abs=0
            )
