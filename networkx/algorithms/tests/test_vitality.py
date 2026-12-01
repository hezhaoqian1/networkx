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
