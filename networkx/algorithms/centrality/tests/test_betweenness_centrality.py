import math
from collections import namedtuple
from decimal import Decimal
from enum import Enum

import pytest

import networkx as nx
from networkx.algorithms.centrality.betweenness import _has_node_edge_collision


def weighted_G():
    G = nx.Graph()
    G.add_edge(0, 1, weight=3)
    G.add_edge(0, 2, weight=2)
    G.add_edge(0, 3, weight=6)
    G.add_edge(0, 4, weight=4)
    G.add_edge(1, 3, weight=5)
    G.add_edge(1, 5, weight=5)
    G.add_edge(2, 4, weight=1)
    G.add_edge(3, 4, weight=2)
    G.add_edge(3, 5, weight=1)
    G.add_edge(4, 5, weight=4)
    return G


class TestBetweennessCentrality:
    def test_K5(self):
        """Betweenness centrality: K5"""
        G = nx.complete_graph(5)
        b = nx.betweenness_centrality(G, weight=None, normalized=False)
        b_answer = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_K5_endpoints(self):
        """Betweenness centrality: K5 endpoints"""
        G = nx.complete_graph(5)
        b = nx.betweenness_centrality(G, weight=None, normalized=False, endpoints=True)
        b_answer = {0: 4.0, 1: 4.0, 2: 4.0, 3: 4.0, 4: 4.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        # normalized = True case
        b = nx.betweenness_centrality(G, weight=None, normalized=True, endpoints=True)
        b_answer = {0: 0.4, 1: 0.4, 2: 0.4, 3: 0.4, 4: 0.4}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P3_normalized(self):
        """Betweenness centrality: P3 normalized"""
        G = nx.path_graph(3)
        b = nx.betweenness_centrality(G, weight=None, normalized=True)
        b_answer = {0: 0.0, 1: 1.0, 2: 0.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P3(self):
        """Betweenness centrality: P3"""
        G = nx.path_graph(3)
        b_answer = {0: 0.0, 1: 1.0, 2: 0.0}
        b = nx.betweenness_centrality(G, weight=None, normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_sample_from_P3(self):
        """Betweenness centrality: P3 sample"""
        G = nx.path_graph(3)
        b_answer = {0: 0.0, 1: 1.0, 2: 0.0}
        b = nx.betweenness_centrality(G, k=3, weight=None, normalized=False, seed=1)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        b = nx.betweenness_centrality(G, k=2, weight=None, normalized=False, seed=1)
        # python versions give different results with same seed
        b_approx1 = {0: 0.0, 1: 1.0, 2: 0.0}
        b_approx2 = {0: 0.0, 1: 0.5, 2: 0.0}
        for n in sorted(G):
            assert b[n] in (b_approx1[n], b_approx2[n])

    def test_P3_endpoints(self):
        """Betweenness centrality: P3 endpoints"""
        G = nx.path_graph(3)
        b_answer = {0: 2.0, 1: 3.0, 2: 2.0}
        b = nx.betweenness_centrality(G, weight=None, normalized=False, endpoints=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        # normalized = True case
        b_answer = {0: 2 / 3, 1: 1.0, 2: 2 / 3}
        b = nx.betweenness_centrality(G, weight=None, normalized=True, endpoints=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_krackhardt_kite_graph(self):
        """Betweenness centrality: Krackhardt kite graph"""
        G = nx.krackhardt_kite_graph()
        b_answer = {
            0: 1.667,
            1: 1.667,
            2: 0.000,
            3: 7.333,
            4: 0.000,
            5: 16.667,
            6: 16.667,
            7: 28.000,
            8: 16.000,
            9: 0.000,
        }
        for b in b_answer:
            b_answer[b] /= 2
        b = nx.betweenness_centrality(G, weight=None, normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_krackhardt_kite_graph_normalized(self):
        """Betweenness centrality: Krackhardt kite graph normalized"""
        G = nx.krackhardt_kite_graph()
        b_answer = {
            0: 0.023,
            1: 0.023,
            2: 0.000,
            3: 0.102,
            4: 0.000,
            5: 0.231,
            6: 0.231,
            7: 0.389,
            8: 0.222,
            9: 0.000,
        }
        b = nx.betweenness_centrality(G, weight=None, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_florentine_families_graph(self):
        """Betweenness centrality: Florentine families graph"""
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

        b = nx.betweenness_centrality(G, weight=None, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_les_miserables_graph(self):
        """Betweenness centrality: Les Miserables graph"""
        G = nx.les_miserables_graph()
        b_answer = {
            "Napoleon": 0.000,
            "Myriel": 0.177,
            "MlleBaptistine": 0.000,
            "MmeMagloire": 0.000,
            "CountessDeLo": 0.000,
            "Geborand": 0.000,
            "Champtercier": 0.000,
            "Cravatte": 0.000,
            "Count": 0.000,
            "OldMan": 0.000,
            "Valjean": 0.570,
            "Labarre": 0.000,
            "Marguerite": 0.000,
            "MmeDeR": 0.000,
            "Isabeau": 0.000,
            "Gervais": 0.000,
            "Listolier": 0.000,
            "Tholomyes": 0.041,
            "Fameuil": 0.000,
            "Blacheville": 0.000,
            "Favourite": 0.000,
            "Dahlia": 0.000,
            "Zephine": 0.000,
            "Fantine": 0.130,
            "MmeThenardier": 0.029,
            "Thenardier": 0.075,
            "Cosette": 0.024,
            "Javert": 0.054,
            "Fauchelevent": 0.026,
            "Bamatabois": 0.008,
            "Perpetue": 0.000,
            "Simplice": 0.009,
            "Scaufflaire": 0.000,
            "Woman1": 0.000,
            "Judge": 0.000,
            "Champmathieu": 0.000,
            "Brevet": 0.000,
            "Chenildieu": 0.000,
            "Cochepaille": 0.000,
            "Pontmercy": 0.007,
            "Boulatruelle": 0.000,
            "Eponine": 0.011,
            "Anzelma": 0.000,
            "Woman2": 0.000,
            "MotherInnocent": 0.000,
            "Gribier": 0.000,
            "MmeBurgon": 0.026,
            "Jondrette": 0.000,
            "Gavroche": 0.165,
            "Gillenormand": 0.020,
            "Magnon": 0.000,
            "MlleGillenormand": 0.048,
            "MmePontmercy": 0.000,
            "MlleVaubois": 0.000,
            "LtGillenormand": 0.000,
            "Marius": 0.132,
            "BaronessT": 0.000,
            "Mabeuf": 0.028,
            "Enjolras": 0.043,
            "Combeferre": 0.001,
            "Prouvaire": 0.000,
            "Feuilly": 0.001,
            "Courfeyrac": 0.005,
            "Bahorel": 0.002,
            "Bossuet": 0.031,
            "Joly": 0.002,
            "Grantaire": 0.000,
            "MotherPlutarch": 0.000,
            "Gueulemer": 0.005,
            "Babet": 0.005,
            "Claquesous": 0.005,
            "Montparnasse": 0.004,
            "Toussaint": 0.000,
            "Child1": 0.000,
            "Child2": 0.000,
            "Brujon": 0.000,
            "MmeHucheloup": 0.000,
        }

        b = nx.betweenness_centrality(G, weight=None, normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_ladder_graph(self):
        """Betweenness centrality: Ladder graph"""
        G = nx.Graph()  # ladder_graph(3)
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (4, 5), (3, 5)])
        b_answer = {0: 1.667, 1: 1.667, 2: 6.667, 3: 6.667, 4: 1.667, 5: 1.667}
        for b in b_answer:
            b_answer[b] /= 2
        b = nx.betweenness_centrality(G, weight=None, normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_disconnected_path(self):
        """Betweenness centrality: disconnected path"""
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2])
        nx.add_path(G, [3, 4, 5, 6])
        b_answer = {0: 0, 1: 1, 2: 0, 3: 0, 4: 2, 5: 2, 6: 0}
        b = nx.betweenness_centrality(G, weight=None, normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_disconnected_path_endpoints(self):
        """Betweenness centrality: disconnected path endpoints"""
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2])
        nx.add_path(G, [3, 4, 5, 6])
        b_answer = {0: 2, 1: 3, 2: 2, 3: 3, 4: 5, 5: 5, 6: 3}
        b = nx.betweenness_centrality(G, weight=None, normalized=False, endpoints=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)
        # normalized = True case
        b = nx.betweenness_centrality(G, weight=None, normalized=True, endpoints=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n] / 21, abs=1e-7)

    def test_directed_path(self):
        """Betweenness centrality: directed path"""
        G = nx.DiGraph()
        nx.add_path(G, [0, 1, 2])
        b = nx.betweenness_centrality(G, weight=None, normalized=False)
        b_answer = {0: 0.0, 1: 1.0, 2: 0.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_directed_path_normalized(self):
        """Betweenness centrality: directed path normalized"""
        G = nx.DiGraph()
        nx.add_path(G, [0, 1, 2])
        b = nx.betweenness_centrality(G, weight=None, normalized=True)
        b_answer = {0: 0.0, 1: 0.5, 2: 0.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    @pytest.mark.parametrize(
        ("normalized", "endpoints", "is_directed", "k", "expected"),
        [
            (True, True, True, None, {0: 1.0, 1: 0.4, 2: 0.4, 3: 0.4, 4: 0.4}),
            (True, True, True, 1, {0: 1.0, 1: 1.0, 2: 0.25, 3: 0.25, 4: 0.25}),
            (True, True, False, None, {0: 1.0, 1: 0.4, 2: 0.4, 3: 0.4, 4: 0.4}),
            (True, True, False, 1, {0: 1.0, 1: 1.0, 2: 0.25, 3: 0.25, 4: 0.25}),
            (True, False, True, None, {0: 1.0, 1: 0, 2: 0.0, 3: 0.0, 4: 0.0}),
            (True, False, True, 1, {0: 1.0, 1: math.nan, 2: 0.0, 3: 0.0, 4: 0.0}),
            (True, False, False, None, {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}),
            (True, False, False, 1, {0: 1.0, 1: math.nan, 2: 0.0, 3: 0.0, 4: 0.0}),
            (False, True, True, None, {0: 20.0, 1: 8.0, 2: 8.0, 3: 8.0, 4: 8.0}),
            (False, True, True, 1, {0: 20.0, 1: 20.0, 2: 5.0, 3: 5.0, 4: 5.0}),
            (False, True, False, None, {0: 10.0, 1: 4.0, 2: 4.0, 3: 4.0, 4: 4.0}),
            (False, True, False, 1, {0: 10.0, 1: 10.0, 2: 2.5, 3: 2.5, 4: 2.5}),
            (False, False, True, None, {0: 12.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}),
            (False, False, True, 1, {0: 12.0, 1: math.nan, 2: 0.0, 3: 0.0, 4: 0.0}),
            (False, False, False, None, {0: 6.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}),
            (False, False, False, 1, {0: 6.0, 1: math.nan, 2: 0.0, 3: 0.0, 4: 0.0}),
        ],
    )
    def test_scale_with_k_on_star_graph(
        self, normalized, endpoints, is_directed, k, expected
    ):
        # seed=1 selects node 1 as the initial node when using k=1.
        # Recall node 0 is the center of the star graph.
        G = nx.star_graph(4)
        if is_directed:
            G = G.to_directed()
        b = nx.betweenness_centrality(
            G, k=k, seed=1, endpoints=endpoints, normalized=normalized
        )
        assert b == pytest.approx(expected, nan_ok=True)

    @pytest.mark.parametrize(
        ("normalized", "endpoints", "is_directed", "k", "expected"),
        [
            (
                *(True, True, True, None),  # Use *() splatting for better autoformat
                {0: 14 / 20, 1: 14 / 20, 2: 14 / 20, 3: 14 / 20, 4: 14 / 20},
            ),
            (
                *(True, True, True, 3),
                {0: 9 / 12, 1: 11 / 12, 2: 9 / 12, 3: 6 / 12, 4: 7 / 12},
            ),
            (
                *(True, True, False, None),
                {0: 10 / 20, 1: 10 / 20, 2: 10 / 20, 3: 10 / 20, 4: 10 / 20},
            ),
            (
                *(True, True, False, 3),
                {0: 8 / 12, 1: 7 / 12, 2: 4 / 12, 3: 4 / 12, 4: 7 / 12},
            ),
            (
                *(True, False, True, None),
                {0: 6 / 12, 1: 6 / 12, 2: 6 / 12, 3: 6 / 12, 4: 6 / 12},
            ),
            (
                *(True, False, True, 3),
                # Use 6 instead of 9 for denominator for source nodes 0, 1, and 4
                {0: 3 / 6, 1: 5 / 6, 2: 6 / 9, 3: 3 / 9, 4: 1 / 6},
            ),
            (
                *(True, False, False, None),
                {0: 2 / 12, 1: 2 / 12, 2: 2 / 12, 3: 2 / 12, 4: 2 / 12},
            ),
            (
                *(True, False, False, 3),
                # Use 6 instead of 9 for denominator for source nodes 0, 1, and 4
                {0: 2 / 6, 1: 1 / 6, 2: 1 / 9, 3: 1 / 9, 4: 1 / 6},
            ),
            (False, True, True, None, {0: 14, 1: 14, 2: 14, 3: 14, 4: 14}),
            (
                *(False, True, True, 3),
                {0: 9 * 5 / 3, 1: 11 * 5 / 3, 2: 9 * 5 / 3, 3: 6 * 5 / 3, 4: 7 * 5 / 3},
            ),
            (False, True, False, None, {0: 5, 1: 5, 2: 5, 3: 5, 4: 5}),
            (
                *(False, True, False, 3),
                {0: 8 * 5 / 6, 1: 7 * 5 / 6, 2: 4 * 5 / 6, 3: 4 * 5 / 6, 4: 7 * 5 / 6},
            ),
            (False, False, True, None, {0: 6, 1: 6, 2: 6, 3: 6, 4: 6}),
            (
                *(False, False, True, 3),
                # Use 2 instead of 3 for denominator for source nodes 0, 1, and 4
                {0: 3 * 4 / 2, 1: 5 * 4 / 2, 2: 6 * 4 / 3, 3: 3 * 4 / 3, 4: 1 * 4 / 2},
            ),
            (False, False, False, None, {0: 1, 1: 1, 2: 1, 3: 1, 4: 1}),
            (
                *(False, False, False, 3),
                # Use 4 instead of 6 for denominator for source nodes 0, 1, and 4
                {0: 2 * 4 / 4, 1: 1 * 4 / 4, 2: 1 * 4 / 6, 3: 1 * 4 / 6, 4: 1 * 4 / 4},
            ),
        ],
    )
    def test_scale_with_k_on_cycle_graph(
        self, normalized, endpoints, is_directed, k, expected
    ):
        # seed=1 selects nodes 0, 1, and 4 as the initial nodes when using k=3.
        G = nx.cycle_graph(5, create_using=nx.DiGraph if is_directed else nx.Graph)
        b = nx.betweenness_centrality(
            G, k=k, seed=1, endpoints=endpoints, normalized=normalized
        )
        assert b == pytest.approx(expected)

    def test_k_out_of_bounds_raises(self):
        G = nx.cycle_graph(4)
        with pytest.raises(ValueError, match="larger"):
            nx.betweenness_centrality(G, k=5)
        with pytest.raises(ValueError, match="negative"):
            nx.betweenness_centrality(G, k=-1)
        with pytest.raises(ZeroDivisionError):
            nx.betweenness_centrality(G, k=0)
        with pytest.raises(ZeroDivisionError):
            nx.betweenness_centrality(G, k=0, normalized=False)
        # Test edge case: use full population when k == len(G)
        # Should we warn or raise instead?
        b1 = nx.betweenness_centrality(G, k=4, endpoints=False)
        b2 = nx.betweenness_centrality(G, endpoints=False)
        assert b1 == b2


class TestWeightedBetweennessCentrality:
    def test_K5(self):
        """Weighted betweenness centrality: K5"""
        G = nx.complete_graph(5)
        b = nx.betweenness_centrality(G, weight="weight", normalized=False)
        b_answer = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P3_normalized(self):
        """Weighted betweenness centrality: P3 normalized"""
        G = nx.path_graph(3)
        b = nx.betweenness_centrality(G, weight="weight", normalized=True)
        b_answer = {0: 0.0, 1: 1.0, 2: 0.0}
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P3(self):
        """Weighted betweenness centrality: P3"""
        G = nx.path_graph(3)
        b_answer = {0: 0.0, 1: 1.0, 2: 0.0}
        b = nx.betweenness_centrality(G, weight="weight", normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_krackhardt_kite_graph(self):
        """Weighted betweenness centrality: Krackhardt kite graph"""
        G = nx.krackhardt_kite_graph()
        b_answer = {
            0: 1.667,
            1: 1.667,
            2: 0.000,
            3: 7.333,
            4: 0.000,
            5: 16.667,
            6: 16.667,
            7: 28.000,
            8: 16.000,
            9: 0.000,
        }
        for b in b_answer:
            b_answer[b] /= 2

        b = nx.betweenness_centrality(G, weight="weight", normalized=False)

        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_krackhardt_kite_graph_normalized(self):
        """Weighted betweenness centrality:
        Krackhardt kite graph normalized
        """
        G = nx.krackhardt_kite_graph()
        b_answer = {
            0: 0.023,
            1: 0.023,
            2: 0.000,
            3: 0.102,
            4: 0.000,
            5: 0.231,
            6: 0.231,
            7: 0.389,
            8: 0.222,
            9: 0.000,
        }
        b = nx.betweenness_centrality(G, weight="weight", normalized=True)

        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_florentine_families_graph(self):
        """Weighted betweenness centrality:
        Florentine families graph"""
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

        b = nx.betweenness_centrality(G, weight="weight", normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_les_miserables_graph(self):
        """Weighted betweenness centrality: Les Miserables graph"""
        G = nx.les_miserables_graph()
        b_answer = {
            "Napoleon": 0.000,
            "Myriel": 0.177,
            "MlleBaptistine": 0.000,
            "MmeMagloire": 0.000,
            "CountessDeLo": 0.000,
            "Geborand": 0.000,
            "Champtercier": 0.000,
            "Cravatte": 0.000,
            "Count": 0.000,
            "OldMan": 0.000,
            "Valjean": 0.454,
            "Labarre": 0.000,
            "Marguerite": 0.009,
            "MmeDeR": 0.000,
            "Isabeau": 0.000,
            "Gervais": 0.000,
            "Listolier": 0.000,
            "Tholomyes": 0.066,
            "Fameuil": 0.000,
            "Blacheville": 0.000,
            "Favourite": 0.000,
            "Dahlia": 0.000,
            "Zephine": 0.000,
            "Fantine": 0.114,
            "MmeThenardier": 0.046,
            "Thenardier": 0.129,
            "Cosette": 0.075,
            "Javert": 0.193,
            "Fauchelevent": 0.026,
            "Bamatabois": 0.080,
            "Perpetue": 0.000,
            "Simplice": 0.001,
            "Scaufflaire": 0.000,
            "Woman1": 0.000,
            "Judge": 0.000,
            "Champmathieu": 0.000,
            "Brevet": 0.000,
            "Chenildieu": 0.000,
            "Cochepaille": 0.000,
            "Pontmercy": 0.023,
            "Boulatruelle": 0.000,
            "Eponine": 0.023,
            "Anzelma": 0.000,
            "Woman2": 0.000,
            "MotherInnocent": 0.000,
            "Gribier": 0.000,
            "MmeBurgon": 0.026,
            "Jondrette": 0.000,
            "Gavroche": 0.285,
            "Gillenormand": 0.024,
            "Magnon": 0.005,
            "MlleGillenormand": 0.036,
            "MmePontmercy": 0.005,
            "MlleVaubois": 0.000,
            "LtGillenormand": 0.015,
            "Marius": 0.072,
            "BaronessT": 0.004,
            "Mabeuf": 0.089,
            "Enjolras": 0.003,
            "Combeferre": 0.000,
            "Prouvaire": 0.000,
            "Feuilly": 0.004,
            "Courfeyrac": 0.001,
            "Bahorel": 0.007,
            "Bossuet": 0.028,
            "Joly": 0.000,
            "Grantaire": 0.036,
            "MotherPlutarch": 0.000,
            "Gueulemer": 0.025,
            "Babet": 0.015,
            "Claquesous": 0.042,
            "Montparnasse": 0.050,
            "Toussaint": 0.011,
            "Child1": 0.000,
            "Child2": 0.000,
            "Brujon": 0.002,
            "MmeHucheloup": 0.034,
        }

        b = nx.betweenness_centrality(G, weight="weight", normalized=True)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_ladder_graph(self):
        """Weighted betweenness centrality: Ladder graph"""
        G = nx.Graph()  # ladder_graph(3)
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (4, 5), (3, 5)])
        b_answer = {0: 1.667, 1: 1.667, 2: 6.667, 3: 6.667, 4: 1.667, 5: 1.667}
        for b in b_answer:
            b_answer[b] /= 2
        b = nx.betweenness_centrality(G, weight="weight", normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-3)

    def test_G(self):
        """Weighted betweenness centrality: G"""
        G = weighted_G()
        b_answer = {0: 2.0, 1: 0.0, 2: 4.0, 3: 3.0, 4: 4.0, 5: 0.0}
        b = nx.betweenness_centrality(G, weight="weight", normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_G2(self):
        """Weighted betweenness centrality: G2"""
        G = nx.DiGraph()
        G.add_weighted_edges_from(
            [
                ("s", "u", 10),
                ("s", "x", 5),
                ("u", "v", 1),
                ("u", "x", 2),
                ("v", "y", 1),
                ("x", "u", 3),
                ("x", "v", 5),
                ("x", "y", 2),
                ("y", "s", 7),
                ("y", "v", 6),
            ]
        )

        b_answer = {"y": 5.0, "x": 5.0, "s": 4.0, "u": 2.0, "v": 2.0}

        b = nx.betweenness_centrality(G, weight="weight", normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_G3(self):
        """Weighted betweenness centrality: G3"""
        G = nx.MultiGraph(weighted_G())
        es = list(G.edges(data=True))[::2]  # duplicate every other edge
        G.add_edges_from(es)
        b_answer = {0: 2.0, 1: 0.0, 2: 4.0, 3: 3.0, 4: 4.0, 5: 0.0}
        b = nx.betweenness_centrality(G, weight="weight", normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_G4(self):
        """Weighted betweenness centrality: G4"""
        G = nx.MultiDiGraph()
        G.add_weighted_edges_from(
            [
                ("s", "u", 10),
                ("s", "x", 5),
                ("s", "x", 6),
                ("u", "v", 1),
                ("u", "x", 2),
                ("v", "y", 1),
                ("v", "y", 1),
                ("x", "u", 3),
                ("x", "v", 5),
                ("x", "y", 2),
                ("x", "y", 3),
                ("y", "s", 7),
                ("y", "v", 6),
                ("y", "v", 6),
            ]
        )

        b_answer = {"y": 5.0, "x": 5.0, "s": 4.0, "u": 2.0, "v": 2.0}

        b = nx.betweenness_centrality(G, weight="weight", normalized=False)
        for n in sorted(G):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)


class TestEdgeBetweennessCentrality:
    def test_K5(self):
        """Edge betweenness centrality: K5"""
        G = nx.complete_graph(5)
        b = nx.edge_betweenness_centrality(G, weight=None, normalized=False)
        b_answer = dict.fromkeys(G.edges(), 1)
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_normalized_K5(self):
        """Edge betweenness centrality: K5"""
        G = nx.complete_graph(5)
        b = nx.edge_betweenness_centrality(G, weight=None, normalized=True)
        b_answer = dict.fromkeys(G.edges(), 1 / 10)
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_C4(self):
        """Edge betweenness centrality: C4"""
        G = nx.cycle_graph(4)
        b = nx.edge_betweenness_centrality(G, weight=None, normalized=True)
        b_answer = {(0, 1): 2, (0, 3): 2, (1, 2): 2, (2, 3): 2}
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n] / 6, abs=1e-7)

    def test_P4(self):
        """Edge betweenness centrality: P4"""
        G = nx.path_graph(4)
        b = nx.edge_betweenness_centrality(G, weight=None, normalized=False)
        b_answer = {(0, 1): 3, (1, 2): 4, (2, 3): 3}
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_normalized_P4(self):
        """Edge betweenness centrality: P4"""
        G = nx.path_graph(4)
        b = nx.edge_betweenness_centrality(G, weight=None, normalized=True)
        b_answer = {(0, 1): 3, (1, 2): 4, (2, 3): 3}
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n] / 6, abs=1e-7)

    def test_balanced_tree(self):
        """Edge betweenness centrality: balanced tree"""
        G = nx.balanced_tree(r=2, h=2)
        b = nx.edge_betweenness_centrality(G, weight=None, normalized=False)
        b_answer = {(0, 1): 12, (0, 2): 12, (1, 3): 6, (1, 4): 6, (2, 5): 6, (2, 6): 6}
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_edge_betweenness_k(self):
        """Ensure setting `k` properly limits the number of source nodes."""
        G = nx.path_graph(3)
        # This choice of `k` and `seed` selects nodes 0 and 2.
        # There is only one shortest path between any two pairs of nodes.
        # With source nodes 0 and 2, this means that both edges are part of
        # three shortest paths:
        # For (0, 1): sp(0, 1), sp(0, 2), sp(2, 0).
        # For (1, 2): sp(0, 2), sp(2, 0), sp(2, 1).
        # We normalize by 2 because the graph is undirected, and by
        # `k / n = 2 / 3` because we are only considering a subset of source
        # nodes.
        # This means the final eb centralities should be 3 / 2 / (2 / 3) = 9 / 4.
        eb = nx.edge_betweenness_centrality(G, k=2, seed=42, normalized=False)
        assert eb == {(0, 1): 9 / 4, (1, 2): 9 / 4}
        # When normalization is `True`, we instead divide by the number of total
        # `(s, t)` pairs, i.e. `k * (n - 1) = 4`, meaning we get an eb of `3 / 4`.
        eb = nx.edge_betweenness_centrality(G, k=2, seed=42, normalized=True)
        assert eb == {(0, 1): 3 / 4, (1, 2): 3 / 4}


class TestWeightedEdgeBetweennessCentrality:
    def test_K5(self):
        """Edge betweenness centrality: K5"""
        G = nx.complete_graph(5)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=False)
        b_answer = dict.fromkeys(G.edges(), 1)
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_C4(self):
        """Edge betweenness centrality: C4"""
        G = nx.cycle_graph(4)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=False)
        b_answer = {(0, 1): 2, (0, 3): 2, (1, 2): 2, (2, 3): 2}
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_P4(self):
        """Edge betweenness centrality: P4"""
        G = nx.path_graph(4)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=False)
        b_answer = {(0, 1): 3, (1, 2): 4, (2, 3): 3}
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_balanced_tree(self):
        """Edge betweenness centrality: balanced tree"""
        G = nx.balanced_tree(r=2, h=2)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=False)
        b_answer = {(0, 1): 12, (0, 2): 12, (1, 3): 6, (1, 4): 6, (2, 5): 6, (2, 6): 6}
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_weighted_graph(self):
        """Edge betweenness centrality: weighted"""
        eList = [
            (0, 1, 5),
            (0, 2, 4),
            (0, 3, 3),
            (0, 4, 2),
            (1, 2, 4),
            (1, 3, 1),
            (1, 4, 3),
            (2, 4, 5),
            (3, 4, 4),
        ]
        G = nx.Graph()
        G.add_weighted_edges_from(eList)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=False)
        b_answer = {
            (0, 1): 0.0,
            (0, 2): 1.0,
            (0, 3): 2.0,
            (0, 4): 1.0,
            (1, 2): 2.0,
            (1, 3): 3.5,
            (1, 4): 1.5,
            (2, 4): 1.0,
            (3, 4): 0.5,
        }
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_normalized_weighted_graph(self):
        """Edge betweenness centrality: normalized weighted"""
        eList = [
            (0, 1, 5),
            (0, 2, 4),
            (0, 3, 3),
            (0, 4, 2),
            (1, 2, 4),
            (1, 3, 1),
            (1, 4, 3),
            (2, 4, 5),
            (3, 4, 4),
        ]
        G = nx.Graph()
        G.add_weighted_edges_from(eList)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=True)
        b_answer = {
            (0, 1): 0.0,
            (0, 2): 1.0,
            (0, 3): 2.0,
            (0, 4): 1.0,
            (1, 2): 2.0,
            (1, 3): 3.5,
            (1, 4): 1.5,
            (2, 4): 1.0,
            (3, 4): 0.5,
        }
        norm = len(G) * (len(G) - 1) / 2
        for n in sorted(G.edges()):
            assert b[n] == pytest.approx(b_answer[n] / norm, abs=1e-7)

    def test_weighted_multigraph(self):
        """Edge betweenness centrality: weighted multigraph"""
        eList = [
            (0, 1, 5),
            (0, 1, 4),
            (0, 2, 4),
            (0, 3, 3),
            (0, 3, 3),
            (0, 4, 2),
            (1, 2, 4),
            (1, 3, 1),
            (1, 3, 2),
            (1, 4, 3),
            (1, 4, 4),
            (2, 4, 5),
            (3, 4, 4),
            (3, 4, 4),
        ]
        G = nx.MultiGraph()
        G.add_weighted_edges_from(eList)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=False)
        b_answer = {
            (0, 1, 0): 0.0,
            (0, 1, 1): 0.5,
            (0, 2, 0): 1.0,
            (0, 3, 0): 0.75,
            (0, 3, 1): 0.75,
            (0, 4, 0): 1.0,
            (1, 2, 0): 2.0,
            (1, 3, 0): 3.0,
            (1, 3, 1): 0.0,
            (1, 4, 0): 1.5,
            (1, 4, 1): 0.0,
            (2, 4, 0): 1.0,
            (3, 4, 0): 0.25,
            (3, 4, 1): 0.25,
        }
        for n in sorted(G.edges(keys=True)):
            assert b[n] == pytest.approx(b_answer[n], abs=1e-7)

    def test_normalized_weighted_multigraph(self):
        """Edge betweenness centrality: normalized weighted multigraph"""
        eList = [
            (0, 1, 5),
            (0, 1, 4),
            (0, 2, 4),
            (0, 3, 3),
            (0, 3, 3),
            (0, 4, 2),
            (1, 2, 4),
            (1, 3, 1),
            (1, 3, 2),
            (1, 4, 3),
            (1, 4, 4),
            (2, 4, 5),
            (3, 4, 4),
            (3, 4, 4),
        ]
        G = nx.MultiGraph()
        G.add_weighted_edges_from(eList)
        b = nx.edge_betweenness_centrality(G, weight="weight", normalized=True)
        b_answer = {
            (0, 1, 0): 0.0,
            (0, 1, 1): 0.5,
            (0, 2, 0): 1.0,
            (0, 3, 0): 0.75,
            (0, 3, 1): 0.75,
            (0, 4, 0): 1.0,
            (1, 2, 0): 2.0,
            (1, 3, 0): 3.0,
            (1, 3, 1): 0.0,
            (1, 4, 0): 1.5,
            (1, 4, 1): 0.0,
            (2, 4, 0): 1.0,
            (3, 4, 0): 0.25,
            (3, 4, 1): 0.25,
        }
        norm = len(G) * (len(G) - 1) / 2
        for n in sorted(G.edges(keys=True)):
            assert b[n] == pytest.approx(b_answer[n] / norm, abs=1e-7)

    def test_node_label_equals_reversed_edge_tuple(self):
        """Undirected edge betweenness matches legacy behavior when a node equals (v, u)."""
        G = nx.Graph()
        G.add_nodes_from([0, 1, (1, 0)])
        G.add_edge(0, 1, weight=2.0)

        def wf(u, v, d):
            return d.get("weight", 1)

        expected = nx.edge_betweenness_centrality(G, normalized=False, weight=wf)
        assert expected == {(0, 1): 0.5}
        assert nx.edge_betweenness_centrality(G, normalized=False) == expected
        assert (
            nx.edge_betweenness_centrality(G, normalized=False, weight="weight")
            == expected
        )
        for k in (1, 2):
            ref_k = nx.edge_betweenness_centrality(
                G, k=k, normalized=False, weight=wf, seed=42
            )
            assert (
                nx.edge_betweenness_centrality(G, k=k, normalized=False, seed=42)
                == ref_k
            )
            assert (
                nx.edge_betweenness_centrality(
                    G, k=k, normalized=False, weight="weight", seed=42
                )
                == ref_k
            )

        MG = nx.MultiGraph()
        MG.add_nodes_from([0, 1, (1, 0)])
        MG.add_edge(0, 1, weight=2.0)
        MG.add_edge(0, 1, weight=2.0)

        def mwf(u, v, d):
            return min(attr.get("weight", 1) for attr in d.values())

        expected_mg = nx.edge_betweenness_centrality(MG, normalized=False, weight=mwf)
        assert expected_mg == {(0, 1, 0): 0.25, (0, 1, 1): 0.25}
        assert nx.edge_betweenness_centrality(MG, normalized=False) == expected_mg
        assert (
            nx.edge_betweenness_centrality(MG, normalized=False, weight="weight")
            == expected_mg
        )

    def test_has_node_edge_collision_non_colliding_types(self):
        class ObjNode:
            pass

        class Color(Enum):
            RED = 1
            GREEN = 2
            BLUE = 3

        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        node_sets = [
            [ObjNode(), ObjNode(), ObjNode(), ObjNode()],
            [Color.RED, Color.GREEN, Color.BLUE],
            [False, True, 1 + 2j, 3 + 4j],
        ]
        for nodes in node_sets:
            G = nx.Graph()
            for idx in range(len(nodes) - 1):
                G.add_edge(nodes[idx], nodes[idx + 1], weight=idx + 1.5)
            nodes_list = list(G)
            node_to_idx = {u: i for i, u in enumerate(nodes_list)}
            assert _has_node_edge_collision(G, nodes_list, node_to_idx) is False

            expected_unw = nx.edge_betweenness_centrality(
                G, normalized=False, weight=unit_wf
            )
            assert nx.edge_betweenness_centrality(G, normalized=False) == expected_unw

            expected_w = nx.edge_betweenness_centrality(G, normalized=False, weight=wf)
            assert (
                nx.edge_betweenness_centrality(G, normalized=False, weight="weight")
                == expected_w
            )

    def test_has_node_edge_collision_namedtuple(self):
        Pair = namedtuple("Pair", ["u", "v"])

        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        for colliding_node in (Pair(0, 1), Pair(1, 0)):
            G = nx.Graph()
            G.add_nodes_from([0, 1, colliding_node])
            G.add_edge(0, 1, weight=2.0)
            nodes_list = list(G)
            node_to_idx = {u: i for i, u in enumerate(nodes_list)}
            assert _has_node_edge_collision(G, nodes_list, node_to_idx) is True

            assert nx.edge_betweenness_centrality(
                G, normalized=False
            ) == nx.edge_betweenness_centrality(G, normalized=False, weight=unit_wf)
            assert nx.edge_betweenness_centrality(
                G, normalized=False, weight="weight"
            ) == nx.edge_betweenness_centrality(G, normalized=False, weight=wf)

        G_no_hit = nx.Graph()
        G_no_hit.add_nodes_from([0, 1, 2, Pair(0, 2)])
        G_no_hit.add_edge(0, 1, weight=2.0)
        G_no_hit.add_edge(1, 2, weight=3.0)
        nodes_list = list(G_no_hit)
        node_to_idx = {u: i for i, u in enumerate(nodes_list)}
        assert _has_node_edge_collision(G_no_hit, nodes_list, node_to_idx) is False
        assert nx.edge_betweenness_centrality(
            G_no_hit, normalized=False, weight="weight"
        ) == nx.edge_betweenness_centrality(G_no_hit, normalized=False, weight=wf)

    def test_has_node_edge_collision_tuple_subclass_object_eq(self):
        class Crazy(tuple):
            __eq__ = object.__eq__
            __hash__ = tuple.__hash__

        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        for colliding_node in (Crazy((0, 1)), Crazy((1, 0))):
            G = nx.Graph()
            G.add_nodes_from([0, 1, colliding_node])
            G.add_edge(0, 1, weight=2.0)
            nodes_list = list(G)
            node_to_idx = {u: i for i, u in enumerate(nodes_list)}
            assert _has_node_edge_collision(G, nodes_list, node_to_idx) is True

            assert nx.edge_betweenness_centrality(
                G, normalized=False
            ) == nx.edge_betweenness_centrality(G, normalized=False, weight=unit_wf)
            assert nx.edge_betweenness_centrality(
                G, normalized=False, weight="weight"
            ) == nx.edge_betweenness_centrality(G, normalized=False, weight=wf)

    def test_has_node_edge_collision_tuple_subclass_object_hash(self):
        class HashableListTuple(tuple):
            __hash__ = object.__hash__

        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        node = HashableListTuple(([0], 1))
        G = nx.Graph()
        G.add_edge(0, 1, weight=2.0)
        G.add_edge(1, node, weight=3.0)
        nodes_list = list(G)
        node_to_idx = {u: i for i, u in enumerate(nodes_list)}
        assert _has_node_edge_collision(G, nodes_list, node_to_idx) is False

        assert nx.edge_betweenness_centrality(
            G, normalized=False
        ) == nx.edge_betweenness_centrality(G, normalized=False, weight=unit_wf)
        assert nx.edge_betweenness_centrality(
            G, normalized=False, weight="weight"
        ) == nx.edge_betweenness_centrality(G, normalized=False, weight=wf)

    def test_has_node_edge_collision_tuple_subclass_custom_len(self):
        class CustomLenTuple(tuple):
            def __len__(self):
                return 0

        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        node = CustomLenTuple((0, 1))
        G = nx.Graph()
        G.add_edge(0, 1, weight=2.0)
        G.add_edge(1, 2, weight=3.0)
        G.add_edge(2, node, weight=4.0)
        nodes_list = list(G)
        node_to_idx = {u: i for i, u in enumerate(nodes_list)}
        assert _has_node_edge_collision(G, nodes_list, node_to_idx) is True

        assert nx.edge_betweenness_centrality(
            G, normalized=False
        ) == nx.edge_betweenness_centrality(G, normalized=False, weight=unit_wf)
        assert nx.edge_betweenness_centrality(
            G, normalized=False, weight="weight"
        ) == nx.edge_betweenness_centrality(G, normalized=False, weight=wf)

    def test_has_node_edge_collision_tuple_subclass_custom_getitem(self):
        class ReversedIndexTuple(tuple):
            def __getitem__(self, i):
                return tuple.__getitem__(self, -1 - i)

        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        node = ReversedIndexTuple((0, 1))
        DG = nx.DiGraph()
        DG.add_edge(0, 1, weight=2.0)
        DG.add_edge(1, 2, weight=3.0)
        DG.add_edge(2, node, weight=4.0)
        nodes_list = list(DG)
        node_to_idx = {u: i for i, u in enumerate(nodes_list)}
        assert _has_node_edge_collision(DG, nodes_list, node_to_idx) is True

        assert nx.edge_betweenness_centrality(
            DG, normalized=False
        ) == nx.edge_betweenness_centrality(DG, normalized=False, weight=unit_wf)
        assert nx.edge_betweenness_centrality(
            DG, normalized=False, weight="weight"
        ) == nx.edge_betweenness_centrality(DG, normalized=False, weight=wf)

    def test_has_node_edge_collision_custom_eq_non_tuple(self):
        class EdgeAlias:
            def __init__(self, target):
                self.target = target

            def __hash__(self):
                return hash(self.target)

            def __eq__(self, other):
                return other == self.target

        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        for target in ((0, 1), (1, 0)):
            G = nx.Graph()
            G.add_nodes_from([0, 1, EdgeAlias(target)])
            G.add_edge(0, 1, weight=2.0)
            nodes_list = list(G)
            node_to_idx = {u: i for i, u in enumerate(nodes_list)}
            assert _has_node_edge_collision(G, nodes_list, node_to_idx) is True

            assert nx.edge_betweenness_centrality(
                G, normalized=False
            ) == nx.edge_betweenness_centrality(G, normalized=False, weight=unit_wf)
            assert nx.edge_betweenness_centrality(
                G, normalized=False, weight="weight"
            ) == nx.edge_betweenness_centrality(G, normalized=False, weight=wf)

    @pytest.mark.parametrize("normalized", [False, True])
    def test_edge_betweenness_k2_parity(self, normalized):
        def unit_wf(u, v, d):
            return 1

        def wf(u, v, d):
            return d.get("weight", 1)

        G = weighted_G()
        DG = nx.DiGraph(G)
        for graph in (G, DG):
            expected_unw = nx.edge_betweenness_centrality(
                graph, k=2, normalized=normalized, weight=unit_wf, seed=42
            )
            assert (
                nx.edge_betweenness_centrality(
                    graph, k=2, normalized=normalized, seed=42
                )
                == expected_unw
            )
            expected_w = nx.edge_betweenness_centrality(
                graph, k=2, normalized=normalized, weight=wf, seed=42
            )
            assert (
                nx.edge_betweenness_centrality(
                    graph, k=2, normalized=normalized, weight="weight", seed=42
                )
                == expected_w
            )


class TestHiddenNanNoneWeights:
    @pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph])
    @pytest.mark.parametrize(
        ("bad_w", "good_w"),
        [
            (float("nan"), 1),
            (None, 1),
            (Decimal("NaN"), Decimal("1")),
            (Decimal("sNaN"), Decimal("1")),
        ],
    )
    def test_multigraph_parallel_order_invariance(self, graph_cls, bad_w, good_w):
        # Parallel [bad, good] vs [good, bad] must yield identical node and edge BC
        one = Decimal("1") if isinstance(good_w, Decimal) else 1
        five = Decimal("5") if isinstance(good_w, Decimal) else 5

        G1 = graph_cls()
        G1.add_edge(0, 1, key="bad", weight=bad_w)
        G1.add_edge(0, 1, key="good", weight=good_w)
        G1.add_edge(1, 2, key="e12", weight=one)
        G1.add_edge(0, 2, key="e02", weight=five)

        G2 = graph_cls()
        G2.add_edge(0, 1, key="good", weight=good_w)
        G2.add_edge(0, 1, key="bad", weight=bad_w)
        G2.add_edge(1, 2, key="e12", weight=one)
        G2.add_edge(0, 2, key="e02", weight=five)

        expected_node = {0: 0.0, 1: 1.0, 2: 0.0}
        assert nx.betweenness_centrality(
            G1, weight="weight", normalized=False
        ) == pytest.approx(expected_node)
        assert nx.betweenness_centrality(
            G2, weight="weight", normalized=False
        ) == pytest.approx(expected_node)

        # Also check k=1 fallback path (_single_source_dijkstra_path_basic)
        assert nx.betweenness_centrality(
            G1, k=1, seed=1, weight="weight", normalized=False
        ) == pytest.approx(
            nx.betweenness_centrality(
                G2, k=1, seed=1, weight="weight", normalized=False
            ),
            nan_ok=True,
        )

        # Edge betweenness: bad key gets 0.0, good key gets full shortest-path flow
        eb1 = nx.edge_betweenness_centrality(G1, weight="weight", normalized=False)
        eb2 = nx.edge_betweenness_centrality(G2, weight="weight", normalized=False)
        assert eb1[(0, 1, "bad")] == 0.0
        assert eb2[(0, 1, "bad")] == 0.0
        assert eb1[(0, 1, "good")] == pytest.approx(2.0)
        assert eb2[(0, 1, "good")] == pytest.approx(2.0)
        assert eb1[(1, 2, "e12")] == pytest.approx(2.0)
        assert eb2[(1, 2, "e12")] == pytest.approx(2.0)
        assert eb1[(0, 2, "e02")] == 0.0
        assert eb2[(0, 2, "e02")] == 0.0

        # Also check k=2 fallback path for edge betweenness
        assert nx.edge_betweenness_centrality(
            G1, k=2, seed=1, weight="weight", normalized=False
        ) == pytest.approx(
            nx.edge_betweenness_centrality(
                G2, k=2, seed=1, weight="weight", normalized=False
            )
        )

    @pytest.mark.parametrize(
        "bad_w", [float("nan"), None, Decimal("NaN"), Decimal("sNaN")]
    )
    def test_all_hidden_multigraph_edge_no_zerodivision(self, bad_w):
        G = nx.MultiGraph([(0, 1, {"weight": bad_w}), (1, 2, {"weight": 1})])
        assert nx.betweenness_centrality(G, weight="weight", normalized=False) == {
            0: 0.0,
            1: 0.0,
            2: 0.0,
        }
        eb = nx.edge_betweenness_centrality(G, weight="weight", normalized=False)
        assert eb == {(0, 1, 0): 0.0, (1, 2, 0): 1.0}

        # Simple graph with hidden edge
        SG = nx.Graph([(0, 1, {"weight": bad_w}), (1, 2, {"weight": 1})])
        assert nx.betweenness_centrality(SG, weight="weight", normalized=False) == {
            0: 0.0,
            1: 0.0,
            2: 0.0,
        }
        assert nx.edge_betweenness_centrality(
            SG, weight="weight", normalized=False
        ) == {
            (0, 1): 0.0,
            (1, 2): 1.0,
        }

    @pytest.mark.parametrize(
        "hidden_ret", [None, float("nan"), Decimal("NaN"), Decimal("sNaN")]
    )
    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_callable_weight_returning_hidden_value(self, graph_cls, hidden_ret):
        G = graph_cls()
        G.add_edge(0, 1, weight=1)
        G.add_edge(1, 2, weight=1)
        G.add_edge(0, 2, weight=1)

        def wf(u, v, d):
            # Hide direct shortcut (0, 2) so shortest 0->2 path goes through 1
            if {u, v} == {0, 2}:
                return hidden_ret
            return 1

        bc = nx.betweenness_centrality(G, weight=wf, normalized=False)
        assert bc == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0})

        eb = nx.edge_betweenness_centrality(G, weight=wf, normalized=False)
        if G.is_multigraph():
            assert eb[(0, 2, 0)] == 0.0
            assert eb[(0, 1, 0)] == pytest.approx(2.0)
            assert eb[(1, 2, 0)] == pytest.approx(2.0)
        else:
            assert eb[(0, 2)] == 0.0
            assert eb[(0, 1)] == pytest.approx(2.0)
            assert eb[(1, 2)] == pytest.approx(2.0)

    def test_edge_betweenness_multigraph_weight_none_ignores_none_attr(self):
        MG = nx.MultiGraph()
        MG.add_edge(0, 1)
        MG.add_edge(0, 1)
        MG[0][1][0][None] = 100.0
        MG.add_edge(1, 2)
        eb = nx.edge_betweenness_centrality(MG, weight=None, normalized=False)
        assert eb == pytest.approx({(0, 1, 0): 1.0, (0, 1, 1): 1.0, (1, 2, 0): 2.0})


class TestNarrowNumPyWeights:
    @pytest.mark.parametrize(
        ("dtype_name", "w_leg", "w_direct"),
        [
            ("uint8", 200, 250),
            ("int8", 100, 120),
            ("uint16", 40000, 50000),
            ("int16", 20000, 25000),
            ("float16", 40000.0, 50000.0),
        ],
    )
    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_narrow_numpy_weights_no_overflow(
        self, dtype_name, w_leg, w_direct, graph_cls
    ):
        import warnings

        np = pytest.importorskip("numpy")
        dtype = getattr(np, dtype_name)

        G = graph_cls()
        G_ref = graph_cls()
        edges = [(0, 1, w_leg), (1, 2, w_leg), (0, 2, w_direct)]
        if G.is_directed():
            edges += [(1, 0, w_leg), (2, 1, w_leg), (2, 0, w_direct)]
        for u, v, w in edges:
            G.add_edge(u, v, weight=dtype(w))
            G_ref.add_edge(u, v, weight=dtype(w).item())
        if G.is_multigraph():
            # Include a parallel NaN edge alongside a finite narrow NumPy edge.
            G.add_edge(0, 2, weight=np.float16("nan"))
            G_ref.add_edge(0, 2, weight=float("nan"))

        def wf(u, v, d):
            if G.is_multigraph():
                vals = [
                    attr["weight"]
                    for attr in d.values()
                    if attr["weight"] == attr["weight"]
                ]
                return min(vals) if vals else None
            return d["weight"]

        def wf_ref(u, v, d):
            if G_ref.is_multigraph():
                vals = [
                    attr["weight"]
                    for attr in d.values()
                    if attr["weight"] == attr["weight"]
                ]
                return min(vals) if vals else None
            return d["weight"]

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Node betweenness: flat path (k=None), fallback (k=1), and callable
            exp_bc = nx.betweenness_centrality(G_ref, weight="weight", normalized=False)
            assert exp_bc == pytest.approx({0: 0.0, 1: 0.0, 2: 0.0})
            assert nx.betweenness_centrality(
                G, weight="weight", normalized=False
            ) == pytest.approx(exp_bc)
            assert nx.betweenness_centrality(
                G, weight=wf, normalized=False
            ) == pytest.approx(exp_bc)
            assert nx.betweenness_centrality(
                G, k=1, seed=1, weight="weight", normalized=False
            ) == pytest.approx(
                nx.betweenness_centrality(
                    G_ref, k=1, seed=1, weight="weight", normalized=False
                ),
                nan_ok=True,
            )

            # Edge betweenness: flat path (k=None), fallback (k=2), and callable
            exp_eb = nx.edge_betweenness_centrality(
                G_ref, weight="weight", normalized=False
            )
            assert nx.edge_betweenness_centrality(
                G, weight="weight", normalized=False
            ) == pytest.approx(exp_eb)
            assert nx.edge_betweenness_centrality(
                G, weight=wf, normalized=False
            ) == pytest.approx(
                nx.edge_betweenness_centrality(G_ref, weight=wf_ref, normalized=False)
            )
            assert nx.edge_betweenness_centrality(
                G, k=2, seed=1, weight="weight", normalized=False
            ) == pytest.approx(
                nx.edge_betweenness_centrality(
                    G_ref, k=2, seed=1, weight="weight", normalized=False
                )
            )

            # Subset betweenness & percolation (all use _single_source_dijkstra_path_basic)
            assert nx.betweenness_centrality_subset(
                G, [0], [2], weight="weight"
            ) == pytest.approx(
                nx.betweenness_centrality_subset(G_ref, [0], [2], weight="weight")
            )
            assert nx.edge_betweenness_centrality_subset(
                G, [0], [2], weight="weight"
            ) == pytest.approx(
                nx.edge_betweenness_centrality_subset(G_ref, [0], [2], weight="weight")
            )
            assert nx.percolation_centrality(G, weight="weight") == pytest.approx(
                nx.percolation_centrality(G_ref, weight="weight")
            )

    def test_exact_decimal_and_fraction_weights_preserved(self):
        from fractions import Fraction

        for num_cls in (Decimal, Fraction):
            G = nx.Graph()
            G.add_edge(0, 1, weight=num_cls(1))
            G.add_edge(1, 2, weight=num_cls(1))
            G.add_edge(0, 2, weight=num_cls(3))
            assert nx.betweenness_centrality(
                G, weight="weight", normalized=False
            ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0})
            assert nx.betweenness_centrality(
                G, weight=lambda u, v, d: d["weight"], normalized=False
            ) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0})
            assert nx.edge_betweenness_centrality(
                G, weight="weight", normalized=False
            ) == pytest.approx({(0, 1): 2.0, (1, 2): 2.0, (0, 2): 0.0})


def _layered_bipartite_chain(layers, width=3, *, directed=True):
    """Build s -> layers (each of `width` nodes) -> t with sigma(s, t) = width**layers."""
    G = nx.DiGraph() if directed else nx.Graph()
    s = 0
    t = 1 + layers * width
    G.add_nodes_from(range(t + 1))
    for j in range(width):
        G.add_edge(s, 1 + j, weight=1.0)
        G.add_edge(1 + (layers - 1) * width + j, t, weight=1.0)
    for i in range(layers - 1):
        base = 1 + i * width
        nxt = base + width
        for j in range(width):
            for k in range(width):
                G.add_edge(base + j, nxt + k, weight=1.0)
    return G, s, t


class TestSigmaOverflowAndSettledGuard:
    def test_directed_650_layer_sigma_overflow(self):
        # sigma(s, t) = 3**650 > DBL_MAX (~1.8e308)
        L = 650
        DG, s, t = _layered_bipartite_chain(L, width=3, directed=True)

        def wf(u, v, d):
            return d["weight"]

        # Exact single-source (s=0) check via k=1 (dict path) with endpoints=True
        for weight in (None, "weight", wf):
            bc1 = nx.betweenness_centrality(
                DG, k=1, seed=1514, normalized=False, endpoints=True, weight=weight
            )
            assert all(math.isfinite(v) for v in bc1.values())
            n = len(DG)
            assert bc1[s] == pytest.approx(n * (n - 1))
            assert bc1[1] == pytest.approx(n * (L + 1 / 3))
            assert bc1[1 + 3 * (L - 1)] == pytest.approx(n * (1 + 1 / 3))
            assert bc1[t] == pytest.approx(n * 1.0)

        # Flat node path (k=2, seed=475 samples [132, 0])
        for endpoints in (False, True):
            for weight in (None, "weight", wf):
                bc2 = nx.betweenness_centrality(
                    DG,
                    k=2,
                    seed=475,
                    normalized=True,
                    endpoints=endpoints,
                    weight=weight,
                )
                assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in bc2.values())

        # Edge betweenness: dict fallback (k=2, seed=475) and flat path (k=3, seed=309)
        for k, seed in ((2, 475), (3, 309)):
            for weight in (None, "weight", wf):
                eb = nx.edge_betweenness_centrality(
                    DG, k=k, seed=seed, normalized=True, weight=weight
                )
                assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in eb.values())

    def test_undirected_1300_layer_sigma_overflow_sampled(self):
        # Every source is >= 650 hops from an end, so sigma >= 3**650 > DBL_MAX.
        L = 1300
        G, _, _ = _layered_bipartite_chain(L, width=3, directed=False)

        def wf(u, v, d):
            return d["weight"]

        for weight in (None, "weight", wf):
            bc = nx.betweenness_centrality(
                G, k=2, seed=0, normalized=True, weight=weight
            )
            assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in bc.values())

            bc_ep = nx.betweenness_centrality(
                G, k=2, seed=0, normalized=True, endpoints=True, weight=weight
            )
            assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in bc_ep.values())

            eb = nx.edge_betweenness_centrality(
                G, k=3, seed=0, normalized=True, weight=weight
            )
            assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in eb.values())

            eb_dict = nx.edge_betweenness_centrality(
                G, k=2, seed=0, normalized=True, weight=weight
            )
            assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in eb_dict.values())

    @pytest.mark.parametrize(
        ("heavy", "unit"),
        [
            (1e17, 1.0),
            (float("inf"), 1.0),
            (Decimal("1e30"), Decimal("1")),
        ],
    )
    @pytest.mark.parametrize("graph_cls", [nx.Graph, nx.MultiGraph])
    def test_weighted_settled_node_cycle_bounded(self, heavy, unit, graph_cls):
        # Heavy edge into K6 causes dist + unit == dist absorption; without the
        # settled-node guard, backward cycles push normalized BC above 1.0.
        G = graph_cls()
        G.add_edge(0, 1, weight=heavy)
        for u in range(1, 7):
            for v in range(u + 1, 7):
                G.add_edge(u, v, weight=unit)

        def wf(u, v, d):
            if G.is_multigraph():
                return min(attr["weight"] for attr in d.values())
            return d["weight"]

        for weight in ("weight", wf):
            for endpoints in (False, True):
                bc = nx.betweenness_centrality(
                    G, normalized=True, endpoints=endpoints, weight=weight
                )
                assert all(
                    math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12 for v in bc.values()
                )
            eb = nx.edge_betweenness_centrality(G, normalized=True, weight=weight)
            assert all(
                math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12 for v in eb.values()
            )
            # Also exercise dict fallback path (k=1 node, k=2 edge)
            bc_k1 = nx.betweenness_centrality(
                G, k=1, seed=0, normalized=True, endpoints=True, weight=weight
            )
            assert all(
                math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12 for v in bc_k1.values()
            )
            eb_k2 = nx.edge_betweenness_centrality(
                G, k=2, seed=0, normalized=True, weight=weight
            )
            assert all(
                math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12 for v in eb_k2.values()
            )

    def test_zero_weight_self_loop_and_disconnected_bounded(self):
        # Zero-weight self-loop and zero-weight cycle plus disconnected component:
        # settled-node guard keeps (S, P) acyclic and normalized BC in [0, 1].
        G = nx.Graph()
        G.add_edge(0, 0, weight=0.0)
        for u in range(4):
            for v in range(u + 1, 4):
                G.add_edge(u, v, weight=0.0)
        G.add_edge(4, 5, weight=1.0)
        G.add_node(6)

        bc = nx.betweenness_centrality(G, normalized=True, weight="weight")
        eb = nx.edge_betweenness_centrality(G, normalized=True, weight="weight")
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12 for v in bc.values())
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12 for v in eb.values())
        assert bc[6] == 0.0
