import pytest

import networkx as nx


def small_ego_G():
    """The sample network from https://arxiv.org/pdf/1310.6753v1.pdf"""
    edges = [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
        ("b", "d"),
        ("b", "e"),
        ("b", "f"),
        ("c", "d"),
        ("c", "f"),
        ("c", "h"),
        ("d", "f"),
        ("e", "f"),
        ("f", "h"),
        ("h", "j"),
        ("h", "k"),
        ("i", "j"),
        ("i", "k"),
        ("j", "k"),
        ("u", "a"),
        ("u", "b"),
        ("u", "c"),
        ("u", "d"),
        ("u", "e"),
        ("u", "f"),
        ("u", "g"),
        ("u", "h"),
        ("u", "i"),
        ("u", "j"),
        ("u", "k"),
    ]
    G = nx.Graph()
    G.add_edges_from(edges)

    return G


class TestDispersion:
    def test_article(self):
        """our algorithm matches article's"""
        G = small_ego_G()
        disp_uh = nx.dispersion(G, "u", "h", normalized=False)
        disp_ub = nx.dispersion(G, "u", "b", normalized=False)
        assert disp_uh == 4
        assert disp_ub == 1

    def test_results_length(self):
        """there is a result for every node"""
        G = small_ego_G()
        disp = nx.dispersion(G)
        disp_Gu = nx.dispersion(G, "u")
        disp_uv = nx.dispersion(G, "u", "h")
        assert len(disp) == len(G)
        assert len(disp_Gu) == len(G) - 1
        assert isinstance(disp_uv, float)

    def test_dispersion_v_only(self):
        G = small_ego_G()
        disp_G_h = nx.dispersion(G, v="h", normalized=False)
        disp_G_h_normalized = nx.dispersion(G, v="h", normalized=True)
        assert disp_G_h == {"c": 0, "f": 0, "j": 0, "k": 0, "u": 4}
        assert disp_G_h_normalized == {"c": 0.0, "f": 0.0, "j": 0.0, "k": 0.0, "u": 1.0}

    def test_impossible_things(self):
        G = nx.karate_club_graph()
        disp = nx.dispersion(G)
        for u in disp:
            for v in disp[u]:
                assert disp[u][v] >= 0

    def test_self_loops_excluded_from_mutual_neighbors(self):
        G = nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)])
        assert nx.dispersion(G, 0, 1) == pytest.approx(0.5)
        G.add_edge(0, 0)
        G.add_edge(1, 1)
        assert nx.dispersion(G, 0, 1) == pytest.approx(0.5)

    def test_dispersion_v_only_asymmetric_undirected(self):
        G = nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (2, 4), (3, 4)])
        all_disp = nx.dispersion(G, normalized=False)
        assert all_disp[0][1] == 0
        assert all_disp[1][0] == 1
        assert nx.dispersion(G, v=1, normalized=False)[0] == 0
        assert nx.dispersion(G, v=0, normalized=False)[1] == 1

    def test_dispersion_v_only_directed(self):
        G = nx.DiGraph([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)])
        assert nx.dispersion(G, v=1) == {0: pytest.approx(0.5)}

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    def test_directed_mutual_tie_symmetry_and_relabeling(self, graph_cls):
        # One-way edge between mutual out-neighbors s and t must suppress
        # dispersion symmetrically regardless of node ordering / hash order.
        for s, t in [(2, 3), (3, 2), ("alpha", "beta"), ("beta", "alpha")]:
            G = graph_cls([(0, 1), (0, s), (0, t), (1, s), (1, t), (t, s)])
            assert nx.dispersion(G, 0, 1, normalized=False) == 0
            assert nx.dispersion(G, 0, 1, normalized=True) == 0.0
            assert nx.dispersion(G, u=0, normalized=False)[1] == 0
            assert nx.dispersion(G, v=1, normalized=False)[0] == 0
            assert nx.dispersion(G, normalized=False)[0][1] == 0

        # Three mutual out-neighbors {a, b, c} with one-way edge b -> a and
        # isolated mutual out-neighbor c: pairs {a, c} and {b, c} count (2).
        for a, b, c in [
            (2, 3, 4),
            (3, 2, 4),
            (4, 3, 2),
            ("x", "y", "z"),
            ("z", "y", "x"),
        ]:
            G = graph_cls(
                [
                    (0, 1),
                    (0, a),
                    (0, b),
                    (0, c),
                    (1, a),
                    (1, b),
                    (1, c),
                    (b, a),
                    (a, a),
                    (b, b),
                ]
            )
            assert nx.dispersion(G, 0, 1, normalized=False) == 2
            assert nx.dispersion(G, 0, 1, normalized=True) == pytest.approx(2 / 3)
