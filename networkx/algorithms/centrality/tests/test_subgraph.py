import warnings

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import networkx as nx
from networkx.algorithms.centrality.subgraph_alg import (
    communicability_betweenness_centrality,
    estrada_index,
    subgraph_centrality,
    subgraph_centrality_exp,
)


class TestSubgraph:
    def test_subgraph_centrality(self):
        answer = {0: 1.5430806348152433, 1: 1.5430806348152433}
        result = subgraph_centrality(nx.path_graph(2))
        for k, v in result.items():
            assert answer[k] == pytest.approx(v, abs=1e-7)

        answer1 = {
            "1": 1.6445956054135658,
            "Albert": 2.4368257358712189,
            "Aric": 2.4368257358712193,
            "Dan": 3.1306328496328168,
            "Franck": 2.3876142275231915,
        }
        G1 = nx.Graph(
            [
                ("Franck", "Aric"),
                ("Aric", "Dan"),
                ("Dan", "Albert"),
                ("Albert", "Franck"),
                ("Dan", "1"),
                ("Franck", "Albert"),
            ]
        )
        result1 = subgraph_centrality(G1)
        for k, v in result1.items():
            assert answer1[k] == pytest.approx(v, abs=1e-7)
        result1 = subgraph_centrality_exp(G1)
        for k, v in result1.items():
            assert answer1[k] == pytest.approx(v, abs=1e-7)

    def test_subgraph_centrality_big_graph(self):
        g199 = nx.complete_graph(199)
        g200 = nx.complete_graph(200)

        comm199 = nx.subgraph_centrality(g199)
        comm199_exp = nx.subgraph_centrality_exp(g199)

        comm200 = nx.subgraph_centrality(g200)
        comm200_exp = nx.subgraph_centrality_exp(g200)

    def test_communicability_betweenness_centrality_small(self):
        result = communicability_betweenness_centrality(nx.path_graph(2))
        assert result == {0: 0, 1: 0}

        result = communicability_betweenness_centrality(nx.path_graph(1))
        assert result == {0: 0}

        result = communicability_betweenness_centrality(nx.path_graph(0))
        assert result == {}

        answer = {0: 0.1411224421177313, 1: 1.0, 2: 0.1411224421177313}
        result = communicability_betweenness_centrality(nx.path_graph(3))
        for k, v in result.items():
            assert answer[k] == pytest.approx(v, abs=1e-7)

        result = communicability_betweenness_centrality(nx.complete_graph(3))
        for k, v in result.items():
            assert 0.49786143366223296 == pytest.approx(v, abs=1e-7)

    def test_communicability_betweenness_centrality(self):
        answer = {
            0: 0.07017447951484615,
            1: 0.71565598701107991,
            2: 0.71565598701107991,
            3: 0.07017447951484615,
        }
        result = communicability_betweenness_centrality(nx.path_graph(4))
        for k, v in result.items():
            assert answer[k] == pytest.approx(v, abs=1e-7)

        answer1 = {
            "1": 0.060039074193949521,
            "Albert": 0.315470761661372,
            "Aric": 0.31547076166137211,
            "Dan": 0.68297778678316201,
            "Franck": 0.21977926617449497,
        }
        G1 = nx.Graph(
            [
                ("Franck", "Aric"),
                ("Aric", "Dan"),
                ("Dan", "Albert"),
                ("Albert", "Franck"),
                ("Dan", "1"),
                ("Franck", "Albert"),
            ]
        )
        result1 = communicability_betweenness_centrality(G1)
        for k, v in result1.items():
            assert answer1[k] == pytest.approx(v, abs=1e-7)

    def test_estrada_index(self):
        answer = 1041.2470334195475
        result = estrada_index(nx.karate_club_graph())
        assert answer == pytest.approx(result, abs=1e-7)

    def test_subgraph_centrality_normalized(self):
        # Estrada (2005) 8-node example from docstrings
        G = nx.Graph(
            [
                (1, 2),
                (1, 5),
                (1, 8),
                (2, 3),
                (2, 8),
                (3, 4),
                (3, 6),
                (4, 5),
                (4, 7),
                (5, 6),
                (6, 7),
                (7, 8),
            ]
        )
        sc = subgraph_centrality(G, normalized=True)
        sc_exp = subgraph_centrality_exp(G, normalized=True)
        assert list(sc_exp) == list(G)
        for k in G:
            assert sc_exp[k] == pytest.approx(sc[k], abs=1e-12)
        assert [f"{node} {sc_exp[node]:0.3f}" for node in sorted(sc_exp)] == [
            "1 0.194",
            "2 0.194",
            "3 0.181",
            "4 0.184",
            "5 0.181",
            "6 0.184",
            "7 0.181",
            "8 0.194",
        ]

        for H in [
            nx.empty_graph(1),
            nx.Graph([(0, 0)]),
            nx.path_graph(5),
            nx.Graph([(0, 1), (2, 3)]),
            nx.complete_graph(200),
        ]:
            h_sc = subgraph_centrality(H, normalized=True)
            h_sc_exp = subgraph_centrality_exp(H, normalized=True)
            for k in H:
                assert h_sc_exp[k] == pytest.approx(h_sc[k], abs=1e-12)

    def test_subgraph_centrality_empty_graph(self):
        G = nx.Graph()
        assert subgraph_centrality(G, normalized=False) == {}
        assert subgraph_centrality(G, normalized=True) == {}
        assert subgraph_centrality_exp(G, normalized=False) == {}
        assert subgraph_centrality_exp(G, normalized=True) == {}
        assert estrada_index(G) == 0

    def test_communicability_betweenness_centrality_disconnected(self):
        G = nx.Graph([(0, 1), (2, 3)])
        assert communicability_betweenness_centrality(G) == {
            0: 0.0,
            1: 0.0,
            2: 0.0,
            3: 0.0,
        }

        assert communicability_betweenness_centrality(nx.empty_graph(2)) == {
            0: 0.0,
            1: 0.0,
        }
        assert communicability_betweenness_centrality(nx.empty_graph(3)) == {
            0: 0.0,
            1: 0.0,
            2: 0.0,
        }

        # P3 plus an isolated node: scale changes from 1/2 to 1/6
        P3 = nx.path_graph(3)
        cbc_p3 = communicability_betweenness_centrality(P3)
        H = nx.path_graph(3)
        H.add_node(3)
        cbc_h = communicability_betweenness_centrality(H)
        assert cbc_h[3] == 0.0
        for node in P3:
            assert cbc_h[node] == pytest.approx(cbc_p3[node] / 3.0, abs=1e-12)

    def test_subgraph_algorithms_ignore_edge_weights(self):
        G_plain = nx.path_graph(4)
        G_attrs = nx.Graph(
            [
                (0, 1, {"weight": 0}),
                (1, 2, {"weight": 5}),
                (2, 3, {"weight": "ignored"}),
            ]
        )

        for normalized in (False, True):
            sc_plain = subgraph_centrality(G_plain, normalized=normalized)
            sc_attrs = subgraph_centrality(G_attrs, normalized=normalized)
            sc_exp_plain = subgraph_centrality_exp(G_plain, normalized=normalized)
            sc_exp_attrs = subgraph_centrality_exp(G_attrs, normalized=normalized)
            for node in G_plain:
                assert sc_attrs[node] == pytest.approx(sc_plain[node], abs=1e-12)
                assert sc_exp_attrs[node] == pytest.approx(
                    sc_exp_plain[node], abs=1e-12
                )

        cbc_plain = communicability_betweenness_centrality(G_plain)
        cbc_attrs = communicability_betweenness_centrality(G_attrs)
        for node in G_plain:
            assert cbc_attrs[node] == pytest.approx(cbc_plain[node], abs=1e-12)

        assert estrada_index(G_attrs) == pytest.approx(
            estrada_index(G_plain), abs=1e-12
        )

    def test_subgraph_algorithms_ignore_none_key_edge_attr(self):
        G_plain = nx.path_graph(4)
        G_none = nx.Graph(
            [
                (0, 1, {None: 0}),
                (1, 2, {None: 5}),
                (2, 3, {None: "ignored"}),
            ]
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for normalized in (False, True):
                sc_plain = subgraph_centrality(G_plain, normalized=normalized)
                sc_none = subgraph_centrality(G_none, normalized=normalized)
                sc_exp_plain = subgraph_centrality_exp(G_plain, normalized=normalized)
                sc_exp_none = subgraph_centrality_exp(G_none, normalized=normalized)
                for node in G_plain:
                    assert sc_none[node] == pytest.approx(sc_plain[node], abs=1e-12)
                    assert sc_exp_none[node] == pytest.approx(
                        sc_exp_plain[node], abs=1e-12
                    )

            cbc_plain = communicability_betweenness_centrality(G_plain)
            cbc_none = communicability_betweenness_centrality(G_none)
            for node in G_plain:
                assert cbc_none[node] == pytest.approx(cbc_plain[node], abs=1e-12)

            assert estrada_index(G_none) == pytest.approx(
                estrada_index(G_plain), abs=1e-12
            )
