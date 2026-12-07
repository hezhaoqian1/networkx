"""
Unit tests for VoteRank.
"""

import networkx as nx


class TestVoteRankCentrality:
    # Example Graph present in reference paper
    def test_voterank_centrality_1(self):
        G = nx.Graph()
        G.add_edges_from(
            [
                (7, 8),
                (7, 5),
                (7, 9),
                (5, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (1, 6),
                (2, 6),
                (3, 6),
                (4, 6),
            ]
        )
        assert [0, 7, 6] == nx.voterank(G)

    def test_voterank_emptygraph(self):
        G = nx.Graph()
        assert [] == nx.voterank(G)

    # Graph unit test
    def test_voterank_centrality_2(self):
        G = nx.florentine_families_graph()
        d = nx.voterank(G, 4)
        exact = ["Medici", "Strozzi", "Guadagni", "Castellani"]
        assert exact == d

    # DiGraph unit test
    def test_voterank_centrality_3(self):
        G = nx.gnc_graph(10, seed=7)
        d = nx.voterank(G, 4)
        exact = [3, 6, 8]
        assert exact == d

    # MultiGraph unit test
    def test_voterank_centrality_4(self):
        G = nx.MultiGraph()
        G.add_edges_from(
            [(0, 1), (0, 1), (1, 2), (2, 5), (2, 5), (5, 6), (5, 6), (2, 4), (4, 3)]
        )
        exact = [2, 1, 5, 4]
        assert exact == nx.voterank(G)

    # MultiDiGraph unit test
    def test_voterank_centrality_5(self):
        G = nx.MultiDiGraph()
        G.add_edges_from(
            [(0, 1), (0, 1), (1, 2), (2, 5), (2, 5), (5, 6), (5, 6), (2, 4), (4, 3)]
        )
        exact = [2, 0, 5, 4]
        assert exact == nx.voterank(G)

    def test_voterank_exact_arithmetic_no_phantom_nodes(self):
        # Undirected graph with avgDegree == 3: node 4 has exact 0 votes after
        # nodes [2, 3, 0] are elected and must not be returned.
        G = nx.Graph()
        G.add_nodes_from(range(8))
        G.add_edges_from(
            [
                (0, 7),
                (0, 4),
                (0, 5),
                (1, 3),
                (2, 6),
                (2, 4),
                (2, 3),
                (2, 7),
                (2, 5),
                (3, 7),
                (3, 4),
                (4, 7),
            ]
        )
        assert nx.voterank(G) == [2, 3, 0]

        # Directed graph with avg out-degree == 3: node 4 has exact 0 votes
        # after nodes [0, 1, 2] are elected.
        DG = nx.DiGraph(
            [
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 0),
                (1, 2),
                (1, 3),
                (1, 4),
                (1, 5),
                (2, 0),
                (2, 1),
                (2, 3),
                (2, 4),
                (2, 5),
                (4, 3),
                (5, 0),
                (5, 1),
            ]
        )
        assert nx.voterank(DG) == [0, 1, 2]

        # Classic 3-regular graphs must match exact rational arithmetic
        assert nx.voterank(nx.moebius_kantor_graph()) == [
            0,
            3,
            8,
            11,
            1,
            4,
            14,
            6,
            9,
            2,
            10,
            12,
        ]
        assert nx.voterank(nx.desargues_graph()) == [
            0,
            3,
            7,
            12,
            9,
            15,
            1,
            10,
            17,
            4,
            8,
            2,
            5,
            13,
            18,
        ]
        assert nx.voterank(nx.tutte_graph()) == [
            0,
            5,
            8,
            12,
            16,
            20,
            24,
            30,
            36,
            42,
            14,
            22,
            27,
            10,
            18,
            26,
            38,
            44,
            32,
            1,
            2,
            3,
            4,
            6,
            9,
            11,
            13,
            17,
            19,
            21,
            25,
            28,
            34,
            40,
        ]

        # Edgeless non-empty graphs and number_of_nodes=0
        assert nx.voterank(nx.empty_graph(4)) == []
        assert nx.voterank(nx.empty_graph(4, create_using=nx.DiGraph)) == []
        assert nx.voterank(G, number_of_nodes=0) == []

    def test_voterank_undirected_selfloop_no_double_vote(self):
        # Node 0 has 1 self-loop (1 vote), node 1 has 2 neighbors (2 votes).
        # Self-loops must not double-vote in undirected graphs.
        G = nx.Graph([(0, 0), (1, 2), (1, 3)])
        assert nx.voterank(G) == [1, 0]
        assert nx.voterank(G) == nx.voterank(G.to_directed())

        # MultiGraph with parallel self-loops: node 0 has 3 incident edges
        # (2 self-loops + 1 edge to 1), node 1 has 4 incident edges.
        MG = nx.MultiGraph([(0, 0), (0, 0), (0, 1), (1, 2), (1, 2), (1, 3)])
        assert nx.voterank(MG) == [1, 0]
        assert nx.voterank(MG) == nx.voterank(MG.to_directed())

        # Single self-loop-only node still receives 1 positive vote
        assert nx.voterank(nx.Graph([(0, 0)])) == [0]
        assert nx.voterank(nx.DiGraph([(0, 0)])) == [0]

        # Undirected total_deg must count each self-loop once (not twice) to
        # match G.to_directed().out_degree() when decrementing voting ability.
        G_deg = nx.Graph()
        G_deg.add_nodes_from([0, 1, 2, 3])
        G_deg.add_edges_from([(0, 0), (0, 1), (1, 1)])
        assert nx.voterank(G_deg) == [0]
        assert nx.voterank(G_deg) == nx.voterank(G_deg.to_directed())

        # MultiGraph parallel self-loop total_deg parity with MG.to_directed()
        MG_deg = nx.MultiGraph()
        MG_deg.add_nodes_from([0, 1, 2, 3, 4, 5])
        MG_deg.add_edges_from([(0, 0), (0, 0), (0, 1), (1, 1), (1, 1)])
        assert nx.voterank(MG_deg) == [0]
        assert nx.voterank(MG_deg) == nx.voterank(MG_deg.to_directed())
