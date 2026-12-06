import pytest

import networkx as nx
from networkx.algorithms import bipartite
from networkx.classes.coreviews import AdjacencyView
from networkx.utils import edges_equal, nodes_equal


class TestBipartiteProject:
    def test_path_projected_graph(self):
        G = nx.path_graph(4)
        P = bipartite.projected_graph(G, [1, 3])
        assert nodes_equal(list(P), [1, 3])
        assert edges_equal(list(P.edges()), [(1, 3)])
        P = bipartite.projected_graph(G, [0, 2])
        assert nodes_equal(list(P), [0, 2])
        assert edges_equal(list(P.edges()), [(0, 2)])
        G = nx.MultiGraph([(0, 1)])
        with pytest.raises(nx.NetworkXError, match="not defined for multigraphs"):
            bipartite.projected_graph(G, [0])

    def test_path_projected_properties_graph(self):
        G = nx.path_graph(4)
        G.add_node(1, name="one")
        G.add_node(2, name="two")
        P = bipartite.projected_graph(G, [1, 3])
        assert nodes_equal(list(P), [1, 3])
        assert edges_equal(list(P.edges()), [(1, 3)])
        assert P.nodes[1]["name"] == G.nodes[1]["name"]
        P = bipartite.projected_graph(G, [0, 2])
        assert nodes_equal(list(P), [0, 2])
        assert edges_equal(list(P.edges()), [(0, 2)])
        assert P.nodes[2]["name"] == G.nodes[2]["name"]

    def test_path_collaboration_projected_graph(self):
        G = nx.path_graph(4)
        P = bipartite.collaboration_weighted_projected_graph(G, [1, 3])
        assert nodes_equal(list(P), [1, 3])
        assert edges_equal(list(P.edges()), [(1, 3)])
        assert P[1][3]["weight"] == 1
        P = bipartite.collaboration_weighted_projected_graph(G, [0, 2])
        assert nodes_equal(list(P), [0, 2])
        assert edges_equal(list(P.edges()), [(0, 2)])
        assert P[0][2]["weight"] == 1

    def test_directed_path_collaboration_projected_graph(self):
        G = nx.DiGraph()
        nx.add_path(G, range(4))
        P = bipartite.collaboration_weighted_projected_graph(G, [1, 3])
        assert nodes_equal(list(P), [1, 3])
        assert edges_equal(list(P.edges()), [(1, 3)], directed=True)
        assert P[1][3]["weight"] == 1
        P = bipartite.collaboration_weighted_projected_graph(G, [0, 2])
        assert nodes_equal(list(P), [0, 2])
        assert edges_equal(list(P.edges()), [(0, 2)], directed=True)
        assert P[0][2]["weight"] == 1

    def test_path_weighted_projected_graph(self):
        G = nx.path_graph(4)

        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.weighted_projected_graph(G, [1, 2, 3, 3])

        P = bipartite.weighted_projected_graph(G, [1, 3])
        assert nodes_equal(list(P), [1, 3])
        assert edges_equal(list(P.edges()), [(1, 3)])
        assert P[1][3]["weight"] == 1
        P = bipartite.weighted_projected_graph(G, [0, 2])
        assert nodes_equal(list(P), [0, 2])
        assert edges_equal(list(P.edges()), [(0, 2)])
        assert P[0][2]["weight"] == 1

    def test_digraph_weighted_projection(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 4)])
        P = bipartite.overlap_weighted_projected_graph(G, [1, 3])
        assert nx.get_edge_attributes(P, "weight") == {(1, 3): 1.0}
        assert len(P) == 2

    def test_path_weighted_projected_directed_graph(self):
        G = nx.DiGraph()
        nx.add_path(G, range(4))
        P = bipartite.weighted_projected_graph(G, [1, 3])
        assert nodes_equal(list(P), [1, 3])
        assert edges_equal(list(P.edges()), [(1, 3)], directed=True)
        assert P[1][3]["weight"] == 1
        P = bipartite.weighted_projected_graph(G, [0, 2])
        assert nodes_equal(list(P), [0, 2])
        assert edges_equal(list(P.edges()), [(0, 2)], directed=True)
        assert P[0][2]["weight"] == 1

    def test_star_projected_graph(self):
        G = nx.star_graph(3)
        P = bipartite.projected_graph(G, [1, 2, 3])
        assert nodes_equal(list(P), [1, 2, 3])
        assert edges_equal(list(P.edges()), [(1, 2), (1, 3), (2, 3)])
        P = bipartite.weighted_projected_graph(G, [1, 2, 3])
        assert nodes_equal(list(P), [1, 2, 3])
        assert edges_equal(list(P.edges()), [(1, 2), (1, 3), (2, 3)])

        P = bipartite.projected_graph(G, [0])
        assert nodes_equal(list(P), [0])
        assert edges_equal(list(P.edges()), [])

    def test_project_multigraph(self):
        G = nx.Graph()
        G.add_edge("a", 1)
        G.add_edge("b", 1)
        G.add_edge("a", 2)
        G.add_edge("b", 2)
        P = bipartite.projected_graph(G, "ab")
        assert edges_equal(list(P.edges()), [("a", "b")])
        P = bipartite.weighted_projected_graph(G, "ab")
        assert edges_equal(list(P.edges()), [("a", "b")])
        P = bipartite.projected_graph(G, "ab", multigraph=True)
        assert edges_equal(list(P.edges()), [("a", "b"), ("a", "b")])

    def test_project_collaboration(self):
        G = nx.Graph()
        G.add_edge("a", 1)
        G.add_edge("b", 1)
        G.add_edge("b", 2)
        G.add_edge("c", 2)
        G.add_edge("c", 3)
        G.add_edge("c", 4)
        G.add_edge("b", 4)
        P = bipartite.collaboration_weighted_projected_graph(G, "abc")
        assert P["a"]["b"]["weight"] == 1
        assert P["b"]["c"]["weight"] == 2

    def test_directed_projection(self):
        G = nx.DiGraph()
        G.add_edge("A", 1)
        G.add_edge(1, "B")
        G.add_edge("A", 2)
        G.add_edge("B", 2)
        P = bipartite.projected_graph(G, "AB")
        assert edges_equal(list(P.edges()), [("A", "B")], directed=True)
        P = bipartite.weighted_projected_graph(G, "AB")
        assert edges_equal(list(P.edges()), [("A", "B")], directed=True)
        assert P["A"]["B"]["weight"] == 1

        P = bipartite.projected_graph(G, "AB", multigraph=True)
        assert edges_equal(list(P.edges()), [("A", "B")], directed=True)

        G = nx.DiGraph()
        G.add_edge("A", 1)
        G.add_edge(1, "B")
        G.add_edge("A", 2)
        G.add_edge(2, "B")
        P = bipartite.projected_graph(G, "AB")
        assert edges_equal(list(P.edges()), [("A", "B")], directed=True)
        P = bipartite.weighted_projected_graph(G, "AB")
        assert edges_equal(list(P.edges()), [("A", "B")], directed=True)
        assert P["A"]["B"]["weight"] == 2

        P = bipartite.projected_graph(G, "AB", multigraph=True)
        assert edges_equal(list(P.edges()), [("A", "B"), ("A", "B")], directed=True)


class TestBipartiteWeightedProjection:
    @classmethod
    def setup_class(cls):
        # Tore Opsahl's example
        # http://toreopsahl.com/2009/05/01/projecting-two-mode-networks-onto-weighted-one-mode-networks/
        cls.G = nx.Graph()
        cls.G.add_edge("A", 1)
        cls.G.add_edge("A", 2)
        cls.G.add_edge("B", 1)
        cls.G.add_edge("B", 2)
        cls.G.add_edge("B", 3)
        cls.G.add_edge("B", 4)
        cls.G.add_edge("B", 5)
        cls.G.add_edge("C", 1)
        cls.G.add_edge("D", 3)
        cls.G.add_edge("E", 4)
        cls.G.add_edge("E", 5)
        cls.G.add_edge("E", 6)
        cls.G.add_edge("F", 6)
        # Graph based on figure 6 from Newman (2001)
        cls.N = nx.Graph()
        cls.N.add_edge("A", 1)
        cls.N.add_edge("A", 2)
        cls.N.add_edge("A", 3)
        cls.N.add_edge("B", 1)
        cls.N.add_edge("B", 2)
        cls.N.add_edge("B", 3)
        cls.N.add_edge("C", 1)
        cls.N.add_edge("D", 1)
        cls.N.add_edge("E", 3)

    def test_project_weighted_shared(self):
        edges = [
            ("A", "B", 2),
            ("A", "C", 1),
            ("B", "C", 1),
            ("B", "D", 1),
            ("B", "E", 2),
            ("E", "F", 1),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.weighted_projected_graph(self.G, "ABCDEF")
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

        edges = [
            ("A", "B", 3),
            ("A", "E", 1),
            ("A", "C", 1),
            ("A", "D", 1),
            ("B", "E", 1),
            ("B", "C", 1),
            ("B", "D", 1),
            ("C", "D", 1),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.weighted_projected_graph(self.N, "ABCDE")
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

    def test_project_weighted_newman(self):
        edges = [
            ("A", "B", 1.5),
            ("A", "C", 0.5),
            ("B", "C", 0.5),
            ("B", "D", 1),
            ("B", "E", 2),
            ("E", "F", 1),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.collaboration_weighted_projected_graph(self.G, "ABCDEF")
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

        edges = [
            ("A", "B", 11 / 6.0),
            ("A", "E", 1 / 2.0),
            ("A", "C", 1 / 3.0),
            ("A", "D", 1 / 3.0),
            ("B", "E", 1 / 2.0),
            ("B", "C", 1 / 3.0),
            ("B", "D", 1 / 3.0),
            ("C", "D", 1 / 3.0),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.collaboration_weighted_projected_graph(self.N, "ABCDE")
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

    def test_project_weighted_ratio(self):
        edges = [
            ("A", "B", 2 / 6.0),
            ("A", "C", 1 / 6.0),
            ("B", "C", 1 / 6.0),
            ("B", "D", 1 / 6.0),
            ("B", "E", 2 / 6.0),
            ("E", "F", 1 / 6.0),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.weighted_projected_graph(self.G, "ABCDEF", ratio=True)
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

        edges = [
            ("A", "B", 3 / 3.0),
            ("A", "E", 1 / 3.0),
            ("A", "C", 1 / 3.0),
            ("A", "D", 1 / 3.0),
            ("B", "E", 1 / 3.0),
            ("B", "C", 1 / 3.0),
            ("B", "D", 1 / 3.0),
            ("C", "D", 1 / 3.0),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.weighted_projected_graph(self.N, "ABCDE", ratio=True)
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

    def test_project_weighted_overlap(self):
        edges = [
            ("A", "B", 2 / 2.0),
            ("A", "C", 1 / 1.0),
            ("B", "C", 1 / 1.0),
            ("B", "D", 1 / 1.0),
            ("B", "E", 2 / 3.0),
            ("E", "F", 1 / 1.0),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.overlap_weighted_projected_graph(self.G, "ABCDEF", jaccard=False)
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

        edges = [
            ("A", "B", 3 / 3.0),
            ("A", "E", 1 / 1.0),
            ("A", "C", 1 / 1.0),
            ("A", "D", 1 / 1.0),
            ("B", "E", 1 / 1.0),
            ("B", "C", 1 / 1.0),
            ("B", "D", 1 / 1.0),
            ("C", "D", 1 / 1.0),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.overlap_weighted_projected_graph(self.N, "ABCDE", jaccard=False)
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

    def test_project_weighted_jaccard(self):
        edges = [
            ("A", "B", 2 / 5.0),
            ("A", "C", 1 / 2.0),
            ("B", "C", 1 / 5.0),
            ("B", "D", 1 / 5.0),
            ("B", "E", 2 / 6.0),
            ("E", "F", 1 / 3.0),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.overlap_weighted_projected_graph(self.G, "ABCDEF")
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in list(P.edges()):
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

        edges = [
            ("A", "B", 3 / 3.0),
            ("A", "E", 1 / 3.0),
            ("A", "C", 1 / 3.0),
            ("A", "D", 1 / 3.0),
            ("B", "E", 1 / 3.0),
            ("B", "C", 1 / 3.0),
            ("B", "D", 1 / 3.0),
            ("C", "D", 1 / 1.0),
        ]
        Panswer = nx.Graph()
        Panswer.add_weighted_edges_from(edges)
        P = bipartite.overlap_weighted_projected_graph(self.N, "ABCDE")
        assert edges_equal(list(P.edges()), Panswer.edges())
        for u, v in P.edges():
            assert P[u][v]["weight"] == Panswer[u][v]["weight"]

    def test_generic_weighted_projected_graph_simple(self):
        def shared(G, u, v):
            return len(set(G[u]) & set(G[v]))

        B = nx.path_graph(5)
        G = bipartite.generic_weighted_projected_graph(
            B, [0, 2, 4], weight_function=shared
        )
        assert nodes_equal(list(G), [0, 2, 4])
        assert edges_equal(
            list(G.edges(data=True)),
            [(0, 2, {"weight": 1}), (2, 4, {"weight": 1})],
        )

        G = bipartite.generic_weighted_projected_graph(B, [0, 2, 4])
        assert nodes_equal(list(G), [0, 2, 4])
        assert edges_equal(
            list(G.edges(data=True)),
            [(0, 2, {"weight": 1}), (2, 4, {"weight": 1})],
        )
        B = nx.DiGraph()
        nx.add_path(B, range(5))
        G = bipartite.generic_weighted_projected_graph(B, [0, 2, 4])
        assert nodes_equal(list(G), [0, 2, 4])
        assert edges_equal(
            list(G.edges(data=True)),
            [(0, 2, {"weight": 1}), (2, 4, {"weight": 1})],
            directed=True,
        )

    def test_generic_weighted_projected_graph_custom(self):
        def jaccard(G, u, v):
            unbrs = set(G[u])
            vnbrs = set(G[v])
            return len(unbrs & vnbrs) / len(unbrs | vnbrs)

        def my_weight(G, u, v, weight="weight"):
            w = 0
            for nbr in set(G[u]) & set(G[v]):
                w += G.edges[u, nbr].get(weight, 1) + G.edges[v, nbr].get(weight, 1)
            return w

        B = nx.bipartite.complete_bipartite_graph(2, 2)
        for i, (u, v) in enumerate(B.edges()):
            B.edges[u, v]["weight"] = i + 1
        G = bipartite.generic_weighted_projected_graph(
            B, [0, 1], weight_function=jaccard
        )
        assert edges_equal(list(G.edges(data=True)), [(0, 1, {"weight": 1.0})])
        G = bipartite.generic_weighted_projected_graph(
            B, [0, 1], weight_function=my_weight
        )
        assert edges_equal(list(G.edges(data=True)), [(0, 1, {"weight": 10})])
        G = bipartite.generic_weighted_projected_graph(B, [0, 1])
        assert edges_equal(list(G.edges(data=True)), [(0, 1, {"weight": 2})])

    def test_projection_generator_nodes(self):
        B = nx.path_graph(5)
        nodes = [0, 2, 4]

        P = bipartite.projected_graph(B, (n for n in nodes))
        assert nodes_equal(list(P), nodes)
        assert edges_equal(list(P.edges()), [(0, 2), (2, 4)])

        PM = bipartite.projected_graph(B, (n for n in nodes), multigraph=True)
        assert nodes_equal(list(PM), nodes)
        assert edges_equal(list(PM.edges()), [(0, 2), (2, 4)])

        PW = bipartite.weighted_projected_graph(B, (n for n in nodes))
        assert edges_equal(
            list(PW.edges(data=True)), [(0, 2, {"weight": 1}), (2, 4, {"weight": 1})]
        )
        PWR = bipartite.weighted_projected_graph(B, (n for n in nodes), ratio=True)
        assert edges_equal(
            list(PWR.edges(data=True)),
            [(0, 2, {"weight": 0.5}), (2, 4, {"weight": 0.5})],
        )
        with pytest.raises(nx.NetworkXAlgorithmError):
            bipartite.weighted_projected_graph(
                nx.path_graph(4), (x for x in [1, 2, 3, 3])
            )

        PC = bipartite.collaboration_weighted_projected_graph(B, (n for n in nodes))
        assert edges_equal(
            list(PC.edges(data=True)),
            [(0, 2, {"weight": 1.0}), (2, 4, {"weight": 1.0})],
        )

        POJ = bipartite.overlap_weighted_projected_graph(B, (n for n in nodes))
        assert edges_equal(
            list(POJ.edges(data=True)),
            [(0, 2, {"weight": 0.5}), (2, 4, {"weight": 0.5})],
        )
        PO = bipartite.overlap_weighted_projected_graph(
            B, (n for n in nodes), jaccard=False
        )
        assert edges_equal(
            list(PO.edges(data=True)),
            [(0, 2, {"weight": 1.0}), (2, 4, {"weight": 1.0})],
        )

        PG = bipartite.generic_weighted_projected_graph(B, (n for n in nodes))
        assert edges_equal(
            list(PG.edges(data=True)), [(0, 2, {"weight": 1}), (2, 4, {"weight": 1})]
        )

    def test_directed_collaboration_weighted_projected_graph(self):
        # One-way directed graph with top node k having 3 distinct incident neighbors:
        # 0 -> k -> 2 and 0 -> k -> 3 (plus incoming 4 -> k gives 4 distinct neighbors).
        DG = nx.DiGraph([(0, "k"), ("k", 2), ("k", 3)])
        P = bipartite.collaboration_weighted_projected_graph(DG, [0, 2, 3])
        assert edges_equal(list(P.edges()), [(0, 2), (0, 3)], directed=True)
        assert P[0][2]["weight"] == pytest.approx(0.5)
        assert P[0][3]["weight"] == pytest.approx(0.5)

        DG.add_edge(4, "k")
        P4 = bipartite.collaboration_weighted_projected_graph(DG, [0, 2, 3, 4])
        assert P4[0][2]["weight"] == pytest.approx(1 / 3)
        assert P4[4][2]["weight"] == pytest.approx(1 / 3)
        # Subgraph view preserves exact weights
        P4_view = bipartite.collaboration_weighted_projected_graph(
            DG.subgraph(DG), [0, 2, 3, 4]
        )
        assert P4_view[0][2]["weight"] == pytest.approx(1 / 3)

        # Bidirectional DiGraph matches undirected collaboration weights exactly.
        P_undir = bipartite.collaboration_weighted_projected_graph(self.G, "ABCDEF")
        P_bidir = bipartite.collaboration_weighted_projected_graph(
            self.G.to_directed(), "ABCDEF"
        )
        for u, v, d in P_undir.edges(data=True):
            assert P_bidir[u][v]["weight"] == pytest.approx(d["weight"])
            assert P_bidir[v][u]["weight"] == pytest.approx(d["weight"])

        # MultiGraph and MultiDiGraph raise NetworkXNotImplemented.
        for mg in (nx.MultiGraph([(0, 1), (1, 2)]), nx.MultiDiGraph([(0, 1), (1, 2)])):
            with pytest.raises(nx.NetworkXNotImplemented):
                bipartite.collaboration_weighted_projected_graph(mg, [0, 2])

    def test_directed_collaboration_hub_degree_caching(self):
        # Hub with pure incoming, pure outgoing, and mutual edges:
        # 7 distinct incident neighbors -> weight 1 / (7 - 1) = 1 / 6.
        in_nodes = ["in_0", "in_1", "in_2"]
        out_nodes = ["out_0", "out_1"]
        both_nodes = ["both_0", "both_1"]
        nodes = in_nodes + out_nodes + both_nodes

        B = nx.DiGraph()
        B.add_edges_from((u, "hub") for u in in_nodes + both_nodes)
        B.add_edges_from(("hub", v) for v in out_nodes + both_nodes)

        P = bipartite.collaboration_weighted_projected_graph(B, nodes)
        expected_edges = {
            (u, v)
            for u in in_nodes + both_nodes
            for v in out_nodes + both_nodes
            if u != v
        }
        assert set(P.edges()) == expected_edges
        for u, v in expected_edges:
            assert P[u][v]["weight"] == pytest.approx(1 / 6)

        # Adding a self-loop on "hub" increases its distinct neighbor count by 1
        # (counted once, matching undirected len(B["hub"])), so deg = 8 -> 1 / 7.
        # Adding a second hub ("hub2", deg = 2) verifies summation across hubs.
        B.add_edge("hub", "hub")
        B.add_edges_from([("in_0", "hub2"), ("hub2", "out_0")])
        for G_in in (B, B.subgraph(B)):
            P_loop = bipartite.collaboration_weighted_projected_graph(G_in, nodes)
            assert P_loop["in_0"]["out_0"]["weight"] == pytest.approx(1 / 7 + 1.0)
            for u, v in expected_edges - {("in_0", "out_0")}:
                assert P_loop[u][v]["weight"] == pytest.approx(1 / 7)
            assert P_loop["in_0"]["hub"]["weight"] == pytest.approx(1 / 7)

        # Verify directed hub degree is cached once per hub rather than recomputed
        # for each of the O(m^2) projected (u, v) pairs.
        hub_lookups_per_call = []

        class CountingPredDiGraph(nx.DiGraph):
            @property
            def pred(self):
                call_idx = len(hub_lookups_per_call)
                hub_lookups_per_call.append(0)

                class CountingAdjacencyView(AdjacencyView):
                    def __getitem__(self, name):
                        if name == "hub":
                            hub_lookups_per_call[call_idx] += 1
                        return super().__getitem__(name)

                return CountingAdjacencyView(self._pred)

        m = 20
        H = CountingPredDiGraph()
        H.add_edges_from((i, "hub") for i in range(m))
        H.add_edges_from(("hub", m + j) for j in range(m))
        H.add_edge("hub", 0)  # mutual edge 0 <-> hub
        PH = bipartite.collaboration_weighted_projected_graph(H, range(2 * m))
        # 20 incoming * (20 outgoing + node 0) minus (0, 0) = 419 directed edges
        assert PH.number_of_edges() == m * (m + 1) - 1
        for _, _, data in PH.edges(data=True):
            assert data["weight"] == pytest.approx(1 / (2 * m - 1))
        assert hub_lookups_per_call
        assert hub_lookups_per_call == [1] * len(hub_lookups_per_call)
