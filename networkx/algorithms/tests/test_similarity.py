import pytest

import networkx as nx
from networkx.algorithms.similarity import (
    graph_edit_distance,
    optimal_edit_paths,
    optimize_graph_edit_distance,
)
from networkx.generators.classic import (
    circular_ladder_graph,
    cycle_graph,
    path_graph,
    wheel_graph,
)


@pytest.mark.parametrize("source", (10, "foo"))
def test_generate_random_paths_source_not_in_G(source):
    pytest.importorskip("numpy")
    G = nx.complete_graph(5)
    # No exception at generator construction time
    path_gen = nx.generate_random_paths(G, sample_size=3, source=source)
    with pytest.raises(nx.NodeNotFound, match="Initial node.*not in G"):
        next(path_gen)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_generate_random_paths_with_isolated_nodes():
    pytest.importorskip("numpy")
    G = nx.Graph()
    G.add_nodes_from([0, 1, 2])
    G.add_edge(0, 1)

    # Connected source node
    paths = list(nx.generate_random_paths(G, 2, path_length=2, source=0, seed=42))
    assert len(paths) == 2
    assert all(len(path) == 3 for path in paths)
    assert all(path[0] == 0 for path in paths)

    # Isolated source node
    path_gen = nx.generate_random_paths(G, 2, path_length=2, source=2, seed=42)
    with pytest.raises(ValueError, match="probabilities contain NaN"):
        list(path_gen)

    # Random source that might pick isolated node
    path_gen = nx.generate_random_paths(G, 2, path_length=2, seed=42)
    with pytest.raises(ValueError, match="probabilities contain NaN"):
        list(path_gen)


def nmatch(n1, n2):
    return n1 == n2


def ematch(e1, e2):
    return e1 == e2


def getCanonical():
    G = nx.Graph()
    G.add_node("A", label="A")
    G.add_node("B", label="B")
    G.add_node("C", label="C")
    G.add_node("D", label="D")
    G.add_edge("A", "B", label="a-b")
    G.add_edge("B", "C", label="b-c")
    G.add_edge("B", "D", label="b-d")
    return G


class TestSimilarity:
    @classmethod
    def setup_class(cls):
        global np
        np = pytest.importorskip("numpy")
        pytest.importorskip("scipy")

    def test_graph_edit_distance_roots_and_timeout(self):
        G0 = nx.star_graph(5)
        G1 = G0.copy()
        pytest.raises(ValueError, graph_edit_distance, G0, G1, roots=[2])
        pytest.raises(ValueError, graph_edit_distance, G0, G1, roots=[2, 3, 4])
        pytest.raises(nx.NodeNotFound, graph_edit_distance, G0, G1, roots=(9, 3))
        pytest.raises(nx.NodeNotFound, graph_edit_distance, G0, G1, roots=(3, 9))
        pytest.raises(nx.NodeNotFound, graph_edit_distance, G0, G1, roots=(9, 9))
        assert graph_edit_distance(G0, G1, roots=(1, 2)) == 0
        assert graph_edit_distance(G0, G1, roots=(0, 1)) == 8
        assert graph_edit_distance(G0, G1, roots=(1, 2), timeout=5) == 0
        assert graph_edit_distance(G0, G1, roots=(0, 1), timeout=5) == 8
        assert graph_edit_distance(G0, G1, roots=(0, 1), timeout=0.0001) is None
        # test raise on 0 timeout
        pytest.raises(nx.NetworkXError, graph_edit_distance, G0, G1, timeout=0)

    def test_graph_edit_distance(self):
        G0 = nx.Graph()
        G1 = path_graph(6)
        G2 = cycle_graph(6)
        G3 = wheel_graph(7)

        assert graph_edit_distance(G0, G0) == 0
        assert graph_edit_distance(G0, G1) == 11
        assert graph_edit_distance(G1, G0) == 11
        assert graph_edit_distance(G0, G2) == 12
        assert graph_edit_distance(G2, G0) == 12
        assert graph_edit_distance(G0, G3) == 19
        assert graph_edit_distance(G3, G0) == 19

        assert graph_edit_distance(G1, G1) == 0
        assert graph_edit_distance(G1, G2) == 1
        assert graph_edit_distance(G2, G1) == 1
        assert graph_edit_distance(G1, G3) == 8
        assert graph_edit_distance(G3, G1) == 8

        assert graph_edit_distance(G2, G2) == 0
        assert graph_edit_distance(G2, G3) == 7
        assert graph_edit_distance(G3, G2) == 7

        assert graph_edit_distance(G3, G3) == 0

    def test_graph_edit_distance_node_match(self):
        G1 = cycle_graph(5)
        G2 = cycle_graph(5)
        for n, attr in G1.nodes.items():
            attr["color"] = "red" if n % 2 == 0 else "blue"
        for n, attr in G2.nodes.items():
            attr["color"] = "red" if n % 2 == 1 else "blue"
        assert graph_edit_distance(G1, G2) == 0
        assert (
            graph_edit_distance(
                G1, G2, node_match=lambda n1, n2: n1["color"] == n2["color"]
            )
            == 1
        )

    def test_graph_edit_distance_edge_match(self):
        G1 = path_graph(6)
        G2 = path_graph(6)
        for e, attr in G1.edges.items():
            attr["color"] = "red" if min(e) % 2 == 0 else "blue"
        for e, attr in G2.edges.items():
            attr["color"] = "red" if min(e) // 3 == 0 else "blue"
        assert graph_edit_distance(G1, G2) == 0
        assert (
            graph_edit_distance(
                G1, G2, edge_match=lambda e1, e2: e1["color"] == e2["color"]
            )
            == 2
        )

    def test_graph_edit_distance_node_cost(self):
        G1 = path_graph(6)
        G2 = path_graph(6)
        for n, attr in G1.nodes.items():
            attr["color"] = "red" if n % 2 == 0 else "blue"
        for n, attr in G2.nodes.items():
            attr["color"] = "red" if n % 2 == 1 else "blue"

        def node_subst_cost(uattr, vattr):
            if uattr["color"] == vattr["color"]:
                return 1
            else:
                return 10

        def node_del_cost(attr):
            if attr["color"] == "blue":
                return 20
            else:
                return 50

        def node_ins_cost(attr):
            if attr["color"] == "blue":
                return 40
            else:
                return 100

        assert (
            graph_edit_distance(
                G1,
                G2,
                node_subst_cost=node_subst_cost,
                node_del_cost=node_del_cost,
                node_ins_cost=node_ins_cost,
            )
            == 6
        )

    def test_graph_edit_distance_edge_cost(self):
        G1 = path_graph(6)
        G2 = path_graph(6)
        for e, attr in G1.edges.items():
            attr["color"] = "red" if min(e) % 2 == 0 else "blue"
        for e, attr in G2.edges.items():
            attr["color"] = "red" if min(e) // 3 == 0 else "blue"

        def edge_subst_cost(gattr, hattr):
            if gattr["color"] == hattr["color"]:
                return 0.01
            else:
                return 0.1

        def edge_del_cost(attr):
            if attr["color"] == "blue":
                return 0.2
            else:
                return 0.5

        def edge_ins_cost(attr):
            if attr["color"] == "blue":
                return 0.4
            else:
                return 1.0

        assert (
            graph_edit_distance(
                G1,
                G2,
                edge_subst_cost=edge_subst_cost,
                edge_del_cost=edge_del_cost,
                edge_ins_cost=edge_ins_cost,
            )
            == 0.23
        )

    def test_graph_edit_distance_upper_bound(self):
        G1 = circular_ladder_graph(2)
        G2 = circular_ladder_graph(6)
        assert graph_edit_distance(G1, G2, upper_bound=5) is None
        assert graph_edit_distance(G1, G2, upper_bound=24) == 22
        assert graph_edit_distance(G1, G2) == 22

    def test_optimal_edit_paths(self):
        G1 = path_graph(3)
        G2 = cycle_graph(3)
        paths, cost = optimal_edit_paths(G1, G2)
        assert cost == 1
        assert len(paths) == 6

        def canonical(vertex_path, edge_path):
            return (
                tuple(sorted(vertex_path)),
                tuple(sorted(edge_path, key=lambda x: (None in x, x))),
            )

        expected_paths = [
            (
                [(0, 0), (1, 1), (2, 2)],
                [((0, 1), (0, 1)), ((1, 2), (1, 2)), (None, (0, 2))],
            ),
            (
                [(0, 0), (1, 2), (2, 1)],
                [((0, 1), (0, 2)), ((1, 2), (1, 2)), (None, (0, 1))],
            ),
            (
                [(0, 1), (1, 0), (2, 2)],
                [((0, 1), (0, 1)), ((1, 2), (0, 2)), (None, (1, 2))],
            ),
            (
                [(0, 1), (1, 2), (2, 0)],
                [((0, 1), (1, 2)), ((1, 2), (0, 2)), (None, (0, 1))],
            ),
            (
                [(0, 2), (1, 0), (2, 1)],
                [((0, 1), (0, 2)), ((1, 2), (0, 1)), (None, (1, 2))],
            ),
            (
                [(0, 2), (1, 1), (2, 0)],
                [((0, 1), (1, 2)), ((1, 2), (0, 1)), (None, (0, 2))],
            ),
        ]
        assert {canonical(*p) for p in paths} == {canonical(*p) for p in expected_paths}

    def test_optimize_graph_edit_distance(self):
        G1 = circular_ladder_graph(2)
        G2 = circular_ladder_graph(6)
        bestcost = 1000
        for cost in optimize_graph_edit_distance(G1, G2):
            assert cost < bestcost
            bestcost = cost
        assert bestcost == 22

    # def test_graph_edit_distance_bigger(self):
    #     G1 = circular_ladder_graph(12)
    #     G2 = circular_ladder_graph(16)
    #     assert_equal(graph_edit_distance(G1, G2), 22)

    def test_selfloops(self):
        G0 = nx.Graph()
        G1 = nx.Graph()
        G1.add_edges_from((("A", "A"), ("A", "B")))
        G2 = nx.Graph()
        G2.add_edges_from((("A", "B"), ("B", "B")))
        G3 = nx.Graph()
        G3.add_edges_from((("A", "A"), ("A", "B"), ("B", "B")))

        assert graph_edit_distance(G0, G0) == 0
        assert graph_edit_distance(G0, G1) == 4
        assert graph_edit_distance(G1, G0) == 4
        assert graph_edit_distance(G0, G2) == 4
        assert graph_edit_distance(G2, G0) == 4
        assert graph_edit_distance(G0, G3) == 5
        assert graph_edit_distance(G3, G0) == 5

        assert graph_edit_distance(G1, G1) == 0
        assert graph_edit_distance(G1, G2) == 0
        assert graph_edit_distance(G2, G1) == 0
        assert graph_edit_distance(G1, G3) == 1
        assert graph_edit_distance(G3, G1) == 1

        assert graph_edit_distance(G2, G2) == 0
        assert graph_edit_distance(G2, G3) == 1
        assert graph_edit_distance(G3, G2) == 1

        assert graph_edit_distance(G3, G3) == 0

    def test_digraph(self):
        G0 = nx.DiGraph()
        G1 = nx.DiGraph()
        G1.add_edges_from((("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")))
        G2 = nx.DiGraph()
        G2.add_edges_from((("A", "B"), ("B", "C"), ("C", "D"), ("A", "D")))
        G3 = nx.DiGraph()
        G3.add_edges_from((("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")))

        assert graph_edit_distance(G0, G0) == 0
        assert graph_edit_distance(G0, G1) == 8
        assert graph_edit_distance(G1, G0) == 8
        assert graph_edit_distance(G0, G2) == 8
        assert graph_edit_distance(G2, G0) == 8
        assert graph_edit_distance(G0, G3) == 8
        assert graph_edit_distance(G3, G0) == 8

        assert graph_edit_distance(G1, G1) == 0
        assert graph_edit_distance(G1, G2) == 2
        assert graph_edit_distance(G2, G1) == 2
        assert graph_edit_distance(G1, G3) == 4
        assert graph_edit_distance(G3, G1) == 4

        assert graph_edit_distance(G2, G2) == 0
        assert graph_edit_distance(G2, G3) == 2
        assert graph_edit_distance(G3, G2) == 2

        assert graph_edit_distance(G3, G3) == 0

    def test_multigraph(self):
        G0 = nx.MultiGraph()
        G1 = nx.MultiGraph()
        G1.add_edges_from((("A", "B"), ("B", "C"), ("A", "C")))
        G2 = nx.MultiGraph()
        G2.add_edges_from((("A", "B"), ("B", "C"), ("B", "C"), ("A", "C")))
        G3 = nx.MultiGraph()
        G3.add_edges_from((("A", "B"), ("B", "C"), ("A", "C"), ("A", "C"), ("A", "C")))

        assert graph_edit_distance(G0, G0) == 0
        assert graph_edit_distance(G0, G1) == 6
        assert graph_edit_distance(G1, G0) == 6
        assert graph_edit_distance(G0, G2) == 7
        assert graph_edit_distance(G2, G0) == 7
        assert graph_edit_distance(G0, G3) == 8
        assert graph_edit_distance(G3, G0) == 8

        assert graph_edit_distance(G1, G1) == 0
        assert graph_edit_distance(G1, G2) == 1
        assert graph_edit_distance(G2, G1) == 1
        assert graph_edit_distance(G1, G3) == 2
        assert graph_edit_distance(G3, G1) == 2

        assert graph_edit_distance(G2, G2) == 0
        assert graph_edit_distance(G2, G3) == 1
        assert graph_edit_distance(G3, G2) == 1

        assert graph_edit_distance(G3, G3) == 0

    def test_multidigraph(self):
        G1 = nx.MultiDiGraph()
        G1.add_edges_from(
            (
                ("hardware", "kernel"),
                ("kernel", "hardware"),
                ("kernel", "userspace"),
                ("userspace", "kernel"),
            )
        )
        G2 = nx.MultiDiGraph()
        G2.add_edges_from(
            (
                ("winter", "spring"),
                ("spring", "summer"),
                ("summer", "autumn"),
                ("autumn", "winter"),
            )
        )

        assert graph_edit_distance(G1, G2) == 5
        assert graph_edit_distance(G2, G1) == 5

    # by https://github.com/jfbeaumont
    def testCopy(self):
        G = nx.Graph()
        G.add_node("A", label="A")
        G.add_node("B", label="B")
        G.add_edge("A", "B", label="a-b")
        assert (
            graph_edit_distance(G, G.copy(), node_match=nmatch, edge_match=ematch) == 0
        )

    def testSame(self):
        G1 = nx.Graph()
        G1.add_node("A", label="A")
        G1.add_node("B", label="B")
        G1.add_edge("A", "B", label="a-b")
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_edge("A", "B", label="a-b")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 0

    def testOneEdgeLabelDiff(self):
        G1 = nx.Graph()
        G1.add_node("A", label="A")
        G1.add_node("B", label="B")
        G1.add_edge("A", "B", label="a-b")
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_edge("A", "B", label="bad")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 1

    def testOneNodeLabelDiff(self):
        G1 = nx.Graph()
        G1.add_node("A", label="A")
        G1.add_node("B", label="B")
        G1.add_edge("A", "B", label="a-b")
        G2 = nx.Graph()
        G2.add_node("A", label="Z")
        G2.add_node("B", label="B")
        G2.add_edge("A", "B", label="a-b")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 1

    def testOneExtraNode(self):
        G1 = nx.Graph()
        G1.add_node("A", label="A")
        G1.add_node("B", label="B")
        G1.add_edge("A", "B", label="a-b")
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_edge("A", "B", label="a-b")
        G2.add_node("C", label="C")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 1

    def testOneExtraEdge(self):
        G1 = nx.Graph()
        G1.add_node("A", label="A")
        G1.add_node("B", label="B")
        G1.add_node("C", label="C")
        G1.add_node("C", label="C")
        G1.add_edge("A", "B", label="a-b")
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("C", label="C")
        G2.add_edge("A", "B", label="a-b")
        G2.add_edge("A", "C", label="a-c")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 1

    def testOneExtraNodeAndEdge(self):
        G1 = nx.Graph()
        G1.add_node("A", label="A")
        G1.add_node("B", label="B")
        G1.add_edge("A", "B", label="a-b")
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("C", label="C")
        G2.add_edge("A", "B", label="a-b")
        G2.add_edge("A", "C", label="a-c")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 2

    def testGraph1(self):
        G1 = getCanonical()
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("D", label="D")
        G2.add_node("E", label="E")
        G2.add_edge("A", "B", label="a-b")
        G2.add_edge("B", "D", label="b-d")
        G2.add_edge("D", "E", label="d-e")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 3

    def testGraph2(self):
        G1 = getCanonical()
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("C", label="C")
        G2.add_node("D", label="D")
        G2.add_node("E", label="E")
        G2.add_edge("A", "B", label="a-b")
        G2.add_edge("B", "C", label="b-c")
        G2.add_edge("C", "D", label="c-d")
        G2.add_edge("C", "E", label="c-e")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 4

    def testGraph3(self):
        G1 = getCanonical()
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("C", label="C")
        G2.add_node("D", label="D")
        G2.add_node("E", label="E")
        G2.add_node("F", label="F")
        G2.add_node("G", label="G")
        G2.add_edge("A", "C", label="a-c")
        G2.add_edge("A", "D", label="a-d")
        G2.add_edge("D", "E", label="d-e")
        G2.add_edge("D", "F", label="d-f")
        G2.add_edge("D", "G", label="d-g")
        G2.add_edge("E", "B", label="e-b")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 12

    def testGraph4(self):
        G1 = getCanonical()
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("C", label="C")
        G2.add_node("D", label="D")
        G2.add_edge("A", "B", label="a-b")
        G2.add_edge("B", "C", label="b-c")
        G2.add_edge("C", "D", label="c-d")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 2

    def testGraph4_a(self):
        G1 = getCanonical()
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("C", label="C")
        G2.add_node("D", label="D")
        G2.add_edge("A", "B", label="a-b")
        G2.add_edge("B", "C", label="b-c")
        G2.add_edge("A", "D", label="a-d")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 2

    def testGraph4_b(self):
        G1 = getCanonical()
        G2 = nx.Graph()
        G2.add_node("A", label="A")
        G2.add_node("B", label="B")
        G2.add_node("C", label="C")
        G2.add_node("D", label="D")
        G2.add_edge("A", "B", label="a-b")
        G2.add_edge("B", "C", label="b-c")
        G2.add_edge("B", "D", label="bad")
        assert graph_edit_distance(G1, G2, node_match=nmatch, edge_match=ematch) == 1

    # note: nx.simrank_similarity_numpy not included because returns np.array
    simrank_algs = [
        nx.simrank_similarity,
        nx.algorithms.similarity._simrank_similarity_python,
    ]

    @pytest.mark.parametrize("simrank_similarity", simrank_algs)
    def test_simrank_no_source_no_target(self, simrank_similarity):
        G = nx.cycle_graph(5)
        expected = {
            0: {
                0: 1,
                1: 0.3951219505902448,
                2: 0.5707317069281646,
                3: 0.5707317069281646,
                4: 0.3951219505902449,
            },
            1: {
                0: 0.3951219505902448,
                1: 1,
                2: 0.3951219505902449,
                3: 0.5707317069281646,
                4: 0.5707317069281646,
            },
            2: {
                0: 0.5707317069281646,
                1: 0.3951219505902449,
                2: 1,
                3: 0.3951219505902449,
                4: 0.5707317069281646,
            },
            3: {
                0: 0.5707317069281646,
                1: 0.5707317069281646,
                2: 0.3951219505902449,
                3: 1,
                4: 0.3951219505902449,
            },
            4: {
                0: 0.3951219505902449,
                1: 0.5707317069281646,
                2: 0.5707317069281646,
                3: 0.3951219505902449,
                4: 1,
            },
        }
        actual = simrank_similarity(G)
        for k, v in expected.items():
            assert v == pytest.approx(actual[k], abs=1e-2)

        # For a DiGraph test, use the first graph from the paper cited in
        # the docs: https://dl.acm.org/doi/pdf/10.1145/775047.775126
        G = nx.DiGraph()
        G.add_node(0, label="Univ")
        G.add_node(1, label="ProfA")
        G.add_node(2, label="ProfB")
        G.add_node(3, label="StudentA")
        G.add_node(4, label="StudentB")
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4), (4, 2), (3, 0)])

        expected = {
            0: {0: 1, 1: 0.0, 2: 0.1323363991265798, 3: 0.0, 4: 0.03387811817640443},
            1: {0: 0.0, 1: 1, 2: 0.4135512472705618, 3: 0.0, 4: 0.10586911930126384},
            2: {
                0: 0.1323363991265798,
                1: 0.4135512472705618,
                2: 1,
                3: 0.04234764772050554,
                4: 0.08822426608438655,
            },
            3: {0: 0.0, 1: 0.0, 2: 0.04234764772050554, 3: 1, 4: 0.3308409978164495},
            4: {
                0: 0.03387811817640443,
                1: 0.10586911930126384,
                2: 0.08822426608438655,
                3: 0.3308409978164495,
                4: 1,
            },
        }
        # Use the importance_factor from the paper to get the same numbers.
        actual = simrank_similarity(G, importance_factor=0.8)
        for k, v in expected.items():
            assert v == pytest.approx(actual[k], abs=1e-2)

    @pytest.mark.parametrize("simrank_similarity", simrank_algs)
    def test_simrank_source_no_target(self, simrank_similarity):
        G = nx.cycle_graph(5)
        expected = {
            0: 1,
            1: 0.3951219505902448,
            2: 0.5707317069281646,
            3: 0.5707317069281646,
            4: 0.3951219505902449,
        }
        actual = simrank_similarity(G, source=0)
        assert expected == pytest.approx(actual, abs=1e-2)

        # For a DiGraph test, use the first graph from the paper cited in
        # the docs: https://dl.acm.org/doi/pdf/10.1145/775047.775126
        G = nx.DiGraph()
        G.add_node(0, label="Univ")
        G.add_node(1, label="ProfA")
        G.add_node(2, label="ProfB")
        G.add_node(3, label="StudentA")
        G.add_node(4, label="StudentB")
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4), (4, 2), (3, 0)])

        expected = {0: 1, 1: 0.0, 2: 0.1323363991265798, 3: 0.0, 4: 0.03387811817640443}
        # Use the importance_factor from the paper to get the same numbers.
        actual = simrank_similarity(G, importance_factor=0.8, source=0)
        assert expected == pytest.approx(actual, abs=1e-2)

    @pytest.mark.parametrize("simrank_similarity", simrank_algs)
    def test_simrank_noninteger_nodes(self, simrank_similarity):
        G = nx.cycle_graph(5)
        G = nx.relabel_nodes(G, dict(enumerate("abcde")))
        expected = {
            "a": 1,
            "b": 0.3951219505902448,
            "c": 0.5707317069281646,
            "d": 0.5707317069281646,
            "e": 0.3951219505902449,
        }
        actual = simrank_similarity(G, source="a")
        assert expected == pytest.approx(actual, abs=1e-2)

        # For a DiGraph test, use the first graph from the paper cited in
        # the docs: https://dl.acm.org/doi/pdf/10.1145/775047.775126
        G = nx.DiGraph()
        G.add_node(0, label="Univ")
        G.add_node(1, label="ProfA")
        G.add_node(2, label="ProfB")
        G.add_node(3, label="StudentA")
        G.add_node(4, label="StudentB")
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4), (4, 2), (3, 0)])
        node_labels = dict(enumerate(nx.get_node_attributes(G, "label").values()))
        G = nx.relabel_nodes(G, node_labels)

        expected = {
            "Univ": 1,
            "ProfA": 0.0,
            "ProfB": 0.1323363991265798,
            "StudentA": 0.0,
            "StudentB": 0.03387811817640443,
        }
        # Use the importance_factor from the paper to get the same numbers.
        actual = simrank_similarity(G, importance_factor=0.8, source="Univ")
        assert expected == pytest.approx(actual, abs=1e-2)

    @pytest.mark.parametrize("simrank_similarity", simrank_algs)
    def test_simrank_source_and_target(self, simrank_similarity):
        G = nx.cycle_graph(5)
        expected = 1
        actual = simrank_similarity(G, source=0, target=0)
        assert expected == pytest.approx(actual, abs=1e-2)

        # For a DiGraph test, use the first graph from the paper cited in
        # the docs: https://dl.acm.org/doi/pdf/10.1145/775047.775126
        G = nx.DiGraph()
        G.add_node(0, label="Univ")
        G.add_node(1, label="ProfA")
        G.add_node(2, label="ProfB")
        G.add_node(3, label="StudentA")
        G.add_node(4, label="StudentB")
        G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4), (4, 2), (3, 0)])

        expected = 0.1323363991265798
        # Use the importance_factor from the paper to get the same numbers.
        # Use the pair (0,2) because (0,0) and (0,1) have trivial results.
        actual = simrank_similarity(G, importance_factor=0.8, source=0, target=2)
        assert expected == pytest.approx(actual, abs=1e-5)

    @pytest.mark.parametrize("alg", simrank_algs)
    def test_simrank_max_iterations(self, alg):
        G = nx.cycle_graph(5)
        pytest.raises(nx.ExceededMaxIterations, alg, G, max_iterations=10)

    def test_simrank_source_not_found(self):
        G = nx.cycle_graph(5)
        with pytest.raises(nx.NodeNotFound, match="Source node 10 not in G"):
            nx.simrank_similarity(G, source=10)

    def test_simrank_target_not_found(self):
        G = nx.cycle_graph(5)
        with pytest.raises(nx.NodeNotFound, match="Target node 10 not in G"):
            nx.simrank_similarity(G, target=10)

    def test_simrank_between_versions(self):
        G = nx.cycle_graph(5)
        # _python tolerance 1e-4
        expected_python_tol4 = {
            0: 1,
            1: 0.394512499239852,
            2: 0.5703550452791322,
            3: 0.5703550452791323,
            4: 0.394512499239852,
        }
        # _numpy tolerance 1e-4
        expected_numpy_tol4 = {
            0: 1.0,
            1: 0.3947180735764555,
            2: 0.570482097206368,
            3: 0.570482097206368,
            4: 0.3947180735764555,
        }
        actual = nx.simrank_similarity(G, source=0)
        assert expected_numpy_tol4 == pytest.approx(actual, abs=1e-7)
        # versions differ at 1e-4 level but equal at 1e-3
        assert expected_python_tol4 != pytest.approx(actual, abs=1e-4)
        assert expected_python_tol4 == pytest.approx(actual, abs=1e-3)

        actual = nx.similarity._simrank_similarity_python(G, source=0)
        assert expected_python_tol4 == pytest.approx(actual, abs=1e-7)
        # versions differ at 1e-4 level but equal at 1e-3
        assert expected_numpy_tol4 != pytest.approx(actual, abs=1e-4)
        assert expected_numpy_tol4 == pytest.approx(actual, abs=1e-3)

    def test_simrank_numpy_no_source_no_target(self):
        G = nx.cycle_graph(5)
        expected = np.array(
            [
                [
                    1.0,
                    0.3947180735764555,
                    0.570482097206368,
                    0.570482097206368,
                    0.3947180735764555,
                ],
                [
                    0.3947180735764555,
                    1.0,
                    0.3947180735764555,
                    0.570482097206368,
                    0.570482097206368,
                ],
                [
                    0.570482097206368,
                    0.3947180735764555,
                    1.0,
                    0.3947180735764555,
                    0.570482097206368,
                ],
                [
                    0.570482097206368,
                    0.570482097206368,
                    0.3947180735764555,
                    1.0,
                    0.3947180735764555,
                ],
                [
                    0.3947180735764555,
                    0.570482097206368,
                    0.570482097206368,
                    0.3947180735764555,
                    1.0,
                ],
            ]
        )
        actual = nx.similarity._simrank_similarity_numpy(G)
        np.testing.assert_allclose(expected, actual, atol=1e-7)

    def test_simrank_numpy_source_no_target(self):
        G = nx.cycle_graph(5)
        expected = np.array(
            [
                1.0,
                0.3947180735764555,
                0.570482097206368,
                0.570482097206368,
                0.3947180735764555,
            ]
        )
        actual = nx.similarity._simrank_similarity_numpy(G, source=0)
        np.testing.assert_allclose(expected, actual, atol=1e-7)

    def test_simrank_numpy_source_and_target(self):
        G = nx.cycle_graph(5)
        expected = 1.0
        actual = nx.similarity._simrank_similarity_numpy(G, source=0, target=0)
        np.testing.assert_allclose(expected, actual, atol=1e-7)

    def test_panther_similarity_unweighted(self):
        G = nx.Graph()
        G.add_edge(0, 1)
        G.add_edge(0, 2)
        G.add_edge(0, 3)
        G.add_edge(1, 2)
        G.add_edge(2, 4)
        expected = {3: 0.5, 2: 0.5, 1: 0.5, 4: 0.125}
        sim = nx.panther_similarity(G, 0, path_length=2, seed=42)
        assert sim == expected

    def test_panther_similarity_weighted(self):
        G = nx.Graph()
        G.add_edge("v1", "v2", w=5)
        G.add_edge("v1", "v3", w=1)
        G.add_edge("v1", "v4", w=2)
        G.add_edge("v2", "v3", w=0.1)
        G.add_edge("v3", "v5", w=1)
        expected = {"v3": 0.75, "v4": 0.5, "v2": 0.5, "v5": 0.25}
        sim = nx.panther_similarity(G, "v1", path_length=2, weight="w", seed=42)
        assert sim == expected

    def test_panther_similarity_source_not_found(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 2), (2, 4)])
        with pytest.raises(nx.NodeNotFound, match="Source node 10 not in G"):
            nx.panther_similarity(G, source=10)

    def test_panther_similarity_isolated(self):
        G = nx.Graph()
        G.add_nodes_from(range(5))
        with pytest.raises(
            nx.NetworkXUnfeasible,
            match="Panther similarity is not defined for the isolated source node 1.",
        ):
            nx.panther_similarity(G, source=1)

    @pytest.mark.parametrize("num_paths", (1, 3, 10))
    @pytest.mark.parametrize("source", (0, 1))
    def test_generate_random_paths_with_start(self, num_paths, source):
        G = nx.Graph([(0, 1), (0, 2), (0, 3), (1, 2), (2, 4)])
        index_map = {}

        path_gen = nx.generate_random_paths(
            G,
            num_paths,
            path_length=2,
            index_map=index_map,
            source=source,
        )
        paths = list(path_gen)

        # There should be num_paths paths
        assert len(paths) == num_paths
        # And they should all start with `source`
        assert all(p[0] == source for p in paths)
        # The index_map for the `source` node should contain the indices for
        # all of the generated paths.
        assert sorted(index_map[source]) == list(range(num_paths))

    def test_generate_random_paths_unweighted(self):
        index_map = {}
        num_paths = 10
        path_length = 2
        G = nx.Graph()
        G.add_edge(0, 1)
        G.add_edge(0, 2)
        G.add_edge(0, 3)
        G.add_edge(1, 2)
        G.add_edge(2, 4)
        paths = nx.generate_random_paths(
            G, num_paths, path_length=path_length, index_map=index_map, seed=42
        )
        expected_paths = [
            [3, 0, 3],
            [4, 2, 1],
            [2, 1, 0],
            [2, 0, 3],
            [3, 0, 1],
            [3, 0, 1],
            [4, 2, 0],
            [2, 1, 0],
            [3, 0, 2],
            [2, 1, 2],
        ]
        expected_map = {
            0: {0, 2, 3, 4, 5, 6, 7, 8},
            1: {1, 2, 4, 5, 7, 9},
            2: {1, 2, 3, 6, 7, 8, 9},
            3: {0, 3, 4, 5, 8},
            4: {1, 6},
        }

        assert expected_paths == list(paths)
        assert expected_map == index_map

    def test_generate_random_paths_weighted(self):
        index_map = {}
        num_paths = 10
        path_length = 6
        G = nx.Graph()
        G.add_edge("a", "b", weight=0.6)
        G.add_edge("a", "c", weight=0.2)
        G.add_edge("c", "d", weight=0.1)
        G.add_edge("c", "e", weight=0.7)
        G.add_edge("c", "f", weight=0.9)
        G.add_edge("a", "d", weight=0.3)
        paths = nx.generate_random_paths(
            G, num_paths, path_length=path_length, index_map=index_map, seed=42
        )

        expected_paths = [
            ["d", "c", "f", "c", "d", "a", "b"],
            ["e", "c", "f", "c", "f", "c", "e"],
            ["d", "a", "b", "a", "b", "a", "c"],
            ["b", "a", "d", "a", "b", "a", "b"],
            ["d", "a", "b", "a", "b", "a", "d"],
            ["d", "a", "b", "a", "b", "a", "c"],
            ["d", "a", "b", "a", "b", "a", "b"],
            ["f", "c", "f", "c", "f", "c", "e"],
            ["d", "a", "d", "a", "b", "a", "b"],
            ["e", "c", "f", "c", "e", "c", "d"],
        ]
        expected_map = {
            "d": {0, 2, 3, 4, 5, 6, 8, 9},
            "c": {0, 1, 2, 5, 7, 9},
            "f": {0, 1, 9, 7},
            "a": {0, 2, 3, 4, 5, 6, 8},
            "b": {0, 2, 3, 4, 5, 6, 8},
            "e": {1, 9, 7},
        }

        assert expected_paths == list(paths)
        assert expected_map == index_map

    def test_one_node_one_loop_and_empty_graph(self):
        G1 = nx.DiGraph([(0, 0)])
        G2 = nx.DiGraph()
        assert nx.graph_edit_distance(G1, G2) == 2

    def test_one_node_two_loops_and_empty_graph(self):
        G1 = nx.MultiDiGraph([(0, 0), (0, 0)])
        assert nx.graph_edit_distance(G1, nx.DiGraph()) == 3
        assert nx.graph_edit_distance(G1, nx.MultiDiGraph()) == 3

    def test_two_directed_loops(self):
        G = nx.DiGraph([(0, 0), (1, 1)])
        assert nx.graph_edit_distance(G, nx.DiGraph()) == 4

    def test_symmetry_with_custom_matching(self):
        """G2 has edge (a,b) and G3 has edge (a,a) but node order for G2 is (a,b)
        while for G3 it is (b,a)"""

        a, b = "A", "B"
        G2 = nx.Graph()
        G2.add_nodes_from((a, b))
        G2.add_edges_from([(a, b)])
        G3 = nx.Graph()
        G3.add_nodes_from((b, a))
        G3.add_edges_from([(a, a)])
        for G in (G2, G3):
            for n in G:
                G.nodes[n]["attr"] = n
            for e in G.edges:
                G.edges[e]["attr"] = e

        def user_match(x, y):
            return x == y

        # A non-loop edge (A, B) cannot be substituted for a self-loop (A, A);
        # transforming G2 to G3 requires deleting (A, B) and inserting (A, A).
        assert (
            nx.graph_edit_distance(G2, G3, node_match=user_match, edge_match=user_match)
            == 2
        )
        assert (
            nx.graph_edit_distance(G3, G2, node_match=user_match, edge_match=user_match)
            == 2
        )

    def test_panther_vector_similarity_basic(self):
        """Basic test for panther_vector_similarity function."""
        G = nx.Graph()
        G.add_edge(0, 1)
        G.add_edge(0, 2)
        G.add_edge(0, 3)
        G.add_edge(1, 2)
        G.add_edge(2, 4)

        sim = nx.panther_vector_similarity(G, 0, D=3, k=4, path_length=2, seed=42)

        assert len(sim) > 0
        assert 0 not in sim  # Source node should not be included
        assert all(node in [1, 2, 3, 4] for node in sim)  # Only valid nodes
        assert all(0 <= score <= 1 for score in sim.values())  # Valid scores

    def test_panther_vector_similarity_unweighted(self):
        """Test panther_vector_similarity with unweighted graph."""
        G = nx.Graph()
        G.add_edge(0, 1)
        G.add_edge(0, 2)
        G.add_edge(0, 3)
        G.add_edge(1, 2)
        G.add_edge(2, 4)

        sim = nx.panther_vector_similarity(G, 0, D=3, k=4, path_length=2, seed=42)

        assert len(sim) == 4
        assert 0 not in sim
        assert all(node in sim for node in [1, 2, 3, 4])
        assert all(0 <= score <= 1 for score in sim.values())

    def test_panther_vector_similarity_weighted(self):
        """Test panther_vector_similarity with weighted graph."""
        G = nx.Graph()
        G.add_edge("v1", "v2", weight=5)
        G.add_edge("v1", "v3", weight=1)
        G.add_edge("v1", "v4", weight=2)
        G.add_edge("v2", "v3", weight=0.1)
        G.add_edge("v3", "v5", weight=1)

        sim = nx.panther_vector_similarity(
            G, "v1", D=3, k=4, path_length=2, weight="weight", seed=42
        )

        assert len(sim) == 4
        assert "v1" not in sim
        assert all(0 <= score <= 1 for score in sim.values())
        assert all(node in sim for node in ["v2", "v3", "v4"])

    def test_panther_vector_similarity_source_not_found(self):
        """Test panther_vector_similarity with non-existent source node."""
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 2), (2, 4)])

        with pytest.raises(nx.NodeNotFound):
            nx.panther_vector_similarity(G, source=10)

    def test_panther_vector_similarity_isolated(self):
        """Test panther_vector_similarity with isolated source node."""
        G = nx.Graph()
        G.add_nodes_from(range(5))
        G.add_edge(0, 1)

        with pytest.raises(nx.NetworkXUnfeasible):
            nx.panther_vector_similarity(G, source=2)

    def test_panther_vector_similarity_too_large_D(self):
        """Test raises when D > number of nodes."""
        G = nx.star_graph(3)

        with pytest.raises(nx.NetworkXUnfeasible):
            nx.panther_vector_similarity(G, 0, D=5, k=3)

    def test_panther_vector_similarity_too_large_k(self):
        """Test raises when k > number of nodes."""
        G = nx.star_graph(3)

        with pytest.raises(nx.NetworkXUnfeasible):
            nx.panther_vector_similarity(G, 0, k=5)

    def test_panther_vector_similarity_small_graph(self):
        """Test panther_vector_similarity with a very small graph."""
        G = nx.Graph()
        G.add_edge(0, 1)

        sim = nx.panther_vector_similarity(G, 0, D=2, k=2, seed=42)

        assert len(sim) == 1
        assert 1 in sim
        assert sim[1] > 0

    def test_panther_vector_similarity_deterministic(self):
        """Test that results are deterministic with fixed seed."""
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 2), (2, 4)])

        sim1 = nx.panther_vector_similarity(G, 0, D=3, path_length=2, seed=42)

        sim2 = nx.panther_vector_similarity(G, 0, D=3, path_length=2, seed=42)

        assert sim1 == sim2

    def test_panther_similarity_string_nodes(self):
        """Test panther_similarity with string node names."""
        pytest.importorskip("numpy")
        G = nx.Graph()
        G.add_edges_from([("A", "B"), ("A", "C"), ("A", "D"), ("B", "C")])

        sim = nx.panther_similarity(G, "A", k=2, path_length=2, seed=42)

        assert "A" not in sim  # Source node should not be included
        assert all(isinstance(node, str) for node in sim)  # Nodes should remain strings

    def test_panther_vector_similarity_string_nodes(self):
        """Test panther_vector_similarity with string node names."""
        pytest.importorskip("numpy")
        G = nx.Graph()
        G.add_edges_from([("A", "B"), ("A", "C"), ("A", "D"), ("B", "C")])

        sim = nx.panther_vector_similarity(G, "A", D=3, k=2, path_length=2, seed=42)

        assert "A" not in sim  # Source node should not be included
        assert all(isinstance(node, str) for node in sim)  # Nodes should remain strings

    def test_panther_similarity_k_parameter_returns_k_results(self):
        pytest.importorskip("numpy")
        G = nx.star_graph(100)

        for k_val in [1, 2, 3, 4, 5, 10]:
            result_panther = nx.panther_similarity(G, source=1, k=k_val, seed=42)
            assert len(result_panther) == k_val, (
                f"panther_similarity k={k_val} returned {len(result_panther)} results"
            )
            assert 1 not in result_panther, "Source node should not be in results"

            result_vector = nx.panther_vector_similarity(G, source=1, k=k_val, seed=42)
            assert len(result_vector) == k_val, (
                f"panther_vector_similarity k={k_val} returned {len(result_vector)} results"
            )
            assert 1 not in result_vector, "Source node should not be in results"

    def test_graph_edit_distance_single_node_and_root_selfloops(self):
        assert (
            graph_edit_distance(nx.Graph([(0, 0)]), nx.empty_graph(1), roots=(0, 0))
            == 1.0
        )
        assert (
            graph_edit_distance(nx.empty_graph(1), nx.Graph([(0, 0)]), roots=(0, 0))
            == 1.0
        )
        assert (
            graph_edit_distance(
                nx.DiGraph([(0, 0)]),
                nx.empty_graph(1, create_using=nx.DiGraph),
                roots=(0, 0),
            )
            == 1.0
        )
        assert (
            graph_edit_distance(
                nx.MultiGraph([(0, 0), (0, 0)]), nx.MultiGraph([(0, 0)])
            )
            == 1.0
        )
        assert (
            graph_edit_distance(
                nx.MultiGraph([(0, 0), (0, 0)]),
                nx.MultiGraph([(0, 0)]),
                roots=(0, 0),
            )
            == 1.0
        )
        assert (
            graph_edit_distance(
                nx.MultiDiGraph([(0, 0), (0, 0)]), nx.MultiDiGraph([(0, 0)])
            )
            == 1.0
        )

        G1 = nx.Graph([(0, 0, {"c": "r"})])
        G2 = nx.Graph([(0, 0, {"c": "b"})])
        assert graph_edit_distance(G1, G2, edge_match=lambda a, b: a == b) == 1.0
        assert (
            graph_edit_distance(G1, G2, edge_match=lambda a, b: a == b, roots=(0, 0))
            == 1.0
        )
        paths, cost = optimal_edit_paths(G1, G2, edge_match=lambda a, b: a == b)
        assert cost == 1.0
        assert any(edge_path == [((0, 0), (0, 0))] for _, edge_path in paths)

        G_r1 = nx.Graph()
        G_r1.add_node(0, c="r")
        G_r2 = nx.Graph()
        G_r2.add_node(0, c="b")
        assert (
            graph_edit_distance(
                G_r1, G_r2, node_subst_cost=lambda a, b: 5, roots=(0, 0)
            )
            == 5.0
        )

        G_a = nx.Graph([(0, 0)])
        G_a.add_node(1)
        G_b = nx.Graph([(1, 1)])
        G_b.add_node(0)
        assert graph_edit_distance(G_a, G_b, roots=(0, 0)) == 2.0
        assert graph_edit_distance(G_b, G_a, roots=(0, 0)) == 2.0

        assert (
            graph_edit_distance(
                nx.Graph([(0, 0)]), nx.empty_graph(1), roots=(0, 0), upper_bound=0
            )
            is None
        )

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_graph_edit_distance_selfloop_vs_nonloop_and_mismatched_node(
        self, graph_cls
    ):
        # Non-isomorphic 2-node graphs: one edge (0, 1) vs one self-loop (0, 0).
        G_edge = graph_cls()
        G_edge.add_nodes_from([0, 1])
        G_edge.add_edge(0, 1)

        G_loop = graph_cls()
        G_loop.add_nodes_from([0, 1])
        G_loop.add_edge(0, 0)

        assert graph_edit_distance(G_edge, G_loop) == 2.0
        assert graph_edit_distance(G_loop, G_edge) == 2.0
        paths, cost = optimal_edit_paths(G_edge, G_loop)
        assert cost == 2.0
        for _, edge_path in paths:
            assert all(g is None or h is None for g, h in edge_path)

        # Self-loops on different fixed nodes cannot be substituted for each other.
        G1 = graph_cls()
        G1.add_node(0, label="A")
        G1.add_node(1, label="B")
        G1.add_edge(0, 0)

        G2 = graph_cls()
        G2.add_node(0, label="A")
        G2.add_node(1, label="B")
        G2.add_edge(1, 1)

        def high_node_cost(n1, n2):
            return 0 if n1["label"] == n2["label"] else 10

        assert graph_edit_distance(G1, G2, node_subst_cost=high_node_cost) == 2.0
        assert graph_edit_distance(G2, G1, node_subst_cost=high_node_cost) == 2.0

        # With roots forcing 0 <-> 0, self-loop on 0 cannot match self-loop on 1.
        G3 = graph_cls([(0, 0), (0, 1)])
        G4 = graph_cls([(1, 1), (0, 1)])
        assert graph_edit_distance(G3, G4, roots=(0, 0)) == 2.0
        assert graph_edit_distance(G4, G3, roots=(0, 0)) == 2.0

    def test_simrank_ignores_edge_weights_and_multiedges(self):
        G = nx.DiGraph(
            [
                (0, 2, {"weight": 100.0}),
                (1, 2, {"weight": 1.0}),
                (0, 3, {"weight": 1.0}),
            ]
        )
        expected = nx.algorithms.similarity._simrank_similarity_python(
            G, source=2, target=3
        )
        assert expected == pytest.approx(0.45)
        assert nx.simrank_similarity(G, source=2, target=3) == pytest.approx(expected)

        G_str = nx.DiGraph(
            [
                (0, 2, {"weight": "abc"}),
                (1, 2, {"weight": None}),
                (0, 3, {"weight": "xyz"}),
            ]
        )
        assert nx.simrank_similarity(G_str, source=2, target=3) == pytest.approx(
            expected
        )

        G_none = nx.DiGraph([(0, 2), (1, 2), (0, 3)])
        G_none[0][2][None] = 100.0
        G_none[0][3][None] = "bad"
        assert nx.simrank_similarity(G_none, source=2, target=3) == pytest.approx(
            expected
        )

        MG = nx.MultiDiGraph([(0, 2), (0, 2), (1, 2), (0, 3)])
        mg_py = nx.algorithms.similarity._simrank_similarity_python(
            MG, source=2, target=3
        )
        assert nx.simrank_similarity(MG, source=2, target=3) == pytest.approx(mg_py)
        assert nx.simrank_similarity(MG, source=2, target=3) == pytest.approx(0.45)

        UMG = nx.MultiGraph([(0, 2), (0, 2), (1, 2), (0, 3)])
        umg_py = nx.algorithms.similarity._simrank_similarity_python(
            UMG, source=2, target=3
        )
        assert nx.simrank_similarity(UMG, source=2, target=3) == pytest.approx(
            umg_py, abs=1e-3
        )

        assert nx.simrank_similarity(nx.Graph()) == {}
        assert nx.algorithms.similarity._simrank_similarity_python(nx.Graph()) == {}

    @pytest.mark.parametrize("alg", simrank_algs)
    def test_simrank_final_iteration_convergence_and_zero_max_iterations(self, alg):
        G_empty = nx.empty_graph(2)
        assert alg(G_empty, max_iterations=1) == {
            0: {0: 1.0, 1: 0.0},
            1: {0: 0.0, 1: 1.0},
        }

        G_two_step = nx.DiGraph([(0, 2), (1, 2), (0, 3)])
        with pytest.raises(nx.ExceededMaxIterations):
            alg(G_two_step, max_iterations=1)
        assert alg(G_two_step, source=2, target=3, max_iterations=2) == pytest.approx(
            0.45
        )

        for bad_max_iter in (0, -1):
            with pytest.raises(nx.ExceededMaxIterations):
                alg(G_empty, max_iterations=bad_max_iter)

    def test_panther_unvisited_nodes(self):
        G = nx.Graph([(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)])
        sim = nx.panther_similarity(
            G, source=0, k=3, path_length=2, c=0.5, eps=0.9, seed=42
        )
        assert 0 not in sim
        assert len(sim) == 3

        vec = nx.panther_vector_similarity(
            G, source=0, D=3, k=3, path_length=2, c=0.5, eps=0.9, seed=42
        )
        assert 0 not in vec
        assert len(vec) == 3

    def test_panther_digraph_sink_and_zero_weight_nodes(self):
        D = nx.DiGraph([(0, 1), (1, 2)])
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.panther_similarity(D, source=0, k=2, path_length=2, seed=42)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.panther_vector_similarity(D, source=0, D=2, k=2, path_length=2, seed=42)

        G_zero = nx.Graph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 0.0})])
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.panther_similarity(G_zero, source=0, k=2, path_length=2, seed=42)
        with pytest.raises(nx.NetworkXUnfeasible):
            nx.panther_vector_similarity(
                G_zero, source=0, D=2, k=2, path_length=2, seed=42
            )

    @pytest.mark.parametrize("path_length", (1, 0, -1))
    def test_panther_invalid_path_length(self, path_length):
        G = nx.complete_graph(4)
        with pytest.raises(ValueError):
            nx.panther_similarity(G, source=0, k=2, path_length=path_length, seed=42)
        with pytest.raises(ValueError):
            nx.panther_vector_similarity(
                G, source=0, D=2, k=2, path_length=path_length, seed=42
            )

    @pytest.mark.parametrize("edge_weight", (1e308, 5e-324))
    def test_generate_random_paths_extreme_weights(self, edge_weight):
        G = nx.Graph(
            [
                (0, 1, {"weight": edge_weight}),
                (0, 2, {"weight": edge_weight}),
                (1, 2, {"weight": edge_weight}),
            ]
        )
        paths = list(nx.generate_random_paths(G, 5, path_length=3, seed=42))
        assert len(paths) == 5
        assert all(len(p) == 4 for p in paths)

        sim = nx.panther_similarity(G, source=0, k=2, path_length=2, seed=42)
        assert set(sim) == {1, 2}

    @pytest.mark.parametrize("dtype_name,val", (("uint8", 128), ("float64", 1e308)))
    def test_panther_numpy_scalar_weights_no_overflow_or_wrap(self, dtype_name, val):
        w = getattr(np, dtype_name)(val)
        G = nx.Graph(
            [
                (0, 1, {"weight": w}),
                (0, 2, {"weight": w}),
                (1, 2, {"weight": w}),
            ]
        )
        G_ref = nx.Graph([(0, 1), (0, 2), (1, 2)])
        assert nx.panther_similarity(
            G, source=0, k=2, path_length=2, seed=42
        ) == nx.panther_similarity(G_ref, source=0, k=2, path_length=2, seed=42)
        assert nx.panther_vector_similarity(
            G, source=0, D=2, k=2, path_length=2, seed=42
        ) == nx.panther_vector_similarity(
            G_ref, source=0, D=2, k=2, path_length=2, seed=42
        )

    @pytest.mark.parametrize("none_attr", (0.0, "bad", 1000.0))
    def test_panther_and_random_paths_weight_none_ignores_none_attr(self, none_attr):
        G_ref = nx.Graph([(0, 1), (0, 2), (1, 2), (2, 3)])
        G = G_ref.copy()
        for _, _, data in G.edges(data=True):
            data[None] = none_attr
        if none_attr == 1000.0:
            # Make only one edge have a huge None attr to detect silent biasing
            G[0][2][None] = 1.0
            G[1][2][None] = 1.0
            G[2][3][None] = 1.0

        assert list(
            nx.generate_random_paths(G, 10, path_length=3, weight=None, seed=42)
        ) == list(
            nx.generate_random_paths(G_ref, 10, path_length=3, weight=None, seed=42)
        )
        assert nx.panther_similarity(
            G, source=0, k=3, path_length=2, weight=None, seed=42
        ) == nx.panther_similarity(
            G_ref, source=0, k=3, path_length=2, weight=None, seed=42
        )
        assert nx.panther_vector_similarity(
            G, source=0, D=3, k=3, path_length=2, weight=None, seed=42
        ) == nx.panther_vector_similarity(
            G_ref, source=0, D=3, k=3, path_length=2, weight=None, seed=42
        )

        # Also verify MultiGraph with weight=None ignores {None: ...} and self-loops match
        MG_ref = nx.MultiGraph([(0, 0), (0, 1), (0, 1), (1, 2), (2, 0)])
        MG = MG_ref.copy()
        for _, _, data in MG.edges(data=True):
            data[None] = none_attr
        if none_attr == 1000.0:
            MG[1][2][0][None] = 1.0
        assert list(
            nx.generate_random_paths(MG, 10, path_length=3, weight=None, seed=42)
        ) == list(
            nx.generate_random_paths(MG_ref, 10, path_length=3, weight=None, seed=42)
        )
        assert nx.panther_similarity(
            MG, source=0, k=2, path_length=2, weight=None, seed=42
        ) == nx.panther_similarity(
            MG_ref, source=0, k=2, path_length=2, weight=None, seed=42
        )

    @pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
    @pytest.mark.parametrize(
        "dtype_name,val",
        ((None, 1e308), ("float64", 1e308), ("uint8", 128)),
        ids=("py_float_1e308", "np_float64_1e308", "np_uint8_128"),
    )
    def test_panther_and_random_paths_multigraph_parallel_weights(
        self, graph_cls, dtype_name, val
    ):
        w = val if dtype_name is None else getattr(np, dtype_name)(val)
        edges = [(0, 1), (0, 1), (0, 2), (1, 2), (1, 2), (2, 0)]
        G = graph_cls([(u, v, {"weight": w}) for u, v in edges])
        G_ref = graph_cls([(u, v, {"weight": 1.0}) for u, v in edges])

        assert list(nx.generate_random_paths(G, 10, path_length=3, seed=42)) == list(
            nx.generate_random_paths(G_ref, 10, path_length=3, seed=42)
        )
        assert nx.panther_similarity(
            G, source=0, k=2, path_length=2, seed=42
        ) == nx.panther_similarity(G_ref, source=0, k=2, path_length=2, seed=42)
        assert nx.panther_vector_similarity(
            G, source=0, D=2, k=2, path_length=2, seed=42
        ) == nx.panther_vector_similarity(
            G_ref, source=0, D=2, k=2, path_length=2, seed=42
        )

    @pytest.mark.parametrize(
        "graph_cls,bad_edges",
        (
            (
                nx.Graph,
                [
                    (0, 1, {"weight": 5.0}),
                    (0, 2, {"weight": -1.0}),
                    (1, 2, {"weight": 5.0}),
                ],
            ),
            (
                nx.DiGraph,
                [
                    (0, 1, {"weight": 5.0}),
                    (0, 2, {"weight": -1.0}),
                    (1, 2, {"weight": 1.0}),
                    (2, 0, {"weight": 1.0}),
                ],
            ),
            (
                nx.Graph,
                [
                    (0, 1, {"weight": float("inf")}),
                    (0, 2, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                ],
            ),
            (
                nx.Graph,
                [
                    (0, 1, {"weight": float("-inf")}),
                    (0, 2, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                ],
            ),
            (
                nx.Graph,
                [
                    (0, 1, {"weight": float("nan")}),
                    (0, 2, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                ],
            ),
            (
                nx.MultiGraph,
                [
                    (0, 1, {"weight": 5.0}),
                    (0, 1, {"weight": -1.0}),
                    (0, 2, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                ],
            ),
            (
                nx.MultiDiGraph,
                [
                    (0, 1, {"weight": float("inf")}),
                    (0, 1, {"weight": 1.0}),
                    (1, 2, {"weight": 1.0}),
                    (2, 0, {"weight": 1.0}),
                ],
            ),
        ),
    )
    def test_panther_rejects_negative_and_nonfinite_weights(self, graph_cls, bad_edges):
        G = graph_cls(bad_edges)
        with pytest.raises(ValueError, match="finite and non-negative"):
            nx.panther_similarity(G, source=0, k=2, path_length=2, seed=42)
        with pytest.raises(ValueError, match="finite and non-negative"):
            nx.panther_vector_similarity(G, source=0, D=2, k=2, path_length=2, seed=42)

    def test_generate_random_paths_negative_and_nonfinite_weights(self):
        G_neg = nx.Graph(
            [(0, 1, {"weight": 5.0}), (0, 2, {"weight": -1.0}), (1, 2, {"weight": 5.0})]
        )
        with pytest.raises(ValueError, match="not non-negative"):
            list(nx.generate_random_paths(G_neg, 2, path_length=2, source=0, seed=42))

        G_inf = nx.Graph(
            [
                (0, 1, {"weight": float("inf")}),
                (0, 2, {"weight": 1.0}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        with pytest.raises(ValueError, match="NaN"):
            list(nx.generate_random_paths(G_inf, 2, path_length=2, source=0, seed=42))

    @pytest.mark.parametrize(
        "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
    )
    def test_graph_edit_distance_deletion_branch_explores_substitutions(
        self, graph_cls
    ):
        def nsc_metric(a, b):
            return 0 if a.get("c") == b.get("c") else 2

        # m == n: 2-node edge graph where hub/endpoint label differs (subst=2 == del+ins)
        G1 = graph_cls([(0, 1)])
        G2 = graph_cls([(0, 1)])
        G1.nodes[0]["c"], G1.nodes[1]["c"] = "a", "b"
        G2.nodes[0]["c"], G2.nodes[1]["c"] = "x", "b"
        assert graph_edit_distance(G1, G2, node_subst_cost=nsc_metric) == 2.0
        assert (
            list(optimize_graph_edit_distance(G1, G2, node_subst_cost=nsc_metric))[-1]
            == 2.0
        )

        # Star graph (3 nodes): invariant under node ordering / relabeling
        S1 = graph_cls([(0, 1), (0, 2)])
        S2 = graph_cls([(0, 1), (0, 2)])
        S1.nodes[0]["c"], S2.nodes[0]["c"] = "a", "b"
        S1_leaf_first = graph_cls()
        S1_leaf_first.add_node(1)
        S1_leaf_first.add_node(0, c="a")
        S1_leaf_first.add_node(2)
        S1_leaf_first.add_edges_from([(0, 1), (0, 2)])
        assert graph_edit_distance(S1, S2, node_subst_cost=nsc_metric) == 2.0
        assert graph_edit_distance(S1_leaf_first, S2, node_subst_cost=nsc_metric) == 2.0
        assert (
            graph_edit_distance(S1, S2, node_subst_cost=nsc_metric, roots=(1, 1)) == 2.0
        )

        # Asymmetric sizes (m < n and m > n) and disconnected + self-loop
        A = graph_cls([(0, 0), (0, 1)])
        A.nodes[0]["c"], A.nodes[1]["c"] = "a", "b"
        B = graph_cls([(0, 0), (0, 1)])
        B.add_node(2, c="c")
        B.nodes[0]["c"], B.nodes[1]["c"] = "x", "b"
        assert graph_edit_distance(A, B, node_subst_cost=nsc_metric) == 3.0
        assert graph_edit_distance(B, A, node_subst_cost=nsc_metric) == 3.0

        # Empty graph
        assert graph_edit_distance(G1, graph_cls(), node_subst_cost=nsc_metric) == 3.0
        assert graph_edit_distance(graph_cls(), G1, node_subst_cost=nsc_metric) == 3.0

        # Parallel edges on multigraphs
        if G1.is_multigraph():
            MG1 = graph_cls([(0, 1), (0, 1)])
            MG2 = graph_cls([(0, 1), (0, 1)])
            MG1.nodes[0]["c"], MG2.nodes[0]["c"] = "a", "b"
            assert graph_edit_distance(MG1, MG2, node_subst_cost=nsc_metric) == 2.0

        # Non-metric subst=5 prefers delete+insert (cost 2) on isolated single node,
        # while with 2 incident edges subst=5 beats deleting node+2 edges+reinserting (6).
        def nsc_nonmetric(a, b):
            return 0 if a.get("c") == b.get("c") else 5

        K1a = graph_cls()
        K1a.add_node(0, c="a")
        K1b = graph_cls()
        K1b.add_node(0, c="b")
        assert graph_edit_distance(K1a, K1b, node_subst_cost=nsc_nonmetric) == 2.0
        assert graph_edit_distance(S1, S2, node_subst_cost=nsc_nonmetric) == 5.0

        # optimal_edit_paths includes substitution [(0, 0)] and emits no duplicate vmaps
        paths, cost = optimal_edit_paths(K1a, K1b, node_subst_cost=nsc_metric)
        assert cost == 2.0
        vmaps = [frozenset(vp) for vp, _ in paths]
        assert len(vmaps) == len(set(vmaps))
        assert set(vmaps) == {
            frozenset([(0, 0)]),
            frozenset([(0, None), (None, 0)]),
        }

        # optimal_edit_paths on edge graph: unique vertex mappings, preserves attrs
        p_edge, c_edge = optimal_edit_paths(
            G1, G2, node_subst_cost=nsc_metric, edge_match=lambda a, b: a == b
        )
        assert c_edge == 2.0
        edge_vmaps = [frozenset(vp) for vp, _ in p_edge]
        assert len(edge_vmaps) == len(set(edge_vmaps))
        assert frozenset([(0, 0), (1, 1)]) in edge_vmaps

        # Zero and fractional float costs
        assert (
            graph_edit_distance(
                G1,
                G2,
                node_subst_cost=lambda a, b: 0.0,
                node_del_cost=lambda a: 0.0,
                node_ins_cost=lambda b: 0.0,
                edge_del_cost=lambda a: 0.0,
                edge_ins_cost=lambda b: 0.0,
            )
            == 0.0
        )
        assert graph_edit_distance(
            G1,
            G2,
            node_subst_cost=lambda a, b: 0.0 if a.get("c") == b.get("c") else 1.5,
            node_del_cost=lambda a: 0.75,
            node_ins_cost=lambda b: 0.75,
            edge_del_cost=lambda a: 0.5,
            edge_ins_cost=lambda b: 0.5,
        ) == pytest.approx(1.5)

    @pytest.mark.parametrize("penalty", (1e16, 1e17, 1e308))
    @pytest.mark.parametrize("strictly_decreasing", (True, False))
    def test_graph_edit_distance_large_penalties(self, penalty, strictly_decreasing):
        G1 = nx.empty_graph(1)
        G0 = nx.empty_graph(0)
        res = list(
            nx.optimize_edit_paths(
                G1,
                G0,
                node_del_cost=lambda _: penalty,
                strictly_decreasing=strictly_decreasing,
            )
        )
        assert len(res) == 1
        assert res[0][2] == penalty
        assert (
            graph_edit_distance(
                G1, G0, node_del_cost=lambda _: penalty, upper_bound=float("inf")
            )
            == penalty
        )
        assert (
            graph_edit_distance(
                G1, G0, node_del_cost=lambda _: penalty, upper_bound=penalty
            )
            == penalty
        )

    @pytest.mark.parametrize("strictly_decreasing", (True, False))
    def test_graph_edit_distance_large_penalty_no_invalid_edge_match(
        self, strictly_decreasing
    ):
        # Directed reversed edge must not be matched even when del_cost >= 2**53
        D1 = nx.DiGraph([(0, 1)])
        D2 = nx.DiGraph([(1, 0)])
        d_res = list(
            nx.optimize_edit_paths(
                D1,
                D2,
                edge_del_cost=lambda _: 1e17,
                edge_ins_cost=lambda _: 1.0,
                roots=(0, 0),
                strictly_decreasing=strictly_decreasing,
            )
        )
        assert len(d_res) >= 1
        for _, edge_path, _ in d_res:
            assert all(g is None or h is None for g, h in edge_path)

        # Self-loop must not be matched to a non-loop edge
        G_loop = nx.Graph([(0, 0)])
        G_loop.add_node(1)
        G_edge = nx.Graph([(0, 1)])
        u_res = list(
            nx.optimize_edit_paths(
                G_loop,
                G_edge,
                edge_del_cost=lambda _: 1e17,
                edge_ins_cost=lambda _: 1.0,
                strictly_decreasing=strictly_decreasing,
            )
        )
        assert len(u_res) >= 1
        for _, edge_path, _ in u_res:
            assert all(g is None or h is None for g, h in edge_path)

    def test_graph_edit_distance_infinite_penalties(self):
        inf = float("inf")
        assert (
            graph_edit_distance(
                nx.empty_graph(1), nx.empty_graph(0), node_del_cost=lambda _: inf
            )
            is None
        )
        assert (
            graph_edit_distance(
                nx.empty_graph(1),
                nx.empty_graph(0),
                node_del_cost=lambda _: inf,
                upper_bound=inf,
            )
            is None
        )
        assert optimal_edit_paths(
            nx.empty_graph(1), nx.empty_graph(0), node_del_cost=lambda _: inf
        ) == ([], None)
        assert (
            graph_edit_distance(
                nx.empty_graph(2),
                nx.empty_graph(1),
                node_del_cost=lambda _: inf,
                node_ins_cost=lambda _: inf,
            )
            is None
        )
        # Infeasible forced root substitution and forced root self-loop deletion
        assert (
            graph_edit_distance(
                nx.empty_graph(1),
                nx.empty_graph(1),
                roots=(0, 0),
                node_subst_cost=lambda a, b: inf,
            )
            is None
        )
        assert (
            graph_edit_distance(
                nx.Graph([(0, 0)]),
                nx.empty_graph(1),
                roots=(0, 0),
                edge_del_cost=lambda _: inf,
            )
            is None
        )
        with pytest.raises(nx.NetworkXError):
            graph_edit_distance(
                nx.Graph([(0, 0)]),
                nx.empty_graph(1),
                roots=(0, 0),
                edge_del_cost=lambda _: inf,
                timeout=0,
            )
        # Infeasible directed edge match under forced roots
        assert (
            graph_edit_distance(
                nx.DiGraph([(0, 1)]),
                nx.DiGraph([(1, 0)]),
                roots=(0, 0),
                edge_del_cost=lambda _: inf,
                edge_ins_cost=lambda _: inf,
            )
            is None
        )
        # Partially forbidden substitution leaves a unique finite optimal bijection
        G1 = nx.Graph()
        G1.add_node(0, id=0)
        G1.add_node(1, id=1)
        G2 = nx.Graph()
        G2.add_node(0, id=0)
        G2.add_node(1, id=1)

        def allow_only_swap(a, b):
            if a["id"] == 0 and b["id"] == 0:
                return 0.0
            if a["id"] == 0 and b["id"] == 1:
                return 1.0
            if a["id"] == 1 and b["id"] == 0:
                return 1.0
            return inf

        paths, cost = optimal_edit_paths(
            G1,
            G2,
            node_subst_cost=allow_only_swap,
            node_del_cost=lambda _: inf,
            node_ins_cost=lambda _: inf,
        )
        assert cost == 2.0
        assert [frozenset(vp) for vp, _ in paths] == [frozenset([(0, 1), (1, 0)])]

    @pytest.mark.parametrize(
        "kwargs",
        (
            {"delta": 1.0},
            {"eps": 2.0},
            {"c": 0.01},
            {"eps": 1e200},
            {"delta": 5e-324, "eps": 100.0},
        ),
    )
    def test_panther_coarse_sample_size_clamped_to_one(self, kwargs):
        G = nx.path_graph(2)
        sim = nx.panther_similarity(G, 0, k=1, path_length=2, seed=42, **kwargs)
        assert sim == {1: 1.0}
        vec = nx.panther_vector_similarity(
            G, 0, D=2, k=1, path_length=2, seed=42, **kwargs
        )
        assert vec == {1: 1.0}

    def test_panther_zero_k_returns_empty_dict(self):
        G = nx.path_graph(3)
        assert nx.panther_similarity(G, 0, k=0, path_length=2, seed=42) == {}
        assert (
            nx.panther_vector_similarity(G, 0, D=2, k=0, path_length=2, seed=42) == {}
        )
        G_loop = nx.Graph([(0, 0)])
        assert nx.panther_similarity(G_loop, 0, k=0, path_length=2, seed=42) == {}
        assert (
            nx.panther_vector_similarity(G_loop, 0, D=1, k=0, path_length=2, seed=42)
            == {}
        )

    @pytest.mark.parametrize(
        "param,bad_vals",
        (
            ("c", (0, -0.5, float("nan"), float("inf"), float("-inf"), True, False)),
            (
                "delta",
                (0, -0.1, 1.5, float("nan"), float("inf"), float("-inf"), True, False),
            ),
            ("eps", (0, -0.1, float("nan"), float("inf"), float("-inf"), True, False)),
            ("k", (-1, -5, float("nan"), True, False)),
        ),
    )
    def test_panther_invalid_parameters(self, param, bad_vals):
        G = nx.path_graph(3)
        for val in bad_vals:
            kw = {param: val}
            if param != "k":
                kw["k"] = 1
            with pytest.raises(ValueError):
                nx.panther_similarity(G, 0, path_length=2, seed=42, **kw)
            with pytest.raises(ValueError):
                nx.panther_vector_similarity(G, 0, D=2, path_length=2, seed=42, **kw)

        with pytest.raises(ValueError):
            nx.panther_similarity(G, 0, k=1, c=np.bool_(True), path_length=2, seed=42)

        for bad_D in (0, -1, float("nan"), True, False, np.bool_(True)):
            with pytest.raises(ValueError):
                nx.panther_vector_similarity(G, 0, D=bad_D, k=1, path_length=2, seed=42)

    def test_simrank_honors_strict_tolerance(self):
        C5 = nx.cycle_graph(5)
        sr_np = nx.simrank_similarity(C5, source=0, target=1, tolerance=1e-10)
        sr_py = nx.algorithms.similarity._simrank_similarity_python(
            C5, source=0, target=1, tolerance=1e-10
        )
        assert sr_np == pytest.approx(sr_py, abs=1e-9)

        # Verify actual fixed-point step change is <= tolerance
        S = nx.algorithms.similarity._simrank_similarity_numpy(C5, tolerance=1e-10)
        A = nx.to_numpy_array(C5, dtype=np.float64)
        A /= A.sum(axis=0)
        S_next = 0.9 * ((A.T @ S) @ A)
        np.fill_diagonal(S_next, 1.0)
        assert np.max(np.abs(S_next - S)) <= 1e-10

        D = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 4), (4, 2), (3, 0)])
        d_np = nx.simrank_similarity(
            D, source=0, target=2, importance_factor=0.8, tolerance=1e-10
        )
        d_py = nx.algorithms.similarity._simrank_similarity_python(
            D, source=0, target=2, importance_factor=0.8, tolerance=1e-10
        )
        assert d_np == pytest.approx(d_py, abs=1e-9)

    @pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
    def test_generate_random_paths_rejects_mixed_sign_parallel_edges(self, graph_cls):
        MG = graph_cls(
            [
                (0, 1, {"weight": 5.0}),
                (0, 1, {"weight": -1.0}),
                (1, 2, {"weight": 1.0}),
                (2, 0, {"weight": 1.0}),
            ]
        )
        with pytest.raises(ValueError, match="not non-negative"):
            list(nx.generate_random_paths(MG, 2, path_length=2, source=0, seed=42))

    def test_generate_random_paths_missing_source_zero_sample_and_empty_graph(self):
        G = nx.path_graph(2)
        gen = nx.generate_random_paths(G, sample_size=0, source=99)
        with pytest.raises(nx.NodeNotFound, match="Initial node.*not in G"):
            list(gen)

        empty = nx.Graph()
        assert list(nx.generate_random_paths(empty, sample_size=0, seed=42)) == []
        with pytest.raises(nx.NodeNotFound, match="Initial node.*not in G"):
            list(nx.generate_random_paths(empty, sample_size=0, source=0))
        with pytest.raises(nx.NetworkXPointlessConcept):
            list(nx.generate_random_paths(empty, sample_size=2, seed=42))
