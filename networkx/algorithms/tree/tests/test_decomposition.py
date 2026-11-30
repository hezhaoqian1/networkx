import networkx as nx
from networkx.algorithms.tree.decomposition import junction_tree


def test_junction_tree_directed_confounders():
    B = nx.DiGraph()
    B.add_edges_from([("A", "C"), ("B", "C"), ("C", "D"), ("C", "E")])

    G = junction_tree(B)
    J = nx.Graph()
    J.add_edges_from(
        [
            (("C", "E"), ("C",)),
            (("C",), ("A", "B", "C")),
            (("A", "B", "C"), ("C",)),
            (("C",), ("C", "D")),
        ]
    )

    assert nx.is_isomorphic(G, J)


def test_junction_tree_directed_unconnected_nodes():
    B = nx.DiGraph()
    B.add_nodes_from([("A", "B", "C", "D")])
    G = junction_tree(B)

    J = nx.Graph()
    J.add_nodes_from([("A", "B", "C", "D")])

    assert nx.is_isomorphic(G, J)


def test_junction_tree_directed_cascade():
    B = nx.DiGraph()
    B.add_edges_from([("A", "B"), ("B", "C"), ("C", "D")])
    G = junction_tree(B)

    J = nx.Graph()
    J.add_edges_from(
        [
            (("A", "B"), ("B",)),
            (("B",), ("B", "C")),
            (("B", "C"), ("C",)),
            (("C",), ("C", "D")),
        ]
    )
    assert nx.is_isomorphic(G, J)


def test_junction_tree_directed_unconnected_edges():
    B = nx.DiGraph()
    B.add_edges_from([("A", "B"), ("C", "D"), ("E", "F")])
    G = junction_tree(B)

    J = nx.Graph()
    J.add_nodes_from([("A", "B"), ("C", "D"), ("E", "F")])

    assert nx.is_isomorphic(G, J)


def test_junction_tree_undirected():
    B = nx.Graph()
    B.add_edges_from([("A", "C"), ("A", "D"), ("B", "C"), ("C", "E")])
    G = junction_tree(B)

    J = nx.Graph()
    J.add_edges_from(
        [
            (("A", "D"), ("A",)),
            (("A",), ("A", "C")),
            (("A", "C"), ("C",)),
            (("C",), ("B", "C")),
            (("B", "C"), ("C",)),
            (("C",), ("C", "E")),
        ]
    )

    assert nx.is_isomorphic(G, J)


def test_junction_tree_non_comparable_nodes_undirected():
    B = nx.Graph([(0, "a"), ("a", 1)])
    G = junction_tree(B)

    J = nx.Graph([((0, "a"), ("a",)), (("a",), ("a", 1))])
    assert nx.is_isomorphic(G, J)
    assert G.nodes[("a",)]["type"] == "sepset"
    cliques = [n for n, d in G.nodes(data=True) if d["type"] == "clique"]
    assert {frozenset(c) for c in cliques} == {frozenset({0, "a"}), frozenset({"a", 1})}

    # Three cliques sharing the same non-comparable sepset {0, "a"}
    S = nx.Graph(
        [
            (0, "a"),
            (0, 1),
            ("a", 1),
            (0, 2),
            ("a", 2),
            (0, "b"),
            ("a", "b"),
        ]
    )
    JS = junction_tree(S)
    sepsets = [n for n, d in JS.nodes(data=True) if d["type"] == "sepset"]
    cliques = [n for n, d in JS.nodes(data=True) if d["type"] == "clique"]
    assert len(sepsets) == 1
    assert set(sepsets[0]) == {0, "a"}
    assert len(cliques) == 3
    assert nx.is_isomorphic(JS, nx.star_graph(3))


def test_junction_tree_non_comparable_nodes_directed():
    B = nx.DiGraph([(0, "a"), (1, "a"), ("a", "b"), ("a", 2)])
    G = junction_tree(B)

    sepsets = [n for n, d in G.nodes(data=True) if d["type"] == "sepset"]
    cliques = [n for n, d in G.nodes(data=True) if d["type"] == "clique"]
    assert sepsets == [("a",)]
    assert {frozenset(c) for c in cliques} == {
        frozenset({0, 1, "a"}),
        frozenset({"a", "b"}),
        frozenset({"a", 2}),
    }
    assert nx.is_isomorphic(G, nx.star_graph(3))
