"""Unit tests for the :mod:`networkx.algorithms.minors.contraction` module."""

import pytest

import networkx as nx
from networkx.utils import arbitrary_element, edges_equal, nodes_equal


def test_quotient_graph_complete_multipartite():
    """Tests that the quotient graph of the complete *n*-partite graph
    under the "same neighbors" node relation is the complete graph on *n*
    nodes.

    """
    G = nx.complete_multipartite_graph(2, 3, 4)
    # Two nodes are equivalent if they are not adjacent but have the same
    # neighbor set.

    def same_neighbors(u, v):
        return u not in G[v] and v not in G[u] and G[u] == G[v]

    expected = nx.complete_graph(3)
    actual = nx.quotient_graph(G, same_neighbors)
    # It won't take too long to run a graph isomorphism algorithm on such
    # small graphs.
    assert nx.is_isomorphic(expected, actual)


def test_quotient_graph_complete_bipartite():
    """Tests that the quotient graph of the complete bipartite graph under
    the "same neighbors" node relation is `K_2`.

    """
    G = nx.complete_bipartite_graph(2, 3)
    # Two nodes are equivalent if they are not adjacent but have the same
    # neighbor set.

    def same_neighbors(u, v):
        return u not in G[v] and v not in G[u] and G[u] == G[v]

    expected = nx.complete_graph(2)
    actual = nx.quotient_graph(G, same_neighbors)
    # It won't take too long to run a graph isomorphism algorithm on such
    # small graphs.
    assert nx.is_isomorphic(expected, actual)


def test_quotient_graph_edge_relation():
    """Tests for specifying an alternate edge relation for the quotient
    graph.

    """
    G = nx.path_graph(5)

    def identity(u, v):
        return u == v

    def same_parity(b, c):
        return arbitrary_element(b) % 2 == arbitrary_element(c) % 2

    actual = nx.quotient_graph(G, identity, same_parity)
    expected = nx.Graph()
    expected.add_edges_from([(0, 2), (0, 4), (2, 4)])
    expected.add_edge(1, 3)
    assert nx.is_isomorphic(actual, expected)


def test_condensation_as_quotient():
    """This tests that the condensation of a graph can be viewed as the
    quotient graph under the "in the same connected component" equivalence
    relation.

    """
    # This example graph comes from the file `test_strongly_connected.py`.
    G = nx.DiGraph()
    G.add_edges_from(
        [
            (1, 2),
            (2, 3),
            (2, 11),
            (2, 12),
            (3, 4),
            (4, 3),
            (4, 5),
            (5, 6),
            (6, 5),
            (6, 7),
            (7, 8),
            (7, 9),
            (7, 10),
            (8, 9),
            (9, 7),
            (10, 6),
            (11, 2),
            (11, 4),
            (11, 6),
            (12, 6),
            (12, 11),
        ]
    )
    scc = list(nx.strongly_connected_components(G))
    C = nx.condensation(G, scc)
    component_of = C.graph["mapping"]
    # Two nodes are equivalent if they are in the same connected component.

    def same_component(u, v):
        return component_of[u] == component_of[v]

    Q = nx.quotient_graph(G, same_component)
    assert nx.is_isomorphic(C, Q)


def test_path():
    G = nx.path_graph(6)
    partition = [{0, 1}, {2, 3}, {4, 5}]
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1


def test_path__partition_provided_as_dict_of_lists():
    G = nx.path_graph(6)
    partition = {0: [0, 1], 2: [2, 3], 4: [4, 5]}
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1


def test_path__partition_provided_as_dict_of_tuples():
    G = nx.path_graph(6)
    partition = {0: (0, 1), 2: (2, 3), 4: (4, 5)}
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1


def test_path__partition_provided_as_dict_of_sets():
    G = nx.path_graph(6)
    partition = {0: {0, 1}, 2: {2, 3}, 4: {4, 5}}
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1


def test_multigraph_path():
    G = nx.MultiGraph(nx.path_graph(6))
    partition = [{0, 1}, {2, 3}, {4, 5}]
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1


def test_directed_path():
    G = nx.DiGraph()
    nx.add_path(G, range(6))
    partition = [{0, 1}, {2, 3}, {4, 5}]
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)], directed=True)
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 0.5


def test_directed_multigraph_path():
    G = nx.MultiDiGraph()
    nx.add_path(G, range(6))
    partition = [{0, 1}, {2, 3}, {4, 5}]
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)], directed=True)
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 0.5


def test_overlapping_blocks():
    with pytest.raises(nx.NetworkXException):
        G = nx.path_graph(6)
        partition = [{0, 1, 2}, {2, 3}, {4, 5}]
        nx.quotient_graph(G, partition)


def test_weighted_path():
    G = nx.path_graph(6)
    for i in range(5):
        G[i][i + 1]["w"] = i + 1
    partition = [{0, 1}, {2, 3}, {4, 5}]
    M = nx.quotient_graph(G, partition, weight="w", relabel=True)
    assert nodes_equal(M, [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    assert M[0][1]["weight"] == 2
    assert M[1][2]["weight"] == 4
    for n in M:
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1


def test_barbell():
    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1])
    assert edges_equal(M.edges(), [(0, 1)])
    for n in M:
        assert M.nodes[n]["nedges"] == 3
        assert M.nodes[n]["nnodes"] == 3
        assert M.nodes[n]["density"] == 1


def test_barbell_plus():
    G = nx.barbell_graph(3, 0)
    # Add an extra edge joining the bells.
    G.add_edge(0, 5)
    partition = [{0, 1, 2}, {3, 4, 5}]
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M, [0, 1])
    assert edges_equal(M.edges(), [(0, 1)])
    assert M[0][1]["weight"] == 2
    for n in M:
        assert M.nodes[n]["nedges"] == 3
        assert M.nodes[n]["nnodes"] == 3
        assert M.nodes[n]["density"] == 1


def test_blockmodel():
    G = nx.path_graph(6)
    partition = [[0, 1], [2, 3], [4, 5]]
    M = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(M.nodes(), [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    for n in M.nodes():
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1.0


def test_multigraph_blockmodel():
    G = nx.MultiGraph(nx.path_graph(6))
    partition = [[0, 1], [2, 3], [4, 5]]
    M = nx.quotient_graph(G, partition, create_using=nx.MultiGraph(), relabel=True)
    assert nodes_equal(M.nodes(), [0, 1, 2])
    assert edges_equal(M.edges(), [(0, 1), (1, 2)])
    for n in M.nodes():
        assert M.nodes[n]["nedges"] == 1
        assert M.nodes[n]["nnodes"] == 2
        assert M.nodes[n]["density"] == 1.0


def test_quotient_graph_incomplete_partition():
    G = nx.path_graph(6)
    partition = []
    H = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(H.nodes(), [])
    assert edges_equal(H.edges(), [])

    partition = [[0, 1], [2, 3], [5]]
    H = nx.quotient_graph(G, partition, relabel=True)
    assert nodes_equal(H.nodes(), [0, 1, 2])
    assert edges_equal(H.edges(), [(0, 1)])


@pytest.mark.parametrize("store_contraction_as", ("contraction", "c", None))
@pytest.mark.parametrize("copy", (True, False))
@pytest.mark.parametrize("selfloops", (True, False))
def test_undirected_node_contraction(store_contraction_as, copy, selfloops):
    """Tests for node contraction in an undirected graph."""
    G = nx.cycle_graph(4)
    actual = nx.contracted_nodes(
        G,
        0,
        1,
        copy=copy,
        self_loops=selfloops,
        store_contraction_as=store_contraction_as,
    )

    expected = nx.cycle_graph(3)
    if selfloops:
        expected.add_edge(0, 0)

    assert nx.is_isomorphic(actual, expected)

    if not copy:
        assert actual is G

    # Test contracted node attributes
    if store_contraction_as is not None:
        assert actual.nodes[0][store_contraction_as] == {1: {}}
    else:
        assert actual.nodes[0] == {}
    # There should be no contracted edges for this case
    assert all(d == {} for _, _, d in actual.edges(data=True))


@pytest.mark.parametrize("store_contraction_as", ("contraction", "c", None))
@pytest.mark.parametrize("copy", (True, False))
@pytest.mark.parametrize("selfloops", (True, False))
def test_directed_node_contraction(store_contraction_as, copy, selfloops):
    """Tests for node contraction in a directed graph."""
    G = nx.DiGraph(nx.cycle_graph(4))
    actual = nx.contracted_nodes(
        G,
        0,
        1,
        copy=copy,
        self_loops=selfloops,
        store_contraction_as=store_contraction_as,
    )

    expected = nx.DiGraph(nx.cycle_graph(3))
    if selfloops:
        expected.add_edge(0, 0)

    assert nx.is_isomorphic(actual, expected)

    if not copy:
        assert actual is G
    # Test contracted node attributes
    if store_contraction_as is not None:
        assert actual.nodes[0][store_contraction_as] == {1: {}}
    else:
        assert actual.nodes[0] == {}
    # Test contracted edge attributes (only relevant if self loops is enabled)
    if selfloops and store_contraction_as:
        assert actual.edges[(0, 0)][store_contraction_as] == {(1, 0): {}}
    else:
        assert all(d == {} for _, _, d in actual.edges(data=True))


@pytest.mark.parametrize("store_contraction_as", ("contraction", "c", None))
@pytest.mark.parametrize("copy", (True, False))
@pytest.mark.parametrize("selfloops", (True, False))
def test_contracted_nodes_multigraph(store_contraction_as, copy, selfloops):
    """Tests that using a MultiGraph creates multiple edges. `store_contraction_as`
    has no effect for multigraphs."""
    G = nx.path_graph(3, create_using=nx.MultiGraph)
    G.add_edges_from([(0, 1), (0, 0), (0, 2)])
    actual = nx.contracted_nodes(
        G,
        0,
        2,
        copy=copy,
        self_loops=selfloops,
        store_contraction_as=store_contraction_as,
    )
    # Two (0, 1) edges from G, another from the contraction of edge (1, 2)
    expected = nx.MultiGraph([(0, 1), (0, 1), (0, 1), (0, 0)])
    # One (0, 0) edge from G, another from the contraction of edge (0, 2), but
    # only if `selfloops` is True
    if selfloops:
        expected.add_edge(0, 0)

    assert edges_equal(actual.edges, expected.edges)
    if not copy:
        assert actual is G


def test_multigraph_keys():
    """Tests that multiedge keys are reset in new graph."""
    G = nx.path_graph(3, create_using=nx.MultiGraph())
    G.add_edge(0, 1, 5)
    G.add_edge(0, 0, 0)
    G.add_edge(0, 2, 5)
    actual = nx.contracted_nodes(G, 0, 2)
    expected = nx.MultiGraph()
    expected.add_edge(0, 1, 0)
    expected.add_edge(0, 1, 5)
    expected.add_edge(0, 1, 2)  # keyed as 2 b/c 2 edges already in G
    expected.add_edge(0, 0, 0)
    expected.add_edge(0, 0, 1)  # this comes from (0, 2, 5)
    assert edges_equal(actual.edges, expected.edges)


@pytest.mark.parametrize("store_contraction_as", ("contraction", "c", None))
@pytest.mark.parametrize("copy", (True, False))
@pytest.mark.parametrize("selfloops", (True, False))
def test_node_attributes(store_contraction_as, copy, selfloops):
    """Tests that node contraction preserves node attributes."""
    G = nx.cycle_graph(4)
    # Add some data to the two nodes being contracted.
    G.nodes[0]["foo"] = "bar"
    G.nodes[1]["baz"] = "xyzzy"
    actual = nx.contracted_nodes(
        G,
        0,
        1,
        copy=copy,
        self_loops=selfloops,
        store_contraction_as=store_contraction_as,
    )
    # We expect that contracting the nodes 0 and 1 in C_4 yields K_3, but
    # with nodes labeled 0, 2, and 3.
    expected = nx.complete_graph(3)
    expected = nx.relabel_nodes(expected, {1: 2, 2: 3})
    expected.nodes[0]["foo"] = "bar"
    # ... and a self-loop (0, 0), if self_loops=True
    if selfloops:
        expected.add_edge(0, 0)

    if store_contraction_as:
        cdict = {1: {"baz": "xyzzy"}}
        expected.nodes[0].update({"foo": "bar", store_contraction_as: cdict})

    assert nx.is_isomorphic(actual, expected)
    assert actual.nodes(data=True) == expected.nodes(data=True)
    if not copy:
        assert actual is G


@pytest.mark.parametrize("store_contraction_as", ("contraction", "c", None))
def test_edge_attributes(store_contraction_as):
    """Tests that node contraction preserves edge attributes."""
    # Shape: src1 --> dest <-- src2
    G = nx.DiGraph([("src1", "dest"), ("src2", "dest")])
    G["src1"]["dest"]["value"] = "src1-->dest"
    G["src2"]["dest"]["value"] = "src2-->dest"

    # New Shape: src1 --> dest
    H = nx.contracted_nodes(
        G, "src1", "src2", store_contraction_as=store_contraction_as
    )
    assert H.edges[("src1", "dest")]["value"] == "src1-->dest"  # Should be unchanged
    if store_contraction_as:
        assert (
            H.edges[("src1", "dest")][store_contraction_as][("src2", "dest")]["value"]
            == "src2-->dest"
        )
    else:
        assert store_contraction_as not in H.edges[("src1", "dest")]

    G = nx.MultiDiGraph(G)
    # New Shape: src1 -(x2)-> dest
    H = nx.contracted_nodes(
        G, "src1", "src2", store_contraction_as=store_contraction_as
    )
    # store_contraction should not affect multigraphs
    assert len(H.edges(("src1", "dest"))) == 2
    assert H.edges[("src1", "dest", 0)]["value"] == "src1-->dest"
    assert H.edges[("src1", "dest", 1)]["value"] == "src2-->dest"


def test_contract_loop_graph():
    """Tests for node contraction when nodes have loops."""
    G = nx.cycle_graph(4)
    G.add_edge(0, 0)
    actual = nx.contracted_nodes(G, 0, 1)
    expected = nx.complete_graph([0, 2, 3])
    expected.add_edge(0, 0)
    assert edges_equal(actual.edges, expected.edges)
    actual = nx.contracted_nodes(G, 1, 0)
    expected = nx.complete_graph([1, 2, 3])
    expected.add_edge(1, 1)
    assert edges_equal(actual.edges, expected.edges)


@pytest.mark.parametrize("store_contraction_as", ("contraction", "c", None))
@pytest.mark.parametrize("copy", (True, False))
@pytest.mark.parametrize("selfloops", (True, False))
def test_undirected_edge_contraction(store_contraction_as, copy, selfloops):
    """Tests for node contraction in an undirected graph."""
    G = nx.cycle_graph(4)
    actual = nx.contracted_edge(
        G,
        (0, 1),
        copy=copy,
        self_loops=selfloops,
        store_contraction_as=store_contraction_as,
    )

    expected = nx.cycle_graph(3)
    if selfloops:
        expected.add_edge(0, 0)

    assert nx.is_isomorphic(actual, expected)

    if not copy:
        assert actual is G

    # Test contracted node attributes
    if store_contraction_as is not None:
        assert actual.nodes[0][store_contraction_as] == {1: {}}
    else:
        assert actual.nodes[0] == {}
    # There should be no contracted edges for this case
    assert all(d == {} for _, _, d in actual.edges(data=True))


@pytest.mark.parametrize("edge", [(0, 1), (0, 1, 0)])
@pytest.mark.parametrize("store_contraction_as", ("contraction", "c", None))
@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("selfloops", [True, False])
def test_multigraph_edge_contraction(edge, store_contraction_as, copy, selfloops):
    """Tests for edge contraction in a multigraph"""
    G = nx.cycle_graph(4, create_using=nx.MultiGraph)
    actual = nx.contracted_edge(
        G,
        edge,
        copy=copy,
        self_loops=selfloops,
        store_contraction_as=store_contraction_as,
    )
    expected = nx.relabel_nodes(
        nx.complete_graph(3, create_using=nx.MultiGraph), {0: 0, 1: 2, 2: 3}
    )
    if selfloops:
        expected.add_edge(0, 0)

    assert edges_equal(actual.edges, expected.edges)
    if not copy:
        assert actual is G


def test_nonexistent_edge():
    """Tests that attempting to contract a nonexistent edge raises an
    exception.

    """
    G = nx.cycle_graph(4)
    with pytest.raises(ValueError):
        nx.contracted_edge(G, (0, 2))


def test_quotient_graph_multigraph_parallel_edges():
    MG = nx.MultiGraph([(0, 1, {"weight": 5}), (0, 1, {"weight": 10})])
    Q = nx.quotient_graph(MG, [{0}, {1}], relabel=True)
    assert Q.is_multigraph()
    assert Q.number_of_edges(0, 1) == 2
    weights = sorted(d["weight"] for _, _, d in Q.edges(data=True))
    assert weights == [5, 10]
    # Edge attribute dicts in Q must not alias MG
    Q[0][1][0]["weight"] = 999
    assert sorted(d["weight"] for _, _, d in MG.edges(data=True)) == [5, 10]

    MDG = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 5}),
            (0, 1, {"weight": 10}),
            (1, 0, {"weight": 3}),
        ]
    )
    QD = nx.quotient_graph(MDG, [{0}, {1}], relabel=True)
    assert QD.number_of_edges(0, 1) == 2
    assert QD.number_of_edges(1, 0) == 1
    assert sorted(d["weight"] for d in QD[0][1].values()) == [5, 10]
    assert [d["weight"] for d in QD[1][0].values()] == [3]

    QU = nx.quotient_graph(MDG, [{0}, {1}], relabel=True, create_using=nx.MultiGraph())
    assert QU.number_of_edges(0, 1) == 3
    assert sorted(d["weight"] for _, _, d in QU.edges(data=True)) == [3, 5, 10]


def test_quotient_graph_directed_weights_and_undirected_target():
    DG = nx.DiGraph([(0, 1, {"weight": 10}), (1, 0, {"weight": 1})])
    Q = nx.quotient_graph(DG, [{0}, {1}], relabel=True)
    assert Q[0][1]["weight"] == 10
    assert Q[1][0]["weight"] == 1

    QU = nx.quotient_graph(DG, [{0}, {1}], relabel=True, create_using=nx.Graph())
    assert QU.has_edge(0, 1)
    assert QU[0][1]["weight"] == 11

    DG_rev = nx.DiGraph([(1, 0, {"weight": 7})])
    Q_rev = nx.quotient_graph(DG_rev, [{0}, {1}], relabel=True, create_using=nx.Graph())
    assert Q_rev.has_edge(0, 1)
    assert Q_rev[0][1]["weight"] == 7


@pytest.mark.parametrize(
    "graph_type", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
@pytest.mark.parametrize("self_loops", [True, False])
@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("store_contraction_as", ["contraction", None])
def test_contracted_nodes_same_node(graph_type, self_loops, copy, store_contraction_as):
    G = graph_type()
    G.add_node(0, color="red")
    G.add_edge(0, 1, weight=2)
    G.add_edge(0, 0, weight=5)
    if G.is_multigraph():
        G.add_edge(0, 0, weight=6)
    expected_loops = 2 if G.is_multigraph() else 1

    H = nx.contracted_nodes(
        G,
        0,
        0,
        self_loops=self_loops,
        copy=copy,
        store_contraction_as=store_contraction_as,
    )
    if not copy:
        assert H is G
    else:
        assert G.number_of_edges(0, 0) == expected_loops
    assert 0 in H
    assert H.nodes[0] == {"color": "red"}
    assert H.has_edge(0, 1)
    if self_loops:
        assert H.number_of_edges(0, 0) == expected_loops
    else:
        assert not H.has_edge(0, 0)


@pytest.mark.parametrize(
    "graph_type", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_contracted_edge_self_loop_and_isolated_same_node(graph_type):
    G = graph_type([(0, 0)])
    G.nodes[0]["label"] = "keep"
    H = nx.contracted_edge(G, (0, 0), self_loops=False)
    assert list(H.nodes()) == [0]
    assert H.nodes[0] == {"label": "keep"}
    assert H.number_of_edges() == 0

    H_none = nx.contracted_edge(G, (0, 0), self_loops=False, store_contraction_as=None)
    assert list(H_none.nodes()) == [0]
    assert H_none.number_of_edges() == 0

    with pytest.raises(KeyError):
        nx.contracted_nodes(G, 99, 99)


def test_contracted_nodes_copy_does_not_alias_edge_attrs():
    P3 = nx.path_graph(3)
    nx.set_edge_attributes(P3, {(0, 1): 10, (1, 2): 100}, name="weight")
    H = nx.contracted_nodes(P3, 0, 2, copy=True)
    H[0][1]["contraction"][(2, 1)]["weight"] = 999
    assert P3[1][2]["weight"] == 100


def test_quotient_graph_narrow_numpy_and_mixed_decimal_weights():
    from decimal import Decimal

    np = pytest.importorskip("numpy")

    G_u8 = nx.Graph(
        [
            (0, 2, {"weight": np.uint8(200)}),
            (1, 2, {"weight": np.uint8(100)}),
            (0, 1, {"weight": np.uint8(10)}),
        ]
    )
    Q_u8 = nx.quotient_graph(G_u8, [{0, 1}, {2}], weight="weight", relabel=True)
    assert Q_u8[0][1]["weight"] == 300

    G_i8 = nx.Graph([(0, 2, {"weight": np.int8(80)}), (1, 2, {"weight": np.int8(80)})])
    Q_i8 = nx.quotient_graph(G_i8, [{0, 1}, {2}], weight="weight", relabel=True)
    assert Q_i8[0][1]["weight"] == 160

    DG_u8 = nx.DiGraph(
        [(0, 2, {"weight": np.uint8(200)}), (2, 1, {"weight": np.uint8(100)})]
    )
    QU = nx.quotient_graph(
        DG_u8, [{0, 1}, {2}], weight="weight", relabel=True, create_using=nx.Graph()
    )
    assert QU[0][1]["weight"] == 300

    G_mix = nx.Graph([(0, 2, {"weight": Decimal("1.5")}), (1, 2, {"weight": 2.0})])
    Q_mix = nx.quotient_graph(G_mix, [{0, 1}, {2}], weight="weight", relabel=True)
    assert Q_mix[0][1]["weight"] == pytest.approx(3.5)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize("copy", (True, False))
def test_contracted_nodes_non_string_edge_attr_keys(graph_cls, copy):
    G = graph_cls([(0, 1), (1, 2)])
    if G.is_multigraph():
        G[1][2][0][None] = 99
        G[1][2][0][123] = "v"
        G[1][2][0]["key"] = [1, 2]
    else:
        G[1][2][None] = 99
        G[1][2][123] = "v"
        G[1][2]["key"] = [1, 2]

    H = nx.contracted_nodes(G, 0, 1, copy=copy)
    assert H.has_edge(0, 2)
    edge_dict = H[0][2][0] if H.is_multigraph() else H[0][2]
    assert edge_dict[None] == 99
    assert edge_dict[123] == "v"
    assert edge_dict["key"] == [1, 2]
    if copy:
        edge_dict[None] = -1
        orig_dict = G[1][2][0] if G.is_multigraph() else G[1][2]
        assert orig_dict[None] == 99


@pytest.mark.parametrize("graph_cls", (nx.Graph, nx.DiGraph))
@pytest.mark.parametrize("store_contraction_as", ("contraction", "c"))
def test_contracted_nodes_copy_does_not_mutate_existing_contraction_dicts(
    graph_cls, store_contraction_as
):
    G = graph_cls()
    G.add_node(0, color="r")
    G.add_node(1, color="g")
    G.add_node(2, color="b")
    G.add_node(3, color="y")
    G.add_edge(0, 3, weight=1)
    G.add_edge(1, 3, weight=2)
    G.add_edge(2, 3, weight=3)

    H1 = nx.contracted_nodes(
        G, 0, 1, copy=True, store_contraction_as=store_contraction_as
    )
    h1_node_c_before = dict(H1.nodes[0][store_contraction_as])
    h1_edge_c_before = dict(H1.edges[(0, 3)][store_contraction_as])

    H2 = nx.contracted_nodes(
        H1, 0, 2, copy=True, store_contraction_as=store_contraction_as
    )
    # H1 must not be mutated by sequential copy=True contraction
    assert H1.nodes[0][store_contraction_as] == h1_node_c_before
    assert H1.edges[(0, 3)][store_contraction_as] == h1_edge_c_before
    assert H2.nodes[0][store_contraction_as] == {1: {"color": "g"}, 2: {"color": "b"}}
    assert H2.edges[(0, 3)][store_contraction_as] == {
        (1, 3): {"weight": 2},
        (2, 3): {"weight": 3},
    }

    # copy=False continues to mutate in-place
    H1_node_c_ref = H1.nodes[0][store_contraction_as]
    H1_edge_c_ref = H1.edges[(0, 3)][store_contraction_as]
    H3 = nx.contracted_nodes(
        H1, 0, 2, copy=False, store_contraction_as=store_contraction_as
    )
    assert H3 is H1
    assert H1.nodes[0][store_contraction_as] is H1_node_c_ref
    assert H1.edges[(0, 3)][store_contraction_as] is H1_edge_c_ref
    assert 2 in H1.nodes[0][store_contraction_as]
    assert (2, 3) in H1.edges[(0, 3)][store_contraction_as]


@pytest.mark.parametrize("copy", (True, False))
@pytest.mark.parametrize("self_loops", (True, False))
def test_contracted_nodes_digraph_self_loop_not_double_processed(copy, self_loops):
    # Simple DiGraph with only a self-loop on v must not synthesize a phantom contraction
    G = nx.DiGraph([(2, 2, {"w": 5})])
    G.add_node(1)
    H = nx.contracted_nodes(G, 1, 2, self_loops=self_loops, copy=copy)
    assert list(H.edges()) == [(1, 1)]
    assert H.edges[(1, 1)] == {"w": 5}
    assert "contraction" not in H.edges[(1, 1)]

    # Simple DiGraph with (1, 2) and (2, 2) and self_loops=False
    G2 = nx.DiGraph([(1, 2, {"w": 1}), (2, 2, {"w": 2})])
    H2 = nx.contracted_nodes(G2, 1, 2, self_loops=False, copy=copy)
    assert list(H2.edges()) == [(1, 1)]
    assert H2.edges[(1, 1)] == {"w": 2}
    assert "contraction" not in H2.edges[(1, 1)]

    # Simple DiGraph with (1, 2), (2, 1), and (2, 2) with self_loops=True
    G3 = nx.DiGraph([(1, 2, {"w": 1}), (2, 1, {"w": 3}), (2, 2, {"w": 2})])
    H3 = nx.contracted_nodes(G3, 1, 2, self_loops=True, copy=copy)
    assert H3.edges[(1, 1)]["w"] == 1
    assert H3.edges[(1, 1)]["contraction"] == {(2, 2): {"w": 2}, (2, 1): {"w": 3}}

    # MultiDiGraph preserves documented behavior (contraction.py doctest)
    MDG = nx.MultiDiGraph([(1, 2), (2, 2)])
    MH = nx.contracted_nodes(MDG, 1, 2, self_loops=self_loops, copy=copy)
    assert len(MH.edges()) == (3 if self_loops else 2)


@pytest.mark.parametrize(
    "graph_cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
)
@pytest.mark.parametrize("copy", (True, False))
@pytest.mark.parametrize("store_contraction_as", ("contraction", None))
def test_contracted_nodes_missing_u_or_v_raises_without_mutation(
    graph_cls, copy, store_contraction_as
):
    G = graph_cls([(0, 1)])
    G.add_node(2)
    orig_nodes = set(G.nodes())
    orig_edges = list(G.edges())

    for u, v in [(99, 0), (99, 2), (0, 99), (98, 99), (99, 99)]:
        with pytest.raises(KeyError):
            nx.contracted_nodes(
                G, u, v, copy=copy, store_contraction_as=store_contraction_as
            )
        assert set(G.nodes()) == orig_nodes
        assert list(G.edges()) == orig_edges


@pytest.mark.parametrize("graph_cls", (nx.MultiGraph, nx.MultiDiGraph))
def test_contracted_edge_multigraph_key_validation(graph_cls):
    MG = graph_cls()
    MG.add_edge(0, 1, key="k1", weight=5)
    MG.add_edge(1, 2, key=0, weight=7)

    # Valid 2-tuple, 3-tuple with key, 3-tuple with data dict, 4-tuple with key & dict
    for edge in [
        (0, 1),
        (0, 1, "k1"),
        (0, 1, {"weight": 5}),
        (0, 1, "k1", {"weight": 5}),
    ]:
        H = nx.contracted_edge(MG, edge, self_loops=False)
        assert set(H.nodes()) == {0, 2}

    # Missing edge key must raise ValueError
    for bad_edge in [(0, 1, "missing"), (0, 1, 99), (0, 1, 99, {"weight": 5})]:
        with pytest.raises(ValueError, match="does not exist"):
            nx.contracted_edge(MG, bad_edge)

    # Simple graphs still accept (u, v, data_dict)
    G = nx.Graph([(0, 1, {"weight": 5}), (1, 2, {"weight": 7})])
    HG = nx.contracted_edge(G, (0, 1, {"weight": 5}), self_loops=False)
    assert set(HG.nodes()) == {0, 2}


def test_quotient_graph_generator_partition_empty_blocks_and_weight_overflow():
    import decimal
    import math
    from decimal import Decimal

    # 1. Single-pass iterator partitions (e.g., connected_components)
    G_disc = nx.Graph([(0, 1), (2, 3)])
    Q_gen = nx.quotient_graph(G_disc, nx.connected_components(G_disc), relabel=True)
    assert nodes_equal(Q_gen.nodes(), [0, 1])
    assert edges_equal(Q_gen.edges(), [])

    G_path = nx.path_graph(4)
    gen_part = (blk for blk in [{0, 1}, {2, 3}])
    Q_path = nx.quotient_graph(G_path, gen_part, relabel=True)
    assert nodes_equal(Q_path.nodes(), [0, 1])
    assert edges_equal(Q_path.edges(), [(0, 1)])

    gen_of_gen = ((x for x in blk) for blk in [[0, 1], [2, 3]])
    Q_nested = nx.quotient_graph(G_path, gen_of_gen, relabel=True)
    assert nodes_equal(Q_nested.nodes(), [0, 1])
    assert edges_equal(Q_nested.edges(), [(0, 1)])

    # Empty partition [] and empty generator iter([]) stay valid
    Q_empty = nx.quotient_graph(G_path, iter([]), relabel=True)
    assert len(Q_empty) == 0

    # 2. Empty blocks inside a partition must raise NetworkXException
    for bad_part in (
        [set()],
        [{0, 1}, set(), {2, 3}],
        [{0, 1}, set(), set(), {2, 3}],
        {0: {0, 1}, 1: [], 2: {2, 3}},
    ):
        with pytest.raises(nx.NetworkXException):
            nx.quotient_graph(G_path, bad_part, relabel=True)

    # 3. _sum_edge_weights precision, overflow fallback, and FloatOperation-safe Decimal
    # Float cancellation: 1e16 + 1.0 - 1e16 == 1.0
    G_cancel = nx.Graph(
        [
            (0, 3, {"weight": 1e16}),
            (1, 3, {"weight": 1.0}),
            (2, 3, {"weight": -1e16}),
        ]
    )
    Q_cancel = nx.quotient_graph(G_cancel, [{0, 1, 2}, {3}], relabel=True)
    assert Q_cancel[0][1]["weight"] == 1.0

    # Intermediate float64 overflow: 1e308 + 1e308 - 1e308 == 1e308
    G_f308 = nx.Graph(
        [
            (0, 3, {"weight": 1e308}),
            (1, 3, {"weight": 1e308}),
            (2, 3, {"weight": -1e308}),
        ]
    )
    Q_f308 = nx.quotient_graph(G_f308, [{0, 1, 2}, {3}], relabel=True)
    assert Q_f308[0][1]["weight"] == 1e308

    # +inf and -inf sum to NaN (no ValueError from math.fsum)
    G_inf_cancel = nx.Graph(
        [(0, 2, {"weight": math.inf}), (1, 2, {"weight": -math.inf})]
    )
    Q_inf_cancel = nx.quotient_graph(G_inf_cancel, [{0, 1}, {2}], relabel=True)
    assert math.isnan(Q_inf_cancel[0][1]["weight"])

    # Huge int + float: 10**400 + 1.0 -> inf (no OverflowError), cancellation -> 1.0
    G_big_f = nx.Graph([(0, 2, {"weight": 10**400}), (1, 2, {"weight": 1.0})])
    Q_big_f = nx.quotient_graph(G_big_f, [{0, 1}, {2}], relabel=True)
    assert math.isinf(Q_big_f[0][1]["weight"]) and Q_big_f[0][1]["weight"] > 0

    G_big_cancel = nx.Graph(
        [
            (0, 3, {"weight": 10**400}),
            (1, 3, {"weight": -(10**400)}),
            (2, 3, {"weight": 1.0}),
        ]
    )
    Q_big_cancel = nx.quotient_graph(G_big_cancel, [{0, 1, 2}, {3}], relabel=True)
    assert Q_big_cancel[0][1]["weight"] == 1.0

    # Large int + float precision loss (> 2**53)
    G_i60 = nx.Graph(
        [
            (0, 3, {"weight": (1 << 60) + 1}),
            (1, 3, {"weight": -(1 << 60)}),
            (2, 3, {"weight": 0.5}),
        ]
    )
    Q_i60 = nx.quotient_graph(G_i60, [{0, 1, 2}, {3}], relabel=True)
    assert Q_i60[0][1]["weight"] == 1.5

    # Mixed Decimal("1e500") + 2.0 under FloatOperation trap must stay finite Decimal
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        G_dec_huge = nx.Graph(
            [(0, 2, {"weight": Decimal("1e500")}), (1, 2, {"weight": 2.0})]
        )
        Q_dec_huge = nx.quotient_graph(G_dec_huge, [{0, 1}, {2}], relabel=True)
        w_dh = Q_dec_huge[0][1]["weight"]
        assert isinstance(w_dh, Decimal)
        assert w_dh.is_finite()
        assert w_dh == Decimal("1e500") + Decimal(2)

        G_dec_small = nx.Graph(
            [(0, 2, {"weight": Decimal("1.5")}), (1, 2, {"weight": 2.0})]
        )
        Q_dec_small = nx.quotient_graph(G_dec_small, [{0, 1}, {2}], relabel=True)
        assert Q_dec_small[0][1]["weight"] == Decimal("3.5")


def test_quotient_graph_decimal_cancellation_fraction_mix_and_snan():
    import decimal
    from decimal import Decimal
    from fractions import Fraction
    from time import perf_counter

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # 1. Decimal cancellation on cross-block edges
        G_dec_cancel = nx.Graph(
            [
                (0, 3, {"weight": Decimal("1e30")}),
                (1, 3, {"weight": Decimal("1")}),
                (2, 3, {"weight": Decimal("-1e30")}),
            ]
        )
        Q_dec_cancel = nx.quotient_graph(G_dec_cancel, [{0, 1, 2}, {3}], relabel=True)
        w_dc = Q_dec_cancel[0][1]["weight"]
        assert isinstance(w_dc, Decimal)
        assert w_dc == Decimal("1")

        # Parallel edges in MultiGraph quotient into simple Graph
        MG_dec_cancel = nx.MultiGraph(
            [
                (0, 1, {"weight": Decimal("1e30")}),
                (0, 1, {"weight": Decimal("1")}),
                (0, 1, {"weight": Decimal("-1e30")}),
            ]
        )
        QM = nx.quotient_graph(
            MG_dec_cancel, [{0}, {1}], relabel=True, create_using=nx.Graph()
        )
        assert QM[0][1]["weight"] == Decimal("1")

        # 2. Mixed Decimal + Fraction (exp <= 1000 -> exact Fraction)
        G_dq = nx.Graph(
            [
                (0, 2, {"weight": Decimal("1.5")}),
                (1, 2, {"weight": Fraction(1, 3)}),
            ]
        )
        Q_dq = nx.quotient_graph(G_dq, [{0, 1}, {2}], relabel=True)
        assert isinstance(Q_dq[0][1]["weight"], Fraction)
        assert Q_dq[0][1]["weight"] == Fraction(11, 6)

        # Mixed Decimal cancellation + Fraction
        G_dq_cancel = nx.Graph(
            [
                (0, 3, {"weight": Decimal("1e30")}),
                (1, 3, {"weight": Fraction(1, 3)}),
                (2, 3, {"weight": Decimal("-1e30")}),
            ]
        )
        Q_dq_cancel = nx.quotient_graph(G_dq_cancel, [{0, 1, 2}, {3}], relabel=True)
        assert isinstance(Q_dq_cancel[0][1]["weight"], Fraction)
        assert Q_dq_cancel[0][1]["weight"] == Fraction(1, 3)

        # Mixed Decimal + float + Fraction
        G_dfq = nx.Graph(
            [
                (0, 3, {"weight": Decimal("1.5")}),
                (1, 3, {"weight": 0.5}),
                (2, 3, {"weight": Fraction(1, 3)}),
            ]
        )
        Q_dfq = nx.quotient_graph(G_dfq, [{0, 1, 2}, {3}], relabel=True)
        assert isinstance(Q_dfq[0][1]["weight"], Fraction)
        assert Q_dfq[0][1]["weight"] == Fraction(7, 3)

        # 3. Huge Decimal (>1000 exp) cancellation & mixed with Fraction (no giant Fraction)
        G_huge_cancel = nx.Graph(
            [
                (0, 3, {"weight": Decimal("1e5000")}),
                (1, 3, {"weight": Fraction(1, 2)}),
                (2, 3, {"weight": Decimal("-1e5000")}),
            ]
        )
        t0 = perf_counter()
        Q_huge_cancel = nx.quotient_graph(G_huge_cancel, [{0, 1, 2}, {3}], relabel=True)
        assert perf_counter() - t0 < 0.5
        assert isinstance(Q_huge_cancel[0][1]["weight"], Decimal)
        assert Q_huge_cancel[0][1]["weight"] == Decimal("0.5")

        # 4. Decimal("sNaN") respects InvalidOperation trap
        G_snan = nx.Graph(
            [(0, 2, {"weight": Decimal("sNaN")}), (1, 2, {"weight": Decimal("1")})]
        )
        with pytest.raises(decimal.InvalidOperation):
            nx.quotient_graph(G_snan, [{0, 1}, {2}], relabel=True)

        G_snan_single = nx.Graph([(0, 1, {"weight": Decimal("sNaN")})])
        with pytest.raises(decimal.InvalidOperation):
            nx.quotient_graph(G_snan_single, [{0}, {1}], relabel=True)

        # Untrapped sNaN returns quiet Decimal("NaN")
        ctx.traps[decimal.InvalidOperation] = False
        Q_snan_q = nx.quotient_graph(G_snan, [{0, 1}, {2}], relabel=True)
        assert Q_snan_q[0][1]["weight"].is_qnan()
