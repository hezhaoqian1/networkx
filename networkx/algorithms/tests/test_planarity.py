import itertools
from collections import Counter

import pytest

import networkx as nx
from networkx.algorithms.planarity import (
    check_planarity_recursive,
    get_counterexample,
    get_counterexample_recursive,
)


class TestLRPlanarity:
    """Nose Unit tests for the :mod:`networkx.algorithms.planarity` module.

    Tests three things:
    1. Check that the result is correct
        (returns planar if and only if the graph is actually planar)
    2. In case a counter example is returned: Check if it is correct
    3. In case an embedding is returned: Check if its actually an embedding
    """

    @staticmethod
    def check_graph(G, is_planar=None):
        """Raises an exception if the lr_planarity check returns a wrong result

        Parameters
        ----------
        G : NetworkX graph
        is_planar : bool
            The expected result of the planarity check.
            If set to None only counter example or embedding are verified.

        """

        # obtain results of planarity check
        is_planar_lr, result = nx.check_planarity(G, True)
        is_planar_lr_rec, result_rec = check_planarity_recursive(G, True)

        if is_planar is not None:
            # set a message for the assert
            if is_planar:
                msg = "Wrong planarity check result. Should be planar."
            else:
                msg = "Wrong planarity check result. Should be non-planar."

            # check if the result is as expected
            assert is_planar == is_planar_lr, msg
            assert is_planar == is_planar_lr_rec, msg

        if is_planar_lr:
            # check embedding
            check_embedding(G, result)
            check_embedding(G, result_rec)
        else:
            # check counter example
            check_counterexample(G, result)
            check_counterexample(G, result_rec)

    def test_simple_planar_graph(self):
        e = [
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 6),
            (6, 7),
            (7, 1),
            (1, 5),
            (5, 2),
            (2, 4),
            (4, 5),
            (5, 7),
        ]
        self.check_graph(nx.Graph(e), is_planar=True)

    def test_planar_with_selfloop(self):
        e = [
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
            (5, 5),
            (1, 2),
            (1, 3),
            (1, 5),
            (2, 5),
            (2, 4),
            (3, 4),
            (3, 5),
            (4, 5),
        ]
        self.check_graph(nx.Graph(e), is_planar=True)

    def test_k3_3(self):
        self.check_graph(nx.complete_bipartite_graph(3, 3), is_planar=False)

    def test_k5(self):
        self.check_graph(nx.complete_graph(5), is_planar=False)

    def test_multiple_components_planar(self):
        e = [(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4)]
        self.check_graph(nx.Graph(e), is_planar=True)

    def test_multiple_components_non_planar(self):
        G = nx.complete_graph(5)
        # add another planar component to the non planar component
        # G stays non planar
        G.add_edges_from([(6, 7), (7, 8), (8, 6)])
        self.check_graph(G, is_planar=False)

    def test_non_planar_with_selfloop(self):
        G = nx.complete_graph(5)
        # add self loops
        for i in range(5):
            G.add_edge(i, i)
        self.check_graph(G, is_planar=False)

    def test_non_planar1(self):
        # tests a graph that has no subgraph directly isomorph to K5 or K3_3
        e = [
            (1, 5),
            (1, 6),
            (1, 7),
            (2, 6),
            (2, 3),
            (3, 5),
            (3, 7),
            (4, 5),
            (4, 6),
            (4, 7),
        ]
        self.check_graph(nx.Graph(e), is_planar=False)

    def test_loop(self):
        # test a graph with a selfloop
        e = [(1, 2), (2, 2)]
        G = nx.Graph(e)
        self.check_graph(G, is_planar=True)

    def test_comp(self):
        # test multiple component graph
        e = [(1, 2), (3, 4)]
        G = nx.Graph(e)
        G.remove_edge(1, 2)
        self.check_graph(G, is_planar=True)

    def test_goldner_harary(self):
        # test goldner-harary graph (a maximal planar graph)
        e = [
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 7),
            (1, 8),
            (1, 10),
            (1, 11),
            (2, 3),
            (2, 4),
            (2, 6),
            (2, 7),
            (2, 9),
            (2, 10),
            (2, 11),
            (3, 4),
            (4, 5),
            (4, 6),
            (4, 7),
            (5, 7),
            (6, 7),
            (7, 8),
            (7, 9),
            (7, 10),
            (8, 10),
            (9, 10),
            (10, 11),
        ]
        G = nx.Graph(e)
        self.check_graph(G, is_planar=True)

    def test_planar_multigraph(self):
        G = nx.MultiGraph([(1, 2), (1, 2), (1, 2), (1, 2), (2, 3), (3, 1)])
        self.check_graph(G, is_planar=True)

    def test_non_planar_multigraph(self):
        G = nx.MultiGraph(nx.complete_graph(5))
        G.add_edges_from([(1, 2)] * 5)
        self.check_graph(G, is_planar=False)

    def test_planar_digraph(self):
        G = nx.DiGraph([(1, 2), (2, 3), (2, 4), (4, 1), (4, 2), (1, 4), (3, 2)])
        self.check_graph(G, is_planar=True)

    def test_non_planar_digraph(self):
        G = nx.DiGraph(nx.complete_graph(5))
        G.remove_edge(1, 2)
        G.remove_edge(4, 1)
        self.check_graph(G, is_planar=False)

    def test_single_component(self):
        # Test a graph with only a single node
        G = nx.Graph()
        G.add_node(1)
        self.check_graph(G, is_planar=True)

    def test_graph1(self):
        G = nx.Graph(
            [
                (3, 10),
                (2, 13),
                (1, 13),
                (7, 11),
                (0, 8),
                (8, 13),
                (0, 2),
                (0, 7),
                (0, 10),
                (1, 7),
            ]
        )
        self.check_graph(G, is_planar=True)

    def test_graph2(self):
        G = nx.Graph(
            [
                (1, 2),
                (4, 13),
                (0, 13),
                (4, 5),
                (7, 10),
                (1, 7),
                (0, 3),
                (2, 6),
                (5, 6),
                (7, 13),
                (4, 8),
                (0, 8),
                (0, 9),
                (2, 13),
                (6, 7),
                (3, 6),
                (2, 8),
            ]
        )
        self.check_graph(G, is_planar=False)

    def test_graph3(self):
        G = nx.Graph(
            [
                (0, 7),
                (3, 11),
                (3, 4),
                (8, 9),
                (4, 11),
                (1, 7),
                (1, 13),
                (1, 11),
                (3, 5),
                (5, 7),
                (1, 3),
                (0, 4),
                (5, 11),
                (5, 13),
            ]
        )
        self.check_graph(G, is_planar=False)

    def test_counterexample_planar(self):
        with pytest.raises(nx.NetworkXException):
            # Try to get a counterexample of a planar graph
            G = nx.Graph()
            G.add_node(1)
            get_counterexample(G)

    def test_counterexample_planar_recursive(self):
        with pytest.raises(nx.NetworkXException):
            # Try to get a counterexample of a planar graph
            G = nx.Graph()
            G.add_node(1)
            get_counterexample_recursive(G)

    def test_edge_removal_from_planar_embedding(self):
        # PlanarEmbedding.check_structure() must succeed after edge removal
        edges = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (0, 3))
        G = nx.Graph(edges)
        cert, P = nx.check_planarity(G)
        assert cert is True
        P.remove_edge(0, 2)
        self.check_graph(P, is_planar=True)
        P.add_half_edge_ccw(1, 3, 2)
        P.add_half_edge_cw(3, 1, 2)
        self.check_graph(P, is_planar=True)
        P.remove_edges_from(((0, 3), (1, 3)))
        self.check_graph(P, is_planar=True)

    @pytest.mark.parametrize("graph_type", (nx.Graph, nx.MultiGraph))
    def test_graph_planar_embedding_to_undirected(self, graph_type):
        G = graph_type([(0, 1), (0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
        is_planar, P = nx.check_planarity(G)
        assert is_planar
        U = P.to_undirected()
        assert isinstance(U, nx.Graph)
        assert all((d == {} for _, _, d in U.edges(data=True)))

    @pytest.mark.parametrize(
        "reciprocal, as_view", [(True, True), (True, False), (False, True)]
    )
    def test_planar_embedding_to_undirected_invalid_parameters(
        self, reciprocal, as_view
    ):
        G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
        is_planar, P = nx.check_planarity(G)
        assert is_planar
        with pytest.raises(ValueError, match="is not supported for PlanarEmbedding."):
            P.to_undirected(reciprocal=reciprocal, as_view=as_view)


def check_embedding(G, embedding):
    """Raises an exception if the combinatorial embedding is not correct

    Parameters
    ----------
    G : NetworkX graph
    embedding : a dict mapping nodes to a list of edges
        This specifies the ordering of the outgoing edges from a node for
        a combinatorial embedding

    Notes
    -----
    Checks the following things:
        - The type of the embedding is correct
        - The nodes and edges match the original graph
        - Every half edge has its matching opposite half edge
        - No intersections of edges (checked by Euler's formula)
    """

    if not isinstance(embedding, nx.PlanarEmbedding):
        raise nx.NetworkXException("Bad embedding. Not of type nx.PlanarEmbedding")

    # Check structure
    embedding.check_structure()

    # Check that graphs are equivalent

    assert set(G.nodes) == set(embedding.nodes), (
        "Bad embedding. Nodes don't match the original graph."
    )

    # Check that the edges are equal
    g_edges = set()
    for edge in G.edges:
        if edge[0] != edge[1]:
            g_edges.add((edge[0], edge[1]))
            g_edges.add((edge[1], edge[0]))
    assert g_edges == set(embedding.edges), (
        "Bad embedding. Edges don't match the original graph."
    )


def check_counterexample(G, sub_graph):
    """Raises an exception if the counterexample is wrong.

    Parameters
    ----------
    G : NetworkX graph
    subdivision_nodes : set
        A set of nodes inducing a subgraph as a counterexample
    """
    # 1. Create the sub graph
    sub_graph = nx.Graph(sub_graph)

    # 2. Remove self loops
    for u in sub_graph:
        if sub_graph.has_edge(u, u):
            sub_graph.remove_edge(u, u)

    # keep track of nodes we might need to contract
    contract = list(sub_graph)

    # 3. Contract Edges
    while len(contract) > 0:
        contract_node = contract.pop()
        if contract_node not in sub_graph:
            # Node was already contracted
            continue
        degree = sub_graph.degree[contract_node]
        # Check if we can remove the node
        if degree == 2:
            # Get the two neighbors
            neighbors = iter(sub_graph[contract_node])
            u = next(neighbors)
            v = next(neighbors)
            # Save nodes for later
            contract.append(u)
            contract.append(v)
            # Contract edge
            sub_graph.remove_node(contract_node)
            sub_graph.add_edge(u, v)

    # 4. Check for isomorphism with K5 or K3_3 graphs
    if len(sub_graph) == 5:
        if not nx.is_isomorphic(nx.complete_graph(5), sub_graph):
            raise nx.NetworkXException("Bad counter example.")
    elif len(sub_graph) == 6:
        if not nx.is_isomorphic(nx.complete_bipartite_graph(3, 3), sub_graph):
            raise nx.NetworkXException("Bad counter example.")
    else:
        raise nx.NetworkXException("Bad counter example.")


def _assert_half_edge_partition(embedding, faces):
    face_half_edges = (
        (u, v) for u in embedding for v in embedding.neighbors_cw_order(u)
    )
    embedding_half_edges = (
        (u, f[i % len(f)]) for f in faces if f for i, u in enumerate(f, 1)
    )
    assert Counter(face_half_edges) == Counter(embedding_half_edges)
    assert all(count == 1 for count in Counter(face_half_edges).values())


class TestPlanarEmbeddingClass:
    def test_add_half_edge(self):
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(0, 1)
        with pytest.raises(
            nx.NetworkXException, match="Invalid clockwise reference node."
        ):
            embedding.add_half_edge(0, 2, cw=3)
        with pytest.raises(
            nx.NetworkXException, match="Invalid counterclockwise reference node."
        ):
            embedding.add_half_edge(0, 2, ccw=3)
        with pytest.raises(
            nx.NetworkXException, match="Only one of cw/ccw can be specified."
        ):
            embedding.add_half_edge(0, 2, cw=1, ccw=1)
        with pytest.raises(
            nx.NetworkXException,
            match=(
                r"Node already has out-half-edge\(s\), either"
                " cw or ccw reference node required."
            ),
        ):
            embedding.add_half_edge(0, 2)
        # these should work
        embedding.add_half_edge(0, 2, cw=1)
        embedding.add_half_edge(0, 3, ccw=1)
        assert sorted(embedding.edges(data=True)) == [
            (0, 1, {"ccw": 2, "cw": 3}),
            (0, 2, {"cw": 1, "ccw": 3}),
            (0, 3, {"cw": 2, "ccw": 1}),
        ]

    def test_get_data(self):
        embedding = self.get_star_embedding(4)
        data = embedding.get_data()
        data_cmp = {0: [3, 2, 1], 1: [0], 2: [0], 3: [0]}
        assert data == data_cmp

    def test_edge_removal(self):
        embedding = nx.PlanarEmbedding()
        embedding.set_data(
            {
                1: [2, 5, 7],
                2: [1, 3, 4, 5],
                3: [2, 4],
                4: [3, 6, 5, 2],
                5: [7, 1, 2, 4],
                6: [4, 7],
                7: [6, 1, 5],
            }
        )
        # remove_edges_from() calls remove_edge(), so both are tested here
        embedding.remove_edges_from(((5, 4), (1, 5)))
        embedding.check_structure()
        embedding_expected = nx.PlanarEmbedding()
        embedding_expected.set_data(
            {
                1: [2, 7],
                2: [1, 3, 4, 5],
                3: [2, 4],
                4: [3, 6, 2],
                5: [7, 2],
                6: [4, 7],
                7: [6, 1, 5],
            }
        )
        assert nx.utils.graphs_equal(embedding, embedding_expected)

    def test_missing_edge_orientation(self):
        embedding = nx.PlanarEmbedding({1: {2: {}}, 2: {1: {}}})
        with pytest.raises(nx.NetworkXException):
            # Invalid structure because the orientation of the edge was not set
            embedding.check_structure()

    def test_invalid_edge_orientation(self):
        embedding = nx.PlanarEmbedding(
            {
                1: {2: {"cw": 2, "ccw": 2}},
                2: {1: {"cw": 1, "ccw": 1}},
                1: {3: {}},
                3: {1: {}},
            }
        )
        with pytest.raises(nx.NetworkXException):
            embedding.check_structure()

    def test_missing_half_edge(self):
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(1, 2)
        with pytest.raises(nx.NetworkXException):
            # Invalid structure because other half edge is missing
            embedding.check_structure()

    def test_not_fulfilling_euler_formula(self):
        embedding = nx.PlanarEmbedding()
        for i in range(5):
            ref = None
            for j in range(5):
                if i != j:
                    embedding.add_half_edge(i, j, cw=ref)
                    ref = j
        with pytest.raises(nx.NetworkXException):
            embedding.check_structure()

    def test_missing_reference(self):
        embedding = nx.PlanarEmbedding()
        with pytest.raises(nx.NetworkXException, match="Invalid reference node."):
            embedding.add_half_edge(1, 2, ccw=3)

    def test_connect_components(self):
        embedding = nx.PlanarEmbedding()
        embedding.connect_components(1, 2)

    def test_successful_face_traversal(self):
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(1, 2)
        embedding.add_half_edge(2, 1)
        face = embedding.traverse_face(1, 2)
        assert face == [1, 2]

    def test_unsuccessful_face_traversal(self):
        embedding = nx.PlanarEmbedding(
            {1: {2: {"cw": 3, "ccw": 2}}, 2: {1: {"cw": 3, "ccw": 1}}}
        )
        with pytest.raises(nx.NetworkXException):
            embedding.traverse_face(1, 2)

    def test_faces_cycle_graph_and_half_edge_partition(self):
        graph = nx.cycle_graph(4)
        _, embedding = nx.check_planarity(graph)

        faces = list(embedding.faces())

        assert len(faces) == 2
        _assert_half_edge_partition(embedding, faces)

    def test_faces_tree_has_single_face_walk_with_repeated_vertices(self):
        graph = nx.path_graph(4)
        _, embedding = nx.check_planarity(graph)

        faces = list(embedding.faces())

        assert len(faces) == 1
        assert len(faces[0]) == 2 * graph.number_of_edges()
        assert len(set(faces[0])) < len(faces[0])
        _assert_half_edge_partition(embedding, faces)

    def test_faces_k4_match_euler_formula(self):
        graph = nx.complete_graph(4)
        _, embedding = nx.check_planarity(graph)

        faces = list(embedding.faces())

        assert len(faces) == graph.number_of_edges() - graph.number_of_nodes() + 2
        assert sorted(len(face) for face in faces) == [3, 3, 3, 3]
        _assert_half_edge_partition(embedding, faces)

    def test_faces_disconnected_components_return_component_local_boundary_walks(
        self,
    ):
        graph = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
        _, embedding = nx.check_planarity(graph)

        faces = list(embedding.faces())

        assert len(faces) == 4
        _assert_half_edge_partition(embedding, faces)

    def test_faces_isolated_nodes_have_no_faces(self):
        graph = nx.empty_graph(5)
        _, embedding = nx.check_planarity(graph)

        faces = list(embedding.faces())

        assert faces == []

    def test_forbidden_methods(self):
        embedding = nx.PlanarEmbedding()
        embedding.add_node(42)  # no exception
        embedding.add_nodes_from([(23, 24)])  # no exception
        with pytest.raises(NotImplementedError):
            embedding.add_edge(1, 3)
        with pytest.raises(NotImplementedError):
            embedding.add_edges_from([(0, 2), (1, 4)])
        with pytest.raises(NotImplementedError):
            embedding.add_weighted_edges_from([(0, 2, 350), (1, 4, 125)])

    def test_add_half_edge_duplicate_raises_and_preserves_structure(self):
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(0, 1)
        embedding.add_half_edge(1, 0)
        embedding.add_half_edge(0, 2, cw=1)
        embedding.add_half_edge(2, 0)
        with pytest.raises(nx.NetworkXError, match="already exists"):
            embedding.add_half_edge(0, 1, cw=2)
        with pytest.raises(nx.NetworkXError, match="already exists"):
            embedding.add_half_edge(0, 1, ccw=2)
        with pytest.raises(nx.NetworkXError, match="already exists"):
            embedding.add_half_edge(0, 1)
        # Cyclic ordering must remain intact (no self-loop lasso / infinite loop)
        embedding.check_structure()
        assert embedding.get_data() == {0: [2, 1], 1: [0], 2: [0]}
        assert len(list(embedding.faces())) == 1

    def test_set_data_preserves_isolated_nodes(self):
        data = {0: [], 1: [2], 2: [1]}
        embedding = nx.PlanarEmbedding()
        embedding.set_data(data)
        embedding.check_structure()
        assert embedding.get_data() == data

        isolated = {0: [], 1: []}
        embedding_iso = nx.PlanarEmbedding()
        embedding_iso.set_data(isolated)
        embedding_iso.check_structure()
        assert embedding_iso.get_data() == isolated

    def test_remove_node_with_self_loop(self):
        # Single node with self-loop
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(0, 0)
        embedding.remove_node(0)
        assert len(embedding) == 0
        embedding.check_structure()

        # Node with self-loop and other neighbors
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(0, 0)
        embedding.add_half_edge(0, 1, cw=0)
        embedding.add_half_edge(0, 2, cw=1)
        embedding.add_half_edge(1, 0)
        embedding.add_half_edge(1, 2, cw=0)
        embedding.add_half_edge(2, 0)
        embedding.add_half_edge(2, 1, cw=0)
        embedding.remove_node(0)
        assert set(embedding.nodes) == {1, 2}
        embedding.check_structure()
        assert embedding.get_data() == {1: [2], 2: [1]}

    def test_remove_edge_self_loop(self):
        # Standalone self-loop
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(0, 0)
        embedding.remove_edge(0, 0)
        assert list(embedding.nodes) == [0]
        assert list(embedding.edges) == []
        embedding.check_structure()
        with pytest.raises(nx.NetworkXError):
            embedding.remove_edge(0, 0)

        # Self-loop alongside normal edges
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(0, 0)
        embedding.add_half_edge(0, 1, cw=0)
        embedding.add_half_edge(0, 2, cw=1)
        embedding.add_half_edge(1, 0)
        embedding.add_half_edge(2, 0)
        embedding.remove_edge(0, 0)
        assert not embedding.has_edge(0, 0)
        embedding.check_structure()
        assert embedding.get_data() == {0: [2, 1], 1: [0], 2: [0]}

        # remove_edges_from with self-loop
        embedding.add_half_edge(0, 0, cw=1)
        embedding.remove_edges_from([(0, 0)])
        assert not embedding.has_edge(0, 0)
        embedding.check_structure()
        assert embedding.get_data() == {0: [2, 1], 1: [0], 2: [0]}

    def test_graph_views_methods(self):
        G = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
        is_planar, P = nx.check_planarity(G)
        assert is_planar

        expected_sub_data = {v: P.get_data()[v] for v in [0, 1, 2]}
        views = [
            P.subgraph([0, 1, 2]),
            nx.subgraph_view(P, filter_node=lambda n: n < 3),
            nx.restricted_view(P, [3, 4, 5], []),
        ]
        for view in views:
            assert view.get_data() == expected_sub_data
            for v in view:
                assert list(view.neighbors_cw_order(v)) == list(P.neighbors_cw_order(v))
            faces = list(view.faces())
            assert len(faces) == 2
            _assert_half_edge_partition(view, faces)
            view.check_structure()

        # Read-only graph view via copy(as_view=True)
        copy_view = P.copy(as_view=True)
        assert copy_view.get_data() == P.get_data()
        assert len(list(copy_view.faces())) == 4
        copy_view.check_structure()

        # Subgraph slicing incident edges leaves dangling cw/ccw references
        _, P_k4 = nx.check_planarity(nx.complete_graph(4))
        bad_view = P_k4.subgraph([0, 1, 2])
        with pytest.raises(nx.NetworkXException):
            list(bad_view.neighbors_cw_order(0))
        with pytest.raises(nx.NetworkXException):
            bad_view.check_structure()

    def test_check_structure_missing_or_inconsistent_ccw(self):
        # Missing 'ccw' must raise NetworkXException, not raw KeyError
        emb_no_ccw = nx.PlanarEmbedding({0: {1: {"cw": 1}}, 1: {0: {"cw": 0}}})
        with pytest.raises(nx.NetworkXException):
            emb_no_ccw.check_structure()

        # Missing 'ccw' on single-node self-loop
        emb_loop_no_ccw = nx.PlanarEmbedding({0: {0: {"cw": 0}}})
        with pytest.raises(nx.NetworkXException):
            emb_loop_no_ccw.check_structure()

        # 'ccw' pointing to non-neighbor
        emb_bad_ccw = nx.PlanarEmbedding(
            {0: {1: {"cw": 1, "ccw": 99}}, 1: {0: {"cw": 0, "ccw": 0}}}
        )
        with pytest.raises(nx.NetworkXException):
            emb_bad_ccw.check_structure()

        # 'ccw' pointing to valid neighbor, but not inverse of 'cw'
        emb_inconsistent = nx.PlanarEmbedding(
            {
                0: {
                    1: {"cw": 2, "ccw": 2},
                    2: {"cw": 3, "ccw": 1},
                    3: {"cw": 1, "ccw": 2},
                },
                1: {0: {"cw": 0, "ccw": 0}},
                2: {0: {"cw": 0, "ccw": 0}},
                3: {0: {"cw": 0, "ccw": 0}},
            }
        )
        with pytest.raises(nx.NetworkXException):
            emb_inconsistent.check_structure()

        # Missing 'cw' and dangling 'cw' in neighbors_cw_order raise NetworkXException
        emb_no_cw = nx.PlanarEmbedding({0: {1: {"ccw": 1}}, 1: {0: {"ccw": 0}}})
        with pytest.raises(nx.NetworkXException):
            list(emb_no_cw.neighbors_cw_order(0))
        emb_bad_cw_deg1 = nx.PlanarEmbedding(
            {0: {1: {"cw": 99, "ccw": 1}}, 1: {0: {"cw": 0, "ccw": 0}}}
        )
        gen = emb_bad_cw_deg1.neighbors_cw_order(0)
        assert next(gen) == 1
        with pytest.raises(nx.NetworkXException):
            next(gen)
        emb_bad_cw_deg2 = nx.PlanarEmbedding(
            {
                0: {1: {"cw": 2, "ccw": 2}, 2: {"cw": 99, "ccw": 1}},
                1: {0: {"cw": 0, "ccw": 0}},
                2: {0: {"cw": 0, "ccw": 0}},
            }
        )
        gen = emb_bad_cw_deg2.neighbors_cw_order(0)
        assert next(gen) == 2
        with pytest.raises(nx.NetworkXException):
            next(gen)

    def test_malformed_cw_lasso_raises(self):
        embedding = nx.PlanarEmbedding(
            {
                0: {
                    1: {"cw": 2, "ccw": 2},
                    2: {"cw": 1, "ccw": 1},
                    3: {"cw": 1, "ccw": 3},
                },
                1: {0: {"cw": 0, "ccw": 0}},
                2: {0: {"cw": 0, "ccw": 0}},
                3: {0: {"cw": 0, "ccw": 0}},
            }
        )
        # Bound with islice first so an unguarded loop fails cleanly instead of hanging
        with pytest.raises(nx.NetworkXException):
            list(itertools.islice(embedding.neighbors_cw_order(0), 10))
        with pytest.raises(nx.NetworkXException):
            list(embedding.neighbors_cw_order(0))
        with pytest.raises(nx.NetworkXException):
            embedding.get_data()
        with pytest.raises(nx.NetworkXException):
            embedding.check_structure()

    def test_neighbors_cw_order_live_mutation_and_triangulation(self):
        # Adding a half-edge mid-iteration must be observed and terminate cleanly
        embedding = nx.PlanarEmbedding()
        embedding.add_half_edge(0, 1)
        embedding.add_half_edge(1, 0)
        seen = []
        for nbr in embedding.neighbors_cw_order(0):
            seen.append(nbr)
            if nbr == 1:
                embedding.add_half_edge(0, 2, ccw=1)
                embedding.add_half_edge(2, 0)
        assert seen == [1, 2]
        embedding.check_structure()

        # triangulate_embedding mutates half-edges during neighbors_cw_order iteration
        graphs = [
            nx.graph_atlas(333),
            nx.graph_atlas(403),
            nx.graph_atlas(420),
            nx.graph_atlas(487),
            nx.gnp_random_graph(12, 0.25, seed=184),
        ]
        for G in graphs:
            is_planar, emb = nx.check_planarity(G)
            assert is_planar
            pos = nx.combinatorial_embedding_to_pos(emb)
            assert set(pos) == set(G)
            pos_full = nx.combinatorial_embedding_to_pos(emb, fully_triangulate=True)
            assert set(pos_full) == set(G)

    def test_planar_layout_with_mid_iteration_triangulation(self):
        pytest.importorskip("numpy")
        graphs = [
            nx.graph_atlas(333),
            nx.graph_atlas(403),
            nx.graph_atlas(420),
            nx.graph_atlas(487),
            nx.gnp_random_graph(12, 0.25, seed=184),
        ]
        for G in graphs:
            pos = nx.planar_layout(G)
            assert set(pos) == set(G)

    def test_frozen_and_views_cannot_mutate_embedding(self):
        _, P = nx.check_planarity(nx.path_graph(3))
        orig_data = P.get_data()
        orig_edges = list(P.edges)

        frozen_copy = nx.freeze(P.copy())
        views = [
            frozen_copy,
            P.copy(as_view=True),
            nx.graphviews.generic_graph_view(P),
            P.subgraph([0, 1, 2]),
            nx.induced_subgraph(P, [0, 1, 2]),
            nx.subgraph_view(P, filter_node=lambda n: n in {0, 1, 2}),
            nx.restricted_view(P, [], []),
            P.edge_subgraph([(0, 1), (1, 0)]),
            P.subgraph([0, 1, 2]).copy(as_view=True),
        ]
        msg = "Frozen graph can't be modified"
        for target in views:
            assert nx.is_frozen(target)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_half_edge(0, 2, cw=1)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_half_edge(99, 100)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_half_edge_cw(0, 2, 1)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_half_edge_ccw(0, 2, 1)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_half_edge_first(0, 2)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.connect_components(0, 2)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.set_data({10: [11], 11: [10]})
            with pytest.raises(nx.NetworkXError, match=msg):
                target.set_data({})
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_node(99)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_nodes_from([99])
            with pytest.raises(nx.NetworkXError, match=msg):
                target.remove_node(0)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.remove_nodes_from([0])
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_edge(0, 2)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_edges_from([(0, 2)])
            with pytest.raises(nx.NetworkXError, match=msg):
                target.add_weighted_edges_from([(0, 2, 1)])
            with pytest.raises(nx.NetworkXError, match=msg):
                target.remove_edge(0, 1)
            with pytest.raises(nx.NetworkXError, match=msg):
                target.remove_edges_from([(0, 1)])
            with pytest.raises(nx.NetworkXError, match=msg):
                target.clear()
            with pytest.raises(nx.NetworkXError, match=msg):
                target.clear_edges()

        # Underlying embedding must remain intact
        assert P.get_data() == orig_data
        assert list(P.edges) == orig_edges
        P.check_structure()

        # Copying a frozen embedding produces an unfrozen, mutable copy
        unfrozen = frozen_copy.copy()
        assert not nx.is_frozen(unfrozen)
        unfrozen.add_half_edge(0, 2, cw=1)
        unfrozen.add_half_edge(2, 0, cw=1)
        unfrozen.check_structure()

    def test_views_preserve_pred_and_directed_view(self):
        G = nx.complete_graph(4)
        _, P = nx.check_planarity(G)
        P[0][1]["w"] = 3.0
        P[1][0]["w"] = 5.0

        PD = P.to_directed(as_view=True)
        assert nx.is_frozen(PD)
        assert PD.is_directed()
        for u, v in PD.edges:
            assert PD.succ[u][v] is PD.pred[v][u]
        assert PD.succ[0][1]["w"] == PD.pred[1][0]["w"] == 3.0
        assert PD.succ[1][0]["w"] == PD.pred[0][1]["w"] == 5.0

        views = [
            (nx.graphviews.generic_graph_view(P), G),
            (P.subgraph([0, 1, 2]), G.subgraph([0, 1, 2])),
            (
                nx.subgraph_view(P, filter_node=lambda n: n in {0, 1, 2}),
                G.subgraph([0, 1, 2]),
            ),
            (
                nx.restricted_view(P, [3], [(0, 2)]),
                nx.restricted_view(G, [3], [(0, 2)]),
            ),
            (
                P.edge_subgraph([(0, 1), (1, 0)]),
                G.edge_subgraph([(0, 1)]),
            ),
            (P.subgraph([0, 1, 2]).copy(as_view=True), G.subgraph([0, 1, 2])),
        ]
        for view, ref in views:
            assert nx.is_frozen(view)
            assert dict(view.in_degree) == dict(ref.degree)
            assert dict(view.degree) == {n: 2 * d for n, d in ref.degree}
            assert view.number_of_edges() == 2 * ref.number_of_edges()
            for u, v in view.edges:
                assert view.pred[v][u] is view.succ[u][v]

    def test_check_structure_rejects_self_loops(self):
        # Single node with a self-loop
        emb_single = nx.PlanarEmbedding()
        emb_single.add_half_edge(0, 0)
        with pytest.raises(nx.NetworkXException, match="Self-loops"):
            emb_single.check_structure()

        # Two-node component with one self-loop (odd half-edge count)
        emb_pair = nx.PlanarEmbedding()
        emb_pair.add_half_edge(0, 0)
        emb_pair.add_half_edge(0, 1, cw=0)
        emb_pair.add_half_edge(1, 0)
        with pytest.raises(nx.NetworkXException, match="Self-loops"):
            emb_pair.check_structure()

        # Two-node component with two self-loops (even half-edge count)
        emb_two_loops = nx.PlanarEmbedding()
        emb_two_loops.add_half_edge(0, 0)
        emb_two_loops.add_half_edge(0, 1, cw=0)
        emb_two_loops.add_half_edge(1, 1)
        emb_two_loops.add_half_edge(1, 0, cw=1)
        with pytest.raises(nx.NetworkXException, match="Self-loops"):
            emb_two_loops.check_structure()

        # Four-node path with a self-loop (would otherwise crash layout)
        emb_path = nx.PlanarEmbedding()
        emb_path.add_half_edge(0, 0)
        emb_path.add_half_edge(0, 1, cw=0)
        emb_path.add_half_edge(1, 0)
        emb_path.add_half_edge(1, 2, cw=0)
        emb_path.add_half_edge(2, 1)
        emb_path.add_half_edge(2, 3, cw=1)
        emb_path.add_half_edge(3, 2)
        with pytest.raises(nx.NetworkXException, match="Self-loops"):
            emb_path.check_structure()

        # Removing the self-loop restores a valid embedding
        emb_path.remove_edge(0, 0)
        emb_path.check_structure()

    @staticmethod
    def get_star_embedding(n):
        embedding = nx.PlanarEmbedding()
        ref = None
        for i in range(1, n):
            embedding.add_half_edge(0, i, cw=ref)
            ref = i
            embedding.add_half_edge(i, 0)
        return embedding
