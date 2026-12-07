import pytest

import networkx as nx
from networkx.utils import edges_equal


def test_tensor_product_raises():
    with pytest.raises(nx.NetworkXError):
        P = nx.tensor_product(nx.DiGraph(), nx.Graph())


def test_tensor_product_null():
    null = nx.null_graph()
    empty10 = nx.empty_graph(10)
    K3 = nx.complete_graph(3)
    K10 = nx.complete_graph(10)
    P3 = nx.path_graph(3)
    P10 = nx.path_graph(10)
    # null graph
    G = nx.tensor_product(null, null)
    assert nx.is_isomorphic(G, null)
    # null_graph X anything = null_graph and v.v.
    G = nx.tensor_product(null, empty10)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(null, K3)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(null, K10)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(null, P3)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(null, P10)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(empty10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(K3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(K10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(P3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.tensor_product(P10, null)
    assert nx.is_isomorphic(G, null)


def test_tensor_product_size():
    P5 = nx.path_graph(5)
    K3 = nx.complete_graph(3)
    K5 = nx.complete_graph(5)

    G = nx.tensor_product(P5, K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.tensor_product(K3, K5)
    assert nx.number_of_nodes(G) == 3 * 5


def test_tensor_product_combinations():
    # basic smoke test, more realistic tests would be useful
    P5 = nx.path_graph(5)
    K3 = nx.complete_graph(3)
    G = nx.tensor_product(P5, K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.tensor_product(P5, nx.MultiGraph(K3))
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.tensor_product(nx.MultiGraph(P5), K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.tensor_product(nx.MultiGraph(P5), nx.MultiGraph(K3))
    assert nx.number_of_nodes(G) == 5 * 3

    G = nx.tensor_product(nx.DiGraph(P5), nx.DiGraph(K3))
    assert nx.number_of_nodes(G) == 5 * 3


def test_tensor_product_classic_result():
    K2 = nx.complete_graph(2)
    G = nx.petersen_graph()
    G = nx.tensor_product(G, K2)
    assert nx.is_isomorphic(G, nx.desargues_graph())

    G = nx.cycle_graph(5)
    G = nx.tensor_product(G, K2)
    assert nx.is_isomorphic(G, nx.cycle_graph(10))

    G = nx.tetrahedral_graph()
    G = nx.tensor_product(G, K2)
    assert nx.is_isomorphic(G, nx.cubical_graph())


def test_tensor_product_random():
    G = nx.erdos_renyi_graph(10, 2 / 10.0)
    H = nx.erdos_renyi_graph(10, 2 / 10.0)
    GH = nx.tensor_product(G, H)

    for u_G, u_H in GH.nodes():
        for v_G, v_H in GH.nodes():
            if H.has_edge(u_H, v_H) and G.has_edge(u_G, v_G):
                assert GH.has_edge((u_G, u_H), (v_G, v_H))
            else:
                assert not GH.has_edge((u_G, u_H), (v_G, v_H))


def test_cartesian_product_multigraph():
    G = nx.MultiGraph()
    G.add_edge(1, 2, key=0)
    G.add_edge(1, 2, key=1)
    H = nx.MultiGraph()
    H.add_edge(3, 4, key=0)
    H.add_edge(3, 4, key=1)
    GH = nx.cartesian_product(G, H)
    assert set(GH) == {(1, 3), (2, 3), (2, 4), (1, 4)}
    assert {(frozenset([u, v]), k) for u, v, k in GH.edges(keys=True)} == {
        (frozenset([u, v]), k)
        for u, v, k in [
            ((1, 3), (2, 3), 0),
            ((1, 3), (2, 3), 1),
            ((1, 3), (1, 4), 0),
            ((1, 3), (1, 4), 1),
            ((2, 3), (2, 4), 0),
            ((2, 3), (2, 4), 1),
            ((2, 4), (1, 4), 0),
            ((2, 4), (1, 4), 1),
        ]
    }


def test_cartesian_product_raises():
    with pytest.raises(nx.NetworkXError):
        P = nx.cartesian_product(nx.DiGraph(), nx.Graph())


def test_cartesian_product_null():
    null = nx.null_graph()
    empty10 = nx.empty_graph(10)
    K3 = nx.complete_graph(3)
    K10 = nx.complete_graph(10)
    P3 = nx.path_graph(3)
    P10 = nx.path_graph(10)
    # null graph
    G = nx.cartesian_product(null, null)
    assert nx.is_isomorphic(G, null)
    # null_graph X anything = null_graph and v.v.
    G = nx.cartesian_product(null, empty10)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(null, K3)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(null, K10)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(null, P3)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(null, P10)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(empty10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(K3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(K10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(P3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.cartesian_product(P10, null)
    assert nx.is_isomorphic(G, null)


def test_cartesian_product_size():
    # order(GXH)=order(G)*order(H)
    K5 = nx.complete_graph(5)
    P5 = nx.path_graph(5)
    K3 = nx.complete_graph(3)
    G = nx.cartesian_product(P5, K3)
    assert nx.number_of_nodes(G) == 5 * 3
    assert nx.number_of_edges(G) == nx.number_of_edges(P5) * nx.number_of_nodes(
        K3
    ) + nx.number_of_edges(K3) * nx.number_of_nodes(P5)
    G = nx.cartesian_product(K3, K5)
    assert nx.number_of_nodes(G) == 3 * 5
    assert nx.number_of_edges(G) == nx.number_of_edges(K5) * nx.number_of_nodes(
        K3
    ) + nx.number_of_edges(K3) * nx.number_of_nodes(K5)


def test_cartesian_product_classic():
    # test some classic product graphs
    P2 = nx.path_graph(2)
    P3 = nx.path_graph(3)
    # cube = 2-path X 2-path
    G = nx.cartesian_product(P2, P2)
    G = nx.cartesian_product(P2, G)
    assert nx.is_isomorphic(G, nx.cubical_graph())

    # 3x3 grid
    G = nx.cartesian_product(P3, P3)
    assert nx.is_isomorphic(G, nx.grid_2d_graph(3, 3))


def test_cartesian_product_random():
    G = nx.erdos_renyi_graph(10, 2 / 10.0)
    H = nx.erdos_renyi_graph(10, 2 / 10.0)
    GH = nx.cartesian_product(G, H)

    for u_G, u_H in GH.nodes():
        for v_G, v_H in GH.nodes():
            if (u_G == v_G and H.has_edge(u_H, v_H)) or (
                u_H == v_H and G.has_edge(u_G, v_G)
            ):
                assert GH.has_edge((u_G, u_H), (v_G, v_H))
            else:
                assert not GH.has_edge((u_G, u_H), (v_G, v_H))


def test_lexicographic_product_raises():
    with pytest.raises(nx.NetworkXError):
        P = nx.lexicographic_product(nx.DiGraph(), nx.Graph())


def test_lexicographic_product_null():
    null = nx.null_graph()
    empty10 = nx.empty_graph(10)
    K3 = nx.complete_graph(3)
    K10 = nx.complete_graph(10)
    P3 = nx.path_graph(3)
    P10 = nx.path_graph(10)
    # null graph
    G = nx.lexicographic_product(null, null)
    assert nx.is_isomorphic(G, null)
    # null_graph X anything = null_graph and v.v.
    G = nx.lexicographic_product(null, empty10)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(null, K3)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(null, K10)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(null, P3)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(null, P10)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(empty10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(K3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(K10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(P3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.lexicographic_product(P10, null)
    assert nx.is_isomorphic(G, null)


def test_lexicographic_product_size():
    K5 = nx.complete_graph(5)
    P5 = nx.path_graph(5)
    K3 = nx.complete_graph(3)
    G = nx.lexicographic_product(P5, K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.lexicographic_product(K3, K5)
    assert nx.number_of_nodes(G) == 3 * 5


def test_lexicographic_product_combinations():
    P5 = nx.path_graph(5)
    K3 = nx.complete_graph(3)
    G = nx.lexicographic_product(P5, K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.lexicographic_product(nx.MultiGraph(P5), K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.lexicographic_product(P5, nx.MultiGraph(K3))
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.lexicographic_product(nx.MultiGraph(P5), nx.MultiGraph(K3))
    assert nx.number_of_nodes(G) == 5 * 3

    # No classic easily found classic results for lexicographic product


def test_lexicographic_product_random():
    G = nx.erdos_renyi_graph(10, 2 / 10.0)
    H = nx.erdos_renyi_graph(10, 2 / 10.0)
    GH = nx.lexicographic_product(G, H)

    for u_G, u_H in GH.nodes():
        for v_G, v_H in GH.nodes():
            if G.has_edge(u_G, v_G) or (u_G == v_G and H.has_edge(u_H, v_H)):
                assert GH.has_edge((u_G, u_H), (v_G, v_H))
            else:
                assert not GH.has_edge((u_G, u_H), (v_G, v_H))


def test_strong_product_raises():
    with pytest.raises(nx.NetworkXError):
        P = nx.strong_product(nx.DiGraph(), nx.Graph())


def test_strong_product_null():
    null = nx.null_graph()
    empty10 = nx.empty_graph(10)
    K3 = nx.complete_graph(3)
    K10 = nx.complete_graph(10)
    P3 = nx.path_graph(3)
    P10 = nx.path_graph(10)
    # null graph
    G = nx.strong_product(null, null)
    assert nx.is_isomorphic(G, null)
    # null_graph X anything = null_graph and v.v.
    G = nx.strong_product(null, empty10)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(null, K3)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(null, K10)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(null, P3)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(null, P10)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(empty10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(K3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(K10, null)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(P3, null)
    assert nx.is_isomorphic(G, null)
    G = nx.strong_product(P10, null)
    assert nx.is_isomorphic(G, null)


def test_strong_product_size():
    K5 = nx.complete_graph(5)
    P5 = nx.path_graph(5)
    K3 = nx.complete_graph(3)
    G = nx.strong_product(P5, K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.strong_product(K3, K5)
    assert nx.number_of_nodes(G) == 3 * 5


def test_strong_product_combinations():
    P5 = nx.path_graph(5)
    K3 = nx.complete_graph(3)
    G = nx.strong_product(P5, K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.strong_product(nx.MultiGraph(P5), K3)
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.strong_product(P5, nx.MultiGraph(K3))
    assert nx.number_of_nodes(G) == 5 * 3
    G = nx.strong_product(nx.MultiGraph(P5), nx.MultiGraph(K3))
    assert nx.number_of_nodes(G) == 5 * 3

    # No classic easily found classic results for strong product


def test_strong_product_random():
    G = nx.erdos_renyi_graph(10, 2 / 10.0)
    H = nx.erdos_renyi_graph(10, 2 / 10.0)
    GH = nx.strong_product(G, H)

    for u_G, u_H in GH.nodes():
        for v_G, v_H in GH.nodes():
            if (
                (u_G == v_G and H.has_edge(u_H, v_H))
                or (u_H == v_H and G.has_edge(u_G, v_G))
                or (G.has_edge(u_G, v_G) and H.has_edge(u_H, v_H))
            ):
                assert GH.has_edge((u_G, u_H), (v_G, v_H))
            else:
                assert not GH.has_edge((u_G, u_H), (v_G, v_H))


def test_graph_power_raises():
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.power(nx.MultiDiGraph(), 2)


def test_graph_power():
    # wikipedia example for graph power
    G = nx.cycle_graph(7)
    G.add_edge(6, 7)
    G.add_edge(7, 8)
    G.add_edge(8, 9)
    G.add_edge(9, 2)
    H = nx.power(G, 2)

    assert edges_equal(
        list(H.edges()),
        [
            (0, 1),
            (0, 2),
            (0, 5),
            (0, 6),
            (0, 7),
            (1, 9),
            (1, 2),
            (1, 3),
            (1, 6),
            (2, 3),
            (2, 4),
            (2, 8),
            (2, 9),
            (3, 4),
            (3, 5),
            (3, 9),
            (4, 5),
            (4, 6),
            (5, 6),
            (5, 7),
            (6, 7),
            (6, 8),
            (7, 8),
            (7, 9),
            (8, 9),
        ],
    )


def test_graph_power_negative():
    with pytest.raises(ValueError):
        nx.power(nx.Graph(), -1)


def test_rooted_product_raises():
    with pytest.raises(nx.NodeNotFound):
        nx.rooted_product(nx.Graph(), nx.path_graph(2), 10)


def test_rooted_product():
    G = nx.cycle_graph(5)
    H = nx.Graph()
    H.add_edges_from([("a", "b"), ("b", "c"), ("b", "d")])
    R = nx.rooted_product(G, H, "a")
    assert len(R) == len(G) * len(H)
    assert R.size() == G.size() + len(G) * H.size()


def test_corona_product():
    G = nx.cycle_graph(3)
    H = nx.path_graph(2)
    C = nx.corona_product(G, H)
    assert len(C) == (len(G) * len(H)) + len(G)
    assert C.size() == G.size() + len(G) * H.size() + len(G) * len(H)


def test_modular_product():
    G = nx.path_graph(3)
    H = nx.path_graph(4)
    M = nx.modular_product(G, H)
    assert len(M) == len(G) * len(H)

    assert edges_equal(
        list(M.edges()),
        [
            ((0, 0), (1, 1)),
            ((0, 0), (2, 2)),
            ((0, 0), (2, 3)),
            ((0, 1), (1, 0)),
            ((0, 1), (1, 2)),
            ((0, 1), (2, 3)),
            ((0, 2), (1, 1)),
            ((0, 2), (1, 3)),
            ((0, 2), (2, 0)),
            ((0, 3), (1, 2)),
            ((0, 3), (2, 0)),
            ((0, 3), (2, 1)),
            ((1, 0), (2, 1)),
            ((1, 1), (2, 0)),
            ((1, 1), (2, 2)),
            ((1, 2), (2, 1)),
            ((1, 2), (2, 3)),
            ((1, 3), (2, 2)),
        ],
    )


def test_modular_product_raises():
    G = nx.Graph([(0, 1), (1, 2), (2, 0)])
    H = nx.Graph([(0, 1), (1, 2), (2, 0)])
    DG = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    DH = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.modular_product(G, DH)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.modular_product(DG, H)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.modular_product(DG, DH)

    MG = nx.MultiGraph([(0, 1), (1, 2), (2, 0), (0, 1)])
    MH = nx.MultiGraph([(0, 1), (1, 2), (2, 0), (0, 1)])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.modular_product(G, MH)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.modular_product(MG, H)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.modular_product(MG, MH)
    with pytest.raises(nx.NetworkXNotImplemented):
        # check multigraph with no multiedges
        nx.modular_product(nx.MultiGraph(G), H)


def test_rooted_product_directed_and_raises():
    G = nx.Graph([(0, 1)])
    H = nx.Graph([("a", "b")])
    DG = nx.DiGraph([(0, 1), (1, 2)])
    DH = nx.DiGraph([("a", "b"), ("b", "c")])

    # Directed rooted product preserves edge orientation
    R = nx.rooted_product(DG, DH, "a")
    assert R.is_directed()
    assert not R.is_multigraph()
    assert len(R) == len(DG) * len(DH)
    assert R.size() == DG.size() + len(DG) * DH.size()
    expected_edges = {
        ((0, "a"), (1, "a")),
        ((1, "a"), (2, "a")),
        ((0, "a"), (0, "b")),
        ((0, "b"), (0, "c")),
        ((1, "a"), (1, "b")),
        ((1, "b"), (1, "c")),
        ((2, "a"), (2, "b")),
        ((2, "b"), (2, "c")),
    }
    assert set(R.edges()) == expected_edges

    # Mixed directed / undirected raises NetworkXError
    with pytest.raises(nx.NetworkXError):
        nx.rooted_product(G, DH, "a")
    with pytest.raises(nx.NetworkXError):
        nx.rooted_product(DG, H, "a")

    # Multigraph in either G or H raises NetworkXNotImplemented
    MG = nx.MultiGraph(G)
    MH = nx.MultiGraph(H)
    MDG = nx.MultiDiGraph(DG)
    MDH = nx.MultiDiGraph(DH)
    for g_arg, h_arg in [
        (MG, H),
        (G, MH),
        (MG, MH),
        (MDG, DH),
        (DG, MDH),
        (MDG, MDH),
    ]:
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.rooted_product(g_arg, h_arg, "a")


def test_corona_product_raises():
    G = nx.Graph([(0, 1)])
    H = nx.Graph([("a", "b")])
    DG = nx.DiGraph([(0, 1)])
    DH = nx.DiGraph([("a", "b")])
    MG = nx.MultiGraph([(0, 1)])
    MH = nx.MultiGraph([("a", "b")])
    MDH = nx.MultiDiGraph([("a", "b")])

    for g_arg, h_arg in [
        (DG, H),
        (G, DH),
        (DG, DH),
        (MG, H),
        (G, MH),
        (MG, MH),
        (G, MDH),
    ]:
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.corona_product(g_arg, h_arg)


@pytest.mark.parametrize("directed", [False, True])
def test_multigraph_products_selfloop_key_collisions(directed):
    mg_cls = nx.MultiDiGraph if directed else nx.MultiGraph
    sg_cls = nx.DiGraph if directed else nx.Graph

    G = mg_cls()
    G.add_edge(0, 0, key=0, src="g_loop0")
    G.add_edge(0, 0, key=1, src="g_loop1")
    G.add_edge(0, 1, key=0, src="g_edge", key_attr="ok")
    G[0][1][0]["key"] = "literal_key_attr"

    H = mg_cls()
    H.add_edge("a", "a", key=0, src="h_loop0")
    H.add_edge("a", "b", key=0, src="h_edge")
    H.add_edge("a", "b", key=1, src="h_edge1")

    GS = sg_cls([(0, 0), (0, 1)])
    HS = sg_cls([("a", "a"), ("a", "b")])

    for g_in, h_in in [(G, H), (GS, H), (G, HS)]:
        ng, nh = len(g_in), len(h_in)
        eg, eh = g_in.size(), h_in.size()
        lg, lh = nx.number_of_selfloops(g_in), nx.number_of_selfloops(h_in)

        # Cartesian product
        C = nx.cartesian_product(g_in, h_in)
        assert C.size() == eg * nh + ng * eh
        for u in g_in:
            for x in h_in:
                if directed:
                    assert C.out_degree((u, x)) == g_in.out_degree(u) + h_in.out_degree(
                        x
                    )
                    assert C.in_degree((u, x)) == g_in.in_degree(u) + h_in.in_degree(x)
                else:
                    assert C.degree((u, x)) == g_in.degree(u) + h_in.degree(x)

        # Tensor product
        T = nx.tensor_product(g_in, h_in)
        expected_t_size = (
            eg * eh if directed else 2 * eg * eh - eg * lh - lg * eh + lg * lh
        )
        assert T.size() == expected_t_size
        for u in g_in:
            lu = g_in.number_of_edges(u, u)
            for x in h_in:
                lx = h_in.number_of_edges(x, x)
                if directed:
                    assert T.out_degree((u, x)) == g_in.out_degree(u) * h_in.out_degree(
                        x
                    )
                    assert T.in_degree((u, x)) == g_in.in_degree(u) * h_in.in_degree(x)
                else:
                    assert (
                        T.degree((u, x))
                        == (g_in.degree(u) - lu) * (h_in.degree(x) - lx) + lu * lx
                    )

        # Lexicographic product
        L = nx.lexicographic_product(g_in, h_in)
        expected_l_size = (
            eg * (nh**2) + ng * eh
            if directed
            else (eg - lg) * (nh**2) + lg * nh * (nh + 1) // 2 + ng * eh
        )
        assert L.size() == expected_l_size
        for u in g_in:
            lu = g_in.number_of_edges(u, u)
            for x in h_in:
                if directed:
                    assert L.out_degree((u, x)) == g_in.out_degree(
                        u
                    ) * nh + h_in.out_degree(x)
                    assert L.in_degree((u, x)) == g_in.in_degree(
                        u
                    ) * nh + h_in.in_degree(x)
                else:
                    assert L.degree((u, x)) == (
                        g_in.degree(u) - lu
                    ) * nh + lu + h_in.degree(x)

        # Strong product
        S = nx.strong_product(g_in, h_in)
        assert S.size() == eg * nh + ng * eh + expected_t_size
        for u in g_in:
            lu = g_in.number_of_edges(u, u)
            for x in h_in:
                lx = h_in.number_of_edges(x, x)
                if directed:
                    assert S.out_degree((u, x)) == (
                        g_in.out_degree(u)
                        + h_in.out_degree(x)
                        + g_in.out_degree(u) * h_in.out_degree(x)
                    )
                    assert S.in_degree((u, x)) == (
                        g_in.in_degree(u)
                        + h_in.in_degree(x)
                        + g_in.in_degree(u) * h_in.in_degree(x)
                    )
                else:
                    assert S.degree((u, x)) == (
                        g_in.degree(u)
                        + h_in.degree(x)
                        + (g_in.degree(u) - lu) * (h_in.degree(x) - lx)
                        + lu * lx
                    )

        if not directed:
            # Functoriality: P(g, h).to_directed() == P(g.to_directed(), h.to_directed())
            g_dir, h_dir = g_in.to_directed(), h_in.to_directed()
            for prod_fn, prod_graph in [
                (nx.cartesian_product, C),
                (nx.tensor_product, T),
                (nx.lexicographic_product, L),
                (nx.strong_product, S),
            ]:
                p_to_dir = prod_graph.to_directed()
                dir_prod = prod_fn(g_dir, h_dir)
                assert p_to_dir.size() == dir_prod.size()
                for a in p_to_dir:
                    for b in p_to_dir:
                        assert p_to_dir.number_of_edges(
                            a, b
                        ) == dir_prod.number_of_edges(a, b)


def test_multigraph_products_selfloop_no_duplicate_keys():
    # Self-loop x non-loop edge: simple-to-multigraph tensor_product parity
    G = nx.Graph([(0, 0)])
    H = nx.MultiGraph([("a", "b")])
    T = nx.tensor_product(G, H)
    T_simple = nx.tensor_product(G, nx.Graph([("a", "b")]))
    assert T.size() == T_simple.size() == 1
    assert T.number_of_edges((0, "a"), (0, "b")) == 1

    # Self-loop x self-loop: single self-loop with composite key, no bogus key=0 duplicate
    G2 = nx.MultiGraph()
    G2.add_edge(0, 0, key="gl")
    H2 = nx.MultiGraph()
    H2.add_edge("a", "a", key="hl")
    T2 = nx.tensor_product(G2, H2)
    assert T2.size() == 1
    assert list(T2.edges(keys=True)) == [((0, "a"), (0, "a"), ("gl", "hl"))]
    assert not T2.has_edge((0, "a"), (0, "a"), key=0)

    # Lexicographic product with self-loop in G and edgeless H: no doubled {x, y} edges
    L = nx.lexicographic_product(nx.MultiGraph([(0, 0)]), nx.empty_graph(["a", "b"]))
    assert L.size() == 3
    assert L.number_of_edges((0, "a"), (0, "b")) == 1
    assert L.number_of_edges((0, "a"), (0, "a")) == 1
    assert L.number_of_edges((0, "b"), (0, "b")) == 1

    # Strong product with self-loop in G and edge in H:
    # 2 self-loops from G x I_H + 1 edge from I_G x H + 1 edge from G x H = 4 edges
    S = nx.strong_product(nx.MultiGraph([(0, 0)]), nx.MultiGraph([("a", "b")]))
    assert S.size() == 4
    assert S.number_of_edges((0, "a"), (0, "b")) == 2
    assert S.number_of_edges((0, "a"), (0, "a")) == 1
    assert S.number_of_edges((0, "b"), (0, "b")) == 1


@pytest.mark.parametrize("directed", [False, True])
def test_products_kronecker_adjacency_identities(directed):
    np = pytest.importorskip("numpy")

    def adj(graph, nodelist):
        return nx.to_numpy_array(graph, nodelist=nodelist, weight=None)

    if not directed:
        # Explicit minimal Kronecker checks
        G1 = nx.Graph([(0, 0)])
        H1 = nx.MultiGraph([("a", "b")])
        T1 = nx.tensor_product(G1, H1)
        assert T1.size() == 1
        assert np.array_equal(
            adj(T1, [(0, "a"), (0, "b")]),
            np.kron(adj(G1, [0]), adj(H1, ["a", "b"])),
        )

        G3 = nx.MultiGraph([(0, 0)])
        H3 = nx.empty_graph(["a", "b"])
        L3 = nx.lexicographic_product(G3, H3)
        A_G3 = adj(G3, [0])
        A_H3 = adj(H3, ["a", "b"])
        expected_L3 = np.kron(A_G3, np.ones((2, 2))) + np.kron(np.eye(1), A_H3)
        assert np.array_equal(expected_L3, np.array([[1.0, 1.0], [1.0, 1.0]]))
        assert np.array_equal(adj(L3, [(0, "a"), (0, "b")]), expected_L3)

        G4 = nx.MultiGraph([(0, 0)])
        H4 = nx.MultiGraph([("a", "b")])
        S4 = nx.strong_product(G4, H4)
        A_G4 = adj(G4, [0])
        A_H4 = adj(H4, ["a", "b"])
        expected_S4 = (
            np.kron(A_G4, np.eye(2)) + np.kron(np.eye(1), A_H4) + np.kron(A_G4, A_H4)
        )
        assert S4.size() == 4
        assert np.array_equal(adj(S4, [(0, "a"), (0, "b")]), expected_S4)

    mg_cls = nx.MultiDiGraph if directed else nx.MultiGraph
    sg_cls = nx.DiGraph if directed else nx.Graph

    g_nodes = [0, 1, 2]
    h_nodes = ["a", "b", "c"]
    prod_nodes = [(u, x) for u in g_nodes for x in h_nodes]

    MG = mg_cls()
    MG.add_nodes_from(g_nodes)
    MG.add_edge(0, 0, key="g0")
    MG.add_edge(0, 0, key="g1")
    MG.add_edge(0, 1, key="e0")
    MG.add_edge(0, 1, key="e1")
    MG.add_edge(1, 2, key="e2")

    MH = mg_cls()
    MH.add_nodes_from(h_nodes)
    MH.add_edge("a", "a", key="h0")
    MH.add_edge("a", "b", key="f0")
    MH.add_edge("a", "b", key="f1")
    MH.add_edge("b", "c", key="f2")

    SG = sg_cls([(0, 0), (0, 1), (1, 2)])
    SH = sg_cls([("a", "a"), ("a", "b"), ("b", "c")])

    I_G = np.eye(len(g_nodes))
    I_H = np.eye(len(h_nodes))
    J_H = np.ones((len(h_nodes), len(h_nodes)))

    # (M, M), (S, M), (M, S) satisfy exact integer Kronecker identities for all 4 products
    for g_in, h_in in [(MG, MH), (SG, MH), (MG, SH)]:
        A_G = adj(g_in, g_nodes)
        A_H = adj(h_in, h_nodes)

        C = nx.cartesian_product(g_in, h_in)
        T = nx.tensor_product(g_in, h_in)
        L = nx.lexicographic_product(g_in, h_in)
        S = nx.strong_product(g_in, h_in)

        assert np.array_equal(adj(C, prod_nodes), np.kron(A_G, I_H) + np.kron(I_G, A_H))
        assert np.array_equal(adj(T, prod_nodes), np.kron(A_G, A_H))
        assert np.array_equal(adj(L, prod_nodes), np.kron(A_G, J_H) + np.kron(I_G, A_H))
        assert np.array_equal(
            adj(S, prod_nodes),
            np.kron(A_G, I_H) + np.kron(I_G, A_H) + np.kron(A_G, A_H),
        )

        if not directed:
            g_dir, h_dir = g_in.to_directed(), h_in.to_directed()
            for prod_fn, prod_graph in [
                (nx.cartesian_product, C),
                (nx.tensor_product, T),
                (nx.lexicographic_product, L),
                (nx.strong_product, S),
            ]:
                assert np.array_equal(
                    adj(prod_graph.to_directed(), prod_nodes),
                    adj(prod_fn(g_dir, h_dir), prod_nodes),
                )

    # Simple-to-multigraph tensor_product parity: (S, S), (S, M), (M, S), (M, M) on simple edges
    SG_m = mg_cls(SG)
    SH_m = mg_cls(SH)
    A_SG = adj(SG, g_nodes)
    A_SH = adj(SH, h_nodes)
    expected_T = np.kron(A_SG, A_SH)
    for g_in, h_in in [(SG, SH), (SG, SH_m), (SG_m, SH), (SG_m, SH_m)]:
        T = nx.tensor_product(g_in, h_in)
        assert np.array_equal(adj(T, prod_nodes), expected_T)
        if not directed:
            assert np.array_equal(
                adj(T.to_directed(), prod_nodes),
                adj(
                    nx.tensor_product(g_in.to_directed(), h_in.to_directed()),
                    prod_nodes,
                ),
            )


def test_modular_product_selfloops_and_reserved_edge_attrs():
    # Self-loops in G, H, or both must not produce same-coordinate edges or self-loops
    G_base = nx.path_graph(3)
    H_base = nx.Graph([(0, 1), (2, 2)])
    H_loopless = nx.Graph()
    H_loopless.add_nodes_from([0, 1, 2])
    H_loopless.add_edge(0, 1)

    G_loop = G_base.copy()
    G_loop.add_edge(0, 0)
    G_loop.add_edge(2, 2)

    expected = nx.modular_product(G_base, H_loopless)
    for g_in, h_in in [
        (G_loop, H_loopless),
        (G_base, H_base),
        (G_loop, H_base),
    ]:
        M = nx.modular_product(g_in, h_in)
        assert nx.utils.graphs_equal(M, expected)
        for u, x in M:
            for v, y in M:
                should_have = (
                    u != v and x != y and (g_in.has_edge(u, v) == h_in.has_edge(x, y))
                )
                assert M.has_edge((u, x), (v, y)) is should_have

    # Edge attributes colliding with Graph.add_edge parameter names or non-string keys
    Ga = nx.Graph()
    Ga.add_edge(0, 1)
    Ga[0][1].update({"u_of_edge": "g_u", "v_of_edge": "g_v", 0: "g_int"})
    Ha = nx.Graph()
    Ha.add_edge("a", "b")
    Ha["a"]["b"].update({"u_of_edge": "h_u", "weight": 2})

    Ma = nx.modular_product(Ga, Ha)
    expected_attr = {
        "u_of_edge": ("g_u", "h_u"),
        "v_of_edge": ("g_v", None),
        "weight": (None, 2),
        0: ("g_int", None),
    }
    assert Ma[(0, "a")][(1, "b")] == expected_attr
    assert Ma[(1, "a")][(0, "b")] == expected_attr
    assert Ma[(0, "a")][(1, "b")] is not Ma[(1, "a")][(0, "b")]


def test_corona_product_preserves_edge_attrs():
    G = nx.Graph()
    G.add_edge(0, 1, weight=7, color="red")
    G[0][1]["u_of_edge"] = "g_u"
    G.add_node(2)

    H = nx.Graph()
    H.add_edge("a", "b", weight=3, tag="h")
    H["a"]["b"]["v_of_edge"] = "h_v"

    C = nx.corona_product(G, H)
    assert nx.corona_product.preserve_edge_attrs is True
    assert C[0][1] == {"weight": 7, "color": "red", "u_of_edge": "g_u"}
    assert C[0][1] is not G[0][1]

    for g_node in G:
        assert C[(g_node, "a")][(g_node, "b")] == {
            "weight": 3,
            "tag": "h",
            "v_of_edge": "h_v",
        }
        assert C[(g_node, "a")][(g_node, "b")] is not H["a"]["b"]
        for h_node in H:
            assert C[g_node][(g_node, h_node)] == {}

    assert C[(0, "a")][(0, "b")] is not C[(1, "a")][(1, "b")]
