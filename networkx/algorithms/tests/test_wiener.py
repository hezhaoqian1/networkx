import networkx as nx


def test_wiener_index_of_disconnected_graph():
    assert nx.wiener_index(nx.empty_graph(2)) == float("inf")


def test_wiener_index_of_directed_graph():
    G = nx.complete_graph(3)
    H = nx.DiGraph(G)
    assert (2 * nx.wiener_index(G)) == nx.wiener_index(H)


def test_wiener_index_of_complete_graph():
    n = 10
    G = nx.complete_graph(n)
    assert nx.wiener_index(G) == (n * (n - 1) / 2)


def test_wiener_index_of_path_graph():
    # In P_n, there are n - 1 pairs of vertices at distance one, n -
    # 2 pairs at distance two, n - 3 at distance three, ..., 1 at
    # distance n - 1, so the Wiener index should be
    #
    #     1 * (n - 1) + 2 * (n - 2) + ... + (n - 2) * 2 + (n - 1) * 1
    #
    # For example, in P_5,
    #
    #     1 * 4 + 2 * 3 + 3 * 2 + 4 * 1 = 2 (1 * 4 + 2 * 3)
    #
    # and in P_6,
    #
    #     1 * 5 + 2 * 4 + 3 * 3 + 4 * 2 + 5 * 1 = 2 (1 * 5 + 2 * 4) + 3 * 3
    #
    # assuming n is *odd*, this gives the formula
    #
    #     2 \sum_{i = 1}^{(n - 1) / 2} [i * (n - i)]
    #
    # assuming n is *even*, this gives the formula
    #
    #     2 \sum_{i = 1}^{n / 2} [i * (n - i)] - (n / 2) ** 2
    #
    n = 9
    G = nx.path_graph(n)
    expected = 2 * sum(i * (n - i) for i in range(1, (n // 2) + 1))
    actual = nx.wiener_index(G)
    assert expected == actual


def test_schultz_and_gutman_index_of_disconnected_graph():
    n = 4
    G = nx.Graph()
    G.add_nodes_from(list(range(1, n + 1)))
    expected = float("inf")

    G.add_edge(1, 2)
    G.add_edge(3, 4)

    actual_1 = nx.schultz_index(G)
    actual_2 = nx.gutman_index(G)

    assert expected == actual_1
    assert expected == actual_2


def test_schultz_and_gutman_index_of_complete_bipartite_graph_1():
    n = 3
    m = 3
    cbg = nx.complete_bipartite_graph(n, m)

    expected_1 = n * m * (n + m) + 2 * n * (n - 1) * m + 2 * m * (m - 1) * n
    actual_1 = nx.schultz_index(cbg)

    expected_2 = n * m * (n * m) + n * (n - 1) * m * m + m * (m - 1) * n * n
    actual_2 = nx.gutman_index(cbg)

    assert expected_1 == actual_1
    assert expected_2 == actual_2


def test_schultz_and_gutman_index_of_complete_bipartite_graph_2():
    n = 2
    m = 5
    cbg = nx.complete_bipartite_graph(n, m)

    expected_1 = n * m * (n + m) + 2 * n * (n - 1) * m + 2 * m * (m - 1) * n
    actual_1 = nx.schultz_index(cbg)

    expected_2 = n * m * (n * m) + n * (n - 1) * m * m + m * (m - 1) * n * n
    actual_2 = nx.gutman_index(cbg)

    assert expected_1 == actual_1
    assert expected_2 == actual_2


def test_schultz_and_gutman_index_of_complete_graph():
    n = 5
    cg = nx.complete_graph(n)

    expected_1 = n * (n - 1) * (n - 1)
    actual_1 = nx.schultz_index(cg)

    assert expected_1 == actual_1

    expected_2 = n * (n - 1) * (n - 1) * (n - 1) / 2
    actual_2 = nx.gutman_index(cg)

    assert expected_2 == actual_2


def test_schultz_and_gutman_index_of_odd_cycle_graph():
    k = 5
    n = 2 * k + 1
    ocg = nx.cycle_graph(n)

    expected_1 = 2 * n * k * (k + 1)
    actual_1 = nx.schultz_index(ocg)

    expected_2 = 2 * n * k * (k + 1)
    actual_2 = nx.gutman_index(ocg)

    assert expected_1 == actual_1
    assert expected_2 == actual_2


def test_hyper_wiener_of_complete_graph():
    # In a complete graph K_n, the distance is always 1.
    # For K_n, this term is always (1 + 1^2) = 2.
    #
    # The number of ordered pairs is n * (n - 1).
    # The total sum before division is (n * (n - 1)) * 2.
    # The final result is therefore ((n * (n - 1)) * 2) / 2, which
    # simplifies to n * (n - 1).
    n = 5
    G = nx.complete_graph(n)
    assert nx.hyper_wiener_index(G) == n * (n - 1)


def test_hyper_wiener_of_path_graph():
    G = nx.path_graph(4)
    assert nx.hyper_wiener_index(G) == 30.0


def test_hyper_wiener_of_cycle_graph():
    G = nx.cycle_graph(4)
    assert nx.hyper_wiener_index(G) == 20.0


def test_hyper_wiener_of_disconnected_graph():
    G = nx.Graph([(0, 1), (2, 3)])
    assert nx.hyper_wiener_index(G) == float("inf")


def test_hyper_wiener_of_weighted_graph():
    G = nx.path_graph(3)
    G.edges[0, 1]["weight"] = 2
    assert nx.hyper_wiener_index(G, weight="weight") == 20.0


def test_schultz_and_gutman_index_node_named_weight():
    G = nx.Graph([("weight", "a"), ("a", "b")])
    P = nx.path_graph(3)
    assert nx.schultz_index(G) == nx.schultz_index(P)
    assert nx.gutman_index(G) == nx.gutman_index(P)

    G.edges["weight", "a"]["w"] = 2
    G.edges["a", "b"]["w"] = 3
    P.edges[0, 1]["w"] = 2
    P.edges[1, 2]["w"] = 3
    assert nx.schultz_index(G, weight="w") == nx.schultz_index(P, weight="w")
    assert nx.gutman_index(G, weight="w") == nx.gutman_index(P, weight="w")


def test_wiener_family_none_weight_disconnect():
    G = nx.Graph([(0, 1, {"w": 1}), (1, 2, {"w": None})])
    assert nx.wiener_index(G, weight="w") == float("inf")
    assert nx.schultz_index(G, weight="w") == float("inf")
    assert nx.gutman_index(G, weight="w") == float("inf")
    assert nx.hyper_wiener_index(G, weight="w") == float("inf")

    DG = nx.DiGraph([(0, 1, {"w": 1}), (1, 0, {"w": None})])
    assert nx.wiener_index(DG, weight="w") == float("inf")

    MG_disc = nx.MultiGraph([(0, 1, {"w": 1}), (1, 2, {"w": None})])
    assert nx.wiener_index(MG_disc, weight="w") == float("inf")

    MG_conn = nx.MultiGraph([(0, 1, {"w": None}), (0, 1, {"w": 2}), (1, 2, {"w": 3})])
    assert nx.wiener_index(MG_conn, weight="w") == 10.0

    MDG = nx.MultiDiGraph([(0, 1, {"w": 1}), (1, 0, {"w": None})])
    assert nx.wiener_index(MDG, weight="w") == float("inf")


def test_wiener_family_narrow_numpy_weights():
    import warnings

    import pytest

    np = pytest.importorskip("numpy")

    cases = [
        (np.uint8, 10),
        (np.uint8, 100),
        (np.int8, 50),
        (np.float16, 100),
        (np.float16, 40000),
        (np.float32, 1e20),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for dtype, val in cases:
            G = nx.path_graph(4)
            G_ref = nx.path_graph(4)
            w = dtype(val)
            w_ref = w.item()
            for u, v in G.edges():
                G[u][v]["weight"] = w
                G_ref[u][v]["weight"] = w_ref

            for fn in (
                nx.wiener_index,
                nx.schultz_index,
                nx.gutman_index,
                nx.hyper_wiener_index,
            ):
                expected = fn(G_ref, weight="weight")
                got = fn(G, weight="weight")
                assert type(got) in (int, float)
                assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)

                # Callable weight returning narrow NumPy scalar
                got_call = fn(G, weight=lambda u, v, d: d["weight"])
                assert type(got_call) in (int, float)
                assert got_call == pytest.approx(expected, rel=1e-12, abs=1e-12)

            # Callable weight hiding an edge still returns inf
            def hide_12(u, v, d):
                return None if {u, v} == {1, 2} else d["weight"]

            for fn in (
                nx.wiener_index,
                nx.schultz_index,
                nx.gutman_index,
                nx.hyper_wiener_index,
            ):
                assert fn(G, weight=hide_12) == float("inf")

        # Directed and MultiGraph wiener_index with narrow NumPy weights
        DG = nx.cycle_graph(4, create_using=nx.DiGraph)
        DG_ref = nx.cycle_graph(4, create_using=nx.DiGraph)
        for u, v in DG.edges():
            DG[u][v]["weight"] = np.uint8(100)
            DG_ref[u][v]["weight"] = 100
        got_dg = nx.wiener_index(DG, weight="weight")
        assert type(got_dg) is int
        assert got_dg == nx.wiener_index(DG_ref, weight="weight")

        MG = nx.MultiGraph(
            [
                (0, 1, {"weight": None}),
                (0, 1, {"weight": np.uint8(100)}),
                (0, 1, {"weight": np.uint8(200)}),
                (1, 2, {"weight": np.uint8(100)}),
                (2, 3, {"weight": np.uint8(100)}),
            ]
        )
        got_mg = nx.wiener_index(MG, weight="weight")
        assert type(got_mg) is float
        assert got_mg == 1000.0
