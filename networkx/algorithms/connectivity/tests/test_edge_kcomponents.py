import itertools as it
from decimal import Decimal

import pytest

import networkx as nx
from networkx.algorithms.connectivity import EdgeComponentAuxGraph, bridge_components
from networkx.algorithms.connectivity.edge_kcomponents import (
    _high_degree_components,
    general_k_edge_subgraphs,
)
from networkx.utils import pairwise

# ----------------
# Helper functions
# ----------------


def fset(list_of_sets):
    """allows == to be used for list of sets"""
    return set(map(frozenset, list_of_sets))


def _assert_subgraph_edge_connectivity(G, ccs_subgraph, k):
    """
    tests properties of k-edge-connected subgraphs

    the actual edge connectivity should be no less than k unless the cc is a
    single node.
    """
    for cc in ccs_subgraph:
        C = G.subgraph(cc)
        if len(cc) > 1:
            connectivity = nx.edge_connectivity(C)
            assert connectivity >= k


def _memo_connectivity(G, u, v, memo):
    edge = (u, v)
    if edge in memo:
        return memo[edge]
    if not G.is_directed():
        redge = (v, u)
        if redge in memo:
            return memo[redge]
    memo[edge] = nx.edge_connectivity(G, *edge)
    return memo[edge]


def _all_pairs_connectivity(G, cc, k, memo):
    # Brute force check
    for u, v in it.combinations(cc, 2):
        # Use a memoization dict to save on computation
        connectivity = _memo_connectivity(G, u, v, memo)
        if G.is_directed():
            connectivity = min(connectivity, _memo_connectivity(G, v, u, memo))
        assert connectivity >= k


def _assert_local_cc_edge_connectivity(G, ccs_local, k, memo):
    """
    tests properties of k-edge-connected components

    the local edge connectivity between each pair of nodes in the original
    graph should be no less than k unless the cc is a single node.
    """
    for cc in ccs_local:
        if len(cc) > 1:
            # Strategy for testing a bit faster: If the subgraph has high edge
            # connectivity then it must have local connectivity
            C = G.subgraph(cc)
            connectivity = nx.edge_connectivity(C)
            if connectivity < k:
                # Otherwise do the brute force (with memoization) check
                _all_pairs_connectivity(G, cc, k, memo)


# Helper function
def _check_edge_connectivity(G):
    """
    Helper - generates all k-edge-components using the aux graph.  Checks the
    both local and subgraph edge connectivity of each cc. Also checks that
    alternate methods of computing the k-edge-ccs generate the same result.
    """
    # Construct the auxiliary graph that can be used to make each k-cc or k-sub
    aux_graph = EdgeComponentAuxGraph.construct(G)

    # memoize the local connectivity in this graph
    memo = {}

    for k in it.count(1):
        # Test "local" k-edge-components and k-edge-subgraphs
        ccs_local = fset(aux_graph.k_edge_components(k))
        ccs_subgraph = fset(aux_graph.k_edge_subgraphs(k))

        # Check connectivity properties that should be guaranteed by the
        # algorithms.
        _assert_local_cc_edge_connectivity(G, ccs_local, k, memo)
        _assert_subgraph_edge_connectivity(G, ccs_subgraph, k)

        if k == 1 or k == 2 and not G.is_directed():
            assert ccs_local == ccs_subgraph, (
                "Subgraphs and components should be the same when k == 1 or (k == 2 and not G.directed())"
            )

        if G.is_directed():
            # Test special case methods are the same as the aux graph
            if k == 1:
                alt_sccs = fset(nx.strongly_connected_components(G))
                assert alt_sccs == ccs_local, "k=1 failed alt"
                assert alt_sccs == ccs_subgraph, "k=1 failed alt"
        else:
            # Test special case methods are the same as the aux graph
            if k == 1:
                alt_ccs = fset(nx.connected_components(G))
                assert alt_ccs == ccs_local, "k=1 failed alt"
                assert alt_ccs == ccs_subgraph, "k=1 failed alt"
            elif k == 2:
                alt_bridge_ccs = fset(bridge_components(G))
                assert alt_bridge_ccs == ccs_local, "k=2 failed alt"
                assert alt_bridge_ccs == ccs_subgraph, "k=2 failed alt"
            # if new methods for k == 3 or k == 4 are implemented add them here

        # Check the general subgraph method works by itself
        alt_subgraph_ccs = fset(
            [set(C.nodes()) for C in general_k_edge_subgraphs(G, k=k)]
        )
        assert alt_subgraph_ccs == ccs_subgraph, "alt subgraph method failed"

        # Stop once k is larger than all special case methods
        # and we cannot break down ccs any further.
        if k > 2 and all(len(cc) == 1 for cc in ccs_local):
            break


# ----------------
# Misc tests
# ----------------


def test_zero_k_exception():
    G = nx.Graph()
    # functions that return generators error immediately
    pytest.raises(ValueError, nx.k_edge_components, G, k=0)
    pytest.raises(ValueError, nx.k_edge_subgraphs, G, k=0)

    # actual generators only error when you get the first item
    aux_graph = EdgeComponentAuxGraph.construct(G)
    pytest.raises(ValueError, list, aux_graph.k_edge_components(k=0))
    pytest.raises(ValueError, list, aux_graph.k_edge_subgraphs(k=0))

    pytest.raises(ValueError, list, general_k_edge_subgraphs(G, k=0))


def test_empty_input():
    G = nx.Graph()
    assert [] == list(nx.k_edge_components(G, k=5))
    assert [] == list(nx.k_edge_subgraphs(G, k=5))

    G = nx.DiGraph()
    assert [] == list(nx.k_edge_components(G, k=5))
    assert [] == list(nx.k_edge_subgraphs(G, k=5))


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("with_selfloop", [False, True])
def test_single_node_input(graph_cls, with_selfloop):
    G = graph_cls()
    G.add_node(0)
    if with_selfloop:
        G.add_edge(0, 0)

    aux_graph = EdgeComponentAuxGraph.construct(G)
    for k in (1, 2, 3, 4):
        assert list(nx.k_edge_components(G, k=k)) == [{0}]
        assert list(nx.k_edge_subgraphs(G, k=k)) == [{0}]
        assert list(aux_graph.k_edge_components(k=k)) == [{0}]
        assert list(aux_graph.k_edge_subgraphs(k=k)) == [{0}]

    _check_edge_connectivity(G)


@pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph])
def test_single_node_multigraph_not_implemented(graph_cls):
    G = graph_cls()
    G.add_node(0)
    with pytest.raises(nx.NetworkXNotImplemented):
        EdgeComponentAuxGraph.construct(G)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.k_edge_components(G, k=2)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.k_edge_subgraphs(G, k=2)


def test_not_implemented():
    G = nx.MultiGraph()
    pytest.raises(nx.NetworkXNotImplemented, EdgeComponentAuxGraph.construct, G)
    pytest.raises(nx.NetworkXNotImplemented, nx.k_edge_components, G, k=2)
    pytest.raises(nx.NetworkXNotImplemented, nx.k_edge_subgraphs, G, k=2)
    with pytest.raises(nx.NetworkXNotImplemented):
        next(bridge_components(G))
    with pytest.raises(nx.NetworkXNotImplemented):
        next(bridge_components(nx.DiGraph()))


def test_general_k_edge_subgraph_quick_return():
    # tests quick return optimization
    G = nx.Graph()
    G.add_node(0)
    subgraphs = list(general_k_edge_subgraphs(G, k=1))
    assert len(subgraphs) == 1
    for subgraph in subgraphs:
        assert subgraph.number_of_nodes() == 1

    G.add_node(1)
    subgraphs = list(general_k_edge_subgraphs(G, k=1))
    assert len(subgraphs) == 2
    for subgraph in subgraphs:
        assert subgraph.number_of_nodes() == 1


# ----------------
# Undirected tests
# ----------------


def test_random_gnp():
    # seeds = [1550709854, 1309423156, 4208992358, 2785630813, 1915069929]
    seeds = [12, 13]

    for seed in seeds:
        G = nx.gnp_random_graph(20, 0.2, seed=seed)
        _check_edge_connectivity(G)


def test_configuration():
    # seeds = [2718183590, 2470619828, 1694705158, 3001036531, 2401251497]
    seeds = [14, 15]
    for seed in seeds:
        deg_seq = nx.random_powerlaw_tree_sequence(20, seed=seed, tries=5000)
        G = nx.Graph(nx.configuration_model(deg_seq, seed=seed))
        G.remove_edges_from(nx.selfloop_edges(G))
        _check_edge_connectivity(G)


def test_shell():
    # seeds = [2057382236, 3331169846, 1840105863, 476020778, 2247498425]
    seeds = [20]
    for seed in seeds:
        constructor = [(12, 70, 0.8), (15, 40, 0.6)]
        G = nx.random_shell_graph(constructor, seed=seed)
        _check_edge_connectivity(G)


def test_karate():
    G = nx.karate_club_graph()
    _check_edge_connectivity(G)


def test_tarjan_bridge():
    # graph from tarjan paper
    # RE Tarjan - "A note on finding the bridges of a graph"
    # Information Processing Letters, 1974 - Elsevier
    # doi:10.1016/0020-0190(74)90003-9.
    # define 2-connected components and bridges
    ccs = [
        (1, 2, 4, 3, 1, 4),
        (5, 6, 7, 5),
        (8, 9, 10, 8),
        (17, 18, 16, 15, 17),
        (11, 12, 14, 13, 11, 14),
    ]
    bridges = [(4, 8), (3, 5), (3, 17)]
    G = nx.Graph(it.chain(*(pairwise(path) for path in ccs + bridges)))
    _check_edge_connectivity(G)


def test_bridge_cc():
    # define 2-connected components and bridges
    cc2 = [(1, 2, 4, 3, 1, 4), (8, 9, 10, 8), (11, 12, 13, 11)]
    bridges = [(4, 8), (3, 5), (20, 21), (22, 23, 24)]
    G = nx.Graph(it.chain(*(pairwise(path) for path in cc2 + bridges)))
    bridge_ccs = fset(bridge_components(G))
    target_ccs = fset(
        [{1, 2, 3, 4}, {5}, {8, 9, 10}, {11, 12, 13}, {20}, {21}, {22}, {23}, {24}]
    )
    assert bridge_ccs == target_ccs
    _check_edge_connectivity(G)


def test_undirected_aux_graph():
    # Graph similar to the one in
    # http://journals.plos.org/plosone/article?id=10.1371/journal.pone.0136264
    a, b, c, d, e, f, g, h, i = "abcdefghi"
    paths = [
        (a, d, b, f, c),
        (a, e, b),
        (a, e, b, c, g, b, a),
        (c, b),
        (f, g, f),
        (h, i),
    ]
    G = nx.Graph(it.chain(*[pairwise(path) for path in paths]))
    aux_graph = EdgeComponentAuxGraph.construct(G)

    components_1 = fset(aux_graph.k_edge_subgraphs(k=1))
    target_1 = fset([{a, b, c, d, e, f, g}, {h, i}])
    assert target_1 == components_1

    # Check that the undirected case for k=1 agrees with CCs
    alt_1 = fset(nx.k_edge_subgraphs(G, k=1))
    assert alt_1 == components_1

    components_2 = fset(aux_graph.k_edge_subgraphs(k=2))
    target_2 = fset([{a, b, c, d, e, f, g}, {h}, {i}])
    assert target_2 == components_2

    # Check that the undirected case for k=2 agrees with bridge components
    alt_2 = fset(nx.k_edge_subgraphs(G, k=2))
    assert alt_2 == components_2

    components_3 = fset(aux_graph.k_edge_subgraphs(k=3))
    target_3 = fset([{a}, {b, c, f, g}, {d}, {e}, {h}, {i}])
    assert target_3 == components_3

    components_4 = fset(aux_graph.k_edge_subgraphs(k=4))
    target_4 = fset([{a}, {b}, {c}, {d}, {e}, {f}, {g}, {h}, {i}])
    assert target_4 == components_4

    _check_edge_connectivity(G)


def test_local_subgraph_difference():
    paths = [
        (11, 12, 13, 14, 11, 13, 14, 12),  # first 4-clique
        (21, 22, 23, 24, 21, 23, 24, 22),  # second 4-clique
        # paths connecting each node of the 4 cliques
        (11, 101, 21),
        (12, 102, 22),
        (13, 103, 23),
        (14, 104, 24),
    ]
    G = nx.Graph(it.chain(*[pairwise(path) for path in paths]))
    aux_graph = EdgeComponentAuxGraph.construct(G)

    # Each clique is returned separately in k-edge-subgraphs
    subgraph_ccs = fset(aux_graph.k_edge_subgraphs(3))
    subgraph_target = fset(
        [{101}, {102}, {103}, {104}, {21, 22, 23, 24}, {11, 12, 13, 14}]
    )
    assert subgraph_ccs == subgraph_target

    # But in k-edge-ccs they are returned together
    # because they are locally 3-edge-connected
    local_ccs = fset(aux_graph.k_edge_components(3))
    local_target = fset([{101}, {102}, {103}, {104}, {11, 12, 13, 14, 21, 22, 23, 24}])
    assert local_ccs == local_target


def test_local_subgraph_difference_directed():
    dipaths = [(1, 2, 3, 4, 1), (1, 3, 1)]
    G = nx.DiGraph(it.chain(*[pairwise(path) for path in dipaths]))

    assert fset(nx.k_edge_components(G, k=1)) == fset(nx.k_edge_subgraphs(G, k=1))

    # Unlike undirected graphs, when k=2, for directed graphs there is a case
    # where the k-edge-ccs are not the same as the k-edge-subgraphs.
    # (in directed graphs ccs and subgraphs are the same when k=2)
    assert fset(nx.k_edge_components(G, k=2)) != fset(nx.k_edge_subgraphs(G, k=2))

    assert fset(nx.k_edge_components(G, k=3)) == fset(nx.k_edge_subgraphs(G, k=3))

    _check_edge_connectivity(G)


def test_triangles():
    paths = [
        (11, 12, 13, 11),  # first 3-clique
        (21, 22, 23, 21),  # second 3-clique
        (11, 21),  # connected by an edge
    ]
    G = nx.Graph(it.chain(*[pairwise(path) for path in paths]))

    # subgraph and ccs are the same in all cases here
    assert fset(nx.k_edge_components(G, k=1)) == fset(nx.k_edge_subgraphs(G, k=1))

    assert fset(nx.k_edge_components(G, k=2)) == fset(nx.k_edge_subgraphs(G, k=2))

    assert fset(nx.k_edge_components(G, k=3)) == fset(nx.k_edge_subgraphs(G, k=3))

    _check_edge_connectivity(G)


def test_four_clique():
    paths = [
        (11, 12, 13, 14, 11, 13, 14, 12),  # first 4-clique
        (21, 22, 23, 24, 21, 23, 24, 22),  # second 4-clique
        # paths connecting the 4 cliques such that they are
        # 3-connected in G, but not in the subgraph.
        # Case where the nodes bridging them do not have degree less than 3.
        (100, 13),
        (12, 100, 22),
        (13, 200, 23),
        (14, 300, 24),
    ]
    G = nx.Graph(it.chain(*[pairwise(path) for path in paths]))

    # The subgraphs and ccs are different for k=3
    local_ccs = fset(nx.k_edge_components(G, k=3))
    subgraphs = fset(nx.k_edge_subgraphs(G, k=3))
    assert local_ccs != subgraphs

    # The cliques ares in the same cc
    clique1 = frozenset(paths[0])
    clique2 = frozenset(paths[1])
    assert clique1.union(clique2).union({100}) in local_ccs

    # but different subgraphs
    assert clique1 in subgraphs
    assert clique2 in subgraphs

    assert G.degree(100) == 3

    _check_edge_connectivity(G)


def test_five_clique():
    # Make a graph that can be disconnected less than 4 edges, but no node has
    # degree less than 4.
    G = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))
    paths = [
        # add aux-connections
        (1, 100, 6),
        (2, 100, 7),
        (3, 200, 8),
        (4, 200, 100),
    ]
    G.add_edges_from(it.chain(*[pairwise(path) for path in paths]))
    assert min(dict(nx.degree(G)).values()) == 4

    # For k=3 they are the same
    assert fset(nx.k_edge_components(G, k=3)) == fset(nx.k_edge_subgraphs(G, k=3))

    # For k=4 they are the different
    # the aux nodes are in the same CC as clique 1 but no the same subgraph
    assert fset(nx.k_edge_components(G, k=4)) != fset(nx.k_edge_subgraphs(G, k=4))

    # For k=5 they are not the same
    assert fset(nx.k_edge_components(G, k=5)) != fset(nx.k_edge_subgraphs(G, k=5))

    # For k=6 they are the same
    assert fset(nx.k_edge_components(G, k=6)) == fset(nx.k_edge_subgraphs(G, k=6))
    _check_edge_connectivity(G)


# ----------------
# Undirected tests
# ----------------


def test_directed_aux_graph():
    # Graph similar to the one in
    # http://journals.plos.org/plosone/article?id=10.1371/journal.pone.0136264
    a, b, c, d, e, f, g, h, i = "abcdefghi"
    dipaths = [
        (a, d, b, f, c),
        (a, e, b),
        (a, e, b, c, g, b, a),
        (c, b),
        (f, g, f),
        (h, i),
    ]
    G = nx.DiGraph(it.chain(*[pairwise(path) for path in dipaths]))
    aux_graph = EdgeComponentAuxGraph.construct(G)

    components_1 = fset(aux_graph.k_edge_subgraphs(k=1))
    target_1 = fset([{a, b, c, d, e, f, g}, {h}, {i}])
    assert target_1 == components_1

    # Check that the directed case for k=1 agrees with SCCs
    alt_1 = fset(nx.strongly_connected_components(G))
    assert alt_1 == components_1

    components_2 = fset(aux_graph.k_edge_subgraphs(k=2))
    target_2 = fset([{i}, {e}, {d}, {b, c, f, g}, {h}, {a}])
    assert target_2 == components_2

    components_3 = fset(aux_graph.k_edge_subgraphs(k=3))
    target_3 = fset([{a}, {b}, {c}, {d}, {e}, {f}, {g}, {h}, {i}])
    assert target_3 == components_3


def test_random_gnp_directed():
    # seeds = [3894723670, 500186844, 267231174, 2181982262, 1116750056]
    seeds = [21]
    for seed in seeds:
        G = nx.gnp_random_graph(20, 0.2, directed=True, seed=seed)
        _check_edge_connectivity(G)


def test_configuration_directed():
    # seeds = [671221681, 2403749451, 124433910, 672335939, 1193127215]
    seeds = [67]
    for seed in seeds:
        deg_seq = nx.random_powerlaw_tree_sequence(20, seed=seed, tries=5000)
        G = nx.DiGraph(nx.configuration_model(deg_seq, seed=seed))
        G.remove_edges_from(nx.selfloop_edges(G))
        _check_edge_connectivity(G)


def test_shell_directed():
    # seeds = [3134027055, 4079264063, 1350769518, 1405643020, 530038094]
    seeds = [31]
    for seed in seeds:
        constructor = [(12, 70, 0.8), (15, 40, 0.6)]
        G = nx.random_shell_graph(constructor, seed=seed).to_directed()
        _check_edge_connectivity(G)


def test_karate_directed():
    G = nx.karate_club_graph().to_directed()
    _check_edge_connectivity(G)


@pytest.mark.parametrize(
    "bad_k",
    [float("nan"), Decimal("NaN"), Decimal("sNaN"), Decimal("0"), Decimal("-1")],
)
@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph])
def test_nan_and_invalid_k_exception(bad_k, graph_cls):
    G = graph_cls(nx.complete_graph(4))
    with pytest.raises(ValueError, match="k cannot be less than 1"):
        nx.k_edge_components(G, k=bad_k)
    with pytest.raises(ValueError, match="k cannot be less than 1"):
        nx.k_edge_subgraphs(G, k=bad_k)

    aux_graph = EdgeComponentAuxGraph.construct(G)
    with pytest.raises(ValueError, match="k cannot be less than 1"):
        list(aux_graph.k_edge_components(k=bad_k))
    with pytest.raises(ValueError, match="k cannot be less than 1"):
        list(aux_graph.k_edge_subgraphs(k=bad_k))
    with pytest.raises(ValueError, match="k cannot be less than 1"):
        list(general_k_edge_subgraphs(G, k=bad_k))


def test_aux_graph_deep_tree_no_recursion_error():
    # Deep cut trees exceeding Python's default 1000-frame recursion limit.
    G = nx.complete_graph(4)
    G.add_nodes_from(range(1100))
    ccs = fset(nx.k_edge_components(G, k=3))
    expected_u = fset([{0, 1, 2, 3}, *({i} for i in range(4, 1100))])
    assert ccs == expected_u

    G_star = nx.star_graph(60)
    star_ccs = list(nx.k_edge_components(G_star, k=3))
    assert len(star_ccs) == 61
    assert all(len(cc) == 1 for cc in star_ccs)
    assert set().union(*star_ccs) == set(G_star)

    D = nx.DiGraph()
    D.add_edges_from((u, v) for u in range(3) for v in range(3) if u != v)
    D.add_nodes_from(range(1100))
    d_ccs = fset(nx.k_edge_components(D, k=2))
    expected_d = fset([{0, 1, 2}, *({i} for i in range(3, 1100))])
    assert d_ccs == expected_d


def test_directed_high_degree_components_peels_predecessors():
    # Build a directed cascade where removing low-out-degree sink nodes drops
    # their predecessors' out-degrees below k=2 all the way back to a 3-clique.
    n = 60
    D = nx.DiGraph()
    D.add_edges_from((u, v) for u in range(3) for v in range(3) if u != v)
    D.add_edges_from([(0, 3), (1, 3), (3, 4), (3, 5)])
    for i in range(4, n - 2):
        D.add_edges_from([(i - 2, i), (i - 1, i), (i, i + 1), (i, i + 2)])
    D.add_edges_from([(n - 4, n - 2), (n - 3, n - 2), (n - 2, n - 1)])
    D.add_edges_from([(n - 3, n - 1), (n - 2, n - 1)])

    expected = fset([{0, 1, 2}, *({i} for i in range(3, n))])
    hdc = list(_high_degree_components(D, k=2))
    assert fset(hdc) == expected
    for cc in hdc:
        if len(cc) > 1:
            sub = D.subgraph(cc)
            assert all(sub.in_degree(u) >= 2 and sub.out_degree(u) >= 2 for u in cc)
    assert fset(nx.k_edge_subgraphs(D, k=2)) == expected

    # Strongly connected cascade: removing sink n-1 peels predecessors n-2..3
    # in a single linear pass instead of leaving an unpeeled SCC for max-flow.
    D_scc = nx.DiGraph()
    D_scc.add_edges_from((u, v) for u in range(3) for v in range(3) if u != v)
    for i in range(3, n - 1):
        D_scc.add_edges_from([(i - 1, i), (i, i - 1), (i - 2, i)])
    D_scc.add_edges_from([(n - 2, n - 1), (n - 3, n - 1)])
    hdc_scc = list(_high_degree_components(D_scc, k=2))
    assert fset(hdc_scc) == expected
    assert fset(nx.k_edge_subgraphs(D_scc, k=2)) == expected


def test_general_k_edge_subgraphs_multigraph():
    # Parallel edges allow k-edge-connectivity with fewer than k nodes.
    MG = nx.MultiGraph([(0, 1)] * 3)
    MG_iso = MG.copy()
    MG_iso.add_node(2)
    for k in (1, 2, 3):
        assert fset(g.nodes() for g in general_k_edge_subgraphs(MG, k=k)) == fset(
            [{0, 1}]
        )
        assert fset(g.nodes() for g in general_k_edge_subgraphs(MG_iso, k=k)) == fset(
            [{0, 1}, {2}]
        )
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MG, k=4)) == fset(
        [{0}, {1}]
    )
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MG_iso, k=4)) == fset(
        [{0}, {1}, {2}]
    )

    MDG = nx.MultiDiGraph([(0, 1)] * 3 + [(1, 0)] * 3)
    MDG_iso = MDG.copy()
    MDG_iso.add_node(2)
    for k in (1, 2, 3):
        assert fset(g.nodes() for g in general_k_edge_subgraphs(MDG, k=k)) == fset(
            [{0, 1}]
        )
        assert fset(g.nodes() for g in general_k_edge_subgraphs(MDG_iso, k=k)) == fset(
            [{0, 1}, {2}]
        )
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MDG, k=4)) == fset(
        [{0}, {1}]
    )

    # Asymmetric MultiDiGraph: connectivity is min(3, 2) = 2.
    MDG_asym = nx.MultiDiGraph([(0, 1)] * 3 + [(1, 0)] * 2)
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MDG_asym, k=2)) == fset(
        [{0, 1}]
    )
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MDG_asym, k=3)) == fset(
        [{0}, {1}]
    )

    # Self-loops inflate degree in _high_degree_components but must not inflate connectivity.
    MG_loop = nx.MultiGraph([(0, 0), (0, 0), (1, 1), (1, 1), (0, 1)])
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MG_loop, k=3)) == fset(
        [{0}, {1}]
    )

    # Two 3-edge-connected bundles linked by 2 edges (with string keys) split at k=3.
    MG_split = nx.MultiGraph()
    for key in ("a", "b", "c"):
        MG_split.add_edge(0, 1, key=key)
        MG_split.add_edge(2, 3, key=key)
    MG_split.add_edge(1, 2, key="bridge1")
    MG_split.add_edge(0, 3, key="bridge2")
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MG_split, k=2)) == fset(
        [{0, 1, 2, 3}]
    )
    assert fset(g.nodes() for g in general_k_edge_subgraphs(MG_split, k=3)) == fset(
        [{0, 1}, {2, 3}]
    )

    # Empty, single-node, and invalid k=0 on multigraphs.
    for cls in (nx.MultiGraph, nx.MultiDiGraph):
        assert list(general_k_edge_subgraphs(cls(), k=3)) == []
        G1 = cls()
        G1.add_node(0)
        assert fset(g.nodes() for g in general_k_edge_subgraphs(G1, k=3)) == fset([{0}])
        with pytest.raises(ValueError, match="k cannot be less than 1"):
            list(general_k_edge_subgraphs(G1, k=0))
