import itertools as it
import random
from decimal import Decimal

import pytest

import networkx as nx
from networkx.algorithms.connectivity import k_edge_augmentation
from networkx.algorithms.connectivity.edge_augmentation import (
    MetaEdge,
    _lightest_meta_edges,
    _unpack_available_edges,
    collapse,
    complement_edges,
    greedy_k_edge_augmentation,
    is_k_edge_connected,
    is_locally_k_edge_connected,
    weighted_bridge_augmentation,
)
from networkx.utils import pairwise

# This should be set to the largest k for which an efficient algorithm is
# explicitly defined.
MAX_EFFICIENT_K = 2


def tarjan_bridge_graph():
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
    return G


def test_weight_key():
    G = nx.Graph()
    G.add_nodes_from([1, 2, 3, 4, 5, 6, 7, 8, 9])
    G.add_edges_from([(3, 8), (1, 2), (2, 3)])
    impossible = {(3, 6), (3, 9)}
    rng = random.Random(0)
    avail_uv = list(set(complement_edges(G)) - impossible)
    avail = [(u, v, {"cost": rng.random()}) for u, v in avail_uv]

    _augment_and_check(G, k=1)
    _augment_and_check(G, k=1, avail=avail_uv)
    _augment_and_check(G, k=1, avail=avail, weight="cost")

    _check_augmentations(G, avail, weight="cost")


def test_is_locally_k_edge_connected_exceptions():
    pytest.raises(nx.NetworkXNotImplemented, is_k_edge_connected, nx.DiGraph(), k=0)
    pytest.raises(nx.NetworkXNotImplemented, is_k_edge_connected, nx.MultiGraph(), k=0)
    pytest.raises(ValueError, is_k_edge_connected, nx.Graph(), k=0)


def test_is_k_edge_connected():
    G = nx.barbell_graph(10, 0)
    assert is_k_edge_connected(G, k=1)
    assert not is_k_edge_connected(G, k=2)

    G = nx.Graph()
    G.add_nodes_from([5, 15])
    assert not is_k_edge_connected(G, k=1)
    assert not is_k_edge_connected(G, k=2)

    G = nx.complete_graph(5)
    assert is_k_edge_connected(G, k=1)
    assert is_k_edge_connected(G, k=2)
    assert is_k_edge_connected(G, k=3)
    assert is_k_edge_connected(G, k=4)

    G = nx.compose(nx.complete_graph([0, 1, 2]), nx.complete_graph([3, 4, 5]))
    assert not is_k_edge_connected(G, k=1)
    assert not is_k_edge_connected(G, k=2)
    assert not is_k_edge_connected(G, k=3)


def test_is_k_edge_connected_exceptions():
    pytest.raises(
        nx.NetworkXNotImplemented, is_locally_k_edge_connected, nx.DiGraph(), 1, 2, k=0
    )
    pytest.raises(
        nx.NetworkXNotImplemented,
        is_locally_k_edge_connected,
        nx.MultiGraph(),
        1,
        2,
        k=0,
    )
    pytest.raises(ValueError, is_locally_k_edge_connected, nx.Graph(), 1, 2, k=0)


def test_is_locally_k_edge_connected():
    G = nx.barbell_graph(10, 0)
    assert is_locally_k_edge_connected(G, 5, 15, k=1)
    assert not is_locally_k_edge_connected(G, 5, 15, k=2)

    G = nx.Graph()
    G.add_nodes_from([5, 15])
    assert not is_locally_k_edge_connected(G, 5, 15, k=2)


def test_null_graph():
    G = nx.Graph()
    _check_augmentations(G, max_k=MAX_EFFICIENT_K + 2)


def test_cliques():
    for n in range(1, 10):
        G = nx.complete_graph(n)
        _check_augmentations(G, max_k=MAX_EFFICIENT_K + 2)


def test_clique_and_node():
    for n in range(1, 10):
        G = nx.complete_graph(n)
        G.add_node(n + 1)
        _check_augmentations(G, max_k=MAX_EFFICIENT_K + 2)


def test_point_graph():
    G = nx.Graph()
    G.add_node(1)
    _check_augmentations(G, max_k=MAX_EFFICIENT_K + 2)


def test_edgeless_graph():
    G = nx.Graph()
    G.add_nodes_from([1, 2, 3, 4])
    _check_augmentations(G)


def test_invalid_k():
    G = nx.Graph()
    pytest.raises(ValueError, list, k_edge_augmentation(G, k=-1))
    pytest.raises(ValueError, list, k_edge_augmentation(G, k=0))


def test_unfeasible():
    G = tarjan_bridge_graph()
    pytest.raises(nx.NetworkXUnfeasible, list, k_edge_augmentation(G, k=1, avail=[]))

    pytest.raises(nx.NetworkXUnfeasible, list, k_edge_augmentation(G, k=2, avail=[]))

    pytest.raises(
        nx.NetworkXUnfeasible, list, k_edge_augmentation(G, k=2, avail=[(7, 9)])
    )

    # partial solutions should not error if real solutions are infeasible
    aug_edges = list(k_edge_augmentation(G, k=2, avail=[(7, 9)], partial=True))
    assert aug_edges == [(7, 9)]

    _check_augmentations(G, avail=[], max_k=MAX_EFFICIENT_K + 2)

    _check_augmentations(G, avail=[(7, 9)], max_k=MAX_EFFICIENT_K + 2)


def test_tarjan():
    G = tarjan_bridge_graph()

    aug_edges = set(_augment_and_check(G, k=2)[0])
    print(f"aug_edges = {aug_edges!r}")
    # can't assert edge exactly equality due to non-determinant edge order
    # but we do know the size of the solution must be 3
    assert len(aug_edges) == 3

    avail = [
        (9, 7),
        (8, 5),
        (2, 10),
        (6, 13),
        (11, 18),
        (1, 17),
        (2, 3),
        (16, 17),
        (18, 14),
        (15, 14),
    ]
    aug_edges = set(_augment_and_check(G, avail=avail, k=2)[0])

    # Can't assert exact length since approximation depends on the order of a
    # dict traversal.
    assert len(aug_edges) <= 3 * 2

    _check_augmentations(G, avail)


def test_configuration():
    # seeds = [2718183590, 2470619828, 1694705158, 3001036531, 2401251497]
    seeds = [1001, 1002, 1003, 1004]
    for seed in seeds:
        deg_seq = nx.random_powerlaw_tree_sequence(20, seed=seed, tries=5000)
        G = nx.Graph(nx.configuration_model(deg_seq, seed=seed))
        G.remove_edges_from(nx.selfloop_edges(G))
        _check_augmentations(G)


def test_shell():
    # seeds = [2057382236, 3331169846, 1840105863, 476020778, 2247498425]
    seeds = [18]
    for seed in seeds:
        constructor = [(12, 70, 0.8), (15, 40, 0.6)]
        G = nx.random_shell_graph(constructor, seed=seed)
        _check_augmentations(G)


def test_karate():
    G = nx.karate_club_graph()
    _check_augmentations(G)


def test_star():
    G = nx.star_graph(3)
    _check_augmentations(G)

    G = nx.star_graph(5)
    _check_augmentations(G)

    G = nx.star_graph(10)
    _check_augmentations(G)


def test_barbell():
    G = nx.barbell_graph(5, 0)
    _check_augmentations(G)

    G = nx.barbell_graph(5, 2)
    _check_augmentations(G)

    G = nx.barbell_graph(5, 3)
    _check_augmentations(G)

    G = nx.barbell_graph(5, 4)
    _check_augmentations(G)


def test_bridge():
    G = nx.Graph([(2393, 2257), (2393, 2685), (2685, 2257), (1758, 2257)])
    _check_augmentations(G)


def test_gnp_augmentation():
    rng = random.Random(0)
    G = nx.gnp_random_graph(30, 0.005, seed=0)
    # Randomly make edges available
    avail = {
        (u, v): 1 + rng.random() for u, v in complement_edges(G) if rng.random() < 0.25
    }
    _check_augmentations(G, avail)


def _assert_solution_properties(G, aug_edges, avail_dict=None):
    """Checks that aug_edges are consistently formatted"""
    if avail_dict is not None:
        assert all(e in avail_dict for e in aug_edges), (
            "when avail is specified aug-edges should be in avail"
        )

    unique_aug = set(map(tuple, map(sorted, aug_edges)))
    assert len(aug_edges) == len(unique_aug), "edges should be unique"

    assert not any(u == v for u, v in unique_aug), "should be no self-edges"

    assert not any(G.has_edge(u, v) for u, v in unique_aug), (
        "aug edges and G.edges should be disjoint"
    )


def _augment_and_check(
    G, k, avail=None, weight=None, verbose=False, orig_k=None, max_aug_k=None
):
    """
    Does one specific augmentation and checks for properties of the result
    """
    if orig_k is None:
        try:
            orig_k = nx.edge_connectivity(G)
        except nx.NetworkXPointlessConcept:
            orig_k = 0
    info = {}
    try:
        if avail is not None:
            # ensure avail is in dict form
            avail_dict = dict(zip(*_unpack_available_edges(avail, weight=weight)))
        else:
            avail_dict = None
        try:
            # Find the augmentation if possible
            generator = nx.k_edge_augmentation(G, k=k, weight=weight, avail=avail)
            assert not isinstance(generator, list), "should always return an iter"
            aug_edges = []
            for edge in generator:
                aug_edges.append(edge)
        except nx.NetworkXUnfeasible:
            infeasible = True
            info["infeasible"] = True
            assert len(aug_edges) == 0, "should not generate anything if unfeasible"

            if avail is None:
                n_nodes = G.number_of_nodes()
                assert n_nodes <= k, (
                    "unconstrained cases are only unfeasible if |V| <= k. "
                    f"Got |V|={n_nodes} and k={k}"
                )
            else:
                if max_aug_k is None:
                    G_aug_all = G.copy()
                    G_aug_all.add_edges_from(avail_dict.keys())
                    try:
                        max_aug_k = nx.edge_connectivity(G_aug_all)
                    except nx.NetworkXPointlessConcept:
                        max_aug_k = 0

                assert max_aug_k < k, (
                    "avail should only be unfeasible if using all edges "
                    "does not achieve k-edge-connectivity"
                )

            # Test for a partial solution
            partial_edges = list(
                nx.k_edge_augmentation(G, k=k, weight=weight, partial=True, avail=avail)
            )

            info["n_partial_edges"] = len(partial_edges)

            if avail_dict is None:
                assert set(partial_edges) == set(complement_edges(G)), (
                    "unweighted partial solutions should be the complement"
                )
            elif len(avail_dict) > 0:
                H = G.copy()

                # Find the partial / full augmented connectivity
                H.add_edges_from(partial_edges)
                partial_conn = nx.edge_connectivity(H)

                H.add_edges_from(set(avail_dict.keys()))
                full_conn = nx.edge_connectivity(H)

                # Full connectivity should be no better than our partial
                # solution.
                assert partial_conn == full_conn, (
                    "adding more edges should not increase k-conn"
                )

            # Find the new edge-connectivity after adding the augmenting edges
            aug_edges = partial_edges
        else:
            infeasible = False

        # Find the weight of the augmentation
        num_edges = len(aug_edges)
        if avail is not None:
            total_weight = sum(avail_dict[e] for e in aug_edges)
        else:
            total_weight = num_edges

        info["total_weight"] = total_weight
        info["num_edges"] = num_edges

        # Find the new edge-connectivity after adding the augmenting edges
        G_aug = G.copy()
        G_aug.add_edges_from(aug_edges)
        try:
            aug_k = nx.edge_connectivity(G_aug)
        except nx.NetworkXPointlessConcept:
            aug_k = 0
        info["aug_k"] = aug_k

        # Do checks
        if not infeasible and orig_k < k:
            assert info["aug_k"] >= k, f"connectivity should increase to k={k} or more"

        assert info["aug_k"] >= orig_k, "augmenting should never reduce connectivity"

        _assert_solution_properties(G, aug_edges, avail_dict)

    except Exception:
        info["failed"] = True
        print(f"edges = {list(G.edges())}")
        print(f"nodes = {list(G.nodes())}")
        print(f"aug_edges = {list(aug_edges)}")
        print(f"info  = {info}")
        raise
    else:
        if verbose:
            print(f"info  = {info}")

    if infeasible:
        aug_edges = None
    return aug_edges, info


def _check_augmentations(G, avail=None, max_k=None, weight=None, verbose=False):
    """Helper to check weighted/unweighted cases with multiple values of k"""
    # Using all available edges, find the maximum edge-connectivity
    try:
        orig_k = nx.edge_connectivity(G)
    except nx.NetworkXPointlessConcept:
        orig_k = 0

    if avail is not None:
        all_aug_edges = _unpack_available_edges(avail, weight=weight)[0]
        G_aug_all = G.copy()
        G_aug_all.add_edges_from(all_aug_edges)
        try:
            max_aug_k = nx.edge_connectivity(G_aug_all)
        except nx.NetworkXPointlessConcept:
            max_aug_k = 0
    else:
        max_aug_k = G.number_of_nodes() - 1

    if max_k is None:
        max_k = min(4, max_aug_k)

    avail_uniform = {e: 1 for e in complement_edges(G)}

    if verbose:
        print("\n=== CHECK_AUGMENTATION ===")
        print(f"G.number_of_nodes = {G.number_of_nodes()!r}")
        print(f"G.number_of_edges = {G.number_of_edges()!r}")
        print(f"max_k = {max_k!r}")
        print(f"max_aug_k = {max_aug_k!r}")
        print(f"orig_k = {orig_k!r}")

    # check augmentation for multiple values of k
    for k in range(1, max_k + 1):
        if verbose:
            print("---------------")
            print(f"Checking k = {k}")

        # Check the unweighted version
        if verbose:
            print("unweighted case")
        aug_edges1, info1 = _augment_and_check(G, k=k, verbose=verbose, orig_k=orig_k)

        # Check that the weighted version with all available edges and uniform
        # weights gives a similar solution to the unweighted case.
        if verbose:
            print("weighted uniform case")
        aug_edges2, info2 = _augment_and_check(
            G,
            k=k,
            avail=avail_uniform,
            verbose=verbose,
            orig_k=orig_k,
            max_aug_k=G.number_of_nodes() - 1,
        )

        # Check the weighted version
        if avail is not None:
            if verbose:
                print("weighted case")
            aug_edges3, info3 = _augment_and_check(
                G,
                k=k,
                avail=avail,
                weight=weight,
                verbose=verbose,
                max_aug_k=max_aug_k,
                orig_k=orig_k,
            )

        if aug_edges1 is not None:
            # Check approximation ratios
            if k == 1:
                # when k=1, both solutions should be optimal
                assert info2["total_weight"] == info1["total_weight"]
            if k == 2:
                # when k=2, the weighted version is an approximation
                if orig_k == 0:
                    # the approximation ratio is 3 if G is not connected
                    assert info2["total_weight"] <= info1["total_weight"] * 3
                else:
                    # the approximation ratio is 2 if G is was connected
                    assert info2["total_weight"] <= info1["total_weight"] * 2
                _check_unconstrained_bridge_property(G, info1)


def _check_unconstrained_bridge_property(G, info1):
    # Check Theorem 5 from Eswaran and Tarjan. (1975) Augmentation problems
    import math

    bridge_ccs = list(nx.connectivity.bridge_components(G))
    # condense G into an forest C
    C = collapse(G, bridge_ccs)

    p = len([n for n, d in C.degree() if d == 1])  # leafs
    q = len([n for n, d in C.degree() if d == 0])  # isolated
    if p + q > 1:
        size_target = math.ceil(p / 2) + q
        size_aug = info1["num_edges"]
        assert size_aug == size_target, (
            "augmentation size is different from what theory predicts"
        )


def test_partial_k_edge_augmentation_3tuple_and_overlap():
    G = nx.path_graph([1, 2, 3, 4])
    G.add_node(5)
    # Includes an edge already in G (1, 2), 3-tuples, and duplicate/reversed
    # edges (1, 4, 1) vs (4, 1, 1000) where the lighter weight must be kept.
    avail = [
        (1, 2, 1),
        (1, 4, 1),
        (4, 1, 1000),
        (1, 3, 2),
        (2, 4, 2),
        (1, 5, 1),
    ]
    aug = list(k_edge_augmentation(G, k=2, avail=avail, partial=True))
    aug_norm = {frozenset(e) for e in aug}
    assert frozenset((1, 2)) not in aug_norm
    assert aug_norm == {frozenset((1, 4)), frozenset((1, 5))}


def test_weighted_bridge_augmentation_no_overwrite():
    # Star centered at 1 with leaves 0, 2, 3, 4.
    # OPT is {(0, 4), (2, 3)} with total weight 2.
    # Without _add_if_lighter, (2, 4, 100) overwrites the weight-1 LCA edge
    # 1 -> 2 in D, yielding {(0, 4), (2, 3), (2, 4)} with cost 102 (51x OPT).
    G = nx.Graph([(0, 1), (1, 2), (1, 3), (1, 4)])
    avail = [(0, 4, 1), (2, 3, 1), (2, 4, 100)]
    weight_map = {frozenset((u, v)): w for u, v, w in avail}
    aug = list(k_edge_augmentation(G, k=2, avail=avail))
    H = G.copy()
    H.add_edges_from(aug)
    assert is_k_edge_connected(H, 2)
    total_weight = sum(weight_map[frozenset(e)] for e in aug)
    assert total_weight == 2


def test_weighted_bridge_augmentation_disconnected_unfeasible_no_partial_yield():
    G = nx.Graph([(0, 1), (2, 3)])
    avail = [(1, 2, 1)]
    yielded = []
    with pytest.raises(nx.NetworkXUnfeasible):
        for edge in weighted_bridge_augmentation(G, avail=avail):
            yielded.append(edge)
    assert yielded == []


@pytest.mark.parametrize("k", (1, 2, 3))
def test_mixed_noncomparable_nodes(k):
    G = nx.Graph([(0, "a"), ("a", 1), (1, 0), (2, "b"), ("b", "c"), ("c", 2)])
    avail = [(u, v, 1) for u, v in complement_edges(G)]

    # Unweighted (unconstrained)
    aug_unweighted = list(k_edge_augmentation(G, k=k))
    H1 = G.copy()
    H1.add_edges_from(aug_unweighted)
    assert is_k_edge_connected(H1, k)

    # Weighted (constrained with equal weights triggering tie-breakers)
    aug_weighted = list(k_edge_augmentation(G, k=k, avail=avail))
    H2 = G.copy()
    H2.add_edges_from(aug_weighted)
    assert is_k_edge_connected(H2, k)


def test_collapse_empty_groups():
    C_empty = collapse(nx.Graph(), [])
    assert len(C_empty) == 0
    assert C_empty.graph["mapping"] == {}
    assert nx.get_node_attributes(C_empty, "members") == {}

    G = nx.Graph([(1, 2)])
    C = collapse(G, [])
    assert set(C.nodes()) == {0, 1}
    assert C.number_of_edges() == 1
    members = nx.get_node_attributes(C, "members")
    assert set(members.keys()) == {0, 1}
    assert set(map(frozenset, members.values())) == {frozenset({1}), frozenset({2})}


def test_avail_selfloops_duplicates_and_nan():
    G = nx.cycle_graph(4)
    avail = [(0, 0, 1), (0, 2, 1), (2, 0, 1), (1, 3, 1), (3, 1, 1)]
    avail_uv, avail_w = _unpack_available_edges(avail, G=G)
    assert (0, 0) not in avail_uv
    assert len(avail_uv) == 4
    assert len(avail_w) == 4

    aug = list(k_edge_augmentation(G, k=3, avail=avail))
    assert all(u != v for u, v in aug)
    assert len({frozenset(e) for e in aug}) == len(aug)
    H = G.copy()
    H.add_edges_from(aug)
    assert is_k_edge_connected(H, 3)

    for nan_val in (float("nan"), Decimal("NaN"), Decimal("sNaN")):
        with pytest.raises(ValueError, match="NaN"):
            _unpack_available_edges([(0, 2, nan_val)], G=G)
        with pytest.raises(ValueError, match="NaN"):
            list(k_edge_augmentation(G, k=3, avail=[(0, 2, nan_val)]))


def test_unconstrained_bridge_augmentation_deterministic_tie_breaking():
    # Comparable nodes sort by (degree, node) rather than set hash order
    # (in CPython {-1, 0, 1} iterates as 0, 1, -1).
    G_neg = nx.Graph([(-1, 0), (0, 1), (1, -1)])
    G_neg.add_node(4)
    assert list(k_edge_augmentation(G_neg, k=2)) == [(4, -1), (0, 4)]

    # Non-comparable nodes tie-break deterministically in G insertion order.
    G_nc1 = nx.Graph()
    G_nc1.add_nodes_from([0, "a", "b", "c"])
    G_nc1.add_edges_from([(0, "a"), ("a", "b"), ("b", 0)])
    assert list(k_edge_augmentation(G_nc1, k=2)) == [("c", 0), ("a", "c")]

    G_nc2 = nx.Graph()
    G_nc2.add_nodes_from(["b", "a", 0, "c"])
    G_nc2.add_edges_from([(0, "a"), ("a", "b"), ("b", 0)])
    assert list(k_edge_augmentation(G_nc2, k=2)) == [("c", "b"), ("a", "c")]


def test_lightest_meta_edges_deterministic_tie_breaking():
    # Comparable nodes break equal-weight ties lexicographically by (u, v).
    mapping = {0: 0, 1: 0, 2: 1, 3: 1}
    meta_edges = list(
        _lightest_meta_edges(mapping, avail_uv=[(1, 3), (0, 2)], avail_w=[1, 1])
    )
    assert meta_edges == [MetaEdge((0, 1), (0, 2), 1)]

    # Non-comparable nodes tie-break deterministically in G insertion order.
    G_nc = nx.Graph()
    G_nc.add_nodes_from([0, "a", "b", "c"])
    G_nc.add_edges_from([(0, "a"), ("b", "c")])
    avail_rev = [("a", "c", 1), (0, "b", 1)]
    assert list(k_edge_augmentation(G_nc, k=1, avail=avail_rev)) == [(0, "b")]


def test_greedy_k_edge_augmentation_deterministic_tie_breaking():
    # Equal weight & degree-sum ties break lexicographically by (u, v).
    G_greedy = nx.Graph([(0, 1), (2, 3)])
    assert list(
        greedy_k_edge_augmentation(G_greedy, k=1, avail=[(1, 3, 1), (0, 2, 1)], seed=0)
    ) == [(0, 2)]
    assert list(
        greedy_k_edge_augmentation(G_greedy, k=1, avail={(1, 3, 1), (0, 2, 1)}, seed=0)
    ) == [(0, 2)]

    # Non-comparable nodes tie-break deterministically in G insertion order.
    G_nc = nx.Graph()
    G_nc.add_nodes_from([0, "a", "b", "c"])
    G_nc.add_edges_from([(0, "a"), ("b", "c")])
    avail_rev = [("a", "c", 1), (0, "b", 1)]
    assert list(greedy_k_edge_augmentation(G_nc, k=1, avail=avail_rev, seed=0)) == [
        (0, "b")
    ]


def test_avail_dict_of_dicts():
    G = nx.path_graph(4)
    avail_cost = {
        (0, 3): {"cost": 10},
        (0, 2): {"cost": 2},
        (1, 3): {"cost": 2},
    }
    assert sorted(k_edge_augmentation(G, 2, avail=avail_cost, weight="cost")) == [
        (0, 2),
        (1, 3),
    ]

    avail_default = {
        (0, 3): {"weight": 10},
        (0, 2): {"weight": 2},
        (1, 3): {"weight": 2},
    }
    assert sorted(k_edge_augmentation(G, 2, avail=avail_default)) == [(0, 2), (1, 3)]

    G_disc = nx.Graph([(0, 1), (2, 3)])
    avail_k1 = {(0, 2): {"cost": 5}, (1, 3): {"cost": 1}}
    assert list(k_edge_augmentation(G_disc, 1, avail=avail_k1, weight="cost")) == [
        (1, 3)
    ]

    # Partial and k=3 paths with dict-of-dicts avail
    G_part = nx.path_graph([1, 2, 3, 4])
    G_part.add_node(5)
    avail_part = {(1, 4): {"cost": 1}, (1, 5): {"cost": 1}}
    assert sorted(
        k_edge_augmentation(G_part, 2, avail=avail_part, weight="cost", partial=True)
    ) == [(1, 4), (1, 5)]


def test_avail_numpy_scalar_weights():
    np = pytest.importorskip("numpy")

    G = nx.path_graph(4)
    for scalar in (np.float64, np.float32, np.float16, np.int64, np.uint8, np.int8):
        avail_tuples = [
            (0, 3, scalar(10)),
            (0, 2, scalar(3)),
            (1, 3, scalar(3)),
        ]
        assert sorted(k_edge_augmentation(G, 2, avail=avail_tuples)) == [
            (0, 2),
            (1, 3),
        ]
        avail_dict = {
            (0, 3): {"cost": scalar(10)},
            (0, 2): {"cost": scalar(3)},
            (1, 3): {"cost": scalar(3)},
        }
        assert sorted(k_edge_augmentation(G, 2, avail=avail_dict, weight="cost")) == [
            (0, 2),
            (1, 3),
        ]

    # Narrow unsigned/signed edge weights unwrap cleanly (no negation overflow)
    avail_u8 = [(0, 3, np.uint8(250)), (0, 2, np.uint8(200)), (1, 3, np.uint8(200))]
    avail_uv, avail_w = _unpack_available_edges(avail_u8, G=G)
    assert avail_uv == [(0, 3), (0, 2), (1, 3)]
    assert avail_w == [250, 200, 200]
    assert all(type(w) is int for w in avail_w)
    assert sorted(k_edge_augmentation(G, 2, avail=avail_u8)) == [(0, 3)]

    for nan_val in (np.nan, np.float32("nan"), np.float16("nan")):
        with pytest.raises(ValueError, match="NaN"):
            _unpack_available_edges([(0, 2, nan_val)], G=G)
        with pytest.raises(ValueError, match="NaN"):
            list(k_edge_augmentation(G, 2, avail=[(0, 2, nan_val)]))
        with pytest.raises(ValueError, match="NaN"):
            _unpack_available_edges({(0, 2): {"w": nan_val}}, weight="w", G=G)


def test_invalid_k_nan_and_decimal():
    import decimal

    from networkx.algorithms.connectivity.edge_augmentation import (
        partial_k_edge_augmentation,
    )

    G = nx.complete_graph(4)
    avail = [(0, 3, 1)]
    bad_ks = (
        float("nan"),
        Decimal("NaN"),
        Decimal("sNaN"),
        0,
        -1,
        0.5,
        float("-inf"),
        Decimal("0"),
        Decimal("-1"),
        Decimal("0.5"),
        Decimal("-Infinity"),
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        for k in bad_ks:
            with pytest.raises(ValueError):
                is_k_edge_connected(G, k)
            with pytest.raises(ValueError):
                is_locally_k_edge_connected(G, 0, 1, k)
            with pytest.raises(ValueError):
                list(k_edge_augmentation(G, k))
            with pytest.raises(ValueError):
                list(k_edge_augmentation(G, k, partial=True))
            with pytest.raises(ValueError):
                list(partial_k_edge_augmentation(G, k, avail=avail))
            with pytest.raises(ValueError):
                list(greedy_k_edge_augmentation(G, k))

        # Valid Decimal k values work cleanly under FloatOperation trap.
        assert is_k_edge_connected(G, Decimal("3"))
        assert not is_k_edge_connected(G, Decimal("4"))
        assert not is_k_edge_connected(G, Decimal("Infinity"))
        assert is_locally_k_edge_connected(G, 0, 1, Decimal("3"))
        assert not is_locally_k_edge_connected(G, 0, 1, Decimal("Infinity"))
        P = nx.path_graph(4)
        assert sorted(k_edge_augmentation(P, Decimal("2"))) == [(0, 3)]


def test_invalid_k_numpy_nan():
    np = pytest.importorskip("numpy")
    from networkx.algorithms.connectivity.edge_augmentation import (
        partial_k_edge_augmentation,
    )

    G = nx.complete_graph(4)
    for k in (np.float16("nan"), np.float32("nan"), np.float64("nan")):
        with pytest.raises(ValueError):
            is_k_edge_connected(G, k)
        with pytest.raises(ValueError):
            is_locally_k_edge_connected(G, 0, 1, k)
        with pytest.raises(ValueError):
            list(k_edge_augmentation(G, k))
        with pytest.raises(ValueError):
            list(k_edge_augmentation(G, k, partial=True))
        with pytest.raises(ValueError):
            list(partial_k_edge_augmentation(G, k, avail=[(0, 3, 1)]))
        with pytest.raises(ValueError):
            list(greedy_k_edge_augmentation(G, k))


def test_partial_k_edge_augmentation_existing_generator_attr_and_graph_types():
    from networkx.algorithms.connectivity.edge_augmentation import (
        partial_k_edge_augmentation,
    )

    # Directed and multigraph inputs must raise NetworkXNotImplemented
    for bad_graph in (nx.DiGraph(), nx.MultiGraph(), nx.MultiDiGraph()):
        with pytest.raises(nx.NetworkXNotImplemented):
            partial_k_edge_augmentation(bad_graph, k=2, avail=[])

    # Existing "generator" and "weight" edge attributes on G must not collide
    G = nx.path_graph([1, 2, 3, 4, 5])
    G.add_node(6)
    G[1][2]["generator"] = "not-an-edge"
    G[2][3]["generator"] = (2, 3)
    G[2][3]["weight"] = 999
    G[4][5]["generator"] = (4, 5)
    G[4][5]["weight"] = 0

    avail = [(1, 4, 1), (1, 3, 2), (2, 4, 2), (1, 6, 1)]
    aug = list(partial_k_edge_augmentation(G, k=2, avail=avail))
    aug_norm = {frozenset(e) for e in aug}
    assert aug_norm == {frozenset((1, 4)), frozenset((1, 6))}
    assert all(not G.has_edge(u, v) for u, v in aug)

    # Also via k_edge_augmentation(..., partial=True)
    aug_via_k = list(k_edge_augmentation(G, k=2, avail=avail, partial=True))
    assert {frozenset(e) for e in aug_via_k} == {frozenset((1, 4)), frozenset((1, 6))}


def test_k_edge_augmentation_iterator_avail():
    G = nx.path_graph([1, 2, 3, 4])
    G.add_node(5)
    avail_list = [(1, 5, 11), (2, 5, 10), (4, 3, 1), (4, 5, 51)]

    # k=1, k=2, k=3 with generator avail
    assert sorted(k_edge_augmentation(G, k=1, avail=(e for e in avail_list))) == [
        (2, 5)
    ]
    assert sorted(k_edge_augmentation(G, k=2, avail=(e for e in avail_list))) == [
        (1, 5),
        (2, 5),
        (4, 5),
    ]
    assert sorted(weighted_bridge_augmentation(G, avail=(e for e in avail_list))) == [
        (1, 5),
        (2, 5),
        (4, 5),
    ]

    # Connected G with generator avail in weighted_bridge_augmentation
    P4 = nx.path_graph([1, 2, 3, 4])
    avail_conn = [(1, 4, 1000), (1, 3, 1), (2, 4, 1)]
    assert sorted(k_edge_augmentation(P4, k=2, avail=(e for e in avail_conn))) == [
        (1, 3),
        (2, 4),
    ]
    assert sorted(weighted_bridge_augmentation(P4, avail=(e for e in avail_conn))) == [
        (1, 3),
        (2, 4),
    ]

    # Infeasible with partial=True must still yield partial augmentation from iterator
    avail_infeas = [(1, 4, 1), (1, 5, 1)]
    assert sorted(
        k_edge_augmentation(G, k=2, avail=(e for e in avail_infeas), partial=True)
    ) == [(1, 4), (1, 5)]

    # k=3 with generator avail
    C4 = nx.cycle_graph(4)
    aug_k3 = list(
        k_edge_augmentation(C4, k=3, avail=(e for e in [(0, 2, 1), (1, 3, 1)]))
    )
    assert sorted(aug_k3) == [(0, 2), (1, 3)]

    # Empty generator avail
    K4 = nx.complete_graph(4)
    assert list(k_edge_augmentation(K4, k=2, avail=(e for e in []))) == []
    with pytest.raises(nx.NetworkXUnfeasible):
        list(k_edge_augmentation(P4, k=2, avail=(e for e in [])))
    with pytest.raises(nx.NetworkXUnfeasible):
        list(weighted_bridge_augmentation(P4, avail=(e for e in [])))


def test_k_edge_augmentation_mixed_decimal_float_and_huge_int_weights():
    import decimal

    P = nx.path_graph(4)
    G_disc = nx.path_graph([1, 2, 3, 4])
    G_disc.add_node(5)

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # k=2 connected: mixed Decimal + float triggering Edmonds cycle contraction
        avail_dec_f = [(0, 3, Decimal("10.0")), (0, 2, Decimal("1.5")), (1, 3, 2.0)]
        aug = sorted(k_edge_augmentation(P, k=2, avail=avail_dec_f))
        assert aug == [(0, 2), (1, 3)]

        # k=2 with competing LCA edges having mixed Decimal + float weights
        G_star = nx.Graph([(0, 1), (1, 2), (1, 3), (1, 4)])
        avail_star = [
            (0, 4, Decimal("1.0")),
            (2, 3, 1.0),
            (2, 4, Decimal("100.0")),
        ]
        aug_star = list(k_edge_augmentation(G_star, k=2, avail=avail_star))
        H_star = G_star.copy()
        H_star.add_edges_from(aug_star)
        assert is_k_edge_connected(H_star, 2)
        assert {frozenset(e) for e in aug_star} == {
            frozenset((0, 4)),
            frozenset((2, 3)),
        }

        # k=2 disconnected + k=1 + partial + k=3 with mixed Decimal + float
        avail_disc = [
            (1, 5, Decimal("11")),
            (2, 5, 10.0),
            (4, 3, Decimal("1")),
            (4, 5, 51.0),
        ]
        assert sorted(k_edge_augmentation(G_disc, k=1, avail=avail_disc)) == [(2, 5)]
        assert sorted(k_edge_augmentation(G_disc, k=2, avail=avail_disc)) == [
            (1, 5),
            (2, 5),
            (4, 5),
        ]

        # Partial with duplicate reversed mixed Decimal + float edges
        avail_part = [
            (1, 4, Decimal("1.5")),
            (4, 1, 100.0),
            (1, 5, 2.0),
        ]
        assert sorted(
            k_edge_augmentation(G_disc, k=2, avail=avail_part, partial=True)
        ) == [(1, 4), (1, 5)]

        # Extreme Decimal("1e5000") + float in k=2
        avail_huge_dec = [
            (0, 3, Decimal("1e5000")),
            (0, 2, Decimal("1.5")),
            (1, 3, 2.0),
        ]
        assert sorted(k_edge_augmentation(P, k=2, avail=avail_huge_dec)) == [
            (0, 2),
            (1, 3),
        ]

        # k=3 greedy with mixed Decimal + float
        C4 = nx.cycle_graph(4)
        assert sorted(
            k_edge_augmentation(C4, k=3, avail=[(0, 2, Decimal("1.5")), (1, 3, 2.0)])
        ) == [(0, 2), (1, 3)]

        # Direct _lightest_meta_edges with mixed Decimal + float under trap
        mapping = {0: 0, 1: 0, 2: 1, 3: 1}
        meta = list(
            _lightest_meta_edges(
                mapping, avail_uv=[(0, 2), (1, 3)], avail_w=[Decimal("2.5"), 1.5]
            )
        )
        assert meta == [MetaEdge((0, 1), (1, 3), 1.5)]

    # Mixed 10**400 + float in k=2
    avail_big_f = [
        (0, 3, 10**400),
        (0, 2, 10**400),
        (1, 3, 2.0),
    ]
    assert sorted(k_edge_augmentation(P, k=2, avail=avail_big_f)) == [(0, 3)]

    avail_big_f2 = [
        (0, 3, 2 * 10**400),
        (0, 2, 10**400),
        (1, 3, 2.0),
    ]
    assert sorted(k_edge_augmentation(P, k=2, avail=avail_big_f2)) == [(0, 2), (1, 3)]
