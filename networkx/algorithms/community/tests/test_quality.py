"""Unit tests for the :mod:`networkx.algorithms.community.quality`
module.

"""

from decimal import Decimal
from typing import NamedTuple

import pytest

import networkx as nx
from networkx import barbell_graph
from networkx.algorithms.community import (
    constant_potts_model,
    map_equation,
    modularity,
    overlapping_modularity,
    partition_quality,
)
from networkx.algorithms.community.quality import (
    _quality_delta_cpm_directed,
    _quality_delta_cpm_undirected,
    inter_community_edges,
)


class TestPerformance:
    """Unit tests for the :func:`performance` function."""

    def test_bad_partition(self):
        """Tests that a poor partition has a low performance measure."""
        G = barbell_graph(3, 0)
        partition = [{0, 1, 4}, {2, 3, 5}]
        assert 8 / 15 == pytest.approx(partition_quality(G, partition)[1], abs=1e-7)

    def test_good_partition(self):
        """Tests that a good partition has a high performance measure."""
        G = barbell_graph(3, 0)
        partition = [{0, 1, 2}, {3, 4, 5}]
        assert 14 / 15 == pytest.approx(partition_quality(G, partition)[1], abs=1e-7)


class TestCoverage:
    """Unit tests for the :func:`coverage` function."""

    def test_bad_partition(self):
        """Tests that a poor partition has a low coverage measure."""
        G = barbell_graph(3, 0)
        partition = [{0, 1, 4}, {2, 3, 5}]
        assert 3 / 7 == pytest.approx(partition_quality(G, partition)[0], abs=1e-7)

    def test_good_partition(self):
        """Tests that a good partition has a high coverage measure."""
        G = barbell_graph(3, 0)
        partition = [{0, 1, 2}, {3, 4, 5}]
        assert 6 / 7 == pytest.approx(partition_quality(G, partition)[0], abs=1e-7)


def test_modularity():
    G = nx.barbell_graph(3, 0)
    C = [{0, 1, 4}, {2, 3, 5}]
    assert (-16 / (14**2)) == pytest.approx(modularity(G, C), abs=1e-7)
    C = [{0, 1, 2}, {3, 4, 5}]
    assert (35 * 2) / (14**2) == pytest.approx(modularity(G, C), abs=1e-7)

    n = 1000
    G = nx.erdos_renyi_graph(n, 0.09, seed=42, directed=True)
    C = [set(range(n // 2)), set(range(n // 2, n))]
    assert 0.00017154251389292754 == pytest.approx(modularity(G, C), abs=1e-7)

    G = nx.margulis_gabber_galil_graph(10)
    mid_value = G.number_of_nodes() // 2
    nodes = list(G.nodes)
    C = [set(nodes[:mid_value]), set(nodes[mid_value:])]
    assert 0.13 == pytest.approx(modularity(G, C), abs=1e-7)

    G = nx.DiGraph()
    G.add_edges_from([(2, 1), (2, 3), (3, 4)])
    C = [{1, 2}, {3, 4}]
    assert 2 / 9 == pytest.approx(modularity(G, C), abs=1e-7)


def _validate_quality_delta(G, u, A, B, quality_func, delta_func, resolution):
    all_nodes = set(G.nodes)
    C = all_nodes - (A.union(B))
    if C:
        P = [A, B, C]
    else:
        P = [A, B]

    A_prime = A - {u}
    B_prime = B.union({u})

    if C:
        P_prime = [A_prime, B_prime, C]
    else:
        P_prime = [A_prime, B_prime]

    Q_before = quality_func(G, P, resolution)
    Q_after = quality_func(G, P_prime, resolution)
    Q_delta = Q_after - Q_before

    Q_fast_delta_rem = delta_func(G, {u}, A, resolution)
    Q_fast_delta_add = delta_func(G, {u}, B, resolution)
    Q_fast_delta = Q_fast_delta_add - Q_fast_delta_rem

    return (Q_delta - Q_fast_delta) < 0.000000001


def test_cpm_delta_undirected():
    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4}, {5}]
    nx.set_node_attributes(G, 1, "node_weight")
    nx.set_edge_attributes(G, 1, "weight")
    r = 0.5

    u = 0
    A = partition[0]
    B = partition[1]

    assert _validate_quality_delta(
        G, u, A, B, constant_potts_model, _quality_delta_cpm_undirected, r
    )


def test_cpm_delta_directed():
    G = nx.barbell_graph(3, 0)
    G = nx.to_directed(G)

    partition = [{0, 1, 2}, {3, 4, 5}]
    nx.set_node_attributes(G, 1, "node_weight")
    nx.set_edge_attributes(G, 1, "weight")
    r = 0.5

    u = 0
    A = partition[0]
    B = partition[1]
    r = 0.5

    assert _validate_quality_delta(
        G, u, A, B, constant_potts_model, _quality_delta_cpm_directed, r
    )


def test_cpm_delta_undirected_weights():
    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    G.nodes[0]["node_weight"] = 1
    G.nodes[1]["node_weight"] = 2
    G.nodes[2]["node_weight"] = 3
    G.nodes[3]["node_weight"] = 4
    G.nodes[4]["node_weight"] = 5
    G.nodes[5]["node_weight"] = 6

    # the add and remove functions should cancel terms which come from
    # self-loops and hence we add some weighted self-loops
    for i in range(6):
        G.add_edge(i, i)
        G.edges[(i, i)]["weight"] = i + 2

    G.edges[(0, 1)]["weight"] = 1
    G.edges[(0, 2)]["weight"] = 2
    G.edges[(1, 2)]["weight"] = 3
    G.edges[(2, 3)]["weight"] = 4
    G.edges[(3, 4)]["weight"] = 5
    G.edges[(3, 5)]["weight"] = 6
    G.edges[(4, 5)]["weight"] = 7

    u = 0
    A = partition[0]
    B = partition[1]
    r = 0.5

    assert _validate_quality_delta(
        G, u, A, B, constant_potts_model, _quality_delta_cpm_undirected, r
    )


def test_cpm_delta_directed_weights():
    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    G.nodes[0]["node_weight"] = 1
    G.nodes[1]["node_weight"] = 2
    G.nodes[2]["node_weight"] = 3
    G.nodes[3]["node_weight"] = 4
    G.nodes[4]["node_weight"] = 5
    G.nodes[5]["node_weight"] = 6

    # the add and remove functions should cancel terms which come from
    # self-loops and hence we add some weighted self-loops
    for i in range(6):
        G.add_edge(i, i)
        G.edges[(i, i)]["weight"] = i + 2

    G = nx.to_directed(G)

    G.edges[(0, 1)]["weight"] = 1
    G.edges[(0, 2)]["weight"] = 2
    G.edges[(1, 2)]["weight"] = 3
    G.edges[(2, 3)]["weight"] = 4
    G.edges[(3, 4)]["weight"] = 5
    G.edges[(3, 5)]["weight"] = 6
    G.edges[(4, 5)]["weight"] = 7

    G.edges[(1, 0)]["weight"] = 1
    G.edges[(2, 0)]["weight"] = 2
    G.edges[(2, 1)]["weight"] = 3
    G.edges[(3, 2)]["weight"] = 4
    G.edges[(4, 3)]["weight"] = 5
    G.edges[(5, 3)]["weight"] = 6
    G.edges[(5, 4)]["weight"] = 7

    u = 0
    A = partition[0]
    B = partition[1]
    r = 0.5

    assert _validate_quality_delta(
        G, u, A, B, constant_potts_model, _quality_delta_cpm_directed, r
    )


def test_cpm_undirected():
    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    gamma = 0.1
    cpm = constant_potts_model(
        G, partition, weight="weight", node_weight="node_weight", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert 3 - (gamma * 3**2) / 2 + 3 - (gamma * 3**2) / 2 == cpm

    partition = [{0, 1, 2}, {3, 4, 5}]
    gamma = 1
    cpm = constant_potts_model(
        G, partition, weight="weight", node_weight="node_weight", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert 3 - (gamma * 3**2) / 2 + 3 - (gamma * 3**2) / 2 == cpm

    partition = [{i} for i in G]
    gamma = 1
    cpm = constant_potts_model(
        G, partition, weight="weight", node_weight="node_weight", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert -6 * gamma / 2 == cpm

    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    G.nodes[0]["foo"] = 2
    G.nodes[1]["foo"] = 3
    G.nodes[2]["foo"] = 4
    G.nodes[3]["foo"] = 2
    G.nodes[4]["foo"] = 8
    G.nodes[5]["foo"] = 10

    G.edges[(0, 1)]["bar"] = 1
    G.edges[(0, 2)]["bar"] = 2
    G.edges[(1, 2)]["bar"] = 3
    G.edges[(2, 3)]["bar"] = 4
    G.edges[(3, 4)]["bar"] = 3
    G.edges[(3, 5)]["bar"] = 2
    G.edges[(4, 5)]["bar"] = 1

    gamma = 1
    cpm = constant_potts_model(
        G, partition, weight="weight", node_weight="node_weight", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert 3 - (gamma * 3**2) / 2 + 3 - (gamma * 3**2) / 2 == cpm
    cpm = constant_potts_model(
        G, partition, weight="bar", node_weight="foo", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert 6 - (gamma * 9**2) / 2 + 6 - (gamma * 20**2) / 2 == cpm

    gamma = 0.2
    cpm = constant_potts_model(
        G, partition, weight="weight", node_weight="node_weight", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert 3 - (gamma * 3**2) / 2 + 3 - (gamma * 3**2) / 2 - cpm < 0.000000000001

    cpm = constant_potts_model(
        G, partition, weight="bar", node_weight="foo", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert 6 - (gamma * 9**2) / 2 + 6 - (gamma * 20**2) / 2 == cpm

    G = nx.barbell_graph(3, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    G.nodes[0]["node_weight"] = 2
    G.nodes[1]["node_weight"] = 3
    G.nodes[2]["node_weight"] = 4
    G.nodes[3]["node_weight"] = 2
    G.nodes[4]["node_weight"] = 8
    G.nodes[5]["node_weight"] = 10

    G.edges[(0, 1)]["weight"] = 1
    G.edges[(0, 2)]["weight"] = 2
    G.edges[(1, 2)]["weight"] = 3
    G.edges[(2, 3)]["weight"] = 4
    G.edges[(3, 4)]["weight"] = 3
    G.edges[(3, 5)]["weight"] = 2
    G.edges[(4, 5)]["weight"] = 1

    cpm = constant_potts_model(
        G, partition, weight="weight", node_weight="node_weight", resolution=gamma
    )
    # compare cpm against the value computed by hand using the
    # formula stated in the definition of constant_potts_model
    assert 6 - (gamma * 9**2) / 2 + 6 - (gamma * 20**2) / 2 == cpm


def test_modularity_resolution():
    G = nx.barbell_graph(3, 0)
    C = [{0, 1, 4}, {2, 3, 5}]
    assert modularity(G, C) == pytest.approx(3 / 7 - 100 / 14**2)
    gamma = 2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx(3 / 7 - gamma * 100 / 14**2)
    gamma = 0.2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx(3 / 7 - gamma * 100 / 14**2)

    C = [{0, 1, 2}, {3, 4, 5}]
    assert modularity(G, C) == pytest.approx(6 / 7 - 98 / 14**2)
    gamma = 2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx(6 / 7 - gamma * 98 / 14**2)
    gamma = 0.2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx(6 / 7 - gamma * 98 / 14**2)

    G = nx.barbell_graph(5, 3)
    C = [frozenset(range(5)), frozenset(range(8, 13)), frozenset(range(5, 8))]
    gamma = 1
    result = modularity(G, C, resolution=gamma)
    # This C is maximal for gamma=1:  modularity = 0.518229
    assert result == pytest.approx((22 / 24) - gamma * (918 / (48**2)))
    gamma = 2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx((22 / 24) - gamma * (918 / (48**2)))
    gamma = 0.2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx((22 / 24) - gamma * (918 / (48**2)))

    C = [{0, 1, 2, 3}, {9, 10, 11, 12}, {5, 6, 7}, {4}, {8}]
    gamma = 1
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx((14 / 24) - gamma * (598 / (48**2)))
    gamma = 2.5
    result = modularity(G, C, resolution=gamma)
    # This C is maximal for gamma=2.5:  modularity = -0.06553819
    assert result == pytest.approx((14 / 24) - gamma * (598 / (48**2)))
    gamma = 0.2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx((14 / 24) - gamma * (598 / (48**2)))

    C = [frozenset(range(8)), frozenset(range(8, 13))]
    gamma = 1
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx((23 / 24) - gamma * (1170 / (48**2)))
    gamma = 2
    result = modularity(G, C, resolution=gamma)
    assert result == pytest.approx((23 / 24) - gamma * (1170 / (48**2)))
    gamma = 0.3
    result = modularity(G, C, resolution=gamma)
    # This C is maximal for gamma=0.3:  modularity = 0.805990
    assert result == pytest.approx((23 / 24) - gamma * (1170 / (48**2)))


class TestOverlappingModularity:
    """Tests for :func:`overlapping_modularity` (Shen et al.'s EQ)."""

    def test_equivalence_with_modularity_on_partition(self):
        # When the cover is actually a partition, EQ must equal Q.
        G = nx.barbell_graph(3, 0)
        partition = [{0, 1, 2}, {3, 4, 5}]
        assert overlapping_modularity(G, partition) == pytest.approx(
            modularity(G, partition)
        )

    def test_equivalence_on_karate_club(self):
        G = nx.karate_club_graph()
        partition = list(nx.community.label_propagation_communities(G))
        assert overlapping_modularity(G, partition) == pytest.approx(
            modularity(G, partition)
        )

    def test_triangle_two_overlapping_communities(self):
        # Triangle (0,1,2), cover [{0,1}, {1,2}]. Hand-calculated EQ = -1/6.
        G = nx.cycle_graph(3)
        cover = [{0, 1}, {1, 2}]
        assert overlapping_modularity(G, cover) == pytest.approx(-1 / 6)

    def test_triangle_all_pairs_cover(self):
        # Triangle, cover [{0,1}, {1,2}, {0,2}]. Hand-calculated EQ = -1/12.
        G = nx.cycle_graph(3)
        cover = [{0, 1}, {1, 2}, {0, 2}]
        assert overlapping_modularity(G, cover) == pytest.approx(-1 / 12)

    def test_single_community_is_zero(self):
        # Shen page 4: EQ = 0 when all nodes are in a single community.
        G = nx.karate_club_graph()
        assert overlapping_modularity(G, [set(G)]) == pytest.approx(0.0)

    def test_resolution_monotonicity(self):
        # For a fixed cover, higher resolution -> lower EQ
        # (the null-model term grows with gamma).
        G = nx.barbell_graph(3, 0)
        cover = [{0, 1, 2}, {3, 4, 5}]
        eq_low = overlapping_modularity(G, cover, resolution=0.5)
        eq_one = overlapping_modularity(G, cover, resolution=1)
        eq_high = overlapping_modularity(G, cover, resolution=2)
        assert eq_low > eq_one > eq_high

    def test_kclique_communities_integration(self):
        # Output of k_clique_communities should feed directly to
        # overlapping_modularity without raising.
        G = nx.complete_graph(5)
        H = nx.relabel_nodes(nx.complete_graph(5), {i: i + 3 for i in range(5)})
        G.add_edges_from(H.edges())
        cover = list(nx.community.k_clique_communities(G, 4))
        # All nodes should be covered (each appears in some maximal clique
        # community), so this should not raise.
        eq = overlapping_modularity(G, cover)
        assert isinstance(eq, float)

    def test_invalid_cover_raises(self):
        G = nx.path_graph(4)
        with pytest.raises(nx.NetworkXError):
            overlapping_modularity(G, [{0, 1}])  # nodes 2, 3 uncovered

    def test_directed_not_implemented(self):
        G = nx.DiGraph([(0, 1), (1, 2)])
        with pytest.raises(nx.NetworkXNotImplemented):
            overlapping_modularity(G, [{0, 1, 2}])

    def test_empty_graph(self):
        assert overlapping_modularity(nx.Graph(), []) == 0.0

    def test_weighted_reduces_to_unweighted_when_uniform(self):
        # When all edge weights are 1, the weighted result matches the
        # unweighted-default result.
        G = nx.cycle_graph(4)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        cover = [{0, 1, 2}, {2, 3, 0}]
        assert overlapping_modularity(G, cover) == pytest.approx(
            overlapping_modularity(G, cover, weight=None)
        )

    def test_weight_none_ignores_edge_weights(self):
        # weight=None must treat the graph as unweighted regardless of
        # actual edge weights.
        G = nx.cycle_graph(4)
        for u, v in G.edges():
            G[u][v]["weight"] = 99.0
        Gp = nx.cycle_graph(4)  # no weights
        cover = [{0, 1, 2}, {2, 3, 0}]
        assert overlapping_modularity(G, cover, weight=None) == pytest.approx(
            overlapping_modularity(Gp, cover, weight=None)
        )

    def test_resolution_partition_matches_modularity(self):
        # On a partition input, EQ(gamma) must equal Q(gamma) for any gamma.
        G = nx.barbell_graph(3, 0)
        partition = [{0, 1, 2}, {3, 4, 5}]
        for gamma in (0.3, 1.0, 2.5):
            assert overlapping_modularity(
                G, partition, resolution=gamma
            ) == pytest.approx(modularity(G, partition, resolution=gamma))

    def test_weighted_triangle_hand_calc(self):
        # Triangle with non-uniform edge weights:
        #   (0,1)=2, (1,2)=3, (0,2)=1
        # Weighted degrees: k_0=3, k_1=5, k_2=4; 2m=12.
        # Cover [{0,1}, {1,2}]; O_0=1, O_1=2, O_2=1.
        # Community {0,1}: L_tilde=2/(1*2)=1, k_tilde=3+5/2=5.5
        #   contribution = 2*1/12 - (5.5/12)**2 = -25/576
        # Community {1,2}: L_tilde=3/(2*1)=1.5, k_tilde=5/2+4=6.5
        #   contribution = 2*1.5/12 - (6.5/12)**2 = -25/576
        # EQ = -50/576 = -25/288.
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 2), (1, 2, 3), (0, 2, 1)])
        cover = [{0, 1}, {1, 2}]
        assert overlapping_modularity(G, cover) == pytest.approx(-25 / 288)

    def test_multigraph(self):
        # Round-tripping a simple graph through MultiGraph gives the same
        # EQ; adding a parallel edge then changes the value, confirming
        # parallel edges contribute to both the null-model and the
        # overlap-discounted edge sums.
        G = nx.barbell_graph(3, 0)
        H = nx.MultiGraph(G)
        cover = [{0, 1, 2, 3}, {2, 3, 4, 5}]  # bridge nodes 2, 3 overlap

        assert overlapping_modularity(H, cover) == pytest.approx(
            overlapping_modularity(G, cover)
        )

        H.add_edge(0, 1)  # parallel edge in H, no equivalent in G
        assert overlapping_modularity(H, cover) != pytest.approx(
            overlapping_modularity(G, cover)
        )


def test_inter_community_edges_with_digraphs():
    G = nx.complete_graph(2, create_using=nx.DiGraph())
    partition = [{0}, {1}]
    assert inter_community_edges(G, partition) == 2

    G = nx.complete_graph(10, create_using=nx.DiGraph())
    partition = [{0}, {1, 2}, {3, 4, 5}, {6, 7, 8, 9}]
    assert inter_community_edges(G, partition) == 70

    G = nx.cycle_graph(4, create_using=nx.DiGraph())
    partition = [{0, 1}, {2, 3}]
    assert inter_community_edges(G, partition) == 2


def test_map_equation_single_module_equals_visit_rate_entropy():
    """With every node in one module, the two-level map equation reduces to
    the entropy of the node visit rates. For the undirected path 0-1-2 the
    (weighted) degrees are 1, 2, 1 so the stationary visit rates are
    1/4, 1/2, 1/4, giving H = -(2*0.25*log2(0.25) + 0.5*log2(0.5)) = 1.5 bits.
    """
    G = nx.path_graph(3)  # edges (0,1), (1,2)
    codelength = map_equation(G, [{0, 1, 2}])
    assert codelength == pytest.approx(1.5)


def test_map_equation_two_triangles_hand_calculated():
    """The smallest clean two-module example: two triangles joined by a single
    edge. With one triangle per module the walker crosses between modules only
    on the bridge, so the index codebook is used at rate
    q = 2/14 = 1/7 with two equally likely symbols: index term (1/7) * 1 bit.
    Each module codebook is used at rate 4/7 (visit rate 1/2 plus exit rate
    1/14) with symbol frequencies 1/8 (exit), 1/4, 1/4, 3/8:
    L = 1/7 + 2 * (4/7) * H(1/8, 1/4, 1/4, 3/8) = 2.320730 bits."""
    G = nx.barbell_graph(3, 0)  # two triangles joined by one edge
    partition = [{0, 1, 2}, {3, 4, 5}]
    assert map_equation(G, partition) == pytest.approx(2.320730, abs=1e-5)


def test_map_equation_not_a_partition():
    """`communities` must partition the nodes. An uncovered node, an
    overlapping node and a node listed twice within one community all raise,
    matching what modularity rejects for the same input."""
    G = nx.barbell_graph(3, 0)
    missing_node = [{0, 1, 2}, {3, 4}]
    overlapping = [{0, 1, 2, 3}, {3, 4, 5}]
    duplicated = [[0, 0, 1, 2], [3, 4, 5]]
    for communities in (missing_node, overlapping, duplicated):
        with pytest.raises(nx.NetworkXError, match="not a valid partition"):
            map_equation(G, communities)
        with pytest.raises(nx.NetworkXError, match="not a valid partition"):
            modularity(G, communities)


def test_map_equation_undirected_self_loop_known_value():
    """A self-loop is one transition that keeps the walker in place, so it
    counts once toward the visit rate (Infomap's undirected normalization
    ``2*sum_w - sum_self``). For the 4-cycle 0-1-2-3-0 with a weight-3 self-loop
    on node 0, the visit rates are 5/11, 2/11, 2/11, 2/11, so in a single module
    the codelength is their entropy. Value validated against the C++ reference.
    """
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 0, 3)])
    assert map_equation(G, [{0, 1, 2, 3}]) == pytest.approx(1.858555, abs=1e-5)


def test_map_equation_directed_without_flow_is_zero():
    """A directed graph whose links carry no weight has no recorded flow, so
    there is nothing to code and the codelength is 0. Uniform visit rates would
    give log2(n) instead. Value validated against the C++ reference, which
    reports 0 both with no links at all and with a single zero-weight link.
    """
    G = nx.DiGraph()
    G.add_nodes_from([0, 1])
    assert map_equation(G, [set(G)]) == 0.0

    G.add_edge(0, 1, weight=0.0)
    assert map_equation(G, [set(G)]) == 0.0


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_map_equation_rejects_invalid_teleportation_probability(bad):
    G = nx.DiGraph([(0, 1), (1, 0)])
    with pytest.raises(ValueError, match="teleportation_probability"):
        map_equation(G, [set(G)], teleportation_probability=bad)


# --- Ground-truth codelengths -------------------------------------------------
#
# Each case records a graph, a partition, and the codelength the reference C++
# Infomap reports for it. networkx is checked against the recorded number, so
# these tests run whether or not the `infomap` package is installed and do not
# move when it changes. A second, skippable test re-derives the same numbers
# from the C++ implementation, which is what catches drift between the two.


class _MapEquationCase(NamedTuple):
    id: str
    build: object  # () -> graph
    communities: list
    codelength: float
    weight: str | None = "weight"
    teleportation_probability: float = 0.15
    directed: bool = False
    num_trials: int = 1


def _directed_cycles():
    return nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3), (0, 4)])


def _undirected_self_loops():
    G = nx.Graph()
    G.add_weighted_edges_from(
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1), (4, 5, 1), (5, 3, 1), (2, 3, 1)]
        + [(0, 0, 2), (4, 4, 3)]
    )
    return G


_MAP_EQUATION_CASES = [
    _MapEquationCase(
        "karate",
        nx.karate_club_graph,
        [
            {0, 1, 2, 3, 7, 11, 12, 13, 17, 19, 21},
            {4, 5, 6, 10, 16},
            {8, 9, 14, 15, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33},
        ],
        4.087423158819623,
    ),
    _MapEquationCase(
        "directed-cycles",
        _directed_cycles,
        [{0, 1, 2}, {3, 4, 5}],
        1.77289125575288,
        directed=True,
    ),
    _MapEquationCase(
        "directed-dangling",
        lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (0, 4)]),
        [{0, 1, 2}, {3, 4}],
        1.9850494902284956,
        directed=True,
    ),
    _MapEquationCase(
        # A growing DAG: enter and exit flow differ per module, which is what
        # exercises the directed index term.
        "gnc-dag",
        lambda: nx.gnc_graph(40, seed=3),
        [
            {0, 1, 3, 4, 6, 10, 13, 20, 23, 32},
            {2, 26},
            {5, 27, 36, 38},
            {7, 9, 15, 16, 19, 21, 24, 25, 28, 31, 35, 37, 39},
            {8, 11, 14},
            {12, 17, 22, 33},
            {18, 29},
            {30, 34},
        ],
        2.3493511266833416,
        weight=None,
        directed=True,
        num_trials=50,
    ),
    _MapEquationCase(
        "directed-teleportation-0.5",
        _directed_cycles,
        [{0, 1, 2}, {3, 4, 5}],
        2.008314883625276,
        teleportation_probability=0.5,
        directed=True,
    ),
    _MapEquationCase(
        "undirected-self-loops",
        _undirected_self_loops,
        [{0, 1, 2}, {3, 4, 5}],
        2.1133480671115863,
    ),
    _MapEquationCase(
        "directed-self-loops",
        lambda: nx.DiGraph(
            [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3), (0, 4), (0, 0)]
            + [(4, 4)]
        ),
        [{0, 1, 2}, {3, 4, 5}],
        1.6879974334326313,
        weight=None,
        directed=True,
    ),
]


def _cpp_codelength(case):
    """Codelength the reference C++ Infomap reports for `case`, or skip."""
    infomap = pytest.importorskip("infomap", minversion="2.14")
    G = case.build()
    network = infomap.Network()
    for u, v, wt in G.edges(data=case.weight, default=1):
        network.add_link(u, v, wt)
    return network.run(
        options=infomap.Options(
            two_level=True,
            silent=True,
            seed=42,
            directed=case.directed,
            num_trials=case.num_trials,
            teleportation_probability=case.teleportation_probability,
        )
    ).codelength


@pytest.mark.parametrize("case", _MAP_EQUATION_CASES, ids=lambda c: c.id)
def test_map_equation_matches_ground_truth(case):
    """map_equation reproduces the recorded codelength. Runs with or without
    the `infomap` package, so a break here is a break in networkx."""
    if case.directed:
        pytest.importorskip("scipy")  # directed flow uses nx.pagerank
    codelength = map_equation(
        case.build(),
        case.communities,
        weight=case.weight,
        teleportation_probability=case.teleportation_probability,
    )
    assert codelength == pytest.approx(case.codelength, abs=1e-9)


@pytest.mark.parametrize("case", _MAP_EQUATION_CASES, ids=lambda c: c.id)
def test_map_equation_ground_truth_matches_cpp(case):
    """The recorded codelengths still agree with the reference C++ Infomap.
    Skipped when the `infomap` package is missing, so an unavailable or changed
    upstream stops guarding against drift rather than failing the suite."""
    assert _cpp_codelength(case) == pytest.approx(case.codelength, abs=1e-9)


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e308])
def test_modularity_extreme_weight_scales(scale):
    G = nx.barbell_graph(3, 0)
    for u, v in G.edges():
        G[u][v]["weight"] = scale
    C = [{0, 1, 2}, {3, 4, 5}]
    assert modularity(G, C) == pytest.approx(5 / 14)

    DG = nx.DiGraph([(2, 1), (2, 3), (3, 4)])
    for u, v in DG.edges():
        DG[u][v]["weight"] = scale
    DC = [{1, 2}, {3, 4}]
    assert modularity(DG, DC) == pytest.approx(2 / 9)


def test_modularity_uint8_no_wraparound():
    np = pytest.importorskip("numpy")
    G_u8 = nx.barbell_graph(3, 0)
    G_int = nx.barbell_graph(3, 0)
    for u, v in G_u8.edges():
        w = 1 if {u, v} == {2, 3} else 200
        G_u8[u][v]["weight"] = np.uint8(w)
        G_int[u][v]["weight"] = w
    C = [{0, 1, 2}, {3, 4, 5}]
    assert modularity(G_u8, C) == pytest.approx(modularity(G_int, C))


def test_modularity_float16_no_precision_loss():
    np = pytest.importorskip("numpy")
    G_f16 = nx.barbell_graph(20, 0)
    G_f64 = nx.barbell_graph(20, 0)
    w16 = np.float16(0.1)
    w64 = float(w16)
    for u, v in G_f16.edges():
        G_f16[u][v]["weight"] = w16
        G_f64[u][v]["weight"] = w64
    C_big = [set(range(20)), set(range(20, 40))]
    assert modularity(G_f16, C_big) == pytest.approx(
        modularity(G_f64, C_big), rel=1e-12, abs=1e-12
    )


def test_modularity_decimal_with_float_resolution():
    G_dec = nx.barbell_graph(3, 0)
    G_flt = nx.barbell_graph(3, 0)
    for u, v in G_dec.edges():
        G_dec[u][v]["weight"] = Decimal("2.5")
        G_flt[u][v]["weight"] = 2.5
    C = [{0, 1, 2}, {3, 4, 5}]
    assert modularity(G_dec, C, resolution=0.5) == pytest.approx(
        modularity(G_flt, C, resolution=0.5)
    )


def test_modularity_weight_none_ignores_none_attr():
    G = nx.barbell_graph(3, 0)
    G[0][1][None] = 1e9
    C = [{0, 1, 2}, {3, 4, 5}]
    assert modularity(G, C, weight=None) == pytest.approx(5 / 14)

    DG = nx.DiGraph([(2, 1), (2, 3), (3, 4)])
    DG[2][1][None] = 1e9
    assert modularity(DG, [{1, 2}, {3, 4}], weight=None) == pytest.approx(2 / 9)


def test_overlapping_modularity_narrow_numpy_and_extreme_scales():
    np = pytest.importorskip("numpy")

    G_u8 = nx.barbell_graph(3, 0)
    G_int = nx.barbell_graph(3, 0)
    for u, v in G_u8.edges():
        w = 1 if {u, v} == {2, 3} else 200
        G_u8[u][v]["weight"] = np.uint8(w)
        G_int[u][v]["weight"] = w
    cover = [{0, 1, 2, 3}, {2, 3, 4, 5}]
    assert overlapping_modularity(G_u8, cover) == pytest.approx(
        overlapping_modularity(G_int, cover)
    )

    expected = overlapping_modularity(nx.barbell_graph(3, 0), cover)
    for scale in (1e200, 1e-200, 1e308):
        G_s = nx.barbell_graph(3, 0)
        for u, v in G_s.edges():
            G_s[u][v]["weight"] = scale
        assert overlapping_modularity(G_s, cover) == pytest.approx(expected)


def test_overlapping_modularity_weight_none_ignores_none_attr():
    G = nx.cycle_graph(4)
    G[0][1][None] = 1e9
    cover = [{0, 1, 2}, {2, 3, 0}]
    assert overlapping_modularity(G, cover, weight=None) == pytest.approx(
        overlapping_modularity(nx.cycle_graph(4), cover, weight=None)
    )


def test_overlapping_modularity_duplicate_nodes_in_community():
    G = nx.cycle_graph(3)
    assert overlapping_modularity(G, [[0, 0, 1], [1, 2]]) == pytest.approx(
        overlapping_modularity(G, [{0, 1}, {1, 2}])
    )


def test_constant_potts_model_none_weights_ignore_none_attr():
    G = nx.barbell_graph(3, 0)
    G[0][1][None] = 1e9
    G.nodes[0][None] = 1e9
    partition = [{0, 1, 2}, {3, 4, 5}]
    expected = constant_potts_model(
        nx.barbell_graph(3, 0), partition, weight=None, node_weight=None, resolution=0.5
    )
    assert (
        constant_potts_model(
            G, partition, weight=None, node_weight=None, resolution=0.5
        )
        == expected
    )

    DG = nx.to_directed(nx.barbell_graph(3, 0))
    DG[0][1][None] = 1e9
    DG.nodes[0][None] = 1e9
    expected_d = constant_potts_model(
        nx.to_directed(nx.barbell_graph(3, 0)),
        partition,
        weight=None,
        node_weight=None,
        resolution=0.5,
    )
    assert (
        constant_potts_model(
            DG, partition, weight=None, node_weight=None, resolution=0.5
        )
        == expected_d
    )


def test_map_equation_weight_none_ignores_none_attr():
    G = nx.barbell_graph(3, 0)
    G.add_edge(0, 0)
    G[2][3][None] = 1e9
    G[0][0][None] = 1e9
    G_clean = nx.barbell_graph(3, 0)
    G_clean.add_edge(0, 0)
    partition = [{0, 1, 2}, {3, 4, 5}]
    assert map_equation(G, partition, weight=None) == pytest.approx(
        map_equation(G_clean, partition, weight=None)
    )

    pytest.importorskip("scipy")
    DG = _directed_cycles()
    DG[2][3][None] = 1e9
    assert map_equation(DG, partition, weight=None) == pytest.approx(
        map_equation(_directed_cycles(), partition, weight=None)
    )


@pytest.mark.parametrize("bad_weight", ["bad", "1.5", None, 1 + 2j, Decimal("sNaN")])
def test_map_equation_rejects_non_numeric_and_snan_weights(bad_weight):
    G = nx.Graph()
    G.add_edge(0, 1, weight=bad_weight)
    with pytest.raises(
        ValueError, match="edge weights must be finite and non-negative"
    ):
        map_equation(G, [{0, 1}])


def test_partition_quality_generator_partition():
    G = barbell_graph(3, 0)
    gen = (c for c in [{0, 1, 2}, {3, 4, 5}])
    assert partition_quality(G, gen) == partition_quality(G, [{0, 1, 2}, {3, 4, 5}])


def test_partition_quality_edgeless_and_small_graphs():
    G3 = nx.empty_graph(3)
    assert partition_quality(G3, [{0}, {1}, {2}]) == (0.0, 1.0)
    assert partition_quality(G3, [{0, 1, 2}]) == (0.0, 0.0)

    assert partition_quality(nx.Graph(), []) == (0.0, 0.0)
    assert partition_quality(nx.empty_graph(1), [{0}]) == (0.0, 0.0)

    G1_loop = nx.Graph([(0, 0)])
    assert partition_quality(G1_loop, [{0}]) == (1.0, 0.0)

    MG1_loop = nx.MultiGraph([(0, 0)])
    assert partition_quality(MG1_loop, [{0}]) == (1.0, -1.0)


def test_partition_quality_self_loops_excluded_from_performance():
    G = nx.complete_graph(3)
    G.add_edge(0, 0)
    cov, perf = partition_quality(G, [{0, 1, 2}])
    assert cov == pytest.approx(1.0)
    assert perf == pytest.approx(1.0)

    cov2, perf2 = partition_quality(G, [{0, 1}, {2}])
    assert cov2 == pytest.approx(2 / 4)
    assert perf2 == pytest.approx(1 / 3)

    DG = nx.complete_graph(3, create_using=nx.DiGraph)
    DG.add_edge(0, 0)
    cov_d, perf_d = partition_quality(DG, [{0, 1, 2}])
    assert cov_d == pytest.approx(1.0)
    assert perf_d == pytest.approx(1.0)


@pytest.mark.parametrize(
    "scale",
    [
        Decimal("1e400"),
        Decimal("1e-400"),
        pytest.param("frac_big", id="Fraction(10**400)"),
        pytest.param("frac_tiny", id="Fraction(1,10**400)"),
    ],
)
def test_quality_extreme_decimal_and_fraction_weights(scale):
    from fractions import Fraction

    if scale == "frac_big":
        scale = Fraction(10**400, 1)
    elif scale == "frac_tiny":
        scale = Fraction(1, 10**400)

    C = [{0, 1, 2}, {3, 4, 5}]
    cover = [{0, 1, 2, 3}, {2, 3, 4, 5}]

    for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        G_ref = graph_cls()
        G_ext = graph_cls()
        base_edges = [
            (0, 1, 2),
            (1, 2, 3),
            (2, 0, 1),
            (3, 4, 2),
            (4, 5, 3),
            (5, 3, 1),
            (2, 3, 1),
            (0, 0, 2),
        ]
        if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
            base_edges.append((0, 1, 1))
        for u, v, w in base_edges:
            G_ref.add_edge(u, v, weight=float(w))
            G_ext.add_edge(u, v, weight=scale * w)

        for gamma in (1, 0.5):
            assert modularity(G_ext, C, resolution=gamma) == pytest.approx(
                modularity(G_ref, C, resolution=gamma)
            )
            if not G_ext.is_directed():
                assert overlapping_modularity(
                    G_ext, cover, resolution=gamma
                ) == pytest.approx(
                    overlapping_modularity(G_ref, cover, resolution=gamma)
                )

        # Constant Potts Model: scaling both edge weights and resolution scales Q by `scale`
        cpm_ref = constant_potts_model(G_ref, C, node_weight=None, resolution=1)
        cpm_ext = constant_potts_model(G_ext, C, node_weight=None, resolution=scale)
        assert float(cpm_ext / scale) == pytest.approx(cpm_ref)

        # Unscaled float resolution with extreme Decimal/Fraction weights must match math
        cpm_unscaled = constant_potts_model(G_ext, C, node_weight=None, resolution=0.5)
        if scale < 1:
            expected_tiny = -9.0 if G_ext.is_directed() else -4.5
            assert float(cpm_unscaled) == pytest.approx(expected_tiny)
        else:
            expected_internal = 15.0 if G_ext.is_multigraph() else 14.0
            assert float(cpm_unscaled / scale) == pytest.approx(expected_internal)


def test_constant_potts_model_huge_int_undirected_and_directed():
    scale = 10**400
    C = [{0, 1, 2}, {3, 4, 5}]
    base_edges = [
        (0, 1, 2),
        (1, 2, 3),
        (2, 0, 1),
        (3, 4, 2),
        (4, 5, 3),
        (5, 3, 1),
        (2, 3, 1),
        (0, 0, 2),
    ]
    for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        G_ref = graph_cls()
        G_ext = graph_cls()
        edges = list(base_edges)
        if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
            edges.append((0, 1, 1))
        for u, v, w in edges:
            G_ref.add_edge(u, v, weight=w)
            G_ext.add_edge(u, v, weight=scale * w)

        cpm_ref = constant_potts_model(G_ref, C, node_weight=None, resolution=1)
        cpm_ext = constant_potts_model(G_ext, C, node_weight=None, resolution=scale)
        assert float(cpm_ext / scale) == pytest.approx(cpm_ref)

        expected_internal = 15.0 if G_ext.is_multigraph() else 14.0
        for gamma in (1, 0.5):
            cpm_unscaled = constant_potts_model(
                G_ext, C, node_weight=None, resolution=gamma
            )
            assert float(cpm_unscaled / scale) == pytest.approx(expected_internal)


@pytest.mark.parametrize(
    ("bad_wt", "expected_cpm"),
    [
        (float("nan"), "nan"),
        (Decimal("NaN"), "nan"),
        (Decimal("sNaN"), "nan"),
        (float("inf"), "inf"),
        (Decimal("Infinity"), "inf"),
        (float("-inf"), "-inf"),
        (Decimal("-Infinity"), "-inf"),
    ],
)
def test_quality_nonfinite_float_and_decimal_consistent_contract(bad_wt, expected_cpm):
    import math
    import warnings

    G = nx.Graph([(0, 1, {"weight": bad_wt}), (1, 2, {"weight": Decimal("1")})])
    C = [{0, 1}, {2}]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert math.isnan(modularity(G, C))
        assert math.isnan(overlapping_modularity(G, C))
        cpm = constant_potts_model(G, C)
        if expected_cpm == "nan":
            assert math.isnan(cpm)
        elif expected_cpm == "inf":
            assert cpm == float("inf")
        else:
            assert cpm == float("-inf")


def test_quality_mixed_exact_and_nonfinite_float():
    import math
    import warnings
    from fractions import Fraction

    C = [{0, 1}, {2}]
    C_all = [{0, 1, 2}]
    for exact_wt in (Decimal("1"), 10**400, Fraction(10**400, 1)):
        for bad_wt in (float("nan"), float("inf")):
            # Both edge orderings (exact first and non-finite first)
            for edges in (
                [(0, 1, {"weight": exact_wt}), (1, 2, {"weight": bad_wt})],
                [(0, 1, {"weight": bad_wt}), (1, 2, {"weight": exact_wt})],
            ):
                G = nx.Graph(edges)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    assert math.isnan(modularity(G, C))
                    assert math.isnan(overlapping_modularity(G, C))
                    cpm_all = constant_potts_model(G, C_all)
                    if math.isnan(bad_wt):
                        assert math.isnan(cpm_all)
                    else:
                        assert cpm_all == float("inf")

    # Fraction and Decimal edges with non-finite resolution in constant_potts_model
    for wt in (Fraction(1, 2), Decimal("1"), 10**400):
        G = nx.Graph([(0, 1, {"weight": wt}), (1, 2, {"weight": wt})])
        for res in (float("nan"), Decimal("sNaN")):
            assert math.isnan(constant_potts_model(G, C, resolution=res))
        assert constant_potts_model(G, C, resolution=float("inf")) == float("-inf")


def test_quality_decimal_float_operation_trap():
    import decimal
    from fractions import Fraction

    # Minimal reproducer with ordinary Decimal weights
    G_min = nx.Graph([(0, 1, {"w": Decimal("2")}), (1, 2, {"w": Decimal("3")})])
    G_min_ref = nx.Graph([(0, 1, {"w": 2.0}), (1, 2, {"w": 3.0})])
    C_min = [{0, 1}, {2}]
    cover_min = [{0, 1}, {1, 2}]
    exp_mod = modularity(G_min_ref, C_min, weight="w")
    exp_ov = overlapping_modularity(G_min_ref, cover_min, weight="w")
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert modularity(G_min, C_min, weight="w") == pytest.approx(exp_mod)
        assert overlapping_modularity(G_min, cover_min, weight="w") == pytest.approx(
            exp_ov
        )
        assert float(
            constant_potts_model(G_min, C_min, weight="w", node_weight=None)
        ) == pytest.approx(
            constant_potts_model(G_min_ref, C_min, weight="w", node_weight=None)
        )

    # Ordinary and extreme Decimal scales across Graph/DiGraph/MultiGraph/MultiDiGraph
    # with self-loops and disconnected (isolated) node
    C = [{0, 1, 2}, {3, 4, 5}, {6}]
    cover = [{0, 1, 2, 3}, {2, 3, 4, 5}, {6}]
    base_edges = [
        (0, 1, 2),
        (1, 2, 3),
        (2, 0, 1),
        (3, 4, 2),
        (4, 5, 3),
        (5, 3, 1),
        (2, 3, 1),
        (0, 0, 2),
    ]
    for graph_cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        G_ref = graph_cls()
        G_ref.add_node(6)
        for u, v, w in base_edges:
            G_ref.add_edge(u, v, w=float(w))
        if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
            G_ref.add_edge(0, 1, w=1.0)
        ref_mod = modularity(G_ref, C, weight="w")
        ref_ov = (
            None
            if G_ref.is_directed()
            else overlapping_modularity(G_ref, cover, weight="w")
        )

        for scale in (Decimal("1"), Decimal("1e200"), Decimal("1e-200")):
            G_dec = graph_cls()
            G_dec.add_node(6)
            for u, v, w in base_edges:
                G_dec.add_edge(u, v, w=scale * w)
            if graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
                G_dec.add_edge(0, 1, w=scale)
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                assert modularity(G_dec, C, weight="w") == pytest.approx(ref_mod)
                if not G_dec.is_directed():
                    assert overlapping_modularity(
                        G_dec, cover, weight="w"
                    ) == pytest.approx(ref_ov)

    # Mixed Decimal + int / Fraction / float edge weights (both orderings)
    for other_cls in (int, Fraction, float):
        for flip in (False, True):
            G_mix = nx.Graph()
            G_mix.add_node(6)
            G_ref_m = nx.Graph()
            G_ref_m.add_node(6)
            for idx, (u, v, w) in enumerate(base_edges):
                use_dec = (idx % 2 == 0) ^ flip
                G_mix.add_edge(u, v, w=Decimal(w) if use_dec else other_cls(w))
                G_ref_m.add_edge(u, v, w=float(w))
            exp_m = modularity(G_ref_m, C, weight="w")
            exp_ov_m = overlapping_modularity(G_ref_m, cover, weight="w")
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                assert modularity(G_mix, C, weight="w") == pytest.approx(exp_m)
                assert overlapping_modularity(
                    G_mix, cover, weight="w"
                ) == pytest.approx(exp_ov_m)


def test_constant_potts_model_not_a_partition_and_generator():
    G = nx.barbell_graph(3, 0)
    missing_node = [{0, 1, 2}, {3, 4}]
    overlapping = [{0, 1, 2, 3}, {3, 4, 5}]
    extra_node = [{0, 1, 2}, {3, 4, 5, 99}]
    unknown_node = [{0, 1, 2}, {3, 4, 99}]
    duplicated = [[0, 0, 1, 2], [3, 4, 5]]
    for communities in (
        missing_node,
        overlapping,
        extra_node,
        unknown_node,
        duplicated,
    ):
        with pytest.raises(nx.community.quality.NotAPartition):
            constant_potts_model(G, communities)

    # Single-use generator must not be exhausted by partition validation
    partition = [{0, 1, 2}, {3, 4, 5}]
    gen = (c for c in partition)
    assert constant_potts_model(G, gen, resolution=0.5) == constant_potts_model(
        G, partition, resolution=0.5
    )

    # Empty graph accepts [] and rejects non-empty communities
    assert constant_potts_model(nx.Graph(), []) == 0
    with pytest.raises(nx.community.quality.NotAPartition):
        constant_potts_model(nx.Graph(), [{0}])
