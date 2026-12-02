import decimal
import math
from decimal import Decimal
from fractions import Fraction
from itertools import permutations

import pytest

import networkx as nx
from networkx.algorithms.matching import _InfWeight
from networkx.utils import edges_equal


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
@pytest.mark.parametrize(
    "edgeset",
    (
        {(0, 5)},  # Single edge, node not in G
        {(5, 0)},  # for both edge orders
        {(0, 5), (2, 3)},  # node not in G, but other edge is valid matching
        {(5, 5), (2, 3)},  # Self-loop hits node not in G validation first
    ),
)
def test_is_matching_node_not_in_G(fn, edgeset):
    """All is_*matching functions have consistent exception message for node
    not in G."""
    G = nx.path_graph(4)
    with pytest.raises(nx.NetworkXError, match="matching.*with node not in G"):
        fn(G, edgeset)


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
@pytest.mark.parametrize(
    "edgeset",
    (
        {(0, 1, 2), (2, 3)},  # 3-tuple
        {(0,), (2, 3)},  # 1-tuple
    ),
)
def test_is_matching_invalid_edge(fn, edgeset):
    """All is_*matching functions have consistent exception message for invalid
    edges in matching."""
    G = nx.path_graph(4)
    with pytest.raises(nx.NetworkXError, match=".*non-2-tuple edge.*"):
        fn(G, edgeset)


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
def test_is_matching_digraph_dict_order_independence(fn):
    """Mirrored dict matchings on DiGraph must not depend on insertion order."""
    G = nx.DiGraph([(0, 1)])
    assert fn(G, {0: 1, 1: 0})
    assert fn(G, {1: 0, 0: 1})
    assert fn(G, {0: 1})
    assert not fn(G, {1: 0})

    G_path = nx.DiGraph([(0, 1), (1, 2)])
    assert not fn(G_path, {0: 1, 1: 2})
    assert not fn(G_path, {1: 2, 0: 1})

    G_branch = nx.DiGraph([(0, 1), (2, 0)])
    assert not fn(G_branch, {0: 1, 1: 0, 2: 0})
    assert not fn(G_branch, {2: 0, 0: 1, 1: 0})


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
@pytest.mark.parametrize("graph_type", (nx.MultiGraph, nx.MultiDiGraph))
def test_is_matching_multigraph(fn, graph_type):
    """Matching predicates work on MultiGraph/MultiDiGraph with parallel edges."""
    G = graph_type([(0, 1), (0, 1), (0, 0)])
    assert fn(G, {(0, 1)})
    assert fn(G, {0: 1, 1: 0})
    assert fn(G, {1: 0, 0: 1})
    assert fn(G, {0: 1})
    assert fn(G, {1: 0}) is (graph_type is nx.MultiGraph)
    assert not fn(G, {0: 0})

    G_unmatched = graph_type([(0, 1), (0, 1), (2, 3), (2, 3)])
    assert nx.is_matching(G_unmatched, {(0, 1)})
    assert not nx.is_maximal_matching(G_unmatched, {(0, 1)})
    assert not nx.is_perfect_matching(G_unmatched, {(0, 1)})


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
@pytest.mark.parametrize("graph_type", (nx.Graph, nx.DiGraph))
def test_is_matching_dict_selfloop_returns_false(fn, graph_type):
    """Dict self-loops return False, consistent with set self-loops."""
    G_with_loop = graph_type([(1, 1), (1, 2)])
    assert not fn(G_with_loop, {1: 1})
    G_no_loop = graph_type([(1, 2)])
    assert not fn(G_no_loop, {1: 1})


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
def test_is_matching_dict_selfloop_node_not_in_G(fn):
    """Dict self-loop on a missing node hits node-not-in-G validation first."""
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError, match="matching.*with node not in G"):
        fn(G, {5: 5})
    with pytest.raises(nx.NetworkXError, match="matching.*with node not in G"):
        fn(G, {5: 5, 0: 1, 1: 0})


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
@pytest.mark.parametrize(
    ("matching", "match"),
    (
        ({0: 0, 99: 100}, "matching.*with node not in G"),
        ({99: 100, 0: 0}, "matching.*with node not in G"),
        ({0: 3, 99: 100}, "matching.*with node not in G"),
        ({99: 100, 0: 3}, "matching.*with node not in G"),
        ({0: 3, 3: 0, 99: 100}, "matching.*with node not in G"),
        ({0: 1, 2: 1, 99: 100}, "matching.*with node not in G"),
        ([(0, 0), (99, 100)], "matching.*with node not in G"),
        ([(0, 3), (99, 100)], "matching.*with node not in G"),
        ([(0, 1), (0, 2), (99, 100)], "matching.*with node not in G"),
        ([(0, 0), (0, 1, 2)], ".*non-2-tuple edge.*"),
    ),
)
def test_is_matching_validation_order_independence(fn, matching, match):
    """Structural validation errors must not be masked by earlier invalid entries."""
    G = nx.path_graph(4)
    with pytest.raises(nx.NetworkXError, match=match):
        fn(G, matching)


@pytest.mark.parametrize(
    "fn", (nx.is_matching, nx.is_maximal_matching, nx.is_perfect_matching)
)
def test_is_matching_generator_validation_order_independence(fn):
    """Generator matchings must still raise on later missing nodes."""
    G = nx.path_graph(4)
    with pytest.raises(nx.NetworkXError, match="matching.*with node not in G"):
        fn(G, (e for e in [(0, 0), (99, 100)]))


@pytest.mark.parametrize("graph_type", (nx.MultiGraph, nx.DiGraph, nx.MultiDiGraph))
@pytest.mark.parametrize(
    "fn", (nx.max_weight_matching, nx.min_weight_matching, nx.maximal_matching)
)
def test_wrong_graph_type(fn, graph_type):
    G = graph_type()
    with pytest.raises(nx.NetworkXNotImplemented):
        fn(G)


class TestMaxWeightMatching:
    """Unit tests for the
    :func:`~networkx.algorithms.matching.max_weight_matching` function.

    """

    def test_trivial1(self):
        """Empty graph"""
        G = nx.Graph()
        assert nx.max_weight_matching(G) == set()
        assert nx.min_weight_matching(G) == set()

    def test_selfloop(self):
        G = nx.Graph()
        G.add_edge(0, 0, weight=100)
        assert nx.max_weight_matching(G) == set()
        assert nx.min_weight_matching(G) == set()

    def test_single_edge(self):
        G = nx.Graph()
        G.add_edge(0, 1)
        assert edges_equal(nx.max_weight_matching(G), {(0, 1)})
        assert edges_equal(nx.min_weight_matching(G), {(0, 1)})

    def test_two_path(self):
        G = nx.Graph()
        G.add_edge("one", "two", weight=10)
        G.add_edge("two", "three", weight=11)
        assert edges_equal(nx.max_weight_matching(G), {("two", "three")})
        assert edges_equal(nx.min_weight_matching(G), {("one", "two")})

    def test_path(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=5)
        G.add_edge(2, 3, weight=11)
        G.add_edge(3, 4, weight=5)
        assert edges_equal(nx.max_weight_matching(G), {(2, 3)})
        assert edges_equal(nx.max_weight_matching(G, weight=None), {(1, 2), (3, 4)})
        assert edges_equal(nx.min_weight_matching(G), {(1, 2), (3, 4)})
        assert edges_equal(nx.min_weight_matching(G, weight=None), {(1, 2), (3, 4)})

    def test_square(self):
        G = nx.Graph()
        G.add_edge(1, 4, weight=2)
        G.add_edge(2, 3, weight=2)
        G.add_edge(1, 2, weight=1)
        G.add_edge(3, 4, weight=4)
        assert edges_equal(nx.max_weight_matching(G), {(1, 2), (3, 4)})
        assert edges_equal(nx.min_weight_matching(G), {(1, 4), (2, 3)})

    def test_edge_attribute_name(self):
        G = nx.Graph()
        G.add_edge("one", "two", weight=10, abcd=11)
        G.add_edge("two", "three", weight=11, abcd=10)
        assert edges_equal(nx.max_weight_matching(G, weight="abcd"), {("one", "two")})
        assert edges_equal(nx.min_weight_matching(G, weight="abcd"), {("two", "three")})

    def test_floating_point_weights(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=math.pi)
        G.add_edge(2, 3, weight=math.exp(1))
        G.add_edge(1, 3, weight=3.0)
        G.add_edge(1, 4, weight=math.sqrt(2.0))
        assert edges_equal(nx.max_weight_matching(G), {(1, 4), (2, 3)})
        assert edges_equal(nx.min_weight_matching(G), {(1, 4), (2, 3)})

    def test_negative_weights(self):
        G = nx.Graph()
        G.add_edge(1, 2, weight=2)
        G.add_edge(1, 3, weight=-2)
        G.add_edge(2, 3, weight=1)
        G.add_edge(2, 4, weight=-1)
        G.add_edge(3, 4, weight=-6)
        assert edges_equal(nx.max_weight_matching(G), {(1, 2)})
        assert edges_equal(
            nx.max_weight_matching(G, maxcardinality=True), {(1, 3), (2, 4)}
        )
        assert edges_equal(nx.min_weight_matching(G), {(1, 2), (3, 4)})

    def test_s_blossom(self):
        """Create S-blossom and use it for augmentation:"""
        G = nx.Graph()
        G.add_weighted_edges_from([(1, 2, 8), (1, 3, 9), (2, 3, 10), (3, 4, 7)])
        answer = {(1, 2), (3, 4)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

        G.add_weighted_edges_from([(1, 6, 5), (4, 5, 6)])
        answer = {(1, 6), (2, 3), (4, 5)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_s_t_blossom(self):
        """Create S-blossom, relabel as T-blossom, use for augmentation:"""
        G = nx.Graph()
        G.add_weighted_edges_from(
            [(1, 2, 9), (1, 3, 8), (2, 3, 10), (1, 4, 5), (4, 5, 4), (1, 6, 3)]
        )
        answer = {(1, 6), (2, 3), (4, 5)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

        G.add_edge(4, 5, weight=3)
        G.add_edge(1, 6, weight=4)
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

        G.remove_edge(1, 6)
        G.add_edge(3, 6, weight=4)
        answer = {(1, 2), (3, 6), (4, 5)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nested_s_blossom(self):
        """Create nested S-blossom, use for augmentation:"""

        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 9),
                (1, 3, 9),
                (2, 3, 10),
                (2, 4, 8),
                (3, 5, 8),
                (4, 5, 10),
                (5, 6, 6),
            ]
        )
        expected_edgeset = {(1, 3), (2, 4), (5, 6)}
        expected = {frozenset(e) for e in expected_edgeset}
        answer = {frozenset(e) for e in nx.max_weight_matching(G)}
        assert answer == expected
        answer = {frozenset(e) for e in nx.min_weight_matching(G)}
        assert answer == expected

    def test_nested_s_blossom_relabel(self):
        """Create S-blossom, relabel as S, include in nested S-blossom:"""
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 10),
                (1, 7, 10),
                (2, 3, 12),
                (3, 4, 20),
                (3, 5, 20),
                (4, 5, 25),
                (5, 6, 10),
                (6, 7, 10),
                (7, 8, 8),
            ]
        )
        answer = {(1, 2), (3, 4), (5, 6), (7, 8)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nested_s_blossom_expand(self):
        """Create nested S-blossom, augment, expand recursively:"""
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 8),
                (1, 3, 8),
                (2, 3, 10),
                (2, 4, 12),
                (3, 5, 12),
                (4, 5, 14),
                (4, 6, 12),
                (5, 7, 12),
                (6, 7, 14),
                (7, 8, 12),
            ]
        )
        answer = {(1, 2), (3, 5), (4, 6), (7, 8)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_s_blossom_relabel_expand(self):
        """Create S-blossom, relabel as T, expand:"""
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 23),
                (1, 5, 22),
                (1, 6, 15),
                (2, 3, 25),
                (3, 4, 22),
                (4, 5, 25),
                (4, 8, 14),
                (5, 7, 13),
            ]
        )
        answer = {(1, 6), (2, 3), (4, 8), (5, 7)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nested_s_blossom_relabel_expand(self):
        """Create nested S-blossom, relabel as T, expand:"""
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 19),
                (1, 3, 20),
                (1, 8, 8),
                (2, 3, 25),
                (2, 4, 18),
                (3, 5, 18),
                (4, 5, 13),
                (4, 7, 7),
                (5, 6, 7),
            ]
        )
        answer = {(1, 8), (2, 3), (4, 7), (5, 6)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nasty_blossom1(self):
        """Create blossom, relabel as T in more than one way, expand,
        augment:
        """
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 45),
                (1, 5, 45),
                (2, 3, 50),
                (3, 4, 45),
                (4, 5, 50),
                (1, 6, 30),
                (3, 9, 35),
                (4, 8, 35),
                (5, 7, 26),
                (9, 10, 5),
            ]
        )
        answer = {(1, 6), (2, 3), (4, 8), (5, 7), (9, 10)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nasty_blossom2(self):
        """Again but slightly different:"""
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 45),
                (1, 5, 45),
                (2, 3, 50),
                (3, 4, 45),
                (4, 5, 50),
                (1, 6, 30),
                (3, 9, 35),
                (4, 8, 26),
                (5, 7, 40),
                (9, 10, 5),
            ]
        )
        answer = {(1, 6), (2, 3), (4, 8), (5, 7), (9, 10)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nasty_blossom_least_slack(self):
        """Create blossom, relabel as T, expand such that a new
        least-slack S-to-free dge is produced, augment:
        """
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 45),
                (1, 5, 45),
                (2, 3, 50),
                (3, 4, 45),
                (4, 5, 50),
                (1, 6, 30),
                (3, 9, 35),
                (4, 8, 28),
                (5, 7, 26),
                (9, 10, 5),
            ]
        )
        answer = {(1, 6), (2, 3), (4, 8), (5, 7), (9, 10)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nasty_blossom_augmenting(self):
        """Create nested blossom, relabel as T in more than one way"""
        # expand outer blossom such that inner blossom ends up on an
        # augmenting path:
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 45),
                (1, 7, 45),
                (2, 3, 50),
                (3, 4, 45),
                (4, 5, 95),
                (4, 6, 94),
                (5, 6, 94),
                (6, 7, 50),
                (1, 8, 30),
                (3, 11, 35),
                (5, 9, 36),
                (7, 10, 26),
                (11, 12, 5),
            ]
        )
        answer = {(1, 8), (2, 3), (4, 6), (5, 9), (7, 10), (11, 12)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_nasty_blossom_expand_recursively(self):
        """Create nested S-blossom, relabel as S, expand recursively:"""
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (1, 2, 40),
                (1, 3, 40),
                (2, 3, 60),
                (2, 4, 55),
                (3, 5, 55),
                (4, 5, 50),
                (1, 8, 15),
                (5, 7, 30),
                (7, 6, 10),
                (8, 10, 10),
                (4, 9, 30),
            ]
        )
        answer = {(1, 2), (3, 5), (4, 9), (6, 7), (8, 10)}
        assert edges_equal(nx.max_weight_matching(G), answer)
        assert edges_equal(nx.min_weight_matching(G), answer)

    def test_min_weight_matching_max_cardinality(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(1, 2, 1000), (2, 3, 2), (3, 4, 3000)])
        # The minimum-weight maximal matching is {(2, 3)}; the minimum-weight
        # maximum-cardinality matching is {(1, 2), (3, 4)}. See gh-8062.
        answer = {(1, 2), (3, 4)}
        assert edges_equal(nx.min_weight_matching(G), answer)

    @pytest.mark.parametrize(
        ("dtype_name", "lo", "hi"),
        [
            ("int8", 10, 100),
            ("int32", 10, (1 << 30) + 100),
        ],
    )
    def test_numpy_fixed_width_int_no_overflow(self, dtype_name, lo, hi):
        np = pytest.importorskip("numpy")
        dtype = getattr(np, dtype_name)
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (0, 1, dtype(lo)),
                (1, 2, dtype(hi)),
                (2, 3, dtype(lo)),
                (3, 0, dtype(hi)),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G), {(1, 2), (3, 0)})
        assert edges_equal(nx.min_weight_matching(G), {(0, 1), (2, 3)})

    def test_numpy_int64_precision(self):
        np = pytest.importorskip("numpy")
        base = np.int64(1 << 55)
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (0, 1, base + np.int64(20)),
                (1, 2, base),
                (2, 3, base + np.int64(1)),
                (3, 4, base + np.int64(3)),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G), {(0, 1), (3, 4)})
        assert edges_equal(nx.min_weight_matching(G), {(1, 2), (3, 4)})

    def test_min_weight_matching_ignores_large_selfloop(self):
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (0, 0, 1e18),
                (0, 1, 1),
                (1, 2, 5),
                (2, 3, 1),
                (3, 0, 5),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G), {(0, 1), (2, 3)})

    def test_min_weight_matching_ignores_inf_selfloop(self):
        G1 = nx.Graph()
        G1.add_weighted_edges_from([(0, 0, math.inf), (1, 2, 1), (2, 3, 5)])
        assert edges_equal(nx.min_weight_matching(G1), {(1, 2)})

        G2 = nx.Graph()
        G2.add_weighted_edges_from([(0, 0, math.inf), (1, 2, 5), (2, 3, 1)])
        assert edges_equal(nx.min_weight_matching(G2), {(2, 3)})

    def test_pos_inf_edge_weights(self):
        G1 = nx.Graph()
        G1.add_weighted_edges_from([(0, 1, math.inf), (1, 2, 1.0)])
        assert edges_equal(nx.max_weight_matching(G1), {(0, 1)})
        assert edges_equal(nx.max_weight_matching(G1, maxcardinality=True), {(0, 1)})
        assert edges_equal(nx.min_weight_matching(G1), {(1, 2)})

        G2 = nx.Graph()
        G2.add_weighted_edges_from([(0, 1, 1.0), (1, 2, math.inf)])
        assert edges_equal(nx.max_weight_matching(G2), {(1, 2)})
        assert edges_equal(nx.max_weight_matching(G2, maxcardinality=True), {(1, 2)})
        assert edges_equal(nx.min_weight_matching(G2), {(0, 1)})

    def test_neg_inf_edge_weights(self):
        G_tri = nx.Graph()
        G_tri.add_weighted_edges_from([(2, 3, 5.0), (2, 4, 1.0), (3, 4, -math.inf)])
        assert edges_equal(nx.min_weight_matching(G_tri), {(3, 4)})
        assert edges_equal(nx.max_weight_matching(G_tri), {(2, 3)})
        assert edges_equal(nx.max_weight_matching(G_tri, maxcardinality=True), {(2, 3)})

        G_path = nx.Graph()
        G_path.add_weighted_edges_from([(0, 1, -math.inf), (1, 2, 5.0), (2, 3, 5.0)])
        M_max = nx.max_weight_matching(G_path, maxcardinality=False)
        assert len(M_max) == 1
        assert (0, 1) not in M_max and (1, 0) not in M_max
        assert edges_equal(
            nx.max_weight_matching(G_path, maxcardinality=True), {(0, 1), (2, 3)}
        )
        assert edges_equal(nx.min_weight_matching(G_path), {(0, 1), (2, 3)})

        G_both = nx.Graph()
        G_both.add_weighted_edges_from([(0, 1, -math.inf), (1, 2, math.inf)])
        assert edges_equal(nx.max_weight_matching(G_both), {(1, 2)})
        assert edges_equal(
            nx.max_weight_matching(G_both, maxcardinality=True), {(1, 2)}
        )
        assert edges_equal(nx.min_weight_matching(G_both), {(0, 1)})

        G_both_rev = nx.Graph()
        G_both_rev.add_weighted_edges_from([(0, 1, math.inf), (1, 2, -math.inf)])
        assert edges_equal(nx.max_weight_matching(G_both_rev), {(0, 1)})
        assert edges_equal(
            nx.max_weight_matching(G_both_rev, maxcardinality=True), {(0, 1)}
        )
        assert edges_equal(nx.min_weight_matching(G_both_rev), {(1, 2)})

        G_single = nx.Graph()
        G_single.add_weighted_edges_from([(0, 1, -math.inf)])
        assert nx.max_weight_matching(G_single, maxcardinality=False) == set()
        assert edges_equal(
            nx.max_weight_matching(G_single, maxcardinality=True), {(0, 1)}
        )
        assert edges_equal(nx.min_weight_matching(G_single), {(0, 1)})

    @pytest.mark.parametrize("big", [5e307, 1e308])
    def test_inf_weights_no_big_m_overflow(self, big):
        G1 = nx.Graph()
        G1.add_weighted_edges_from([(0, 1, big), (1, 2, math.inf)])
        assert edges_equal(nx.max_weight_matching(G1), {(1, 2)})
        assert edges_equal(nx.max_weight_matching(G1, maxcardinality=True), {(1, 2)})
        assert edges_equal(nx.min_weight_matching(G1), {(0, 1)})

        G2 = nx.Graph()
        G2.add_weighted_edges_from([(0, 1, math.inf), (1, 2, big)])
        assert edges_equal(nx.max_weight_matching(G2), {(0, 1)})
        assert edges_equal(nx.max_weight_matching(G2, maxcardinality=True), {(0, 1)})
        assert edges_equal(nx.min_weight_matching(G2), {(1, 2)})

    def test_inf_weights_preserve_disjoint_finite_precision(self):
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (0, 1, math.inf),
                (0, 5, 1e10),
                (2, 3, 1.0),
                (3, 4, 1.0 + 1e-10),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G), {(0, 1), (3, 4)})

        G_star = nx.Graph()
        G_star.add_weighted_edges_from([(2, 3, 5e-9), (3, 4, 1e-8), (0, 1, math.inf)])
        for k in range(10):
            G_star.add_edge(0, 10 + k, weight=1e7)
        assert edges_equal(nx.max_weight_matching(G_star), {(0, 1), (3, 4)})

    @pytest.mark.parametrize("fin_w", [3, 3.0])
    def test_min_weight_matching_mixed_inf_no_shift_bias(self, fin_w):
        # Matching {(0, 1), (2, 3)} has exact (+inf) + (-inf) net count 0 and
        # finite sum 0, beating {(1, 2), (3, 0)} with finite sum 2 * fin_w.
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (0, 1, math.inf),
                (2, 3, -math.inf),
                (1, 2, fin_w),
                (3, 0, fin_w),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G), {(0, 1), (2, 3)})

    def test_inf_weights_with_nan_edge(self):
        G1 = nx.Graph()
        G1.add_weighted_edges_from([(0, 1, math.nan), (1, 2, math.inf)])
        assert edges_equal(nx.max_weight_matching(G1), {(1, 2)})

        G2 = nx.Graph()
        G2.add_weighted_edges_from([(0, 1, math.inf), (2, 3, math.nan)])
        assert edges_equal(nx.max_weight_matching(G2), {(0, 1)})

    @pytest.mark.parametrize("scale", [1, 1.0])
    def test_inf_weights_odd_cycle_blossom(self, scale):
        # 5-node graph: +inf triangle (0, 1, 2) with tails (0, 3)=5 and (1, 4)=10.
        # Contracting the +inf blossom is required to pick {(0, 2), (1, 4)}
        # with lexicographic weight (+1, 10) over (+1, 5) and (0, 15).
        G_pos = nx.Graph()
        G_pos.add_weighted_edges_from(
            [
                (0, 1, math.inf),
                (1, 2, math.inf),
                (0, 2, math.inf),
                (0, 3, 5 * scale),
                (1, 4, 10 * scale),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_pos), {(0, 2), (1, 4)})
        assert edges_equal(
            nx.max_weight_matching(G_pos, maxcardinality=True), {(0, 2), (1, 4)}
        )
        assert edges_equal(nx.min_weight_matching(G_pos), {(0, 3), (1, 4)})

        # Symmetric -inf triangle: min_weight_matching must pick {(1, 2), (0, 3)}
        # with lexicographic weight (-1, 5) over (-1, 10) and (0, 15).
        G_neg = nx.Graph()
        G_neg.add_weighted_edges_from(
            [
                (0, 1, -math.inf),
                (1, 2, -math.inf),
                (0, 2, -math.inf),
                (0, 3, 5 * scale),
                (1, 4, 10 * scale),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G_neg), {(1, 2), (0, 3)})
        assert edges_equal(nx.max_weight_matching(G_neg), {(0, 3), (1, 4)})
        assert edges_equal(
            nx.max_weight_matching(G_neg, maxcardinality=True), {(0, 3), (1, 4)}
        )

    def test_inf_weights_large_finite_and_nan_no_overflow(self):
        # Fraction(2e308) combined with float("nan") must not overflow on float() coercion.
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                (0, 1, 1e308),
                (1, 2, 1e308),
                (0, 2, math.nan),
                (3, 4, math.inf),
            ]
        )
        m = nx.max_weight_matching(G)
        assert nx.is_matching(G, m)
        edges = {frozenset(e) for e in m}
        assert edges in (
            {frozenset((3, 4)), frozenset((0, 1))},
            {frozenset((3, 4)), frozenset((1, 2))},
        )

    def test_inf_weights_numpy_float32_and_float16(self):
        np = pytest.importorskip("numpy")
        for dtype in (np.float32, np.float16):
            G = nx.Graph()
            G.add_weighted_edges_from(
                [
                    (0, 1, math.inf),
                    (1, 2, math.inf),
                    (0, 2, math.inf),
                    (0, 3, dtype(5.0)),
                    (1, 4, dtype(10.0)),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G), {(0, 2), (1, 4)})
            assert edges_equal(nx.min_weight_matching(G), {(0, 3), (1, 4)})

            G_nan = nx.Graph()
            G_nan.add_weighted_edges_from(
                [(0, 1, dtype(math.nan)), (1, 2, math.inf), (2, 3, dtype(2.5))]
            )
            assert edges_equal(nx.max_weight_matching(G_nan), {(1, 2)})

    def test_bool_weights_standalone_and_with_inf(self):
        G_bool = nx.Graph()
        G_bool.add_weighted_edges_from([(0, 1, True), (1, 2, False), (2, 3, True)])
        assert edges_equal(nx.max_weight_matching(G_bool), {(0, 1), (2, 3)})
        assert edges_equal(nx.min_weight_matching(G_bool), {(0, 1), (2, 3)})

        G_bool_inf = nx.Graph()
        G_bool_inf.add_weighted_edges_from(
            [(0, 1, True), (1, 2, math.inf), (2, 3, False)]
        )
        assert edges_equal(nx.max_weight_matching(G_bool_inf), {(1, 2)})
        assert edges_equal(nx.min_weight_matching(G_bool_inf), {(0, 1), (2, 3)})

    @pytest.mark.parametrize("nan_val", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
    def test_inf_weight_nan_comparisons(self, nan_val):
        pairs = [
            (_InfWeight(0, nan_val), _InfWeight(2, 20)),
            (_InfWeight(2, 20), _InfWeight(0, nan_val)),
            (_InfWeight(-1, nan_val), _InfWeight(0, 0)),
            (_InfWeight(0, 0), _InfWeight(-1, nan_val)),
            (_InfWeight(0, nan_val), _InfWeight(0, nan_val)),
            (_InfWeight(-1, nan_val), 0),
            (0, _InfWeight(-1, nan_val)),
            (_InfWeight(0, 0), nan_val),
            (nan_val, _InfWeight(0, 0)),
            (_InfWeight(2, 20), nan_val),
            (nan_val, _InfWeight(2, 20)),
            (_InfWeight(-1, 0), nan_val),
            (nan_val, _InfWeight(-1, 0)),
        ]
        for lhs, rhs in pairs:
            assert (lhs < rhs) is False
            assert (lhs <= rhs) is False
            assert (lhs > rhs) is False
            assert (lhs >= rhs) is False
            assert (lhs == rhs) is False
            assert (lhs != rhs) is True

    def test_inf_weight_nan_comparisons_numpy(self):
        np = pytest.importorskip("numpy")
        for nan_val in (np.nan, np.float64(np.nan), np.float32(np.nan)):
            pairs = [
                (_InfWeight(0, nan_val), _InfWeight(2, 20)),
                (_InfWeight(2, 20), _InfWeight(0, nan_val)),
                (_InfWeight(-1, nan_val), 0),
                (0, _InfWeight(-1, nan_val)),
                (_InfWeight(0, 0), nan_val),
                (nan_val, _InfWeight(0, 0)),
                (_InfWeight(2, 20), nan_val),
                (nan_val, _InfWeight(2, 20)),
            ]
            for lhs, rhs in pairs:
                assert (lhs < rhs) is False
                assert (lhs <= rhs) is False
                assert (lhs > rhs) is False
                assert (lhs >= rhs) is False
                assert (lhs == rhs) is False
                assert (lhs != rhs) is True

    def test_inf_weights_nan_edge_does_not_beat_finite_neg_inf(self):
        G = nx.Graph()
        G.add_nodes_from([3, 0, 1, 2, 4])
        G.add_weighted_edges_from(
            [
                (2, 3, 10.0),
                (0, 3, -math.inf),
                (1, 2, math.nan),
                (1, 4, -math.inf),
            ]
        )
        assert edges_equal(
            nx.max_weight_matching(G, maxcardinality=True), {(2, 3), (1, 4)}
        )
        assert edges_equal(nx.max_weight_matching(G, maxcardinality=False), {(2, 3)})

        G_min = nx.Graph()
        G_min.add_nodes_from([3, 0, 1, 2, 4])
        G_min.add_weighted_edges_from(
            [
                (2, 3, -10.0),
                (0, 3, math.inf),
                (1, 2, math.nan),
                (1, 4, math.inf),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G_min), {(2, 3), (1, 4)})

    def test_min_weight_matching_first_edge_nan_no_poisoning(self):
        G_first = nx.Graph()
        G_first.add_weighted_edges_from([(0, 1, math.nan), (2, 3, 5.0), (3, 4, 1.0)])
        G_last = nx.Graph()
        G_last.add_weighted_edges_from([(2, 3, 5.0), (3, 4, 1.0), (0, 1, math.nan)])
        m_first = nx.min_weight_matching(G_first)
        m_last = nx.min_weight_matching(G_last)
        for G, m in ((G_first, m_first), (G_last, m_last)):
            assert nx.is_matching(G, m)
            m_edges = {frozenset(e) for e in m}
            assert frozenset((3, 4)) in m_edges
            assert frozenset((2, 3)) not in m_edges
        assert edges_equal(m_first, m_last)

    @pytest.mark.parametrize(
        ("edges", "inf_sign"),
        [
            ([(0, 1, Decimal("NaN")), (1, 2, math.inf)], 1),
            ([(1, 2, math.inf), (0, 1, Decimal("NaN"))], 1),
            ([(0, 1, Decimal("NaN")), (1, 2, Decimal("Infinity"))], 1),
            ([(1, 2, Decimal("Infinity")), (0, 1, Decimal("NaN"))], 1),
            ([(0, 1, Decimal("NaN")), (1, 2, -math.inf)], -1),
            ([(1, 2, -math.inf), (0, 1, Decimal("NaN"))], -1),
            ([(0, 1, Decimal("NaN")), (1, 2, Decimal("-Infinity"))], -1),
            ([(1, 2, Decimal("-Infinity")), (0, 1, Decimal("NaN"))], -1),
        ],
    )
    def test_decimal_nan_with_inf_weights_no_crash(self, edges, inf_sign):
        G = nx.Graph()
        G.add_weighted_edges_from(edges)
        m_max = nx.max_weight_matching(G)
        m_maxcard = nx.max_weight_matching(G, maxcardinality=True)
        m_min = nx.min_weight_matching(G)
        assert nx.is_matching(G, m_max)
        assert nx.is_matching(G, m_maxcard)
        assert nx.is_matching(G, m_min)
        assert len(m_maxcard) == 1
        assert len(m_min) == 1
        if inf_sign > 0:
            assert edges_equal(m_max, {(1, 2)})
            assert edges_equal(m_maxcard, {(1, 2)})
        else:
            assert m_max == set()
            assert edges_equal(m_min, {(1, 2)})

    @pytest.mark.parametrize("nan_val", [Decimal("NaN"), Decimal("sNaN")])
    def test_decimal_nan_with_finite_decimal_weights_no_crash(self, nan_val):
        for edges in (
            [(0, 1, nan_val), (1, 2, Decimal("2.0"))],
            [(1, 2, Decimal("2.0")), (0, 1, nan_val)],
        ):
            G = nx.Graph()
            G.add_weighted_edges_from(edges)
            assert edges_equal(nx.max_weight_matching(G), {(1, 2)})
            assert edges_equal(nx.max_weight_matching(G, maxcardinality=True), {(1, 2)})
            assert edges_equal(nx.min_weight_matching(G), {(1, 2)})

        G_first = nx.Graph()
        G_first.add_weighted_edges_from(
            [(0, 1, nan_val), (2, 3, Decimal("5.0")), (3, 4, Decimal("1.0"))]
        )
        G_last = nx.Graph()
        G_last.add_weighted_edges_from(
            [(2, 3, Decimal("5.0")), (3, 4, Decimal("1.0")), (0, 1, nan_val)]
        )
        m_min_first = nx.min_weight_matching(G_first)
        m_min_last = nx.min_weight_matching(G_last)
        for G, m_min in ((G_first, m_min_first), (G_last, m_min_last)):
            assert edges_equal(nx.max_weight_matching(G), {(2, 3)})
            m_maxcard = nx.max_weight_matching(G, maxcardinality=True)
            assert nx.is_matching(G, m_maxcard)
            maxcard_edges = {frozenset(e) for e in m_maxcard}
            assert frozenset((2, 3)) in maxcard_edges
            assert frozenset((3, 4)) not in maxcard_edges
            assert nx.is_matching(G, m_min)
            min_edges = {frozenset(e) for e in m_min}
            assert frozenset((3, 4)) in min_edges
            assert frozenset((2, 3)) not in min_edges
        assert edges_equal(m_min_first, m_min_last)

    def test_inf_weight_decimal_and_infinity_comparisons(self):
        w = _InfWeight(0, Fraction(1, 2))
        assert (w == Decimal("0.5")) is True
        assert (w != Decimal("0.6")) is True
        assert (w == Decimal("0.6")) is False
        assert (w < Decimal("1.0")) is True
        assert (w <= Decimal("0.5")) is True
        assert (w > Decimal("0.25")) is True
        assert (w >= Decimal("0.5")) is True
        assert (Decimal("0.5") == w) is True
        assert (Decimal("1.0") > w) is True
        assert (Decimal("0.25") < w) is True
        assert (Decimal("0.5") <= w) is True
        assert (Decimal("0.5") >= w) is True

        assert (_InfWeight(1, 0) == math.inf) is True
        assert (_InfWeight(1, 0) == Decimal("Infinity")) is True
        assert (_InfWeight(-1, 0) == -math.inf) is True
        assert (_InfWeight(-1, 0) == Decimal("-Infinity")) is True
        assert (_InfWeight(1, 0) > math.inf) is False
        assert (_InfWeight(1, 0) >= math.inf) is True
        assert (_InfWeight(1, 0) <= math.inf) is True
        assert (_InfWeight(1, 0) < math.inf) is False
        assert (_InfWeight(2, 0) > math.inf) is True
        assert (_InfWeight(2, 0) > Decimal("Infinity")) is True
        assert (_InfWeight(0, 100) < math.inf) is True
        assert (_InfWeight(0, 100) < Decimal("Infinity")) is True
        assert (_InfWeight(0, -100) > -math.inf) is True
        assert (_InfWeight(0, -100) > Decimal("-Infinity")) is True
        assert (_InfWeight(-2, 0) < -math.inf) is True
        assert (_InfWeight(-2, 0) < Decimal("-Infinity")) is True

    def test_inf_weight_truediv_preserves_int_inf_when_divisible(self):
        r = _InfWeight(2, 1.5) / 2.0
        assert type(r.inf) is int
        assert r.inf == 1
        assert type(r.fin) is float
        assert r.fin == 0.75

        r0 = _InfWeight(0, 3.0) / 2.0
        assert type(r0.inf) is int
        assert r0.inf == 0
        assert type(r0.fin) is float
        assert r0.fin == 1.5

        r_odd = _InfWeight(1, 1.0) / 2.0
        assert r_odd.inf == Fraction(1, 2)
        assert r_odd.fin == 0.5

        r_int_div = _InfWeight(4, 3.0) / 2
        assert type(r_int_div.inf) is int
        assert r_int_div.inf == 2
        assert r_int_div.fin == 1.5

    @pytest.mark.parametrize(
        "big_wt", [Fraction(10**400, 1), 10**400], ids=["fraction", "large_int"]
    )
    @pytest.mark.parametrize(
        "nan_wt",
        [math.nan, Decimal("NaN"), Decimal("sNaN")],
        ids=["float_nan", "decimal_nan", "decimal_snan"],
    )
    def test_large_exact_weights_with_nan_no_overflow(self, big_wt, nan_wt):
        for edges in (
            [(0, 1, {"weight": big_wt}), (1, 2, {"weight": nan_wt})],
            [(1, 2, {"weight": nan_wt}), (0, 1, {"weight": big_wt})],
        ):
            G = nx.Graph(edges)
            assert edges_equal(
                nx.max_weight_matching(G, maxcardinality=False), {(0, 1)}
            )
            assert edges_equal(nx.max_weight_matching(G, maxcardinality=True), {(0, 1)})

        small_wt = Fraction(1, 1) if isinstance(big_wt, Fraction) else 1
        for edges in (
            [
                (0, 1, {"weight": big_wt}),
                (0, 2, {"weight": small_wt}),
                (0, 3, {"weight": nan_wt}),
            ],
            [
                (0, 3, {"weight": nan_wt}),
                (0, 1, {"weight": big_wt}),
                (0, 2, {"weight": small_wt}),
            ],
        ):
            G_min = nx.Graph(edges)
            assert edges_equal(nx.min_weight_matching(G_min), {(0, 2)})
            assert edges_equal(
                nx.max_weight_matching(G_min, maxcardinality=False), {(0, 1)}
            )
            assert edges_equal(
                nx.max_weight_matching(G_min, maxcardinality=True), {(0, 1)}
            )

        # Odd-cycle (3-cycle + tail) blossom case exercising delta3 & blossomdual
        # on exact _InfWeight.
        blossom_edges = [
            (0, 1, {"weight": big_wt}),
            (1, 2, {"weight": big_wt - 1}),
            (0, 2, {"weight": big_wt - 2}),
            (2, 3, {"weight": big_wt - 5}),
        ]
        G_blossom = nx.Graph([*blossom_edges, (3, 4, {"weight": nan_wt})])
        assert edges_equal(
            nx.max_weight_matching(G_blossom, maxcardinality=False),
            {(0, 1), (2, 3)},
        )
        assert edges_equal(
            nx.max_weight_matching(G_blossom, maxcardinality=True),
            {(0, 1), (2, 3)},
        )
        assert edges_equal(
            nx.min_weight_matching(G_blossom),
            {(0, 1), (2, 3)},
        )
        G_blossom_nan_first = nx.Graph([(3, 4, {"weight": nan_wt}), *blossom_edges])
        assert edges_equal(
            nx.max_weight_matching(G_blossom_nan_first, maxcardinality=False),
            {(0, 1), (2, 3)},
        )

    def test_decimal_weights_delta3_and_float_operation_trap(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            G = nx.Graph(
                [(0, 1, {"weight": Decimal("1")}), (2, 3, {"weight": Decimal("10")})]
            )
            assert edges_equal(nx.max_weight_matching(G), {(0, 1), (2, 3)})
            assert edges_equal(
                nx.max_weight_matching(G, maxcardinality=True), {(0, 1), (2, 3)}
            )
            assert edges_equal(nx.min_weight_matching(G), {(0, 1), (2, 3)})

            # Mixed int + Decimal must not produce float via int / 2 in delta3.
            G_mix = nx.Graph(
                [
                    (0, 1, {"weight": 10}),
                    (2, 3, {"weight": Decimal("1")}),
                    (4, 5, {"weight": 1}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G_mix), {(0, 1), (2, 3), (4, 5)})
            assert edges_equal(nx.min_weight_matching(G_mix), {(0, 1), (2, 3), (4, 5)})

            # Negative Decimal weights + blossom under FloatOperation trap.
            G_blossom = nx.Graph(
                [
                    (1, 2, {"weight": Decimal("8")}),
                    (1, 3, {"weight": Decimal("9")}),
                    (2, 3, {"weight": Decimal("10")}),
                    (3, 4, {"weight": Decimal("7")}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G_blossom), {(1, 2), (3, 4)})
            assert edges_equal(nx.min_weight_matching(G_blossom), {(1, 2), (3, 4)})

            G_neg = nx.Graph(
                [
                    (0, 1, {"weight": Decimal("-5")}),
                    (1, 2, {"weight": Decimal("-1")}),
                    (2, 3, {"weight": Decimal("-5")}),
                    (3, 0, {"weight": Decimal("-1")}),
                ]
            )
            assert nx.max_weight_matching(G_neg) == set()
            assert edges_equal(
                nx.max_weight_matching(G_neg, maxcardinality=True), {(1, 2), (3, 0)}
            )
            assert edges_equal(nx.min_weight_matching(G_neg), {(0, 1), (2, 3)})

    def test_decimal_multiscale_weights_and_float_operation_trap(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True

            # Large Decimal edge must not absorb smaller positive Decimal edges.
            G = nx.Graph(
                [
                    (0, 1, {"weight": Decimal("1e30")}),
                    (2, 3, {"weight": Decimal("0")}),
                    (3, 4, {"weight": Decimal("1")}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G), {(0, 1), (3, 4)})
            assert edges_equal(
                nx.max_weight_matching(G, maxcardinality=True), {(0, 1), (3, 4)}
            )
            assert edges_equal(nx.min_weight_matching(G), {(0, 1), (2, 3)})

            # 4-cycle with 0/1 Decimal weights alongside 1e30 edge.
            G2 = nx.Graph(
                [
                    (0, 1, {"weight": Decimal("0")}),
                    (1, 2, {"weight": Decimal("1")}),
                    (2, 3, {"weight": Decimal("0")}),
                    (3, 0, {"weight": Decimal("1")}),
                    (4, 5, {"weight": Decimal("1e30")}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G2), {(1, 2), (3, 0), (4, 5)})
            assert edges_equal(
                nx.max_weight_matching(G2, maxcardinality=True),
                {(1, 2), (3, 0), (4, 5)},
            )
            assert edges_equal(nx.min_weight_matching(G2), {(0, 1), (2, 3), (4, 5)})

            G2_neg_big = G2.copy()
            G2_neg_big[4][5]["weight"] = Decimal("-1e30")
            assert edges_equal(
                nx.min_weight_matching(G2_neg_big), {(0, 1), (2, 3), (4, 5)}
            )

            # Decimal beyond float64 range (1e400) mixed with int weights.
            G_400 = nx.Graph(
                [
                    (0, 1, {"weight": 0}),
                    (1, 2, {"weight": Decimal("1")}),
                    (2, 3, {"weight": 0}),
                    (3, 0, {"weight": Decimal("1")}),
                    (4, 5, {"weight": Decimal("1e400")}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G_400), {(1, 2), (3, 0), (4, 5)})
            assert edges_equal(
                nx.max_weight_matching(G_400, maxcardinality=True),
                {(1, 2), (3, 0), (4, 5)},
            )
            assert edges_equal(nx.min_weight_matching(G_400), {(0, 1), (2, 3), (4, 5)})

            # 31-digit Decimals (> default prec=28) must not lose low digits in min_weight_matching.
            lo = Decimal("1000000000000000000000000000001")
            hi = Decimal("1000000000000000000000000000002")
            G_prec = nx.Graph(
                [
                    (0, 1, {"weight": lo}),
                    (1, 2, {"weight": hi}),
                    (2, 3, {"weight": lo}),
                    (3, 0, {"weight": hi}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G_prec), {(1, 2), (3, 0)})
            assert edges_equal(nx.min_weight_matching(G_prec), {(0, 1), (2, 3)})

            # Ultra-huge Decimal exponent (>1000) handled via widened localcontext.
            G_huge = nx.Graph(
                [
                    (0, 1, {"weight": Decimal("0")}),
                    (1, 2, {"weight": Decimal("1")}),
                    (2, 3, {"weight": Decimal("0")}),
                    (3, 0, {"weight": Decimal("1")}),
                    (4, 5, {"weight": Decimal("1e5000")}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G_huge), {(1, 2), (3, 0), (4, 5)})
            assert edges_equal(
                nx.max_weight_matching(G_huge, maxcardinality=True),
                {(1, 2), (3, 0), (4, 5)},
            )
            assert edges_equal(nx.min_weight_matching(G_huge), {(0, 1), (2, 3), (4, 5)})

    def test_fraction_weights_large_and_high_precision_delta3(self):
        # Large Fraction exceeding float64 range must not raise OverflowError in delta3.
        G_big = nx.Graph(
            [
                (0, 1, {"weight": Fraction(10**400, 3)}),
                (2, 3, {"weight": Fraction(10**400, 1)}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_big), {(0, 1), (2, 3)})
        assert edges_equal(nx.min_weight_matching(G_big), {(0, 1), (2, 3)})

        # Mixed large Fraction + default int weight.
        G_big_mix = nx.Graph(
            [
                (0, 1, {"weight": Fraction(10**400, 3)}),
                (2, 3, {}),
                (4, 5, {"weight": 10**400}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_big_mix), {(0, 1), (2, 3), (4, 5)})

        # High-precision Fractions differing by 1/3 at 10**20 scale alongside 10**21.
        base = Fraction(10**20)
        G_prec = nx.Graph(
            [
                (0, 1, {"weight": base + Fraction(1, 3)}),
                (1, 2, {"weight": base + Fraction(2, 3)}),
                (2, 3, {"weight": base + Fraction(1, 3)}),
                (3, 0, {"weight": base + Fraction(2, 3)}),
                (4, 5, {"weight": Fraction(10**21)}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_prec), {(1, 2), (3, 0), (4, 5)})
        assert edges_equal(nx.min_weight_matching(G_prec), {(0, 1), (2, 3), (4, 5)})

    def test_large_finite_float_and_numpy_narrow_float_no_overflow(self):
        # Finite float64 near 1e308 must not overflow slack to nan and return set().
        G_f64 = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1.2e308}),
                (2, 3, {"weight": 1e308}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_f64), {(0, 1), (2, 3)})
        assert edges_equal(
            nx.max_weight_matching(G_f64, maxcardinality=True), {(0, 1), (2, 3)}
        )
        assert edges_equal(nx.min_weight_matching(G_f64), {(0, 1), (2, 3)})

        # Finite float64 near 1e308 alongside a NaN edge (without inf).
        G_f64_nan = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1.2e308}),
                (2, 3, {"weight": 1e308}),
                (3, 4, {"weight": math.nan}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_f64_nan), {(0, 1), (2, 3)})

        np = pytest.importorskip("numpy")
        for dtype, lo, hi in (
            (np.float16, 40000, 50000),
            (np.float32, 2e38, 2.5e38),
            (np.float64, 1e308, 1.2e308),
        ):
            G = nx.Graph(
                [
                    (0, 1, {"weight": dtype(lo)}),
                    (1, 2, {"weight": dtype(hi)}),
                    (2, 3, {"weight": dtype(lo)}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G), {(0, 1), (2, 3)})
            assert edges_equal(nx.min_weight_matching(G), {(0, 1), (2, 3)})

    def test_min_weight_matching_no_shift_cancellation_or_overflow(self):
        # Large unrelated edge 1e30 must not cancel 0.0 vs 1.0 differences.
        G_cancel = nx.Graph()
        G_cancel.add_weighted_edges_from(
            [
                (0, 1, 0.0),
                (1, 2, 1.0),
                (2, 3, 0.0),
                (3, 0, 1.0),
                (4, 5, 1e30),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G_cancel), {(0, 1), (2, 3), (4, 5)})

        # Extreme opposite-sign float64 weights must not overflow (max_w + 1) - w.
        G_ovf = nx.Graph()
        G_ovf.add_weighted_edges_from(
            [
                (0, 1, -1e308),
                (1, 2, -9e307),
                (2, 3, -1e308),
                (3, 0, -9e307),
                (4, 5, 1e308),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G_ovf), {(0, 1), (2, 3), (4, 5)})

        np = pytest.importorskip("numpy")
        G_f16 = nx.Graph()
        G_f16.add_weighted_edges_from(
            [
                (0, 1, np.float16(-50000)),
                (1, 2, np.float16(-40000)),
                (2, 3, np.float16(-50000)),
                (3, 0, np.float16(-40000)),
                (4, 5, np.float16(40000)),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G_f16), {(0, 1), (2, 3), (4, 5)})

        # Fixed-width signed min / unsigned ints must not wrap on negation.
        G_int = nx.Graph()
        G_int.add_weighted_edges_from(
            [
                (0, 1, np.int8(-128)),
                (1, 2, np.int8(10)),
                (2, 3, np.uint8(5)),
                (3, 4, np.uint8(20)),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G_int), {(0, 1), (2, 3)})

    def test_max_weight_matching_negative_weights_with_nan_no_poisoning(self):
        G_first = nx.Graph()
        G_first.add_weighted_edges_from([(0, 1, math.nan), (2, 3, -5.0), (3, 4, -1.0)])
        G_last = nx.Graph()
        G_last.add_weighted_edges_from([(2, 3, -5.0), (3, 4, -1.0), (0, 1, math.nan)])
        for G in (G_first, G_last):
            m = nx.max_weight_matching(G, maxcardinality=True)
            assert nx.is_matching(G, m)
            m_edges = {frozenset(e) for e in m}
            assert frozenset((3, 4)) in m_edges
            assert frozenset((2, 3)) not in m_edges

    def test_multiscale_float_absorption_exact_matching(self):
        # Reproducer 2A: disjoint positive edge must not be dropped (must be maximal).
        G_2a = nx.Graph(
            [
                ("n0", "n1", {"weight": 1e16}),
                ("n2", "n3", {"weight": 1.0}),
                ("n0", "n0", {"weight": 1e18}),
            ]
        )
        m_2a = nx.max_weight_matching(G_2a)
        assert nx.is_maximal_matching(G_2a, m_2a)
        assert edges_equal(m_2a, {("n0", "n1"), ("n2", "n3")})
        assert edges_equal(
            nx.max_weight_matching(G_2a, maxcardinality=True),
            {("n0", "n1"), ("n2", "n3")},
        )
        assert edges_equal(nx.min_weight_matching(G_2a), {("n0", "n1"), ("n2", "n3")})

        # Reproducer 2B: connected 4-node graph must pick weight 1e16 + 1 over 1e16.
        G_2b = nx.Graph(
            [
                (0, 1, {"weight": 1e16}),
                (0, 3, {"weight": 1e16}),
                (1, 3, {"weight": 1e16}),
                (2, 3, {"weight": 1.0}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_2b), {(0, 1), (2, 3)})
        assert edges_equal(
            nx.max_weight_matching(G_2b, maxcardinality=True), {(0, 1), (2, 3)}
        )

        # Reproducer 2C: 4-cycle min_weight_matching & max_weight_matching at 1e18 scale.
        G_2c = nx.Graph(
            [
                (0, 1, {"weight": 1e18}),
                (2, 3, {"weight": 50.0}),
                (1, 2, {"weight": 1e18}),
                (0, 3, {"weight": 1.0}),
            ]
        )
        assert edges_equal(nx.min_weight_matching(G_2c), {(1, 2), (0, 3)})
        assert edges_equal(nx.max_weight_matching(G_2c), {(0, 1), (2, 3)})
        assert edges_equal(
            nx.max_weight_matching(G_2c, maxcardinality=True), {(0, 1), (2, 3)}
        )

        # Partial cancellation (610 vs 600 at 1e18: 2e18 + 600 != 2e18 yet diff 10 absorbed).
        G_partial = nx.Graph(
            [
                (0, 1, {"weight": 1e18}),
                (2, 3, {"weight": 610.0}),
                (1, 2, {"weight": 1e18}),
                (0, 3, {"weight": 600.0}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_partial), {(0, 1), (2, 3)})
        assert edges_equal(nx.min_weight_matching(G_partial), {(1, 2), (0, 3)})

        # Sub-2**53 multi-scale floats (1.0 vs 1e-16 and 1e-100 vs 1e-116).
        G_sub = nx.Graph(
            [
                ("a", "b", {"weight": 1.0}),
                ("c", "d", {"weight": 1e-16}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_sub), {("a", "b"), ("c", "d")})

        G_tiny = nx.Graph(
            [
                ("a", "b", {"weight": 1e-100}),
                ("c", "d", {"weight": 1e-116}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_tiny), {("a", "b"), ("c", "d")})

        # Multi-scale floats mixed with small int weights and negative weights.
        G_mix = nx.Graph(
            [
                (0, 1, {"weight": 1e18}),
                (2, 3, {"weight": 50}),
                (1, 2, {"weight": 1e18}),
                (0, 3, {"weight": 1}),
                (4, 5, {"weight": -1.0}),
                (6, 7, {"weight": 0.0}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_mix), {(0, 1), (2, 3)})
        assert edges_equal(
            nx.max_weight_matching(G_mix, maxcardinality=True),
            {(0, 1), (2, 3), (4, 5), (6, 7)},
        )
        assert edges_equal(
            nx.min_weight_matching(G_mix), {(1, 2), (0, 3), (4, 5), (6, 7)}
        )

    def test_multiscale_float_absorption_with_inf_nan_and_numpy(self):
        # Multi-scale float mixed with +inf, -inf, and NaN must not drop finite edge.
        G_inf = nx.Graph(
            [
                ("n0", "n1", {"weight": 1e16}),
                ("n2", "n3", {"weight": 1.0}),
                ("n4", "n5", {"weight": math.inf}),
            ]
        )
        assert edges_equal(
            nx.max_weight_matching(G_inf), {("n0", "n1"), ("n2", "n3"), ("n4", "n5")}
        )
        assert edges_equal(
            nx.max_weight_matching(G_inf, maxcardinality=True),
            {("n0", "n1"), ("n2", "n3"), ("n4", "n5")},
        )

        G_neginf = nx.Graph(
            [
                ("n0", "n1", {"weight": 1e16}),
                ("n2", "n3", {"weight": 1.0}),
                ("n4", "n5", {"weight": -math.inf}),
            ]
        )
        assert edges_equal(
            nx.max_weight_matching(G_neginf), {("n0", "n1"), ("n2", "n3")}
        )
        assert edges_equal(
            nx.max_weight_matching(G_neginf, maxcardinality=True),
            {("n0", "n1"), ("n2", "n3"), ("n4", "n5")},
        )

        G_nan = nx.Graph(
            [
                ("n0", "n1", {"weight": 1e16}),
                ("n2", "n3", {"weight": 1.0}),
                ("n4", "n5", {"weight": math.nan}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_nan), {("n0", "n1"), ("n2", "n3")})

        # Narrow NumPy float32 multi-scale absorption.
        np = pytest.importorskip("numpy")
        G_f32 = nx.Graph(
            [
                ("n0", "n1", {"weight": np.float32(1e16)}),
                ("n2", "n3", {"weight": np.float32(1.0)}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_f32), {("n0", "n1"), ("n2", "n3")})

    def test_multiscale_decimal_disjoint_and_inf_under_trap(self):
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            for big in (Decimal("1e30"), Decimal("1e5000")):
                G = nx.Graph(
                    [
                        ("n0", "n1", {"weight": big}),
                        ("n2", "n3", {"weight": Decimal("1")}),
                    ]
                )
                assert edges_equal(
                    nx.max_weight_matching(G), {("n0", "n1"), ("n2", "n3")}
                )
                assert edges_equal(
                    nx.max_weight_matching(G, maxcardinality=True),
                    {("n0", "n1"), ("n2", "n3")},
                )
                assert edges_equal(
                    nx.min_weight_matching(G), {("n0", "n1"), ("n2", "n3")}
                )

                G_inf = nx.Graph(
                    [
                        ("n0", "n1", {"weight": big}),
                        ("n2", "n3", {"weight": Decimal("1")}),
                        ("n4", "n5", {"weight": Decimal("Infinity")}),
                    ]
                )
                assert edges_equal(
                    nx.max_weight_matching(G_inf),
                    {("n0", "n1"), ("n2", "n3"), ("n4", "n5")},
                )

    def test_uniform_large_float_avoids_fraction_fallback(self, monkeypatch):
        from random import Random

        from networkx.algorithms import matching as matching_mod

        orig_to_exact = matching_mod._to_exact_fin
        exact_calls = 0

        def spy_to_exact(wt):
            nonlocal exact_calls
            exact_calls += 1
            return orig_to_exact(wt)

        monkeypatch.setattr(matching_mod, "_to_exact_fin", spy_to_exact)

        # Pure-float uniform [1e16, 2e16] graph has no scale separation,
        # no int weights, and no overflow risk, so it must stay on float64.
        rng = Random(42)
        G_f16 = nx.erdos_renyi_graph(30, 0.35, seed=42)
        for u, v in G_f16.edges():
            G_f16[u][v]["weight"] = rng.uniform(1e16, 2e16)

        exact_calls = 0
        m_f16 = nx.max_weight_matching(G_f16)
        assert exact_calls == 0
        assert nx.is_matching(G_f16, m_f16)

        exact_calls = 0
        m_f16_min = nx.min_weight_matching(G_f16)
        assert exact_calls == 0
        assert nx.is_matching(G_f16, m_f16_min)

        # Mixed int + float near 2**52 must still use exact arithmetic to preserve
        # unit integer differences.
        base = 1 << 52
        G_mix_int_f = nx.Graph(
            [
                (0, 1, {"weight": base + 1}),
                (1, 2, {"weight": base}),
                (2, 3, {"weight": base + 1}),
                (3, 0, {"weight": float(base)}),
            ]
        )
        assert edges_equal(nx.max_weight_matching(G_mix_int_f), {(0, 1), (2, 3)})
        assert edges_equal(nx.min_weight_matching(G_mix_int_f), {(1, 2), (3, 0)})

    def test_ordinary_decimal_avoids_fraction_fallback(self, monkeypatch):
        from random import Random

        from networkx.algorithms import matching as matching_mod

        orig_to_exact = matching_mod._to_exact_fin
        exact_calls = 0

        def spy_to_exact(wt):
            nonlocal exact_calls
            exact_calls += 1
            return orig_to_exact(wt)

        monkeypatch.setattr(matching_mod, "_to_exact_fin", spy_to_exact)

        # Ordinary 4-dp Decimal graph (with blossoms, negative weights, and
        # FloatOperation trap ON) must run native Decimal without Fraction fallback
        # and match exact Fraction ground truth.
        G_dec = nx.erdos_renyi_graph(24, 0.35, seed=99)
        G_frac = nx.Graph()
        rng_d = Random(99)
        for u, v in G_dec.edges():
            raw = rng_d.randint(-20000, 20000)
            wd = Decimal(raw) / Decimal(10000)
            G_dec[u][v]["weight"] = wd
            G_frac.add_edge(u, v, weight=Fraction(raw, 10000))

        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            for mc in (False, True):
                exact_calls = 0
                m_dec = nx.max_weight_matching(G_dec, maxcardinality=mc)
                assert exact_calls == 0
                m_frac = nx.max_weight_matching(G_frac, maxcardinality=mc)
                w_dec = sum(Fraction(G_dec[u][v]["weight"]) for u, v in m_dec)
                w_frac = sum(G_frac[u][v]["weight"] for u, v in m_frac)
                assert w_dec == w_frac
                if mc:
                    assert len(m_dec) == len(m_frac)

            exact_calls = 0
            m_dec_min = nx.min_weight_matching(G_dec)
            assert exact_calls == 0
            m_frac_min = nx.min_weight_matching(G_frac)
            w_dec_min = sum(Fraction(G_dec[u][v]["weight"]) for u, v in m_dec_min)
            w_frac_min = sum(G_frac[u][v]["weight"] for u, v in m_frac_min)
            assert len(m_dec_min) == len(m_frac_min)
            assert w_dec_min == w_frac_min

            # Narrow Decimal context precision (prec=6) and zero with extreme
            # negative exponent (0E-50) must still yield exact matching.
            ctx.prec = 6
            G_narrow = nx.Graph(
                [
                    (0, 1, {"weight": Decimal("1000000.0001")}),
                    (1, 2, {"weight": Decimal("1000000.0002")}),
                    (2, 3, {"weight": Decimal("1000000.0001")}),
                    (3, 0, {"weight": Decimal("1000000.0002")}),
                    (4, 5, {"weight": Decimal("0E-50")}),
                ]
            )
            assert edges_equal(nx.max_weight_matching(G_narrow), {(1, 2), (3, 0)})
            assert edges_equal(
                nx.max_weight_matching(G_narrow, maxcardinality=True),
                {(1, 2), (3, 0), (4, 5)},
            )
            assert edges_equal(
                nx.min_weight_matching(G_narrow), {(0, 1), (2, 3), (4, 5)}
            )


class TestIsMatching:
    """Unit tests for the
    :func:`~networkx.algorithms.matching.is_matching` function.

    """

    def test_dict(self):
        G = nx.path_graph(4)
        assert nx.is_matching(G, {0: 1, 1: 0, 2: 3, 3: 2})

    def test_empty_matching(self):
        G = nx.path_graph(4)
        assert nx.is_matching(G, set())

    def test_single_edge(self):
        G = nx.path_graph(4)
        assert nx.is_matching(G, {(1, 2)})

    def test_edge_order(self):
        G = nx.path_graph(4)
        assert nx.is_matching(G, {(0, 1), (2, 3)})
        assert nx.is_matching(G, {(1, 0), (2, 3)})
        assert nx.is_matching(G, {(0, 1), (3, 2)})
        assert nx.is_matching(G, {(1, 0), (3, 2)})

    def test_valid_matching(self):
        G = nx.path_graph(4)
        assert nx.is_matching(G, {(0, 1), (2, 3)})

    def test_selfloops(self):
        G = nx.path_graph(4)
        # selfloop edge not in G
        assert not nx.is_matching(G, {(0, 0), (1, 2), (2, 3)})
        # selfloop edge in G
        G.add_edge(0, 0)
        assert not nx.is_matching(G, {(0, 0), (1, 2)})

    def test_invalid_matching(self):
        G = nx.path_graph(4)
        assert not nx.is_matching(G, {(0, 1), (1, 2), (2, 3)})

    def test_invalid_edge(self):
        G = nx.path_graph(4)
        assert not nx.is_matching(G, {(0, 3), (1, 2)})

        G = nx.DiGraph(G.edges)
        assert nx.is_matching(G, {(0, 1)})
        assert not nx.is_matching(G, {(1, 0)})


class TestIsMaximalMatching:
    """Unit tests for the
    :func:`~networkx.algorithms.matching.is_maximal_matching` function.

    """

    def test_dict(self):
        G = nx.path_graph(4)
        assert nx.is_maximal_matching(G, {0: 1, 1: 0, 2: 3, 3: 2})

    def test_valid(self):
        G = nx.path_graph(4)
        assert nx.is_maximal_matching(G, {(0, 1), (2, 3)})

    def test_not_matching(self):
        G = nx.path_graph(4)
        assert not nx.is_maximal_matching(G, {(0, 1), (1, 2), (2, 3)})
        assert not nx.is_maximal_matching(G, {(0, 3)})
        G.add_edge(0, 0)
        assert not nx.is_maximal_matching(G, {(0, 0)})

    def test_not_maximal(self):
        G = nx.path_graph(4)
        assert not nx.is_maximal_matching(G, {(0, 1)})


class TestIsPerfectMatching:
    """Unit tests for the
    :func:`~networkx.algorithms.matching.is_perfect_matching` function.

    """

    def test_dict(self):
        G = nx.path_graph(4)
        assert nx.is_perfect_matching(G, {0: 1, 1: 0, 2: 3, 3: 2})

    def test_valid(self):
        G = nx.path_graph(4)
        assert nx.is_perfect_matching(G, {(0, 1), (2, 3)})

    def test_valid_not_path(self):
        G = nx.cycle_graph(4)
        G.add_edge(0, 4)
        G.add_edge(1, 4)
        G.add_edge(5, 2)

        assert nx.is_perfect_matching(G, {(1, 4), (0, 3), (5, 2)})

    def test_selfloops(self):
        G = nx.path_graph(4)
        # selfloop edge not in G
        assert not nx.is_perfect_matching(G, {(0, 0), (1, 2), (2, 3)})
        # selfloop edge in G
        G.add_edge(0, 0)
        assert not nx.is_perfect_matching(G, {(0, 0), (1, 2)})

    def test_not_matching(self):
        G = nx.path_graph(4)
        assert not nx.is_perfect_matching(G, {(0, 3)})
        assert not nx.is_perfect_matching(G, {(0, 1), (1, 2), (2, 3)})

    def test_maximal_but_not_perfect(self):
        G = nx.cycle_graph(4)
        G.add_edge(0, 4)
        G.add_edge(1, 4)

        assert not nx.is_perfect_matching(G, {(1, 4), (0, 3)})


class TestMaximalMatching:
    """Unit tests for the
    :func:`~networkx.algorithms.matching.maximal_matching`.

    """

    def test_valid_matching(self):
        edges = [(1, 2), (1, 5), (2, 3), (2, 5), (3, 4), (3, 6), (5, 6)]
        G = nx.Graph(edges)
        matching = nx.maximal_matching(G)
        assert nx.is_maximal_matching(G, matching)

    def test_single_edge_matching(self):
        # In the star graph, any maximal matching has just one edge.
        G = nx.star_graph(5)
        matching = nx.maximal_matching(G)
        assert 1 == len(matching)
        assert nx.is_maximal_matching(G, matching)

    def test_self_loops(self):
        # Create the path graph with two self-loops.
        G = nx.path_graph(3)
        G.add_edges_from([(0, 0), (1, 1)])
        matching = nx.maximal_matching(G)
        assert len(matching) == 1
        # The matching should never include self-loops.
        assert not any(u == v for u, v in matching)
        assert nx.is_maximal_matching(G, matching)

    def test_ordering(self):
        """Tests that a maximal matching is computed correctly
        regardless of the order in which nodes are added to the graph.

        """
        for nodes in permutations(range(3)):
            G = nx.Graph()
            G.add_nodes_from(nodes)
            G.add_edges_from([(0, 1), (0, 2)])
            matching = nx.maximal_matching(G)
            assert len(matching) == 1
            assert nx.is_maximal_matching(G, matching)
