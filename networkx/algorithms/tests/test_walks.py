"""Unit tests for the :mod:`networkx.algorithms.walks` module."""

from decimal import Decimal
from itertools import islice

import pytest

import networkx as nx


class TestNumberOfWalks:
    @classmethod
    def setup_class(cls):
        pytest.importorskip("numpy")
        pytest.importorskip("scipy")

    def test_directed(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        num_walks = nx.number_of_walks(G, 3)
        expected = {0: {0: 1, 1: 0, 2: 0}, 1: {0: 0, 1: 1, 2: 0}, 2: {0: 0, 1: 0, 2: 1}}
        assert num_walks == expected

    def test_undirected(self):
        G = nx.cycle_graph(3)
        num_walks = nx.number_of_walks(G, 3)
        expected = {0: {0: 2, 1: 3, 2: 3}, 1: {0: 3, 1: 2, 2: 3}, 2: {0: 3, 1: 3, 2: 2}}
        assert num_walks == expected

    def test_non_integer_nodes(self):
        G = nx.DiGraph([("A", "B"), ("B", "C"), ("C", "A")])
        num_walks = nx.number_of_walks(G, 2)
        expected = {
            "A": {"A": 0, "B": 0, "C": 1},
            "B": {"A": 1, "B": 0, "C": 0},
            "C": {"A": 0, "B": 1, "C": 0},
        }
        assert num_walks == expected

    def test_zero_length(self):
        G = nx.cycle_graph(3)
        num_walks = nx.number_of_walks(G, 0)
        expected = {0: {0: 1, 1: 0, 2: 0}, 1: {0: 0, 1: 1, 2: 0}, 2: {0: 0, 1: 0, 2: 1}}
        assert num_walks == expected

    def test_negative_length_exception(self):
        G = nx.cycle_graph(3)
        with pytest.raises(ValueError):
            nx.number_of_walks(G, -1)

    def test_hidden_weight_attr(self):
        G = nx.cycle_graph(3)
        G.add_edge(1, 2, weight=5)
        num_walks = nx.number_of_walks(G, 3)
        expected = {0: {0: 2, 1: 3, 2: 3}, 1: {0: 3, 1: 2, 2: 3}, 2: {0: 3, 1: 3, 2: 2}}
        assert num_walks == expected

    def test_int64_overflow_complete_graph(self):
        G = nx.complete_graph(10)
        walks = nx.number_of_walks(G, 21)
        assert walks[0][1] == 10941898913151235921
        assert walks[0][0] == 10941898913151235920
        assert type(walks[0][1]) is int

    def test_int64_overflow_karate_club(self):
        G = nx.karate_club_graph()
        walks = nx.number_of_walks(G, 24)
        assert walks[0][0] > (1 << 63)
        assert all(
            v >= 0 and type(v) is int for row in walks.values() for v in row.values()
        )

    def test_empty_graph(self):
        G = nx.Graph()
        assert nx.number_of_walks(G, 0) == {}
        assert nx.number_of_walks(G, 3) == {}
        with pytest.raises(ValueError):
            nx.number_of_walks(G, -1)
        with pytest.raises(ValueError):
            nx.number_of_walks(G, 1.5)

    def test_edgeless_graph_returns_int(self):
        G = nx.empty_graph(2)
        walks = nx.number_of_walks(G, 0)
        assert walks == {0: {0: 1, 1: 0}, 1: {0: 0, 1: 1}}
        assert all(type(v) is int for row in walks.values() for v in row.values())

    @pytest.mark.parametrize("walk_length", [1.5, 2.0, float("nan")])
    def test_non_integer_walk_length_raises(self, walk_length):
        G = nx.cycle_graph(3)
        with pytest.raises(ValueError):
            nx.number_of_walks(G, walk_length)

    def test_multigraph_and_self_loops(self):
        MG = nx.MultiGraph([(0, 1), (0, 1)])
        assert nx.number_of_walks(MG, 2) == {0: {0: 4, 1: 0}, 1: {0: 0, 1: 4}}

        MG_loop = nx.MultiGraph([(0, 0), (0, 0)])
        walks = nx.number_of_walks(MG_loop, 70)
        assert walks == {0: {0: 1 << 70}}
        assert type(walks[0][0]) is int

    def test_planar_embedding(self):
        for G in (nx.path_graph(4), nx.complete_graph(4)):
            is_planar, P = nx.check_planarity(G)
            assert is_planar
            for k in (0, 1, 2, 3, 5):
                expected = nx.number_of_walks(G, k)
                assert nx.number_of_walks(P, k) == expected
                assert nx.number_of_walks(P.copy(as_view=True), k) == expected


def test_random_walk_unweighted_reproducible():
    """Two runs with the same seed should produce identical unweighted walks."""
    G = nx.cycle_graph(5)
    walk_a = islice(nx.random_walk(G, start=0, seed=5), 6)
    walk_b = islice(nx.random_walk(G, start=0, seed=5), 6)
    assert list(walk_a) == list(walk_b)


def test_random_walk_unweighted_dead_end():
    """Unweighted walk should yield start and stop at a dead end."""
    G = nx.DiGraph([(0, 1), (1, 2), (2, 3)])
    walk = nx.random_walk(G, start=3)
    assert list(walk) == [3]


def test_random_walk_unweighted_directed():
    """Unweighted walk on a DiGraph should follow edge direction."""
    G = nx.DiGraph([(0, 1), (1, 2), (2, 2)])
    walk = islice(nx.random_walk(G, start=0, seed=0), 4)
    assert list(walk) == [0, 1, 2, 2]


def test_random_walk_omitted_start_raises_typeerror():
    """Omitting start should raise TypeError."""
    G = nx.cycle_graph(5)
    with pytest.raises(TypeError):
        nx.random_walk(G)


def test_random_walk_start_must_be_keyword():
    G = nx.path_graph(2)
    with pytest.raises(TypeError):
        nx.random_walk(G, 0)


def test_random_walk_missing_start_node_raises_nodenotfound():
    """Starting from a node not in the graph should raise NodeNotFound."""
    G = nx.path_graph(2)
    with pytest.raises(nx.NodeNotFound):
        list(nx.random_walk(G, start=3))


def test_random_walk_multigraph_not_implemented():
    G = nx.MultiGraph([(0, 1), (0, 1)])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.random_walk(G, start=0, seed=0)


def test_random_walk_weighted_reproducible():
    """Using the same integer seed should reproduce the same weighted walk."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=2)
    G.add_edge(1, 2, weight=1)
    walk_a = islice(nx.random_walk(G, start=0, weight="weight", seed=0), 4)
    walk_b = islice(nx.random_walk(G, start=0, weight="weight", seed=0), 4)
    assert list(walk_a) == list(walk_b)


def test_random_walk_weighted_with_generator_seed():
    """Using the same NumPy Generator seed should reproduce the same weighted walk."""
    np = pytest.importorskip("numpy")

    G = nx.Graph()
    G.add_edge(0, 1, weight=2)
    G.add_edge(0, 2, weight=1)
    seed = 7
    walk_a = islice(
        nx.random_walk(G, start=0, weight="weight", seed=np.random.default_rng(seed)),
        4,
    )
    walk_b = islice(
        nx.random_walk(G, start=0, weight="weight", seed=np.random.default_rng(seed)),
        4,
    )
    assert list(walk_a) == list(walk_b)


def test_random_walk_weighted_default_weight():
    """Missing weight attributes should default to weight 1."""
    G = nx.path_graph(3)
    H = nx.Graph()
    H.add_edge(0, 1, weight=1)
    H.add_edge(1, 2, weight=1)
    walk = islice(nx.random_walk(G, start=0, weight="weight", seed=1), 3)
    walk_with_attrs = islice(nx.random_walk(H, start=0, weight="weight", seed=1), 3)
    assert list(walk) == list(walk_with_attrs)


def test_random_walk_weighted_zero_weight_stops():
    """Zero-weight edges should halt the walk after yielding the start node."""
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=0)
    walk = nx.random_walk(G, start=0, weight="weight", seed=0)
    assert list(walk) == [0]


def test_random_walk_weighted_negative_weight_raises():
    """Negative weights should raise ValueError."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=-2)
    with pytest.raises(ValueError):
        list(islice(nx.random_walk(G, start=0, weight="weight", seed=0), 2))


def test_random_walk_unweighted_with_negative_weight_attr():
    """Negative weight attributes are ignored when no weight parameter is given."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=-5)
    # Should behave as unweighted and not raise
    walk = islice(nx.random_walk(G, start=0, seed=0), 2)
    assert list(walk) == [0, 1]


def test_random_walk_uint8_no_wraparound_halt():
    """Positive uint8 weights summing to 256 must not wrap to 0 and halt."""
    np = pytest.importorskip("numpy")
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=np.uint8(128))
    G.add_edge(0, 2, weight=np.uint8(128))
    walk = list(nx.random_walk(G, start=0, weight="weight", seed=0))
    assert len(walk) == 2
    assert walk[1] in {1, 2}


def test_random_walk_uint8_no_cumulative_bias():
    """Equal uint8(200) weights must not overflow cumulative sum into 100% bias."""
    np = pytest.importorskip("numpy")
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=np.uint8(200))
    G.add_edge(0, 2, weight=np.uint8(200))
    counts = {1: 0, 2: 0}
    for s in range(100):
        walk = list(nx.random_walk(G, start=0, weight="weight", seed=s))
        assert len(walk) == 2
        counts[walk[1]] += 1
    assert counts[1] > 25 and counts[2] > 25


def test_random_walk_float16_no_overflow():
    """Large float16 weights must not overflow to inf."""
    np = pytest.importorskip("numpy")
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=np.float16(50000))
    G.add_edge(0, 2, weight=np.float16(50000))
    walk = list(nx.random_walk(G, start=0, weight="weight", seed=0))
    assert len(walk) == 2
    assert walk[1] in {1, 2}


def test_random_walk_large_float_no_overflow():
    """Finite float weights whose sum exceeds float max must be rescaled safely."""
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=1e308)
    G.add_edge(0, 2, weight=1e308)
    visited = {
        list(nx.random_walk(G, start=0, weight="weight", seed=s))[1] for s in range(20)
    }
    assert visited == {1, 2}


def test_random_walk_subnormal_float_unbiased():
    """Equal subnormal float weights must remain unbiased (~50/50)."""
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=5e-324)
    G.add_edge(0, 2, weight=5e-324)
    count_1 = sum(
        list(nx.random_walk(G, start=0, weight="weight", seed=s))[1] == 1
        for s in range(200)
    )
    assert 70 < count_1 < 130


def test_random_walk_decimal_weights():
    """Decimal edge weights should work without TypeError."""
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=Decimal("1.5"))
    G.add_edge(0, 2, weight=Decimal("2.5"))
    visited = {
        list(nx.random_walk(G, start=0, weight="weight", seed=s))[1] for s in range(20)
    }
    assert visited == {1, 2}


@pytest.mark.parametrize(
    "bad_weight",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_random_walk_nonfinite_weights_raise(bad_weight):
    """NaN and infinite weights should raise ValueError."""
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=bad_weight)
    G.add_edge(0, 2, weight=1)
    with pytest.raises(ValueError):
        list(nx.random_walk(G, start=0, weight="weight", seed=0))
