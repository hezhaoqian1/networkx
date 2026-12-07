"""Test trophic levels, trophic differences and trophic coherence"""

import math
import warnings
from decimal import Decimal

import pytest

import networkx as nx

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def test_trophic_levels():
    """Trivial example"""
    G = nx.DiGraph()
    G.add_edge("a", "b")
    G.add_edge("b", "c")

    d = nx.trophic_levels(G)
    assert d == {"a": 1, "b": 2, "c": 3}


def test_trophic_levels_levine():
    """Example from Figure 5 in Stephen Levine (1980) J. theor. Biol. 83,
    195-207
    """
    S = nx.DiGraph()
    S.add_edge(1, 2, weight=1.0)
    S.add_edge(1, 3, weight=0.2)
    S.add_edge(1, 4, weight=0.8)
    S.add_edge(2, 3, weight=0.2)
    S.add_edge(2, 5, weight=0.3)
    S.add_edge(4, 3, weight=0.6)
    S.add_edge(4, 5, weight=0.7)
    S.add_edge(5, 4, weight=0.2)

    # save copy for later, test intermediate implementation details first
    S2 = S.copy()

    # drop nodes of in-degree zero
    z = [nid for nid, d in S.in_degree if d == 0]
    for nid in z:
        S.remove_node(nid)

    # find adjacency matrix
    q = nx.linalg.graphmatrix.adjacency_matrix(S).T

    # fmt: off
    expected_q = np.array([
        [0, 0, 0., 0],
        [0.2, 0, 0.6, 0],
        [0, 0, 0, 0.2],
        [0.3, 0, 0.7, 0]
    ])
    # fmt: on
    assert np.array_equal(q.todense(), expected_q)

    # must be square, size of number of nodes
    assert len(q.shape) == 2
    assert q.shape[0] == q.shape[1]
    assert q.shape[0] == len(S)

    nn = q.shape[0]

    i = np.eye(nn)
    n = np.linalg.inv(i - q)
    y = np.asarray(n) @ np.ones(nn)

    expected_y = np.array([1, 2.07906977, 1.46511628, 2.3255814])
    assert np.allclose(y, expected_y)

    expected_d = {1: 1, 2: 2, 3: 3.07906977, 4: 2.46511628, 5: 3.3255814}

    d = nx.trophic_levels(S2)

    for nid, level in d.items():
        expected_level = expected_d[nid]
        assert expected_level == pytest.approx(level, abs=1e-7)


def test_trophic_levels_simple():
    matrix_a = np.array([[0, 0], [1, 0]])
    G = nx.from_numpy_array(matrix_a, create_using=nx.DiGraph)
    d = nx.trophic_levels(G)
    assert d[0] == pytest.approx(2, abs=1e-7)
    assert d[1] == pytest.approx(1, abs=1e-7)


def test_trophic_levels_more_complex():
    # fmt: off
    matrix = np.array([
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
    d = nx.trophic_levels(G)
    expected_result = [1, 2, 3, 4]
    for ind in range(4):
        assert d[ind] == pytest.approx(expected_result[ind], abs=1e-7)

    # fmt: off
    matrix = np.array([
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
    d = nx.trophic_levels(G)

    expected_result = [1, 2, 2.5, 3.25]
    for ind in range(4):
        assert d[ind] == pytest.approx(expected_result[ind], abs=1e-7)


def test_trophic_levels_even_more_complex():
    # fmt: off
    # Another, bigger matrix
    matrix = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0]
    ])
    # Generated this linear system using pen and paper:
    K = np.array([
        [1, 0, -1, 0, 0],
        [0, 0.5, 0, -0.5, 0],
        [0, 0, 1, 0, 0],
        [0, -0.5, 0, 1, -0.5],
        [0, 0, 0, 0, 1],
    ])
    # fmt: on
    result_1 = np.ravel(np.linalg.inv(K) @ np.ones(5))
    G = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
    result_2 = nx.trophic_levels(G)

    for ind in range(5):
        assert result_1[ind] == pytest.approx(result_2[ind], abs=1e-7)


def test_trophic_levels_singular_matrix():
    """Should raise an error with graphs with only non-basal nodes"""
    matrix = np.identity(4)
    G = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
    with pytest.raises(nx.NetworkXError, match="no basal nodes"):
        nx.trophic_levels(G)


def test_trophic_levels_singular_with_basal():
    """Should fail to compute if there are any parts of the graph which are not
    reachable from any basal node (with in-degree zero).
    """
    G = nx.DiGraph()
    # a has in-degree zero
    G.add_edge("a", "b")

    # b is one level above a, c and d
    G.add_edge("c", "b")
    G.add_edge("d", "b")

    # c and d form a loop, neither are reachable from a
    G.add_edge("c", "d")
    G.add_edge("d", "c")

    with pytest.raises(nx.NetworkXError) as e:
        nx.trophic_levels(G)
    msg = (
        "Trophic levels are only defined for graphs where every node "
        + "has a path from a basal node (basal nodes are nodes with no "
        + "incoming edges)."
    )
    assert msg in str(e.value)

    # if self-loops are allowed, smaller example:
    G = nx.DiGraph()
    G.add_edge("a", "b")  # a has in-degree zero
    G.add_edge("c", "b")  # b is one level above a and c
    G.add_edge("c", "c")  # c has a self-loop
    with pytest.raises(nx.NetworkXError) as e:
        nx.trophic_levels(G)
    msg = (
        "Trophic levels are only defined for graphs where every node "
        + "has a path from a basal node (basal nodes are nodes with no "
        + "incoming edges)."
    )
    assert msg in str(e.value)


def test_trophic_differences():
    matrix_a = np.array([[0, 1], [0, 0]])
    G = nx.from_numpy_array(matrix_a, create_using=nx.DiGraph)
    diffs = nx.trophic_differences(G)
    assert diffs[(0, 1)] == pytest.approx(1, abs=1e-7)

    # fmt: off
    matrix_b = np.array([
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix_b, create_using=nx.DiGraph)
    diffs = nx.trophic_differences(G)

    assert diffs[(0, 1)] == pytest.approx(1, abs=1e-7)
    assert diffs[(0, 2)] == pytest.approx(1.5, abs=1e-7)
    assert diffs[(1, 2)] == pytest.approx(0.5, abs=1e-7)
    assert diffs[(1, 3)] == pytest.approx(1.25, abs=1e-7)
    assert diffs[(2, 3)] == pytest.approx(0.75, abs=1e-7)


def test_trophic_incoherence_parameter_no_cannibalism():
    matrix_a = np.array([[0, 1], [0, 0]])
    G = nx.from_numpy_array(matrix_a, create_using=nx.DiGraph)
    q = nx.trophic_incoherence_parameter(G, cannibalism=False)
    assert q == pytest.approx(0, abs=1e-7)

    # fmt: off
    matrix_b = np.array([
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix_b, create_using=nx.DiGraph)
    q = nx.trophic_incoherence_parameter(G, cannibalism=False)
    assert q == pytest.approx(np.std([1, 1.5, 0.5, 0.75, 1.25]), abs=1e-7)

    # fmt: off
    matrix_c = np.array([
        [0, 1, 1, 0],
        [0, 1, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix_c, create_using=nx.DiGraph)
    q = nx.trophic_incoherence_parameter(G, cannibalism=False)
    # Ignore the -link
    assert q == pytest.approx(np.std([1, 1.5, 0.5, 0.75, 1.25]), abs=1e-7)

    # no self-loops case
    # fmt: off
    matrix_d = np.array([
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix_d, create_using=nx.DiGraph)
    q = nx.trophic_incoherence_parameter(G, cannibalism=False)
    # Ignore the -link
    assert q == pytest.approx(np.std([1, 1.5, 0.5, 0.75, 1.25]), abs=1e-7)


def test_trophic_incoherence_parameter_cannibalism():
    matrix_a = np.array([[0, 1], [0, 0]])
    G = nx.from_numpy_array(matrix_a, create_using=nx.DiGraph)
    q = nx.trophic_incoherence_parameter(G, cannibalism=True)
    assert q == pytest.approx(0, abs=1e-7)

    # fmt: off
    matrix_b = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix_b, create_using=nx.DiGraph)
    q = nx.trophic_incoherence_parameter(G, cannibalism=True)
    assert q == pytest.approx(2, abs=1e-7)

    # fmt: off
    matrix_c = np.array([
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    # fmt: on
    G = nx.from_numpy_array(matrix_c, create_using=nx.DiGraph)
    q = nx.trophic_incoherence_parameter(G, cannibalism=True)
    # Ignore the -link
    assert q == pytest.approx(np.std([1, 1.5, 0.5, 0.75, 1.25]), abs=1e-7)


def test_no_basal_node():
    G = nx.DiGraph([(1, 2), (2, 3), (3, 1)])  # No basal node, should raise an error
    with pytest.raises(nx.NetworkXError, match="no basal node"):
        nx.trophic_levels(G)
    G.add_node(4)  # add basal node, but not connected
    with pytest.raises(nx.NetworkXError, match="every node .* path from a basal node"):
        nx.trophic_levels(G)


def test_trophic_levels_zero_and_cancelling_weights():
    G = nx.DiGraph([(0, 1, {"weight": 0}), (0, 2, {"weight": 1})])
    levels = nx.trophic_levels(G)
    assert levels == {0: 1, 1: 1, 2: pytest.approx(2.0, abs=1e-12)}
    diffs = nx.trophic_differences(G)
    assert diffs == {(0, 1): 0, (0, 2): pytest.approx(1.0, abs=1e-12)}
    assert nx.trophic_incoherence_parameter(G) == pytest.approx(0.5, abs=1e-12)

    MG = nx.MultiDiGraph(
        [(0, 1, {"weight": 1}), (0, 1, {"weight": -1}), (0, 2, {"weight": 1})]
    )
    mg_levels = nx.trophic_levels(MG)
    assert mg_levels == {0: 1, 1: 1, 2: pytest.approx(2.0, abs=1e-12)}
    mg_diffs = nx.trophic_differences(MG)
    assert mg_diffs == {
        (0, 1, 0): 0,
        (0, 1, 1): 0,
        (0, 2, 0): pytest.approx(1.0, abs=1e-12),
    }
    assert nx.trophic_incoherence_parameter(MG) == pytest.approx(
        np.std([0.0, 0.0, 1.0]), abs=1e-12
    )

    # Zero-weight back edge leaves node 0 with zero weighted in-degree (basal)
    G_back_zero = nx.DiGraph([(0, 1, {"weight": 1}), (1, 0, {"weight": 0})])
    assert nx.trophic_levels(G_back_zero) == {0: 1, 1: pytest.approx(2.0, abs=1e-12)}

    # Cycle only reachable via zero-weight edge is effectively unreachable
    G_unreachable_zero = nx.DiGraph(
        [(0, 1, {"weight": 0}), (1, 2, {"weight": 1}), (2, 1, {"weight": 1})]
    )
    with pytest.raises(nx.NetworkXError, match="every node .* path from a basal node"):
        nx.trophic_levels(G_unreachable_zero)

    # Empty graph has no basal nodes
    with pytest.raises(nx.NetworkXError, match="no basal node"):
        nx.trophic_levels(nx.DiGraph())


def test_trophic_levels_narrow_dtypes_and_invalid_weights():
    for dtype, val in [(np.int8, 100), (np.uint8, 200), (np.float16, 1.5)]:
        G = nx.DiGraph(
            [
                (0, 1, {"weight": dtype(val)}),
                (0, 2, {"weight": dtype(val)}),
                (1, 2, {"weight": dtype(val)}),
            ]
        )
        levels = nx.trophic_levels(G)
        assert levels[0] == 1
        assert levels[1] == pytest.approx(2.0, abs=1e-12)
        assert levels[2] == pytest.approx(2.5, abs=1e-12)

        MG = nx.MultiDiGraph(
            [
                (0, 1, {"weight": dtype(val)}),
                (0, 1, {"weight": dtype(val)}),
                (1, 2, {"weight": dtype(val)}),
            ]
        )
        mg_levels = nx.trophic_levels(MG)
        assert mg_levels[0] == 1
        assert mg_levels[1] == pytest.approx(2.0, abs=1e-12)
        assert mg_levels[2] == pytest.approx(3.0, abs=1e-12)

    for bad_weight in (
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        Decimal("sNaN"),
    ):
        G_bad = nx.DiGraph([(0, 1, {"weight": bad_weight})])
        with pytest.raises(nx.NetworkXError):
            nx.trophic_levels(G_bad)


def test_trophic_levels_extreme_scales_and_decimal():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for val in (1e308, 1e-200, 1e-320, 5e-324, Decimal("1.5")):
            G = nx.DiGraph(
                [
                    (0, 2, {"weight": val}),
                    (1, 2, {"weight": val}),
                    (2, 2, {"weight": val}),
                ]
            )
            levels = nx.trophic_levels(G)
            assert levels[0] == 1
            assert levels[1] == 1
            assert levels[2] == pytest.approx(2.5, abs=1e-12)

        # Mixed-scale rows must be prescaled independently per row
        for small_val in (1e-100, 5e-324):
            G_mixed = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (0, 2, {"weight": small_val}),
                ]
            )
            levels = nx.trophic_levels(G_mixed)
            assert levels == {0: 1, 1: 2.0, 2: 2.0}


def test_trophic_weight_none_ignores_none_key_attr():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        G_plain = nx.DiGraph([(0, 1), (0, 2), (1, 2)])
        G_none = nx.DiGraph(
            [
                (0, 1, {None: 5}),
                (0, 2, {None: 0}),
                (1, 2, {None: "ignored"}),
            ]
        )
        assert nx.trophic_levels(G_none, weight=None) == pytest.approx(
            nx.trophic_levels(G_plain, weight=None), abs=1e-12
        )
        assert nx.trophic_differences(G_none, weight=None) == pytest.approx(
            nx.trophic_differences(G_plain, weight=None), abs=1e-12
        )
        assert nx.trophic_incoherence_parameter(G_none, weight=None) == pytest.approx(
            nx.trophic_incoherence_parameter(G_plain, weight=None), abs=1e-12
        )

        # Parallel edge multiplicity must be preserved on MultiDiGraph
        MG_plain = nx.MultiDiGraph([(0, 1), (0, 2), (0, 2), (1, 2)])
        MG_none = nx.MultiDiGraph(
            [
                (0, 1, {None: 5}),
                (0, 2, {None: "ignored"}),
                (0, 2, {None: 0}),
                (1, 2, {None: float("nan")}),
            ]
        )
        expected_mg = nx.trophic_levels(MG_plain, weight=None)
        actual_mg = nx.trophic_levels(MG_none, weight=None)
        assert expected_mg[2] == pytest.approx(7 / 3, abs=1e-12)
        for node in MG_plain:
            assert actual_mg[node] == pytest.approx(expected_mg[node], abs=1e-12)


def test_trophic_levels_key_order_and_empty_incoherence_warning_free():
    # Basal nodes come first in nodelist order, followed by non-basal nodes
    G_chain = nx.DiGraph([(1, 2), (0, 1)])
    levels_chain = nx.trophic_levels(G_chain)
    assert list(levels_chain.keys()) == [0, 1, 2]
    assert levels_chain == {0: 1, 1: 2.0, 2: 3.0}

    G_two_basal = nx.DiGraph([(2, 3), (1, 3), (0, 2)])
    assert list(nx.trophic_levels(G_two_basal).keys()) == [1, 0, 2, 3]

    # Empty diffs after removing self-loops or on edgeless graph must return nan warning-free
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert math.isnan(
            nx.trophic_incoherence_parameter(nx.DiGraph([(0, 0)]), cannibalism=False)
        )
        G_edgeless = nx.DiGraph()
        G_edgeless.add_nodes_from([0, 1])
        assert math.isnan(
            nx.trophic_incoherence_parameter(G_edgeless, cannibalism=False)
        )
        assert math.isnan(
            nx.trophic_incoherence_parameter(G_edgeless, cannibalism=True)
        )


def test_trophic_levels_heavy_self_loop():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Heavy self-loop 1e16: 1.0 - a_ii / rowsum_i cancels to 0.0 naively
        G16 = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 1, {"weight": 1e16})])
        levels16 = nx.trophic_levels(G16)
        assert levels16[0] == 1
        assert levels16[1] == pytest.approx(1e16 + 2.0, rel=1e-12)

        # Self-loop 1e14: avoids 0.08% catastrophic cancellation loss
        G14 = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 1, {"weight": 1e14})])
        levels14 = nx.trophic_levels(G14)
        assert levels14[0] == 1
        assert levels14[1] == pytest.approx(1e14 + 2.0, rel=1e-12)

        # Downstream node above a heavy self-loop node
        G_chain = nx.DiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 1, {"weight": 1e16}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        levels_chain = nx.trophic_levels(G_chain)
        assert levels_chain[0] == 1
        assert levels_chain[1] == pytest.approx(1e16 + 2.0, rel=1e-12)
        assert levels_chain[2] == pytest.approx(1e16 + 3.0, rel=1e-12)

        # Genuinely unreachable self-loop must still raise NetworkXError
        G_unreach = nx.DiGraph([(0, 1), (2, 2)])
        with pytest.raises(nx.NetworkXError, match="path from a basal node"):
            nx.trophic_levels(G_unreach)


def test_trophic_levels_multidigraph_extreme_parallel_weights():
    from fractions import Fraction

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # MultiDiGraph with parallel 1e308 edges must rescale per target before summing
        MG = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
            ]
        )
        mg_levels = nx.trophic_levels(MG)
        assert mg_levels[0] == 1
        assert mg_levels[1] == pytest.approx(2.0, abs=1e-12)
        assert mg_levels[2] == pytest.approx(8.0 / 3.0, abs=1e-12)

        # MultiDiGraph with parallel 1e308 self-loops + basal edge
        MG_loop = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e300}),
                (1, 1, {"weight": 1e308}),
                (1, 1, {"weight": 1e308}),
            ]
        )
        mg_loop_levels = nx.trophic_levels(MG_loop)
        assert mg_loop_levels[0] == 1
        assert mg_loop_levels[1] == pytest.approx(2e8 + 2.0, rel=1e-12)

        # MultiDiGraph with mixed row scales (1e308 on target 1, 5e-324 on target 2)
        MG_mixed = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 5e-324}),
                (0, 2, {"weight": 5e-324}),
                (1, 2, {"weight": 5e-324}),
            ]
        )
        mg_mixed_levels = nx.trophic_levels(MG_mixed)
        assert mg_mixed_levels[0] == 1
        assert mg_mixed_levels[1] == pytest.approx(2.0, abs=1e-12)
        assert mg_mixed_levels[2] == pytest.approx(7.0 / 3.0, abs=1e-12)

        # Cancelling parallel (+1e308, -1e308) pair must not crush tiny incoming edge
        MG_cancel = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": -1e308}),
                (2, 1, {"weight": 1e-20}),
            ]
        )
        levels_cancel = nx.trophic_levels(MG_cancel)
        assert levels_cancel[0] == 1
        assert levels_cancel[2] == 1
        assert levels_cancel[1] == pytest.approx(2.0, abs=1e-12)

        # Same-pair overflowing cancellation + tiny residual preserves incoming edge
        MG_cancel_same = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": -1e308}),
                (0, 1, {"weight": -1e308}),
                (0, 1, {"weight": 1e-20}),
            ]
        )
        levels_cancel_same = nx.trophic_levels(MG_cancel_same)
        assert levels_cancel_same[0] == 1
        assert levels_cancel_same[1] == pytest.approx(2.0, abs=1e-12)

        # Combined parallel 1e308+1e308, cancelling (+1e308,-1e308)+1e-20, and 1e16 self-loop
        MG_combo = nx.MultiDiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (0, 2, {"weight": 1e308}),
                (0, 2, {"weight": -1e308}),
                (1, 2, {"weight": 1e-20}),
                (2, 2, {"weight": 1e-4}),
            ]
        )
        levels_combo = nx.trophic_levels(MG_combo)
        assert levels_combo[0] == 1
        assert levels_combo[1] == pytest.approx(2.0, abs=1e-12)
        assert levels_combo[2] == pytest.approx(1e16 + 3.0, rel=1e-12)

        # MultiDiGraph with Decimal and Fraction weights
        for val in (Decimal("1.5"), Fraction(3, 2)):
            MG_exact = nx.MultiDiGraph(
                [
                    (0, 1, {"weight": val}),
                    (0, 1, {"weight": val}),
                    (1, 2, {"weight": val}),
                ]
            )
            assert nx.trophic_levels(MG_exact) == {
                0: 1,
                1: pytest.approx(2.0, abs=1e-12),
                2: pytest.approx(3.0, abs=1e-12),
            }

        # MultiDiGraph invalid parallel weight raises NetworkXError
        for bad_w in (float("nan"), float("inf"), None, Decimal("sNaN")):
            MG_bad = nx.MultiDiGraph(
                [(0, 1, {"weight": 1.0}), (0, 1, {"weight": bad_w})]
            )
            with pytest.raises(nx.NetworkXError):
                nx.trophic_levels(MG_bad)

        # Edgeless DiGraph (all nodes basal, nn == 0)
        G_basal = nx.DiGraph()
        G_basal.add_nodes_from([0, 1])
        assert nx.trophic_levels(G_basal) == {0: 1, 1: 1}


def test_trophic_levels_rejects_negative_net_weights():
    # Cancelled non-basal node (in-weights +1 and -1) must raise rather than
    # misclassifying node 2 as basal.
    G_cancel_node = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 2, {"weight": 1}),
            (1, 2, {"weight": -1}),
        ]
    )
    with pytest.raises(nx.NetworkXError, match="negative"):
        nx.trophic_levels(G_cancel_node)
    with pytest.raises(nx.NetworkXError, match="negative"):
        nx.trophic_differences(G_cancel_node)
    with pytest.raises(nx.NetworkXError, match="negative"):
        nx.trophic_incoherence_parameter(G_cancel_node)

    # Negative edge weight producing trophic level < 1
    G_neg_level = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 2, {"weight": 1}),
            (1, 2, {"weight": -0.8}),
        ]
    )
    with pytest.raises(nx.NetworkXError, match="negative"):
        nx.trophic_levels(G_neg_level)

    # MultiDiGraph with net-negative parallel edges
    MG_neg = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 1}),
            (0, 1, {"weight": -2}),
            (0, 2, {"weight": 1}),
        ]
    )
    with pytest.raises(nx.NetworkXError, match="negative"):
        nx.trophic_levels(MG_neg)

    # Tiny negative net bundle alongside huge positive bundle must not underflow to -0.0
    MG_neg_tiny = nx.MultiDiGraph(
        [
            (0, 2, {"weight": 1e300}),
            (1, 2, {"weight": -1e-200}),
        ]
    )
    with pytest.raises(nx.NetworkXError, match="negative"):
        nx.trophic_levels(MG_neg_tiny)

    # MultiDiGraph with mixed-sign parallel edges summing to strictly positive succeeds
    MG_pos = nx.MultiDiGraph(
        [
            (0, 1, {"weight": 3}),
            (0, 1, {"weight": -1}),
            (1, 2, {"weight": 1}),
        ]
    )
    assert nx.trophic_levels(MG_pos) == {
        0: 1,
        1: pytest.approx(2.0, abs=1e-12),
        2: pytest.approx(3.0, abs=1e-12),
    }
