"""Functions for splitting a network into two communities (finding a bipartition)."""

import math
import random
from decimal import Decimal
from fractions import Fraction
from numbers import Integral

import networkx as nx

__all__ = [
    "kernighan_lin_bisection",
    "spectral_modularity_bipartition",
    "greedy_node_swap_bipartition",
]

_DEC_HIGH_SCALE = Decimal("1e150")
_DEC_LOW_SCALE = Decimal("1e-150")


def _gt_magnitude(a, b):
    """Compare non-negative magnitudes without triggering ``decimal.FloatOperation``."""
    if isinstance(a, Decimal) and isinstance(b, float):
        return a > Decimal.from_float(b)
    if isinstance(a, float) and isinstance(b, Decimal):
        return Decimal.from_float(a) > b
    return a > b


def _is_extreme_scale(val):
    """Return True if positive magnitude ``val`` exceeds float64-safe scale bounds."""
    if isinstance(val, Decimal):
        return val > _DEC_HIGH_SCALE or (0 < val < _DEC_LOW_SCALE)
    return val > 1e150 or 0 < val < 1e-150


def _to_finite_weight(w):
    t = type(w)
    if t is int:
        return w
    if t is float:
        if not math.isfinite(w):
            raise nx.NetworkXError("Edge weights must be finite numbers.")
        return w
    if isinstance(w, Decimal):
        if not w.is_finite():
            raise nx.NetworkXError("Edge weights must be finite numbers.")
        return w
    if isinstance(w, Fraction):
        return w
    if isinstance(w, Integral):
        return int(w)
    try:
        is_finite = math.isfinite(w)
    except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
        raise nx.NetworkXError("Edge weights must be finite numbers.") from err
    if not is_finite:
        raise nx.NetworkXError("Edge weights must be finite numbers.")
    return float(w)


def _to_decimal(x):
    if isinstance(x, Decimal):
        return x
    if isinstance(x, float):
        return Decimal.from_float(x)
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(x)


def _div_to_float(w, scale):
    tw, ts = type(w), type(scale)
    if tw is ts:
        return float(w / scale)
    if (tw is int or tw is Decimal) and (ts is int or ts is Decimal):
        return float(w / scale)
    if (tw is int or tw is Fraction) and (ts is int or ts is Fraction):
        return float(w / scale)
    if isinstance(w, Decimal) or isinstance(scale, Decimal):
        return float(_to_decimal(w) / _to_decimal(scale))
    fw = Fraction(w) if isinstance(w, float) else w
    fs = Fraction(scale) if isinstance(scale, float) else scale
    return float(fw / fs)


def _sum_multigraph_weights(wts):
    if len(wts) == 1:
        return wts[0]
    try:
        total = sum(wts)
    except (TypeError, OverflowError):
        if any(isinstance(w, Decimal) for w in wts):
            total = sum((_to_decimal(w) for w in wts), Decimal(0))
        else:
            total = sum(Fraction(w) for w in wts)
    if isinstance(total, float) and not math.isfinite(total):
        total = sum(Fraction(w) for w in wts)
    elif isinstance(total, Decimal) and not total.is_finite():
        raise nx.NetworkXError("Edge weights must sum to a finite number.")
    return total


def _kernighan_lin_sweep(edge_info, side):
    """
    This is a modified form of Kernighan-Lin, which moves single nodes at a
    time, alternating between sides to keep the bisection balanced.  We keep
    two min-heaps of swap costs to make optimal-next-move selection fast.
    """
    heap0, heap1 = cost_heaps = nx.utils.BinaryHeap(), nx.utils.BinaryHeap()
    # we use heap methods insert, pop, and get
    for u, nbrs in edge_info.items():
        cost_u = sum(wt if side[v] else -wt for v, wt in nbrs.items())
        if side[u]:
            heap1.insert(u, cost_u)
        else:
            heap0.insert(u, -cost_u)

    def _update_heap_values(node):
        side_node = side[node]
        for nbr, wt in edge_info[node].items():
            side_nbr = side[nbr]
            if side_nbr == side_node:
                wt = -wt
            heap_nbr = cost_heaps[side_nbr]
            if nbr in heap_nbr:
                cost_nbr = heap_nbr.get(nbr) + 2 * wt
                # allow_increase lets us update a value already on the heap
                heap_nbr.insert(nbr, cost_nbr, allow_increase=True)

    i = 0
    totcost = 0
    while heap0 and heap1:
        u, cost_u = heap0.pop()
        _update_heap_values(u)
        v, cost_v = heap1.pop()
        _update_heap_values(v)
        totcost += cost_u + cost_v
        i += 1
        yield totcost, i, (u, v)


@nx.utils.not_implemented_for("directed")
@nx.utils.py_random_state(4)
@nx._dispatchable(edge_attrs="weight")
def kernighan_lin_bisection(G, partition=None, max_iter=10, weight="weight", seed=None):
    """Partition a graph into two blocks using the Kernighan–Lin algorithm.

    This algorithm partitions a network into two sets by iteratively
    swapping pairs of nodes to reduce the edge cut between the two sets.  The
    pairs are chosen according to a modified form of Kernighan-Lin [1]_, which
    moves nodes individually, alternating between sides to keep the bisection
    balanced.

    Kernighan-Lin is an approximate algorithm for maximal modularity bisection.
    In [2]_ they suggest that fine-tuned improvements can be made using
    greedy node swapping, (see `greedy_node_swap_bipartition`).
    The improvements are typically only a few percent of the modularity value.
    But they claim that can make a difference between a good and excellent method.
    This function does not perform any improvements. But you can do that yourself.

    Parameters
    ----------
    G : NetworkX graph
        Graph must be undirected.

    partition : tuple
        Pair of iterables containing an initial partition. If not
        specified, a random balanced partition is used.

    max_iter : int
        Maximum number of times to attempt swaps to find an
        improvement before giving up.

    weight : string or function (default: "weight")
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number or None to indicate a hidden edge.

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.
        Only used if partition is None

    Returns
    -------
    partition : tuple
        A pair of sets of nodes representing the bipartition.

    Raises
    ------
    NetworkXError
        If `partition` is not a valid partition of the nodes of the graph.

    References
    ----------
    .. [1] Kernighan, B. W.; Lin, Shen (1970).
       "An efficient heuristic procedure for partitioning graphs."
       *Bell Systems Technical Journal* 49: 291--307.
       Oxford University Press 2011.
    .. [2] M. E. J. Newman,
       "Modularity and community structure in networks",
       PNAS, 103 (23), p. 8577-8582,
       https://doi.org/10.1073/pnas.0601602103

    """
    nodes = list(G)

    if partition is None:
        seed.shuffle(nodes)
        mid = len(nodes) // 2
        A, B = nodes[:mid], nodes[mid:]
    else:
        try:
            A, B = partition
            A, B = list(A), list(B)
        except (TypeError, ValueError) as err:
            raise nx.NetworkXError("partition must be two sets") from err
        if not nx.community.is_partition(G, [A, B]):
            raise nx.NetworkXError("partition invalid")

    A = set(A)
    side = {node: (node in A) for node in nodes}

    # Using shortest_paths _weight_function with sum instead of min on multiedges
    if weight is None:
        if G.is_multigraph():

            def _multigraph_unweighted(u, v, d):
                return len(d)

            sum_weight = _multigraph_unweighted
        else:

            def _unweighted(u, v, d):
                return 1

            sum_weight = _unweighted
    elif callable(weight):

        def _callable_weight(u, v, d):
            wt = weight(u, v, d)
            return None if wt is None else _to_finite_weight(wt)

        sum_weight = _callable_weight
    elif G.is_multigraph():

        def _multigraph_weight(u, v, d):
            wts = [
                _to_finite_weight(wt)
                for dd in d.values()
                if (wt := dd.get(weight, 1)) is not None
            ]
            if not wts:
                return None
            return _sum_multigraph_weights(wts)

        sum_weight = _multigraph_weight
    else:

        def _simple_weight(u, v, d):
            wt = d.get(weight, 1)
            return None if wt is None else _to_finite_weight(wt)

        sum_weight = _simple_weight

    validate_selfloops = weight is not None and not callable(weight)
    edge_info = {}
    for u, nbrs in G._adj.items():
        info_u = {}
        for v, d in nbrs.items():
            if v == u:
                if validate_selfloops:
                    sum_weight(u, v, d)
                continue
            wt = sum_weight(u, v, d)
            if wt is not None:
                info_u[v] = wt
        edge_info[u] = info_u

    has_float = False
    has_decimal = False
    has_fraction = False
    max_abs = 0
    for info_u in edge_info.values():
        for wt in info_u.values():
            tw = type(wt)
            if tw is float:
                has_float = True
            elif isinstance(wt, Decimal):
                has_decimal = True
            elif isinstance(wt, Fraction):
                has_fraction = True
            aw = abs(wt)
            if _gt_magnitude(aw, max_abs):
                max_abs = aw

    if has_decimal and (has_float or has_fraction):
        if _is_extreme_scale(max_abs):
            for info_u in edge_info.values():
                for v, wt in info_u.items():
                    info_u[v] = _div_to_float(wt, max_abs)
        else:
            for info_u in edge_info.values():
                for v, wt in info_u.items():
                    info_u[v] = float(wt)
    elif has_float and _is_extreme_scale(max_abs):
        if type(max_abs) is float:
            shift = -math.frexp(max_abs)[1]
            for info_u in edge_info.values():
                for v, wt in info_u.items():
                    info_u[v] = math.ldexp(float(wt), shift)
        else:
            for info_u in edge_info.values():
                for v, wt in info_u.items():
                    info_u[v] = _div_to_float(wt, max_abs)

    for i in range(max_iter):
        costs = list(_kernighan_lin_sweep(edge_info, side))
        if not costs:
            break
        # find out how many edges to update: min_i
        min_cost, min_i, _ = min(costs)
        if min_cost >= 0:
            break

        for _, _, (u, v) in costs[:min_i]:
            side[u] = 1
            side[v] = 0

    part1 = {u for u, s in side.items() if s == 0}
    part2 = {u for u, s in side.items() if s == 1}
    return part1, part2


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
def spectral_modularity_bipartition(G):
    r"""Return a bipartition of the nodes based on the spectrum of the
    modularity matrix of the graph.

    This method calculates the eigenvector associated with the second
    largest eigenvalue of the modularity matrix, where the modularity
    matrix *B* is defined by

    ..math::

        B_{i j} = A_{i j} - \frac{k_i k_j}{2 m},

    where *A* is the adjacency matrix, `k_i` is the degree of node *i*,
    and *m* is the number of edges in the graph. Nodes whose
    corresponding values in the eigenvector are negative are placed in
    one block, nodes whose values are nonnegative are placed in another
    block.

    Parameters
    ----------
    G : NetworkX graph

    Returns
    -------
    C : tuple
        Pair of communities as two sets of nodes of ``G``, partitioned
        according to second largest eigenvalue of the modularity matrix.

    Examples
    --------
    >>> G = nx.karate_club_graph()
    >>> MrHi, Officer = nx.community.spectral_modularity_bipartition(G)
    >>> MrHi, Officer = sorted([sorted(MrHi), sorted(Officer)])
    >>> MrHi
    [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 16, 17, 19, 21]
    >>> Officer
    [8, 9, 14, 15, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]

    References
    ----------
    .. [1] M. E. J. Newman *Networks: An Introduction*, pages 373--378
       Oxford University Press 2011.
    .. [2] M. E. J. Newman,
       "Modularity and community structure in networks",
       PNAS, 103 (23), p. 8577-8582,
       https://doi.org/10.1073/pnas.0601602103

    """
    if G.size() == 0:
        return set(), set(G)

    import numpy as np

    B = nx.linalg.modularity_matrix(G)
    _, eigenvectors = np.linalg.eigh(B)
    v2 = zip(eigenvectors[:, -1], G)
    left, right = set(), set()
    for u, n in v2:
        if u < 0:
            left.add(n)
        else:
            right.add(n)
    return left, right


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
def greedy_node_swap_bipartition(G, *, init_split=None, max_iter=10):
    """Split the nodes into two communities based on greedy
    modularity maximization.

    The algorithm works by selecting a node to change communities which
    will maximize the modularity. The swap is made and the community
    structure with the highest modularity is kept.

    Parameters
    ----------
    G : NetworkX graph

    init_split : 2-tuple of sets of nodes
        Pair of sets of nodes in ``G`` providing an initial bipartition
        for the algorithm. If not specified, a random balanced partition
        is used. If this pair of sets is not a partition of the nodes of `G`,
        :exc:`NetworkXException` is raised.

    max_iter : int
      Maximum number of iterations of attempting swaps to find an improvement.

    Returns
    -------
    max_split : 2-tuple of sets of nodes
        Pair of sets of nodes of ``G``, partitioned according to a
        node swap greedy modularity maximization algorithm.

    Raises
    ------
    NetworkXError
      if init_split is not a valid partition of the
      graph into two communities or if G is a MultiGraph

    Examples
    --------
    >>> G = nx.barbell_graph(3, 0)
    >>> left, right = nx.community.greedy_node_swap_bipartition(G)
    >>> # Sort the communities so the nodes appear in increasing order.
    >>> left, right = sorted([sorted(left), sorted(right)])
    >>> sorted(left)
    [0, 1, 2]
    >>> sorted(right)
    [3, 4, 5]

    Notes
    -----
    This function is not implemented for multigraphs.

    References
    ----------
    .. [1] M. E. J. Newman "Networks: An Introduction", pages 373--375.
       Oxford University Press 2011.

    """
    if init_split is None:
        m1 = len(G) // 2
        some_nodes = set(random.sample(list(G), m1))
        other_nodes = {n for n in G if n not in some_nodes}
        best_split_so_far = (some_nodes, other_nodes)
    else:
        try:
            init_split = [list(c) for c in init_split]
        except TypeError as err:
            raise nx.NetworkXError("init_split is not a partition of G") from err
        if not nx.community.is_partition(G, init_split):
            raise nx.NetworkXError("init_split is not a partition of G")
        if len(init_split) != 2:
            raise nx.NetworkXError("init_split must be a bipartition")
        best_split_so_far = (set(init_split[0]), set(init_split[1]))

    m = G.number_of_edges()
    if m == 0:
        return best_split_so_far

    best_mod = nx.community.modularity(G, best_split_so_far, weight=None)

    max_split, max_mod = best_split_so_far, best_mod
    its = 0
    G_degree = dict(G.degree)

    while max_mod >= best_mod and its < max_iter:
        best_split_so_far = max_split
        best_mod = max_mod
        next_split = (max_split[0].copy(), max_split[1].copy())
        next_mod = max_mod
        nodes = set(G)
        while nodes:
            max_swap = float("-inf")
            max_node = None
            max_node_comm = None
            left, right = next_split
            leftd = sum(G_degree[n] for n in left)
            rightd = sum(G_degree[n] for n in right)
            for n in nodes:
                if n in left:
                    in_comm, out_comm = left, right
                    in_deg, out_deg = leftd, rightd
                else:
                    in_comm, out_comm = right, left
                    in_deg, out_deg = rightd, leftd

                d_eii = -(len(G[n].keys() & in_comm) - (n in G[n])) / m
                d_ejj = len(G[n].keys() & out_comm) / m
                deg = G_degree[n]
                d_sum_ai = (deg / (2 * m**2)) * (in_deg - out_deg - deg)
                swap_change = d_eii + d_ejj + d_sum_ai

                if swap_change > max_swap:
                    max_swap = swap_change
                    max_node = n
                    max_node_comm = in_comm
                    non_max_node_comm = out_comm
            # swap the node from one comm to the other
            max_node_comm.remove(max_node)
            non_max_node_comm.add(max_node)
            next_mod += max_swap
            # copy next_split each time it reaches a high (might go lower later)
            if next_mod > max_mod:
                max_split = (next_split[0].copy(), next_split[1].copy())
                max_mod = next_mod
            nodes.remove(max_node)
        its += 1
    return best_split_so_far
