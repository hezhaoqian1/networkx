"""Floyd-Warshall algorithm for shortest paths."""

import math
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from numbers import Integral

import networkx as nx
from networkx.algorithms.shortest_paths.weighted import _weight_function

__all__ = [
    "floyd_warshall",
    "floyd_warshall_predecessor_and_distance",
    "reconstruct_path",
    "floyd_warshall_numpy",
    "floyd_warshall_tree",
]


_MAX_EXACT_FLOAT_INT = 1 << 53
_FRAC_ZERO = Fraction(0)


def _is_nan(x):
    """Return True if `x` is NaN without raising on Decimal or huge ints."""
    if isinstance(x, Decimal):
        return x.is_nan()
    return x != x


def _to_fraction(w):
    """Convert a finite numeric weight to an exact Fraction."""
    if isinstance(w, (int, Fraction, Decimal)):
        return Fraction(w)
    if isinstance(w, Integral):
        return Fraction(int(w))
    return Fraction(float(w))


def _fraction_to_float(q):
    """Convert a Fraction to float, returning +/-inf on float64 overflow."""
    try:
        return float(q)
    except OverflowError:
        return math.copysign(math.inf, q.numerator)


def _exact_cycle_is_negative(weights):
    """Return True iff the exact mathematical sum of `weights` is strictly negative."""
    has_pos_inf = False
    has_neg_inf = False
    use_fraction = False
    for w in weights:
        if isinstance(w, Decimal):
            if w.is_nan():
                return False
            if w.is_infinite():
                if w < 0:
                    has_neg_inf = True
                else:
                    has_pos_inf = True
            use_fraction = True
        else:
            if w != w:  # NaN
                return False
            if w == math.inf:
                has_pos_inf = True
            elif w == -math.inf:
                has_neg_inf = True
            elif type(w) is int:
                if abs(w) > _MAX_EXACT_FLOAT_INT:
                    use_fraction = True
            elif isinstance(w, Integral):
                if abs(int(w)) > _MAX_EXACT_FLOAT_INT:
                    use_fraction = True
            elif isinstance(w, Fraction):
                use_fraction = True
    if has_pos_inf or has_neg_inf:
        return has_neg_inf and not has_pos_inf
    if use_fraction:
        return sum((_to_fraction(w) for w in weights), _FRAC_ZERO) < 0
    try:
        return math.fsum(weights) < 0
    except (OverflowError, TypeError):
        return sum((_to_fraction(w) for w in weights), _FRAC_ZERO) < 0


def _cycle_weights_negative(cycle, edge_w):
    """Return True iff the directed cycle `[c_0, ..., c_{k-1}]` has exact negative sum."""
    weights = [edge_w[cycle[i]][cycle[i + 1]] for i in range(len(cycle) - 1)]
    weights.append(edge_w[cycle[-1]][cycle[0]])
    return _exact_cycle_is_negative(weights)


def _has_inexact_or_large_int_weight(G, weight):
    """Return True if any edge in `G` has an inexact weight or large int.

    An integer weight is considered large if ``|w| > 2**53 // max(len(G), 1)``,
    since any simple path or cycle of at most ``len(G)`` edges with smaller
    integer weights sums exactly in IEEE-754 ``float64``.
    """
    if weight is None:
        return False
    max_safe_int = _MAX_EXACT_FLOAT_INT // max(len(G), 1)
    if G.is_multigraph():
        for _, nbrs in G._adj.items():
            for keys in nbrs.values():
                for attr in keys.values():
                    w = attr.get(weight, 1)
                    if type(w) is int:
                        if abs(w) > max_safe_int:
                            return True
                    elif not isinstance(w, Integral) or abs(int(w)) > max_safe_int:
                        return True
    else:
        for _, nbrs in G._adj.items():
            for attr in nbrs.values():
                w = attr.get(weight, 1)
                if type(w) is int:
                    if abs(w) > max_safe_int:
                        return True
                elif not isinstance(w, Integral) or abs(int(w)) > max_safe_int:
                    return True
    return False


def _floyd_warshall_exact(G, edge_w):
    """Exact Fraction Floyd-Warshall fallback for inexact negative-weight drift.

    Every entry stores ``(flag, key, hops)`` where finite distances use
    ``(0, Fraction, hops)`` and ``-inf`` distances use ``(-1, hops, hops)``.
    Relaxations compare ``(flag, key)`` so finite paths compare by exact
    ``Fraction`` weight while ``-inf`` relaxations strictly reduce exact hop
    count and cannot cycle in ``pred``, and any ``-inf`` or negative
    ``Fraction`` on the diagonal raises ``NetworkXUnbounded``. Direct ``NaN``
    and ``+inf`` edges are preserved without participating in relaxations.
    """
    nodes = list(G)
    zero_val = (0, _FRAC_ZERO, 0)
    exact_dist = {u: {u: zero_val} for u in nodes}
    exact_pred = {u: {} for u in nodes}
    nan_edges = {}
    pos_inf_edges = {}

    has_decimal = False
    inexact_types = set()

    for u, nbrs in edge_w.items():
        ed_u = exact_dist[u]
        ep_u = exact_pred[u]
        for v, w in nbrs.items():
            if u == v:
                continue
            if isinstance(w, Decimal):
                has_decimal = True
                if w.is_nan():
                    nan_edges[(u, v)] = w
                    continue
                if w.is_infinite():
                    if w < 0:
                        ed_u[v] = (-1, 1, 1)
                        ep_u[v] = u
                    else:
                        pos_inf_edges[(u, v)] = w
                    continue
                ed_u[v] = (0, Fraction(w), 1)
                ep_u[v] = u
            else:
                if w != w:  # NaN
                    nan_edges[(u, v)] = w
                    continue
                if w == math.inf:
                    pos_inf_edges[(u, v)] = w
                    continue
                if w == -math.inf:
                    ed_u[v] = (-1, 1, 1)
                    ep_u[v] = u
                    continue
                if type(w) is not int and not isinstance(w, (Integral, Fraction)):
                    inexact_types.add(type(w))
                ed_u[v] = (0, _to_fraction(w), 1)
                ep_u[v] = u

    for w in nodes:
        ed_w = exact_dist[w]
        ep_w = exact_pred[w]
        if len(ed_w) <= 1:
            continue
        ed_w_items = [(v, d_wv) for v, d_wv in ed_w.items() if v != w]
        for u in nodes:
            if u == w:
                continue
            ed_u = exact_dist[u]
            d_uw = ed_u.get(w)
            if d_uw is None:
                continue
            f1, k1, h1 = d_uw
            ep_u = exact_pred[u]
            for v, d_wv in ed_w_items:
                f2, k2, h2 = d_wv
                hops = h1 + h2
                if f1 == 0 and f2 == 0:
                    cand = (0, k1 + k2, hops)
                else:
                    cand = (-1, hops, hops)
                old = ed_u.get(v)
                if old is None or (cand[0], cand[1]) < (old[0], old[1]):
                    if u == v and (cand[0] < 0 or cand[1] < 0):
                        raise nx.NetworkXUnbounded("Negative cycle detected.")
                    ed_u[v] = cand
                    ep_u[v] = ep_w[v]

    # Convert exact distances back to the caller's numeric representation.
    single_float_type = (
        next(iter(inexact_types))
        if (not has_decimal and len(inexact_types) == 1)
        else None
    )
    neg_inf_val = Decimal("-Infinity") if has_decimal else -math.inf

    inf = float("inf")
    out_dist = defaultdict(lambda: defaultdict(lambda: float("inf")))
    out_pred = defaultdict(dict)
    for u in nodes:
        du = out_dist[u]
        ed_u = exact_dist[u]
        ep_u = exact_pred[u]
        for v in nodes:
            if v == u:
                du[v] = 0
                continue
            entry = ed_u.get(v)
            if entry is None:
                du[v] = inf
                continue
            flag, q, _ = entry
            if flag < 0:
                du[v] = neg_inf_val
            elif has_decimal:
                du[v] = Decimal(q.numerator) / Decimal(q.denominator)
            elif single_float_type is not None and single_float_type is not float:
                du[v] = single_float_type(_fraction_to_float(q))
            else:
                du[v] = _fraction_to_float(q)
            out_pred[u][v] = ep_u[v]

    for (u, v), w in pos_inf_edges.items():
        if v not in out_pred.get(u, ()):
            out_dist[u][v] = w
            out_pred[u][v] = u
    for (u, v), w in nan_edges.items():
        if v not in out_pred.get(u, ()):
            out_dist[u][v] = w
            out_pred[u][v] = u

    # Preserve non-negative self-loop entries in pred[u] matching _init_pred_dist.
    for u, nbrs in edge_w.items():
        if u in nbrs:
            out_pred[u][u] = u

    return dict(out_pred), dict(out_dist)


def _verify_or_fallback(G, pred, dist, edge_w, force_exact=False):
    """Verify float FW output in O(V^2); fall back to exact Fraction FW only on drift."""
    needs_exact = force_exact
    for u in G:
        d_uu = dist[u][u]
        if not _is_nan(d_uu) and d_uu < 0:
            needs_exact = True
            pred_u = pred.get(u)
            if pred_u is not None and u in pred_u and pred_u[u] != u:
                seen = {u: 0}
                chain = [u]
                curr = pred_u[u]
                while curr is not None and curr not in seen:
                    seen[curr] = len(chain)
                    chain.append(curr)
                    curr = pred_u.get(curr)
                if curr is not None:
                    cycle = chain[seen[curr] :]
                    cycle.reverse()
                    if _cycle_weights_negative(cycle, edge_w):
                        raise nx.NetworkXUnbounded("Negative cycle detected.")

    for u, pred_u in pred.items():
        state = {u: 2}
        for start in pred_u:
            if state.get(start, 0) != 0:
                continue
            chain = []
            curr = start
            while curr is not None and state.get(curr, 0) == 0:
                state[curr] = 1
                chain.append(curr)
                curr = pred_u.get(curr)
            if curr is not None and state.get(curr) == 1:
                cycle = chain[chain.index(curr) :]
                cycle.reverse()
                if _cycle_weights_negative(cycle, edge_w):
                    raise nx.NetworkXUnbounded("Negative cycle detected.")
                needs_exact = True
            for node in chain:
                state[node] = 2

    if needs_exact:
        return _floyd_warshall_exact(G, edge_w)
    return dict(pred), dict(dist)


def _init_pred_dist(G, weight):
    """Initialize pred and dist to be used in Floyd Warshall algorithms"""
    # dictionary-of-dictionaries representation for dist and pred
    # use some defaultdict magick here
    # for dist the default is the floating point inf value
    dist = defaultdict(lambda: defaultdict(lambda: float("inf")))
    pred = defaultdict(dict)
    # initialize path distance dictionary to be the adjacency matrix
    # also set the distance to self to 0 (zero diagonal)
    weight = _weight_function(G, weight)
    has_neg = False
    has_inexact = False
    has_large_int = False
    has_decimal = False
    max_safe_int = _MAX_EXACT_FLOAT_INT // max(len(G), 1)
    for u, unbr in G._adj.items():
        du = dist[u]
        for v, e_attr in unbr.items():
            cost = weight(u, v, e_attr)
            if cost is not None:  # for hidden edge, weight() returns None
                du[v] = cost
                pred[u][v] = u
                tc = type(cost)
                if tc is int:
                    if not has_neg and cost < 0:
                        has_neg = True
                    if not has_large_int and (
                        cost > max_safe_int or cost < -max_safe_int
                    ):
                        has_large_int = True
                elif tc is float:
                    has_inexact = True
                    if not has_neg and cost < 0:
                        has_neg = True
                elif isinstance(cost, Integral):
                    if not has_neg and cost < 0:
                        has_neg = True
                    if not has_large_int and abs(int(cost)) > max_safe_int:
                        has_large_int = True
                else:
                    if not has_neg and not _is_nan(cost) and cost < 0:
                        has_neg = True
                    if not isinstance(cost, Fraction):
                        has_inexact = True
                        if u != v and isinstance(cost, Decimal):
                            has_decimal = True
        if u in du:
            d_uu = du[u]
            if not _is_nan(d_uu) and d_uu < 0:  # negative self loop
                raise nx.NetworkXUnbounded("Negative cycle detected.")
    edge_w = (
        {u: dict(d) for u, d in dist.items()}
        if (has_inexact and has_neg) or has_decimal
        else None
    )
    for u in G:
        dist[u][u] = 0
    force_exact = edge_w is not None and (has_large_int or has_decimal)
    return pred, dist, edge_w, force_exact


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall_numpy(G, nodelist=None, weight="weight"):
    """Find all-pairs shortest path lengths using Floyd's algorithm.

    This algorithm for finding shortest paths takes advantage of
    matrix representations of a graph and works well for dense
    graphs where all-pairs shortest path lengths are desired.
    The results are returned as a NumPy array, distance[i, j],
    where i and j are the indexes of two nodes in nodelist.
    The entry distance[i, j] is the distance along a shortest
    path from i to j. If no path exists the distance is Inf.

    Parameters
    ----------
    G : NetworkX graph

    nodelist : list, optional (default=G.nodes)
       The rows and columns are ordered by the nodes in nodelist.
       If nodelist is None then the ordering is produced by G.nodes.
       Nodelist should include all nodes in G.

    weight : string, optional (default='weight')
       Edge data key corresponding to the edge weight.

    Returns
    -------
    distance : 2D numpy.ndarray
        A numpy array of shortest path distances between nodes.
        If there is no path between two nodes the value is Inf.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [(0, 1, 5), (1, 2, 2), (2, 3, -3), (1, 3, 10), (3, 2, 8)]
    ... )
    >>> nx.floyd_warshall_numpy(G)
    array([[ 0.,  5.,  7.,  4.],
           [inf,  0.,  2., -1.],
           [inf, inf,  0., -3.],
           [inf, inf,  8.,  0.]])

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths in
    dense graphs or graphs with negative weights when Dijkstra's
    algorithm fails. This algorithm can still fail if there are negative
    cycles. It has running time $O(n^3)$ with running space of $O(n^2)$.

    Raises
    ------
    NetworkXError
        If nodelist is not a list of the nodes in G.

    NetworkXUnbounded
        If the (di)graph contains a negative (di)cycle, the
        algorithm raises an exception to indicate the presence of the
        negative (di)cycle.  Note: any negative weight edge in an
        undirected graph is a negative cycle.
    """
    import numpy as np

    if nodelist is not None:
        if not (len(nodelist) == len(G) == len(set(nodelist))):
            raise nx.NetworkXError(
                "nodelist must contain every node in G with no repeats."
                "If you wanted a subgraph of G use G.subgraph(nodelist)"
            )

    # To handle cases when an edge has weight=0, we must make sure that
    # nonedges are not given the value 0 as well.
    A = nx.to_numpy_array(
        G, nodelist, multigraph_weight=min, weight=weight, nonedge=np.inf
    )
    n, m = A.shape
    if np.any(np.diag(A) < 0):
        raise nx.NetworkXUnbounded("Negative cycle detected.")
    if np.any(A < 0):
        with np.errstate(invalid="ignore"):
            if not G.is_directed() or np.any(A + A.T < 0):
                raise nx.NetworkXUnbounded("Negative cycle detected.")
    np.fill_diagonal(A, 0)  # diagonal elements should be zero
    if np.any(np.isneginf(A)):
        with np.errstate(invalid="ignore"):
            for i in range(n):
                cand = A[i, :][np.newaxis, :] + A[:, i][:, np.newaxis]
                A = np.minimum(A, np.where(np.isnan(cand), np.inf, cand))
    else:
        for i in range(n):
            # The second term has the same shape as A due to broadcasting
            A = np.minimum(A, A[i, :][np.newaxis, :] + A[:, i][:, np.newaxis])
    if np.any(np.diag(A) < 0):
        if _has_inexact_or_large_int_weight(G, weight):
            _, dist = floyd_warshall_predecessor_and_distance(G, weight=weight)
            nodes = list(G) if nodelist is None else nodelist
            A = np.array([[dist[u][v] for v in nodes] for u in nodes], dtype=A.dtype)
        else:
            raise nx.NetworkXUnbounded("Negative cycle detected.")
    return A


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall_tree(G, weight="weight"):
    r"""Find all-pairs shortest path lengths using a Tree-based
    modification of Floyd's algorithm.

    This variant implements the Tree algorithm of Brodnik, Grgurovic and Pozar.
    It differs from the classical Floyd Warshall algorithm by using a shortest
    path tree rooted at each intermediate vertex w. For every w, the algorithm
    builds a tree ``OUT_w`` of shortest paths for the current iteration and
    scans the tree in depth first order. If an update at a vertex v cannot
    improve any distance, the algorithm skips the entire subtree below v,
    since none of its nodes can produce a shorter path, as proved in [1]_.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default= 'weight')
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

    Returns
    -------
    predecessor, distance : dict and dict-of-dict
        Predecessor is a dict keyed by node to the predecessor node in
        the shortest path. The distance output is a dict keyed by source
        node to a dict keyed by target node to the distance value of the
        shortest path between the source and target.

    Raises
    ------
    NetworkXUnbounded
        If the (di)graph contains a negative (di)cycle, the
        algorithm raises an exception to indicate the presence of the
        negative (di)cycle.  Note: any negative weight edge in an
        undirected graph is a negative cycle.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [
    ...         ("s", "u", 10),
    ...         ("s", "x", 5),
    ...         ("u", "v", 1),
    ...         ("u", "x", 2),
    ...         ("v", "y", 1),
    ...         ("x", "u", 3),
    ...         ("x", "v", 5),
    ...         ("x", "y", 2),
    ...         ("y", "s", 7),
    ...         ("y", "v", 6),
    ...     ]
    ... )
    >>> predecessors, distances = nx.floyd_warshall_tree(G)
    >>> nx.reconstruct_path("s", "v", predecessors)
    ['s', 'x', 'u', 'v']

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths
    in dense graphs or graphs with negative weights when Dijkstra's algorithm
    fails.  This algorithm can still fail if there are negative cycles.
    It has worst case running time $O(|V|^3)$ with running space of $O(|V|^2)$.

    For complete directed graphs with independent edge weights drawn from the
    uniform distribution on [0, 1], the expected running time is
    $O(|V|^2 (\log |V|)^2)$, as shown in [1]_.

    See Also
    --------
    floyd_warshall_predecessor_and_distance
    floyd_warshall
    floyd_warshall_numpy

    References
    ----------
    .. [1] Brodnik, Andrej, Marko Grgurovic, and Rok Pozar.
       "Modifications of the Floyd-Warshall algorithm with
       nearly quadratic expected-time."
       Ars Math. Contemp. 22, no. 1 (2022).
       https://doi.org/10.26493/1855-3974.2467.497
    """
    inf = float("inf")
    pred, dist, edge_w, force_exact = _init_pred_dist(G, weight)
    if force_exact:
        return _floyd_warshall_exact(G, edge_w)

    tree_cycle = False
    # dont check for those w, `from` which `no` path exists
    for w, pred_w in pred.items():
        # out_w will store the adjacency list of the OUT_W tree of the paper,
        # it is a tree, parent --> list of children
        out_w = {parent: [] for parent in G}
        for v, parent in pred_w.items():  # w to v path exist
            if v == w:
                continue
            out_w[parent].append(v)

        # dfs order dict and skip dict in practical improvements in the paper
        stack = [w]
        dfs_dict = {}  # {node: next node in dfs order}
        skip_dict = {}  # {node: next node after subtree is skipped}

        node = None
        while stack:
            next_node = stack.pop()
            dfs_dict[node] = next_node
            if stack:
                skip_dict[next_node] = stack[-1]
            stack.extend(out_w[next_node])
            node = next_node

        if edge_w is not None and len(dfs_dict) - 1 < len(pred_w) - (w in pred_w):
            tree_cycle = True
            break

        dist_w = dist[w]  # for speed
        # main inner loop starts here
        for u in G:
            if u == w:  # small optimization
                continue
            dist_u = dist[u]
            dist_uw = dist_u[w]
            if dist_uw == inf:  # small optimization
                continue

            # note: we skip v=w as relaxation would always fail
            v = dfs_dict.get(w, None)
            while v is not None:
                dist_uwv = dist_uw + dist_w[v]
                if dist_u[v] > dist_uwv:
                    dist_u[v] = dist_uwv
                    # update/new entries to be created in pred[u]
                    pred[u][v] = pred_w[v]  # v must be in pred_w as checked above
                    v = dfs_dict.get(v, None)
                else:
                    v = skip_dict.get(v, None)

    if edge_w is not None:
        return _verify_or_fallback(G, pred, dist, edge_w, force_exact=tree_cycle)
    if any(dist[u][u] < 0 for u in G):
        raise nx.NetworkXUnbounded("Negative cycle detected.")
    return dict(pred), dict(dist)


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall_predecessor_and_distance(G, weight="weight"):
    """Find all-pairs shortest path lengths using Floyd's algorithm.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default= 'weight')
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

    Returns
    -------
    predecessor,distance : dictionaries
       Dictionaries, keyed by source and target, of predecessors and distances
       in the shortest path.

    Raises
    ------
    NetworkXUnbounded
       If the (di)graph contains a negative (di)cycle, the
       algorithm raises an exception to indicate the presence of the
       negative (di)cycle.  Note: any negative weight edge in an
       undirected graph is a negative cycle.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [
    ...         ("s", "u", 10),
    ...         ("s", "x", 5),
    ...         ("u", "v", 1),
    ...         ("u", "x", 2),
    ...         ("v", "y", 1),
    ...         ("x", "u", 3),
    ...         ("x", "v", 5),
    ...         ("x", "y", 2),
    ...         ("y", "s", 7),
    ...         ("y", "v", 6),
    ...     ]
    ... )
    >>> predecessors, _ = nx.floyd_warshall_predecessor_and_distance(G)
    >>> print(nx.reconstruct_path("s", "v", predecessors))
    ['s', 'x', 'u', 'v']

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths
    in dense graphs or graphs with negative weights when Dijkstra's algorithm
    fails.  This algorithm can still fail if there are negative cycles.
    It has running time $O(n^3)$ with running space of $O(n^2)$.

    See Also
    --------
    floyd_warshall
    floyd_warshall_numpy
    all_pairs_shortest_path
    all_pairs_shortest_path_length
    """
    pred, dist, edge_w, force_exact = _init_pred_dist(G, weight)
    if force_exact:
        return _floyd_warshall_exact(G, edge_w)
    for w in G:
        dist_w = dist[w]  # save recomputation
        for u in G:
            dist_u = dist[u]  # save recomputation
            for v in G:
                d = dist_u[w] + dist_w[v]
                if dist_u[v] > d:
                    dist_u[v] = d
                    pred[u][v] = pred[w][v]
    if edge_w is not None:
        return _verify_or_fallback(G, pred, dist, edge_w)
    if any(dist[u][u] < 0 for u in G):
        raise nx.NetworkXUnbounded("Negative cycle detected.")
    return dict(pred), dict(dist)


@nx._dispatchable(graphs=None)
def reconstruct_path(source, target, predecessors):
    """Reconstruct a path from source to target using the predecessors
    dict as returned by floyd_warshall_predecessor_and_distance

    Parameters
    ----------
    source : node
       Starting node for path

    target : node
       Ending node for path

    predecessors : dictionary
       Dictionary, keyed by source and target, of predecessors in the
       shortest path, as returned by floyd_warshall_predecessor_and_distance

    Returns
    -------
    path : list
       A list of nodes containing the shortest path from source to target

       If source and target are the same, an empty list is returned

    Notes
    -----
    This function is meant to give more applicability to the
    floyd_warshall_predecessor_and_distance function

    See Also
    --------
    floyd_warshall_predecessor_and_distance
    """
    if source == target:
        return []
    prev = predecessors[source]
    curr = prev[target]
    path = [target, curr]
    max_len = len(prev) + 1
    while curr != source:
        curr = prev[curr]
        path.append(curr)
        if len(path) > max_len:
            raise nx.NetworkXError(
                f"Cycle detected in predecessors while reconstructing path from {source} to {target}."
            )
    return list(reversed(path))


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall(G, weight="weight"):
    """Find all-pairs shortest path lengths using Floyd's algorithm.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default= 'weight')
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


    Returns
    -------
    distance : dict
       A dictionary,  keyed by source and target, of shortest paths distances
       between nodes.

    Raises
    ------
    NetworkXUnbounded
       If the (di)graph contains a negative (di)cycle, the
       algorithm raises an exception to indicate the presence of the
       negative (di)cycle.  Note: any negative weight edge in an
       undirected graph is a negative cycle.

    Examples
    --------
    >>> from pprint import pprint
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [(0, 1, 5), (1, 2, 2), (2, 3, -3), (1, 3, 10), (3, 2, 8)]
    ... )
    >>> fw = nx.floyd_warshall(G, weight="weight")
    >>> results = {a: dict(b) for a, b in fw.items()}
    >>> pprint(results)
    {0: {0: 0, 1: 5, 2: 7, 3: 4},
     1: {0: inf, 1: 0, 2: 2, 3: -1},
     2: {0: inf, 1: inf, 2: 0, 3: -3},
     3: {0: inf, 1: inf, 2: 8, 3: 0}}

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths
    in dense graphs or graphs with negative weights when Dijkstra's algorithm
    fails.  This algorithm can still fail if there are negative cycles.
    It has running time $O(n^3)$ with running space of $O(n^2)$.

    See Also
    --------
    floyd_warshall_predecessor_and_distance
    floyd_warshall_numpy
    all_pairs_shortest_path
    all_pairs_shortest_path_length
    """
    # could make this its own function to reduce memory costs
    return floyd_warshall_predecessor_and_distance(G, weight=weight)[1]
