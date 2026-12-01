"""
Shortest path algorithms for weighted graphs.
"""

import math
from collections import defaultdict, deque
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from heapq import heappop, heappush
from itertools import islice
from numbers import Integral

import networkx as nx
from networkx.algorithms.shortest_paths.generic import _build_paths_from_predecessors

__all__ = [
    "dijkstra_path",
    "dijkstra_path_length",
    "bidirectional_dijkstra",
    "single_source_dijkstra",
    "single_source_dijkstra_path",
    "single_source_dijkstra_path_length",
    "multi_source_dijkstra",
    "multi_source_dijkstra_path",
    "multi_source_dijkstra_path_length",
    "all_pairs_dijkstra",
    "all_pairs_dijkstra_path",
    "all_pairs_dijkstra_path_length",
    "dijkstra_predecessor_and_distance",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "single_source_bellman_ford",
    "single_source_bellman_ford_path",
    "single_source_bellman_ford_path_length",
    "all_pairs_bellman_ford_path",
    "all_pairs_bellman_ford_path_length",
    "bellman_ford_predecessor_and_distance",
    "negative_edge_cycle",
    "find_negative_cycle",
    "goldberg_radzik",
    "johnson",
]


def _weight_function(G, weight):
    """Returns a function that returns the weight of an edge.

    The returned function is specifically suitable for input to
    functions :func:`_dijkstra` and :func:`_bellman_ford_relaxation`.

    Parameters
    ----------
    G : NetworkX graph.

    weight : string or function
        If it is callable, `weight` itself is returned. If it is a string,
        it is assumed to be the name of the edge attribute that represents
        the weight of an edge. In that case, a function is returned that
        gets the edge weight according to the specified edge attribute.

    Returns
    -------
    function
        This function returns a callable that accepts exactly three inputs:
        a node, an node adjacent to the first one, and the edge attribute
        dictionary for the eedge joining those nodes. That function returns
        a number representing the weight of an edge.

    If `G` is a multigraph, and `weight` is not callable, the
    minimum edge weight over all parallel edges is returned. If any edge
    does not have an attribute with key `weight`, it is assumed to
    have weight one.

    """
    if callable(weight):
        return weight
    # If the weight keyword argument is not callable, we assume it is a
    # string representing the edge attribute containing the weight of
    # the edge.
    if G.is_multigraph():

        def multigraph_weight(u, v, d):
            if len(d) == 1:
                attr = d.get(0)
                if attr is None:
                    attr = next(iter(d.values()))
                w = attr.get(weight, 1)
                tw = type(w)
                if tw is not int and tw is not float:
                    item_fn = getattr(w, "item", None)
                    if callable(item_fn):
                        w = item_fn()
                return w
            best = None
            nan_val = None
            for attr in d.values():
                w = attr.get(weight, 1)
                tw = type(w)
                if tw is float:
                    if w != w:
                        if nan_val is None:
                            nan_val = w
                        continue
                elif tw is not int:
                    if w is None:
                        continue
                    item_fn = getattr(w, "item", None)
                    if callable(item_fn):
                        w = item_fn()
                        if w is None:
                            continue
                    if _is_nan(w):
                        if nan_val is None:
                            nan_val = w
                        continue
                if best is None or w < best:
                    best = w
            return best if best is not None else nan_val

        setattr(multigraph_weight, "_nx_internal_weight", True)
        setattr(multigraph_weight, "_nx_weight_attr", weight)
        setattr(multigraph_weight, "_nx_is_multigraph", True)
        return multigraph_weight

    def attr_weight(u, v, data):
        w = data.get(weight, 1)
        tw = type(w)
        if tw is not int and tw is not float:
            item_fn = getattr(w, "item", None)
            if callable(item_fn):
                w = item_fn()
        return w

    setattr(attr_weight, "_nx_internal_weight", True)
    setattr(attr_weight, "_nx_weight_attr", weight)
    setattr(attr_weight, "_nx_is_multigraph", False)
    return attr_weight


_MAX_EXACT_FLOAT_INT = 1 << 53
_FRAC_ZERO = Fraction(0)


def _is_nan(x):
    """Return True if `x` is NaN without raising on Decimal or huge ints."""
    if type(x) is int:
        return False
    if isinstance(x, Decimal):
        return x.is_nan()
    return bool(x != x)


def _unwrap_check_cost(cost):
    """Unwrap scalar-like weights (e.g. NumPy scalars) and return None if NaN."""
    item_fn = getattr(cost, "item", None)
    if callable(item_fn):
        cost = item_fn()
    if cost is None or _is_nan(cost):
        return None
    return cost


def _normalize_cutoff(cutoff):
    """Unwrap scalar-like cutoff values (e.g. NumPy scalars)."""
    tc = type(cutoff)
    if tc is int or tc is float:
        return cutoff
    item_fn = getattr(cutoff, "item", None)
    if callable(item_fn):
        unwrapped = item_fn()
        if unwrapped is not None:
            return unwrapped
    return cutoff


def _overflow_add_inf(a, b):
    """Return +/-math.inf when mixed huge int/Fraction + float overflows."""
    if a == math.inf or b == math.inf:
        return math.inf
    if a == -math.inf or b == -math.inf:
        return -math.inf
    if isinstance(a, float):
        return -math.inf if b < 0 else math.inf
    return -math.inf if a < 0 else math.inf


def _to_fraction(w):
    """Convert a finite numeric weight to an exact Fraction."""
    tw = type(w)
    if tw is not int and tw is not float:
        item_fn = getattr(w, "item", None)
        if callable(item_fn):
            w = item_fn()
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
        return -math.inf if q.numerator < 0 else math.inf


def _exact_cycle_is_negative(weights):
    """Return True iff the exact mathematical sum of `weights` is strictly negative."""
    has_pos_inf = False
    has_neg_inf = False
    use_fraction = False
    unwrapped = []
    for w in weights:
        tw = type(w)
        if tw is not int and tw is not float:
            item_fn = getattr(w, "item", None)
            if callable(item_fn):
                w = item_fn()
        unwrapped.append(w)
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
            if w is None or w != w:  # None or NaN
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
        return sum((_to_fraction(w) for w in unwrapped), _FRAC_ZERO) < 0
    try:
        return math.fsum(unwrapped) < 0
    except (OverflowError, TypeError):
        return sum((_to_fraction(w) for w in unwrapped), _FRAC_ZERO) < 0


def _cycle_is_negative(G_succ, weight, cycle):
    """Return True iff closed directed cycle `[c_0, ..., c_k]` has exact negative sum."""
    return _exact_cycle_is_negative(
        [
            weight(cycle[i], cycle[i + 1], G_succ[cycle[i]][cycle[i + 1]])
            for i in range(len(cycle) - 1)
        ]
    )


def _needs_exact_float_fallback(G_succ, weight, dist, reached):
    """Return True if float64 distances on `reached` may hide a negative cycle.

    Uses Dekker's exact FastTwoSum error-free transformation on tight edges
    (``s == d[v]``) to compute an upper bound ``M = fsum(max_neg_err)`` on
    the negative exact reduced cost of any simple cycle, then checks whether
    any non-trivial SCC of the subgraph of edges with ``s - d[v] <= 4 * M``
    contains a vertex in ``max_neg_err``. By IEEE-754 monotonic rounding,
    every excluded edge has exact reduced cost ``> 2 * M`` and every vertex
    outside ``max_neg_err`` has only non-negative exact reduced costs, so the
    absence of such an SCC proves no negative cycle exists on `reached` in
    O(V + E) time.
    """
    inf = float("inf")
    isfinite = math.isfinite
    cache_all = not getattr(weight, "_nx_internal_weight", False)
    max_neg_err = {}
    slacks = {}
    for u in reached:
        du = dist[u]
        if type(du) is float:
            if not isfinite(du):
                return True
        elif type(du) is int:
            if du > _MAX_EXACT_FLOAT_INT or du < -_MAX_EXACT_FLOAT_INT:
                return True
            du = float(du)
        elif isinstance(du, float):
            du = float(du)
            if not isfinite(du):
                return True
        elif isinstance(du, Integral):
            du_int = int(du)
            if du_int > _MAX_EXACT_FLOAT_INT or du_int < -_MAX_EXACT_FLOAT_INT:
                return True
            du = float(du_int)
        else:
            return True
        abs_du = -du if du < 0.0 else du
        u_slacks = [] if (cache_all or max_neg_err) else None
        for v, e in G_succ[u].items():
            w_e = weight(u, v, e)
            tw = type(w_e)
            if tw is float:
                if w_e != w_e or w_e == inf:
                    continue
                w = w_e
            elif tw is int:
                if w_e > _MAX_EXACT_FLOAT_INT or w_e < -_MAX_EXACT_FLOAT_INT:
                    return True
                w = float(w_e)
            else:
                if w_e is None:
                    continue
                item_fn = getattr(w_e, "item", None)
                if callable(item_fn):
                    w_e = item_fn()
                    if w_e is None:
                        continue
                    tw = type(w_e)
                if tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    w = w_e
                elif tw is int:
                    if w_e > _MAX_EXACT_FLOAT_INT or w_e < -_MAX_EXACT_FLOAT_INT:
                        return True
                    w = float(w_e)
                elif isinstance(w_e, float):
                    w = float(w_e)
                    if w != w or w == inf:
                        continue
                elif isinstance(w_e, Integral):
                    w_int = int(w_e)
                    if w_int > _MAX_EXACT_FLOAT_INT or w_int < -_MAX_EXACT_FLOAT_INT:
                        return True
                    w = float(w_int)
                elif isinstance(w_e, Decimal):
                    if w_e.is_nan() or (w_e.is_infinite() and w_e > 0):
                        continue
                    return True
                else:
                    if _is_nan(w_e) or w_e == inf:
                        continue
                    return True
            if not isfinite(w):
                return True
            if u == v and w < 0.0:
                return True
            if v not in reached:
                return True
            dv = dist[v]
            if type(dv) is float:
                if not isfinite(dv):
                    return True
            elif type(dv) is int:
                if dv > _MAX_EXACT_FLOAT_INT or dv < -_MAX_EXACT_FLOAT_INT:
                    return True
                dv = float(dv)
            elif isinstance(dv, float):
                dv = float(dv)
                if not isfinite(dv):
                    return True
            elif isinstance(dv, Integral):
                dv_int = int(dv)
                if dv_int > _MAX_EXACT_FLOAT_INT or dv_int < -_MAX_EXACT_FLOAT_INT:
                    return True
                dv = float(dv_int)
            else:
                return True
            s = du + w
            if not isfinite(s) or s < dv:
                return True
            if s == dv:
                abs_w = -w if w < 0.0 else w
                err = (du - s) + w if abs_du >= abs_w else (w - s) + du
                if err < 0.0:
                    if u == v:
                        return True
                    neg_err = -err
                    if neg_err > max_neg_err.get(u, 0.0):
                        max_neg_err[u] = neg_err
                if u_slacks is not None and u != v:
                    u_slacks.append((v, 0.0))
            elif u_slacks is not None and u != v:
                u_slacks.append((v, s - dv))
        if u_slacks is not None:
            slacks[u] = u_slacks

    if not max_neg_err:
        return False

    try:
        m_bound = math.fsum(max_neg_err.values())
    except OverflowError:
        return True
    bound = 4.0 * m_bound
    if not isfinite(bound):
        return True

    def _as_float(x):
        if type(x) is float:
            return x
        if type(x) is int:
            return float(x)
        if isinstance(x, Integral):
            return float(int(x))
        return float(x)

    # Iterative Tarjan SCC over reached edges with s - d[v] <= bound.
    # A hidden negative cycle requires a non-trivial SCC containing at least
    # one vertex in max_neg_err (self-loops with err < 0 returned above).
    index_counter = 0
    index = {}
    lowlink = {}
    on_stack = set()
    scc_stack = []
    for start in reached:
        if start in index:
            continue
        index[start] = lowlink[start] = index_counter
        index_counter += 1
        scc_stack.append(start)
        on_stack.add(start)
        u_sl = slacks.get(start)
        if u_sl is not None:
            call_stack = [(start, iter(u_sl), True, 0.0)]
        else:
            call_stack = [
                (start, iter(G_succ[start].items()), False, _as_float(dist[start]))
            ]
        while call_stack:
            u, it, cached, du = call_stack[-1]
            try:
                item = next(it)
            except StopIteration:
                call_stack.pop()
                if lowlink[u] == index[u]:
                    scc_size = 0
                    has_err = False
                    while True:
                        w_node = scc_stack.pop()
                        on_stack.remove(w_node)
                        scc_size += 1
                        if w_node in max_neg_err:
                            has_err = True
                        if w_node == u:
                            break
                    if scc_size > 1 and has_err:
                        return True
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                continue
            if cached:
                v, slack = item
                if slack > bound:
                    continue
            else:
                v, e = item
                if v == u or v not in reached:
                    continue
                w_e = weight(u, v, e)
                tw = type(w_e)
                if tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    w = w_e
                elif tw is int:
                    w = float(w_e)
                else:
                    if w_e is None:
                        continue
                    item_fn = getattr(w_e, "item", None)
                    if callable(item_fn):
                        w_e = item_fn()
                        if w_e is None:
                            continue
                        tw = type(w_e)
                    if tw is float:
                        if w_e != w_e or w_e == inf:
                            continue
                        w = w_e
                    elif tw is int:
                        w = float(w_e)
                    elif isinstance(w_e, float):
                        w = float(w_e)
                        if w != w or w == inf:
                            continue
                    elif isinstance(w_e, Integral):
                        w = float(int(w_e))
                    elif isinstance(w_e, Decimal):
                        if w_e.is_nan() or (w_e.is_infinite() and w_e > 0):
                            continue
                        return True
                    else:
                        if _is_nan(w_e) or w_e == inf:
                            continue
                        w = float(w_e)
                s = du + w
                if s - _as_float(dist[v]) > bound:
                    continue
            if v not in index:
                index[v] = lowlink[v] = index_counter
                index_counter += 1
                scc_stack.append(v)
                on_stack.add(v)
                v_sl = slacks.get(v)
                if v_sl is not None:
                    call_stack.append((v, iter(v_sl), True, 0.0))
                else:
                    call_stack.append(
                        (v, iter(G_succ[v].items()), False, _as_float(dist[v]))
                    )
            elif v in on_stack and index[v] < lowlink[u]:
                lowlink[u] = index[v]
    return False


@nx._dispatchable(edge_attrs="weight")
def dijkstra_path(G, source, target, weight="weight"):
    """Returns the shortest weighted path from source to target in G.

    Uses Dijkstra's Method to compute the shortest weighted path
    between two nodes in a graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node
        Starting node

    target : node
        Ending node

    weight : string or function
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
    path : list
        List of nodes in a shortest path.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> print(nx.dijkstra_path(G, 0, 4))
    [0, 1, 2, 3, 4]

    Find edges of shortest path in Multigraph

    >>> G = nx.MultiDiGraph()
    >>> G.add_weighted_edges_from([(1, 2, 0.75), (1, 2, 0.5), (2, 3, 0.5), (1, 3, 1.5)])
    >>> nodes = nx.dijkstra_path(G, 1, 3)
    >>> edges = nx.utils.pairwise(nodes)
    >>> list(
    ...     (u, v, min(G[u][v], key=lambda k: G[u][v][k].get("weight", 1)))
    ...     for u, v in edges
    ... )
    [(1, 2, 1), (2, 3, 0)]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    The weight function can be used to include node weights.

    >>> def func(u, v, d):
    ...     node_u_wt = G.nodes[u].get("node_weight", 1)
    ...     node_v_wt = G.nodes[v].get("node_weight", 1)
    ...     edge_wt = d.get("weight", 1)
    ...     return node_u_wt / 2 + node_v_wt / 2 + edge_wt

    In this example we take the average of start and end node
    weights of an edge and add it to the weight of the edge.

    The function :func:`single_source_dijkstra` computes both
    path and length-of-path if you need both, use that.

    See Also
    --------
    bidirectional_dijkstra
    bellman_ford_path
    single_source_dijkstra
    """
    (length, path) = single_source_dijkstra(G, source, target=target, weight=weight)
    return path


@nx._dispatchable(edge_attrs="weight")
def dijkstra_path_length(G, source, target, weight="weight"):
    """Returns the shortest weighted path length in G from source to target.

    Uses Dijkstra's Method to compute the shortest weighted path length
    between two nodes in a graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        starting node for path

    target : node label
        ending node for path

    weight : string or function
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
    length : number
        Shortest path length.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> nx.dijkstra_path_length(G, 0, 4)
    4

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    The function :func:`single_source_dijkstra` computes both
    path and length-of-path if you need both, use that.

    See Also
    --------
    bidirectional_dijkstra
    bellman_ford_path_length
    single_source_dijkstra

    """
    if source not in G:
        raise nx.NodeNotFound(f"Node {source} not found in graph")
    if source == target:
        return 0
    length = _dijkstra(G, source, weight, target=target)
    try:
        return length[target]
    except KeyError as err:
        raise nx.NetworkXNoPath(f"Node {target} not reachable from {source}") from err


@nx._dispatchable(edge_attrs="weight")
def single_source_dijkstra_path(G, source, cutoff=None, weight="weight"):
    """Find shortest weighted paths in G from a source node.

    Compute shortest path between source and all other reachable
    nodes for a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node
        Starting node for path.

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    paths : dictionary
        Dictionary of shortest path lengths keyed by target.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> path = nx.single_source_dijkstra_path(G, 0)
    >>> path[4]
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    See Also
    --------
    single_source_dijkstra, single_source_bellman_ford

    """
    return multi_source_dijkstra_path(G, {source}, cutoff=cutoff, weight=weight)


@nx._dispatchable(edge_attrs="weight")
def single_source_dijkstra_path_length(G, source, cutoff=None, weight="weight"):
    """Find shortest weighted path lengths in G from a source node.

    Compute the shortest path length between source and all other
    reachable nodes for a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        Starting node for path

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    length : dict
        Dict keyed by node to shortest path length from source.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length = nx.single_source_dijkstra_path_length(G, 0)
    >>> length[4]
    4
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"{node}: {length[node]}")
    0: 0
    1: 1
    2: 2
    3: 3
    4: 4

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    See Also
    --------
    single_source_dijkstra, single_source_bellman_ford_path_length

    """
    return multi_source_dijkstra_path_length(G, {source}, cutoff=cutoff, weight=weight)


@nx._dispatchable(edge_attrs="weight")
def single_source_dijkstra(G, source, target=None, cutoff=None, weight="weight"):
    """Find shortest weighted paths and lengths from a source node.

    Compute the shortest path length between source and all other
    reachable nodes for a weighted graph.

    Uses Dijkstra's algorithm to compute shortest paths and lengths
    between a source and all other reachable nodes in a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        Starting node for path

    target : node label, optional
        Ending node for path

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.


    weight : string or function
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
    distance, path : pair of dictionaries, or numeric and list.
        If target is None, paths and lengths to all nodes are computed.
        The return value is a tuple of two dictionaries keyed by target nodes.
        The first dictionary stores distance to each target node.
        The second stores the path to each target node.
        If target is not None, returns a tuple (distance, path), where
        distance is the distance from source to target and path is a list
        representing the path from source to target.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length, path = nx.single_source_dijkstra(G, 0)
    >>> length[4]
    4
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"{node}: {length[node]}")
    0: 0
    1: 1
    2: 2
    3: 3
    4: 4
    >>> path[4]
    [0, 1, 2, 3, 4]
    >>> length, path = nx.single_source_dijkstra(G, 0, 1)
    >>> length
    1
    >>> path
    [0, 1]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    Based on the Python cookbook recipe (119466) at
    https://code.activestate.com/recipes/119466/

    This algorithm is not guaranteed to work if edge weights
    are negative or are floating point numbers
    (overflows and roundoff errors can cause problems).

    See Also
    --------
    single_source_dijkstra_path
    single_source_dijkstra_path_length
    single_source_bellman_ford
    """
    return multi_source_dijkstra(
        G, {source}, cutoff=cutoff, target=target, weight=weight
    )


@nx._dispatchable(edge_attrs="weight")
def multi_source_dijkstra_path(G, sources, cutoff=None, weight="weight"):
    """Find shortest weighted paths in G from a given set of source
    nodes.

    Compute shortest path between any of the source nodes and all other
    reachable nodes for a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    sources : non-empty set of nodes
        Starting nodes for paths. If this is just a set containing a
        single node, then all paths computed by this function will start
        from that node. If there are two or more nodes in the set, the
        computed paths may begin from any one of the start nodes.

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    paths : dictionary
        Dictionary of shortest paths keyed by target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> path = nx.multi_source_dijkstra_path(G, {0, 4})
    >>> path[1]
    [0, 1]
    >>> path[3]
    [4, 3]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    Raises
    ------
    ValueError
        If `sources` is empty.
    NodeNotFound
        If any of `sources` is not in `G`.

    See Also
    --------
    multi_source_dijkstra

    """
    length, path = multi_source_dijkstra(G, sources, cutoff=cutoff, weight=weight)
    return path


@nx._dispatchable(edge_attrs="weight")
def multi_source_dijkstra_path_length(G, sources, cutoff=None, weight="weight"):
    """Find shortest weighted path lengths in G from a given set of
    source nodes.

    Compute the shortest path length between any of the source nodes and
    all other reachable nodes for a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    sources : non-empty set of nodes
        Starting nodes for paths. If this is just a set containing a
        single node, then all paths computed by this function will start
        from that node. If there are two or more nodes in the set, the
        computed paths may begin from any one of the start nodes.

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    length : dict
        Dict keyed by node to shortest path length to nearest source.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length = nx.multi_source_dijkstra_path_length(G, {0, 4})
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"{node}: {length[node]}")
    0: 0
    1: 1
    2: 2
    3: 1
    4: 0

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    Raises
    ------
    ValueError
        If `sources` is empty.
    NodeNotFound
        If any of `sources` is not in `G`.

    See Also
    --------
    multi_source_dijkstra

    """
    if not sources:
        raise ValueError("sources must not be empty")
    for s in sources:
        if s not in G:
            raise nx.NodeNotFound(f"Node {s} not found in graph")
    return _dijkstra_multisource(G, sources, weight, cutoff=cutoff)


@nx._dispatchable(edge_attrs="weight")
def multi_source_dijkstra(G, sources, target=None, cutoff=None, weight="weight"):
    """Find shortest weighted paths and lengths from a given set of
    source nodes.

    Uses Dijkstra's algorithm to compute the shortest paths and lengths
    between one of the source nodes and the given `target`, or all other
    reachable nodes if not specified, for a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    sources : non-empty set of nodes
        Starting nodes for paths. If this is just a set containing a
        single node, then all paths computed by this function will start
        from that node. If there are two or more nodes in the set, the
        computed paths may begin from any one of the start nodes.

    target : node label, optional
        Ending node for path

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    distance, path : pair of dictionaries, or numeric and list
        If target is None, returns a tuple of two dictionaries keyed by node.
        The first dictionary stores distance from one of the source nodes.
        The second stores the path from one of the sources to that node.
        If target is not None, returns a tuple of (distance, path) where
        distance is the distance from source to target and path is a list
        representing the path from source to target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length, path = nx.multi_source_dijkstra(G, {0, 4})
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"{node}: {length[node]}")
    0: 0
    1: 1
    2: 2
    3: 1
    4: 0
    >>> path[1]
    [0, 1]
    >>> path[3]
    [4, 3]

    >>> length, path = nx.multi_source_dijkstra(G, {0, 4}, 1)
    >>> length
    1
    >>> path
    [0, 1]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    Based on the Python cookbook recipe (119466) at
    https://code.activestate.com/recipes/119466/

    This algorithm is not guaranteed to work if edge weights
    are negative or are floating point numbers
    (overflows and roundoff errors can cause problems).

    Raises
    ------
    ValueError
        If `sources` is empty.
    NodeNotFound
        If any of `sources` is not in `G`.

    See Also
    --------
    multi_source_dijkstra_path
    multi_source_dijkstra_path_length

    """
    if not sources:
        raise ValueError("sources must not be empty")
    for s in sources:
        if s not in G:
            raise nx.NodeNotFound(f"Node {s} not found in graph")
    if cutoff is not None:
        cutoff = _normalize_cutoff(cutoff)
        if _is_nan(cutoff):
            if target is not None:
                raise nx.NetworkXNoPath(f"No path to {target}.")
            return ({}, {})
    if target in sources:
        return (0, [target])
    paths = {source: [source] for source in sources}  # dictionary of paths
    dist = _dijkstra_multisource(
        G, sources, weight, paths=paths, cutoff=cutoff, target=target
    )
    if target is None:
        return (dist, paths)
    try:
        return (dist[target], paths[target])
    except KeyError as err:
        raise nx.NetworkXNoPath(f"No path to {target}.") from err


def _dijkstra(G, source, weight, pred=None, paths=None, cutoff=None, target=None):
    """Uses Dijkstra's algorithm to find shortest weighted paths from a
    single source.

    This is a convenience function for :func:`_dijkstra_multisource`
    with all the arguments the same, except the keyword argument
    `sources` set to ``[source]``.

    """
    return _dijkstra_multisource(
        G, [source], weight, pred=pred, paths=paths, cutoff=cutoff, target=target
    )


def _dijkstra_multisource(
    G, sources, weight, pred=None, paths=None, cutoff=None, target=None
):
    """Uses Dijkstra's algorithm to find shortest weighted paths

    Parameters
    ----------
    G : NetworkX graph

    sources : non-empty iterable of nodes
        Starting nodes for paths. If this is just an iterable containing
        a single node, then all paths computed by this function will
        start from that node. If there are two or more nodes in this
        iterable, the computed paths may begin from any one of the start
        nodes.

    weight : function
        Function with (u, v, data) input that returns that edge's weight
        or None to indicate a hidden edge

    pred : dict of lists, optional(default=None)
        dict to store a list of predecessors keyed by that node
        If None, predecessors are not stored.

    paths : dict, optional (default=None)
        dict to store the path list from source to each node, keyed by node.
        If None, paths are not stored.

    target : node label, optional
        Ending node for path. Search is halted when target is found.

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    Returns
    -------
    distance : dictionary
        A mapping from node to shortest distance to that node from one
        of the source nodes.

    Raises
    ------
    NodeNotFound
        If any of `sources` is not in `G`.

    Notes
    -----
    The optional predecessor and path dictionaries can be accessed by
    the caller through the original pred and paths objects passed
    as arguments. No need to explicitly return pred or paths.

    """
    if cutoff is not None:
        cutoff = _normalize_cutoff(cutoff)
        if _is_nan(cutoff):
            if pred is not None:
                pred.clear()
            if paths is not None:
                paths.clear()
            return {}

    is_multigraph = bool(G.is_multigraph())
    if callable(weight):
        if (
            getattr(weight, "_nx_internal_weight", False)
            and getattr(weight, "_nx_is_multigraph", None) is is_multigraph
        ):
            weight_attr = getattr(weight, "_nx_weight_attr", None)
            use_callable = False
        else:
            weight_attr = None
            use_callable = True
    else:
        weight_attr = weight
        use_callable = False

    # If `paths` is specified without `pred`, track scalar parents in `parent`
    # instead of single-element lists to avoid per-relaxation list allocations.
    parent = {} if (paths is not None and pred is None) else None

    G_succ = G._adj  # For speed-up (and works for both directed and undirected graphs)

    dist = {}  # dictionary of final distances
    seen = {}
    seen_get = seen.get
    push = heappush
    pop = heappop
    # fringe is heapq with 3-tuples (distance, c, node)
    # use the count c to avoid comparing nodes (may not be able to)
    c = 0
    fringe = []
    for source in sources:
        seen[source] = 0
        c += 1
        fringe.append((0, c, source))
    number_of_sources = len(seen)

    if not use_callable and not is_multigraph and cutoff is None:
        if pred is None:
            if parent is None:
                while fringe:
                    (dist_v, _, v) = pop(fringe)
                    if v in dist:
                        continue  # already searched this node.
                    dist[v] = dist_v
                    seen[v] = dist_v
                    if v == target:
                        break
                    for u, e in G_succ[v].items():
                        cost = e.get(weight_attr, 1)
                        tc = type(cost)
                        if tc is float:
                            if cost != cost:
                                continue
                        elif tc is not int:
                            if cost is None:
                                continue
                            cost = _unwrap_check_cost(cost)
                            if cost is None:
                                continue
                        try:
                            vu_dist = dist_v + cost
                        except OverflowError:
                            vu_dist = _overflow_add_inf(dist_v, cost)
                        seen_u = seen_get(u)
                        if seen_u is None:
                            seen[u] = vu_dist
                            c += 1
                            push(fringe, (vu_dist, c, u))
                        elif vu_dist < seen_u:
                            if u in dist:
                                raise ValueError(
                                    "Contradictory paths found:", "negative weights?"
                                )
                            seen[u] = vu_dist
                            c += 1
                            push(fringe, (vu_dist, c, u))
            else:
                while fringe:
                    (dist_v, _, v) = pop(fringe)
                    if v in dist:
                        continue  # already searched this node.
                    dist[v] = dist_v
                    seen[v] = dist_v
                    if v == target:
                        break
                    for u, e in G_succ[v].items():
                        cost = e.get(weight_attr, 1)
                        tc = type(cost)
                        if tc is float:
                            if cost != cost:
                                continue
                        elif tc is not int:
                            if cost is None:
                                continue
                            cost = _unwrap_check_cost(cost)
                            if cost is None:
                                continue
                        try:
                            vu_dist = dist_v + cost
                        except OverflowError:
                            vu_dist = _overflow_add_inf(dist_v, cost)
                        seen_u = seen_get(u)
                        if seen_u is None:
                            seen[u] = vu_dist
                            c += 1
                            push(fringe, (vu_dist, c, u))
                            parent[u] = v
                        elif vu_dist < seen_u:
                            if u in dist:
                                raise ValueError(
                                    "Contradictory paths found:", "negative weights?"
                                )
                            seen[u] = vu_dist
                            c += 1
                            push(fringe, (vu_dist, c, u))
                            parent[u] = v
        else:
            while fringe:
                (dist_v, _, v) = pop(fringe)
                if v in dist:
                    continue  # already searched this node.
                dist[v] = dist_v
                seen[v] = dist_v
                if v == target:
                    break
                for u, e in G_succ[v].items():
                    cost = e.get(weight_attr, 1)
                    tc = type(cost)
                    if tc is float:
                        if cost != cost:
                            continue
                    elif tc is not int:
                        if cost is None:
                            continue
                        cost = _unwrap_check_cost(cost)
                        if cost is None:
                            continue
                    try:
                        vu_dist = dist_v + cost
                    except OverflowError:
                        vu_dist = _overflow_add_inf(dist_v, cost)
                    seen_u = seen_get(u)
                    if seen_u is None:
                        seen[u] = vu_dist
                        c += 1
                        push(fringe, (vu_dist, c, u))
                        pred[u] = [v]
                    elif vu_dist < seen_u:
                        if u in dist:
                            raise ValueError(
                                "Contradictory paths found:", "negative weights?"
                            )
                        seen[u] = vu_dist
                        c += 1
                        push(fringe, (vu_dist, c, u))
                        pred[u] = [v]
                    elif vu_dist == seen_u and u != v:
                        pred[u].append(v)
    elif not use_callable and is_multigraph and cutoff is None and pred is None:
        while fringe:
            (dist_v, _, v) = pop(fringe)
            if v in dist:
                continue  # already searched this node.
            dist[v] = dist_v
            seen[v] = dist_v
            if v == target:
                break
            for u, e in G_succ[v].items():
                if len(e) == 1:
                    attr = e.get(0)
                    if attr is None:
                        attr = next(iter(e.values()))
                    cost = attr.get(weight_attr, 1)
                    tc = type(cost)
                    if tc is float:
                        if cost != cost:
                            continue
                    elif tc is not int:
                        if cost is None:
                            continue
                        cost = _unwrap_check_cost(cost)
                        if cost is None:
                            continue
                else:
                    cost = None
                    for attr in e.values():
                        w = attr.get(weight_attr, 1)
                        tw = type(w)
                        if tw is float:
                            if w != w:
                                continue
                        elif tw is not int:
                            if w is None:
                                continue
                            w = _unwrap_check_cost(w)
                            if w is None:
                                continue
                        if cost is None or w < cost:
                            cost = w
                    if cost is None:
                        continue
                try:
                    vu_dist = dist_v + cost
                except OverflowError:
                    vu_dist = _overflow_add_inf(dist_v, cost)
                seen_u = seen_get(u)
                if seen_u is None:
                    seen[u] = vu_dist
                    c += 1
                    push(fringe, (vu_dist, c, u))
                    if parent is not None:
                        parent[u] = v
                elif vu_dist < seen_u:
                    if u in dist:
                        raise ValueError(
                            "Contradictory paths found:", "negative weights?"
                        )
                    seen[u] = vu_dist
                    c += 1
                    push(fringe, (vu_dist, c, u))
                    if parent is not None:
                        parent[u] = v
    elif use_callable and cutoff is None and pred is None:
        while fringe:
            (dist_v, _, v) = pop(fringe)
            if v in dist:
                continue  # already searched this node.
            dist[v] = dist_v
            seen[v] = dist_v
            if v == target:
                break
            for u, e in G_succ[v].items():
                cost = weight(v, u, e)
                tc = type(cost)
                if tc is float:
                    if cost != cost:
                        continue
                elif tc is not int:
                    if cost is None:
                        continue
                    cost = _unwrap_check_cost(cost)
                    if cost is None:
                        continue
                try:
                    vu_dist = dist_v + cost
                except OverflowError:
                    vu_dist = _overflow_add_inf(dist_v, cost)
                seen_u = seen_get(u)
                if seen_u is None:
                    seen[u] = vu_dist
                    c += 1
                    push(fringe, (vu_dist, c, u))
                    if parent is not None:
                        parent[u] = v
                elif vu_dist < seen_u:
                    if u in dist:
                        raise ValueError(
                            "Contradictory paths found:", "negative weights?"
                        )
                    seen[u] = vu_dist
                    c += 1
                    push(fringe, (vu_dist, c, u))
                    if parent is not None:
                        parent[u] = v
    else:
        if not use_callable and is_multigraph:
            if not callable(weight):
                weight = _weight_function(G, weight_attr)
            use_callable = True
        if use_callable:
            while fringe:
                (dist_v, _, v) = pop(fringe)
                if v in dist:
                    continue  # already searched this node.
                dist[v] = dist_v
                seen[v] = dist_v
                if v == target:
                    break
                for u, e in G_succ[v].items():
                    cost = weight(v, u, e)
                    tc = type(cost)
                    if tc is float:
                        if cost != cost:
                            continue
                    elif tc is not int:
                        if cost is None:
                            continue
                        cost = _unwrap_check_cost(cost)
                        if cost is None:
                            continue
                    try:
                        vu_dist = dist_v + cost
                    except OverflowError:
                        vu_dist = _overflow_add_inf(dist_v, cost)
                    if cutoff is not None and vu_dist > cutoff:
                        continue
                    seen_u = seen_get(u)
                    if seen_u is None:
                        seen[u] = vu_dist
                        c += 1
                        push(fringe, (vu_dist, c, u))
                        if pred is not None:
                            pred[u] = [v]
                        elif parent is not None:
                            parent[u] = v
                    elif vu_dist < seen_u:
                        if u in dist:
                            raise ValueError(
                                "Contradictory paths found:", "negative weights?"
                            )
                        seen[u] = vu_dist
                        c += 1
                        push(fringe, (vu_dist, c, u))
                        if pred is not None:
                            pred[u] = [v]
                        elif parent is not None:
                            parent[u] = v
                    elif pred is not None and vu_dist == seen_u and u != v:
                        pred[u].append(v)
        else:
            while fringe:
                (dist_v, _, v) = pop(fringe)
                if v in dist:
                    continue  # already searched this node.
                dist[v] = dist_v
                seen[v] = dist_v
                if v == target:
                    break
                for u, e in G_succ[v].items():
                    cost = e.get(weight_attr, 1)
                    tc = type(cost)
                    if tc is float:
                        if cost != cost:
                            continue
                    elif tc is not int:
                        if cost is None:
                            continue
                        cost = _unwrap_check_cost(cost)
                        if cost is None:
                            continue
                    try:
                        vu_dist = dist_v + cost
                    except OverflowError:
                        vu_dist = _overflow_add_inf(dist_v, cost)
                    if cutoff is not None and vu_dist > cutoff:
                        continue
                    seen_u = seen_get(u)
                    if seen_u is None:
                        seen[u] = vu_dist
                        c += 1
                        push(fringe, (vu_dist, c, u))
                        if pred is not None:
                            pred[u] = [v]
                        elif parent is not None:
                            parent[u] = v
                    elif vu_dist < seen_u:
                        if u in dist:
                            raise ValueError(
                                "Contradictory paths found:", "negative weights?"
                            )
                        seen[u] = vu_dist
                        c += 1
                        push(fringe, (vu_dist, c, u))
                        if pred is not None:
                            pred[u] = [v]
                        elif parent is not None:
                            parent[u] = v
                    elif pred is not None and vu_dist == seen_u and u != v:
                        pred[u].append(v)

    if paths is not None:
        # Reconstruct the path from source to target using the predecessor dictionary.
        if parent is not None:
            if target is None:
                # Since `dist` is in increasing distance order, each predecessor's path is
                # already computed by the time we process `v`. We skip the first
                # `number_of_sources` entries because sources already have their paths defined.
                for v in islice(dist, number_of_sources, None):
                    paths[v] = [*paths[parent[v]], v]
            else:
                # Caller requested the path to a specific target node.
                path = paths[target] = [target]
                parent_get = parent.get
                curr = target
                while (curr := parent_get(curr)) is not None:
                    path.append(curr)
                # The path was built in reverse order, so reverse it at the end.
                path.reverse()
        else:
            if target is None:
                for v in islice(dist, number_of_sources, None):
                    paths[v] = [*paths[pred[v][0]], v]
            else:
                path = paths[target] = [target]
                while (current_preds := pred.get(path[-1])) is not None:
                    path.append(current_preds[0])
                path.reverse()

    # The optional predecessor and path dictionaries can be accessed
    # by the caller via the pred and paths objects passed as arguments.
    return dist


@nx._dispatchable(edge_attrs="weight")
def dijkstra_predecessor_and_distance(G, source, cutoff=None, weight="weight"):
    """Compute weighted shortest path length and predecessors.

    Uses Dijkstra's Method to obtain the shortest weighted paths
    and return dictionaries of predecessors for each node and
    distance for each node from the `source`.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        Starting node for path

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    pred, distance : dictionaries
        Returns two dictionaries representing a list of predecessors
        of a node and the distance to each node.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The list of predecessors contains more than one element only when
    there are more than one shortest paths to the key node.

    Examples
    --------
    >>> G = nx.path_graph(5, create_using=nx.DiGraph())
    >>> pred, dist = nx.dijkstra_predecessor_and_distance(G, 0)
    >>> sorted(pred.items())
    [(0, []), (1, [0]), (2, [1]), (3, [2]), (4, [3])]
    >>> sorted(dist.items())
    [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

    >>> pred, dist = nx.dijkstra_predecessor_and_distance(G, 0, 1)
    >>> sorted(pred.items())
    [(0, []), (1, [0])]
    >>> sorted(dist.items())
    [(0, 0), (1, 1)]
    """
    if source not in G:
        raise nx.NodeNotFound(f"Node {source} is not found in the graph")
    pred = {source: []}  # dictionary of predecessors
    return (pred, _dijkstra(G, source, weight, pred=pred, cutoff=cutoff))


@nx._dispatchable(edge_attrs="weight")
def all_pairs_dijkstra(G, cutoff=None, weight="weight"):
    """Find shortest weighted paths and lengths between all nodes.

    Parameters
    ----------
    G : NetworkX graph

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edge[u][v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number or None to indicate a hidden edge.

    Yields
    ------
    (node, (distance, path)) : (node obj, (dict, dict))
        Each source node has two associated dicts. The first holds distance
        keyed by target and the second holds paths keyed by target.
        (See single_source_dijkstra for the source/target node terminology.)
        If desired you can apply `dict()` to this function to create a dict
        keyed by source node to the two dicts.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> len_path = dict(nx.all_pairs_dijkstra(G))
    >>> len_path[3][0][1]
    2
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"3 - {node}: {len_path[3][0][node]}")
    3 - 0: 3
    3 - 1: 2
    3 - 2: 1
    3 - 3: 0
    3 - 4: 1
    >>> len_path[3][1][1]
    [3, 2, 1]
    >>> for n, (dist, path) in nx.all_pairs_dijkstra(G):
    ...     print(path[1])
    [0, 1]
    [1]
    [2, 1]
    [3, 2, 1]
    [4, 3, 2, 1]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The yielded dicts only have keys for reachable nodes.
    """
    for n in G:
        dist, path = single_source_dijkstra(G, n, cutoff=cutoff, weight=weight)
        yield (n, (dist, path))


@nx._dispatchable(edge_attrs="weight")
def all_pairs_dijkstra_path_length(G, cutoff=None, weight="weight"):
    """Compute shortest path lengths between all nodes in a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    distance : iterator
        (source, dictionary) iterator with dictionary keyed by target and
        shortest path length as the key value.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length = dict(nx.all_pairs_dijkstra_path_length(G))
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"1 - {node}: {length[1][node]}")
    1 - 0: 1
    1 - 1: 0
    1 - 2: 1
    1 - 3: 2
    1 - 4: 3
    >>> length[3][2]
    1
    >>> length[2][2]
    0

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The dictionary returned only has keys for reachable node pairs.
    """
    length = single_source_dijkstra_path_length
    for n in G:
        yield (n, length(G, n, cutoff=cutoff, weight=weight))


@nx._dispatchable(edge_attrs="weight")
def all_pairs_dijkstra_path(G, cutoff=None, weight="weight"):
    """Compute shortest paths between all nodes in a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    cutoff : integer or float, optional
        Length (sum of edge weights) at which the search is stopped.
        If cutoff is provided, only return paths with summed weight <= cutoff.

    weight : string or function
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
    paths : iterator
        (source, dictionary) iterator with dictionary keyed by target and
        shortest path as the key value.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> path = dict(nx.all_pairs_dijkstra_path(G))
    >>> path[0][4]
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    See Also
    --------
    floyd_warshall, all_pairs_bellman_ford_path

    """
    path = single_source_dijkstra_path
    # TODO This can be trivially parallelized.
    for n in G:
        yield (n, path(G, n, cutoff=cutoff, weight=weight))


@nx._dispatchable(edge_attrs="weight")
def bellman_ford_predecessor_and_distance(
    G, source, target=None, weight="weight", heuristic=False
):
    """Compute shortest path lengths and predecessors on shortest paths
    in weighted graphs.

    The algorithm has a running time of $O(mn)$ where $n$ is the number of
    nodes and $m$ is the number of edges.  It is slower than Dijkstra but
    can handle negative edge weights.

    If a negative cycle is detected, you can use :func:`find_negative_cycle`
    to return the cycle and examine it. Shortest paths are not defined when
    a negative cycle exists because once reached, the path can cycle forever
    to build up arbitrarily low weights.

    Parameters
    ----------
    G : NetworkX graph
        The algorithm works for all types of graphs, including directed
        graphs and multigraphs.

    source : node label
        Starting node for path

    target : node label, optional
        Ending node for path

    weight : string or function
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    heuristic : bool
        Determines whether to use a heuristic to early detect negative
        cycles at a hopefully negligible cost.

    Returns
    -------
    pred, dist : dictionaries
        Returns two dictionaries keyed by node to predecessor in the
        path and to the distance from the source respectively.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    NetworkXUnbounded
        If the (di)graph contains a negative (di)cycle, the
        algorithm raises an exception to indicate the presence of the
        negative (di)cycle.  Note: any negative weight edge in an
        undirected graph is a negative cycle.

    Examples
    --------
    >>> G = nx.path_graph(5, create_using=nx.DiGraph())
    >>> pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0)
    >>> sorted(pred.items())
    [(0, []), (1, [0]), (2, [1]), (3, [2]), (4, [3])]
    >>> sorted(dist.items())
    [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

    >>> pred, dist = nx.bellman_ford_predecessor_and_distance(G, 0, 1)
    >>> sorted(pred.items())
    [(0, []), (1, [0]), (2, [1]), (3, [2]), (4, [3])]
    >>> sorted(dist.items())
    [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

    >>> G = nx.cycle_graph(5, create_using=nx.DiGraph())
    >>> G[1][2]["weight"] = -7
    >>> nx.bellman_ford_predecessor_and_distance(G, 0)
    Traceback (most recent call last):
        ...
    networkx.exception.NetworkXUnbounded: Negative cycle detected.

    See Also
    --------
    find_negative_cycle

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The dictionaries returned only have keys for nodes reachable from
    the source.

    In the case where the (di)graph is not connected, if a component
    not containing the source contains a negative (di)cycle, it
    will not be detected.

    In NetworkX v2.1 and prior, the source node had predecessor `[None]`.
    In NetworkX v2.2 this changed to the source node having predecessor `[]`
    """
    if source not in G:
        raise nx.NodeNotFound(f"Node {source} is not found in the graph")
    weight = _weight_function(G, weight)

    dist = {source: 0}
    pred = {source: []}

    if len(G) == 1:
        if source in G._adj[source]:
            w = weight(source, source, G._adj[source][source])
            tw = type(w)
            if tw is not int and tw is not float:
                item_fn = getattr(w, "item", None)
                if callable(item_fn):
                    w = item_fn()
            if w is not None and not _is_nan(w) and w < 0:
                raise nx.NetworkXUnbounded("Negative cycle detected.")
        return pred, dist

    dist = _bellman_ford(
        G, [source], weight, pred=pred, dist=dist, target=target, heuristic=heuristic
    )
    return (pred, dist)


def _bellman_ford(
    G,
    source,
    weight,
    pred=None,
    paths=None,
    dist=None,
    target=None,
    heuristic=True,
):
    """Calls relaxation loop for Bellman–Ford algorithm and builds paths

    This is an implementation of the SPFA variant.
    See https://en.wikipedia.org/wiki/Shortest_Path_Faster_Algorithm

    Parameters
    ----------
    G : NetworkX graph

    source : list
        List of source nodes. The shortest path from any of the source
        nodes will be found if multiple sources are provided.

    weight : function
        The weight of an edge is the value returned by the function. The
        function must accept exactly three positional arguments: the two
        endpoints of an edge and the dictionary of edge attributes for
        that edge. The function must return a number.

    pred : dict of lists, optional (default=None)
        dict to store a list of predecessors keyed by that node
        If None, predecessors are not stored

    paths : dict, optional (default=None)
        dict to store the path list from source to each node, keyed by node
        If None, paths are not stored

    dist : dict, optional (default=None)
        dict to store distance from source to the keyed node
        If None, returned dist dict contents default to 0 for every node in the
        source list

    target : node label, optional
        Ending node for path. Path lengths to other destinations may (and
        probably will) be incorrect.

    heuristic : bool
        Determines whether to use a heuristic to early detect negative
        cycles at a hopefully negligible cost.

    Returns
    -------
    dist : dict
        Returns a dict keyed by node to the distance from the source.
        Dicts for paths and pred are in the mutated input dicts by those names.

    Raises
    ------
    NodeNotFound
        If any of `source` is not in `G`.

    NetworkXUnbounded
        If the (di)graph contains a negative (di)cycle, the
        algorithm raises an exception to indicate the presence of the
        negative (di)cycle.  Note: any negative weight edge in an
        undirected graph is a negative cycle
    """
    if pred is None:
        pred = {v: [] for v in source}

    if dist is None:
        dist = {v: 0 for v in source}

    negative_cycle_found = _inner_bellman_ford(
        G,
        source,
        weight,
        pred,
        dist,
        heuristic,
    )
    if negative_cycle_found is not None:
        raise nx.NetworkXUnbounded("Negative cycle detected.")

    if paths is not None:
        sources = set(source)
        dsts = [target] if target is not None else pred
        for dst in dsts:
            gen = _build_paths_from_predecessors(sources, dst, pred)
            paths[dst] = next(gen)

    return dist


def _extract_negative_cycle(pred_edge, u, v):
    """Walk strict-improvement predecessor pointers backwards from edge `(u, v)`
    to extract a simple negative cycle, or return `None` if no cycle is reached.
    """
    seen = {v: 0}
    chain = [v]
    curr = u
    while curr is not None:
        if curr in seen:
            cycle = chain[seen[curr] :]
            cycle.append(curr)
            cycle.reverse()
            return cycle
        seen[curr] = len(chain)
        chain.append(curr)
        curr = pred_edge.get(curr)
    return None


def _inner_bellman_ford_exact(
    G,
    sources,
    weight,
    pred,
    dist,
    init_dist,
    init_pred,
    pred_edge,
    heuristic,
):
    """Exact Fraction SPFA fallback for inexact negative-weight drift.

    Every reachable node stores ``(0, Fraction)`` for finite distances and
    ``(-1, hops)`` for ``-inf`` distances, mutating ``pred``, ``dist``, and
    ``pred_edge`` in-place only on the component reachable from ``sources``.
    """
    G_succ = G._adj
    inf = float("inf")
    n = len(G)

    exact_dist = {}
    exact_pred = {}
    exact_pred_sets = {}
    exact_pred_edge = {}
    nonexistent_edge = (None, None)
    recent_update = {}
    neg_inf_in = defaultdict(set)

    # Type lattice: 0=int/Integral, 1=Fraction, 2=float/subclass, 3=Decimal.
    node_tag = {}
    node_ftype = {}

    q = deque()
    in_q = set()
    for s in sources:
        exact_pred[s] = list(init_pred.get(s, ()))
        exact_pred_edge[s] = None
        recent_update[s] = nonexistent_edge
        d0 = init_dist.get(s, 0)
        td0 = type(d0)
        if td0 is not int and td0 is not float:
            item_fn = getattr(d0, "item", None)
            if callable(item_fn):
                d0 = item_fn()
                td0 = type(d0)
        if isinstance(d0, Decimal):
            if d0.is_nan():
                continue
            if d0.is_infinite():
                if d0 > 0:
                    continue
                exact_dist[s] = (-1, 0)
            else:
                exact_dist[s] = (0, Fraction(d0))
            node_tag[s] = 3
        else:
            if d0 is None or d0 != d0 or d0 == inf:
                continue
            if d0 == -inf:
                exact_dist[s] = (-1, 0)
                node_tag[s] = 2
                node_ftype[s] = td0 if issubclass(td0, float) else float
            else:
                if td0 is int:
                    exact_dist[s] = (0, Fraction(d0))
                    node_tag[s] = 0
                elif td0 is float:
                    exact_dist[s] = (0, Fraction(d0))
                    node_tag[s] = 2
                    node_ftype[s] = float
                elif isinstance(d0, Integral):
                    exact_dist[s] = (0, Fraction(int(d0)))
                    node_tag[s] = 0
                elif isinstance(d0, Fraction):
                    exact_dist[s] = (0, Fraction(d0))
                    node_tag[s] = 1
                else:
                    exact_dist[s] = (0, _to_fraction(d0))
                    node_tag[s] = 2
                    node_ftype[s] = td0 if issubclass(td0, float) else float
        if s not in in_q:
            q.append(s)
            in_q.add(s)

    parsed_adj = {}

    def _get_edges(u):
        edges = parsed_adj.get(u)
        if edges is not None:
            return edges
        edges = []
        for v, e in G_succ[u].items():
            w_e = weight(u, v, e)
            tw = type(w_e)
            if tw is int:
                edges.append((v, False, Fraction(w_e), 0, None))
                continue
            if tw is float:
                if w_e != w_e or w_e == inf:
                    continue
                if w_e == -inf:
                    edges.append((v, True, None, 2, float))
                else:
                    edges.append((v, False, Fraction(w_e), 2, float))
                continue
            if w_e is None:
                continue
            item_fn = getattr(w_e, "item", None)
            if callable(item_fn):
                w_e = item_fn()
                if w_e is None:
                    continue
                tw = type(w_e)
                if tw is int:
                    edges.append((v, False, Fraction(w_e), 0, None))
                    continue
                if tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    if w_e == -inf:
                        edges.append((v, True, None, 2, float))
                    else:
                        edges.append((v, False, Fraction(w_e), 2, float))
                    continue
            if isinstance(w_e, Decimal):
                if w_e.is_nan():
                    continue
                if w_e.is_infinite():
                    if w_e > 0:
                        continue
                    edges.append((v, True, None, 3, None))
                else:
                    edges.append((v, False, Fraction(w_e), 3, None))
            elif isinstance(w_e, Integral):
                edges.append((v, False, Fraction(int(w_e)), 0, None))
            elif isinstance(w_e, Fraction):
                edges.append((v, False, Fraction(w_e), 1, None))
            else:
                if w_e != w_e or w_e == inf:
                    continue
                ft = tw if issubclass(tw, float) else float
                if w_e == -inf:
                    edges.append((v, True, None, 2, ft))
                else:
                    edges.append((v, False, _to_fraction(w_e), 2, ft))
        parsed_adj[u] = edges
        return edges

    count = {}
    while q:
        u = q.popleft()
        in_q.remove(u)
        fu, ku = exact_dist[u]
        tag_u = node_tag[u]
        for v, w_neg_inf, w_frac, w_tag, w_ftype in _get_edges(u):
            if w_neg_inf:
                neg_inf_in[v].add(u)
                cand = (-1, ku + 1 if fu < 0 else 1)
            elif fu < 0:
                cand = (-1, ku + 1)
            else:
                cand = (0, ku + w_frac)

            old = exact_dist.get(v)
            if old is None or cand < old:
                if heuristic:
                    if v in recent_update[u]:
                        if _extract_negative_cycle(exact_pred_edge, u, v) is not None:
                            exact_pred.setdefault(v, []).append(u)
                            exact_pred_edge[v] = u
                            pred.clear()
                            pred.update(exact_pred)
                            pred_edge.clear()
                            pred_edge.update(exact_pred_edge)
                            return v
                    if v in exact_pred_edge and exact_pred_edge[v] == u:
                        recent_update[v] = recent_update[u]
                    else:
                        recent_update[v] = (u, v)

                if v not in in_q:
                    q.append(v)
                    in_q.add(v)
                    count_v = count.get(v, 0) + 1
                    if count_v % n == 0:
                        if _extract_negative_cycle(exact_pred_edge, u, v) is not None:
                            exact_pred[v] = [u]
                            exact_pred_edge[v] = u
                            pred.clear()
                            pred.update(exact_pred)
                            pred_edge.clear()
                            pred_edge.update(exact_pred_edge)
                            return v
                    count[v] = count_v

                exact_dist[v] = cand
                exact_pred[v] = [u]
                exact_pred_sets.pop(v, None)
                exact_pred_edge[v] = u
                cand_tag = tag_u if tag_u >= w_tag else w_tag
                node_tag[v] = cand_tag
                if cand_tag == 2:
                    if tag_u == 2:
                        ft_u = node_ftype[u]
                        if w_tag == 2:
                            node_ftype[v] = ft_u if ft_u is w_ftype else float
                        else:
                            node_ftype[v] = ft_u
                    else:
                        node_ftype[v] = w_ftype
            elif cand == old and u != v:
                s = exact_pred_sets.get(v)
                if s is None:
                    s = set(exact_pred[v])
                    exact_pred_sets[v] = s
                if u not in s:
                    s.add(u)
                    exact_pred[v].append(u)

    # Because (-1, hops) compares by minimum hop count, a -inf cycle does not
    # loop indefinitely in SPFA. Check at most one BFS per unique target `v`
    # receiving a reached -inf edge (O(VE)), then check finite negative cycles
    # within the -inf-reached subgraph.
    if neg_inf_in:
        for v, srcs_u in neg_inf_in.items():
            if v in srcs_u:
                exact_pred_edge[v] = v
                pred_edge.clear()
                pred_edge.update(exact_pred_edge)
                return v
            bfs_q = deque([v])
            parent = {v: None}
            found_u = None
            while bfs_q and found_u is None:
                a = bfs_q.popleft()
                for b, _, _, _, _ in _get_edges(a):
                    if b in srcs_u:
                        parent[b] = a
                        found_u = b
                        break
                    if b not in parent:
                        parent[b] = a
                        bfs_q.append(b)
            if found_u is not None:
                cur = found_u
                while cur != v:
                    p = parent[cur]
                    exact_pred_edge[cur] = p
                    cur = p
                exact_pred_edge[v] = found_u
                pred_edge.clear()
                pred_edge.update(exact_pred_edge)
                return v

    neg_inf_nodes = {u for u, (fl, _) in exact_dist.items() if fl < 0}
    if neg_inf_nodes:
        has_sub_neg = False
        for u in neg_inf_nodes:
            for v, w_neg_inf, w_frac, _, _ in _get_edges(u):
                if v in neg_inf_nodes and not w_neg_inf and w_frac < 0:
                    has_sub_neg = True
                    break
            if has_sub_neg:
                break
        if has_sub_neg:
            sub_n = len(neg_inf_nodes)
            sub_dist = {u: _FRAC_ZERO for u in neg_inf_nodes}
            sub_pred_edge = {u: None for u in neg_inf_nodes}
            sub_q = deque(neg_inf_nodes)
            sub_in_q = set(neg_inf_nodes)
            sub_count = {}
            while sub_q:
                u = sub_q.popleft()
                sub_in_q.remove(u)
                du = sub_dist[u]
                for v, w_neg_inf, w_frac, _, _ in _get_edges(u):
                    if v not in neg_inf_nodes or w_neg_inf:
                        continue
                    cand_d = du + w_frac
                    if cand_d < sub_dist[v]:
                        if v not in sub_in_q:
                            sub_q.append(v)
                            sub_in_q.add(v)
                            cv = sub_count.get(v, 0) + 1
                            if cv % sub_n == 0:
                                if (
                                    _extract_negative_cycle(sub_pred_edge, u, v)
                                    is not None
                                ):
                                    sub_pred_edge[v] = u
                                    pred_edge.clear()
                                    pred_edge.update(sub_pred_edge)
                                    return v
                            sub_count[v] = cv
                        sub_dist[v] = cand_d
                        sub_pred_edge[v] = u

    out_dist = {}
    for node, (flag, q_val) in exact_dist.items():
        if exact_pred_edge.get(node) is None and node in init_dist:
            out_dist[node] = init_dist[node]
        else:
            tag = node_tag[node]
            if flag < 0:
                if tag == 3:
                    out_dist[node] = Decimal("-Infinity")
                elif tag == 2:
                    ft = node_ftype[node]
                    out_dist[node] = -math.inf if ft is float else ft(-math.inf)
                else:
                    out_dist[node] = -math.inf
            elif tag == 0:
                out_dist[node] = int(q_val.numerator)
            elif tag == 1:
                out_dist[node] = q_val
            elif tag == 3:
                out_dist[node] = Decimal(q_val.numerator) / Decimal(q_val.denominator)
            else:
                ft = node_ftype[node]
                val = _fraction_to_float(q_val)
                out_dist[node] = val if ft is float else ft(val)

    for s in sources:
        if s not in out_dist and s in init_dist:
            out_dist[s] = init_dist[s]

    pred.clear()
    pred.update(exact_pred)
    dist.clear()
    dist.update(out_dist)
    pred_edge.clear()
    pred_edge.update(exact_pred_edge)
    return None


def _inner_bellman_ford(
    G,
    sources,
    weight,
    pred,
    dist=None,
    heuristic=True,
    pred_edge=None,
):
    """Inner Relaxation loop for Bellman–Ford algorithm.

    This is an implementation of the SPFA variant.
    See https://en.wikipedia.org/wiki/Shortest_Path_Faster_Algorithm

    Parameters
    ----------
    G : NetworkX graph

    sources : list
        List of source nodes. The shortest path from any of the source
        nodes will be found if multiple sources are provided.

    weight : function
        The weight of an edge is the value returned by the function. The
        function must accept exactly three positional arguments: the two
        endpoints of an edge and the dictionary of edge attributes for
        that edge. The function must return a number.

    pred : dict of lists
        dict to store a list of predecessors keyed by that node

    dist : dict, optional (default=None)
        dict to store distance from source to the keyed node
        If None, returned dist dict contents default to 0 for every node in the
        source list

    heuristic : bool
        Determines whether to use a heuristic to early detect negative
        cycles at a hopefully negligible cost.

    pred_edge : dict, optional (default=None)
        If provided, stores the single strict-improvement predecessor for each
        node and ensures a negative cycle is present in `pred_edge` reachable
        from the returned node before returning.

    Returns
    -------
    node or None
        Return a node `v` where processing discovered a negative cycle.
        If no negative cycle found, return None.

    Raises
    ------
    NodeNotFound
        If any of `source` is not in `G`.
    """
    for s in sources:
        if s not in G:
            raise nx.NodeNotFound(f"Source {s} not in G")

    if pred is None:
        pred = {v: [] for v in sources}

    if dist is None:
        dist = {v: 0 for v in sources}

    init_dist = dict(dist)
    init_pred = {v: list(p) for v, p in pred.items()}

    # Heuristic Storage setup. Note: use None because nodes cannot be None
    nonexistent_edge = (None, None)
    if pred_edge is None:
        pred_edge = {v: None for v in sources}
        check_cycle = False
    else:
        for v in sources:
            pred_edge.setdefault(v, None)
        check_cycle = True
    recent_update = {v: nonexistent_edge for v in sources}

    G_succ = G._adj  # For speed-up (and works for both directed and undirected graphs)
    inf = float("inf")
    n = len(G)
    max_safe_int = _MAX_EXACT_FLOAT_INT

    has_inexact = False
    has_neg = False
    has_large_int = False
    has_decimal = False
    has_non_float_inexact = False
    has_neg_inf = False
    for d0 in init_dist.values():
        td = type(d0)
        if td is int:
            if not has_large_int and (d0 > max_safe_int or d0 < -max_safe_int):
                has_large_int = True
        elif td is float:
            has_inexact = True
            if d0 == -inf:
                has_neg_inf = True
        elif isinstance(d0, float):
            has_inexact = True
            if d0 == -inf:
                has_neg_inf = True
        elif isinstance(d0, Integral):
            if not has_large_int and abs(int(d0)) > max_safe_int:
                has_large_int = True
        elif isinstance(d0, Decimal):
            has_inexact = True
            has_non_float_inexact = True
            has_decimal = True
            if d0.is_infinite() and d0 < 0:
                has_neg_inf = True
        elif not isinstance(d0, Fraction):
            has_inexact = True
            has_non_float_inexact = True
            if not _is_nan(d0) and d0 == -inf:
                has_neg_inf = True

    needs_exact = False
    count = {}
    q = deque(sources)
    in_q = set(sources)
    skipped = set()
    last_expanded_dist = {}
    pred_sets = {}
    while q:
        u = q.popleft()
        in_q.remove(u)

        # Skip relaxations if any of the predecessors of u is in the queue.
        if all(pred_u not in in_q for pred_u in pred[u]):
            skipped.discard(u)
            dist_u = dist[u]
            if has_inexact:
                if isinstance(dist_u, Decimal):
                    if dist_u.is_nan() or (dist_u.is_infinite() and dist_u > 0):
                        continue
                elif dist_u != dist_u or dist_u == inf:
                    continue
            prev_dist_u = last_expanded_dist.get(u)
            last_expanded_dist[u] = dist_u
            for v, e in G_succ[u].items():
                w_e = weight(u, v, e)
                tw = type(w_e)
                if tw is int:
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_large_int and (
                        w_e > max_safe_int or w_e < -max_safe_int
                    ):
                        has_large_int = True
                elif tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_neg_inf and w_e == -inf:
                        has_neg_inf = True
                    has_inexact = True
                else:
                    if w_e is None:
                        continue
                    item_fn = getattr(w_e, "item", None)
                    if callable(item_fn):
                        w_e = item_fn()
                        if w_e is None:
                            continue
                        tw = type(w_e)
                    if tw is int:
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and (
                            w_e > max_safe_int or w_e < -max_safe_int
                        ):
                            has_large_int = True
                    elif tw is float:
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, float):
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, Integral):
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and abs(int(w_e)) > max_safe_int:
                            has_large_int = True
                    elif isinstance(w_e, Decimal):
                        if w_e.is_nan():
                            continue
                        if w_e.is_infinite():
                            if w_e > 0:
                                continue
                            has_neg_inf = True
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        has_decimal = True
                    elif isinstance(w_e, Fraction):
                        if not has_neg and w_e < 0:
                            has_neg = True
                    else:
                        if _is_nan(w_e) or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True

                if has_decimal:
                    try:
                        dist_v = dist_u + w_e
                    except InvalidOperation:
                        continue
                    except OverflowError:
                        needs_exact = True
                        break
                    if isinstance(dist_v, Decimal):
                        if dist_v.is_nan():
                            continue
                        if dist_v.is_infinite() and not (
                            (isinstance(dist_u, Decimal) and dist_u.is_infinite())
                            or (isinstance(w_e, Decimal) and w_e.is_infinite())
                        ):
                            needs_exact = True
                            break
                    elif (
                        (dist_v == inf or dist_v == -inf)
                        and dist_u != -inf
                        and w_e != -inf
                    ):
                        needs_exact = True
                        break
                else:
                    try:
                        dist_v = dist_u + w_e
                    except OverflowError:
                        needs_exact = True
                        break
                    if (
                        has_inexact
                        and (dist_v == inf or dist_v == -inf)
                        and dist_u != -inf
                        and w_e != -inf
                    ):
                        needs_exact = True
                        break

                old_v = dist.get(v)
                if old_v is None or dist_v < old_v:
                    # In this conditional branch we are updating the path with v.
                    # If it happens that some earlier update also added node v
                    # that implies the existence of a negative cycle since
                    # after the update node v would lie on the update path twice.
                    # The update path is stored up to one of the source nodes,
                    # therefore u is always in the dict recent_update
                    if heuristic:
                        if v in recent_update[u]:
                            if has_inexact and has_neg:
                                cycle = _extract_negative_cycle(pred_edge, u, v)
                                if cycle is not None:
                                    if _cycle_is_negative(G_succ, weight, cycle):
                                        pred[v].append(u)
                                        pred_edge[v] = u
                                        return v
                                    needs_exact = True
                                    break
                            elif (
                                not check_cycle
                                or _extract_negative_cycle(pred_edge, u, v) is not None
                            ):
                                # Negative cycle found!
                                pred[v].append(u)
                                pred_edge[v] = u
                                return v

                        # Transfer the recent update info from u to v if the
                        # same source node is the head of the update path.
                        # If the source node is responsible for the cost update,
                        # then clear the history and use it instead.
                        if v in pred_edge and pred_edge[v] == u:
                            recent_update[v] = recent_update[u]
                        else:
                            recent_update[v] = (u, v)

                    if v not in in_q:
                        q.append(v)
                        in_q.add(v)
                        count_v = count.get(v, 0) + 1
                        if count_v % n == 0:
                            if has_inexact and has_neg:
                                cycle = _extract_negative_cycle(pred_edge, u, v)
                                if cycle is not None:
                                    if _cycle_is_negative(G_succ, weight, cycle):
                                        pred[v] = [u]
                                        pred_edge[v] = u
                                        return v
                                    needs_exact = True
                                    break
                                if count_v >= 2 * n:
                                    needs_exact = True
                                    break
                            elif (
                                not check_cycle
                                or _extract_negative_cycle(pred_edge, u, v) is not None
                            ):
                                # Negative cycle found!
                                pred[v] = [u]
                                pred_edge[v] = u
                                return v

                        count[v] = count_v
                    dist[v] = dist_v
                    pred[v] = [u]
                    pred_sets.pop(v, None)
                    pred_edge[v] = u

                elif u != v and dist_v == old_v:
                    s = pred_sets.get(v)
                    if prev_dist_u is not None:
                        try:
                            prev_same = prev_dist_u + w_e == dist_v
                        except InvalidOperation:
                            prev_same = False
                        except OverflowError:
                            needs_exact = True
                            break
                    else:
                        prev_same = False
                    if prev_same:
                        if s is None:
                            s = set(pred[v])
                            pred_sets[v] = s
                        if u not in s:
                            s.add(u)
                            pred[v].append(u)
                    elif s is None:
                        pred[v].append(u)
                    elif u not in s:
                        s.add(u)
                        pred[v].append(u)
                    if v in skipped and v not in in_q:
                        q.append(v)
                        in_q.add(v)
            if needs_exact:
                break
        else:
            skipped.add(u)

    if not needs_exact and has_inexact and has_neg:
        if has_large_int or has_non_float_inexact or has_neg_inf:
            needs_exact = True

        # 1. Check strict-improvement predecessor pointers first: any cycle
        # with exact negative sum is a genuine negative cycle; any non-negative
        # cycle in pred_edge indicates float drift and requires exact fallback.
        if not needs_exact:
            state = {}
            for start in pred_edge:
                if state.get(start, 0) != 0:
                    continue
                chain = []
                pos_map = {}
                curr = start
                while curr is not None and state.get(curr, 0) == 0:
                    state[curr] = 1
                    pos_map[curr] = len(chain)
                    chain.append(curr)
                    curr = pred_edge.get(curr)
                if curr is not None and state.get(curr) == 1:
                    cycle = [curr]
                    cycle.extend(reversed(chain[pos_map[curr] :]))
                    if _cycle_is_negative(G_succ, weight, cycle):
                        return curr
                    needs_exact = True
                    break
                for node in chain:
                    state[node] = 2

        # 2. Dekker FastTwoSum certificate: verify no float-absorbed negative
        # cycle exists on reached nodes (including self-loops and tie cycles).
        if not needs_exact and _needs_exact_float_fallback(G_succ, weight, dist, dist):
            needs_exact = True

    if needs_exact:
        return _inner_bellman_ford_exact(
            G,
            sources,
            weight,
            pred,
            dist,
            init_dist,
            init_pred,
            pred_edge,
            heuristic,
        )

    # successfully found shortest_path. No negative cycles found.
    return None


@nx._dispatchable(edge_attrs="weight")
def bellman_ford_path(G, source, target, weight="weight"):
    """Returns the shortest path from source to target in a weighted graph G.

    Parameters
    ----------
    G : NetworkX graph

    source : node
        Starting node

    target : node
        Ending node

    weight : string or function (default="weight")
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    path : list
        List of nodes in a shortest path.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> nx.bellman_ford_path(G, 0, 4)
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    See Also
    --------
    dijkstra_path, bellman_ford_path_length
    """
    length, path = single_source_bellman_ford(G, source, target=target, weight=weight)
    return path


@nx._dispatchable(edge_attrs="weight")
def bellman_ford_path_length(G, source, target, weight="weight"):
    """Returns the shortest path length from source to target
    in a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        starting node for path

    target : node label
        ending node for path

    weight : string or function (default="weight")
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    length : number
        Shortest path length.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> nx.bellman_ford_path_length(G, 0, 4)
    4

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    See Also
    --------
    dijkstra_path_length, bellman_ford_path
    """
    if source == target:
        if source not in G:
            raise nx.NodeNotFound(f"Node {source} not found in graph")
        return 0

    weight = _weight_function(G, weight)

    length = _bellman_ford(G, [source], weight, target=target)

    try:
        return length[target]
    except KeyError as err:
        raise nx.NetworkXNoPath(f"node {target} not reachable from {source}") from err


@nx._dispatchable(edge_attrs="weight")
def single_source_bellman_ford_path(G, source, weight="weight"):
    """Compute shortest path between source and all other reachable
    nodes for a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node
        Starting node for path.

    weight : string or function (default="weight")
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    paths : dictionary
        Dictionary of shortest path lengths keyed by target.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> path = nx.single_source_bellman_ford_path(G, 0)
    >>> path[4]
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    See Also
    --------
    single_source_dijkstra, single_source_bellman_ford

    """
    (length, path) = single_source_bellman_ford(G, source, weight=weight)
    return path


@nx._dispatchable(edge_attrs="weight")
def single_source_bellman_ford_path_length(G, source, weight="weight"):
    """Compute the shortest path length between source and all other
    reachable nodes for a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        Starting node for path

    weight : string or function (default="weight")
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    length : dictionary
        Dictionary of shortest path length keyed by target

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length = nx.single_source_bellman_ford_path_length(G, 0)
    >>> length[4]
    4
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"{node}: {length[node]}")
    0: 0
    1: 1
    2: 2
    3: 3
    4: 4

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    See Also
    --------
    single_source_dijkstra, single_source_bellman_ford

    """
    weight = _weight_function(G, weight)
    return _bellman_ford(G, [source], weight)


@nx._dispatchable(edge_attrs="weight")
def single_source_bellman_ford(G, source, target=None, weight="weight"):
    """Compute shortest paths and lengths in a weighted graph G.

    Uses Bellman-Ford algorithm for shortest paths.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        Starting node for path

    target : node label, optional
        Ending node for path

    weight : string or function
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    distance, path : pair of dictionaries, or numeric and list
        If target is None, returns a tuple of two dictionaries keyed by node.
        The first dictionary stores distance from one of the source nodes.
        The second stores the path from one of the sources to that node.
        If target is not None, returns a tuple of (distance, path) where
        distance is the distance from source to target and path is a list
        representing the path from source to target.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length, path = nx.single_source_bellman_ford(G, 0)
    >>> length[4]
    4
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"{node}: {length[node]}")
    0: 0
    1: 1
    2: 2
    3: 3
    4: 4
    >>> path[4]
    [0, 1, 2, 3, 4]
    >>> length, path = nx.single_source_bellman_ford(G, 0, 1)
    >>> length
    1
    >>> path
    [0, 1]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    See Also
    --------
    single_source_dijkstra
    single_source_bellman_ford_path
    single_source_bellman_ford_path_length
    """
    if source == target:
        if source not in G:
            raise nx.NodeNotFound(f"Node {source} is not found in the graph")
        return (0, [source])

    weight = _weight_function(G, weight)

    paths = {source: [source]}  # dictionary of paths
    dist = _bellman_ford(G, [source], weight, paths=paths, target=target)
    if target is None:
        return (dist, paths)
    try:
        return (dist[target], paths[target])
    except KeyError as err:
        msg = f"Node {target} not reachable from {source}"
        raise nx.NetworkXNoPath(msg) from err


@nx._dispatchable(edge_attrs="weight")
def all_pairs_bellman_ford_path_length(G, weight="weight"):
    """Compute shortest path lengths between all nodes in a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default="weight")
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    distance : iterator
        (source, dictionary) iterator with dictionary keyed by target and
        shortest path length as the key value.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length = dict(nx.all_pairs_bellman_ford_path_length(G))
    >>> for node in [0, 1, 2, 3, 4]:
    ...     print(f"1 - {node}: {length[1][node]}")
    1 - 0: 1
    1 - 1: 0
    1 - 2: 1
    1 - 3: 2
    1 - 4: 3
    >>> length[3][2]
    1
    >>> length[2][2]
    0

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The dictionary returned only has keys for reachable node pairs.
    """
    length = single_source_bellman_ford_path_length
    for n in G:
        yield (n, dict(length(G, n, weight=weight)))


@nx._dispatchable(edge_attrs="weight")
def all_pairs_bellman_ford_path(G, weight="weight"):
    """Compute shortest paths between all nodes in a weighted graph.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default="weight")
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    paths : iterator
        (source, dictionary) iterator with dictionary keyed by target and
        shortest path as the key value.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> path = dict(nx.all_pairs_bellman_ford_path(G))
    >>> path[0][4]
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    See Also
    --------
    floyd_warshall, all_pairs_dijkstra_path

    """
    path = single_source_bellman_ford_path
    for n in G:
        yield (n, path(G, n, weight=weight))


@nx._dispatchable(edge_attrs="weight")
def goldberg_radzik(G, source, weight="weight"):
    """Compute shortest path lengths and predecessors on shortest paths
    in weighted graphs.

    The algorithm has a running time of $O(mn)$ where $n$ is the number of
    nodes and $m$ is the number of edges.  It is slower than Dijkstra but
    can handle negative edge weights.

    Parameters
    ----------
    G : NetworkX graph
        The algorithm works for all types of graphs, including directed
        graphs and multigraphs.

    source : node label
        Starting node for path

    weight : string or function
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    pred, dist : dictionaries
        Returns two dictionaries keyed by node to predecessor in the
        path and to the distance from the source respectively.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    NetworkXUnbounded
        If the (di)graph contains a negative (di)cycle, the
        algorithm raises an exception to indicate the presence of the
        negative (di)cycle.  Note: any negative weight edge in an
        undirected graph is a negative cycle.

        As of NetworkX v3.2, a zero weight cycle is no longer
        incorrectly reported as a negative weight cycle.


    Examples
    --------
    >>> G = nx.path_graph(5, create_using=nx.DiGraph())
    >>> pred, dist = nx.goldberg_radzik(G, 0)
    >>> sorted(pred.items())
    [(0, None), (1, 0), (2, 1), (3, 2), (4, 3)]
    >>> sorted(dist.items())
    [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

    >>> G = nx.cycle_graph(5, create_using=nx.DiGraph())
    >>> G[1][2]["weight"] = -7
    >>> nx.goldberg_radzik(G, 0)
    Traceback (most recent call last):
        ...
    networkx.exception.NetworkXUnbounded: Negative cycle detected.

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The dictionaries returned only have keys for nodes reachable from
    the source.

    In the case where the (di)graph is not connected, if a component
    not containing the source contains a negative (di)cycle, it
    will not be detected.

    """
    if source not in G:
        raise nx.NodeNotFound(f"Node {source} is not found in the graph")
    weight = _weight_function(G, weight)

    if len(G) == 1:
        if source in G._adj[source]:
            w = weight(source, source, G._adj[source][source])
            tw = type(w)
            if tw is not int and tw is not float:
                item_fn = getattr(w, "item", None)
                if callable(item_fn):
                    w = item_fn()
            if w is not None and not _is_nan(w) and w < 0:
                raise nx.NetworkXUnbounded("Negative cycle detected.")
        return {source: None}, {source: 0}

    G_succ = G._adj  # For speed-up (and works for both directed and undirected graphs)

    inf = float("inf")
    d = {source: 0}
    pred = {source: None}

    max_safe_int = _MAX_EXACT_FLOAT_INT
    has_inexact = False
    has_neg = False
    has_large_int = False
    has_decimal = False
    has_non_float_inexact = False
    has_neg_inf = False
    needs_exact = False

    def topo_sort(relabeled):
        """Topologically sort nodes relabeled in the previous round and detect
        negative cycles.
        """
        nonlocal has_inexact, has_neg, has_large_int, has_decimal
        nonlocal has_non_float_inexact, has_neg_inf, needs_exact
        # List of nodes to scan in this round. Denoted by A in Goldberg and
        # Radzik's paper.
        to_scan = []
        # In the DFS in the loop below, neg_count records for each node the
        # number of edges of negative reduced costs on the path from a DFS root
        # to the node in the DFS forest. The reduced cost of an edge (u, v) is
        # defined as d[u] + weight[u][v] - d[v].
        #
        # neg_count also doubles as the DFS visit marker array.
        neg_count = {}
        for u in relabeled - neg_count.keys():
            d_u = d[u]
            # Skip nodes without out-edges of negative reduced costs.
            has_neg_rc = False
            for v, e in G_succ[u].items():
                w_e = weight(u, v, e)
                tw = type(w_e)
                if tw is int:
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_large_int and (
                        w_e > max_safe_int or w_e < -max_safe_int
                    ):
                        has_large_int = True
                elif tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_neg_inf and w_e == -inf:
                        has_neg_inf = True
                    has_inexact = True
                else:
                    if w_e is None:
                        continue
                    item_fn = getattr(w_e, "item", None)
                    if callable(item_fn):
                        w_e = item_fn()
                        if w_e is None:
                            continue
                        tw = type(w_e)
                    if tw is int:
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and (
                            w_e > max_safe_int or w_e < -max_safe_int
                        ):
                            has_large_int = True
                    elif tw is float:
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, float):
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, Integral):
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and abs(int(w_e)) > max_safe_int:
                            has_large_int = True
                    elif isinstance(w_e, Decimal):
                        if w_e.is_nan():
                            continue
                        if w_e.is_infinite():
                            if w_e > 0:
                                continue
                            has_neg_inf = True
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        has_decimal = True
                    elif isinstance(w_e, Fraction):
                        if not has_neg and w_e < 0:
                            has_neg = True
                    else:
                        if _is_nan(w_e) or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                if has_decimal:
                    try:
                        t_uv = d_u + w_e
                    except InvalidOperation:
                        continue
                    except OverflowError:
                        needs_exact = True
                        return []
                    if isinstance(t_uv, Decimal):
                        if t_uv.is_nan():
                            continue
                        if t_uv.is_infinite() and not (
                            (isinstance(d_u, Decimal) and d_u.is_infinite())
                            or (isinstance(w_e, Decimal) and w_e.is_infinite())
                        ):
                            needs_exact = True
                            return []
                    elif (t_uv == inf or t_uv == -inf) and d_u != -inf and w_e != -inf:
                        needs_exact = True
                        return []
                else:
                    try:
                        t_uv = d_u + w_e
                    except OverflowError:
                        needs_exact = True
                        return []
                    if (
                        has_inexact
                        and (t_uv == inf or t_uv == -inf)
                        and d_u != -inf
                        and w_e != -inf
                    ):
                        needs_exact = True
                        return []
                d_v = d.get(v)
                if d_v is None or t_uv < d_v:
                    has_neg_rc = True
                    break
            if not has_neg_rc:
                continue
            # Nonrecursive DFS that inserts nodes reachable from u via edges of
            # nonpositive reduced costs into to_scan in (reverse) topological
            # order.
            stack = [(u, iter(G_succ[u].items()))]
            in_stack = {u}
            neg_count[u] = 0
            while stack:
                u, it = stack[-1]
                try:
                    v, e = next(it)
                except StopIteration:
                    to_scan.append(u)
                    stack.pop()
                    in_stack.remove(u)
                    continue
                w_e = weight(u, v, e)
                tw = type(w_e)
                if tw is int:
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_large_int and (
                        w_e > max_safe_int or w_e < -max_safe_int
                    ):
                        has_large_int = True
                elif tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_neg_inf and w_e == -inf:
                        has_neg_inf = True
                    has_inexact = True
                else:
                    if w_e is None:
                        continue
                    item_fn = getattr(w_e, "item", None)
                    if callable(item_fn):
                        w_e = item_fn()
                        if w_e is None:
                            continue
                        tw = type(w_e)
                    if tw is int:
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and (
                            w_e > max_safe_int or w_e < -max_safe_int
                        ):
                            has_large_int = True
                    elif tw is float:
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, float):
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, Integral):
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and abs(int(w_e)) > max_safe_int:
                            has_large_int = True
                    elif isinstance(w_e, Decimal):
                        if w_e.is_nan():
                            continue
                        if w_e.is_infinite():
                            if w_e > 0:
                                continue
                            has_neg_inf = True
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        has_decimal = True
                    elif isinstance(w_e, Fraction):
                        if not has_neg and w_e < 0:
                            has_neg = True
                    else:
                        if _is_nan(w_e) or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                d_u = d[u]
                if has_decimal:
                    try:
                        t = d_u + w_e
                    except InvalidOperation:
                        continue
                    except OverflowError:
                        needs_exact = True
                        return []
                    if isinstance(t, Decimal):
                        if t.is_nan():
                            continue
                        if t.is_infinite() and not (
                            (isinstance(d_u, Decimal) and d_u.is_infinite())
                            or (isinstance(w_e, Decimal) and w_e.is_infinite())
                        ):
                            needs_exact = True
                            return []
                    elif (t == inf or t == -inf) and d_u != -inf and w_e != -inf:
                        needs_exact = True
                        return []
                else:
                    try:
                        t = d_u + w_e
                    except OverflowError:
                        needs_exact = True
                        return []
                    if (
                        has_inexact
                        and (t == inf or t == -inf)
                        and d_u != -inf
                        and w_e != -inf
                    ):
                        needs_exact = True
                        return []
                d_v = d.get(v)
                if d_v is None or t < d_v:
                    d[v] = t
                    pred[v] = u
                    if v not in neg_count:
                        neg_count[v] = neg_count[u] + 1
                        stack.append((v, iter(G_succ[v].items())))
                        in_stack.add(v)
                    elif v in in_stack and neg_count[u] + 1 > neg_count[v]:
                        # (u, v) is a back edge, and the cycle formed by the
                        # path v to u and (u, v) contains at least one edge of
                        # negative reduced cost. The cycle must be of negative
                        # cost.
                        if has_inexact:
                            stack_nodes = [node for node, _ in stack]
                            cycle = stack_nodes[stack_nodes.index(v) :]
                            cycle.append(v)
                            if _cycle_is_negative(G_succ, weight, cycle):
                                raise nx.NetworkXUnbounded("Negative cycle detected.")
                            needs_exact = True
                            return []
                        raise nx.NetworkXUnbounded("Negative cycle detected.")
        to_scan.reverse()
        return to_scan

    def relax(to_scan):
        """Relax out-edges of relabeled nodes."""
        nonlocal has_inexact, has_neg, has_large_int, has_decimal
        nonlocal has_non_float_inexact, has_neg_inf, needs_exact
        relabeled = set()
        # Scan nodes in to_scan in topological order and relax incident
        # out-edges. Add the relabeled nodes to labeled.
        for u in to_scan:
            d_u = d[u]
            for v, e in G_succ[u].items():
                w_e = weight(u, v, e)
                tw = type(w_e)
                if tw is int:
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_large_int and (
                        w_e > max_safe_int or w_e < -max_safe_int
                    ):
                        has_large_int = True
                elif tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    if not has_neg and w_e < 0:
                        has_neg = True
                    if not has_neg_inf and w_e == -inf:
                        has_neg_inf = True
                    has_inexact = True
                else:
                    if w_e is None:
                        continue
                    item_fn = getattr(w_e, "item", None)
                    if callable(item_fn):
                        w_e = item_fn()
                        if w_e is None:
                            continue
                        tw = type(w_e)
                    if tw is int:
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and (
                            w_e > max_safe_int or w_e < -max_safe_int
                        ):
                            has_large_int = True
                    elif tw is float:
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, float):
                        if w_e != w_e or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                        has_inexact = True
                    elif isinstance(w_e, Integral):
                        if not has_neg and w_e < 0:
                            has_neg = True
                        if not has_large_int and abs(int(w_e)) > max_safe_int:
                            has_large_int = True
                    elif isinstance(w_e, Decimal):
                        if w_e.is_nan():
                            continue
                        if w_e.is_infinite():
                            if w_e > 0:
                                continue
                            has_neg_inf = True
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        has_decimal = True
                    elif isinstance(w_e, Fraction):
                        if not has_neg and w_e < 0:
                            has_neg = True
                    else:
                        if _is_nan(w_e) or w_e == inf:
                            continue
                        if not has_neg and w_e < 0:
                            has_neg = True
                        has_inexact = True
                        has_non_float_inexact = True
                        if not has_neg_inf and w_e == -inf:
                            has_neg_inf = True
                if has_decimal:
                    try:
                        t = d_u + w_e
                    except InvalidOperation:
                        continue
                    except OverflowError:
                        needs_exact = True
                        return set()
                    if isinstance(t, Decimal):
                        if t.is_nan():
                            continue
                        if t.is_infinite() and not (
                            (isinstance(d_u, Decimal) and d_u.is_infinite())
                            or (isinstance(w_e, Decimal) and w_e.is_infinite())
                        ):
                            needs_exact = True
                            return set()
                    elif (t == inf or t == -inf) and d_u != -inf and w_e != -inf:
                        needs_exact = True
                        return set()
                else:
                    try:
                        t = d_u + w_e
                    except OverflowError:
                        needs_exact = True
                        return set()
                    if (
                        has_inexact
                        and (t == inf or t == -inf)
                        and d_u != -inf
                        and w_e != -inf
                    ):
                        needs_exact = True
                        return set()
                d_v = d.get(v)
                if d_v is None or t < d_v:
                    d[v] = t
                    pred[v] = u
                    relabeled.add(v)
        return relabeled

    # Set of nodes relabeled in the last round of scan operations. Denoted by B
    # in Goldberg and Radzik's paper.
    relabeled = {source}
    rounds = 0
    max_rounds = len(G)

    while relabeled:
        to_scan = topo_sort(relabeled)
        if needs_exact:
            break
        relabeled = relax(to_scan)
        if needs_exact:
            break
        rounds += 1
        if has_inexact and rounds > max_rounds:
            needs_exact = True
            break

    if not needs_exact and has_inexact and has_neg:
        if has_large_int or has_non_float_inexact or has_neg_inf:
            needs_exact = True

        # 1. Check strict-improvement predecessor pointers for cycles.
        if not needs_exact:
            state = {}
            for start in pred:
                if state.get(start, 0) != 0:
                    continue
                chain = []
                pos_map = {}
                curr = start
                while curr is not None and state.get(curr, 0) == 0:
                    state[curr] = 1
                    pos_map[curr] = len(chain)
                    chain.append(curr)
                    curr = pred.get(curr)
                if curr is not None and state.get(curr) == 1:
                    cycle = [curr]
                    cycle.extend(reversed(chain[pos_map[curr] :]))
                    if _cycle_is_negative(G_succ, weight, cycle):
                        raise nx.NetworkXUnbounded("Negative cycle detected.")
                    needs_exact = True
                    break
                for node in chain:
                    state[node] = 2

        # 2. Dekker FastTwoSum certificate over reached nodes only.
        if not needs_exact and _needs_exact_float_fallback(G_succ, weight, d, pred):
            needs_exact = True

    if needs_exact:
        bf_pred = {source: []}
        bf_dist = {source: 0}
        bf_pred_edge = {source: None}
        if (
            _inner_bellman_ford_exact(
                G,
                [source],
                weight,
                bf_pred,
                bf_dist,
                {source: 0},
                {source: []},
                bf_pred_edge,
                True,
            )
            is not None
        ):
            raise nx.NetworkXUnbounded("Negative cycle detected.")
        return bf_pred_edge, bf_dist

    d = {u: d[u] for u in pred}
    return pred, d


@nx._dispatchable(edge_attrs="weight")
def negative_edge_cycle(G, weight="weight", heuristic=True):
    """Returns True if there exists a negative edge cycle anywhere in G.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    heuristic : bool
        Determines whether to use a heuristic to early detect negative
        cycles at a negligible cost. In case of graphs with a negative cycle,
        the performance of detection increases by at least an order of magnitude.

    Returns
    -------
    negative_cycle : bool
        True if a negative edge cycle exists, otherwise False.

    Examples
    --------
    >>> G = nx.cycle_graph(5, create_using=nx.DiGraph())
    >>> print(nx.negative_edge_cycle(G))
    False
    >>> G[1][2]["weight"] = -7
    >>> print(nx.negative_edge_cycle(G))
    True

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    This algorithm runs multi-source Bellman-Ford starting from every node
    in `G` with initial distance ``0`` so negative cycles in any component
    are detected without mutating `G`.
    """
    if G.size() == 0:
        return False

    try:
        _bellman_ford(
            G,
            list(G),
            _weight_function(G, weight),
            pred={v: [] for v in G},
            dist={v: 0 for v in G},
            heuristic=heuristic,
        )
    except nx.NetworkXUnbounded:
        return True
    return False


@nx._dispatchable(edge_attrs="weight")
def find_negative_cycle(G, source, weight="weight"):
    """Returns a cycle with negative total weight if it exists.

    Bellman-Ford is used to find shortest_paths. That algorithm
    stops if there exists a negative cycle. This algorithm
    picks up from there and returns the found negative cycle.

    The cycle consists of a list of nodes in the cycle order. The last
    node equals the first to make it a cycle.
    You can look up the edge weights in the original graph. In the case
    of multigraphs the relevant edge is the minimal weight edge between
    the nodes in the 2-tuple.

    If the graph has no negative cycle, a NetworkXError is raised.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
        The search for the negative cycle will start from this node.

    weight : string or function
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [(0, 1, 2), (1, 2, 2), (2, 0, 1), (1, 4, 2), (4, 0, -5)]
    ... )
    >>> nx.find_negative_cycle(G, 0)
    [4, 0, 1, 4]

    Returns
    -------
    cycle : list
        A list of nodes in the order of the cycle found. The last node
        equals the first to indicate a cycle.

    Raises
    ------
    NetworkXError
        If no negative cycle is found.
    """
    weight = _weight_function(G, weight)
    pred = {source: []}
    pred_edge = {source: None}

    v = _inner_bellman_ford(G, [source], weight, pred=pred, pred_edge=pred_edge)
    if v is None:
        raise nx.NetworkXError("No negative cycles detected.")

    # negative cycle detected... extract it from strict-improvement predecessors
    neg_cycle = _extract_negative_cycle(pred_edge, pred_edge[v], v)
    if neg_cycle is not None:
        return neg_cycle
    # should not get here...
    msg = "negative cycle detected but not identified"
    raise nx.NetworkXUnbounded(msg)


@nx._dispatchable(edge_attrs="weight")
def bidirectional_dijkstra(G, source, target, weight="weight"):
    r"""Dijkstra's algorithm for shortest paths using bidirectional search.

    Parameters
    ----------
    G : NetworkX graph

    source : node
        Starting node.

    target : node
        Ending node.

    weight : string or function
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
    length, path : number and list
        length is the distance from source to target.
        path is a list of nodes on a path from source to target.

    Raises
    ------
    NodeNotFound
        If `source` or `target` is not in `G`.

    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> length, path = nx.bidirectional_dijkstra(G, 0, 4)
    >>> print(length)
    4
    >>> print(path)
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    In practice  bidirectional Dijkstra is much more than twice as fast as
    ordinary Dijkstra.

    Ordinary Dijkstra expands nodes in a sphere-like manner from the
    source. The radius of this sphere will eventually be the length
    of the shortest path. Bidirectional Dijkstra will expand nodes
    from both the source and the target, making two spheres of half
    this radius. Volume of the first sphere is `\pi*r*r` while the
    others are `2*\pi*r/2*r/2`, making up half the volume.

    This algorithm is not guaranteed to work if edge weights
    are negative or are floating point numbers
    (overflows and roundoff errors can cause problems).

    See Also
    --------
    shortest_path
    shortest_path_length
    """
    if source not in G:
        raise nx.NodeNotFound(f"Source {source} is not in G")

    if target not in G:
        raise nx.NodeNotFound(f"Target {target} is not in G")

    if source == target:
        return (0, [source])

    is_multigraph = bool(G.is_multigraph())
    if callable(weight):
        if (
            getattr(weight, "_nx_internal_weight", False)
            and getattr(weight, "_nx_is_multigraph", None) is is_multigraph
        ):
            weight_attr = getattr(weight, "_nx_weight_attr", None)
            use_callable = False
        else:
            weight_attr = None
            use_callable = True
    else:
        weight_attr = weight
        use_callable = False

    # Init: Forward (f) and Backward (b)
    dists_f = {}  # dictionary of final distances
    dists_b = {}
    preds_f = {source: None}  # dictionary of preds
    preds_b = {target: None}

    def _build_path(meet):
        fwd = []
        curr = meet
        while curr is not None:
            fwd.append(curr)
            curr = preds_f[curr]
        fwd.reverse()
        curr = preds_b[meet]
        while curr is not None:
            fwd.append(curr)
            curr = preds_b[curr]
        return fwd

    seen_f = {source: 0}  # dict of distances to seen nodes
    seen_b = {target: 0}
    push = heappush
    pop = heappop
    c = 1
    # initialize fringe heap
    fringe_f = [(0, 0, source)]
    fringe_b = [(0, 1, target)]
    # neighbors for extracting correct neighbor information
    if G.is_directed():
        adj_f = G._succ
        adj_b = G._pred
    else:
        adj_f = G._adj
        adj_b = G._adj
    # variables to hold shortest discovered path
    finaldist = None
    meetnode = None

    # Initialize direction as backward so the first swap expands forward.
    fringe_d, fringe_o = fringe_b, fringe_f
    dists_d, dists_o = dists_b, dists_f
    seen_d, seen_o = seen_b, seen_f
    seen_d_get, seen_o_get = seen_b.get, seen_f.get
    preds_d, preds_o = preds_b, preds_f
    adj_d, adj_o = adj_b, adj_f

    if not use_callable and not is_multigraph:
        while fringe_d and fringe_o:
            fringe_d, fringe_o = fringe_o, fringe_d
            dists_d, dists_o = dists_o, dists_d
            seen_d, seen_o = seen_o, seen_d
            seen_d_get, seen_o_get = seen_o_get, seen_d_get
            preds_d, preds_o = preds_o, preds_d
            adj_d, adj_o = adj_o, adj_d

            (dist, _, v) = pop(fringe_d)
            if v in dists_d:
                continue
            dists_d[v] = dist
            seen_d[v] = dist
            if v in dists_o:
                return (finaldist, _build_path(meetnode))

            for w, d in adj_d[v].items():
                cost = d.get(weight_attr, 1)
                tc = type(cost)
                if tc is float:
                    if cost != cost:
                        continue
                elif tc is not int:
                    if cost is None:
                        continue
                    cost = _unwrap_check_cost(cost)
                    if cost is None:
                        continue
                try:
                    vw_length = dist + cost
                except OverflowError:
                    vw_length = _overflow_add_inf(dist, cost)
                seen_w = seen_d_get(w)
                if seen_w is None:
                    seen_d[w] = vw_length
                    c += 1
                    push(fringe_d, (vw_length, c, w))
                    preds_d[w] = v
                    other_w = seen_o_get(w)
                    if other_w is not None:
                        try:
                            finaldist_w = vw_length + other_w
                        except OverflowError:
                            finaldist_w = _overflow_add_inf(vw_length, other_w)
                        if finaldist is None or finaldist > finaldist_w:
                            finaldist, meetnode = finaldist_w, w
                elif vw_length < seen_w:
                    if w in dists_d:
                        raise ValueError("Contradictory paths found: negative weights?")
                    seen_d[w] = vw_length
                    c += 1
                    push(fringe_d, (vw_length, c, w))
                    preds_d[w] = v
                    other_w = seen_o_get(w)
                    if other_w is not None:
                        try:
                            finaldist_w = vw_length + other_w
                        except OverflowError:
                            finaldist_w = _overflow_add_inf(vw_length, other_w)
                        if finaldist is None or finaldist > finaldist_w:
                            finaldist, meetnode = finaldist_w, w
    elif not use_callable and is_multigraph:
        while fringe_d and fringe_o:
            fringe_d, fringe_o = fringe_o, fringe_d
            dists_d, dists_o = dists_o, dists_d
            seen_d, seen_o = seen_o, seen_d
            seen_d_get, seen_o_get = seen_o_get, seen_d_get
            preds_d, preds_o = preds_o, preds_d
            adj_d, adj_o = adj_o, adj_d

            (dist, _, v) = pop(fringe_d)
            if v in dists_d:
                continue
            dists_d[v] = dist
            seen_d[v] = dist
            if v in dists_o:
                return (finaldist, _build_path(meetnode))

            for w, d in adj_d[v].items():
                if len(d) == 1:
                    attr = d.get(0)
                    if attr is None:
                        attr = next(iter(d.values()))
                    cost = attr.get(weight_attr, 1)
                    tc = type(cost)
                    if tc is float:
                        if cost != cost:
                            continue
                    elif tc is not int:
                        if cost is None:
                            continue
                        cost = _unwrap_check_cost(cost)
                        if cost is None:
                            continue
                else:
                    cost = None
                    for attr in d.values():
                        wt = attr.get(weight_attr, 1)
                        tw = type(wt)
                        if tw is float:
                            if wt != wt:
                                continue
                        elif tw is not int:
                            if wt is None:
                                continue
                            wt = _unwrap_check_cost(wt)
                            if wt is None:
                                continue
                        if cost is None or wt < cost:
                            cost = wt
                    if cost is None:
                        continue
                try:
                    vw_length = dist + cost
                except OverflowError:
                    vw_length = _overflow_add_inf(dist, cost)
                seen_w = seen_d_get(w)
                if seen_w is None:
                    seen_d[w] = vw_length
                    c += 1
                    push(fringe_d, (vw_length, c, w))
                    preds_d[w] = v
                    other_w = seen_o_get(w)
                    if other_w is not None:
                        try:
                            finaldist_w = vw_length + other_w
                        except OverflowError:
                            finaldist_w = _overflow_add_inf(vw_length, other_w)
                        if finaldist is None or finaldist > finaldist_w:
                            finaldist, meetnode = finaldist_w, w
                elif vw_length < seen_w:
                    if w in dists_d:
                        raise ValueError("Contradictory paths found: negative weights?")
                    seen_d[w] = vw_length
                    c += 1
                    push(fringe_d, (vw_length, c, w))
                    preds_d[w] = v
                    other_w = seen_o_get(w)
                    if other_w is not None:
                        try:
                            finaldist_w = vw_length + other_w
                        except OverflowError:
                            finaldist_w = _overflow_add_inf(vw_length, other_w)
                        if finaldist is None or finaldist > finaldist_w:
                            finaldist, meetnode = finaldist_w, w
    else:
        forward = False
        while fringe_d and fringe_o:
            forward = not forward
            fringe_d, fringe_o = fringe_o, fringe_d
            dists_d, dists_o = dists_o, dists_d
            seen_d, seen_o = seen_o, seen_d
            seen_d_get, seen_o_get = seen_o_get, seen_d_get
            preds_d, preds_o = preds_o, preds_d
            adj_d, adj_o = adj_o, adj_d

            (dist, _, v) = pop(fringe_d)
            if v in dists_d:
                continue
            dists_d[v] = dist
            seen_d[v] = dist
            if v in dists_o:
                return (finaldist, _build_path(meetnode))

            if forward:
                for w, d in adj_d[v].items():
                    cost = weight(v, w, d)
                    tc = type(cost)
                    if tc is float:
                        if cost != cost:
                            continue
                    elif tc is not int:
                        if cost is None:
                            continue
                        cost = _unwrap_check_cost(cost)
                        if cost is None:
                            continue
                    try:
                        vw_length = dist + cost
                    except OverflowError:
                        vw_length = _overflow_add_inf(dist, cost)
                    seen_w = seen_d_get(w)
                    if seen_w is None:
                        seen_d[w] = vw_length
                        c += 1
                        push(fringe_d, (vw_length, c, w))
                        preds_d[w] = v
                        other_w = seen_o_get(w)
                        if other_w is not None:
                            try:
                                finaldist_w = vw_length + other_w
                            except OverflowError:
                                finaldist_w = _overflow_add_inf(vw_length, other_w)
                            if finaldist is None or finaldist > finaldist_w:
                                finaldist, meetnode = finaldist_w, w
                    elif vw_length < seen_w:
                        if w in dists_d:
                            raise ValueError(
                                "Contradictory paths found: negative weights?"
                            )
                        seen_d[w] = vw_length
                        c += 1
                        push(fringe_d, (vw_length, c, w))
                        preds_d[w] = v
                        other_w = seen_o_get(w)
                        if other_w is not None:
                            try:
                                finaldist_w = vw_length + other_w
                            except OverflowError:
                                finaldist_w = _overflow_add_inf(vw_length, other_w)
                            if finaldist is None or finaldist > finaldist_w:
                                finaldist, meetnode = finaldist_w, w
            else:
                for w, d in adj_d[v].items():
                    cost = weight(w, v, d)
                    tc = type(cost)
                    if tc is float:
                        if cost != cost:
                            continue
                    elif tc is not int:
                        if cost is None:
                            continue
                        cost = _unwrap_check_cost(cost)
                        if cost is None:
                            continue
                    try:
                        vw_length = dist + cost
                    except OverflowError:
                        vw_length = _overflow_add_inf(dist, cost)
                    seen_w = seen_d_get(w)
                    if seen_w is None:
                        seen_d[w] = vw_length
                        c += 1
                        push(fringe_d, (vw_length, c, w))
                        preds_d[w] = v
                        other_w = seen_o_get(w)
                        if other_w is not None:
                            try:
                                finaldist_w = vw_length + other_w
                            except OverflowError:
                                finaldist_w = _overflow_add_inf(vw_length, other_w)
                            if finaldist is None or finaldist > finaldist_w:
                                finaldist, meetnode = finaldist_w, w
                    elif vw_length < seen_w:
                        if w in dists_d:
                            raise ValueError(
                                "Contradictory paths found: negative weights?"
                            )
                        seen_d[w] = vw_length
                        c += 1
                        push(fringe_d, (vw_length, c, w))
                        preds_d[w] = v
                        other_w = seen_o_get(w)
                        if other_w is not None:
                            try:
                                finaldist_w = vw_length + other_w
                            except OverflowError:
                                finaldist_w = _overflow_add_inf(vw_length, other_w)
                            if finaldist is None or finaldist > finaldist_w:
                                finaldist, meetnode = finaldist_w, w
    raise nx.NetworkXNoPath(f"No path between {source} and {target}.")


def _reweight_float_johnson(G, weight, dist_bellman):
    """Build non-negative double-double Johnson reduced costs, using
    double-double SPFA potentials if single-float potentials incur round-up
    infeasibility or severe single-edge inflation.

    Every returned edge weight ``(w_hi, w_lo)`` represents the exact reduced
    cost ``wf + hi[u] + lo[u] - hi[v] - lo[v] >= 0`` to 106-bit double-double
    precision without clamping, certifying that ``H(v) = hi[v] + lo[v]`` is
    an exact feasible potential for ``G``. Raises ``OverflowError`` to trigger
    exact ``Fraction`` Bellman-Ford fallback on non-float/huge-int weights,
    overflow, persistent infeasibility, or scale ratios exceeding double-double
    capacity.
    """
    G_succ = G._adj
    inf = float("inf")
    isfinite = math.isfinite
    fsum = math.fsum
    max_safe_int = _MAX_EXACT_FLOAT_INT
    n = len(G)

    h_f = {}
    for node, d_val in dist_bellman.items():
        td = type(d_val)
        if td is float:
            if not isfinite(d_val):
                raise OverflowError
            h_f[node] = d_val
        elif td is int:
            if d_val > max_safe_int or d_val < -max_safe_int:
                raise OverflowError
            h_f[node] = float(d_val)
        else:
            item_fn = getattr(d_val, "item", None)
            if callable(item_fn):
                d_val = item_fn()
                td = type(d_val)
            if td is float:
                if not isfinite(d_val):
                    raise OverflowError
                h_f[node] = d_val
            elif td is int:
                if d_val > max_safe_int or d_val < -max_safe_int:
                    raise OverflowError
                h_f[node] = float(d_val)
            else:
                raise OverflowError

    parsed = {}
    rw_hi = {}
    rw_lo = {}
    need_dd = False
    has_lo = False
    max_rw = 0.0
    min_pos_rw = inf
    min_abs_wf = inf

    for u in G:
        u_edges = []
        hu = 0.0
        rw_hi_u = {}
        rw_lo_u = {}
        if not need_dd:
            hu = h_f[u]
        for v, e in G_succ[u].items():
            w_e = weight(u, v, e)
            tw = type(w_e)
            if tw is float:
                if w_e != w_e or w_e == inf:
                    continue
                if w_e == -inf:
                    raise OverflowError
                wf = w_e
            elif tw is int:
                if w_e > max_safe_int or w_e < -max_safe_int:
                    raise OverflowError
                wf = float(w_e)
            else:
                if w_e is None:
                    continue
                item_fn = getattr(w_e, "item", None)
                if callable(item_fn):
                    w_e = item_fn()
                    if w_e is None:
                        continue
                    tw = type(w_e)
                if tw is float:
                    if w_e != w_e or w_e == inf:
                        continue
                    if w_e == -inf:
                        raise OverflowError
                    wf = w_e
                elif tw is int:
                    if w_e > max_safe_int or w_e < -max_safe_int:
                        raise OverflowError
                    wf = float(w_e)
                else:
                    raise OverflowError
            u_edges.append((v, wf))
            abs_wf = -wf if wf < 0.0 else wf
            if wf != 0.0 and abs_wf < min_abs_wf:
                min_abs_wf = abs_wf
            if not need_dd:
                hv = h_f[v]
                w_hi = fsum((wf, hu, -hv))
                if not isfinite(w_hi):
                    raise OverflowError
                w_lo = fsum((wf, hu, -hv, -w_hi))
                if not isfinite(w_lo):
                    raise OverflowError
                if (
                    w_hi < 0.0
                    or (w_hi == 0.0 and w_lo < 0.0)
                    or (w_hi > 0.0 and wf != 0.0 and w_hi > abs_wf * 1e10)
                ):
                    need_dd = True
                    rw_hi.clear()
                    rw_lo.clear()
                else:
                    if w_hi > 0.0:
                        if w_hi > max_rw:
                            max_rw = w_hi
                        if w_hi < min_pos_rw:
                            min_pos_rw = w_hi
                    rw_hi_u[v] = w_hi
                    if w_lo != 0.0:
                        has_lo = True
                    rw_lo_u[v] = w_lo
        parsed[u] = u_edges
        if not need_dd:
            rw_hi[u] = rw_hi_u
            rw_lo[u] = rw_lo_u

    def _exceeds_dd_precision(max_w, min_pos):
        if max_w == 0.0:
            return False
        if min_abs_wf < 1e-280 or min_pos < 1e-280:
            return True
        if min_abs_wf < inf and max_w > min_abs_wf * 1e10:
            return True
        return min_pos < inf and max_w > min_pos * 1e22

    if not need_dd:
        if _exceeds_dd_precision(max_rw, min_pos_rw):
            need_dd = True
        else:
            return rw_hi, (rw_lo if has_lo else None)

    # Double-double (hi, lo) SPFA via Knuth TwoSum (no magnitude precondition).
    hi = {v: 0.0 for v in G}
    lo = {v: 0.0 for v in G}
    q = deque(G)
    in_q = set(G)
    count = {}
    while q:
        u = q.popleft()
        in_q.remove(u)
        hu = hi[u]
        lu = lo[u]
        for v, wf in parsed[u]:
            s1 = hu + wf
            if not isfinite(s1):
                raise OverflowError
            v1 = s1 - hu
            e1 = (hu - (s1 - v1)) + (wf - v1)
            t = lu + e1
            nhi = s1 + t
            if not isfinite(nhi):
                raise OverflowError
            v2 = nhi - s1
            nlo = (s1 - (nhi - v2)) + (t - v2)
            if not isfinite(nlo):
                raise OverflowError
            oh = hi[v]
            if nhi < oh or (nhi == oh and nlo < lo[v]):
                hi[v] = nhi
                lo[v] = nlo
                if v not in in_q:
                    c = count.get(v, 0) + 1
                    if c >= n:
                        raise OverflowError
                    count[v] = c
                    q.append(v)
                    in_q.add(v)

    rw_hi = {}
    rw_lo = {}
    has_lo = False
    max_rw = 0.0
    min_pos_rw = inf
    for u, u_edges in parsed.items():
        hu = hi[u]
        lu = lo[u]
        rw_hi_u = {}
        rw_lo_u = {}
        for v, wf in u_edges:
            hv = hi[v]
            lv = lo[v]
            w_hi = fsum((wf, hu, lu, -hv, -lv))
            if not isfinite(w_hi):
                raise OverflowError
            w_lo = fsum((wf, hu, lu, -hv, -lv, -w_hi))
            if not isfinite(w_lo):
                raise OverflowError
            if w_hi < 0.0 or (w_hi == 0.0 and w_lo < 0.0):
                raise OverflowError
            if w_hi > 0.0:
                if wf != 0.0 and w_hi > (-wf if wf < 0.0 else wf) * 1e10:
                    raise OverflowError
                if w_hi > max_rw:
                    max_rw = w_hi
                if w_hi < min_pos_rw:
                    min_pos_rw = w_hi
            rw_hi_u[v] = w_hi
            if w_lo != 0.0:
                has_lo = True
            rw_lo_u[v] = w_lo
        rw_hi[u] = rw_hi_u
        rw_lo[u] = rw_lo_u

    if _exceeds_dd_precision(max_rw, min_pos_rw):
        raise OverflowError
    return rw_hi, (rw_lo if has_lo else None)


def _dijkstra_dd_paths(source, rw_hi, rw_lo):
    """Single-source Dijkstra shortest paths using 106-bit double-double
    distances over certified non-negative canonical reduced costs.
    """
    paths = {source: [source]}
    parent = {}
    dist_hi = {}
    seen_hi = {source: 0.0}
    seen_lo = {source: 0.0}
    seen_hi_get = seen_hi.get
    isfinite = math.isfinite
    push = heappush
    pop = heappop
    c = 0
    fringe = [(0.0, 0.0, 0, source)]
    if rw_lo is None:
        while fringe:
            d_hi, d_lo, _, v = pop(fringe)
            if v in dist_hi:
                continue
            dist_hi[v] = d_hi
            for u, wh in rw_hi[v].items():
                if u in dist_hi:
                    continue
                s1 = d_hi + wh
                if not isfinite(s1):
                    raise OverflowError
                v1 = s1 - d_hi
                e1 = (d_hi - (s1 - v1)) + (wh - v1)
                t = d_lo + e1
                nhi = s1 + t
                if not isfinite(nhi):
                    raise OverflowError
                v2 = nhi - s1
                nlo = (s1 - (nhi - v2)) + (t - v2)
                if not isfinite(nlo):
                    raise OverflowError
                sh = seen_hi_get(u)
                if sh is None or nhi < sh or (nhi == sh and nlo < seen_lo[u]):
                    seen_hi[u] = nhi
                    seen_lo[u] = nlo
                    parent[u] = v
                    c += 1
                    push(fringe, (nhi, nlo, c, u))
    else:
        while fringe:
            d_hi, d_lo, _, v = pop(fringe)
            if v in dist_hi:
                continue
            dist_hi[v] = d_hi
            rw_lo_v = rw_lo[v]
            for u, wh in rw_hi[v].items():
                if u in dist_hi:
                    continue
                wl = rw_lo_v[u]
                s1 = d_hi + wh
                if not isfinite(s1):
                    raise OverflowError
                v1 = s1 - d_hi
                e1 = (d_hi - (s1 - v1)) + (wh - v1)
                s2 = d_lo + wl
                v2 = s2 - d_lo
                e2 = (d_lo - (s2 - v2)) + (wl - v2)
                t1 = e1 + s2
                vh = s1 + t1
                if not isfinite(vh):
                    raise OverflowError
                vv = vh - s1
                vl = (s1 - (vh - vv)) + (t1 - vv)
                t2 = e2 + vl
                nhi = vh + t2
                if not isfinite(nhi):
                    raise OverflowError
                nv = nhi - vh
                nlo = (vh - (nhi - nv)) + (t2 - nv)
                if not isfinite(nlo):
                    raise OverflowError
                sh = seen_hi_get(u)
                if sh is None or nhi < sh or (nhi == sh and nlo < seen_lo[u]):
                    seen_hi[u] = nhi
                    seen_lo[u] = nlo
                    parent[u] = v
                    c += 1
                    push(fringe, (nhi, nlo, c, u))
    for v in islice(dist_hi, 1, None):
        paths[v] = [*paths[parent[v]], v]
    return paths


@nx._dispatchable(edge_attrs="weight")
def johnson(G, weight="weight"):
    r"""Uses Johnson's Algorithm to compute shortest paths.

    Johnson's Algorithm finds a shortest path between each pair of
    nodes in a weighted graph even if negative weights are present.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

    Returns
    -------
    distance : dictionary
        Dictionary, keyed by source and target, of shortest paths.

    Examples
    --------
    >>> graph = nx.DiGraph()
    >>> graph.add_weighted_edges_from(
    ...     [("0", "3", 3), ("0", "1", -5), ("0", "2", 2), ("1", "2", 4), ("2", "3", 1)]
    ... )
    >>> paths = nx.johnson(graph, weight="weight")
    >>> paths["0"]["2"]
    ['0', '1', '2']

    Notes
    -----
    Johnson's algorithm is suitable even for graphs with negative weights. It
    works by using the Bellman–Ford algorithm to compute a transformation of
    the input graph that removes all negative weights, allowing Dijkstra's
    algorithm to be used on the transformed graph.

    The time complexity of this algorithm is $O(n^2 \log n + n m)$,
    where $n$ is the number of nodes and $m$ the number of edges in the
    graph. For dense graphs, this may be faster than the Floyd–Warshall
    algorithm.

    See Also
    --------
    floyd_warshall_predecessor_and_distance
    floyd_warshall_numpy
    all_pairs_shortest_path
    all_pairs_shortest_path_length
    all_pairs_dijkstra_path
    bellman_ford_predecessor_and_distance
    all_pairs_bellman_ford_path
    all_pairs_bellman_ford_path_length

    """
    dist = {v: 0 for v in G}
    pred = {v: [] for v in G}
    weight = _weight_function(G, weight)

    # Calculate distance of shortest paths
    dist_bellman = _bellman_ford(G, list(G), weight, pred=pred, dist=dist)

    def _all_pairs_bf_paths():
        result = {}
        for v in G:
            bf_pred = {v: []}
            bf_dist = {v: 0}
            bf_pred_edge = {v: None}
            neg_cycle = _inner_bellman_ford_exact(
                G,
                [v],
                weight,
                bf_pred,
                bf_dist,
                {v: 0},
                {v: []},
                bf_pred_edge,
                True,
            )
            if neg_cycle is not None:
                raise nx.NetworkXUnbounded("Negative cycle detected.")
            result[v] = {
                dst: next(_build_paths_from_predecessors({v}, dst, bf_pred))
                for dst in bf_pred
            }
        return result

    inf = float("inf")
    max_safe_int = _MAX_EXACT_FLOAT_INT
    for d_val in dist_bellman.values():
        if isinstance(d_val, Decimal):
            if d_val.is_infinite() and d_val < 0:
                return _all_pairs_bf_paths()
        elif not _is_nan(d_val) and d_val == -inf:
            return _all_pairs_bf_paths()
    has_neg_potential = any(
        not _is_nan(d_val) and d_val < 0 for d_val in dist_bellman.values()
    )

    class _NeedFloatReweight(Exception):
        pass

    # Update the weight function to take into account the Bellman--Ford
    # relaxation distances.
    def new_weight(u, v, d):
        w_e = weight(u, v, d)
        tw = type(w_e)
        if tw is float:
            if w_e != w_e or w_e == inf:
                return None
        elif tw is not int:
            if w_e is None:
                return None
            item_fn = getattr(w_e, "item", None)
            if callable(item_fn):
                w_e = item_fn()
                if w_e is None:
                    return None
                tw = type(w_e)
            if tw is float:
                if w_e != w_e or w_e == inf:
                    return None
            elif isinstance(w_e, Decimal):
                if w_e.is_nan() or (w_e.is_infinite() and w_e > 0):
                    return None
            elif tw is not int and (_is_nan(w_e) or w_e == inf):
                return None

        hu = dist_bellman[u]
        hv = dist_bellman[v]
        thu = type(hu)
        thv = type(hv)
        if tw is int and thu is int and thv is int:
            w = w_e + (hu - hv)
            if w < 0:
                raise OverflowError
            return w
        if (
            (tw is int or tw is float)
            and (thu is int or thu is float)
            and (thv is int or thv is float)
        ):
            if has_neg_potential:
                raise _NeedFloatReweight
            if (
                (tw is int and (w_e > max_safe_int or w_e < -max_safe_int))
                or (thu is int and (hu > max_safe_int or hu < -max_safe_int))
                or (thv is int and (hv > max_safe_int or hv < -max_safe_int))
            ):
                raise OverflowError
            if (
                (tw is float and not math.isfinite(w_e))
                or (thu is float and not math.isfinite(hu))
                or (thv is float and not math.isfinite(hv))
            ):
                raise OverflowError
            w = math.fsum((w_e, hu, -hv))
            if not math.isfinite(w) or w < 0 or (w_e != 0 and w == hu - hv):
                raise OverflowError
            return w
        try:
            delta = hu - hv
            w = w_e + delta
        except InvalidOperation:
            return None
        if isinstance(w, Decimal):
            if w.is_nan():
                return None
            if w.is_infinite() or w < 0 or (w_e != 0 and w == delta):
                raise OverflowError
            return w
        if _is_nan(w):
            return None
        if w < 0 or w == inf or w == -inf:
            raise OverflowError
        return w

    def dist_path(v):
        paths = {v: [v]}
        d = _dijkstra(G, v, new_weight, paths=paths)
        if has_neg_potential and any(
            (val.is_infinite() and val > 0) if isinstance(val, Decimal) else val == inf
            for val in d.values()
        ):
            raise OverflowError
        return paths

    try:
        if has_neg_potential and any(
            type(d_val) is float for d_val in dist_bellman.values()
        ):
            rw_hi, rw_lo = _reweight_float_johnson(G, weight, dist_bellman)
            return {v: _dijkstra_dd_paths(v, rw_hi, rw_lo) for v in G}
        try:
            return {v: dist_path(v) for v in G}
        except _NeedFloatReweight:
            rw_hi, rw_lo = _reweight_float_johnson(G, weight, dist_bellman)
            return {v: _dijkstra_dd_paths(v, rw_hi, rw_lo) for v in G}
    except OverflowError:
        return _all_pairs_bf_paths()
