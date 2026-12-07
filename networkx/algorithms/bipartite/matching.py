# This module uses material from the Wikipedia article Hopcroft--Karp algorithm
# <https://en.wikipedia.org/wiki/Hopcroft%E2%80%93Karp_algorithm>, accessed on
# January 3, 2015, which is released under the Creative Commons
# Attribution-Share-Alike License 3.0
# <http://creativecommons.org/licenses/by-sa/3.0/>. That article includes
# pseudocode, which has been translated into the corresponding Python code.
#
# Portions of this module use code from David Eppstein's Python Algorithms and
# Data Structures (PADS) library, which is dedicated to the public domain (for
# proof, see <http://www.ics.uci.edu/~eppstein/PADS/ABOUT-PADS.txt>).
"""Provides functions for computing maximum cardinality matchings and minimum
weight full matchings in a bipartite graph.

If you don't care about the particular implementation of the maximum matching
algorithm, simply use the :func:`maximum_matching`. If you do care, you can
import one of the named maximum matching algorithms directly.

For example, to find a maximum matching in the complete bipartite graph with
two vertices on the left and three vertices on the right:

>>> G = nx.complete_bipartite_graph(2, 3)
>>> left, right = nx.bipartite.sets(G)
>>> list(left)
[0, 1]
>>> list(right)
[2, 3, 4]
>>> nx.bipartite.maximum_matching(G)
{0: 2, 1: 3, 2: 0, 3: 1}

The dictionary returned by :func:`maximum_matching` includes a mapping for
vertices in both the left and right vertex sets.

Similarly, :func:`minimum_weight_full_matching` produces, for a complete
weighted bipartite graph, a matching whose cardinality is the cardinality of
the smaller of the two partitions, and for which the sum of the weights of the
edges included in the matching is minimal.

"""

import collections
import itertools
import math
from decimal import Decimal

import networkx as nx
from networkx.algorithms.bipartite import sets as bipartite_sets

__all__ = [
    "maximum_matching",
    "hopcroft_karp_matching",
    "eppstein_matching",
    "to_vertex_cover",
    "minimum_weight_full_matching",
]

INFINITY = float("inf")


@nx._dispatchable
def hopcroft_karp_matching(G, top_nodes=None):
    """Returns the maximum cardinality matching of the bipartite graph `G`.

    A matching is a set of edges that do not share any nodes. A maximum
    cardinality matching is a matching with the most edges possible. It
    is not always unique. Finding a matching in a bipartite graph can be
    treated as a networkx flow problem.

    The functions ``hopcroft_karp_matching`` and ``maximum_matching``
    are aliases of the same function.

    Parameters
    ----------
    G : NetworkX graph

      Undirected bipartite graph

    top_nodes : container of nodes

      Container with all nodes in one bipartite node set. If not supplied
      it will be computed. But if more than one solution exists an exception
      will be raised.

    Returns
    -------
    matches : dictionary

      The matching is returned as a dictionary, `matches`, such that
      ``matches[v] == w`` if node `v` is matched to node `w`. Unmatched
      nodes do not occur as a key in `matches`.

    Raises
    ------
    AmbiguousSolution
      Raised if the input bipartite graph is disconnected and no container
      with all nodes in one bipartite set is provided. When determining
      the nodes in each bipartite set more than one valid solution is
      possible if the input graph is disconnected.

    Notes
    -----
    This function is implemented with the `Hopcroft--Karp matching algorithm
    <https://en.wikipedia.org/wiki/Hopcroft%E2%80%93Karp_algorithm>`_ for
    bipartite graphs.

    See :mod:`bipartite documentation <networkx.algorithms.bipartite>`
    for further details on how bipartite graphs are handled in NetworkX.

    See Also
    --------
    maximum_matching
    hopcroft_karp_matching
    eppstein_matching

    References
    ----------
    .. [1] John E. Hopcroft and Richard M. Karp. "An n^{5 / 2} Algorithm for
       Maximum Matchings in Bipartite Graphs" In: **SIAM Journal of Computing**
       2.4 (1973), pp. 225--231. <https://doi.org/10.1137/0202019>.

    """

    # First we define some auxiliary search functions.
    #
    # If you are a human reading these auxiliary search functions, the "global"
    # variables `leftmatches`, `rightmatches`, `distances`, etc. are defined
    # below the functions, so that they are initialized close to the initial
    # invocation of the search functions.
    def breadth_first_search():
        for v in left:
            if leftmatches[v] is None:
                distances[v] = 0
                queue.append(v)
            else:
                distances[v] = INFINITY
        distances[None] = INFINITY
        while queue:
            v = queue.popleft()
            if distances[v] < distances[None]:
                for u in adj[v]:
                    if distances[rightmatches[u]] is INFINITY:
                        distances[rightmatches[u]] = distances[v] + 1
                        queue.append(rightmatches[u])
        return distances[None] is not INFINITY

    def depth_first_search(start):
        stack = [(start, iter(adj[start]))]
        path = []
        while stack:
            v, nbrs = stack[-1]
            target_dist = distances[v] + 1
            for u in nbrs:
                next_v = rightmatches[u]
                if distances[next_v] == target_dist:
                    if next_v is None:
                        rightmatches[u] = v
                        leftmatches[v] = u
                        distances[v] = INFINITY
                        for pv, pu in reversed(path):
                            rightmatches[pu] = pv
                            leftmatches[pv] = pu
                            distances[pv] = INFINITY
                        return True
                    if target_dist < distances[None]:
                        path.append((v, u))
                        stack.append((next_v, iter(adj[next_v])))
                        break
            else:
                distances[v] = INFINITY
                stack.pop()
                if path:
                    path.pop()
        return False

    # Initialize the "global" variables that maintain state during the search.
    left, right = bipartite_sets(G, top_nodes)
    adj = (
        {v: tuple(dict.fromkeys(itertools.chain(G.succ[v], G.pred[v]))) for v in left}
        if G.is_directed()
        else G
    )
    leftmatches = {v: None for v in left}
    rightmatches = {v: None for v in right}
    distances = {}
    queue = collections.deque()

    # Implementation note: this counter is incremented as pairs are matched but
    # it is currently not used elsewhere in the computation.
    num_matched_pairs = 0
    while breadth_first_search():
        for v in left:
            if leftmatches[v] is None:
                if depth_first_search(v):
                    num_matched_pairs += 1

    # Strip the entries matched to `None`.
    leftmatches = {k: v for k, v in leftmatches.items() if v is not None}
    rightmatches = {k: v for k, v in rightmatches.items() if v is not None}

    # At this point, the left matches and the right matches are inverses of one
    # another. In other words,
    #
    #     leftmatches == {v, k for k, v in rightmatches.items()}
    #
    # Finally, we combine both the left matches and right matches.
    return dict(itertools.chain(leftmatches.items(), rightmatches.items()))


@nx._dispatchable
def eppstein_matching(G, top_nodes=None):
    """Returns the maximum cardinality matching of the bipartite graph `G`.

    Parameters
    ----------
    G : NetworkX graph

      Undirected bipartite graph

    top_nodes : container

      Container with all nodes in one bipartite node set. If not supplied
      it will be computed. But if more than one solution exists an exception
      will be raised.

    Returns
    -------
    matches : dictionary

      The matching is returned as a dictionary, `matching`, such that
      ``matching[v] == w`` if node `v` is matched to node `w`. Unmatched
      nodes do not occur as a key in `matching`.

    Raises
    ------
    AmbiguousSolution
      Raised if the input bipartite graph is disconnected and no container
      with all nodes in one bipartite set is provided. When determining
      the nodes in each bipartite set more than one valid solution is
      possible if the input graph is disconnected.

    Notes
    -----
    This function is implemented with David Eppstein's version of the algorithm
    Hopcroft--Karp algorithm (see :func:`hopcroft_karp_matching`), which
    originally appeared in the `Python Algorithms and Data Structures library
    (PADS) <http://www.ics.uci.edu/~eppstein/PADS/ABOUT-PADS.txt>`_.

    See :mod:`bipartite documentation <networkx.algorithms.bipartite>`
    for further details on how bipartite graphs are handled in NetworkX.

    See Also
    --------

    hopcroft_karp_matching

    """
    left, _ = bipartite_sets(G, top_nodes)
    adj = (
        {u: tuple(dict.fromkeys(itertools.chain(G.succ[u], G.pred[u]))) for u in left}
        if G.is_directed()
        else G
    )
    # initialize greedy matching (redundant, but faster than full search)
    matching = {}
    for u in left:
        for v in adj[u]:
            if v not in matching:
                matching[v] = u
                break
    while True:
        # structure residual graph into layers
        # pred[u] gives the neighbor in the previous layer for u in U
        # preds[v] gives a list of neighbors in the previous layer for v in V
        # unmatched gives a list of unmatched vertices in final layer of V,
        # and is also used as a flag value for pred[u] when u is in the first
        # layer
        preds = {}
        unmatched = []
        pred = dict.fromkeys(left, unmatched)
        for v in matching:
            del pred[matching[v]]
        layer = list(pred)

        # repeatedly extend layering structure by another pair of layers
        while layer and not unmatched:
            newLayer = {}
            for u in layer:
                for v in adj[u]:
                    if v not in preds:
                        newLayer.setdefault(v, []).append(u)
            layer = []
            for v in newLayer:
                preds[v] = newLayer[v]
                if v in matching:
                    layer.append(matching[v])
                    pred[matching[v]] = v
                else:
                    unmatched.append(v)

        # did we finish layering without finding any alternating paths?
        if not unmatched:
            # All the matched nodes must be a key in the dictionary
            for key in matching.copy():
                matching[matching[key]] = key
            return matching

        # iteratively search backward through layers to find alternating paths
        for start_v in unmatched:
            if start_v not in preds:
                continue
            stack = [(start_v, iter(preds.pop(start_v)))]
            path = []
            while stack:
                v, u_iter = stack[-1]
                for u in u_iter:
                    if u in pred:
                        pu = pred.pop(u)
                        if pu is unmatched:
                            matching[v] = u
                            for pv, pu_node in reversed(path):
                                matching[pv] = pu_node
                            stack.clear()
                            break
                        if pu in preds:
                            path.append((v, u))
                            stack.append((pu, iter(preds.pop(pu))))
                            break
                else:
                    stack.pop()
                    if path:
                        path.pop()


@nx._dispatchable
def to_vertex_cover(G, matching, top_nodes=None):
    """Returns the minimum vertex cover corresponding to the given maximum
    matching of the bipartite graph `G`.

    Parameters
    ----------
    G : NetworkX graph

      Undirected bipartite graph

    matching : dictionary

      A dictionary whose keys are vertices in `G` and whose values are the
      distinct neighbors comprising the maximum matching for `G`, as returned
      by, for example, :func:`maximum_matching`. The dictionary *must*
      represent the maximum matching.

    top_nodes : container

      Container with all nodes in one bipartite node set. If not supplied
      it will be computed. But if more than one solution exists an exception
      will be raised.

    Returns
    -------
    vertex_cover : :class:`set`

      The minimum vertex cover in `G`.

    Raises
    ------
    AmbiguousSolution
      Raised if the input bipartite graph is disconnected and no container
      with all nodes in one bipartite set is provided. When determining
      the nodes in each bipartite set more than one valid solution is
      possible if the input graph is disconnected.

    Notes
    -----
    This function is implemented using the procedure guaranteed by `Konig's
    theorem
    <https://en.wikipedia.org/wiki/K%C3%B6nig%27s_theorem_%28graph_theory%29>`_,
    which proves an equivalence between a maximum matching and a minimum vertex
    cover in bipartite graphs.

    Since a minimum vertex cover is the complement of a maximum independent set
    for any graph, one can compute the maximum independent set of a bipartite
    graph this way:

    >>> G = nx.complete_bipartite_graph(2, 3)
    >>> matching = nx.bipartite.maximum_matching(G)
    >>> vertex_cover = nx.bipartite.to_vertex_cover(G, matching)
    >>> independent_set = set(G) - vertex_cover
    >>> print(list(independent_set))
    [2, 3, 4]

    See :mod:`bipartite documentation <networkx.algorithms.bipartite>`
    for further details on how bipartite graphs are handled in NetworkX.

    """
    # This is a Python implementation of the algorithm described at
    # <https://en.wikipedia.org/wiki/K%C3%B6nig%27s_theorem_%28graph_theory%29#Proof>.
    L, R = bipartite_sets(G, top_nodes)
    # Let U be the set of unmatched vertices in the left vertex set.
    U = {v for v in L if v not in matching}
    # Let Z be the set of vertices that are either in U or are connected to U
    # by alternating paths.
    Z = set(U)
    queue = list(U)
    is_directed = G.is_directed()
    while queue:
        u = queue.pop()
        nbrs = itertools.chain(G.succ[u], G.pred[u]) if is_directed else G[u]
        for v in nbrs:
            if v not in Z and matching.get(u) != v:
                Z.add(v)
                w = matching.get(v)
                if w is not None and w not in Z:
                    Z.add(w)
                    queue.append(w)
    # At this point, every edge either has a right endpoint in Z or a left
    # endpoint not in Z. This gives us the vertex cover.
    return (L - Z) | (R & Z)


#: Returns the maximum cardinality matching in the given bipartite graph.
#:
#: This function is simply an alias for :func:`hopcroft_karp_matching`.
maximum_matching = hopcroft_karp_matching


def _solve_exact_lsap(row_edges, nr, nc, transposed):
    """Solve rectangular linear sum assignment on exact integer row adjacency lists."""
    u = [0] * nr
    v = [0] * nc
    col4row = [-1] * nr
    row4col = [-1] * nc

    for cur_row in range(nr):
        min_val = 0
        d = [None] * nc
        pred = [-1] * nc
        in_sc = [False] * nc
        sc_cols = []
        remaining = list(range(nc))
        i = cur_row
        sink = -1

        while sink == -1:
            ui = u[i]
            for j, c_ij in row_edges[i]:
                if not in_sc[j]:
                    r = min_val + c_ij - ui - v[j]
                    dj = d[j]
                    if dj is None or r < dj:
                        d[j] = r
                        pred[j] = i

            best_idx = -1
            lowest = None
            for idx, j in enumerate(remaining):
                dj = d[j]
                if dj is not None and (
                    lowest is None or dj < lowest or (dj == lowest and row4col[j] == -1)
                ):
                    lowest = dj
                    best_idx = idx

            if lowest is None:
                raise ValueError("cost matrix is infeasible")

            best_j = remaining[best_idx]
            min_val = lowest
            if row4col[best_j] == -1:
                sink = best_j
            else:
                in_sc[best_j] = True
                sc_cols.append(best_j)
                remaining[best_idx] = remaining[-1]
                remaining.pop()
                i = row4col[best_j]

        u[cur_row] = min_val
        for j in sc_cols:
            delta = min_val - d[j]
            v[j] -= delta
            u[row4col[j]] += delta

        j = sink
        while True:
            i = pred[j]
            row4col[j] = i
            j, col4row[i] = col4row[i], j
            if i == cur_row:
                break

    if transposed:
        return col4row, list(range(nr))
    return list(range(nr)), col4row


def _exact_linear_sum_assignment(weights, min_exp, large_ints=None):
    """Exact rectangular linear sum assignment via dyadic-scaled integers.

    Every finite IEEE-754 float ``w`` equals ``iw * 2**bit_exp`` for an exact
    Python ``int`` ``iw`` (with ``bit_exp = min_exp - 53``, or
    ``min(0, min_exp - 53)`` when exact large integers are present).
    Minimizing ``sum(iw)`` with exact integer shortest augmenting paths
    eliminates floating-point absorption, precision loss, and catastrophic
    cancellation.
    """
    nr, nc = weights.shape
    transposed = nr > nc
    if transposed:
        weights = weights.T
        nr, nc = nc, nr

    bit_exp = min(0, min_exp - 53) if large_ints else min_exp - 53
    row_edges = []
    for i in range(nr):
        edges = []
        for j, w in enumerate(weights[i].tolist()):
            if math.isfinite(w):
                key = (j, i) if transposed else (i, j)
                if large_ints and key in large_ints:
                    iw = large_ints[key] << (-bit_exp)
                elif w == 0.0:
                    iw = 0
                else:
                    mant, exp = math.frexp(w)
                    iw = int(math.ldexp(mant, 53)) << (exp - 53 - bit_exp)
                edges.append((j, iw))
        if not edges:
            raise ValueError("cost matrix is infeasible")
        row_edges.append(edges)

    return _solve_exact_lsap(row_edges, nr, nc, transposed)


def _exact_shift_rows(mat, np):
    """Subtract each row's finite minimum when the subtraction is IEEE-754 exact.

    Returns the maximum finite absolute value among shifted rows prior to shifting.
    """
    max_shifted_abs = 0.0
    for i in range(mat.shape[0]):
        row = mat[i]
        mask = np.isfinite(row)
        finite = row[mask]
        if finite.size == 0:
            raise ValueError("cost matrix is infeasible")
        r = float(finite.min())
        if r == 0.0:
            continue
        rmax = float(finite.max())
        # Sterbenz's lemma (plus exact subnormal / lowest normal binade differences).
        if (r > 0.0 and 0.5 * rmax <= r) or (r < 0.0 and rmax <= 0.5 * r):
            row[mask] = finite - r
            max_shifted_abs = max(max_shifted_abs, abs(r), abs(rmax))
        elif 1e-150 <= abs(r) <= 1e150 and abs(rmax) <= 1e150:
            abs_fin = np.abs(finite)
            if bool(np.all((abs_fin == 0.0) | (abs_fin >= 1e-150))):
                nb = -r
                shifted = finite + nb
                bb = shifted - finite
                err = (finite - (shifted - bb)) + (nb - bb)
                if bool(np.all(err == 0.0)):
                    row[mask] = shifted
                    max_shifted_abs = max(max_shifted_abs, abs(r), abs(rmax))
    return max_shifted_abs


@nx._dispatchable(edge_attrs="weight")
def minimum_weight_full_matching(G, top_nodes=None, weight="weight"):
    r"""Returns a minimum weight full matching of the bipartite graph `G`.

    Let :math:`G = ((U, V), E)` be a weighted bipartite graph with real weights
    :math:`w : E \to \mathbb{R}`. This function then produces a matching
    :math:`M \subseteq E` with cardinality

    .. math::
       \lvert M \rvert = \min(\lvert U \rvert, \lvert V \rvert),

    which minimizes the sum of the weights of the edges included in the
    matching, :math:`\sum_{e \in M} w(e)`, or raises an error if no such
    matching exists.

    When :math:`\lvert U \rvert = \lvert V \rvert`, this is commonly
    referred to as a perfect matching; here, since we allow
    :math:`\lvert U \rvert` and :math:`\lvert V \rvert` to differ, we
    follow Karp [1]_ and refer to the matching as *full*.

    Parameters
    ----------
    G : NetworkX graph

      Undirected bipartite graph

    top_nodes : container

      Container with all nodes in one bipartite node set. If not supplied
      it will be computed.

    weight : string, optional (default='weight')

       The edge data key used to provide each value in the matrix.
       If None, then each edge has weight 1.

    Returns
    -------
    matches : dictionary

      The matching is returned as a dictionary, `matches`, such that
      ``matches[v] == w`` if node `v` is matched to node `w`. Unmatched
      nodes do not occur as a key in `matches`.

    Raises
    ------
    ValueError
      Raised if no full matching exists.

    ImportError
      Raised if SciPy is not available.

    Notes
    -----
    The problem of determining a minimum weight full matching is also known as
    the rectangular linear assignment problem. This implementation defers the
    calculation of the assignment to SciPy.

    References
    ----------
    .. [1] Richard Manning Karp:
       An algorithm to Solve the m x n Assignment Problem in Expected Time
       O(mn log n).
       Networks, 10(2):143–152, 1980.

    """
    import numpy as np
    import scipy as sp

    left, right = bipartite_sets(G, top_nodes)
    U = list(left)
    V = list(right)
    if not U or not V:
        return {}

    def _edge_weight(data):
        if weight is None:
            return 1.0, None
        val = data.get(weight, 1)
        if val is None:
            raise ValueError(f"Edge weight for {weight!r} cannot be None.")
        if isinstance(val, Decimal) and val.is_nan():
            raise ValueError("Edge weight cannot be NaN.")
        try:
            w = float(val)
        except OverflowError as err:
            raise ValueError("Edge weight overflows float.") from err
        if math.isnan(w):
            raise ValueError("Edge weight cannot be NaN.")
        if math.isinf(w):
            if (
                not val.is_infinite()
                if isinstance(val, Decimal)
                else val != INFINITY and val != -INFINITY
            ):
                raise ValueError("Edge weight overflows float.")
            if w < 0:
                raise ValueError("Edge weight cannot be -inf.")
        exact_int = None
        if isinstance(val, (int, np.integer)):
            iv = int(val)
            if abs(iv) >= (1 << 53):
                exact_int = iv
        return w, exact_int

    is_multigraph = G.is_multigraph()
    is_directed = G.is_directed()
    v_index = {v: j for j, v in enumerate(V)}
    nr, nc = len(U), len(V)
    k = min(nr, nc)
    weights = np.full((nr, nc), np.inf, dtype=float)
    large_ints = {}

    def _update_min(i, j, w, exact_int):
        if exact_int is None and (i, j) not in large_ints:
            if w < weights[i, j]:
                weights[i, j] = w
            return
        cur = large_ints.get((i, j), float(weights[i, j]))
        cand = w if exact_int is None else exact_int
        if cand < cur:
            weights[i, j] = w
            if exact_int is None:
                large_ints.pop((i, j), None)
            else:
                large_ints[(i, j)] = exact_int

    for i, u in enumerate(U):
        adj_maps = (G.succ[u], G.pred[u]) if is_directed else (G.adj[u],)
        for adj_map in adj_maps:
            for v, edata in adj_map.items():
                j = v_index[v]
                if is_multigraph:
                    for data in edata.values():
                        w, exact_int = _edge_weight(data)
                        _update_min(i, j, w, exact_int)
                else:
                    w, exact_int = _edge_weight(edata)
                    _update_min(i, j, w, exact_int)

    finite_mask = np.isfinite(weights)
    if large_ints:
        all_int = all(
            (i, j) in large_ints or w.is_integer()
            for i in range(nr)
            for j, w in enumerate(weights[i].tolist())
            if math.isfinite(w)
        )
        if all_int:
            transposed = nr > nc
            nr_s, nc_s = (nc, nr) if transposed else (nr, nc)
            row_edges = []
            for i in range(nr_s):
                edges = []
                for j in range(nc_s):
                    orig_i, orig_j = (j, i) if transposed else (i, j)
                    w = float(weights[orig_i, orig_j])
                    if math.isfinite(w):
                        iv = large_ints.get((orig_i, orig_j))
                        edges.append((j, int(w) if iv is None else iv))
                if not edges:
                    raise ValueError("cost matrix is infeasible")
                rmin = min(val for _, val in edges)
                row_edges.append([(j, val - rmin) for j, val in edges])
            if nr_s == nc_s:
                col_mins_opt = [None] * nc_s
                for edges in row_edges:
                    for j, val in edges:
                        cm = col_mins_opt[j]
                        if cm is None or val < cm:
                            col_mins_opt[j] = val
                col_mins = []
                for cm in col_mins_opt:
                    if cm is None:
                        raise ValueError("cost matrix is infeasible")
                    col_mins.append(cm)
                row_edges = [
                    [(j, val - col_mins[j]) for j, val in edges] for edges in row_edges
                ]
            max_shifted = max(val for edges in row_edges for _, val in edges)
            if (
                max_shifted == 0
                or max_shifted.bit_length() + (4 * k).bit_length() <= 52
            ):
                shifted_weights = np.full((nr_s, nc_s), np.inf, dtype=float)
                for i, edges in enumerate(row_edges):
                    for j, val in edges:
                        shifted_weights[i, j] = float(val)
                row_ind, col_ind = sp.optimize.linear_sum_assignment(shifted_weights)
                left_matches = (col_ind, row_ind) if transposed else (row_ind, col_ind)
            else:
                left_matches = _solve_exact_lsap(row_edges, nr_s, nc_s, transposed)
        else:
            abs_weights = np.abs(weights[finite_mask])
            min_pos = float(abs_weights[abs_weights > 0.0].min())
            min_exp = math.frexp(min_pos)[1]
            left_matches = _exact_linear_sum_assignment(
                weights, min_exp, large_ints=large_ints
            )
    elif np.any(finite_mask):
        max_shifted_abs = 0.0
        if nr <= nc:
            max_shifted_abs = max(max_shifted_abs, _exact_shift_rows(weights, np))
        if nc <= nr:
            max_shifted_abs = max(max_shifted_abs, _exact_shift_rows(weights.T, np))
        finite_weights = weights[finite_mask]
        abs_weights = np.abs(finite_weights)
        max_abs = float(abs_weights.max())
        if max_abs > 0.0:
            min_pos = float(abs_weights[abs_weights > 0.0].min())
            max_exp = math.frexp(max_abs)[1]
            min_exp = math.frexp(min_pos)[1]
            use_exact = max_exp + (2 * k).bit_length() - min_exp >= 43
            if (
                not use_exact
                and k > 1
                and max_abs <= float(1 << 53)
                and max_exp + (4 * k).bit_length() > 52
                and bool(np.all(np.trunc(finite_weights) == finite_weights))
                and (
                    max_shifted_abs <= float(1 << 53)
                    or bool(np.any(abs_weights % 2.0 == 1.0))
                )
            ):
                use_exact = True
            if use_exact:
                left_matches = _exact_linear_sum_assignment(weights, min_exp)
            else:
                if max_abs > 1e150 or max_abs < 1e-150:
                    weights[finite_mask] = np.ldexp(finite_weights, -max_exp)
                left_matches = sp.optimize.linear_sum_assignment(weights)
        else:
            left_matches = sp.optimize.linear_sum_assignment(weights)
    else:
        left_matches = sp.optimize.linear_sum_assignment(weights)
    d = {U[u]: V[v] for u, v in zip(*left_matches)}
    # d will contain the matching from edges in left to right; we need to
    # add the ones from right to left as well.
    d.update({v: u for u, v in d.items()})
    return d
