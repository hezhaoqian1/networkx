"""Functions for computing measures of structural holes."""

import math

import networkx as nx

__all__ = ["constraint", "local_constraint", "effective_size"]


def _edge_weights(G, u, v, weight):
    if v not in G[u]:
        return ()
    if G.is_multigraph():
        return tuple(float(d.get(weight, 1)) for d in G[u][v].values())
    return (float(G[u][v].get(weight, 1)),)


def _scaled_mutual_weights(G, weight):
    import numpy as np

    P = nx.adjacency_matrix(G, weight=weight, dtype=float)
    if weight is None or P.nnz == 0:
        return (P + P.T).tocsr()

    if G.is_multigraph() and not np.all(np.isfinite(P.data)):
        import scipy.sparse as sp

        idx = {node: i for i, node in enumerate(G)}
        n = len(G)
        raw_row_max = [0.0] * n
        for u, v, w in G.edges(data=weight, default=1):
            aw = abs(float(w))
            iu, iv = idx[u], idx[v]
            if math.isnan(aw) or aw > raw_row_max[iu]:
                raw_row_max[iu] = aw
            if math.isnan(aw) or aw > raw_row_max[iv]:
                raw_row_max[iv] = aw

        row_shift = [
            -math.frexp(m)[1]
            if (math.isfinite(m) and (m > 1e150 or 0.0 < m < 1e-150))
            else 0
            for m in raw_row_max
        ]
        rows = []
        cols = []
        data = []
        is_directed = G.is_directed()
        for u, v, w in G.edges(data=weight, default=1):
            iu, iv = idx[u], idx[v]
            wf = float(w)
            su = row_shift[iu]
            sw_u = math.ldexp(wf, su) if su else wf
            if is_directed:
                sv = row_shift[iv]
                sw_v = math.ldexp(wf, sv) if sv else wf
                rows.append(iu)
                cols.append(iv)
                data.append(sw_u)
                rows.append(iv)
                cols.append(iu)
                data.append(sw_v)
            else:
                rows.append(iu)
                cols.append(iv)
                data.append(2.0 * sw_u)
                if iu != iv:
                    sv = row_shift[iv]
                    sw_v = math.ldexp(wf, sv) if sv else wf
                    rows.append(iv)
                    cols.append(iu)
                    data.append(2.0 * sw_v)
        return sp.csr_array((data, (rows, cols)), shape=(n, n), dtype=float)

    P = P.tocsr()
    PT = P.T.tocsr()
    n = P.shape[0]
    p_rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(P.indptr))
    pt_rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(PT.indptr))
    row_max_abs = np.zeros(n, dtype=float)
    row_nonfinite = np.zeros(n, dtype=bool)
    p_abs = np.abs(P.data)
    p_fin = np.isfinite(p_abs)
    np.maximum.at(row_max_abs, p_rows[p_fin], p_abs[p_fin])
    row_nonfinite[p_rows[~p_fin]] = True

    pt_abs = np.abs(PT.data)
    pt_fin = np.isfinite(pt_abs)
    np.maximum.at(row_max_abs, pt_rows[pt_fin], pt_abs[pt_fin])
    row_nonfinite[pt_rows[~pt_fin]] = True

    need_shift = (~row_nonfinite) & (
        (row_max_abs > 1e150) | ((row_max_abs > 0.0) & (row_max_abs < 1e-150))
    )
    if np.any(need_shift):
        _, exps = np.frexp(row_max_abs[need_shift])
        row_shift = np.zeros(n, dtype=exps.dtype)
        row_shift[need_shift] = -exps
        P.data = np.ldexp(P.data, row_shift[p_rows])
        PT.data = np.ldexp(PT.data, row_shift[pt_rows])

    return (P + PT).tocsr()


def _structural_adjacency(G):
    P = nx.adjacency_matrix(G, weight=None)
    A = ((P + P.T) > 0).tocsr()
    A.eliminate_zeros()
    return A


def _align_to_adjacency(M, A):
    import numpy as np
    import scipy.sparse as sp

    n = A.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(A.indptr))
    if A.nnz:
        data = np.asarray(M[rows, A.indices], dtype=float).ravel()
    else:
        data = np.empty(0, dtype=float)
    return sp.csr_array((data, A.indices.copy(), A.indptr.copy()), shape=A.shape), rows


def _structural_row_max(M, rows, indptr):
    import numpy as np

    n = M.shape[0]
    row_max = np.full(n, -np.inf, dtype=float)
    if M.nnz:
        is_nan = np.isnan(M.data)
        if np.any(is_nan):
            not_nan = ~is_nan
            np.maximum.at(row_max, rows[not_nan], M.data[not_nan])
            row_max[rows[is_nan]] = float("nan")
        else:
            np.maximum.at(row_max, rows, M.data)
    row_max[np.diff(indptr) == 0] = 0.0
    return row_max


def _normalize_csr_rows(M, denom):
    import numpy as np

    M = M.tocsr().astype(float, copy=True)
    row_denoms = np.repeat(np.asarray(denom, dtype=float), np.diff(M.indptr))
    with np.errstate(invalid="ignore", over="ignore"):
        np.divide(M.data, row_denoms, out=M.data, where=row_denoms != 0)
    M.data[row_denoms == 0] = 0.0
    return M


def _isolated_mask(M):
    import numpy as np

    coo = M.tocoo()
    off_diag = (coo.row != coo.col) & (coo.data != 0)
    has_off_diag = np.zeros(M.shape[0], dtype=bool)
    has_off_diag[coo.row[off_diag]] = True
    return ~has_off_diag


@nx._dispatchable(edge_attrs="weight")
def mutual_weight(G, u, v, weight=None):
    """Returns the sum of the weights of the edge from `u` to `v` and
    the edge from `v` to `u` in `G`.

    `weight` is the edge data key that represents the edge weight. If
    the specified key is `None` or is not in the edge data for an edge,
    that edge is assumed to have weight 1.

    Pre-conditions: `u` and `v` must both be in `G`.

    """
    if G.is_multigraph():
        if weight is None:
            a_uv = len(G[u][v]) if v in G[u] else 0
            a_vu = len(G[v][u]) if u in G[v] else 0
        else:
            a_uv = (
                sum(float(d.get(weight, 1)) for d in G[u][v].values())
                if v in G[u]
                else 0.0
            )
            a_vu = (
                sum(float(d.get(weight, 1)) for d in G[v][u].values())
                if u in G[v]
                else 0.0
            )
    else:
        if weight is None:
            a_uv = 1 if v in G[u] else 0
            a_vu = 1 if u in G[v] else 0
        else:
            a_uv = float(G[u][v].get(weight, 1)) if v in G[u] else 0.0
            a_vu = float(G[v][u].get(weight, 1)) if u in G[v] else 0.0
    return a_uv + a_vu


@nx._dispatchable(edge_attrs="weight")
def normalized_mutual_weight(G, u, v, norm=sum, weight=None):
    """Returns normalized mutual weight of the edges from `u` to `v`
    with respect to the mutual weights of the neighbors of `u` in `G`.

    `norm` specifies how the normalization factor is computed. It must
    be a function that takes a single argument and returns a number.
    The argument will be an iterable of mutual weights
    of pairs ``(u, w)``, where ``w`` ranges over each (in- and
    out-)neighbor of ``u``. Commons values for `normalization` are
    ``sum`` and ``max``.

    `weight` can be ``None`` or a string, if None, all edge weights
    are considered equal. Otherwise holds the name of the edge
    attribute used as weight.

    """
    nbrs = set(nx.all_neighbors(G, u))
    if not nbrs:
        return 0
    if weight is None or norm not in (sum, max):
        scale = norm(mutual_weight(G, u, w, weight) for w in nbrs)
        return 0 if scale == 0 else mutual_weight(G, u, v, weight) / scale

    max_abs = 0.0
    edge_lists = {}
    for w in nbrs:
        ws = _edge_weights(G, u, w, weight) + _edge_weights(G, w, u, weight)
        edge_lists[w] = ws
        for val in ws:
            av = abs(val)
            if math.isnan(av) or av > max_abs:
                max_abs = av

    if max_abs == 0.0:
        return 0
    if math.isfinite(max_abs) and (max_abs > 1e150 or max_abs < 1e-150):
        shift = -math.frexp(max_abs)[1]
        mw = {
            w: sum(math.ldexp(val, shift) for val in ws) for w, ws in edge_lists.items()
        }
    else:
        mw = {w: sum(ws) for w, ws in edge_lists.items()}

    if any(math.isnan(x) for x in mw.values()):
        return float("nan")
    scale = norm(mw.values())
    if scale == 0:
        return 0
    return mw.get(v, 0.0) / scale


@nx._dispatchable(edge_attrs="weight")
def effective_size(G, nodes=None, weight=None):
    r"""Returns the effective size of all nodes in the graph ``G``.

    The *effective size* of a node's ego network is based on the concept
    of redundancy. A person's ego network has redundancy to the extent
    that her contacts are connected to each other as well. The
    nonredundant part of a person's relationships is the effective
    size of her ego network [1]_.  Formally, the effective size of a
    node $u$, denoted $e(u)$, is defined by

    .. math::

       e(u) = \sum_{v \in N(u) \setminus \{u\}}
       \left(1 - \sum_{w \in N(v)} p_{uw} m_{vw}\right)

    where $N(u)$ is the set of neighbors of $u$ and $p_{uw}$ is the
    normalized mutual weight of the (directed or undirected) edges
    joining $u$ and $v$, for each vertex $u$ and $v$ [1]_. And $m_{vw}$
    is the mutual weight of $v$ and $w$ divided by $v$ highest mutual
    weight with any of its neighbors. The *mutual weight* of $u$ and $v$
    is the sum of the weights of edges joining them (edge weights are
    assumed to be one if the graph is unweighted).

    For the case of unweighted and undirected graphs, Borgatti proposed
    a simplified formula to compute effective size [2]_

    .. math::

       e(u) = n - \frac{2t}{n}

    where `t` is the number of ties in the ego network (not including
    ties to ego) and `n` is the number of nodes (excluding ego).

    Parameters
    ----------
    G : NetworkX graph
        The graph containing ``v``. Directed graphs are treated like
        undirected graphs when computing neighbors of ``v``.

    nodes : container, optional
        Container of nodes in the graph ``G`` to compute the effective size.
        If None, the effective size of every node is computed.

    weight : None or string, optional
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.

    Returns
    -------
    dict
        Dictionary with nodes as keys and the effective size of the node as values.

    Notes
    -----
    Isolated nodes, including nodes which only have self-loop edges, do not
    have a well-defined effective size::

        >>> G = nx.path_graph(3)
        >>> G.add_edge(4, 4)
        >>> nx.effective_size(G)
        {0: 1.0, 1: 2.0, 2: 1.0, 4: nan}

    Burt also defined the related concept of *efficiency* of a node's ego
    network, which is its effective size divided by the degree of that
    node [1]_. So you can easily compute efficiency:

    >>> G = nx.DiGraph()
    >>> G.add_edges_from([(0, 1), (0, 2), (1, 0), (2, 1)])
    >>> esize = nx.effective_size(G)
    >>> efficiency = {n: v / G.degree(n) for n, v in esize.items()}

    See also
    --------
    constraint

    References
    ----------
    .. [1] Burt, Ronald S.
           *Structural Holes: The Social Structure of Competition.*
           Cambridge: Harvard University Press, 1995.

    .. [2] Borgatti, S.
           "Structural Holes: Unpacking Burt's Redundancy Measures"
           CONNECTIONS 20(1):35-38.
           http://www.analytictech.com/connections/v20(1)/holes.htm

    """

    def redundancy(G, u, v, weight=None):
        nmw = normalized_mutual_weight
        r = sum(
            nmw(G, u, w, weight=weight) * nmw(G, v, w, norm=max, weight=weight)
            for w in set(nx.all_neighbors(G, u))
        )
        return 1 - r

    if len(G) == 0 and nodes is None:
        return {}

    # Check if scipy is available
    try:
        # Needed for sparse normalization
        import numpy as np

        # make sure nx.adjacency_matrix will not raise
        import scipy as sp

        has_scipy = True
    except:
        has_scipy = False

    if nodes is None and has_scipy:
        # In order to compute effective size of all nodes,
        # algorithms based on sparse matrices can be much faster
        A = _structural_adjacency(G)

        # Calculate per-row scaled mutual weights aligned to structural neighbors
        mutual_weights, rows = _align_to_adjacency(_scaled_mutual_weights(G, weight), A)

        # Mutual_weights1 = Normalize mutual weights by row sums
        with np.errstate(invalid="ignore", over="ignore"):
            row_sums = np.asarray(mutual_weights.sum(axis=1), dtype=float).ravel()
        mutual_weights1 = _normalize_csr_rows(mutual_weights, row_sums)

        # Mutual_weights2 = Normalize mutual weights by structural row max
        row_max = _structural_row_max(mutual_weights, rows, A.indptr)
        mutual_weights2 = _normalize_csr_rows(mutual_weights, row_max)

        # Calculate effective sizes strictly over structural neighbors
        n = A.shape[0]
        effective_size = np.zeros(n, dtype=float)
        if A.nnz:
            prod = (mutual_weights1 @ mutual_weights2.T).tocsr()
            r = 1.0 - np.asarray(prod[rows, A.indices], dtype=float).ravel()
            with np.errstate(invalid="ignore", over="ignore"):
                np.add.at(effective_size, rows, r)

            m1_has_nan = np.zeros(n, dtype=bool)
            m1_has_nan[rows[np.isnan(mutual_weights1.data)]] = True
            nbr_has_nan_max = (A @ np.isnan(row_max).astype(np.intp)) > 0
            effective_size[m1_has_nan | nbr_has_nan_max] = float("nan")

        # Special treatment: isolated nodes (ignoring selfloops) marked with "nan"
        effective_size[_isolated_mask(A)] = float("nan")
        # Use tolist() to automatically convert numpy scalars -> Python scalars
        return dict(zip(G, effective_size.tolist()))

    # Results for only requested nodes
    effective_size = {}
    if nodes is None:
        nodes = G
    # Use Borgatti's simplified formula for simple unweighted undirected graphs
    if not G.is_directed() and not G.is_multigraph() and weight is None:
        for v in nodes:
            nbrs = G[v]
            if len(nbrs) == 0:
                effective_size[v] = float("nan")
                continue
            if v in nbrs or any(u in G[u] for u in nbrs):
                if len(nbrs) == 1 and v in nbrs:
                    effective_size[v] = float("nan")
                else:
                    effective_size[v] = sum(redundancy(G, v, u, weight) for u in nbrs)
                continue
            E = nx.ego_graph(G, v, center=False, undirected=True)
            effective_size[v] = len(E) - (2 * E.size()) / len(E)
    else:
        for v in nodes:
            # Effective size is not defined for isolated nodes, including nodes
            # with only self-edges
            nbrs = set(nx.all_neighbors(G, v))
            if all(u == v for u in nbrs):
                effective_size[v] = float("nan")
                continue
            effective_size[v] = sum(redundancy(G, v, u, weight) for u in nbrs)
    return effective_size


@nx._dispatchable(edge_attrs="weight")
def constraint(G, nodes=None, weight=None):
    r"""Returns the constraint on all nodes in the graph ``G``.

    The *constraint* is a measure of the extent to which a node *v* is
    invested in those nodes that are themselves invested in the
    neighbors of *v*. Formally, the *constraint on v*, denoted `c(v)`,
    is defined by

    .. math::

       c(v) = \sum_{w \in N(v) \setminus \{v\}} \ell(v, w)

    where $N(v)$ is the subset of the neighbors of `v` that are either
    predecessors or successors of `v` and $\ell(v, w)$ is the local
    constraint on `v` with respect to `w` [1]_. For the definition of local
    constraint, see :func:`local_constraint`.

    Parameters
    ----------
    G : NetworkX graph
        The graph containing ``v``. This can be either directed or undirected.

    nodes : container, optional
        Container of nodes in the graph ``G`` to compute the constraint. If
        None, the constraint of every node is computed.

    weight : None or string, optional
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.

    Returns
    -------
    dict
        Dictionary with nodes as keys and the constraint on the node as values.

    See also
    --------
    local_constraint

    References
    ----------
    .. [1] Burt, Ronald S.
           "Structural holes and good ideas".
           American Journal of Sociology (110): 349–399.

    """

    if len(G) == 0 and nodes is None:
        return {}

    # Check if scipy is available
    try:
        # Needed for sparse normalization
        import numpy as np

        # make sure nx.adjacency_matrix will not raise
        import scipy as sp

        has_scipy = True
    except:
        has_scipy = False

    if nodes is None and has_scipy:
        # In order to compute constraint of all nodes,
        # algorithms based on sparse matrices can be much faster
        A = _structural_adjacency(G)

        # Calculate per-row scaled mutual weights and normalize by row sums
        mutual_weights, rows = _align_to_adjacency(_scaled_mutual_weights(G, weight), A)
        with np.errstate(invalid="ignore", over="ignore"):
            row_sums = np.asarray(mutual_weights.sum(axis=1), dtype=float).ravel()
        mutual_weights = _normalize_csr_rows(mutual_weights, row_sums)

        # Calculate local constraints and constraints strictly over structural neighbors
        n = A.shape[0]
        constraints = np.zeros(n, dtype=float)
        if A.nnz:
            total = (mutual_weights + mutual_weights @ mutual_weights).tocsr()
            with np.errstate(invalid="ignore", over="ignore"):
                lc = np.asarray(total[rows, A.indices], dtype=float).ravel() ** 2
                np.add.at(constraints, rows, lc)

            nan_sum = np.isnan(row_sums)
            nbr_has_nan_sum = (A @ nan_sum.astype(np.intp)) > 0
            constraints[nan_sum | nbr_has_nan_sum] = float("nan")

        # Special treatment: isolated nodes (ignoring selfloops) marked with "nan"
        constraints[_isolated_mask(A)] = float("nan")
        # Use tolist() to automatically convert numpy scalars -> Python scalars
        return dict(zip(G, constraints.tolist()))

    # Result for only requested nodes
    constraint = {}
    if nodes is None:
        nodes = G
    for v in nodes:
        # Constraint is not defined for isolated nodes
        nbrs = set(nx.all_neighbors(G, v))
        if not nbrs:
            constraint[v] = float("nan")
            continue
        constraint[v] = sum(local_constraint(G, v, n, weight) for n in nbrs)
    return constraint


@nx._dispatchable(edge_attrs="weight")
def local_constraint(G, u, v, weight=None):
    r"""Returns the local constraint on the node ``u`` with respect to
    the node ``v`` in the graph ``G``.

    Formally, the *local constraint on u with respect to v*, denoted
    $\ell(u, v)$, is defined by

    .. math::

       \ell(u, v) = \left(p_{uv} + \sum_{w \in N(v)} p_{uw} p_{wv}\right)^2,

    where $N(v)$ is the set of neighbors of $v$ and $p_{uv}$ is the
    normalized mutual weight of the (directed or undirected) edges
    joining $u$ and $v$, for each vertex $u$ and $v$ [1]_. The *mutual
    weight* of $u$ and $v$ is the sum of the weights of edges joining
    them (edge weights are assumed to be one if the graph is
    unweighted).

    Parameters
    ----------
    G : NetworkX graph
        The graph containing ``u`` and ``v``. This can be either
        directed or undirected.

    u : node
        A node in the graph ``G``.

    v : node
        A node in the graph ``G``.

    weight : None or string, optional
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.

    Returns
    -------
    float
        The constraint of the node ``v`` in the graph ``G``.

    See also
    --------
    constraint

    References
    ----------
    .. [1] Burt, Ronald S.
           "Structural holes and good ideas".
           American Journal of Sociology (110): 349–399.

    """
    nmw = normalized_mutual_weight
    direct = nmw(G, u, v, weight=weight)
    indirect = sum(
        nmw(G, u, w, weight=weight) * nmw(G, w, v, weight=weight)
        for w in set(nx.all_neighbors(G, u))
    )
    total = direct + indirect
    return total * total
