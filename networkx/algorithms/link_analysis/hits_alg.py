"""Hubs and authorities analysis of graph structure."""

import math

import networkx as nx

__all__ = ["hits"]


def _sum_multigraph_weights(weights):
    return sum(map(float, weights))


def _raise_nonfinite_weight_error(G):
    for _, _, wt in G.edges(data="weight", default=1):
        if wt is None:
            raise TypeError("Edge weights must be numeric, not None")
    raise ValueError("Edge weights must be finite numbers")


def _validate_nstart(G, nodelist, nstart):
    missing = G.nodes - nstart.keys()
    if missing:
        raise nx.NetworkXError(
            f"nstart must have a value for every node; missing: {missing}"
        )
    vals = []
    has_nonfinite = False
    for node in nodelist:
        val = nstart[node]
        if val is None:
            raise TypeError("nstart values must be numeric, not None")
        fval = float(val)
        if not math.isfinite(fval):
            has_nonfinite = True
        vals.append(fval)
    if has_nonfinite:
        raise ValueError("nstart values must be finite numbers")
    s = sum(vals)
    if not math.isfinite(s):
        raise ValueError("nstart values must sum to a finite number")
    if s == 0:
        raise nx.NetworkXError("nstart values must not sum to zero")
    normalized = [v / s for v in vals]
    if not all(math.isfinite(v) for v in normalized):
        raise ValueError("nstart values must normalize to finite numbers")
    return normalized


@nx._dispatchable(preserve_edge_attrs={"G": {"weight": 1}})
def hits(
    G,
    max_iter=100,
    tol=1.0e-8,
    nstart=None,
    normalized=True,
    *,
    method="power_iteration",
):
    """Returns HITS hubs and authorities values for nodes.

    The HITS algorithm computes two numbers for a node.
    Authorities estimates the node value based on the incoming links.
    Hubs estimates the node value based on outgoing links.

    Parameters
    ----------
    G : graph
      A NetworkX graph

    max_iter : integer, optional
      Maximum number of iterations in power method.

    tol : float, optional
      Error tolerance used to check convergence in power method iteration.

    nstart : dictionary, optional
      Starting value of each node for power method iteration.

    normalized : bool (default=True)
       Normalize results by the sum of all of the values.

    method : string (default="power_iteration")
       The implementation to use, one of "power_iteration" or "svd".
       The "svd" method computes the values from the largest singular
       value/vectors of the adjacency matrix using
       ``scipy.sparse.linalg.svds``.

    Returns
    -------
    (hubs,authorities) : two-tuple of dictionaries
       Two dictionaries keyed by node containing the hub and authority
       values.

    Raises
    ------
    PowerIterationFailedConvergence
        If the algorithm fails to converge to the specified tolerance
        within the specified number of iterations of the power iteration
        method.

    ValueError
        If `method` is not one of "power_iteration" or "svd".

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> h, a = nx.hits(G)

    Notes
    -----
    With ``method="power_iteration"``, the eigenvector calculation is done
    by the power iteration method and has no guarantee of convergence. The
    iteration will stop after `max_iter` iterations or when the change in
    the hub values between two successive iterations is smaller than `tol`.
    With ``method="svd"``, `max_iter` and `tol` are passed to
    ``scipy.sparse.linalg.svds``.

    The HITS algorithm was designed for directed graphs but this
    algorithm does not check if the input graph is directed and will
    execute on undirected graphs.

    References
    ----------
    .. [1] A. Langville and C. Meyer,
       "A survey of eigenvector methods of web information retrieval."
       https://epubs.siam.org/doi/epdf/10.1137/S0036144503424786
    .. [2] Jon Kleinberg,
       Authoritative sources in a hyperlinked environment
       Journal of the ACM 46 (5): 604-32, 1999.
       https://www.cs.cornell.edu/home/kleinber/auth.pdf
       doi:10.1145/324133.324140.
    """
    if method == "power_iteration":
        return _hits_power_iteration(G, max_iter, tol, nstart, normalized)
    if method == "svd":
        return _hits_svd(G, max_iter, tol, nstart, normalized)
    raise ValueError(f"method not supported: {method}")


def _hits_power_iteration(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True):
    import numpy as np

    N = len(G)
    if N == 0:
        return {}, {}
    nodelist = list(G)
    try:
        A = nx.adjacency_matrix(G, nodelist=nodelist, dtype=float)
    except ArithmeticError as exc:
        from decimal import InvalidOperation

        if isinstance(exc, InvalidOperation):
            raise ValueError("Edge weights must be finite numbers") from exc
        raise
    if not np.all(np.isfinite(A.data)):
        _raise_nonfinite_weight_error(G)

    if nstart is None:
        h = np.full(N, 1.0 / N)
    else:
        h = np.array(_validate_nstart(G, nodelist, nstart), dtype=float)

    if max_iter <= 0:
        raise nx.PowerIterationFailedConvergence(max_iter)

    if A.nnz == 0 or not np.any(A.data):
        return dict.fromkeys(G, 0.0), dict.fromkeys(G, 0.0)

    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(max_iter):
            hlast = h
            a = h @ A
            h = A @ a
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(h))):
                raise nx.PowerIterationFailedConvergence(max_iter)
            h_max = np.max(np.abs(h))
            if h_max == 0:
                raise nx.PowerIterationFailedConvergence(max_iter)
            h /= h_max
            if not np.all(np.isfinite(h)):
                raise nx.PowerIterationFailedConvergence(max_iter)
            if np.abs(h - hlast).sum() < tol:
                break
        else:
            raise nx.PowerIterationFailedConvergence(max_iter)

    if normalized:
        with np.errstate(over="ignore", invalid="ignore"):
            h_sum = h.sum()
            a_sum = a.sum()
            if h_sum == 0 or a_sum == 0:
                raise ZeroDivisionError
            if not (np.isfinite(h_sum) and np.isfinite(a_sum)):
                raise ValueError("HITS values must normalize to finite numbers")
            h /= h_sum
            a /= a_sum
        if not (np.all(np.isfinite(h)) and np.all(np.isfinite(a))):
            raise ValueError("HITS values must normalize to finite numbers")
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            a_max = np.max(np.abs(a))
            if a_max != 0:
                a /= a_max
        if not np.all(np.isfinite(a)):
            raise ValueError("HITS values must normalize to finite numbers")
    hubs = dict(zip(nodelist, map(float, h)))
    authorities = dict(zip(nodelist, map(float, a)))
    return hubs, authorities


def _hits_svd(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True):
    import numpy as np
    import scipy as sp

    N = len(G)
    if N == 0:
        return {}, {}
    nodelist = list(G)
    try:
        A = nx.adjacency_matrix(G, nodelist=nodelist, dtype=float)
    except ArithmeticError as exc:
        from decimal import InvalidOperation

        if isinstance(exc, InvalidOperation):
            raise ValueError("Edge weights must be finite numbers") from exc
        raise
    if not np.all(np.isfinite(A.data)):
        _raise_nonfinite_weight_error(G)

    if nstart is not None:
        nstart = np.array(_validate_nstart(G, nodelist, nstart), dtype=float)
    if max_iter <= 0:
        raise nx.PowerIterationFailedConvergence(max_iter)

    if A.nnz == 0 or not np.any(A.data):
        return dict.fromkeys(G, 0.0), dict.fromkeys(G, 0.0)
    if N == 1:
        n = nodelist[0]
        if normalized:
            return {n: 1.0}, {n: 1.0}
        w = float(A[0, 0])
        return {n: 1.0}, {n: -1.0 if w < 0 else 1.0}
    max_abs = float(np.max(np.abs(A.data)))
    if max_abs > 1e150 or max_abs < 1e-150:
        A_svds = A.copy()
        A_svds.data = np.ldexp(A_svds.data, -math.frexp(max_abs)[1])
    else:
        A_svds = A
    try:
        _, _, vt = sp.sparse.linalg.svds(
            A_svds, k=1, v0=nstart, maxiter=max_iter, tol=tol
        )
    except sp.sparse.linalg.ArpackNoConvergence as exc:
        raise nx.PowerIterationFailedConvergence(max_iter) from exc

    a = vt.flatten().real
    with np.errstate(over="ignore", invalid="ignore"):
        h = (A_svds if normalized and max_abs < 1e-150 else A) @ a
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(a))):
        raise ValueError("HITS values must be finite numbers")
    if normalized:
        with np.errstate(over="ignore", invalid="ignore"):
            h_sum = h.sum()
            a_sum = a.sum()
            if h_sum == 0 or a_sum == 0:
                raise ZeroDivisionError
            if not (np.isfinite(h_sum) and np.isfinite(a_sum)):
                raise ValueError("HITS values must normalize to finite numbers")
            h /= h_sum
            a /= a_sum
        if not (np.all(np.isfinite(h)) and np.all(np.isfinite(a))):
            raise ValueError("HITS values must normalize to finite numbers")
    hubs = dict(zip(nodelist, map(float, h)))
    authorities = dict(zip(nodelist, map(float, a)))
    return hubs, authorities


def _hits_python(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True):
    N = len(G)
    if N == 0:
        return {}, {}
    nodelist = list(G)

    adj = {}
    has_nonzero = False
    has_nonfinite = False
    if G.is_multigraph():
        for n in nodelist:
            nbrs = []
            for nbr, keydict in G[n].items():
                wt_sum = 0.0
                for d in keydict.values():
                    wt = d.get("weight", 1)
                    if wt is None:
                        raise TypeError("Edge weights must be numeric, not None")
                    fwt = float(wt)
                    if not math.isfinite(fwt):
                        has_nonfinite = True
                    wt_sum += fwt
                if not math.isfinite(wt_sum):
                    has_nonfinite = True
                elif wt_sum != 0.0:
                    has_nonzero = True
                    nbrs.append((nbr, wt_sum))
            adj[n] = nbrs
    else:
        for n in nodelist:
            nbrs = []
            for nbr, d in G[n].items():
                wt = d.get("weight", 1)
                if wt is None:
                    raise TypeError("Edge weights must be numeric, not None")
                fwt = float(wt)
                if not math.isfinite(fwt):
                    has_nonfinite = True
                elif fwt != 0.0:
                    has_nonzero = True
                    nbrs.append((nbr, fwt))
            adj[n] = nbrs
    if has_nonfinite:
        raise ValueError("Edge weights must be finite numbers")

    # choose fixed starting vector if not given
    if nstart is None:
        h = dict.fromkeys(nodelist, 1.0 / N)
    else:
        h = dict(zip(nodelist, _validate_nstart(G, nodelist, nstart)))

    if max_iter <= 0:
        raise nx.PowerIterationFailedConvergence(max_iter)

    if not has_nonzero:
        return dict.fromkeys(G, 0.0), dict.fromkeys(G, 0.0)

    for _ in range(max_iter):  # power iteration: make up to max_iter iterations
        hlast = h
        h = dict.fromkeys(hlast, 0.0)
        a = dict.fromkeys(hlast, 0.0)
        # this "matrix multiply" looks odd because it is
        # doing a left multiply a^T=hlast^T*G
        for n, nbrs in adj.items():
            hn = hlast[n]
            for nbr, wt in nbrs:
                a[nbr] += hn * wt
        # now multiply h=Ga
        for n, nbrs in adj.items():
            total = 0.0
            for nbr, wt in nbrs:
                total += a[nbr] * wt
            h[n] = total
        # normalize vector
        h_max = max(abs(v) for v in h.values())
        if h_max == 0:
            raise nx.PowerIterationFailedConvergence(max_iter)
        for n in h:
            h[n] /= h_max
        # normalize vector
        a_max = max(abs(v) for v in a.values())
        if a_max == 0:
            raise nx.PowerIterationFailedConvergence(max_iter)
        for n in a:
            a[n] /= a_max
        # check convergence, l1 norm
        err = sum(abs(h[n] - hlast[n]) for n in h)
        if err < tol:
            break
    else:
        raise nx.PowerIterationFailedConvergence(max_iter)
    if normalized:
        a_sum = sum(a.values())
        h_sum = sum(h.values())
        if a_sum == 0 or h_sum == 0:
            raise ZeroDivisionError
        for n in a:
            a[n] /= a_sum
        for n in h:
            h[n] /= h_sum
        if not (
            all(math.isfinite(v) for v in a.values())
            and all(math.isfinite(v) for v in h.values())
        ):
            raise ValueError("HITS values must normalize to finite numbers")
    return h, a


def _hits_numpy(G, normalized=True):
    """Returns HITS hubs and authorities values for nodes.

    The HITS algorithm computes two numbers for a node.
    Authorities estimates the node value based on the incoming links.
    Hubs estimates the node value based on outgoing links.

    Parameters
    ----------
    G : graph
      A NetworkX graph

    normalized : bool (default=True)
       Normalize results by the sum of all of the values.

    Returns
    -------
    (hubs,authorities) : two-tuple of dictionaries
       Two dictionaries keyed by node containing the hub and authority
       values.

    Examples
    --------
    >>> G = nx.path_graph(4)

    The `hubs` and `authorities` are given by the eigenvectors corresponding to the
    maximum eigenvalues of the hubs_matrix and the authority_matrix, respectively.

    The ``hubs`` and ``authority`` matrices are computed from the adjacency
    matrix:

    >>> adj_ary = nx.to_numpy_array(G)
    >>> hubs_matrix = adj_ary @ adj_ary.T
    >>> authority_matrix = adj_ary.T @ adj_ary

    `_hits_numpy` maps the eigenvector corresponding to the maximum eigenvalue
    of the respective matrices to the nodes in `G`:

    >>> from networkx.algorithms.link_analysis.hits_alg import _hits_numpy
    >>> hubs, authority = _hits_numpy(G)

    Notes
    -----
    The eigenvector calculation uses NumPy's interface to LAPACK.

    The HITS algorithm was designed for directed graphs but this
    algorithm does not check if the input graph is directed and will
    execute on undirected graphs.

    References
    ----------
    .. [1] A. Langville and C. Meyer,
       "A survey of eigenvector methods of web information retrieval."
       http://citeseer.ist.psu.edu/713792.html
    .. [2] Jon Kleinberg,
       Authoritative sources in a hyperlinked environment
       Journal of the ACM 46 (5): 604-32, 1999.
       doi:10.1145/324133.324140.
       http://www.cs.cornell.edu/home/kleinber/auth.pdf.
    """
    import numpy as np

    if len(G) == 0:
        return {}, {}
    nodelist = list(G)
    try:
        adj_ary = nx.to_numpy_array(
            G, nodelist=nodelist, multigraph_weight=_sum_multigraph_weights
        )
    except ArithmeticError as exc:
        from decimal import InvalidOperation

        if isinstance(exc, InvalidOperation):
            raise ValueError("Edge weights must be finite numbers") from exc
        raise
    if not np.all(np.isfinite(adj_ary)):
        _raise_nonfinite_weight_error(G)
    if not np.any(adj_ary):
        return dict.fromkeys(G, 0.0), dict.fromkeys(G, 0.0)
    max_abs = float(np.max(np.abs(adj_ary)))
    if max_abs > 1e150 or max_abs < 1e-150:
        adj_ary = np.ldexp(adj_ary, -math.frexp(max_abs)[1])
    if np.all(adj_ary >= 0):
        # Hub matrix
        H = adj_ary @ adj_ary.T
        e, ev = np.linalg.eigh(H)
        # eigenvector for the maximum eigenvalue. All same sign by Perron-Frob. Make sign +.
        h = np.abs(ev[:, np.argmax(e)])
        # Authority matrix
        A = adj_ary.T @ adj_ary
        e, ev = np.linalg.eigh(A)
        # eigenvector for the maximum eigenvalue. All same sign by Perron-Frob. Make sign +.
        a = np.abs(ev[:, np.argmax(e)])
    else:
        # With negative weights, Perron-Frobenius does not apply; preserve eigenvector
        # signs and derive `a` from `adj_ary.T @ h` so `(h, a)` is a singular pair.
        H = adj_ary @ adj_ary.T
        e, ev = np.linalg.eigh(H)
        h = ev[:, np.argmax(e)]
        if h[np.argmax(np.abs(h))] < 0:
            h = -h
        a = adj_ary.T @ h
    if normalized:
        with np.errstate(over="ignore", invalid="ignore"):
            h_sum = h.sum()
            a_sum = a.sum()
            if h_sum == 0 or a_sum == 0:
                raise ZeroDivisionError
            if not (np.isfinite(h_sum) and np.isfinite(a_sum)):
                raise ValueError("HITS values must normalize to finite numbers")
            h /= h_sum
            a /= a_sum
        if not (np.all(np.isfinite(h)) and np.all(np.isfinite(a))):
            raise ValueError("HITS values must normalize to finite numbers")
    else:
        h /= np.max(np.abs(h))
        a_max = np.max(np.abs(a))
        if a_max != 0:
            a /= a_max
    hubs = dict(zip(nodelist, map(float, h)))
    authorities = dict(zip(nodelist, map(float, a)))
    return hubs, authorities
