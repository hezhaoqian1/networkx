"""Modularity matrix of graphs."""

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["modularity_matrix", "directed_modularity_matrix"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def modularity_matrix(G, nodelist=None, weight=None):
    r"""Returns the modularity matrix of G.

    The modularity matrix is the matrix B = A - <A>, where A is the adjacency
    matrix and <A> is the average adjacency matrix, assuming that the graph
    is described by the configuration model.

    More specifically, the element B_ij of B is defined as

    .. math::
        A_{ij} - {k_i k_j \over 2 m}

    where k_i is the degree of node i, and where m is the number of edges
    in the graph. When weight is set to a name of an attribute edge, Aij, k_i,
    k_j and m are computed using its value.

    Parameters
    ----------
    G : Graph
       A NetworkX graph

    nodelist : list, optional
       The rows and columns are ordered according to the nodes in nodelist.
       If nodelist is None, then the ordering is produced by G.nodes().

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used for
       the edge weight.  If None then all edge weights are 1.

    Returns
    -------
    B : Numpy array
      The modularity matrix of G.

    Examples
    --------
    >>> k = [3, 2, 2, 1, 0]
    >>> G = nx.havel_hakimi_graph(k)
    >>> B = nx.modularity_matrix(G)


    See Also
    --------
    to_numpy_array
    modularity_spectrum
    adjacency_matrix
    directed_modularity_matrix

    References
    ----------
    .. [1] M. E. J. Newman, "Modularity and community structure in networks",
           Proc. Natl. Acad. Sci. USA, vol. 103, pp. 8577-8582, 2006.
    """
    import numpy as np

    if nodelist is None:
        nodelist = list(G)
    A = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight=weight, format="csr")
    n = A.shape[0]
    if not A.nnz:
        return A.toarray().astype(float)
    abs_data = np.abs(A.data)
    max_a = float(np.max(abs_data))
    if max_a == 0.0:
        return A.toarray().astype(float)
    if np.isfinite(max_a) and (
        max_a > 1e150
        or max_a * n > 1e150
        or max_a < 1e-150
        or bool(np.any((abs_data > 0) & (abs_data < 1e-150)))
    ):
        A_scaled = A.astype(float, copy=True)
        A_scaled.data /= max_a
        k_scaled = A_scaled.sum(axis=1, dtype=float)
        total_scaled = k_scaled.sum()
        if total_scaled == 0.0:
            return A.toarray().astype(float)
        # Expected adjacency matrix (scaled to avoid float64 overflow/underflow)
        with np.errstate(over="ignore", invalid="ignore"):
            k_raw = A.sum(axis=1, dtype=float)
            p = k_scaled / total_scaled
            X_scaled = np.outer(k_scaled, k_scaled) / total_scaled
            X = X_scaled * max_a
            abs_k = np.abs(k_raw)
            fin_k = np.isfinite(k_raw)
            fin_p = np.isfinite(p)
            eq_k = abs_k[:, None] == abs_k[None, :]
            eq_p = p[:, None] == p[None, :]
            gt = (abs_k[:, None] > abs_k[None, :]) | (
                eq_k
                & (
                    (p[:, None] > p[None, :])
                    | (eq_p & (k_raw[:, None] > k_raw[None, :]))
                )
            )
            eq = eq_k & eq_p & (k_raw[:, None] == k_raw[None, :])
            use_j_raw = (gt | eq) & fin_k[None, :] & fin_p[:, None]
            use_i_raw = gt.T & fin_k[:, None] & fin_p[None, :]
            X = np.where(use_j_raw, p[:, None] * k_raw[None, :], X)
            X = np.where(use_i_raw, k_raw[:, None] * p[None, :], X)
            B = A.toarray().astype(float, copy=False) - X
            overflow_mask = np.isinf(X) & np.isfinite(X_scaled)
            if np.any(overflow_mask):
                B = np.where(overflow_mask, (A_scaled.toarray() - X_scaled) * max_a, B)
            return B

    with np.errstate(over="ignore", invalid="ignore"):
        k = A.sum(axis=1, dtype=float)
        total = k.sum()
        if total == 0.0:
            return A.toarray().astype(float)
        # Expected adjacency matrix
        X = np.outer(k, k) / total

    return A - X


@not_implemented_for("undirected")
@not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def directed_modularity_matrix(G, nodelist=None, weight=None):
    """Returns the directed modularity matrix of G.

    The modularity matrix is the matrix B = A - <A>, where A is the adjacency
    matrix and <A> is the expected adjacency matrix, assuming that the graph
    is described by the configuration model.

    More specifically, the element B_ij of B is defined as

    .. math::
        B_{ij} = A_{ij} - k_i^{out} k_j^{in} / m

    where :math:`k_i^{in}` is the in degree of node i, and :math:`k_j^{out}` is the out degree
    of node j, with m the number of edges in the graph. When weight is set
    to a name of an attribute edge, Aij, k_i, k_j and m are computed using
    its value.

    Parameters
    ----------
    G : DiGraph
       A NetworkX DiGraph

    nodelist : list, optional
       The rows and columns are ordered according to the nodes in nodelist.
       If nodelist is None, then the ordering is produced by G.nodes().

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used for
       the edge weight.  If None then all edge weights are 1.

    Returns
    -------
    B : Numpy array
      The modularity matrix of G.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_edges_from(
    ...     (
    ...         (1, 2),
    ...         (1, 3),
    ...         (3, 1),
    ...         (3, 2),
    ...         (3, 5),
    ...         (4, 5),
    ...         (4, 6),
    ...         (5, 4),
    ...         (5, 6),
    ...         (6, 4),
    ...     )
    ... )
    >>> B = nx.directed_modularity_matrix(G)


    Notes
    -----
    NetworkX defines the element A_ij of the adjacency matrix as 1 if there
    is a link going from node i to node j. Leicht and Newman use the opposite
    definition. This explains the different expression for B_ij.

    See Also
    --------
    to_numpy_array
    modularity_spectrum
    adjacency_matrix
    modularity_matrix

    References
    ----------
    .. [1] E. A. Leicht, M. E. J. Newman,
        "Community structure in directed networks",
        Phys. Rev Lett., vol. 100, no. 11, p. 118703, 2008.
    """
    import numpy as np

    if nodelist is None:
        nodelist = list(G)
    A = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight=weight, format="csr")
    n = A.shape[0]
    if not A.nnz:
        return A.toarray().astype(float)
    abs_data = np.abs(A.data)
    max_a = float(np.max(abs_data))
    if max_a == 0.0:
        return A.toarray().astype(float)
    if np.isfinite(max_a) and (
        max_a > 1e150
        or max_a * n > 1e150
        or max_a < 1e-150
        or bool(np.any((abs_data > 0) & (abs_data < 1e-150)))
    ):
        A_scaled = A.astype(float, copy=True)
        A_scaled.data /= max_a
        k_in_scaled = A_scaled.sum(axis=0, dtype=float)
        k_out_scaled = A_scaled.sum(axis=1, dtype=float)
        m_scaled = k_in_scaled.sum()
        if m_scaled == 0.0:
            return A.toarray().astype(float)
        # Expected adjacency matrix (scaled to avoid float64 overflow/underflow)
        with np.errstate(over="ignore", invalid="ignore"):
            k_in_raw = A.sum(axis=0, dtype=float)
            k_out_raw = A.sum(axis=1, dtype=float)
            p_in = k_in_scaled / m_scaled
            p_out = k_out_scaled / m_scaled
            X_scaled = np.outer(k_out_scaled, k_in_scaled) / m_scaled
            X = X_scaled * max_a
            abs_out = np.abs(k_out_raw)
            abs_in = np.abs(k_in_raw)
            use_in_raw = (
                (abs_out[:, None] >= abs_in[None, :])
                & np.isfinite(k_in_raw)[None, :]
                & np.isfinite(p_out)[:, None]
            )
            use_out_raw = (
                (abs_out[:, None] < abs_in[None, :])
                & np.isfinite(k_out_raw)[:, None]
                & np.isfinite(p_in)[None, :]
            )
            X = np.where(use_in_raw, p_out[:, None] * k_in_raw[None, :], X)
            X = np.where(use_out_raw, k_out_raw[:, None] * p_in[None, :], X)
            B = A.toarray().astype(float, copy=False) - X
            overflow_mask = np.isinf(X) & np.isfinite(X_scaled)
            if np.any(overflow_mask):
                B = np.where(overflow_mask, (A_scaled.toarray() - X_scaled) * max_a, B)
            return B

    with np.errstate(over="ignore", invalid="ignore"):
        k_in = A.sum(axis=0, dtype=float)
        k_out = A.sum(axis=1, dtype=float)
        m = k_in.sum()
        if m == 0.0:
            return A.toarray().astype(float)
        # Expected adjacency matrix
        X = np.outer(k_out, k_in) / m

    return A - X
