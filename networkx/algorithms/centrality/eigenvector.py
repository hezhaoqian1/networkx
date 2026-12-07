"""Functions for computing eigenvector centrality."""

import math

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["eigenvector_centrality", "eigenvector_centrality_numpy"]


def _to_finite_float(value, msg="Edge weights must be finite numbers."):
    try:
        is_finite = math.isfinite(value)
    except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
        raise nx.NetworkXError(msg) from err
    if not is_finite:
        raise nx.NetworkXError(msg)
    return float(value)


def _scaled_l2_norm(values):
    """Return ``(norm, scale)`` with ``norm * scale == ||values||_2`` without overflow."""
    norm = math.hypot(*values)
    if math.isfinite(norm):
        return norm, 1.0
    max_v = max(abs(v) for v in values)
    if not math.isfinite(max_v):
        return math.inf, math.inf
    if max_v == 0.0:
        return 0.0, 1.0
    return math.hypot(*(v / max_v for v in values)), max_v


@not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def eigenvector_centrality(G, max_iter=100, tol=1.0e-6, nstart=None, weight=None):
    r"""Compute the eigenvector centrality for the graph G.

    Eigenvector centrality computes the centrality for a node by adding
    the centrality of its predecessors. The centrality for node $i$ is the
    $i$-th element of a left eigenvector associated with the eigenvalue $\lambda$
    of maximum modulus that is positive. Such an eigenvector $x$ is
    defined up to a multiplicative constant by the equation

    .. math::

         \lambda x^T = x^T A,

    where $A$ is the adjacency matrix of the graph G. By definition of
    row-column product, the equation above is equivalent to

    .. math::

        \lambda x_i = \sum_{j\to i}x_j.

    That is, adding the eigenvector centralities of the predecessors of
    $i$ one obtains the eigenvector centrality of $i$ multiplied by
    $\lambda$. In the case of undirected graphs, $x$ also solves the familiar
    right-eigenvector equation $Ax = \lambda x$.

    By virtue of the Perron–Frobenius theorem [1]_, if G is strongly
    connected there is a unique eigenvector $x$, and all its entries
    are strictly positive.

    If G is not strongly connected there might be several left
    eigenvectors associated with $\lambda$, and some of their elements
    might be zero.

    Parameters
    ----------
    G : graph
      A networkx graph.

    max_iter : integer, optional (default=100)
      Maximum number of power iterations.

    tol : float, optional (default=1.0e-6)
      Error tolerance (in Euclidean norm) used to check convergence in
      power iteration.

    nstart : dictionary, optional (default=None)
      Starting value of power iteration for each node. Must have a nonzero
      projection on the desired eigenvector for the power method to converge.
      If None, this implementation uses an all-ones vector, which is a safe
      choice.

    weight : None or string, optional (default=None)
      If None, all edge weights are considered equal. Otherwise holds the
      name of the edge attribute used as weight. In this measure the
      weight is interpreted as the connection strength.

    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with eigenvector centrality as the value. The
       associated vector has unit Euclidean norm and the values are
       nonegative.

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> centrality = nx.eigenvector_centrality(G)
    >>> sorted((v, f"{c:0.2f}") for v, c in centrality.items())
    [(0, '0.37'), (1, '0.60'), (2, '0.60'), (3, '0.37')]

    Raises
    ------
    NetworkXPointlessConcept
        If the graph G is the null graph.

    NetworkXError
        If each value in `nstart` is zero, if `nstart` does not have a value
        for every node in `G`, or if edge weights or `nstart` values are not
        finite numbers.

    PowerIterationFailedConvergence
        If the algorithm fails to converge to the specified tolerance
        within the specified number of iterations of the power iteration
        method.

    See Also
    --------
    eigenvector_centrality_numpy
    :func:`~networkx.algorithms.link_analysis.pagerank_alg.pagerank`
    :func:`~networkx.algorithms.link_analysis.hits_alg.hits`

    Notes
    -----
    Eigenvector centrality was introduced by Landau [2]_ for chess
    tournaments. It was later rediscovered by Wei [3]_ and then
    popularized by Kendall [4]_ in the context of sport ranking. Berge
    introduced a general definition for graphs based on social connections
    [5]_. Bonacich [6]_ reintroduced again eigenvector centrality and made
    it popular in link analysis.

    This function computes the left dominant eigenvector, which corresponds
    to adding the centrality of predecessors: this is the usual approach.
    To add the centrality of successors first reverse the graph with
    ``G.reverse()``.

    The implementation uses power iteration [7]_ to compute a dominant
    eigenvector starting from the provided vector `nstart`. Convergence is
    guaranteed as long as `nstart` has a nonzero projection on a dominant
    eigenvector, which certainly happens using the default value.

    The method stops when the change in the computed vector between two
    iterations is smaller than an error tolerance of ``G.number_of_nodes()
    * tol`` or after ``max_iter`` iterations, but in the second case it
    raises an exception.

    This implementation uses a shifted matrix $(A + s I)$ rather than the
    adjacency matrix $A$ (with $s > 0$ scaled proportionally to
    $\|x^T A\|_2 / \|x\|_2$) because the shift preserves eigenvectors and
    weight-scale invariance while guaranteeing convergence even for networks
    with negative eigenvalues of maximum modulus.

    References
    ----------
    .. [1] Abraham Berman and Robert J. Plemmons.
       "Nonnegative Matrices in the Mathematical Sciences."
       Classics in Applied Mathematics. SIAM, 1994.

    .. [2] Edmund Landau.
       "Zur relativen Wertbemessung der Turnierresultate."
       Deutsches Wochenschach, 11:366–369, 1895.

    .. [3] Teh-Hsing Wei.
       "The Algebraic Foundations of Ranking Theory."
       PhD thesis, University of Cambridge, 1952.

    .. [4] Maurice G. Kendall.
       "Further contributions to the theory of paired comparisons."
       Biometrics, 11(1):43–62, 1955.
       https://www.jstor.org/stable/3001479

    .. [5] Claude Berge
       "Théorie des graphes et ses applications."
       Dunod, Paris, France, 1958.

    .. [6] Phillip Bonacich.
       "Technique for analyzing overlapping memberships."
       Sociological Methodology, 4:176–185, 1972.
       https://www.jstor.org/stable/270732

    .. [7] Power iteration:: https://en.wikipedia.org/wiki/Power_iteration

    """
    if len(G) == 0:
        raise nx.NetworkXPointlessConcept(
            "cannot compute centrality for the null graph"
        )
    # If no initial vector is provided, start with the all-ones vector.
    if nstart is None:
        nstart = {v: 1.0 for v in G}
    else:
        if not hasattr(nstart, "items") or set(nstart) != set(G):
            raise nx.NetworkXError("nstart dictionary must have a value for every node")
        nstart = {
            k: _to_finite_float(
                nstart[k], "initial vector values must be finite numbers"
            )
            for k in G
        }
    if all(v == 0 for v in nstart.values()):
        raise nx.NetworkXError("initial vector cannot have all zero values")
    # Normalize the initial vector.
    nstart_sum = sum(nstart.values())
    if not math.isfinite(nstart_sum):
        raise nx.NetworkXError("initial vector values must sum to a finite number")
    if nstart_sum == 0:
        raise nx.NetworkXError("initial vector cannot have zero sum")
    x = {k: v / nstart_sum for k, v in nstart.items()}
    if not all(math.isfinite(v) for v in x.values()):
        max_nstart = max(abs(v) for v in nstart.values())
        denom = math.copysign(max_nstart, nstart_sum)
        x = {k: v / denom for k, v in nstart.items()}
    if weight is not None:
        adj = {
            n: [
                (nbr, _to_finite_float(data.get(weight, 1)))
                for nbr, data in G[n].items()
            ]
            for n in G
        }
        max_abs = max(
            (abs(w) for nbrs in adj.values() for _, w in nbrs),
            default=0.0,
        )
        if max_abs > 0.0 and (max_abs < 1e-150 or max_abs > 1e150):
            scale_exp = 1 - math.frexp(max_abs)[1]
            adj = {
                n: [(nbr, math.ldexp(w, scale_exp)) for nbr, w in nbrs]
                for n, nbrs in adj.items()
            }
    nnodes = G.number_of_nodes()
    # make up to max_iter iterations
    for _ in range(max_iter):
        xlast = x
        x_in = xlast
        max_xlast = max(abs(v) for v in xlast.values())
        if max_xlast > 1e150 or (0.0 < max_xlast < 1e-150):
            x_shift = -math.frexp(max_xlast)[1]
            x_in = {k: math.ldexp(v, x_shift) for k, v in xlast.items()}
        # do the multiplication y^T = x^T A (left eigenvector)
        y = dict.fromkeys(x_in, 0.0)
        if weight is None:
            for n in x_in:
                xn = x_in[n]
                for nbr in G[n]:
                    y[nbr] += xn
        else:
            for n in x_in:
                xn = x_in[n]
                for nbr, w in adj[n]:
                    y[nbr] += xn * w
        x_norm = math.hypot(*x_in.values())
        y_norm, y_scale = _scaled_l2_norm(y.values())
        if not math.isfinite(y_norm):
            raise nx.PowerIterationFailedConvergence(max_iter)
        if y_scale != 1.0:
            y = {k: v / y_scale for k, v in y.items()}
        elif y_norm > 1e150 or (0.0 < y_norm < 1e-150):
            y_shift = -math.frexp(y_norm)[1]
            y = {k: math.ldexp(v, y_shift) for k, v in y.items()}
            y_norm = math.ldexp(y_norm, y_shift)
        # Apply a scale-invariant positive shift (A + s I) with s = 0.25 * ||y||_2 / ||x||_2
        if y_norm > 0.0:
            shift = 0.25 * (y_norm / x_norm)
            x = {n: y[n] + shift * x_in[n] for n in x_in}
        else:
            x = x_in.copy()
        # Normalize the vector. If all entries collapsed to zero or became
        # non-finite, power iteration cannot converge to a valid eigenvector.
        norm = math.hypot(*x.values())
        if not math.isfinite(norm):
            if not all(math.isfinite(v) for v in x.values()):
                raise nx.PowerIterationFailedConvergence(max_iter)
            max_x = max(abs(v) for v in x.values())
            if max_x == 0.0:
                raise nx.PowerIterationFailedConvergence(max_iter)
            x = {k: v / max_x for k, v in x.items()}
            norm = math.hypot(*x.values())
            if not math.isfinite(norm) or norm == 0.0:
                raise nx.PowerIterationFailedConvergence(max_iter)
        elif norm == 0.0:
            raise nx.PowerIterationFailedConvergence(max_iter)
        x = {k: v / norm for k, v in x.items()}
        # Check for convergence (in the L_1 norm).
        if sum(abs(x[n] - xlast[n]) for n in x) < nnodes * tol:
            return x
    raise nx.PowerIterationFailedConvergence(max_iter)


@nx._dispatchable(edge_attrs="weight")
def eigenvector_centrality_numpy(G, weight=None, max_iter=50, tol=0):
    r"""Compute the eigenvector centrality for the graph `G`.

    Eigenvector centrality computes the centrality for a node by adding
    the centrality of its predecessors. The centrality for node $i$ is the
    $i$-th element of a left eigenvector associated with the eigenvalue $\lambda$
    of maximum modulus that is positive. Such an eigenvector $x$ is
    defined up to a multiplicative constant by the equation

    .. math::

         \lambda x^T = x^T A,

    where $A$ is the adjacency matrix of the graph `G`. By definition of
    row-column product, the equation above is equivalent to

    .. math::

        \lambda x_i = \sum_{j\to i}x_j.

    That is, adding the eigenvector centralities of the predecessors of
    $i$ one obtains the eigenvector centrality of $i$ multiplied by
    $\lambda$. In the case of undirected graphs, $x$ also solves the familiar
    right-eigenvector equation $Ax = \lambda x$.

    By virtue of the Perron--Frobenius theorem [1]_, if `G` is (strongly)
    connected, there is a unique eigenvector $x$, and all its entries
    are strictly positive.

    However, if `G` is not (strongly) connected, there might be several left
    eigenvectors associated with $\lambda$, and some of their elements
    might be zero.
    Depending on the method used to choose eigenvectors, round-off error can affect
    which of the infinitely many eigenvectors is reported.
    This can lead to inconsistent results for the same graph,
    which the underlying implementation is not robust to.
    For this reason, only (strongly) connected graphs are accepted.

    Parameters
    ----------
    G : graph
        A connected NetworkX graph.

    weight : None or string, optional (default=None)
        If ``None``, all edge weights are considered equal. Otherwise holds the
        name of the edge attribute used as weight. In this measure the
        weight is interpreted as the connection strength.

    max_iter : integer, optional (default=50)
        Maximum number of Arnoldi update iterations allowed.

    tol : float, optional (default=0)
        Relative accuracy for eigenvalues (stopping criterion).
        The default value of 0 implies machine precision.

    Returns
    -------
    nodes : dict of nodes
        Dictionary of nodes with eigenvector centrality as the value. The
        associated vector has unit Euclidean norm and the values are
        nonnegative.

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> centrality = nx.eigenvector_centrality_numpy(G)
    >>> print([f"{node} {centrality[node]:0.2f}" for node in centrality])
    ['0 0.37', '1 0.60', '2 0.60', '3 0.37']

    Raises
    ------
    NetworkXPointlessConcept
        If the graph `G` is the null graph.

    ArpackNoConvergence
        When the requested convergence is not obtained. The currently
        converged eigenvalues and eigenvectors can be found as
        eigenvalues and eigenvectors attributes of the exception object.

    AmbiguousSolution
        If `G` is not connected.

    NetworkXError
        If edge weights are non-finite or net negative.

    See Also
    --------
    :func:`scipy.sparse.linalg.eigs`
    eigenvector_centrality
    :func:`~networkx.algorithms.link_analysis.pagerank_alg.pagerank`
    :func:`~networkx.algorithms.link_analysis.hits_alg.hits`

    Notes
    -----
    Eigenvector centrality was introduced by Landau [2]_ for chess
    tournaments. It was later rediscovered by Wei [3]_ and then
    popularized by Kendall [4]_ in the context of sport ranking. Berge
    introduced a general definition for graphs based on social connections
    [5]_. Bonacich [6]_ reintroduced again eigenvector centrality and made
    it popular in link analysis.

    This function computes the left dominant eigenvector, which corresponds
    to adding the centrality of predecessors: this is the usual approach.
    To add the centrality of successors first reverse the graph with
    ``G.reverse()``.

    This implementation uses the
    :func:`SciPy sparse eigenvalue solver<scipy.sparse.linalg.eigs>` (ARPACK)
    to find the largest eigenvalue/eigenvector pair using Arnoldi iterations
    [7]_.

    References
    ----------
    .. [1] Abraham Berman and Robert J. Plemmons.
       "Nonnegative Matrices in the Mathematical Sciences".
       Classics in Applied Mathematics. SIAM, 1994.

    .. [2] Edmund Landau.
       "Zur relativen Wertbemessung der Turnierresultate".
       Deutsches Wochenschach, 11:366--369, 1895.

    .. [3] Teh-Hsing Wei.
       "The Algebraic Foundations of Ranking Theory".
       PhD thesis, University of Cambridge, 1952.

    .. [4] Maurice G. Kendall.
       "Further contributions to the theory of paired comparisons".
       Biometrics, 11(1):43--62, 1955.
       https://www.jstor.org/stable/3001479

    .. [5] Claude Berge.
       "Théorie des graphes et ses applications".
       Dunod, Paris, France, 1958.

    .. [6] Phillip Bonacich.
       "Technique for analyzing overlapping memberships".
       Sociological Methodology, 4:176--185, 1972.
       https://www.jstor.org/stable/270732

    .. [7] Arnoldi, W. E. (1951).
       "The principle of minimized iterations in the solution of the matrix eigenvalue problem".
       Quarterly of Applied Mathematics. 9 (1): 17--29.
       https://doi.org/10.1090/qam/42792
    """
    import numpy as np
    import scipy as sp

    if len(G) == 0:
        raise nx.NetworkXPointlessConcept(
            "cannot compute centrality for the null graph"
        )
    connected = nx.is_strongly_connected(G) if G.is_directed() else nx.is_connected(G)
    if not connected:  # See gh-6888.
        raise nx.AmbiguousSolution(
            "`eigenvector_centrality_numpy` does not give consistent results for disconnected graphs"
        )
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            M = nx.to_scipy_sparse_array(
                G, nodelist=list(G), weight=weight, dtype=float
            )
    except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
        raise nx.NetworkXError("Edge weights must be finite numbers.") from err
    if not np.all(np.isfinite(M.data)):
        raise nx.NetworkXError("Edge weights must be finite numbers.")
    M.eliminate_zeros()
    if np.any(M.data < 0):
        raise nx.NetworkXError(
            "Eigenvector centrality is not defined for graphs with negative edge weights."
        )
    if len(G) > 1:
        n_components = sp.sparse.csgraph.connected_components(
            M, directed=G.is_directed(), connection="strong", return_labels=False
        )
        if n_components != 1:  # See gh-6888.
            raise nx.AmbiguousSolution(
                "`eigenvector_centrality_numpy` does not give consistent results for disconnected graphs"
            )
    if M.nnz > 0:
        max_abs = float(np.max(np.abs(M.data)))
        if max_abs > 1e150 or max_abs < 1e-150:
            M.data = np.ldexp(M.data, -math.frexp(max_abs)[1])
    if len(G) <= 2:
        eigenvalues, eigenvectors = sp.linalg.eig(M.T.toarray())
        largest = eigenvectors[:, np.argmax(eigenvalues.real)].real
    else:
        _, eigenvector = sp.sparse.linalg.eigs(
            M.T, k=1, which="LR", maxiter=max_iter, tol=tol
        )
        largest = eigenvector.flatten().real
    norm = (np.sign(largest.sum()) or 1) * sp.linalg.norm(largest)
    return dict(zip(G, (largest / norm).tolist()))
