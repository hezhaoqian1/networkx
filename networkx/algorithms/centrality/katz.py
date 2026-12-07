"""Katz centrality."""

import math

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["katz_centrality", "katz_centrality_numpy"]


def _to_finite_float(value, msg="Edge weights must be finite numbers."):
    try:
        is_finite = math.isfinite(value)
    except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
        raise nx.NetworkXError(msg) from err
    if not is_finite:
        raise nx.NetworkXError(msg)
    return float(value)


@not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def katz_centrality(
    G,
    alpha=0.1,
    beta=1.0,
    max_iter=1000,
    tol=1.0e-6,
    nstart=None,
    normalized=True,
    weight=None,
):
    r"""Compute the Katz centrality for the nodes of the graph G.

    Katz centrality computes the centrality for a node based on the centrality
    of its neighbors. It is a generalization of the eigenvector centrality. The
    Katz centrality for node $i$ is

    .. math::

        x_i = \alpha \sum_{j} A_{ij} x_j + \beta,

    where $A$ is the adjacency matrix of graph G with eigenvalues $\lambda$.

    The parameter $\beta$ controls the initial centrality and

    .. math::

        \alpha < \frac{1}{\lambda_{\max}}.

    Katz centrality computes the relative influence of a node within a
    network by measuring the number of the immediate neighbors (first
    degree nodes) and also all other nodes in the network that connect
    to the node under consideration through these immediate neighbors.

    Extra weight can be provided to immediate neighbors through the
    parameter $\beta$.  Connections made with distant neighbors
    are, however, penalized by an attenuation factor $\alpha$ which
    should be strictly less than the inverse largest eigenvalue of the
    adjacency matrix in order for the Katz centrality to be computed
    correctly. More information is provided in [1]_.

    Parameters
    ----------
    G : graph
      A NetworkX graph.

    alpha : float, optional (default=0.1)
      Attenuation factor

    beta : scalar or dictionary, optional (default=1.0)
      Weight attributed to the immediate neighborhood. If not a scalar, the
      dictionary must have a value for every node.

    max_iter : integer, optional (default=1000)
      Maximum number of iterations in power method.

    tol : float, optional (default=1.0e-6)
      Error tolerance used to check convergence in power method iteration.

    nstart : dictionary, optional
      Starting value of Katz iteration for each node.

    normalized : bool, optional (default=True)
      If True normalize the resulting values.

    weight : None or string, optional (default=None)
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.
      In this measure the weight is interpreted as the connection strength.

    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with Katz centrality as the value.

    Raises
    ------
    NetworkXError
       If the parameter `beta` is not a scalar but lacks a value for at least
       one node, or if `nstart` does not have a value for every node in `G`.

    PowerIterationFailedConvergence
        If the algorithm fails to converge to the specified tolerance
        within the specified number of iterations of the power iteration
        method.

    Examples
    --------
    >>> import math
    >>> G = nx.path_graph(4)
    >>> phi = (1 + math.sqrt(5)) / 2.0  # largest eigenvalue of adj matrix
    >>> centrality = nx.katz_centrality(G, 1 / phi - 0.01)
    >>> for n, c in sorted(centrality.items()):
    ...     print(f"{n} {c:.2f}")
    0 0.37
    1 0.60
    2 0.60
    3 0.37

    See Also
    --------
    katz_centrality_numpy
    eigenvector_centrality
    eigenvector_centrality_numpy
    :func:`~networkx.algorithms.link_analysis.pagerank_alg.pagerank`
    :func:`~networkx.algorithms.link_analysis.hits_alg.hits`

    Notes
    -----
    Katz centrality was introduced by [2]_.

    This algorithm it uses the power method to find the eigenvector
    corresponding to the largest eigenvalue of the adjacency matrix of ``G``.
    The parameter ``alpha`` should be strictly less than the inverse of largest
    eigenvalue of the adjacency matrix for the algorithm to converge.
    You can use ``max(nx.adjacency_spectrum(G))`` to get $\lambda_{\max}$ the largest
    eigenvalue of the adjacency matrix.
    The iteration will stop after ``max_iter`` iterations or an error tolerance of
    ``number_of_nodes(G) * tol`` has been reached.

    For strongly connected graphs, as $\alpha \to 1/\lambda_{\max}$, and $\beta > 0$,
    Katz centrality approaches the results for eigenvector centrality.

    For directed graphs this finds "left" eigenvectors which corresponds
    to the in-edges in the graph. For out-edges Katz centrality,
    first reverse the graph with ``G.reverse()``.

    References
    ----------
    .. [1] Mark E. J. Newman:
       Networks: An Introduction.
       Oxford University Press, USA, 2010, p. 720.
    .. [2] Leo Katz:
       A New Status Index Derived from Sociometric Index.
       Psychometrika 18(1):39–43, 1953
       https://link.springer.com/content/pdf/10.1007/BF02289026.pdf
    """
    if len(G) == 0:
        return {}

    alpha = _to_finite_float(alpha, "alpha must be a finite number")
    nnodes = G.number_of_nodes()

    if nstart is None:
        # choose starting vector with entries of 0
        x = dict.fromkeys(G, 0.0)
    else:
        if not hasattr(nstart, "items") or set(nstart) != set(G):
            raise nx.NetworkXError("nstart dictionary must have a value for every node")
        x = {
            n: _to_finite_float(nstart[n], "nstart values must be finite numbers.")
            for n in G
        }

    try:
        b = dict.fromkeys(G, _to_finite_float(beta, "beta must be a finite number"))
    except nx.NetworkXError as err:
        if isinstance(beta, (str, bytes)) or not hasattr(beta, "keys"):
            raise
        if set(beta) != set(G):
            raise nx.NetworkXError(
                "beta dictionary must have a value for every node"
            ) from err
        b = {n: _to_finite_float(beta[n], "beta must be a finite number") for n in G}

    if normalized and nstart is None:
        max_b = max(abs(v) for v in b.values())
        if max_b > 0.0 and (max_b < 1e-3 or max_b > 1e150):
            scale_exp = -math.frexp(max_b)[1]
            b = {n: math.ldexp(v, scale_exp) for n, v in b.items()}

    if weight is not None:
        if alpha == 0.0:
            for n in G:
                for data in G[n].values():
                    _to_finite_float(data.get(weight, 1))
            adj = {}
        else:
            adj = {
                n: [
                    (nbr, alpha * _to_finite_float(data.get(weight, 1)))
                    for nbr, data in G[n].items()
                ]
                for n in G
            }

    # make up to max_iter iterations
    for _ in range(max_iter):
        xlast = x
        # do the multiplication y^T = Alpha * x^T A + Beta
        if alpha == 0.0:
            x = b.copy()
        elif weight is None:
            x = dict.fromkeys(xlast, 0.0)
            for n in x:
                xn = xlast[n]
                if xn != 0.0:
                    axn = alpha * xn
                    for nbr in G[n]:
                        x[nbr] += axn
            for n in x:
                x[n] += b[n]
        else:
            x = dict.fromkeys(xlast, 0.0)
            for n in x:
                xn = xlast[n]
                if xn != 0.0:
                    for nbr, aw in adj[n]:
                        x[nbr] += xn * aw
            for n in x:
                x[n] += b[n]

        # check convergence
        error = sum(abs(x[n] - xlast[n]) for n in x)
        if error < nnodes * tol:
            if normalized:
                scale = max(abs(v) for v in x.values())
                if scale > 0.0:
                    norm = math.hypot(*(v / scale for v in x.values()))
                    for n in x:
                        x[n] = (x[n] / scale) / norm
            return x
    raise nx.PowerIterationFailedConvergence(max_iter)


@not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def katz_centrality_numpy(G, alpha=0.1, beta=1.0, normalized=True, weight=None):
    r"""Compute the Katz centrality for the graph G.

    Katz centrality computes the centrality for a node based on the centrality
    of its neighbors. It is a generalization of the eigenvector centrality. The
    Katz centrality for node $i$ is

    .. math::

        x_i = \alpha \sum_{j} A_{ij} x_j + \beta,

    where $A$ is the adjacency matrix of graph G with eigenvalues $\lambda$.

    The parameter $\beta$ controls the initial centrality and

    .. math::

        \alpha < \frac{1}{\lambda_{\max}}.

    Katz centrality computes the relative influence of a node within a
    network by measuring the number of the immediate neighbors (first
    degree nodes) and also all other nodes in the network that connect
    to the node under consideration through these immediate neighbors.

    Extra weight can be provided to immediate neighbors through the
    parameter $\beta$.  Connections made with distant neighbors
    are, however, penalized by an attenuation factor $\alpha$ which
    should be strictly less than the inverse largest eigenvalue of the
    adjacency matrix in order for the Katz centrality to be computed
    correctly. More information is provided in [1]_.

    Parameters
    ----------
    G : graph
      A NetworkX graph

    alpha : float
      Attenuation factor

    beta : scalar or dictionary, optional (default=1.0)
      Weight attributed to the immediate neighborhood. If not a scalar the
      dictionary must have an value for every node.

    normalized : bool
      If True normalize the resulting values.

    weight : None or string, optional
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.
      In this measure the weight is interpreted as the connection strength.

    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with Katz centrality as the value.

    Raises
    ------
    NetworkXError
       If the parameter `beta` is not a scalar but lacks a value for at least
       one node

    Examples
    --------
    >>> import math
    >>> G = nx.path_graph(4)
    >>> phi = (1 + math.sqrt(5)) / 2.0  # largest eigenvalue of adj matrix
    >>> centrality = nx.katz_centrality_numpy(G, 1 / phi)
    >>> for n, c in sorted(centrality.items()):
    ...     print(f"{n} {c:.2f}")
    0 0.37
    1 0.60
    2 0.60
    3 0.37

    See Also
    --------
    katz_centrality
    eigenvector_centrality_numpy
    eigenvector_centrality
    :func:`~networkx.algorithms.link_analysis.pagerank_alg.pagerank`
    :func:`~networkx.algorithms.link_analysis.hits_alg.hits`

    Notes
    -----
    Katz centrality was introduced by [2]_.

    This algorithm uses a direct linear solver to solve the above equation.
    The parameter ``alpha`` should be strictly less than the inverse of largest
    eigenvalue of the adjacency matrix for there to be a solution.
    You can use ``max(nx.adjacency_spectrum(G))`` to get $\lambda_{\max}$ the largest
    eigenvalue of the adjacency matrix.

    For strongly connected graphs, as $\alpha \to 1/\lambda_{\max}$, and $\beta > 0$,
    Katz centrality approaches the results for eigenvector centrality.

    For directed graphs this finds "left" eigenvectors which corresponds
    to the in-edges in the graph. For out-edges Katz centrality,
    first reverse the graph with ``G.reverse()``.

    References
    ----------
    .. [1] Mark E. J. Newman:
       Networks: An Introduction.
       Oxford University Press, USA, 2010, p. 173.
    .. [2] Leo Katz:
       A New Status Index Derived from Sociometric Index.
       Psychometrika 18(1):39–43, 1953
       https://link.springer.com/content/pdf/10.1007/BF02289026.pdf
    """
    import numpy as np

    if len(G) == 0:
        return {}
    if isinstance(alpha, (complex, np.complexfloating)):
        alpha = complex(alpha)
        if not (math.isfinite(alpha.real) and math.isfinite(alpha.imag)):
            raise nx.NetworkXError("alpha must be a finite number")
    else:
        alpha = _to_finite_float(alpha, "alpha must be a finite number")

    try:
        nodelist = list(beta.keys())
        if set(nodelist) != set(G):
            raise nx.NetworkXError("beta dictionary must have a value for every node")
        b = np.array(
            [
                _to_finite_float(v, "beta must be a finite number")
                for v in beta.values()
            ],
            dtype=float,
        )
    except AttributeError:
        nodelist = list(G)
        b = np.full(
            len(nodelist),
            _to_finite_float(beta, "beta must be a finite number"),
            dtype=float,
        )

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            A_sparse = nx.adjacency_matrix(
                G, nodelist=nodelist, weight=weight, dtype=float
            )
    except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
        raise nx.NetworkXError("Edge weights must be finite numbers.") from err
    if not np.all(np.isfinite(A_sparse.data)):
        raise nx.NetworkXError("Edge weights must be finite numbers.")
    A = A_sparse.todense().T
    n = A.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        M = np.eye(n, n) - (alpha * A)
    if not np.all(np.isfinite(M)):
        raise nx.NetworkXError(
            "alpha * A contains non-finite values; reduce alpha or edge weights."
        )
    b_solve = b
    if normalized:
        max_b = float(np.max(np.abs(b)))
        if max_b > 0.0 and (max_b < 1e-150 or max_b > 1e150):
            b_solve = np.ldexp(b, -math.frexp(max_b)[1])
    centrality = np.linalg.solve(M, b_solve)

    if normalized:
        max_abs = float(np.max(np.abs(centrality)))
        if max_abs > 0.0 and math.isfinite(max_abs):
            scaled = centrality / max_abs
            norm = np.linalg.norm(scaled)
            if (
                np.real(alpha) >= 0
                and np.all(b >= 0)
                and np.all(A >= 0)
                and np.sum(scaled).real < 0
            ):
                norm = -norm
            centrality = scaled / norm
    return dict(zip(nodelist, centrality.tolist()))
