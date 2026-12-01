"""PageRank analysis of graph structure."""

import math

import networkx as nx

__all__ = ["pagerank", "google_matrix"]


def _sum_multigraph_weights(weights):
    return sum(map(float, weights))


def _validate_alpha(alpha):
    if type(alpha) is float:
        if not math.isfinite(alpha):
            raise ValueError("alpha must be a finite number")
        return alpha
    if alpha is None:
        raise TypeError("alpha must be a real number, not None")
    if hasattr(alpha, "is_nan") and hasattr(alpha, "is_infinite"):
        if alpha.is_nan() or alpha.is_infinite():
            raise ValueError("alpha must be a finite number")
    try:
        is_finite = math.isfinite(alpha)
    except OverflowError as err:
        raise ValueError("alpha must be a finite number") from err
    if not is_finite:
        raise ValueError("alpha must be a finite number")
    return float(alpha)


def _raise_nonfinite_weight_error(G, weight):
    if weight is not None:
        for _, _, wt in G.edges(data=weight, default=1):
            if wt is None:
                raise TypeError("Edge weights must be numeric, not None")
    raise ValueError("Edge weights must be finite numbers")


def _normalize_vector_py(vec, nodes, name):
    raw = {}
    has_nonfinite = False
    for n in nodes:
        val = vec.get(n, 0)
        if val is None:
            raise TypeError(f"{name} values must be numeric, not None")
        fval = float(val)
        if not math.isfinite(fval):
            has_nonfinite = True
        raw[n] = fval
    if has_nonfinite:
        raise ValueError(f"{name} values must be finite numbers")
    s = sum(raw.values())
    if not math.isfinite(s):
        raise ValueError(f"{name} values must sum to a finite number")
    if s == 0:
        raise ZeroDivisionError
    normalized = {}
    for k, v in raw.items():
        nv = v / s
        if not math.isfinite(nv):
            raise ValueError(f"{name} values must normalize to finite numbers")
        normalized[k] = nv
    return normalized


def _normalize_vector_np(vec, nodelist, name):
    import numpy as np

    v = np.array([vec.get(n, 0) for n in nodelist], dtype=float)
    if not np.all(np.isfinite(v)):
        if any(vec.get(n, 0) is None for n in nodelist):
            raise TypeError(f"{name} values must be numeric, not None")
        raise ValueError(f"{name} values must be finite numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        s = v.sum()
    if not np.isfinite(s):
        raise ValueError(f"{name} values must sum to a finite number")
    if s == 0:
        raise ZeroDivisionError
    with np.errstate(over="ignore", invalid="ignore"):
        v /= s
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} values must normalize to finite numbers")
    return v


@nx._dispatchable(edge_attrs="weight")
def pagerank(
    G,
    alpha=0.85,
    personalization=None,
    max_iter=100,
    tol=1.0e-6,
    nstart=None,
    weight="weight",
    dangling=None,
):
    """Returns the PageRank of the nodes in the graph.

    PageRank computes a ranking of the nodes in the graph G based on
    the structure of the incoming links. It was originally designed as
    an algorithm to rank web pages.

    Parameters
    ----------
    G : graph
      A NetworkX graph.  Undirected graphs will be converted to a directed
      graph with two directed edges for each undirected edge.

    alpha : float, optional
      Damping parameter for PageRank, default=0.85.

    personalization : dict, optional
      The "personalization vector" consisting of a dictionary with a
      key some subset of graph nodes and personalization value each of those.
      At least one personalization value must be non-zero.
      If not specified, a nodes personalization value will be zero.
      By default, a uniform distribution is used.

    max_iter : integer, optional
      Maximum number of iterations in power method eigenvalue solver.

    tol : float, optional
      Error tolerance used to check convergence in power method solver.
      The iteration will stop after a tolerance of ``len(G) * tol`` is reached.

      .. note::

         For large graphs, choose the tolerance carefully. If ``len(G) * tol >= 2``,
         the power iteration may appear to converge after a single step regardless
         of the actual accuracy.

    nstart : dictionary, optional
      Starting value of PageRank iteration for each node.

    weight : key, optional
      Edge data key to use as weight.  If None weights are set to 1.

    dangling : dict, optional
      The outedges to be assigned to any "dangling" nodes, i.e., nodes without
      any outedges. The dict key is the node the outedge points to and the dict
      value is the weight of that outedge. By default, dangling nodes are given
      outedges according to the personalization vector (uniform if not
      specified). This must be selected to result in an irreducible transition
      matrix (see notes under google_matrix). It may be common to have the
      dangling dict to be the same as the personalization dict.


    Returns
    -------
    pagerank : dictionary
       Dictionary of nodes with PageRank as value

    Examples
    --------
    >>> G = nx.DiGraph(nx.path_graph(4))
    >>> pr = nx.pagerank(G, alpha=0.9)

    Notes
    -----
    The eigenvector calculation is done by the power iteration method
    and has no guarantee of convergence.  The iteration will stop after
    an error tolerance of ``len(G) * tol`` has been reached. If the
    number of iterations exceed `max_iter`, a
    :exc:`~networkx.exception.PowerIterationFailedConvergence` exception
    is raised.

    The PageRank algorithm was designed for directed graphs but this
    algorithm does not check if the input graph is directed and will
    execute on undirected graphs by converting each edge in the
    directed graph to two edges.

    See Also
    --------
    google_matrix
    :func:`~networkx.algorithms.bipartite.link_analysis.birank`

    Raises
    ------
    PowerIterationFailedConvergence
        If the algorithm fails to converge to the specified tolerance
        within the specified number of iterations of the power iteration
        method.

    References
    ----------
    .. [1] A. Langville and C. Meyer,
       "A survey of eigenvector methods of web information retrieval."
       http://citeseer.ist.psu.edu/713792.html
    .. [2] Page, Lawrence; Brin, Sergey; Motwani, Rajeev and Winograd, Terry,
       The PageRank citation ranking: Bringing order to the Web. 1999
       http://dbpubs.stanford.edu:8090/pub/showDoc.Fulltext?lang=en&doc=1999-66&format=pdf

    """
    alpha = _validate_alpha(alpha)
    return _pagerank_scipy(
        G, alpha, personalization, max_iter, tol, nstart, weight, dangling
    )


def _pagerank_python(
    G,
    alpha=0.85,
    personalization=None,
    max_iter=100,
    tol=1.0e-6,
    nstart=None,
    weight="weight",
    dangling=None,
):
    alpha = _validate_alpha(alpha)

    N = len(G)
    if N == 0:
        return {}

    nodelist = list(G)
    stochastic_adj = {}
    dangling_nodes = []
    has_nonfinite = False
    is_multigraph = G.is_multigraph()

    if weight is None:
        if is_multigraph:
            for n in nodelist:
                nbrs = G[n]
                if not nbrs:
                    stochastic_adj[n] = []
                    dangling_nodes.append(n)
                    continue
                edges = [(nbr, float(len(keydict))) for nbr, keydict in nbrs.items()]
                row_sum = sum(wt for _, wt in edges)
                if row_sum == 0.0:
                    stochastic_adj[n] = []
                    dangling_nodes.append(n)
                else:
                    stochastic_adj[n] = [(nbr, wt / row_sum) for nbr, wt in edges]
        else:
            for n in nodelist:
                nbrs = G[n]
                deg = len(nbrs)
                if deg == 0:
                    stochastic_adj[n] = []
                    dangling_nodes.append(n)
                else:
                    inv = 1.0 / deg
                    stochastic_adj[n] = [(nbr, inv) for nbr in nbrs]
    elif is_multigraph:
        for n in nodelist:
            row_edges = []
            for nbr, keydict in G[n].items():
                pair_sum = 0.0
                for data in keydict.values():
                    wt = data.get(weight, 1)
                    if wt is None:
                        raise TypeError("Edge weights must be numeric, not None")
                    fwt = float(wt)
                    if not math.isfinite(fwt):
                        has_nonfinite = True
                    pair_sum += fwt
                if not math.isfinite(pair_sum):
                    has_nonfinite = True
                elif pair_sum != 0.0:
                    row_edges.append((nbr, pair_sum))
            row_sum = sum(wt for _, wt in row_edges)
            if not math.isfinite(row_sum):
                has_nonfinite = True
            elif row_sum == 0.0:
                stochastic_adj[n] = []
                dangling_nodes.append(n)
            elif not has_nonfinite:
                norm_edges = []
                for nbr, pair_sum in row_edges:
                    nwt = pair_sum / row_sum
                    if not math.isfinite(nwt):
                        has_nonfinite = True
                        break
                    norm_edges.append((nbr, nwt))
                stochastic_adj[n] = norm_edges
    else:
        for n in nodelist:
            row_edges = []
            for nbr, data in G[n].items():
                wt = data.get(weight, 1)
                if wt is None:
                    raise TypeError("Edge weights must be numeric, not None")
                fwt = float(wt)
                if not math.isfinite(fwt):
                    has_nonfinite = True
                elif fwt != 0.0:
                    row_edges.append((nbr, fwt))
            row_sum = sum(wt for _, wt in row_edges)
            if not math.isfinite(row_sum):
                has_nonfinite = True
            elif row_sum == 0.0:
                stochastic_adj[n] = []
                dangling_nodes.append(n)
            elif not has_nonfinite:
                norm_edges = []
                for nbr, fwt in row_edges:
                    nwt = fwt / row_sum
                    if not math.isfinite(nwt):
                        has_nonfinite = True
                        break
                    norm_edges.append((nbr, nwt))
                stochastic_adj[n] = norm_edges

    if has_nonfinite:
        raise ValueError("Edge weights must be finite numbers")

    # Choose fixed starting vector if not given
    if nstart is None:
        x = dict.fromkeys(nodelist, 1.0 / N)
    else:
        # Normalized nstart vector
        x = _normalize_vector_py(nstart, nodelist, "nstart")

    if personalization is None:
        # Assign uniform personalization vector if not given
        p = dict.fromkeys(nodelist, 1.0 / N)
    else:
        p = _normalize_vector_py(personalization, nodelist, "personalization")

    if dangling is None:
        # Use personalization vector if dangling vector not specified
        dangling_weights = p
    else:
        dangling_weights = _normalize_vector_py(dangling, nodelist, "dangling")

    # power iteration: make up to max_iter iterations
    for _ in range(max_iter):
        xlast = x
        x = dict.fromkeys(xlast.keys(), 0.0)
        danglesum = alpha * sum(xlast[n] for n in dangling_nodes)
        for n in x:
            # this matrix multiply looks odd because it is
            # doing a left multiply x^T=xlast^T*W
            axn = alpha * xlast[n]
            for nbr, wt in stochastic_adj[n]:
                x[nbr] += axn * wt
            x[n] += danglesum * dangling_weights[n] + (1.0 - alpha) * p[n]
        # check convergence, l1 norm
        err = sum(abs(x[n] - xlast[n]) for n in x)
        if err < N * tol:
            return x
    raise nx.PowerIterationFailedConvergence(max_iter)


@nx._dispatchable(edge_attrs="weight")
def google_matrix(
    G, alpha=0.85, personalization=None, nodelist=None, weight="weight", dangling=None
):
    """Returns the Google matrix of the graph.

    Parameters
    ----------
    G : graph
      A NetworkX graph.  Undirected graphs will be converted to a directed
      graph with two directed edges for each undirected edge.

    alpha : float
      The damping factor.

    personalization : dict, optional
      The "personalization vector" consisting of a dictionary with a
      key some subset of graph nodes and personalization value each of those.
      At least one personalization value must be non-zero.
      If not specified, a nodes personalization value will be zero.
      By default, a uniform distribution is used.

    nodelist : list, optional
      The rows and columns are ordered according to the nodes in nodelist.
      If nodelist is None, then the ordering is produced by G.nodes().

    weight : key, optional
      Edge data key to use as weight.  If None weights are set to 1.

    dangling : dict, optional
      The outedges to be assigned to any "dangling" nodes, i.e., nodes without
      any outedges. The dict key is the node the outedge points to and the dict
      value is the weight of that outedge. By default, dangling nodes are given
      outedges according to the personalization vector (uniform if not
      specified) This must be selected to result in an irreducible transition
      matrix (see notes below). It may be common to have the dangling dict to
      be the same as the personalization dict.

    Returns
    -------
    A : 2D NumPy ndarray
       Google matrix of the graph

    Notes
    -----
    The array returned represents the transition matrix that describes the
    Markov chain used in PageRank. For PageRank to converge to a unique
    solution (i.e., a unique stationary distribution in a Markov chain), the
    transition matrix must be irreducible. In other words, it must be that
    there exists a path between every pair of nodes in the graph, or else there
    is the potential of "rank sinks."

    This implementation works with Multi(Di)Graphs. For multigraphs the
    weight between two nodes is set to be the sum of all edge weights
    between those nodes.

    See Also
    --------
    pagerank
    """
    import numpy as np

    alpha = _validate_alpha(alpha)

    if nodelist is None:
        nodelist = list(G)

    G_mat = G
    if weight is None and any(None in d for _, _, d in G.edges(data=True)):
        if G.is_multigraph():
            G_mat = nx.MultiDiGraph() if G.is_directed() else nx.MultiGraph()
        else:
            G_mat = nx.DiGraph() if G.is_directed() else nx.Graph()
        G_mat.add_nodes_from(G)
        G_mat.add_edges_from(G.edges())

    try:
        A = nx.to_numpy_array(
            G_mat,
            nodelist=nodelist,
            weight=weight,
            multigraph_weight=_sum_multigraph_weights,
        )
    except ArithmeticError as exc:
        from decimal import InvalidOperation

        if isinstance(exc, InvalidOperation):
            raise ValueError("Edge weights must be finite numbers") from exc
        raise
    N = len(nodelist)
    if N == 0:
        return A
    if not np.all(np.isfinite(A)):
        _raise_nonfinite_weight_error(G.subgraph(nodelist), weight)

    with np.errstate(over="ignore", invalid="ignore"):
        S = A.sum(axis=1)
    if not np.all(np.isfinite(S)):
        raise ValueError("Edge weights must sum to a finite number")

    # Personalization vector
    if personalization is None:
        p = np.repeat(1.0 / N, N)
    else:
        p = _normalize_vector_np(personalization, nodelist, "personalization")

    # Dangling nodes
    if dangling is None:
        dangling_weights = p
    else:
        # Convert the dangling dictionary into an array in nodelist order
        dangling_weights = _normalize_vector_np(dangling, nodelist, "dangling")
    dangling_nodes = np.where(S == 0)[0]

    # Assign dangling_weights to any dangling nodes (nodes with no out links)
    A[dangling_nodes] = dangling_weights
    S[dangling_nodes] = 1.0

    with np.errstate(over="ignore", invalid="ignore"):
        A /= S[:, np.newaxis]  # Normalize rows to sum to 1
    if not np.all(np.isfinite(A)):
        raise ValueError("Edge weights must normalize to finite numbers")

    with np.errstate(over="ignore", invalid="ignore"):
        M = alpha * A + (1 - alpha) * p
    if not np.all(np.isfinite(M)):
        raise ValueError("Google matrix entries must be finite numbers")
    return M


def _pagerank_numpy(
    G, alpha=0.85, personalization=None, weight="weight", dangling=None
):
    """Returns the PageRank of the nodes in the graph.

    PageRank computes a ranking of the nodes in the graph G based on
    the structure of the incoming links. It was originally designed as
    an algorithm to rank web pages.

    Parameters
    ----------
    G : graph
      A NetworkX graph.  Undirected graphs will be converted to a directed
      graph with two directed edges for each undirected edge.

    alpha : float, optional
      Damping parameter for PageRank, default=0.85.

    personalization : dict, optional
      The "personalization vector" consisting of a dictionary with a
      key some subset of graph nodes and personalization value each of those.
      At least one personalization value must be non-zero.
      If not specified, a nodes personalization value will be zero.
      By default, a uniform distribution is used.

    weight : key, optional
      Edge data key to use as weight.  If None weights are set to 1.

    dangling : dict, optional
      The outedges to be assigned to any "dangling" nodes, i.e., nodes without
      any outedges. The dict key is the node the outedge points to and the dict
      value is the weight of that outedge. By default, dangling nodes are given
      outedges according to the personalization vector (uniform if not
      specified) This must be selected to result in an irreducible transition
      matrix (see notes under google_matrix). It may be common to have the
      dangling dict to be the same as the personalization dict.

    Returns
    -------
    pagerank : dictionary
       Dictionary of nodes with PageRank as value.

    Examples
    --------
    >>> from networkx.algorithms.link_analysis.pagerank_alg import _pagerank_numpy
    >>> G = nx.DiGraph(nx.path_graph(4))
    >>> pr = _pagerank_numpy(G, alpha=0.9)

    Notes
    -----
    The eigenvector calculation uses NumPy's interface to the LAPACK
    eigenvalue solvers.  This will be the fastest and most accurate
    for small graphs.

    This implementation works with Multi(Di)Graphs. For multigraphs the
    weight between two nodes is set to be the sum of all edge weights
    between those nodes.

    See Also
    --------
    pagerank, google_matrix

    References
    ----------
    .. [1] A. Langville and C. Meyer,
       "A survey of eigenvector methods of web information retrieval."
       http://citeseer.ist.psu.edu/713792.html
    .. [2] Page, Lawrence; Brin, Sergey; Motwani, Rajeev and Winograd, Terry,
       The PageRank citation ranking: Bringing order to the Web. 1999
       http://dbpubs.stanford.edu:8090/pub/showDoc.Fulltext?lang=en&doc=1999-66&format=pdf
    """
    import numpy as np

    alpha = _validate_alpha(alpha)

    if len(G) == 0:
        return {}
    M = google_matrix(
        G, alpha, personalization=personalization, weight=weight, dangling=dangling
    )
    # use numpy LAPACK solver
    eigenvalues, eigenvectors = np.linalg.eig(M.T)
    ind = int(np.argmin(np.abs(eigenvalues - 1.0)))
    # eigenvector of eigenvalue closest to 1 is at ind, normalized
    largest = np.array(eigenvectors[:, ind]).flatten().real
    with np.errstate(over="ignore", invalid="ignore"):
        norm = largest.sum()
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("PageRank eigenvector cannot be normalized")
    with np.errstate(over="ignore", invalid="ignore"):
        res = largest / norm
    if not np.all(np.isfinite(res)):
        raise ValueError("PageRank eigenvector cannot be normalized")
    return dict(zip(G, map(float, res)))


def _pagerank_scipy(
    G,
    alpha=0.85,
    personalization=None,
    max_iter=100,
    tol=1.0e-6,
    nstart=None,
    weight="weight",
    dangling=None,
):
    """Returns the PageRank of the nodes in the graph.

    PageRank computes a ranking of the nodes in the graph G based on
    the structure of the incoming links. It was originally designed as
    an algorithm to rank web pages.

    Parameters
    ----------
    G : graph
      A NetworkX graph.  Undirected graphs will be converted to a directed
      graph with two directed edges for each undirected edge.

    alpha : float, optional
      Damping parameter for PageRank, default=0.85.

    personalization : dict, optional
      The "personalization vector" consisting of a dictionary with a
      key some subset of graph nodes and personalization value each of those.
      At least one personalization value must be non-zero.
      If not specified, a nodes personalization value will be zero.
      By default, a uniform distribution is used.

    max_iter : integer, optional
      Maximum number of iterations in power method eigenvalue solver.

    tol : float, optional
      Error tolerance used to check convergence in power method solver.
      The iteration will stop after a tolerance of ``len(G) * tol`` is reached.

    nstart : dictionary, optional
      Starting value of PageRank iteration for each node.

    weight : key, optional
      Edge data key to use as weight.  If None weights are set to 1.

    dangling : dict, optional
      The outedges to be assigned to any "dangling" nodes, i.e., nodes without
      any outedges. The dict key is the node the outedge points to and the dict
      value is the weight of that outedge. By default, dangling nodes are given
      outedges according to the personalization vector (uniform if not
      specified) This must be selected to result in an irreducible transition
      matrix (see notes under google_matrix). It may be common to have the
      dangling dict to be the same as the personalization dict.

    Returns
    -------
    pagerank : dictionary
       Dictionary of nodes with PageRank as value

    Examples
    --------
    >>> from networkx.algorithms.link_analysis.pagerank_alg import _pagerank_scipy
    >>> G = nx.DiGraph(nx.path_graph(4))
    >>> pr = _pagerank_scipy(G, alpha=0.9)

    Notes
    -----
    The eigenvector calculation uses power iteration with a SciPy
    sparse matrix representation.

    This implementation works with Multi(Di)Graphs. For multigraphs the
    weight between two nodes is set to be the sum of all edge weights
    between those nodes.

    See Also
    --------
    pagerank

    Raises
    ------
    PowerIterationFailedConvergence
        If the algorithm fails to converge to the specified tolerance
        within the specified number of iterations of the power iteration
        method.

    References
    ----------
    .. [1] A. Langville and C. Meyer,
       "A survey of eigenvector methods of web information retrieval."
       http://citeseer.ist.psu.edu/713792.html
    .. [2] Page, Lawrence; Brin, Sergey; Motwani, Rajeev and Winograd, Terry,
       The PageRank citation ranking: Bringing order to the Web. 1999
       http://dbpubs.stanford.edu:8090/pub/showDoc.Fulltext?lang=en&doc=1999-66&format=pdf
    """
    import numpy as np

    alpha = _validate_alpha(alpha)

    N = len(G)
    if N == 0:
        return {}

    nodelist = list(G)
    try:
        A = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight=weight, dtype=float)
    except ArithmeticError as exc:
        from decimal import InvalidOperation

        if isinstance(exc, InvalidOperation):
            raise ValueError("Edge weights must be finite numbers") from exc
        raise
    if not np.all(np.isfinite(A.data)):
        _raise_nonfinite_weight_error(G, weight)
    with np.errstate(over="ignore", invalid="ignore"):
        S = A.sum(axis=1)
    if not np.all(np.isfinite(S)):
        raise ValueError("Edge weights must sum to a finite number")
    dangling_nodes = S == 0
    row_sums = np.repeat(S, np.diff(A.indptr))
    dangling_entries = row_sums == 0
    with np.errstate(over="ignore", invalid="ignore"):
        A.data = np.where(
            dangling_entries, 0.0, A.data / np.where(dangling_entries, 1.0, row_sums)
        )
    if not np.all(np.isfinite(A.data)):
        raise ValueError("Edge weights must normalize to finite numbers")

    # initial vector
    if nstart is None:
        x = np.repeat(1.0 / N, N)
    else:
        x = _normalize_vector_np(nstart, nodelist, "nstart")

    # Personalization vector
    if personalization is None:
        p = np.repeat(1.0 / N, N)
    else:
        p = _normalize_vector_np(personalization, nodelist, "personalization")
    # Dangling nodes
    if dangling is None:
        dangling_weights = p
    else:
        # Convert the dangling dictionary into an array in nodelist order
        dangling_weights = _normalize_vector_np(dangling, nodelist, "dangling")

    # power iteration: make up to max_iter iterations
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(max_iter):
            xlast = x
            x = (
                alpha * (x @ A + np.sum(x[dangling_nodes]) * dangling_weights)
                + (1 - alpha) * p
            )
            if not np.all(np.isfinite(x)):
                raise nx.PowerIterationFailedConvergence(max_iter)
            # check convergence, l1 norm
            err = np.absolute(x - xlast).sum()
            if err < N * tol:
                return dict(zip(nodelist, map(float, x)))
    raise nx.PowerIterationFailedConvergence(max_iter)
