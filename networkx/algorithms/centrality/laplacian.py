"""
Laplacian centrality measures.
"""

import math

import networkx as nx

__all__ = ["laplacian_centrality"]


@nx._dispatchable(edge_attrs="weight")
def laplacian_centrality(
    G, normalized=True, nodelist=None, weight="weight", walk_type=None, alpha=0.95
):
    r"""Compute the Laplacian centrality for nodes in the graph `G`.

    The Laplacian Centrality of a node ``i`` is measured by the drop in the
    Laplacian Energy after deleting node ``i`` from the graph. The Laplacian Energy
    is the sum of the squared eigenvalues of a graph's Laplacian matrix.

    .. math::

        C_L(u_i,G) = \frac{(\Delta E)_i}{E_L (G)} = \frac{E_L (G)-E_L (G_i)}{E_L (G)}

        E_L (G) = \sum_{i=0}^n \lambda_i^2

    Where $E_L (G)$ is the Laplacian energy of graph `G`,
    E_L (G_i) is the Laplacian energy of graph `G` after deleting node ``i``
    and $\lambda_i$ are the eigenvalues of `G`'s Laplacian matrix.
    This formula shows the normalized value. Without normalization,
    the numerator on the right side is returned.

    Parameters
    ----------
    G : graph
        A networkx graph

    normalized : bool (default = True)
        If True the centrality score is scaled so the sum over all nodes is 1.
        If False the centrality score for each node is the drop in Laplacian
        energy when that node is removed.

    nodelist : list, optional (default = None)
        The rows and columns are ordered according to the nodes in nodelist.
        If nodelist is None, then the ordering is produced by G.nodes().

    weight : string or None, optional (default=`weight`)
        Optional parameter `weight` to compute the Laplacian matrix.
        The edge data key used to compute each value in the matrix.
        If None, then each edge has weight 1.

    walk_type : string or None, optional (default=None)
        Optional parameter `walk_type` used when calling
        :func:`directed_laplacian_matrix <networkx.directed_laplacian_matrix>`.
        One of ``"random"``, ``"lazy"``, or ``"pagerank"``. If ``walk_type=None``
        (the default), then a value is selected according to the properties of `G`:
        - ``walk_type="random"`` if `G` is strongly connected and aperiodic
        - ``walk_type="lazy"`` if `G` is strongly connected but not aperiodic
        - ``walk_type="pagerank"`` for all other cases.

    alpha : real (default = 0.95)
        Optional parameter `alpha` used when calling
        :func:`directed_laplacian_matrix <networkx.directed_laplacian_matrix>`.
        (1 - alpha) is the teleportation probability used with pagerank.

    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with Laplacian centrality as the value.

    Examples
    --------
    >>> G = nx.Graph()
    >>> edges = [(0, 1, 4), (0, 2, 2), (2, 1, 1), (1, 3, 2), (1, 4, 2), (4, 5, 1)]
    >>> G.add_weighted_edges_from(edges)
    >>> sorted((v, f"{c:0.2f}") for v, c in laplacian_centrality(G).items())
    [(0, '0.70'), (1, '0.90'), (2, '0.28'), (3, '0.22'), (4, '0.26'), (5, '0.04')]

    Notes
    -----
    The algorithm is implemented based on [1]_ with an extension to directed graphs
    using the ``directed_laplacian_matrix`` function.

    Raises
    ------
    NetworkXPointlessConcept
        If the graph `G` is the null graph.
    ZeroDivisionError
        If the graph `G` has no edges (is empty) and normalization is requested.

    References
    ----------
    .. [1] Qi, X., Fuller, E., Wu, Q., Wu, Y., and Zhang, C.-Q. (2012).
       Laplacian centrality: A new centrality measure for weighted networks.
       Information Sciences, 194:240-253.
       https://math.wvu.edu/~cqzhang/Publication-files/my-paper/INS-2012-Laplacian-W.pdf

    See Also
    --------
    :func:`~networkx.linalg.laplacianmatrix.directed_laplacian_matrix`
    :func:`~networkx.linalg.laplacianmatrix.laplacian_matrix`
    """
    import numpy as np

    if len(G) == 0:
        raise nx.NetworkXPointlessConcept("null graph has no centrality defined")

    if nodelist is not None:
        nodeset = set(G.nbunch_iter(nodelist))
        if len(nodeset) != len(nodelist):
            raise nx.NetworkXError("nodelist has duplicate nodes or nodes not in G")
        nodes = list(nodelist) + [n for n in G if n not in nodeset]
    else:
        nodelist = nodes = list(G)

    row_max = {}
    needs_directed_float_copy = False
    if weight is not None:
        is_directed = G.is_directed()
        for u, _, w in G.edges(data=weight, default=1):
            if w is None:
                raise nx.NetworkXError("Edge weights must be finite numbers.")
            try:
                is_finite = math.isfinite(w)
            except (TypeError, ValueError, OverflowError) as err:
                raise nx.NetworkXError("Edge weights must be finite numbers.") from err
            if not is_finite:
                raise nx.NetworkXError("Edge weights must be finite numbers.")
            if is_directed:
                fw = abs(float(w))
                if fw > row_max.get(u, 0.0):
                    row_max[u] = fw
                if type(w) not in (int, float):
                    needs_directed_float_copy = True

    if G.number_of_edges() == 0:
        if normalized:
            raise ZeroDivisionError("graph with no edges has zero full energy")
        return dict.fromkeys(nodelist, 0.0)

    G_mat = G
    if (
        not (G.is_directed() and G.is_multigraph())
        and weight is None
        and any(None in d for _, _, d in G.edges(data=True))
    ):
        if G.is_multigraph():
            G_mat = nx.MultiGraph()
        else:
            G_mat = nx.DiGraph() if G.is_directed() else nx.Graph()
        G_mat.add_nodes_from(G)
        G_mat.add_edges_from(G.edges())

    if G.is_directed():
        row_shifts = {
            u: -math.frexp(m)[1]
            for u, m in row_max.items()
            if m > 1e150 or (0 < m < 1e-150)
        }
        if G.is_multigraph():
            directed_graph = nx.DiGraph()
            directed_graph.add_nodes_from(nodes)
            for u, nbrs in G._adj.items():
                shift = row_shifts.get(u)
                for v, keydict in nbrs.items():
                    if weight is None:
                        total_w = float(len(keydict))
                    elif shift is not None:
                        total_w = sum(
                            math.ldexp(float(d.get(weight, 1)), shift)
                            for d in keydict.values()
                        )
                    else:
                        total_w = sum(float(d.get(weight, 1)) for d in keydict.values())
                    if not math.isfinite(total_w):
                        raise nx.NetworkXError("Edge weights must be finite numbers.")
                    if total_w != 0.0:
                        directed_graph.add_edge(u, v, weight=total_w)
            lap_matrix = nx.directed_laplacian_matrix(
                directed_graph, nodes, "weight", walk_type, alpha
            )
        elif weight is not None and (needs_directed_float_copy or row_shifts):
            directed_graph = nx.DiGraph()
            directed_graph.add_nodes_from(nodes)
            directed_graph.add_weighted_edges_from(
                (
                    (
                        u,
                        v,
                        math.ldexp(float(w), row_shifts[u])
                        if u in row_shifts
                        else float(w),
                    )
                    for u, v, w in G.edges(data=weight, default=1)
                ),
                weight=weight,
            )
            lap_matrix = nx.directed_laplacian_matrix(
                directed_graph, nodes, weight, walk_type, alpha
            )
        else:
            lap_matrix = nx.directed_laplacian_matrix(
                G_mat, nodes, weight, walk_type, alpha
            )
    else:
        try:
            A = nx.to_numpy_array(
                G_mat,
                nodelist=nodes,
                weight=weight,
                dtype=float,
                multigraph_weight=lambda ws: sum(map(float, ws)),
            )
        except (TypeError, ValueError, OverflowError) as err:
            raise nx.NetworkXError("Edge weights must be finite numbers.") from err
        if not np.all(np.isfinite(A)):
            raise nx.NetworkXError("Edge weights must be finite numbers.")
        np.fill_diagonal(A, 0.0)
        if normalized:
            max_abs = float(np.max(np.abs(A)))
            if max_abs > 1e150 or (0 < max_abs < 1e-150):
                A = np.ldexp(A, -math.frexp(max_abs)[1])
        with np.errstate(over="ignore", invalid="ignore"):
            diag = A.sum(axis=1)
        lap_matrix = -A
        np.fill_diagonal(lap_matrix, diag)

    lap_matrix = np.asarray(lap_matrix, dtype=float)
    if not np.all(np.isfinite(lap_matrix)):
        raise nx.NetworkXError("Laplacian matrix contains non-finite values.")
    if normalized:
        max_abs = float(np.max(np.abs(lap_matrix)))
        if max_abs > 1e150 or (0 < max_abs < 1e-150):
            lap_matrix = np.ldexp(lap_matrix, -math.frexp(max_abs)[1])
    with np.errstate(over="ignore", invalid="ignore"):
        full_energy = float(np.sum(lap_matrix**2))
    if not math.isfinite(full_energy):
        raise nx.NetworkXError("Laplacian energy overflowed floating-point limits.")
    if full_energy == 0:
        if normalized:
            raise ZeroDivisionError("graph has zero full Laplacian energy")
        return dict.fromkeys(nodelist, 0.0)

    # calculate laplacian centrality
    laplace_centralities_dict = {}
    for i, node in enumerate(nodelist):
        # remove row and col i from lap_matrix
        all_but_i = list(np.arange(lap_matrix.shape[0]))
        all_but_i.remove(i)
        A_2 = lap_matrix[all_but_i, :][:, all_but_i]

        # Adjust diagonal for removed row
        with np.errstate(over="ignore", invalid="ignore"):
            if G.is_directed():
                new_diag = lap_matrix.diagonal() - np.abs(lap_matrix[:, i])
            else:
                new_diag = lap_matrix.diagonal() + lap_matrix[:, i]
        np.fill_diagonal(A_2, new_diag[all_but_i])

        if len(all_but_i) > 0:  # catches degenerate case of single node
            with np.errstate(over="ignore", invalid="ignore"):
                new_energy = float(np.sum(A_2**2))
            if not math.isfinite(new_energy):
                raise nx.NetworkXError(
                    "Laplacian energy overflowed floating-point limits."
                )
        else:
            new_energy = 0.0

        lapl_cent = full_energy - new_energy
        if normalized:
            lapl_cent = lapl_cent / full_energy

        laplace_centralities_dict[node] = float(lapl_cent)

    return laplace_centralities_dict
