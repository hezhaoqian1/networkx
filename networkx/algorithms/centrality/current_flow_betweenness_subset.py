"""Current-flow betweenness centrality measures for subsets of nodes."""

import networkx as nx
from networkx.algorithms.centrality.flow_matrix import _edge_weight, flow_matrix_row
from networkx.utils import not_implemented_for, reverse_cuthill_mckee_ordering

__all__ = [
    "current_flow_betweenness_centrality_subset",
    "edge_current_flow_betweenness_centrality_subset",
]


def _check_weighted_connected(G, weight):
    """Raise NetworkXError if nonzero-conductance edges do not connect G."""
    if weight is None or G.number_of_nodes() < 2:
        return
    is_multigraph = G.is_multigraph()
    start = next(iter(G))
    visited = {start}
    stack = [start]
    adj = G._adj
    while stack:
        u = stack.pop()
        for v, ed in adj[u].items():
            if v != u and v not in visited:
                if _edge_weight(ed, weight, is_multigraph) != 0:
                    visited.add(v)
                    stack.append(v)
    if len(visited) != G.number_of_nodes():
        raise nx.NetworkXError("Graph not connected.")


@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def current_flow_betweenness_centrality_subset(
    G, sources, targets, normalized=True, weight=None, dtype=float, solver="lu"
):
    r"""Compute current-flow betweenness centrality for subsets of nodes.

    Current-flow betweenness centrality uses an electrical current
    model for information spreading in contrast to betweenness
    centrality which uses shortest paths.

    Current-flow betweenness centrality is also known as
    random-walk betweenness centrality [2]_.

    Parameters
    ----------
    G : graph
      A NetworkX graph

    sources : list of nodes
      Nodes to use as sources for current

    targets : list of nodes
      Nodes to use as sinks for current

    normalized : bool, optional (default=True)
      If True the betweenness values are normalized by b=b/(n-1)(n-2) where
      n is the number of nodes in G.

    weight : string or None, optional (default=None)
      Key for edge data used as the edge weight.
      If None, then use 1 as each edge weight.
      The weight reflects the capacity or the strength of the
      edge.

    dtype : data type (float)
      Default data type for internal matrices.
      Set to np.float32 for lower memory consumption.

    solver : string (default='lu')
       Type of linear solver to use for computing the flow matrix.
       Options are "full" (uses most memory), "lu" (recommended), and
       "cg" (uses least memory).

    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with betweenness centrality as the value.

    See Also
    --------
    approximate_current_flow_betweenness_centrality
    betweenness_centrality
    edge_betweenness_centrality
    edge_current_flow_betweenness_centrality

    Notes
    -----
    Current-flow betweenness can be computed in $O(I(n-1)+mn \log n)$
    time [1]_, where $I(n-1)$ is the time needed to compute the
    inverse Laplacian.  For a full matrix this is $O(n^3)$ but using
    sparse methods you can achieve $O(nm{\sqrt k})$ where $k$ is the
    Laplacian matrix condition number.

    The space required is $O(nw)$ where $w$ is the width of the sparse
    Laplacian matrix.  Worse case is $w=n$ for $O(n^2)$.

    If the edges have a 'weight' attribute they will be used as
    weights in this algorithm.  Unspecified weights are set to 1.

    References
    ----------
    .. [1] Centrality Measures Based on Current Flow.
       Ulrik Brandes and Daniel Fleischer,
       Proc. 22nd Symp. Theoretical Aspects of Computer Science (STACS '05).
       LNCS 3404, pp. 533-544. Springer-Verlag, 2005.
       https://doi.org/10.1007/978-3-540-31856-9_44

    .. [2] A measure of betweenness centrality based on random walks,
       M. E. J. Newman, Social Networks 27, 39-54 (2005).
    """
    if not nx.is_connected(G):
        raise nx.NetworkXError("Graph not connected.")
    _check_weighted_connected(G, weight)
    sources = list(sources)
    targets = list(targets)
    for s in sources:
        if s not in G:
            raise KeyError(s)
    for t in targets:
        if t not in G:
            raise KeyError(t)
    sources = list(dict.fromkeys(sources))
    targets = list(dict.fromkeys(targets))
    N = G.number_of_nodes()
    if N < 3:
        return dict.fromkeys(G, 0.0)
    ordering = list(reverse_cuthill_mckee_ordering(G))
    # make a copy with integer labels according to rcm ordering
    # this could be done without a copy if we really wanted to
    mapping = dict(zip(ordering, range(N)))
    H = nx.relabel_nodes(G, mapping)
    H.remove_edges_from(list(nx.selfloop_edges(H)))
    betweenness = dict.fromkeys(H, 0.0)  # b[n]=0 for n in H
    source_idx = [mapping[s] for s in sources]
    target_idx = [mapping[t] for t in targets]
    for row, (s, t) in flow_matrix_row(H, weight=weight, dtype=dtype, solver=solver):
        for i in source_idx:
            ri = row.item(i)
            for j in target_idx:
                if i == j:
                    continue
                flow = 0.5 * abs(ri - row.item(j))
                if s != i and s != j:
                    betweenness[s] += flow
                if t != i and t != j:
                    betweenness[t] += flow
    if normalized:
        nb = (N - 1.0) * (N - 2.0)  # normalization factor
    else:
        nb = 2.0
    return {ordering[node]: value / nb for node, value in betweenness.items()}


@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def edge_current_flow_betweenness_centrality_subset(
    G, sources, targets, normalized=True, weight=None, dtype=float, solver="lu"
):
    r"""Compute current-flow betweenness centrality for edges using subsets
    of nodes.

    Current-flow betweenness centrality uses an electrical current
    model for information spreading in contrast to betweenness
    centrality which uses shortest paths.

    Current-flow betweenness centrality is also known as
    random-walk betweenness centrality [2]_.

    Parameters
    ----------
    G : graph
      A NetworkX graph

    sources : list of nodes
      Nodes to use as sources for current

    targets : list of nodes
      Nodes to use as sinks for current

    normalized : bool, optional (default=True)
      If True the betweenness values are normalized by b=b/(n-1)(n-2) where
      n is the number of nodes in G (for ``n == 2``, normalization factor is 1).

    weight : string or None, optional (default=None)
      Key for edge data used as the edge weight.
      If None, then use 1 as each edge weight.
      The weight reflects the capacity or the strength of the
      edge.

    dtype : data type (float)
      Default data type for internal matrices.
      Set to np.float32 for lower memory consumption.

    solver : string (default='lu')
       Type of linear solver to use for computing the flow matrix.
       Options are "full" (uses most memory), "lu" (recommended), and
       "cg" (uses least memory).

    Returns
    -------
    nodes : dict
       Dictionary of edge tuples with betweenness centrality as the value.

    See Also
    --------
    betweenness_centrality
    edge_betweenness_centrality
    current_flow_betweenness_centrality

    Notes
    -----
    Current-flow betweenness can be computed in $O(I(n-1)+mn \log n)$
    time [1]_, where $I(n-1)$ is the time needed to compute the
    inverse Laplacian.  For a full matrix this is $O(n^3)$ but using
    sparse methods you can achieve $O(nm{\sqrt k})$ where $k$ is the
    Laplacian matrix condition number.

    The space required is $O(nw)$ where $w$ is the width of the sparse
    Laplacian matrix.  Worse case is $w=n$ for $O(n^2)$.

    If the edges have a 'weight' attribute they will be used as
    weights in this algorithm.  Unspecified weights are set to 1.

    References
    ----------
    .. [1] Centrality Measures Based on Current Flow.
       Ulrik Brandes and Daniel Fleischer,
       Proc. 22nd Symp. Theoretical Aspects of Computer Science (STACS '05).
       LNCS 3404, pp. 533-544. Springer-Verlag, 2005.
       https://doi.org/10.1007/978-3-540-31856-9_44

    .. [2] A measure of betweenness centrality based on random walks,
       M. E. J. Newman, Social Networks 27, 39-54 (2005).
    """
    if not nx.is_connected(G):
        raise nx.NetworkXError("Graph not connected.")
    _check_weighted_connected(G, weight)
    sources = list(sources)
    targets = list(targets)
    for s in sources:
        if s not in G:
            raise KeyError(s)
    for t in targets:
        if t not in G:
            raise KeyError(t)
    sources = list(dict.fromkeys(sources))
    targets = list(dict.fromkeys(targets))
    N = G.number_of_nodes()
    if N == 1:
        return {(u, v): 0.0 for u, v in G.edges()}
    ordering = list(reverse_cuthill_mckee_ordering(G))
    # make a copy with integer labels according to rcm ordering
    # this could be done without a copy if we really wanted to
    mapping = dict(zip(ordering, range(N)))
    H = nx.relabel_nodes(G, mapping)
    edges = (tuple(sorted((u, v))) for u, v in H.edges())
    betweenness = dict.fromkeys(edges, 0.0)
    H.remove_edges_from(list(nx.selfloop_edges(H)))
    source_idx = [mapping[s] for s in sources]
    target_idx = [mapping[t] for t in targets]
    if normalized:
        nb = (N - 1.0) * (N - 2.0) if N > 2 else 1.0  # normalization factor
    else:
        nb = 2.0
    for row, e in flow_matrix_row(H, weight=weight, dtype=dtype, solver=solver):
        for i in source_idx:
            ri = row.item(i)
            for j in target_idx:
                if i == j:
                    continue
                betweenness[e] += 0.5 * abs(ri - row.item(j))
        betweenness[e] /= nb
    return {(ordering[s], ordering[t]): value for (s, t), value in betweenness.items()}
