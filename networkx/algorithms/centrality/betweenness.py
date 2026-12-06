"""Betweenness centrality measures."""

import math
from heapq import heappop, heappush

import networkx as nx
from networkx.algorithms.shortest_paths.weighted import (
    _unwrap_check_cost,
    _weight_function,
)
from networkx.utils import py_random_state
from networkx.utils.decorators import not_implemented_for

__all__ = ["betweenness_centrality", "edge_betweenness_centrality"]

# Above this threshold, `(1 + delta[w]) / sigma[w]` approaches IEEE-754
# subnormal/overflow bounds; compute `(sigma[v] / sigma[w]) * (1 + delta[w])`.
_SIGMA_FLOAT_LIMIT = 10**300


@py_random_state("seed")
@nx._dispatchable(edge_attrs="weight")
def betweenness_centrality(
    G, k=None, normalized=True, weight=None, endpoints=False, seed=None
):
    r"""Compute the shortest-path betweenness centrality for nodes.

    Betweenness centrality of a node $v$ is the sum of the
    fraction of all-pairs shortest paths that pass through $v$.

    .. math::

       c_B(v) = \frac{1}{P} \sum_{s, t \in V} \frac{\sigma(s, t | v)}{\sigma(s, t)}

    where $V$ is the set of nodes, $\sigma(s, t)$ is the number of
    shortest $(s, t)$-paths, and $\sigma(s, t | v)$ is the number of
    those paths passing through some node $v$ other than $s$ and $t$.
    If $s = t$, $\sigma(s, t) = 1$, and if $v \in \{s, t\}$,
    $\sigma(s, t | v) = 0$ (when `endpoints` takes its default value of
    `False`) [2]_.
    $P$ is a normalization factor representing the number of pairs of nodes
    that have counted shortest paths. Its value depends on the values of `normalized`
    and `endpoints`, and on whether the graph is directed (see Notes). It can
    be set to ``1`` with ``normalized=False``.

    Parameters
    ----------
    G : graph
        A NetworkX graph.

    k : int, optional (default=None)
        If `k` is not `None`, use `k` sampled nodes as sources for the considered paths.
        The resulting sampled counts are then inflated to approximate betweenness.
        Higher values of `k` give better approximation. Must have ``k <= len(G)``.

    normalized : bool, optional (default=True)
        If `True`, the betweenness values are rescaled by dividing by the number of
        possible $(s, t)$-pairs in the graph.

    weight : None or string, optional (default=None)
        If `None`, all edge weights are 1.
        Otherwise holds the name of the edge attribute used as weight.
        Weights are used to calculate weighted shortest paths, so they are
        interpreted as distances.

    endpoints : bool, optional (default=False)
        If `True`, include the endpoints $s$ and $t$ in the shortest path counts.
        This is taken into account when rescaling the values.

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.
        Note that this is only used if ``k is not None``.

    Returns
    -------
    nodes : dict
        Dictionary of nodes with betweenness centrality as the value.

    See Also
    --------
    betweenness_centrality_subset
    edge_betweenness_centrality
    load_centrality

    Notes
    -----
    The algorithm is from Ulrik Brandes [1]_.
    See [4]_ for the original first published version and [2]_ for details on
    algorithms for variations and related metrics.

    For approximate betweenness calculations, set `k` to the number of sampled
    nodes ("pivots") used as sources to estimate the betweenness values.
    The formula then sums over $s$ is in these pivots, instead of over all nodes.
    The resulting sum is then inflated to approximate the full sum.
    For a discussion of how to choose `k` for efficiency, see [3]_.

    For weighted graphs the edge weights must be greater than zero.
    Zero edge weights can produce an infinite number of equal length
    paths between pairs of nodes.

    Directed graphs and undirected graphs count paths differently.
    In directed graphs, each pair of source-target nodes is considered separately
    in each direction, as the shortest paths can differ by direction.
    However, in undirected graphs, each pair of nodes is considered only once,
    as the shortest paths are symmetric.
    This means the normalization factor to divide by is $N(N-1)$ for directed graphs
    and $N(N-1)/2$ for undirected graphs, where $N = n$ (the number of nodes)
    if endpoints are included and $N = n-1$ otherwise.

    This algorithm is not guaranteed to be correct if edge weights
    are floating point numbers. As a workaround you can use integer
    numbers by multiplying the relevant edge attributes by a convenient
    constant factor (e.g. 100) and converting to integers.

    References
    ----------
    .. [1] Ulrik Brandes:
       A Faster Algorithm for Betweenness Centrality.
       Journal of Mathematical Sociology 25(2):163--177, 2001.
       https://doi.org/10.1080/0022250X.2001.9990249
    .. [2] Ulrik Brandes:
       On Variants of Shortest-Path Betweenness
       Centrality and their Generic Computation.
       Social Networks 30(2):136--145, 2008.
       https://doi.org/10.1016/j.socnet.2007.11.001
    .. [3] Ulrik Brandes and Christian Pich:
       Centrality Estimation in Large Networks.
       International Journal of Bifurcation and Chaos 17(7):2303--2318, 2007.
       https://dx.doi.org/10.1142/S0218127407018403
    .. [4] Linton C. Freeman:
       A set of measures of centrality based on betweenness.
       Sociometry 40: 35--41, 1977
       https://doi.org/10.2307/3033543

    Examples
    --------
    Consider an undirected 3-path. Each pair of nodes has exactly one shortest
    path between them. Since the graph is undirected, only ordered pairs are counted.
    Of these (and when `endpoints` is `False`), none of the shortest paths pass
    through 0 and 2, and only the shortest path between 0 and 2 passes through 1.
    As such, the counts should be ``{0: 0, 1: 1, 2: 0}``.

    >>> G = nx.path_graph(3)
    >>> nx.betweenness_centrality(G, normalized=False, endpoints=False)
    {0: 0.0, 1: 1.0, 2: 0.0}

    If `endpoints` is `True`, we also need to count endpoints as being on the path:
    $\sigma(s, t | s) = \sigma(s, t | t) = \sigma(s, t)$.
    In our example, 0 is then part of two shortest paths (0 to 1 and 0 to 2);
    similarly, 2 is part of two shortest paths (0 to 2 and 1 to 2).
    1 is part of all three shortest paths. This makes the new raw
    counts ``{0: 2, 1: 3, 2: 2}``.

    >>> nx.betweenness_centrality(G, normalized=False, endpoints=True)
    {0: 2.0, 1: 3.0, 2: 2.0}

    With normalization, the values are divided by the number of ordered $(s, t)$-pairs.
    If we are not counting endpoints, there are $n - 1$ possible choices for $s$
    (all except the node we are computing betweenness centrality for), which in turn
    leaves $n - 2$ possible choices for $t$ as $s \ne t$.
    The total number of ordered pairs when `endpoints` is `False` is $(n - 1)(n - 2)/2 = 1$.
    If `endpoints` is `True`, there are $n(n - 1)/2 = 3$ ordered $(s, t)$-pairs to divide by.

    >>> nx.betweenness_centrality(G, normalized=True, endpoints=False)
    {0: 0.0, 1: 1.0, 2: 0.0}
    >>> nx.betweenness_centrality(G, normalized=True, endpoints=True)
    {0: 0.6666666666666666, 1: 1.0, 2: 0.6666666666666666}

    If the graph is directed instead, we now need to consider $(s, t)$-pairs
    in both directions. Our example becomes a directed 3-path.
    Without counting endpoints, we only have one path through 1 (0 to 2).
    This means the raw counts are ``{0: 0, 1: 1, 2: 0}``.

    >>> DG = nx.path_graph(3, create_using=nx.DiGraph)
    >>> nx.betweenness_centrality(DG, normalized=False, endpoints=False)
    {0: 0.0, 1: 1.0, 2: 0.0}

    If we do include endpoints, the raw counts are ``{0: 2, 1: 3, 2: 2}``.

    >>> nx.betweenness_centrality(DG, normalized=False, endpoints=True)
    {0: 2.0, 1: 3.0, 2: 2.0}

    If we want to normalize directed betweenness centrality, the raw counts
    are normalized by the number of $(s, t)$-pairs. There are $n(n - 1)$
    possible paths with endpoints and $(n - 1)(n - 2)$ without endpoints.
    In our example, that's 6 with endpoints and 2 without endpoints.

    >>> nx.betweenness_centrality(DG, normalized=True, endpoints=True)
    {0: 0.3333333333333333, 1: 0.5, 2: 0.3333333333333333}
    >>> nx.betweenness_centrality(DG, normalized=True, endpoints=False)
    {0: 0.0, 1: 0.5, 2: 0.0}

    Computing the full betweenness centrality can be costly.
    This function can also be used to compute approximate betweenness centrality
    by setting `k`. This only determines the number of source nodes to sample;
    all nodes are targets.

    For simplicity, we only consider the case where endpoints are included in the counts.
    Since the partial sums only include `k` terms, instead of ``n``,
    we multiply them by ``n / k``, to approximate the full sum.
    As the sets of sources and targets are not the same anymore,
    paths have to be counted in a directed way. We thus count each as half a path.
    This ensures that the results approximate the standard betweenness for ``k == n``.

    For instance, in the undirected 3-path graph case, setting ``k = 2`` (with ``seed=42``)
    selects nodes 0 and 2 as sources.
    This means only shortest paths starting at these nodes are considered.
    The raw counts with endpoints are ``{0: 3, 1: 4, 2: 3}``. Accounting for the partial sum
    and applying the undirectedness half-path correction, we get

    >>> nx.betweenness_centrality(G, k=2, normalized=False, endpoints=True, seed=42)
    {0: 2.25, 1: 3.0, 2: 2.25}

    When normalizing, we instead want to divide by the total number of $(s, t)$-pairs.
    This is $k(n - 1)$ with endpoints.

    >>> nx.betweenness_centrality(G, k=2, normalized=True, endpoints=True, seed=42)
    {0: 0.75, 1: 1.0, 2: 0.75}
    """
    nodes_list = list(G)
    n = len(nodes_list)
    if k == n:
        # This is done for performance; the result is the same regardless.
        k = None
    if k is None:
        nodes = nodes_list
    else:
        nodes = seed.sample(nodes_list, k)

    if not callable(weight) and len(nodes) > 1:
        node_to_idx = {u: i for i, u in enumerate(nodes_list)}
        source_indices = range(n) if k is None else [node_to_idx[s] for s in nodes]
        if weight is None:
            betweenness = _betweenness_unweighted_flat(
                G, nodes_list, node_to_idx, source_indices, endpoints
            )
        else:
            betweenness = _betweenness_weighted_flat(
                G, nodes_list, node_to_idx, source_indices, weight, endpoints
            )
    else:
        betweenness = dict.fromkeys(nodes_list, 0.0)  # b[v]=0 for v in G
        for s in nodes:
            # single source shortest paths
            if weight is None:  # use BFS
                S, P, sigma, _ = _single_source_shortest_path_basic(G, s)
            else:  # use Dijkstra's algorithm
                S, P, sigma, _ = _single_source_dijkstra_path_basic(G, s, weight)
            # accumulation
            if endpoints:
                betweenness, _ = _accumulate_endpoints(betweenness, S, P, sigma, s)
            else:
                betweenness, _ = _accumulate_basic(betweenness, S, P, sigma, s)
    # rescaling
    betweenness = _rescale(
        betweenness,
        n,
        normalized=normalized,
        directed=G.is_directed(),
        endpoints=endpoints,
        sampled_nodes=None if k is None else nodes,
    )
    return betweenness


@py_random_state("seed")
@nx._dispatchable(edge_attrs="weight")
def edge_betweenness_centrality(G, k=None, normalized=True, weight=None, seed=None):
    r"""Compute betweenness centrality for edges.

    Betweenness centrality of an edge $e$ is the sum of the
    fraction of all-pairs shortest paths that pass through $e$.

    .. math::

       c_B(e) = \frac{1}{P} \sum_{s, t \in V} \frac{\sigma(s, t | e)}{\sigma(s, t)}

    where $V$ is the set of nodes, $\sigma(s, t)$ is the number of
    shortest $(s, t)$-paths, and $\sigma(s, t | e)$ is the number of
    those paths passing through edge $e$ [1]_.
    $P$ is a normalization factor representing the number of pairs of nodes
    that have counted shortest paths. Its value depends on the values of `normalized`
    and `endpoints`, and on whether the graph is directed (see Notes). It can
    be set to ``1`` with ``normalized=False``.

    Parameters
    ----------
    G : graph
        A NetworkX graph.

    k : int, optional (default=None)
        If `k` is not `None`, use `k` sampled nodes as sources for the considered paths.
        The resulting sampled counts are then inflated to approximate betweenness.
        Higher values of `k` give better approximation. Must have ``k <= len(G)``.

    normalized : bool, optional (default=True)
        If `True`, the betweenness values are rescaled by dividing by the number of
        possible $(s, t)$-pairs in the graph.

    weight : None or string, optional (default=None)
        If `None`, all edge weights are 1.
        Otherwise holds the name of the edge attribute used as weight.
        Weights are used to calculate weighted shortest paths, so they are
        interpreted as distances.

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.
        Note that this is only used if ``k is not None``.

    Returns
    -------
    edges : dict
        Dictionary of edges with betweenness centrality as the value.

    See Also
    --------
    betweenness_centrality
    edge_betweenness_centrality_subset
    edge_load_centrality

    Notes
    -----
    The algorithm is from Ulrik Brandes [1]_.

    For weighted graphs the edge weights must be greater than zero.
    Zero edge weights can produce an infinite number of equal length
    paths between pairs of nodes.

    References
    ----------
    .. [1] Ulrik Brandes: On Variants of Shortest-Path Betweenness
       Centrality and their Generic Computation.
       Social Networks 30(2):136--145, 2008.
       https://doi.org/10.1016/j.socnet.2007.11.001

    Examples
    --------
    Consider an undirected 3-path. Each pair of nodes has exactly one shortest
    path between them. Since the graph is undirected, only ordered pairs are counted.
    Each edge has two shortest paths passing through it.
    As such, the raw counts should be ``{(0, 1): 2, (1, 2): 2}``.

    >>> G = nx.path_graph(3)
    >>> nx.edge_betweenness_centrality(G, normalized=False)
    {(0, 1): 2.0, (1, 2): 2.0}

    With normalization, the values are divided by the number of ordered $(s, t)$-pairs,
    which is $n(n-1)/2$. For the 3-path, this is $3(3-1)/2 = 3$.

    >>> nx.edge_betweenness_centrality(G, normalized=True)
    {(0, 1): 0.6666666666666666, (1, 2): 0.6666666666666666}

    For a directed graph, all $(s, t)$-pairs are considered. The normalization factor
    is $n(n-1)$ to reflect this.

    >>> DG = nx.path_graph(3, create_using=nx.DiGraph)
    >>> nx.edge_betweenness_centrality(DG, normalized=False)
    {(0, 1): 2.0, (1, 2): 2.0}
    >>> nx.edge_betweenness_centrality(DG, normalized=True)
    {(0, 1): 0.3333333333333333, (1, 2): 0.3333333333333333}

    Computing the full edge betweenness centrality can be costly.
    This function can also be used to compute approximate edge betweenness centrality
    by setting `k`. This determines the number of source nodes to sample.

    Since the partial sums only include `k` terms, instead of ``n``,
    we multiply them by ``n / k``, to approximate the full sum.
    As the sets of sources and targets are not the same anymore,
    paths have to be counted in a directed way. We thus count each as half a path.
    This ensures that the results approximate the standard betweenness for ``k == n``.

    For instance, in the undirected 3-path graph case, setting ``k = 2`` (with ``seed=42``)
    selects nodes 0 and 2 as sources.
    This means only shortest paths starting at these nodes are considered.
    The raw counts are ``{(0, 1): 3, (1, 2): 3}``. Accounting for the partial sum
    and applying the undirectedness half-path correction, we get

    >>> nx.edge_betweenness_centrality(G, k=2, normalized=False, seed=42)
    {(0, 1): 2.25, (1, 2): 2.25}

    When normalizing, we instead want to divide by the total number of $(s, t)$-pairs.
    This is $k(n-1)$, which is $4$ in our case.

    >>> nx.edge_betweenness_centrality(G, k=2, normalized=True, seed=42)
    {(0, 1): 0.75, (1, 2): 0.75}
    """
    nodes_list = list(G)
    n = len(nodes_list)
    if k is None:
        nodes = nodes_list
    else:
        nodes = seed.sample(nodes_list, k)

    use_flat = not callable(weight) and len(nodes) > 2
    if use_flat:
        node_to_idx = {u: i for i, u in enumerate(nodes_list)}
        # Fall back if any edge tuple collides with a node label (legacy dict key behavior).
        if not _has_node_edge_collision(G, nodes_list, node_to_idx):
            edges, edge_map = _build_edge_index(G, nodes_list, node_to_idx)
            if not edges:
                betweenness = {}
            else:
                source_indices = (
                    range(n) if k is None else [node_to_idx[s] for s in nodes]
                )
                if weight is None:
                    betweenness = _edge_betweenness_unweighted_flat(
                        G, nodes_list, node_to_idx, source_indices, edges, edge_map
                    )
                else:
                    betweenness = _edge_betweenness_weighted_flat(
                        G,
                        nodes_list,
                        node_to_idx,
                        source_indices,
                        weight,
                        edges,
                        edge_map,
                    )
        else:
            use_flat = False

    if not use_flat:
        betweenness = dict.fromkeys(nodes_list, 0.0)  # b[v]=0 for v in G
        # b[e]=0 for e in G.edges()
        betweenness.update(dict.fromkeys(G.edges(), 0.0))
        for s in nodes:
            # single source shortest paths
            if weight is None:  # use BFS
                S, P, sigma, _ = _single_source_shortest_path_basic(G, s)
            else:  # use Dijkstra's algorithm
                S, P, sigma, _ = _single_source_dijkstra_path_basic(G, s, weight)
            # accumulation
            betweenness = _accumulate_edges(betweenness, S, P, sigma, s)
        for node in nodes_list:  # remove nodes to only return edges
            del betweenness[node]

    # rescaling
    betweenness = _rescale(
        betweenness,
        n,
        normalized=normalized,
        directed=G.is_directed(),
        sampled_nodes=None if k is None else nodes,
    )
    if G.is_multigraph():
        betweenness = _add_edge_keys(G, betweenness, weight=weight)
    return betweenness


# helpers for betweenness centrality


def _build_weighted_adj_row(G_adj_v, node_to_idx, weight, is_multigraph):
    row = []
    row_append = row.append
    if is_multigraph:
        for w, d in G_adj_v.items():
            best = None
            has_best = False
            for attr in d.values():
                w_val = attr.get(weight, 1)
                t = type(w_val)
                if t is int:
                    pass
                elif t is float:
                    if w_val != w_val:
                        continue
                else:
                    if w_val is None:
                        continue
                    w_val = _unwrap_check_cost(w_val)
                    if w_val is None:
                        continue
                if not has_best or w_val < best:
                    best = w_val
                    has_best = True
            if has_best:
                row_append((node_to_idx[w], best))
        return row
    for w, d in G_adj_v.items():
        wt = d.get(weight, 1)
        t = type(wt)
        if t is int:
            row_append((node_to_idx[w], wt))
        elif t is float:
            if wt == wt:
                row_append((node_to_idx[w], wt))
        elif wt is not None:
            wt = _unwrap_check_cost(wt)
            if wt is not None:
                row_append((node_to_idx[w], wt))
    return row


def _has_node_edge_collision(G, nodes_list, node_to_idx):
    G_adj = G._adj
    has_custom = False
    for x in nodes_list:
        tx = type(x)
        if tx in (int, str, float, bytes, frozenset, bool, complex):
            continue
        if tx is tuple:
            if len(x) == 2 and x[0] in node_to_idx and x[1] in G_adj[x[0]]:
                return True
        elif isinstance(x, tuple):
            if (
                tx.__eq__ is tuple.__eq__
                and tx.__hash__ is tuple.__hash__
                and tx.__len__ is tuple.__len__
                and tx.__getitem__ is tuple.__getitem__
            ):
                if len(x) == 2 and x[0] in node_to_idx and x[1] in G_adj[x[0]]:
                    return True
            else:
                has_custom = True
        elif tx.__eq__ is not object.__eq__:
            has_custom = True
    if has_custom:
        for u in nodes_list:
            for v in G_adj[u]:
                if (u, v) in node_to_idx:
                    return True
    return False


def _build_edge_index(G, nodes_list, node_to_idx):
    n = len(nodes_list)
    G_adj = G._adj
    edges = []
    edge_map = [{} for _ in range(n)]
    if G.is_directed():
        for u_idx, u in enumerate(nodes_list):
            for v in G_adj[u]:
                v_idx = node_to_idx[v]
                e_idx = len(edges)
                edges.append((u, v))
                edge_map[v_idx][u_idx] = e_idx
    else:
        for u_idx, u in enumerate(nodes_list):
            em_u = edge_map[u_idx]
            for v in G_adj[u]:
                v_idx = node_to_idx[v]
                if v_idx >= u_idx:
                    e_idx = len(edges)
                    edges.append((u, v))
                    em_u[v_idx] = e_idx
                    edge_map[v_idx][u_idx] = e_idx
    return edges, edge_map


def _betweenness_unweighted_flat(G, nodes_list, node_to_idx, source_indices, endpoints):
    n = len(nodes_list)
    G_adj = G._adj
    adj = [None] * n
    unvisited = n + 1
    D = [unvisited] * n
    sigma = [0] * n
    P = [[] for _ in range(n)]
    delta = [0] * n
    betweenness = [0.0] * n

    for s in source_indices:
        S = [s]
        S_append = S.append
        D[s] = 0
        sigma[s] = 1
        for v in S:
            adj_v = adj[v]
            if adj_v is None:
                adj_v = [node_to_idx[w] for w in G_adj[nodes_list[v]]]
                adj[v] = adj_v
            Dv1 = D[v] + 1
            sigmav = sigma[v]
            for w in adj_v:
                Dw = D[w]
                if Dw < Dv1:
                    continue
                if Dw == unvisited:
                    S_append(w)
                    D[w] = Dv1
                    sigma[w] = sigmav
                    P[w].append(v)
                else:
                    sigma[w] += sigmav
                    P[w].append(v)
        if endpoints:
            betweenness[s] += len(S) - 1
            for w in reversed(S):
                Pw = P[w]
                if Pw:
                    sw = sigma[w]
                    if sw <= _SIGMA_FLOAT_LIMIT:
                        coeff = (1 + delta[w]) / sw
                        for v in Pw:
                            delta[v] += sigma[v] * coeff
                    else:
                        scale = 1 + delta[w]
                        for v in Pw:
                            delta[v] += (sigma[v] / sw) * scale
                    betweenness[w] += delta[w] + 1
                    Pw.clear()
                D[w] = unvisited
                sigma[w] = 0
                delta[w] = 0
        else:
            for w in reversed(S):
                Pw = P[w]
                if Pw:
                    sw = sigma[w]
                    if sw <= _SIGMA_FLOAT_LIMIT:
                        coeff = (1 + delta[w]) / sw
                        for v in Pw:
                            delta[v] += sigma[v] * coeff
                    else:
                        scale = 1 + delta[w]
                        for v in Pw:
                            delta[v] += (sigma[v] / sw) * scale
                    betweenness[w] += delta[w]
                    Pw.clear()
                D[w] = unvisited
                sigma[w] = 0
                delta[w] = 0

    return dict(zip(nodes_list, betweenness))


def _betweenness_weighted_flat(
    G, nodes_list, node_to_idx, source_indices, weight, endpoints
):
    n = len(nodes_list)
    G_adj = G._adj
    is_multigraph = G.is_multigraph()
    adj = [None] * n
    all_builtin_num = True
    settled = [False] * n
    seen = [None] * n
    sigma = [0] * n
    P = [[] for _ in range(n)]
    delta = [0] * n
    betweenness = [0.0] * n
    S = []
    S_append = S.append
    push = heappush
    pop = heappop

    for s in source_indices:
        sigma[s] = 1
        seen[s] = 0
        c = 0
        Q = [(0, 0, s, s)]
        while Q:
            dist, _, pred, v = pop(Q)
            if settled[v]:
                continue
            settled[v] = True
            sigma[v] += sigma[pred]
            S_append(v)
            adj_v = adj[v]
            if adj_v is None:
                adj_v = _build_weighted_adj_row(
                    G_adj[nodes_list[v]], node_to_idx, weight, is_multigraph
                )
                adj[v] = adj_v
                if all_builtin_num:
                    for _, wt in adj_v:
                        if type(wt) is not int and type(wt) is not float:
                            all_builtin_num = False
                            break
            if all_builtin_num:
                for w, wt in adj_v:
                    vw_dist = dist + wt
                    seen_w = seen[w]
                    if seen_w is None:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w].append(v)
                    elif vw_dist > seen_w or settled[w]:
                        continue
                    elif vw_dist == seen_w:
                        sigma[w] += sigma[v]
                        P[w].append(v)
                    elif vw_dist < seen_w:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w] = [v]
            else:
                for w, wt in adj_v:
                    vw_dist = dist + wt
                    seen_w = seen[w]
                    if seen_w is None:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w].append(v)
                    elif not settled[w] and vw_dist < seen_w:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w] = [v]
                    elif not settled[w] and vw_dist == seen_w:
                        sigma[w] += sigma[v]
                        P[w].append(v)

        if endpoints:
            betweenness[s] += len(S) - 1
            for w in reversed(S):
                sw = sigma[w]
                if sw <= _SIGMA_FLOAT_LIMIT:
                    coeff = (1 + delta[w]) / sw
                    for v in P[w]:
                        delta[v] += sigma[v] * coeff
                else:
                    scale = 1 + delta[w]
                    for v in P[w]:
                        delta[v] += (sigma[v] / sw) * scale
                if w != s:
                    betweenness[w] += delta[w] + 1
        else:
            for w in reversed(S):
                sw = sigma[w]
                if sw <= _SIGMA_FLOAT_LIMIT:
                    coeff = (1 + delta[w]) / sw
                    for v in P[w]:
                        delta[v] += sigma[v] * coeff
                else:
                    scale = 1 + delta[w]
                    for v in P[w]:
                        delta[v] += (sigma[v] / sw) * scale
                if w != s:
                    betweenness[w] += delta[w]

        for w in S:
            settled[w] = False
            seen[w] = None
            sigma[w] = 0
            delta[w] = 0
            P[w].clear()
        S.clear()

    return dict(zip(nodes_list, betweenness))


def _edge_betweenness_unweighted_flat(
    G, nodes_list, node_to_idx, source_indices, edges, edge_map
):
    n = len(nodes_list)
    G_adj = G._adj
    adj = [None] * n
    unvisited = n + 1
    D = [unvisited] * n
    sigma = [0] * n
    P = [[] for _ in range(n)]
    delta = [0] * n
    ebetw = [0.0] * len(edges)

    for s in source_indices:
        S = [s]
        S_append = S.append
        D[s] = 0
        sigma[s] = 1
        for v in S:
            adj_v = adj[v]
            if adj_v is None:
                adj_v = [node_to_idx[w] for w in G_adj[nodes_list[v]]]
                adj[v] = adj_v
            Dv1 = D[v] + 1
            sigmav = sigma[v]
            for w in adj_v:
                Dw = D[w]
                if Dw < Dv1:
                    continue
                if Dw == unvisited:
                    S_append(w)
                    D[w] = Dv1
                    sigma[w] = sigmav
                    P[w].append(v)
                else:
                    sigma[w] += sigmav
                    P[w].append(v)
        for w in reversed(S):
            Pw = P[w]
            if Pw:
                sw = sigma[w]
                em_w = edge_map[w]
                if sw <= _SIGMA_FLOAT_LIMIT:
                    coeff = (1 + delta[w]) / sw
                    for v in Pw:
                        val = sigma[v] * coeff
                        ebetw[em_w[v]] += val
                        delta[v] += val
                else:
                    scale = 1 + delta[w]
                    for v in Pw:
                        val = (sigma[v] / sw) * scale
                        ebetw[em_w[v]] += val
                        delta[v] += val
                Pw.clear()
            D[w] = unvisited
            sigma[w] = 0
            delta[w] = 0

    return dict(zip(edges, ebetw))


def _edge_betweenness_weighted_flat(
    G, nodes_list, node_to_idx, source_indices, weight, edges, edge_map
):
    n = len(nodes_list)
    G_adj = G._adj
    is_multigraph = G.is_multigraph()
    adj = [None] * n
    all_builtin_num = True
    settled = [False] * n
    seen = [None] * n
    sigma = [0] * n
    P = [[] for _ in range(n)]
    delta = [0] * n
    ebetw = [0.0] * len(edges)
    S = []
    S_append = S.append
    push = heappush
    pop = heappop

    for s in source_indices:
        sigma[s] = 1
        seen[s] = 0
        c = 0
        Q = [(0, 0, s, s)]
        while Q:
            dist, _, pred, v = pop(Q)
            if settled[v]:
                continue
            settled[v] = True
            sigma[v] += sigma[pred]
            S_append(v)
            adj_v = adj[v]
            if adj_v is None:
                adj_v = _build_weighted_adj_row(
                    G_adj[nodes_list[v]], node_to_idx, weight, is_multigraph
                )
                adj[v] = adj_v
                if all_builtin_num:
                    for _, wt in adj_v:
                        if type(wt) is not int and type(wt) is not float:
                            all_builtin_num = False
                            break
            if all_builtin_num:
                for w, wt in adj_v:
                    vw_dist = dist + wt
                    seen_w = seen[w]
                    if seen_w is None:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w].append(v)
                    elif vw_dist > seen_w or settled[w]:
                        continue
                    elif vw_dist == seen_w:
                        sigma[w] += sigma[v]
                        P[w].append(v)
                    elif vw_dist < seen_w:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w] = [v]
            else:
                for w, wt in adj_v:
                    vw_dist = dist + wt
                    seen_w = seen[w]
                    if seen_w is None:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w].append(v)
                    elif not settled[w] and vw_dist < seen_w:
                        seen[w] = vw_dist
                        c += 1
                        push(Q, (vw_dist, c, v, w))
                        sigma[w] = 0
                        P[w] = [v]
                    elif not settled[w] and vw_dist == seen_w:
                        sigma[w] += sigma[v]
                        P[w].append(v)

        for w in reversed(S):
            sw = sigma[w]
            em_w = edge_map[w]
            if sw <= _SIGMA_FLOAT_LIMIT:
                coeff = (1 + delta[w]) / sw
                for v in P[w]:
                    val = sigma[v] * coeff
                    ebetw[em_w[v]] += val
                    delta[v] += val
            else:
                scale = 1 + delta[w]
                for v in P[w]:
                    val = (sigma[v] / sw) * scale
                    ebetw[em_w[v]] += val
                    delta[v] += val

        for w in S:
            settled[w] = False
            seen[w] = None
            sigma[w] = 0
            delta[w] = 0
            P[w].clear()
        S.clear()

    return dict(zip(edges, ebetw))


def _single_source_shortest_path_basic(G, s):
    S = [s]
    S_append = S.append
    P = {v: [] for v in G}
    sigma = dict.fromkeys(G, 0)  # sigma[v]=0 for v in G
    D = {s: 0}
    D_get = D.get
    sigma[s] = 1
    G_adj = G._adj
    for v in S:  # use BFS to find shortest paths
        Dv1 = D[v] + 1
        sigmav = sigma[v]
        for w in G_adj[v]:
            Dw = D_get(w)
            if Dw is None:
                S_append(w)
                D[w] = Dv1
                sigma[w] = sigmav
                P[w].append(v)  # predecessors
            elif Dw == Dv1:  # this is a shortest path, count paths
                sigma[w] += sigmav
                P[w].append(v)  # predecessors
    return S, P, sigma, D


def _single_source_dijkstra_path_basic(G, s, weight):
    # modified from Eppstein
    S = []
    S_append = S.append
    P = {v: [] for v in G}
    sigma = dict.fromkeys(G, 0)  # sigma[v]=0 for v in G
    D = {}
    sigma[s] = 1
    seen = {s: 0}
    seen_get = seen.get
    c = 0
    push = heappush
    pop = heappop
    G_adj = G._adj
    Q = [(0, 0, s, s)]  # use Q as heap with (distance, count, pred, node) tuples
    is_callable = callable(weight)
    is_multigraph = not is_callable and G.is_multigraph()
    while Q:
        (dist, _, pred, v) = pop(Q)
        if v in D:
            continue  # already searched this node.
        sigma[v] += sigma[pred]  # count paths
        S_append(v)
        D[v] = dist
        if is_callable:
            for w, edgedata in G_adj[v].items():
                wt = weight(v, w, edgedata)
                t = type(wt)
                if t is int:
                    pass
                elif t is float:
                    if wt != wt:
                        continue
                else:
                    if wt is None:
                        continue
                    wt = _unwrap_check_cost(wt)
                    if wt is None:
                        continue
                vw_dist = dist + wt
                seen_w = seen_get(w)
                if seen_w is None:
                    seen[w] = vw_dist
                    c += 1
                    push(Q, (vw_dist, c, v, w))
                    sigma[w] = 0
                    P[w] = [v]
                elif w not in D and vw_dist < seen_w:
                    seen[w] = vw_dist
                    c += 1
                    push(Q, (vw_dist, c, v, w))
                    sigma[w] = 0
                    P[w] = [v]
                elif w not in D and vw_dist == seen_w:  # handle equal paths
                    sigma[w] += sigma[v]
                    P[w].append(v)
        elif is_multigraph:
            for w, edgedata in G_adj[v].items():
                best = None
                has_best = False
                for attr in edgedata.values():
                    w_val = attr.get(weight, 1)
                    t = type(w_val)
                    if t is int:
                        pass
                    elif t is float:
                        if w_val != w_val:
                            continue
                    else:
                        if w_val is None:
                            continue
                        w_val = _unwrap_check_cost(w_val)
                        if w_val is None:
                            continue
                    if not has_best or w_val < best:
                        best = w_val
                        has_best = True
                if not has_best:
                    continue
                vw_dist = dist + best
                seen_w = seen_get(w)
                if seen_w is None:
                    seen[w] = vw_dist
                    c += 1
                    push(Q, (vw_dist, c, v, w))
                    sigma[w] = 0
                    P[w] = [v]
                elif w not in D and vw_dist < seen_w:
                    seen[w] = vw_dist
                    c += 1
                    push(Q, (vw_dist, c, v, w))
                    sigma[w] = 0
                    P[w] = [v]
                elif w not in D and vw_dist == seen_w:  # handle equal paths
                    sigma[w] += sigma[v]
                    P[w].append(v)
        else:
            for w, edgedata in G_adj[v].items():
                wt = edgedata.get(weight, 1)
                t = type(wt)
                if t is int:
                    pass
                elif t is float:
                    if wt != wt:
                        continue
                else:
                    if wt is None:
                        continue
                    wt = _unwrap_check_cost(wt)
                    if wt is None:
                        continue
                vw_dist = dist + wt
                seen_w = seen_get(w)
                if seen_w is None:
                    seen[w] = vw_dist
                    c += 1
                    push(Q, (vw_dist, c, v, w))
                    sigma[w] = 0
                    P[w] = [v]
                elif w not in D and vw_dist < seen_w:
                    seen[w] = vw_dist
                    c += 1
                    push(Q, (vw_dist, c, v, w))
                    sigma[w] = 0
                    P[w] = [v]
                elif w not in D and vw_dist == seen_w:  # handle equal paths
                    sigma[w] += sigma[v]
                    P[w].append(v)
    return S, P, sigma, D


def _accumulate_basic(betweenness, S, P, sigma, s):
    delta = dict.fromkeys(S, 0)
    for w in reversed(S):
        sw = sigma[w]
        if sw <= _SIGMA_FLOAT_LIMIT:
            coeff = (1 + delta[w]) / sw
            for v in P[w]:
                delta[v] += sigma[v] * coeff
        else:
            scale = 1 + delta[w]
            for v in P[w]:
                delta[v] += (sigma[v] / sw) * scale
        if w != s:
            betweenness[w] += delta[w]
    S.clear()
    return betweenness, delta


def _accumulate_endpoints(betweenness, S, P, sigma, s):
    betweenness[s] += len(S) - 1
    delta = dict.fromkeys(S, 0)
    for w in reversed(S):
        sw = sigma[w]
        if sw <= _SIGMA_FLOAT_LIMIT:
            coeff = (1 + delta[w]) / sw
            for v in P[w]:
                delta[v] += sigma[v] * coeff
        else:
            scale = 1 + delta[w]
            for v in P[w]:
                delta[v] += (sigma[v] / sw) * scale
        if w != s:
            betweenness[w] += delta[w] + 1
    S.clear()
    return betweenness, delta


def _accumulate_edges(betweenness, S, P, sigma, s):
    delta = dict.fromkeys(S, 0)
    for w in reversed(S):
        sw = sigma[w]
        if sw <= _SIGMA_FLOAT_LIMIT:
            coeff = (1 + delta[w]) / sw
            for v in P[w]:
                c = sigma[v] * coeff
                edge = (v, w) if (v, w) in betweenness else (w, v)
                betweenness[edge] += c
                delta[v] += c
        else:
            scale = 1 + delta[w]
            for v in P[w]:
                c = (sigma[v] / sw) * scale
                edge = (v, w) if (v, w) in betweenness else (w, v)
                betweenness[edge] += c
                delta[v] += c
        if w != s:
            betweenness[w] += delta[w]
    S.clear()
    return betweenness


def _rescale(
    betweenness, n, *, normalized, directed, endpoints=True, sampled_nodes=None
):
    # For edge betweenness, `endpoints` is always `True`.

    k = None if sampled_nodes is None else len(sampled_nodes)
    # N is used to count the number of valid (s, t) pairs where s != t that
    # could have a path pass through v. If endpoints is False, then v must
    # not be the target t, hence why we subtract by 1.
    N = n if endpoints else n - 1
    if N < 2:
        # No rescaling necessary: b=0 for all nodes
        return betweenness

    K_source = N if k is None else k

    if k is None or endpoints:
        # No sampling adjustment needed
        if normalized:
            # Divide by the number of valid (s, t) node pairs that could have
            # a path through v where s != t.
            scale = 1 / (K_source * (N - 1))
        else:
            # Scale to the full BC
            if not directed:
                # The non-normalized BC values are computed the same way for
                # directed and undirected graphs: shortest paths are computed and
                # counted for each *ordered* (s, t) pair. Undirected graphs should
                # only count valid *unordered* node pairs {s, t}; that is, (s, t)
                # and (t, s) should be counted only once. We correct for this here.
                correction = 2
            else:
                correction = 1
            scale = N / (K_source * correction)

        if scale != 1:
            for v in betweenness:
                betweenness[v] *= scale
        return betweenness

    # Sampling adjustment needed when excluding endpoints when using k. In this
    # case, we need to handle source nodes differently from non-source nodes,
    # because source nodes can't include themselves since endpoints are excluded.
    # Without this, k == n would be a special case that would violate the
    # assumption that node `v` is not one of the (s, t) node pairs.
    if normalized:
        # NaN for undefined 0/0; there is no data for source node when k=1
        scale_source = 1 / ((K_source - 1) * (N - 1)) if K_source > 1 else math.nan
        scale_nonsource = 1 / (K_source * (N - 1))
    else:
        correction = 1 if directed else 2
        scale_source = N / ((K_source - 1) * correction) if K_source > 1 else math.nan
        scale_nonsource = N / (K_source * correction)

    sampled_nodes = set(sampled_nodes)
    for v in betweenness:
        betweenness[v] *= scale_source if v in sampled_nodes else scale_nonsource
    return betweenness


@not_implemented_for("graph")
def _add_edge_keys(G, betweenness, weight=None):
    r"""Adds the corrected betweenness centrality (BC) values for multigraphs.

    Parameters
    ----------
    G : NetworkX graph.

    betweenness : dictionary
        Dictionary mapping adjacent node tuples to betweenness centrality values.

    weight : string or function
        See `_weight_function` for details. Defaults to `None`.

    Returns
    -------
    edges : dictionary
        The parameter `betweenness` including edges with keys and their
        betweenness centrality values.

    The BC value is divided among edges of equal weight.
    """
    edge_bc = dict.fromkeys(G.edges, 0.0)
    if weight is None:
        for u, v in betweenness:
            d = G[u][v]
            bc = betweenness[(u, v)] / len(d)
            for k in d:
                edge_bc[(u, v, k)] = bc
        return edge_bc

    _weight = _weight_function(G, weight)
    for u, v in betweenness:
        d = G[u][v]
        wt = _unwrap_check_cost(_weight(u, v, d))
        if wt is None:
            continue
        keys = []
        for k, attr in d.items():
            kw = _unwrap_check_cost(_weight(u, v, {k: attr}))
            if kw is not None and kw == wt:
                keys.append(k)
        if not keys:
            continue
        bc = betweenness[(u, v)] / len(keys)
        for k in keys:
            edge_bc[(u, v, k)] = bc

    return edge_bc
