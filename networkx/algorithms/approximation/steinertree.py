from decimal import Decimal
from itertools import chain

import networkx as nx
from networkx.utils import not_implemented_for, pairwise

__all__ = ["metric_closure", "steiner_tree"]


def _is_nan(x):
    if isinstance(x, Decimal):
        return x.is_nan()
    return bool(x != x)


def _edge_weight_for_min_key(data, weight):
    if weight is None:
        return (0, 1)
    w = data.get(weight, 1)
    return (1, 0) if w is None or _is_nan(w) else (0, w)


def _min_edge_weight(G, u, v, weight):
    if weight is None:
        return 1
    if G.is_multigraph():
        return min(
            (
                w
                for d in G[u][v].values()
                if (w := d.get(weight, 1)) is not None and not _is_nan(w)
            ),
            default=None,
        )
    w = G[u][v].get(weight, 1)
    return None if w is None or _is_nan(w) else w


@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight", returns_graph=True)
def metric_closure(G, weight="weight"):
    """Return the metric closure of a graph.

    The metric closure of a graph *G* is the complete graph in which each edge
    is weighted by the shortest path distance between the nodes in *G* .

    Parameters
    ----------
    G : NetworkX graph

    Returns
    -------
    NetworkX graph
        Metric closure of the graph `G`.

    Notes
    -----
    .. deprecated:: 3.6
       `metric_closure` is deprecated and will be removed in NetworkX 3.8.
       Use :func:`networkx.all_pairs_shortest_path_length` instead.

    """
    import warnings

    warnings.warn(
        "metric_closure is deprecated and will be removed in NetworkX 3.8.\n"
        "Use nx.all_pairs_shortest_path_length instead.",
        category=DeprecationWarning,
        stacklevel=5,
    )

    M = nx.Graph()

    Gnodes = set(G)

    # check for connected graph while processing first node
    all_paths_iter = nx.all_pairs_dijkstra(G, weight=weight)
    u, (distance, path) = next(all_paths_iter)
    if len(G) != len(distance):
        msg = "G is not a connected graph. metric_closure is not defined."
        raise nx.NetworkXError(msg)
    Gnodes.remove(u)
    for v in Gnodes:
        M.add_edge(u, v, distance=distance[v], path=path[v])

    # first node done -- now process the rest
    for u, (distance, path) in all_paths_iter:
        Gnodes.remove(u)
        for v in Gnodes:
            M.add_edge(u, v, distance=distance[v], path=path[v])

    return M


def _mehlhorn_steiner_tree(G, terminal_nodes, weight):
    distances, paths = nx.multi_source_dijkstra(G, terminal_nodes, weight=weight)

    d_1 = {}
    s = {}
    uncovered_nodes = None
    for v in G.nodes():
        if v not in paths:
            if uncovered_nodes is None:
                terminal_set = set(terminal_nodes)
                uncovered_nodes = {
                    n
                    for comp in nx.connected_components(G)
                    if comp.isdisjoint(terminal_set)
                    for n in comp
                }
            if v in uncovered_nodes:
                raise KeyError(v)
            continue
        s[v] = paths[v][0]
        d_1[(v, s[v])] = distances[v]

    # G1-G4 names match those from the Mehlhorn 1988 paper.
    G_1_prime = nx.Graph()
    # iterate over all edges to complete d1
    for u, v, data in G.edges(data=True):
        if u not in s or v not in s:
            continue
        w = 1 if weight is None else data.get(weight, 1)
        if w is None or _is_nan(w):
            continue
        su, sv = s[u], s[v]
        weight_here = d_1[(u, su)] + w + d_1[(v, sv)]
        if not G_1_prime.has_edge(su, sv):
            G_1_prime.add_edge(su, sv, weight_d1=weight_here)
        else:
            new_weight = min(weight_here, G_1_prime[su][sv]["weight_d1"])
            G_1_prime.add_edge(su, sv, weight_d1=new_weight)

    G_2 = nx.minimum_spanning_edges(G_1_prime, data=True, weight="weight_d1")

    G_3 = nx.Graph()
    for u, v, _ in G_2:
        path = nx.shortest_path(G, u, v, weight=weight)
        for n1, n2 in pairwise(path):
            w = _min_edge_weight(G, n1, n2, weight)
            if w is None:
                continue
            G_3.add_edge(n1, n2, weight=w)

    G_3_mst = list(nx.minimum_spanning_edges(G_3, data=False, weight="weight"))
    if G.is_multigraph():
        G_3_mst = (
            (
                u,
                v,
                min(
                    G[u][v],
                    key=lambda k: _edge_weight_for_min_key(G[u][v][k], weight),
                ),
            )
            for u, v in G_3_mst
        )
    G_4 = G.edge_subgraph(G_3_mst).copy()
    _remove_nonterminal_leaves(G_4, terminal_nodes)
    return G_4.edges()


def _kou_steiner_tree(G, terminal_nodes, weight):
    # Compute the metric closure only for terminal nodes
    # Create a complete graph H from the metric edges
    H = nx.Graph()
    unvisited_terminals = list(terminal_nodes)

    # check for connected graph while processing first node
    u = unvisited_terminals[0]
    distances, paths = nx.single_source_dijkstra(G, source=u, weight=weight)
    if len(G) != len(distances):
        msg = "G is not a connected graph."
        raise nx.NetworkXError(msg)
    for v in unvisited_terminals[1:]:
        H.add_edge(u, v, distance=distances[v], path=paths[v])

    # first node done -- now process the rest
    for idx, u in enumerate(unvisited_terminals[1:], start=1):
        distances, paths = nx.single_source_dijkstra(G, source=u, weight=weight)
        for v in unvisited_terminals[idx + 1 :]:
            H.add_edge(u, v, distance=distances[v], path=paths[v])

    # Use the 'distance' attribute of each edge provided by H.
    mst_edges = nx.minimum_spanning_edges(H, weight="distance", data=True)

    # Create an iterator over each edge in each shortest path; repeats are okay
    mst_all_edges = chain.from_iterable(pairwise(d["path"]) for u, v, d in mst_edges)
    if G.is_multigraph():
        mst_all_edges = (
            (
                u,
                v,
                min(
                    G[u][v],
                    key=lambda k: _edge_weight_for_min_key(G[u][v][k], weight),
                ),
            )
            for u, v in mst_all_edges
        )

    # Find the MST again, over this new set of edges
    G_S = G.edge_subgraph(mst_all_edges)
    T_S = nx.minimum_spanning_edges(G_S, weight=weight, data=False)

    # Leaf nodes that are not terminal might still remain; remove them here
    T_H = G.edge_subgraph(T_S).copy()
    _remove_nonterminal_leaves(T_H, terminal_nodes)

    return T_H.edges()


def _remove_nonterminal_leaves(G, terminals):
    terminal_set = set(terminals)
    leaves = {n for n in G if len(set(G[n]) - {n}) == 1}
    nonterminal_leaves = leaves - terminal_set

    while nonterminal_leaves:
        # Removing a node may create new non-terminal leaves, so we limit
        # search for candidate non-terminal nodes to neighbors of current
        # non-terminal nodes
        candidate_leaves = set.union(*(set(G[n]) for n in nonterminal_leaves))
        candidate_leaves -= nonterminal_leaves | terminal_set
        # Remove current set of non-terminal nodes
        G.remove_nodes_from(nonterminal_leaves)
        # Find any new non-terminal nodes from the set of candidates
        leaves = {n for n in candidate_leaves if len(set(G[n]) - {n}) == 1}
        nonterminal_leaves = leaves - terminal_set


ALGORITHMS = {
    "kou": _kou_steiner_tree,
    "mehlhorn": _mehlhorn_steiner_tree,
}


@not_implemented_for("directed")
@nx._dispatchable(preserve_all_attrs=True, returns_graph=True)
def steiner_tree(G, terminal_nodes, weight="weight", method=None):
    r"""Return an approximation to the minimum Steiner tree of a graph.

    The minimum Steiner tree of `G` w.r.t a set of `terminal_nodes` (also *S*)
    is a tree within `G` that spans those nodes and has minimum size (sum of
    edge weights) among all such trees.

    The approximation algorithm is specified with the `method` keyword
    argument. All available algorithms produce a tree whose weight is
    within a ``(2 - (2 / l))`` factor of the weight of the optimal Steiner tree,
    where ``l`` is the minimum number of leaf nodes across all possible Steiner
    trees.

    * ``"kou"`` [2]_ (runtime $O(|S| |V|^2)$) computes the minimum spanning tree of
      the subgraph of the metric closure of *G* induced by the terminal nodes,
      where the metric closure of *G* is the complete graph in which each edge is
      weighted by the shortest path distance between the nodes in *G*.

    * ``"mehlhorn"`` [3]_ (runtime $O(|E|+|V|\log|V|)$) modifies Kou et al.'s
      algorithm, beginning by finding the closest terminal node for each
      non-terminal. This data is used to create a complete graph containing only
      the terminal nodes, in which edge is weighted with the shortest path
      distance between them. The algorithm then proceeds in the same way as Kou
      et al..

    Parameters
    ----------
    G : NetworkX graph

    terminal_nodes : list
         A list of terminal nodes for which minimum steiner tree is
         to be found.

    weight : string (default = 'weight')
        Use the edge attribute specified by this string as the edge weight.
        Any edge attribute not present defaults to 1.

    method : string, optional (default = 'mehlhorn')
        The algorithm to use to approximate the Steiner tree.
        Supported options: 'kou', 'mehlhorn'.
        Other inputs produce a ValueError.

    Returns
    -------
    NetworkX graph
        Approximation to the minimum steiner tree of `G` induced by
        `terminal_nodes` .

    Raises
    ------
    NetworkXNotImplemented
        If `G` is directed.

    ValueError
        If the specified `method` is not supported.

    NetworkXError
        If ``method=kou`` and `G` is not connected

    KeyError
        If ``method=mehlhorn``, `G` is not connected, and there is not at least
        one terminal node in every component.

    Notes
    -----
    For multigraphs, the edge between two nodes with minimum weight is the
    edge put into the Steiner tree.

    The ``mehlhorn`` method supports graphs with multiple components, so long
    as there is at least one terminal node in each component.

    References
    ----------
    .. [1] Steiner_tree_problem on Wikipedia.
           https://en.wikipedia.org/wiki/Steiner_tree_problem
    .. [2] Kou, L., G. Markowsky, and L. Berman. 1981.
           ‘A Fast Algorithm for Steiner Trees’.
           Acta Informatica 15 (2): 141–45.
           https://doi.org/10.1007/BF00288961.
    .. [3] Mehlhorn, Kurt. 1988.
           ‘A Faster Approximation Algorithm for the Steiner Problem in Graphs’.
           Information Processing Letters 27 (3): 125–28.
           https://doi.org/10.1016/0020-0190(88)90066-X.
    """
    if method is None:
        method = "mehlhorn"

    try:
        algo = ALGORITHMS[method]
    except KeyError as e:
        raise ValueError(f"{method} is not a valid choice for an algorithm.") from e

    terminal_nodes = list(dict.fromkeys(terminal_nodes))
    missing = set(terminal_nodes) - G.nodes
    if missing:
        raise nx.NodeNotFound(f"Terminal node(s) {missing} not in G")

    if len(terminal_nodes) <= 1:
        if method == "kou" and len(G) > 0 and not nx.is_connected(G):
            raise nx.NetworkXError("G is not a connected graph.")
        T = G.__class__()
        T.graph.update(G.graph)
        T.add_nodes_from((n, G.nodes[n].copy()) for n in terminal_nodes)
        return T

    edges = algo(G, terminal_nodes, weight)
    # For multigraph we should add the minimal weight edge keys
    if G.is_multigraph():
        edges = (
            (
                u,
                v,
                min(
                    G[u][v],
                    key=lambda k: _edge_weight_for_min_key(G[u][v][k], weight),
                ),
            )
            for u, v in edges
        )
    T = G.edge_subgraph(edges)
    missing_terminals = [n for n in terminal_nodes if n not in T]
    if missing_terminals:
        T_full = G.__class__()
        T_full.graph.update(G.graph)
        T_full.add_nodes_from((n, G.nodes[n].copy()) for n in T)
        T_full.add_nodes_from((n, G.nodes[n].copy()) for n in missing_terminals)
        if G.is_multigraph():
            T_full.add_edges_from(
                (u, v, k, d.copy()) for u, v, k, d in T.edges(keys=True, data=True)
            )
        else:
            T_full.add_edges_from((u, v, d.copy()) for u, v, d in T.edges(data=True))
        return T_full
    return T
