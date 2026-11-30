"""
Provides functions for finding and testing for locally `(k, l)`-connected
graphs.

"""

import networkx as nx

__all__ = ["kl_connected_subgraph", "is_kl_connected"]


def _bounded_shortest_path(G, u, v, k):
    """Return a shortest edge-simple path from `u` to `v` of length `1 <= len <= k`, or `None`."""
    if k < 1:
        return None
    if u != v:
        parent = {u: None}
        frontier = [u]
        for _ in range(k):
            next_frontier = []
            for node in frontier:
                for nbr in G[node]:
                    if nbr == v:
                        path = [v]
                        cur = node
                        while cur is not None:
                            path.append(cur)
                            cur = parent[cur]
                        path.reverse()
                        return path
                    if nbr not in parent:
                        parent[nbr] = node
                        next_frontier.append(nbr)
            if not next_frontier:
                break
            frontier = next_frontier
        return None

    # u == v: find a shortest nontrivial edge-simple closed walk of length 1..k
    if G.has_edge(u, u):
        return [u, u]
    if k < 2:
        return None

    if G.is_directed():
        parent = {}
        frontier = []
        for nbr in G[u]:
            if nbr != u and nbr not in parent:
                parent[nbr] = u
                frontier.append(nbr)
        for _ in range(k - 1):
            next_frontier = []
            for node in frontier:
                for nbr in G[node]:
                    if nbr == u:
                        path = [u]
                        cur = node
                        while cur != u:
                            path.append(cur)
                            cur = parent[cur]
                        path.append(u)
                        path.reverse()
                        return path
                    if nbr not in parent:
                        parent[nbr] = node
                        next_frontier.append(nbr)
            if not next_frontier:
                break
            frontier = next_frontier
        return None

    if G.is_multigraph():
        for nbr in G[u]:
            if nbr != u and G.number_of_edges(u, nbr) >= 2:
                return [u, nbr, u]
    if k < 3:
        return None

    # Level-synchronous BFS from u tracking branch roots to find a shortest
    # simple cycle through u of length at most k.
    parent = {u: None}
    dist = {u: 0}
    root = {u: None}
    frontier = []
    for nbr in G[u]:
        if nbr != u and nbr not in dist:
            parent[nbr] = u
            dist[nbr] = 1
            root[nbr] = nbr
            frontier.append(nbr)

    d = 1
    while frontier and 2 * d + 1 <= k:
        next_frontier = []
        best_len = k + 1
        best_pair = None
        for node in frontier:
            r_node = root[node]
            for nbr in G[node]:
                if nbr == u:
                    continue
                if nbr not in dist:
                    dist[nbr] = d + 1
                    parent[nbr] = node
                    root[nbr] = r_node
                    next_frontier.append(nbr)
                elif root[nbr] != r_node:
                    cand_len = dist[node] + dist[nbr] + 1
                    if cand_len < best_len:
                        best_len = cand_len
                        best_pair = (node, nbr)
        if best_pair is not None:
            x, y = best_pair
            left = []
            cur = x
            while cur is not None:
                left.append(cur)
                cur = parent[cur]
            left.reverse()
            right = []
            cur = y
            while cur is not None:
                right.append(cur)
                cur = parent[cur]
            return left + right
        frontier = next_frontier
        d += 1
    return None


def _has_kl_paths(G, u, v, k, l, low_memory):
    """Return True if `(u, v)` has at least `l` edge-disjoint paths of length `<= k` in `G`."""
    if l <= 0:
        return True
    if k < 1:
        return False
    if l == 1:
        return True

    if low_memory:
        verts = {u, v}
        frontier = {u}
        for _ in range(k - 1):
            next_frontier = set()
            for w in frontier:
                for nbr in G[w]:
                    if nbr not in verts:
                        verts.add(nbr)
                        next_frontier.add(nbr)
            if not next_frontier:
                break
            frontier = next_frontier
        G2 = G.subgraph(verts).copy()
    else:
        G2 = G.copy()

    # Path 1 is the edge (u, v) itself (length 1 <= k).
    G2.remove_edge(u, v)
    cnt = 1
    while cnt < l:
        path = _bounded_shortest_path(G2, u, v, k)
        if path is None:
            return False
        cnt += 1
        for prev, w in nx.utils.pairwise(path):
            G2.remove_edge(prev, w)
    return True


@nx._dispatchable(returns_graph=True)
def kl_connected_subgraph(G, k, l, low_memory=False, same_as_graph=False):
    """Returns the maximum locally `(k, l)`-connected subgraph of `G`.

    A graph is locally `(k, l)`-connected if for each edge `(u, v)` in the
    graph there are at least `l` edge-disjoint paths of length at most `k`
    joining `u` to `v`.

    Parameters
    ----------
    G : NetworkX graph
        The graph in which to find a maximum locally `(k, l)`-connected
        subgraph.

    k : integer
        The maximum length of paths to consider. A higher number means a looser
        connectivity requirement.

    l : integer
        The number of edge-disjoint paths. A higher number means a stricter
        connectivity requirement.

    low_memory : bool
        If this is True, this function uses an algorithm that uses slightly
        more time but less memory.

    same_as_graph : bool
        If True then return a tuple of the form `(H, is_same)`,
        where `H` is the maximum locally `(k, l)`-connected subgraph and
        `is_same` is a Boolean representing whether `G` is locally `(k,
        l)`-connected (and hence, whether `H` is simply a copy of the input
        graph `G`).

    Returns
    -------
    NetworkX graph or two-tuple
        If `same_as_graph` is True, then this function returns a
        two-tuple as described above. Otherwise, it returns only the maximum
        locally `(k, l)`-connected subgraph.

    See also
    --------
    is_kl_connected

    References
    ----------
    .. [1] Chung, Fan and Linyuan Lu. "The Small World Phenomenon in Hybrid
           Power Law Graphs." *Complex Networks*. Springer Berlin Heidelberg,
           2004. 89--104.

    """
    H = G.copy()  # subgraph we construct by removing edges from G

    if l <= 0:
        return (H, True) if same_as_graph else H
    if k < 1:
        graphOK = H.number_of_edges() == 0
        H.clear_edges()
        return (H, graphOK) if same_as_graph else H

    graphOK = True
    deleted_some = True  # hack to start off the while loop
    while deleted_some:
        deleted_some = False
        # We use `for edge in list(H.edges()):` instead of
        # `for edge in H.edges():` because we edit the graph `H` in
        # the loop. Hence using an iterator will result in
        # `RuntimeError: dictionary changed size during iteration`
        for u, v in list(H.edges()):
            if not _has_kl_paths(H, u, v, k, l, low_memory):
                H.remove_edge(u, v)
                deleted_some = True
                if graphOK:
                    graphOK = False
    # We looked through all edges and removed none of them.
    # So, H is the maximal (k,l)-connected subgraph of G
    if same_as_graph:
        return (H, graphOK)
    return H


@nx._dispatchable
def is_kl_connected(G, k, l, low_memory=False):
    """Returns True if and only if `G` is locally `(k, l)`-connected.

    A graph is locally `(k, l)`-connected if for each edge `(u, v)` in the
    graph there are at least `l` edge-disjoint paths of length at most `k`
    joining `u` to `v`.

    Parameters
    ----------
    G : NetworkX graph
        The graph to test for local `(k, l)`-connectedness.

    k : integer
        The maximum length of paths to consider. A higher number means a looser
        connectivity requirement.

    l : integer
        The number of edge-disjoint paths. A higher number means a stricter
        connectivity requirement.

    low_memory : bool
        If this is True, this function uses an algorithm that uses slightly
        more time but less memory.

    Returns
    -------
    bool
        Whether the graph is locally `(k, l)`-connected subgraph.

    See also
    --------
    kl_connected_subgraph

    References
    ----------
    .. [1] Chung, Fan and Linyuan Lu. "The Small World Phenomenon in Hybrid
           Power Law Graphs." *Complex Networks*. Springer Berlin Heidelberg,
           2004. 89--104.

    """
    if l <= 0:
        return True
    if k < 1:
        return G.number_of_edges() == 0
    return all(_has_kl_paths(G, u, v, k, l, low_memory) for u, v in G.edges())
