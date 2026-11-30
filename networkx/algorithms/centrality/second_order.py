"""Copyright (c) 2015 – Thomson Licensing, SAS

Redistribution and use in source and binary forms, with or without
modification, are permitted (subject to the limitations in the
disclaimer below) provided that the following conditions are met:

* Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

* Neither the name of Thomson Licensing, or Technicolor, nor the names
of its contributors may be used to endorse or promote products derived
from this software without specific prior written permission.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE
GRANTED BY THIS LICENSE.  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT
HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN
IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

import math
from collections import deque

import networkx as nx
from networkx.utils import not_implemented_for

# Authors: Erwan Le Merrer (erwan.lemerrer@technicolor.com)

__all__ = ["second_order_centrality"]


@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def second_order_centrality(G, weight="weight"):
    """Compute the second order centrality for nodes of G.

    The second order centrality of a given node is the standard deviation of
    the return times to that node of a perpetual random walk on G:

    Parameters
    ----------
    G : graph
      A NetworkX connected and undirected graph.

    weight : string or None, optional (default="weight")
        The name of an edge attribute that holds the numerical value
        used as a weight. If None then each edge has weight 1.

    Returns
    -------
    nodes : dictionary
       Dictionary keyed by node with second order centrality as the value.

    Examples
    --------
    >>> G = nx.star_graph(10)
    >>> soc = nx.second_order_centrality(G)
    >>> print(sorted(soc.items(), key=lambda x: x[1])[0][0])  # pick first id
    0

    Raises
    ------
    NetworkXException
        If the graph G is empty, non connected or has negative weights.

    See Also
    --------
    betweenness_centrality

    Notes
    -----
    Lower values of second order centrality indicate higher centrality.

    The algorithm is from Kermarrec, Le Merrer, Sericola and Trédan [1]_.

    This code implements the analytical version of the algorithm, i.e.,
    there is no simulation of a random walk process involved. The random walk
    is here unbiased (corresponding to eq 6 of the paper [1]_), thus the
    centrality values are the standard deviations for random walk return times
    on the transformed input graph G (equal in-degree at each nodes by adding
    self-loops).

    Complexity of this implementation, made to run locally on a single machine,
    is O(n^3), with n the size of G, which makes it viable only for small
    graphs.

    References
    ----------
    .. [1] Anne-Marie Kermarrec, Erwan Le Merrer, Bruno Sericola, Gilles Trédan
       "Second order centrality: Distributed assessment of nodes criticity in
       complex networks", Elsevier Computer Communications 34(5):619-628, 2011.
    """
    import numpy as np

    nodes = list(G)
    n = len(nodes)

    if n == 0:
        raise nx.NetworkXException("Empty graph.")
    if not nx.is_connected(G):
        raise nx.NetworkXException("Non connected graph.")

    node_to_idx = {u: i for i, u in enumerate(nodes)}

    def _parse_weight(val):
        try:
            if not math.isfinite(val):
                raise nx.NetworkXException("Graph has non-finite edge weights.")
            w = float(val)
        except (TypeError, ValueError, ArithmeticError) as err:
            raise nx.NetworkXException(
                "Graph has invalid or non-finite edge weights."
            ) from err
        if w < 0:
            raise nx.NetworkXException("Graph has negative edge weights.")
        return w

    if weight is None:
        edge_records = [
            (node_to_idx[u], node_to_idx[v], 1.0, 1.0) for u, v in G.edges()
        ]
        max_abs = 1.0 if edge_records else 0.0
    else:
        edge_records = []
        max_abs = 0.0
        custom_weight = weight != "weight"
        for u, v, d in G.edges(data=True):
            deg_w = _parse_weight(d.get(weight, 1))
            mat_w = _parse_weight(d.get("weight", 1)) if custom_weight else deg_w
            if deg_w > max_abs:
                max_abs = deg_w
            if mat_w > max_abs:
                max_abs = mat_w
            edge_records.append((node_to_idx[u], node_to_idx[v], deg_w, mat_w))

    if n == 1:
        return {nodes[0]: 0.0}

    scale = max_abs if (max_abs > 1e100 or 0.0 < max_abs < 1e-100) else None

    P = np.zeros((n, n), dtype=float)
    in_deg = np.zeros(n, dtype=float)
    pos_adj = [[] for _ in range(n)]
    for i, j, deg_w, mat_w in edge_records:
        if scale is not None:
            deg_w /= scale
            mat_w /= scale
        if i == j:
            P[i, i] += mat_w
            in_deg[i] += deg_w
        else:
            P[i, j] += mat_w
            P[j, i] += mat_w
            in_deg[i] += deg_w
            in_deg[j] += deg_w
            if mat_w > 0.0:
                pos_adj[i].append(j)
                pos_adj[j].append(i)

    # Verify the positive-weight support is connected so the walk is irreducible.
    visited = {0}
    queue = deque([0])
    while queue:
        curr = queue.popleft()
        for nbr in pos_adj[curr]:
            if nbr not in visited:
                visited.add(nbr)
                queue.append(nbr)
    if len(visited) < n:
        raise nx.NetworkXException("Non connected graph.")

    # balancing G for Metropolis-Hastings random walks
    d_max = float(in_deg.max())
    for i in range(n):
        if in_deg[i] < d_max:
            P[i, i] += d_max - in_deg[i]

    P /= P.sum(axis=1)[:, np.newaxis]  # to transition probability matrix

    def _Qj(P, j):
        P = P.copy()
        P[:, j] = 0
        return P

    M = np.empty([n, n])

    for i in range(n):
        M[:, i] = np.linalg.solve(np.identity(n) - _Qj(P, i), np.ones(n))  # eq 3

    return {
        nodes[i]: float(np.sqrt(max(0.0, 2 * float(np.sum(M[:, i])) - n * (n + 1))))
        for i in range(n)
    }  # eq 6
