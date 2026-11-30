"""
Flow Hierarchy.
"""

import math

import networkx as nx

__all__ = ["flow_hierarchy"]


@nx._dispatchable(edge_attrs="weight")
def flow_hierarchy(G, weight=None):
    """Returns the flow hierarchy of a directed network.

    Flow hierarchy is defined as the fraction of edges not participating
    in cycles in a directed graph [1]_.

    Parameters
    ----------
    G : DiGraph or MultiDiGraph
       A directed graph

    weight : string, optional (default=None)
       Attribute to use for edge weights. If None the weight defaults to 1.

    Returns
    -------
    h : float
       Flow hierarchy value

    Raises
    ------
    NetworkXError
       If `G` is not a directed graph, if `G` has no edges, or if the total
       edge weight is zero.

    Notes
    -----
    The algorithm described in [1]_ computes the flow hierarchy through
    exponentiation of the adjacency matrix.  This function implements an
    alternative approach that finds strongly connected components.
    An edge is in a cycle if and only if it is in a strongly connected
    component, which can be found in $O(m)$ time using Tarjan's algorithm.

    References
    ----------
    .. [1] Luo, J.; Magee, C.L. (2011),
       Detecting evolving patterns of self-organizing networks by flow
       hierarchy measurement, Complexity, Volume 16 Issue 6 53-61.
       DOI: 10.1002/cplx.20368
       http://web.mit.edu/~cmagee/www/documents/28-DetectingEvolvingPatterns_FlowHierarchy.pdf
    """
    # corner case: G has no edges
    if nx.is_empty(G):
        raise nx.NetworkXError("flow_hierarchy not applicable to empty graphs")
    if not G.is_directed():
        raise nx.NetworkXError("G must be a digraph in flow_hierarchy")

    comp = {}
    for idx, component in enumerate(nx.strongly_connected_components(G)):
        for node in component:
            comp[node] = idx

    if weight is None:
        acyclic = sum(1 for u, v in G.edges() if comp[u] != comp[v])
        return acyclic / G.number_of_edges()

    acyclic_weight = 0
    cyclic_weight = 0
    needs_scale = False
    has_exact_other = False
    for u, v, w in G.edges(data=weight, default=1):
        if type(w) is not int and type(w) is not float:
            if getattr(w, "ndim", None) == 0 and callable(getattr(w, "item", None)):
                w = w.item()
            else:
                has_exact_other = True
        if type(w) is float and math.isfinite(w):
            aw = abs(w)
            if aw > 1e150 or (aw != 0.0 and aw < 1e-150):
                needs_scale = True
        if comp[u] == comp[v]:
            cyclic_weight += w
        else:
            acyclic_weight += w

    if needs_scale and not has_exact_other:
        edges_w = []
        max_abs = 0.0
        for u, v, w in G.edges(data=weight, default=1):
            if type(w) is not int and type(w) is not float:
                w = w.item()
            fw = float(w)
            if math.isfinite(fw):
                aw = abs(fw)
                if aw > max_abs:
                    max_abs = aw
            edges_w.append((comp[u] == comp[v], fw))
        if max_abs > 0.0:
            _, exp = math.frexp(max_abs)
            acyclic_weight = 0.0
            cyclic_weight = 0.0
            for is_cyclic, fw in edges_w:
                scaled = math.ldexp(fw, -exp) if math.isfinite(fw) else fw
                if is_cyclic:
                    cyclic_weight += scaled
                else:
                    acyclic_weight += scaled

    total_weight = acyclic_weight + cyclic_weight
    if total_weight == 0:
        raise nx.NetworkXError(
            "flow_hierarchy is undefined when total edge weight is zero"
        )
    return acyclic_weight / total_weight
