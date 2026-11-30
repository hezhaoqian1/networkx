import math

import networkx as nx

__all__ = ["average_neighbor_degree"]


@nx._dispatchable(edge_attrs="weight")
def average_neighbor_degree(G, source="out", target="out", nodes=None, weight=None):
    r"""Returns the average degree of the neighborhood of each node.

    In an undirected graph, the neighborhood `N(i)` of node `i` contains the
    nodes that are connected to `i` by an edge.

    For directed graphs, `N(i)` is defined according to the parameter `source`:

        - if source is 'in', then `N(i)` consists of predecessors of node `i`.
        - if source is 'out', then `N(i)` consists of successors of node `i`.
        - if source is 'in+out', then `N(i)` is both predecessors and successors.

    The average neighborhood degree of a node `i` is

    .. math::

        k_{nn,i} = \frac{1}{|N(i)|} \sum_{j \in N(i)} k_j

    where `N(i)` are the neighbors of node `i` and `k_j` is
    the degree of node `j` which belongs to `N(i)`. For weighted
    graphs, an analogous measure can be defined [1]_,

    .. math::

        k_{nn,i}^{w} = \frac{1}{s_i} \sum_{j \in N(i)} w_{ij} k_j

    where `s_i` is the weighted degree of node `i`, `w_{ij}`
    is the weight of the edge that links `i` and `j` and
    `N(i)` are the neighbors of node `i`.


    Parameters
    ----------
    G : NetworkX graph

    source : string ("in"|"out"|"in+out"), optional (default="out")
       Directed graphs only.
       Use "in"- or "out"-neighbors of source node.

    target : string ("in"|"out"|"in+out"), optional (default="out")
       Directed graphs only.
       Use "in"- or "out"-degree for target node.

    nodes : list or iterable, optional (default=G.nodes)
        Compute neighbor degree only for specified nodes.

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used as a weight.
       If None, then each edge has weight 1.

    Returns
    -------
    d: dict
       A dictionary keyed by node to the average degree of its neighbors.

    Raises
    ------
    NetworkXError
        If either `source` or `target` are not one of 'in', 'out', or 'in+out'.
        If either `source` or `target` is passed for an undirected graph.

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> G.edges[0, 1]["weight"] = 5
    >>> G.edges[2, 3]["weight"] = 3

    >>> nx.average_neighbor_degree(G)
    {0: 2.0, 1: 1.5, 2: 1.5, 3: 2.0}
    >>> nx.average_neighbor_degree(G, weight="weight")
    {0: 2.0, 1: 1.1666666666666667, 2: 1.25, 3: 2.0}

    >>> G = nx.DiGraph()
    >>> nx.add_path(G, [0, 1, 2, 3])
    >>> nx.average_neighbor_degree(G, source="in", target="in")
    {0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0}

    >>> nx.average_neighbor_degree(G, source="out", target="out")
    {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0}

    See Also
    --------
    average_degree_connectivity

    References
    ----------
    .. [1] A. Barrat, M. Barthélemy, R. Pastor-Satorras, and A. Vespignani,
       "The architecture of complex weighted networks".
       PNAS 101 (11): 3747–3752 (2004).
    """
    is_directed = G.is_directed()
    is_multigraph = G.is_multigraph()
    if is_directed:
        if source not in ("in", "out", "in+out"):
            raise nx.NetworkXError(
                f"source argument {source} must be 'in', 'out' or 'in+out'"
            )

        if target == "in":
            target_degree = G.in_degree
        elif target == "out":
            target_degree = G.out_degree
        elif target == "in+out":
            target_degree = G.degree
        else:
            raise nx.NetworkXError(
                f"target argument {target} must be 'in', 'out' or 'in+out'"
            )
    else:
        if source != "out" or target != "out":
            raise nx.NetworkXError(
                f"source and target arguments are only supported for directed graphs"
            )
        target_degree = G.degree

    # precompute target degrees -- should *not* be weighted degree
    t_deg = dict(target_degree())

    G_P = G.pred if (is_directed and "in" in source) else None
    G_S = (
        (G.succ if is_directed else G.adj)
        if (not is_directed or "out" in source)
        else None
    )

    # Main loop: Compute average degree of neighbors
    avg = {}
    for n in G.nbunch_iter(nodes):
        if weight is None:
            num = 0
            deg = 0
            if G_S is not None:
                for nbr, dd in G_S[n].items():
                    mult = len(dd) if is_multigraph else 1
                    if not is_directed and nbr == n:
                        mult *= 2
                    deg += mult
                    num += mult * t_deg[nbr]
            if G_P is not None:
                for nbr, dd in G_P[n].items():
                    mult = len(dd) if is_multigraph else 1
                    deg += mult
                    num += mult * t_deg[nbr]
            avg[n] = 0.0 if deg == 0 else num / deg
        else:
            terms = []
            max_abs = 0.0
            if G_S is not None:
                for nbr, dd in G_S[n].items():
                    factor = 2 if (not is_directed and nbr == n) else 1
                    k_nbr = t_deg[nbr]
                    if is_multigraph:
                        for ed in dd.values():
                            w = float(ed.get(weight, 1))
                            aw = abs(w)
                            if math.isnan(aw) or aw > max_abs:
                                max_abs = aw
                            terms.append((w, factor, k_nbr))
                    else:
                        w = float(dd.get(weight, 1))
                        aw = abs(w)
                        if math.isnan(aw) or aw > max_abs:
                            max_abs = aw
                        terms.append((w, factor, k_nbr))
            if G_P is not None:
                for nbr, dd in G_P[n].items():
                    k_nbr = t_deg[nbr]
                    if is_multigraph:
                        for ed in dd.values():
                            w = float(ed.get(weight, 1))
                            aw = abs(w)
                            if math.isnan(aw) or aw > max_abs:
                                max_abs = aw
                            terms.append((w, 1, k_nbr))
                    else:
                        w = float(dd.get(weight, 1))
                        aw = abs(w)
                        if math.isnan(aw) or aw > max_abs:
                            max_abs = aw
                        terms.append((w, 1, k_nbr))

            if not terms or max_abs == 0.0:
                avg[n] = 0.0
                continue
            shift = (
                -math.frexp(max_abs)[1]
                if (math.isfinite(max_abs) and (max_abs > 1e150 or max_abs < 1e-150))
                else 0
            )
            num_f = 0.0
            deg_f = 0.0
            for w, factor, k_nbr in terms:
                sw = (math.ldexp(w, shift) if shift else w) * factor
                deg_f += sw
                num_f += sw * k_nbr
            avg[n] = 0.0 if deg_f == 0.0 else num_f / deg_f
    return avg
