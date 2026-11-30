import math
from collections import defaultdict

import networkx as nx

__all__ = ["average_degree_connectivity"]


def _unscale(val, exp):
    if exp is None or val == 0.0:
        return val
    try:
        return math.ldexp(val, exp)
    except OverflowError:
        return math.copysign(math.inf, val)


@nx._dispatchable(edge_attrs="weight")
def average_degree_connectivity(
    G, source="in+out", target="in+out", nodes=None, weight=None
):
    r"""Compute the average degree connectivity of graph.

    The average degree connectivity is the average nearest neighbor degree of
    nodes with degree k. For weighted graphs, an analogous measure can
    be computed using the weighted average neighbors degree defined in
    [1]_, for a node `i`, as

    .. math::

        k_{nn,i}^{w} = \frac{1}{s_i} \sum_{j \in N(i)} w_{ij} k_j

    where `s_i` is the weighted degree of node `i`,
    `w_{ij}` is the weight of the edge that links `i` and `j`,
    and `N(i)` are the neighbors of node `i`.

    Parameters
    ----------
    G : NetworkX graph

    source :  "in"|"out"|"in+out" (default:"in+out")
       Directed graphs only. Use "in"- or "out"-degree for source node.

    target : "in"|"out"|"in+out" (default:"in+out"
       Directed graphs only. Use "in"- or "out"-degree for target node.

    nodes : list or iterable (optional)
        Compute neighbor connectivity for these nodes. The default is all
        nodes.

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used as a weight.
       If None, then each edge has weight 1.

    Returns
    -------
    d : dict
       A dictionary keyed by degree k with the value of average connectivity.

    Raises
    ------
    NetworkXError
        If either `source` or `target` are not one of 'in',
        'out', or 'in+out'.
        If either `source` or `target` is passed for an undirected graph.

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> G.edges[1, 2]["weight"] = 3
    >>> nx.average_degree_connectivity(G)
    {1: 2.0, 2: 1.5}
    >>> nx.average_degree_connectivity(G, weight="weight")
    {1: 2.0, 2: 1.75}

    See Also
    --------
    average_neighbor_degree

    References
    ----------
    .. [1] A. Barrat, M. Barthélemy, R. Pastor-Satorras, and A. Vespignani,
       "The architecture of complex weighted networks".
       PNAS 101 (11): 3747–3752 (2004).
    """
    # First, determine the type of neighbors and the type of degree to use.
    is_directed = G.is_directed()
    is_multigraph = G.is_multigraph()
    if is_directed:
        if source not in ("in", "out", "in+out"):
            raise nx.NetworkXError('source must be one of "in", "out", or "in+out"')
        if target not in ("in", "out", "in+out"):
            raise nx.NetworkXError('target must be one of "in", "out", or "in+out"')
        direction = {"out": G.out_degree, "in": G.in_degree, "in+out": G.degree}
        source_degree = direction[source]
        target_degree = direction[target]
        nbr_adj = G.pred if source == "in" else G.succ
        extra_norm_adj = G.pred if source == "in+out" else None
    else:
        if source != "in+out" or target != "in+out":
            raise nx.NetworkXError(
                f"source and target arguments are only supported for directed graphs"
            )
        source_degree = G.degree
        target_degree = G.degree
        nbr_adj = G.adj
        extra_norm_adj = None

    if weight is None:
        dsum = defaultdict(int)
        dnorm = defaultdict(int)
        for n in G.nbunch_iter(nodes):
            k = source_degree[n]
            s = 0
            for nbr, dd in nbr_adj[n].items():
                mult = len(dd) if is_multigraph else 1
                if not is_directed and nbr == n:
                    mult *= 2
                s += mult * target_degree[nbr]
            dnorm[k] += k
            dsum[k] += s
        return {k: avg if dnorm[k] == 0 else avg / dnorm[k] for k, avg in dsum.items()}

    dsum_f = {}
    dnorm_f = {}
    dexp = {}
    for n in G.nbunch_iter(nodes):
        k = source_degree[n]
        dsum_f.setdefault(k, 0.0)
        dnorm_f.setdefault(k, 0.0)

        terms = []
        max_abs = 0.0
        for nbr, dd in nbr_adj[n].items():
            factor = 2 if (not is_directed and nbr == n) else 1
            k_nbr = target_degree[nbr]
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

        extra_weights = []
        if extra_norm_adj is not None:
            for dd in extra_norm_adj[n].values():
                if is_multigraph:
                    for ed in dd.values():
                        w = float(ed.get(weight, 1))
                        aw = abs(w)
                        if math.isnan(aw) or aw > max_abs:
                            max_abs = aw
                        extra_weights.append(w)
                else:
                    w = float(dd.get(weight, 1))
                    aw = abs(w)
                    if math.isnan(aw) or aw > max_abs:
                        max_abs = aw
                    extra_weights.append(w)

        if max_abs == 0.0:
            continue

        if math.isfinite(max_abs) and dexp.get(k, 0) is not None:
            e = math.frexp(max_abs)[1]
            s_n = 0.0
            norm_n = 0.0
            for w, factor, k_nbr in terms:
                sw = math.ldexp(w, -e) * factor
                s_n += sw * k_nbr
                norm_n += sw
            for w in extra_weights:
                norm_n += math.ldexp(w, -e)

            if s_n == 0.0 and norm_n == 0.0:
                continue

            if k not in dexp:
                dexp[k] = e
                dsum_f[k] = s_n
                dnorm_f[k] = norm_n
            elif e > dexp[k]:
                delta = dexp[k] - e
                dsum_f[k] = math.ldexp(dsum_f[k], delta) + s_n
                dnorm_f[k] = math.ldexp(dnorm_f[k], delta) + norm_n
                dexp[k] = e
            else:
                delta = e - dexp[k]
                dsum_f[k] += math.ldexp(s_n, delta)
                dnorm_f[k] += math.ldexp(norm_n, delta)
            if dsum_f[k] == 0.0 and dnorm_f[k] == 0.0:
                dexp.pop(k, None)
        else:
            prev_e = dexp.get(k)
            if prev_e is not None:
                dsum_f[k] = _unscale(dsum_f[k], prev_e)
                dnorm_f[k] = _unscale(dnorm_f[k], prev_e)
            dexp[k] = None
            for w, factor, k_nbr in terms:
                sw = w * factor
                dsum_f[k] += sw * k_nbr
                dnorm_f[k] += sw
            for w in extra_weights:
                dnorm_f[k] += w

    return {
        k: _unscale(avg, dexp.get(k)) if dnorm_f[k] == 0 else avg / dnorm_f[k]
        for k, avg in dsum_f.items()
    }
