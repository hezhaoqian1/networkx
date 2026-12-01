"""Functions for computing reaching centrality of a node or a graph."""

import math
import sys

import networkx as nx
from networkx.utils import pairwise

__all__ = ["global_reaching_centrality", "local_reaching_centrality"]


def _total_weight_and_exps(G, weight):
    """Validate edge weights and return scaled total weight, shift, and exponent bounds."""
    if weight is None:
        return G.size(), 0, 0, 0
    weights = []
    min_exp = None
    max_exp = None
    for _, _, w in G.edges(data=weight, default=1):
        if w is None or (isinstance(w, bool) and not w):
            raise nx.NetworkXError("edge weights must be positive")
        try:
            is_finite = math.isfinite(w)
        except (TypeError, ValueError, OverflowError) as err:
            raise nx.NetworkXError("edge weights must be positive") from err
        if not is_finite:
            raise nx.NetworkXError("edge weights must be positive")
        w = float(w)
        if not math.isfinite(w) or w <= 0:
            raise nx.NetworkXError("edge weights must be positive")
        weights.append(w)
        _, exp = math.frexp(w)
        if min_exp is None or exp < min_exp:
            min_exp = exp
        if max_exp is None or exp > max_exp:
            max_exp = exp
    if min_exp is None or max_exp is None:
        return 0.0, 0, 0, 0
    if max_exp > 500 or max_exp < -500:
        shift = -max_exp
        total_weight = sum(math.ldexp(w, shift) for w in weights)
    else:
        shift = 0
        total_weight = sum(weights)
    return total_weight, shift, min_exp, max_exp


def _distance_func(G, weight, min_exp, max_exp):
    """Return a shortest-path distance callable inverting edge weights."""
    if max_exp - min_exp > 2000:
        if G.is_multigraph():

            def as_int_distance(u, v, d):
                w = max(float(ed.get(weight, 1)) for ed in d.values())
                m, e = math.frexp(w)
                return int(math.ldexp(1.0 / m, 53)) << (max_exp - e)

        else:

            def as_int_distance(u, v, d):
                w = float(d.get(weight, 1))
                m, e = math.frexp(w)
                return int(math.ldexp(1.0 / m, 53)) << (max_exp - e)

        return as_int_distance

    exp_shift = (min_exp + max_exp) // 2
    if G.is_multigraph():

        def as_distance(u, v, d):
            w = max(float(ed.get(weight, 1)) for ed in d.values())
            m, e = math.frexp(w)
            return math.ldexp(1.0 / m, exp_shift - e)

    else:

        def as_distance(u, v, d):
            w = float(d.get(weight, 1))
            m, e = math.frexp(w)
            return math.ldexp(1.0 / m, exp_shift - e)

    return as_distance


def _average_weight(G, path, weight=None, shift=0):
    """Returns the average weight of an edge in a weighted path.

    Parameters
    ----------
    G : graph
      A networkx graph.

    path : list
      A list of vertices that define the path.

    weight : None or string, optional (default=None)
      If None, edge weights are ignored.  Then the average weight of an edge
      is assumed to be the multiplicative inverse of the length of the path.
      Otherwise holds the name of the edge attribute used as weight.
    """
    path_length = len(path) - 1
    if path_length <= 0:
        return 0
    if weight is None:
        return 1 / path_length
    if G.is_multigraph():
        if shift:
            total_weight = sum(
                math.ldexp(
                    max(float(ed.get(weight, 1)) for ed in G[i][j].values()), shift
                )
                for i, j in pairwise(path)
            )
        else:
            total_weight = sum(
                max(float(ed.get(weight, 1)) for ed in G[i][j].values())
                for i, j in pairwise(path)
            )
    elif shift:
        total_weight = sum(
            math.ldexp(float(G.edges[i, j].get(weight, 1)), shift)
            for i, j in pairwise(path)
        )
    else:
        total_weight = sum(
            float(G.edges[i, j].get(weight, 1)) for i, j in pairwise(path)
        )
    return total_weight / path_length


def _paths_max_exp(G, paths, weight):
    """Return the maximum binary exponent among edges traversed in `paths`."""
    max_exp = None
    is_multi = G.is_multigraph()
    for path in paths.values():
        for i, j in pairwise(path):
            if is_multi:
                w = max(float(ed.get(weight, 1)) for ed in G[i][j].values())
            else:
                w = float(G.edges[i, j].get(weight, 1))
            _, exp = math.frexp(w)
            if max_exp is None or exp > max_exp:
                max_exp = exp
    return max_exp


@nx._dispatchable(edge_attrs="weight")
def global_reaching_centrality(G, weight=None, normalized=True):
    """Returns the global reaching centrality of a directed graph.

    The *global reaching centrality* of a weighted directed graph is the
    average over all nodes of the difference between the local reaching
    centrality of the node and the greatest local reaching centrality of
    any node in the graph [1]_. For more information on the local
    reaching centrality, see :func:`local_reaching_centrality`.
    Informally, the local reaching centrality is the proportion of the
    graph that is reachable from the neighbors of the node.

    Parameters
    ----------
    G : DiGraph
        A networkx DiGraph.

    weight : None or string, optional (default=None)
        Attribute to use for edge weights. If ``None``, each edge weight
        is assumed to be one. A higher weight implies a stronger
        connection between nodes and a *shorter* path length.

    normalized : bool, optional (default=True)
        Whether to normalize the edge weights by the total sum of edge
        weights.

    Returns
    -------
    h : float
        The global reaching centrality of the graph.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_edge(1, 2)
    >>> G.add_edge(1, 3)
    >>> nx.global_reaching_centrality(G)
    1.0
    >>> G.add_edge(3, 2)
    >>> nx.global_reaching_centrality(G)
    0.75

    See also
    --------
    local_reaching_centrality

    References
    ----------
    .. [1] Mones, Enys, Lilla Vicsek, and Tamás Vicsek.
           "Hierarchy Measure for Complex Networks."
           *PLoS ONE* 7.3 (2012): e33799.
           https://doi.org/10.1371/journal.pone.0033799
    """
    total_weight, _, min_exp, max_exp = _total_weight_and_exps(G, weight)
    if total_weight <= 0:
        raise nx.NetworkXError("Size of G must be positive")
    # If provided, weights must be interpreted as connection strength
    # (so higher weights are more likely to be chosen). However, the
    # shortest path algorithms in NetworkX assume the provided "weight"
    # is actually a distance (so edges with higher weight are less
    # likely to be chosen). Therefore we need to invert the weights when
    # computing shortest paths.
    #
    # If weight is None, we leave it as-is so that the shortest path
    # algorithm can use a faster, unweighted algorithm.
    if weight is not None:
        as_distance = _distance_func(G, weight, min_exp, max_exp)
        shortest_paths = dict(nx.shortest_path(G, weight=as_distance))
    else:
        shortest_paths = dict(nx.shortest_path(G))

    centrality = local_reaching_centrality
    # TODO This can be trivially parallelized.
    lrc = [
        centrality(G, node, paths=paths, weight=weight, normalized=normalized)
        for node, paths in shortest_paths.items()
    ]

    max_lrc = max(lrc)
    if max_lrc > 1e150 or (0 < max_lrc < 1e-150):
        shift = -math.frexp(max_lrc)[1]
        val = sum(math.ldexp(max_lrc - c, shift) for c in lrc) / (len(G) - 1)
        try:
            return math.ldexp(val, -shift)
        except OverflowError:
            return sys.float_info.max
    return sum(max_lrc - c for c in lrc) / (len(G) - 1)


@nx._dispatchable(edge_attrs="weight")
def local_reaching_centrality(G, v, paths=None, weight=None, normalized=True):
    """Returns the local reaching centrality of a node in a directed
    graph.

    The *local reaching centrality* of a node in a directed graph is the
    proportion of other nodes reachable from that node [1]_.

    Parameters
    ----------
    G : DiGraph
        A NetworkX DiGraph.

    v : node
        A node in the directed graph `G`.

    paths : dictionary (default=None)
        If this is not `None` it must be a dictionary representation
        of single-source shortest paths, as computed by, for example,
        :func:`networkx.shortest_path` with source node `v`. Use this
        keyword argument if you intend to invoke this function many
        times but don't want the paths to be recomputed each time.

    weight : None or string, optional (default=None)
        Attribute to use for edge weights.  If `None`, each edge weight
        is assumed to be one. A higher weight implies a stronger
        connection between nodes and a *shorter* path length.

    normalized : bool, optional (default=True)
        Whether to normalize the edge weights by the total sum of edge
        weights.

    Returns
    -------
    h : float
        The local reaching centrality of the node ``v`` in the graph
        ``G``.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_edges_from([(1, 2), (1, 3)])
    >>> nx.local_reaching_centrality(G, 3)
    0.0
    >>> G.add_edge(3, 2)
    >>> nx.local_reaching_centrality(G, 3)
    0.5

    See also
    --------
    global_reaching_centrality

    References
    ----------
    .. [1] Mones, Enys, Lilla Vicsek, and Tamás Vicsek.
           "Hierarchy Measure for Complex Networks."
           *PLoS ONE* 7.3 (2012): e33799.
           https://doi.org/10.1371/journal.pone.0033799
    """
    total_weight, shift, min_exp, max_exp = _total_weight_and_exps(G, weight)
    # Corner case: graph with single node containing a self-loop
    if total_weight > 0 and len(G) == 1:
        raise nx.NetworkXError(
            "local_reaching_centrality of a single node with self-loop not well-defined"
        )
    if total_weight <= 0 or len(G) <= 1:
        raise nx.NetworkXError("Size of G must be positive")
    if paths is None:
        if weight is not None:
            # Interpret weights as lengths.
            as_distance = _distance_func(G, weight, min_exp, max_exp)
            paths = nx.shortest_path(G, source=v, weight=as_distance)
        else:
            paths = nx.shortest_path(G, source=v)
    # If the graph is unweighted, simply return the proportion of nodes
    # reachable from the source node ``v``.
    if weight is None and G.is_directed():
        return (len(paths) - 1) / (len(G) - 1)
    if normalized and weight is not None:
        norm = total_weight / G.size()
        avgw = (
            _average_weight(G, path, weight=weight, shift=shift)
            for path in paths.values()
        )
        sum_avg_weight = sum(avgw) / norm
        return sum_avg_weight / (len(G) - 1)
    if weight is not None and (max_exp > 500 or min_exp < -500):
        path_max_exp = _paths_max_exp(G, paths, weight)
        if path_max_exp is not None and (path_max_exp > 500 or path_max_exp < -500):
            local_shift = -path_max_exp
            avgw = (
                _average_weight(G, path, weight=weight, shift=local_shift)
                for path in paths.values()
            )
            val = sum(avgw) / (len(G) - 1)
            try:
                return math.ldexp(val, -local_shift)
            except OverflowError:
                return sys.float_info.max
    # TODO This can be trivially parallelized.
    avgw = (_average_weight(G, path, weight=weight) for path in paths.values())
    return sum(avgw) / (len(G) - 1)
