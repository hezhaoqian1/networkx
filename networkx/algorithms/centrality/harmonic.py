"""Functions for computing the harmonic centrality of a graph."""

from functools import partial

import networkx as nx
from networkx.algorithms.shortest_paths.generic import _reversed_weight
from networkx.algorithms.shortest_paths.weighted import (
    _unwrap_check_cost,
    _weight_function,
)

__all__ = ["harmonic_centrality"]


def _unwrap_scalar(value):
    if type(value) in (int, float) or value is None:
        return value
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    return value


def _unwrap_weight(G, weight):
    if weight is None:
        return None
    weight_fn = _weight_function(G, weight)

    def _wrapped(u, v, d):
        w = weight_fn(u, v, d)
        tw = type(w)
        if tw is float:
            if w != w:
                return None
        elif tw is not int:
            if w is None:
                return None
            w = _unwrap_check_cost(w)
            if w is None:
                return None
        if w < 0:
            raise ValueError("Contradictory paths found: negative weights?")
        return w

    if not callable(weight):
        setattr(_wrapped, "_nx_internal_weight", True)
    return _wrapped


@nx._dispatchable(edge_attrs="distance")
def harmonic_centrality(G, nbunch=None, distance=None, sources=None):
    r"""Compute harmonic centrality for nodes.

    Harmonic centrality [1]_ of a node `u` is the sum of the reciprocal
    of the shortest path distances from all other nodes to `u`

    .. math::

        C(u) = \sum_{v \neq u} \frac{1}{d(v, u)}

    where `d(v, u)` is the shortest-path distance between `v` and `u`.

    If `sources` is given as an argument, the returned harmonic centrality
    values are calculated as the sum of the reciprocals of the shortest
    path distances from the nodes specified in `sources` to `u` instead
    of from all nodes to `u`.

    Notice that higher values indicate higher centrality.

    Parameters
    ----------
    G : graph
      A NetworkX graph

    nbunch : container (default: all nodes in G)
      Container of nodes for which harmonic centrality values are calculated.

    sources : container (default: all nodes in G)
      Container of nodes `v` over which reciprocal distances are computed.
      Nodes not in `G` are silently ignored.

    distance : edge attribute key, optional (default=None)
      Use the specified edge attribute as the edge distance in shortest
      path calculations.  If `None`, then each edge will have distance equal to 1.

    Returns
    -------
    nodes : dictionary
      Dictionary of nodes with harmonic centrality as the value.

    Raises
    ------
    ValueError
      If `distance` is not None and any traversed edge has a negative weight.

    See Also
    --------
    betweenness_centrality, load_centrality, eigenvector_centrality,
    degree_centrality, closeness_centrality

    Notes
    -----
    If the 'distance' keyword is set to an edge attribute key then the
    shortest-path length will be computed using Dijkstra's algorithm with
    that edge attribute as the edge weight.

    References
    ----------
    .. [1] Boldi, Paolo, and Sebastiano Vigna. "Axioms for centrality."
           Internet Mathematics 10.3-4 (2014): 222-262.
    """

    nbunch = set(G.nbunch_iter(nbunch) if nbunch is not None else G.nodes)
    centrality = {u: 0 for u in nbunch}
    if not nbunch:
        return centrality

    sources = set(G.nbunch_iter(sources) if sources is not None else G.nodes)
    if not sources:
        return centrality

    transposed = False
    if len(nbunch) < len(sources):
        transposed = True
        nbunch, sources = sources, nbunch
        if nx.is_directed(G):
            G = nx.reverse(G, copy=False)
        if callable(distance):
            distance = _reversed_weight(distance)

    spl = partial(nx.shortest_path_length, G, weight=_unwrap_weight(G, distance))
    for v in sources:
        dist = spl(v)
        for u, d_uv in dist.items():
            # Ignore self-loops and edges with 0 weight
            if d_uv != 0 and u in nbunch:
                target = v if transposed else u
                inv = 1 / _unwrap_scalar(d_uv)
                try:
                    centrality[target] += inv
                except TypeError:
                    centrality[target] = float(centrality[target]) + float(inv)

    return centrality
