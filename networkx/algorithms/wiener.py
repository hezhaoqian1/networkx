"""Functions related to the Wiener Index of a graph.

The Wiener Index is a topological measure of a graph
related to the distance between nodes and their degree.
The Schultz Index and Gutman Index are similar measures.
They are used categorize molecules via the network of
atoms connected by chemical bonds. The indices are
correlated with functional aspects of the molecules.

References
----------
.. [1] `Wikipedia: Wiener Index <https://en.wikipedia.org/wiki/Wiener_index>`_
.. [2] M.V. Diudeaa and I. Gutman, Wiener-Type Topological Indices,
       Croatica Chemica Acta, 71 (1998), 21-51.
       https://hrcak.srce.hr/132323
"""

import math
from fractions import Fraction

import networkx as nx
from networkx.algorithms.shortest_paths.weighted import _weight_function

__all__ = ["wiener_index", "schultz_index", "gutman_index", "hyper_wiener_index"]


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
        return _unwrap_scalar(weight_fn(u, v, d))

    if not callable(weight):
        setattr(_wrapped, "_nx_internal_weight", True)
    return _wrapped


def _add_undirected_term(total, float_small, float_half, val):
    if type(val) is float:
        if math.isfinite(val) and abs(val) >= 1.0:
            half_val = math.ldexp(val, -1)
            return (
                total,
                float_small,
                half_val if float_half is None else float_half + half_val,
            )
        return (
            total,
            val if float_small is None else float_small + val,
            float_half,
        )
    return total + val, float_small, float_half


def _finalize_undirected_total(
    total, float_small=None, float_half=None, *, halved=False
):
    if not halved:
        if type(total) is int:
            try:
                base_total = float(total)
            except OverflowError:
                base_total = total
        else:
            base_total = total
    elif type(total) is int:
        try:
            base_total = total / 2
        except OverflowError:
            base_total = total // 2 if total % 2 == 0 else Fraction(total, 2)
    else:
        base_total = total / 2
    if float_small is None and float_half is None:
        return base_total
    if float_small is None:
        float_total = float_half
    elif float_half is None:
        float_total = float_small / 2 if halved else float_small
    else:
        float_total = float_half + (float_small / 2 if halved else float_small)
    try:
        return float_total + base_total
    except OverflowError:
        if not math.isfinite(float_total):
            return float_total
        return float("inf") if base_total > 0 else float("-inf")


@nx._dispatchable(edge_attrs="weight")
def wiener_index(G, weight=None):
    """Returns the Wiener index of the given graph.

    The *Wiener index* of a graph is the sum of the shortest-path
    (weighted) distances between each pair of reachable nodes.
    For pairs of nodes in undirected graphs, only one orientation
    of the pair is counted.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or None, optional (default: None)
        If None, every edge has weight 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        The edge weights are used to computing shortest-path distances.

    Returns
    -------
    number
        The Wiener index of the graph `G`.

    Raises
    ------
    NetworkXError
        If the graph `G` is not connected.

    Notes
    -----
    If a pair of nodes is not reachable, the distance is assumed to be
    infinity. This means that for graphs that are not
    strongly-connected, this function returns ``inf``.

    The Wiener index is not usually defined for directed graphs, however
    this function uses the natural generalization of the Wiener index to
    directed graphs.

    Examples
    --------
    The Wiener index of the (unweighted) complete graph on *n* nodes
    equals the number of pairs of the *n* nodes, since each pair of
    nodes is at distance one::

        >>> n = 10
        >>> G = nx.complete_graph(n)
        >>> nx.wiener_index(G) == n * (n - 1) / 2
        True

    Graphs that are not strongly-connected have infinite Wiener index::

        >>> G = nx.empty_graph(2)
        >>> nx.wiener_index(G)
        inf

    References
    ----------
    .. [1] `Wikipedia: Wiener Index <https://en.wikipedia.org/wiki/Wiener_index>`_
    """
    connected = nx.is_strongly_connected(G) if G.is_directed() else nx.is_connected(G)
    if not connected:
        return float("inf")

    n = len(G)
    total = 0
    spl_weight = _unwrap_weight(G, weight)
    if G.is_directed():
        float_total = None
        for _, nbrs in nx.shortest_path_length(G, weight=spl_weight):
            if len(nbrs) < n:
                return float("inf")
            for val in map(_unwrap_scalar, nbrs.values()):
                if type(val) is float:
                    float_total = val if float_total is None else float_total + val
                else:
                    total += val
        if float_total is None:
            return total
        try:
            return float_total + total
        except OverflowError:
            if not math.isfinite(float_total):
                return float_total
            return float("inf") if total > 0 else float("-inf")

    # Sum each unordered pair once for symmetric weights to avoid factor-of-2
    # float overflow when the true Wiener index is finite (<= DBL_MAX).
    if not callable(weight):
        seen = set()
        float_total = None
        for u, nbrs in nx.shortest_path_length(G, weight=spl_weight):
            if len(nbrs) < n:
                return float("inf")
            for v in seen:
                val = _unwrap_scalar(nbrs[v])
                if type(val) is float:
                    float_total = val if float_total is None else float_total + val
                else:
                    total += val
            seen.add(u)
        return _finalize_undirected_total(total, float_half=float_total)

    float_small = None
    float_half = None
    for _, nbrs in nx.shortest_path_length(G, weight=spl_weight):
        if len(nbrs) < n:
            return float("inf")
        for dist in map(_unwrap_scalar, nbrs.values()):
            total, float_small, float_half = _add_undirected_term(
                total, float_small, float_half, dist
            )
    return _finalize_undirected_total(total, float_small, float_half, halved=True)


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def schultz_index(G, weight=None):
    r"""Returns the Schultz Index (of the first kind) of `G`

    The *Schultz Index* [3]_ of a graph is the sum over all node pairs of
    distances times the sum of degrees. Consider an undirected graph `G`.
    For each node pair ``(u, v)`` compute ``dist(u, v) * (deg(u) + deg(v)``
    where ``dist`` is the shortest path length between two nodes and ``deg``
    is the degree of a node.

    The Schultz Index is the sum of these quantities over all (unordered)
    pairs of nodes.

    Parameters
    ----------
    G : NetworkX graph
        The undirected graph of interest.
    weight : string or None, optional (default: None)
        If None, every edge has weight 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        The edge weights are used to computing shortest-path distances.

    Returns
    -------
    number
        The first kind of Schultz Index of the graph `G`.

    Examples
    --------
    The Schultz Index of the (unweighted) complete graph on *n* nodes
    equals the number of pairs of the *n* nodes times ``2 * (n - 1)``,
    since each pair of nodes is at distance one and the sum of degree
    of two nodes is ``2 * (n - 1)``.

    >>> n = 10
    >>> G = nx.complete_graph(n)
    >>> nx.schultz_index(G) == (n * (n - 1) / 2) * (2 * (n - 1))
    True

    Graph that is disconnected

    >>> nx.schultz_index(nx.empty_graph(2))
    inf

    References
    ----------
    .. [1] I. Gutman, Selected properties of the Schultz molecular topological index,
           J. Chem. Inf. Comput. Sci. 34 (1994), 1087–1089.
           https://doi.org/10.1021/ci00021a009
    .. [2] M.V. Diudeaa and I. Gutman, Wiener-Type Topological Indices,
           Croatica Chemica Acta, 71 (1998), 21-51.
           https://hrcak.srce.hr/132323
    .. [3] H. P. Schultz, Topological organic chemistry. 1.
           Graph theory and topological indices of alkanes,i
           J. Chem. Inf. Comput. Sci. 29 (1989), 239–257.

    """
    if not nx.is_connected(G):
        return float("inf")

    n = len(G)
    d = dict(G.degree)
    total = 0
    spl_weight = _unwrap_weight(G, weight)
    if not callable(weight):
        seen = set()
        float_total = None
        for u, info in nx.shortest_path_length(G, weight=spl_weight):
            if len(info) < n:
                return float("inf")
            du = d[u]
            for v in seen:
                val = _unwrap_scalar(info[v]) * (du + d[v])
                if type(val) is float:
                    float_total = val if float_total is None else float_total + val
                else:
                    total += val
            seen.add(u)
        return _finalize_undirected_total(total, float_half=float_total)

    float_small = None
    float_half = None
    for u, info in nx.shortest_path_length(G, weight=spl_weight):
        if len(info) < n:
            return float("inf")
        du = d[u]
        for v, dist in info.items():
            total, float_small, float_half = _add_undirected_term(
                total, float_small, float_half, _unwrap_scalar(dist) * (du + d[v])
            )
    return _finalize_undirected_total(total, float_small, float_half, halved=True)


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def gutman_index(G, weight=None):
    r"""Returns the Gutman Index for the graph `G`.

    The *Gutman Index* measures the topology of networks, especially for molecule
    networks of atoms connected by bonds [1]_. It is also called the Schultz Index
    of the second kind [2]_.

    Consider an undirected graph `G` with node set ``V``.
    The Gutman Index of a graph is the sum over all (unordered) pairs of nodes
    of nodes ``(u, v)``, with distance ``dist(u, v)`` and degrees ``deg(u)``
    and ``deg(v)``, of ``dist(u, v) * deg(u) * deg(v)``

    Parameters
    ----------
    G : NetworkX graph

    weight : string or None, optional (default: None)
        If None, every edge has weight 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        The edge weights are used to computing shortest-path distances.

    Returns
    -------
    number
        The Gutman Index of the graph `G`.

    Examples
    --------
    The Gutman Index of the (unweighted) complete graph on *n* nodes
    equals the number of pairs of the *n* nodes times ``(n - 1) * (n - 1)``,
    since each pair of nodes is at distance one and the product of degree of two
    vertices is ``(n - 1) * (n - 1)``.

    >>> n = 10
    >>> G = nx.complete_graph(n)
    >>> nx.gutman_index(G) == (n * (n - 1) / 2) * ((n - 1) * (n - 1))
    True

    Graphs that are disconnected

    >>> G = nx.empty_graph(2)
    >>> nx.gutman_index(G)
    inf

    References
    ----------
    .. [1] M.V. Diudeaa and I. Gutman, Wiener-Type Topological Indices,
           Croatica Chemica Acta, 71 (1998), 21-51.
           https://hrcak.srce.hr/132323
    .. [2] I. Gutman, Selected properties of the Schultz molecular topological index,
           J. Chem. Inf. Comput. Sci. 34 (1994), 1087–1089.
           https://doi.org/10.1021/ci00021a009

    """
    if not nx.is_connected(G):
        return float("inf")

    n = len(G)
    d = dict(G.degree)
    total = 0
    spl_weight = _unwrap_weight(G, weight)
    if not callable(weight):
        seen = set()
        float_total = None
        for u, vinfo in nx.shortest_path_length(G, weight=spl_weight):
            if len(vinfo) < n:
                return float("inf")
            du = d[u]
            for v in seen:
                val = _unwrap_scalar(vinfo[v]) * (du * d[v])
                if type(val) is float:
                    float_total = val if float_total is None else float_total + val
                else:
                    total += val
            seen.add(u)
        return _finalize_undirected_total(total, float_half=float_total)

    float_small = None
    float_half = None
    for u, vinfo in nx.shortest_path_length(G, weight=spl_weight):
        if len(vinfo) < n:
            return float("inf")
        du = d[u]
        for v, dist in vinfo.items():
            total, float_small, float_half = _add_undirected_term(
                total, float_small, float_half, _unwrap_scalar(dist) * (du * d[v])
            )
    return _finalize_undirected_total(total, float_small, float_half, halved=True)


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def hyper_wiener_index(G, weight=None):
    r"""Returns the Hyper-Wiener index of the graph `G`.

    The Hyper-Wiener index of a connected graph `G` is defined as

    .. math::
        WW(G) = \frac{1}{2} \sum_{u,v \in V(G)} (d(u,v) + d(u,v)^2)

    where ``d(u, v)`` is the shortest-path distance between nodes ``u`` and ``v``.

    Parameters
    ----------
    G : NetworkX graph
        An undirected, connected graph.

    weight : string or None, optional (default: None)
        The edge attribute to use for calculating shortest-path distances.
        If None, all edges are considered to have a weight of 1.

    Returns
    -------
    float
        The Hyper-Wiener index of the graph G.
        Returns float("inf") if the graph is not connected.

    References
    ----------
    .. [1] M. Randić, "Novel molecular descriptor for structure-property studies,"
           Chemical Physics Letters, vol. 211, pp. 478-483, 1993.
    .. [2] `Wikipedia: Hyper-Wiener Index <https://en.wikipedia.org/wiki/Hyper-Wiener_index>`_

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> nx.hyper_wiener_index(G)
    30.0

    >>> G = nx.cycle_graph(4)
    >>> nx.hyper_wiener_index(G)
    20.0
    """
    if not nx.is_connected(G):
        return float("inf")

    n = len(G)
    total = 0
    spl_weight = _unwrap_weight(G, weight)
    if not callable(weight):
        seen = set()
        float_total = None
        for u, lengths in nx.shortest_path_length(G, weight=spl_weight):
            if len(lengths) < n:
                return float("inf")
            for v in seen:
                dist = _unwrap_scalar(lengths[v])
                val = dist + dist * dist
                if type(val) is float:
                    float_total = val if float_total is None else float_total + val
                else:
                    total += val
            seen.add(u)
        return _finalize_undirected_total(total, float_half=float_total)

    float_small = None
    float_half = None
    for _, lengths in nx.shortest_path_length(G, weight=spl_weight):
        if len(lengths) < n:
            return float("inf")
        for dist in map(_unwrap_scalar, lengths.values()):
            total, float_small, float_half = _add_undirected_term(
                total, float_small, float_half, dist + dist * dist
            )
    return _finalize_undirected_total(total, float_small, float_half, halved=True)
