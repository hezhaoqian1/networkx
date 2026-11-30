"""Node assortativity coefficients and correlation measures."""

import math

import networkx as nx
from networkx.algorithms.assortativity.mixing import (
    attribute_mixing_dict,
    attribute_mixing_matrix,
    degree_mixing_dict,
    mixing_dict,
)
from networkx.algorithms.assortativity.pairs import node_degree_xy
from networkx.utils import dict_to_numpy_array

__all__ = [
    "degree_pearson_correlation_coefficient",
    "degree_assortativity_coefficient",
    "attribute_assortativity_coefficient",
    "numeric_assortativity_coefficient",
]


def _weighted_degree_xy(G, x, y, weight, nodes):
    """Yield scaled float ``(degree, degree)`` pairs for weighted graphs."""
    is_directed = G.is_directed()
    is_multigraph = G.is_multigraph()
    if is_directed:
        adj_map = {"out": G.succ, "in": G.pred}
        _ = adj_map[x]
        _ = adj_map[y]
        kinds = {x, y}
    else:
        adj_map = {"deg": G.adj}
        kinds = {"deg"}

    node_set = set(G) if nodes is None else set(G.nbunch_iter(nodes))
    if not node_set:
        return

    deg_maps = {}
    for kind in kinds:
        adj = adj_map[kind]
        max_abs = 0.0
        for u in node_set:
            if is_multigraph:
                for dd in adj[u].values():
                    for ed in dd.values():
                        aw = abs(float(ed.get(weight, 1)))
                        if math.isnan(aw) or aw > max_abs:
                            max_abs = aw
            else:
                for dd in adj[u].values():
                    aw = abs(float(dd.get(weight, 1)))
                    if math.isnan(aw) or aw > max_abs:
                        max_abs = aw

        shift = (
            -math.frexp(max_abs)[1] if (max_abs > 0.0 and math.isfinite(max_abs)) else 0
        )

        dmap = {}
        for u in node_set:
            total = 0.0
            if is_multigraph:
                for nbr, dd in adj[u].items():
                    factor = 2 if (not is_directed and nbr == u) else 1
                    for ed in dd.values():
                        w = float(ed.get(weight, 1))
                        total += (math.ldexp(w, shift) if shift else w) * factor
            else:
                for nbr, dd in adj[u].items():
                    factor = 2 if (not is_directed and nbr == u) else 1
                    w = float(dd.get(weight, 1))
                    total += (math.ldexp(w, shift) if shift else w) * factor
            dmap[u] = total
        deg_maps[kind] = dmap

    xmap = deg_maps[x] if is_directed else deg_maps["deg"]
    ymap = deg_maps[y] if is_directed else deg_maps["deg"]

    for u in node_set:
        degu = xmap[u]
        if is_multigraph:
            for v, keys in G.adj[u].items():
                if v in node_set:
                    degv = ymap[v]
                    for _ in keys:
                        yield degu, degv
        else:
            for v in G.adj[u]:
                if v in node_set:
                    yield degu, ymap[v]


@nx._dispatchable(edge_attrs="weight")
def degree_assortativity_coefficient(G, x="out", y="in", weight=None, nodes=None):
    """Compute degree assortativity of graph.

    Assortativity measures the similarity of connections
    in the graph with respect to the node degree.

    Parameters
    ----------
    G : NetworkX graph

    x : string ('in','out')
       The degree type for source node (directed graphs only).

    y : string ('in','out')
       The degree type for target node (directed graphs only).

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used
       as a weight.  If None, then each edge has weight 1.
       The degree is the sum of the edge weights adjacent to the node.

    nodes : list or iterable (optional)
        Compute degree assortativity only for nodes in container.
        The default is all nodes.

    Returns
    -------
    r : float
       Assortativity of graph by degree.

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> r = nx.degree_assortativity_coefficient(G)
    >>> print(f"{r:3.1f}")
    -0.5

    See Also
    --------
    attribute_assortativity_coefficient
    numeric_assortativity_coefficient
    degree_mixing_dict
    degree_mixing_matrix

    Notes
    -----
    This computes Eq. (21) in Ref. [1]_ , where e is the joint
    probability distribution (mixing matrix) of the degrees.  If G is
    directed than the matrix e is the joint probability of the
    user-specified degree type for the source and target.

    References
    ----------
    .. [1] M. E. J. Newman, Mixing patterns in networks,
       Physical Review E, 67 026126, 2003
    .. [2] Foster, J.G., Foster, D.V., Grassberger, P. & Paczuski, M.
       Edge direction and the structure of networks, PNAS 107, 10815-20 (2010).
    """
    if weight is None:
        if nodes is not None:
            nodes = set(G.nbunch_iter(nodes))
        d = degree_mixing_dict(G, x=x, y=y, nodes=nodes, weight=None)
    else:
        d = mixing_dict(_weighted_degree_xy(G, x, y, weight, nodes))

    if not d:
        return float("nan")
    mapping = {k: i for i, k in enumerate(d)}
    M = dict_to_numpy_array(d, mapping=mapping)
    return _numeric_ac(M, mapping=mapping)


@nx._dispatchable(edge_attrs="weight")
def degree_pearson_correlation_coefficient(G, x="out", y="in", weight=None, nodes=None):
    """Compute degree assortativity of graph.

    Assortativity measures the similarity of connections
    in the graph with respect to the node degree.

    This is the same as degree_assortativity_coefficient but uses the
    potentially faster scipy.stats.pearsonr function.

    Parameters
    ----------
    G : NetworkX graph

    x : string ('in','out')
       The degree type for source node (directed graphs only).

    y : string ('in','out')
       The degree type for target node (directed graphs only).

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used
       as a weight.  If None, then each edge has weight 1.
       The degree is the sum of the edge weights adjacent to the node.

    nodes : list or iterable (optional)
        Compute pearson correlation of degrees only for specified nodes.
        The default is all nodes.

    Returns
    -------
    r : float
       Assortativity of graph by degree.

    Examples
    --------
    >>> G = nx.path_graph(4)
    >>> r = nx.degree_pearson_correlation_coefficient(G)
    >>> print(f"{r:3.1f}")
    -0.5

    Notes
    -----
    This calls scipy.stats.pearsonr.

    Returns ``nan`` if the graph has fewer than two ``(degree, degree)``
    pairs, since the Pearson correlation coefficient is undefined in
    that case.

    References
    ----------
    .. [1] M. E. J. Newman, Mixing patterns in networks
           Physical Review E, 67 026126, 2003
    .. [2] Foster, J.G., Foster, D.V., Grassberger, P. & Paczuski, M.
       Edge direction and the structure of networks, PNAS 107, 10815-20 (2010).
    """
    import numpy as np
    import scipy as sp

    if weight is None:
        xy = list(node_degree_xy(G, x=x, y=y, nodes=nodes, weight=None))
    else:
        xy = list(_weighted_degree_xy(G, x, y, weight, nodes))
    if len(xy) < 2:
        return float("nan")
    x_vals, y_vals = zip(*xy)
    return float(
        sp.stats.pearsonr(
            np.asarray(x_vals, dtype=np.float64),
            np.asarray(y_vals, dtype=np.float64),
        )[0]
    )


@nx._dispatchable(node_attrs="attribute")
def attribute_assortativity_coefficient(G, attribute, nodes=None):
    """Compute assortativity for node attributes.

    Assortativity measures the similarity of connections
    in the graph with respect to the given attribute.

    Parameters
    ----------
    G : NetworkX graph

    attribute : string
        Node attribute key

    nodes : list or iterable (optional)
        Compute attribute assortativity for nodes in container.
        The default is all nodes.

    Returns
    -------
    r: float
       Assortativity of graph for given attribute

    Examples
    --------
    >>> G = nx.Graph()
    >>> G.add_nodes_from([0, 1], color="red")
    >>> G.add_nodes_from([2, 3], color="blue")
    >>> G.add_edges_from([(0, 1), (2, 3)])
    >>> print(nx.attribute_assortativity_coefficient(G, "color"))
    1.0

    Notes
    -----
    This computes Eq. (2) in Ref. [1]_ , (trace(M)-sum(M^2))/(1-sum(M^2)),
    where M is the joint probability distribution (mixing matrix)
    of the specified attribute.

    References
    ----------
    .. [1] M. E. J. Newman, Mixing patterns in networks,
       Physical Review E, 67 026126, 2003
    """
    M = attribute_mixing_matrix(G, attribute, nodes)
    return attribute_ac(M)


@nx._dispatchable(node_attrs="attribute")
def numeric_assortativity_coefficient(G, attribute, nodes=None):
    """Compute assortativity for numerical node attributes.

    Assortativity measures the similarity of connections
    in the graph with respect to the given numeric attribute.

    Parameters
    ----------
    G : NetworkX graph

    attribute : string
        Node attribute key.

    nodes : list or iterable (optional)
        Compute numeric assortativity only for attributes of nodes in
        container. The default is all nodes.

    Returns
    -------
    r: float
       Assortativity of graph for given attribute

    Examples
    --------
    >>> G = nx.Graph()
    >>> G.add_nodes_from([0, 1], size=2)
    >>> G.add_nodes_from([2, 3], size=3)
    >>> G.add_edges_from([(0, 1), (2, 3)])
    >>> print(nx.numeric_assortativity_coefficient(G, "size"))
    1.0

    Notes
    -----
    This computes Eq. (21) in Ref. [1]_ , which is the Pearson correlation
    coefficient of the specified (scalar valued) attribute across edges.

    References
    ----------
    .. [1] M. E. J. Newman, Mixing patterns in networks
           Physical Review E, 67 026126, 2003
    """
    d = attribute_mixing_dict(G, attribute, nodes)
    if not d:
        return float("nan")
    vals = set(d)
    for inner in d.values():
        vals.update(inner)
    mapping = {v: i for i, v in enumerate(vals)}
    M = dict_to_numpy_array(d, mapping=mapping)
    return _numeric_ac(M, mapping)


def attribute_ac(M):
    """Compute assortativity for attribute matrix M.

    Parameters
    ----------
    M : numpy.ndarray
        2D ndarray representing the attribute mixing matrix.

    Notes
    -----
    This computes Eq. (2) in Ref. [1]_ , (trace(e)-sum(e^2))/(1-sum(e^2)),
    where e is the joint probability distribution (mixing matrix)
    of the specified attribute.

    References
    ----------
    .. [1] M. E. J. Newman, Mixing patterns in networks,
       Physical Review E, 67 026126, 2003
    """
    if M.sum() != 1.0:
        M = M / M.sum()
    s = (M @ M).sum()
    t = M.trace()
    r = (t - s) / (1 - s)
    return float(r)


def _numeric_ac(M, mapping):
    # M is a 2D numpy array
    # numeric assortativity coefficient, pearsonr
    import numpy as np

    M = np.asarray(M, dtype=np.float64)
    if M.size == 0:
        return float("nan")
    total = float(M.sum())
    if total == 0.0 or not math.isfinite(total):
        return float("nan")
    if total != 1.0:
        M = M / total

    x = np.empty(M.shape[0], dtype=np.float64)
    for val, idx in mapping.items():
        x[idx] = float(val)

    p = M.sum(axis=1)
    q = M.sum(axis=0)
    row_mask = p > 0
    col_mask = q > 0
    if not np.any(row_mask) or not np.any(col_mask):
        return float("nan")

    x_row = x[row_mask]
    p_row = p[row_mask]
    x_col = x[col_mask]
    q_col = q[col_mask]
    M_sub = M[np.ix_(row_mask, col_mask)]

    if (
        x_row.size < 2
        or x_col.size < 2
        or np.all(x_row == x_row[0])
        or np.all(x_col == x_col[0])
    ):
        return float("nan")

    max_x = float(np.max(np.abs(x_row)))
    if max_x > 0.0 and math.isfinite(max_x):
        x_row = np.ldexp(x_row, -math.frexp(max_x)[1])
    max_y = float(np.max(np.abs(x_col)))
    if max_y > 0.0 and math.isfinite(max_y):
        x_col = np.ldexp(x_col, -math.frexp(max_y)[1])

    dx = x_row - float(p_row @ x_row)
    dy = x_col - float(q_col @ x_col)

    max_dx = float(np.max(np.abs(dx)))
    max_dy = float(np.max(np.abs(dy)))
    if max_dx == 0.0 or max_dy == 0.0:
        return float("nan")
    if math.isfinite(max_dx):
        dx = np.ldexp(dx, -math.frexp(max_dx)[1])
    if math.isfinite(max_dy):
        dy = np.ldexp(dy, -math.frexp(max_dy)[1])

    var_x = float(p_row @ (dx * dx))
    var_y = float(q_col @ (dy * dy))
    if var_x <= 0.0 or var_y <= 0.0:
        return float("nan")

    cov = float(dx @ (M_sub @ dy))
    r = cov / math.sqrt(var_x * var_y)
    if r > 1.0:
        r = 1.0
    elif r < -1.0:
        r = -1.0
    return float(r)
