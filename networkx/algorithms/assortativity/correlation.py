"""Node assortativity coefficients and correlation measures."""

import math
from decimal import Decimal
from fractions import Fraction
from numbers import Integral

import networkx as nx
from networkx.algorithms.assortativity.mixing import (
    attribute_mixing_matrix,
    degree_mixing_dict,
    mixing_dict,
)
from networkx.algorithms.assortativity.pairs import node_attribute_xy, node_degree_xy
from networkx.utils import dict_to_numpy_array

__all__ = [
    "degree_pearson_correlation_coefficient",
    "degree_assortativity_coefficient",
    "attribute_assortativity_coefficient",
    "numeric_assortativity_coefficient",
]


_NAN = float("nan")
_DEC_HIGH_SCALE = Decimal("1e150")
_DEC_LOW_SCALE = Decimal("1e-150")


def _gt_magnitude(a, b):
    """Compare non-negative magnitudes without triggering ``decimal.FloatOperation``."""
    if isinstance(a, Decimal) and isinstance(b, float):
        return a > Decimal.from_float(b)
    if isinstance(a, float) and isinstance(b, Decimal):
        return Decimal.from_float(a) > b
    return a > b


def _is_extreme_scale(val):
    """Return True if positive magnitude ``val`` exceeds float64-safe scale bounds."""
    if isinstance(val, Decimal):
        return val > _DEC_HIGH_SCALE or (0 < val < _DEC_LOW_SCALE)
    return val > 1e150 or 0 < val < 1e-150


def _to_exact_or_float(w):
    """Preserve exact int/Decimal/Fraction; convert other scalars to float."""
    t = type(w)
    if t is int:
        return w
    if t is float:
        return _NAN if math.isnan(w) else w
    if isinstance(w, Decimal):
        if not w.is_finite():
            return _NAN if w.is_nan() else float(w)
        return w
    if isinstance(w, Fraction):
        return w
    if isinstance(w, Integral):
        return int(w)
    fw = float(w)
    return _NAN if math.isnan(fw) else fw


def _safe_float(w):
    if type(w) is float:
        return w
    try:
        return float(w)
    except OverflowError:
        return math.inf if w > 0 else -math.inf


def _div_to_float(w, scale):
    """Return ``float(w / scale)`` across exact and float types without overflow."""
    tw, ts = type(w), type(scale)
    if tw is ts:
        return float(w / scale)
    if (tw is int or tw is Decimal) and (ts is int or ts is Decimal):
        return float(w / scale)
    if (tw is int or tw is Fraction) and (ts is int or ts is Fraction):
        return float(w / scale)
    if isinstance(w, Decimal) or isinstance(scale, Decimal):
        dw = (
            w
            if isinstance(w, Decimal)
            else (
                Decimal.from_float(w)
                if isinstance(w, float)
                else Decimal(w.numerator) / Decimal(w.denominator)
            )
        )
        ds = (
            scale
            if isinstance(scale, Decimal)
            else (
                Decimal.from_float(scale)
                if isinstance(scale, float)
                else Decimal(scale.numerator) / Decimal(scale.denominator)
            )
        )
        return float(dw / ds)
    fw = Fraction(w) if isinstance(w, float) else w
    fs = Fraction(scale) if isinstance(scale, float) else scale
    return float(fw / fs)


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
        max_abs = 0
        has_exact = False
        has_nonfinite = False
        for u in node_set:
            if is_multigraph:
                for dd in adj[u].values():
                    for ed in dd.values():
                        w = _to_exact_or_float(ed.get(weight, 1))
                        if type(w) is float:
                            aw = abs(w)
                            if not math.isfinite(aw):
                                has_nonfinite = True
                            elif not has_nonfinite and _gt_magnitude(aw, max_abs):
                                max_abs = aw
                        else:
                            has_exact = True
                            aw = abs(w)
                            if not has_nonfinite and _gt_magnitude(aw, max_abs):
                                max_abs = aw
            else:
                for dd in adj[u].values():
                    w = _to_exact_or_float(dd.get(weight, 1))
                    if type(w) is float:
                        aw = abs(w)
                        if not math.isfinite(aw):
                            has_nonfinite = True
                        elif not has_nonfinite and _gt_magnitude(aw, max_abs):
                            max_abs = aw
                    else:
                        has_exact = True
                        aw = abs(w)
                        if not has_nonfinite and _gt_magnitude(aw, max_abs):
                            max_abs = aw

        exact_scale = None
        shift = 0
        if not has_nonfinite and max_abs > 0:
            if not has_exact:
                shift = -math.frexp(max_abs)[1]
            elif _is_extreme_scale(max_abs):
                exact_scale = max_abs
            else:
                shift = -math.frexp(float(max_abs))[1]

        dmap = {}
        for u in node_set:
            total = 0.0
            if is_multigraph:
                for nbr, dd in adj[u].items():
                    factor = 2 if (not is_directed and nbr == u) else 1
                    for ed in dd.values():
                        w = _to_exact_or_float(ed.get(weight, 1))
                        if has_nonfinite:
                            sw = _safe_float(w)
                        elif exact_scale is not None:
                            sw = _div_to_float(w, exact_scale)
                        else:
                            fw = float(w)
                            sw = math.ldexp(fw, shift) if shift else fw
                        total += sw * factor
            else:
                for nbr, dd in adj[u].items():
                    factor = 2 if (not is_directed and nbr == u) else 1
                    w = _to_exact_or_float(dd.get(weight, 1))
                    if has_nonfinite:
                        sw = _safe_float(w)
                    elif exact_scale is not None:
                        sw = _div_to_float(w, exact_scale)
                    else:
                        fw = float(w)
                        sw = math.ldexp(fw, shift) if shift else fw
                    total += sw * factor
            dmap[u] = _NAN if math.isnan(total) else total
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
    d = {}
    for x, y in node_attribute_xy(G, attribute, nodes):
        vx = _to_exact_or_float(x)
        vy = _to_exact_or_float(y)
        if (type(vx) is float and not math.isfinite(vx)) or (
            type(vy) is float and not math.isfinite(vy)
        ):
            return float("nan")
        if vx not in d:
            d[vx] = {}
        if vy not in d:
            d[vy] = {}
        d[vx][vy] = d[vx].get(vy, 0) + 1
    if not d:
        return float("nan")
    mapping = {v: i for i, v in enumerate(d)}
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
    import numpy as np

    M = np.asarray(M, dtype=np.float64)
    if M.size == 0:
        return float("nan")
    total = float(M.sum())
    if total == 0.0 or not math.isfinite(total):
        return float("nan")
    if total != 1.0:
        M = M / total
    s = float((M @ M).sum())
    if not math.isfinite(s) or 1.0 - s == 0.0:
        return float("nan")
    t = float(M.trace())
    r = (t - s) / (1.0 - s)
    return float(r)


def _scale_numeric_axis(vals, np):
    if len(vals) < 2:
        return None
    has_exact = False
    max_abs = 0
    for v in vals:
        if type(v) is float:
            aw = abs(v)
            if not math.isfinite(aw):
                return None
            if _gt_magnitude(aw, max_abs):
                max_abs = aw
        else:
            has_exact = True
            aw = abs(v)
            if _gt_magnitude(aw, max_abs):
                max_abs = aw

    v0 = vals[0]
    if all(v == v0 for v in vals):
        return None

    if not has_exact:
        arr = np.asarray(vals, dtype=np.float64)
        if max_abs > 0.0:
            arr = np.ldexp(arr, -math.frexp(max_abs)[1])
        return arr

    if all(type(v) is int or isinstance(v, Fraction) for v in vals):
        shifted = [v - v0 for v in vals]
        max_s = max(abs(s) for s in shifted)
        if max_s == 0:
            return None
        if _is_extreme_scale(max_s):
            return np.asarray(
                [_div_to_float(s, max_s) for s in shifted], dtype=np.float64
            )
        arr = np.asarray([float(s) for s in shifted], dtype=np.float64)
        return np.ldexp(arr, -math.frexp(float(max_s))[1])
    elif all(type(v) is int or isinstance(v, Decimal) for v in vals):
        try:
            shifted_dec = [v - v0 for v in vals]
            max_sd = max(abs(s) for s in shifted_dec)
        except ArithmeticError:
            pass
        else:
            if max_sd == 0:
                return None
            if _is_extreme_scale(max_sd):
                return np.asarray(
                    [_div_to_float(s, max_sd) for s in shifted_dec], dtype=np.float64
                )
            arr = np.asarray([float(s) for s in shifted_dec], dtype=np.float64)
            return np.ldexp(arr, -math.frexp(float(max_sd))[1])

    if _is_extreme_scale(max_abs):
        return np.asarray([_div_to_float(v, max_abs) for v in vals], dtype=np.float64)
    arr = np.asarray([float(v) for v in vals], dtype=np.float64)
    if max_abs > 0:
        arr = np.ldexp(arr, -math.frexp(float(max_abs))[1])
    return arr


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

    p = M.sum(axis=1)
    q = M.sum(axis=0)
    row_mask = p > 0
    col_mask = q > 0
    if not np.any(row_mask) or not np.any(col_mask):
        return float("nan")

    idx_to_val = [None] * M.shape[0]
    for val, idx in mapping.items():
        idx_to_val[idx] = _to_exact_or_float(val)

    row_vals = [idx_to_val[i] for i in np.flatnonzero(row_mask)]
    col_vals = [idx_to_val[i] for i in np.flatnonzero(col_mask)]
    x_row = _scale_numeric_axis(row_vals, np)
    x_col = _scale_numeric_axis(col_vals, np)
    if x_row is None or x_col is None:
        return float("nan")

    p_row = p[row_mask]
    q_col = q[col_mask]
    M_sub = M[np.ix_(row_mask, col_mask)]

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
