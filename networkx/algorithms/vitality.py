"""
Vitality measures.
"""

import math
from decimal import Decimal
from fractions import Fraction
from functools import partial
from numbers import Integral, Real

import networkx as nx

__all__ = ["closeness_vitality"]


def _is_nan(x):
    if isinstance(x, Decimal):
        return x.is_nan()
    return bool(x != x)


def _is_finite(x):
    if isinstance(x, (int, Fraction)):
        return True
    if isinstance(x, Decimal):
        return x.is_finite()
    if type(x) is float:
        return math.isfinite(x)
    return bool(x == x and x != math.inf and x != -math.inf)


def _unwrap_scalar(x):
    if type(x) in (int, float, Decimal, Fraction):
        return x
    for _ in range(8):
        if getattr(x, "ndim", None) != 0:
            break
        item = getattr(x, "item", None)
        if not callable(item):
            break
        unwrapped = item()
        if unwrapped is x or (
            type(unwrapped) is type(x)
            and getattr(getattr(x, "dtype", None), "kind", None) != "O"
        ):
            x = unwrapped
            break
        x = unwrapped
        if type(x) in (int, float, Decimal, Fraction):
            return x
    if isinstance(x, Integral):
        return x if type(x) is bool else int(x)
    dtype = getattr(x, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", None) == "f":
        itemsize = getattr(dtype, "itemsize", None)
        if itemsize is not None and itemsize <= 8:
            return float(x)
        if x != x or x == math.inf or x == -math.inf:
            return float(x)
        try:
            f = float(x)
        except OverflowError:
            return x
        if math.isfinite(f) and x == f:
            return f
        return x
    if isinstance(x, Real) and not isinstance(x, (Decimal, Fraction)):
        if x != x or x == math.inf or x == -math.inf:
            return float(x)
        try:
            f = float(x)
        except OverflowError:
            return x
        if math.isfinite(f) and (
            not callable(getattr(x, "as_integer_ratio", None)) or x == f
        ):
            return f
        return x
    return x


def _can_convert_to_fraction(x):
    return isinstance(x, (int, float, Decimal, Fraction)) or callable(
        getattr(x, "as_integer_ratio", None)
    )


def _to_fraction(x):
    if isinstance(x, (int, float, Decimal, Fraction)):
        return Fraction(x)
    return Fraction(*x.as_integer_ratio())


def _subtract_vitality(before, after):
    before = _unwrap_scalar(before)
    after = _unwrap_scalar(after)
    if _is_nan(before) or _is_nan(after):
        return math.nan
    before_fin = _is_finite(before)
    after_fin = _is_finite(after)
    if not before_fin or not after_fin:
        if not before_fin and not after_fin:
            if (before > 0) == (after > 0):
                return math.nan
            return math.inf if before > 0 else -math.inf
        if not before_fin:
            return math.inf if before > 0 else -math.inf
        return -math.inf if after > 0 else math.inf
    if isinstance(before, Decimal) and isinstance(after, float):
        return before - Decimal.from_float(after)
    if isinstance(before, float) and isinstance(after, Decimal):
        return Decimal.from_float(before) - after
    if isinstance(before, Fraction) and isinstance(after, float):
        return before - Fraction(after)
    if isinstance(before, float) and isinstance(after, Fraction):
        return Fraction(before) - after
    if isinstance(before, Decimal) and isinstance(after, Fraction):
        return Fraction(before) - after
    if isinstance(before, Fraction) and isinstance(after, Decimal):
        return before - Fraction(after)
    if (
        (
            not isinstance(before, (int, float, Decimal, Fraction))
            or not isinstance(after, (int, float, Decimal, Fraction))
        )
        and type(before) is not type(after)
        and _can_convert_to_fraction(before)
        and _can_convert_to_fraction(after)
    ):
        return _to_fraction(before) - _to_fraction(after)
    try:
        return before - after
    except OverflowError:
        return _to_fraction(before) - _to_fraction(after)


@nx._dispatchable(edge_attrs="weight")
def closeness_vitality(G, node=None, weight=None, wiener_index=None):
    """Returns the closeness vitality for nodes in the graph.

    The *closeness vitality* of a node, defined in Section 3.6.2 of [1],
    is the change in the sum of distances between all node pairs when
    excluding that node.

    Parameters
    ----------
    G : NetworkX graph
        A strongly-connected graph.

    weight : string
        The name of the edge attribute used as weight. This is passed
        directly to the :func:`~networkx.wiener_index` function.

    node : object
        If specified, only the closeness vitality for this node will be
        returned. Otherwise, a dictionary mapping each node to its
        closeness vitality will be returned.

    Other parameters
    ----------------
    wiener_index : number
        If you have already computed the Wiener index of the graph
        `G`, you can provide that value here. Otherwise, it will be
        computed for you.

    Returns
    -------
    dictionary or float
        If `node` is None, this function returns a dictionary
        with nodes as keys and closeness vitality as the
        value. Otherwise, it returns only the closeness vitality for the
        specified `node`.

        The closeness vitality of a node may be negative infinity if
        removing that node would disconnect the graph.

    Examples
    --------
    >>> G = nx.cycle_graph(3)
    >>> nx.closeness_vitality(G)
    {0: 2.0, 1: 2.0, 2: 2.0}

    See Also
    --------
    closeness_centrality

    References
    ----------
    .. [1] Ulrik Brandes, Thomas Erlebach (eds.).
           *Network Analysis: Methodological Foundations*.
           Springer, 2005.
           <http://books.google.com/books?id=TTNhSm7HYrIC>

    """
    if node is not None and node not in G:
        raise nx.NodeNotFound(f"Node {node} is not in G")
    if len(G) == 0:
        return {}
    if wiener_index is None:
        wiener_index = nx.wiener_index(G, weight=weight)
    else:
        wiener_index = _unwrap_scalar(wiener_index)
    if node is not None:
        if len(G) == 1:
            after = 0.0
        else:
            after = nx.wiener_index(G.subgraph(set(G) - {node}), weight=weight)
        return _subtract_vitality(wiener_index, after)
    vitality = partial(closeness_vitality, G, weight=weight, wiener_index=wiener_index)
    return {v: vitality(node=v) for v in G}
