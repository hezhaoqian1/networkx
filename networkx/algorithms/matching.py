"""Functions for computing and verifying matchings in a graph."""

import decimal
import sys
from decimal import Decimal
from fractions import Fraction
from itertools import repeat
from math import frexp, isfinite, isnan
from numbers import Integral, Real

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = [
    "is_matching",
    "is_maximal_matching",
    "is_perfect_matching",
    "max_weight_matching",
    "min_weight_matching",
    "maximal_matching",
]


@not_implemented_for("multigraph")
@not_implemented_for("directed")
@nx._dispatchable
def maximal_matching(G):
    r"""Find a maximal matching in the graph.

    A matching is a subset of edges in which no node occurs more than once.
    A maximal matching cannot add more edges and still be a matching.

    Parameters
    ----------
    G : NetworkX graph
        Undirected graph

    Returns
    -------
    matching : set
        A maximal matching of the graph.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)])
    >>> sorted(nx.maximal_matching(G))
    [(1, 2), (3, 5)]

    Notes
    -----
    The algorithm greedily selects a maximal matching M of the graph G
    (i.e. no superset of M exists). It runs in $O(|E|)$ time.
    """
    matching = set()
    nodes = set()
    for edge in G.edges():
        # If the edge isn't covered, add it to the matching
        # then remove neighborhood of u and v from consideration.
        u, v = edge
        if u not in nodes and v not in nodes and u != v:
            matching.add(edge)
            nodes.update(edge)
    return matching


def matching_dict_to_set(matching):
    """Converts matching dict format to matching set format

    Converts a dictionary representing a matching (as returned by
    :func:`max_weight_matching`) to a set representing a matching (as
    returned by :func:`maximal_matching`).

    In the definition of maximal matching adopted by NetworkX,
    self-loops are not allowed, so the provided dictionary is expected
    to never have any mapping from a key to itself. However, the
    dictionary is expected to have mirrored key/value pairs, for
    example, key ``u`` with value ``v`` and key ``v`` with value ``u``.

    """
    edges = set()
    for edge in matching.items():
        u, v = edge
        if (v, u) in edges or edge in edges:
            continue
        if u == v:
            raise nx.NetworkXError(f"Selfloops cannot appear in matchings {edge}")
        edges.add(edge)
    return edges


def _validate_matching(G, matching):
    """Validate that `matching` is a valid matching of `G`.

    Returns ``(is_valid, nodes)`` where ``nodes`` is the set of matched nodes
    when ``is_valid`` is True.
    """
    nodes = set()
    valid = True
    if isinstance(matching, dict):
        seen_mirrors = set()
        for u, v in matching.items():
            if u not in G or v not in G:
                raise nx.NetworkXError(
                    f"matching contains edge {(u, v)} with node not in G"
                )
            if not valid:
                continue
            if u == v:
                valid = False
                continue
            if v in matching and matching[v] == u:
                if (v, u) in seen_mirrors:
                    continue
                if not (G.has_edge(u, v) or G.has_edge(v, u)):
                    valid = False
                    continue
                seen_mirrors.add((u, v))
            elif not G.has_edge(u, v):
                valid = False
                continue
            if u in nodes or v in nodes:
                valid = False
                continue
            nodes.add(u)
            nodes.add(v)
        return valid, nodes

    for edge in matching:
        if len(edge) != 2:
            raise nx.NetworkXError(f"matching has non-2-tuple edge {edge}")
        u, v = edge
        if u not in G or v not in G:
            raise nx.NetworkXError(f"matching contains edge {edge} with node not in G")
        if not valid:
            continue
        if u == v or not G.has_edge(u, v) or u in nodes or v in nodes:
            valid = False
            continue
        nodes.update(edge)
    return valid, nodes


@nx._dispatchable
def is_matching(G, matching):
    """Return True if ``matching`` is a valid matching of ``G``

    A *matching* in a graph is a set of edges in which no two distinct
    edges share a common endpoint. Each node is incident to at most one
    edge in the matching. The edges are said to be independent.

    Parameters
    ----------
    G : NetworkX graph

    matching : dict or set
        A dictionary or set representing a matching. If a dictionary, it
        must have ``matching[u] == v`` and ``matching[v] == u`` for each
        edge ``(u, v)`` in the matching. If a set, it must have elements
        of the form ``(u, v)``, where ``(u, v)`` is an edge in the
        matching.

    Returns
    -------
    bool
        Whether the given set or dictionary represents a valid matching
        in the graph.

    Raises
    ------
    NetworkXError
        If the proposed matching has an edge to a node not in G.
        Or if the matching is not a collection of 2-tuple edges.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)])
    >>> nx.is_maximal_matching(G, {1: 3, 2: 4})  # using dict to represent matching
    True

    >>> nx.is_matching(G, {(1, 3), (2, 4)})  # using set to represent matching
    True

    """
    return _validate_matching(G, matching)[0]


@nx._dispatchable
def is_maximal_matching(G, matching):
    """Return True if ``matching`` is a maximal matching of ``G``

    A *maximal matching* in a graph is a matching in which adding any
    edge would cause the set to no longer be a valid matching.

    Parameters
    ----------
    G : NetworkX graph

    matching : dict or set
        A dictionary or set representing a matching. If a dictionary, it
        must have ``matching[u] == v`` and ``matching[v] == u`` for each
        edge ``(u, v)`` in the matching. If a set, it must have elements
        of the form ``(u, v)``, where ``(u, v)`` is an edge in the
        matching.

    Returns
    -------
    bool
        Whether the given set or dictionary represents a valid maximal
        matching in the graph.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (2, 3), (3, 4), (3, 5)])
    >>> nx.is_maximal_matching(G, {(1, 2), (3, 4)})
    True

    """
    # If the given set is not a matching, then it is not a maximal matching.
    valid, nodes = _validate_matching(G, matching)
    if not valid:
        return False
    # A matching is maximal if adding any new edge from G to it
    # causes the resulting set to match some node twice.
    # Be careful to check for adding selfloops
    return all(
        v in nodes or u == v
        for u, nbrs in G.adj.items()
        if u not in nodes
        for v in nbrs
    )


@nx._dispatchable
def is_perfect_matching(G, matching):
    """Return True if ``matching`` is a perfect matching for ``G``

    A *perfect matching* in a graph is a matching in which exactly one edge
    is incident upon each vertex.

    Parameters
    ----------
    G : NetworkX graph

    matching : dict or set
        A dictionary or set representing a matching. If a dictionary, it
        must have ``matching[u] == v`` and ``matching[v] == u`` for each
        edge ``(u, v)`` in the matching. If a set, it must have elements
        of the form ``(u, v)``, where ``(u, v)`` is an edge in the
        matching.

    Returns
    -------
    bool
        Whether the given set or dictionary represents a valid perfect
        matching in the graph.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5), (4, 6)])
    >>> my_match = {1: 2, 3: 5, 4: 6}
    >>> nx.is_perfect_matching(G, my_match)
    True

    """
    valid, nodes = _validate_matching(G, matching)
    return valid and len(nodes) == len(G)


@not_implemented_for("multigraph")
@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def min_weight_matching(G, weight="weight"):
    """Compute a minimum-weight maximum-cardinality matching of `G`.

    The minimum-weight maximum-cardinality matching is the matching
    that has the minimum weight among all maximum-cardinality matchings.

    Use the maximum-weight algorithm with negated edge weights.

    A matching is a subset of edges in which no node occurs more than once.
    The weight of a matching is the sum of the weights of its edges.
    A maximal matching cannot add more edges and still be a matching.
    The cardinality of a matching is the number of matched edges.

    This method replaces the edge weights with their negatives:

    new_weight = -edge_weight

    then runs :func:`max_weight_matching` with ``maxcardinality=True``.
    Among all maximum-cardinality matchings, maximizing the sum of negated
    weights is equivalent to minimizing the sum of the original weights while
    avoiding floating-point overflow and cancellation from shifting weights.

    Read the documentation of `max_weight_matching` for more information.

    Parameters
    ----------
    G : NetworkX graph
      Undirected graph

    weight : string, optional (default='weight')
       Edge data key corresponding to the edge weight.
       If key not found, uses 1 as weight.

    Returns
    -------
    matching : set
        A minimal weight matching of the graph.

    See Also
    --------
    max_weight_matching
    """
    edges = []
    for u, v, w in G.edges(data=weight, default=1):
        if u == v:
            continue
        w = _unwrap_scalar(w)
        if _is_nan(w):
            edges.append((u, v, float("nan") if isinstance(w, Decimal) else w))
        else:
            edges.append((u, v, w.copy_negate() if isinstance(w, Decimal) else -w))

    if not edges:
        return set()

    InvG = nx.Graph()
    InvG.add_weighted_edges_from(edges, weight=weight)
    return max_weight_matching(InvG, maxcardinality=True, weight=weight)


_INF = float("inf")
_MAX_EXACT_FLOAT_INT = 1 << 53
_MAX_EXACT_DEC_EXP = 1000


def _unwrap_scalar(x):
    t = type(x)
    if t is int or t is float:
        return x
    if getattr(x, "ndim", None) == 0 and callable(getattr(x, "item", None)):
        x = x.item()
        t = type(x)
    if t is int or t is float:
        return x
    if isinstance(x, Integral):
        return int(x)
    return x


def _is_nan(x):
    t = type(x)
    if t is int:
        return False
    if t is float:
        return x != x
    return x.is_nan() if isinstance(x, Decimal) else bool(x != x)


def _coerce_cmp(other):
    """Coerce a scalar comparison RHS to ``(inf_coeff, fin)``, ``None`` for NaN,
    or ``NotImplemented`` for unsupported types.
    """
    t = type(other)
    if t is int:
        return (0, other)
    if t is float:
        if other != other:
            return None
        if other == _INF:
            return (1, 0)
        if other == -_INF:
            return (-1, 0)
        return (0, other)
    if isinstance(other, Fraction):
        return (0, other)
    if isinstance(other, Decimal):
        if other.is_nan():
            return None
        if other.is_infinite():
            return (1, 0) if other > 0 else (-1, 0)
        return (0, Fraction(other))
    if isinstance(other, Integral):
        return (0, int(other))
    if isinstance(other, Real):
        f = float(other)
        if isnan(f):
            return None
        if f == _INF:
            return (1, 0)
        if f == -_INF:
            return (-1, 0)
        return (0, f)
    return NotImplemented


def _fin_add(a, b):
    if _is_nan(a) or _is_nan(b):
        return float("nan")
    return a + b


def _fin_sub(a, b):
    if _is_nan(a) or _is_nan(b):
        return float("nan")
    return a - b


class _InfWeight:
    """Exact lexicographic scalar ``inf * M + fin`` as ``M -> +inf``.

    Used internally by :func:`max_weight_matching` only when a graph contains
    ``+inf`` or ``-inf`` edge weights, avoiding numeric Big-M overflow and
    floating-point precision loss.
    """

    __slots__ = ("inf", "fin")

    def __init__(self, inf, fin):
        self.inf = inf
        self.fin = fin

    def __bool__(self):
        return bool(self.inf or self.fin)

    def __neg__(self):
        sf = self.fin
        if type(sf) is float or type(sf) is int:
            return _InfWeight(-self.inf, -sf)
        return _InfWeight(-self.inf, float("nan") if _is_nan(sf) else -sf)

    def __add__(self, other):
        if type(other) is _InfWeight:
            sf = self.fin
            of = other.fin
            if (type(sf) is float and type(of) is float) or (
                type(sf) is int and type(of) is int
            ):
                return _InfWeight(self.inf + other.inf, sf + of)
            return _InfWeight(self.inf + other.inf, _fin_add(sf, of))
        if type(other) is int:
            sf = self.fin
            if type(sf) is float or type(sf) is int:
                return _InfWeight(self.inf, sf + other)
            return _InfWeight(self.inf, _fin_add(sf, other))
        if isinstance(other, (int, float, Fraction)):
            return _InfWeight(self.inf, _fin_add(self.fin, other))
        if isinstance(other, Decimal):
            other_fin = float("nan") if other.is_nan() else Fraction(other)
            return _InfWeight(self.inf, _fin_add(self.fin, other_fin))
        return NotImplemented

    def __radd__(self, other):
        if type(other) is int:
            sf = self.fin
            if type(sf) is float or type(sf) is int:
                return _InfWeight(self.inf, other + sf)
            return _InfWeight(self.inf, _fin_add(other, sf))
        if isinstance(other, (int, float, Fraction)):
            return _InfWeight(self.inf, _fin_add(other, self.fin))
        if isinstance(other, Decimal):
            other_fin = float("nan") if other.is_nan() else Fraction(other)
            return _InfWeight(self.inf, _fin_add(other_fin, self.fin))
        return NotImplemented

    def __sub__(self, other):
        if type(other) is _InfWeight:
            sf = self.fin
            of = other.fin
            if (type(sf) is float and type(of) is float) or (
                type(sf) is int and type(of) is int
            ):
                return _InfWeight(self.inf - other.inf, sf - of)
            return _InfWeight(self.inf - other.inf, _fin_sub(sf, of))
        if type(other) is int:
            sf = self.fin
            if type(sf) is float or type(sf) is int:
                return _InfWeight(self.inf, sf - other)
            return _InfWeight(self.inf, _fin_sub(sf, other))
        if isinstance(other, (int, float, Fraction)):
            return _InfWeight(self.inf, _fin_sub(self.fin, other))
        if isinstance(other, Decimal):
            other_fin = float("nan") if other.is_nan() else Fraction(other)
            return _InfWeight(self.inf, _fin_sub(self.fin, other_fin))
        return NotImplemented

    def __rsub__(self, other):
        if type(other) is int:
            sf = self.fin
            if type(sf) is float or type(sf) is int:
                return _InfWeight(-self.inf, other - sf)
            return _InfWeight(-self.inf, _fin_sub(other, sf))
        if isinstance(other, (int, float, Fraction)):
            return _InfWeight(-self.inf, _fin_sub(other, self.fin))
        if isinstance(other, Decimal):
            other_fin = float("nan") if other.is_nan() else Fraction(other)
            return _InfWeight(-self.inf, _fin_sub(other_fin, self.fin))
        return NotImplemented

    def __mul__(self, other):
        if type(other) is int:
            sf = self.fin
            if type(sf) is float or type(sf) is int:
                return _InfWeight(self.inf * other, sf * other)
            fin_mul = float("nan") if _is_nan(sf) else sf * other
            return _InfWeight(self.inf * other, fin_mul)
        if isinstance(other, int):
            fin_mul = float("nan") if _is_nan(self.fin) else self.fin * other
            return _InfWeight(self.inf * other, fin_mul)
        return NotImplemented

    def __rmul__(self, other):
        if type(other) is int:
            sf = self.fin
            if type(sf) is float or type(sf) is int:
                return _InfWeight(other * self.inf, other * sf)
            fin_mul = float("nan") if _is_nan(sf) else other * sf
            return _InfWeight(other * self.inf, fin_mul)
        if isinstance(other, int):
            fin_mul = float("nan") if _is_nan(self.fin) else other * self.fin
            return _InfWeight(other * self.inf, fin_mul)
        return NotImplemented

    def __floordiv__(self, other):
        if isinstance(other, int):
            return _InfWeight(self.inf // other, self.fin // other)
        return NotImplemented

    def __mod__(self, other):
        if isinstance(other, int):
            return _InfWeight(self.inf % other, self.fin % other)
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, (int, float, Fraction)):
            if _is_nan(other):
                return _InfWeight(0, float("nan"))
            si = self.inf
            if other == 2 and type(si) is int and (si & 1) == 0:
                inf_div = si >> 1
            elif type(other) is int and type(si) is int and si % other == 0:
                inf_div = si // other
            else:
                q_inf = Fraction(si) / Fraction(other)
                inf_div = q_inf.numerator if q_inf.denominator == 1 else q_inf
            sf = self.fin
            if type(sf) is float:
                fin_div = float("nan") if sf != sf else sf / other
            elif _is_nan(sf):
                fin_div = float("nan")
            else:
                fin_div = Fraction(sf) / Fraction(other)
            return _InfWeight(inf_div, fin_div)
        return NotImplemented

    def __eq__(self, other):
        sf = self.fin
        if type(other) is _InfWeight:
            of = other.fin
            if type(sf) is float and type(of) is float:
                if sf != sf or of != of:
                    return False
                return self.inf == other.inf and sf == of
            if type(sf) is int and type(of) is int:
                return self.inf == other.inf and sf == of
            if _is_nan(sf) or _is_nan(of):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            if isinstance(of, Decimal):
                of = Fraction(of)
            return self.inf == other.inf and sf == of
        if type(other) is int:
            if type(sf) is float:
                return False if sf != sf else (self.inf == 0 and sf == other)
            if type(sf) is int:
                return self.inf == 0 and sf == other
            if _is_nan(sf):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            return self.inf == 0 and sf == other
        coerced = _coerce_cmp(other)
        if coerced is NotImplemented:
            return NotImplemented
        if coerced is None or _is_nan(sf):
            return False
        if isinstance(sf, Decimal):
            sf = Fraction(sf)
        return self.inf == coerced[0] and sf == coerced[1]

    def __lt__(self, other):
        sf = self.fin
        if type(other) is _InfWeight:
            of = other.fin
            if type(sf) is float and type(of) is float:
                if sf != sf or of != of:
                    return False
                si = self.inf
                oi = other.inf
                return si < oi or (si == oi and sf < of)
            if type(sf) is int and type(of) is int:
                si = self.inf
                oi = other.inf
                return si < oi or (si == oi and sf < of)
            if _is_nan(sf) or _is_nan(of):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            if isinstance(of, Decimal):
                of = Fraction(of)
            return (self.inf, sf) < (other.inf, of)
        if type(other) is int:
            if type(sf) is float:
                if sf != sf:
                    return False
                si = self.inf
                return si < 0 or (si == 0 and sf < other)
            if type(sf) is int:
                si = self.inf
                return si < 0 or (si == 0 and sf < other)
            if _is_nan(sf):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            return (self.inf, sf) < (0, other)
        coerced = _coerce_cmp(other)
        if coerced is NotImplemented:
            return NotImplemented
        if coerced is None or _is_nan(sf):
            return False
        if isinstance(sf, Decimal):
            sf = Fraction(sf)
        return (self.inf, sf) < coerced

    def __le__(self, other):
        sf = self.fin
        if type(other) is _InfWeight:
            of = other.fin
            if type(sf) is float and type(of) is float:
                if sf != sf or of != of:
                    return False
                si = self.inf
                oi = other.inf
                return si < oi or (si == oi and sf <= of)
            if type(sf) is int and type(of) is int:
                si = self.inf
                oi = other.inf
                return si < oi or (si == oi and sf <= of)
            if _is_nan(sf) or _is_nan(of):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            if isinstance(of, Decimal):
                of = Fraction(of)
            return (self.inf, sf) <= (other.inf, of)
        if type(other) is int:
            if type(sf) is float:
                if sf != sf:
                    return False
                si = self.inf
                return si < 0 or (si == 0 and sf <= other)
            if type(sf) is int:
                si = self.inf
                return si < 0 or (si == 0 and sf <= other)
            if _is_nan(sf):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            return (self.inf, sf) <= (0, other)
        coerced = _coerce_cmp(other)
        if coerced is NotImplemented:
            return NotImplemented
        if coerced is None or _is_nan(sf):
            return False
        if isinstance(sf, Decimal):
            sf = Fraction(sf)
        return (self.inf, sf) <= coerced

    def __gt__(self, other):
        sf = self.fin
        if type(other) is _InfWeight:
            of = other.fin
            if type(sf) is float and type(of) is float:
                if sf != sf or of != of:
                    return False
                si = self.inf
                oi = other.inf
                return si > oi or (si == oi and sf > of)
            if type(sf) is int and type(of) is int:
                si = self.inf
                oi = other.inf
                return si > oi or (si == oi and sf > of)
            if _is_nan(sf) or _is_nan(of):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            if isinstance(of, Decimal):
                of = Fraction(of)
            return (self.inf, sf) > (other.inf, of)
        if type(other) is int:
            if type(sf) is float:
                if sf != sf:
                    return False
                si = self.inf
                return si > 0 or (si == 0 and sf > other)
            if type(sf) is int:
                si = self.inf
                return si > 0 or (si == 0 and sf > other)
            if _is_nan(sf):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            return (self.inf, sf) > (0, other)
        coerced = _coerce_cmp(other)
        if coerced is NotImplemented:
            return NotImplemented
        if coerced is None or _is_nan(sf):
            return False
        if isinstance(sf, Decimal):
            sf = Fraction(sf)
        return (self.inf, sf) > coerced

    def __ge__(self, other):
        sf = self.fin
        if type(other) is _InfWeight:
            of = other.fin
            if type(sf) is float and type(of) is float:
                if sf != sf or of != of:
                    return False
                si = self.inf
                oi = other.inf
                return si > oi or (si == oi and sf >= of)
            if type(sf) is int and type(of) is int:
                si = self.inf
                oi = other.inf
                return si > oi or (si == oi and sf >= of)
            if _is_nan(sf) or _is_nan(of):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            if isinstance(of, Decimal):
                of = Fraction(of)
            return (self.inf, sf) >= (other.inf, of)
        if type(other) is int:
            if type(sf) is float:
                if sf != sf:
                    return False
                si = self.inf
                return si > 0 or (si == 0 and sf >= other)
            if type(sf) is int:
                si = self.inf
                return si > 0 or (si == 0 and sf >= other)
            if _is_nan(sf):
                return False
            if isinstance(sf, Decimal):
                sf = Fraction(sf)
            return (self.inf, sf) >= (0, other)
        coerced = _coerce_cmp(other)
        if coerced is NotImplemented:
            return NotImplemented
        if coerced is None or _is_nan(sf):
            return False
        if isinstance(sf, Decimal):
            sf = Fraction(sf)
        return (self.inf, sf) >= coerced


def _to_exact_fin(wt):
    """Convert a finite non-integer weight to an exact Fraction, preserving NaN."""
    if isinstance(wt, (int, Fraction)):
        return Fraction(wt)
    if isinstance(wt, Decimal):
        return float("nan") if wt.is_nan() else Fraction(wt)
    if isinstance(wt, float):
        return wt if isnan(wt) else Fraction(wt)
    try:
        f = float(wt)
    except (TypeError, ValueError):
        return wt
    return f if isnan(f) else Fraction(f)


@not_implemented_for("multigraph")
@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def max_weight_matching(G, maxcardinality=False, weight="weight"):
    """Compute a maximum-weighted matching of G.

    A matching is a subset of edges in which no node occurs more than once.
    The weight of a matching is the sum of the weights of its edges.
    A maximal matching cannot add more edges and still be a matching.
    The cardinality of a matching is the number of matched edges.

    Parameters
    ----------
    G : NetworkX graph
      Undirected graph

    maxcardinality : bool, optional (default=False)
       If maxcardinality is True, compute the maximum-cardinality matching
       with maximum weight among all maximum-cardinality matchings.

    weight : string, optional (default='weight')
       Edge data key corresponding to the edge weight.
       If key not found, uses 1 as weight.


    Returns
    -------
    matching : set
        A maximal matching of the graph.

     Examples
    --------
    >>> G = nx.Graph()
    >>> edges = [(1, 2, 6), (1, 3, 2), (2, 3, 1), (2, 4, 7), (3, 5, 9), (4, 5, 3)]
    >>> G.add_weighted_edges_from(edges)
    >>> sorted(nx.max_weight_matching(G))
    [(2, 4), (5, 3)]

    Notes
    -----
    If G has edges with weight attributes the edge data are used as
    weight values else the weights are assumed to be 1.

    This function takes time O(number_of_nodes ** 3).

    If all edge weights are integers, the algorithm uses only integer
    computations.  If floating point weights are used, the algorithm
    could return a slightly suboptimal matching due to numeric
    precision errors.

    This method is based on the "blossom" method for finding augmenting
    paths and the "primal-dual" method for finding a matching of maximum
    weight, both methods invented by Jack Edmonds [1]_.

    Bipartite graphs can also be matched using the functions present in
    :mod:`networkx.algorithms.bipartite.matching`.

    References
    ----------
    .. [1] "Efficient Algorithms for Finding Maximum Matching in Graphs",
       Zvi Galil, ACM Computing Surveys, 1986.
    """
    #
    # The algorithm is taken from "Efficient Algorithms for Finding Maximum
    # Matching in Graphs" by Zvi Galil, ACM Computing Surveys, 1986.
    # It is based on the "blossom" method for finding augmenting paths and
    # the "primal-dual" method for finding a matching of maximum weight, both
    # methods invented by Jack Edmonds.
    #
    # A C program for maximum weight matching by Ed Rothberg was used
    # extensively to validate this new code.
    #
    # Many terms used in the code comments are explained in the paper
    # by Galil. You will probably need the paper to make sense of this code.
    #

    class NoNode:
        """Dummy value which is different from any node."""

    class Blossom:
        """Representation of a non-trivial blossom or sub-blossom."""

        __slots__ = ["childs", "edges", "mybestedges"]

        # b.childs is an ordered list of b's sub-blossoms, starting with
        # the base and going round the blossom.

        # b.edges is the list of b's connecting edges, such that
        # b.edges[i] = (v, w) where v is a vertex in b.childs[i]
        # and w is a vertex in b.childs[wrap(i+1)].

        # If b is a top-level S-blossom,
        # b.mybestedges is a list of least-slack edges to neighboring
        # S-blossoms, or None if no such list has been computed yet.
        # This is used for efficient computation of delta3.

        # Generate the blossom's leaf vertices.
        def leaves(self):
            stack = [*self.childs]
            while stack:
                t = stack.pop()
                if isinstance(t, Blossom):
                    stack.extend(t.childs)
                else:
                    yield t

    # Get a list of vertices.
    gnodes = list(G)
    if not gnodes:
        return set()  # don't bother with empty graphs

    # Pre-extract non-loop edge weights, unwrapping fixed-width scalars
    # (e.g. numpy ints/floats) to Python int/float and representing
    # +/-inf via exact lexicographic _InfWeight scalars only when present.
    inf = _INF
    wt_adj = {u: {} for u in gnodes}
    allinteger = True
    has_inf = False
    has_nan = False
    has_decimal = False
    has_fraction = False
    has_float = False
    has_large_int = False
    max_abs_int = 0
    min_pos_int = 0
    dec_max_adj = None
    dec_min_exp = None
    dec_max_abs_exp = 0
    max_abs_fin = 0.0
    min_pos_fin = inf
    maxweight = 0
    for i, j, d in G.edges(data=True):
        if i == j:
            continue
        wt = _unwrap_scalar(d.get(weight, 1))
        t_wt = type(wt)
        if t_wt is int:
            if not has_inf and wt > maxweight:
                maxweight = wt
            abs_wt = -wt if wt < 0 else wt
            if abs_wt > max_abs_int:
                max_abs_int = abs_wt
            if abs_wt > 0 and (min_pos_int == 0 or abs_wt < min_pos_int):
                min_pos_int = abs_wt
            if not has_large_int and abs_wt > _MAX_EXACT_FLOAT_INT:
                has_large_int = True
        elif t_wt is float:
            if wt != wt:
                allinteger = False
                has_nan = True
            elif wt == inf or wt == -inf:
                has_inf = True
            else:
                allinteger = False
                has_float = True
                abs_wt = abs(wt)
                if abs_wt > max_abs_fin:
                    max_abs_fin = abs_wt
                if 0.0 < abs_wt < min_pos_fin:
                    min_pos_fin = abs_wt
                if not has_inf and wt > maxweight:
                    maxweight = wt
        elif _is_nan(wt):
            allinteger = False
            has_nan = True
            if isinstance(wt, Decimal):
                has_decimal = True
                wt = float("nan")
        elif wt == inf or wt == -inf:
            has_inf = True
            if isinstance(wt, Decimal):
                has_decimal = True
        else:
            allinteger = False
            if isinstance(wt, Decimal):
                has_decimal = True
                if wt:
                    adj = wt.adjusted()
                    exp = wt.as_tuple().exponent
                    if isinstance(exp, int):
                        if dec_max_adj is None or adj > dec_max_adj:
                            dec_max_adj = adj
                        if dec_min_exp is None or exp < dec_min_exp:
                            dec_min_exp = exp
                        abs_exp = max(abs(exp), abs(adj))
                        if abs_exp > dec_max_abs_exp:
                            dec_max_abs_exp = abs_exp
            elif isinstance(wt, Fraction):
                has_fraction = True
            else:
                has_float = True
                abs_wt = abs(float(wt))
                if abs_wt > max_abs_fin:
                    max_abs_fin = abs_wt
                if 0.0 < abs_wt < min_pos_fin and isfinite(abs_wt):
                    min_pos_fin = abs_wt
            if not has_inf and wt > maxweight:
                maxweight = wt
        wt_adj[i][j] = wt_adj[j][i] = wt

    safe_float_limit = sys.float_info.max / (8 * max(len(gnodes), 1))
    has_float_absorption = False
    if has_float and not has_decimal:
        if (
            max_abs_fin > safe_float_limit
            or has_large_int
            or max_abs_fin >= _MAX_EXACT_FLOAT_INT / 2
            or max_abs_int >= _MAX_EXACT_FLOAT_INT // 2
        ):
            has_float_absorption = True
        else:
            min_pos_exp = frexp(min_pos_fin)[1] if min_pos_fin < inf else None
            if min_pos_int > 0:
                int_min_exp = min_pos_int.bit_length()
                if min_pos_exp is None or int_min_exp < min_pos_exp:
                    min_pos_exp = int_min_exp
            if min_pos_exp is not None:
                max_exp = (
                    frexp(max_abs_fin)[1]
                    if max_abs_fin > 0.0 and isfinite(max_abs_fin)
                    else None
                )
                if max_abs_int > 0:
                    int_max_exp = max_abs_int.bit_length()
                    if max_exp is None or int_max_exp > max_exp:
                        max_exp = int_max_exp
                if max_exp is not None:
                    dual_scale_exp = max_exp + (2 * len(gnodes)).bit_length()
                    if dual_scale_exp - min_pos_exp >= 43:
                        has_float_absorption = True

    if has_inf or (
        has_nan
        and (
            has_decimal
            or has_fraction
            or has_large_int
            or has_float_absorption
            or max_abs_fin > safe_float_limit
        )
    ):
        use_exact_fin = (
            has_decimal
            or has_fraction
            or has_large_int
            or has_float_absorption
            or max_abs_fin > safe_float_limit
        )
        zero_fin = 0 if (allinteger or use_exact_fin) else 0.0
        maxweight = _InfWeight(0, zero_fin)
        for nbrs in wt_adj.values():
            for j, wt in nbrs.items():
                if wt == inf:
                    lw = _InfWeight(1, zero_fin)
                elif wt == -inf:
                    lw = _InfWeight(-1, zero_fin)
                elif allinteger:
                    lw = _InfWeight(0, wt)
                elif use_exact_fin:
                    lw = _InfWeight(0, _to_exact_fin(wt))
                else:
                    lw = _InfWeight(0, float(wt))
                nbrs[j] = lw
                if lw > maxweight:
                    maxweight = lw
    elif not allinteger:
        if (
            (has_fraction and not (has_decimal and has_float))
            or (has_decimal and not has_float and dec_max_abs_exp <= _MAX_EXACT_DEC_EXP)
            or (not has_decimal and has_float_absorption)
        ):
            maxweight = Fraction(0)
            for nbrs in wt_adj.values():
                for j, wt in nbrs.items():
                    ew = _to_exact_fin(wt)
                    nbrs[j] = ew
                    if ew > maxweight:
                        maxweight = ew
        elif has_decimal and not has_float:
            if max_abs_int > 0:
                int_adj = (max_abs_int.bit_length() * 30103) // 100000 + 1
                if dec_max_adj is None or int_adj > dec_max_adj:
                    dec_max_adj = int_adj
                if dec_min_exp is None or 0 < dec_min_exp:
                    dec_min_exp = 0
            if dec_max_adj is not None and dec_min_exp is not None:
                extra = len(str(len(gnodes))) + 6
                needed_prec = min(decimal.MAX_PREC, (dec_max_adj - dec_min_exp) + extra)
                needed_emax = min(decimal.MAX_EMAX, dec_max_adj + extra)
                needed_emin = max(decimal.MIN_EMIN, dec_min_exp - 6)
                dec_ctx = decimal.getcontext()
                if (
                    dec_ctx.prec < needed_prec
                    or dec_ctx.Emax < needed_emax
                    or dec_ctx.Emin > needed_emin
                ):
                    with decimal.localcontext() as ctx:
                        ctx.prec = max(ctx.prec, needed_prec)
                        ctx.Emax = max(ctx.Emax, needed_emax)
                        ctx.Emin = min(ctx.Emin, needed_emin)
                        return max_weight_matching(
                            G, maxcardinality=maxcardinality, weight=weight
                        )
            if type(maxweight) is int:
                maxweight = Decimal(maxweight)
            for nbrs in wt_adj.values():
                for j, wt in nbrs.items():
                    if type(wt) is int:
                        nbrs[j] = Decimal(wt)

    # If v is a matched vertex, mate[v] is its partner vertex.
    # If v is a single vertex, v does not occur as a key in mate.
    # Initially all vertices are single; updated during augmentation.
    mate = {}

    # If b is a top-level blossom,
    # label.get(b) is None if b is unlabeled (free),
    #                 1 if b is an S-blossom,
    #                 2 if b is a T-blossom.
    # The label of a vertex is found by looking at the label of its top-level
    # containing blossom.
    # If v is a vertex inside a T-blossom, label[v] is 2 iff v is reachable
    # from an S-vertex outside the blossom.
    # Labels are assigned during a stage and reset after each augmentation.
    label = {}

    # If b is a labeled top-level blossom,
    # labeledge[b] = (v, w) is the edge through which b obtained its label
    # such that w is a vertex in b, or None if b's base vertex is single.
    # If w is a vertex inside a T-blossom and label[w] == 2,
    # labeledge[w] = (v, w) is an edge through which w is reachable from
    # outside the blossom.
    labeledge = {}

    # If v is a vertex, inblossom[v] is the top-level blossom to which v
    # belongs.
    # If v is a top-level vertex, inblossom[v] == v since v is itself
    # a (trivial) top-level blossom.
    # Initially all vertices are top-level trivial blossoms.
    inblossom = dict(zip(gnodes, gnodes))

    # If b is a sub-blossom,
    # blossomparent[b] is its immediate parent (sub-)blossom.
    # If b is a top-level blossom, blossomparent[b] is None.
    blossomparent = dict(zip(gnodes, repeat(None)))

    # If b is a (sub-)blossom,
    # blossombase[b] is its base VERTEX (i.e. recursive sub-blossom).
    blossombase = dict(zip(gnodes, gnodes))

    # If w is a free vertex (or an unreached vertex inside a T-blossom),
    # bestedge[w] = (v, w) is the least-slack edge from an S-vertex,
    # or None if there is no such edge.
    # If b is a (possibly trivial) top-level S-blossom,
    # bestedge[b] = (v, w) is the least-slack edge to a different S-blossom
    # (v inside b), or None if there is no such edge.
    # This is used for efficient computation of delta2 and delta3.
    bestedge = {}

    # If v is a vertex,
    # dualvar[v] = 2 * u(v) where u(v) is the v's variable in the dual
    # optimization problem (if all edge weights are integers, multiplication
    # by two ensures that all values remain integers throughout the algorithm).
    # Initially, u(v) = maxweight / 2.
    dualvar = dict(zip(gnodes, repeat(maxweight)))

    # If b is a non-trivial blossom,
    # blossomdual[b] = z(b) where z(b) is b's variable in the dual
    # optimization problem.
    blossomdual = {}

    # If (v, w) in allowedge or (w, v) in allowedg, then the edge
    # (v, w) is known to have zero slack in the optimization problem;
    # otherwise the edge may or may not have zero slack.
    allowedge = {}

    # Queue of newly discovered S-vertices.
    queue = []

    # Return 2 * slack of edge (v, w) (does not work inside blossoms).
    def slack(v, w):
        return dualvar[v] + dualvar[w] - 2 * wt_adj[v][w]

    # Assign label t to the top-level blossom containing vertex w,
    # coming through an edge from vertex v.
    def assignLabel(w, t, v):
        b = inblossom[w]
        assert label.get(w) is None and label.get(b) is None
        label[w] = label[b] = t
        if v is not None:
            labeledge[w] = labeledge[b] = (v, w)
        else:
            labeledge[w] = labeledge[b] = None
        bestedge[w] = bestedge[b] = None
        if t == 1:
            # b became an S-vertex/blossom; add it(s vertices) to the queue.
            if isinstance(b, Blossom):
                queue.extend(b.leaves())
            else:
                queue.append(b)
        elif t == 2:
            # b became a T-vertex/blossom; assign label S to its mate.
            # (If b is a non-trivial blossom, its base is the only vertex
            # with an external mate.)
            base = blossombase[b]
            assignLabel(mate[base], 1, base)

    # Trace back from vertices v and w to discover either a new blossom
    # or an augmenting path. Return the base vertex of the new blossom,
    # or NoNode if an augmenting path was found.
    def scanBlossom(v, w):
        # Trace back from v and w, placing breadcrumbs as we go.
        path = []
        base = NoNode
        while v is not NoNode:
            # Look for a breadcrumb in v's blossom or put a new breadcrumb.
            b = inblossom[v]
            if label[b] & 4:
                base = blossombase[b]
                break
            assert label[b] == 1
            path.append(b)
            label[b] = 5
            # Trace one step back.
            if labeledge[b] is None:
                # The base of blossom b is single; stop tracing this path.
                assert blossombase[b] not in mate
                v = NoNode
            else:
                assert labeledge[b][0] == mate[blossombase[b]]
                v = labeledge[b][0]
                b = inblossom[v]
                assert label[b] == 2
                # b is a T-blossom; trace one more step back.
                v = labeledge[b][0]
            # Swap v and w so that we alternate between both paths.
            if w is not NoNode:
                v, w = w, v
        # Remove breadcrumbs.
        for b in path:
            label[b] = 1
        # Return base vertex, if we found one.
        return base

    # Construct a new blossom with given base, through S-vertices v and w.
    # Label the new blossom as S; set its dual variable to zero;
    # relabel its T-vertices to S and add them to the queue.
    def addBlossom(base, v, w):
        bb = inblossom[base]
        bv = inblossom[v]
        bw = inblossom[w]
        # Create blossom.
        b = Blossom()
        blossombase[b] = base
        blossomparent[b] = None
        blossomparent[bb] = b
        # Make list of sub-blossoms and their interconnecting edge endpoints.
        b.childs = path = []
        b.edges = edgs = [(v, w)]
        # Trace back from v to base.
        while bv != bb:
            # Add bv to the new blossom.
            blossomparent[bv] = b
            path.append(bv)
            edgs.append(labeledge[bv])
            assert label[bv] == 2 or (
                label[bv] == 1 and labeledge[bv][0] == mate[blossombase[bv]]
            )
            # Trace one step back.
            v = labeledge[bv][0]
            bv = inblossom[v]
        # Add base sub-blossom; reverse lists.
        path.append(bb)
        path.reverse()
        edgs.reverse()
        # Trace back from w to base.
        while bw != bb:
            # Add bw to the new blossom.
            blossomparent[bw] = b
            path.append(bw)
            edgs.append((labeledge[bw][1], labeledge[bw][0]))
            assert label[bw] == 2 or (
                label[bw] == 1 and labeledge[bw][0] == mate[blossombase[bw]]
            )
            # Trace one step back.
            w = labeledge[bw][0]
            bw = inblossom[w]
        # Set label to S.
        assert label[bb] == 1
        label[b] = 1
        labeledge[b] = labeledge[bb]
        # Set dual variable to zero.
        blossomdual[b] = 0
        # Relabel vertices.
        for v in b.leaves():
            if label[inblossom[v]] == 2:
                # This T-vertex now turns into an S-vertex because it becomes
                # part of an S-blossom; add it to the queue.
                queue.append(v)
            inblossom[v] = b
        # Compute b.mybestedges.
        bestedgeto = {}
        for bv in path:
            if isinstance(bv, Blossom):
                if bv.mybestedges is not None:
                    # Walk this subblossom's least-slack edges.
                    nblist = bv.mybestedges
                    # The sub-blossom won't need this data again.
                    bv.mybestedges = None
                else:
                    # This subblossom does not have a list of least-slack
                    # edges; get the information from the vertices.
                    nblist = [
                        (v, w) for v in bv.leaves() for w in G.neighbors(v) if v != w
                    ]
            else:
                nblist = [(bv, w) for w in G.neighbors(bv) if bv != w]
            for k in nblist:
                (i, j) = k
                if inblossom[j] == b:
                    i, j = j, i
                bj = inblossom[j]
                if (
                    bj != b
                    and label.get(bj) == 1
                    and (
                        (bj not in bestedgeto)
                        or (s := slack(i, j)) < (bs := slack(*bestedgeto[bj]))
                        or (has_nan and bs != bs and s == s)
                    )
                ):
                    bestedgeto[bj] = k
            # Forget about least-slack edge of the subblossom.
            bestedge[bv] = None
        b.mybestedges = list(bestedgeto.values())
        # Select bestedge[b].
        mybestedge = None
        bestedge[b] = None
        for k in b.mybestedges:
            kslack = slack(*k)
            if (
                mybestedge is None
                or kslack < mybestslack
                or (has_nan and mybestslack != mybestslack and kslack == kslack)
            ):
                mybestedge = k
                mybestslack = kslack
        bestedge[b] = mybestedge

    # Expand the given top-level blossom.
    def expandBlossom(b, endstage):
        # This is an obnoxiously complicated recursive function for the sake of
        # a stack-transformation.  So, we hack around the complexity by using
        # a trampoline pattern.  By yielding the arguments to each recursive
        # call, we keep the actual callstack flat.

        def _recurse(b, endstage):
            # Convert sub-blossoms into top-level blossoms.
            for s in b.childs:
                blossomparent[s] = None
                if isinstance(s, Blossom):
                    if endstage and blossomdual[s] == 0:
                        # Recursively expand this sub-blossom.
                        yield s
                    else:
                        for v in s.leaves():
                            inblossom[v] = s
                else:
                    inblossom[s] = s
            # If we expand a T-blossom during a stage, its sub-blossoms must be
            # relabeled.
            if (not endstage) and label.get(b) == 2:
                # Start at the sub-blossom through which the expanding
                # blossom obtained its label, and relabel sub-blossoms untili
                # we reach the base.
                # Figure out through which sub-blossom the expanding blossom
                # obtained its label initially.
                entrychild = inblossom[labeledge[b][1]]
                # Decide in which direction we will go round the blossom.
                j = b.childs.index(entrychild)
                if j & 1:
                    # Start index is odd; go forward and wrap.
                    j -= len(b.childs)
                    jstep = 1
                else:
                    # Start index is even; go backward.
                    jstep = -1
                # Move along the blossom until we get to the base.
                v, w = labeledge[b]
                while j != 0:
                    # Relabel the T-sub-blossom.
                    if jstep == 1:
                        p, q = b.edges[j]
                    else:
                        q, p = b.edges[j - 1]
                    label[w] = None
                    label[q] = None
                    assignLabel(w, 2, v)
                    # Step to the next S-sub-blossom and note its forward edge.
                    allowedge[(p, q)] = allowedge[(q, p)] = True
                    j += jstep
                    if jstep == 1:
                        v, w = b.edges[j]
                    else:
                        w, v = b.edges[j - 1]
                    # Step to the next T-sub-blossom.
                    allowedge[(v, w)] = allowedge[(w, v)] = True
                    j += jstep
                # Relabel the base T-sub-blossom WITHOUT stepping through to
                # its mate (so don't call assignLabel).
                bw = b.childs[j]
                label[w] = label[bw] = 2
                labeledge[w] = labeledge[bw] = (v, w)
                bestedge[bw] = None
                # Continue along the blossom until we get back to entrychild.
                j += jstep
                while b.childs[j] != entrychild:
                    # Examine the vertices of the sub-blossom to see whether
                    # it is reachable from a neighboring S-vertex outside the
                    # expanding blossom.
                    bv = b.childs[j]
                    if label.get(bv) == 1:
                        # This sub-blossom just got label S through one of its
                        # neighbors; leave it be.
                        j += jstep
                        continue
                    if isinstance(bv, Blossom):
                        for v in bv.leaves():
                            if label.get(v):
                                break
                    else:
                        v = bv
                    # If the sub-blossom contains a reachable vertex, assign
                    # label T to the sub-blossom.
                    if label.get(v):
                        assert label[v] == 2
                        assert inblossom[v] == bv
                        label[v] = None
                        label[mate[blossombase[bv]]] = None
                        assignLabel(v, 2, labeledge[v][0])
                    j += jstep
            # Remove the expanded blossom entirely.
            label.pop(b, None)
            labeledge.pop(b, None)
            bestedge.pop(b, None)
            del blossomparent[b]
            del blossombase[b]
            del blossomdual[b]

        # Now, we apply the trampoline pattern.  We simulate a recursive
        # callstack by maintaining a stack of generators, each yielding a
        # sequence of function arguments.  We grow the stack by appending a call
        # to _recurse on each argument tuple, and shrink the stack whenever a
        # generator is exhausted.
        stack = [_recurse(b, endstage)]
        while stack:
            top = stack[-1]
            for s in top:
                stack.append(_recurse(s, endstage))
                break
            else:
                stack.pop()

    # Swap matched/unmatched edges over an alternating path through blossom b
    # between vertex v and the base vertex. Keep blossom bookkeeping
    # consistent.
    def augmentBlossom(b, v):
        # This is an obnoxiously complicated recursive function for the sake of
        # a stack-transformation.  So, we hack around the complexity by using
        # a trampoline pattern.  By yielding the arguments to each recursive
        # call, we keep the actual callstack flat.

        def _recurse(b, v):
            # Bubble up through the blossom tree from vertex v to an immediate
            # sub-blossom of b.
            t = v
            while blossomparent[t] != b:
                t = blossomparent[t]
            # Recursively deal with the first sub-blossom.
            if isinstance(t, Blossom):
                yield (t, v)
            # Decide in which direction we will go round the blossom.
            i = j = b.childs.index(t)
            if i & 1:
                # Start index is odd; go forward and wrap.
                j -= len(b.childs)
                jstep = 1
            else:
                # Start index is even; go backward.
                jstep = -1
            # Move along the blossom until we get to the base.
            while j != 0:
                # Step to the next sub-blossom and augment it recursively.
                j += jstep
                t = b.childs[j]
                if jstep == 1:
                    w, x = b.edges[j]
                else:
                    x, w = b.edges[j - 1]
                if isinstance(t, Blossom):
                    yield (t, w)
                # Step to the next sub-blossom and augment it recursively.
                j += jstep
                t = b.childs[j]
                if isinstance(t, Blossom):
                    yield (t, x)
                # Match the edge connecting those sub-blossoms.
                mate[w] = x
                mate[x] = w
            # Rotate the list of sub-blossoms to put the new base at the front.
            b.childs = b.childs[i:] + b.childs[:i]
            b.edges = b.edges[i:] + b.edges[:i]
            blossombase[b] = blossombase[b.childs[0]]
            assert blossombase[b] == v

        # Now, we apply the trampoline pattern.  We simulate a recursive
        # callstack by maintaining a stack of generators, each yielding a
        # sequence of function arguments.  We grow the stack by appending a call
        # to _recurse on each argument tuple, and shrink the stack whenever a
        # generator is exhausted.
        stack = [_recurse(b, v)]
        while stack:
            top = stack[-1]
            for args in top:
                stack.append(_recurse(*args))
                break
            else:
                stack.pop()

    # Swap matched/unmatched edges over an alternating path between two
    # single vertices. The augmenting path runs through S-vertices v and w.
    def augmentMatching(v, w):
        for s, j in ((v, w), (w, v)):
            # Match vertex s to vertex j. Then trace back from s
            # until we find a single vertex, swapping matched and unmatched
            # edges as we go.
            while 1:
                bs = inblossom[s]
                assert label[bs] == 1
                assert (labeledge[bs] is None and blossombase[bs] not in mate) or (
                    labeledge[bs][0] == mate[blossombase[bs]]
                )
                # Augment through the S-blossom from s to base.
                if isinstance(bs, Blossom):
                    augmentBlossom(bs, s)
                # Update mate[s]
                mate[s] = j
                # Trace one step back.
                if labeledge[bs] is None:
                    # Reached single vertex; stop.
                    break
                t = labeledge[bs][0]
                bt = inblossom[t]
                assert label[bt] == 2
                # Trace one more step back.
                s, j = labeledge[bt]
                # Augment through the T-blossom from j to base.
                assert blossombase[bt] == t
                if isinstance(bt, Blossom):
                    augmentBlossom(bt, j)
                # Update mate[j]
                mate[j] = s

    # Verify that the optimum solution has been reached.
    def verifyOptimum():
        if maxcardinality:
            # Vertices may have negative dual;
            # find a constant non-negative number to add to all vertex duals.
            vdualoffset = max(0, -min(dualvar.values()))
        else:
            vdualoffset = 0
        # 0. all dual variables are non-negative
        assert min(dualvar.values()) + vdualoffset >= 0
        assert len(blossomdual) == 0 or min(blossomdual.values()) >= 0
        # 0. all edges have non-negative slack and
        # 1. all matched edges have zero slack;
        for i, j, d in G.edges(data=True):
            if i == j:
                continue  # ignore self-loops
            wt = wt_adj[i][j]
            s = dualvar[i] + dualvar[j] - 2 * wt
            iblossoms = [i]
            jblossoms = [j]
            while blossomparent[iblossoms[-1]] is not None:
                iblossoms.append(blossomparent[iblossoms[-1]])
            while blossomparent[jblossoms[-1]] is not None:
                jblossoms.append(blossomparent[jblossoms[-1]])
            iblossoms.reverse()
            jblossoms.reverse()
            for bi, bj in zip(iblossoms, jblossoms):
                if bi != bj:
                    break
                s += 2 * blossomdual[bi]
            assert s >= 0
            if mate.get(i) == j or mate.get(j) == i:
                assert mate[i] == j and mate[j] == i
                assert s == 0
        # 2. all single vertices have zero dual value;
        for v in gnodes:
            assert (v in mate) or dualvar[v] + vdualoffset == 0
        # 3. all blossoms with positive dual value are full.
        for b in blossomdual:
            if blossomdual[b] > 0:
                assert len(b.edges) % 2 == 1
                for i, j in b.edges[1::2]:
                    assert mate[i] == j and mate[j] == i
        # Ok.

    # Main loop: continue until no further improvement is possible.
    while 1:
        # Each iteration of this loop is a "stage".
        # A stage finds an augmenting path and uses that to improve
        # the matching.

        # Remove labels from top-level blossoms/vertices.
        label.clear()
        labeledge.clear()

        # Forget all about least-slack edges.
        bestedge.clear()
        for b in blossomdual:
            b.mybestedges = None

        # Loss of labeling means that we can not be sure that currently
        # allowable edges remain allowable throughout this stage.
        allowedge.clear()

        # Make queue empty.
        queue[:] = []

        # Label single blossoms/vertices with S and put them in the queue.
        for v in gnodes:
            if (v not in mate) and label.get(inblossom[v]) is None:
                assignLabel(v, 1, None)

        # Loop until we succeed in augmenting the matching.
        augmented = 0
        while 1:
            # Each iteration of this loop is a "substage".
            # A substage tries to find an augmenting path;
            # if found, the path is used to improve the matching and
            # the stage ends. If there is no augmenting path, the
            # primal-dual method is used to pump some slack out of
            # the dual variables.

            # Continue labeling until all vertices which are reachable
            # through an alternating path have got a label.
            while queue and not augmented:
                # Take an S vertex from the queue.
                v = queue.pop()
                assert label[inblossom[v]] == 1

                # Scan its neighbors:
                for w in G.neighbors(v):
                    if w == v:
                        continue  # ignore self-loops
                    # w is a neighbor to v
                    bv = inblossom[v]
                    bw = inblossom[w]
                    if bv == bw:
                        # this edge is internal to a blossom; ignore it
                        continue
                    if (v, w) not in allowedge:
                        kslack = slack(v, w)
                        if kslack <= 0:
                            # edge k has zero slack => it is allowable
                            allowedge[(v, w)] = allowedge[(w, v)] = True
                    if (v, w) in allowedge:
                        if label.get(bw) is None:
                            # (C1) w is a free vertex;
                            # label w with T and label its mate with S (R12).
                            assignLabel(w, 2, v)
                        elif label.get(bw) == 1:
                            # (C2) w is an S-vertex (not in the same blossom);
                            # follow back-links to discover either an
                            # augmenting path or a new blossom.
                            base = scanBlossom(v, w)
                            if base is not NoNode:
                                # Found a new blossom; add it to the blossom
                                # bookkeeping and turn it into an S-blossom.
                                addBlossom(base, v, w)
                            else:
                                # Found an augmenting path; augment the
                                # matching and end this stage.
                                augmentMatching(v, w)
                                augmented = 1
                                break
                        elif label.get(w) is None:
                            # w is inside a T-blossom, but w itself has not
                            # yet been reached from outside the blossom;
                            # mark it as reached (we need this to relabel
                            # during T-blossom expansion).
                            assert label[bw] == 2
                            label[w] = 2
                            labeledge[w] = (v, w)
                    elif label.get(bw) == 1:
                        # keep track of the least-slack non-allowable edge to
                        # a different S-blossom.
                        if (
                            bestedge.get(bv) is None
                            or kslack < (bs := slack(*bestedge[bv]))
                            or (has_nan and bs != bs and kslack == kslack)
                        ):
                            bestedge[bv] = (v, w)
                    elif label.get(w) is None:
                        # w is a free vertex (or an unreached vertex inside
                        # a T-blossom) but we can not reach it yet;
                        # keep track of the least-slack edge that reaches w.
                        if (
                            bestedge.get(w) is None
                            or kslack < (bs := slack(*bestedge[w]))
                            or (has_nan and bs != bs and kslack == kslack)
                        ):
                            bestedge[w] = (v, w)

            if augmented:
                break

            # There is no augmenting path under these constraints;
            # compute delta and reduce slack in the optimization problem.
            # (Note that our vertex dual variables, edge slacks and delta's
            # are pre-multiplied by two.)
            deltatype = -1
            delta = deltaedge = deltablossom = None

            # Compute delta1: the minimum value of any vertex dual.
            if not maxcardinality:
                deltatype = 1
                delta = min(dualvar.values())

            # Compute delta2: the minimum slack on any edge between
            # an S-vertex and a free vertex.
            for v in G.nodes():
                if label.get(inblossom[v]) is None and bestedge.get(v) is not None:
                    d = slack(*bestedge[v])
                    if (
                        deltatype == -1
                        or d < delta
                        or (has_nan and delta != delta and d == d)
                    ):
                        delta = d
                        deltatype = 2
                        deltaedge = bestedge[v]

            # Compute delta3: half the minimum slack on any edge between
            # a pair of S-blossoms.
            for b in blossomparent:
                if (
                    blossomparent[b] is None
                    and label.get(b) == 1
                    and bestedge.get(b) is not None
                ):
                    kslack = slack(*bestedge[b])
                    if allinteger:
                        assert (kslack % 2) == 0
                        d = kslack // 2
                    else:
                        d = kslack / 2
                    if (
                        deltatype == -1
                        or d < delta
                        or (has_nan and delta != delta and d == d)
                    ):
                        delta = d
                        deltatype = 3
                        deltaedge = bestedge[b]

            # Compute delta4: minimum z variable of any T-blossom.
            for b in blossomdual:
                if (
                    blossomparent[b] is None
                    and label.get(b) == 2
                    and (
                        deltatype == -1
                        or blossomdual[b] < delta
                        or (
                            has_nan
                            and delta != delta
                            and blossomdual[b] == blossomdual[b]
                        )
                    )
                ):
                    delta = blossomdual[b]
                    deltatype = 4
                    deltablossom = b

            if deltatype == -1:
                # No further improvement possible; max-cardinality optimum
                # reached. Do a final delta update to make the optimum
                # verifiable.
                assert maxcardinality
                deltatype = 1
                delta = max(0, min(dualvar.values()))

            # Update dual variables according to delta.
            if not (has_nan and delta != delta):
                for v in gnodes:
                    if label.get(inblossom[v]) == 1:
                        # S-vertex: 2*u = 2*u - 2*delta
                        dualvar[v] -= delta
                    elif label.get(inblossom[v]) == 2:
                        # T-vertex: 2*u = 2*u + 2*delta
                        dualvar[v] += delta
                for b in blossomdual:
                    if blossomparent[b] is None:
                        if label.get(b) == 1:
                            # top-level S-blossom: z = z + 2*delta
                            blossomdual[b] += delta
                        elif label.get(b) == 2:
                            # top-level T-blossom: z = z - 2*delta
                            blossomdual[b] -= delta

            # Take action at the point where minimum delta occurred.
            if deltatype == 1:
                # No further improvement possible; optimum reached.
                break
            elif deltatype == 2:
                # Use the least-slack edge to continue the search.
                (v, w) = deltaedge
                assert label[inblossom[v]] == 1
                allowedge[(v, w)] = allowedge[(w, v)] = True
                queue.append(v)
            elif deltatype == 3:
                # Use the least-slack edge to continue the search.
                (v, w) = deltaedge
                allowedge[(v, w)] = allowedge[(w, v)] = True
                assert label[inblossom[v]] == 1
                queue.append(v)
            elif deltatype == 4:
                # Expand the least-z blossom.
                expandBlossom(deltablossom, False)

            # End of a this substage.

        # Paranoia check that the matching is symmetric.
        for v in mate:
            assert mate[mate[v]] == v

        # Stop when no more augmenting path can be found.
        if not augmented:
            break

        # End of a stage; expand all S-blossoms which have zero dual.
        for b in list(blossomdual.keys()):
            if b not in blossomdual:
                continue  # already expanded
            if blossomparent[b] is None and label.get(b) == 1 and blossomdual[b] == 0:
                expandBlossom(b, True)

    # Verify that we reached the optimum solution (only for integer weights).
    if allinteger:
        verifyOptimum()

    return matching_dict_to_set(mate)
