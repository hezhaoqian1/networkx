"""
Compute the shortest paths and path lengths between nodes in the graph.

These algorithms work with undirected and directed graphs.

"""

import math
import sys
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, Decimal, getcontext, localcontext
from fractions import Fraction
from numbers import Integral

import networkx as nx

__all__ = [
    "shortest_path",
    "all_shortest_paths",
    "single_source_all_shortest_paths",
    "all_pairs_all_shortest_paths",
    "shortest_path_length",
    "average_shortest_path_length",
    "has_path",
]


def _is_nan(x):
    if type(x) is int:
        return False
    if isinstance(x, Decimal):
        return x.is_nan()
    return bool(x != x)


def _reversed_weight(weight):
    def _weight(u, v, d):
        return weight(v, u, d)

    return _weight


def _unwrap_scalar(x):
    if type(x) is int or type(x) is float:
        return x
    if getattr(x, "ndim", None) == 0 and callable(getattr(x, "item", None)):
        return x.item()
    return x


def _average_values(values, denom):
    """Return ``sum(values) / denom`` without float sum overflow or cancellation."""
    from networkx.algorithms.shortest_paths.weighted import (
        _FRAC_ZERO,
        _MAX_EXACT_FLOAT_INT,
        _fraction_to_float,
        _to_fraction,
    )

    vals = [_unwrap_scalar(v) for v in values]
    has_float = False
    has_decimal = False
    has_fraction = False
    has_large_int = False
    has_other = False
    has_nonfinite = False
    has_pos = False
    has_neg = False
    has_nonzero_int = False
    max_int_bits = 0
    dec_max_hi = None
    dec_min_lo = None
    dec_max_abs_exp = 0

    for v in vals:
        tv = type(v)
        if tv is int:
            if v != 0:
                has_nonzero_int = True
                if v > 0:
                    has_pos = True
                else:
                    has_neg = True
                bl = v.bit_length()
                if bl > max_int_bits:
                    max_int_bits = bl
                if v > _MAX_EXACT_FLOAT_INT or v < -_MAX_EXACT_FLOAT_INT:
                    has_large_int = True
        elif tv is float:
            has_float = True
            if not math.isfinite(v):
                has_nonfinite = True
            elif v > 0.0:
                has_pos = True
            elif v < 0.0:
                has_neg = True
        elif isinstance(v, Decimal):
            has_decimal = True
            if v.is_nan() or v.is_infinite():
                has_nonfinite = True
            elif v != 0:
                if v > 0:
                    has_pos = True
                else:
                    has_neg = True
                hi = v.adjusted()
                lo = v.as_tuple().exponent
                if isinstance(lo, int):
                    if dec_max_hi is None or hi > dec_max_hi:
                        dec_max_hi = hi
                    if dec_min_lo is None or lo < dec_min_lo:
                        dec_min_lo = lo
                    abs_exp = max(abs(hi), abs(lo))
                    if abs_exp > dec_max_abs_exp:
                        dec_max_abs_exp = abs_exp
        elif isinstance(v, Fraction):
            has_fraction = True
            if v > 0:
                has_pos = True
            elif v < 0:
                has_neg = True
        elif isinstance(v, Integral):
            iv = int(v)
            if iv != 0:
                has_nonzero_int = True
                if iv > 0:
                    has_pos = True
                else:
                    has_neg = True
                bl = iv.bit_length()
                if bl > max_int_bits:
                    max_int_bits = bl
                if iv > _MAX_EXACT_FLOAT_INT or iv < -_MAX_EXACT_FLOAT_INT:
                    has_large_int = True
        elif isinstance(v, float):
            has_float = True
            fv = float(v)
            if not math.isfinite(fv):
                has_nonfinite = True
            elif fv > 0.0:
                has_pos = True
            elif fv < 0.0:
                has_neg = True
        else:
            has_other = True

    if (
        has_float
        and not has_decimal
        and not has_fraction
        and not has_large_int
        and not has_other
        and not has_nonfinite
    ):
        try:
            return math.fsum(vals) / denom
        except OverflowError:
            if not (has_pos and has_neg):
                shift = denom.bit_length() + 2
                try:
                    scaled_sum = math.fsum(math.ldexp(float(v), -shift) for v in vals)
                except OverflowError:
                    pass
                else:
                    try:
                        return math.ldexp(scaled_sum / denom, shift)
                    except OverflowError:
                        return math.copysign(math.inf, scaled_sum)
            total_frac = sum((_to_fraction(v) for v in vals), _FRAC_ZERO)
            return _fraction_to_float(total_frac / denom)

    if has_float and not has_decimal and not has_other and not has_nonfinite:
        total_frac = sum((_to_fraction(v) for v in vals), _FRAC_ZERO)
        return _fraction_to_float(total_frac / denom)

    if (
        has_decimal
        and not has_float
        and not has_fraction
        and not has_other
        and not has_nonfinite
        and has_pos
        and has_neg
        and (dec_max_hi is not None or has_nonzero_int)
    ):
        if has_nonzero_int:
            dec_min_lo = 0 if dec_min_lo is None else min(dec_min_lo, 0)
            int_hi = int(max_int_bits * 0.30103) + 1
            dec_max_hi = int_hi if dec_max_hi is None else max(dec_max_hi, int_hi)
        ctx_prec = getcontext().prec
        span = dec_max_hi - dec_min_lo + 1
        if span + len(vals).bit_length() + 2 >= ctx_prec:
            if dec_max_abs_exp <= 10000:
                total_frac = sum((_to_fraction(v) for v in vals), _FRAC_ZERO)
                return Decimal(total_frac.numerator) / Decimal(
                    total_frac.denominator * denom
                )
            with localcontext() as ctx:
                ctx.prec = min(
                    MAX_PREC,
                    max(ctx.prec, span + len(vals).bit_length() + ctx_prec + 10),
                )
                exp_limit = dec_max_abs_exp + len(vals).bit_length() + 16
                if exp_limit > ctx.Emax:
                    ctx.Emax = min(MAX_EMAX, exp_limit)
                if -exp_limit < ctx.Emin:
                    ctx.Emin = max(MIN_EMIN, -exp_limit)
                exact_total = sum(vals, Decimal(0))
            return exact_total / denom

    threshold = sys.float_info.max / (2 * denom)
    shift = denom.bit_length() + 2
    scale_denom = 1 << shift

    def _ldexp_scaled(x):
        tx = type(x)
        if tx is float:
            return math.ldexp(x, -shift) if math.isfinite(x) else x
        if tx is int:
            try:
                return x / scale_denom
            except OverflowError:
                return -math.inf if x < 0 else math.inf
        if isinstance(x, Integral):
            ix = int(x)
            try:
                return ix / scale_denom
            except OverflowError:
                return -math.inf if ix < 0 else math.inf
        if isinstance(x, Fraction):
            try:
                return float(x / scale_denom)
            except OverflowError:
                return -math.inf if x < 0 else math.inf
        try:
            fx = float(x)
        except OverflowError:
            return -math.inf if x < 0 else math.inf
        return math.ldexp(fx, -shift) if math.isfinite(fx) else fx

    total = 0
    scaled = False
    for v in vals:
        if scaled:
            total += _ldexp_scaled(v)
        elif (
            type(v) is float
            and math.isfinite(v)
            and (
                abs(v) > threshold
                or (
                    type(total) is not float
                    and (type(total) is int or isinstance(total, (Integral, Fraction)))
                    and abs(total) > threshold
                )
            )
        ) or (
            type(total) is float
            and math.isfinite(total)
            and (type(v) is int or isinstance(v, (Integral, Fraction)))
            and abs(v) > threshold
        ):
            scaled = True
            total = _ldexp_scaled(total) + _ldexp_scaled(v)
        else:
            try:
                total += v
            except OverflowError:
                scaled = True
                total = _ldexp_scaled(total) + _ldexp_scaled(v)
    try:
        avg = total / denom
    except OverflowError:
        return -math.inf if total < 0 else math.inf
    if scaled:
        try:
            return math.ldexp(avg, shift)
        except OverflowError:
            return math.copysign(math.inf, avg)
    return avg


def _average_shortest_path_length_exact_fraction(
    G, weight, denom, method, scale_shift=0, return_decimal=False
):
    """Compute average shortest path length via exact Fraction arithmetic."""
    from networkx.algorithms.shortest_paths.weighted import (
        _FRAC_ZERO,
        _fraction_to_float,
        _to_fraction,
    )

    if G.is_directed() or callable(weight):
        H = nx.DiGraph()
        H.add_nodes_from(G)
        for u, nbrs in G._adj.items():
            for v, data in nbrs.items():
                w = _effective_edge_weight(G, u, v, data, weight)
                if w is not None:
                    H.add_edge(u, v, weight=_to_fraction(w))
    else:
        H = nx.Graph()
        H.add_nodes_from(G)
        seen = set()
        for u, nbrs in G._adj.items():
            for v, data in nbrs.items():
                if v in seen:
                    continue
                w = _effective_edge_weight(G, u, v, data, weight)
                if w is not None:
                    H.add_edge(u, v, weight=_to_fraction(w))
            seen.add(u)

    if method == "dijkstra":
        total = sum(
            (
                d
                for u in H
                for d in nx.single_source_dijkstra_path_length(
                    H, u, weight="weight"
                ).values()
            ),
            _FRAC_ZERO,
        )
    else:
        all_pairs = nx.floyd_warshall(H, weight="weight")
        total = sum(
            (d for t in all_pairs.values() for d in t.values()),
            _FRAC_ZERO,
        )
    avg_frac = total / denom
    if scale_shift:
        avg_frac *= 1 << scale_shift
    if return_decimal:
        return Decimal(avg_frac.numerator) / Decimal(avg_frac.denominator)
    return _fraction_to_float(avg_frac)


def _average_shortest_path_length_widened_decimal(
    G, weight, denom, method, prec, max_abs_exp
):
    """Compute average shortest path length in a widened Decimal context."""
    with localcontext() as ctx:
        ctx.prec = min(MAX_PREC, max(ctx.prec, prec))
        exp_limit = max_abs_exp + denom.bit_length() + 16
        if exp_limit > ctx.Emax:
            ctx.Emax = min(MAX_EMAX, exp_limit)
        if -exp_limit < ctx.Emin:
            ctx.Emin = max(MIN_EMIN, -exp_limit)
        if method == "bellman-ford":
            exact_total = sum(
                (
                    d
                    for u in G
                    for d in nx.single_source_bellman_ford_path_length(
                        G, u, weight=weight
                    ).values()
                ),
                Decimal(0),
            )
        else:
            all_pairs = nx.floyd_warshall(G, weight=weight)
            exact_total = sum(
                (d for t in all_pairs.values() for d in t.values()),
                Decimal(0),
            )
        if method == "floyd-warshall-numpy":
            return float(exact_total / denom)
    return exact_total / denom


def _cancelling_weight_regime(G, weight, method):
    """Return ``(mode, dec_prec, dec_max_abs_exp)`` for cancelling negative-weight graphs."""
    if method == "dijkstra":
        return "normal", 0, 0

    from networkx.algorithms.shortest_paths.weighted import _MAX_EXACT_FLOAT_INT

    n = len(G)
    max_exact_int = _MAX_EXACT_FLOAT_INT // max(n, 1)
    max_safe_float_int = int(sys.float_info.max) // (2 * max(n, 1))
    has_float = False
    has_decimal = False
    has_fraction = False
    has_large_int = False
    has_other = False
    has_nonfinite = False
    has_finite_pos = False
    has_finite_neg = False
    has_nonzero_int = False
    max_int_bits = 0
    max_pos = 0.0
    max_neg = 0.0
    min_pos = math.inf
    dec_max_hi = None
    dec_min_lo = None
    dec_max_abs_exp = 0

    is_multi = G.is_multigraph()
    for u, nbrs in G._adj.items():
        for v, data in nbrs.items():
            if u == v:
                continue
            w = (
                _effective_edge_weight(G, u, v, data, weight)
                if is_multi
                else _unwrap_scalar(data.get(weight, 1))
            )
            if w is None or _is_nan(w) or w == math.inf:
                continue
            tw = type(w)
            if tw is int:
                if w == 0:
                    continue
                has_nonzero_int = True
                if w > 0:
                    has_finite_pos = True
                else:
                    has_finite_neg = True
                bl = w.bit_length()
                if bl > max_int_bits:
                    max_int_bits = bl
                aw_int = abs(w)
                if aw_int > max_exact_int:
                    has_large_int = True
                if aw_int <= max_safe_float_int:
                    fw = float(aw_int)
                    if w > 0:
                        if fw > max_pos:
                            max_pos = fw
                    elif fw > max_neg:
                        max_neg = fw
                    if fw < min_pos:
                        min_pos = fw
            elif tw is float:
                has_float = True
                if not math.isfinite(w):
                    has_nonfinite = True
                    break
                if w > 0.0:
                    has_finite_pos = True
                    if w > max_pos:
                        max_pos = w
                    if w < min_pos:
                        min_pos = w
                elif w < 0.0:
                    has_finite_neg = True
                    aw = -w
                    if aw > max_neg:
                        max_neg = aw
                    if aw < min_pos:
                        min_pos = aw
            elif isinstance(w, Decimal):
                has_decimal = True
                if w.is_infinite():
                    has_nonfinite = True
                    break
                if w != 0:
                    if w > 0:
                        has_finite_pos = True
                    else:
                        has_finite_neg = True
                    hi = w.adjusted()
                    lo = w.as_tuple().exponent
                    if isinstance(lo, int):
                        if dec_max_hi is None or hi > dec_max_hi:
                            dec_max_hi = hi
                        if dec_min_lo is None or lo < dec_min_lo:
                            dec_min_lo = lo
                        abs_exp = max(abs(hi), abs(lo))
                        if abs_exp > dec_max_abs_exp:
                            dec_max_abs_exp = abs_exp
            elif isinstance(w, Fraction):
                has_fraction = True
                if w > 0:
                    has_finite_pos = True
                elif w < 0:
                    has_finite_neg = True
            elif isinstance(w, Integral):
                wi = int(w)
                if wi == 0:
                    continue
                has_nonzero_int = True
                if wi > 0:
                    has_finite_pos = True
                else:
                    has_finite_neg = True
                bl = wi.bit_length()
                if bl > max_int_bits:
                    max_int_bits = bl
                aw_int = abs(wi)
                if aw_int > max_exact_int:
                    has_large_int = True
                if aw_int <= max_safe_float_int:
                    fw = float(aw_int)
                    if wi > 0:
                        if fw > max_pos:
                            max_pos = fw
                    elif fw > max_neg:
                        max_neg = fw
                    if fw < min_pos:
                        min_pos = fw
            elif isinstance(w, float):
                has_float = True
                fw = float(w)
                if not math.isfinite(fw):
                    has_nonfinite = True
                    break
                if fw > 0.0:
                    has_finite_pos = True
                    if fw > max_pos:
                        max_pos = fw
                    if fw < min_pos:
                        min_pos = fw
                elif fw < 0.0:
                    has_finite_neg = True
                    aw = -fw
                    if aw > max_neg:
                        max_neg = aw
                    if aw < min_pos:
                        min_pos = aw
            else:
                has_other = True
                break
        if has_nonfinite or has_other:
            break

    if has_nonfinite or has_other or not (has_finite_pos and has_finite_neg):
        return "normal", 0, 0

    if has_decimal and has_float:
        return "normal", 0, 0
    if has_decimal and has_fraction and method != "floyd-warshall-numpy":
        if method == "floyd-warshall":
            _ = Decimal(0) + Fraction(0)
        return "normal", 0, 0

    all_decimal_or_int = has_decimal and not has_float and not has_fraction
    return_decimal = all_decimal_or_int and method != "floyd-warshall-numpy"

    if method == "floyd-warshall-numpy" and (
        has_large_int or has_decimal or has_fraction
    ):
        if not has_decimal or dec_max_abs_exp <= 10000:
            return "fraction_float", 0, 0

    if has_decimal and (dec_max_hi is not None or has_nonzero_int):
        if has_nonzero_int:
            dec_min_lo = 0 if dec_min_lo is None else min(dec_min_lo, 0)
            int_hi = int(max_int_bits * 0.30103) + 1
            dec_max_hi = int_hi if dec_max_hi is None else max(dec_max_hi, int_hi)
        ctx_prec = getcontext().prec
        span = dec_max_hi - dec_min_lo + 1
        if span + n.bit_length() >= ctx_prec:
            if dec_max_abs_exp <= 10000:
                return (
                    ("fraction_decimal" if return_decimal else "fraction_float"),
                    0,
                    0,
                )
            if all_decimal_or_int:
                denom_bits = (n * (n - 1)).bit_length()
                prec = span + n.bit_length() + denom_bits + ctx_prec + 10
                return "decimal_context", prec, dec_max_abs_exp

    if has_float:
        if has_large_int or has_fraction:
            return "fraction_float", 0, 0
        cancel_scale = min(max_pos, max_neg)
        if cancel_scale > 0.0 and cancel_scale / min_pos > (1 << 36) / (2 * n):
            return "fraction_float", 0, 0

    return "normal", 0, 0


def _effective_edge_weight(G, u, v, data, weight):
    """Return effective finite weight for edge (u, v), or None if blocked."""
    if callable(weight):
        w = _unwrap_scalar(weight(u, v, data))
        if w is None or _is_nan(w) or w == float("inf"):
            return None
        return w
    if G.is_multigraph():
        best = None
        for attr in data.values():
            w = _unwrap_scalar(attr.get(weight, 1))
            if w is None or _is_nan(w) or w == float("inf"):
                continue
            if best is None or w < best:
                best = w
        return best
    w = _unwrap_scalar(data.get(weight, 1))
    if w is None or _is_nan(w) or w == float("inf"):
        return None
    return w


def _has_special_weight(G, weight):
    """Return True if any edge in G has weight None, NaN, +inf, a 0-d scalar,
    a finite float large enough to overflow path/all-pairs sums, or a float
    mixed with a huge exact integer/Fraction weight."""
    n = len(G)
    max_safe_float = (
        sys.float_info.max / (2 * n * n * n) if n > 0 else sys.float_info.max
    )
    max_safe_int = (
        int(sys.float_info.max) // (2 * n) if n > 0 else int(sys.float_info.max)
    )
    has_float = False
    has_huge_exact = False
    if G.is_multigraph():
        for nbrs in G._adj.values():
            for keydict in nbrs.values():
                for attr in keydict.values():
                    w = attr.get(weight, 1)
                    if type(w) is int:
                        if abs(w) > max_safe_int:
                            has_huge_exact = True
                            if has_float:
                                return True
                        continue
                    if type(w) is float:
                        has_float = True
                        if (
                            has_huge_exact
                            or w != w
                            or w == float("inf")
                            or abs(w) > max_safe_float
                        ):
                            return True
                        continue
                    if (
                        w is None
                        or (
                            getattr(w, "ndim", None) == 0
                            and callable(getattr(w, "item", None))
                        )
                        or _is_nan(w)
                        or w == float("inf")
                    ):
                        return True
                    if (isinstance(w, Integral) and abs(int(w)) > max_safe_int) or (
                        isinstance(w, Fraction) and abs(w) > max_safe_int
                    ):
                        has_huge_exact = True
                        if has_float:
                            return True
        return False
    for nbrs in G._adj.values():
        for attr in nbrs.values():
            w = attr.get(weight, 1)
            if type(w) is int:
                if abs(w) > max_safe_int:
                    has_huge_exact = True
                    if has_float:
                        return True
                continue
            if type(w) is float:
                has_float = True
                if (
                    has_huge_exact
                    or w != w
                    or w == float("inf")
                    or abs(w) > max_safe_float
                ):
                    return True
                continue
            if (
                w is None
                or (
                    getattr(w, "ndim", None) == 0 and callable(getattr(w, "item", None))
                )
                or _is_nan(w)
                or w == float("inf")
            ):
                return True
            if (isinstance(w, Integral) and abs(int(w)) > max_safe_int) or (
                isinstance(w, Fraction) and abs(w) > max_safe_int
            ):
                has_huge_exact = True
                if has_float:
                    return True
    return False


@nx._dispatchable
def has_path(G, source, target):
    """Returns *True* if *G* has a path from *source* to *target*.

    Parameters
    ----------
    G : NetworkX graph

    source : node
       Starting node for path

    target : node
       Ending node for path
    """
    try:
        nx.shortest_path(G, source, target)
    except nx.NetworkXNoPath:
        return False
    return True


@nx._dispatchable(edge_attrs="weight")
def shortest_path(G, source=None, target=None, weight=None, method="dijkstra"):
    """Compute shortest paths in the graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node, optional
        Starting node for path. If not specified, compute shortest
        paths for each possible starting node.

    target : node, optional
        Ending node for path. If not specified, compute shortest
        paths to all possible nodes.

    weight : None, string or function, optional (default = None)
        If None, every edge has weight/distance/cost 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly
        three positional arguments: the two endpoints of an edge and
        the dictionary of edge attributes for that edge.
        The function must return a number.

    method : string, optional (default = 'dijkstra')
        The algorithm to use to compute the path.
        Supported options: 'dijkstra', 'bellman-ford'.
        Other inputs produce a ValueError.
        If `weight` is None, unweighted graph methods are used, and this
        suggestion is ignored.

    Returns
    -------
    path: list or dictionary or iterator
        All returned paths include both the source and target in the path.

        If the source and target are both specified, return a single list
        of nodes in a shortest path from the source to the target.

        If only the source is specified, return a dictionary keyed by
        targets with a list of nodes in a shortest path from the source
        to one of the targets.

        If only the target is specified, return a dictionary keyed by
        sources with a list of nodes in a shortest path from one of the
        sources to the target.

        If neither the source nor target are specified, return an iterator
        over (source, dictionary) where dictionary is keyed by target to
        list of nodes in a shortest path from the source to the target.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    ValueError
        If `method` is not among the supported options.

    NetworkXNoPath
       If `source` and `target` are specified but no path exists between them.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> print(nx.shortest_path(G, source=0, target=4))
    [0, 1, 2, 3, 4]
    >>> p = nx.shortest_path(G, source=0)  # target not specified
    >>> p[3]  # shortest path from source=0 to target=3
    [0, 1, 2, 3]
    >>> p = nx.shortest_path(G, target=4)  # source not specified
    >>> p[1]  # shortest path from source=1 to target=4
    [1, 2, 3, 4]
    >>> p = dict(nx.shortest_path(G))  # source, target not specified
    >>> p[2][4]  # shortest path from source=2 to target=4
    [2, 3, 4]

    Notes
    -----
    There may be more than one shortest path between a source and target.
    This returns only one of them.

    See Also
    --------
    all_pairs_shortest_path
    all_pairs_dijkstra_path
    all_pairs_bellman_ford_path
    single_source_shortest_path
    single_source_dijkstra_path
    single_source_bellman_ford_path
    """
    if method not in ("dijkstra", "bellman-ford"):
        # so we don't need to check in each branch later
        raise ValueError(f"method not supported: {method}")
    method = "unweighted" if weight is None else method
    if source is None:
        if target is None:
            # Find paths between all pairs. Iterator of dicts.
            if method == "unweighted":
                paths = nx.all_pairs_shortest_path(G)
            elif method == "dijkstra":
                paths = nx.all_pairs_dijkstra_path(G, weight=weight)
            else:  # method == 'bellman-ford':
                paths = nx.all_pairs_bellman_ford_path(G, weight=weight)
        else:
            # Find paths from all nodes co-accessible to the target.
            if G.is_directed():
                G = G.reverse(copy=False)
            if callable(weight):
                weight = _reversed_weight(weight)
            if method == "unweighted":
                paths = nx.single_source_shortest_path(G, target)
            elif method == "dijkstra":
                paths = nx.single_source_dijkstra_path(G, target, weight=weight)
            else:  # method == 'bellman-ford':
                paths = nx.single_source_bellman_ford_path(G, target, weight=weight)
            # Now flip the paths so they go from a source to the target.
            for target in paths:
                paths[target] = list(reversed(paths[target]))
    else:
        if target is None:
            # Find paths to all nodes accessible from the source.
            if method == "unweighted":
                paths = nx.single_source_shortest_path(G, source)
            elif method == "dijkstra":
                paths = nx.single_source_dijkstra_path(G, source, weight=weight)
            else:  # method == 'bellman-ford':
                paths = nx.single_source_bellman_ford_path(G, source, weight=weight)
        else:
            # Find shortest source-target path.
            if method == "unweighted":
                paths = nx.bidirectional_shortest_path(G, source, target)
            elif method == "dijkstra":
                _, paths = nx.bidirectional_dijkstra(G, source, target, weight)
            else:  # method == 'bellman-ford':
                paths = nx.bellman_ford_path(G, source, target, weight)
    return paths


@nx._dispatchable(edge_attrs="weight")
def shortest_path_length(G, source=None, target=None, weight=None, method="dijkstra"):
    """Compute shortest path lengths in the graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node, optional
        Starting node for path.
        If not specified, compute shortest path lengths using all nodes as
        source nodes.

    target : node, optional
        Ending node for path.
        If not specified, compute shortest path lengths using all nodes as
        target nodes.

    weight : None, string or function, optional (default = None)
        If None, every edge has weight/distance/cost 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly
        three positional arguments: the two endpoints of an edge and
        the dictionary of edge attributes for that edge.
        The function must return a number.

    method : string, optional (default = 'dijkstra')
        The algorithm to use to compute the path length.
        Supported options: 'dijkstra', 'bellman-ford'.
        Other inputs produce a ValueError.
        If `weight` is None, unweighted graph methods are used, and this
        suggestion is ignored.

    Returns
    -------
    length: number or iterator
        If the source and target are both specified, return the length of
        the shortest path from the source to the target.

        If only the source is specified, return a dict keyed by target
        to the shortest path length from the source to that target.

        If only the target is specified, return a dict keyed by source
        to the shortest path length from that source to the target.

        If neither the source nor target are specified, return an iterator
        over (source, dictionary) where dictionary is keyed by target to
        shortest path length from source to that target.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.

    NetworkXNoPath
        If no path exists between source and target.

    ValueError
        If `method` is not among the supported options.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> nx.shortest_path_length(G, source=0, target=4)
    4
    >>> p = nx.shortest_path_length(G, source=0)  # target not specified
    >>> p[4]
    4
    >>> p = nx.shortest_path_length(G, target=4)  # source not specified
    >>> p[0]
    4
    >>> p = dict(nx.shortest_path_length(G))  # source,target not specified
    >>> p[0][4]
    4

    Notes
    -----
    The length of the path is always 1 less than the number of nodes involved
    in the path since the length measures the number of edges followed.

    For digraphs this returns the shortest directed path length. To find path
    lengths in the reverse direction use G.reverse(copy=False) first to flip
    the edge orientation.

    See Also
    --------
    all_pairs_shortest_path_length
    all_pairs_dijkstra_path_length
    all_pairs_bellman_ford_path_length
    single_source_shortest_path_length
    single_source_dijkstra_path_length
    single_source_bellman_ford_path_length
    """
    if method not in ("dijkstra", "bellman-ford"):
        # so we don't need to check in each branch later
        raise ValueError(f"method not supported: {method}")
    method = "unweighted" if weight is None else method
    if source is None:
        if target is None:
            # Find paths between all pairs.
            if method == "unweighted":
                paths = nx.all_pairs_shortest_path_length(G)
            elif method == "dijkstra":
                paths = nx.all_pairs_dijkstra_path_length(G, weight=weight)
            else:  # method == 'bellman-ford':
                paths = nx.all_pairs_bellman_ford_path_length(G, weight=weight)
        else:
            # Find paths from all nodes co-accessible to the target.
            if G.is_directed():
                G = G.reverse(copy=False)
            if callable(weight):
                weight = _reversed_weight(weight)
            if method == "unweighted":
                path_length = nx.single_source_shortest_path_length
                paths = path_length(G, target)
            elif method == "dijkstra":
                path_length = nx.single_source_dijkstra_path_length
                paths = path_length(G, target, weight=weight)
            else:  # method == 'bellman-ford':
                path_length = nx.single_source_bellman_ford_path_length
                paths = path_length(G, target, weight=weight)
    else:
        if target is None:
            # Find paths to all nodes accessible from the source.
            if method == "unweighted":
                paths = nx.single_source_shortest_path_length(G, source)
            elif method == "dijkstra":
                path_length = nx.single_source_dijkstra_path_length
                paths = path_length(G, source, weight=weight)
            else:  # method == 'bellman-ford':
                path_length = nx.single_source_bellman_ford_path_length
                paths = path_length(G, source, weight=weight)
        else:
            # Find shortest source-target path.
            if method == "unweighted":
                p = nx.bidirectional_shortest_path(G, source, target)
                paths = len(p) - 1
            elif method == "dijkstra":
                paths = nx.dijkstra_path_length(G, source, target, weight)
            else:  # method == 'bellman-ford':
                paths = nx.bellman_ford_path_length(G, source, target, weight)
    return paths


@nx._dispatchable(edge_attrs="weight")
def average_shortest_path_length(G, weight=None, method=None):
    r"""Returns the average shortest path length.

    The average shortest path length is

    .. math::

       a =\sum_{\substack{s,t \in V \\ s\neq t}} \frac{d(s, t)}{n(n-1)}

    where `V` is the set of nodes in `G`,
    `d(s, t)` is the shortest path from `s` to `t`,
    and `n` is the number of nodes in `G`.

    .. versionchanged:: 3.0
       An exception is raised for directed graphs that are not strongly
       connected.

    Parameters
    ----------
    G : NetworkX graph

    weight : None, string or function, optional (default = None)
        If None, every edge has weight/distance/cost 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly
        three positional arguments: the two endpoints of an edge and
        the dictionary of edge attributes for that edge.
        The function must return a number.

    method : string, optional (default = 'unweighted' or 'dijkstra')
        The algorithm to use to compute the path lengths.
        Supported options are 'unweighted', 'dijkstra', 'bellman-ford',
        'floyd-warshall' and 'floyd-warshall-numpy'.
        Other method values produce a ValueError.
        The default method is 'unweighted' if `weight` is None,
        otherwise the default method is 'dijkstra'.

    Raises
    ------
    NetworkXPointlessConcept
        If `G` is the null graph (that is, the graph on zero nodes).

    NetworkXError
        If `G` is not connected (or not strongly connected, in the case
        of a directed graph).

    ValueError
        If `method` is not among the supported options.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> nx.average_shortest_path_length(G)
    2.0

    For disconnected graphs, you can compute the average shortest path
    length for each component

    >>> G = nx.Graph([(1, 2), (3, 4)])
    >>> for C in (G.subgraph(c).copy() for c in nx.connected_components(G)):
    ...     print(nx.average_shortest_path_length(C))
    1.0
    1.0

    """
    single_source_methods = ["unweighted", "dijkstra", "bellman-ford"]
    all_pairs_methods = ["floyd-warshall", "floyd-warshall-numpy"]
    supported_methods = single_source_methods + all_pairs_methods

    if method is None:
        method = "unweighted" if weight is None else "dijkstra"
    elif method not in supported_methods:
        raise ValueError(f"method not supported: {method}")
    if weight is None:
        method = "unweighted"

    n = len(G)
    # For the special case of the null graph, raise an exception, since
    # there are no paths in the null graph.
    if n == 0:
        msg = (
            "the null graph has no paths, thus there is no average shortest path length"
        )
        raise nx.NetworkXPointlessConcept(msg)
    # For the special case of the trivial graph, return zero immediately
    # unless a weighted negative self-loop makes shortest paths unbounded.
    if n == 1:
        if method != "unweighted":
            u = next(iter(G))
            if u in G._adj[u]:
                w = _effective_edge_weight(G, u, u, G._adj[u][u], weight)
                if w is not None and w < 0:
                    if method == "dijkstra":
                        raise ValueError(
                            "Contradictory paths found:", "negative weights?"
                        )
                    raise nx.NetworkXUnbounded("Negative cycle detected.")
        return 0
    # Shortest path length is undefined if the graph is not strongly connected.
    if G.is_directed() and not nx.is_strongly_connected(G):
        raise nx.NetworkXError("Graph is not strongly connected.")
    # Shortest path length is undefined if the graph is not connected.
    if not G.is_directed() and not nx.is_connected(G):
        raise nx.NetworkXError("Graph is not connected.")

    denom = n * (n - 1)
    if method == "unweighted":
        return (
            sum(sum(nx.single_source_shortest_path_length(G, u).values()) for u in G)
            / denom
        )

    scale_shift = 0
    if callable(weight) or _has_special_weight(G, weight):
        if G.is_directed() or callable(weight):
            H = nx.DiGraph()
            H.add_nodes_from(G)
            for u, nbrs in G._adj.items():
                for v, data in nbrs.items():
                    w = _effective_edge_weight(G, u, v, data, weight)
                    if w is not None:
                        H.add_edge(u, v, weight=w)
            if not nx.is_strongly_connected(H):
                raise nx.NetworkXError(
                    "Graph is not strongly connected."
                    if G.is_directed()
                    else "Graph is not connected."
                )
        else:
            H = nx.Graph()
            H.add_nodes_from(G)
            seen = set()
            for u, nbrs in G._adj.items():
                for v, data in nbrs.items():
                    if v in seen:
                        continue
                    w = _effective_edge_weight(G, u, v, data, weight)
                    if w is not None:
                        H.add_edge(u, v, weight=w)
                seen.add(u)
            if not nx.is_connected(H):
                raise nx.NetworkXError("Graph is not connected.")
        G = H
        weight = "weight"
        mode, dec_prec, dec_max_exp = _cancelling_weight_regime(G, weight, method)
        if mode != "normal":
            if mode == "decimal_context":
                return _average_shortest_path_length_widened_decimal(
                    G, weight, denom, method, dec_prec, dec_max_exp
                )
            return _average_shortest_path_length_exact_fraction(
                G,
                weight,
                denom,
                method,
                return_decimal=(mode == "fraction_decimal"),
            )
        # Scale extreme finite float weights by an exact power of 2 so neither
        # intermediate path relaxations nor all-pairs summation overflow float64.
        max_safe_float = sys.float_info.max / (2 * n * n * n)
        max_safe_int = int(sys.float_info.max) // (2 * n)
        max_float_abs = 0.0
        has_float = False
        has_huge_exact = False
        all_real_scalars = True
        all_exact_convertible = True
        for _, _, w in G.edges(data="weight"):
            tw = type(w)
            if tw is float:
                if not math.isfinite(w):
                    all_real_scalars = False
                    all_exact_convertible = False
                    break
                has_float = True
                aw = abs(w)
                if aw > max_float_abs:
                    max_float_abs = aw
            elif tw is int:
                aw = abs(w)
                if aw > (1 << 53):
                    all_real_scalars = False
                    if aw > max_safe_int:
                        has_huge_exact = True
            elif isinstance(w, Integral):
                aw = abs(int(w))
                if aw > (1 << 53):
                    all_real_scalars = False
                    if aw > max_safe_int:
                        has_huge_exact = True
            elif isinstance(w, Fraction):
                all_real_scalars = False
                if abs(w) > max_safe_int:
                    has_huge_exact = True
            else:
                all_real_scalars = False
                all_exact_convertible = False
        if all_real_scalars and max_float_abs > max_safe_float:
            _, max_exp = math.frexp(max_float_abs)
            shift = max(0, max_exp - (1022 - (2 * n * n * n).bit_length()))
            if shift > 0 and all(
                w == 0 or abs(math.ldexp(float(w), -shift)) >= sys.float_info.min
                for _, _, w in G.edges(data="weight")
            ):
                for _, _, data in G.edges(data=True):
                    data["weight"] = math.ldexp(float(data["weight"]), -shift)
                scale_shift = shift
            elif max_float_abs > sys.float_info.max / (2 * n):
                return _average_shortest_path_length_exact_fraction(
                    G, weight, denom, method
                )
        elif (
            has_float
            and all_exact_convertible
            and (max_float_abs > sys.float_info.max / (2 * n) or has_huge_exact)
        ):
            return _average_shortest_path_length_exact_fraction(
                G, weight, denom, method
            )
    else:
        mode, dec_prec, dec_max_exp = _cancelling_weight_regime(G, weight, method)
        if mode != "normal":
            if mode == "decimal_context":
                return _average_shortest_path_length_widened_decimal(
                    G, weight, denom, method, dec_prec, dec_max_exp
                )
            return _average_shortest_path_length_exact_fraction(
                G,
                weight,
                denom,
                method,
                return_decimal=(mode == "fraction_decimal"),
            )

    # Compute all-pairs shortest paths.
    def path_length(v):
        if method == "dijkstra":
            return nx.single_source_dijkstra_path_length(G, v, weight=weight)
        return nx.single_source_bellman_ford_path_length(G, v, weight=weight)

    if method in single_source_methods:
        # Sum the distances for each (ordered) pair of source and target node.
        avg = _average_values((l for u in G for l in path_length(u).values()), denom)
    elif method == "floyd-warshall":
        all_pairs = nx.floyd_warshall(G, weight=weight)
        avg = _average_values(
            (l for t in all_pairs.values() for l in t.values()), denom
        )
    else:  # method == "floyd-warshall-numpy"
        import numpy as np

        A = nx.floyd_warshall_numpy(G, weight=weight)
        if not np.all(np.isfinite(A)):
            return _average_shortest_path_length_exact_fraction(
                G, weight, denom, method, scale_shift=scale_shift
            )
        try:
            total = math.fsum(A.ravel().tolist())
        except OverflowError:
            if float(A.min()) < 0.0 and float(A.max()) > 0.0:
                return _average_shortest_path_length_exact_fraction(
                    G, weight, denom, method, scale_shift=scale_shift
                )
            shift = denom.bit_length() + 2
            avg = float((A * math.ldexp(1.0, -shift)).sum()) / denom
            scale_shift += shift
        else:
            avg = total / denom
    if scale_shift:
        try:
            return math.ldexp(avg, scale_shift)
        except OverflowError:
            return math.copysign(math.inf, avg)
    return avg


@nx._dispatchable(edge_attrs="weight")
def all_shortest_paths(G, source, target, weight=None, method="dijkstra"):
    """Compute all shortest simple paths in the graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node
       Starting node for path.

    target : node
       Ending node for path.

    weight : None, string or function, optional (default = None)
        If None, every edge has weight/distance/cost 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly
        three positional arguments: the two endpoints of an edge and
        the dictionary of edge attributes for that edge.
        The function must return a number.

    method : string, optional (default = 'dijkstra')
       The algorithm to use to compute the path lengths.
       Supported options: 'dijkstra', 'bellman-ford', 'unweighted'.
       Other inputs produce a ValueError. If `method='unweighted'` is
       passed explicitly, the search treats every edge as having equal
       weight, and the `weight` argument, if given, is ignored.
       If `weight` is None, unweighted graph methods are used
       regardless of what `method` is set to.

    Returns
    -------
    paths : generator of lists
        A generator of all paths between source and target.

    Raises
    ------
    ValueError
        If `method` is not among the supported options: 'dijkstra',
        'bellman-ford', 'unweighted'.

    NetworkXNoPath
        If `target` cannot be reached from `source`.

    Examples
    --------
    >>> G = nx.Graph()
    >>> nx.add_path(G, [0, 1, 2])
    >>> nx.add_path(G, [0, 10, 2])
    >>> print([p for p in nx.all_shortest_paths(G, source=0, target=2)])
    [[0, 1, 2], [0, 10, 2]]

    Notes
    -----
    There may be many shortest paths between the source and target.  If G
    contains zero-weight cycles, this function will not produce all shortest
    paths because doing so would produce infinitely many paths of unbounded
    length -- instead, we only produce the shortest simple paths.

    See Also
    --------
    shortest_path
    single_source_shortest_path
    all_pairs_shortest_path
    """
    if method not in ("dijkstra", "bellman-ford", "unweighted"):
        raise ValueError(f"method not supported: {method}")
    method = "unweighted" if weight is None else method
    if method == "unweighted":
        pred = nx.predecessor(G, source)
    elif method == "dijkstra":
        pred, dist = nx.dijkstra_predecessor_and_distance(G, source, weight=weight)
    else:  # method == "bellman-ford"
        pred, dist = nx.bellman_ford_predecessor_and_distance(G, source, weight=weight)

    return _build_paths_from_predecessors({source}, target, pred)


@nx._dispatchable(edge_attrs="weight")
def single_source_all_shortest_paths(G, source, weight=None, method="dijkstra"):
    """Compute all shortest simple paths from the given source in the graph.

    Parameters
    ----------
    G : NetworkX graph

    source : node
       Starting node for path.

    weight : None, string or function, optional (default = None)
        If None, every edge has weight/distance/cost 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly
        three positional arguments: the two endpoints of an edge and
        the dictionary of edge attributes for that edge.
        The function must return a number.

    method : string, optional (default = 'dijkstra')
       The algorithm to use to compute the path lengths.
       Supported options: 'dijkstra', 'bellman-ford', 'unweighted'.
       Other inputs produce a ValueError. If `method='unweighted'` is
       passed explicitly, the search treats every edge as having equal
       weight, and the `weight` argument, if given, is ignored.
       If `weight` is None, unweighted graph methods are used
       regardless of what `method` is set to.

    Returns
    -------
    paths : generator of dictionary
        A generator of all paths between source and all nodes in the graph.

    Raises
    ------
    ValueError
        If `method` is not among the supported options: 'dijkstra',
        'bellman-ford', 'unweighted'.

    Examples
    --------
    >>> G = nx.Graph()
    >>> nx.add_path(G, [0, 1, 2, 3, 0])
    >>> dict(nx.single_source_all_shortest_paths(G, source=0))
    {0: [[0]], 1: [[0, 1]], 3: [[0, 3]], 2: [[0, 1, 2], [0, 3, 2]]}

    Notes
    -----
    There may be many shortest paths between the source and target.  If G
    contains zero-weight cycles, this function will not produce all shortest
    paths because doing so would produce infinitely many paths of unbounded
    length -- instead, we only produce the shortest simple paths.

    See Also
    --------
    shortest_path
    all_shortest_paths
    single_source_shortest_path
    all_pairs_shortest_path
    all_pairs_all_shortest_paths
    """
    if method not in ("dijkstra", "bellman-ford", "unweighted"):
        raise ValueError(f"method not supported: {method}")
    method = "unweighted" if weight is None else method

    def _generate():
        if method == "unweighted":
            pred = nx.predecessor(G, source)
        elif method == "dijkstra":
            pred, _ = nx.dijkstra_predecessor_and_distance(G, source, weight=weight)
        else:  # method == "bellman-ford"
            pred, _ = nx.bellman_ford_predecessor_and_distance(G, source, weight=weight)
        for n in pred:
            yield n, list(_build_paths_from_predecessors({source}, n, pred))

    return _generate()


@nx._dispatchable(edge_attrs="weight")
def all_pairs_all_shortest_paths(G, weight=None, method="dijkstra"):
    """Compute all shortest paths between all nodes.

    Parameters
    ----------
    G : NetworkX graph

    weight : None, string or function, optional (default = None)
        If None, every edge has weight/distance/cost 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly
        three positional arguments: the two endpoints of an edge and
        the dictionary of edge attributes for that edge.
        The function must return a number.

    method : string, optional (default = 'dijkstra')
       The algorithm to use to compute the path lengths.
       Supported options: 'dijkstra', 'bellman-ford', 'unweighted'.
       Other inputs produce a ValueError. If `method='unweighted'` is
       passed explicitly, the search treats every edge as having equal
       weight, and the `weight` argument, if given, is ignored.
       If `weight` is None, unweighted graph methods are used
       regardless of what `method` is set to.

    Returns
    -------
    paths : generator of dictionary
        Dictionary of arrays, keyed by source and target, of all shortest paths.

    Raises
    ------
    ValueError
        If `method` is not among the supported options: 'dijkstra',
        'bellman-ford', 'unweighted'.

    Examples
    --------
    >>> G = nx.cycle_graph(4)
    >>> dict(nx.all_pairs_all_shortest_paths(G))[0][2]
    [[0, 1, 2], [0, 3, 2]]
    >>> dict(nx.all_pairs_all_shortest_paths(G))[0][3]
    [[0, 3]]

    Notes
    -----
    There may be multiple shortest paths with equal lengths. Unlike
    all_pairs_shortest_path, this method returns all shortest paths.

    See Also
    --------
    all_pairs_shortest_path
    single_source_all_shortest_paths
    """
    if method not in ("dijkstra", "bellman-ford", "unweighted"):
        raise ValueError(f"method not supported: {method}")
    return (
        (
            n,
            dict(single_source_all_shortest_paths(G, n, weight=weight, method=method)),
        )
        for n in G
    )


def _build_paths_from_predecessors(sources, target, pred):
    """Compute all simple paths to target, given the predecessors found in
    pred, terminating when any source in sources is found.

    Parameters
    ----------
    sources : set
       Starting nodes for path.

    target : node
       Ending node for path.

    pred : dict
       A dictionary of predecessor lists, keyed by node

    Returns
    -------
    paths : generator of lists
        A generator of all paths between source and target.

    Raises
    ------
    NetworkXNoPath
        If `target` cannot be reached from `source`.

    Notes
    -----
    There may be many paths between the sources and target.  If there are
    cycles among the predecessors, this function will not produce all
    possible paths because doing so would produce infinitely many paths
    of unbounded length -- instead, we only produce simple paths.

    See Also
    --------
    shortest_path
    single_source_shortest_path
    all_pairs_shortest_path
    all_shortest_paths
    bellman_ford_path
    """
    if target not in pred:
        raise nx.NetworkXNoPath(f"Target {target} cannot be reached from given sources")

    stack = {target: iter(pred[target])}
    path = [target]
    while stack:
        node = path[-1]
        if node in sources:
            yield path[::-1]
            stack.popitem()
            path.pop()
            continue
        for predecessor in stack[node]:
            if predecessor in stack:
                continue
            stack[predecessor] = iter(pred[predecessor])
            path.append(predecessor)
            break
        else:
            stack.popitem()
            path.pop()
