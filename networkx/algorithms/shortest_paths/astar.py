"""Shortest paths and path lengths using the A* ("A star") algorithm."""

import decimal
import math
from decimal import Decimal, InvalidOperation
from decimal import Overflow as DecimalOverflow
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count
from numbers import Integral

import networkx as nx
from networkx.algorithms.shortest_paths.weighted import (
    _FRAC_ZERO,
    _fraction_to_float,
    _is_nan,
    _to_fraction,
    _weight_function,
)

__all__ = ["astar_path", "astar_path_length"]

_MAX_EXACT_FLOAT_INT = 1 << 53
_FLOAT_SCALE_THRESHOLD = float(1 << 40)
_MAX_EXACT_DEC_EXP = 1000
_MAX_DEC_PREC = 10000
_LOG10_2 = math.log10(2.0)


def _unwrap_scalar(val):
    """Unwrap non-builtin numeric scalars (e.g. NumPy scalars) to Python built-ins."""
    if val is None or type(val) in (int, float):
        return val
    item = getattr(val, "item", None)
    if callable(item):
        return item()
    return val


def _is_finite_number(val):
    tv = type(val)
    if tv is int:
        return True
    if tv is float:
        return math.isfinite(val)
    if isinstance(val, Decimal):
        return val.is_finite()
    if isinstance(val, (Integral, Fraction)):
        return True
    return math.isfinite(val)


def _is_huge_decimal(val):
    return (
        isinstance(val, Decimal)
        and val.is_finite()
        and val != 0
        and abs(val.adjusted()) > _MAX_EXACT_DEC_EXP
    )


def _float_add_lost_precision(a, b, s):
    """Return True if finite float addition ``s = a + b`` suffered absorption or severe loss."""
    if a == 0.0 or b == 0.0:
        return False
    if s in (a, b):
        return True
    aa = abs(a)
    ab = abs(b)
    if aa > ab:
        if aa > ab * _FLOAT_SCALE_THRESHOLD:
            return True
        if s != 0.0 and abs(s) * _FLOAT_SCALE_THRESHOLD < aa:
            return True
    else:
        if ab > aa * _FLOAT_SCALE_THRESHOLD:
            return True
        if s != 0.0 and abs(s) * _FLOAT_SCALE_THRESHOLD < ab:
            return True
    return False


def _add_lost_precision(a, b, s):
    """Return True if finite addition ``s = a + b`` overflowed or suffered severe loss."""
    ts = type(s)
    if ts is int:
        return False
    if ts is float:
        if not math.isfinite(s):
            return _is_finite_number(a) and _is_finite_number(b)
        if not (_is_finite_number(a) and _is_finite_number(b)):
            return False
        if type(a) is not float and abs(a) > _MAX_EXACT_FLOAT_INT:
            return True
        if type(b) is not float and abs(b) > _MAX_EXACT_FLOAT_INT:
            return True
        return _float_add_lost_precision(float(a), float(b), s)
    if isinstance(s, Decimal):
        if s.is_nan():
            return False
        if s.is_infinite():
            return _is_finite_number(a) and _is_finite_number(b)
        if not (_is_finite_number(a) and _is_finite_number(b)):
            return False
        try:
            return (s - a) != b or (s - b) != a
        except (OverflowError, DecimalOverflow):
            return True
    return False


def _compare_huge_decimal_fraction(dec_val, frac_val):
    """Return -1, 0, or 1 comparing finite nonzero ``Decimal`` and ``Fraction``."""
    if frac_val == 0:
        return -1 if dec_val.is_signed() else 1
    d_neg = dec_val.is_signed()
    f_neg = frac_val < 0
    if d_neg != f_neg:
        return -1 if d_neg else 1
    d_adj = dec_val.adjusted()
    p, q = abs(frac_val.numerator), frac_val.denominator
    f_approx_adj = math.floor((p.bit_length() - q.bit_length()) * _LOG10_2)
    if d_adj - f_approx_adj >= 2:
        return -1 if d_neg else 1
    if f_approx_adj - d_adj >= 2:
        return 1 if d_neg else -1
    if dec_val < frac_val:
        return -1
    return 1 if dec_val > frac_val else 0


def _exceeds_cutoff(val, cutoff):
    """Return True if ``val > cutoff`` without triggering ``decimal.FloatOperation``."""
    tv = type(val)
    tc = type(cutoff)
    if (tv is float or tv is int) and (tc is float or tc is int):
        return val > cutoff
    v_dec = isinstance(val, Decimal)
    c_dec = isinstance(cutoff, Decimal)
    if v_dec == c_dec:
        return val > cutoff
    if v_dec and isinstance(cutoff, float):
        if math.isnan(cutoff):
            return False
        if math.isinf(cutoff):
            if cutoff > 0:
                return False
            return not (val.is_infinite() and val.is_signed())
        if val.is_infinite():
            return not val.is_signed()
        return val > Decimal.from_float(cutoff)
    if c_dec and isinstance(val, float):
        if math.isnan(val):
            return False
        if math.isinf(val):
            if val < 0:
                return False
            return not (cutoff.is_infinite() and not cutoff.is_signed())
        if cutoff.is_infinite():
            return cutoff.is_signed()
        return Decimal.from_float(val) > cutoff
    if v_dec and isinstance(cutoff, Fraction) and _is_huge_decimal(val):
        return _compare_huge_decimal_fraction(val, cutoff) > 0
    if c_dec and isinstance(val, Fraction) and _is_huge_decimal(cutoff):
        return _compare_huge_decimal_fraction(cutoff, val) < 0
    return val > cutoff


def _to_exact_value(val):
    tv = type(val)
    if tv is float:
        return val if math.isinf(val) else Fraction(val)
    if isinstance(val, Decimal):
        if val.is_infinite():
            return -math.inf if val < 0 else math.inf
        if val == 0:
            return _FRAC_ZERO
        return Fraction(val)
    if isinstance(val, (int, Fraction)):
        return Fraction(val)
    if isinstance(val, Integral):
        return Fraction(int(val))
    if math.isinf(val):
        return -math.inf if val < 0 else math.inf
    return _to_fraction(val)


def _exact_add(a, b):
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a + b
    if a == math.inf:
        return math.nan if b == -math.inf else math.inf
    if a == -math.inf:
        return math.nan if b == math.inf else -math.inf
    return b


def _decimal_context_for_values(values, min_prec=64):
    """Build a widened Decimal context bounded in precision for huge-exponent search."""
    ctx = decimal.getcontext().copy()
    ctx.Emax = decimal.MAX_EMAX
    ctx.Emin = decimal.MIN_EMIN
    ctx.traps[DecimalOverflow] = False
    max_adj = None
    min_exp = None
    max_sig = 0
    count_vals = 0
    for val in values:
        if val is None:
            continue
        if isinstance(val, Decimal):
            if val.is_finite() and val != 0:
                count_vals += 1
                adj = val.adjusted()
                tup = val.as_tuple()
                exp = tup.exponent
                if isinstance(exp, int):
                    if max_adj is None or adj > max_adj:
                        max_adj = adj
                    if min_exp is None or exp < min_exp:
                        min_exp = exp
                sig = len(tup.digits)
                if sig > max_sig:
                    max_sig = sig
        elif isinstance(val, Integral) and val != 0:
            count_vals += 1
            iv = abs(int(val))
            int_adj = (iv.bit_length() * 30103) // 100000 + 1
            if max_adj is None or int_adj > max_adj:
                max_adj = int_adj
            if min_exp is None or 0 < min_exp:
                min_exp = 0
            if int_adj > max_sig:
                max_sig = int_adj
    extra = len(str(max(count_vals, 1))) + 10
    needed = max(min_prec, max_sig + extra)
    if max_adj is not None and min_exp is not None:
        span_needed = (max_adj - min_exp) + extra
        if span_needed > needed:
            needed = span_needed
    ctx.prec = min(decimal.MAX_PREC, max(ctx.prec, min(needed, _MAX_DEC_PREC)))
    return ctx


def _to_decimal_value(val):
    if isinstance(val, Decimal):
        return val
    if isinstance(val, Integral):
        return Decimal(int(val))
    if type(val) is float:
        if math.isinf(val):
            return Decimal("-Infinity") if val < 0 else Decimal("Infinity")
        return Decimal.from_float(val)
    if isinstance(val, Fraction):
        return Decimal(val.numerator) / Decimal(val.denominator)
    fv = float(val)
    if math.isinf(fv):
        return Decimal("-Infinity") if fv < 0 else Decimal("Infinity")
    return Decimal.from_float(fv)


def _astar_path_decimal(
    G,
    source,
    target,
    heuristic,
    weight,
    cutoff,
    seed_values=(),
    h_cache=None,
    w_cache=None,
):
    """Widened-context Decimal A* fallback for huge Decimal exponents."""
    seen = list(seed_values)
    if cutoff is not None:
        seen.append(cutoff)
    if h_cache is None:
        h_cache = {}
    G_succ = G._adj
    min_prec = 64

    while True:
        ctx = _decimal_context_for_values(seen, min_prec=min_prec)
        at_cap = ctx.prec >= _MAX_DEC_PREC
        restart = False
        with decimal.localcontext(ctx):
            dec_zero = Decimal(0)
            dec_cutoff = None if cutoff is None else _to_decimal_value(cutoff)
            c = count()
            queue = [(dec_zero, next(c), source, dec_zero, None)]
            enqueued = {}
            explored = {}

            while queue:
                _, __, curnode, dist, parent = heappop(queue)

                if curnode == target:
                    path = [curnode]
                    node = parent
                    while node is not None:
                        path.append(node)
                        node = explored[node]
                    path.reverse()
                    return path

                if curnode in explored:
                    if explored[curnode] is None:
                        continue
                    qcost, h = enqueued[curnode]
                    if qcost < dist:
                        continue

                explored[curnode] = parent

                for neighbor, w in G_succ[curnode].items():
                    if w_cache is None:
                        cost = _unwrap_scalar(weight(curnode, neighbor, w))
                    else:
                        edge_key = (curnode, neighbor)
                        if edge_key in w_cache:
                            cost = w_cache[edge_key]
                        else:
                            cost = _unwrap_scalar(weight(curnode, neighbor, w))
                            w_cache[edge_key] = cost
                    if cost is None or _is_nan(cost):
                        continue
                    if cost < 0:
                        raise ValueError(
                            f"Negative edge weight {cost} found; "
                            "A* does not support negative edge weights."
                        )
                    cost_dec = _to_decimal_value(cost)
                    ncost = dist + cost_dec
                    if not at_cap and _add_lost_precision(dist, cost_dec, ncost):
                        seen.append(dist)
                        seen.append(cost_dec)
                        min_prec = min(_MAX_DEC_PREC, ctx.prec * 2)
                        restart = True
                        break
                    if neighbor in enqueued:
                        qcost, h = enqueued[neighbor]
                        if qcost <= ncost:
                            continue
                    else:
                        if neighbor in h_cache:
                            h_raw = h_cache[neighbor]
                        else:
                            h_raw = _unwrap_scalar(heuristic(neighbor, target))
                            if _is_nan(h_raw):
                                raise ValueError("Heuristic value cannot be NaN")
                            h_cache[neighbor] = h_raw
                        h = _to_decimal_value(h_raw)

                    try:
                        fcost = ncost + h
                    except InvalidOperation:
                        raise ValueError("Heuristic value cannot be NaN") from None
                    if fcost.is_nan():
                        raise ValueError("Heuristic value cannot be NaN")
                    if not at_cap and _add_lost_precision(ncost, h, fcost):
                        seen.append(ncost)
                        seen.append(h)
                        min_prec = min(_MAX_DEC_PREC, ctx.prec * 2)
                        restart = True
                        break

                    if dec_cutoff is not None and (
                        ncost > dec_cutoff or fcost > dec_cutoff
                    ):
                        continue

                    enqueued[neighbor] = ncost, h
                    heappush(queue, (fcost, next(c), neighbor, ncost, curnode))

                if restart:
                    break

            if not restart:
                raise nx.NetworkXNoPath(f"Node {target} not reachable from {source}")


def _astar_path_exact(
    G, source, target, heuristic, weight, cutoff, h_cache=None, w_cache=None
):
    """Exact Fraction A* fallback (delegating huge Decimal exponents to widened Decimal)."""
    if h_cache is None:
        h_cache = {}
    if _is_huge_decimal(cutoff):
        return _astar_path_decimal(
            G,
            source,
            target,
            heuristic,
            weight,
            cutoff,
            seed_values=(cutoff,),
            h_cache=h_cache,
            w_cache=w_cache,
        )
    exact_cutoff = None if cutoff is None else _to_exact_value(cutoff)
    G_succ = G._adj
    c = count()
    queue = [(_FRAC_ZERO, next(c), source, _FRAC_ZERO, None)]
    enqueued = {}
    explored = {}

    while queue:
        _, __, curnode, dist, parent = heappop(queue)

        if curnode == target:
            path = [curnode]
            node = parent
            while node is not None:
                path.append(node)
                node = explored[node]
            path.reverse()
            return path

        if curnode in explored:
            if explored[curnode] is None:
                continue
            qcost, h = enqueued[curnode]
            if qcost < dist:
                continue

        explored[curnode] = parent

        for neighbor, w in G_succ[curnode].items():
            if w_cache is None:
                cost = _unwrap_scalar(weight(curnode, neighbor, w))
            else:
                edge_key = (curnode, neighbor)
                if edge_key in w_cache:
                    cost = w_cache[edge_key]
                else:
                    cost = _unwrap_scalar(weight(curnode, neighbor, w))
                    w_cache[edge_key] = cost
            if cost is None or _is_nan(cost):
                continue
            if cost < 0:
                raise ValueError(
                    f"Negative edge weight {cost} found; "
                    "A* does not support negative edge weights."
                )
            if _is_huge_decimal(cost):
                return _astar_path_decimal(
                    G,
                    source,
                    target,
                    heuristic,
                    weight,
                    cutoff,
                    seed_values=(cost,),
                    h_cache=h_cache,
                    w_cache=w_cache,
                )
            ncost = _exact_add(dist, _to_exact_value(cost))
            if neighbor in enqueued:
                qcost, h = enqueued[neighbor]
                if qcost <= ncost:
                    continue
            else:
                if neighbor in h_cache:
                    h_raw = h_cache[neighbor]
                else:
                    h_raw = _unwrap_scalar(heuristic(neighbor, target))
                    if _is_nan(h_raw):
                        raise ValueError("Heuristic value cannot be NaN")
                    h_cache[neighbor] = h_raw
                if _is_huge_decimal(h_raw):
                    return _astar_path_decimal(
                        G,
                        source,
                        target,
                        heuristic,
                        weight,
                        cutoff,
                        seed_values=(cost, h_raw),
                        h_cache=h_cache,
                        w_cache=w_cache,
                    )
                h = _to_exact_value(h_raw)

            fcost = _exact_add(ncost, h)
            if _is_nan(fcost):
                raise ValueError("Heuristic value cannot be NaN")

            if exact_cutoff is not None and (
                ncost > exact_cutoff or fcost > exact_cutoff
            ):
                continue

            enqueued[neighbor] = ncost, h
            heappush(queue, (fcost, next(c), neighbor, ncost, curnode))

    raise nx.NetworkXNoPath(f"Node {target} not reachable from {source}")


def _astar_fallback(
    G,
    source,
    target,
    heuristic,
    weight,
    cutoff,
    enqueued,
    h_rejected,
    w_cache,
    seed_values,
    extra_node=None,
    extra_h=None,
):
    h_cache = {node: item[1] for node, item in enqueued.items()}
    if h_rejected:
        h_cache.update(h_rejected)
    if extra_h is not None:
        h_cache[extra_node] = extra_h
    if _is_huge_decimal(cutoff) or any(_is_huge_decimal(v) for v in seed_values):
        return _astar_path_decimal(
            G,
            source,
            target,
            heuristic,
            weight,
            cutoff,
            seed_values=seed_values,
            h_cache=h_cache,
            w_cache=w_cache,
        )
    return _astar_path_exact(
        G,
        source,
        target,
        heuristic,
        weight,
        cutoff,
        h_cache=h_cache,
        w_cache=w_cache,
    )


def _sum_path_weights(weights):
    """Sum unwrapped path edge weights accurately while preserving return types."""
    if not weights:
        return 0

    has_float = False
    has_decimal = False
    has_fraction = False
    has_large_int = False
    all_float_or_int = True
    for w in weights:
        tw = type(w)
        if tw is float:
            has_float = True
        elif tw is int:
            if abs(w) > _MAX_EXACT_FLOAT_INT:
                has_large_int = True
        elif isinstance(w, Decimal):
            has_decimal = True
            all_float_or_int = False
        elif isinstance(w, Fraction):
            has_fraction = True
            all_float_or_int = False
        elif isinstance(w, Integral):
            if abs(int(w)) > _MAX_EXACT_FLOAT_INT:
                has_large_int = True
        else:
            all_float_or_int = False

    if has_decimal and not has_float and not has_fraction:
        acc = weights[0]
        needs_widened = False
        for w in weights[1:]:
            try:
                nxt = acc + w
            except (OverflowError, DecimalOverflow):
                needs_widened = True
                break
            if _add_lost_precision(acc, w, nxt):
                needs_widened = True
                break
            acc = nxt
        if not needs_widened:
            return acc
        with decimal.localcontext(_decimal_context_for_values(weights, min_prec=28)):
            dec_total = Decimal(0)
            for w in weights:
                dec_total += _to_decimal_value(w)
            return dec_total

    if has_float and not has_decimal:
        acc = weights[0]
        needs_exact = False
        for w in weights[1:]:
            try:
                nxt = acc + w
            except OverflowError:
                needs_exact = True
                break
            if _add_lost_precision(acc, w, nxt):
                needs_exact = True
                break
            acc = nxt
        if not needs_exact:
            return acc
        if all_float_or_int and not has_large_int:
            try:
                return math.fsum(weights)
            except (OverflowError, ValueError):
                pass
        total = _FRAC_ZERO
        for w in weights:
            total = _exact_add(total, _to_exact_value(w))
        return _fraction_to_float(total) if isinstance(total, Fraction) else total

    try:
        return sum(weights)
    except OverflowError:
        total = _FRAC_ZERO
        for w in weights:
            total = _exact_add(total, _to_exact_value(w))
        return _fraction_to_float(total) if isinstance(total, Fraction) else total


@nx._dispatchable(edge_attrs="weight", preserve_node_attrs="heuristic")
def astar_path(G, source, target, heuristic=None, weight="weight", *, cutoff=None):
    """Returns a list of nodes in a shortest path between source and target
    using the A* ("A-star") algorithm.

    There may be more than one shortest path.  This returns only one.

    Parameters
    ----------
    G : NetworkX graph

    source : node
       Starting node for path

    target : node
       Ending node for path

    heuristic : function
       A function to evaluate the estimate of the distance
       from the a node to the target.  The function takes
       two nodes arguments and must return a number.
       If the heuristic is inadmissible (if it might
       overestimate the cost of reaching the goal from a node),
       the result may not be a shortest path.
       The algorithm does not support updating heuristic
       values for the same node due to caching the first
       heuristic calculation per node.

    weight : string or function
       If this is a string, then edge weights will be accessed via the
       edge attribute with this key (that is, the weight of the edge
       joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
       such edge attribute exists, the weight of the edge is assumed to
       be one.
       If this is a function, the weight of an edge is the value
       returned by the function. The function must accept exactly three
       positional arguments: the two endpoints of an edge and the
       dictionary of edge attributes for that edge. The function must
       return a number or None to indicate a hidden edge.

    cutoff : float, optional
       If this is provided, the search will be bounded to this value. I.e. if
       the evaluation function surpasses this value for a node n, the node will not
       be expanded further and will be ignored. More formally, let h'(n) be the
       heuristic function, and g(n) be the cost of reaching n from the source node. Then,
       if g(n) + h'(n) > cutoff, the node will not be explored further.
       Note that if the heuristic is inadmissible, it is possible that paths
       are ignored even though they satisfy the cutoff.

    Raises
    ------
    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G = nx.path_graph(5)
    >>> print(nx.astar_path(G, 0, 4))
    [0, 1, 2, 3, 4]
    >>> G = nx.grid_graph(dim=[3, 3])  # nodes are two-tuples (x,y)
    >>> nx.set_edge_attributes(G, {e: e[1][0] * 2 for e in G.edges()}, "cost")
    >>> def dist(a, b):
    ...     (x1, y1) = a
    ...     (x2, y2) = b
    ...     return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
    >>> print(nx.astar_path(G, (0, 0), (2, 2), heuristic=dist, weight="cost"))
    [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The weight function can be used to hide edges by returning None.
    So ``weight = lambda u, v, d: 1 if d['color']=="red" else None``
    will find the shortest red path.

    See Also
    --------
    shortest_path, dijkstra_path

    """
    if source not in G:
        raise nx.NodeNotFound(f"Source {source} is not in G")

    if target not in G:
        raise nx.NodeNotFound(f"Target {target} is not in G")

    default_heuristic = heuristic is None
    if default_heuristic:
        # The default heuristic is h=0 - same as Dijkstra's algorithm
        def heuristic(u, v):
            return 0

    if cutoff is not None:
        cutoff = _unwrap_scalar(cutoff)
        if _is_nan(cutoff) or cutoff < 0:
            raise nx.NetworkXNoPath(f"Node {target} not reachable from {source}")
        if source == target and not default_heuristic:
            h0 = _unwrap_scalar(heuristic(source, target))
            if _is_nan(h0):
                raise ValueError("Heuristic value cannot be NaN")
            if _exceeds_cutoff(h0, cutoff):
                raise nx.NetworkXNoPath(f"Node {target} not reachable from {source}")

    weight = _weight_function(G, weight)
    w_cache = None if getattr(weight, "_nx_internal_weight", False) else {}
    h_rejected = {}

    G_succ = G._adj  # For speed-up (and works for both directed and undirected graphs)

    # The queue stores priority, node, cost to reach, and parent.
    # Uses Python heapq to keep in priority order.
    # Add a counter to the queue to prevent the underlying heap from
    # attempting to compare the nodes themselves. The hash breaks ties in the
    # priority and is guaranteed unique for all nodes in the graph.
    c = count()
    queue = [(0, next(c), source, 0, None)]

    # Maps enqueued nodes to distance of discovered paths and the
    # computed heuristics to target. We avoid computing the heuristics
    # more than once and inserting the node into the queue too many times.
    enqueued = {}
    # Maps explored nodes to parent closest to the source.
    explored = {}
    _inf = math.inf
    _ninf = -math.inf
    _scale = _FLOAT_SCALE_THRESHOLD

    while queue:
        # Pop the smallest item from queue.
        _, __, curnode, dist, parent = heappop(queue)

        if curnode == target:
            path = [curnode]
            node = parent
            while node is not None:
                path.append(node)
                node = explored[node]
            path.reverse()
            return path

        if curnode in explored:
            # Do not override the parent of starting node
            if explored[curnode] is None:
                continue

            # Skip bad paths that were enqueued before finding a better one
            qcost, h = enqueued[curnode]
            if qcost < dist:
                continue

        explored[curnode] = parent

        for neighbor, w in G_succ[curnode].items():
            if w_cache is None:
                cost = weight(curnode, neighbor, w)
                if type(cost) not in (int, float):
                    cost = _unwrap_scalar(cost)
            else:
                edge_key = (curnode, neighbor)
                if edge_key in w_cache:
                    cost = w_cache[edge_key]
                else:
                    cost = _unwrap_scalar(weight(curnode, neighbor, w))
                    w_cache[edge_key] = cost
            if cost is None:
                continue
            tcost = type(cost)
            if tcost is float:
                if cost != cost:
                    continue
            elif tcost is not int and _is_nan(cost):
                continue
            if cost < 0:
                raise ValueError(
                    f"Negative edge weight {cost} found; "
                    "A* does not support negative edge weights."
                )
            try:
                ncost = dist + cost
            except (OverflowError, DecimalOverflow):
                return _astar_fallback(
                    G,
                    source,
                    target,
                    heuristic,
                    weight,
                    cutoff,
                    enqueued,
                    h_rejected,
                    w_cache,
                    (dist, cost),
                )
            tn = type(ncost)
            if tn is float:
                if type(dist) is float and tcost is float:
                    if _ninf < ncost < _inf:
                        if dist > 0.0 and cost > 0.0:
                            if dist > cost * _scale or cost > dist * _scale:
                                return _astar_fallback(
                                    G,
                                    source,
                                    target,
                                    heuristic,
                                    weight,
                                    cutoff,
                                    enqueued,
                                    h_rejected,
                                    w_cache,
                                    (dist, cost),
                                )
                        elif dist != 0.0 and cost != 0.0:
                            if _float_add_lost_precision(dist, cost, ncost):
                                return _astar_fallback(
                                    G,
                                    source,
                                    target,
                                    heuristic,
                                    weight,
                                    cutoff,
                                    enqueued,
                                    h_rejected,
                                    w_cache,
                                    (dist, cost),
                                )
                    elif _add_lost_precision(dist, cost, ncost):
                        return _astar_fallback(
                            G,
                            source,
                            target,
                            heuristic,
                            weight,
                            cutoff,
                            enqueued,
                            h_rejected,
                            w_cache,
                            (dist, cost),
                        )
                elif not (dist == 0 and type(dist) is int and tcost is float):
                    if _add_lost_precision(dist, cost, ncost):
                        return _astar_fallback(
                            G,
                            source,
                            target,
                            heuristic,
                            weight,
                            cutoff,
                            enqueued,
                            h_rejected,
                            w_cache,
                            (dist, cost),
                        )
            elif tn is not int:
                if _add_lost_precision(dist, cost, ncost):
                    return _astar_fallback(
                        G,
                        source,
                        target,
                        heuristic,
                        weight,
                        cutoff,
                        enqueued,
                        h_rejected,
                        w_cache,
                        (dist, cost),
                    )
            if neighbor in enqueued:
                qcost, h = enqueued[neighbor]
                # if qcost <= ncost, a less costly path from the
                # neighbor to the source was already determined.
                # Therefore, we won't attempt to push this neighbor
                # to the queue
                if qcost <= ncost:
                    continue
            elif default_heuristic:
                h = 0
            elif h_rejected and neighbor in h_rejected:
                h = h_rejected[neighbor]
            else:
                h = _unwrap_scalar(heuristic(neighbor, target))
                if _is_nan(h):
                    raise ValueError("Heuristic value cannot be NaN")

            if default_heuristic:
                fcost = ncost
            else:
                try:
                    fcost = ncost + h
                except InvalidOperation:
                    raise ValueError("Heuristic value cannot be NaN") from None
                except (OverflowError, DecimalOverflow):
                    return _astar_fallback(
                        G,
                        source,
                        target,
                        heuristic,
                        weight,
                        cutoff,
                        enqueued,
                        h_rejected,
                        w_cache,
                        (ncost, h),
                        extra_node=neighbor,
                        extra_h=h,
                    )
                tf = type(fcost)
                if tf is float:
                    if tn is float and type(h) is float:
                        if _ninf < fcost < _inf:
                            if ncost > 0.0 and h > 0.0:
                                if ncost > h * _scale or h > ncost * _scale:
                                    return _astar_fallback(
                                        G,
                                        source,
                                        target,
                                        heuristic,
                                        weight,
                                        cutoff,
                                        enqueued,
                                        h_rejected,
                                        w_cache,
                                        (ncost, h),
                                        extra_node=neighbor,
                                        extra_h=h,
                                    )
                            elif ncost != 0.0 and h != 0.0:
                                if _float_add_lost_precision(ncost, h, fcost):
                                    return _astar_fallback(
                                        G,
                                        source,
                                        target,
                                        heuristic,
                                        weight,
                                        cutoff,
                                        enqueued,
                                        h_rejected,
                                        w_cache,
                                        (ncost, h),
                                        extra_node=neighbor,
                                        extra_h=h,
                                    )
                        else:
                            if _add_lost_precision(ncost, h, fcost):
                                return _astar_fallback(
                                    G,
                                    source,
                                    target,
                                    heuristic,
                                    weight,
                                    cutoff,
                                    enqueued,
                                    h_rejected,
                                    w_cache,
                                    (ncost, h),
                                    extra_node=neighbor,
                                    extra_h=h,
                                )
                            if fcost != fcost:
                                raise ValueError("Heuristic value cannot be NaN")
                    elif not (
                        (h == 0 and type(h) is int and tn is float)
                        or (ncost == 0 and tn is int and type(h) is float)
                    ):
                        if _add_lost_precision(ncost, h, fcost):
                            return _astar_fallback(
                                G,
                                source,
                                target,
                                heuristic,
                                weight,
                                cutoff,
                                enqueued,
                                h_rejected,
                                w_cache,
                                (ncost, h),
                                extra_node=neighbor,
                                extra_h=h,
                            )
                        if fcost != fcost:
                            raise ValueError("Heuristic value cannot be NaN")
                elif tf is not int:
                    if _is_nan(fcost):
                        raise ValueError("Heuristic value cannot be NaN")
                    if _add_lost_precision(ncost, h, fcost):
                        return _astar_fallback(
                            G,
                            source,
                            target,
                            heuristic,
                            weight,
                            cutoff,
                            enqueued,
                            h_rejected,
                            w_cache,
                            (ncost, h),
                            extra_node=neighbor,
                            extra_h=h,
                        )

            if cutoff is not None and (
                _exceeds_cutoff(ncost, cutoff) or _exceeds_cutoff(fcost, cutoff)
            ):
                if not default_heuristic and neighbor not in enqueued:
                    h_rejected[neighbor] = h
                continue

            enqueued[neighbor] = ncost, h
            heappush(queue, (fcost, next(c), neighbor, ncost, curnode))

    raise nx.NetworkXNoPath(f"Node {target} not reachable from {source}")


@nx._dispatchable(edge_attrs="weight", preserve_node_attrs="heuristic")
def astar_path_length(
    G, source, target, heuristic=None, weight="weight", *, cutoff=None
):
    """Returns the length of the shortest path between source and target using
    the A* ("A-star") algorithm.

    Parameters
    ----------
    G : NetworkX graph

    source : node
       Starting node for path

    target : node
       Ending node for path

    heuristic : function
       A function to evaluate the estimate of the distance
       from the a node to the target.  The function takes
       two nodes arguments and must return a number.
       If the heuristic is inadmissible (if it might
       overestimate the cost of reaching the goal from a node),
       the result may not be a shortest path.
       The algorithm does not support updating heuristic
       values for the same node due to caching the first
       heuristic calculation per node.

    weight : string or function
       If this is a string, then edge weights will be accessed via the
       edge attribute with this key (that is, the weight of the edge
       joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
       such edge attribute exists, the weight of the edge is assumed to
       be one.
       If this is a function, the weight of an edge is the value
       returned by the function. The function must accept exactly three
       positional arguments: the two endpoints of an edge and the
       dictionary of edge attributes for that edge. The function must
       return a number or None to indicate a hidden edge.

    cutoff : float, optional
       If this is provided, the search will be bounded to this value. I.e. if
       the evaluation function surpasses this value for a node n, the node will not
       be expanded further and will be ignored. More formally, let h'(n) be the
       heuristic function, and g(n) be the cost of reaching n from the source node. Then,
       if g(n) + h'(n) > cutoff, the node will not be explored further.
       Note that if the heuristic is inadmissible, it is possible that paths
       are ignored even though they satisfy the cutoff.

    Raises
    ------
    NetworkXNoPath
        If no path exists between source and target.

    See Also
    --------
    astar_path

    """
    if source not in G or target not in G:
        msg = f"Either source {source} or target {target} is not in G"
        raise nx.NodeNotFound(msg)

    weight = _weight_function(G, weight)
    path = astar_path(G, source, target, heuristic, weight, cutoff=cutoff)
    weights = [
        _unwrap_scalar(weight(u, v, G[u][v])) for u, v in zip(path[:-1], path[1:])
    ]
    return _sum_path_weights(weights)
