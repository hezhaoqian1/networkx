"""Floyd-Warshall algorithm for shortest paths."""

import math
import sys
from collections import defaultdict, deque
from contextlib import nullcontext
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, Decimal, getcontext, localcontext
from fractions import Fraction
from numbers import Integral

import networkx as nx
from networkx.algorithms.shortest_paths.weighted import (
    _FRAC_ZERO,
    _MAX_EXACT_FLOAT_INT,
    _exact_cycle_is_negative,
    _fraction_to_float,
    _is_nan,
    _needs_exact_float_fallback,
    _to_fraction,
    _weight_function,
)

__all__ = [
    "floyd_warshall",
    "floyd_warshall_predecessor_and_distance",
    "reconstruct_path",
    "floyd_warshall_numpy",
    "floyd_warshall_tree",
]

_MAX_EXACT_DEC_EXP = 1000
_MAX_FRAC_LCM = 1 << 90


def _cycle_weights_negative(cycle, edge_w):
    """Return True iff the directed cycle `[c_0, ..., c_{k-1}]` has exact negative sum."""
    weights = [edge_w[cycle[i]][cycle[i + 1]] for i in range(len(cycle) - 1)]
    weights.append(edge_w[cycle[-1]][cycle[0]])
    return _exact_cycle_is_negative(weights)


def _has_inexact_or_large_int_weight(G, weight):
    """Return True if any edge in `G` has an inexact weight or large int.

    An integer weight is considered large if ``|w| > 2**53 // max(len(G), 1)``,
    since any simple path or cycle of at most ``len(G)`` edges with smaller
    integer weights sums exactly in IEEE-754 ``float64``.
    """
    max_safe_int = _MAX_EXACT_FLOAT_INT // max(len(G), 1)
    if G.is_multigraph():
        for _, nbrs in G._adj.items():
            for keys in nbrs.values():
                for attr in keys.values():
                    w = attr.get(weight, 1)
                    if type(w) is int:
                        if abs(w) > max_safe_int:
                            return True
                    elif not isinstance(w, Integral) or abs(int(w)) > max_safe_int:
                        return True
    else:
        for _, nbrs in G._adj.items():
            for attr in nbrs.values():
                w = attr.get(weight, 1)
                if type(w) is int:
                    if abs(w) > max_safe_int:
                        return True
                elif not isinstance(w, Integral) or abs(int(w)) > max_safe_int:
                    return True
    return False


def _dist_to_float(d):
    """Convert a distance value to float without overflowing on huge exact values."""
    if type(d) is float:
        return d
    if type(d) is int:
        try:
            return float(d)
        except OverflowError:
            return -math.inf if d < 0 else math.inf
    if isinstance(d, Fraction):
        return _fraction_to_float(d)
    if isinstance(d, Integral):
        d_int = int(d)
        try:
            return float(d_int)
        except OverflowError:
            return -math.inf if d_int < 0 else math.inf
    if _is_nan(d):
        return math.nan
    try:
        return float(d)
    except OverflowError:
        return -math.inf if d < 0 else math.inf


def _multigraph_min_ignore_nan(ws, nonedge=math.inf):
    """Return the minimum non-NaN, non-None weight from parallel edge weights."""
    best = None
    saw_nan = False
    for w in ws:
        tw = type(w)
        if tw is float:
            if w != w:
                saw_nan = True
                continue
        elif tw is not int:
            if w is None:
                continue
            item_fn = getattr(w, "item", None)
            if callable(item_fn):
                w = item_fn()
                if w is None:
                    continue
            if _is_nan(w):
                saw_nan = True
                continue
        if best is None or w < best:
            best = w
    if best is not None:
        return best
    return math.nan if saw_nan else nonedge


def _floyd_numpy_weight(G, weight):
    """Return a weight function for ``floyd_warshall_numpy`` exact fallbacks."""
    if G.is_multigraph():

        def _wrapped_multi(u, v, d):
            return _multigraph_min_ignore_nan(
                [attr.get(weight, 1) for attr in d.values()],
                nonedge=None,
            )

        return _wrapped_multi

    def _wrapped_simple(u, v, d):
        return d.get(weight, 1)

    return _wrapped_simple


def _is_overflowing_finite_weight(w, max_safe_float, max_safe_int):
    """Return True if `w` is finite and large enough to overflow float64 sums."""
    tw = type(w)
    if tw is float:
        return math.isfinite(w) and (w > max_safe_float or w < -max_safe_float)
    if tw is int:
        return w > max_safe_int or w < -max_safe_int
    if w is None:
        return False
    if isinstance(w, Decimal):
        if w.is_nan() or w.is_infinite():
            return False
        f_w = float(w)
        return not math.isfinite(f_w) or f_w > max_safe_float or f_w < -max_safe_float
    if isinstance(w, float):
        f_w = float(w)
        return math.isfinite(f_w) and (f_w > max_safe_float or f_w < -max_safe_float)
    if isinstance(w, Integral):
        w_int = int(w)
        return w_int > max_safe_int or w_int < -max_safe_int
    if isinstance(w, Fraction):
        try:
            f_w = float(w)
        except OverflowError:
            return True
        return not math.isfinite(f_w) or f_w > max_safe_float or f_w < -max_safe_float
    if _is_nan(w):
        return False
    try:
        f_w = float(w)
    except OverflowError:
        return True
    return math.isfinite(f_w) and (f_w > max_safe_float or f_w < -max_safe_float)


def _has_overflowing_finite_weight(G, weight):
    """Return True if any non-self-loop edge has a finite weight that can overflow float64."""
    n = max(len(G), 1)
    max_safe_float = sys.float_info.max / (2 * n)
    max_safe_int = int(sys.float_info.max) // (2 * n)
    if G.is_multigraph():
        for u, nbrs in G._adj.items():
            for v, keys in nbrs.items():
                if u == v:
                    continue
                for attr in keys.values():
                    if _is_overflowing_finite_weight(
                        attr.get(weight, 1), max_safe_float, max_safe_int
                    ):
                        return True
    else:
        for u, nbrs in G._adj.items():
            for v, attr in nbrs.items():
                if u == v:
                    continue
                if _is_overflowing_finite_weight(
                    attr.get(weight, 1), max_safe_float, max_safe_int
                ):
                    return True
    return False


def _has_overflowing_or_cancelling_weight(G, weight):
    """Return True if non-self-loop edge weights risk float64 overflow or cancellation."""
    n = max(len(G), 1)
    max_safe_float = sys.float_info.max / (2 * n)
    max_safe_int = int(sys.float_info.max) // (2 * n)
    max_exact_int = _MAX_EXACT_FLOAT_INT // n
    n_dec_digits = len(str(n))
    has_finite_pos = False
    has_finite_neg = False
    has_exact_lossy = False
    has_float = False
    has_decimal = False
    has_fraction = False
    has_nonzero_int = False
    max_int_bits = 0
    dec_max_hi = None
    dec_min_lo = None
    frac_lcm = 1
    frac_lcm_overflow = False
    max_pos = 0.0
    max_neg = 0.0
    min_pos = math.inf

    def _record(w):
        nonlocal has_finite_pos, has_finite_neg, has_exact_lossy
        nonlocal has_float, has_decimal, has_fraction, has_nonzero_int, max_int_bits
        nonlocal dec_max_hi, dec_min_lo, frac_lcm, frac_lcm_overflow
        nonlocal max_pos, max_neg, min_pos
        tw = type(w)
        if tw is not int and tw is not float:
            if w is None:
                return False
            item_fn = getattr(w, "item", None)
            if callable(item_fn):
                w = item_fn()
                if w is None:
                    return False
                tw = type(w)
        if _is_overflowing_finite_weight(w, max_safe_float, max_safe_int):
            return True
        if tw is int:
            if w == 0:
                return False
            has_nonzero_int = True
            bl = w.bit_length()
            if bl > max_int_bits:
                max_int_bits = bl
            if abs(w) > max_exact_int:
                has_exact_lossy = True
            fw = float(w)
        elif tw is float:
            if not math.isfinite(w):
                return False
            has_float = True
            if w == 0.0:
                return False
            fw = w
        elif isinstance(w, Decimal):
            if w.is_nan() or w.is_infinite():
                return False
            has_decimal = True
            if w == 0:
                return False
            hi = w.adjusted()
            lo = w.as_tuple().exponent
            if isinstance(lo, int):
                if dec_max_hi is None or hi > dec_max_hi:
                    dec_max_hi = hi
                if dec_min_lo is None or lo < dec_min_lo:
                    dec_min_lo = lo
            fw = float(w)
            if not math.isfinite(fw) or fw == 0.0:
                has_exact_lossy = True
                if w > 0:
                    has_finite_pos = True
                else:
                    has_finite_neg = True
                return False
            if abs(fw) < sys.float_info.min or abs(fw) > max_exact_int:
                has_exact_lossy = True
        elif isinstance(w, Fraction):
            has_fraction = True
            if w == 0:
                return False
            num = abs(w.numerator)
            den = w.denominator
            if not frac_lcm_overflow:
                if den > _MAX_FRAC_LCM:
                    frac_lcm_overflow = True
                else:
                    frac_lcm = math.lcm(frac_lcm, den)
                    if frac_lcm > _MAX_FRAC_LCM:
                        frac_lcm_overflow = True
            if num > max_exact_int or den > max_exact_int:
                has_exact_lossy = True
            try:
                fw = float(w)
            except OverflowError:
                return True
            if not math.isfinite(fw) or fw == 0.0:
                has_exact_lossy = True
                if w > 0:
                    has_finite_pos = True
                else:
                    has_finite_neg = True
                return False
            if abs(fw) < sys.float_info.min:
                has_exact_lossy = True
        elif isinstance(w, Integral):
            wi = int(w)
            if wi == 0:
                return False
            has_nonzero_int = True
            bl = wi.bit_length()
            if bl > max_int_bits:
                max_int_bits = bl
            if abs(wi) > max_exact_int:
                has_exact_lossy = True
            fw = float(wi)
        elif isinstance(w, float):
            fw = float(w)
            if not math.isfinite(fw):
                return False
            has_float = True
            if fw == 0.0:
                return False
        else:
            if _is_nan(w):
                return False
            try:
                fw = float(w)
            except OverflowError:
                return True
            if not math.isfinite(fw) or fw == 0.0:
                return False
        if fw > 0.0:
            has_finite_pos = True
            if fw > max_pos:
                max_pos = fw
            if fw < min_pos:
                min_pos = fw
        else:
            has_finite_neg = True
            aw = -fw
            if aw > max_neg:
                max_neg = aw
            if aw < min_pos:
                min_pos = aw
        return False

    if G.is_multigraph():
        for u, nbrs in G._adj.items():
            for v, keys in nbrs.items():
                if u == v:
                    continue
                w = _multigraph_min_ignore_nan(
                    [attr.get(weight, 1) for attr in keys.values()]
                )
                if _record(w):
                    return True
    else:
        for u, nbrs in G._adj.items():
            for v, attr in nbrs.items():
                if u == v:
                    continue
                if _record(attr.get(weight, 1)):
                    return True

    if not (has_finite_pos and has_finite_neg):
        return False
    if (
        has_exact_lossy
        or (has_decimal and has_fraction)
        or (has_decimal and has_float)
        or (has_float and has_fraction)
    ):
        return True
    if has_decimal and dec_max_hi is not None:
        if has_nonzero_int:
            dec_min_lo = min(dec_min_lo, 0)
            int_hi = int(max_int_bits * 0.30103) + 1
            if int_hi > dec_max_hi:
                dec_max_hi = int_hi
        if dec_max_hi - dec_min_lo + 1 + n_dec_digits > 10:
            return True
    cancel_scale = min(max_pos, max_neg)
    budget = (1 << 36) / (2 * n)
    if has_fraction and (frac_lcm_overflow or cancel_scale * frac_lcm > budget):
        return True
    return cancel_scale > 0.0 and cancel_scale / min_pos > budget


def _has_decimal_snan_weight(G, weight):
    """Return True if any edge in `G` has a signaling NaN Decimal weight."""
    if G.is_multigraph():
        for _, nbrs in G._adj.items():
            for keys in nbrs.values():
                for attr in keys.values():
                    w = attr.get(weight, 1)
                    if isinstance(w, Decimal) and w.is_snan():
                        return True
    else:
        for _, nbrs in G._adj.items():
            for attr in nbrs.values():
                w = attr.get(weight, 1)
                if isinstance(w, Decimal) and w.is_snan():
                    return True
    return False


def _has_none_weight_attr(G):
    """Return True if any edge in `G` has a literal ``None`` attribute key."""
    if G.is_multigraph():
        for _, nbrs in G._adj.items():
            for keys in nbrs.values():
                for attr in keys.values():
                    if None in attr:
                        return True
    else:
        for _, nbrs in G._adj.items():
            for attr in nbrs.values():
                if None in attr:
                    return True
    return False


def _edge_w_weight(u, v, w):
    """Weight adapter reading pre-evaluated edge weights from ``edge_w``."""
    return w


setattr(_edge_w_weight, "_nx_internal_weight", True)


def _compute_johnson_potential(G, dist):
    """Compute ``h[v] = min_u dist[u][v]`` without mutating ``dist``."""
    h = dict.fromkeys(G, 0)
    for u in G:
        du = dist.get(u)
        if du is None:
            continue
        for v, d_uv in du.items():
            if not _is_nan(d_uv) and d_uv < h[v]:
                h[v] = d_uv
    return h


def _verify_johnson_potential(G_succ, weight_fn, h):
    """Return True if float64 distances with potential ``h`` may hide a negative cycle.

    First checks ``_needs_exact_float_fallback`` directly on ``h``. Because
    Floyd-Warshall sums along paths in node-order parenthesizations, float64
    non-associativity can leave 1-ULP ``h[u] + w < h[v]`` mismatches on normal
    negative-edge graphs without negative cycles. When the direct check fails,
    performs a bounded SPFA polish on ``h`` and re-verifies with
    ``_needs_exact_float_fallback``. Any finite potential passing
    ``_needs_exact_float_fallback`` proves no negative cycle exists.
    """
    if not _needs_exact_float_fallback(G_succ, weight_fn, h, h):
        return False

    inf = float("inf")
    isfinite = math.isfinite
    for u, hu in h.items():
        if type(hu) is float:
            if not isfinite(hu):
                return True
        elif type(hu) is int:
            if hu > _MAX_EXACT_FLOAT_INT or hu < -_MAX_EXACT_FLOAT_INT:
                return True
            h[u] = float(hu)
        elif isinstance(hu, float):
            hu = float(hu)
            if not isfinite(hu):
                return True
            h[u] = hu
        elif isinstance(hu, Integral):
            hu_int = int(hu)
            if hu_int > _MAX_EXACT_FLOAT_INT or hu_int < -_MAX_EXACT_FLOAT_INT:
                return True
            h[u] = float(hu_int)
        else:
            return True

    q = deque()
    in_q = set()
    changed = False
    for u in h:
        hu = h[u]
        for v, e in G_succ[u].items():
            w_e = weight_fn(u, v, e)
            if type(w_e) is float:
                if w_e != w_e or w_e == inf:
                    continue
                w = w_e
            elif type(w_e) is int:
                if w_e > _MAX_EXACT_FLOAT_INT or w_e < -_MAX_EXACT_FLOAT_INT:
                    return True
                w = float(w_e)
            elif isinstance(w_e, float):
                w = float(w_e)
                if w != w or w == inf:
                    continue
            elif isinstance(w_e, Integral):
                w_int = int(w_e)
                if w_int > _MAX_EXACT_FLOAT_INT or w_int < -_MAX_EXACT_FLOAT_INT:
                    return True
                w = float(w_int)
            else:
                if w_e is None or _is_nan(w_e) or w_e == inf:
                    continue
                return True
            if not isfinite(w):
                return True
            if u == v:
                if w < 0.0:
                    return True
                continue
            s = hu + w
            if not isfinite(s):
                return True
            if s < h[v]:
                h[v] = s
                changed = True
                if v not in in_q:
                    q.append(v)
                    in_q.add(v)

    if not changed:
        return True

    budget = 4 * len(h)
    pops = 0
    while q:
        pops += 1
        if pops > budget:
            return True
        u = q.popleft()
        in_q.remove(u)
        hu = h[u]
        for v, e in G_succ[u].items():
            if u == v:
                continue
            w_e = weight_fn(u, v, e)
            if type(w_e) is float:
                if w_e != w_e or w_e == inf:
                    continue
                w = w_e
            elif type(w_e) is int:
                w = float(w_e)
            elif isinstance(w_e, float):
                w = float(w_e)
                if w != w or w == inf:
                    continue
            elif isinstance(w_e, Integral):
                w = float(int(w_e))
            else:
                if w_e is None or _is_nan(w_e) or w_e == inf:
                    continue
                return True
            s = hu + w
            if not isfinite(s):
                return True
            if s < h[v]:
                h[v] = s
                if v not in in_q:
                    q.append(v)
                    in_q.add(v)

    return _needs_exact_float_fallback(G_succ, weight_fn, h, h)


_SPLIT_ZERO = (0, _FRAC_ZERO)


def _fraction_terminating_exp(den):
    """Return ``k >= 0`` if ``den = 2^a * 5^b`` with ``k = max(a, b)``, else ``None``."""
    a = (den & -den).bit_length() - 1
    rem = den >> a
    b = 0
    while rem % 15625 == 0:
        rem //= 15625
        b += 6
    while rem % 5 == 0:
        rem //= 5
        b += 1
    if rem != 1:
        return None
    return a if a >= b else b


def _fraction_to_exact_decimal(q):
    """Convert a ``Fraction`` to ``Decimal`` without truncating terminating values."""
    num = q.numerator
    den = q.denominator
    if den == 1:
        return Decimal(num)
    k = _fraction_terminating_exp(den)
    num_digits = (abs(num).bit_length() * 30103) // 100000 + 2
    if k is not None:
        needed_prec = num_digits + k + 4
        exp_need = num_digits + k + 16
        with localcontext() as ctx:
            ctx.clamp = 0
            if needed_prec > ctx.prec:
                ctx.prec = min(MAX_PREC, needed_prec)
            if exp_need > ctx.Emax:
                ctx.Emax = min(MAX_EMAX, exp_need)
            if -exp_need < ctx.Emin:
                ctx.Emin = max(MIN_EMIN, -exp_need)
            return Decimal(num) / Decimal(den)
    den_digits = (den.bit_length() * 30103) // 100000 + 2
    exp_need = max(num_digits, den_digits) + 16
    cur = getcontext()
    if exp_need > cur.Emax or -exp_need < cur.Emin or cur.clamp:
        with localcontext() as ctx:
            ctx.clamp = 0
            if exp_need > ctx.Emax:
                ctx.Emax = min(MAX_EMAX, exp_need)
            if -exp_need < ctx.Emin:
                ctx.Emin = max(MIN_EMIN, -exp_need)
            return Decimal(num) / Decimal(den)
    return Decimal(num) / Decimal(den)


def _dec_add_exact_no_zero(a, b):
    """Add ``Decimal``/``int`` values without zero-operand exponent rounding."""
    if a == 0:
        return b
    if b == 0:
        return a
    res = a + b
    return 0 if res == 0 else res


def _split_lt(a, b):
    """Return True iff exact split sum ``a[0] + a[1] < b[0] + b[1]``."""
    d1, q1 = a
    d2, q2 = b
    if q1 == q2:
        return d1 < d2
    if d1 == d2:
        return q1 < q2
    if d2 == 0:
        diff_d = d1
    elif d1 == 0:
        diff_d = d2.copy_negate() if isinstance(d2, Decimal) else -d2
    else:
        diff_d = d1 - d2
    return diff_d < (q2 - q1)


def _split_to_decimal(d, q):
    """Convert an exact split pair ``(dec_or_int, Fraction)`` to ``Decimal``."""
    if q == 0:
        if d == 0:
            return Decimal(0)
        return d if isinstance(d, Decimal) else Decimal(d)
    if d == 0:
        return _fraction_to_exact_decimal(q)
    dec = d if isinstance(d, Decimal) else Decimal(d)
    num = q.numerator
    den = q.denominator
    d_hi = dec.adjusted()
    d_lo = dec.as_tuple().exponent
    if not isinstance(d_lo, int):
        return dec
    if den == 1 or _fraction_terminating_exp(den) is not None:
        dq = _fraction_to_exact_decimal(q)
        q_hi = dq.adjusted()
        q_lo = dq.as_tuple().exponent
        if isinstance(q_lo, int):
            hi = d_hi if d_hi >= q_hi else q_hi
            lo = d_lo if d_lo <= q_lo else q_lo
            needed_prec = (hi - lo + 1) + 16
            exp_need = max(abs(hi), abs(lo)) + 16
            with localcontext() as ctx:
                ctx.clamp = 0
                if needed_prec > ctx.prec:
                    ctx.prec = min(MAX_PREC, needed_prec)
                if exp_need > ctx.Emax:
                    ctx.Emax = min(MAX_EMAX, exp_need)
                if -exp_need < ctx.Emin:
                    ctx.Emin = max(MIN_EMIN, -exp_need)
                res = dec + dq
                return Decimal(0) if res == 0 else res
    # Non-terminating Fraction: preserve exact rounding in caller ctx.prec while
    # widening Emax/Emin and avoiding giant Fraction allocation on separated scales.
    caller_prec = getcontext().prec
    diff_bits = abs(num).bit_length() - den.bit_length()
    q_hi_min = ((diff_bits - 1) * (30102 if diff_bits >= 1 else 30103)) // 100000 - 1
    q_hi_max = ((diff_bits + 1) * (30103 if diff_bits >= -1 else 30102)) // 100000 + 1
    p = min(d_lo, d_hi - caller_prec) - 3
    if q_hi_max < p:
        sticky = Decimal((1 if num < 0 else 0, (1,), p))
        exp_need = max(abs(d_hi), abs(p)) + 16
        with localcontext() as ctx:
            ctx.clamp = 0
            if exp_need > ctx.Emax:
                ctx.Emax = min(MAX_EMAX, exp_need)
            if -exp_need < ctx.Emin:
                ctx.Emin = max(MIN_EMIN, -exp_need)
            return dec + sticky
    den_digits = (den.bit_length() * 30103) // 100000 + 2
    q_lo_bound = min(0, q_hi_min - caller_prec) - den_digits - 4
    if d_hi < q_lo_bound:
        return _fraction_to_exact_decimal(q)
    return _fraction_to_exact_decimal(Fraction(dec) + q)


def _floyd_warshall_exact(G, edge_w):
    """Exact Fraction/widened-Decimal Floyd-Warshall fallback for inexact drift.

    Every entry stores ``(flag, key, hops, tag, ftype)`` where finite distances
    use ``(0, value, hops, tag, ftype)`` and ``-inf`` distances use
    ``(-1, hops, hops, tag, ftype)``. Type tags follow the lattice
    ``0=int/Integral, 1=Fraction, 2=float/subclass, 3=Decimal`` so each
    ``(u, v)`` pair preserves its own path numeric representation. Relaxations
    compare ``(flag, key)`` so finite paths compare by exact weight while
    ``-inf`` relaxations strictly reduce exact hop count and cannot cycle in
    ``pred``, and any ``-inf`` or negative weight on the diagonal raises
    ``NetworkXUnbounded``. Direct ``NaN`` and ``+inf`` edges are preserved
    without participating in relaxations. Extreme-exponent ``Decimal`` inputs
    (``|exp| > _MAX_EXACT_DEC_EXP``) stay in a widened ``Decimal`` local
    context rather than constructing giant ``Fraction`` integers; when combined
    with ``Fraction`` edges, finite distances are stored as exact split pairs
    ``(dec_part, frac_part)`` summed without intermediate rounding and converted
    to ``Decimal`` only on output.
    """
    has_huge_dec = False
    has_fraction = False
    dec_max_hi = None
    dec_min_lo = None
    dec_max_abs_exp = 0
    max_int_bits = 0
    for u, nbrs in edge_w.items():
        for v, w in nbrs.items():
            if u == v:
                continue
            if isinstance(w, Decimal):
                if w.is_finite() and w != 0:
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
                        if abs_exp > _MAX_EXACT_DEC_EXP:
                            has_huge_dec = True
            elif isinstance(w, Fraction):
                has_fraction = True
            elif type(w) is int:
                if w != 0:
                    bl = w.bit_length()
                    if bl > max_int_bits:
                        max_int_bits = bl
            elif isinstance(w, Integral):
                wi = int(w)
                if wi != 0:
                    bl = wi.bit_length()
                    if bl > max_int_bits:
                        max_int_bits = bl

    use_split = has_huge_dec and has_fraction
    dec_needed_prec = 0
    dec_exp_limit = 0
    if has_huge_dec:
        if max_int_bits > 0:
            int_hi = (max_int_bits * 30103) // 100000 + 1
            dec_max_hi = int_hi if dec_max_hi is None else max(dec_max_hi, int_hi)
            dec_min_lo = 0 if dec_min_lo is None else min(dec_min_lo, 0)
            if int_hi > dec_max_abs_exp:
                dec_max_abs_exp = int_hi
        extra = max(getcontext().prec, 28) + len(str(max(len(G), 1))) + 16
        dec_needed_prec = (dec_max_hi - dec_min_lo + 1) + extra
        dec_exp_limit = dec_max_abs_exp + extra

    nodes = list(G)
    if use_split:
        zero_val = (0, _SPLIT_ZERO, 0, 0, None)
    else:
        zero_val = (0, 0 if has_huge_dec else _FRAC_ZERO, 0, 0, None)
    exact_dist = {u: {u: zero_val} for u in nodes}
    exact_pred = {u: {} for u in nodes}
    nan_edges = {}
    pos_inf_edges = {}

    for u, nbrs in edge_w.items():
        ed_u = exact_dist[u]
        ep_u = exact_pred[u]
        for v, w in nbrs.items():
            if u == v:
                continue
            if isinstance(w, Decimal):
                if w.is_nan():
                    nan_edges[(u, v)] = w
                    continue
                if w.is_infinite():
                    if w < 0:
                        ed_u[v] = (-1, 1, 1, 3, None)
                        ep_u[v] = u
                    else:
                        pos_inf_edges[(u, v)] = w
                    continue
                if has_huge_dec:
                    if w == 0:
                        w = Decimal(0)
                    ed_u[v] = (0, (w, _FRAC_ZERO) if use_split else w, 1, 3, None)
                else:
                    ed_u[v] = (0, Fraction(w), 1, 3, None)
                ep_u[v] = u
            else:
                if w != w:  # NaN
                    nan_edges[(u, v)] = w
                    continue
                if w == math.inf:
                    pos_inf_edges[(u, v)] = w
                    continue
                if w == -math.inf:
                    ed_u[v] = (-1, 1, 1, 2, type(w))
                    ep_u[v] = u
                    continue
                tw = type(w)
                if tw is int:
                    key = (
                        (w, _FRAC_ZERO)
                        if use_split
                        else (w if has_huge_dec else Fraction(w))
                    )
                    ed_u[v] = (0, key, 1, 0, None)
                elif tw is float:
                    fq = Fraction(w)
                    ed_u[v] = (0, (0, fq) if use_split else fq, 1, 2, float)
                elif isinstance(w, Integral):
                    wi = int(w)
                    key = (
                        (wi, _FRAC_ZERO)
                        if use_split
                        else (wi if has_huge_dec else Fraction(wi))
                    )
                    ed_u[v] = (0, key, 1, 0, None)
                elif isinstance(w, Fraction):
                    fq = w if tw is Fraction else Fraction(w)
                    ed_u[v] = (0, (0, fq) if use_split else fq, 1, 1, None)
                else:
                    fq = _to_fraction(w)
                    ed_u[v] = (0, (0, fq) if use_split else fq, 1, 2, tw)
                ep_u[v] = u

    with localcontext() if has_huge_dec else nullcontext() as ctx:
        if ctx is not None:
            ctx.clamp = 0
            if dec_needed_prec > ctx.prec:
                ctx.prec = min(MAX_PREC, dec_needed_prec)
            if dec_exp_limit > ctx.Emax:
                ctx.Emax = min(MAX_EMAX, dec_exp_limit)
            if -dec_exp_limit < ctx.Emin:
                ctx.Emin = max(MIN_EMIN, -dec_exp_limit)
        for w in nodes:
            ed_w = exact_dist[w]
            ep_w = exact_pred[w]
            if len(ed_w) <= 1:
                continue
            ed_w_items = [(v, d_wv) for v, d_wv in ed_w.items() if v != w]
            for u in nodes:
                if u == w:
                    continue
                ed_u = exact_dist[u]
                d_uw = ed_u.get(w)
                if d_uw is None:
                    continue
                f1, k1, h1, t1, ft1 = d_uw
                ep_u = exact_pred[u]
                for v, d_wv in ed_w_items:
                    f2, k2, h2, t2, ft2 = d_wv
                    if (t1 == 3 and t2 == 2) or (t2 == 3 and t1 == 2):
                        _ = Decimal(0) + 0.0
                    hops = h1 + h2
                    if f1 == 0 and f2 == 0:
                        cand_flag = 0
                        if use_split:
                            q1 = k1[1]
                            q2 = k2[1]
                            cand_key = (
                                _dec_add_exact_no_zero(k1[0], k2[0]),
                                q2 if not q1 else (q1 if not q2 else q1 + q2),
                            )
                        elif has_huge_dec and (t1 == 3 or t2 == 3):
                            cand_key = _dec_add_exact_no_zero(k1, k2)
                        else:
                            cand_key = k1 + k2
                    else:
                        cand_flag = -1
                        cand_key = hops
                    old = ed_u.get(v)
                    cand_tag = t1 if t1 >= t2 else t2
                    if old is not None and (
                        (cand_tag == 3 and old[3] == 2)
                        or (cand_tag == 2 and old[3] == 3)
                    ):
                        _ = Decimal(0) < 0.0
                    if (
                        old is None
                        or cand_flag < old[0]
                        or (
                            cand_flag == old[0]
                            and (
                                _split_lt(cand_key, old[1])
                                if (use_split and cand_flag == 0)
                                else cand_key < old[1]
                            )
                        )
                    ):
                        if u == v and (
                            cand_flag < 0
                            or (
                                _split_lt(cand_key, _SPLIT_ZERO)
                                if use_split
                                else cand_key < 0
                            )
                        ):
                            raise nx.NetworkXUnbounded("Negative cycle detected.")
                        tag = cand_tag
                        if t1 >= t2:
                            if tag == 2:
                                ftype = ft1 if (t2 != 2 or ft1 is ft2) else float
                            else:
                                ftype = None
                        else:
                            ftype = ft2 if tag == 2 else None
                        ed_u[v] = (cand_flag, cand_key, hops, tag, ftype)
                        ep_u[v] = ep_w[v]

    # Convert exact distances back to each pair's path numeric representation.
    inf = float("inf")
    out_dist = defaultdict(lambda: defaultdict(lambda: float("inf")))
    out_pred = defaultdict(dict)
    for u in nodes:
        du = out_dist[u]
        ed_u = exact_dist[u]
        ep_u = exact_pred[u]
        for v in nodes:
            if v == u:
                du[v] = 0
                continue
            entry = ed_u.get(v)
            if entry is None:
                du[v] = inf
                continue
            flag, q, _, tag, ftype = entry
            if flag < 0:
                if tag == 3:
                    du[v] = Decimal("-Infinity")
                elif tag == 2 and ftype is not float:
                    du[v] = ftype(-math.inf)
                else:
                    du[v] = -math.inf
            elif tag == 0:
                if use_split:
                    du[v] = q[0]
                else:
                    du[v] = q if type(q) is int else int(q.numerator)
            elif tag == 1:
                du[v] = q[1] + q[0] if use_split else q
            elif tag == 3:
                if use_split:
                    du[v] = _split_to_decimal(q[0], q[1])
                elif isinstance(q, Decimal):
                    du[v] = Decimal(0) if q == 0 else q
                elif type(q) is int:
                    du[v] = Decimal(q)
                else:
                    du[v] = _fraction_to_exact_decimal(q)
            else:
                fq = q[1] + q[0] if use_split else q
                val = _fraction_to_float(fq)
                du[v] = val if ftype is float else ftype(val)
            out_pred[u][v] = ep_u[v]

    for (u, v), w in pos_inf_edges.items():
        if v not in out_pred.get(u, ()):
            out_dist[u][v] = w
            out_pred[u][v] = u
    for (u, v), w in nan_edges.items():
        if v not in out_pred.get(u, ()):
            out_dist[u][v] = w
            out_pred[u][v] = u

    # Preserve non-negative self-loop entries in pred[u] matching _init_pred_dist.
    for u, nbrs in edge_w.items():
        if u in nbrs:
            out_pred[u][u] = u

    return dict(out_pred), dict(out_dist)


def _verify_or_fallback(G, pred, dist, edge_w, force_exact=False):
    """Verify float FW output in O(V^2); fall back to exact Fraction FW only on drift."""
    needs_exact = force_exact
    for u in G:
        d_uu = dist[u][u]
        if not _is_nan(d_uu) and d_uu < 0:
            needs_exact = True
            pred_u = pred.get(u)
            if pred_u is not None and u in pred_u and pred_u[u] != u:
                seen = {u: 0}
                chain = [u]
                curr = pred_u[u]
                while curr is not None and curr not in seen:
                    seen[curr] = len(chain)
                    chain.append(curr)
                    curr = pred_u.get(curr)
                if curr is not None:
                    cycle = chain[seen[curr] :]
                    cycle.reverse()
                    if _cycle_weights_negative(cycle, edge_w):
                        raise nx.NetworkXUnbounded("Negative cycle detected.")

    for u, pred_u in pred.items():
        state = {u: 2}
        for start in pred_u:
            if state.get(start, 0) != 0:
                continue
            chain = []
            curr = start
            while curr is not None and state.get(curr, 0) == 0:
                state[curr] = 1
                chain.append(curr)
                curr = pred_u.get(curr)
            if curr is not None and state.get(curr) == 1:
                cycle = chain[chain.index(curr) :]
                cycle.reverse()
                if _cycle_weights_negative(cycle, edge_w):
                    raise nx.NetworkXUnbounded("Negative cycle detected.")
                needs_exact = True
            for node in chain:
                state[node] = 2

    if not needs_exact:
        h = _compute_johnson_potential(G, dist)
        if _verify_johnson_potential(edge_w, _edge_w_weight, h):
            needs_exact = True

    if needs_exact:
        return _floyd_warshall_exact(G, edge_w)
    return dict(pred), dict(dist)


def _init_pred_dist(G, weight):
    """Initialize pred and dist to be used in Floyd Warshall algorithms"""
    # dictionary-of-dictionaries representation for dist and pred
    # use some defaultdict magick here
    # for dist the default is the floating point inf value
    dist = defaultdict(lambda: defaultdict(lambda: float("inf")))
    pred = defaultdict(dict)
    # initialize path distance dictionary to be the adjacency matrix
    # also set the distance to self to 0 (zero diagonal)
    weight = _weight_function(G, weight)
    has_neg = False
    has_inexact = False
    has_large_int = False
    has_int_gt_exact_per_n = False
    has_decimal = False
    has_fraction = False
    has_huge_exact = False
    has_huge_float = False
    max_pos_abs = 0.0
    max_neg_abs = 0.0
    min_pos_abs = math.inf
    n = max(len(G), 1)
    max_exact_int = _MAX_EXACT_FLOAT_INT // n
    max_safe_float_int = int(sys.float_info.max) // (2 * n)
    max_safe_frac = sys.float_info.max / (2 * n)
    nan_edges = {}
    for u, unbr in G._adj.items():
        du = dist[u]
        for v, e_attr in unbr.items():
            cost = weight(u, v, e_attr)
            if cost is not None:  # for hidden edge, weight() returns None
                if type(cost) not in (int, float):
                    item = getattr(cost, "item", None)
                    if callable(item):
                        cost = item()
                        if cost is None:
                            continue
                if u != v and _is_nan(cost):
                    nan_edges[(u, v)] = cost
                    continue
                du[v] = cost
                pred[u][v] = u
                tc = type(cost)
                if tc is int:
                    if not has_neg and cost < 0:
                        has_neg = True
                    if (
                        u != v
                        and not has_int_gt_exact_per_n
                        and (cost > max_exact_int or cost < -max_exact_int)
                    ):
                        has_int_gt_exact_per_n = True
                    if not has_huge_exact and (
                        cost > _MAX_EXACT_FLOAT_INT or cost < -_MAX_EXACT_FLOAT_INT
                    ):
                        has_large_int = True
                        if u != v and (
                            cost > max_safe_float_int or cost < -max_safe_float_int
                        ):
                            has_huge_exact = True
                    if u != v and cost != 0 and not has_huge_exact:
                        aw = float(abs(cost))
                        if cost > 0:
                            if aw > max_pos_abs:
                                max_pos_abs = aw
                        elif aw > max_neg_abs:
                            max_neg_abs = aw
                        if aw < min_pos_abs:
                            min_pos_abs = aw
                elif tc is float:
                    has_inexact = True
                    if not has_neg and cost < 0:
                        has_neg = True
                    if u != v and math.isfinite(cost):
                        if not has_huge_float and (
                            cost > max_safe_frac or cost < -max_safe_frac
                        ):
                            has_huge_float = True
                        if cost > 0.0:
                            if cost > max_pos_abs:
                                max_pos_abs = cost
                            if cost < min_pos_abs:
                                min_pos_abs = cost
                        elif cost < 0.0:
                            aw = -cost
                            if aw > max_neg_abs:
                                max_neg_abs = aw
                            if aw < min_pos_abs:
                                min_pos_abs = aw
                elif isinstance(cost, float):
                    has_inexact = True
                    if not has_neg and cost < 0:
                        has_neg = True
                    fc = float(cost)
                    if u != v and math.isfinite(fc):
                        if not has_huge_float and (
                            fc > max_safe_frac or fc < -max_safe_frac
                        ):
                            has_huge_float = True
                        if fc > 0.0:
                            if fc > max_pos_abs:
                                max_pos_abs = fc
                            if fc < min_pos_abs:
                                min_pos_abs = fc
                        elif fc < 0.0:
                            aw = -fc
                            if aw > max_neg_abs:
                                max_neg_abs = aw
                            if aw < min_pos_abs:
                                min_pos_abs = aw
                elif isinstance(cost, Integral):
                    if not has_neg and cost < 0:
                        has_neg = True
                    c_int = int(cost)
                    if (
                        u != v
                        and not has_int_gt_exact_per_n
                        and (c_int > max_exact_int or c_int < -max_exact_int)
                    ):
                        has_int_gt_exact_per_n = True
                    if not has_huge_exact:
                        if (
                            c_int > _MAX_EXACT_FLOAT_INT
                            or c_int < -_MAX_EXACT_FLOAT_INT
                        ):
                            has_large_int = True
                            if u != v and (
                                c_int > max_safe_float_int
                                or c_int < -max_safe_float_int
                            ):
                                has_huge_exact = True
                    if u != v and c_int != 0 and not has_huge_exact:
                        aw = float(abs(c_int))
                        if c_int > 0:
                            if aw > max_pos_abs:
                                max_pos_abs = aw
                        elif aw > max_neg_abs:
                            max_neg_abs = aw
                        if aw < min_pos_abs:
                            min_pos_abs = aw
                elif isinstance(cost, Fraction):
                    if not has_neg and cost < 0:
                        has_neg = True
                    if u != v:
                        has_fraction = True
                        if not has_huge_exact:
                            try:
                                f_cost = float(cost)
                            except OverflowError:
                                has_huge_exact = True
                            else:
                                if (
                                    not math.isfinite(f_cost)
                                    or abs(f_cost) > max_safe_frac
                                ):
                                    has_huge_exact = True
                else:
                    if not has_neg and not _is_nan(cost) and cost < 0:
                        has_neg = True
                    has_inexact = True
                    if u != v and isinstance(cost, Decimal):
                        has_decimal = True
        if u in du:
            d_uu = du[u]
            if not _is_nan(d_uu) and d_uu < 0:  # negative self loop
                raise nx.NetworkXUnbounded("Negative cycle detected.")
    edge_w = (
        {u: dict(d) for u, d in dist.items()}
        if (has_inexact and has_neg) or has_decimal or has_huge_exact or has_huge_float
        else None
    )
    if edge_w is not None:
        for (u, v), w in nan_edges.items():
            edge_w[u][v] = w
    for u in G:
        dist[u][u] = 0
    cancel_scale = min(max_pos_abs, max_neg_abs)
    has_cancellation_risk = (
        has_inexact
        and has_neg
        and cancel_scale > 0.0
        and (
            cancel_scale / min_pos_abs > (1 << 36) / (2 * n)
            or (has_int_gt_exact_per_n and cancel_scale > _MAX_EXACT_FLOAT_INT / n)
        )
    )
    force_exact = edge_w is not None and (
        has_large_int
        or has_decimal
        or has_fraction
        or has_huge_exact
        or has_huge_float
        or has_cancellation_risk
    )
    return pred, dist, edge_w, force_exact, nan_edges


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall_numpy(G, nodelist=None, weight="weight"):
    """Find all-pairs shortest path lengths using Floyd's algorithm.

    This algorithm for finding shortest paths takes advantage of
    matrix representations of a graph and works well for dense
    graphs where all-pairs shortest path lengths are desired.
    The results are returned as a NumPy array, distance[i, j],
    where i and j are the indexes of two nodes in nodelist.
    The entry distance[i, j] is the distance along a shortest
    path from i to j. If no path exists the distance is Inf.

    Parameters
    ----------
    G : NetworkX graph

    nodelist : list, optional (default=G.nodes)
       The rows and columns are ordered by the nodes in nodelist.
       If nodelist is None then the ordering is produced by G.nodes.
       Nodelist should include all nodes in G.

    weight : string or function, optional (default='weight')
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

    Returns
    -------
    distance : 2D numpy.ndarray
        A numpy array of shortest path distances between nodes.
        If there is no path between two nodes the value is Inf.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [(0, 1, 5), (1, 2, 2), (2, 3, -3), (1, 3, 10), (3, 2, 8)]
    ... )
    >>> nx.floyd_warshall_numpy(G)
    array([[ 0.,  5.,  7.,  4.],
           [inf,  0.,  2., -1.],
           [inf, inf,  0., -3.],
           [inf, inf,  8.,  0.]])

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths in
    dense graphs or graphs with negative weights when Dijkstra's
    algorithm fails. This algorithm can still fail if there are negative
    cycles. It has running time $O(n^3)$ with running space of $O(n^2)$.

    Raises
    ------
    NetworkXError
        If nodelist is not a list of the nodes in G.

    NetworkXUnbounded
        If the (di)graph contains a negative (di)cycle, the
        algorithm raises an exception to indicate the presence of the
        negative (di)cycle.  Note: any negative weight edge in an
        undirected graph is a negative cycle.
    """
    import numpy as np

    if nodelist is not None:
        nodeset = set(nodelist)
        if not (len(nodelist) == len(G) == len(nodeset)) or nodeset != set(G):
            raise nx.NetworkXError(
                "nodelist must contain every node in G with no repeats."
                "If you wanted a subgraph of G use G.subgraph(nodelist)"
            )

    if callable(weight) or (weight is None and _has_none_weight_attr(G)):
        if len(G) == 0:
            return np.empty((0, 0), dtype=float)
        weight_fn = weight if callable(weight) else _floyd_numpy_weight(G, weight)
        H = nx.DiGraph()
        H.add_nodes_from(G)
        for u, nbrs in G._adj.items():
            for v, data in nbrs.items():
                w = weight_fn(u, v, data)
                if w is None:
                    continue
                if type(w) is not int and type(w) is not float:
                    item_fn = getattr(w, "item", None)
                    if callable(item_fn):
                        w = item_fn()
                        if w is None:
                            continue
                H.add_edge(u, v, weight=w)
        G = H
        weight = "weight"

    # To handle cases when an edge has weight=0, we must make sure that
    # nonedges are not given the value 0 as well.
    try:
        A = nx.to_numpy_array(
            G,
            nodelist,
            multigraph_weight=_multigraph_min_ignore_nan,
            weight=weight,
            nonedge=np.inf,
        )
    except (OverflowError, ValueError) as exc:
        if isinstance(exc, ValueError) and not _has_decimal_snan_weight(G, weight):
            raise
        weight_fn = _floyd_numpy_weight(G, weight)
        _, dist = floyd_warshall_predecessor_and_distance(G, weight=weight_fn)
        nodes = list(G) if nodelist is None else nodelist
        return np.array(
            [[_dist_to_float(dist[u][v]) for v in nodes] for u in nodes],
            dtype=float,
        )
    has_nan = bool(np.any(np.isnan(A)))
    if has_nan and not G.is_multigraph():
        nodes = list(G) if nodelist is None else nodelist
        idx = {u: i for i, u in enumerate(nodes)}
        for u, nbrs in G._adj.items():
            iu = idx[u]
            for v, attr in nbrs.items():
                if attr.get(weight, 1) is None:
                    A[iu, idx[v]] = np.inf
    n, m = A.shape
    if np.any(np.diag(A) < 0):
        raise nx.NetworkXUnbounded("Negative cycle detected.")
    has_neg = bool(np.any(A < 0))
    has_neg_zero = not has_neg and bool(np.any(np.signbit(A)))
    if has_neg:
        with np.errstate(invalid="ignore", over="ignore"):
            if not G.is_directed() or np.any(A + A.T < 0):
                raise nx.NetworkXUnbounded("Negative cycle detected.")
    np.fill_diagonal(A, 0)  # diagonal elements should be zero
    nan_mask = None
    if has_nan:
        mask = np.isnan(A)
        if np.any(mask):
            nan_mask = mask
            A[nan_mask] = np.inf
    if has_neg:
        max_safe_float = sys.float_info.max / (2 * max(n, 1))
        if np.any(A <= -max_safe_float) or np.any(
            np.isfinite(A) & (A >= max_safe_float)
        ):
            with np.errstate(invalid="ignore", over="ignore"):
                for i in range(n):
                    if A[i, i] < 0:
                        break
                    cand = A[i, :][np.newaxis, :] + A[:, i][:, np.newaxis]
                    A = np.minimum(A, np.where(np.isnan(cand), np.inf, cand))
        else:
            for i in range(n):
                if A[i, i] < 0:
                    break
                # The second term has the same shape as A due to broadcasting
                A = np.minimum(A, A[i, :][np.newaxis, :] + A[:, i][:, np.newaxis])
    else:
        with np.errstate(over="ignore"):
            for i in range(n):
                # The second term has the same shape as A due to broadcasting
                A = np.minimum(A, A[i, :][np.newaxis, :] + A[:, i][:, np.newaxis])
    exact_replaced = False
    if np.any(np.diag(A) < 0):
        if _has_inexact_or_large_int_weight(G, weight):
            weight_fn = _floyd_numpy_weight(G, weight)
            if nx.negative_edge_cycle(G, weight=weight_fn):
                raise nx.NetworkXUnbounded("Negative cycle detected.")
            _, dist = floyd_warshall_predecessor_and_distance(G, weight=weight_fn)
            nodes = list(G) if nodelist is None else nodelist
            A = np.array(
                [[_dist_to_float(dist[u][v]) for v in nodes] for u in nodes],
                dtype=A.dtype,
            )
            exact_replaced = True
        else:
            raise nx.NetworkXUnbounded("Negative cycle detected.")
    elif (has_neg or has_neg_zero) and _has_inexact_or_large_int_weight(G, weight):
        nodes = list(G) if nodelist is None else nodelist
        weight_fn = _floyd_numpy_weight(G, weight)
        if _has_overflowing_or_cancelling_weight(G, weight):
            _, dist = floyd_warshall_predecessor_and_distance(G, weight=weight_fn)
            A = np.array(
                [[_dist_to_float(dist[u][v]) for v in nodes] for u in nodes],
                dtype=A.dtype,
            )
            exact_replaced = True
        else:
            h_arr = (
                np.where(np.isnan(A), np.inf, A).min(axis=0)
                if np.any(np.isnan(A))
                else A.min(axis=0)
            )
            h = dict(zip(nodes, h_arr.tolist()))
            if _verify_johnson_potential(G._adj, weight_fn, h):
                if nx.negative_edge_cycle(G, weight=weight_fn):
                    raise nx.NetworkXUnbounded("Negative cycle detected.")
    if nan_mask is not None and not exact_replaced:
        if _has_overflowing_finite_weight(G, weight):
            nodes = list(G) if nodelist is None else nodelist
            weight_fn = _floyd_numpy_weight(G, weight)
            _, dist = floyd_warshall_predecessor_and_distance(G, weight=weight_fn)
            A = np.array(
                [[_dist_to_float(dist[u][v]) for v in nodes] for u in nodes],
                dtype=A.dtype,
            )
        else:
            A[nan_mask & np.isposinf(A)] = np.nan
    return A


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall_tree(G, weight="weight"):
    r"""Find all-pairs shortest path lengths using a Tree-based
    modification of Floyd's algorithm.

    This variant implements the Tree algorithm of Brodnik, Grgurovic and Pozar.
    It differs from the classical Floyd Warshall algorithm by using a shortest
    path tree rooted at each intermediate vertex w. For every w, the algorithm
    builds a tree ``OUT_w`` of shortest paths for the current iteration and
    scans the tree in depth first order. If an update at a vertex v cannot
    improve any distance, the algorithm skips the entire subtree below v,
    since none of its nodes can produce a shorter path, as proved in [1]_.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default= 'weight')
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

    Returns
    -------
    predecessor, distance : dict and dict-of-dict
        Predecessor is a dict keyed by node to the predecessor node in
        the shortest path. The distance output is a dict keyed by source
        node to a dict keyed by target node to the distance value of the
        shortest path between the source and target.

    Raises
    ------
    NetworkXUnbounded
        If the (di)graph contains a negative (di)cycle, the
        algorithm raises an exception to indicate the presence of the
        negative (di)cycle.  Note: any negative weight edge in an
        undirected graph is a negative cycle.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [
    ...         ("s", "u", 10),
    ...         ("s", "x", 5),
    ...         ("u", "v", 1),
    ...         ("u", "x", 2),
    ...         ("v", "y", 1),
    ...         ("x", "u", 3),
    ...         ("x", "v", 5),
    ...         ("x", "y", 2),
    ...         ("y", "s", 7),
    ...         ("y", "v", 6),
    ...     ]
    ... )
    >>> predecessors, distances = nx.floyd_warshall_tree(G)
    >>> nx.reconstruct_path("s", "v", predecessors)
    ['s', 'x', 'u', 'v']

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths
    in dense graphs or graphs with negative weights when Dijkstra's algorithm
    fails.  This algorithm can still fail if there are negative cycles.
    It has worst case running time $O(|V|^3)$ with running space of $O(|V|^2)$.

    For complete directed graphs with independent edge weights drawn from the
    uniform distribution on [0, 1], the expected running time is
    $O(|V|^2 (\log |V|)^2)$, as shown in [1]_.

    See Also
    --------
    floyd_warshall_predecessor_and_distance
    floyd_warshall
    floyd_warshall_numpy

    References
    ----------
    .. [1] Brodnik, Andrej, Marko Grgurovic, and Rok Pozar.
       "Modifications of the Floyd-Warshall algorithm with
       nearly quadratic expected-time."
       Ars Math. Contemp. 22, no. 1 (2022).
       https://doi.org/10.26493/1855-3974.2467.497
    """
    inf = float("inf")
    pred, dist, edge_w, force_exact, nan_edges = _init_pred_dist(G, weight)
    if force_exact:
        return _floyd_warshall_exact(G, edge_w)

    tree_cycle = False
    # dont check for those w, `from` which `no` path exists
    for w, pred_w in pred.items():
        d_ww = dist[w][w]
        if not _is_nan(d_ww) and d_ww < 0:
            if edge_w is None:
                raise nx.NetworkXUnbounded("Negative cycle detected.")
            tree_cycle = True
            break
        # out_w will store the adjacency list of the OUT_W tree of the paper,
        # it is a tree, parent --> list of children
        out_w = {parent: [] for parent in G}
        for v, parent in pred_w.items():  # w to v path exist
            if v == w:
                continue
            out_w[parent].append(v)

        # dfs order dict and skip dict in practical improvements in the paper
        stack = [w]
        dfs_dict = {}  # {node: next node in dfs order}
        skip_dict = {}  # {node: next node after subtree is skipped}

        node = None
        while stack:
            next_node = stack.pop()
            dfs_dict[node] = next_node
            if stack:
                skip_dict[next_node] = stack[-1]
            stack.extend(out_w[next_node])
            node = next_node

        if edge_w is not None and len(dfs_dict) - 1 < len(pred_w) - (w in pred_w):
            tree_cycle = True
            break

        dist_w = dist[w]  # for speed
        # main inner loop starts here
        for u in G:
            if u == w:  # small optimization
                continue
            dist_u = dist[u]
            dist_uw = dist_u[w]
            if dist_uw == inf:  # small optimization
                continue

            # note: we skip v=w as relaxation would always fail
            v = dfs_dict.get(w, None)
            while v is not None:
                dist_uwv = dist_uw + dist_w[v]
                if dist_u[v] > dist_uwv:
                    dist_u[v] = dist_uwv
                    # update/new entries to be created in pred[u]
                    pred[u][v] = pred_w[v]  # v must be in pred_w as checked above
                    v = dfs_dict.get(v, None)
                else:
                    v = skip_dict.get(v, None)

    if edge_w is not None:
        pred, dist = _verify_or_fallback(G, pred, dist, edge_w, force_exact=tree_cycle)
    else:
        if any(dist[u][u] < 0 for u in G):
            raise nx.NetworkXUnbounded("Negative cycle detected.")
        pred, dist = dict(pred), dict(dist)
    for (u, v), w in nan_edges.items():
        if v not in pred.get(u, ()):
            dist[u][v] = w
            pred.setdefault(u, {})[v] = u
    return pred, dist


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall_predecessor_and_distance(G, weight="weight"):
    """Find all-pairs shortest path lengths using Floyd's algorithm.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default= 'weight')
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

    Returns
    -------
    predecessor,distance : dictionaries
       Dictionaries, keyed by source and target, of predecessors and distances
       in the shortest path.

    Raises
    ------
    NetworkXUnbounded
       If the (di)graph contains a negative (di)cycle, the
       algorithm raises an exception to indicate the presence of the
       negative (di)cycle.  Note: any negative weight edge in an
       undirected graph is a negative cycle.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [
    ...         ("s", "u", 10),
    ...         ("s", "x", 5),
    ...         ("u", "v", 1),
    ...         ("u", "x", 2),
    ...         ("v", "y", 1),
    ...         ("x", "u", 3),
    ...         ("x", "v", 5),
    ...         ("x", "y", 2),
    ...         ("y", "s", 7),
    ...         ("y", "v", 6),
    ...     ]
    ... )
    >>> predecessors, _ = nx.floyd_warshall_predecessor_and_distance(G)
    >>> print(nx.reconstruct_path("s", "v", predecessors))
    ['s', 'x', 'u', 'v']

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths
    in dense graphs or graphs with negative weights when Dijkstra's algorithm
    fails.  This algorithm can still fail if there are negative cycles.
    It has running time $O(n^3)$ with running space of $O(n^2)$.

    See Also
    --------
    floyd_warshall
    floyd_warshall_numpy
    all_pairs_shortest_path
    all_pairs_shortest_path_length
    """
    pred, dist, edge_w, force_exact, nan_edges = _init_pred_dist(G, weight)
    if force_exact:
        return _floyd_warshall_exact(G, edge_w)
    for w in G:
        dist_w = dist[w]  # save recomputation
        d_ww = dist_w[w]
        if not _is_nan(d_ww) and d_ww < 0:
            if edge_w is None:
                raise nx.NetworkXUnbounded("Negative cycle detected.")
            break
        for u in G:
            dist_u = dist[u]  # save recomputation
            for v in G:
                d = dist_u[w] + dist_w[v]
                if dist_u[v] > d:
                    dist_u[v] = d
                    pred[u][v] = pred[w][v]
    if edge_w is not None:
        pred, dist = _verify_or_fallback(G, pred, dist, edge_w)
    else:
        if any(dist[u][u] < 0 for u in G):
            raise nx.NetworkXUnbounded("Negative cycle detected.")
        pred, dist = dict(pred), dict(dist)
    for (u, v), w in nan_edges.items():
        if v not in pred.get(u, ()):
            dist[u][v] = w
            pred.setdefault(u, {})[v] = u
    return pred, dist


@nx._dispatchable(graphs=None)
def reconstruct_path(source, target, predecessors):
    """Reconstruct a path from source to target using the predecessors
    dict as returned by floyd_warshall_predecessor_and_distance

    Parameters
    ----------
    source : node
       Starting node for path

    target : node
       Ending node for path

    predecessors : dictionary
       Dictionary, keyed by source and target, of predecessors in the
       shortest path, as returned by floyd_warshall_predecessor_and_distance

    Returns
    -------
    path : list
       A list of nodes containing the shortest path from source to target

       If source and target are the same, an empty list is returned

    Notes
    -----
    This function is meant to give more applicability to the
    floyd_warshall_predecessor_and_distance function

    See Also
    --------
    floyd_warshall_predecessor_and_distance
    """
    if source == target:
        return []
    prev = predecessors[source]
    curr = prev[target]
    path = [target, curr]
    max_len = len(prev) + 1
    while curr != source:
        curr = prev[curr]
        path.append(curr)
        if len(path) > max_len:
            raise nx.NetworkXError(
                f"Cycle detected in predecessors while reconstructing path from {source} to {target}."
            )
    return list(reversed(path))


@nx._dispatchable(edge_attrs="weight")
def floyd_warshall(G, weight="weight"):
    """Find all-pairs shortest path lengths using Floyd's algorithm.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or function (default= 'weight')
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


    Returns
    -------
    distance : dict
       A dictionary,  keyed by source and target, of shortest paths distances
       between nodes.

    Raises
    ------
    NetworkXUnbounded
       If the (di)graph contains a negative (di)cycle, the
       algorithm raises an exception to indicate the presence of the
       negative (di)cycle.  Note: any negative weight edge in an
       undirected graph is a negative cycle.

    Examples
    --------
    >>> from pprint import pprint
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     [(0, 1, 5), (1, 2, 2), (2, 3, -3), (1, 3, 10), (3, 2, 8)]
    ... )
    >>> fw = nx.floyd_warshall(G, weight="weight")
    >>> results = {a: dict(b) for a, b in fw.items()}
    >>> pprint(results)
    {0: {0: 0, 1: 5, 2: 7, 3: 4},
     1: {0: inf, 1: 0, 2: 2, 3: -1},
     2: {0: inf, 1: inf, 2: 0, 3: -3},
     3: {0: inf, 1: inf, 2: 8, 3: 0}}

    Notes
    -----
    Floyd's algorithm is appropriate for finding shortest paths
    in dense graphs or graphs with negative weights when Dijkstra's algorithm
    fails.  This algorithm can still fail if there are negative cycles.
    It has running time $O(n^3)$ with running space of $O(n^2)$.

    See Also
    --------
    floyd_warshall_predecessor_and_distance
    floyd_warshall_numpy
    all_pairs_shortest_path
    all_pairs_shortest_path_length
    """
    # could make this its own function to reduce memory costs
    return floyd_warshall_predecessor_and_distance(G, weight=weight)[1]
