"""
Utility classes and functions for network flow algorithms.
"""

import math
from collections import deque
from decimal import Decimal
from fractions import Fraction
from numbers import Integral

import networkx as nx

__all__ = [
    "CurrentEdge",
    "Level",
    "GlobalRelabelThreshold",
    "build_residual_network",
    "detect_unboundedness",
    "build_flow_dict",
]


class CurrentEdge:
    """Mechanism for iterating over out-edges incident to a node in a circular
    manner. StopIteration exception is raised when wraparound occurs.
    """

    __slots__ = ("_edges", "_it", "_curr")

    def __init__(self, edges):
        self._edges = edges
        if self._edges:
            self._rewind()

    def get(self):
        return self._curr

    def move_to_next(self):
        try:
            self._curr = next(self._it)
        except StopIteration:
            self._rewind()
            raise

    def _rewind(self):
        self._it = iter(self._edges.items())
        self._curr = next(self._it)

    def __eq__(self, other):
        return (getattr(self, "_curr", None), self._edges) == (
            (getattr(other, "_curr", None), other._edges)
        )


class Level:
    """Active and inactive nodes in a level."""

    __slots__ = ("active", "inactive")

    def __init__(self):
        self.active = set()
        self.inactive = set()


class GlobalRelabelThreshold:
    """Measurement of work before the global relabeling heuristic should be
    applied.
    """

    def __init__(self, n, m, freq):
        self._threshold = (n + m) / freq if freq else float("inf")
        self._work = 0

    def add_work(self, work):
        self._work += work

    def is_reached(self):
        return self._work >= self._threshold

    def clear_work(self):
        self._work = 0


@nx._dispatchable(
    edge_attrs={"capacity": float("inf")}, returns_graph=True, preserve_edge_attrs=True
)
def build_residual_network(G, capacity):
    """Build a residual network and initialize a zero flow.

    The residual network :samp:`R` from an input graph :samp:`G` has the
    same nodes as :samp:`G`. :samp:`R` is a DiGraph that contains a pair
    of edges :samp:`(u, v)` and :samp:`(v, u)` iff :samp:`(u, v)` is not a
    self-loop, and at least one of :samp:`(u, v)` and :samp:`(v, u)` exists
    in :samp:`G`.

    For each edge :samp:`(u, v)` in :samp:`R`, :samp:`R[u][v]['capacity']`
    is equal to the capacity of :samp:`(u, v)` in :samp:`G` if it exists
    in :samp:`G` or zero otherwise. If the capacity is infinite,
    :samp:`R[u][v]['capacity']` will have a high arbitrary finite value
    that does not affect the solution of the problem. This value is stored in
    :samp:`R.graph['inf']`. For each edge :samp:`(u, v)` in :samp:`R`,
    :samp:`R[u][v]['flow']` represents the flow function of :samp:`(u, v)` and
    satisfies :samp:`R[u][v]['flow'] == -R[v][u]['flow']`.

    The flow value, defined as the total flow into :samp:`t`, the sink, is
    stored in :samp:`R.graph['flow_value']`. If :samp:`cutoff` is not
    specified, reachability to :samp:`t` using only edges :samp:`(u, v)` such
    that :samp:`R[u][v]['flow'] < R[u][v]['capacity']` induces a minimum
    :samp:`s`-:samp:`t` cut.

    """
    if G.is_multigraph():
        raise nx.NetworkXError("MultiGraph and MultiDiGraph not supported (yet).")

    R = nx.DiGraph()
    R.__networkx_cache__ = None  # Disable caching
    R.add_nodes_from(G)

    capacity = _capacity_function(G, capacity)
    # Extract edges with positive capacities. Self loops excluded.
    edge_list = [
        (u, v, cap)
        for u, v, attr in G.edges(data=True)
        if u != v
        and (cap := capacity(u, v, attr)) is not None
        and not (isinstance(cap, Decimal) and cap.is_nan())
        and cap > 0
    ]

    # Simulate infinity with three times the sum of the finite edge capacities
    # or any positive value if the sum is zero. This allows the
    # infinite-capacity edges to be distinguished for unboundedness detection
    # and directly participate in residual capacity calculation. If the maximum
    # flow is finite, these edges cannot appear in the minimum cut and thus
    # guarantee correctness. Since the residual capacity of an
    # infinite-capacity edge is always at least 2/3 of inf, while that of an
    # finite-capacity edge is at most 1/3 of inf, if an operation moves more
    # than 1/3 of inf units of flow to t, there must be an infinite-capacity
    # s-t path in G.
    pos_inf = float("inf")
    has_fixed_int = False
    has_narrow_float = False
    has_wide_float = False
    has_float_subclass = False
    has_other_finite = False
    has_fraction = False
    has_large_float = False
    has_decimal = False
    single_narrow_type = None
    narrow_max_finite = None
    max_int_cap = 0
    n_inf_edges = 0
    finite_sum = 0
    narrow_sum = 0.0
    for _, _, cap in edge_list:
        if cap == pos_inf:
            n_inf_edges += 1
        else:
            t_cap = type(cap)
            if t_cap is int:
                has_other_finite = True
                if cap > max_int_cap:
                    max_int_cap = cap
                if type(finite_sum) is int:
                    finite_sum += cap
                else:
                    finite_sum = _add_finite_cap(finite_sum, cap)
            elif t_cap is float:
                has_wide_float = True
                has_other_finite = True
                if cap >= _EXACT_FLOAT_INT_LIMIT:
                    has_large_float = True
                finite_sum = _add_finite_cap(finite_sum, cap)
            else:
                dtype = getattr(cap, "dtype", None)
                if dtype is not None and dtype.kind in ("i", "u"):
                    has_fixed_int = True
                    has_other_finite = True
                    cap_i = int(cap)
                    if cap_i > max_int_cap:
                        max_int_cap = cap_i
                    finite_sum = _add_finite_cap(finite_sum, cap_i)
                elif (
                    dtype is not None
                    and dtype.kind == "f"
                    and not isinstance(cap, float)
                ):
                    if not has_narrow_float:
                        has_narrow_float = True
                        single_narrow_type = t_cap
                    elif single_narrow_type is not t_cap:
                        single_narrow_type = None
                    cap_f = float(cap)
                    if cap_f >= _EXACT_FLOAT_INT_LIMIT:
                        has_large_float = True
                    narrow_sum += cap_f
                    if dtype.itemsize == 2:
                        narrow_max_finite = (
                            _FLOAT16_MAX
                            if narrow_max_finite is None
                            else min(narrow_max_finite, _FLOAT16_MAX)
                        )
                    elif dtype.itemsize == 4:
                        narrow_max_finite = (
                            _FLOAT32_MAX
                            if narrow_max_finite is None
                            else min(narrow_max_finite, _FLOAT32_MAX)
                        )
                else:
                    has_other_finite = True
                    if isinstance(cap, float):
                        has_wide_float = True
                        has_float_subclass = True
                        cap_f = float(cap)
                        if cap_f >= _EXACT_FLOAT_INT_LIMIT:
                            has_large_float = True
                        finite_sum = _add_finite_cap(finite_sum, cap_f)
                    elif isinstance(cap, Fraction):
                        has_fraction = True
                        finite_sum = _add_finite_cap(finite_sum, cap)
                    elif isinstance(cap, Decimal):
                        has_decimal = True
                        finite_sum = _add_finite_cap(finite_sum, cap)
                    elif isinstance(cap, Integral):
                        cap_i = int(cap)
                        if cap_i > max_int_cap:
                            max_int_cap = cap_i
                        finite_sum = _add_finite_cap(finite_sum, cap_i)
                    else:
                        finite_sum = _add_finite_cap(finite_sum, cap)
    if has_narrow_float:
        finite_sum = _add_finite_cap(finite_sum, narrow_sum)
    if type(finite_sum) is Fraction and finite_sum.denominator == 1:
        finite_sum = finite_sum.numerator
    if (
        not has_decimal
        and (max_int_cap > 0 or has_fraction)
        and (isinstance(finite_sum, float) or _is_non_builtin_float(finite_sum))
        and _is_finite_number(finite_sum)
        and (
            float(finite_sum) >= _EXACT_FLOAT_INT_LIMIT / 3
            or (
                n_inf_edges
                and (3 * (1 if G.is_directed() else 2) * n_inf_edges + 1)
                * float(finite_sum)
                >= _EXACT_FLOAT_INT_LIMIT
            )
        )
    ):
        fs_q = _to_fraction(finite_sum)
        finite_sum = fs_q.numerator if fs_q.denominator == 1 else fs_q
    if isinstance(finite_sum, float) and (
        not math.isfinite(3 * finite_sum)
        or (
            n_inf_edges
            and not math.isfinite(
                (6 * (1 if G.is_directed() else 2) * n_inf_edges + 2) * finite_sum
            )
        )
    ):
        fs_q = _to_fraction(finite_sum)
        finite_sum = fs_q.numerator if fs_q.denominator == 1 else fs_q
    inf = 3 * finite_sum or 1
    promote_narrow_float = False
    safe_bound = inf
    if has_fixed_int or has_narrow_float or has_float_subclass:
        edge_mult = 1 if G.is_directed() else 2
        safe_bound = (
            2 * (finite_sum + edge_mult * n_inf_edges * inf) if n_inf_edges else inf
        )
        if has_narrow_float:
            promote_narrow_float = (
                max_int_cap > 0
                or has_wide_float
                or has_fraction
                or (narrow_max_finite is not None and safe_bound > narrow_max_finite)
            )
            if (
                not promote_narrow_float
                and not has_other_finite
                and single_narrow_type is not None
            ):
                inf = single_narrow_type(inf)
    promote_large_float = (
        not has_decimal
        and (max_int_cap > 0 or has_fraction)
        and (
            has_large_float
            or (
                isinstance(finite_sum, (Integral, Fraction))
                and finite_sum >= _EXACT_FLOAT_INT_LIMIT
            )
            or (isinstance(finite_sum, float) and finite_sum >= _EXACT_FLOAT_INT_LIMIT)
        )
    )
    unwrap_overflow_float = has_float_subclass and (
        not _is_finite_number(safe_bound) or safe_bound > _FLOAT64_MAX
    )
    if (
        has_fixed_int
        or promote_narrow_float
        or promote_large_float
        or unwrap_overflow_float
    ):
        normalized = []
        for u, v, cap in edge_list:
            t_cap = type(cap)
            if promote_large_float and (
                t_cap is float
                or isinstance(cap, float)
                or (
                    t_cap is not int
                    and getattr(getattr(cap, "dtype", None), "kind", None) == "f"
                )
            ):
                if _is_finite_number(cap):
                    cap_f = float(cap)
                    if cap_f >= _EXACT_FLOAT_INT_LIMIT or cap_f.is_integer():
                        cap_q = _to_fraction(cap)
                        cap = cap_q.numerator if cap_q.denominator == 1 else cap_q
                        t_cap = type(cap)
            if unwrap_overflow_float and t_cap is not float and isinstance(cap, float):
                cap = float(cap)
                t_cap = float
            if t_cap is not int and t_cap is not float:
                dtype = getattr(cap, "dtype", None)
                if dtype is not None:
                    if has_fixed_int and dtype.kind == "u":
                        cap = int(cap)
                    elif has_fixed_int and dtype.kind == "i":
                        max_val = (1 << (8 * dtype.itemsize - 1)) - 1
                        if safe_bound > max_val:
                            cap = int(cap)
                    elif (
                        promote_narrow_float
                        and dtype.kind == "f"
                        and not isinstance(cap, float)
                        and (has_fraction or getattr(dtype, "itemsize", 8) < 8)
                    ):
                        cap = float(cap)
            normalized.append((u, v, cap))
        edge_list = normalized
    if G.is_directed():
        for u, v, cap in edge_list:
            r = inf if cap == pos_inf else _min_residual(cap, inf)
            if not R.has_edge(u, v):
                # Both (u, v) and (v, u) must be present in the residual
                # network.
                R.add_edge(u, v, capacity=r)
                R.add_edge(v, u, capacity=0)
            else:
                # The edge (u, v) was added when (v, u) was visited.
                R[u][v]["capacity"] = r
    else:
        for u, v, cap in edge_list:
            # Add a pair of edges with equal residual capacities.
            r = inf if cap == pos_inf else _min_residual(cap, inf)
            R.add_edge(u, v, capacity=r)
            R.add_edge(v, u, capacity=r)

    # Record the value simulating infinity.
    R.graph["inf"] = inf

    return R


@nx._dispatchable(
    graphs="R",
    preserve_edge_attrs={"R": {"capacity": float("inf")}},
    preserve_graph_attrs=True,
)
def detect_unboundedness(R, s, t):
    """Detect an infinite-capacity s-t path in R."""
    q = deque([s])
    seen = {s}
    inf = R.graph["inf"]
    while q:
        u = q.popleft()
        for v, attr in R[u].items():
            if _eq_residual(attr["capacity"], inf) and v not in seen:
                if v == t:
                    raise nx.NetworkXUnbounded(
                        "Infinite capacity path, flow unbounded above."
                    )
                seen.add(v)
                q.append(v)


@nx._dispatchable(graphs={"G": 0, "R": 1}, preserve_edge_attrs={"R": {"flow": None}})
def build_flow_dict(G, R):
    """Build a flow dictionary from a residual network."""
    flow_dict = {}
    for u in G:
        flow_dict[u] = {v: 0 for v in G[u]}
        flow_dict[u].update(
            (v, attr["flow"]) for v, attr in R[u].items() if attr["flow"] > 0
        )
    return flow_dict


def _capacity_function(G, capacity):
    """Returns a callable that returns the capacity of an edge.

    Parameters
    ----------
    G : NetworkX graph
        MultiGraph and MultiDiGraph are not supported.

    capacity : string or callable
        If callable, the callable is returned unchanged. For it to work
        it must accept exactly three positional arguments
        ``(u, v, edge_attrs)``, where `u` and `v` are the endpoints of
        an edge and ``edge_attrs`` is the corresponding edge attribute
        dictionary. The callable must return either None (to hide an edge)
        or a number representing the capacity.

        If string, it is interpreted as the key of an edge attribute storing
        the capacity. In this case, a new callable is returned that accepts
        ``(u, v, edge_attrs)`` and returns ``edge_attrs[capacity]``.

    Returns
    -------
    callable
        A callable with signature ``(u, v, edge_attrs)`` that returns the
        capacity of the edge joining nodes `u` and `v`.

    Notes
    -----
    If `capacity` is a string and the specified attribute is not present on
    an edge, that edge is assumed to have infinite capacity.
    """

    inf = float("inf")
    if callable(capacity):
        return capacity
    # If the capacity keyword argument is not callable, we assume it is a
    # string representing the edge attribute containing the capacity of
    # the edge.
    return lambda u, v, data: data.get(capacity, inf)


_EXACT_FLOAT_INT_LIMIT = 1 << 53
_FLOAT16_MAX = 65504
_FLOAT32_MAX = 0xFFFFFF << 104
_FLOAT64_MAX = 0x1FFFFFFFFFFFFF << 971
_POS_INF = float("inf")
_NEG_INF = float("-inf")


def _is_non_builtin_float(val):
    """Return True if `val` is a floating-point scalar not subclassing Python `float`."""
    if type(val) is int or isinstance(val, float):
        return False
    dtype = getattr(val, "dtype", None)
    return (
        dtype is not None
        and getattr(dtype, "kind", None) == "f"
        and getattr(val, "ndim", 0) == 0
    )


def _is_narrow_float(val):
    """Return True if `val` is a floating-point scalar narrower than IEEE-754 float64."""
    if type(val) is int or isinstance(val, float):
        return False
    dtype = getattr(val, "dtype", None)
    return (
        dtype is not None
        and getattr(dtype, "kind", None) == "f"
        and getattr(val, "ndim", 0) == 0
        and getattr(dtype, "itemsize", 8) < 8
    )


def _exceeds_float_max(val, flt):
    """Return True if converting `val` to the float type of `flt` would overflow."""
    dtype = getattr(flt, "dtype", None)
    if dtype is not None and dtype.kind == "f":
        if dtype.itemsize == 2:
            max_val = _FLOAT16_MAX
        elif dtype.itemsize == 4:
            max_val = _FLOAT32_MAX
        elif dtype.itemsize == 8:
            max_val = _FLOAT64_MAX
        else:
            return False
    elif type(flt) is float:
        max_val = _FLOAT64_MAX
    else:
        return False
    t_val = type(val)
    if t_val is int or t_val is Fraction:
        return abs(val) > max_val
    if isinstance(val, Integral):
        return abs(int(val)) > max_val
    if t_val is float:
        return abs(val) > float(max_val)
    val_dtype = getattr(val, "dtype", None)
    if val_dtype is not None and val_dtype.kind == "f":
        if dtype is not None and val_dtype.itemsize <= dtype.itemsize:
            return False
        if type(flt) is float and val_dtype.itemsize <= 8:
            return False
        return abs(float(val)) > float(max_val)
    return bool(abs(val) > max_val)


def _is_finite_number(val):
    """Return True if `val` is a finite real number."""
    t_val = type(val)
    if t_val is int or t_val is Fraction:
        return True
    if t_val is float:
        return math.isfinite(val)
    if isinstance(val, Integral):
        return True
    if isinstance(val, Decimal):
        return val.is_finite()
    try:
        return math.isfinite(float(val))
    except (OverflowError, TypeError, ValueError):
        return False


def _to_fraction(val):
    """Convert a finite numeric value to an exact `Fraction`."""
    t_val = type(val)
    if t_val is int:
        return Fraction(val)
    if t_val is float:
        return Fraction(val)
    if t_val is Fraction:
        return val
    if isinstance(val, Integral):
        return Fraction(int(val))
    if isinstance(val, Decimal):
        return Fraction(val)
    return Fraction(float(val))


def _add_finite_cap(total, cap):
    """Accumulate finite edge capacities without OverflowError or float overflow."""
    t_tot = type(total)
    t_cap = type(cap)
    if t_tot is int and t_cap is int:
        return total + cap
    try:
        res = total + cap
    except OverflowError:
        return _to_fraction(total) + _to_fraction(cap)
    if isinstance(res, float) and not math.isfinite(res):
        return _to_fraction(total) + _to_fraction(cap)
    return res


def _normalize_cutoff(cutoff):
    """Unwrap 0-d scalar cutoffs (e.g. NumPy scalars) to native Python values."""
    t = type(cutoff)
    if t is int or t is float:
        return cutoff
    item = getattr(cutoff, "item", None)
    if callable(item) and getattr(cutoff, "ndim", None) == 0:
        dtype = getattr(cutoff, "dtype", None)
        if (
            dtype is None
            or getattr(dtype, "kind", None) != "f"
            or getattr(dtype, "itemsize", 8) <= 8
        ):
            return item()
    return cutoff


def _is_nan_cutoff(val):
    """Return True if `val` is a NaN value (including signaling Decimal NaN)."""
    t = type(val)
    if t is int or t is Fraction:
        return False
    if t is float:
        return val != val
    if isinstance(val, Decimal):
        return val.is_nan()
    return bool(val != val)


def _is_unbounded_flow(flow, inf):
    """Return True if `flow` exceeds half of `inf` or is non-finite."""
    t_flow = type(flow)
    t_inf = type(inf)
    if t_flow is int and t_inf is int:
        return inf - flow < flow
    if t_flow is float and t_inf is float:
        if not math.isfinite(flow):
            return True
        if not math.isfinite(inf):
            return False
        return inf - flow < flow
    if _is_nan_cutoff(flow) or flow in (_POS_INF, _NEG_INF):
        return True
    if _is_nan_cutoff(inf) or inf in (_POS_INF, _NEG_INF):
        return False
    return _lt_residual(_add_sub_residual(inf, flow, subtract=True), flow)


def _equals_exact_int(val, target):
    """Return True if `val` equals the Python int `target` without lossy coercion."""
    t_val = type(val)
    if t_val is int or t_val is float:
        return val == target
    dtype = getattr(val, "dtype", None)
    if dtype is not None and dtype.kind == "f":
        try:
            int_val = int(val)
        except (OverflowError, ValueError):
            return False
        return int_val == target and bool(val == int_val)
    return bool(val == target)


def _exact_int_pair_as_type(cap_int, template):
    """Return `(fwd, rev)` equal to `(cap_int, -cap_int)` in `type(template)` if exact.

    Falls back to Python `int` `(cap_int, -cap_int)` when `type(template)` is
    unsigned or cannot represent `cap_int` and `-cap_int` without precision loss.
    """
    neg_cap = -cap_int
    target_type = type(template)
    if target_type is int or target_type is bool:
        return cap_int, neg_cap
    if target_type is float:
        try:
            converted = float(cap_int)
        except OverflowError:
            return cap_int, neg_cap
        if converted == cap_int:
            return converted, converted if cap_int == 0 else -converted
        return cap_int, neg_cap
    dtype = getattr(template, "dtype", None)
    if dtype is not None:
        if dtype.kind == "u":
            return cap_int, neg_cap
        if dtype.kind == "i":
            limit = 1 << (8 * dtype.itemsize - 1)
            if -limit <= cap_int < limit and -limit <= neg_cap < limit:
                return target_type(cap_int), target_type(neg_cap)
            return cap_int, neg_cap
        if dtype.kind == "f":
            # Guard narrow IEEE-754 NumPy floats against RuntimeWarning on overflow cast.
            if dtype.itemsize == 2 and abs(cap_int) > _FLOAT16_MAX:
                return cap_int, neg_cap
            if dtype.itemsize == 4 and abs(cap_int) > _FLOAT32_MAX:
                return cap_int, neg_cap
    try:
        converted = target_type(cap_int)
        neg_converted = converted if cap_int == 0 else -converted
    except (OverflowError, TypeError, ValueError):
        return cap_int, neg_cap
    if _equals_exact_int(converted, cap_int) and _equals_exact_int(
        neg_converted, neg_cap
    ):
        return converted, neg_converted
    return cap_int, neg_cap


def _int_pair_as_signed_type(fwd_int, rev_int, template):
    """Return `(fwd_int, rev_int)` in `type(template)` if signed and exact."""
    target_type = type(template)
    if target_type is int or target_type is bool:
        return fwd_int, rev_int
    dtype = getattr(template, "dtype", None)
    if dtype is not None:
        if dtype.kind == "u":
            return fwd_int, rev_int
        if dtype.kind == "i":
            limit = 1 << (8 * dtype.itemsize - 1)
            if -limit <= fwd_int < limit and -limit <= rev_int < limit:
                return target_type(fwd_int), target_type(rev_int)
            return fwd_int, rev_int
    try:
        cf = target_type(fwd_int)
        cr = target_type(rev_int)
    except (OverflowError, TypeError, ValueError):
        return fwd_int, rev_int
    if int(cf) == fwd_int and int(cr) == rev_int:
        return cf, cr
    return fwd_int, rev_int


def _pick_signed_int_template(a, b):
    """Choose a non-builtin signed Integral template from `(a, b)`, preferring wider dtype."""
    ta = type(a)
    tb = type(b)
    if ta is int:
        return b
    if tb is int:
        return a
    da = getattr(a, "dtype", None)
    db = getattr(b, "dtype", None)
    if da is not None and db is not None and db.itemsize > da.itemsize:
        return b
    return a


def _augment_residual_edge(attr_fwd, attr_rev, flow):
    """Push `flow` along a residual edge pair and clamp saturation on float drift.

    Returns True if the forward residual edge is saturated.
    """
    cap = attr_fwd["capacity"]
    old_flow = attr_fwd["flow"]
    old_rev = attr_rev["flow"]
    t_cap = type(cap)
    t_old = type(old_flow)
    t_rev = type(old_rev)
    t_flow = type(flow)

    # Fast path 1: pure builtin Python int (always exact, arbitrary precision).
    if t_cap is int and t_old is int and t_rev is int and t_flow is int:
        saturated = cap - old_flow <= flow
        new_flow = old_flow + flow
        new_rev = old_rev - flow
        if saturated and (new_flow != cap or new_rev != -cap):
            attr_fwd["flow"] = cap
            attr_rev["flow"] = -cap
            return True
        attr_fwd["flow"] = new_flow
        attr_rev["flow"] = new_rev
        return saturated

    # Fast path 2: builtin int/float with all operands safely representable in float64.
    if (
        (t_cap is int or t_cap is float)
        and (t_old is int or t_old is float)
        and (t_rev is int or t_rev is float)
        and (t_flow is int or t_flow is float)
    ):
        cap_rev = attr_rev.get("capacity")
        t_cap_rev = type(cap_rev)
        has_nonzero_int = (
            (t_cap is int and cap != 0)
            or (t_old is int and old_flow != 0)
            or (t_rev is int and old_rev != 0)
            or (t_flow is int and flow != 0)
            or (t_cap_rev is int and cap_rev != 0)
        )
        if not (
            (
                t_cap is int
                and (cap >= _EXACT_FLOAT_INT_LIMIT or cap <= -_EXACT_FLOAT_INT_LIMIT)
            )
            or (
                t_old is int
                and (
                    old_flow >= _EXACT_FLOAT_INT_LIMIT
                    or old_flow <= -_EXACT_FLOAT_INT_LIMIT
                )
            )
            or (
                t_rev is int
                and (
                    old_rev >= _EXACT_FLOAT_INT_LIMIT
                    or old_rev <= -_EXACT_FLOAT_INT_LIMIT
                )
            )
            or (
                t_flow is int
                and (flow >= _EXACT_FLOAT_INT_LIMIT or flow <= -_EXACT_FLOAT_INT_LIMIT)
            )
            or (
                cap_rev is not None
                and t_cap_rev is not float
                and (
                    t_cap_rev is not int
                    or cap_rev >= _EXACT_FLOAT_INT_LIMIT
                    or cap_rev <= -_EXACT_FLOAT_INT_LIMIT
                )
            )
            or (
                has_nonzero_int
                and (
                    abs(cap) >= _EXACT_FLOAT_INT_LIMIT
                    or abs(old_flow) >= _EXACT_FLOAT_INT_LIMIT
                    or abs(old_rev) >= _EXACT_FLOAT_INT_LIMIT
                    or abs(flow) >= _EXACT_FLOAT_INT_LIMIT
                    or (cap_rev is not None and abs(cap_rev) >= _EXACT_FLOAT_INT_LIMIT)
                    or abs(old_flow) + abs(flow) >= _EXACT_FLOAT_INT_LIMIT
                    or abs(old_rev) + abs(flow) >= _EXACT_FLOAT_INT_LIMIT
                    or abs(cap) + abs(old_flow) >= _EXACT_FLOAT_INT_LIMIT
                )
            )
        ):
            saturated = cap - old_flow <= flow
            new_flow = old_flow + flow
            new_rev = old_rev - flow
            if not saturated:
                saturated = new_flow >= cap
            if saturated:
                if t_cap is int:
                    if new_flow != cap or new_rev != -cap:
                        if type(new_flow) is float and type(new_rev) is float:
                            converted = float(cap)
                            attr_fwd["flow"] = converted
                            attr_rev["flow"] = converted if cap == 0 else -converted
                        else:
                            attr_fwd["flow"] = cap
                            attr_rev["flow"] = -cap
                        return True
                elif new_flow != cap or new_rev != -cap:
                    attr_fwd["flow"] = cap
                    attr_rev["flow"] = cap if cap == 0 else -cap
                    return True
            attr_fwd["flow"] = new_flow
            attr_rev["flow"] = new_rev
            return saturated

    # Slow path: >2**53 mixed int/float or non-builtin numeric types (NumPy, Decimal, Fraction).
    if t_flow is not int and t_flow is not float:
        dtype = getattr(flow, "dtype", None)
        if dtype is not None and dtype.kind == "u":
            flow = int(flow)
            t_flow = int
    if t_old is not int and t_old is not float:
        dtype = getattr(old_flow, "dtype", None)
        if dtype is not None and dtype.kind == "u":
            old_flow = int(old_flow)
            t_old = int
    if t_rev is not int and t_rev is not float:
        dtype = getattr(old_rev, "dtype", None)
        if dtype is not None and dtype.kind == "u":
            old_rev = int(old_rev)
            t_rev = int
    if t_cap is not int and t_cap is not float:
        dtype = getattr(cap, "dtype", None)
        if dtype is not None and dtype.kind == "u":
            cap = int(cap)
            t_cap = int

    cap_is_int = t_cap is int or isinstance(cap, Integral)
    old_is_int = t_old is int or isinstance(old_flow, Integral)
    rev_is_int = t_rev is int or isinstance(old_rev, Integral)
    flow_is_int = t_flow is int or isinstance(flow, Integral)

    # All-Integral slow path (e.g. NumPy signed int8/int64): exact Python int arithmetic
    # prevents fixed-width subtraction/addition overflow while preserving safe dtypes.
    if cap_is_int and old_is_int and rev_is_int and flow_is_int:
        cap_i = int(cap)
        old_i = int(old_flow)
        rev_i = int(old_rev)
        flow_i = int(flow)
        saturated = cap_i - old_i <= flow_i
        template = _pick_signed_int_template(old_flow, flow)
        if saturated:
            attr_fwd["flow"], attr_rev["flow"] = _int_pair_as_signed_type(
                cap_i, -cap_i, template
            )
            return True
        attr_fwd["flow"], attr_rev["flow"] = _int_pair_as_signed_type(
            old_i + flow_i, rev_i - flow_i, template
        )
        return False

    cap_rev = attr_rev.get("capacity")
    if cap_rev is not None:
        t_cap_rev = type(cap_rev)
        if t_cap_rev is not int and t_cap_rev is not float:
            dtype = getattr(cap_rev, "dtype", None)
            if dtype is not None and dtype.kind == "u":
                cap_rev = int(cap_rev)
                t_cap_rev = int
        cap_rev_is_int = t_cap_rev is int or isinstance(cap_rev, Integral)
    else:
        t_cap_rev = None
        cap_rev_is_int = False

    # Promote narrow floats (e.g. np.float16/np.float32) losslessly to builtin
    # float when mixed with builtin float, Fraction, or nonzero Integral to
    # prevent NumPy 2.x NEP 50 demotion, precision loss, and overflow warnings.
    cap_narrow = _is_narrow_float(cap)
    old_narrow = _is_narrow_float(old_flow)
    rev_narrow = _is_narrow_float(old_rev)
    flow_narrow = _is_narrow_float(flow)
    cap_rev_narrow = cap_rev is not None and _is_narrow_float(cap_rev)
    if (cap_narrow or old_narrow or rev_narrow or flow_narrow or cap_rev_narrow) and (
        isinstance(cap, (float, Fraction))
        or isinstance(old_flow, (float, Fraction))
        or isinstance(old_rev, (float, Fraction))
        or isinstance(flow, (float, Fraction))
        or (cap_rev is not None and isinstance(cap_rev, (float, Fraction)))
        or (cap_is_int and int(cap) != 0)
        or (old_is_int and int(old_flow) != 0)
        or (rev_is_int and int(old_rev) != 0)
        or (flow_is_int and int(flow) != 0)
        or (cap_rev_is_int and int(cap_rev) != 0)
    ):
        if cap_narrow:
            cap = float(cap)
            t_cap = float
        if old_narrow:
            old_flow = float(old_flow)
            t_old = float
        if rev_narrow:
            old_rev = float(old_rev)
            t_rev = float
        if flow_narrow:
            flow = float(flow)
            t_flow = float
        if cap_rev_narrow:
            cap_rev = float(cap_rev)
            t_cap_rev = float

    # Exact Fraction path when mixing large exact values (above floating-point
    # exact int limit) with non-Decimal floats/Fractions.
    has_decimal = (
        isinstance(cap, Decimal)
        or isinstance(old_flow, Decimal)
        or isinstance(old_rev, Decimal)
        or isinstance(flow, Decimal)
    )
    exact_int_limit = _EXACT_FLOAT_INT_LIMIT
    for val in (cap, old_flow, old_rev, flow, cap_rev):
        dtype = getattr(val, "dtype", None)
        if dtype is not None and dtype.kind == "f":
            if dtype.itemsize == 2:
                exact_int_limit = min(exact_int_limit, 1 << 11)
            elif dtype.itemsize == 4:
                exact_int_limit = min(exact_int_limit, 1 << 24)
    has_large_int = (
        (cap_is_int and abs(int(cap)) >= exact_int_limit)
        or (old_is_int and abs(int(old_flow)) >= exact_int_limit)
        or (rev_is_int and abs(int(old_rev)) >= exact_int_limit)
        or (flow_is_int and abs(int(flow)) >= exact_int_limit)
        or (cap_rev_is_int and abs(int(cap_rev)) >= exact_int_limit)
        or (t_cap is Fraction and abs(cap) >= exact_int_limit)
        or (t_old is Fraction and abs(old_flow) >= exact_int_limit)
        or (t_rev is Fraction and abs(old_rev) >= exact_int_limit)
        or (t_flow is Fraction and abs(flow) >= exact_int_limit)
        or (t_cap_rev is Fraction and abs(cap_rev) >= exact_int_limit)
    )
    has_exact_operand = (
        (cap_is_int and int(cap) != 0)
        or (old_is_int and int(old_flow) != 0)
        or (rev_is_int and int(old_rev) != 0)
        or (flow_is_int and int(flow) != 0)
        or (cap_rev_is_int and int(cap_rev) != 0)
        or t_cap is Fraction
        or t_old is Fraction
        or t_rev is Fraction
        or t_flow is Fraction
        or t_cap_rev is Fraction
    )
    has_large_float = has_exact_operand and any(
        val is not None
        and (isinstance(val, float) or _is_non_builtin_float(val))
        and _is_finite_number(val)
        and abs(float(val)) >= exact_int_limit
        for val in (cap, old_flow, old_rev, flow, cap_rev)
    )
    if (
        not has_large_int
        and not has_large_float
        and has_exact_operand
        and not has_decimal
        and _is_finite_number(cap)
        and _is_finite_number(old_flow)
        and _is_finite_number(old_rev)
        and _is_finite_number(flow)
    ):
        f_cap = abs(float(cap))
        f_old = abs(float(old_flow))
        f_rev = abs(float(old_rev))
        f_flow = abs(float(flow))
        if (
            f_old + f_flow >= exact_int_limit
            or f_rev + f_flow >= exact_int_limit
            or f_cap + f_old >= exact_int_limit
        ):
            has_large_float = True
    if (
        (has_large_int or has_large_float)
        and not has_decimal
        and _is_finite_number(cap)
        and _is_finite_number(old_flow)
        and _is_finite_number(old_rev)
        and _is_finite_number(flow)
    ):
        cap_q = _to_fraction(cap)
        old_q = _to_fraction(old_flow)
        rev_q = _to_fraction(old_rev)
        flow_q = _to_fraction(flow)
        saturated = cap_q - old_q <= flow_q
        if saturated:
            if cap_is_int:
                cap_i = int(cap)
                if (t_old is Fraction or t_flow is Fraction) and abs(
                    cap_i
                ) >= exact_int_limit:
                    fwd_val, rev_val = cap_i, -cap_i
                else:
                    template = old_flow if not old_is_int else flow
                    fwd_val, rev_val = _exact_int_pair_as_type(cap_i, template)
                if not isinstance(fwd_val, (Integral, Fraction)) and abs(cap_i) >= (
                    exact_int_limit
                    if _is_non_builtin_float(fwd_val)
                    else _EXACT_FLOAT_INT_LIMIT
                ):
                    fwd_val, rev_val = cap_i, -cap_i
                if (cap_rev_is_int or t_cap_rev is Fraction) and not isinstance(
                    rev_val, (Integral, Fraction)
                ):
                    rev_exact = False
                    cap_rev_q = _to_fraction(cap_rev)
                    if not _exceeds_float_max(
                        cap_rev, rev_val
                    ) and not _exceeds_float_max(cap_rev_q + cap_i, rev_val):
                        try:
                            rem_rev = cap_rev - rev_val
                        except (OverflowError, TypeError):
                            rem_rev = None
                        if rem_rev is not None:
                            rev_exact = (
                                _is_finite_number(rem_rev)
                                and _to_fraction(rem_rev) == cap_rev_q + cap_i
                            )
                    if not rev_exact:
                        fwd_val, rev_val = cap_i, -cap_i
                attr_fwd["flow"] = fwd_val
                attr_rev["flow"] = rev_val
            else:
                fwd_val = cap
                rev_val = cap if cap == 0 else -cap
                if not isinstance(fwd_val, (Integral, Fraction)) and abs(cap_q) >= (
                    exact_int_limit
                    if _is_non_builtin_float(fwd_val)
                    else _EXACT_FLOAT_INT_LIMIT
                ):
                    fwd_val = cap_q.numerator if cap_q.denominator == 1 else cap_q
                    rev_val = -fwd_val
                if (cap_rev_is_int or t_cap_rev is Fraction) and not isinstance(
                    rev_val, (Integral, Fraction)
                ):
                    rev_exact = False
                    cap_rev_q = _to_fraction(cap_rev)
                    if not _exceeds_float_max(
                        cap_rev, rev_val
                    ) and not _exceeds_float_max(cap_rev_q + cap_q, rev_val):
                        try:
                            rem_rev = cap_rev - rev_val
                        except (OverflowError, TypeError):
                            rem_rev = None
                        if rem_rev is not None:
                            rev_exact = (
                                _is_finite_number(rem_rev)
                                and _to_fraction(rem_rev) == cap_rev_q + cap_q
                            )
                    if not rev_exact:
                        if cap_q.denominator == 1:
                            fwd_val = cap_q.numerator
                            rev_val = -cap_q.numerator
                        elif _is_non_builtin_float(cap):
                            try:
                                fwd_f = float(cap_q)
                            except OverflowError:
                                fwd_f = None
                            if (
                                fwd_f is not None
                                and math.isfinite(fwd_f)
                                and Fraction(fwd_f) == cap_q
                                and not _exceeds_float_max(cap_rev, -fwd_f)
                                and not _exceeds_float_max(cap_rev_q + cap_q, -fwd_f)
                            ):
                                rev_f = -fwd_f
                                rem_rev = (
                                    int(cap_rev) if cap_rev_is_int else cap_rev
                                ) - rev_f
                                if (
                                    math.isfinite(rem_rev)
                                    and Fraction(rem_rev) == cap_rev_q + cap_q
                                ):
                                    fwd_val = fwd_f
                                    rev_val = rev_f
                                else:
                                    fwd_val = cap_q
                                    rev_val = -cap_q
                            else:
                                fwd_val = cap_q
                                rev_val = -cap_q
                        else:
                            fwd_val = cap_q
                            rev_val = -cap_q
                attr_fwd["flow"] = fwd_val
                attr_rev["flow"] = rev_val
            return True

        exact_fwd = old_q + flow_q
        exact_rev = rev_q - flow_q
        if not (
            _exceeds_float_max(old_flow, flow)
            or _exceeds_float_max(flow, old_flow)
            or _exceeds_float_max(exact_fwd, old_flow)
            or _exceeds_float_max(exact_fwd, flow)
            or _exceeds_float_max(old_rev, flow)
            or _exceeds_float_max(flow, old_rev)
            or _exceeds_float_max(exact_rev, old_rev)
            or _exceeds_float_max(exact_rev, flow)
        ):
            try:
                new_flow = (
                    int(old_flow) + int(flow)
                    if old_is_int and flow_is_int
                    else old_flow + flow
                )
                new_rev = (
                    int(old_rev) - int(flow)
                    if rev_is_int and flow_is_int
                    else old_rev - flow
                )
                precise = (
                    _is_finite_number(new_flow)
                    and _is_finite_number(new_rev)
                    and _to_fraction(new_flow) == exact_fwd
                    and _to_fraction(new_rev) == exact_rev
                )
                if precise and not isinstance(new_flow, (Integral, Fraction)):
                    limit = (
                        exact_int_limit
                        if _is_non_builtin_float(new_flow)
                        else _EXACT_FLOAT_INT_LIMIT
                    )
                    if abs(exact_fwd) >= limit:
                        precise = False
                if precise and not isinstance(new_rev, (Integral, Fraction)):
                    limit = (
                        exact_int_limit
                        if _is_non_builtin_float(new_rev)
                        else _EXACT_FLOAT_INT_LIMIT
                    )
                    if abs(exact_rev) >= limit:
                        precise = False
                if (
                    precise
                    and (cap_is_int or t_cap is Fraction)
                    and not isinstance(new_flow, (Integral, Fraction))
                ):
                    if _exceeds_float_max(cap, new_flow) or _exceeds_float_max(
                        cap_q - exact_fwd, new_flow
                    ):
                        precise = False
                    else:
                        rem_fwd = cap - new_flow
                        precise = _is_finite_number(rem_fwd) and _to_fraction(
                            rem_fwd
                        ) == (cap_q - exact_fwd)
                if (
                    precise
                    and (cap_rev_is_int or t_cap_rev is Fraction)
                    and not isinstance(new_rev, (Integral, Fraction))
                ):
                    cap_rev_q = _to_fraction(cap_rev)
                    if _exceeds_float_max(cap_rev, new_rev) or _exceeds_float_max(
                        cap_rev_q - exact_rev, new_rev
                    ):
                        precise = False
                    else:
                        rem_rev = cap_rev - new_rev
                        precise = _is_finite_number(rem_rev) and _to_fraction(
                            rem_rev
                        ) == (cap_rev_q - exact_rev)
            except (OverflowError, TypeError):
                precise = False
            if precise:
                attr_fwd["flow"] = new_flow
                attr_rev["flow"] = new_rev
                return False

        if exact_fwd.denominator == 1 and exact_rev.denominator == 1:
            attr_fwd["flow"] = exact_fwd.numerator
            attr_rev["flow"] = exact_rev.numerator
            return False

        has_narrow_float = (
            _is_non_builtin_float(cap)
            or _is_non_builtin_float(old_flow)
            or _is_non_builtin_float(old_rev)
            or _is_non_builtin_float(flow)
            or (cap_rev is not None and _is_non_builtin_float(cap_rev))
        )
        if has_narrow_float:
            try:
                fwd_f = float(exact_fwd)
                rev_f = float(exact_rev)
            except OverflowError:
                fwd_f = rev_f = None
            if (
                fwd_f is not None
                and rev_f is not None
                and math.isfinite(fwd_f)
                and math.isfinite(rev_f)
                and abs(exact_fwd) < _EXACT_FLOAT_INT_LIMIT
                and abs(exact_rev) < _EXACT_FLOAT_INT_LIMIT
                and Fraction(fwd_f) == exact_fwd
                and Fraction(rev_f) == exact_rev
            ):
                use_float = True
                if cap_is_int or t_cap is Fraction:
                    if _exceeds_float_max(cap, fwd_f) or _exceeds_float_max(
                        cap_q - exact_fwd, fwd_f
                    ):
                        use_float = False
                    else:
                        rem_fwd = (int(cap) if cap_is_int else cap) - fwd_f
                        use_float = math.isfinite(rem_fwd) and (
                            Fraction(rem_fwd) == cap_q - exact_fwd
                        )
                if use_float and (cap_rev_is_int or t_cap_rev is Fraction):
                    cap_rev_q = _to_fraction(cap_rev)
                    if _exceeds_float_max(cap_rev, rev_f) or _exceeds_float_max(
                        cap_rev_q - exact_rev, rev_f
                    ):
                        use_float = False
                    else:
                        rem_rev = (int(cap_rev) if cap_rev_is_int else cap_rev) - rev_f
                        use_float = math.isfinite(rem_rev) and (
                            Fraction(rem_rev) == cap_rev_q - exact_rev
                        )
                if use_float:
                    attr_fwd["flow"] = fwd_f
                    attr_rev["flow"] = rev_f
                    return False

        attr_fwd["flow"] = exact_fwd
        attr_rev["flow"] = exact_rev
        return False

    # General non-builtin path (Decimal, Fraction, np.float*, small NumPy int + float).
    if (
        isinstance(cap, Fraction)
        or isinstance(old_flow, Fraction)
        or isinstance(old_rev, Fraction)
        or isinstance(flow, Fraction)
    ):
        if _is_non_builtin_float(cap):
            cap = float(cap)
            t_cap = float
        if _is_non_builtin_float(old_flow):
            old_flow = float(old_flow)
            t_old = float
        if _is_non_builtin_float(old_rev):
            old_rev = float(old_rev)
            t_rev = float
        if _is_non_builtin_float(flow):
            flow = float(flow)
            t_flow = float
    if cap_is_int and old_is_int:
        saturated = bool(int(cap) - int(old_flow) <= flow)
    else:
        saturated = bool(cap - old_flow <= flow)
    new_flow = (
        int(old_flow) + int(flow) if old_is_int and flow_is_int else old_flow + flow
    )
    new_rev = int(old_rev) - int(flow) if rev_is_int and flow_is_int else old_rev - flow
    if not saturated:
        saturated = bool(new_flow >= cap)
    if saturated:
        if t_cap is int:
            t_new = type(new_flow)
            if t_new is int and type(new_rev) is int:
                if new_flow != cap or new_rev != -cap:
                    attr_fwd["flow"] = cap
                    attr_rev["flow"] = -cap
                    return True
            elif t_new is float and type(new_rev) is float:
                if new_flow != cap or new_rev != -cap:
                    try:
                        converted = float(cap)
                    except OverflowError:
                        converted = None
                    if converted is not None and converted == cap:
                        attr_fwd["flow"] = converted
                        attr_rev["flow"] = converted if cap == 0 else -converted
                    else:
                        attr_fwd["flow"] = cap
                        attr_rev["flow"] = -cap
                    return True
            elif not (
                _equals_exact_int(new_flow, cap) and _equals_exact_int(new_rev, -cap)
            ):
                attr_fwd["flow"], attr_rev["flow"] = _exact_int_pair_as_type(
                    cap, new_flow
                )
                return True
        elif t_cap is float:
            t_new = type(new_flow)
            if (t_new is float and type(new_rev) is float) or (
                t_new is int and type(new_rev) is int
            ):
                if new_flow != cap or new_rev != -cap:
                    attr_fwd["flow"] = cap
                    attr_rev["flow"] = cap if cap == 0 else -cap
                    return True
            else:
                fwd_exact = (
                    cap == int(new_flow)
                    if isinstance(new_flow, Integral)
                    else bool(new_flow == cap)
                )
                neg_cap = cap if cap == 0 else -cap
                rev_exact = (
                    neg_cap == int(new_rev)
                    if isinstance(new_rev, Integral)
                    else bool(new_rev == neg_cap)
                )
                if not (fwd_exact and rev_exact):
                    attr_fwd["flow"] = cap
                    attr_rev["flow"] = neg_cap
                    return True
        elif cap_is_int:
            cap_int = int(cap)
            if not (
                _equals_exact_int(new_flow, cap_int)
                and _equals_exact_int(new_rev, -cap_int)
            ):
                attr_fwd["flow"], attr_rev["flow"] = _exact_int_pair_as_type(
                    cap_int, new_flow
                )
                return True
        else:
            fwd_exact = (
                _equals_exact_int(cap, int(new_flow))
                if isinstance(new_flow, Integral)
                else bool(new_flow == cap)
            )
            neg_cap = cap if cap == 0 else -cap
            rev_exact = (
                _equals_exact_int(neg_cap, int(new_rev))
                if isinstance(new_rev, Integral)
                else bool(new_rev == neg_cap)
            )
            if not (fwd_exact and rev_exact):
                attr_fwd["flow"] = cap
                attr_rev["flow"] = neg_cap
                return True
    attr_fwd["flow"] = new_flow
    attr_rev["flow"] = new_rev
    return bool(saturated)


def _add_sub_residual(a, b, subtract=False):
    """Compute `a - b` (if `subtract`) or `a + b` safely for residual arithmetic.

    Prevents fixed-width NumPy integer overflow and >2**53 mixed int/float
    precision loss while preserving pure-int and standard float fast paths.
    """
    ta = type(a)
    tb = type(b)

    # Fast path 1: pure builtin Python int (always exact, arbitrary precision).
    if ta is int and tb is int:
        return a - b if subtract else a + b

    # Fast path 2: builtin int/float with all operands safely representable in float64.
    if (ta is int or ta is float) and (tb is int or tb is float):
        if ta is float and a == 0.0 and tb is int:
            return -b if subtract else b
        if tb is float and b == 0.0 and ta is int:
            return a
        if not (
            (
                ta is int
                and (a >= _EXACT_FLOAT_INT_LIMIT or a <= -_EXACT_FLOAT_INT_LIMIT)
            )
            or (
                tb is int
                and (b >= _EXACT_FLOAT_INT_LIMIT or b <= -_EXACT_FLOAT_INT_LIMIT)
            )
            or (
                ta is float
                and tb is int
                and b != 0
                and (
                    a >= _EXACT_FLOAT_INT_LIMIT
                    or a <= -_EXACT_FLOAT_INT_LIMIT
                    or abs(a) + abs(b) >= _EXACT_FLOAT_INT_LIMIT
                )
            )
            or (
                tb is float
                and ta is int
                and a != 0
                and (
                    b >= _EXACT_FLOAT_INT_LIMIT
                    or b <= -_EXACT_FLOAT_INT_LIMIT
                    or abs(a) + abs(b) >= _EXACT_FLOAT_INT_LIMIT
                )
            )
        ):
            res = a - b if subtract else a + b
            if (
                type(res) is float
                and not math.isfinite(res)
                and (ta is int or math.isfinite(a))
                and (tb is int or math.isfinite(b))
            ):
                qa = _to_fraction(a)
                qb = _to_fraction(b)
                exact = qa - qb if subtract else qa + qb
                return exact.numerator if exact.denominator == 1 else exact
            return res

    # Slow path: coerce unsigned NumPy ints and NumPy bools to Python int.
    if ta is not int and ta is not float:
        dtype = getattr(a, "dtype", None)
        if (
            dtype is not None
            and getattr(dtype, "kind", None) in ("u", "b")
            and getattr(a, "ndim", 0) == 0
        ):
            a = int(a)
            ta = int
    if tb is not int and tb is not float:
        dtype = getattr(b, "dtype", None)
        if (
            dtype is not None
            and getattr(dtype, "kind", None) in ("u", "b")
            and getattr(b, "ndim", 0) == 0
        ):
            b = int(b)
            tb = int

    a_is_int = ta is int or isinstance(a, Integral)
    b_is_int = tb is int or isinstance(b, Integral)

    # All-Integral slow path (e.g. NumPy signed int8/int64): exact Python int
    # arithmetic prevents fixed-width overflow while preserving safe dtypes.
    if a_is_int and b_is_int:
        res_i = int(a) - int(b) if subtract else int(a) + int(b)
        return _int_pair_as_signed_type(res_i, 0, _pick_signed_int_template(a, b))[0]

    # Promote narrow floats (e.g. np.float16/np.float32) losslessly to builtin
    # float when mixed with builtin float, Fraction, or nonzero Integral to
    # prevent NumPy 2.x NEP 50 demotion, precision loss, and overflow warnings.
    a_narrow = _is_narrow_float(a)
    b_narrow = _is_narrow_float(b)
    if (a_narrow or b_narrow) and (
        isinstance(a, (float, Fraction))
        or isinstance(b, (float, Fraction))
        or (a_is_int and int(a) != 0)
        or (b_is_int and int(b) != 0)
    ):
        if a_narrow:
            a = float(a)
            ta = float
        if b_narrow:
            b = float(b)
            tb = float

    # Exact Fraction path when mixing large exact values (above floating-point
    # exact int limit) with non-Decimal floats/Fractions.
    has_decimal = isinstance(a, Decimal) or isinstance(b, Decimal)
    exact_int_limit = _EXACT_FLOAT_INT_LIMIT
    for val in (a, b):
        dtype = getattr(val, "dtype", None)
        if (
            dtype is not None
            and getattr(dtype, "kind", None) == "f"
            and getattr(val, "ndim", 0) == 0
        ):
            if dtype.itemsize == 2:
                exact_int_limit = min(exact_int_limit, 1 << 11)
            elif dtype.itemsize == 4:
                exact_int_limit = min(exact_int_limit, 1 << 24)
    has_large_int = (
        (a_is_int and abs(int(a)) >= exact_int_limit)
        or (b_is_int and abs(int(b)) >= exact_int_limit)
        or (ta is Fraction and abs(a) >= exact_int_limit)
        or (tb is Fraction and abs(b) >= exact_int_limit)
    )
    has_exact_operand = (
        (a_is_int and int(a) != 0)
        or (b_is_int and int(b) != 0)
        or ta is Fraction
        or tb is Fraction
    )
    has_large_float = has_exact_operand and any(
        (isinstance(val, float) or _is_non_builtin_float(val))
        and _is_finite_number(val)
        and abs(float(val)) >= exact_int_limit
        for val in (a, b)
    )
    if (
        not has_large_int
        and not has_large_float
        and has_exact_operand
        and not has_decimal
        and _is_finite_number(a)
        and _is_finite_number(b)
        and abs(float(a)) + abs(float(b)) >= exact_int_limit
    ):
        has_large_float = True
    if (
        (has_large_int or has_large_float)
        and not has_decimal
        and _is_finite_number(a)
        and _is_finite_number(b)
    ):
        qa = _to_fraction(a)
        qb = _to_fraction(b)
        exact = qa - qb if subtract else qa + qb
        if not (
            _exceeds_float_max(a, b)
            or _exceeds_float_max(b, a)
            or _exceeds_float_max(exact, a)
            or _exceeds_float_max(exact, b)
        ):
            try:
                native = a - b if subtract else a + b
                precise = _is_finite_number(native) and _to_fraction(native) == exact
                if precise and not isinstance(native, (Integral, Fraction)):
                    limit = (
                        exact_int_limit
                        if _is_non_builtin_float(native)
                        else _EXACT_FLOAT_INT_LIMIT
                    )
                    if abs(exact) >= limit:
                        precise = False
            except (OverflowError, TypeError):
                precise = False
            if precise:
                return native
        if exact.denominator == 1:
            return exact.numerator
        if _is_non_builtin_float(a) or _is_non_builtin_float(b):
            try:
                res_f = float(exact)
            except OverflowError:
                res_f = None
            if (
                res_f is not None
                and math.isfinite(res_f)
                and abs(exact) < _EXACT_FLOAT_INT_LIMIT
                and Fraction(res_f) == exact
            ):
                return res_f
        return exact

    # General non-builtin path (Decimal, Fraction, np.float*, small NumPy int + float).
    if isinstance(a, Fraction) or isinstance(b, Fraction):
        if _is_non_builtin_float(a):
            a = float(a)
        if _is_non_builtin_float(b):
            b = float(b)
        if isinstance(a, float) and a == 0.0 and isinstance(b, Fraction):
            return -b if subtract else b
        if isinstance(b, float) and b == 0.0 and isinstance(a, Fraction):
            return a
    return a - b if subtract else a + b


def _normalize_cmp_operand(val, other):
    t = type(val)
    if _is_non_builtin_float(val):
        if getattr(val.dtype, "itemsize", 8) <= 8 or isinstance(other, Fraction):
            return float(val)
        return val
    if t is not float and isinstance(val, float):
        return float(val)
    if t is not int and isinstance(val, Integral):
        return int(val)
    return val


def _eq_residual(a, b):
    """Return `a == b` without lossy narrow-float comparison or overflow warnings."""
    ta = type(a)
    tb = type(b)
    if ta is int and tb is int:
        return a == b
    if (ta is int or ta is float) and (tb is int or tb is float):
        return a == b
    return bool(_normalize_cmp_operand(a, b) == _normalize_cmp_operand(b, a))


def _lt_residual(a, b):
    """Return `a < b` without lossy narrow-float comparison or Fraction TypeError."""
    ta = type(a)
    tb = type(b)
    if ta is int and tb is int:
        return a < b
    if (ta is int or ta is float) and (tb is int or tb is float):
        return a < b
    return bool(_normalize_cmp_operand(a, b) < _normalize_cmp_operand(b, a))


def _min_residual(a, b):
    """Return the smaller of `a` and `b` without lossy narrow-float comparison."""
    ta = type(a)
    tb = type(b)
    if ta is int and tb is int:
        return a if a <= b else b
    if (ta is int or ta is float) and (tb is int or tb is float):
        return a if a <= b else b
    return a if _normalize_cmp_operand(a, b) <= _normalize_cmp_operand(b, a) else b
