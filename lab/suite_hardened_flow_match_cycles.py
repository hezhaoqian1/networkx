"""Differential fuzzing & oracle Suite #12: flow, matching, connectivity, and cycles.

Covers 4 independent mathematical oracle groups across hardened graph regimes:
1. ``connectivity/{edge_kcomponents,edge_augmentation,stoerwagner}`` vs exact
   2^(n-2) cut, 2^n induced-subgraph, component-MST, and 2^(n-1)-1 min-cut oracles
2. ``matching`` & ``bipartite.matching`` vs exact 2^n bitmask DP, exact
   assignment, overflow rejection, and Konig vertex-cover oracles
3. ``shortest_paths/{dense,generic}`` & ``cycles`` vs exact Fraction/Decimal
   Bellman-Ford, path reconstruction, GF(2) greedy-matroid cycle-space, and
   elementary-circuit enumerator oracles
4. ``tournament``, ``flow/{networksimplex,capacityscaling}`` & all 6 max-flow
   solvers vs Camion/Landau/BFS, Klein negative-cycle optimality certificates,
   and exact 2^(n-2) max-flow min-cut theorem oracles
"""

from __future__ import annotations

import decimal
import itertools
import math
import random
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
from functools import partial
from numbers import Integral
from typing import Any

import numpy as np
from scipy import optimize as sp_optimize

import networkx as nx
from lab.generators import (
    GRAPH_CLASSES,
    NODE_KINDS,
    GraphCase,
    make_callable_weight,
    make_nodes,
    total_order_key,
)
from lab.oracles import (
    FLOAT_ABS_TOL,
    FLOAT_TOL,
    OracleDiscrepancy,
    format_graph_spec,
)
from networkx.algorithms import bipartite as nx_bip
from networkx.algorithms import connectivity as nx_conn
from networkx.algorithms import flow as nx_flow
from networkx.algorithms import tournament as nx_tour
from networkx.utils import BinaryHeap, PairingHeap

__all__ = [
    "generate_hardened_flow_match_cycles_cases",
    "check_hardened_flow_match_cycles",
]

_SUITE_NAME = "hardened_flow_match_cycles"
_FLOAT64_MAX_FRAC = Fraction(17976931348623157) * (10**292)
_MAX_EXACT_DEC_EXP = 1000
_MISSING_NODE = object()

_MAXFLOW_SOLVERS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("preflow_push", nx_flow.preflow_push),
    ("edmonds_karp", nx_flow.edmonds_karp),
    ("sap_1p", partial(nx_flow.shortest_augmenting_path, two_phase=False)),
    ("sap_2p", partial(nx_flow.shortest_augmenting_path, two_phase=True)),
    ("boykov_kolmogorov", nx_flow.boykov_kolmogorov),
    ("dinitz", nx_flow.dinitz),
)

_CUTOFF_SOLVERS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("edmonds_karp", nx_flow.edmonds_karp),
    ("sap_1p", partial(nx_flow.shortest_augmenting_path, two_phase=False)),
    ("sap_2p", partial(nx_flow.shortest_augmenting_path, two_phase=True)),
    ("boykov_kolmogorov", nx_flow.boykov_kolmogorov),
    ("dinitz", nx_flow.dinitz),
)


# ---------------------------------------------------------------------------
# Strict numeric, Decimal-trap, fingerprint, and discrepancy helpers
# ---------------------------------------------------------------------------


def _safe_str(obj: Any) -> str:
    """Format values safely without triggering huge-int ``str`` digit limits."""
    if isinstance(obj, int) and obj.bit_length() > 8000:
        sign = "-" if obj < 0 else ""
        return f"{sign}<int bits={obj.bit_length()}>"
    if isinstance(obj, Fraction):
        if obj.numerator.bit_length() > 8000 or obj.denominator.bit_length() > 8000:
            return (
                f"<Fraction num_bits={obj.numerator.bit_length()} "
                f"den_bits={obj.denominator.bit_length()}>"
            )
    if isinstance(obj, tuple):
        return "(" + ", ".join(_safe_str(x) for x in obj) + ")"
    try:
        return str(obj)
    except ValueError:
        return f"<{type(obj).__name__}>"


def _make_discrepancy(
    case: GraphCase,
    check: str,
    expected: Any,
    actual: Any,
) -> OracleDiscrepancy:
    return OracleDiscrepancy(
        suite=case.suite,
        seed=case.seed,
        case_index=case.case_index,
        check=check,
        graph_spec=format_graph_spec(case),
        expected=_safe_str(expected),
        actual=_safe_str(actual),
        repro_hint=(
            f"python -m lab.run_diff --suite {case.suite} "
            f"--seed {case.seed} --cases {case.case_index + 1}"
        ),
    )


@contextmanager
def _float_op_trap(active: bool) -> Iterator[None]:
    """Enable ``decimal.FloatOperation`` trap when ``active`` is True."""
    if not active:
        yield
        return
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        yield


@contextmanager
def _wide_dec_ctx(prec: int = 5200, exp_lim: int = 100_000) -> Iterator[Any]:
    """Local high-precision Decimal context for huge-exponent exact checks."""
    with decimal.localcontext() as ctx:
        ctx.prec = max(ctx.prec, prec)
        ctx.Emax = max(ctx.Emax, exp_lim)
        ctx.Emin = min(ctx.Emin, -exp_lim)
        yield ctx


def _is_nan(x: Any) -> bool:
    if x is None or isinstance(x, (Integral, Fraction)):
        return False
    if isinstance(x, Decimal):
        return x.is_nan()
    try:
        return math.isnan(x)
    except (TypeError, ValueError, OverflowError):
        return False


def _is_inf(x: Any) -> bool:
    if x is None or isinstance(x, (Integral, Fraction)):
        return False
    if isinstance(x, Decimal):
        return x.is_infinite()
    try:
        return math.isinf(x)
    except (TypeError, ValueError, OverflowError):
        return False


def _is_pos_inf(x: Any) -> bool:
    if not _is_inf(x):
        return False
    if isinstance(x, Decimal):
        return not x.is_signed()
    return bool(x > 0)


def _is_neg_inf(x: Any) -> bool:
    if not _is_inf(x):
        return False
    if isinstance(x, Decimal):
        return x.is_signed()
    return bool(x < 0)


def _is_finite(x: Any) -> bool:
    if x is None:
        return False
    if isinstance(x, (Integral, Fraction)):
        return True
    if isinstance(x, Decimal):
        return x.is_finite()
    try:
        return math.isfinite(x)
    except (TypeError, ValueError, OverflowError):
        return False


def _dec_abs_exp(x: Decimal) -> int:
    if not x.is_finite() or x == 0:
        return 0
    exp = x.as_tuple().exponent
    if not isinstance(exp, int):
        return 0
    return max(abs(exp), abs(x.adjusted()))


def _unwrap_scalar(x: Any) -> Any:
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


def _to_fraction(x: Any) -> Fraction:
    """Convert any finite numeric scalar (with bounded Decimal exp) to Fraction."""
    x = _unwrap_scalar(x)
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, float, Decimal)):
        return Fraction(x)
    if isinstance(x, Integral):
        return Fraction(int(x))
    return Fraction(float(x))


def _to_wide_decimal(x: Any) -> Decimal:
    """Convert finite int/Decimal to Decimal inside a widened localcontext."""
    x = _unwrap_scalar(x)
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Integral):
        return Decimal(int(x))
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal.from_float(float(x))


def _fraction_to_float_saturated(val: Fraction) -> float:
    if val > _FLOAT64_MAX_FRAC:
        return math.inf
    if val < -_FLOAT64_MAX_FRAC:
        return -math.inf
    return float(val)


def _scalar_to_float_saturated(val: Any) -> float:
    if _is_nan(val):
        return math.nan
    if _is_pos_inf(val):
        return math.inf
    if _is_neg_inf(val):
        return -math.inf
    if isinstance(val, Fraction):
        return _fraction_to_float_saturated(val)
    if isinstance(val, Decimal):
        try:
            f_val = float(val)
        except OverflowError:
            return -math.inf if val.is_signed() else math.inf
        return f_val
    if isinstance(val, Integral):
        ival = int(val)
        try:
            return float(ival)
        except OverflowError:
            return math.inf if ival > 0 else -math.inf
    try:
        return float(val)
    except OverflowError:
        return math.inf if val > 0 else -math.inf


def _num_close(
    a: Any,
    b: Any,
    *,
    rel_tol: float = FLOAT_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
    exact: bool = False,
) -> bool:
    ta, tb = type(a), type(b)
    if ta is int and tb is int:
        return bool(a == b)
    if ta is float and tb is float:
        if a != a or b != b:
            return False
        if a == b:
            return True
        if exact or math.isinf(a) or math.isinf(b):
            return False
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    if ta is Fraction and tb is Fraction:
        if exact or a == b:
            return bool(a == b)
        return abs(a - b) <= max(
            Fraction(rel_tol) * max(abs(a), abs(b)), Fraction(abs_tol)
        )
    if _is_nan(a) or _is_nan(b):
        return False
    if _is_inf(a) or _is_inf(b):
        return _is_inf(a) and _is_inf(b) and (_is_pos_inf(a) == _is_pos_inf(b))
    a_u = _unwrap_scalar(a)
    b_u = _unwrap_scalar(b)
    if (isinstance(a_u, Decimal) and _dec_abs_exp(a_u) > _MAX_EXACT_DEC_EXP) or (
        isinstance(b_u, Decimal) and _dec_abs_exp(b_u) > _MAX_EXACT_DEC_EXP
    ):
        with _wide_dec_ctx():
            da = _to_wide_decimal(a_u)
            db = _to_wide_decimal(b_u)
            if exact or da == db:
                return da == db
            dtol = Decimal.from_float(rel_tol)
            datol = Decimal.from_float(abs_tol)
            return abs(da - db) <= max(dtol * max(abs(da), abs(db)), datol)
    fa = _to_fraction(a_u)
    fb = _to_fraction(b_u)
    if exact or fa == fb:
        return fa == fb
    return abs(fa - fb) <= max(
        Fraction(rel_tol) * max(abs(fa), abs(fb)), Fraction(abs_tol)
    )


def _expect_exc(
    case: GraphCase,
    label: str,
    expected: type[BaseException] | tuple[type[BaseException], ...],
    fn: Callable[[], Any],
) -> OracleDiscrepancy | None:
    try:
        out = fn()
    except expected:
        return None
    except Exception as exc:
        return _make_discrepancy(
            case,
            label,
            expected,
            f"wrong exception {type(exc).__name__}: {exc}",
        )
    return _make_discrepancy(case, label, expected, f"returned {_safe_str(out)}")


def _iter_edges(G: nx.Graph) -> list[tuple[Any, Any, Any, dict[str, Any]]]:
    if G.is_multigraph():
        return [(u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True)]
    return [(u, v, None, d) for u, v, d in G.edges(data=True)]


def _str_weight_arg(case: GraphCase) -> str | None:
    return case.weight_arg if isinstance(case.weight_arg, str) else None


def _dict_fp(
    mapping: Mapping[Any, Any],
    _seen: frozenset[int] = frozenset(),
) -> tuple[tuple[Any, Any], ...]:
    """Snapshot a mapping deterministically with huge-int and sNaN safety."""
    return tuple(
        (_scalar_fp(k, _seen), _scalar_fp(v, _seen))
        for k, v in sorted(
            mapping.items(),
            key=lambda kv: (type(kv[0]).__qualname__, _safe_str(kv[0])),
        )
    )


def _scalar_fp(v: Any, _seen: frozenset[int] = frozenset()) -> Any:
    """Hashable, NaN/sNaN/Decimal-trap-safe fingerprint token for any value."""
    if v is None:
        return ("None",)
    if isinstance(v, Decimal):
        return ("Decimal", v.as_tuple())
    if isinstance(v, Fraction):
        return ("Fraction", v.numerator, v.denominator)
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, int):
        return ("int", v.bit_length(), v)
    if isinstance(v, float):
        if math.isnan(v):
            return ("float", "nan")
        if v == 0.0:
            return ("float", 0.0, math.copysign(1.0, v))
        return ("float", v)
    if isinstance(v, np.generic):
        if v.dtype.kind == "f":
            fv = float(v)
            if math.isnan(fv):
                return (type(v).__name__, "nan")
            return (type(v).__name__, v.tobytes())
        if v.dtype.kind in ("i", "u", "b"):
            return (type(v).__name__, int(v))
        return (type(v).__name__, v.tobytes())
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            vid = id(v)
            if vid in _seen:
                return (type(v).__name__, "<cycle>", vid)
            next_seen = _seen | {vid}
            return (
                type(v).__name__,
                str(v.dtype),
                v.shape,
                tuple(_scalar_fp(x, next_seen) for x in v.flat),
            )
        return (type(v).__name__, str(v.dtype), v.shape, v.tobytes())
    if isinstance(v, (str, bytes)):
        return (type(v).__name__, v)
    if isinstance(v, bytearray):
        return (type(v).__name__, bytes(v))
    if isinstance(v, tuple):
        return (type(v).__name__, tuple(_scalar_fp(x, _seen) for x in v))
    if isinstance(v, list):
        vid = id(v)
        if vid in _seen:
            return (type(v).__name__, "<cycle>", vid)
        next_seen = _seen | {vid}
        return (type(v).__name__, tuple(_scalar_fp(x, next_seen) for x in v))
    if isinstance(v, set):
        vid = id(v)
        if vid in _seen:
            return (type(v).__name__, "<cycle>", vid)
        next_seen = _seen | {vid}
        return (
            type(v).__name__,
            len(v),
            frozenset(_scalar_fp(x, next_seen) for x in v),
        )
    if isinstance(v, frozenset):
        return (
            type(v).__name__,
            len(v),
            frozenset(_scalar_fp(x, _seen) for x in v),
        )
    if isinstance(v, dict):
        vid = id(v)
        if vid in _seen:
            return (type(v).__name__, "<cycle>", vid)
        next_seen = _seen | {vid}
        return (type(v).__name__, _dict_fp(v, next_seen))
    return (type(v).__name__, id(v))


def _graph_fingerprint(G: nx.Graph) -> Any:
    """Snapshot graph topology, attributes, and freeze state without mutation."""
    graph_fp = _dict_fp(G.graph, frozenset({id(G.graph)}))
    node_fp = tuple((u, _dict_fp(d, frozenset({id(d)}))) for u, d in G.nodes(data=True))
    edge_fp = tuple(
        (u, v, k, _dict_fp(d, frozenset({id(d)}))) for u, v, k, d in _iter_edges(G)
    )
    return (
        type(G).__name__,
        G.is_directed(),
        G.is_multigraph(),
        nx.is_frozen(G),
        graph_fp,
        node_fp,
        edge_fp,
    )


def _inspect_graph_metadata(
    G: nx.Graph,
    *,
    weight_regime: str,
    weight_arg: str | Callable[..., Any] | None,
    cap_regime: str,
    cap_arg: str | Callable[..., Any],
    view_mode: str,
    frozen: bool,
    node_kind: str,
    topology: str,
    extra_hints: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact metadata flags on the FINAL (possibly viewed) graph ``G``."""
    has_negative = False
    has_zero = False
    has_nonfinite = False
    has_nan = False
    has_snan = False
    has_inf = False
    has_neg_inf = False
    has_decimal = False
    has_huge_dec = False
    has_float = False
    has_fraction = False
    is_narrow_numpy = False
    has_none_decoy = False
    has_selfloops = False
    has_float_overflow_exact = False
    cap_has_decimal = False
    cap_has_float = False
    cap_has_huge_dec = False
    cap_has_nonfinite = False
    cap_has_nan = False
    cap_has_negative = False

    w_key = weight_arg if isinstance(weight_arg, str) else None
    c_key = cap_arg if isinstance(cap_arg, str) else None

    for u, v, _, d in _iter_edges(G):
        if u == v:
            has_selfloops = True
        if None in d:
            has_none_decoy = True
        if c_key is not None and c_key in d:
            c_val = d[c_key]
            if isinstance(c_val, Decimal):
                cap_has_decimal = True
                if c_val.is_nan():
                    cap_has_nonfinite = True
                    cap_has_nan = True
                elif c_val.is_infinite():
                    cap_has_nonfinite = True
                    if c_val.is_signed():
                        cap_has_negative = True
                else:
                    if _dec_abs_exp(c_val) > _MAX_EXACT_DEC_EXP:
                        cap_has_huge_dec = True
                    if c_val < 0:
                        cap_has_negative = True
            elif isinstance(c_val, (float, np.floating)):
                cap_has_float = True
                if _is_nan(c_val):
                    cap_has_nonfinite = True
                    cap_has_nan = True
                elif _is_inf(c_val):
                    cap_has_nonfinite = True
                    if _is_neg_inf(c_val):
                        cap_has_negative = True
                elif c_val < 0:
                    cap_has_negative = True
            elif c_val is not None and not _is_nan(c_val) and c_val < 0:
                cap_has_negative = True

        if w_key is None:
            continue
        w = d.get(w_key, 1)
        if isinstance(w, Decimal):
            has_decimal = True
            if w.is_snan():
                has_snan = True
                has_nan = True
                has_nonfinite = True
                continue
            if w.is_nan():
                has_nan = True
                has_nonfinite = True
                continue
            if w.is_infinite():
                has_inf = True
                has_nonfinite = True
                if w.is_signed():
                    has_negative = True
                    has_neg_inf = True
                continue
            if _dec_abs_exp(w) > _MAX_EXACT_DEC_EXP:
                has_huge_dec = True
            if w < 0:
                has_negative = True
            elif w == 0:
                has_zero = True
            if not math.isfinite(_scalar_to_float_saturated(w)):
                has_float_overflow_exact = True
            continue
        if isinstance(w, float):
            has_float = True
        elif isinstance(w, Fraction):
            has_fraction = True
        elif isinstance(
            w, (np.uint8, np.int8, np.int16, np.float16, np.float32, np.longdouble)
        ):
            is_narrow_numpy = True
            if isinstance(w, np.floating):
                has_float = True
        if _is_nan(w):
            has_nonfinite = True
            has_nan = True
            continue
        if _is_inf(w):
            has_nonfinite = True
            has_inf = True
            if _is_neg_inf(w):
                has_negative = True
                has_neg_inf = True
            continue
        if w < 0:
            has_negative = True
        elif w == 0:
            has_zero = True
        if not math.isfinite(_scalar_to_float_saturated(w)):
            has_float_overflow_exact = True

    meta: dict[str, Any] = {
        "weight_regime": weight_regime,
        "cap_regime": cap_regime,
        "cap_arg": cap_arg,
        "view_mode": view_mode,
        "frozen": frozen,
        "node_kind": node_kind,
        "topology": topology,
        "has_negative": has_negative,
        "has_zero": has_zero,
        "has_nonfinite": has_nonfinite,
        "has_nan": has_nan,
        "has_snan": has_snan,
        "has_inf": has_inf,
        "has_neg_inf": has_neg_inf,
        "has_decimal": has_decimal,
        "has_huge_dec": has_huge_dec,
        "has_float": has_float,
        "has_fraction": has_fraction,
        "has_float_overflow_exact": has_float_overflow_exact,
        "is_narrow_numpy": is_narrow_numpy,
        "has_none_decoy": has_none_decoy,
        "has_selfloops": has_selfloops,
        "cap_has_decimal": cap_has_decimal,
        "cap_has_float": cap_has_float,
        "cap_has_huge_dec": cap_has_huge_dec,
        "cap_has_nonfinite": cap_has_nonfinite,
        "cap_has_nan": cap_has_nan,
        "cap_has_negative": cap_has_negative,
    }
    if "top_nodes" in extra_hints:
        present_top = [u for u in extra_hints["top_nodes"] if u in G]
        if present_top and len(present_top) < len(G):
            meta["top_nodes"] = present_top
    return meta


# ---------------------------------------------------------------------------
# Generator: generate_hardened_flow_match_cycles_cases(seed=42, n_cases=100)
# ---------------------------------------------------------------------------


def _populate_topology(
    G: nx.Graph,
    nodes: list[Any],
    topology: str,
    rng: random.Random,
    *,
    view_mode: str,
) -> dict[str, Any]:
    """Populate edges on ``G`` across all 12 Suite #12 topologies."""
    n = len(nodes)
    hints: dict[str, Any] = {}
    G.add_nodes_from(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    def _emit(u: Any, v: Any, min_reps: int = 1, max_reps: int = 3) -> None:
        reps = rng.randint(min_reps, max_reps) if is_multi else 1
        for _ in range(reps):
            G.add_edge(u, v)

    if n == 0 or topology in ("empty", "singleton"):
        return hints

    if topology == "singleton_loop":
        _emit(nodes[0], nodes[0], 2 if is_multi else 1, 3)
        return hints

    if topology == "two_node_edge":
        if n >= 2:
            _emit(nodes[0], nodes[1], 2 if is_multi else 1, 3)
            if is_dir and rng.random() < 0.70:
                _emit(nodes[1], nodes[0], 1, 2)
            if rng.random() < 0.45:
                G.add_edge(nodes[0], nodes[0])
        return hints

    if topology == "tournament":
        # Simple directed tournament; if edge-filtered view, add tagged decoys.
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.5:
                    G.add_edge(nodes[i], nodes[j])
                else:
                    G.add_edge(nodes[j], nodes[i])
        if view_mode in ("edge_subgraph", "subgraph_view") and n >= 3:
            # Add reverse decoy + self-loop removed by view so view is a tournament!
            if G.has_edge(nodes[0], nodes[1]):
                G.add_edge(nodes[1], nodes[0], _drop=True)
            else:
                G.add_edge(nodes[0], nodes[1], _drop=True)
            G.add_edge(nodes[0], nodes[0], _drop=True)
            hints["filter_tagged_only"] = True
        return hints

    if topology == "dag":
        p = rng.uniform(0.45, 0.80)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < p:
                    _emit(nodes[i], nodes[j], 1, 2)
        if n >= 2 and G.number_of_edges() == 0:
            G.add_edge(nodes[0], nodes[1])
        if view_mode in ("edge_subgraph", "subgraph_view") and n >= 3:
            G.add_edge(nodes[-1], nodes[0], _drop=True)
            G.add_edge(nodes[0], nodes[0], _drop=True)
            hints["filter_tagged_only"] = True
        return hints

    if topology == "bipartite":
        left_n = max(1, n // 2) if n >= 2 else n
        top = nodes[:left_n]
        bottom = nodes[left_n:]
        hints["top_nodes"] = list(top)
        if bottom:
            for idx_u, u in enumerate(top):
                _emit(u, bottom[idx_u % len(bottom)], 1, 2)
            for idx_v, v in enumerate(bottom):
                if not G.has_edge(top[idx_v % len(top)], v):
                    _emit(top[idx_v % len(top)], v, 1, 2)
            p = rng.uniform(0.40, 0.85)
            for u in top:
                for v in bottom:
                    if not G.has_edge(u, v) and rng.random() < p:
                        _emit(u, v, 1, 2)
                    if is_dir and rng.random() < 0.35:
                        _emit(v, u, 1, 2)
            if view_mode in ("edge_subgraph", "subgraph_view") and len(top) >= 2:
                G.add_edge(top[0], top[1], _drop=True)
                hints["filter_tagged_only"] = True
        return hints

    if topology == "complete":
        for i in range(n):
            j_start = 0 if is_dir else i + 1
            for j in range(j_start, n):
                if i == j:
                    continue
                _emit(nodes[i], nodes[j], 1, 2)
        if rng.random() < 0.40:
            G.add_edge(nodes[0], nodes[0])
        return hints

    if topology == "disconnected":
        if n >= 4:
            split = rng.randint(2, n - 2)
            groups = [nodes[:split], nodes[split : n - 1], [nodes[n - 1]]]
        elif n == 3:
            groups = [nodes[:2], [nodes[2]]]
        else:
            groups = [[u] for u in nodes]
        for grp in groups:
            if len(grp) <= 1:
                continue
            for k in range(len(grp) - 1):
                _emit(grp[k], grp[k + 1], 1, 2)
            for i in range(len(grp)):
                j_start = 0 if is_dir else i + 1
                for j in range(j_start, len(grp)):
                    if i == j:
                        continue
                    if rng.random() < 0.50:
                        _emit(grp[i], grp[j], 1, 2)
        if rng.random() < 0.50:
            G.add_edge(nodes[0], nodes[0])
        return hints

    if topology == "combo_brutal":
        if n >= 5:
            split = rng.randint(2, n - 3)
            groups = [nodes[:split], nodes[split : n - 1], [nodes[n - 1]]]
        elif n == 4:
            groups = [nodes[:2], nodes[2:]]
        elif n == 3:
            groups = [nodes[:2], [nodes[2]]]
        else:
            groups = [nodes]
        for grp in groups:
            if len(grp) <= 1:
                continue
            for k in range(len(grp) - 1):
                _emit(grp[k], grp[k + 1], 2 if (is_multi and k == 0) else 1, 3)
                if is_dir and rng.random() < 0.55:
                    _emit(grp[k + 1], grp[k], 1, 2)
            for i in range(len(grp)):
                j_start = 0 if is_dir else i + 1
                for j in range(j_start, len(grp)):
                    if i == j or j == i + 1:
                        continue
                    if rng.random() < 0.55:
                        _emit(grp[i], grp[j], 1, 2)
        _emit(groups[0][0], groups[0][0], 1, 2)
        if len(groups[-1]) == 1:
            _emit(groups[-1][0], groups[-1][0], 1, 2)
        return hints

    if topology == "dense_er":
        p = rng.uniform(0.65, 0.92)
        for i in range(n):
            j_start = 0 if is_dir else i + 1
            for j in range(j_start, n):
                if i == j:
                    continue
                if rng.random() < p:
                    _emit(nodes[i], nodes[j], 1, 2)
        if n >= 2 and G.number_of_edges() == 0:
            _emit(nodes[0], nodes[1], 1, 2)
        if rng.random() < 0.35:
            _emit(nodes[0], nodes[0], 1, 2)
        return hints

    if topology == "sparse_er":
        p = rng.uniform(0.32, 0.58)
        for i in range(n):
            j_start = 0 if is_dir else i + 1
            for j in range(j_start, n):
                if i == j:
                    continue
                if rng.random() < p:
                    _emit(nodes[i], nodes[j], 1, 2)
        if rng.random() < 0.35:
            _emit(rng.choice(nodes), nodes[0], 1, 2)
        return hints

    msg = f"Unknown Suite #12 topology: {topology}"
    raise ValueError(msg)


def _assign_weights_and_caps(
    G: nx.Graph,
    regime: str,
    rng: random.Random,
    *,
    case_index: int,
    hints: dict[str, Any],
) -> tuple[
    str | Callable[..., Any] | None,
    bool,
    bool,
    str,
    str | Callable[..., Any],
]:
    """Assign edge weights and flow capacities across all 19 Suite #12 regimes.

    Returns ``(weight_arg, weight_is_callable_hiding, exact_weights, cap_regime, cap_arg)``.
    """
    edges = _iter_edges(G)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    cap_regime = regime
    cap_arg: str | Callable[..., Any] = "capacity"

    # Default positive integer capacities unless overridden by specialized regime.
    for _, _, _, d in edges:
        d["capacity"] = rng.randint(1, 9)

    if regime == "unweighted_none_decoy":
        for _, _, _, d in edges:
            d_any: dict[Any, Any] = d
            d_any[None] = 99
        return None, False, True, "pos_int", "capacity"

    if regime == "pos_int":
        for _, _, _, d in edges:
            d["weight"] = rng.randint(1, 9)
            d["capacity"] = rng.randint(1, 10)
        return "weight", False, True, "pos_int", "capacity"

    if regime == "zero_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = 0 if rng.random() < 0.35 else rng.randint(1, 7)
            d["capacity"] = 0 if rng.random() < 0.25 else rng.randint(1, 8)
        if nonloops and all(d["weight"] != 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = 0
        if nonloops and all(d["weight"] == 0 for _, _, _, d in nonloops):
            nonloops[-1][3]["weight"] = rng.randint(1, 5)
        return "weight", False, True, "zero_and_pos", "capacity"

    if regime == "neg_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = (
                -rng.randint(1, 6) if rng.random() < 0.45 else rng.randint(1, 6)
            )
            d["capacity"] = rng.randint(1, 9)
        if nonloops and all(d["weight"] >= 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = -rng.randint(1, 5)
        return "weight", False, True, "pos_int", "capacity"

    if regime == "parallel_cancelling":
        if is_multi:
            bundles: dict[Any, list[dict[str, Any]]] = {}
            for u, v, _, d in edges:
                if u == v:
                    d["weight"] = rng.choice((-3, 0, 3))
                    continue
                bkey: Any = (u, v) if is_dir else frozenset((u, v))
                bundles.setdefault(bkey, []).append(d)
            made_cancel = False
            for dlist in bundles.values():
                if len(dlist) >= 2 and (not made_cancel or rng.random() < 0.50):
                    w0 = rng.randint(1, 6)
                    dlist[0]["weight"] = w0
                    dlist[1]["weight"] = -w0
                    for d_rest in dlist[2:]:
                        d_rest["weight"] = 0
                    made_cancel = True
                else:
                    for d_item in dlist:
                        d_item["weight"] = rng.randint(1, 6)
        else:
            for _, _, _, d in edges:
                d["weight"] = rng.randint(-5, 5)
        return "weight", False, True, "pos_int", "capacity"

    if regime == "inf_nan_extreme":
        pool_inf = (float("inf"), float("-inf"), float("nan"), 1.5, -2.0, 0.0)
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = rng.choice(pool_inf)
            if idx_e % 4 == 0:
                d["capacity"] = float("inf")
            else:
                d["capacity"] = rng.choice((0.0, 1.5, 2.5, 4.0))
        if edges and not any(
            not _is_finite(d.get("weight", 1)) for _, _, _, d in edges
        ):
            edges[0][3]["weight"] = float("nan")
        return "weight", False, False, "inf_pos", "capacity"

    if regime == "snan_detour":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = rng.choice((1, 2, 3, 5))
            d["capacity"] = rng.randint(1, 6)
        if nonloops:
            nonloops[0][3]["weight"] = (
                Decimal("sNaN") if case_index % 2 == 0 else float("nan")
            )
            if len(nonloops) >= 2 and case_index % 3 == 0:
                nonloops[1][3]["weight"] = float("nan")
        return "weight", False, False, "pos_int", "capacity"

    if regime == "extreme_1e308":
        pool_308 = (1e308, 5e307, 1e-308, 2.5e307)
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = 1e308 if idx_e == 0 else rng.choice(pool_308)
            d["capacity"] = 1e308 if idx_e % 2 == 0 else 5e307
        return "weight", False, False, "extreme_1e308", "capacity"

    if regime == "absorption_1e16":
        pool_abs = (1e16, 1.0, 2.0, 50.0) if case_index % 2 == 0 else (1e18, 1, 2, 50)
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = pool_abs[0] if idx_e < 2 else rng.choice(pool_abs)
            d["capacity"] = rng.choice((1e16, 1.0, 2.0, 4.0))
        return "weight", False, False, "absorption_1e16", "capacity"

    if regime == "decimal_only":
        dec_pool = (
            Decimal("0.5"),
            Decimal("1.25"),
            Decimal("2.5"),
            Decimal("3"),
            Decimal("4.25"),
        )
        cap_dec_pool = (
            (Decimal("1"), Decimal("2"), Decimal("4"), Decimal("5"))
            if is_dir
            else (Decimal("1"), Decimal("2.5"), Decimal("4"), Decimal("5.5"))
        )
        for _, _, _, d in edges:
            d["weight"] = rng.choice(dec_pool)
            d["capacity"] = rng.choice(cap_dec_pool)
        return "weight", False, True, "decimal_only", "capacity"

    if regime == "decimal_extreme_5000":
        dec_huge_pool = (
            Decimal("1e5000"),
            Decimal("2e5000"),
            Decimal("1"),
            Decimal("2"),
            Decimal("50"),
        )
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = Decimal("1e5000") if idx_e < 2 else rng.choice(dec_huge_pool)
            d["capacity"] = rng.choice((Decimal("1"), Decimal("2"), Decimal("5")))
        return "weight", False, True, "decimal_only", "capacity"

    if regime == "decimal_fraction_mix":
        df_pool: tuple[Any, ...] = (
            Decimal("1.5"),
            Decimal("2.5"),
            Fraction(1, 3),
            Fraction(1, 6),
            Fraction(3, 4),
        )
        for idx_e, (_, _, _, d) in enumerate(edges):
            if idx_e == 0:
                d["weight"] = Decimal("1.5")
            elif idx_e == 1:
                d["weight"] = Fraction(1, 3)
            else:
                d["weight"] = rng.choice(df_pool)
            d["capacity"] = rng.choice((Fraction(1, 2), Fraction(3, 2), Fraction(5, 3)))
        return "weight", False, True, "fraction", "capacity"

    if regime == "fraction":
        frac_pool = (
            Fraction(1, 2),
            Fraction(2, 3),
            Fraction(3, 4),
            Fraction(5, 2),
            Fraction(7, 4),
        )
        for _, _, _, d in edges:
            d["weight"] = rng.choice(frac_pool)
            d["capacity"] = rng.choice(frac_pool)
        return "weight", False, True, "fraction", "capacity"

    if regime == "huge_exact_float_mix":
        big_val: Any = Fraction(10**400, 1) if case_index % 2 == 0 else 10**400
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = big_val if idx_e % 2 == 0 else rng.choice((0.25, 1.0, 2.0))
            d["capacity"] = rng.randint(1, 8)
        return "weight", False, False, "pos_int", "capacity"

    if regime == "narrow_numpy_u8":
        for _, _, _, d in edges:
            d["weight"] = np.uint8(rng.randint(180, 250))
            d["capacity"] = np.uint8(rng.randint(150, 240))
        return "weight", False, True, "narrow_numpy_u8", "capacity"

    if regime == "narrow_numpy_i8":
        for idx_e, (_, _, _, d) in enumerate(edges):
            if idx_e % 3 == 0:
                d["weight"] = np.int8(-rng.randint(70, 115))
            else:
                d["weight"] = np.int8(rng.randint(70, 115))
            d["capacity"] = np.int8(rng.randint(40, 120))
        return "weight", False, True, "narrow_numpy_i8", "capacity"

    if regime == "narrow_numpy_f16":
        f16_pool = (
            np.float16(0.5),
            np.float16(1.25),
            np.float16(2.5),
            np.float16(3.5),
            np.float16(4.0),
        )
        for _, _, _, d in edges:
            d["weight"] = rng.choice(f16_pool)
            d["capacity"] = rng.choice(f16_pool)
        return "weight", False, True, "narrow_numpy_f16", "capacity"

    if regime == "narrow_numpy_f32_ld":
        f32_pool = (
            np.float32(0.5),
            np.float32(1.25),
            np.float32(2.5),
            np.float32(4.0),
        )
        ld_pool = (
            np.longdouble(1e308),
            np.longdouble(5e307),
            np.longdouble(2.5e307),
        )
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = rng.choice(f32_pool)
            d["capacity"] = np.longdouble(1e308) if idx_e == 0 else rng.choice(ld_pool)
        return "weight", False, False, "longdouble_1e308", "capacity"

    if regime == "callable_hiding":
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = rng.randint(1, 8)
            d["capacity"] = rng.randint(1, 8)
            if idx_e % 3 == 1 or rng.random() < 0.25:
                d["hidden"] = True
        if edges and all(d.get("hidden", False) for _, _, _, d in edges):
            edges[0][3].pop("hidden", None)
        wf = make_callable_weight(
            is_multi,
            is_directed=is_dir,
            allow_none=True,
            attr="weight",
            default=1,
            scale=1.0,
            offset=0.0,
        )
        cf = make_callable_weight(
            is_multi,
            is_directed=is_dir,
            allow_none=True,
            attr="capacity",
            default=1,
            scale=1.0,
            offset=0.0,
        )
        return wf, True, True, "callable_hiding", cf

    msg = f"Unknown Suite #12 weight regime: {regime}"
    raise ValueError(msg)


def _apply_view_mode(
    G: nx.Graph,
    view_mode: str,
    frozen: bool,
    rng: random.Random,
    hints: dict[str, Any],
) -> nx.Graph:
    """Wrap ``G`` in one of 5 view modes + optional ``nx.freeze``."""
    H: nx.Graph = G
    is_multi = G.is_multigraph()
    all_edges = _iter_edges(G)
    has_drop_tag = any(d.get("_drop", False) for _, _, _, d in all_edges)

    if view_mode == "node_subgraph" and len(G) >= 3:
        nodes_list = list(G.nodes())
        H = G.subgraph(nodes_list[:-1])
    elif view_mode == "edge_subgraph" and all_edges:
        if hints.get("filter_tagged_only") or has_drop_tag:
            kept = [
                (u, v, k) if is_multi else (u, v)
                for u, v, k, d in all_edges
                if not d.get("_drop", False)
            ]
        else:
            drop_count = max(1, int(len(all_edges) * rng.uniform(0.20, 0.35)))
            if drop_count >= len(all_edges):
                drop_count = max(0, len(all_edges) - 1)
            indices = list(range(len(all_edges)))
            rng.shuffle(indices)
            drop_idx = set(indices[:drop_count])
            kept = [
                (u, v, k) if is_multi else (u, v)
                for idx_e, (u, v, k, _) in enumerate(all_edges)
                if idx_e not in drop_idx
            ]
        if kept:
            H = nx.edge_subgraph(G, kept)
    elif view_mode == "restricted_view" and len(G) >= 2:
        nodes_list = list(G.nodes())
        hide_nodes = [nodes_list[-1]] if len(nodes_list) >= 4 else []
        hide_edges: list[Any] = []
        if all_edges:
            drop_n = max(1, len(all_edges) // 4)
            sample = rng.sample(all_edges, k=min(drop_n, max(1, len(all_edges) - 1)))
            hide_edges = [(u, v, k) if is_multi else (u, v) for u, v, k, _ in sample]
        H = nx.restricted_view(G, hide_nodes, hide_edges)
    elif view_mode == "subgraph_view" and all_edges:
        dropped_keys: set[Any] = set()
        if hints.get("filter_tagged_only") or has_drop_tag:
            to_drop = [(u, v, k) for u, v, k, d in all_edges if d.get("_drop", False)]
        else:
            drop_n = max(1, len(all_edges) // 4)
            to_drop = [
                (u, v, k)
                for u, v, k, _ in rng.sample(
                    all_edges, k=min(drop_n, max(1, len(all_edges) - 1))
                )
            ]
        for u, v, k in to_drop:
            if is_multi:
                dropped_keys.add((u, v, k))
                if not G.is_directed():
                    dropped_keys.add((v, u, k))
            else:
                dropped_keys.add((u, v))
                if not G.is_directed():
                    dropped_keys.add((v, u))
        if is_multi:

            def _filter_m(u: Any, v: Any, k: Any) -> bool:
                return (u, v, k) not in dropped_keys

            H = nx.subgraph_view(G, filter_edge=_filter_m)
        else:

            def _filter_s(u: Any, v: Any) -> bool:
                return (u, v) not in dropped_keys

            H = nx.subgraph_view(G, filter_edge=_filter_s)

    for _, _, _, d in all_edges:
        d.pop("_drop", None)

    if frozen:
        H = nx.freeze(H)
    return H


def _assign_balanced_demands(
    G_raw: nx.Graph,
    G_view: nx.Graph,
    regime: str,
    rng: random.Random,
) -> None:
    """Assign zero-sum node demands on nodes surviving in ``G_view`` before freeze."""
    for u in G_raw.nodes():
        G_raw.nodes[u]["demand"] = 0
    vis = list(G_view.nodes())
    if len(vis) < 2:
        return
    amt = rng.randint(1, 3)
    if regime in ("decimal_only", "decimal_extreme_5000"):
        G_raw.nodes[vis[0]]["demand"] = Decimal(-amt)
        G_raw.nodes[vis[-1]]["demand"] = Decimal(amt)
    elif regime == "fraction":
        G_raw.nodes[vis[0]]["demand"] = Fraction(-amt, 2)
        G_raw.nodes[vis[-1]]["demand"] = Fraction(amt, 2)
    else:
        G_raw.nodes[vis[0]]["demand"] = -amt
        G_raw.nodes[vis[-1]]["demand"] = amt


def generate_hardened_flow_match_cycles_cases(
    seed: int = 42,
    n_cases: int = 100,
) -> list[GraphCase]:
    """Generate ``n_cases`` deterministic hardened cases for Suite #12 (``n <= 6``)."""
    rng = random.Random(seed + 120_000)
    cases: list[GraphCase] = []

    # 24 curated presets pinning all 12 topologies, all 19 weight/cap regimes,
    # all 4 graph classes, all 4 node kinds, all 5 view modes, freeze=True,
    # and all 9 prerequisite bug / hardened regression targets.
    curated: list[tuple[str, str, str, str, int, str, bool]] = [
        ("Graph", "empty", "int", "unweighted_none_decoy", 0, "none", False),
        ("DiGraph", "singleton", "opaque", "pos_int", 1, "none", False),
        ("MultiGraph", "singleton_loop", "mixed", "narrow_numpy_u8", 1, "none", True),
        ("DiGraph", "two_node_edge", "int", "pos_int", 2, "none", False),
        ("DiGraph", "tournament", "opaque", "pos_int", 5, "subgraph_view", False),
        ("Graph", "complete", "int", "decimal_fraction_mix", 4, "none", False),
        ("Graph", "complete", "str", "absorption_1e16", 4, "none", False),
        ("Graph", "dense_er", "opaque", "extreme_1e308", 5, "none", False),
        ("Graph", "complete", "mixed", "decimal_extreme_5000", 4, "none", True),
        ("DiGraph", "tournament", "str", "decimal_only", 6, "none", False),
        (
            "MultiDiGraph",
            "dense_er",
            "opaque",
            "decimal_only",
            5,
            "subgraph_view",
            False,
        ),
        ("DiGraph", "dense_er", "int", "narrow_numpy_f32_ld", 5, "none", False),
        ("Graph", "bipartite", "str", "fraction", 6, "subgraph_view", True),
        ("MultiDiGraph", "bipartite", "opaque", "pos_int", 6, "edge_subgraph", False),
        ("DiGraph", "dense_er", "mixed", "snan_detour", 4, "none", False),
        (
            "MultiDiGraph",
            "combo_brutal",
            "int",
            "inf_nan_extreme",
            5,
            "restricted_view",
            False,
        ),
        ("Graph", "dense_er", "str", "huge_exact_float_mix", 5, "none", False),
        ("MultiGraph", "combo_brutal", "opaque", "callable_hiding", 6, "none", False),
        ("DiGraph", "dag", "mixed", "callable_hiding", 5, "edge_subgraph", False),
        ("MultiDiGraph", "combo_brutal", "str", "parallel_cancelling", 5, "none", True),
        ("Graph", "disconnected", "opaque", "zero_and_pos", 5, "node_subgraph", False),
        ("DiGraph", "sparse_er", "int", "neg_and_pos", 5, "restricted_view", False),
        ("MultiGraph", "complete", "mixed", "narrow_numpy_i8", 4, "none", False),
        ("Graph", "dense_er", "opaque", "narrow_numpy_f16", 5, "subgraph_view", True),
    ]

    # ~55% multigraphs (11/20), ~55% directed (11/20).
    weighted_gtypes = (
        ("Graph",) * 4 + ("DiGraph",) * 5 + ("MultiGraph",) * 5 + ("MultiDiGraph",) * 6
    )
    all_topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "two_node_edge",
        "disconnected",
        "combo_brutal",
        "dag",
        "bipartite",
        "tournament",
        "complete",
        "sparse_er",
        "dense_er",
    )
    all_regimes = (
        "unweighted_none_decoy",
        "pos_int",
        "zero_and_pos",
        "neg_and_pos",
        "parallel_cancelling",
        "inf_nan_extreme",
        "snan_detour",
        "extreme_1e308",
        "absorption_1e16",
        "decimal_only",
        "decimal_extreme_5000",
        "decimal_fraction_mix",
        "fraction",
        "huge_exact_float_mix",
        "narrow_numpy_u8",
        "narrow_numpy_i8",
        "narrow_numpy_f16",
        "narrow_numpy_f32_ld",
        "callable_hiding",
    )
    view_modes = (
        "none",
        "none",
        "node_subgraph",
        "edge_subgraph",
        "restricted_view",
        "subgraph_view",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n, view_mode, frozen = curated[idx]
        else:
            gtype = rng.choice(weighted_gtypes)
            topo = rng.choice(all_topos)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(all_regimes)
            view_mode = rng.choice(view_modes)
            frozen = rng.random() < 0.20

            if topo == "tournament":
                gtype = "DiGraph"
                if view_mode in ("node_subgraph", "restricted_view"):
                    view_mode = "subgraph_view"
            if topo == "dag" and gtype in ("Graph", "MultiGraph"):
                gtype = "DiGraph" if gtype == "Graph" else "MultiDiGraph"
            if regime == "parallel_cancelling" and gtype in ("Graph", "DiGraph"):
                gtype = "MultiGraph" if gtype == "Graph" else "MultiDiGraph"

            if topo == "empty":
                n = 0
                view_mode = "none"
            elif topo in ("singleton", "singleton_loop"):
                n = 1
                view_mode = "none"
            elif topo == "two_node_edge":
                n = 2
                if view_mode == "node_subgraph":
                    view_mode = "none"
            elif topo == "combo_brutal":
                n = rng.randint(4, 6)
            elif topo == "complete":
                n = rng.randint(3, 5)
            else:
                n = rng.randint(3, 6)

        G_raw: nx.Graph = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        hints = _populate_topology(G_raw, nodes, topo, rng, view_mode=view_mode)
        w_arg, is_hide, exact, cap_regime, cap_arg = _assign_weights_and_caps(
            G_raw, regime, rng, case_index=idx, hints=hints
        )
        # Apply view before freeze so balanced demands match visible nodes.
        G_view = _apply_view_mode(G_raw, view_mode, False, rng, hints)
        _assign_balanced_demands(G_raw, G_view, regime, rng)
        G_final = nx.freeze(G_view) if frozen else G_view

        meta = _inspect_graph_metadata(
            G_final,
            weight_regime=regime,
            weight_arg=w_arg,
            cap_regime=cap_regime,
            cap_arg=cap_arg,
            view_mode=view_mode,
            frozen=frozen,
            node_kind=nkind,
            topology=topo,
            extra_hints=hints,
        )
        cases.append(
            GraphCase(
                suite=_SUITE_NAME,
                seed=seed,
                case_index=idx,
                graph=G_final,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg=w_arg,
                weight_is_callable_hiding=is_hide,
                exact_weights=exact,
                extra=meta,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Group 1: Connectivity & Cuts
# ---------------------------------------------------------------------------


def _exact_local_edge_conn(
    G: nx.Graph, nodes: list[Any], s_idx: int, t_idx: int
) -> int:
    """Exact 2^(n-2) brute-force minimum s-t edge-cut size on simple graph ``G``."""
    n = len(nodes)
    is_dir = G.is_directed()
    adj_bits = [0] * n
    idx_map = {u: i for i, u in enumerate(nodes)}
    for u in nodes:
        iu = idx_map[u]
        mask = 0
        for v in G[u]:
            if v != u:
                mask |= 1 << idx_map[v]
        adj_bits[iu] = mask

    other = [i for i in range(n) if i != s_idx and i != t_idx]
    best = n * n
    for sub in range(1 << len(other)):
        s_mask = 1 << s_idx
        for bit_i, node_i in enumerate(other):
            if sub & (1 << bit_i):
                s_mask |= 1 << node_i
        t_mask = ((1 << n) - 1) ^ s_mask
        cut_cnt = 0
        for i in range(n):
            if s_mask & (1 << i):
                cut_cnt += (adj_bits[i] & t_mask).bit_count()
        if not is_dir:
            # Each undirected crossing edge counted once from S to T.
            pass
        if cut_cnt < best:
            best = cut_cnt
    return best


def _exact_global_edge_conn(G: nx.Graph, nodes: list[Any]) -> int:
    """Exact 2^(n-1)-1 (undir) or 2^n-2 (dir) brute-force global edge connectivity."""
    n = len(nodes)
    if n <= 1:
        return 0
    is_dir = G.is_directed()
    idx_map = {u: i for i, u in enumerate(nodes)}
    adj_bits = [0] * n
    for u in nodes:
        iu = idx_map[u]
        mask = 0
        for v in G[u]:
            if v != u:
                mask |= 1 << idx_map[v]
        adj_bits[iu] = mask

    full = (1 << n) - 1
    best = n * n
    start_mask = 1
    end_mask = full if is_dir else (1 << (n - 1))
    for s_mask in range(start_mask, end_mask):
        t_mask = full ^ s_mask
        cut_cnt = 0
        for i in range(n):
            if s_mask & (1 << i):
                cut_cnt += (adj_bits[i] & t_mask).bit_count()
        if cut_cnt < best:
            best = cut_cnt
    return best


def _exact_k_edge_components(
    G: nx.Graph, nodes: list[Any], k: int
) -> set[frozenset[Any]]:
    """Exact k-edge-connected components via all-pairs 2^(n-2) local min-cut."""
    n = len(nodes)
    if n == 0:
        return set()
    is_dir = G.is_directed()
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            lam = _exact_local_edge_conn(G, nodes, i, j)
            if is_dir and lam >= k:
                lam = min(lam, _exact_local_edge_conn(G, nodes, j, i))
            if lam >= k:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj

    groups: dict[int, set[Any]] = {}
    for i, u in enumerate(nodes):
        groups.setdefault(_find(i), set()).add(u)
    return {frozenset(g) for g in groups.values()}


def _exact_k_edge_subgraphs(
    G: nx.Graph, nodes: list[Any], k: int
) -> set[frozenset[Any]]:
    """Exact maximal k-edge-connected induced subgraphs via 2^n bitmask oracle."""
    n = len(nodes)
    if n == 0:
        return set()
    is_dir = G.is_directed()
    idx_map = {u: i for i, u in enumerate(nodes)}
    adj_bits = [0] * n
    for u in nodes:
        iu = idx_map[u]
        m = 0
        for v in G[u]:
            if v != u:
                m |= 1 << idx_map[v]
        adj_bits[iu] = m

    k_conn_masks: list[int] = []
    for mask in range(1, 1 << n):
        if mask & (mask - 1) == 0:
            k_conn_masks.append(mask)
            continue
        bits = [i for i in range(n) if mask & (1 << i)]
        m_cnt = len(bits)
        # Check induced global edge connectivity >= k over all non-trivial subsets.
        ok = True
        lim = (1 << m_cnt) - 1 if is_dir else (1 << (m_cnt - 1))
        for sub in range(1, lim):
            s_mask = 0
            for bi, node_i in enumerate(bits):
                if sub & (1 << bi):
                    s_mask |= 1 << node_i
            t_mask = mask ^ s_mask
            cut = 0
            for node_i in bits:
                if s_mask & (1 << node_i):
                    cut += (adj_bits[node_i] & t_mask).bit_count()
                    if cut >= k:
                        break
            if cut < k:
                ok = False
                break
        if ok:
            k_conn_masks.append(mask)

    maximal: list[int] = []
    for m in k_conn_masks:
        if not any(m != other and (m & other) == m for other in k_conn_masks):
            maximal.append(m)
    return {frozenset(nodes[i] for i in range(n) if m & (1 << i)) for m in maximal}


def _exact_component_mst_weight(
    G: nx.Graph,
    avail: list[tuple[Any, Any, dict[str, Any]]],
    weight_key: str,
) -> Fraction:
    """Exact Kruskal MST weight over connected components of ``G``."""
    comp_id: dict[Any, int] = {}
    for cid, comp in enumerate(nx.connected_components(G)):
        for u in comp:
            comp_id[u] = cid
    parent = list(range(len(set(comp_id.values()))))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    weighted_edges = sorted(
        ((_to_fraction(d[weight_key]), u, v) for u, v, d in avail),
        key=lambda item: item[0],
    )
    total = Fraction(0)
    for w, u, v in weighted_edges:
        ru, rv = _find(comp_id[u]), _find(comp_id[v])
        if ru != rv:
            parent[ru] = rv
            total += w
    return total


def _exact_stoer_wagner_cut(
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    use_wide_dec: bool,
) -> tuple[int, Any]:
    """Exact 2^(n-1)-1 brute-force min-cut as ``(inf_count, exact_sum)``."""
    n = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    edge_items: list[tuple[int, int, int, Any]] = []
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        raw = 1 if w_key is None else d.get(w_key, 1)
        if _is_pos_inf(raw):
            edge_items.append((idx_map[u], idx_map[v], 1, 0))
        elif use_wide_dec:
            with _wide_dec_ctx():
                edge_items.append((idx_map[u], idx_map[v], 0, _to_wide_decimal(raw)))
        else:
            edge_items.append((idx_map[u], idx_map[v], 0, _to_fraction(raw)))

    best: tuple[int, Any] | None = None
    # Fix node 0 in S -> iterate over subsets of {1..n-1} excluding full set.
    full = (1 << n) - 1
    for sub in range(1 << (n - 1)):
        s_mask = 1 | (sub << 1)
        if s_mask == full:
            continue
        inf_cnt = 0
        if use_wide_dec:
            with _wide_dec_ctx():
                fin_sum: Any = Decimal(0)
                for iu, iv, is_inf_e, val in edge_items:
                    in_u = bool(s_mask & (1 << iu))
                    in_v = bool(s_mask & (1 << iv))
                    if in_u != in_v:
                        if is_inf_e:
                            inf_cnt += 1
                        else:
                            fin_sum += val
        else:
            fin_sum = Fraction(0)
            for iu, iv, is_inf_e, val in edge_items:
                in_u = bool(s_mask & (1 << iu))
                in_v = bool(s_mask & (1 << iv))
                if in_u != in_v:
                    if is_inf_e:
                        inf_cnt += 1
                    else:
                        fin_sum += val
        cand = (inf_cnt, fin_sum)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def _eval_stoer_wagner_partition(
    G: nx.Graph,
    p1: list[Any],
    p2: list[Any],
    w_key: str | None,
    use_wide_dec: bool,
) -> tuple[int, Any]:
    s1 = set(p1)
    inf_cnt = 0
    if use_wide_dec:
        with _wide_dec_ctx():
            fin_sum: Any = Decimal(0)
            for u, v, d in G.edges(data=True):
                if u == v:
                    continue
                if (u in s1) != (v in s1):
                    raw = 1 if w_key is None else d.get(w_key, 1)
                    if _is_pos_inf(raw):
                        inf_cnt += 1
                    else:
                        fin_sum += _to_wide_decimal(raw)
        return inf_cnt, fin_sum
    fin_sum = Fraction(0)
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        if (u in s1) != (v in s1):
            raw = 1 if w_key is None else d.get(w_key, 1)
            if _is_pos_inf(raw):
                inf_cnt += 1
            else:
                fin_sum += _to_fraction(raw)
    return inf_cnt, fin_sum


def _check_stoer_wagner_graph(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    *,
    label_prefix: str,
    use_trap: bool,
    use_wide_dec: bool,
    expect_exact_val: bool,
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    exp_inf, exp_sum = _exact_stoer_wagner_cut(G, nodes, w_key, use_wide_dec)
    for h_name, heap_cls in (("binary", BinaryHeap), ("pairing", PairingHeap)):
        with _float_op_trap(use_trap):
            cut_val, (p1, p2) = nx.stoer_wagner(G, weight=w_key, heap=heap_cls)
        s1, s2 = set(p1), set(p2)
        if (
            not p1
            or not p2
            or len(p1) + len(p2) != n
            or len(s1) != len(p1)
            or len(s2) != len(p2)
            or (s1 & s2)
            or (s1 | s2) != set(nodes)
        ):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_{h_name}_partition",
                    "valid non-empty bipartition",
                    (p1, p2),
                )
            )
            continue
        got_inf, got_sum = _eval_stoer_wagner_partition(G, p1, p2, w_key, use_wide_dec)
        if (got_inf, got_sum) != (exp_inf, exp_sum):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_{h_name}_cut_opt",
                    (exp_inf, exp_sum),
                    (got_inf, got_sum),
                )
            )
        if exp_inf > 0:
            if not _is_pos_inf(cut_val):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{label_prefix}_{h_name}_inf_val",
                        "+inf",
                        cut_val,
                    )
                )
        elif isinstance(cut_val, float) and not expect_exact_val:
            exp_flt = _scalar_to_float_saturated(exp_sum)
            if cut_val != exp_flt:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{label_prefix}_{h_name}_float_val",
                        exp_flt,
                        cut_val,
                    )
                )
        elif not _num_close(cut_val, exp_sum, exact=True):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_{h_name}_val",
                    exp_sum,
                    cut_val,
                )
            )
    return diffs


def _check_connectivity_cuts(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    """Group 1: k_edge_components/subgraphs/AuxGraph, k_edge_augmentation, stoer_wagner."""
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    # 1A. k_edge_components, k_edge_subgraphs, EdgeComponentAuxGraph, bridge_components
    if is_multi:
        if case.case_index < 24 or case.case_index % 6 == 0:
            for lbl, fn in (
                ("k_edge_comp_multi", lambda: list(nx.k_edge_components(G, 1))),
                ("k_edge_sub_multi", lambda: list(nx.k_edge_subgraphs(G, 1))),
                (
                    "aux_graph_multi",
                    lambda: nx_conn.EdgeComponentAuxGraph.construct(G),
                ),
            ):
                err = _expect_exc(case, lbl, nx.NetworkXNotImplemented, fn)
                if err:
                    diffs.append(err)
    elif case.case_index < 24 or case.case_index % 2 == 0:
        aux = nx_conn.EdgeComponentAuxGraph.construct(G)
        if case.case_index < 24:
            ks: tuple[int, ...] = (1, 2, 3, 4)
            direct_ks: set[int] = {1, 2, 3, 4}
        else:
            ks = (1, 2, 3)
            direct_ks = {(case.case_index % 3) + 1}
        for k_val in ks:
            exp_cc = _exact_k_edge_components(G, nodes, k_val)
            aux_cc = {frozenset(c) for c in aux.k_edge_components(k_val)}
            if aux_cc != exp_cc:
                diffs.append(
                    _make_discrepancy(
                        case, f"aux_k_edge_components(k={k_val})", exp_cc, aux_cc
                    )
                )
            if k_val in direct_ks:
                got_cc = {frozenset(c) for c in nx.k_edge_components(G, k_val)}
                if got_cc != exp_cc:
                    diffs.append(
                        _make_discrepancy(
                            case, f"k_edge_components(k={k_val})", exp_cc, got_cc
                        )
                    )

                exp_sg = _exact_k_edge_subgraphs(G, nodes, k_val)
                got_sg = {frozenset(c) for c in nx.k_edge_subgraphs(G, k_val)}
                aux_sg = {frozenset(c) for c in aux.k_edge_subgraphs(k_val)}
                if got_sg != exp_sg:
                    diffs.append(
                        _make_discrepancy(
                            case, f"k_edge_subgraphs(k={k_val})", exp_sg, got_sg
                        )
                    )
                if aux_sg != exp_sg:
                    diffs.append(
                        _make_discrepancy(
                            case, f"aux_k_edge_subgraphs(k={k_val})", exp_sg, aux_sg
                        )
                    )

        if not is_dir:
            got_bc = {frozenset(c) for c in nx_conn.bridge_components(G)}
            exp_bc = _exact_k_edge_components(G, nodes, 2)
            if got_bc != exp_bc:
                diffs.append(
                    _make_discrepancy(case, "bridge_components", exp_bc, got_bc)
                )

        if case.case_index < 24 or case.case_index % 8 == 0:
            bad_ks: tuple[tuple[str, Any, bool], ...] = (
                ("zero", 0, False),
                ("neg", -2, False),
                ("nan", float("nan"), False),
                ("dec_nan", Decimal("NaN"), True),
                ("dec_snan", Decimal("sNaN"), True),
                ("dec_half", Decimal("0.5"), True),
                ("f16_nan", np.float16("nan"), False),
            )
            for k_lbl, bad_k, trap in bad_ks:
                with _float_op_trap(trap):
                    bad_k_fns: tuple[tuple[str, Callable[[], Any]], ...] = (
                        (
                            "k_edge_comp_bad_k",
                            lambda: list(nx.k_edge_components(G, bad_k)),
                        ),
                        (
                            "k_edge_sub_bad_k",
                            lambda: list(nx.k_edge_subgraphs(G, bad_k)),
                        ),
                        (
                            "aux_comp_bad_k",
                            lambda: list(aux.k_edge_components(bad_k)),
                        ),
                        (
                            "aux_sub_bad_k",
                            lambda: list(aux.k_edge_subgraphs(bad_k)),
                        ),
                    )
                    for fn_lbl, fn in bad_k_fns:
                        err = _expect_exc(case, f"{fn_lbl}_{k_lbl}", ValueError, fn)
                        if err:
                            diffs.append(err)

    # One-off deep path recursion check (n=25 undirected + directed path).
    if case.case_index == 0:
        for p_lbl, p_graph in (
            ("undir_path25", nx.path_graph(25)),
            ("dir_path25", nx.path_graph(25, create_using=nx.DiGraph)),
        ):
            p_aux = nx_conn.EdgeComponentAuxGraph.construct(p_graph)
            p_cc1 = list(p_aux.k_edge_components(1))
            exp_len = 25 if p_graph.is_directed() else 1
            if len(p_cc1) != exp_len:
                diffs.append(
                    _make_discrepancy(case, f"aux_{p_lbl}_k1", exp_len, len(p_cc1))
                )
            p_cc2 = list(p_aux.k_edge_components(2))
            if len(p_cc2) != 25:
                diffs.append(_make_discrepancy(case, f"aux_{p_lbl}_k2", 25, len(p_cc2)))

    # 1B. k_edge_augmentation, is_k_edge_connected, is_locally_k_edge_connected
    if is_dir or is_multi:
        if case.case_index < 24 or case.case_index % 8 == 0:
            for lbl, fn in (
                ("is_k_conn_notimpl", lambda: nx.is_k_edge_connected(G, 1)),
                ("k_aug_notimpl", lambda: list(nx.k_edge_augmentation(G, 1))),
            ):
                err = _expect_exc(case, lbl, nx.NetworkXNotImplemented, fn)
                if err:
                    diffs.append(err)
    else:
        exact_lam = _exact_global_edge_conn(G, nodes)
        for k_val in (1, 2, 3, 4):
            exp_is_k = n >= k_val + 1 and exact_lam >= k_val
            got_is_k = nx.is_k_edge_connected(G, k_val)
            if got_is_k != exp_is_k:
                diffs.append(
                    _make_discrepancy(
                        case, f"is_k_edge_connected(k={k_val})", exp_is_k, got_is_k
                    )
                )
        if n >= 2:
            s_node, t_node = nodes[0], nodes[-1]
            loc_lam = _exact_local_edge_conn(G, nodes, 0, n - 1)
            for k_val in (1, 2, 3):
                got_loc = nx_conn.is_locally_k_edge_connected(G, s_node, t_node, k_val)
                if got_loc != (loc_lam >= k_val):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"is_locally_k_edge_connected(k={k_val})",
                            loc_lam >= k_val,
                            got_loc,
                        )
                    )

        # Invalid k validation under FloatOperation trap (catches Bug #9!).
        if case.case_index < 24 or case.case_index % 6 == 0:
            bad_aug_ks: tuple[tuple[str, Any, bool], ...] = (
                ("zero", 0, False),
                ("neg", -1, False),
                ("nan", float("nan"), False),
                ("dec_nan", Decimal("NaN"), True),
                ("dec_snan", Decimal("sNaN"), True),
                ("dec_lt1", Decimal("0.5"), True),
                ("f16_nan", np.float16("nan"), False),
            )
            for k_lbl, bad_k, trap in bad_aug_ks:
                with _float_op_trap(trap):
                    err = _expect_exc(
                        case,
                        f"is_k_edge_connected_bad_{k_lbl}",
                        ValueError,
                        partial(nx.is_k_edge_connected, G, bad_k),
                    )
                    if err:
                        diffs.append(err)
                    err = _expect_exc(
                        case,
                        f"k_edge_aug_bad_{k_lbl}",
                        ValueError,
                        lambda: list(nx.k_edge_augmentation(G, bad_k)),
                    )
                    if err:
                        diffs.append(err)
                    if n >= 2:
                        err = _expect_exc(
                            case,
                            f"is_locally_k_bad_{k_lbl}",
                            ValueError,
                            partial(
                                nx_conn.is_locally_k_edge_connected,
                                G,
                                nodes[0],
                                nodes[-1],
                                bad_k,
                            ),
                        )
                        if err:
                            diffs.append(err)

        # Unweighted k_edge_augmentation (k=1, 2, 3) + brute-force connectivity >= k.
        num_cc = nx.number_connected_components(G) if n > 0 else 0
        aug_ks: tuple[int, ...] = (
            (1, 2, 3) if (case.case_index < 24 or case.case_index % 2 == 0) else (1, 2)
        )
        for k_val in aug_ks:
            if n < k_val + 1:
                err = _expect_exc(
                    case,
                    f"k_aug_unfeasible(k={k_val})",
                    nx.NetworkXUnfeasible,
                    lambda: list(nx.k_edge_augmentation(G, k_val)),
                )
                if err:
                    diffs.append(err)
                part = list(nx.k_edge_augmentation(G, k_val, partial=True))
                for u, v in part:
                    if u == v or u not in G or v not in G or G.has_edge(u, v):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"k_aug_partial_edge(k={k_val})",
                                "valid non-edge",
                                (u, v),
                            )
                        )
                        break
            else:
                aug = list(nx.k_edge_augmentation(G, k_val))
                seen_pairs: set[frozenset[Any]] = set()
                valid_aug = True
                for u, v in aug:
                    pair = frozenset((u, v))
                    if (
                        u == v
                        or u not in G
                        or v not in G
                        or G.has_edge(u, v)
                        or pair in seen_pairs
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"k_aug_invalid_edge(k={k_val})",
                                "unique valid non-edge",
                                (u, v),
                            )
                        )
                        valid_aug = False
                        break
                    seen_pairs.add(pair)
                if valid_aug:
                    H_aug = nx.Graph()
                    H_aug.add_nodes_from(nodes)
                    H_aug.add_edges_from((u, v) for u, v in G.edges() if u != v)
                    H_aug.add_edges_from(aug)
                    got_lam = _exact_global_edge_conn(H_aug, nodes)
                    if got_lam < k_val:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"k_aug_conn(k={k_val})",
                                f">= {k_val}",
                                got_lam,
                            )
                        )
                    if k_val == 1 and len(aug) != max(0, num_cc - 1):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "k_aug_k1_cardinality",
                                max(0, num_cc - 1),
                                len(aug),
                            )
                        )

        # Weighted k=1 MST parity over complement non-edges (int / Decimal under trap).
        if n >= 2 and num_cc >= 2:
            avail_list: list[tuple[Any, Any, dict[str, Any]]] = []
            use_dec_avail = case.case_index % 2 == 0
            idx_av = 0
            for i in range(n):
                for j in range(i + 1, n):
                    u, v = nodes[i], nodes[j]
                    if not G.has_edge(u, v):
                        idx_av += 1
                        wt_val: Any = (
                            Decimal(f"{idx_av}.25")
                            if use_dec_avail
                            else Fraction(idx_av * 3 + 1, 2)
                        )
                        avail_list.append((u, v, {"weight": wt_val}))
            if avail_list:
                with _float_op_trap(use_dec_avail):
                    aug_w = list(
                        nx.k_edge_augmentation(
                            G, k=1, avail=avail_list, weight="weight"
                        )
                    )
                av_map = {
                    frozenset((u, v)): _to_fraction(d["weight"])
                    for u, v, d in avail_list
                }
                got_w_sum = sum(
                    (av_map[frozenset((u, v))] for u, v in aug_w), Fraction(0)
                )
                exp_w_sum = _exact_component_mst_weight(G, avail_list, "weight")
                H_w = nx.Graph()
                H_w.add_nodes_from(nodes)
                H_w.add_edges_from(G.edges())
                H_w.add_edges_from(aug_w)
                if not nx.is_connected(H_w):
                    diffs.append(
                        _make_discrepancy(
                            case, "k_aug_k1_weighted_connected", True, False
                        )
                    )
                elif got_w_sum != exp_w_sum:
                    diffs.append(
                        _make_discrepancy(
                            case, "k_aug_k1_weighted_mst_parity", exp_w_sum, got_w_sum
                        )
                    )

    # 1C. stoer_wagner (BinaryHeap vs PairingHeap vs exact 2^(n-1)-1 min-cut)
    if is_dir or is_multi:
        if case.case_index < 24 or case.case_index % 8 == 0:
            err = _expect_exc(
                case,
                "stoer_wagner_notimpl",
                nx.NetworkXNotImplemented,
                lambda: nx.stoer_wagner(G, weight=w_key),
            )
            if err:
                diffs.append(err)
    else:
        nonloop_vals = [
            1 if w_key is None else d.get(w_key, 1)
            for u, v, d in G.edges(data=True)
            if u != v
        ]
        has_bad_sw_edge = any(
            v is None or _is_nan(v) or (not _is_nan(v) and v < 0) for v in nonloop_vals
        )
        if n < 2 or not nx.is_connected(G) or has_bad_sw_edge:
            for h_lbl, h_cls in (("binary", BinaryHeap), ("pairing", PairingHeap)):
                err = _expect_exc(
                    case,
                    f"stoer_wagner_error_{h_lbl}",
                    nx.NetworkXError,
                    partial(nx.stoer_wagner, G, weight=w_key, heap=h_cls),
                )
                if err:
                    diffs.append(err)
        elif not (meta["has_decimal"] and meta["has_float"]):
            use_trap = meta["has_decimal"] and not meta["has_float"]
            use_wide_dec = meta["has_huge_dec"]
            expect_exact = (
                meta["has_decimal"]
                or meta["has_fraction"]
                or w_key is None
                or case.exact_weights
            )
            diffs.extend(
                _check_stoer_wagner_graph(
                    case,
                    G,
                    nodes,
                    w_key,
                    label_prefix=f"stoer_wagner({meta['weight_regime']})",
                    use_trap=use_trap,
                    use_wide_dec=use_wide_dec,
                    expect_exact_val=expect_exact,
                )
            )

    # Targeted curated stoer_wagner micro-oracles (Bug #8, 1e308, 1e16+1, Decimal 1e5000).
    if case.case_index == 5:
        G_df = nx.Graph()
        G_df.add_edge(0, 1, weight=Decimal("1.5"))
        G_df.add_edge(1, 2, weight=Fraction(1, 3))
        G_df.add_edge(0, 2, weight=Decimal("0.25"))
        G_df.add_edge(0, 0, weight=Decimal("99"))
        diffs.extend(
            _check_stoer_wagner_graph(
                case,
                G_df,
                [0, 1, 2],
                "weight",
                label_prefix="stoer_wagner_curated_dec_frac",
                use_trap=True,
                use_wide_dec=False,
                expect_exact_val=True,
            )
        )
    if case.case_index == 6:
        G_abs = nx.Graph()
        G_abs.add_edge(0, 1, weight=1e16)
        G_abs.add_edge(1, 2, weight=1e16)
        G_abs.add_edge(2, 3, weight=1.0)
        G_abs.add_edge(0, 3, weight=1e16)
        G_abs.add_edge(0, 2, weight=2.0)
        G_abs.add_edge(3, 3, weight=1e16)
        diffs.extend(
            _check_stoer_wagner_graph(
                case,
                G_abs,
                [0, 1, 2, 3],
                "weight",
                label_prefix="stoer_wagner_curated_1e16",
                use_trap=False,
                use_wide_dec=False,
                expect_exact_val=False,
            )
        )
    if case.case_index == 8:
        G_d5 = nx.Graph()
        G_d5.add_edge(0, 1, weight=Decimal("1e5000"))
        G_d5.add_edge(1, 2, weight=Decimal("1e5000"))
        G_d5.add_edge(2, 3, weight=Decimal("1"))
        G_d5.add_edge(0, 3, weight=Decimal("1e5000"))
        G_d5.add_edge(0, 2, weight=Decimal("2"))
        diffs.extend(
            _check_stoer_wagner_graph(
                case,
                G_d5,
                [0, 1, 2, 3],
                "weight",
                label_prefix="stoer_wagner_curated_dec5000",
                use_trap=True,
                use_wide_dec=True,
                expect_exact_val=True,
            )
        )

    return diffs


# ---------------------------------------------------------------------------
# Group 2: General & Bipartite Matching
# ---------------------------------------------------------------------------


def _exact_matching_dp(
    G: nx.Graph,
    nodes: list[Any],
    w_key: str,
    *,
    maxcardinality: bool,
    minimize: bool,
    use_wide_dec: bool,
) -> tuple[int, tuple[int, Any]]:
    """Exact 2^n bitmask DP oracle for maximum/minimum weight matching.

    Returns ``(best_card, (best_inf_count, best_finite_sum))``.
    """
    n = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    adj_w: list[list[tuple[int, tuple[int, Any]]]] = [[] for _ in range(n)]
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        iu, iv = idx_map[u], idx_map[v]
        if iu > iv:
            iu, iv = iv, iu
        raw = d.get(w_key, 1)
        if _is_pos_inf(raw):
            ew: tuple[int, Any] = (
                -1 if minimize else 1,
                Decimal(0) if use_wide_dec else Fraction(0),
            )
        elif _is_neg_inf(raw):
            ew = (1 if minimize else -1, Decimal(0) if use_wide_dec else Fraction(0))
        elif use_wide_dec:
            with _wide_dec_ctx():
                val = _to_wide_decimal(raw)
                ew = (0, -val if minimize else val)
        else:
            val_f = _to_fraction(raw)
            ew = (0, -val_f if minimize else val_f)
        adj_w[iu].append((iv, ew))

    zero_val: Any = Decimal(0) if use_wide_dec else Fraction(0)
    # dp[mask] = (card, (inf_cnt, fin_sum)) maximizing lexicographic objective.
    # For maxcardinality=True, maximize (card, inf_cnt, fin_sum).
    # For maxcardinality=False, maximize (inf_cnt, fin_sum) regardless of card.
    dp: list[tuple[int, tuple[int, Any]]] = [(0, (0, zero_val))] * (1 << n)

    def _better(
        cand: tuple[int, tuple[int, Any]], cur: tuple[int, tuple[int, Any]]
    ) -> bool:
        if maxcardinality:
            return (cand[0], cand[1][0], cand[1][1]) > (cur[0], cur[1][0], cur[1][1])
        return (cand[1][0], cand[1][1]) > (cur[1][0], cur[1][1])

    for mask in range(1, 1 << n):
        # First set bit i: either leave i unmatched or match i with some j > i in mask.
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rest = mask ^ lsb
        best = dp[rest]
        for j, (e_inf, e_fin) in adj_w[i]:
            if rest & (1 << j):
                prev_c, (p_inf, p_fin) = dp[rest ^ (1 << j)]
                if use_wide_dec:
                    with _wide_dec_ctx():
                        cand = (prev_c + 1, (p_inf + e_inf, p_fin + e_fin))
                        if _better(cand, best):
                            best = cand
                else:
                    cand = (prev_c + 1, (p_inf + e_inf, p_fin + e_fin))
                    if _better(cand, best):
                        best = cand
        dp[mask] = best

    best_card, (b_inf, b_fin) = dp[(1 << n) - 1]
    if minimize:
        if use_wide_dec:
            with _wide_dec_ctx():
                return best_card, (-b_inf, -b_fin)
        return best_card, (-b_inf, -b_fin)
    return best_card, (b_inf, b_fin)


def _eval_matching_edges(
    G: nx.Graph,
    matching: set[tuple[Any, Any]],
    w_key: str,
    use_wide_dec: bool,
) -> tuple[bool, int, tuple[int, Any]]:
    """Validate matching and return ``(valid, card, (inf_cnt, fin_sum))``."""
    used: set[Any] = set()
    inf_cnt = 0
    fin_sum: Any = Decimal(0) if use_wide_dec else Fraction(0)
    for u, v in matching:
        if u == v or u in used or v in used or not G.has_edge(u, v):
            return False, 0, (0, fin_sum)
        used.add(u)
        used.add(v)
        raw = G[u][v].get(w_key, 1)
        if _is_pos_inf(raw):
            inf_cnt += 1
        elif _is_neg_inf(raw):
            inf_cnt -= 1
        elif use_wide_dec:
            with _wide_dec_ctx():
                fin_sum += _to_wide_decimal(raw)
        else:
            fin_sum += _to_fraction(raw)
    return True, len(matching), (inf_cnt, fin_sum)


def _find_bipartition(
    G: nx.Graph, nodes: list[Any]
) -> tuple[list[Any], list[Any]] | None:
    """Return a valid bipartition ``(L, R)`` of underlying undirected graph, or None."""
    color: dict[Any, int] = {}
    for start in nodes:
        if start in color:
            continue
        color[start] = 0
        q: deque[Any] = deque([start])
        while q:
            u = q.popleft()
            nbrs: Any = (
                itertools.chain(G.succ[u], G.pred[u])
                if isinstance(G, nx.DiGraph)
                else G[u]
            )
            for v in nbrs:
                if v == u:
                    return None
                if v not in color:
                    color[v] = 1 - color[u]
                    q.append(v)
                elif color[v] == color[u]:
                    return None
    left = [u for u in nodes if color[u] == 0]
    right = [u for u in nodes if color[u] == 1]
    return left, right


def _exact_bipartite_matchings(
    G: nx.Graph,
    left: list[Any],
    right: list[Any],
    w_key: str | None,
) -> tuple[int, Fraction | None]:
    """Exact brute-force max cardinality and min-weight full matching on bipartite ``G``."""
    is_multi = G.is_multigraph()
    # Build min finite float-converted weight between u in left and v in right.
    adj_all: list[list[int]] = [[] for _ in range(len(left))]
    adj_fin: list[list[tuple[int, Fraction]]] = [[] for _ in range(len(left))]
    r_idx = {v: j for j, v in enumerate(right)}
    for i, u in enumerate(left):
        seen_r: dict[int, float] = {}
        seen_any: set[int] = set()
        adj_maps: tuple[Any, ...] = (
            (G.succ[u], G.pred[u]) if isinstance(G, nx.DiGraph) else (G.adj[u],)
        )
        for amap in adj_maps:
            for v, edata in amap.items():
                if v not in r_idx:
                    continue
                j = r_idx[v]
                seen_any.add(j)
                if w_key is None:
                    w_f = 1.0
                    if j not in seen_r or w_f < seen_r[j]:
                        seen_r[j] = w_f
                elif is_multi:
                    for sub in edata.values():
                        raw = sub.get(w_key, 1)
                        w_f = float(raw)
                        if math.isfinite(w_f) and (j not in seen_r or w_f < seen_r[j]):
                            seen_r[j] = w_f
                else:
                    raw = edata.get(w_key, 1)
                    w_f = float(raw)
                    if math.isfinite(w_f) and (j not in seen_r or w_f < seen_r[j]):
                        seen_r[j] = w_f
        adj_all[i] = sorted(seen_any)
        adj_fin[i] = [(j, Fraction(w_f)) for j, w_f in seen_r.items()]

    # Exact max cardinality over all matchings (ignoring weight).
    nl, nr = len(left), len(right)
    max_card = 0

    def _dfs_card(i: int, used_r: int, cur: int) -> None:
        nonlocal max_card
        if cur + (nl - i) <= max_card:
            return
        if i == nl:
            max_card = max(max_card, cur)
            return
        _dfs_card(i + 1, used_r, cur)
        for j in adj_all[i]:
            if not (used_r & (1 << j)):
                _dfs_card(i + 1, used_r | (1 << j), cur + 1)

    _dfs_card(0, 0, 0)

    # Exact minimum-weight full matching of cardinality min(nl, nr).
    target_k = min(nl, nr)
    if target_k == 0:
        return max_card, Fraction(0)
    best_full: Fraction | None = None

    def _dfs_full(i: int, used_r: int, matched: int, acc: Fraction) -> None:
        nonlocal best_full
        if matched + (nl - i) < target_k:
            return
        if matched == target_k:
            if best_full is None or acc < best_full:
                best_full = acc
            return
        if i == nl:
            return
        if nl - i > target_k - matched:
            _dfs_full(i + 1, used_r, matched, acc)
        for j, w_frac in adj_fin[i]:
            if not (used_r & (1 << j)):
                _dfs_full(i + 1, used_r | (1 << j), matched + 1, acc + w_frac)

    _dfs_full(0, 0, 0, Fraction(0))
    return max_card, best_full


def _check_matching_graph(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str,
    *,
    label_prefix: str,
    use_trap: bool,
    use_wide_dec: bool,
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    for mc in (False, True):
        exp_c, exp_w = _exact_matching_dp(
            G,
            nodes,
            w_key,
            maxcardinality=mc,
            minimize=False,
            use_wide_dec=use_wide_dec,
        )
        with _float_op_trap(use_trap):
            got = nx.max_weight_matching(G, maxcardinality=mc, weight=w_key)
        ok, got_c, got_w = _eval_matching_edges(G, got, w_key, use_wide_dec)
        if not ok:
            diffs.append(
                _make_discrepancy(
                    case, f"{label_prefix}_max_mc{int(mc)}_valid", "valid matching", got
                )
            )
            continue
        if not nx.is_matching(G, got):
            diffs.append(
                _make_discrepancy(
                    case, f"{label_prefix}_max_mc{int(mc)}_is_matching", True, False
                )
            )
        matched_u = {u for edge in got for u in edge}
        exp_maximal = not any(
            u != v and u not in matched_u and v not in matched_u for u, v in G.edges()
        )
        got_maximal = nx.is_maximal_matching(G, got)
        if got_maximal != exp_maximal or (mc and not exp_maximal):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_max_mc{int(mc)}_is_maximal",
                    True if mc else exp_maximal,
                    (exp_maximal, got_maximal),
                )
            )
        exp_perfect = 2 * got_c == len(nodes)
        got_perfect = nx.is_perfect_matching(G, got)
        if got_perfect != exp_perfect:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_max_mc{int(mc)}_is_perfect",
                    exp_perfect,
                    got_perfect,
                )
            )
        if mc and got_c != exp_c:
            diffs.append(
                _make_discrepancy(case, f"{label_prefix}_max_mc1_card", exp_c, got_c)
            )
        elif got_w != exp_w:
            diffs.append(
                _make_discrepancy(
                    case, f"{label_prefix}_max_mc{int(mc)}_weight", exp_w, got_w
                )
            )

    exp_mc, exp_mw = _exact_matching_dp(
        G, nodes, w_key, maxcardinality=True, minimize=True, use_wide_dec=use_wide_dec
    )
    with _float_op_trap(use_trap):
        got_min = nx.min_weight_matching(G, weight=w_key)
    ok_m, got_mc, got_mw = _eval_matching_edges(G, got_min, w_key, use_wide_dec)
    if not ok_m:
        diffs.append(
            _make_discrepancy(
                case, f"{label_prefix}_min_valid", "valid matching", got_min
            )
        )
    else:
        if not nx.is_matching(G, got_min):
            diffs.append(
                _make_discrepancy(case, f"{label_prefix}_min_is_matching", True, False)
            )
        matched_min = {u for edge in got_min for u in edge}
        exp_min_max = not any(
            u != v and u not in matched_min and v not in matched_min
            for u, v in G.edges()
        )
        got_min_max = nx.is_maximal_matching(G, got_min)
        if not exp_min_max or not got_min_max:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_min_is_maximal",
                    True,
                    (exp_min_max, got_min_max),
                )
            )
        exp_min_perf = 2 * exp_mc == len(nodes)
        got_min_perf = nx.is_perfect_matching(G, got_min)
        if got_min_perf != exp_min_perf:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_min_is_perfect",
                    exp_min_perf,
                    got_min_perf,
                )
            )
        if got_mc != exp_mc or got_mw != exp_mw:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_min_opt",
                    (exp_mc, exp_mw),
                    (got_mc, got_mw),
                )
            )
    return diffs


def _check_matching(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    """Group 2: max/min_weight_matching + bipartite.minimum_weight_full_matching."""
    diffs: list[OracleDiscrepancy] = []
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    # 2A. General max_weight_matching & min_weight_matching
    if is_dir or is_multi:
        if case.case_index < 24 or case.case_index % 8 == 0:
            for lbl, fn in (
                ("max_wm_notimpl", lambda: nx.max_weight_matching(G)),
                ("min_wm_notimpl", lambda: nx.min_weight_matching(G)),
            ):
                err = _expect_exc(case, lbl, nx.NetworkXNotImplemented, fn)
                if err:
                    diffs.append(err)
    else:
        mw_key = w_key if w_key is not None else "weight"
        nonloop_vals = [d.get(mw_key, 1) for u, v, d in G.edges(data=True) if u != v]
        has_bad = any(v is None or _is_nan(v) for v in nonloop_vals)
        if not has_bad and not (meta["has_decimal"] and meta["has_float"]):
            use_trap = meta["has_decimal"] and not meta["has_float"]
            use_wide_dec = meta["has_huge_dec"]
            diffs.extend(
                _check_matching_graph(
                    case,
                    G,
                    nodes,
                    mw_key,
                    label_prefix=f"matching({meta['weight_regime']})",
                    use_trap=use_trap,
                    use_wide_dec=use_wide_dec,
                )
            )

    # Curated Decimal("1e+/-5000") & 1e308 & 1e16+1 matching checks under trap.
    if case.case_index == 8:
        G_dp = nx.Graph()
        G_dp.add_edge(0, 1, weight=Decimal("1e5000"))
        G_dp.add_edge(2, 3, weight=Decimal("1"))
        G_dp.add_edge(1, 2, weight=Decimal("1e5000"))
        G_dp.add_edge(0, 3, weight=Decimal("2"))
        G_dp.add_edge(0, 0, weight=Decimal("9e5000"))
        diffs.extend(
            _check_matching_graph(
                case,
                G_dp,
                [0, 1, 2, 3],
                "weight",
                label_prefix="matching_curated_dec_pos5000",
                use_trap=True,
                use_wide_dec=True,
            )
        )
        G_dn = nx.Graph()
        G_dn.add_edge(0, 1, weight=Decimal("1e-5000"))
        G_dn.add_edge(2, 3, weight=Decimal("1e-5000"))
        G_dn.add_edge(1, 2, weight=Decimal("3e-5000"))
        G_dn.add_edge(0, 3, weight=Decimal("1e-5000"))
        diffs.extend(
            _check_matching_graph(
                case,
                G_dn,
                [0, 1, 2, 3],
                "weight",
                label_prefix="matching_curated_dec_neg5000",
                use_trap=True,
                use_wide_dec=True,
            )
        )
    if case.case_index == 6:
        G_m16 = nx.Graph()
        G_m16.add_edge(0, 1, weight=10**16)
        G_m16.add_edge(2, 3, weight=1.0)
        G_m16.add_edge(1, 2, weight=10**16)
        G_m16.add_edge(0, 3, weight=2.0)
        diffs.extend(
            _check_matching_graph(
                case,
                G_m16,
                [0, 1, 2, 3],
                "weight",
                label_prefix="matching_curated_1e16_mix",
                use_trap=False,
                use_wide_dec=False,
            )
        )

    # 2B. Bipartite matching: hopcroft_karp, eppstein, to_vertex_cover (Konig),
    # and minimum_weight_full_matching across all 4 graph classes!
    bipart = _find_bipartition(G, nodes)
    if bipart is not None and len(nodes) > 0:
        left, right = bipart
        if "top_nodes" in meta:
            t_set = set(meta["top_nodes"])
            if all((u in t_set) != (v in t_set) for u, v in G.edges()):
                left = [u for u in nodes if u in t_set]
                right = [u for u in nodes if u not in t_set]

        # Check hopcroft_karp, eppstein, and Konig's theorem!
        m_hk = nx_bip.hopcroft_karp_matching(G, top_nodes=left)
        m_ep = nx_bip.eppstein_matching(G, top_nodes=left)
        vc = nx_bip.to_vertex_cover(G, m_hk, top_nodes=left)

        # Compute exact max cardinality (safe even with NaN/overflow weights).
        exp_card, _ = _exact_bipartite_matchings(G, left, right, None)
        for m_lbl, m_dict in (("hopcroft_karp", m_hk), ("eppstein", m_ep)):
            valid_m = True
            for u, v in m_dict.items():
                if (
                    m_dict.get(v) != u
                    or u == v
                    or not (G.has_edge(u, v) or G.has_edge(v, u))
                ):
                    valid_m = False
                    break
            if not valid_m or len(m_dict) // 2 != exp_card:
                diffs.append(
                    _make_discrepancy(
                        case, f"bip_{m_lbl}_card", exp_card, (valid_m, len(m_dict) // 2)
                    )
                )
            else:
                if not nx.is_matching(G, m_dict):
                    diffs.append(
                        _make_discrepancy(case, f"bip_{m_lbl}_is_matching", True, False)
                    )
                if not nx.is_maximal_matching(G, m_dict):
                    diffs.append(
                        _make_discrepancy(case, f"bip_{m_lbl}_is_maximal", True, False)
                    )
                exp_bip_perf = 2 * exp_card == len(nodes)
                got_bip_perf = nx.is_perfect_matching(G, m_dict)
                if got_bip_perf != exp_bip_perf:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"bip_{m_lbl}_is_perfect",
                            exp_bip_perf,
                            got_bip_perf,
                        )
                    )

        # Konig's theorem: |min vertex cover| == |max matching| and covers all edges.
        vc_valid = all((u in vc or v in vc) for u, v in G.edges())
        if not vc_valid or len(vc) != exp_card:
            diffs.append(
                _make_discrepancy(
                    case,
                    "bip_konig_vertex_cover",
                    (True, exp_card),
                    (vc_valid, len(vc)),
                )
            )

        # minimum_weight_full_matching (only when weight is str or None).
        if not callable(case.weight_arg):
            all_raw = [
                1 if w_key is None else d.get(w_key, 1) for _, _, _, d in _iter_edges(G)
            ]
            has_invalid_bip_w = any(
                v is None
                or _is_nan(v)
                or _is_neg_inf(v)
                or (_is_finite(v) and not math.isfinite(_scalar_to_float_saturated(v)))
                for v in all_raw
            )
            if has_invalid_bip_w:
                err = _expect_exc(
                    case,
                    f"bip_min_full_reject({meta['weight_regime']})",
                    ValueError,
                    lambda: nx_bip.minimum_weight_full_matching(
                        G, top_nodes=left, weight=w_key
                    ),
                )
                if err:
                    diffs.append(err)
            else:
                _, exp_full_w = _exact_bipartite_matchings(G, left, right, w_key)
                if exp_full_w is None:
                    err = _expect_exc(
                        case,
                        "bip_min_full_infeasible",
                        ValueError,
                        lambda: nx_bip.minimum_weight_full_matching(
                            G, top_nodes=left, weight=w_key
                        ),
                    )
                    if err:
                        diffs.append(err)
                else:
                    got_fm = nx_bip.minimum_weight_full_matching(
                        G, top_nodes=left, weight=w_key
                    )
                    target_k = min(len(left), len(right))
                    left_set = set(left)
                    if len(got_fm) != 2 * target_k:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "bip_min_full_size",
                                2 * target_k,
                                len(got_fm),
                            )
                        )
                    else:
                        got_w_f = Fraction(0)
                        fm_ok = True
                        for u in left:
                            if u not in got_fm:
                                continue
                            v = got_fm[u]
                            if got_fm.get(v) != u or v in left_set:
                                fm_ok = False
                                break
                            # Minimum parallel / opposing weight between u and v.
                            cands: list[float] = []
                            for a, b in ((u, v), (v, u)) if is_dir else ((u, v),):
                                if b in G[a]:
                                    if w_key is None:
                                        cands.append(1.0)
                                    elif is_multi:
                                        for sub in G[a][b].values():
                                            cands.append(float(sub.get(w_key, 1)))
                                    else:
                                        cands.append(float(G[a][b].get(w_key, 1)))
                            if not cands or not math.isfinite(min(cands)):
                                fm_ok = False
                                break
                            got_w_f += Fraction(min(cands))
                        if not fm_ok or not _num_close(
                            got_w_f, exp_full_w, rel_tol=1e-9, abs_tol=1e-12
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"bip_min_full_opt({meta['weight_regime']})",
                                    exp_full_w,
                                    (fm_ok, got_w_f),
                                )
                            )
                        else:
                            if not nx.is_matching(G, got_fm):
                                diffs.append(
                                    _make_discrepancy(
                                        case, "bip_min_full_is_matching", True, False
                                    )
                                )
                            if not nx.is_maximal_matching(G, got_fm):
                                diffs.append(
                                    _make_discrepancy(
                                        case, "bip_min_full_is_maximal", True, False
                                    )
                                )
                            exp_fm_perf = 2 * target_k == len(nodes)
                            got_fm_perf = nx.is_perfect_matching(G, got_fm)
                            if got_fm_perf != exp_fm_perf:
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        "bip_min_full_is_perfect",
                                        exp_fm_perf,
                                        got_fm_perf,
                                    )
                                )

    # Curated bipartite overflow & invalid-weight rejection sweep across all 4 graph classes.
    if case.case_index == 12:
        bad_bip_vals: tuple[tuple[str, Any], ...] = (
            ("dec_1e400", Decimal("1e400")),
            ("dec_neg1e400", Decimal("-1e400")),
            ("frac_1e400", Fraction(10**400, 1)),
            ("int_1e400", 10**400),
            ("snan", Decimal("sNaN")),
            ("nan", float("nan")),
            ("neg_inf", float("-inf")),
            ("none", None),
        )
        # Cross-check scipy.optimize.linear_sum_assignment parity on curated matrix.
        cost_m = np.array([[4.0, 1.0, 3.0], [2.0, 0.5, 5.0]], dtype=float)
        r_ind, c_ind = sp_optimize.linear_sum_assignment(cost_m)
        G_sp = nx.Graph()
        for r_i in range(2):
            for c_j in range(3):
                G_sp.add_edge(f"L{r_i}", f"R{c_j}", weight=float(cost_m[r_i, c_j]))
        m_sp = nx_bip.minimum_weight_full_matching(G_sp, top_nodes=["L0", "L1"])
        got_sp_w = sum(G_sp[f"L{r_i}"][m_sp[f"L{r_i}"]]["weight"] for r_i in range(2))
        exp_sp_w = float(cost_m[r_ind, c_ind].sum())
        if not _num_close(got_sp_w, exp_sp_w, rel_tol=1e-12, abs_tol=1e-12):
            diffs.append(
                _make_discrepancy(case, "bip_curated_scipy_parity", exp_sp_w, got_sp_w)
            )
        for cls_name, cls in GRAPH_CLASSES.items():
            for v_lbl, bad_v in bad_bip_vals:
                Gb = cls()
                Gb.add_edge(0, 1, weight=bad_v)
                err = _expect_exc(
                    case,
                    f"bip_reject_{cls_name}_{v_lbl}",
                    ValueError,
                    partial(nx_bip.minimum_weight_full_matching, Gb, top_nodes=[0]),
                )
                if err:
                    diffs.append(err)

    return diffs


# ---------------------------------------------------------------------------
# Group 3: Shortest Paths (Floyd-Warshall & Average SPL) & Cycles
# ---------------------------------------------------------------------------


def _fw_effective_edges(
    G: nx.Graph,
    nodes: list[Any],
    w_arg: str | Callable[..., Any],
) -> tuple[
    dict[Any, dict[Any, Any]],
    dict[tuple[Any, Any], Any],
    bool,
]:
    """Compute effective directed edge map ``u -> {v: w}`` and direct NaN edges.

    Returns ``(eff_adj, nan_edges, has_neg_selfloop)``.
    """
    is_multi = G.is_multigraph()
    eff_adj: dict[Any, dict[Any, Any]] = {u: {} for u in nodes}
    nan_edges: dict[tuple[Any, Any], Any] = {}
    has_neg_selfloop = False

    for u in nodes:
        for v, edata in G[u].items():
            if callable(w_arg):
                raw = w_arg(u, v, edata)
                if raw is None:
                    continue
                raw = _unwrap_scalar(raw)
                if _is_nan(raw):
                    if u != v:
                        nan_edges[(u, v)] = raw
                    continue
                if u == v:
                    if raw < 0:
                        has_neg_selfloop = True
                    continue
                eff_adj[u][v] = raw
                continue

            if is_multi:
                best: Any = None
                saw_nan: Any = None
                for sub in edata.values():
                    raw = _unwrap_scalar(sub.get(w_arg, 1))
                    if raw is None:
                        continue
                    if _is_nan(raw):
                        if saw_nan is None:
                            saw_nan = raw
                        continue
                    if best is None or raw < best:
                        best = raw
                if best is None:
                    if saw_nan is not None and u != v:
                        nan_edges[(u, v)] = saw_nan
                    continue
                if u == v:
                    if best < 0:
                        has_neg_selfloop = True
                    continue
                eff_adj[u][v] = best
            else:
                raw = _unwrap_scalar(edata.get(w_arg, 1))
                if raw is None:
                    continue
                if _is_nan(raw):
                    if u != v:
                        nan_edges[(u, v)] = raw
                    continue
                if u == v:
                    if raw < 0:
                        has_neg_selfloop = True
                    continue
                eff_adj[u][v] = raw

    return eff_adj, nan_edges, has_neg_selfloop


def _exact_bf_all_pairs(
    nodes: list[Any],
    eff_adj: dict[Any, dict[Any, Any]],
    nan_edges: dict[tuple[Any, Any], Any],
    has_neg_selfloop: bool,
    *,
    use_wide_dec: bool,
) -> tuple[bool, dict[Any, dict[Any, Any]]]:
    """Exact Fraction/Decimal Bellman-Ford all-pairs shortest paths oracle.

    Returns ``(has_neg_cycle, dist_map)`` where unreachable pairs map to
    ``math.inf`` (or ``math.nan`` if a direct NaN edge is unbeaten), ``-inf``
    reachable pairs map to ``-math.inf``, and finite pairs map to exact
    ``Fraction`` (or ``Decimal`` when ``use_wide_dec`` is True).
    """
    if has_neg_selfloop:
        return True, {}

    n = len(nodes)
    fin_edges: list[tuple[Any, Any, Any]] = []
    neg_inf_edges: list[tuple[Any, Any]] = []
    reach_adj: dict[Any, list[Any]] = {u: [] for u in nodes}
    for u, nbrs in eff_adj.items():
        for v, w in nbrs.items():
            if _is_pos_inf(w):
                continue
            reach_adj[u].append(v)
            if _is_neg_inf(w):
                neg_inf_edges.append((u, v))
            elif use_wide_dec:
                with _wide_dec_ctx():
                    fin_edges.append((u, v, _to_wide_decimal(w)))
            else:
                fin_edges.append((u, v, _to_fraction(w)))

    # A -inf edge on any directed cycle creates a negative cycle.
    for a, b in neg_inf_edges:
        seen = {b}
        q: deque[Any] = deque([b])
        while q:
            cur = q.popleft()
            if cur == a:
                return True, {}
            for nxt in reach_adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)

    zero_val: Any = Decimal(0) if use_wide_dec else Fraction(0)
    all_dist: dict[Any, dict[Any, Any]] = {}
    for src in nodes:
        # State: (flag, val) with flag=0 finite exact, flag=-1 for -inf (val=hops).
        dist_s: dict[Any, tuple[int, Any]] = {src: (0, zero_val)}
        for _ in range(max(0, n - 1)):
            updated = False
            for a, b, w_ab in fin_edges:
                da = dist_s.get(a)
                if da is None:
                    continue
                if da[0] == -1:
                    cand: tuple[int, Any] = (-1, da[1] + 1)
                elif use_wide_dec:
                    with _wide_dec_ctx():
                        cand = (0, da[1] + w_ab)
                else:
                    cand = (0, da[1] + w_ab)
                db = dist_s.get(b)
                if db is None or cand < db:
                    dist_s[b] = cand
                    updated = True
            for a, b in neg_inf_edges:
                da = dist_s.get(a)
                if da is None:
                    continue
                cand_ni = (-1, (da[1] + 1) if da[0] == -1 else 1)
                db = dist_s.get(b)
                if db is None or cand_ni < db:
                    dist_s[b] = cand_ni
                    updated = True
            if not updated:
                break

        # Detect negative finite cycle reachable from src.
        for a, b, w_ab in fin_edges:
            da = dist_s.get(a)
            if da is None or da[0] == -1:
                continue
            if use_wide_dec:
                with _wide_dec_ctx():
                    cand_val = da[1] + w_ab
            else:
                cand_val = da[1] + w_ab
            db = dist_s.get(b)
            if db is not None and db[0] == 0 and cand_val < db[1]:
                return True, {}

        row: dict[Any, Any] = {}
        for tgt in nodes:
            dt = dist_s.get(tgt)
            if dt is None:
                row[tgt] = math.nan if (src, tgt) in nan_edges else math.inf
            elif dt[0] == -1:
                row[tgt] = -math.inf
            else:
                row[tgt] = dt[1]
        all_dist[src] = row

    return False, all_dist


def _check_floyd_warshall_all_four(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_arg: str | Callable[..., Any],
    *,
    label_prefix: str,
    use_trap: bool,
    use_wide_dec: bool,
    exact_path_len: bool = True,
) -> list[OracleDiscrepancy]:
    """Cross-check all 4 Floyd-Warshall variants + path reconstruction vs exact BF."""
    diffs: list[OracleDiscrepancy] = []
    eff_adj, nan_edges, has_neg_sl = _fw_effective_edges(G, nodes, w_arg)
    has_neg_cyc, exp_dist = _exact_bf_all_pairs(
        nodes, eff_adj, nan_edges, has_neg_sl, use_wide_dec=use_wide_dec
    )
    can_numpy = not callable(w_arg)

    if has_neg_cyc:
        with _float_op_trap(use_trap):
            for lbl, fn in (
                ("fw", lambda: nx.floyd_warshall(G, weight=w_arg)),
                (
                    "fw_pd",
                    lambda: nx.floyd_warshall_predecessor_and_distance(G, weight=w_arg),
                ),
                ("fw_tree", lambda: nx.floyd_warshall_tree(G, weight=w_arg)),
            ):
                err = _expect_exc(
                    case, f"{label_prefix}_{lbl}_neg_cyc", nx.NetworkXUnbounded, fn
                )
                if err:
                    diffs.append(err)
        if can_numpy:
            err = _expect_exc(
                case,
                f"{label_prefix}_fw_np_neg_cyc",
                nx.NetworkXUnbounded,
                lambda: nx.floyd_warshall_numpy(G, nodelist=nodes, weight=w_arg),
            )
            if err:
                diffs.append(err)
        return diffs

    run_fw_alias = case.case_index < 24 or case.case_index % 4 == 0
    with _float_op_trap(use_trap):
        fw_dist = nx.floyd_warshall(G, weight=w_arg) if run_fw_alias else None
        pred_pd, dist_pd = nx.floyd_warshall_predecessor_and_distance(G, weight=w_arg)
        pred_tr, dist_tr = nx.floyd_warshall_tree(G, weight=w_arg)
    fw_np = (
        nx.floyd_warshall_numpy(G, nodelist=nodes, weight=w_arg) if can_numpy else None
    )

    n = len(nodes)
    dmaps: list[tuple[str, dict[Any, Any]]] = [("fw_pd", dist_pd), ("fw_tree", dist_tr)]
    if fw_dist is not None:
        dmaps.insert(0, ("fw", fw_dist))
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            ev = exp_dist[u][v]
            for v_lbl, dmap in dmaps:
                gv = dmap[u][v]
                if _is_nan(ev):
                    if not _is_nan(gv):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{label_prefix}_{v_lbl}_nan({u!r},{v!r})",
                                "nan",
                                gv,
                            )
                        )
                        return diffs
                else:
                    # Float-tagged paths saturate > float64 max to +/-inf via _fraction_to_float;
                    # exact path weight is independently verified below via reconstruct_path!
                    exp_cmp = (
                        _scalar_to_float_saturated(ev)
                        if (isinstance(gv, float) and _is_finite(ev))
                        else ev
                    )
                    if not _num_close(gv, exp_cmp, rel_tol=1e-9, abs_tol=1e-12):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{label_prefix}_{v_lbl}_dist({u!r},{v!r})",
                                exp_cmp,
                                gv,
                            )
                        )
                        return diffs

            if fw_np is not None:
                if fw_np.shape != (n, n):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{label_prefix}_fw_np_shape", (n, n), fw_np.shape
                        )
                    )
                    return diffs
                nv = float(fw_np[i, j])
                ef = _scalar_to_float_saturated(ev)
                if math.isnan(ef):
                    if not math.isnan(nv):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{label_prefix}_fw_np_nan({u!r},{v!r})",
                                "nan",
                                nv,
                            )
                        )
                        return diffs
                elif not _num_close(nv, ef, rel_tol=1e-9, abs_tol=1e-12):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{label_prefix}_fw_np_dist({u!r},{v!r})",
                            ef,
                            nv,
                        )
                    )
                    return diffs

            # Verify reconstruct_path on both predecessor dicts for reachable pairs.
            for p_lbl, pmap in (("pd", pred_pd), ("tree", pred_tr)):
                if u == v:
                    rp = nx.reconstruct_path(u, v, pmap)
                    if rp != []:
                        diffs.append(
                            _make_discrepancy(
                                case, f"{label_prefix}_reconstruct_self_{p_lbl}", [], rp
                            )
                        )
                        return diffs
                elif not _is_pos_inf(ev) and not _is_nan(ev):
                    rp = nx.reconstruct_path(u, v, pmap)
                    if (
                        len(rp) < 2
                        or rp[0] != u
                        or rp[-1] != v
                        or len(set(rp)) != len(rp)
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{label_prefix}_reconstruct_valid_{p_lbl}({u!r},{v!r})",
                                f"simple path {u!r}->{v!r}",
                                rp,
                            )
                        )
                        return diffs
                    saw_neg_inf = False
                    path_sum: Any = Decimal(0) if use_wide_dec else Fraction(0)
                    for a, b in itertools.pairwise(rp):
                        if b not in eff_adj[a]:
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"{label_prefix}_reconstruct_edge_{p_lbl}",
                                    "valid edge",
                                    (a, b),
                                )
                            )
                            return diffs
                        ew = eff_adj[a][b]
                        if _is_neg_inf(ew):
                            saw_neg_inf = True
                        elif _is_pos_inf(ew):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"{label_prefix}_reconstruct_inf_edge_{p_lbl}",
                                    "non-+inf edge",
                                    (a, b, ew),
                                )
                            )
                            return diffs
                        elif use_wide_dec:
                            with _wide_dec_ctx():
                                path_sum += _to_wide_decimal(ew)
                        else:
                            path_sum += _to_fraction(ew)
                    if _is_neg_inf(ev):
                        if not saw_neg_inf:
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"{label_prefix}_reconstruct_neginf_{p_lbl}",
                                    "-inf path",
                                    rp,
                                )
                            )
                            return diffs
                    elif saw_neg_inf or not _num_close(
                        path_sum,
                        ev,
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                        exact=exact_path_len,
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{label_prefix}_reconstruct_len_{p_lbl}({u!r},{v!r})",
                                ev,
                                path_sum,
                            )
                        )
                        return diffs
    return diffs


def _check_aspl_all_methods(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_arg: str | Callable[..., Any] | None,
    *,
    label_prefix: str,
    use_trap: bool,
    has_negative: bool,
    use_wide_dec: bool,
) -> list[OracleDiscrepancy]:
    """Check ``average_shortest_path_length`` across all applicable methods."""
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    methods_all: tuple[str, ...] = (
        ("dijkstra", "bellman-ford", "floyd-warshall", "floyd-warshall-numpy")
        if not has_negative
        else ("bellman-ford", "floyd-warshall", "floyd-warshall-numpy")
    )
    if w_arg is None:
        methods_all = ("unweighted",)

    if n == 0:
        for m in methods_all:
            err = _expect_exc(
                case,
                f"{label_prefix}_empty_{m}",
                nx.NetworkXPointlessConcept,
                partial(nx.average_shortest_path_length, G, weight=w_arg, method=m),
            )
            if err:
                diffs.append(err)
        return diffs

    if n == 1:
        u0 = nodes[0]
        neg_loop = False
        if w_arg is not None and u0 in G[u0]:
            eff_a, _, neg_loop = _fw_effective_edges(G, nodes, w_arg)
            _ = eff_a
        for m in methods_all:
            if neg_loop and m != "unweighted":
                exp_e: type[BaseException] = (
                    ValueError if m == "dijkstra" else nx.NetworkXUnbounded
                )
                err = _expect_exc(
                    case,
                    f"{label_prefix}_n1_negloop_{m}",
                    exp_e,
                    partial(nx.average_shortest_path_length, G, weight=w_arg, method=m),
                )
                if err:
                    diffs.append(err)
            else:
                with _float_op_trap(use_trap and m != "floyd-warshall-numpy"):
                    got = nx.average_shortest_path_length(G, weight=w_arg, method=m)
                if got != 0:
                    diffs.append(
                        _make_discrepancy(case, f"{label_prefix}_n1_{m}", 0, got)
                    )
        return diffs

    # Check raw connectivity first (matches NetworkX contract).
    raw_conn = nx.is_strongly_connected(G) if G.is_directed() else nx.is_connected(G)
    if not raw_conn:
        for m in methods_all:
            err = _expect_exc(
                case,
                f"{label_prefix}_disc_{m}",
                nx.NetworkXError,
                partial(nx.average_shortest_path_length, G, weight=w_arg, method=m),
            )
            if err:
                diffs.append(err)
        return diffs

    if w_arg is None:
        eff_adj: dict[Any, dict[Any, Any]] = {
            u: {v: 1 for v in G[u] if v != u} for u in nodes
        }
        nan_edges: dict[tuple[Any, Any], Any] = {}
        has_neg_sl = False
    else:
        eff_adj, nan_edges, has_neg_sl = _fw_effective_edges(G, nodes, w_arg)

    # Effective graph might be disconnected after callable hiding.
    H_eff = nx.DiGraph() if (G.is_directed() or callable(w_arg)) else nx.Graph()
    H_eff.add_nodes_from(nodes)
    for u, nbrs in eff_adj.items():
        for v in nbrs:
            H_eff.add_edge(u, v)
    eff_conn = (
        nx.is_strongly_connected(H_eff)
        if H_eff.is_directed()
        else nx.is_connected(H_eff)
    )
    if not eff_conn:
        for m in methods_all:
            err = _expect_exc(
                case,
                f"{label_prefix}_eff_disc_{m}",
                nx.NetworkXError,
                partial(nx.average_shortest_path_length, G, weight=w_arg, method=m),
            )
            if err:
                diffs.append(err)
        return diffs

    has_neg_cyc, exp_dist = _exact_bf_all_pairs(
        nodes, eff_adj, nan_edges, has_neg_sl, use_wide_dec=use_wide_dec
    )
    if has_neg_cyc:
        for m in methods_all:
            if m in ("bellman-ford", "floyd-warshall", "floyd-warshall-numpy"):
                err = _expect_exc(
                    case,
                    f"{label_prefix}_negcyc_{m}",
                    nx.NetworkXUnbounded,
                    partial(nx.average_shortest_path_length, G, weight=w_arg, method=m),
                )
                if err:
                    diffs.append(err)
        return diffs

    denom = n * (n - 1)
    if use_wide_dec:
        with _wide_dec_ctx():
            total_w: Any = Decimal(0)
            for u in nodes:
                for v in nodes:
                    if u != v:
                        total_w += exp_dist[u][v]
            exp_avg: Any = total_w / Decimal(denom)
    else:
        total_w = Fraction(0)
        for u in nodes:
            for v in nodes:
                if u != v:
                    if not _is_finite(exp_dist[u][v]):
                        return diffs
                    total_w += exp_dist[u][v]
        exp_avg = total_w / Fraction(denom)

    for m in methods_all:
        trap_here = use_trap and m != "floyd-warshall-numpy"
        with _float_op_trap(trap_here):
            got = nx.average_shortest_path_length(G, weight=w_arg, method=m)
        if m == "floyd-warshall-numpy" or (
            isinstance(got, float) and _is_finite(exp_avg)
        ):
            exp_cmp: Any = _scalar_to_float_saturated(exp_avg)
            ok = _num_close(got, exp_cmp, rel_tol=1e-9, abs_tol=1e-12)
        else:
            ok = _num_close(got, exp_avg, rel_tol=1e-9, abs_tol=1e-12)
        if not ok:
            diffs.append(_make_discrepancy(case, f"{label_prefix}_{m}", exp_avg, got))
    return diffs


def _enumerate_simple_undir_cycles(G: nx.Graph, nodes: list[Any]) -> list[list[Any]]:
    """Enumerate all simple undirected cycles of length >= 3 in loop-free simple ``G``."""
    n = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    adj: list[list[int]] = [
        sorted(idx_map[v] for v in G[nodes[i]] if v != nodes[i]) for i in range(n)
    ]
    cycles: list[list[Any]] = []
    for start in range(n):
        path = [start]
        visited = 1 << start

        def _dfs(cur: int) -> None:
            for nxt in adj[cur]:
                if nxt < start:
                    continue
                if nxt == start and len(path) >= 3:
                    # Canonical direction: path[1] < path[-1] avoids reversed duplicates.
                    if path[1] < path[-1]:
                        cycles.append([nodes[k] for k in path])
                elif not (visited & (1 << nxt)):
                    path.append(nxt)
                    _dfs_step(nxt, visited | (1 << nxt))
                    path.pop()

        def _dfs_step(cur: int, vis: int) -> None:
            for nxt in adj[cur]:
                if nxt < start:
                    continue
                if nxt == start and len(path) >= 3:
                    if path[1] < path[-1]:
                        cycles.append([nodes[k] for k in path])
                elif not (vis & (1 << nxt)):
                    path.append(nxt)
                    _dfs_step(nxt, vis | (1 << nxt))
                    path.pop()

        _dfs(start)
    return cycles


def _exact_mcb_gf2(
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    use_wide_dec: bool,
) -> tuple[int, tuple[int, Any], dict[frozenset[Any], int]]:
    """Exact GF(2) greedy-matroid Minimum Cycle Basis oracle for simple undirected ``G``.

    Returns ``(expected_rank, (opt_inf_cnt, opt_fin_sum), edge_index_map)``
    for the loop-free part of ``G``.
    """
    edge_idx: dict[frozenset[Any], int] = {}
    edge_w: list[tuple[int, Any]] = []
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        ek = frozenset((u, v))
        if ek in edge_idx:
            continue
        edge_idx[ek] = len(edge_w)
        raw = 1 if w_key is None else d.get(w_key, 1)
        if _is_pos_inf(raw):
            edge_w.append((1, Decimal(0) if use_wide_dec else Fraction(0)))
        elif use_wide_dec:
            with _wide_dec_ctx():
                edge_w.append((0, _to_wide_decimal(raw)))
        else:
            edge_w.append((0, _to_fraction(raw)))

    m_lf = len(edge_w)
    if m_lf == 0:
        return 0, (0, Decimal(0) if use_wide_dec else Fraction(0)), edge_idx

    H_lf = nx.Graph()
    H_lf.add_nodes_from(nodes)
    for u, v in G.edges():
        if u != v:
            H_lf.add_edge(u, v)
    nu = m_lf - len(nodes) + nx.number_connected_components(H_lf)
    if nu == 0:
        return 0, (0, Decimal(0) if use_wide_dec else Fraction(0)), edge_idx

    all_cycs = _enumerate_simple_undir_cycles(H_lf, nodes)
    scored: list[tuple[tuple[int, Any], int]] = []
    for cyc in all_cycs:
        mask = 0
        c_inf = 0
        c_fin: Any = Decimal(0) if use_wide_dec else Fraction(0)
        for a, b in nx.utils.pairwise(cyc, cyclic=True):
            ei = edge_idx[frozenset((a, b))]
            mask |= 1 << ei
            wi, wf = edge_w[ei]
            c_inf += wi
            if use_wide_dec:
                with _wide_dec_ctx():
                    c_fin += wf
            else:
                c_fin += wf
        scored.append(((c_inf, c_fin), mask))

    scored.sort(key=lambda item: item[0])
    pivots: dict[int, int] = {}
    opt_inf = 0
    opt_fin: Any = Decimal(0) if use_wide_dec else Fraction(0)
    for (ci, cf), mask in scored:
        x = mask
        while x:
            bl = x.bit_length()
            piv = pivots.get(bl)
            if piv is None:
                pivots[bl] = x
                opt_inf += ci
                if use_wide_dec:
                    with _wide_dec_ctx():
                        opt_fin += cf
                else:
                    opt_fin += cf
                break
            x ^= piv
        if len(pivots) == nu:
            break
    return nu, (opt_inf, opt_fin), edge_idx


def _check_mcb_graph(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    *,
    label_prefix: str,
    use_trap: bool,
    use_wide_dec: bool,
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    selfloop_nodes = {u for u in nodes if G.has_edge(u, u)}
    nu, (exp_inf, exp_fin), edge_idx = _exact_mcb_gf2(G, nodes, w_key, use_wide_dec)

    with _float_op_trap(use_trap):
        got_basis = nx.minimum_cycle_basis(G, weight=w_key)

    expected_total_len = nu + len(selfloop_nodes)
    if len(got_basis) != expected_total_len:
        diffs.append(
            _make_discrepancy(
                case, f"{label_prefix}_len", expected_total_len, len(got_basis)
            )
        )
        return diffs

    got_loops: set[Any] = set()
    pivots: dict[int, int] = {}
    got_inf = 0
    got_fin: Any = Decimal(0) if use_wide_dec else Fraction(0)
    for cyc in got_basis:
        if len(cyc) == 1:
            u0 = cyc[0]
            if u0 not in selfloop_nodes or u0 in got_loops:
                diffs.append(
                    _make_discrepancy(
                        case, f"{label_prefix}_selfloop", selfloop_nodes, cyc
                    )
                )
                return diffs
            got_loops.add(u0)
            continue
        if len(cyc) < 3 or len(set(cyc)) != len(cyc):
            diffs.append(
                _make_discrepancy(
                    case, f"{label_prefix}_simple_cycle", "simple cycle len>=3", cyc
                )
            )
            return diffs
        mask = 0
        for a, b in nx.utils.pairwise(cyc, cyclic=True):
            ek = frozenset((a, b))
            ei = edge_idx.get(ek)
            if ei is None:
                diffs.append(
                    _make_discrepancy(case, f"{label_prefix}_edge", "edge in G", (a, b))
                )
                return diffs
            mask |= 1 << ei
            raw = 1 if w_key is None else G[a][b].get(w_key, 1)
            if _is_pos_inf(raw):
                got_inf += 1
            elif use_wide_dec:
                with _wide_dec_ctx():
                    got_fin += _to_wide_decimal(raw)
            else:
                got_fin += _to_fraction(raw)

        # Verify linear independence over GF(2).
        x = mask
        while x:
            bl = x.bit_length()
            piv = pivots.get(bl)
            if piv is None:
                pivots[bl] = x
                break
            x ^= piv
        else:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label_prefix}_gf2_independent",
                    "linearly independent",
                    got_basis,
                )
            )
            return diffs

    if got_loops != selfloop_nodes or len(pivots) != nu:
        diffs.append(
            _make_discrepancy(
                case,
                f"{label_prefix}_rank",
                (selfloop_nodes, nu),
                (got_loops, len(pivots)),
            )
        )
        return diffs

    if (got_inf, got_fin) != (exp_inf, exp_fin):
        diffs.append(
            _make_discrepancy(
                case,
                f"{label_prefix}_opt_weight",
                (exp_inf, exp_fin),
                (got_inf, got_fin),
            )
        )
    return diffs


def _canon_cycle(cyc: list[Any], is_directed: bool) -> tuple[Any, ...]:
    """Canonical representation of an elementary circuit up to rotation (and reversal)."""
    if len(cyc) <= 1:
        return tuple(cyc)
    keys = [total_order_key(u) for u in cyc]
    min_i = min(range(len(cyc)), key=lambda i: keys[i])
    rot = tuple(cyc[min_i:] + cyc[:min_i])
    if is_directed or len(cyc) == 2:
        return rot
    rev = list(reversed(cyc))
    rev_keys = [total_order_key(u) for u in rev]
    rev_i = min(range(len(rev)), key=lambda i: rev_keys[i])
    rot_rev = tuple(rev[rev_i:] + rev[:rev_i])
    return (
        rot
        if tuple(total_order_key(u) for u in rot)
        <= tuple(total_order_key(u) for u in rot_rev)
        else rot_rev
    )


def _exact_simple_cycles(
    G: nx.Graph,
    nodes: list[Any],
    length_bound: int | None,
) -> set[tuple[Any, ...]]:
    """Independent elementary-circuit enumerator for all 4 NetworkX graph classes."""
    if length_bound is not None and length_bound < 1:
        return set()
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    out: set[tuple[Any, ...]] = set()

    # Length 1: self-loops.
    for u in nodes:
        if u in G[u]:
            out.add((u,))
    if length_bound is not None and length_bound < 2:
        return out

    # Length 2: digons (directed) or parallel edges (undirected multigraph).
    if is_dir:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                if v in G[u] and u in G[v]:
                    out.add(_canon_cycle([u, v], True))
    elif is_multi:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                if v in G[u] and len(G[u][v]) > 1:
                    out.add(_canon_cycle([u, v], False))
    if length_bound is not None and length_bound < 3:
        return out

    # Length >= 3 on underlying simple loop-free graph.
    n = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    adj: list[list[int]] = [
        sorted(idx_map[v] for v in G[nodes[i]] if v != nodes[i]) for i in range(n)
    ]
    max_len = n if length_bound is None else min(n, length_bound)
    for start in range(n):
        path = [start]

        def _dfs(cur: int, vis: int) -> None:
            for nxt in adj[cur]:
                if nxt < start:
                    continue
                if nxt == start:
                    if len(path) >= 3:
                        if is_dir or path[1] < path[-1]:
                            out.add(_canon_cycle([nodes[k] for k in path], is_dir))
                elif len(path) < max_len and not (vis & (1 << nxt)):
                    path.append(nxt)
                    _dfs(nxt, vis | (1 << nxt))
                    path.pop()

        _dfs(start, 1 << start)
    return out


def _check_sp_cycles(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    """Group 3: Floyd-Warshall (4 variants), average_shortest_path_length, MCB, simple_cycles."""
    diffs: list[OracleDiscrepancy] = []
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    # 3A. All 4 Floyd-Warshall variants + reconstruct_path vs exact BF oracle.
    w_fw: str | Callable[..., Any] = (
        case.weight_arg if case.weight_arg is not None else "weight"
    )
    fw_mixed_dec_flt = meta["has_decimal"] and meta["has_float"]
    run_fw_case = (
        case.case_index < 24
        or case.case_index % 2 == 0
        or meta["weight_regime"]
        in (
            "inf_nan_extreme",
            "snan_detour",
            "extreme_1e308",
            "absorption_1e16",
            "decimal_only",
            "decimal_extreme_5000",
            "decimal_fraction_mix",
            "huge_exact_float_mix",
            "callable_hiding",
        )
    )
    if run_fw_case and not fw_mixed_dec_flt:
        use_trap = (
            meta["has_decimal"] and not meta["has_float"] and not meta["has_snan"]
        )
        exact_path_len = not (
            meta["weight_regime"] == "absorption_1e16" and not meta["has_negative"]
        )
        diffs.extend(
            _check_floyd_warshall_all_four(
                case,
                G,
                nodes,
                w_fw,
                label_prefix=f"fw({meta['weight_regime']})",
                use_trap=use_trap,
                use_wide_dec=meta["has_huge_dec"],
                exact_path_len=exact_path_len,
            )
        )

    # Curated NaN / sNaN direct edge beaten by finite / neg / -inf / overflow detours
    # + unreachable NaN / sNaN preservation under FloatOperation trap.
    if case.case_index == 14:
        for nan_lbl, nan_val, trap_nan in (
            ("float_nan", float("nan"), False),
            ("dec_snan", Decimal("sNaN"), False),
        ):
            # (a) Finite detour beats direct NaN; (2, 3) unreachable NaN preserved.
            G_fin = nx.DiGraph()
            G_fin.add_edge(0, 1, weight=1)
            G_fin.add_edge(1, 2, weight=2)
            G_fin.add_edge(0, 2, weight=nan_val)
            G_fin.add_edge(2, 3, weight=nan_val)
            diffs.extend(
                _check_floyd_warshall_all_four(
                    case,
                    G_fin,
                    [0, 1, 2, 3],
                    "weight",
                    label_prefix=f"fw_curated_{nan_lbl}_fin_detour",
                    use_trap=trap_nan,
                    use_wide_dec=False,
                )
            )
            # (b) Negative detour & -inf detour beat direct NaN (DAG, no neg cycle).
            G_neg = nx.DiGraph()
            G_neg.add_edge(0, 1, weight=-3.0)
            G_neg.add_edge(1, 2, weight=1.0)
            G_neg.add_edge(0, 2, weight=nan_val)
            G_neg.add_edge(2, 3, weight=float("-inf"))
            G_neg.add_edge(0, 3, weight=nan_val)
            diffs.extend(
                _check_floyd_warshall_all_four(
                    case,
                    G_neg,
                    [0, 1, 2, 3],
                    "weight",
                    label_prefix=f"fw_curated_{nan_lbl}_neg_neginf_detour",
                    use_trap=False,
                    use_wide_dec=False,
                )
            )
            # (c) Overflowing finite detour (1e308 + 1e308) beats direct NaN!
            G_ovf = nx.DiGraph()
            G_ovf.add_edge(0, 1, weight=1e308)
            G_ovf.add_edge(1, 2, weight=1e308)
            G_ovf.add_edge(0, 2, weight=nan_val)
            diffs.extend(
                _check_floyd_warshall_all_four(
                    case,
                    G_ovf,
                    [0, 1, 2],
                    "weight",
                    label_prefix=f"fw_curated_{nan_lbl}_overflow_detour",
                    use_trap=False,
                    use_wide_dec=False,
                )
            )

    # 3B. average_shortest_path_length across all 4 methods + unweighted.
    run_aspl_case = (
        case.case_index < 24
        or case.case_index % 2 == 0
        or meta["weight_regime"]
        in (
            "extreme_1e308",
            "huge_exact_float_mix",
            "decimal_only",
            "callable_hiding",
        )
    )
    if (
        run_aspl_case
        and not meta["has_nan"]
        and not meta["has_inf"]
        and not (meta["has_decimal"] and meta["has_float"])
        and not (meta["has_decimal"] and meta["has_fraction"])
    ):
        use_trap_aspl = meta["has_decimal"] and not meta["has_float"]
        diffs.extend(
            _check_aspl_all_methods(
                case,
                G,
                nodes,
                case.weight_arg,
                label_prefix=f"aspl({meta['weight_regime']})",
                use_trap=use_trap_aspl,
                has_negative=meta["has_negative"],
                use_wide_dec=meta["has_huge_dec"],
            )
        )

    # Curated ASPL checks (Bug #6 Decimal Bellman-Ford under trap, 10**400+1.0,
    # Fraction(10**400)+1.0, 1e308+1e-308, callable hiding on MultiDiGraph).
    if case.case_index == 16:
        for lbl_s, big_v, small_v, trap_s in (
            ("int1e400_flt", 10**400, 1.0, False),
            ("frac1e400_flt", Fraction(10**400, 1), 1.0, False),
            ("1e308_1e_neg308", 1e308, 1e-308, False),
            ("decimal_trap", Decimal("1.5"), Decimal("0.25"), True),
        ):
            Gs = nx.MultiGraph()
            Gs.add_edge(0, 1, weight=big_v)
            Gs.add_edge(0, 1, weight=big_v)
            Gs.add_edge(1, 2, weight=small_v)
            Gs.add_edge(2, 0, weight=small_v)
            diffs.extend(
                _check_aspl_all_methods(
                    case,
                    Gs,
                    [0, 1, 2],
                    "weight",
                    label_prefix=f"aspl_curated_{lbl_s}",
                    use_trap=trap_s,
                    has_negative=False,
                    use_wide_dec=False,
                )
            )

    # 3C. minimum_cycle_basis vs exact GF(2) greedy-matroid cycle-space oracle.
    if is_dir or is_multi:
        if case.case_index < 24 or case.case_index % 8 == 0:
            err = _expect_exc(
                case,
                "mcb_notimpl",
                nx.NetworkXNotImplemented,
                lambda: nx.minimum_cycle_basis(G),
            )
            if err:
                diffs.append(err)
    else:
        if not callable(case.weight_arg) and not meta["has_nan"]:
            if meta["has_negative"]:
                # Negative weight on self-loop or inside a biconnected block (len>=3) -> ValueError.
                has_neg_sl = any(
                    G[u][u].get(w_key, 1) < 0
                    for u in nodes
                    if w_key is not None and G.has_edge(u, u)
                )
                H_lf = nx.Graph((u, v) for u, v in G.edges() if u != v)
                has_neg_bic = False
                if w_key is not None:
                    for bcc in nx.biconnected_components(H_lf):
                        if len(bcc) >= 3:
                            sub_b = G.subgraph(bcc)
                            if any(
                                d.get(w_key, 1) < 0
                                for u, v, d in sub_b.edges(data=True)
                                if u != v
                            ):
                                has_neg_bic = True
                                break
                if has_neg_sl or has_neg_bic:
                    err = _expect_exc(
                        case,
                        "mcb_neg_weight_err",
                        ValueError,
                        lambda: nx.minimum_cycle_basis(G, weight=w_key),
                    )
                    if err:
                        diffs.append(err)
            elif not (meta["has_decimal"] and meta["has_float"]):
                use_trap_mcb = meta["has_decimal"] and not meta["has_float"]
                diffs.extend(
                    _check_mcb_graph(
                        case,
                        G,
                        nodes,
                        w_key,
                        label_prefix=f"mcb({meta['weight_regime']})",
                        use_trap=use_trap_mcb,
                        use_wide_dec=meta["has_huge_dec"],
                    )
                )

    # Curated MCB checks (Bug #7: 1e308++inf, 1e18/Decimal 1e30/Decimal 1e5000 absorption,
    # Fraction(10**400)+1.0, Decimal+Fraction under FloatOperation trap).
    if case.case_index == 6:
        for lbl_k4, big_k, s12, s13, s23, trap_k, wide_k in (
            ("1e18_flt", 1e18, 50.0, 1.0, 2.0, False, False),
            (
                "dec1e30",
                Decimal("1e30"),
                Decimal("50"),
                Decimal("1"),
                Decimal("2"),
                True,
                False,
            ),
            (
                "dec1e5000",
                Decimal("1e5000"),
                Decimal("50"),
                Decimal("1"),
                Decimal("2"),
                True,
                True,
            ),
        ):
            Gk4 = nx.Graph(
                [
                    (0, 1, {"weight": big_k}),
                    (0, 2, {"weight": big_k}),
                    (0, 3, {"weight": big_k}),
                    (1, 2, {"weight": s12}),
                    (1, 3, {"weight": s13}),
                    (2, 3, {"weight": s23}),
                ]
            )
            diffs.extend(
                _check_mcb_graph(
                    case,
                    Gk4,
                    [0, 1, 2, 3],
                    "weight",
                    label_prefix=f"mcb_curated_{lbl_k4}",
                    use_trap=trap_k,
                    use_wide_dec=wide_k,
                )
            )
    if case.case_index == 7:
        for lbl_d, w01, w12, w20, w03, w32, trap_d in (
            ("1e308_inf", 1e308, 1e308, float("inf"), 1e308, 1.0, False),
            (
                "frac1e400_flt",
                Fraction(10**400, 1),
                Fraction(10**400, 1),
                1.0,
                Fraction(10**400, 1),
                1.0,
                False,
            ),
            (
                "dec_frac",
                Decimal("1.5"),
                Fraction(1, 3),
                Fraction(1, 2),
                Decimal("2.5"),
                Fraction(1, 6),
                True,
            ),
        ):
            Gd = nx.Graph(
                [
                    (0, 1, {"weight": w01}),
                    (1, 2, {"weight": w12}),
                    (2, 0, {"weight": w20}),
                    (0, 3, {"weight": w03}),
                    (3, 2, {"weight": w32}),
                ]
            )
            diffs.extend(
                _check_mcb_graph(
                    case,
                    Gd,
                    [0, 1, 2, 3],
                    "weight",
                    label_prefix=f"mcb_curated_{lbl_d}",
                    use_trap=trap_d,
                    use_wide_dec=False,
                )
            )

    # 3D. simple_cycles(length_bound=...) vs exact elementary-circuit enumerator.
    bounds_base: tuple[int | None, ...] = (
        (None, 0, 1, 2, 3, 4)
        if case.case_index < 24
        else (None, (case.case_index % 3) + 1)
    )
    for b_int in bounds_base:
        raw_cycs = list(nx.simple_cycles(G, length_bound=b_int))
        canon_list = [_canon_cycle(c, is_dir) for c in raw_cycs]
        exp_set = _exact_simple_cycles(G, nodes, b_int)
        if len(canon_list) != len(set(canon_list)):
            diffs.append(
                _make_discrepancy(
                    case, f"simple_cycles_dups(b={b_int})", "no duplicates", raw_cycs
                )
            )
        elif set(canon_list) != exp_set:
            diffs.append(
                _make_discrepancy(
                    case, f"simple_cycles(b={b_int})", exp_set, set(canon_list)
                )
            )

    if case.case_index in (0, 2, 3, 4, 15, 17, 19, 22) or case.case_index % 15 == 0:
        # Huge & non-int length_bounds (NEVER call repr() on 10**50000!).
        exp_unbounded = _exact_simple_cycles(G, nodes, None)
        exp_b2 = _exact_simple_cycles(G, nodes, 2)
        exp_b3 = _exact_simple_cycles(G, nodes, 3)
        special_bounds: tuple[tuple[str, Any, set[tuple[Any, ...]], bool], ...] = (
            ("dec_1e50000", Decimal("1e50000"), exp_unbounded, True),
            ("frac_1e50000", Fraction(10**50000, 1), exp_unbounded, False),
            ("dec_2_9", Decimal("2.9"), exp_b2, True),
            ("u8_3", np.uint8(3), exp_b3, False),
            ("float_inf", float("inf"), exp_unbounded, False),
            ("dec_inf", Decimal("Infinity"), exp_unbounded, True),
        )
        for b_lbl, b_obj, b_exp, trap_b in special_bounds:
            with _float_op_trap(trap_b):
                got_b = {
                    _canon_cycle(c, is_dir)
                    for c in nx.simple_cycles(G, length_bound=b_obj)
                }
            if got_b != b_exp:
                diffs.append(
                    _make_discrepancy(case, f"simple_cycles_{b_lbl}", b_exp, got_b)
                )
        bad_bounds: tuple[tuple[str, Any, bool], ...] = (
            ("neg1", -1, False),
            ("nan", float("nan"), False),
            ("dec_nan", Decimal("NaN"), True),
            ("dec_snan", Decimal("sNaN"), True),
            ("dec_neg", Decimal("-0.1"), True),
            ("frac_neg", Fraction(-1, 2), False),
        )
        for b_lbl, b_bad, trap_b in bad_bounds:
            with _float_op_trap(trap_b):
                err = _expect_exc(
                    case,
                    f"simple_cycles_bad_{b_lbl}",
                    ValueError,
                    lambda: list(nx.simple_cycles(G, length_bound=b_bad)),
                )
                if err:
                    diffs.append(err)

    return diffs


# ---------------------------------------------------------------------------
# Group 4: Tournament, Min-Cost Flow & All 6 Max-Flow Solvers
# ---------------------------------------------------------------------------


def _bfs_reachable(G: nx.Graph, s: Any, t: Any) -> bool:
    if s == t:
        return True
    seen = {s}
    q: deque[Any] = deque([s])
    while q:
        u = q.popleft()
        for v in G[u]:
            if v == t:
                return True
            if v not in seen:
                seen.add(v)
                q.append(v)
    return False


def _verify_min_cost_flow_cert(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    flow_cost: Any,
    flow_dict: dict[Any, Any],
    *,
    label: str,
    demand: str = "demand",
    capacity: str = "capacity",
    weight: str = "weight",
) -> list[OracleDiscrepancy]:
    """Verify feasibility, exact cost, and Klein negative-cycle optimality certificate."""
    diffs: list[OracleDiscrepancy] = []
    is_multi = G.is_multigraph()
    balance: dict[Any, Fraction] = {u: Fraction(0) for u in nodes}
    total_cost = Fraction(0)
    res_edges: list[tuple[Any, Any, Fraction]] = []

    for u, v, k, d in _iter_edges(G):
        raw_cap = d.get(capacity, math.inf)
        cap_is_inf = _is_pos_inf(raw_cap)
        cap_f = None if cap_is_inf else _to_fraction(raw_cap)
        w_f = _to_fraction(d.get(weight, 0))
        if is_multi:
            f_raw = flow_dict[u][v][k]
        else:
            f_raw = flow_dict[u][v]
        f_f = _to_fraction(f_raw)
        if f_f < 0 or (cap_f is not None and f_f > cap_f):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label}_cap_bounds({u!r},{v!r})",
                    f"0 <= f <= {cap_f}",
                    f_f,
                )
            )
            return diffs
        balance[u] -= f_f
        balance[v] += f_f
        total_cost += f_f * w_f

        # Residual arcs for Klein's negative-cycle optimality criterion.
        if cap_f is None or f_f < cap_f:
            res_edges.append((u, v, w_f))
        if f_f > 0:
            res_edges.append((v, u, -w_f))

    # Flow conservation: inflow - outflow == demand.
    for u in nodes:
        exp_dem = _to_fraction(G.nodes[u].get(demand, 0))
        if balance[u] != exp_dem:
            diffs.append(
                _make_discrepancy(
                    case, f"{label}_conservation({u!r})", exp_dem, balance[u]
                )
            )
            return diffs

    # Exact flow cost agreement + cost_of_flow parity.
    if _to_fraction(flow_cost) != total_cost:
        diffs.append(_make_discrepancy(case, f"{label}_cost", total_cost, flow_cost))
        return diffs
    cof = nx.cost_of_flow(G, flow_dict, weight=weight)
    if _to_fraction(cof) != total_cost:
        diffs.append(_make_discrepancy(case, f"{label}_cost_of_flow", total_cost, cof))
        return diffs

    # Klein's Theorem: optimal iff residual network has NO negative directed cycle!
    for a, b, w_ab in res_edges:
        if a == b and w_ab < 0:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label}_residual_neg_selfloop({a!r})",
                    "no negative residual cycle",
                    (a, a, w_ab),
                )
            )
            return diffs
    dist_r: dict[Any, Fraction] = {u: Fraction(0) for u in nodes}
    n = len(nodes)
    for _ in range(max(0, n - 1)):
        changed = False
        for a, b, w_ab in res_edges:
            cand = dist_r[a] + w_ab
            if cand < dist_r[b]:
                dist_r[b] = cand
                changed = True
        if not changed:
            break
    for a, b, w_ab in res_edges:
        if dist_r[a] + w_ab < dist_r[b]:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{label}_residual_neg_cycle",
                    "no negative residual cycle (Klein optimality)",
                    f"arc ({a!r}->{b!r}, w={w_ab}) relaxes residual potential",
                )
            )
            return diffs
    return diffs


def _exact_min_cost_flow_status(
    G: nx.Graph,
    nodes: list[Any],
    *,
    demand: str = "demand",
    capacity: str = "capacity",
    weight: str = "weight",
) -> str:
    """Independent exact feasibility/unboundedness oracle for ``n <= 6`` digraphs.

    Returns one of:
    - ``"unfeasible"``: ``sum(demands) != 0``, any arc has negative capacity,
      or Gale's Supply-Demand cut fails with no uncapacitated negative cycle
      (both ``network_simplex`` and ``capacity_scaling`` must raise
      ``NetworkXUnfeasible``).
    - ``"unbounded"``: demands are feasible (Gale cut holds) and an
      infinite-capacity negative-cost cycle (including a negative self-loop)
      exists (both solvers must raise ``NetworkXUnbounded``).
    - ``"unfeasible_unbounded_split"``: ``sum(demands) == 0``, all capacities
      ``>= 0``, Gale's Supply-Demand cut fails, AND an infinite-capacity
      negative-cost cycle exists. Per NetworkX's documented precedence split
      (``test_mincost.py::test_negcycle_infcap``), ``network_simplex`` must
      raise ``NetworkXUnfeasible`` while ``capacity_scaling`` must raise
      ``NetworkXUnbounded``.
    - ``"ok"``: feasible and bounded (both solvers must succeed).
    """
    n = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    demands = [_to_fraction(G.nodes[u].get(demand, 0)) for u in nodes]
    if sum(demands, Fraction(0)) != 0:
        return "unfeasible"

    arcs: list[tuple[int, int, Fraction | None]] = []
    uncap_min_w: dict[tuple[int, int], Fraction] = {}
    for u, v, _, d in _iter_edges(G):
        raw_cap = d.get(capacity, math.inf)
        if _is_neg_inf(raw_cap):
            return "unfeasible"
        cap_is_inf = _is_pos_inf(raw_cap)
        if cap_is_inf:
            cap_f: Fraction | None = None
        else:
            cap_f = _to_fraction(raw_cap)
            if cap_f < 0:
                return "unfeasible"
        iu, iv = idx_map[u], idx_map[v]
        if cap_is_inf:
            w_f = _to_fraction(d.get(weight, 0))
            key = (iu, iv)
            if key not in uncap_min_w or w_f < uncap_min_w[key]:
                uncap_min_w[key] = w_f
            if iu != iv:
                arcs.append((iu, iv, None))
        elif iu != iv and cap_f is not None and cap_f > 0:
            arcs.append((iu, iv, cap_f))

    # (a) Gale's Supply-Demand Theorem over all non-empty proper subsets T of V.
    gale_unfeasible = False
    for mask in range(1, (1 << n) - 1):
        dem_t = Fraction(0)
        for i in range(n):
            if mask & (1 << i):
                dem_t += demands[i]
        if dem_t <= 0:
            continue
        cap_in = Fraction(0)
        has_inf_in = False
        for iu, iv, c_f in arcs:
            if not (mask & (1 << iu)) and (mask & (1 << iv)):
                if c_f is None:
                    has_inf_in = True
                    break
                cap_in += c_f
        if not has_inf_in and cap_in < dem_t:
            gale_unfeasible = True
            break

    # (b) Negative-cost cycle on capacity == +inf arcs via exact Fraction Bellman-Ford.
    has_neg_uncap_cycle = False
    if uncap_min_w:
        for (iu, iv), w_f in uncap_min_w.items():
            if iu == iv and w_f < 0:
                has_neg_uncap_cycle = True
                break
        if not has_neg_uncap_cycle:
            uncap_edges = [
                (iu, iv, w_f) for (iu, iv), w_f in uncap_min_w.items() if iu != iv
            ]
            if uncap_edges:
                dist = [Fraction(0)] * n
                for _ in range(max(0, n - 1)):
                    changed = False
                    for iu, iv, w_f in uncap_edges:
                        cand = dist[iu] + w_f
                        if cand < dist[iv]:
                            dist[iv] = cand
                            changed = True
                    if not changed:
                        break
                for iu, iv, w_f in uncap_edges:
                    if dist[iu] + w_f < dist[iv]:
                        has_neg_uncap_cycle = True
                        break

    if gale_unfeasible and has_neg_uncap_cycle:
        return "unfeasible_unbounded_split"
    if gale_unfeasible:
        return "unfeasible"
    if has_neg_uncap_cycle:
        return "unbounded"
    return "ok"


def _check_min_cost_flow_graph(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    *,
    label_prefix: str,
    use_trap: bool,
    run_cap_scaling: bool,
) -> list[OracleDiscrepancy]:
    """Compare network_simplex vs capacity_scaling (Binary/Pairing) + exact oracles."""
    diffs: list[OracleDiscrepancy] = []
    exp_status: str | None = (
        _exact_min_cost_flow_status(G, nodes) if len(nodes) <= 6 else None
    )
    solvers: list[tuple[str, Callable[..., Any]]] = [
        ("network_simplex", nx.network_simplex),
    ]
    if run_cap_scaling:
        solvers.append(
            ("cap_scaling_bin", partial(nx.capacity_scaling, heap=BinaryHeap))
        )
        solvers.append(
            ("cap_scaling_pair", partial(nx.capacity_scaling, heap=PairingHeap))
        )

    outcomes: list[tuple[str, str, Any]] = []
    for s_lbl, s_fn in solvers:
        try:
            with _float_op_trap(use_trap):
                fc, fd = s_fn(G)
        except nx.NetworkXUnfeasible:
            outcomes.append((s_lbl, "unfeasible", None))
        except nx.NetworkXUnbounded:
            outcomes.append((s_lbl, "unbounded", None))
        else:
            outcomes.append((s_lbl, "ok", (fc, fd)))

    if exp_status is not None:
        for s_lbl, st, _ in outcomes:
            if exp_status == "unfeasible_unbounded_split":
                solver_exp = "unfeasible" if s_lbl == "network_simplex" else "unbounded"
            else:
                solver_exp = exp_status
            if st != solver_exp:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{label_prefix}_oracle_status_{s_lbl}",
                        solver_exp,
                        st,
                    )
                )
        if diffs or exp_status == "unfeasible_unbounded_split":
            return diffs

    statuses = {st for _, st, _ in outcomes}
    if len(statuses) != 1:
        diffs.append(
            _make_discrepancy(
                case,
                f"{label_prefix}_solver_status_parity",
                "identical solver status",
                [(lbl, st) for lbl, st, _ in outcomes],
            )
        )
        return diffs

    status = next(iter(statuses))
    if status == "ok":
        costs_frac: list[tuple[str, Fraction]] = []
        for s_lbl, _, payload in outcomes:
            fc, fd = payload
            costs_frac.append((s_lbl, _to_fraction(fc)))
            diffs.extend(
                _verify_min_cost_flow_cert(
                    case, G, nodes, fc, fd, label=f"{label_prefix}_{s_lbl}"
                )
            )
        ref_cost = costs_frac[0][1]
        for s_lbl, c_f in costs_frac[1:]:
            if c_f != ref_cost:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{label_prefix}_cost_parity_{s_lbl}",
                        ref_cost,
                        c_f,
                    )
                )
    return diffs


def _resolve_flow_cap(
    G: nx.Graph, u: Any, v: Any, cap_arg: str | Callable[..., Any]
) -> Any | None:
    """Resolve effective capacity on simple graph edge ``(u, v)``."""
    data = G[u][v]
    if callable(cap_arg):
        val = cap_arg(u, v, data)
        if val is None or _is_nan(val):
            return None
        return _unwrap_scalar(val)
    if cap_arg not in data:
        return math.inf
    raw = data[cap_arg]
    if raw is None or _is_nan(raw):
        return None
    return _unwrap_scalar(raw)


def _exact_min_st_cut(
    G: nx.Graph,
    nodes: list[Any],
    s: Any,
    t: Any,
    cap_arg: str | Callable[..., Any],
    *,
    use_wide_dec: bool,
) -> tuple[bool, Any]:
    """Exact 2^(n-2) brute-force minimum s-t cut capacity on simple ``G``.

    Returns ``(is_unbounded, exact_min_cut_cap)``.
    """
    n = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    s_i, t_i = idx_map[s], idx_map[t]
    is_dir = G.is_directed()

    # Build directed crossing capacities (for undirected graphs, emit both directions).
    arcs: list[tuple[int, int, bool, Any]] = []
    inf_adj: list[list[int]] = [[] for _ in range(n)]
    for u in nodes:
        iu = idx_map[u]
        for v in G[u]:
            if u == v:
                continue
            iv = idx_map[v]
            cap = _resolve_flow_cap(G, u, v, cap_arg)
            if cap is None:
                continue
            if _is_pos_inf(cap):
                arcs.append((iu, iv, True, 0))
                inf_adj[iu].append(iv)
            elif cap > 0:
                if use_wide_dec:
                    with _wide_dec_ctx():
                        arcs.append((iu, iv, False, _to_wide_decimal(cap)))
                else:
                    arcs.append((iu, iv, False, _to_fraction(cap)))
            _ = is_dir

    # Check if an infinite-capacity path exists from s to t -> unbounded!
    seen = {s_i}
    q: deque[int] = deque([s_i])
    while q:
        cur = q.popleft()
        if cur == t_i:
            return True, math.inf
        for nxt in inf_adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)

    other = [i for i in range(n) if i != s_i and i != t_i]
    best: Any = None
    for sub in range(1 << len(other)):
        s_mask = 1 << s_i
        for bit_i, node_i in enumerate(other):
            if sub & (1 << bit_i):
                s_mask |= 1 << node_i
        hit_inf = False
        cut_sum: Any = Decimal(0) if use_wide_dec else Fraction(0)
        for iu, iv, is_inf_a, cval in arcs:
            if (s_mask & (1 << iu)) and not (s_mask & (1 << iv)):
                if is_inf_a:
                    hit_inf = True
                    break
                if use_wide_dec:
                    with _wide_dec_ctx():
                        cut_sum += cval
                else:
                    cut_sum += cval
        if not hit_inf and (best is None or cut_sum < best):
            best = cut_sum
    assert best is not None
    return False, best


def _verify_maxflow_and_mincut_all_six(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    s: Any,
    t: Any,
    cap_arg: str | Callable[..., Any],
    *,
    label_prefix: str,
    use_trap: bool,
    use_wide_dec: bool,
    check_all_mincuts: bool,
) -> list[OracleDiscrepancy]:
    """Run all 6 maxflow solvers and verify flow + min-cut certificates vs exact oracle."""
    diffs: list[OracleDiscrepancy] = []
    unbounded, exp_val = _exact_min_st_cut(
        G, nodes, s, t, cap_arg, use_wide_dec=use_wide_dec
    )
    is_dir = G.is_directed()

    # Pre-resolve exact per-edge capacities once across all 6 solvers.
    cap_hi_map: dict[tuple[Any, Any], Any] = {}
    if use_wide_dec:
        with _wide_dec_ctx():
            for u in nodes:
                for v in G[u]:
                    if u == v:
                        continue
                    cap = _resolve_flow_cap(G, u, v, cap_arg)
                    if cap is not None and _is_pos_inf(cap):
                        cap_hi_map[(u, v)] = None
                    elif cap is None or cap <= 0:
                        cap_hi_map[(u, v)] = Decimal(0)
                    else:
                        cap_hi_map[(u, v)] = _to_wide_decimal(cap)
    else:
        for u in nodes:
            for v in G[u]:
                if u == v:
                    continue
                cap = _resolve_flow_cap(G, u, v, cap_arg)
                if cap is not None and _is_pos_inf(cap):
                    cap_hi_map[(u, v)] = None
                elif cap is None or cap <= 0:
                    cap_hi_map[(u, v)] = Fraction(0)
                else:
                    cap_hi_map[(u, v)] = _to_fraction(cap)

    for solver_idx, (s_lbl, s_fn) in enumerate(_MAXFLOW_SOLVERS):
        if unbounded:
            with _float_op_trap(use_trap):
                err = _expect_exc(
                    case,
                    f"{label_prefix}_{s_lbl}_unbounded",
                    nx.NetworkXUnbounded,
                    partial(nx.maximum_flow, G, s, t, capacity=cap_arg, flow_func=s_fn),
                )
            if err:
                diffs.append(err)
            continue

        with _float_op_trap(use_trap):
            flow_val, flow_dict = nx.maximum_flow(
                G, s, t, capacity=cap_arg, flow_func=s_fn
            )
        if not _num_close(flow_val, exp_val, exact=True):
            diffs.append(
                _make_discrepancy(
                    case, f"{label_prefix}_{s_lbl}_val", exp_val, flow_val
                )
            )
            return diffs

        # Verify flow feasibility & conservation certificate on flow_dict!
        net_in: dict[Any, Any] = {
            u: (Decimal(0) if use_wide_dec else Fraction(0)) for u in nodes
        }
        if use_wide_dec:
            with _wide_dec_ctx():
                for u in nodes:
                    fd_u = flow_dict[u]
                    for v in G[u]:
                        if u == v:
                            continue
                        f_e: Any = _to_wide_decimal(fd_u.get(v, 0))
                        cap_hi = cap_hi_map[(u, v)]
                        if f_e < 0 or (cap_hi is not None and f_e > cap_hi):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"{label_prefix}_{s_lbl}_cap({u!r},{v!r})",
                                    f"[0, {cap_hi}]",
                                    f_e,
                                )
                            )
                            return diffs
                        net_in[u] -= f_e
                        net_in[v] += f_e
        else:
            for u in nodes:
                fd_u = flow_dict[u]
                for v in G[u]:
                    if u == v:
                        continue
                    f_e = _to_fraction(fd_u.get(v, 0))
                    cap_hi = cap_hi_map[(u, v)]
                    if f_e < 0 or (cap_hi is not None and f_e > cap_hi):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{label_prefix}_{s_lbl}_cap({u!r},{v!r})",
                                f"[0, {cap_hi}]",
                                f_e,
                            )
                        )
                        return diffs
                    net_in[u] -= f_e
                    net_in[v] += f_e

        # Check conservation (for undirected, net_in counts each edge once per direction).
        for u in nodes:
            if u == s:
                src_out = (
                    net_in[s].copy_negate()
                    if isinstance(net_in[s], Decimal)
                    else -net_in[s]
                )
                if not _num_close(src_out, exp_val, exact=True):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{label_prefix}_{s_lbl}_src_out", exp_val, src_out
                        )
                    )
                    return diffs
            elif u == t:
                if not _num_close(net_in[t], exp_val, exact=True):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{label_prefix}_{s_lbl}_sink_in", exp_val, net_in[t]
                        )
                    )
                    return diffs
            elif not _num_close(net_in[u], 0, exact=True):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{label_prefix}_{s_lbl}_conservation({u!r})",
                        0,
                        net_in[u],
                    )
                )
                return diffs

        # Verify minimum_cut certificate (all 6 on curated, rotating solver on random).
        if check_all_mincuts or solver_idx == (case.case_index % len(_MAXFLOW_SOLVERS)):
            with _float_op_trap(use_trap):
                cut_val, (cut_s, cut_t) = nx.minimum_cut(
                    G, s, t, capacity=cap_arg, flow_func=s_fn
                )
            if (
                s not in cut_s
                or t not in cut_t
                or (cut_s & cut_t)
                or (cut_s | cut_t) != set(nodes)
            ):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{label_prefix}_{s_lbl}_cut_partition",
                        "valid s-t partition",
                        (cut_s, cut_t),
                    )
                )
                return diffs
            # Recompute exact capacity crossing from cut_s to cut_t.
            got_cut: Any = Decimal(0) if use_wide_dec else Fraction(0)
            if use_wide_dec:
                with _wide_dec_ctx():
                    for u in cut_s:
                        for v in G[u]:
                            if v in cut_t:
                                cap_hi = cap_hi_map[(u, v)]
                                if cap_hi is None:
                                    diffs.append(
                                        _make_discrepancy(
                                            case,
                                            f"{label_prefix}_{s_lbl}_cut_crossed_inf",
                                            exp_val,
                                            "+inf",
                                        )
                                    )
                                    return diffs
                                if cap_hi > 0:
                                    got_cut += cap_hi
            else:
                for u in cut_s:
                    for v in G[u]:
                        if v in cut_t:
                            cap_hi = cap_hi_map[(u, v)]
                            if cap_hi is None:
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"{label_prefix}_{s_lbl}_cut_crossed_inf",
                                        exp_val,
                                        "+inf",
                                    )
                                )
                                return diffs
                            if cap_hi > 0:
                                got_cut += cap_hi
            _ = is_dir
            if not _num_close(got_cut, exp_val, exact=True) or not _num_close(
                cut_val, exp_val, exact=True
            ):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{label_prefix}_{s_lbl}_cut_val",
                        exp_val,
                        (cut_val, got_cut),
                    )
                )
                return diffs
    return diffs


def _check_tournament_flow(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    """Group 4: tournament, min-cost flow (NS vs CS), and all 6 max-flow solvers."""
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    # 4A. Tournament algorithms (is_tournament, is_strongly_connected, hamiltonian_path,
    # Camion theorem, is_reachable + NodeNotFound, score_sequence + Landau, tournament_matrix).
    if not is_dir or is_multi:
        if case.case_index < 24 or case.case_index % 8 == 0:
            for lbl, fn in (
                ("tour_is_notimpl", lambda: nx_tour.is_tournament(G)),
                ("tour_hp_notimpl", lambda: nx_tour.hamiltonian_path(G)),
                ("tour_sc_notimpl", lambda: nx_tour.is_strongly_connected(G)),
                ("tour_ss_notimpl", lambda: nx_tour.score_sequence(G)),
                ("tour_tm_notimpl", lambda: nx_tour.tournament_matrix(G)),
            ):
                err = _expect_exc(case, lbl, nx.NetworkXNotImplemented, fn)
                if err:
                    diffs.append(err)
    else:
        exp_is_tour = (not meta["has_selfloops"]) and all(
            G.has_edge(nodes[i], nodes[j]) != G.has_edge(nodes[j], nodes[i])
            for i in range(n)
            for j in range(i + 1, n)
        )
        got_is_tour = nx_tour.is_tournament(G)
        if got_is_tour != exp_is_tour:
            diffs.append(
                _make_discrepancy(case, "is_tournament", exp_is_tour, got_is_tour)
            )
        if exp_is_tour:
            got_sc = nx_tour.is_strongly_connected(G)
            exp_sc = True if n == 0 else nx.is_strongly_connected(G)
            if got_sc != exp_sc:
                diffs.append(
                    _make_discrepancy(
                        case, "tournament_is_strongly_connected", exp_sc, got_sc
                    )
                )

            hp = nx_tour.hamiltonian_path(G)
            if (
                len(hp) != n
                or set(hp) != set(nodes)
                or any(not G.has_edge(a, b) for a, b in itertools.pairwise(hp))
            ):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "tournament_hamiltonian_path",
                        "valid Hamiltonian path",
                        hp,
                    )
                )
            elif n >= 3 and exp_sc and not G.has_edge(hp[-1], hp[0]):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "tournament_camion_cycle",
                        f"closing edge ({hp[-1]!r}->{hp[0]!r})",
                        hp,
                    )
                )

            # is_reachable vs independent BFS + NodeNotFound checks.
            for u in nodes:
                for v in nodes:
                    got_r = nx_tour.is_reachable(G, u, v)
                    exp_r = _bfs_reachable(G, u, v)
                    if got_r != exp_r:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"tournament_is_reachable({u!r},{v!r})",
                                exp_r,
                                got_r,
                            )
                        )
                        break
            if n >= 1:
                for lbl_m, fn_m in (
                    (
                        "tour_reach_missing_s",
                        lambda: nx_tour.is_reachable(G, _MISSING_NODE, nodes[0]),
                    ),
                    (
                        "tour_reach_missing_t",
                        lambda: nx_tour.is_reachable(G, nodes[0], _MISSING_NODE),
                    ),
                ):
                    err = _expect_exc(case, lbl_m, nx.NodeNotFound, fn_m)
                    if err:
                        diffs.append(err)
            else:
                err = _expect_exc(
                    case,
                    "tour_reach_missing_empty",
                    nx.NodeNotFound,
                    lambda: nx_tour.is_reachable(G, _MISSING_NODE, _MISSING_NODE),
                )
                if err:
                    diffs.append(err)

            # score_sequence + Landau's theorem.
            ss = nx_tour.score_sequence(G)
            exp_ss = sorted(len(G[u]) for u in nodes)
            if ss != exp_ss:
                diffs.append(
                    _make_discrepancy(case, "tournament_score_sequence", exp_ss, ss)
                )
            else:
                prefix_sum = 0
                landau_ok = True
                landau_strict = True
                for k_i, s_val in enumerate(ss, start=1):
                    prefix_sum += s_val
                    bound = k_i * (k_i - 1) // 2
                    if prefix_sum < bound:
                        landau_ok = False
                    if k_i < n and prefix_sum <= bound:
                        landau_strict = False
                if not landau_ok or prefix_sum != n * (n - 1) // 2:
                    diffs.append(
                        _make_discrepancy(case, "tournament_landau_thm", True, ss)
                    )
                if n >= 2 and landau_strict != exp_sc:
                    diffs.append(
                        _make_discrepancy(
                            case, "tournament_landau_sc", exp_sc, landau_strict
                        )
                    )

            # tournament_matrix skew-symmetry & exact entries (null graph raises NetworkXError).
            if n == 0:
                err = _expect_exc(
                    case,
                    "tournament_matrix_empty",
                    nx.NetworkXError,
                    lambda: nx_tour.tournament_matrix(G),
                )
                if err:
                    diffs.append(err)
            else:
                tm = nx_tour.tournament_matrix(G).toarray()
                if tm.shape != (n, n):
                    diffs.append(
                        _make_discrepancy(
                            case, "tournament_matrix_shape", (n, n), tm.shape
                        )
                    )
                elif not np.array_equal(tm, -tm.T):
                    diffs.append(
                        _make_discrepancy(
                            case, "tournament_matrix_skew", "T == -T.T", tm.tolist()
                        )
                    )
                else:
                    for i in range(n):
                        if tm[i, i] != 0:
                            diffs.append(
                                _make_discrepancy(
                                    case, "tournament_matrix_diag", 0, tm[i, i]
                                )
                            )
                            break
                        for j in range(i + 1, n):
                            exp_ij = 1 if G.has_edge(nodes[i], nodes[j]) else -1
                            if tm[i, j] != exp_ij:
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"tournament_matrix({i},{j})",
                                        exp_ij,
                                        tm[i, j],
                                    )
                                )
                                break

    # One-off large n=180 strongly connected tournament Camion cycle recursion check!
    if case.case_index == 4:
        n_big = 180
        G_t180 = nx.DiGraph()
        G_t180.add_nodes_from(range(n_big))
        for i in range(n_big):
            for j in range(i + 1, n_big):
                if i == 0 and j == n_big - 1:
                    G_t180.add_edge(j, i)
                else:
                    G_t180.add_edge(i, j)
        hp180 = nx_tour.hamiltonian_path(G_t180)
        if (
            len(hp180) != n_big
            or len(set(hp180)) != n_big
            or any(not G_t180.has_edge(a, b) for a, b in itertools.pairwise(hp180))
            or not G_t180.has_edge(hp180[-1], hp180[0])
        ):
            diffs.append(
                _make_discrepancy(
                    case,
                    "tournament_n180_camion_cycle",
                    "180-node Hamiltonian cycle",
                    len(hp180),
                )
            )

    # 4B. Min-cost flow: network_simplex vs capacity_scaling (BinaryHeap & PairingHeap)
    # vs exact Klein residual negative-cycle optimality certificate.
    if not is_dir:
        if case.case_index < 24 or case.case_index % 8 == 0:
            for lbl, fn in (
                ("ns_undir_notimpl", lambda: nx.network_simplex(G)),
                ("cs_undir_notimpl", lambda: nx.capacity_scaling(G)),
            ):
                err = _expect_exc(case, lbl, nx.NetworkXNotImplemented, fn)
                if err:
                    diffs.append(err)
    else:
        if n == 0:
            for lbl, fn in (
                ("ns_empty", lambda: nx.network_simplex(G)),
                ("cs_empty", lambda: nx.capacity_scaling(G)),
            ):
                err = _expect_exc(case, lbl, nx.NetworkXError, fn)
                if err:
                    diffs.append(err)
        elif (
            w_key is not None
            and not meta["has_nonfinite"]
            and not meta["cap_has_nonfinite"]
            and not meta["cap_has_negative"]
            and not meta["has_huge_dec"]
            and not meta["cap_has_huge_dec"]
            and not meta["has_float_overflow_exact"]
            and meta["weight_regime"]
            in (
                "pos_int",
                "zero_and_pos",
                "neg_and_pos",
                "parallel_cancelling",
                "decimal_only",
                "fraction",
                "narrow_numpy_u8",
                "narrow_numpy_i8",
            )
        ):
            all_int_caps_dems = all(
                _to_fraction(G.nodes[u].get("demand", 0)).denominator == 1
                for u in nodes
            ) and all(
                _to_fraction(d.get("capacity", 1)).denominator == 1
                for _, _, _, d in _iter_edges(G)
            )
            use_trap_mcf = (
                meta["has_decimal"]
                and not meta["has_float"]
                and not meta["cap_has_float"]
            )
            diffs.extend(
                _check_min_cost_flow_graph(
                    case,
                    G,
                    nodes,
                    label_prefix=f"mcf({meta['weight_regime']})",
                    use_trap=use_trap_mcf,
                    run_cap_scaling=all_int_caps_dems,
                )
            )

    # Curated min-cost flow regression checks (Bugs #1 & #2: faux_inf coupling + Decimal trap).
    if case.case_index == 10:
        # (1) cap=1<<62 + dyadic float (0.25, 0.0, 0.5)
        G_f62 = nx.DiGraph()
        G_f62.add_node("s", demand=-2)
        G_f62.add_node("t", demand=2)
        G_f62.add_edge("s", "a", capacity=1 << 62, weight=0.25)
        G_f62.add_edge("a", "t", capacity=1 << 62, weight=0.0)
        G_f62.add_edge("s", "t", capacity=1 << 62, weight=0.5)
        diffs.extend(
            _check_min_cost_flow_graph(
                case,
                G_f62,
                list(G_f62.nodes()),
                label_prefix="mcf_curated_cap1shl62_float",
                use_trap=False,
                run_cap_scaling=True,
            )
        )
        # (2) cap=10**30 + Decimal under FloatOperation trap
        G_d30 = nx.DiGraph()
        G_d30.add_node("s", demand=-2)
        G_d30.add_node("t", demand=2)
        G_d30.add_edge("s", "a", capacity=10**30, weight=Decimal("0.25"))
        G_d30.add_edge("a", "t", capacity=10**30, weight=Decimal("0"))
        G_d30.add_edge("s", "t", capacity=10**30, weight=Decimal("0.5"))
        diffs.extend(
            _check_min_cost_flow_graph(
                case,
                G_d30,
                list(G_d30.nodes()),
                label_prefix="mcf_curated_cap1e30_dec",
                use_trap=True,
                run_cap_scaling=True,
            )
        )
        # (3) cap=10**400 + float 0.25 (network_simplex must not OverflowError!)
        G_h400 = nx.DiGraph()
        G_h400.add_node("s", demand=-1)
        G_h400.add_node("t", demand=1)
        G_h400.add_edge("s", "a", capacity=10**400, weight=0.25)
        G_h400.add_edge("a", "t", capacity=10**400, weight=0.25)
        G_h400.add_edge("s", "t", capacity=10**400, weight=1.0)
        diffs.extend(
            _check_min_cost_flow_graph(
                case,
                G_h400,
                list(G_h400.nodes()),
                label_prefix="mcf_curated_cap1e400_flt",
                use_trap=False,
                run_cap_scaling=False,
            )
        )
        # (4) MultiDiGraph + Decimal under FloatOperation trap + neg self-loop + disconnected
        G_md = nx.MultiDiGraph()
        G_md.add_node("s", demand=Decimal(-2))
        G_md.add_node("t", demand=Decimal(2))
        G_md.add_node("iso", demand=Decimal(0))
        G_md.add_edge("s", "a", capacity=Decimal(5), weight=Decimal("0.25"))
        G_md.add_edge("s", "a", capacity=Decimal(2), weight=Decimal("1.50"))
        G_md.add_edge("a", "t", weight=Decimal("0.25"))  # infinite capacity
        G_md.add_edge("s", "t", capacity=Decimal(5), weight=Decimal("1.0"))
        G_md.add_edge("s", "s", capacity=Decimal(2), weight=Decimal("-0.5"))
        G_md.add_edge("iso", "iso", capacity=Decimal(0), weight=Decimal("-1.0"))
        diffs.extend(
            _check_min_cost_flow_graph(
                case,
                G_md,
                list(G_md.nodes()),
                label_prefix="mcf_curated_multidigraph_dec_trap",
                use_trap=True,
                run_cap_scaling=True,
            )
        )
        # (5) Unbounded negative cycle under Decimal FloatOperation trap
        G_unb = nx.MultiDiGraph()
        G_unb.add_edge("a", "b", weight=Decimal("-1"))
        G_unb.add_edge("b", "a", weight=Decimal("-1"))
        diffs.extend(
            _check_min_cost_flow_graph(
                case,
                G_unb,
                list(G_unb.nodes()),
                label_prefix="mcf_curated_dec_unbounded",
                use_trap=True,
                run_cap_scaling=True,
            )
        )

    # 4C. All 6 Max-Flow Solvers vs Exact 2^(n-2) Min-Cut Theorem Oracle!
    cap_arg = meta["cap_arg"]
    if is_multi:
        if n >= 2 and (case.case_index < 24 or case.case_index % 8 == 0):
            for lbl, fn in (
                ("maxflow_multi_err", lambda: nx.maximum_flow(G, nodes[0], nodes[-1])),
                ("mincut_multi_err", lambda: nx.minimum_cut(G, nodes[0], nodes[-1])),
            ):
                err = _expect_exc(case, lbl, nx.NetworkXError, fn)
                if err:
                    diffs.append(err)
    elif n >= 2 and not meta["cap_has_nan"] and not meta["cap_has_negative"]:
        use_trap_mf = meta["cap_has_decimal"] and not meta["cap_has_float"]
        diffs.extend(
            _verify_maxflow_and_mincut_all_six(
                case,
                G,
                nodes,
                nodes[0],
                nodes[-1],
                cap_arg,
                label_prefix=f"maxflow({meta['cap_regime']})",
                use_trap=use_trap_mf,
                use_wide_dec=meta["cap_has_huge_dec"],
                check_all_mincuts=(case.case_index < 24),
            )
        )

    # Curated max-flow checks (Bugs #3, #4, #5: 1e308, longdouble(1e308), Fraction,
    # Decimal under trap, callable(capacity), float16 global_relabel_freq & 1-elem cutoffs).
    if case.case_index == 11:
        for lbl_mf, c_ab, c_bc, c_ad, c_dc, trap_mf in (
            ("1e308", 1e308, 1e308, 1e308, 5e307, False),
            (
                "longdouble_1e308",
                np.longdouble(1e308),
                np.longdouble(1e308),
                np.longdouble(1e308),
                np.longdouble(5e307),
                False,
            ),
            (
                "fraction",
                Fraction(7, 3),
                Fraction(5, 2),
                Fraction(4, 3),
                Fraction(11, 6),
                False,
            ),
            (
                "decimal_trap",
                Decimal("3.25"),
                Decimal("2.50"),
                Decimal("1.75"),
                Decimal("2.25"),
                True,
            ),
        ):
            Gmf = nx.DiGraph()
            Gmf.add_edge("s", "a", capacity=c_ab)
            Gmf.add_edge("a", "t", capacity=c_bc)
            Gmf.add_edge("s", "b", capacity=c_ad)
            Gmf.add_edge("b", "t", capacity=c_dc)
            Gmf.add_edge("a", "b", capacity=c_dc)
            diffs.extend(
                _verify_maxflow_and_mincut_all_six(
                    case,
                    Gmf,
                    list(Gmf.nodes()),
                    "s",
                    "t",
                    "capacity",
                    label_prefix=f"maxflow_curated_{lbl_mf}",
                    use_trap=trap_mf,
                    use_wide_dec=False,
                    check_all_mincuts=True,
                )
            )

        # preflow_push global_relabel_freq with np.float16(0.01), 1-elem float16 array,
        # Decimal under FloatOperation trap, and invalid negative/NaN/sNaN rejection.
        G_grf = nx.DiGraph(
            [
                ("s", "a", {"capacity": 4}),
                ("a", "t", {"capacity": 3}),
                ("s", "b", {"capacity": 2}),
                ("b", "t", {"capacity": 5}),
                ("a", "b", {"capacity": 1}),
            ]
        )
        for grf_lbl, grf_val, trap_grf in (
            ("f16_001", np.float16(0.01), False),
            ("f16_arr_001", np.array([0.01], dtype=np.float16), False),
            ("dec_05", Decimal("0.5"), True),
            ("zero", 0, False),
            ("none", None, False),
        ):
            with _float_op_trap(trap_grf):
                R_grf = nx_flow.preflow_push(
                    G_grf, "s", "t", global_relabel_freq=grf_val
                )
            if R_grf.graph["flow_value"] != 6:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"preflow_grf_{grf_lbl}",
                        6,
                        R_grf.graph["flow_value"],
                    )
                )
        for grf_lbl, bad_grf, trap_grf in (
            ("neg", -0.5, False),
            ("nan", float("nan"), False),
            ("dec_snan", Decimal("sNaN"), True),
        ):
            with _float_op_trap(trap_grf):
                err = _expect_exc(
                    case,
                    f"preflow_grf_bad_{grf_lbl}",
                    nx.NetworkXError,
                    partial(
                        nx_flow.preflow_push,
                        G_grf,
                        "s",
                        "t",
                        global_relabel_freq=bad_grf,
                    ),
                )
                if err:
                    diffs.append(err)

        # Cutoffs (Bug #5): 1-elem float16 arrays, np.float16(0.01), Decimal under trap,
        # and NaN/sNaN/0/-1 across all 5 cutoff-supporting solvers!
        for cs_lbl, cs_fn in _CUTOFF_SOLVERS:
            for co_lbl, co_val, min_exp, trap_co in (
                ("f16_1_5", np.float16(1.5), Fraction(3, 2), False),
                (
                    "f16_arr_1_5",
                    np.array([1.5], dtype=np.float16),
                    Fraction(3, 2),
                    False,
                ),
                (
                    "f16_arr_001",
                    np.array([0.01], dtype=np.float16),
                    Fraction(1, 100),
                    False,
                ),
                ("dec_2_5", Decimal("2.5"), Fraction(5, 2), True),
            ):
                with _float_op_trap(trap_co):
                    R_co = cs_fn(G_grf, "s", "t", cutoff=co_val)
                fv = _to_fraction(R_co.graph["flow_value"])
                if fv < min_exp or fv > 6:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"maxflow_cutoff_{cs_lbl}_{co_lbl}",
                            f"in [{min_exp}, 6]",
                            fv,
                        )
                    )
            for co_lbl, bad_co, trap_co in (
                ("zero", 0, False),
                ("neg", -1, False),
                ("nan", float("nan"), False),
                ("dec_snan", Decimal("sNaN"), True),
            ):
                with _float_op_trap(trap_co):
                    R_co0 = cs_fn(G_grf, "s", "t", cutoff=bad_co)
                if R_co0.graph["flow_value"] != 0:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"maxflow_cutoff_zero_{cs_lbl}_{co_lbl}",
                            0,
                            R_co0.graph["flow_value"],
                        )
                    )

    return diffs


# ---------------------------------------------------------------------------
# Suite Entry Point
# ---------------------------------------------------------------------------


def check_hardened_flow_match_cycles(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run all 4 hardened mathematical oracle groups and verify non-mutation."""
    G = case.graph
    nodes = list(G.nodes())
    w_key = _str_weight_arg(case)
    meta = case.extra

    fp_before = _graph_fingerprint(G)

    diffs: list[OracleDiscrepancy] = []
    diffs.extend(_check_connectivity_cuts(case, G, nodes, w_key, meta))
    diffs.extend(_check_matching(case, G, nodes, w_key, meta))
    diffs.extend(_check_sp_cycles(case, G, nodes, w_key, meta))
    diffs.extend(_check_tournament_flow(case, G, nodes, w_key, meta))

    fp_after = _graph_fingerprint(G)
    if fp_after != fp_before:
        diffs.append(
            _make_discrepancy(
                case,
                "input_graph_mutated",
                "input graph unchanged",
                "graph topology, attributes, or freeze state mutated",
            )
        )
    return diffs
