"""Differential fuzzing & oracle Suite #11: hardened algorithm combo harness.

Covers 5 combinatorial oracle groups across hardened graph regimes:
1. ``structuralholes`` (``effective_size``, ``constraint``, ``local_constraint``)
   and ``centrality/{group,percolation,dispersion,load,flow_matrix}``
2. ``isomorphism/{ismags,temporalisomorphvf2,matchhelpers}`` and ``similarity``
3. ``operators/product``, ``bipartite/{modularity,biadjacency_matrix,
   from_biadjacency_matrix,birank,reverse_havel_hakimi_graph}``,
   and ``coloring/{equitable_color,DSATUR}``
4. ``approximation/{traveling_salesman,steinertree,vertex_cover,dominating_set}``
   and ``vitality``
5. ``community/{lukes,bipartitions,quality,louvain,label_propagation}``
   and ``assortativity/{correlation,neighbor_degree}``
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, deque
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from numbers import Integral
from typing import Any

import numpy as np
from scipy import stats as sp_stats

import networkx as nx
from lab.generators import (
    GRAPH_CLASSES,
    NODE_KINDS,
    GraphCase,
    make_callable_weight,
    make_nodes,
    resolve_edge_weight,
    total_order_key,
)
from lab.oracles import (
    FLOAT_ABS_TOL,
    FLOAT_TOL,
    OracleDiscrepancy,
    format_graph_spec,
)
from networkx.algorithms import approximation as nx_approx
from networkx.algorithms import bipartite as nx_bip
from networkx.algorithms import coloring as nx_color
from networkx.algorithms import community as nx_comm
from networkx.algorithms import isomorphism as iso

__all__ = [
    "generate_hardened_algo_combo_cases",
    "check_hardened_algo_combo",
]

_SUITE_NAME = "hardened_algo_combo"
_FLOAT64_MAX_FRAC = Fraction(17976931348623157) * (10**292)


# ---------------------------------------------------------------------------
# Strict numeric, graph, and discrepancy helpers
# ---------------------------------------------------------------------------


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
        expected=str(expected),
        actual=str(actual),
        repro_hint=(
            f"python -m lab.run_diff --suite {case.suite} "
            f"--seed {case.seed} --cases {case.case_index + 1}"
        ),
    )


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


def _safe_float(x: Any) -> float:
    """Convert numeric scalar to float, saturating huge exact values to +/-inf."""
    if type(x) is float:
        return x
    if isinstance(x, Integral):
        try:
            return float(int(x))
        except OverflowError:
            return math.inf if int(x) > 0 else -math.inf
    try:
        return float(x)
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def _to_fraction(x: Any) -> Fraction:
    """Convert any finite numeric scalar to an exact ``Fraction``."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, float, Decimal)):
        return Fraction(x)
    if isinstance(x, Integral):
        return Fraction(int(x))
    return Fraction(float(x))


def _fraction_to_float_saturated(val: Fraction) -> float:
    if val > _FLOAT64_MAX_FRAC:
        return math.inf
    if val < -_FLOAT64_MAX_FRAC:
        return -math.inf
    return float(val)


def _num_close(
    a: Any,
    b: Any,
    *,
    rel_tol: float = FLOAT_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
) -> bool:
    if _is_nan(a) or _is_nan(b):
        return False
    if _is_inf(a) or _is_inf(b):
        return _is_inf(a) and _is_inf(b) and bool((a > 0) == (b > 0))
    if isinstance(a, (int, Decimal, Fraction)) and isinstance(
        b, (int, Decimal, Fraction)
    ):
        fa = _to_fraction(a)
        fb = _to_fraction(b)
        if fa == fb:
            return True
        ftol = Fraction(rel_tol)
        fatol = Fraction(abs_tol)
        return abs(fa - fb) <= max(ftol * max(abs(fa), abs(fb)), fatol)
    try:
        return math.isclose(
            _safe_float(a), _safe_float(b), rel_tol=rel_tol, abs_tol=abs_tol
        )
    except (TypeError, ValueError, OverflowError):
        fa = _to_fraction(a)
        fb = _to_fraction(b)
        return abs(fa - fb) <= max(
            Fraction(rel_tol) * max(abs(fa), abs(fb)), Fraction(abs_tol)
        )


def _val_equal_nan_aware(
    a: Any,
    b: Any,
    *,
    rel_tol: float = 1e-7,
    abs_tol: float = 1e-9,
) -> bool:
    if _is_nan(a) and _is_nan(b):
        return True
    if _is_nan(a) or _is_nan(b):
        return False
    return _num_close(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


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
    return _make_discrepancy(case, label, expected, f"returned {out!r}")


def _iter_edges(G: nx.Graph) -> list[tuple[Any, Any, Any, dict[str, Any]]]:
    if G.is_multigraph():
        return [(u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True)]
    return [(u, v, None, d) for u, v, d in G.edges(data=True)]


def _str_weight_arg(case: GraphCase) -> str | None:
    return case.weight_arg if isinstance(case.weight_arg, str) else None


def _is_valid_partition(nodes: list[Any], partition: Any) -> bool:
    try:
        blocks = [set(b) for b in partition]
    except TypeError:
        return False
    if any(len(b) == 0 for b in blocks):
        return False
    total = sum(len(b) for b in blocks)
    if total != len(nodes):
        return False
    union: set[Any] = set()
    for b in blocks:
        union |= b
    return union == set(nodes)


def _clone_graph_with_scaled_weights(
    G: nx.Graph,
    weight_key: str,
    scale_fn: Callable[[Any], Any],
) -> nx.Graph:
    """Create a fresh mutable copy of ``G`` with every edge weight mapped by ``scale_fn``."""
    cls = GRAPH_CLASSES[type(G).__name__]
    H: nx.Graph = cls()
    for u, ndata in G.nodes(data=True):
        H.add_node(u, **dict(ndata))
    is_multi = G.is_multigraph()
    for u, v, k, d in _iter_edges(G):
        nd = dict(d)
        raw = d.get(weight_key, 1)
        nd[weight_key] = scale_fn(raw)
        if is_multi:
            ek = H.add_edge(u, v, key=k)
            H[u][v][ek].update(nd)
        else:
            H.add_edge(u, v)
            H[u][v].update(nd)
    return H


def _inspect_graph_metadata(
    G: nx.Graph,
    *,
    weight_regime: str,
    weight_arg: str | Callable[..., Any] | None,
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
    has_inf = False
    has_decimal = False
    has_float = False
    has_fraction = False
    is_narrow_numpy = False
    has_none_decoy = False
    has_selfloops = False
    has_float_overflow_exact = False
    has_float_underflow_exact = False
    max_abs_w = 0.0

    w_key = weight_arg if isinstance(weight_arg, str) else None
    for u, v, _, d in _iter_edges(G):
        if u == v:
            has_selfloops = True
        if None in d:
            has_none_decoy = True
        if w_key is None:
            max_abs_w = max(max_abs_w, 1.0)
            continue
        w = d.get(w_key, 1)
        if isinstance(w, Decimal):
            has_decimal = True
        elif isinstance(w, float):
            has_float = True
        elif isinstance(w, Fraction):
            has_fraction = True
        elif isinstance(w, (np.uint8, np.int8, np.int16, np.float16, np.float32)):
            is_narrow_numpy = True
        if _is_nan(w):
            has_nonfinite = True
            has_nan = True
            continue
        if _is_inf(w):
            has_nonfinite = True
            has_inf = True
            if w < 0:
                has_negative = True
            continue
        if w < 0:
            has_negative = True
        elif w == 0:
            has_zero = True
        try:
            fw = float(w)
        except OverflowError:
            has_float_overflow_exact = True
            max_abs_w = math.inf
            continue
        if not math.isfinite(fw):
            has_float_overflow_exact = True
            max_abs_w = math.inf
            continue
        if w != 0 and fw == 0.0:
            has_float_underflow_exact = True
        max_abs_w = max(max_abs_w, abs(fw))

    meta: dict[str, Any] = {
        "weight_regime": weight_regime,
        "view_mode": view_mode,
        "frozen": frozen,
        "node_kind": node_kind,
        "topology": topology,
        "has_negative": has_negative,
        "has_zero": has_zero,
        "has_nonfinite": has_nonfinite,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "has_decimal": has_decimal,
        "has_float": has_float,
        "has_fraction": has_fraction,
        "has_float_overflow_exact": has_float_overflow_exact,
        "has_float_underflow_exact": has_float_underflow_exact,
        "is_narrow_numpy": is_narrow_numpy,
        "has_none_decoy": has_none_decoy,
        "has_selfloops": has_selfloops,
        "max_abs_w": max_abs_w,
    }
    if "top_nodes" in extra_hints:
        present_top = [u for u in extra_hints["top_nodes"] if u in G]
        if present_top and len(present_top) < len(G):
            meta["top_nodes"] = present_top
    if "exact_extreme_kind" in extra_hints:
        meta["exact_extreme_kind"] = extra_hints["exact_extreme_kind"]
    return meta


# ---------------------------------------------------------------------------
# Generator: generate_hardened_algo_combo_cases(seed=42, n_cases=100)
# ---------------------------------------------------------------------------


def _populate_topology(
    G: nx.Graph,
    nodes: list[Any],
    topology: str,
    rng: random.Random,
    *,
    case_index: int,
    view_mode: str,
) -> dict[str, Any]:
    """Populate edges on ``G`` for all 13 Suite #11 topologies."""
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
            if is_dir and (case_index == 3 or rng.random() < 0.70):
                _emit(nodes[1], nodes[0], 1, 2)
            if rng.random() < 0.45:
                G.add_edge(nodes[0], nodes[0])
        return hints

    if topology == "tree":
        hints["is_tree"] = True
        for i in range(1, n):
            parent = rng.randrange(0, i)
            G.add_edge(nodes[parent], nodes[i])
        if view_mode in ("edge_subgraph", "subgraph_view") and n >= 3:
            # Add a tagged non-tree cycle edge & self-loop removed by the view so the
            # parent graph is cyclic while the viewed graph is a genuine tree!
            non_edge: tuple[Any, Any] | None = None
            for b in range(n - 1, 0, -1):
                for a in range(b):
                    if not G.has_edge(nodes[a], nodes[b]) and not G.has_edge(
                        nodes[b], nodes[a]
                    ):
                        non_edge = (nodes[b], nodes[a])
                        break
                if non_edge is not None:
                    break
            if non_edge is not None:
                G.add_edge(non_edge[0], non_edge[1], _drop=True)
            G.add_edge(nodes[0], nodes[0], _drop=True)
            hints["filter_tagged_only"] = True
        return hints

    if topology == "dag":
        p = rng.uniform(0.45, 0.78)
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
            # Ensure connected-like coverage across both partitions.
            for idx_u, u in enumerate(top):
                _emit(u, bottom[idx_u % len(bottom)], 1, 2)
            for idx_v, v in enumerate(bottom):
                if not G.has_edge(top[idx_v % len(top)], v):
                    _emit(top[idx_v % len(top)], v, 1, 2)
            p = rng.uniform(0.35, 0.80)
            for u in top:
                for v in bottom:
                    if not G.has_edge(u, v) and rng.random() < p:
                        _emit(u, v, 1, 2)
                    if is_dir and rng.random() < 0.35:
                        _emit(v, u, 1, 2)
            if view_mode in ("edge_subgraph", "subgraph_view") and len(top) >= 2:
                # Add a tagged intra-partition edge removed by the view.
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
        if case_index in (14, 17) or rng.random() < 0.35:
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
                if is_dir and rng.random() < 0.50:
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
        p = rng.uniform(0.30, 0.55)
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

    if topology == "parallel":
        for i in range(n - 1):
            _emit(nodes[i], nodes[i + 1], 2 if is_multi else 1, 3)
            if is_dir and rng.random() < 0.55:
                _emit(nodes[i + 1], nodes[i], 1, 2)
        if n >= 3:
            _emit(nodes[n - 1], nodes[0], 2 if is_multi else 1, 3)
        for i in range(n):
            j_start = 0 if is_dir else i + 1
            for j in range(j_start, n):
                if i == j or abs(i - j) == 1:
                    continue
                if rng.random() < 0.40:
                    _emit(nodes[i], nodes[j], 1, 3)
        if rng.random() < 0.50:
            _emit(nodes[0], nodes[0], 2 if is_multi else 1, 3)
        return hints

    msg = f"Unknown Suite #11 topology: {topology}"
    raise ValueError(msg)


def _assign_weights(
    G: nx.Graph,
    regime: str,
    rng: random.Random,
    *,
    case_index: int,
    hints: dict[str, Any],
) -> tuple[str | Callable[..., Any] | None, bool, bool]:
    """Assign edge weights for all 16 Suite #11 weight regimes.

    Returns ``(weight_arg, weight_is_callable_hiding, exact_weights)``.
    """
    edges = _iter_edges(G)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    if regime == "unweighted_none_decoy":
        for _, _, _, d in edges:
            d_any: dict[Any, Any] = d
            d_any[None] = 99
        return None, False, True

    if regime == "pos_int":
        for _, _, _, d in edges:
            d["weight"] = rng.randint(1, 9)
        return "weight", False, True

    if regime == "zero_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = 0 if rng.random() < 0.35 else rng.randint(1, 7)
        if nonloops and all(d["weight"] != 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = 0
        if nonloops and all(d["weight"] == 0 for _, _, _, d in nonloops):
            nonloops[-1][3]["weight"] = rng.randint(1, 5)
        return "weight", False, True

    if regime == "neg_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = (
                -rng.randint(1, 6) if rng.random() < 0.45 else rng.randint(1, 6)
            )
        if nonloops and all(d["weight"] >= 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = -rng.randint(1, 5)
        return "weight", False, True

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
            if (
                not made_cancel
                and not hints.get("is_tree")
                and G.number_of_nodes() >= 2
            ):
                if "top_nodes" in hints:
                    top_nodes = hints["top_nodes"]
                    top_set = set(top_nodes)
                    bottom_nodes = [u for u in G.nodes() if u not in top_set]
                    if top_nodes and bottom_nodes:
                        G.add_edge(top_nodes[0], bottom_nodes[0], weight=4)
                        G.add_edge(top_nodes[0], bottom_nodes[0], weight=-4)
                else:
                    ns = list(G.nodes())
                    G.add_edge(ns[0], ns[1], weight=4)
                    G.add_edge(ns[0], ns[1], weight=-4)
        else:
            for _, _, _, d in edges:
                d["weight"] = rng.randint(-5, 5)
        return "weight", False, True

    if regime == "inf_nan_extreme":
        bundles_inf: dict[Any, list[dict[str, Any]]] = {}
        for u, v, _, d in edges:
            bkey_i: Any = (u, v) if is_dir else frozenset((u, v))
            bundles_inf.setdefault(bkey_i, []).append(d)
        made_inf_cancel = False
        pool_inf = (float("inf"), float("-inf"), float("nan"), 1.5, -2.0, 0.0)
        for dlist in bundles_inf.values():
            if is_multi and len(dlist) >= 2 and not made_inf_cancel:
                dlist[0]["weight"] = float("inf")
                dlist[1]["weight"] = float("-inf")
                for d_rest in dlist[2:]:
                    d_rest["weight"] = rng.choice(pool_inf)
                made_inf_cancel = True
            else:
                for d_item in dlist:
                    d_item["weight"] = rng.choice(pool_inf)
        if edges and not any(
            not _is_finite(d.get("weight", 1)) for _, _, _, d in edges
        ):
            edges[0][3]["weight"] = float("nan")
        return "weight", False, False

    if regime == "extreme_1e308":
        # Keep each individual parallel bundle sum <= 1e308 while allowing
        # node degree sums across distinct neighbors to exceed float64 max!
        bundles_e: dict[Any, list[dict[str, Any]]] = {}
        for u, v, _, d in edges:
            bkey_e: Any = (u, v) if is_dir else frozenset((u, v))
            bundles_e.setdefault(bkey_e, []).append(d)
        for b_idx, dlist in enumerate(bundles_e.values()):
            if len(dlist) == 1:
                dlist[0]["weight"] = (
                    1e308 if (b_idx < 4 or rng.random() < 0.80) else 5e307
                )
            else:
                cap = math.ldexp(1e308, -((len(dlist) - 1).bit_length()))
                for d_item in dlist:
                    d_item["weight"] = cap if rng.random() < 0.80 else cap * 0.5
        return "weight", False, False

    if regime == "decimal_only":
        dec_pool = (
            Decimal("0.5"),
            Decimal("1.25"),
            Decimal("2.5"),
            Decimal("3"),
            Decimal("4.25"),
        )
        for _, _, _, d in edges:
            d["weight"] = rng.choice(dec_pool)
        return "weight", False, True

    if regime == "decimal_float_mix":
        dec_vals = (Decimal("0.5"), Decimal("1.5"), Decimal("2.25"), Decimal("3.5"))
        flt_vals = (0.25, 1.25, 2.5, 4.0)
        bundles_df: dict[Any, list[dict[str, Any]]] = {}
        for u, v, _, d in edges:
            bkey_df: Any = (u, v) if is_dir else frozenset((u, v))
            bundles_df.setdefault(bkey_df, []).append(d)
        for b_idx, dlist in enumerate(bundles_df.values()):
            use_dec = (b_idx % 2 == 0) if b_idx < 2 else (rng.random() < 0.50)
            for d_item in dlist:
                d_item["weight"] = (
                    rng.choice(dec_vals) if use_dec else rng.choice(flt_vals)
                )
        return "weight", False, False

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
        return "weight", False, True

    if regime == "narrow_numpy_u8":
        for _, _, _, d in edges:
            d["weight"] = np.uint8(rng.randint(180, 250))
        return "weight", False, True

    if regime == "narrow_numpy_i8":
        for idx_e, (_, _, _, d) in enumerate(edges):
            if idx_e % 3 == 0 and case_index != 14:
                d["weight"] = np.int8(-rng.randint(70, 120))
            else:
                d["weight"] = np.int8(rng.randint(70, 120))
        return "weight", False, True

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
        return "weight", False, True

    if regime == "narrow_numpy_f32":
        f32_pool = (
            np.float32(0.25),
            np.float32(0.75),
            np.float32(1.5),
            np.float32(2.25),
            np.float32(4.0),
        )
        for _, _, _, d in edges:
            d["weight"] = rng.choice(f32_pool)
        return "weight", False, True

    if regime == "callable_hiding":
        for idx_e, (_, _, _, d) in enumerate(edges):
            d["weight"] = rng.randint(1, 8)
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
        return wf, True, True

    if regime == "extreme_exact_1e400":
        kinds = ("decimal_1e400", "decimal_1e_neg400", "fraction_1e400", "int_1e400")
        if case_index == 6:
            kind = "decimal_1e400"
        elif case_index == 19:
            kind = "fraction_1e400"
        else:
            kind = kinds[case_index % len(kinds)]
        hints["exact_extreme_kind"] = kind
        if kind == "decimal_1e400":
            pool_x: tuple[Any, ...] = (
                Decimal("1e400"),
                Decimal("2e400"),
                Decimal("3.5e400"),
            )
        elif kind == "decimal_1e_neg400":
            pool_x = (Decimal("1e-400"), Decimal("2e-400"), Decimal("3.5e-400"))
        elif kind == "fraction_1e400":
            base_f = 10**400
            pool_x = (
                Fraction(base_f, 1),
                Fraction(2 * base_f, 3),
                Fraction(5 * base_f, 2),
            )
        else:
            base_i = 10**400
            pool_x = (base_i, 2 * base_i, 3 * base_i)
        for _, _, _, d in edges:
            d["weight"] = rng.choice(pool_x)
        return "weight", False, True

    msg = f"Unknown Suite #11 weight regime: {regime}"
    raise ValueError(msg)


def _apply_view_mode(
    G: nx.Graph,
    view_mode: str,
    frozen: bool,
    rng: random.Random,
    hints: dict[str, Any],
) -> nx.Graph:
    """Wrap ``G`` in one of 5 view modes + optional ``nx.freeze``.

    Snapshots both ``(u, v[, k])`` and ``(v, u[, k])`` for undirected
    ``subgraph_view`` predicates BEFORE stripping temporary ``_drop`` tags.
    """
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


def generate_hardened_algo_combo_cases(
    seed: int = 42,
    n_cases: int = 100,
) -> list[GraphCase]:
    """Generate ``n_cases`` deterministic hardened cases for Suite #11 (``n <= 6``)."""
    rng = random.Random(seed + 110_000)
    cases: list[GraphCase] = []

    # 20 curated presets pinning all 13 topologies, 16 weight regimes, 5 view
    # modes, 4 graph classes, 4 node kinds, freeze=True, and live-bug targets.
    curated: list[tuple[str, str, str, str, int, str, bool]] = [
        ("Graph", "empty", "int", "unweighted_none_decoy", 0, "none", False),
        ("DiGraph", "singleton", "opaque", "pos_int", 1, "none", False),
        ("MultiGraph", "singleton_loop", "mixed", "narrow_numpy_u8", 1, "none", True),
        ("DiGraph", "two_node_edge", "int", "pos_int", 2, "none", False),
        ("Graph", "bipartite", "str", "extreme_1e308", 5, "none", False),
        ("Graph", "complete", "int", "extreme_1e308", 4, "none", False),
        ("Graph", "dense_er", "opaque", "extreme_exact_1e400", 5, "none", False),
        ("MultiDiGraph", "dag", "mixed", "zero_and_pos", 5, "subgraph_view", False),
        ("DiGraph", "tree", "opaque", "decimal_only", 5, "subgraph_view", True),
        ("Graph", "tree", "int", "narrow_numpy_u8", 6, "edge_subgraph", False),
        ("MultiGraph", "combo_brutal", "opaque", "callable_hiding", 6, "none", False),
        (
            "MultiDiGraph",
            "parallel",
            "mixed",
            "parallel_cancelling",
            5,
            "restricted_view",
            False,
        ),
        (
            "Graph",
            "disconnected",
            "str",
            "inf_nan_extreme",
            5,
            "node_subgraph",
            False,
        ),
        ("MultiGraph", "bipartite", "opaque", "fraction", 6, "subgraph_view", True),
        ("MultiDiGraph", "complete", "str", "narrow_numpy_i8", 4, "none", False),
        (
            "Graph",
            "dense_er",
            "mixed",
            "decimal_float_mix",
            5,
            "restricted_view",
            False,
        ),
        ("DiGraph", "sparse_er", "int", "neg_and_pos", 5, "edge_subgraph", False),
        ("MultiGraph", "complete", "opaque", "narrow_numpy_f16", 4, "none", False),
        (
            "MultiDiGraph",
            "combo_brutal",
            "int",
            "narrow_numpy_f32",
            6,
            "subgraph_view",
            False,
        ),
        ("Graph", "parallel", "str", "extreme_exact_1e400", 5, "none", True),
    ]

    # 55% multigraphs (11/20), 55% directed (11/20).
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
        "tree",
        "bipartite",
        "complete",
        "sparse_er",
        "dense_er",
        "parallel",
    )
    all_regimes = (
        "unweighted_none_decoy",
        "pos_int",
        "zero_and_pos",
        "neg_and_pos",
        "parallel_cancelling",
        "inf_nan_extreme",
        "extreme_1e308",
        "decimal_only",
        "decimal_float_mix",
        "fraction",
        "narrow_numpy_u8",
        "narrow_numpy_i8",
        "narrow_numpy_f16",
        "narrow_numpy_f32",
        "callable_hiding",
        "extreme_exact_1e400",
    )
    view_modes = (
        "none",
        "none",
        "node_subgraph",
        "edge_subgraph",
        "restricted_view",
        "subgraph_view",
    )
    label_palette = ("A", "B", "C")

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n, view_mode, frozen = curated[idx]
        else:
            gtype = rng.choice(weighted_gtypes)
            topo = rng.choice(all_topos)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(all_regimes)
            view_mode = rng.choice(view_modes)
            frozen = rng.random() < 0.15

            if topo == "dag" and gtype in ("Graph", "MultiGraph"):
                gtype = "DiGraph" if gtype == "Graph" else "MultiDiGraph"
            if regime == "parallel_cancelling" and gtype in ("Graph", "DiGraph"):
                gtype = "MultiGraph" if gtype == "Graph" else "MultiDiGraph"
            if topo == "parallel" and gtype in ("Graph", "DiGraph"):
                gtype = "MultiGraph" if gtype == "Graph" else "MultiDiGraph"
            if topo == "tree" and view_mode in ("node_subgraph", "restricted_view"):
                view_mode = "subgraph_view"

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
        hints = _populate_topology(
            G_raw,
            nodes,
            topo,
            rng,
            case_index=idx,
            view_mode=view_mode,
        )
        k_lbl = rng.choice((2, 3))
        for i_n, u in enumerate(G_raw.nodes()):
            G_raw.nodes[u]["lbl"] = label_palette[i_n % k_lbl]
            G_raw.nodes[u]["nwt"] = (
                np.uint8((i_n % 3) + 1)
                if regime == "narrow_numpy_u8"
                else (i_n % 3) + 1
            )
            G_raw.nodes[u]["num"] = (i_n + 1) * 2 + (i_n % 2)

        w_arg, is_hide, exact = _assign_weights(
            G_raw, regime, rng, case_index=idx, hints=hints
        )
        G_final = _apply_view_mode(G_raw, view_mode, frozen, rng, hints)

        meta = _inspect_graph_metadata(
            G_final,
            weight_regime=regime,
            weight_arg=w_arg,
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
# Group 1: Structural Holes & Centrality
# ---------------------------------------------------------------------------


def _ref_mutual_weight_frac(
    G: nx.Graph, u: Any, v: Any, weight: str | None
) -> Fraction:
    total = Fraction(0)
    is_multi = G.is_multigraph()
    for a, b in ((u, v), (v, u)):
        if b in G[a]:
            if weight is None:
                total += Fraction(len(G[a][b]) if is_multi else 1)
            elif is_multi:
                for d in G[a][b].values():
                    total += _to_fraction(d.get(weight, 1))
            else:
                total += _to_fraction(G[a][b].get(weight, 1))
    return total


def _ref_structural_holes_frac(
    G: nx.Graph, weight: str | None
) -> tuple[dict[Any, float], dict[Any, float]]:
    """Exact ``Fraction`` reference for ``effective_size`` and ``constraint``."""
    nodes = list(G.nodes())
    nbr_map = {u: set(nx.all_neighbors(G, u)) for u in nodes}
    mw: dict[tuple[Any, Any], Fraction] = {}
    for u in nodes:
        for v in nbr_map[u]:
            mw[(u, v)] = _ref_mutual_weight_frac(G, u, v, weight)

    p_sum: dict[tuple[Any, Any], Fraction] = {}
    p_max: dict[tuple[Any, Any], Fraction] = {}
    for u in nodes:
        nbrs = nbr_map[u]
        if not nbrs:
            continue
        s_val = sum((mw[(u, w)] for w in nbrs), Fraction(0))
        m_val = max(mw[(u, w)] for w in nbrs)
        for w in nbrs:
            p_sum[(u, w)] = Fraction(0) if s_val == 0 else mw[(u, w)] / s_val
            p_max[(u, w)] = Fraction(0) if m_val == 0 else mw[(u, w)] / m_val

    es_ref: dict[Any, float] = {}
    con_ref: dict[Any, float] = {}
    for u in nodes:
        nbrs = nbr_map[u]
        if all(w == u for w in nbrs):
            es_ref[u] = math.nan
            con_ref[u] = math.nan
            continue
        es_u = Fraction(0)
        con_u = Fraction(0)
        for v in nbrs:
            red = sum(
                (p_sum[(u, w)] * p_max.get((v, w), Fraction(0)) for w in nbrs),
                Fraction(0),
            )
            es_u += Fraction(1) - red
            ind = sum(
                (p_sum[(u, w)] * p_sum.get((w, v), Fraction(0)) for w in nbrs),
                Fraction(0),
            )
            tot = p_sum[(u, v)] + ind
            con_u += tot * tot
        es_ref[u] = _fraction_to_float_saturated(es_u)
        con_ref[u] = _fraction_to_float_saturated(con_u)
    return es_ref, con_ref


def _all_shortest_paths_exact(
    G: nx.Graph,
    nodes: list[Any],
    weight: str | Callable[..., Any] | None,
) -> tuple[dict[Any, dict[Any, Fraction]], dict[Any, dict[Any, list[list[Any]]]]]:
    """Exact ``Fraction`` shortest-path distances and full path enumeration (``n <= 6``)."""
    eff: dict[Any, dict[Any, Fraction]] = {u: {} for u in nodes}
    for u in nodes:
        for v in G[u]:
            if u == v:
                continue
            w = resolve_edge_weight(G, u, v, weight, default=1, agg="min")
            if w is None or not _is_finite(w):
                continue
            wf = _to_fraction(w)
            if wf <= 0:
                continue
            eff[u][v] = wf

    dists: dict[Any, dict[Any, Fraction]] = {}
    paths: dict[Any, dict[Any, list[list[Any]]]] = {}
    for s in nodes:
        dist_s: dict[Any, Fraction] = {s: Fraction(0)}
        preds_s: dict[Any, list[Any]] = {s: []}
        unvisited = set(nodes)
        while unvisited:
            cand = [u for u in unvisited if u in dist_s]
            if not cand:
                break
            u = min(cand, key=lambda x: dist_s[x])
            unvisited.remove(u)
            du = dist_s[u]
            for v, wv in eff[u].items():
                nd = du + wv
                if v not in dist_s or nd < dist_s[v]:
                    dist_s[v] = nd
                    preds_s[v] = [u]
                elif nd == dist_s[v]:
                    preds_s[v].append(u)
        dists[s] = dist_s
        p_s: dict[Any, list[list[Any]]] = {}
        for t in dist_s:
            stack: list[tuple[Any, list[Any]]] = [(t, [t])]
            found_p: list[list[Any]] = []
            while stack:
                cur, tail = stack.pop()
                if cur == s:
                    found_p.append(list(reversed(tail)))
                else:
                    for p in preds_s[cur]:
                        stack.append((p, [*tail, p]))
            p_s[t] = found_p
        paths[s] = p_s
    return dists, paths


def _ref_group_betweenness(
    nodes: list[Any],
    paths: dict[Any, dict[Any, list[list[Any]]]],
    group: set[Any],
    *,
    is_directed: bool,
    endpoints: bool,
    normalized: bool,
) -> float:
    """Everett-Borgatti exact group betweenness from enumerated shortest paths."""
    total = Fraction(0)
    for s in nodes:
        for t in nodes:
            if s == t:
                continue
            if not endpoints and (s in group or t in group):
                continue
            sp_list = paths[s].get(t)
            if not sp_list:
                continue
            hits = sum(1 for p in sp_list if any(v in group for v in p))
            total += Fraction(hits, len(sp_list))
    n = len(nodes)
    nscale = n if endpoints else n - len(group)
    if normalized:
        denom = nscale * (nscale - 1) if nscale > 1 else 1
        return float(total / denom)
    if not is_directed:
        total /= 2
    return float(total)


def _ref_percolation_frac(
    G: nx.Graph,
    nodes: list[Any],
    states: dict[Any, Any],
    weight: str | None,
    *,
    paths: dict[Any, dict[Any, list[list[Any]]]] | None = None,
) -> dict[Any, float]:
    """Exact ``Fraction`` percolation centrality oracle for strictly positive weights."""
    n = len(nodes)
    out = dict.fromkeys(nodes, 0.0)
    st_f = {u: _to_fraction(states[u]) for u in nodes}
    p_tot = sum(st_f.values(), Fraction(0))
    if n <= 2 or p_tot == 0:
        return out
    if paths is None:
        _, paths = _all_shortest_paths_exact(G, nodes, weight)
    acc: dict[Any, Fraction] = {u: Fraction(0) for u in nodes}
    for s in nodes:
        if st_f[s] == 0:
            continue
        for t in nodes:
            if t == s:
                continue
            sp_list = paths[s].get(t)
            if not sp_list:
                continue
            cnt = len(sp_list)
            for v in nodes:
                if v in (s, t):
                    continue
                denom = p_tot - st_f[v]
                if denom == 0:
                    continue
                thru = sum(1 for p in sp_list if v in p[1:-1])
                if thru:
                    acc[v] += Fraction(thru, cnt) * (st_f[s] / denom)
    return {v: float(acc[v] / (n - 2)) for v in nodes}


def _ref_dispersion_pair(
    G: nx.Graph, u: Any, v: Any, *, normalized: bool = True
) -> float:
    set_uv = {u, v}
    u_nbrs = set(G[u]) - set_uv
    st_set = u_nbrs.intersection(G[v])
    total = 0
    for s, t in itertools.combinations(st_set, 2):
        nbrs_s = u_nbrs.intersection(G[s]) - {s}
        if t not in nbrs_s and s not in G[t] and nbrs_s.isdisjoint(G[t]):
            total += 1
    emb = len(st_set)
    if not normalized:
        return float(total)
    return float(total / emb) if emb != 0 else float(total)


def _ref_load_strict_pos(
    G: nx.Graph,
    nodes: list[Any],
    weight: str | None,
    *,
    normalized: bool,
) -> dict[Any, float]:
    """Exact Newman load centrality on graphs with strictly positive (or unweighted) edges."""
    n = len(nodes)
    acc: dict[Any, Fraction] = {u: Fraction(0) for u in nodes}
    for s in nodes:
        if weight is None:
            pred, length = nx.predecessor(G, s, return_seen=True)
        else:
            pred, length = nx.dijkstra_predecessor_and_distance(G, s, weight=weight)
        order = sorted(
            (v for v in length if v != s), key=lambda x: length[x], reverse=True
        )
        load_s: dict[Any, Fraction] = {v: Fraction(1) for v in length}
        for v in order:
            ps = [p for p in pred.get(v, ()) if p != v]
            if ps:
                share = load_s[v] / len(ps)
                for p in ps:
                    if p != s:
                        load_s[p] += share
        for v, val in load_s.items():
            acc[v] += val - Fraction(1)
    scale = Fraction(1, (n - 1) * (n - 2)) if (normalized and n > 2) else Fraction(1)
    return {u: float(acc[u] * scale) for u in nodes}


def _ref_current_flow_scaled(
    G: nx.Graph,
    nodes: list[Any],
    weight: str | None,
) -> tuple[dict[Any, float], dict[Any, float]]:
    """Overflow-safe scaled Laplacian pseudoinverse oracle for current-flow centralities."""
    n = len(nodes)
    if n <= 1:
        return dict.fromkeys(nodes, 0.0), dict.fromkeys(nodes, 1.0)
    idx = {u: i for i, u in enumerate(nodes)}
    # Exact Fraction conductances for every undirected non-loop edge pair.
    cond: dict[tuple[int, int], Fraction] = {}
    max_c = Fraction(0)
    for u, v, _, d in _iter_edges(G):
        if u == v:
            continue
        iu, iv = idx[u], idx[v]
        pair = (iu, iv) if iu < iv else (iv, iu)
        w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
        cond[pair] = cond.get(pair, Fraction(0)) + w
    for val in cond.values():
        if val > max_c:
            max_c = val
    scale_f = max_c if max_c > 0 else Fraction(1)

    L = np.zeros((n, n), dtype=np.float64)
    scaled_edges: list[tuple[int, int, float]] = []
    for (iu, iv), c_val in cond.items():
        if c_val == 0:
            continue
        sc = float(c_val / scale_f)
        scaled_edges.append((iu, iv, sc))
        L[iu, iv] -= sc
        L[iv, iu] -= sc
        L[iu, iu] += sc
        L[iv, iv] += sc

    # Reduced Laplacian inverse matching C[0,:] = 0, C[1:,1:] = inv(L[1:,1:]).
    C = np.zeros((n, n), dtype=np.float64)
    C[1:, 1:] = np.linalg.inv(L[1:, 1:])

    # Current-flow betweenness (scale-invariant).
    cfbc = np.zeros(n, dtype=np.float64)
    if n >= 3:
        for s in range(n):
            for t in range(s + 1, n):
                pot = C[:, s] - C[:, t]
                for iu, iv, sc in scaled_edges:
                    flow = abs(sc * (pot[iu] - pot[iv]))
                    if iu != s and iu != t:
                        cfbc[iu] += 0.5 * flow
                    if iv != s and iv != t:
                        cfbc[iv] += 0.5 * flow
        cfbc /= 0.5 * (n - 1) * (n - 2)

    # Current-flow closeness: 1 / sum_w R_vw where R_vw = (C_vv + C_ww - 2 C_vw) / scale.
    cfcc: dict[Any, float] = {}
    for i, u in enumerate(nodes):
        r_sum_scaled = 0.0
        for j in range(n):
            r_sum_scaled += C[i, i] + C[j, j] - 2.0 * C[i, j]
        if r_sum_scaled <= 0.0:
            cfcc[u] = math.inf
        else:
            cfcc[u] = _fraction_to_float_saturated(scale_f / _to_fraction(r_sum_scaled))
    return {u: float(cfbc[i]) for i, u in enumerate(nodes)}, cfcc


def _check_structuralholes_and_centrality(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()

    # 1A. structuralholes: effective_size & constraint
    has_selfloop_only_node = meta["has_selfloops"] and any(
        u in G[u] and all(v == u for v in nx.all_neighbors(G, u)) for u in nodes
    )
    run_sh = (
        case.case_index < 20
        or case.case_index % 4 == 0
        or has_selfloop_only_node
        or meta["weight_regime"]
        in ("extreme_1e308", "inf_nan_extreme", "parallel_cancelling")
    )
    if run_sh and not meta["has_float_overflow_exact"]:
        w_sh = w_key
        es_sparse = nx.effective_size(G, nodes=None, weight=w_sh)
        check_py_sh = (
            case.case_index < 20 or has_selfloop_only_node or case.case_index % 5 == 0
        )
        if case.case_index < 20 and n <= 4:
            py_nodes = list(nodes)
        else:
            py_nodes = list(
                dict.fromkeys(
                    [
                        *nodes[: (2 if case.case_index < 20 else 1)],
                        *(
                            u
                            for u in nodes
                            if all(v == u for v in nx.all_neighbors(G, u))
                        ),
                    ]
                )
            )
        if set(es_sparse) != set(nodes):
            diffs.append(
                _make_discrepancy(
                    case, "effective_size_keys", set(nodes), set(es_sparse)
                )
            )
        elif check_py_sh and py_nodes:
            es_py = nx.effective_size(G, nodes=py_nodes, weight=w_sh)
            for u in py_nodes:
                if not _val_equal_nan_aware(es_sparse[u], es_py[u]):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"effective_size_sparse_vs_py({u!r})",
                            es_py[u],
                            es_sparse[u],
                        )
                    )
                    break

        # Borgatti formula on simple undirected unweighted graphs without ego/nbr loops.
        if not is_dir and not G.is_multigraph() and w_sh is None:
            for u in nodes:
                nbrs = set(G[u])
                if not nbrs or u in nbrs or any(v in G[v] for v in nbrs):
                    continue
                sub = G.subgraph(nbrs)
                borgatti = len(nbrs) - (2.0 * sub.number_of_edges()) / len(nbrs)
                if not _val_equal_nan_aware(es_sparse[u], borgatti):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"effective_size_borgatti({u!r})",
                            borgatti,
                            es_sparse[u],
                        )
                    )
                    break

        c_sparse = nx.constraint(G, nodes=None, weight=w_sh)
        if check_py_sh and py_nodes:
            c_py = nx.constraint(G, nodes=py_nodes, weight=w_sh)
            for u in py_nodes:
                nbrs_u = set(nx.all_neighbors(G, u))
                if not nbrs_u:
                    if not (_is_nan(c_sparse[u]) and _is_nan(c_py[u])):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"constraint_isolated({u!r})",
                                "nan / nan",
                                (c_sparse[u], c_py[u]),
                            )
                        )
                        break
                elif all(v == u for v in nbrs_u):
                    # Upstream gh-6916 contract: nodes=None -> nan, nodes=[...] -> local_constraint(u, u).
                    if not _is_nan(c_sparse[u]):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"constraint_selfloop_only_sparse({u!r})",
                                "nan",
                                c_sparse[u],
                            )
                        )
                        break
                    exp_lc = nx.local_constraint(G, u, u, weight=w_sh)
                    if not _val_equal_nan_aware(c_py[u], exp_lc):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"constraint_selfloop_only_py({u!r})",
                                exp_lc,
                                c_py[u],
                            )
                        )
                        break
                elif not _val_equal_nan_aware(c_sparse[u], c_py[u]):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"constraint_sparse_vs_py({u!r})",
                            c_py[u],
                            c_sparse[u],
                        )
                    )
                    break

        # Exact Fraction oracle on finite non-underflowing graphs.
        if (
            (case.case_index < 20 or case.case_index % 3 == 0)
            and not meta["has_nonfinite"]
            and not meta["has_float_underflow_exact"]
            and not (meta["has_decimal"] and meta["has_float"])
        ):
            es_ref, con_ref = _ref_structural_holes_frac(G, w_sh)
            for u in nodes:
                if not _val_equal_nan_aware(
                    es_sparse[u], es_ref[u], rel_tol=1e-6, abs_tol=1e-8
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"effective_size_exact_ref({u!r})",
                            es_ref[u],
                            es_sparse[u],
                        )
                    )
                    break
                if not _val_equal_nan_aware(
                    c_sparse[u], con_ref[u], rel_tol=1e-6, abs_tol=1e-8
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"constraint_exact_ref({u!r})",
                            con_ref[u],
                            c_sparse[u],
                        )
                    )
                    break

    # 1B. centrality/group: Everett-Borgatti brute-force & prominent_group OPT
    run_sp_cent = (
        case.case_index < 20
        or case.case_index % 2 == 0
        or case.weight_is_callable_hiding
        or meta["weight_regime"] in ("narrow_numpy_u8", "narrow_numpy_i8")
    )
    can_group_sp = (
        run_sp_cent
        and n >= 3
        and not meta["has_negative"]
        and not meta["has_zero"]
        and not meta["has_nonfinite"]
        and not meta["has_float_overflow_exact"]
        and not meta["has_float_underflow_exact"]
        and not (meta["has_decimal"] and meta["has_float"])
        and meta["max_abs_w"] <= 1e150
    )
    sp_paths_cached: dict[Any, dict[Any, list[list[Any]]]] | None = None
    if can_group_sp:
        w_gb = case.weight_arg
        _, sp_paths = _all_shortest_paths_exact(G, nodes, w_gb)
        if not case.weight_is_callable_hiding:
            sp_paths_cached = sp_paths
        c1 = [nodes[0]]
        c2 = nodes[:2]
        all_gb_combos = ((False, False), (False, True), (True, False), (True, True))
        gb_combos = (
            ((False, True), (True, False))
            if case.case_index < 20
            else (all_gb_combos[case.case_index % 4],)
        )
        for ep, norm in gb_combos:
            exp_c1 = _ref_group_betweenness(
                nodes,
                sp_paths,
                set(c1),
                is_directed=is_dir,
                endpoints=ep,
                normalized=norm,
            )
            exp_c2 = _ref_group_betweenness(
                nodes,
                sp_paths,
                set(c2),
                is_directed=is_dir,
                endpoints=ep,
                normalized=norm,
            )
            try:
                got_list = nx.group_betweenness_centrality(
                    G, [c1, c2], normalized=norm, weight=w_gb, endpoints=ep
                )
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"group_betweenness_eval(ep={ep},norm={norm},{meta['weight_regime']})",
                        [exp_c1, exp_c2],
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                break
            if not (
                _num_close(got_list[0], exp_c1, rel_tol=1e-7, abs_tol=1e-9)
                and _num_close(got_list[1], exp_c2, rel_tol=1e-7, abs_tol=1e-9)
            ):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"group_betweenness(ep={ep},norm={norm})",
                        [exp_c1, exp_c2],
                        got_list,
                    )
                )
                break

        k_pg = 2 if n >= 4 else 1
        pg_eps: tuple[bool, ...] = (
            (bool(case.case_index % 2),)
            if case.case_index < 20
            else (
                (bool((case.case_index // 4) % 2),)
                if (
                    case.case_index % 4 == 0
                    or meta["weight_regime"] in ("narrow_numpy_u8", "narrow_numpy_i8")
                )
                else ()
            )
        )
        for ep in pg_eps:
            excluded: list[Any] | None = [nodes[-1]] if n >= 5 else None
            cands = [u for u in nodes if excluded is None or u not in excluded]
            best_opt = max(
                _ref_group_betweenness(
                    nodes,
                    sp_paths,
                    set(comb),
                    is_directed=is_dir,
                    endpoints=ep,
                    normalized=True,
                )
                for comb in itertools.combinations(cands, k_pg)
            )
            try:
                pg_val, pg_grp = nx.prominent_group(
                    G,
                    k_pg,
                    weight=w_gb,
                    C=excluded,
                    endpoints=ep,
                    normalized=True,
                )
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"prominent_group_eval(ep={ep},{meta['weight_regime']})",
                        best_opt,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                break
            if len(pg_grp) != k_pg or not set(pg_grp).issubset(set(cands)):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"prominent_group_valid(ep={ep})",
                        f"k={k_pg} subset of candidates",
                        pg_grp,
                    )
                )
            else:
                actual_grp_val = _ref_group_betweenness(
                    nodes,
                    sp_paths,
                    set(pg_grp),
                    is_directed=is_dir,
                    endpoints=ep,
                    normalized=True,
                )
                if not _num_close(
                    pg_val, best_opt, rel_tol=1e-7, abs_tol=1e-9
                ) or not _num_close(
                    actual_grp_val, best_opt, rel_tol=1e-7, abs_tol=1e-9
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"prominent_group_opt(ep={ep},C={excluded is not None})",
                            best_opt,
                            (pg_val, actual_grp_val, pg_grp),
                        )
                    )

    if n >= 2:
        grp_d = set(nodes[: max(1, n // 2)])
        denom_d = n - len(grp_d)
        if not isinstance(G, nx.DiGraph):
            nbrs_d = {v for u in grp_d for v in G[u]} - grp_d
            exp_gdc = len(nbrs_d) / denom_d
            got_gdc = nx.group_degree_centrality(G, grp_d)
            if not _num_close(got_gdc, exp_gdc):
                diffs.append(
                    _make_discrepancy(case, "group_degree_centrality", exp_gdc, got_gdc)
                )
        else:
            out_nbrs = {v for u in grp_d for v in G.successors(u)} - grp_d
            in_nbrs = {v for u in grp_d for v in G.predecessors(u)} - grp_d
            got_out = nx.group_out_degree_centrality(G, grp_d)
            got_in = nx.group_in_degree_centrality(G, grp_d)
            if not _num_close(got_out, len(out_nbrs) / denom_d):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "group_out_degree_centrality",
                        len(out_nbrs) / denom_d,
                        got_out,
                    )
                )
            if not _num_close(got_in, len(in_nbrs) / denom_d):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "group_in_degree_centrality",
                        len(in_nbrs) / denom_d,
                        got_in,
                    )
                )

    # 1C. centrality/percolation: exact Fraction oracle + scale invariance (1e300, 1e-300, 1e400)
    if (
        run_sp_cent
        and n >= 3
        and not case.weight_is_callable_hiding
        and not meta["has_negative"]
        and not meta["has_zero"]
        and not meta["has_nonfinite"]
        and not meta["has_float_overflow_exact"]
        and not meta["has_float_underflow_exact"]
        and not (meta["has_decimal"] and meta["has_float"])
        and meta["max_abs_w"] <= 1e150
    ):
        base_states = {u: (i + 1) for i, u in enumerate(nodes)}
        pc_ref = _ref_percolation_frac(
            G, nodes, base_states, w_key, paths=sp_paths_cached
        )
        try:
            pc_got = nx.percolation_centrality(G, states=base_states, weight=w_key)
        except Exception as exc:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"percolation_eval({meta['weight_regime']})",
                    pc_ref,
                    f"{type(exc).__name__}: {exc}",
                )
            )
            pc_got = None
        if pc_got is not None:
            for u in nodes:
                if not _num_close(pc_got[u], pc_ref[u], rel_tol=1e-7, abs_tol=1e-9):
                    diffs.append(
                        _make_discrepancy(
                            case, f"percolation_exact({u!r})", pc_ref[u], pc_got[u]
                        )
                    )
                    break
            # Float 1e300 / 1e-300 state scale invariance.
            if case.case_index % 5 == 0:
                for scale_lbl, factor in (("1e300", 1e300), ("1e-300", 1e-300)):
                    sc_states = {u: float(i + 1) * factor for i, u in enumerate(nodes)}
                    pc_sc = nx.percolation_centrality(G, states=sc_states, weight=w_key)
                    for u in nodes:
                        if not _num_close(
                            pc_sc[u], pc_got[u], rel_tol=1e-7, abs_tol=1e-9
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"percolation_scale_{scale_lbl}({u!r})",
                                    pc_got[u],
                                    pc_sc[u],
                                )
                            )
                            break

    # Exact extreme 1e400 percolation states (Decimal('1e400'), Fraction(10**400), int(10**400)).
    if (
        n >= 3
        and G.number_of_edges() > 0
        and (case.case_index == 6 or meta["weight_regime"] == "extreme_exact_1e400")
    ):
        base_states_u = {u: (i + 1) for i, u in enumerate(nodes)}
        pc_base = nx.percolation_centrality(G, states=base_states_u, weight=None)
        extreme_state_sets: tuple[tuple[str, dict[Any, Any]], ...] = (
            (
                "decimal_1e400",
                {u: Decimal(i + 1) * Decimal("1e400") for i, u in enumerate(nodes)},
            ),
            (
                "fraction_1e400",
                {u: Fraction((i + 1) * (10**400), 3) for i, u in enumerate(nodes)},
            ),
            (
                "int_1e400",
                {u: (i + 1) * (10**400) for i, u in enumerate(nodes)},
            ),
        )
        for lbl_s, big_states in extreme_state_sets:
            try:
                pc_big = nx.percolation_centrality(G, states=big_states, weight=None)
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"percolation_states_{lbl_s}",
                        pc_base,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            for u in nodes:
                if not _val_equal_nan_aware(
                    pc_big[u], pc_base[u], rel_tol=1e-7, abs_tol=1e-9
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"percolation_states_{lbl_s}({u!r})",
                            pc_base[u],
                            pc_big[u],
                        )
                    )
                    break

    # 1D. centrality/dispersion: exact formula + relabeling invariance
    if case.case_index < 20 or case.case_index % 3 == 0:
        disp_all = nx.dispersion(G)
        for u in nodes:
            for v in G[u]:
                exp_d = _ref_dispersion_pair(G, u, v, normalized=True)
                if not _num_close(disp_all[u][v], exp_d):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"dispersion_exact({u!r},{v!r})",
                            exp_d,
                            disp_all[u][v],
                        )
                    )
                    break
        if n >= 2:
            rev_map = {u: f"rel_{n - 1 - i}" for i, u in enumerate(nodes)}
            G_rel = nx.relabel_nodes(G, rev_map, copy=True)
            disp_rel = nx.dispersion(G_rel)
            for u in nodes:
                for v in G[u]:
                    if not _num_close(disp_rel[rev_map[u]][rev_map[v]], disp_all[u][v]):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"dispersion_relabel_invariance({u!r},{v!r})",
                                disp_all[u][v],
                                disp_rel[rev_map[u]][rev_map[v]],
                            )
                        )
                        break

    # 1E. centrality/load: cutoff=0, zero+pos DAG DP, leaf-load=0, strict-pos exact
    if case.case_index < 20 or case.case_index % 3 == 0:
        lc_c0_u = nx.load_centrality(G, cutoff=0, weight=None)
        if any(val != 0.0 for val in lc_c0_u.values()):
            diffs.append(
                _make_discrepancy(
                    case, "load_centrality_cutoff0_unweighted", 0.0, lc_c0_u
                )
            )
    if case.case_index < 20 or case.case_index % 3 == 0:
        lc_unw = nx.load_centrality(G, normalized=True, weight=None)
        lc_unw_ref = _ref_load_strict_pos(G, nodes, None, normalized=True)
        for u in nodes:
            if not _num_close(lc_unw[u], lc_unw_ref[u], rel_tol=1e-7, abs_tol=1e-9):
                diffs.append(
                    _make_discrepancy(
                        case, f"load_unweighted({u!r})", lc_unw_ref[u], lc_unw[u]
                    )
                )
                break
        if n >= 1 and (case.case_index < 20 or case.case_index % 4 == 0):
            lc_single = nx.load_centrality(G, v=nodes[0], normalized=True, weight=None)
            if not _num_close(lc_single, lc_unw[nodes[0]], rel_tol=1e-7, abs_tol=1e-9):
                diffs.append(
                    _make_discrepancy(
                        case, "load_single_node_parity", lc_unw[nodes[0]], lc_single
                    )
                )

    can_load_w = (
        w_key is not None
        and (case.case_index < 20 or case.case_index % 2 == 0 or meta["has_zero"])
        and not meta["has_negative"]
        and not meta["has_nonfinite"]
        and not meta["has_float_overflow_exact"]
        and not (meta["has_decimal"] and meta["has_float"])
        and meta["max_abs_w"] <= 1e150
    )
    if can_load_w:
        lc_w = nx.load_centrality(G, normalized=False, weight=w_key)
        # Cutoff=0 with zero_and_pos must still run cleanly and be non-negative.
        lc_w0 = nx.load_centrality(G, cutoff=0, normalized=False, weight=w_key)
        if any(val < -1e-12 for val in lc_w0.values()):
            diffs.append(_make_discrepancy(case, "load_cutoff0_nonneg", ">= 0", lc_w0))
        # Undirected leaf nodes (<= 1 distinct non-self neighbor) have load == 0.
        if not is_dir:
            for u in nodes:
                nonloop_nbrs = set(G[u]) - {u}
                if len(nonloop_nbrs) <= 1 and not _num_close(
                    lc_w[u], 0.0, rel_tol=1e-9, abs_tol=1e-12
                ):
                    diffs.append(
                        _make_discrepancy(
                            case, f"load_undirected_leaf_zero({u!r})", 0.0, lc_w[u]
                        )
                    )
                    break
        if not meta["has_zero"]:
            lc_w_ref = _ref_load_strict_pos(G, nodes, w_key, normalized=False)
            for u in nodes:
                if not _num_close(lc_w[u], lc_w_ref[u], rel_tol=1e-7, abs_tol=1e-9):
                    diffs.append(
                        _make_discrepancy(
                            case, f"load_pos_exact({u!r})", lc_w_ref[u], lc_w[u]
                        )
                    )
                    break

    # 1F. centrality/flow_matrix: current_flow_{betweenness,closeness}_centrality
    if is_dir:
        err = _expect_exc(
            case,
            "cfbc_directed_not_impl",
            nx.NetworkXNotImplemented,
            lambda: nx.current_flow_betweenness_centrality(G),
        )
        if err:
            diffs.append(err)
    elif n >= 2:
        if not nx.is_connected(G):
            for fname, fn in (
                (
                    "cfbc_disconnected",
                    lambda: nx.current_flow_betweenness_centrality(G),
                ),
                ("cfcc_disconnected", lambda: nx.current_flow_closeness_centrality(G)),
            ):
                err = _expect_exc(case, fname, nx.NetworkXError, fn)
                if err:
                    diffs.append(err)
        elif not case.weight_is_callable_hiding:
            # Classify non-self-loop net conductances on connected undirected G.
            pair_nonfinite = False
            pair_negative = False
            nonzero_adj: dict[Any, list[Any]] = {u: [] for u in nodes}
            seen_u: set[Any] = set()
            is_multi = G.is_multigraph()
            for u in nodes:
                seen_u.add(u)
                for v in G[u]:
                    if v in seen_u:
                        continue
                    if w_key is None:
                        c_val: Fraction | None = Fraction(
                            len(G[u][v]) if is_multi else 1
                        )
                    else:
                        raw_ws = (
                            [d.get(w_key, 1) for d in G[u][v].values()]
                            if is_multi
                            else [G[u][v].get(w_key, 1)]
                        )
                        if any(not _is_finite(rw) for rw in raw_ws):
                            pair_nonfinite = True
                            c_val = None
                        else:
                            c_val = sum(
                                (_to_fraction(rw) for rw in raw_ws), Fraction(0)
                            )
                    if c_val is not None:
                        if c_val < 0:
                            pair_negative = True
                        if c_val != 0:
                            nonzero_adj[u].append(v)
                            nonzero_adj[v].append(u)

            # Check weighted connectivity on nonzero conductance subgraph.
            visited_cf = {nodes[0]}
            q_cf: deque[Any] = deque([nodes[0]])
            while q_cf:
                cur = q_cf.popleft()
                for nb in nonzero_adj[cur]:
                    if nb not in visited_cf:
                        visited_cf.add(nb)
                        q_cf.append(nb)
            weighted_connected = len(visited_cf) == n

            if pair_nonfinite or not weighted_connected or pair_negative:
                for fname, fn in (
                    (
                        "cfbc_invalid_weight_or_disc",
                        lambda: nx.current_flow_betweenness_centrality(G, weight=w_key),
                    ),
                    (
                        "cfcc_invalid_weight_or_disc",
                        lambda: nx.current_flow_closeness_centrality(G, weight=w_key),
                    ),
                ):
                    err = _expect_exc(case, fname, nx.NetworkXError, fn)
                    if err:
                        diffs.append(err)
            elif not meta["has_float_underflow_exact"]:
                ref_cfbc, ref_cfcc = _ref_current_flow_scaled(G, nodes, w_key)
                try:
                    got_cfbc = nx.current_flow_betweenness_centrality(
                        G, weight=w_key, solver="full"
                    )
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"cfbc_eval({meta['weight_regime']})",
                            ref_cfbc,
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                else:
                    for u in nodes:
                        if not _num_close(
                            got_cfbc[u], ref_cfbc[u], rel_tol=1e-6, abs_tol=1e-8
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"cfbc_exact({u!r})",
                                    ref_cfbc[u],
                                    got_cfbc[u],
                                )
                            )
                            break

                try:
                    got_cfcc = nx.current_flow_closeness_centrality(
                        G, weight=w_key, solver="lu"
                    )
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"cfcc_eval({meta['weight_regime']})",
                            ref_cfcc,
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                else:
                    for u in nodes:
                        if not _val_equal_nan_aware(
                            got_cfcc[u], ref_cfcc[u], rel_tol=1e-6, abs_tol=1e-8
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"cfcc_exact({u!r})",
                                    ref_cfcc[u],
                                    got_cfcc[u],
                                )
                            )
                            break

                # Self-loop inf/nan ignore contract on small copy.
                if (
                    w_key is not None
                    and meta["max_abs_w"] <= 1e100
                    and (case.case_index % 4 == 0 or case.case_index < 20)
                ):
                    G_loop = _clone_graph_with_scaled_weights(G, w_key, lambda x: x)
                    G_loop.add_edge(nodes[0], nodes[0], **{w_key: float("nan")})
                    if G_loop.is_multigraph():
                        G_loop.add_edge(nodes[0], nodes[0], **{w_key: float("inf")})
                    cfbc_loop = nx.current_flow_betweenness_centrality(
                        G_loop, weight=w_key, solver="lu"
                    )
                    for u in nodes:
                        if not _num_close(
                            cfbc_loop[u], ref_cfbc[u], rel_tol=1e-6, abs_tol=1e-8
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"cfbc_selfloop_nan_ignore({u!r})",
                                    ref_cfbc[u],
                                    cfbc_loop[u],
                                )
                            )
                            break

    return diffs


# ---------------------------------------------------------------------------
# Group 2: Isomorphism (ISMAGS, Temporal VF2, MatchHelpers) & Similarity (GED)
# ---------------------------------------------------------------------------


def _ref_max_common_induced_size(
    G1: nx.Graph,
    G2: nx.Graph,
    *,
    directed: bool,
) -> int:
    """Brute-force exact maximum common induced subgraph order for ``n <= 4``."""
    n1_list = list(G1.nodes())
    n2_list = list(G2.nodes())
    max_k = min(len(n1_list), len(n2_list))
    for k in range(max_k, 0, -1):
        for sub2 in itertools.combinations(n2_list, k):
            for perm1 in itertools.permutations(n1_list, k):
                ok = True
                for i in range(k):
                    u1, u2 = perm1[i], sub2[i]
                    if G1.number_of_edges(u1, u1) != G2.number_of_edges(u2, u2):
                        ok = False
                        break
                    j_start = 0 if directed else i + 1
                    for j in range(j_start, k):
                        if i == j:
                            continue
                        v1, v2 = perm1[j], sub2[j]
                        if G1.number_of_edges(u1, v1) != G2.number_of_edges(u2, v2):
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    return k
    return 0


def _ref_temporal_subgraph_isomorphisms(
    T1: nx.Graph,
    T2: nx.Graph,
    t_attr: str,
    delta: int,
) -> set[frozenset[tuple[Any, Any]]]:
    """Exact brute-force temporal induced subgraph isomorphism oracle (``|V(T1)| <= 4``)."""
    n1 = list(T1.nodes())
    n2 = list(T2.nodes())
    k = len(n2)
    if k > len(n1):
        return set()
    directed = T1.is_directed()
    is_multi = T1.is_multigraph()
    valid: set[frozenset[tuple[Any, Any]]] = set()

    def _edge_times(G: nx.Graph, u: Any, v: Any) -> list[int]:
        if v not in G[u]:
            return []
        if is_multi:
            return [int(ed[t_attr]) for ed in G[u][v].values()]
        return [int(G[u][v][t_attr])]

    for perm1 in itertools.permutations(n1, k):
        # 1. Check syntactic induced subgraph isomorphism (including self-loops & multiedges).
        syn_ok = True
        for i in range(k):
            u1, u2 = perm1[i], n2[i]
            if T1.number_of_edges(u1, u1) != T2.number_of_edges(u2, u2):
                syn_ok = False
                break
            j_start = 0 if directed else i + 1
            for j in range(j_start, k):
                if i == j:
                    continue
                v1, v2 = perm1[j], n2[j]
                if T1.number_of_edges(u1, v1) != T2.number_of_edges(u2, v2):
                    syn_ok = False
                    break
            if not syn_ok:
                break
        if not syn_ok:
            continue

        # 2. Check Redmond-Cunningham temporal feasibility on induced subgraph T1[S].
        s_nodes = set(perm1)
        temp_ok = True
        if not isinstance(T1, nx.DiGraph):
            for u in s_nodes:
                dates: list[int] = []
                for v in T1[u]:
                    if v in s_nodes:
                        dates.extend(_edge_times(T1, u, v))
                if dates and (max(dates) - min(dates) > delta):
                    temp_ok = False
                    break
        else:
            for u in s_nodes:
                pred_dates: list[int] = []
                succ_dates: list[int] = []
                for p in T1.predecessors(u):
                    if p in s_nodes:
                        pred_dates.extend(_edge_times(T1, p, u))
                for s in T1.successors(u):
                    if s in s_nodes:
                        succ_dates.extend(_edge_times(T1, u, s))
                all_d = pred_dates + succ_dates
                if all_d and (max(all_d) - min(all_d) > delta):
                    temp_ok = False
                    break
                if pred_dates and succ_dates and min(succ_dates) < max(pred_dates):
                    temp_ok = False
                    break
        if temp_ok:
            valid.add(frozenset(zip(perm1, n2)))
    return valid


def _ref_exact_ged(
    G1: nx.Graph,
    G2: nx.Graph,
    *,
    node_attr: str | None = None,
    edge_attr: str | None = None,
) -> int:
    """Brute-force exact GED (``|V| <= 3``) with strict self-loop pairing."""
    v1 = list(G1.nodes())
    v2 = list(G2.nodes())
    n1, n2 = len(v1), len(v2)
    directed = G1.is_directed()
    is_multi = G1.is_multigraph()

    def _pair_edge_attrs(G: nx.Graph, u: Any, v: Any) -> list[Any]:
        if v not in G[u]:
            return []
        if is_multi:
            return [
                None if edge_attr is None else d.get(edge_attr)
                for d in G[u][v].values()
            ]
        return [None if edge_attr is None else G[u][v].get(edge_attr)]

    def _canonical_pairs(
        G: nx.Graph, vlist: list[Any]
    ) -> dict[tuple[Any, Any], list[Any]]:
        out: dict[tuple[Any, Any], list[Any]] = {}
        for i, u in enumerate(vlist):
            j_start = 0 if directed else i
            for j in range(j_start, len(vlist)):
                v = vlist[j]
                attrs = _pair_edge_attrs(G, u, v)
                if attrs:
                    out[(u, v)] = attrs
        return out

    e1_map = _canonical_pairs(G1, v1)
    e2_map = _canonical_pairs(G2, v2)
    best = 10**9

    for k in range(min(n1, n2) + 1):
        for sub1 in itertools.combinations(v1, k):
            for perm2 in itertools.permutations(v2, k):
                fwd = dict(zip(sub1, perm2))
                cost = (n1 - k) + (n2 - k)
                if node_attr is not None:
                    for u1, u2 in fwd.items():
                        if G1.nodes[u1].get(node_attr) != G2.nodes[u2].get(node_attr):
                            cost += 1
                if cost >= best:
                    continue

                # Map edges of G1 whose endpoints are both matched.
                matched_e2_keys: set[tuple[Any, Any]] = set()
                v2_idx = {u: i for i, u in enumerate(v2)}
                for (u1, w1), attrs1 in e1_map.items():
                    if u1 not in fwd or w1 not in fwd:
                        cost += len(attrs1)
                        continue
                    u2, w2 = fwd[u1], fwd[w1]
                    if not directed and v2_idx[u2] > v2_idx[w2]:
                        u2, w2 = w2, u2
                    key2 = (u2, w2)
                    matched_e2_keys.add(key2)
                    attrs2 = e2_map.get(key2, [])
                    if edge_attr is None:
                        cost += abs(len(attrs1) - len(attrs2))
                    else:
                        c1 = Counter(attrs1)
                        c2 = Counter(attrs2)
                        zero_matches = sum(min(c1[val], c2[val]) for val in c1)
                        cost += max(len(attrs1), len(attrs2)) - zero_matches
                for key2, attrs2 in e2_map.items():
                    if key2 not in matched_e2_keys:
                        cost += len(attrs2)
                if cost < best:
                    best = cost
    return best


def _check_isomorphism_and_similarity(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    _w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    cls = GRAPH_CLASSES[type(G).__name__]
    rng = random.Random(case.seed * 1009 + case.case_index * 37 + 202)

    # 2A. ISMAGS: shared cache, induced directed reverse-edge check, self-loop edge_match, LCS
    sub_n = min(n, 4)
    if case.case_index < 20 or case.case_index % 3 == 0:
        G_iso: nx.Graph = cls()
        sub_nodes = nodes[:sub_n]
        for u in sub_nodes:
            G_iso.add_node(u, lbl=G.nodes[u].get("lbl", "A"))
        for u, v, _, _ in _iter_edges(G.subgraph(sub_nodes)):
            if is_multi and G_iso.number_of_edges(u, v) >= 2:
                continue
            G_iso.add_edge(u, v, ec="R" if u == v else "E")

        rel_map = {u: f"iso_{i}" for i, u in enumerate(sub_nodes)}
        G_rel = nx.relabel_nodes(G_iso, rel_map, copy=True)

        nm = iso.categorical_node_match("lbl", "A")
        em = (
            iso.categorical_multiedge_match("ec", "E")
            if is_multi
            else iso.categorical_edge_match("ec", "E")
        )
        shared_cache: dict[Any, Any] = {}
        im1 = iso.ISMAGS(G_iso, G_rel, node_match=nm, edge_match=em, cache=shared_cache)
        im2 = iso.ISMAGS(G_rel, G_iso, node_match=nm, edge_match=em, cache=shared_cache)
        if not im1.is_isomorphic() or not im2.is_isomorphic():
            diffs.append(
                _make_discrepancy(
                    case,
                    "ismags_self_relabeled_cached",
                    True,
                    (im1.is_isomorphic(), im2.is_isomorphic()),
                )
            )

        # Verify ISMAGS isomorphisms_iter(symmetry=False) matches VF2 on simple graphs.
        if not is_multi:
            vf_cls = iso.DiGraphMatcher if is_dir else iso.GraphMatcher
            vf = vf_cls(G_iso, G_rel, node_match=nm, edge_match=em)
            vf_maps = {frozenset(m.items()) for m in vf.isomorphisms_iter()}
            im_maps = {
                frozenset(m.items()) for m in im1.isomorphisms_iter(symmetry=False)
            }
            if im_maps != vf_maps:
                diffs.append(
                    _make_discrepancy(
                        case, "ismags_vs_vf2_maps", len(vf_maps), len(im_maps)
                    )
                )

        # Largest common induced subgraph (including opaque/non-comparable nodes!).
        if (
            not is_multi
            and 1 <= sub_n <= 4
            and (case.case_index < 20 or case.case_index % 4 == 0)
        ):
            H_lcs: nx.Graph = cls()
            h_nodes = sub_nodes[: max(1, sub_n - (1 if sub_n >= 3 else 0))]
            H_lcs.add_nodes_from(h_nodes)
            for u, v, _, _ in _iter_edges(G_iso.subgraph(h_nodes)):
                H_lcs.add_edge(u, v)
            if len(h_nodes) >= 2:
                if H_lcs.has_edge(h_nodes[0], h_nodes[1]):
                    H_lcs.remove_edge(h_nodes[0], h_nodes[1])
                else:
                    H_lcs.add_edge(h_nodes[0], h_nodes[1])
            lcs_res = list(iso.ISMAGS(G_iso, H_lcs).largest_common_subgraph())
            exp_lcs_size = _ref_max_common_induced_size(G_iso, H_lcs, directed=is_dir)
            got_lcs_size = len(lcs_res[0]) if lcs_res else 0
            if got_lcs_size != exp_lcs_size:
                diffs.append(
                    _make_discrepancy(
                        case, "ismags_lcs_size", exp_lcs_size, got_lcs_size
                    )
                )
            elif lcs_res:
                m0 = lcs_res[0]
                if len(set(m0.values())) != len(m0):
                    diffs.append(
                        _make_discrepancy(case, "ismags_lcs_injective", "bijection", m0)
                    )
                else:
                    for u1, u2 in m0.items():
                        for v1, v2 in m0.items():
                            if G_iso.has_edge(u1, v1) != H_lcs.has_edge(u2, v2):
                                diffs.append(
                                    _make_discrepancy(
                                        case, "ismags_lcs_edge_preserve", True, m0
                                    )
                                )
                                break

    # Self-loop edge_match color mismatch must NOT be isomorphic in ISMAGS.
    if (
        not is_multi
        and sub_n >= 1
        and (case.case_index < 20 or case.case_index % 4 == 0)
    ):
        sl1: nx.Graph = cls()
        sl2: nx.Graph = cls()
        sl1.add_node(nodes[0], lbl="A")
        sl2.add_node(nodes[0], lbl="A")
        sl1.add_edge(nodes[0], nodes[0], ec="R")
        sl2.add_edge(nodes[0], nodes[0], ec="B")
        im_sl = iso.ISMAGS(sl1, sl2, edge_match=iso.categorical_edge_match("ec", "E"))
        if im_sl.is_isomorphic():
            diffs.append(
                _make_discrepancy(
                    case, "ismags_selfloop_edge_color_mismatch", False, True
                )
            )

    # Directed induced reverse-edge trap: reciprocal 2-cycle must NOT match 1-way edge.
    if is_dir and not is_multi and (case.case_index < 20 or case.case_index % 3 == 0):
        d_big = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
        d_pat = nx.DiGraph([("a", "b")])
        got_sub = list(
            iso.ISMAGS(d_big, d_pat).subgraph_isomorphisms_iter(symmetry=False)
        )
        exp_sub = list(iso.DiGraphMatcher(d_big, d_pat).subgraph_isomorphisms_iter())
        if {frozenset(m.items()) for m in got_sub} != {
            frozenset(m.items()) for m in exp_sub
        }:
            diffs.append(
                _make_discrepancy(
                    case, "ismags_directed_induced_reverse_edge", exp_sub, got_sub
                )
            )

    # 2B. TimeRespectingGraphMatcher / TimeRespectingDiGraphMatcher
    if 1 <= n <= 6 and (case.case_index < 20 or case.case_index % 3 == 0):
        t_n = min(n, 4)
        use_falsy = case.case_index % 2 == 1 or case.case_index in (2, 3, 18)
        t1_nodes: list[Any] = [0, "", 1, 2][:t_n] if use_falsy else list(nodes[:t_n])
        t_remap = dict(zip(nodes[:t_n], t1_nodes))
        T1: nx.Graph = cls()
        T1.add_nodes_from(t1_nodes)
        for u, v, _, _ in _iter_edges(G.subgraph(nodes[:t_n])):
            ru, rv = t_remap[u], t_remap[v]
            if is_multi and T1.number_of_edges(ru, rv) >= 2:
                continue
            T1.add_edge(ru, rv, t=rng.randint(0, 5))
        # Ensure interesting temporal edge cases (self-loop & directed 2-cycle).
        if t_n >= 2 and case.case_index % 3 == 0:
            if not T1.has_edge(t1_nodes[0], t1_nodes[1]):
                T1.add_edge(t1_nodes[0], t1_nodes[1], t=1)
            if is_dir and not T1.has_edge(t1_nodes[1], t1_nodes[0]):
                T1.add_edge(t1_nodes[1], t1_nodes[0], t=rng.choice((1, 3)))
        if (
            t_n >= 1
            and case.case_index % 4 == 0
            and not T1.has_edge(t1_nodes[0], t1_nodes[0])
        ):
            T1.add_edge(t1_nodes[0], t1_nodes[0], t=rng.choice((0, 4)))

        pat_k = min(t_n, 3)
        T2_raw = T1.subgraph(t1_nodes[:pat_k])
        T2: nx.Graph = cls()
        p_names = [f"p{i}" for i in range(pat_k)]
        p_map = dict(zip(t1_nodes[:pat_k], p_names))
        T2.add_nodes_from(p_names)
        for u, v, _, _ in _iter_edges(T2_raw):
            T2.add_edge(p_map[u], p_map[v])

        delta = 2
        tm_cls = (
            iso.TimeRespectingDiGraphMatcher
            if is_dir
            else iso.TimeRespectingGraphMatcher
        )
        tm = tm_cls(T1, T2, "t", delta)
        got_tm = {frozenset(m.items()) for m in tm.subgraph_isomorphisms_iter()}
        exp_tm = _ref_temporal_subgraph_isomorphisms(T1, T2, "t", delta)
        if got_tm != exp_tm:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"temporal_vf2(falsy={use_falsy},multi={is_multi})",
                    len(exp_tm),
                    f"got {len(got_tm)} (missing={len(exp_tm - got_tm)}, extra={len(got_tm - exp_tm)})",
                )
            )

    # 2C. matchhelpers: bijection vs set semantics
    if case.case_index < 20 or case.case_index % 5 == 0:
        d_two = {0: {"w": 1.0, "c": "A"}, 1: {"w": 1.0, "c": "A"}}
        d_one = {0: {"w": 1.0, "c": "A"}}
        d_dup_a = {
            0: {"w": 1.0, "c": "A"},
            1: {"w": 1.0, "c": "A"},
            2: {"w": 2.0, "c": "B"},
        }
        d_dup_b = {
            0: {"w": 1.0, "c": "A"},
            1: {"w": 2.0, "c": "B"},
            2: {"w": 2.0, "c": "B"},
        }
        d_perm = {
            7: {"w": 2.0, "c": "B"},
            9: {"w": 1.0, "c": "A"},
            11: {"w": 1.0, "c": "A"},
        }
        cat_m = iso.categorical_multiedge_match("c", "X")
        num_m = iso.numerical_multiedge_match("w", 0.0)
        num_list_m = iso.numerical_multiedge_match(["w", "w"], [0.0, 0.0])
        gen_m = iso.generic_multiedge_match("w", 0.0, math.isclose)
        if not cat_m(d_two, d_one):
            diffs.append(
                _make_discrepancy(case, "matchhelpers_cat_set_semantics", True, False)
            )
        if num_m(d_two, d_one) or num_list_m(d_two, d_one) or gen_m(d_two, d_one):
            diffs.append(
                _make_discrepancy(
                    case, "matchhelpers_bijection_len_mismatch", False, True
                )
            )
        if num_m(d_dup_a, d_dup_b) or gen_m(d_dup_a, d_dup_b):
            diffs.append(
                _make_discrepancy(
                    case, "matchhelpers_bijection_mult_mismatch", False, True
                )
            )
        if not (num_m(d_dup_a, d_perm) and gen_m(d_dup_a, d_perm)):
            diffs.append(
                _make_discrepancy(case, "matchhelpers_bijection_perm", True, False)
            )
        if iso.matchhelpers.allclose([1.0], [1.0, 2.0]):
            diffs.append(
                _make_discrepancy(case, "matchhelpers_allclose_len", False, True)
            )

    # 2D. similarity: GED & optimal_edit_paths vs exact brute-force (with self-loops!)
    if 1 <= n <= 6 and (case.case_index < 15 or case.case_index % 6 == 0):
        g_k = min(n, 3)
        G1_ged: nx.Graph = cls()
        G2_ged: nx.Graph = cls()
        g_nodes = nodes[:g_k]
        for u in g_nodes:
            G1_ged.add_node(u, lbl=G.nodes[u].get("lbl", "A"))
            G2_ged.add_node(u, lbl=G.nodes[u].get("lbl", "A"))
        for u, v, _, _ in _iter_edges(G.subgraph(g_nodes)):
            if G1_ged.number_of_edges(u, v) < (2 if is_multi else 1):
                G1_ged.add_edge(u, v, ec="L" if u == v else "N")
            if G2_ged.number_of_edges(u, v) < (2 if is_multi else 1):
                G2_ged.add_edge(u, v, ec="L" if u == v else "N")
        # Perturb G2: inject or toggle a self-loop vs non-loop edge to stress
        # self-loop pairing in match_edges!
        if g_k >= 2:
            if not G1_ged.has_edge(g_nodes[0], g_nodes[1]):
                G1_ged.add_edge(g_nodes[0], g_nodes[1], ec="N")
            if G2_ged.has_edge(g_nodes[0], g_nodes[1]):
                G2_ged.remove_edge(g_nodes[0], g_nodes[1])
            if G2_ged.number_of_edges(g_nodes[0], g_nodes[0]) == 0:
                G2_ged.add_edge(g_nodes[0], g_nodes[0], ec="L")
        elif G2_ged.number_of_edges(g_nodes[0], g_nodes[0]) == 0:
            G2_ged.add_edge(g_nodes[0], g_nodes[0], ec="L")

        # Cap total edges <= 5 so exact GED search stays sub-millisecond.
        if G1_ged.number_of_edges() <= 5 and G2_ged.number_of_edges() <= 5:
            exp_ged = _ref_exact_ged(G1_ged, G2_ged)
            if case.case_index < 10:
                got_ged = nx.graph_edit_distance(G1_ged, G2_ged)
                if got_ged is None or not _num_close(got_ged, float(exp_ged)):
                    diffs.append(
                        _make_discrepancy(
                            case, "ged_exact_unlabeled", float(exp_ged), got_ged
                        )
                    )
            paths_opt, cost_opt = nx.optimal_edit_paths(G1_ged, G2_ged)
            if not _num_close(cost_opt, float(exp_ged)):
                diffs.append(
                    _make_discrepancy(
                        case, "optimal_edit_paths_cost", float(exp_ged), cost_opt
                    )
                )
            # No optimal edit path may pair a self-loop with a non-loop edge!
            for _, edge_path in paths_opt:
                for e1, e2 in edge_path:
                    if e1 is not None and e2 is not None:
                        sl_1 = e1[0] == e1[1]
                        sl_2 = e2[0] == e2[1]
                        if sl_1 != sl_2:
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    "ged_selfloop_paired_with_nonloop",
                                    "self-loop <-> self-loop only",
                                    (e1, e2),
                                )
                            )
                            break

            # Also verify custom edge_match on simple graphs (Commit 4faba1b7).
            if not is_multi and (case.case_index < 20 or case.case_index % 6 == 0):
                exp_ged_em = _ref_exact_ged(
                    G1_ged, G2_ged, node_attr="lbl", edge_attr="ec"
                )
                got_ged_em = nx.graph_edit_distance(
                    G1_ged,
                    G2_ged,
                    node_match=iso.categorical_node_match("lbl", "A"),
                    edge_match=iso.categorical_edge_match("ec", "N"),
                )
                if got_ged_em is None or not _num_close(got_ged_em, float(exp_ged_em)):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "ged_exact_labeled",
                            float(exp_ged_em),
                            got_ged_em,
                        )
                    )

    return diffs


# ---------------------------------------------------------------------------
# Group 3: Operators/Product, Bipartite, Coloring
# ---------------------------------------------------------------------------


def _ref_bipartite_modularity_frac(
    B: nx.Graph,
    communities: list[set[Any]],
    red: set[Any],
    weight: str | None,
    resolution: Fraction,
) -> float:
    """Exact ``Fraction`` Barber's bipartite modularity oracle."""
    blue = set(B.nodes()) - red
    deg: dict[Any, Fraction] = {u: Fraction(0) for u in B.nodes()}
    comm_of: dict[Any, int] = {}
    for idx_c, comm in enumerate(communities):
        for u in comm:
            comm_of[u] = idx_c
    intra = [Fraction(0) for _ in communities]
    for u, v, _, d in _iter_edges(B):
        w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
        deg[u] += w
        deg[v] += w
        if comm_of[u] == comm_of[v]:
            intra[comm_of[u]] += w
    m = sum((deg[u] for u in red), Fraction(0))
    if m == 0:
        return 0.0
    total = Fraction(0)
    for idx_c, comm in enumerate(communities):
        k_c = sum((deg[u] for u in comm & red), Fraction(0))
        d_c = sum((deg[u] for u in comm & blue), Fraction(0))
        total += intra[idx_c] / m - resolution * (k_c / m) * (d_c / m)
    return _fraction_to_float_saturated(total)


def _ref_reverse_havel_hakimi_edges(
    aseq: list[int], bseq: list[int]
) -> Counter[tuple[int, int]]:
    """Naive textbook reverse Havel-Hakimi (re-sorting ``bstubs`` every step)."""
    lena = len(aseq)
    astubs = [[aseq[i], i] for i in range(lena) if aseq[i] > 0]
    bstubs = [[bseq[j], lena + j] for j in range(len(bseq)) if bseq[j] > 0]
    astubs.sort()
    edges: Counter[tuple[int, int]] = Counter()
    while astubs:
        deg, u = astubs.pop()
        while deg > 0 and bstubs:
            bstubs.sort()
            k = min(deg, len(bstubs))
            for target in bstubs[:k]:
                v = target[1]
                edges[(min(u, v), max(u, v))] += 1
                target[0] -= 1
                if target[0] == 0:
                    bstubs.remove(target)
            deg -= k
    return edges


def _ref_dsatur_order(G: nx.Graph) -> list[Any]:
    """Independent pure-Python DSATUR vertex ordering oracle."""
    if len(G) == 0:
        return []
    degrees = dict(G.degree())
    colors: dict[Any, int] = {}
    order: list[Any] = []
    first = max(G, key=degrees.__getitem__)
    order.append(first)
    colors[first] = 0
    while len(colors) < len(G):
        sat = {
            v: len({colors[nb] for nb in nx.all_neighbors(G, v) if nb in colors})
            for v in G
            if v not in colors
        }
        nxt = max(sat, key=lambda v: (sat[v], degrees[v]))
        order.append(nxt)
        used = {colors[nb] for nb in nx.all_neighbors(G, nxt) if nb in colors}
        c = 0
        while c in used:
            c += 1
        colors[nxt] = c
    return order


def _check_products_bipartite_coloring(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    rng = random.Random(case.seed * 1013 + case.case_index * 53 + 303)

    # 3A. operators/product: Kronecker adjacency identities, to_directed() functoriality, rooted/corona
    gp_nodes = nodes[: min(n, 3)]
    G_p = G.subgraph(gp_nodes)
    h_multi = case.case_index % 2 == 1
    h_cls = (
        (nx.MultiDiGraph if h_multi else nx.DiGraph)
        if is_dir
        else (nx.MultiGraph if h_multi else nx.Graph)
    )
    H: nx.Graph = h_cls()
    H.add_nodes_from(("h0", "h1"))
    H.add_edge("h0", "h1")
    if h_multi:
        H.add_edge("h0", "h1")
    H.add_edge("h0", "h0")

    if case.case_index < 20 or case.case_index % 2 == 0:
        prod_nodes = [(u, v) for u in gp_nodes for v in ("h0", "h1")]
        A_G = nx.to_numpy_array(G_p, nodelist=gp_nodes, weight=None, dtype=np.int64)
        A_H = nx.to_numpy_array(H, nodelist=["h0", "h1"], weight=None, dtype=np.int64)
        I_G = np.eye(len(gp_nodes), dtype=np.int64)
        I_H = np.eye(2, dtype=np.int64)
        J_H = np.ones((2, 2), dtype=np.int64)
        prod_is_multi = is_multi or h_multi

        expected_kron: tuple[
            tuple[str, Callable[..., nx.Graph], np.ndarray[Any, Any]], ...
        ] = (
            ("tensor", nx.tensor_product, np.kron(A_G, A_H)),
            (
                "cartesian",
                nx.cartesian_product,
                np.kron(A_G, I_H) + np.kron(I_G, A_H),
            ),
            (
                "strong",
                nx.strong_product,
                np.kron(A_G, A_H) + np.kron(A_G, I_H) + np.kron(I_G, A_H),
            ),
            (
                "lexicographic",
                nx.lexicographic_product,
                np.kron(A_G, J_H) + np.kron(I_G, A_H),
            ),
        )
        selected_prods = (
            expected_kron
            if case.case_index in (0, 2, 3, 7, 11, 14, 17, 18)
            else (
                (expected_kron[(case.case_index // 2) % 4],)
                if case.case_index >= 20
                else (
                    (expected_kron[0], expected_kron[2])
                    if case.case_index % 2 == 0
                    else (expected_kron[1], expected_kron[3])
                )
            )
        )
        for pname, pfn, exp_mat in selected_prods:
            P = pfn(G_p, H)
            got_mat = nx.to_numpy_array(
                P, nodelist=prod_nodes, weight=None, dtype=np.int64
            )
            exp_adj = exp_mat if prod_is_multi else np.minimum(exp_mat, 1)
            if not np.array_equal(got_mat, exp_adj):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"product_{pname}_kronecker(multi_G={is_multi},multi_H={h_multi})",
                        exp_adj.tolist(),
                        got_mat.tolist(),
                    )
                )
            if not is_dir and (case.case_index < 20 or case.case_index % 4 == 0):
                P_dir = P.to_directed()
                P_f = pfn(G_p.to_directed(), H.to_directed())
                m1 = nx.to_numpy_array(
                    P_dir, nodelist=prod_nodes, weight=None, dtype=np.int64
                )
                m2 = nx.to_numpy_array(
                    P_f, nodelist=prod_nodes, weight=None, dtype=np.int64
                )
                if not np.array_equal(m1, m2):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"product_{pname}_to_directed_functorial",
                            m2.tolist(),
                            m1.tolist(),
                        )
                    )

    # rooted_product & corona_product checks
    if not (case.case_index < 20 or case.case_index % 3 == 0):
        pass
    elif is_multi or h_multi:
        err = _expect_exc(
            case,
            "rooted_product_multi_not_impl",
            nx.NetworkXNotImplemented,
            lambda: nx.rooted_product(G_p, H, "h0"),
        )
        if err:
            diffs.append(err)
    else:
        R = nx.rooted_product(G_p, H, "h0")
        if R.is_directed() != is_dir:
            diffs.append(
                _make_discrepancy(
                    case, "rooted_product_directedness", is_dir, R.is_directed()
                )
            )
        exp_r_edges = {((u, "h0"), (v, "h0")) for u, v in G_p.edges()} | {
            ((u, x), (u, y)) for u in gp_nodes for x, y in H.edges()
        }
        got_r_edges = set(R.edges())
        if is_dir:
            if got_r_edges != exp_r_edges:
                diffs.append(
                    _make_discrepancy(
                        case, "rooted_product_edges_dir", exp_r_edges, got_r_edges
                    )
                )
        else:
            exp_r_u = {frozenset(e) for e in exp_r_edges}
            got_r_u = {frozenset(e) for e in got_r_edges}
            if got_r_u != exp_r_u or len(got_r_edges) != len(exp_r_edges):
                diffs.append(
                    _make_discrepancy(
                        case, "rooted_product_edges_undir", exp_r_edges, got_r_edges
                    )
                )
        err = _expect_exc(
            case,
            "rooted_product_missing_root",
            nx.NodeNotFound,
            lambda: nx.rooted_product(G_p, H, "__missing__"),
        )
        if err:
            diffs.append(err)
        H_opp: nx.Graph = (
            nx.Graph([("h0", "h1")]) if is_dir else nx.DiGraph([("h0", "h1")])
        )
        err = _expect_exc(
            case,
            "rooted_product_mixed_dir",
            nx.NetworkXError,
            lambda: nx.rooted_product(G_p, H_opp, "h0"),
        )
        if err:
            diffs.append(err)

    if is_dir or is_multi or h_multi:
        err = _expect_exc(
            case,
            "corona_product_not_impl",
            nx.NetworkXNotImplemented,
            lambda: nx.corona_product(G_p, H),
        )
        if err:
            diffs.append(err)

    # 3B. bipartite: biadjacency, modularity, birank, reverse_havel_hakimi_graph
    B: nx.Graph | None = None
    top_b: list[Any] = []
    bot_b: list[Any] = []
    if meta["topology"] == "bipartite" and "top_nodes" in meta:
        top_b = list(meta["top_nodes"])
        top_set = set(top_b)
        bot_b = [u for u in nodes if u not in top_set]
        if top_b and bot_b:
            B = G
    elif n >= 2 and (
        case.case_index < 10
        or case.case_index % 4 == 0
        or meta["weight_regime"] == "extreme_1e308"
    ):
        split = max(1, n // 2)
        top_b = list(nodes[:split])
        bot_b = list(nodes[split:])
        top_set = set(top_b)
        bot_set = set(bot_b)
        B_cls = GRAPH_CLASSES[type(G).__name__]
        B_tmp: nx.Graph = B_cls()
        B_tmp.add_nodes_from(top_b, bipartite=0)
        B_tmp.add_nodes_from(bot_b, bipartite=1)
        for u, v, k, d in _iter_edges(G):
            if (u in top_set and v in bot_set) or (v in top_set and u in bot_set):
                if is_multi:
                    ek = B_tmp.add_edge(u, v, key=k)
                    B_tmp[u][v][ek].update(d)
                else:
                    B_tmp.add_edge(u, v)
                    B_tmp[u][v].update(d)
        B = B_tmp

    if B is not None and top_b and bot_b:
        # biadjacency_matrix & from_biadjacency_matrix
        if not case.weight_is_callable_hiding and not meta["has_float_overflow_exact"]:
            row_idx = {u: i for i, u in enumerate(top_b)}
            col_idx = {v: j for j, v in enumerate(bot_b)}
            M_got = nx_bip.biadjacency_matrix(
                B, top_b, bot_b, dtype=np.float64, weight=w_key
            ).toarray()
            m_exp_py: list[list[float]] = [
                [0.0 for _ in range(len(bot_b))] for _ in range(len(top_b))
            ]
            for u, v, _, d in _iter_edges(B):
                if u in row_idx and v in col_idx:
                    w_val = 1.0 if w_key is None else _safe_float(d.get(w_key, 1))
                    m_exp_py[row_idx[u]][col_idx[v]] += w_val
                elif not is_dir and v in row_idx and u in col_idx:
                    w_val = 1.0 if w_key is None else _safe_float(d.get(w_key, 1))
                    m_exp_py[row_idx[v]][col_idx[u]] += w_val
            M_exp = np.array(m_exp_py, dtype=np.float64)
            if M_got.shape != M_exp.shape:
                diffs.append(
                    _make_discrepancy(
                        case, "biadjacency_shape", M_exp.shape, M_got.shape
                    )
                )
            else:
                for i_r in range(len(top_b)):
                    for j_c in range(len(bot_b)):
                        if not _val_equal_nan_aware(
                            float(M_got[i_r, j_c]), float(M_exp[i_r, j_c])
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"biadjacency_entry({i_r},{j_c})",
                                    float(M_exp[i_r, j_c]),
                                    float(M_got[i_r, j_c]),
                                )
                            )
                            break

            # Round-trip from_biadjacency_matrix on finite positive simple graphs.
            if (
                not is_multi
                and not meta["has_nonfinite"]
                and not meta["has_negative"]
                and not meta["has_zero"]
                and meta["max_abs_w"] <= 1e100
            ):
                M_sp = nx_bip.biadjacency_matrix(
                    B, top_b, bot_b, dtype=np.float64, weight=w_key
                )
                B_rt = nx_bip.from_biadjacency_matrix(
                    M_sp,
                    create_using=nx.DiGraph if is_dir else nx.Graph,
                    edge_attribute="weight",
                    row_order=top_b,
                    column_order=bot_b,
                )
                M_rt = nx_bip.biadjacency_matrix(
                    B_rt, top_b, bot_b, dtype=np.float64, weight="weight"
                ).toarray()
                if not np.allclose(M_rt, M_got, rtol=1e-7, atol=1e-9):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "from_biadjacency_roundtrip",
                            M_got.tolist(),
                            M_rt.tolist(),
                        )
                    )
                if any(B_rt.nodes[u].get("bipartite") != 0 for u in top_b) or any(
                    B_rt.nodes[v].get("bipartite") != 1 for v in bot_b
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "from_biadjacency_bipartite_attr",
                            "0 / 1",
                            dict(B_rt.nodes(data="bipartite")),
                        )
                    )

        # bipartite.modularity
        b_nodes = list(B.nodes())
        c_a = {top_b[0], bot_b[0]}
        c_b = set(b_nodes) - c_a
        comms_b = [c_a, c_b] if c_b else [c_a]
        if is_dir:
            err = _expect_exc(
                case,
                "bipartite_modularity_directed",
                nx.NetworkXNotImplemented,
                lambda: nx_bip.modularity(B, comms_b, top_b, weight=w_key),
            )
            if err:
                diffs.append(err)
        elif (
            not case.weight_is_callable_hiding
            and not meta["has_nonfinite"]
            and not (meta["has_decimal"] and meta["has_float"])
        ):
            for gamma_f, gamma_arg in (
                (Fraction(1), 1),
                (Fraction(3, 2), Decimal("1.5") if meta["has_decimal"] else 1.5),
            ):
                got_bm = nx_bip.modularity(
                    B, comms_b, top_b, weight=w_key, resolution=gamma_arg
                )
                exp_bm = _ref_bipartite_modularity_frac(
                    B, comms_b, set(top_b), w_key, gamma_f
                )
                if not _num_close(got_bm, exp_bm, rel_tol=1e-6, abs_tol=1e-9):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"bipartite_modularity(res={gamma_arg})",
                            exp_bm,
                            got_bm,
                        )
                    )

        # bipartite.birank (catches LIVE BUG #1 at 1e308 & extreme exact 1e400!)
        if not case.weight_is_callable_hiding:
            # Inspect effective biadjacency entries W[bottom, top].
            bot_idx = {u: i for i, u in enumerate(bot_b)}
            top_idx = {v: j for j, v in enumerate(top_b)}
            w_has_neg = False
            w_has_nonfin = False
            w_exact: dict[tuple[int, int], Fraction] = {}
            for u, v, _, d in _iter_edges(B):
                pairs_bt: list[tuple[int, int]] = []
                if u in bot_idx and v in top_idx:
                    pairs_bt.append((bot_idx[u], top_idx[v]))
                elif not is_dir and v in bot_idx and u in top_idx:
                    pairs_bt.append((bot_idx[v], top_idx[u]))
                for ib, it in pairs_bt:
                    raw_w = 1 if w_key is None else d.get(w_key, 1)
                    if not _is_finite(raw_w):
                        w_has_nonfin = True
                    else:
                        w_exact[(ib, it)] = w_exact.get(
                            (ib, it), Fraction(0)
                        ) + _to_fraction(raw_w)
            for val_w in w_exact.values():
                if val_w < 0:
                    w_has_neg = True

            if w_has_neg or w_has_nonfin:
                err = _expect_exc(
                    case,
                    "birank_invalid_weights",
                    nx.NetworkXAlgorithmError,
                    lambda: nx_bip.birank(
                        B,
                        top_b,
                        alpha=0.8,
                        beta=0.8,
                        top_personalization={top_b[0]: 1.0},
                        bottom_personalization={bot_b[0]: 1.0},
                        weight=w_key,
                    ),
                )
                if err:
                    diffs.append(err)
            elif not meta["has_float_underflow_exact"]:
                p0_map = {top_b[0]: 1.0}
                u0_map = {bot_b[0]: 1.0}
                try:
                    br = nx_bip.birank(
                        B,
                        top_b,
                        alpha=0.8,
                        beta=0.8,
                        top_personalization=p0_map,
                        bottom_personalization=u0_map,
                        max_iter=200,
                        tol=1e-7,
                        weight=w_key,
                    )
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"birank_eval({meta['weight_regime']})",
                            "converged fixed point",
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                else:
                    # Verify exact BiRank fixed-point equations with overflow-safe scaling!
                    max_w = max(w_exact.values(), default=Fraction(1))
                    sc_w = max_w if max_w > 0 else Fraction(1)
                    W_sc = np.zeros((len(bot_b), len(top_b)), dtype=np.float64)
                    for (ib, it), val_w in w_exact.items():
                        W_sc[ib, it] = float(val_w / sc_w)
                    d_u = W_sc.sum(axis=1)
                    d_p = W_sc.sum(axis=0)
                    S_mat = np.zeros_like(W_sc)
                    for ib in range(len(bot_b)):
                        for it in range(len(top_b)):
                            if W_sc[ib, it] != 0.0:
                                S_mat[ib, it] = W_sc[ib, it] / math.sqrt(
                                    d_u[ib] * d_p[it]
                                )
                    p_vec = np.array([br[v] for v in top_b], dtype=np.float64)
                    u_vec = np.array([br[u] for u in bot_b], dtype=np.float64)
                    p0_vec = np.array(
                        [p0_map.get(v, 0.0) for v in top_b], dtype=np.float64
                    )
                    u0_vec = np.array(
                        [u0_map.get(u, 0.0) for u in bot_b], dtype=np.float64
                    )
                    p_rhs = 0.8 * (S_mat.T @ u_vec) + 0.2 * p0_vec
                    u_rhs = 0.8 * (S_mat @ p_vec) + 0.2 * u0_vec
                    if not (
                        np.all(np.isfinite(p_vec))
                        and np.all(np.isfinite(u_vec))
                        and np.allclose(p_vec, p_rhs, rtol=1e-5, atol=1e-6)
                        and np.allclose(u_vec, u_rhs, rtol=1e-5, atol=1e-6)
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"birank_fixed_point({meta['weight_regime']})",
                                (p_rhs.tolist(), u_rhs.tolist()),
                                (p_vec.tolist(), u_vec.tolist()),
                            )
                        )

    # reverse_havel_hakimi_graph oracle (validates O(na + nb^2) optimization in Commit 0108fc99)
    if case.case_index < 20 or case.case_index % 4 == 0:
        na = rng.randint(2, 5)
        nb = rng.randint(2, 5)
        aseq = [rng.randint(0, 4) for _ in range(na)]
        tot_deg = sum(aseq)
        bseq = [0] * nb
        for _ in range(tot_deg):
            bseq[rng.randrange(nb)] += 1
        R_hh = nx_bip.reverse_havel_hakimi_graph(aseq, bseq)
        got_edges_hh = Counter((min(u, v), max(u, v)) for u, v in R_hh.edges())
        exp_edges_hh = _ref_reverse_havel_hakimi_edges(aseq, bseq)
        if got_edges_hh != exp_edges_hh:
            diffs.append(
                _make_discrepancy(
                    case, "reverse_havel_hakimi_exact_edges", exp_edges_hh, got_edges_hh
                )
            )
        got_adeg = [R_hh.degree(i) for i in range(na)]
        got_bdeg = [R_hh.degree(na + j) for j in range(nb)]
        if got_adeg != aseq or got_bdeg != bseq:
            diffs.append(
                _make_discrepancy(
                    case,
                    "reverse_havel_hakimi_degrees",
                    (aseq, bseq),
                    (got_adeg, got_bdeg),
                )
            )
        err = _expect_exc(
            case,
            "reverse_havel_hakimi_negative",
            nx.NetworkXError,
            lambda: nx_bip.reverse_havel_hakimi_graph([-1, 2], [1]),
        )
        if err:
            diffs.append(err)

    # 3C. coloring: equitable_color & DSATUR
    if not is_dir and (
        case.case_index < 20 or case.case_index % 2 == 0 or meta["has_selfloops"]
    ):
        if nx.number_of_selfloops(G) > 0:
            err = _expect_exc(
                case,
                "equitable_color_selfloops",
                nx.NetworkXAlgorithmError,
                lambda: nx_color.equitable_color(G, num_colors=max(2, n + 1)),
            )
            if err:
                diffs.append(err)
        else:
            delta_g = max((int(d) for _, d in G.degree()), default=0)
            k_list = (
                (delta_g + 1, delta_g + 2) if case.case_index < 20 else (delta_g + 1,)
            )
            for k_col in k_list:
                col = nx_color.equitable_color(G, num_colors=k_col)
                if set(col) != set(nodes):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"equitable_color_keys(k={k_col})",
                            set(nodes),
                            set(col),
                        )
                    )
                    break
                if any(c not in range(k_col) for c in col.values()):
                    diffs.append(
                        _make_discrepancy(
                            case, f"equitable_color_range(k={k_col})", range(k_col), col
                        )
                    )
                    break
                if any(col[u] == col[v] for u, v in G.edges()):
                    diffs.append(
                        _make_discrepancy(
                            case, f"equitable_color_proper(k={k_col})", "proper", col
                        )
                    )
                    break
                counts = [
                    sum(1 for c in col.values() if c == ci) for ci in range(k_col)
                ]
                if max(counts) - min(counts) > 1:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"equitable_color_balance(k={k_col})",
                            "diff <= 1",
                            counts,
                        )
                    )
                    break
            if delta_g >= 1:
                err = _expect_exc(
                    case,
                    "equitable_color_too_few",
                    nx.NetworkXAlgorithmError,
                    lambda: nx_color.equitable_color(G, num_colors=delta_g),
                )
                if err:
                    diffs.append(err)

    # DSATUR greedy_color + strategy_saturation_largest_first
    gcol = nx_color.greedy_color(G, strategy="DSATUR")
    if set(gcol) != set(nodes):
        diffs.append(_make_discrepancy(case, "dsatur_keys", set(nodes), set(gcol)))
    elif any(gcol[u] == gcol[v] for u, v in G.edges() if u != v):
        diffs.append(_make_discrepancy(case, "dsatur_proper_coloring", "proper", gcol))

    # Exact DSATUR ordering oracle & incremental mutation fallback check.
    if case.case_index < 20 or case.case_index % 2 == 0:
        ds_colors: dict[Any, int] = {}
        ds_order: list[Any] = []
        for u in nx_color.strategy_saturation_largest_first(G, ds_colors):
            ds_order.append(u)
            used = {ds_colors[nb] for nb in nx.all_neighbors(G, u) if nb in ds_colors}
            c = 0
            while c in used:
                c += 1
            ds_colors[u] = c
        exp_ds_order = _ref_dsatur_order(G)
        if ds_order != exp_ds_order:
            diffs.append(
                _make_discrepancy(case, "dsatur_exact_order", exp_ds_order, ds_order)
            )
    nonloop_edges = [(u, v) for u, v in G.edges() if u != v]
    if nonloop_edges and (case.case_index < 20 or case.case_index % 5 == 0):
        eu, ev = nonloop_edges[0]
        err = _expect_exc(
            case,
            "dsatur_invalid_partial_colors",
            nx.NetworkXError,
            lambda: list(nx_color.strategy_saturation_largest_first(G, {eu: 0, ev: 0})),
        )
        if err:
            diffs.append(err)
    if n >= 3 and (case.case_index < 20 or case.case_index % 5 == 0):
        # Mutate a previously assigned color mid-iteration to exercise rebuild path.
        mut_colors: dict[Any, int] = {}
        gen_ds = nx_color.strategy_saturation_largest_first(G, mut_colors)
        u0 = next(gen_ds)
        mut_colors[u0] = 0
        u1 = next(gen_ds)
        mut_colors[u0] = 5  # mutate earlier color
        mut_colors[u1] = 1
        rem_nodes = [u0, u1]
        for u_rem in gen_ds:
            rem_nodes.append(u_rem)
            mut_colors[u_rem] = len(rem_nodes)
        if set(rem_nodes) != set(nodes):
            diffs.append(
                _make_discrepancy(
                    case, "dsatur_mutated_colors_rebuild", set(nodes), set(rem_nodes)
                )
            )

    return diffs


# ---------------------------------------------------------------------------
# Group 4: Approximation (TSP, Steiner Tree, Vertex Cover, Dominating Set) & Vitality
# ---------------------------------------------------------------------------


def _eff_nonneg_adj_frac(
    G: nx.Graph,
    nodes: list[Any],
    weight_arg: str | Callable[..., Any] | None,
) -> dict[Any, dict[Any, Fraction]]:
    """Effective adjacency ``u -> {v: min_weight}`` skipping ``None``/``NaN`` edges."""
    adj: dict[Any, dict[Any, Fraction]] = {u: {} for u in nodes}
    for u in nodes:
        for v in G[u]:
            if u == v:
                continue
            w = resolve_edge_weight(
                G, u, v, weight_arg, default=1, agg="min", ignore_nan=True
            )
            if w is None or not _is_finite(w):
                continue
            wf = _to_fraction(w)
            if wf < 0:
                continue
            adj[u][v] = wf
    return adj


def _exact_all_pairs_dist_frac(
    nodes: list[Any],
    adj: dict[Any, dict[Any, Fraction]],
) -> dict[Any, dict[Any, Fraction]]:
    """Exact ``Fraction`` Dijkstra all-pairs shortest path distances (``n <= 6``)."""
    out: dict[Any, dict[Any, Fraction]] = {}
    for s in nodes:
        dist: dict[Any, Fraction] = {s: Fraction(0)}
        unvisited = set(nodes)
        while unvisited:
            cand = [u for u in unvisited if u in dist]
            if not cand:
                break
            u = min(cand, key=lambda x: dist[x])
            unvisited.remove(u)
            du = dist[u]
            for v, wv in adj[u].items():
                nd = du + wv
                if v not in dist or nd < dist[v]:
                    dist[v] = nd
        out[s] = dist
    return out


def _ref_exact_tsp_cycle_cost(
    targets: list[Any],
    dists: dict[Any, dict[Any, Fraction]],
    *,
    directed: bool,
) -> Fraction:
    """Exact brute-force optimal TSP cycle cost over ``targets`` (``<= 6`` nodes)."""
    k = len(targets)
    if k <= 1:
        return Fraction(0)
    start = targets[0]
    rest = targets[1:]
    best: Fraction | None = None
    for perm in itertools.permutations(rest):
        if (
            not directed
            and len(rest) >= 2
            and total_order_key(perm[0]) > total_order_key(perm[-1])
        ):
            continue
        cost = dists[start][perm[0]]
        for a, b in itertools.pairwise(perm):
            cost += dists[a][b]
        cost += dists[perm[-1]][start]
        if best is None or cost < best:
            best = cost
    assert best is not None
    return best


def _ref_exact_steiner_opt(
    nodes: list[Any],
    adj: dict[Any, dict[Any, Fraction]],
    terminals: set[Any],
) -> Fraction | None:
    """Exact brute-force optimal Steiner tree weight on undirected ``adj`` (``n <= 6``)."""
    if len(terminals) <= 1:
        return Fraction(0)
    non_t = [u for u in nodes if u not in terminals]
    best: Fraction | None = None
    for r in range(len(non_t) + 1):
        for extra in itertools.combinations(non_t, r):
            sub_nodes = set(terminals) | set(extra)
            # Prim's MST on exact Fraction adjacency restricted to sub_nodes.
            start = next(iter(sub_nodes))
            in_tree = {start}
            total = Fraction(0)
            while len(in_tree) < len(sub_nodes):
                best_e: tuple[Fraction, Any] | None = None
                for u in in_tree:
                    for v, w in adj[u].items():
                        if v in sub_nodes and v not in in_tree:
                            if best_e is None or w < best_e[0]:
                                best_e = (w, v)
                if best_e is None:
                    total = Fraction(-1)
                    break
                total += best_e[0]
                in_tree.add(best_e[1])
            if total >= 0 and (best is None or total < best):
                best = total
    return best


def _ref_wiener_from_adj(
    nodes: list[Any],
    adj: dict[Any, dict[Any, Fraction]],
    *,
    directed: bool,
    saturate_float_sum: bool,
) -> Fraction | None:
    """Exact ``Fraction`` Wiener index from precomputed adjacency (``None`` == ``+inf``)."""
    n = len(nodes)
    if n <= 1:
        return Fraction(0)
    dists = _exact_all_pairs_dist_frac(nodes, adj)
    total = Fraction(0)
    for i, u in enumerate(nodes):
        j_start = 0 if directed else i + 1
        for j in range(j_start, n):
            if i == j:
                continue
            v = nodes[j]
            if v not in dists[u]:
                return None
            total += dists[u][v]
    if saturate_float_sum and total > _FLOAT64_MAX_FRAC:
        return None
    return total


def _check_approx_and_vitality(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    seed_local = case.seed * 1019 + case.case_index * 17 + 404

    # 4A. approximation/traveling_salesman
    # Missing target node must raise NodeNotFound.
    if n >= 1 and (case.case_index < 20 or case.case_index % 5 == 0):
        err = _expect_exc(
            case,
            "tsp_missing_target_node",
            nx.NodeNotFound,
            lambda: nx_approx.traveling_salesman_problem(
                G, weight=w_key, nodes=[nodes[0], "__missing__"]
            ),
        )
        if err:
            diffs.append(err)

    can_tsp = (
        n >= 2
        and not meta["has_negative"]
        and not meta["has_nonfinite"]
        and not (meta["has_decimal"] and meta["has_float"])
        and (meta["max_abs_w"] <= 1e150 or meta["has_float_overflow_exact"])
    )
    eff_adj_wkey: dict[Any, dict[Any, Fraction]] | None = None
    if can_tsp:
        w_tsp = case.weight_arg
        eff_adj = _eff_nonneg_adj_frac(G, nodes, w_tsp)
        if not case.weight_is_callable_hiding:
            eff_adj_wkey = eff_adj
        dists = _exact_all_pairs_dist_frac(nodes, eff_adj)
        all_reach = all(len(dists[u]) == n for u in nodes)

        def _validate_tsp_walk(
            walk: list[Any], targets: list[Any], *, cycle: bool
        ) -> tuple[str | None, Fraction]:
            if not set(targets).issubset(set(walk)):
                return f"missing targets in walk {walk!r}", Fraction(0)
            if cycle and (len(walk) < 2 or walk[0] != walk[-1]):
                return f"cycle=True not closed: {walk!r}", Fraction(0)
            if not cycle and len(targets) >= 2 and len(walk) < 2:
                return f"cycle=False too short: {walk!r}", Fraction(0)
            tot = Fraction(0)
            for u, v in itertools.pairwise(walk):
                if v not in eff_adj[u]:
                    return f"invalid/hidden step ({u!r},{v!r}) in {walk!r}", Fraction(0)
                tot += eff_adj[u][v]
            return None, tot

        if all_reach:
            # Run asadpour_atsp on n == 2 (always), n == 3 (curated or % 4), and curated #14.
            use_asadpour = is_dir and (
                n <= 2
                or (n == 3 and (case.case_index < 20 or case.case_index % 4 == 0))
                or (case.case_index == 14 and n <= 4)
            )
            can_christofides_w = not meta["has_float_overflow_exact"] and not (
                meta["has_decimal"] or meta["has_fraction"]
            )
            for cyc in (True, False):
                if not is_dir and can_christofides_w:
                    tour = nx_approx.traveling_salesman_problem(
                        G, weight=w_tsp, cycle=cyc
                    )
                elif (
                    use_asadpour
                    and not meta["has_float_overflow_exact"]
                    and (n == 2 or cyc)
                ):
                    if n == 2:
                        tour = nx_approx.traveling_salesman_problem(
                            G, weight=w_tsp, cycle=cyc
                        )
                    else:
                        tour = nx_approx.traveling_salesman_problem(
                            G,
                            weight=w_tsp,
                            cycle=cyc,
                            method=nx_approx.asadpour_atsp,
                            seed=seed_local,
                        )
                else:
                    tour = nx_approx.traveling_salesman_problem(
                        G,
                        weight=w_tsp,
                        cycle=cyc,
                        method=nx_approx.greedy_tsp,
                    )
                err_msg, walk_cost = _validate_tsp_walk(tour, nodes, cycle=cyc)
                if err_msg is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"tsp_valid(cycle={cyc},dir={is_dir},w={meta['weight_regime']})",
                            "valid tour",
                            err_msg,
                        )
                    )
                elif cyc and not is_dir and can_christofides_w:
                    opt_c = _ref_exact_tsp_cycle_cost(nodes, dists, directed=False)
                    if walk_cost < opt_c or walk_cost * 2 > opt_c * 3:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "tsp_christofides_3_2_bound",
                                f"[{opt_c}, {opt_c * Fraction(3, 2)}]",
                                walk_cost,
                            )
                        )

            # Subset target nodes check (including 2-node subset on directed graphs).
            if n >= 3 and (case.case_index < 20 or case.case_index % 3 == 0):
                sub_targets = [nodes[0], nodes[-1]]
                sub_tour_c = nx_approx.traveling_salesman_problem(
                    G,
                    weight=w_tsp,
                    nodes=sub_targets,
                    cycle=True,
                    method=nx_approx.greedy_tsp,
                )
                sub_tour_p = nx_approx.traveling_salesman_problem(
                    G,
                    weight=w_tsp,
                    nodes=sub_targets,
                    cycle=False,
                    method=nx_approx.greedy_tsp,
                )
                for lbl_st, wt_walk, cyc_f in (
                    ("tsp_subset_cycle", sub_tour_c, True),
                    ("tsp_subset_path", sub_tour_p, False),
                ):
                    e_s, _ = _validate_tsp_walk(wt_walk, sub_targets, cycle=cyc_f)
                    if e_s is not None:
                        diffs.append(_make_discrepancy(case, lbl_st, "valid walk", e_s))

            # Direct christofides + SA + TA on complete graphs (incl. MultiGraph min-parallel & 10**400).
            is_complete_eff = all(len(eff_adj[u]) == n - 1 for u in nodes)
            if is_complete_eff and not case.weight_is_callable_hiding and n >= 3:
                if not is_dir and can_christofides_w:
                    c_tour = nx_approx.christofides(G, weight=w_key)
                    e_c, c_cost = _validate_tsp_walk(c_tour, nodes, cycle=True)
                    if e_c is not None or len(c_tour) != n + 1:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "christofides_complete",
                                "Hamiltonian cycle",
                                (e_c, c_tour),
                            )
                        )
                    elif is_multi:
                        # Min-parallel simple-graph equivalence check.
                        G_min: nx.Graph = nx.Graph()
                        G_min.add_nodes_from(G)
                        for u, nbrs in G.adj.items():
                            for v in nbrs:
                                if u != v and not G_min.has_edge(u, v):
                                    if w_key is None:
                                        G_min.add_edge(u, v)
                                    else:
                                        w_min = resolve_edge_weight(
                                            G,
                                            u,
                                            v,
                                            w_key,
                                            default=1,
                                            agg="min",
                                            ignore_nan=True,
                                        )
                                        if w_min is not None:
                                            G_min.add_edge(u, v)
                                            G_min[u][v][w_key] = w_min
                        c_min = nx_approx.christofides(G_min, weight=w_key)
                        e_m, m_cost = _validate_tsp_walk(c_min, nodes, cycle=True)
                        if e_m is not None or c_tour != c_min or c_cost != m_cost:
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    "christofides_multigraph_equiv",
                                    (c_min, m_cost),
                                    (e_m, c_tour, c_cost),
                                )
                            )

                # Simulated annealing & threshold accepting (incl. Decimal/Fraction/10**400).
                sa_tour = nx_approx.simulated_annealing_tsp(
                    G,
                    "greedy",
                    weight=w_key,
                    max_iterations=2,
                    N_inner=4,
                    seed=seed_local,
                )
                ta_tour = nx_approx.threshold_accepting_tsp(
                    G,
                    "greedy",
                    weight=w_key,
                    max_iterations=2,
                    N_inner=4,
                    seed=seed_local,
                )
                for lbl_h, h_tour in (("sa_tsp", sa_tour), ("ta_tsp", ta_tour)):
                    e_h, _ = _validate_tsp_walk(h_tour, nodes, cycle=True)
                    if e_h is not None or len(h_tour) != n + 1:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{lbl_h}({meta['weight_regime']})",
                                "Hamiltonian cycle",
                                (e_h, h_tour),
                            )
                        )

    # Curated non-finite SA/TA smoke check (inf/nan weights must not crash).
    if case.case_index == 12:
        K_nf = nx.complete_graph(3)
        K_nf[0][1]["weight"] = 1.0
        K_nf[1][2]["weight"] = float("inf")
        K_nf[0][2]["weight"] = 2.0
        for lbl_nf, fn_nf in (
            (
                "sa_tsp_inf",
                lambda: nx_approx.simulated_annealing_tsp(
                    K_nf, "greedy", weight="weight", max_iterations=2, N_inner=3, seed=7
                ),
            ),
            (
                "ta_tsp_inf",
                lambda: nx_approx.threshold_accepting_tsp(
                    K_nf, "greedy", weight="weight", max_iterations=2, N_inner=3, seed=7
                ),
            ),
        ):
            t_nf = fn_nf()
            if len(t_nf) != 4 or t_nf[0] != t_nf[-1] or set(t_nf) != {0, 1, 2}:
                diffs.append(_make_discrepancy(case, lbl_nf, "valid 3-cycle", t_nf))

    # 4B. approximation/steinertree: Mehlhorn & Kou + multi-component + hidden edges
    if is_dir:
        if n >= 2:
            err = _expect_exc(
                case,
                "steiner_directed_not_impl",
                nx.NetworkXNotImplemented,
                lambda: nx_approx.steiner_tree(G, nodes[:2], weight=w_key),
            )
            if err:
                diffs.append(err)
    elif (
        n >= 2
        and (
            case.case_index < 20
            or case.case_index % 2 == 0
            or meta["weight_regime"]
            in (
                "narrow_numpy_u8",
                "narrow_numpy_i8",
                "inf_nan_extreme",
                "extreme_exact_1e400",
            )
        )
        and not case.weight_is_callable_hiding
        and not meta["has_negative"]
        and not meta["has_inf"]
        and not (meta["has_decimal"] and meta["has_float"])
        and (meta["max_abs_w"] <= 1e150 or meta["has_float_overflow_exact"])
    ):
        eff_st = (
            eff_adj_wkey
            if eff_adj_wkey is not None
            else _eff_nonneg_adj_frac(G, nodes, w_key)
        )
        # Check effective connectivity (respecting NaN hidden edges).
        comps_eff: list[set[Any]] = []
        seen_st: set[Any] = set()
        for u in nodes:
            if u in seen_st:
                continue
            comp_u = {u}
            q_st: deque[Any] = deque([u])
            while q_st:
                cur = q_st.popleft()
                for nb in eff_st[cur]:
                    if nb not in comp_u:
                        comp_u.add(nb)
                        q_st.append(nb)
            seen_st |= comp_u
            comps_eff.append(comp_u)

        if len(comps_eff) == 1:
            terms = nodes[: min(n, 3)]
            opt_st = _ref_exact_steiner_opt(nodes, eff_st, set(terms))
            assert opt_st is not None
            methods_st = (
                ("mehlhorn",)
                if (
                    meta["has_nan"]
                    or (case.case_index >= 20 and case.case_index % 4 != 0)
                )
                else ("mehlhorn", "kou")
            )
            for meth in methods_st:
                try:
                    ST = nx_approx.steiner_tree(G, terms, weight=w_key, method=meth)
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"steiner_{meth}_eval({meta['weight_regime']})",
                            f"2-approx tree (opt={opt_st})",
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue
                if not set(terms).issubset(set(ST.nodes())) or not nx.is_tree(ST):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"steiner_{meth}_valid_tree",
                            f"tree spanning {terms!r}",
                            (list(ST.nodes()), list(ST.edges())),
                        )
                    )
                    continue
                st_wt = Fraction(0)
                bad_e = False
                for u, v, _, d in _iter_edges(ST):
                    if v not in eff_st[u]:
                        bad_e = True
                        break
                    rw = 1 if w_key is None else d.get(w_key, 1)
                    if rw is None or not _is_finite(rw):
                        bad_e = True
                        break
                    st_wt += _to_fraction(rw)
                if bad_e or st_wt < opt_st or st_wt > opt_st * 2:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"steiner_{meth}_2approx",
                            f"[{opt_st}, {opt_st * 2}]",
                            ("bad_edge" if bad_e else st_wt),
                        )
                    )
        else:
            # Multi-component Mehlhorn: pick >= 1 terminal in EVERY original connected
            # component (and every effective component with edges, including isolated
            # single-terminal components!).
            orig_comps = [set(c) for c in nx.connected_components(G)]
            if all(any(c == ce for ce in comps_eff) for c in orig_comps):
                terms_mc: list[Any] = []
                for comp in orig_comps:
                    c_sorted = sorted(comp, key=total_order_key)
                    terms_mc.append(c_sorted[0])
                    if len(c_sorted) >= 2:
                        terms_mc.append(c_sorted[-1])
                try:
                    ST_mc = nx_approx.steiner_tree(
                        G, terms_mc, weight=w_key, method="mehlhorn"
                    )
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"steiner_mehlhorn_multicomp_eval({meta['weight_regime']})",
                            f"forest spanning {terms_mc!r}",
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                else:
                    if not set(terms_mc).issubset(set(ST_mc.nodes())):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "steiner_mehlhorn_multicomp_terminals",
                                set(terms_mc),
                                set(ST_mc.nodes()),
                            )
                        )
                    elif not nx.is_forest(ST_mc):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "steiner_mehlhorn_multicomp_forest",
                                "forest",
                                list(ST_mc.edges()),
                            )
                        )

    # Explicit Mehlhorn hidden None/NaN non-terminal + isolated single-terminal test.
    if case.case_index in (10, 12):
        H_mh = nx.Graph()
        H_mh.add_edge("a", "b", weight=2)
        H_mh.add_edge("b", "c", weight=3)
        H_mh.add_edge("a", "ghost_none", weight=None)
        H_mh.add_edge("b", "ghost_nan", weight=float("nan"))
        H_mh.add_node("iso_term")
        ST_mh = nx_approx.steiner_tree(
            H_mh, ["a", "c", "iso_term"], weight="weight", method="mehlhorn"
        )
        if not {"a", "c", "iso_term"}.issubset(set(ST_mh.nodes())) or (
            "ghost_none" in ST_mh or "ghost_nan" in ST_mh
        ):
            diffs.append(
                _make_discrepancy(
                    case,
                    "steiner_mehlhorn_hidden_and_iso_terminal",
                    {"a", "b", "c", "iso_term"},
                    set(ST_mh.nodes()),
                )
            )

    # 4C. approximation/vertex_cover: 2-approx vs exact brute-force OPT + inf/Decimal/NaN
    all_edges_vc = [(u, v) for u, v in G.edges()]
    vc_specs: tuple[tuple[str, str | None], ...] = (
        (("vertex_cover_unweighted", None), ("vertex_cover_weighted", "nwt"))
        if case.case_index < 20
        else (
            (("vertex_cover_unweighted", None),)
            if case.case_index % 2 == 0
            else (("vertex_cover_weighted", "nwt"),)
        )
    )
    for lbl_vc, nw_attr in vc_specs:
        cov = nx_approx.min_weighted_vertex_cover(G, weight=nw_attr)
        if not cov.issubset(set(nodes)) or any(
            u not in cov and v not in cov for u, v in all_edges_vc
        ):
            diffs.append(
                _make_discrepancy(case, f"{lbl_vc}_valid", "valid vertex cover", cov)
            )
            continue
        nw_map = {
            u: (
                Fraction(1)
                if nw_attr is None
                else _to_fraction(G.nodes[u].get(nw_attr, 1))
            )
            for u in nodes
        }
        got_vc_cost = sum((nw_map[u] for u in cov), Fraction(0))
        opt_vc: Fraction | None = None
        for r in range(n + 1):
            for sub in itertools.combinations(nodes, r):
                sub_s = set(sub)
                if all(u in sub_s or v in sub_s for u, v in all_edges_vc):
                    c_sub = sum((nw_map[u] for u in sub_s), Fraction(0))
                    if opt_vc is None or c_sub < opt_vc:
                        opt_vc = c_sub
        assert opt_vc is not None
        if got_vc_cost < opt_vc or got_vc_cost > opt_vc * 2:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"{lbl_vc}_2approx",
                    f"[{opt_vc}, {opt_vc * 2}]",
                    got_vc_cost,
                )
            )

    # Equal inf / Decimal('Infinity') / NaN node weights must not raise InvalidOperation or cascade NaN.
    if n >= 2 and all_edges_vc and (case.case_index < 20 or case.case_index % 4 == 0):
        for lbl_inf_vc, inf_val in (
            ("vc_float_inf_eq", float("inf")),
            ("vc_decimal_inf_eq", Decimal("Infinity")),
        ):
            H_vc = nx.Graph()
            H_vc.add_nodes_from(nodes)
            H_vc.add_edges_from((u, v) for u, v in all_edges_vc)
            for idx_u, u in enumerate(nodes):
                if idx_u == n - 1 and n >= 3:
                    H_vc.nodes[u]["c"] = (
                        Decimal("NaN") if isinstance(inf_val, Decimal) else float("nan")
                    )
                else:
                    H_vc.nodes[u]["c"] = inf_val
            cov_inf = nx_approx.min_weighted_vertex_cover(H_vc, weight="c")
            if any(u not in cov_inf and v not in cov_inf for u, v in all_edges_vc):
                diffs.append(
                    _make_discrepancy(case, lbl_inf_vc, "valid cover", cov_inf)
                )

    # 4D. approximation/dominating_set: valid + 10**400 / mixed tie / NaN + edge dominating set
    if is_dir:
        err = _expect_exc(
            case,
            "dominating_set_directed_not_impl",
            nx.NetworkXNotImplemented,
            lambda: nx_approx.min_weighted_dominating_set(G),
        )
        if err:
            diffs.append(err)
    else:
        ds_specs: tuple[tuple[str, str | None], ...] = (
            (("dom_set_unweighted", None), ("dom_set_weighted", "nwt"))
            if case.case_index < 20
            else (
                (("dom_set_unweighted", None),)
                if case.case_index % 2 == 0
                else (("dom_set_weighted", "nwt"),)
            )
        )
        for lbl_ds, w_ds in ds_specs:
            dset = nx_approx.min_weighted_dominating_set(G, weight=w_ds)
            if not dset.issubset(set(nodes)) or not nx.is_dominating_set(G, dset):
                diffs.append(
                    _make_discrepancy(case, lbl_ds, "valid dominating set", dset)
                )

        # Edge dominating set
        if n == 0:
            err = _expect_exc(
                case,
                "edge_dom_set_empty",
                ValueError,
                lambda: nx_approx.min_edge_dominating_set(G),
            )
            if err:
                diffs.append(err)
        elif is_multi:
            err = _expect_exc(
                case,
                "edge_dom_set_multi_not_impl",
                nx.NetworkXNotImplemented,
                lambda: nx_approx.min_edge_dominating_set(G),
            )
            if err:
                diffs.append(err)
        else:
            eds = nx_approx.min_edge_dominating_set(G)
            covered_v = {u for e in eds for u in e}
            if any(u not in covered_v and v not in covered_v for u, v in G.edges()):
                diffs.append(
                    _make_discrepancy(
                        case, "edge_dom_set_valid", "dominates all edges", eds
                    )
                )

        # Huge int 10**400 + mixed int/float tie + NaN node weight ranking (Commit 2fd1f2c2).
        if case.case_index in (6, 12, 19) or (n >= 3 and case.case_index % 10 == 0):
            H_ds = nx.path_graph(3)
            H_ds.nodes[0]["w"] = 10**400 + 1
            H_ds.nodes[1]["w"] = 10**400
            H_ds.nodes[2]["w"] = float("nan")
            ds_big = nx_approx.min_weighted_dominating_set(H_ds, weight="w")
            if ds_big != {1}:
                diffs.append(
                    _make_discrepancy(case, "dom_set_10_400_and_nan_rank", {1}, ds_big)
                )
            # NaN must rank strictly below +inf too!
            H_ds2 = nx.Graph([(0, 1)])
            H_ds2.nodes[0]["w"] = float("nan")
            H_ds2.nodes[1]["w"] = float("inf")
            ds_nan_inf = nx_approx.min_weighted_dominating_set(H_ds2, weight="w")
            if ds_nan_inf != {1}:
                diffs.append(
                    _make_discrepancy(case, "dom_set_nan_below_inf", {1}, ds_nan_inf)
                )

    # 4E. vitality: closeness_vitality exact Fraction Wiener oracle
    if case.case_index < 20 or case.case_index % 5 == 0:
        err = _expect_exc(
            case,
            "closeness_vitality_missing_node",
            nx.NodeNotFound,
            lambda: nx.closeness_vitality(G, node="__missing__"),
        )
        if err:
            diffs.append(err)

    can_vit = (
        not case.weight_is_callable_hiding
        and not meta["has_negative"]
        and not meta["has_nonfinite"]
        and not (meta["has_decimal"] and meta["has_float"])
        and (
            case.case_index < 20
            or case.case_index % 4 == 0
            or meta["weight_regime"] in ("extreme_exact_1e400", "extreme_1e308")
        )
    )
    if can_vit:
        sat_float = (
            w_key is not None
            and not meta["has_decimal"]
            and not meta["has_fraction"]
            and not meta["has_float_overflow_exact"]
            and meta["max_abs_w"] > 1e150
        )
        vit_adj = (
            eff_adj_wkey
            if eff_adj_wkey is not None
            else _eff_nonneg_adj_frac(G, nodes, w_key)
        )
        w_full = _ref_wiener_from_adj(
            nodes, vit_adj, directed=is_dir, saturate_float_sum=sat_float
        )
        exp_vit: dict[Any, Any] = {}
        for u in nodes:
            rem_nodes = [v for v in nodes if v != u]
            rem_adj = {
                a: {b: w for b, w in nbrs.items() if b != u}
                for a, nbrs in vit_adj.items()
                if a != u
            }
            w_after = _ref_wiener_from_adj(
                rem_nodes, rem_adj, directed=is_dir, saturate_float_sum=sat_float
            )
            if w_full is None and w_after is None:
                exp_vit[u] = math.nan
            elif w_full is None:
                exp_vit[u] = math.inf
            elif w_after is None:
                exp_vit[u] = -math.inf
            else:
                exp_vit[u] = w_full - w_after

        got_vit: dict[Any, Any] | None = None
        try:
            got_vit = nx.closeness_vitality(G, weight=w_key)
        except Exception as exc:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"closeness_vitality_eval({meta['weight_regime']})",
                    "finite/exact vitality",
                    f"{type(exc).__name__}: {exc}",
                )
            )
        else:
            if set(got_vit) != set(nodes):
                diffs.append(
                    _make_discrepancy(
                        case, "closeness_vitality_keys", set(nodes), set(got_vit)
                    )
                )
            else:
                for u in nodes:
                    if not _val_equal_nan_aware(
                        got_vit[u], exp_vit[u], rel_tol=1e-7, abs_tol=1e-9
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"closeness_vitality({u!r},{meta['weight_regime']})",
                                exp_vit[u],
                                got_vit[u],
                            )
                        )
                        break

        if n >= 1 and (case.case_index < 20 or case.case_index % 8 == 0):
            try:
                got_v0 = nx.closeness_vitality(G, node=nodes[0], weight=w_key)
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"closeness_vitality_single_node({meta['weight_regime']})",
                        exp_vit[nodes[0]],
                        f"{type(exc).__name__}: {exc}",
                    )
                )
            else:
                ref_v0 = (
                    got_vit[nodes[0]]
                    if got_vit is not None and nodes[0] in got_vit
                    else exp_vit[nodes[0]]
                )
                if not _val_equal_nan_aware(
                    got_v0,
                    ref_v0,
                    rel_tol=1e-9 if got_vit is not None else 1e-7,
                    abs_tol=1e-12 if got_vit is not None else 1e-9,
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "closeness_vitality_single_node",
                            ref_v0,
                            got_v0,
                        )
                    )

    return diffs


# ---------------------------------------------------------------------------
# Group 5: Community (Lukes, Bipartitions, Quality, Louvain, LPA) & Assortativity
# ---------------------------------------------------------------------------


def _ref_lukes_opt_cut_frac(
    G: nx.Graph,
    nodes: list[Any],
    max_size: int,
    node_weight: str | None,
    edge_weight: str | None,
) -> Fraction:
    """Brute-force exact minimum cut weight for tree partitioning (``n <= 6``)."""
    edges = _iter_edges(G)
    nw = {
        u: (1 if node_weight is None else int(G.nodes[u].get(node_weight, 1)))
        for u in nodes
    }
    ew = [
        Fraction(1) if edge_weight is None else _to_fraction(d.get(edge_weight, 1))
        for _, _, _, d in edges
    ]
    m = len(edges)
    best_cut: Fraction | None = None
    for mask in range(1 << m):
        adj_kept: dict[Any, list[Any]] = {u: [] for u in nodes}
        cut_wt = Fraction(0)
        for idx_e, (u, v, _, _) in enumerate(edges):
            if (mask >> idx_e) & 1:
                cut_wt += ew[idx_e]
            else:
                adj_kept[u].append(v)
                adj_kept[v].append(u)
        if best_cut is not None and cut_wt >= best_cut:
            continue
        # Check every component weight <= max_size.
        seen: set[Any] = set()
        feasible = True
        for u in nodes:
            if u in seen:
                continue
            comp_w = 0
            q: deque[Any] = deque([u])
            seen.add(u)
            while q:
                cur = q.popleft()
                comp_w += nw[cur]
                if comp_w > max_size:
                    feasible = False
                    break
                for nb in adj_kept[cur]:
                    if nb not in seen:
                        seen.add(nb)
                        q.append(nb)
            if not feasible:
                break
        if feasible:
            best_cut = cut_wt
    assert best_cut is not None
    return best_cut


def _exact_cut_weight_frac(
    G: nx.Graph,
    A: set[Any],
    B: set[Any],
    weight_arg: str | Callable[..., Any] | None,
) -> Fraction:
    """Exact ``Fraction`` undirected cut weight between ``A`` and ``B``."""
    total = Fraction(0)
    if callable(weight_arg):
        seen_pairs: set[frozenset[Any]] = set()
        for u in A:
            for v in G[u]:
                if v in B:
                    pk = frozenset((u, v))
                    if pk in seen_pairs:
                        continue
                    seen_pairs.add(pk)
                    w = weight_arg(u, v, G[u][v])
                    if w is not None:
                        total += _to_fraction(w)
        return total
    for u, v, _, d in _iter_edges(G):
        if (u in A and v in B) or (u in B and v in A):
            if weight_arg is None:
                total += Fraction(1)
            else:
                w = d.get(weight_arg, 1)
                if w is not None:
                    total += _to_fraction(w)
    return total


def _ref_modularity_frac(
    G: nx.Graph,
    communities: list[set[Any]],
    weight: str | None,
    resolution: Fraction,
) -> float:
    """Exact ``Fraction`` modularity oracle for directed & undirected (multi)graphs."""
    directed = G.is_directed()
    node_to_com = {u: i for i, c in enumerate(communities) for u in c}
    k = len(communities)
    lc = [Fraction(0) for _ in range(k)]
    out_sum = [Fraction(0) for _ in range(k)]
    in_sum = [Fraction(0) for _ in range(k)]
    m = Fraction(0)
    for u, v, _, d in _iter_edges(G):
        w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
        cu, cv = node_to_com[u], node_to_com[v]
        m += w
        if directed:
            out_sum[cu] += w
            in_sum[cv] += w
        else:
            out_sum[cu] += w
            out_sum[cv] += w
        if cu == cv:
            lc[cu] += w
    if m == 0:
        return 0.0
    if directed:
        q = sum(
            ((lc[i] - resolution * out_sum[i] * in_sum[i] / m) / m for i in range(k)),
            Fraction(0),
        )
    else:
        denom = 2 * m
        q = sum(
            (
                (2 * lc[i] - resolution * out_sum[i] * out_sum[i] / denom) / denom
                for i in range(k)
            ),
            Fraction(0),
        )
    return _fraction_to_float_saturated(q)


def _ref_overlapping_modularity_frac(
    G: nx.Graph,
    cover: list[set[Any]],
    weight: str | None,
    resolution: Fraction,
) -> float:
    """Exact ``Fraction`` Shen extended modularity oracle for undirected graphs."""
    memb: dict[Any, int] = {u: 0 for u in G.nodes()}
    for comm in cover:
        for u in comm:
            memb[u] += 1
    deg: dict[Any, Fraction] = {u: Fraction(0) for u in G.nodes()}
    for u, v, _, d in _iter_edges(G):
        w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
        deg[u] += w
        deg[v] += w
    two_m = sum(deg.values(), Fraction(0))
    if two_m == 0:
        return 0.0
    total = Fraction(0)
    for comm in cover:
        l_tilde = Fraction(0)
        for u, v, _, d in _iter_edges(G):
            if u in comm and v in comm:
                w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
                l_tilde += w / Fraction(memb[u] * memb[v])
        k_tilde = sum((deg[u] / memb[u] for u in comm), Fraction(0))
        total += (2 * l_tilde) / two_m - resolution * (k_tilde / two_m) ** 2
    return _fraction_to_float_saturated(total)


def _ref_cpm_frac(
    G: nx.Graph,
    communities: list[set[Any]],
    weight: str | None,
    resolution: Fraction,
) -> Fraction:
    """Exact ``Fraction`` Constant Potts Model oracle."""
    directed = G.is_directed()
    total = Fraction(0)
    for comm in communities:
        e_c = Fraction(0)
        for u, v, _, d in _iter_edges(G):
            if u in comm and v in comm:
                e_c += Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
        nc = Fraction(len(comm))
        pen = resolution * nc * nc
        if not directed:
            pen /= 2
        total += e_c - pen
    return total


def _ref_pearson_frac(pairs: list[tuple[Fraction, Fraction]]) -> float:
    """Exact ``Fraction`` Pearson correlation over ``(x, y)`` pairs."""
    n = len(pairs)
    if n < 2:
        return math.nan
    mx = sum((x for x, _ in pairs), Fraction(0)) / n
    my = sum((y for _, y in pairs), Fraction(0)) / n
    vx = sum(((x - mx) * (x - mx) for x, _ in pairs), Fraction(0))
    vy = sum(((y - my) * (y - my) for _, y in pairs), Fraction(0))
    if vx <= 0 or vy <= 0:
        return math.nan
    cov = sum(((x - mx) * (y - my) for x, y in pairs), Fraction(0))
    # Compute cov / sqrt(vx * vy) without overflowing float64 on huge Fractions!
    sign = 1.0 if cov >= 0 else -1.0
    r_sq = (cov * cov) / (vx * vy)
    r = sign * math.sqrt(min(1.0, max(0.0, float(r_sq))))
    return max(-1.0, min(1.0, r))


def _pearson_near_constant(pairs: list[tuple[Fraction, Fraction]]) -> bool:
    """Return True if ``(x, y)`` pairs are constant or near-constant in float64."""
    n = len(pairs)
    if n < 2:
        return True
    mx = sum((x for x, _ in pairs), Fraction(0)) / n
    my = sum((y for _, y in pairs), Fraction(0)) / n
    vx = sum(((x - mx) * (x - mx) for x, _ in pairs), Fraction(0))
    vy = sum(((y - my) * (y - my) for _, y in pairs), Fraction(0))
    max_x2 = max((x * x for x, _ in pairs), default=Fraction(0))
    max_y2 = max((y * y for _, y in pairs), default=Fraction(0))
    if vx <= Fraction(1, 10**24) * max_x2 or vy <= Fraction(1, 10**24) * max_y2:
        return True
    max_ax = max((abs(x) for x, _ in pairs), default=Fraction(0))
    max_ay = max((abs(y) for _, y in pairs), default=Fraction(0))
    xs_f = [float(x / max_ax) if max_ax > 0 else 0.0 for x, _ in pairs]
    ys_f = [float(y / max_ay) if max_ay > 0 else 0.0 for _, y in pairs]
    return len(set(xs_f)) <= 1 or len(set(ys_f)) <= 1


def _ref_weighted_degree_pairs_frac(
    G: nx.Graph,
    weight: str | None,
    *,
    x: str = "out",
    y: str = "in",
) -> list[tuple[Fraction, Fraction]]:
    """Exact ``Fraction`` ``(deg_u, deg_v)`` pairs matching NetworkX assortativity."""
    directed = G.is_directed()
    is_multi = G.is_multigraph()
    nodes = list(G.nodes())

    def _deg_map(kind: str) -> dict[Any, Fraction]:
        if isinstance(G, nx.DiGraph):
            adj: Any = G.succ if kind == "out" else (G.pred if kind == "in" else G.adj)
        else:
            adj = G.adj
        out: dict[Any, Fraction] = {}
        for u in nodes:
            tot = Fraction(0)
            for nb, dd in adj[u].items():
                factor = 2 if (not directed and nb == u) else 1
                if weight is None:
                    mult = len(dd) if is_multi else 1
                    tot += Fraction(mult * factor)
                elif is_multi:
                    for ed in dd.values():
                        tot += _to_fraction(ed.get(weight, 1)) * factor
                else:
                    tot += _to_fraction(dd.get(weight, 1)) * factor
            out[u] = tot
        return out

    xmap = _deg_map(x) if directed else _deg_map("deg")
    ymap = _deg_map(y) if directed else xmap
    pairs: list[tuple[Fraction, Fraction]] = []
    for u in nodes:
        du = xmap[u]
        if is_multi:
            for v, keys in G.adj[u].items():
                dv = ymap[v]
                for _ in keys:
                    pairs.append((du, dv))
        else:
            for v in G.adj[u]:
                pairs.append((du, ymap[v]))
    return pairs


def _ref_avg_neighbor_degree_frac(
    G: nx.Graph,
    nodes: list[Any],
    weight: str | None,
    *,
    source: str = "out",
    target: str = "out",
) -> dict[Any, float]:
    """Exact ``Fraction`` average neighbor degree oracle."""
    is_multi = G.is_multigraph()
    if isinstance(G, nx.DiGraph):
        t_deg = (
            dict(G.in_degree())
            if target == "in"
            else (dict(G.out_degree()) if target == "out" else dict(G.degree()))
        )
    else:
        t_deg = dict(G.degree())
    out: dict[Any, float] = {}
    for u in nodes:
        num = Fraction(0)
        den = Fraction(0)
        if not isinstance(G, nx.DiGraph) or "out" in source:
            adj_s: Any = G.succ[u] if isinstance(G, nx.DiGraph) else G.adj[u]
            for nb, dd in adj_s.items():
                factor = 2 if (not isinstance(G, nx.DiGraph) and nb == u) else 1
                k_nb = Fraction(int(t_deg[nb]))
                if weight is None:
                    mult = (len(dd) if is_multi else 1) * factor
                    den += Fraction(mult)
                    num += Fraction(mult) * k_nb
                elif is_multi:
                    for ed in dd.values():
                        w = _to_fraction(ed.get(weight, 1)) * factor
                        den += w
                        num += w * k_nb
                else:
                    w = _to_fraction(dd.get(weight, 1)) * factor
                    den += w
                    num += w * k_nb
        if isinstance(G, nx.DiGraph) and "in" in source:
            for nb, dd in G.pred[u].items():
                k_nb = Fraction(int(t_deg[nb]))
                if weight is None:
                    mult = len(dd) if is_multi else 1
                    den += Fraction(mult)
                    num += Fraction(mult) * k_nb
                elif is_multi:
                    for ed in dd.values():
                        w = _to_fraction(ed.get(weight, 1))
                        den += w
                        num += w * k_nb
                else:
                    w = _to_fraction(dd.get(weight, 1))
                    den += w
                    num += w * k_nb
        out[u] = 0.0 if den == 0 else _fraction_to_float_saturated(num / den)
    return out


def _check_community_and_assortativity(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    seed_local = case.seed * 1021 + case.case_index * 29 + 505

    # 5A. community/lukes: brute-force tree DP + frozen/view/uint8/Decimal
    is_valid_lukes_tree = (
        n >= 1 and nx.is_tree(G) and (not is_dir or nx.is_arborescence(G))
    )
    if not is_valid_lukes_tree:
        exp_lukes_exc: type[BaseException] = (
            nx.NetworkXPointlessConcept if n == 0 else nx.NotATree
        )
        err = _expect_exc(
            case,
            "lukes_not_a_tree",
            exp_lukes_exc,
            lambda: nx_comm.lukes_partitioning(G, max_size=3),
        )
        if err:
            diffs.append(err)
    elif (
        not case.weight_is_callable_hiding
        and not meta["has_nonfinite"]
        and not meta["has_negative"]
        and not (meta["has_decimal"] and meta["has_float"])
        and not (meta["has_float"] and meta["max_abs_w"] > 1e150)
    ):
        for nw_arg, max_sz in (
            (None, max(1, min(3, n))),
            (
                "nwt",
                max(
                    3,
                    max((int(G.nodes[u].get("nwt", 1)) for u in nodes), default=1) + 1,
                ),
            ),
        ):
            part_l = nx_comm.lukes_partitioning(
                G, max_size=max_sz, node_weight=nw_arg, edge_weight=w_key
            )
            if not _is_valid_partition(nodes, part_l):
                diffs.append(
                    _make_discrepancy(
                        case, f"lukes_valid_partition(nw={nw_arg})", "partition", part_l
                    )
                )
                continue
            # Verify cluster weight constraint and exact optimal cut weight.
            over_cap = False
            for blk in part_l:
                bw = sum(
                    1 if nw_arg is None else int(G.nodes[u].get(nw_arg, 1)) for u in blk
                )
                if bw > max_sz:
                    over_cap = True
                    break
            if over_cap:
                diffs.append(
                    _make_discrepancy(
                        case, f"lukes_capacity(nw={nw_arg})", f"<= {max_sz}", part_l
                    )
                )
                continue
            comm_of = {u: i for i, blk in enumerate(part_l) for u in blk}
            got_cut = Fraction(0)
            for u, v, _, d in _iter_edges(G):
                if comm_of[u] != comm_of[v]:
                    got_cut += (
                        Fraction(1) if w_key is None else _to_fraction(d.get(w_key, 1))
                    )
            opt_cut = _ref_lukes_opt_cut_frac(G, nodes, max_sz, nw_arg, w_key)
            if got_cut != opt_cut:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"lukes_opt_cut(nw={nw_arg},w={meta['weight_regime']})",
                        opt_cut,
                        got_cut,
                    )
                )

    # 5B. community/bipartitions: kernighan_lin_bisection cut monotonicity & scale invariance
    if is_dir:
        err = _expect_exc(
            case,
            "kl_directed_not_impl",
            nx.NetworkXNotImplemented,
            lambda: nx_comm.kernighan_lin_bisection(G, seed=seed_local),
        )
        if err:
            diffs.append(err)
    elif n >= 2 and (
        case.case_index < 20
        or case.case_index % 2 == 0
        or case.weight_is_callable_hiding
        or meta["weight_regime"]
        in (
            "extreme_1e308",
            "extreme_exact_1e400",
            "decimal_only",
            "decimal_float_mix",
            "fraction",
            "inf_nan_extreme",
        )
    ):
        mid = n // 2
        a0 = set(nodes[:mid])
        b0 = set(nodes[mid:])
        if not case.weight_is_callable_hiding and meta["has_nonfinite"]:
            err = _expect_exc(
                case,
                "kl_nonfinite_error",
                nx.NetworkXError,
                lambda: nx_comm.kernighan_lin_bisection(
                    G, partition=(a0, b0), weight=w_key, seed=seed_local
                ),
            )
            if err:
                diffs.append(err)
        else:
            w_kl = case.weight_arg
            cut0 = _exact_cut_weight_frac(G, a0, b0, w_kl)
            a1, b1 = nx_comm.kernighan_lin_bisection(
                G, partition=(a0, b0), weight=w_kl, seed=seed_local
            )
            if not _is_valid_partition(nodes, [a1, b1]) or sorted(
                (len(a1), len(b1))
            ) != sorted((len(a0), len(b0))):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "kl_balanced_partition",
                        sorted((len(a0), len(b0))),
                        (a1, b1),
                    )
                )
            else:
                cut1 = _exact_cut_weight_frac(G, a1, b1, w_kl)
                if cut1 > cut0:
                    diffs.append(
                        _make_discrepancy(
                            case, "kl_cut_monotonicity", f"<= {cut0}", cut1
                        )
                    )
            # Scale invariance check (2**996 / Decimal('1e400') / Fraction(10**400)).
            if (
                w_key is not None
                and meta["weight_regime"] in ("pos_int", "decimal_only", "fraction")
                and (case.case_index < 20 or case.case_index % 4 == 0)
            ):
                reg_kl = meta["weight_regime"]

                def _scale_kl_w(x: Any) -> Any:
                    if reg_kl == "pos_int":
                        return math.ldexp(float(x), 996)
                    if reg_kl == "decimal_only":
                        return x * Decimal("1e400")
                    return x * (10**400)

                G_kl_base = _clone_graph_with_scaled_weights(G, w_key, lambda x: x)
                a_kb, b_kb = nx_comm.kernighan_lin_bisection(
                    G_kl_base, partition=(a0, b0), weight=w_key, seed=seed_local
                )
                G_sc = _clone_graph_with_scaled_weights(G, w_key, _scale_kl_w)
                a_sc, b_sc = nx_comm.kernighan_lin_bisection(
                    G_sc, partition=(a0, b0), weight=w_key, seed=seed_local
                )
                if (a_sc, b_sc) != (a_kb, b_kb):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"kl_scale_invariance({meta['weight_regime']})",
                            (a_kb, b_kb),
                            (a_sc, b_sc),
                        )
                    )
        # All-zero mixed Decimal/float/Fraction weights (Commit 1e1fcc83).
        if case.case_index == 15:
            H_z = nx.path_graph(4)
            H_z[0][1]["weight"] = Decimal("0")
            H_z[1][2]["weight"] = 0.0
            H_z[2][3]["weight"] = Fraction(0)
            za, zb = nx_comm.kernighan_lin_bisection(
                H_z, partition=({0, 1}, {2, 3}), weight="weight", seed=seed_local
            )
            if not _is_valid_partition([0, 1, 2, 3], [za, zb]):
                diffs.append(
                    _make_discrepancy(
                        case, "kl_all_zero_mixed", "valid bisection", (za, zb)
                    )
                )

    # 5C. community/quality & louvain: exact Fraction & 1e+/-400 scale invariance
    run_quality = (
        case.case_index < 20
        or case.case_index % 3 == 0
        or meta["weight_regime"]
        in (
            "extreme_1e308",
            "extreme_exact_1e400",
            "decimal_only",
            "decimal_float_mix",
            "fraction",
            "parallel_cancelling",
        )
    )
    if (
        run_quality
        and n >= 1
        and not case.weight_is_callable_hiding
        and not meta["has_nonfinite"]
    ):
        mid_q = max(1, n // 2)
        part_q = [set(nodes[:mid_q]), set(nodes[mid_q:])] if n >= 2 else [{nodes[0]}]

        # Modularity (exact Fraction oracle across all finite regimes including 1e+/-400).
        mod_res_list = (
            ((Fraction(1), 1), (Fraction(3, 2), 1.5))
            if case.case_index < 20
            else (
                ((Fraction(1), 1),)
                if case.case_index % 2 == 0
                else ((Fraction(3, 2), 1.5),)
            )
        )
        for gamma_f, gamma_val in mod_res_list:
            got_mod = nx_comm.modularity(G, part_q, weight=w_key, resolution=gamma_val)
            exp_mod = _ref_modularity_frac(G, part_q, w_key, gamma_f)
            if not _num_close(got_mod, exp_mod, rel_tol=1e-6, abs_tol=1e-9):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"modularity_exact(res={gamma_val},w={meta['weight_regime']})",
                        exp_mod,
                        got_mod,
                    )
                )

        # Overlapping modularity
        if is_dir:
            err = _expect_exc(
                case,
                "overlapping_modularity_directed",
                nx.NetworkXNotImplemented,
                lambda: nx_comm.overlapping_modularity(G, part_q, weight=w_key),
            )
            if err:
                diffs.append(err)
        else:
            # On a partition, overlapping_modularity == modularity.
            if case.case_index < 20:
                got_om_p = nx_comm.overlapping_modularity(G, part_q, weight=w_key)
                exp_mod1 = _ref_modularity_frac(G, part_q, w_key, Fraction(1))
                if not _num_close(got_om_p, exp_mod1, rel_tol=1e-6, abs_tol=1e-9):
                    diffs.append(
                        _make_discrepancy(
                            case, "overlapping_modularity_vs_mod", exp_mod1, got_om_p
                        )
                    )
            if n >= 3:
                cov_q = [set(nodes[: mid_q + 1]), set(nodes[mid_q:])]
                got_om = nx_comm.overlapping_modularity(
                    G, cov_q, weight=w_key, resolution=1.25
                )
                exp_om = _ref_overlapping_modularity_frac(
                    G, cov_q, w_key, Fraction(5, 4)
                )
                if not _num_close(got_om, exp_om, rel_tol=1e-6, abs_tol=1e-9):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"overlapping_modularity_exact({meta['weight_regime']})",
                            exp_om,
                            got_om,
                        )
                    )

        # Constant Potts Model (exact Fraction oracle incl. undirected 10**400!)
        # Note: float 1e308 sums saturate to inf in Python float arithmetic; skip float 1e308 raw sum.
        if not (meta["has_float"] and meta["max_abs_w"] > 1e150):
            got_cpm = nx_comm.constant_potts_model(
                G, part_q, weight=w_key, node_weight=None, resolution=1
            )
            exp_cpm = _ref_cpm_frac(G, part_q, w_key, Fraction(1))
            if not _num_close(got_cpm, exp_cpm, rel_tol=1e-6, abs_tol=1e-9):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"cpm_exact({meta['weight_regime']})",
                        exp_cpm,
                        got_cpm,
                    )
                )

        # Louvain communities (non-negative finite weights incl. 1e308 & 1e+/-400!)
        if not meta["has_negative"] and (
            case.case_index < 20
            or case.case_index % 2 == 0
            or meta["weight_regime"]
            in ("extreme_1e308", "extreme_exact_1e400", "decimal_only", "fraction")
        ):
            q_single = _ref_modularity_frac(G, [{u} for u in nodes], w_key, Fraction(1))
            lv = nx_comm.louvain_communities(G, weight=w_key, seed=seed_local)
            if not _is_valid_partition(nodes, lv):
                diffs.append(
                    _make_discrepancy(case, "louvain_valid_partition", "partition", lv)
                )
            else:
                q_lv = _ref_modularity_frac(G, lv, w_key, Fraction(1))
                if q_lv < q_single - 1e-7:
                    diffs.append(
                        _make_discrepancy(
                            case, "louvain_modularity_gain", f">= {q_single}", q_lv
                        )
                    )
            # 1e+/-400 scale invariance on louvain_communities & modularity.
            if (
                w_key is not None
                and meta["weight_regime"] in ("pos_int", "decimal_only")
                and (case.case_index < 20 or case.case_index % 6 == 0)
            ):
                max_dec = max(
                    (
                        abs(Decimal(str(d.get(w_key, 1))))
                        for _, _, _, d in _iter_edges(G)
                    ),
                    default=Decimal(0),
                )
                if max_dec > 0:

                    def _norm_dec_w(x: Any) -> float:
                        return float(Decimal(str(x)) / max_dec)

                    G_norm = _clone_graph_with_scaled_weights(G, w_key, _norm_dec_w)
                else:
                    G_norm = _clone_graph_with_scaled_weights(G, w_key, lambda x: x)
                lv_norm = nx_comm.louvain_communities(
                    G_norm, weight=w_key, seed=seed_local
                )
                q_norm = _ref_modularity_frac(G, lv_norm, w_key, Fraction(1))
                norm_sets = {frozenset(c) for c in lv_norm}
                sc_runs: list[tuple[set[frozenset[Any]], float]] = []
                for s_lbl, s_fn in (
                    ("dec_1e400", lambda x: Decimal(str(x)) * Decimal("1e400")),
                    ("dec_1e_neg400", lambda x: Decimal(str(x)) * Decimal("1e-400")),
                ):
                    G_sc4 = _clone_graph_with_scaled_weights(G, w_key, s_fn)
                    lv_sc = nx_comm.louvain_communities(
                        G_sc4, weight=w_key, seed=seed_local
                    )
                    if not _is_valid_partition(nodes, lv_sc):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"louvain_scale_{s_lbl}_valid_partition",
                                "partition",
                                lv_sc,
                            )
                        )
                        continue
                    q_sc = _ref_modularity_frac(G_sc4, lv_sc, w_key, Fraction(1))
                    if q_sc < q_single - 1e-7:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"louvain_scale_{s_lbl}_modularity_gain",
                                f">= {q_single}",
                                q_sc,
                            )
                        )
                    sc_sets = {frozenset(c) for c in lv_sc}
                    if sc_sets != norm_sets or not _num_close(
                        q_sc, q_norm, rel_tol=1e-6, abs_tol=1e-8
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"louvain_scale_{s_lbl}",
                                (lv_norm, q_norm),
                                (lv_sc, q_sc),
                            )
                        )
                    sc_runs.append((sc_sets, q_sc))
                if len(sc_runs) == 2:
                    (sets_hi, q_hi), (sets_lo, q_lo) = sc_runs
                    if sets_hi != sets_lo or not _num_close(
                        q_hi, q_lo, rel_tol=1e-6, abs_tol=1e-8
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "louvain_scale_dec_1e400_vs_neg400",
                                (sets_hi, q_hi),
                                (sets_lo, q_lo),
                            )
                        )

    # 5D. community/label_propagation: 1e308 & multi-scale invariance + error contracts
    if not case.weight_is_callable_hiding:
        if w_key is not None and (
            meta["has_nonfinite"] or meta["has_float_overflow_exact"]
        ):
            for lbl_lpa, fn_lpa in (
                (
                    "asyn_lpa_nonfinite_err",
                    lambda: list(
                        nx_comm.asyn_lpa_communities(G, weight=w_key, seed=seed_local)
                    ),
                ),
                (
                    "fast_lpa_nonfinite_err",
                    lambda: list(
                        nx_comm.fast_label_propagation_communities(
                            G, weight=w_key, seed=seed_local
                        )
                    ),
                ),
            ):
                err = _expect_exc(case, lbl_lpa, nx.NetworkXError, fn_lpa)
                if err:
                    diffs.append(err)
        elif (
            not meta["has_negative"]
            and not meta["has_float_underflow_exact"]
            and (
                case.case_index < 20
                or case.case_index % 3 == 0
                or meta["weight_regime"] == "extreme_1e308"
            )
        ):
            alpa = list(nx_comm.asyn_lpa_communities(G, weight=w_key, seed=seed_local))
            flpa = list(
                nx_comm.fast_label_propagation_communities(
                    G, weight=w_key, seed=seed_local
                )
            )
            if not _is_valid_partition(nodes, alpa):
                diffs.append(
                    _make_discrepancy(
                        case, "asyn_lpa_valid_partition", "partition", alpa
                    )
                )
            if not _is_valid_partition(nodes, flpa):
                diffs.append(
                    _make_discrepancy(
                        case, "fast_lpa_valid_partition", "partition", flpa
                    )
                )
            # 1e308 / power-of-2 scale invariance (identical adjacency order via clone).
            if (
                w_key is not None
                and meta["weight_regime"] in ("pos_int", "extreme_1e308")
                and G.number_of_edges() > 0
                and (case.case_index < 20 or case.case_index % 4 == 0)
            ):
                shift_exp = -900 if meta["weight_regime"] == "extreme_1e308" else 900
                G_lpa_base = _clone_graph_with_scaled_weights(G, w_key, lambda x: x)
                G_lpa_sc = _clone_graph_with_scaled_weights(
                    G, w_key, lambda x: math.ldexp(float(x), shift_exp)
                )
                alpa_base = list(
                    nx_comm.asyn_lpa_communities(
                        G_lpa_base, weight=w_key, seed=seed_local
                    )
                )
                flpa_base = list(
                    nx_comm.fast_label_propagation_communities(
                        G_lpa_base, weight=w_key, seed=seed_local
                    )
                )
                alpa_sc = list(
                    nx_comm.asyn_lpa_communities(
                        G_lpa_sc, weight=w_key, seed=seed_local
                    )
                )
                flpa_sc = list(
                    nx_comm.fast_label_propagation_communities(
                        G_lpa_sc, weight=w_key, seed=seed_local
                    )
                )
                if {frozenset(c) for c in alpa_sc} != {frozenset(c) for c in alpa_base}:
                    diffs.append(
                        _make_discrepancy(
                            case, "asyn_lpa_ldexp_scale_invariance", alpa_base, alpa_sc
                        )
                    )
                if {frozenset(c) for c in flpa_sc} != {frozenset(c) for c in flpa_base}:
                    diffs.append(
                        _make_discrepancy(
                            case, "fast_lpa_ldexp_scale_invariance", flpa_base, flpa_sc
                        )
                    )

    # Multi-scale component LPA invariance (comp 0 at 1e300, comp 1 at 1e-300 -> Commit 1e1fcc83).
    if case.case_index in (4, 18):
        G_ms_base = nx.Graph()
        G_ms_base.add_edge(0, 1, weight=2.0)
        G_ms_base.add_edge(1, 2, weight=1.0)
        G_ms_base.add_edge(3, 4, weight=4.0)
        G_ms_base.add_edge(4, 5, weight=1.0)
        G_ms_ext = nx.Graph()
        G_ms_ext.add_edge(0, 1, weight=math.ldexp(2.0, 950))
        G_ms_ext.add_edge(1, 2, weight=math.ldexp(1.0, 950))
        G_ms_ext.add_edge(3, 4, weight=math.ldexp(4.0, -950))
        G_ms_ext.add_edge(4, 5, weight=math.ldexp(1.0, -950))
        for lbl_ms, fn_ms in (
            ("asyn_lpa_multiscale", nx_comm.asyn_lpa_communities),
            ("fast_lpa_multiscale", nx_comm.fast_label_propagation_communities),
        ):
            r_base = {
                frozenset(c) for c in fn_ms(G_ms_base, weight="weight", seed=seed_local)
            }
            r_ext = {
                frozenset(c) for c in fn_ms(G_ms_ext, weight="weight", seed=seed_local)
            }
            if r_ext != r_base:
                diffs.append(_make_discrepancy(case, lbl_ms, r_base, r_ext))

    # 5E. assortativity: attribute, numeric, degree, pearson, average_neighbor_degree
    # attribute_assortativity_coefficient (must return nan with 0 RuntimeWarning on empty/single-attr!)
    if case.case_index < 20 or case.case_index % 2 == 0:
        got_aac = nx.attribute_assortativity_coefficient(G, "lbl")
        attr_pairs = list(nx.algorithms.assortativity.pairs.node_attribute_xy(G, "lbl"))
        if not attr_pairs:
            exp_aac = math.nan
        else:
            vals_a = sorted({x for p in attr_pairs for x in p})
            a_idx = {v: i for i, v in enumerate(vals_a)}
            k_a = len(vals_a)
            m_cnt = [[Fraction(0) for _ in range(k_a)] for _ in range(k_a)]
            for x_a, y_a in attr_pairs:
                m_cnt[a_idx[x_a]][a_idx[y_a]] += 1
            tot_a = Fraction(len(attr_pairs))
            e_mat = [[m_cnt[i][j] / tot_a for j in range(k_a)] for i in range(k_a)]
            tr = sum((e_mat[i][i] for i in range(k_a)), Fraction(0))
            e2_sum = Fraction(0)
            for i in range(k_a):
                for j in range(k_a):
                    e2_sum += sum(
                        (e_mat[i][t] * e_mat[t][j] for t in range(k_a)), Fraction(0)
                    )
            exp_aac = math.nan if e2_sum == 1 else float((tr - e2_sum) / (1 - e2_sum))
        if not _val_equal_nan_aware(got_aac, exp_aac, rel_tol=1e-7, abs_tol=1e-9):
            diffs.append(
                _make_discrepancy(case, "attribute_assortativity", exp_aac, got_aac)
            )

    # numeric_assortativity_coefficient + exact 1e+/-400 invariance + non-finite short-circuit
    if case.case_index < 20 or case.case_index % 2 == 0:
        got_nac = nx.numeric_assortativity_coefficient(G, "num")
        num_pairs = [
            (_to_fraction(x_n), _to_fraction(y_n))
            for x_n, y_n in nx.algorithms.assortativity.pairs.node_attribute_xy(
                G, "num"
            )
        ]
        exp_nac = _ref_pearson_frac(num_pairs)
        if not _val_equal_nan_aware(got_nac, exp_nac, rel_tol=1e-6, abs_tol=1e-8):
            diffs.append(
                _make_discrepancy(case, "numeric_assortativity", exp_nac, got_nac)
            )
        elif case.case_index < 20 and not _is_nan(exp_nac):
            xs_np = np.array([float(a) for a, _ in num_pairs], dtype=np.float64)
            ys_np = np.array([float(b) for _, b in num_pairs], dtype=np.float64)
            sp_r = float(sp_stats.pearsonr(xs_np, ys_np)[0])
            if not _num_close(got_nac, sp_r, rel_tol=1e-6, abs_tol=1e-8):
                diffs.append(
                    _make_discrepancy(
                        case, "numeric_assortativity_vs_scipy", sp_r, got_nac
                    )
                )

        if (
            n >= 3
            and G.number_of_edges() >= 2
            and (case.case_index in (6, 19) or case.case_index % 10 == 0)
        ):
            # Test exact Decimal('1e400') / int(10**400) / Fraction(10**400) shift+scale invariance and NaN.
            H_na = GRAPH_CLASSES[type(G).__name__]()
            for u in nodes:
                H_na.add_node(u, num=G.nodes[u]["num"])
            for u, v, k, _ in _iter_edges(G):
                if H_na.is_multigraph():
                    H_na.add_edge(u, v, key=k)
                else:
                    H_na.add_edge(u, v)
            for lbl_na, xform in (
                ("dec_1e400", lambda v: Decimal(v) * Decimal("1e400")),
                ("dec_1e_neg400", lambda v: Decimal(v) * Decimal("1e-400")),
                ("int_1e400_shift", lambda v: 10**400 + int(v)),
                ("frac_1e400", lambda v: Fraction(int(v) * (10**400), 3)),
            ):
                for u in nodes:
                    H_na.nodes[u]["x"] = xform(H_na.nodes[u]["num"])
                r_x = nx.numeric_assortativity_coefficient(H_na, "x")
                if not _val_equal_nan_aware(r_x, exp_nac, rel_tol=1e-6, abs_tol=1e-8):
                    diffs.append(
                        _make_discrepancy(
                            case, f"numeric_assortativity_{lbl_na}", exp_nac, r_x
                        )
                    )
            # Non-finite attribute short-circuit -> NaN without RuntimeWarning.
            for u in nodes:
                H_na.nodes[u]["bad"] = float(H_na.nodes[u]["num"])
            H_na.nodes[nodes[0]]["bad"] = float("nan")
            r_bad = nx.numeric_assortativity_coefficient(H_na, "bad")
            if G.degree(nodes[0]) > 0 and not _is_nan(r_bad):
                diffs.append(
                    _make_discrepancy(case, "numeric_assortativity_nan", "nan", r_bad)
                )

    # degree_assortativity_coefficient & degree_pearson_correlation_coefficient
    run_deg_assort = (
        case.case_index < 20
        or case.case_index % 3 == 0
        or meta["weight_regime"]
        in (
            "extreme_1e308",
            "extreme_exact_1e400",
            "narrow_numpy_u8",
        )
    )
    if (
        run_deg_assort
        and not case.weight_is_callable_hiding
        and not meta["has_nonfinite"]
    ):
        got_dac = nx.degree_assortativity_coefficient(G, weight=w_key)
        deg_pairs = _ref_weighted_degree_pairs_frac(G, w_key)
        exp_dac = _ref_pearson_frac(deg_pairs)
        near_const_dac = _pearson_near_constant(deg_pairs)
        dac_ok = _val_equal_nan_aware(got_dac, exp_dac, rel_tol=1e-5, abs_tol=1e-7) or (
            near_const_dac and _is_nan(got_dac)
        )
        if not dac_ok:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"degree_assortativity({meta['weight_regime']})",
                    exp_dac,
                    got_dac,
                )
            )
        # Check degree_pearson_correlation_coefficient parity when non-constant
        # (avoids ConstantInputWarning / NearConstantInputWarning).
        if (
            not _is_nan(exp_dac)
            and not near_const_dac
            and (case.case_index < 20 or case.case_index % 6 == 0)
        ):
            got_dpcc = nx.degree_pearson_correlation_coefficient(G, weight=w_key)
            if not _val_equal_nan_aware(got_dpcc, exp_dac, rel_tol=1e-5, abs_tol=1e-7):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"degree_pearson({meta['weight_regime']})",
                        exp_dac,
                        got_dpcc,
                    )
                )

    # average_neighbor_degree
    if (
        run_deg_assort
        and not case.weight_is_callable_hiding
        and not meta["has_nonfinite"]
    ):
        all_dir_and = (("out", "out"), ("in", "in"), ("in+out", "in+out"))
        and_combos: tuple[tuple[str, str], ...] = (
            (
                all_dir_and
                if case.case_index < 20
                else (all_dir_and[case.case_index % 3],)
            )
            if is_dir
            else (("out", "out"),)
        )
        for src_a, tgt_a in and_combos:
            got_and = nx.average_neighbor_degree(
                G, source=src_a, target=tgt_a, weight=w_key
            )
            exp_and = _ref_avg_neighbor_degree_frac(
                G, nodes, w_key, source=src_a, target=tgt_a
            )
            for u in nodes:
                if not _num_close(got_and[u], exp_and[u], rel_tol=1e-6, abs_tol=1e-8):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"avg_neighbor_degree({src_a},{tgt_a},{meta['weight_regime']},{u!r})",
                            exp_and[u],
                            got_and[u],
                        )
                    )
                    break
        if not is_dir and (case.case_index < 20 or case.case_index % 6 == 0):
            err = _expect_exc(
                case,
                "avg_neighbor_degree_undir_source_in",
                nx.NetworkXError,
                lambda: nx.average_neighbor_degree(G, source="in"),
            )
            if err:
                diffs.append(err)

    return diffs


# ---------------------------------------------------------------------------
# Suite Entry Point
# ---------------------------------------------------------------------------


def check_hardened_algo_combo(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run all 5 hardened algorithmic oracle groups on ``case``."""
    G = case.graph
    nodes = list(G.nodes())
    w_key = _str_weight_arg(case)
    meta = case.extra

    diffs: list[OracleDiscrepancy] = []
    diffs.extend(_check_structuralholes_and_centrality(case, G, nodes, w_key, meta))
    diffs.extend(_check_isomorphism_and_similarity(case, G, nodes, w_key, meta))
    diffs.extend(_check_products_bipartite_coloring(case, G, nodes, w_key, meta))
    diffs.extend(_check_approx_and_vitality(case, G, nodes, w_key, meta))
    diffs.extend(_check_community_and_assortativity(case, G, nodes, w_key, meta))
    return diffs
