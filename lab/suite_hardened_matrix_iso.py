"""Differential fuzzing & oracle Suite #10: matrix conversion, linalg, isomorphism, structure, MST/flow.

Targets hardened edge cases across:
- Graph classes: Graph, DiGraph, MultiGraph, MultiDiGraph (~65% multigraphs)
- View modes: none, edge_subgraph, restricted_view, subgraph_view (+ ~10% nx.freeze)
- Node kinds: int, str, mixed, opaque (every node has categorical attribute ``"lbl"``)
- 12 topologies: empty, singleton, singleton_loop, two_node_edge, disconnected,
  combo_brutal, dag (incl. edge-filtered cyclic parent), tree, threshold,
  sparse_er, dense_er (incl. K_4/K_5/barbell), parallel
- 14 weight regimes: unweighted_none_decoy, pos_int, zero_and_pos, neg_and_pos,
  parallel_cancelling, inf_nan_extreme, extreme_1e308, decimal_only,
  decimal_float_mix, fraction, narrow_numpy_u8, narrow_numpy_i8,
  narrow_numpy_f16, narrow_numpy_f32
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from functools import partial
from numbers import Integral
from typing import Any

import numpy as np
import scipy.sparse as sp_sparse

import networkx as nx
from lab.generators import (
    GRAPH_CLASSES,
    NODE_KINDS,
    GraphCase,
    make_nodes,
    total_order_key,
)
from lab.oracles import (
    FLOAT_ABS_TOL,
    FLOAT_TOL,
    OracleDiscrepancy,
    format_graph_spec,
)
from networkx.algorithms import approximation as nx_approx
from networkx.algorithms import community as nx_comm
from networkx.algorithms import isomorphism as iso
from networkx.algorithms import threshold as nx_thresh

__all__ = [
    "generate_hardened_matrix_iso_cases",
    "check_hardened_matrix_iso",
]

_SUITE_NAME = "hardened_matrix_iso"
_FLOAT64_MAX_FRAC = Fraction(17976931348623157) * (10**292)


# ---------------------------------------------------------------------------
# Strict numeric, matrix, and discrepancy helpers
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
    return (x is not None) and (not _is_nan(x)) and (not _is_inf(x))


def _safe_float(x: Any) -> float:
    """Convert any supported numeric scalar to a Python ``float`` safely."""
    if type(x) is float:
        return x
    if isinstance(x, Integral):
        return float(int(x))
    return float(x)


def _to_fraction(x: Any) -> Fraction:
    """Convert a finite numeric scalar to an exact :class:`fractions.Fraction`."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, float, Decimal)):
        return Fraction(x)
    if isinstance(x, Integral):
        return Fraction(int(x))
    return Fraction(float(x))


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
    return math.isclose(
        _safe_float(a), _safe_float(b), rel_tol=rel_tol, abs_tol=abs_tol
    )


def _safe_fro_norm(M: np.ndarray[Any, Any]) -> float:
    """Compute Frobenius norm without overflow warnings on ``1e308`` matrices."""
    if M.size == 0:
        return 0.0
    abs_m = np.abs(M)
    scale = float(np.max(abs_m))
    if scale == 0.0 or not math.isfinite(scale):
        return scale
    scaled = abs_m / scale
    return scale * math.sqrt(float(np.sum(scaled * scaled)))


def _arrays_close_nan_aware(
    actual: np.ndarray[Any, Any],
    expected: np.ndarray[Any, Any],
    *,
    rtol: float = FLOAT_TOL,
    atol: float = FLOAT_ABS_TOL,
) -> str | None:
    """Compare two 2D real arrays with NaN/inf awareness."""
    if actual.shape != expected.shape:
        return f"shape mismatch: actual={actual.shape}, expected={expected.shape}"
    rows, cols = expected.shape
    for i in range(rows):
        for j in range(cols):
            av = float(actual[i, j])
            ev = float(expected[i, j])
            if math.isnan(ev):
                if not math.isnan(av):
                    return f"entry ({i}, {j}): expected NaN, got {av!r}"
            elif math.isnan(av):
                return f"entry ({i}, {j}): expected {ev!r}, got NaN"
            elif math.isinf(ev):
                if not (math.isinf(av) and (av > 0) == (ev > 0)):
                    return f"entry ({i}, {j}): expected {ev!r}, got {av!r}"
            elif math.isinf(av):
                return f"entry ({i}, {j}): expected {ev!r}, got {av!r}"
            elif not math.isclose(av, ev, rel_tol=rtol, abs_tol=atol):
                return f"entry ({i}, {j}): expected {ev!r}, got {av!r}"
    return None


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
    """Return ``[(u, v, key_or_None, attr_dict), ...]`` for any NetworkX graph."""
    if G.is_multigraph():
        return [(u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True)]
    return [(u, v, None, d) for u, v, d in G.edges(data=True)]


def _has_edge(G: nx.Graph, u: Any, v: Any, key: Any) -> bool:
    if isinstance(G, nx.MultiGraph):
        return bool(G.has_edge(u, v, key=key))
    return bool(G.has_edge(u, v))


def _edge_weight_attr(G: nx.Graph, u: Any, v: Any, key: Any, weight: str) -> Any:
    if isinstance(G, nx.MultiGraph):
        return G[u][v][key].get(weight, 1)
    return G[u][v].get(weight, 1)


def _str_weight_arg(case: GraphCase) -> str | None:
    return case.weight_arg if isinstance(case.weight_arg, str) else None


def _ref_adj(
    G: nx.Graph,
    nodelist: list[Any],
    weight: str | None,
    agg: Callable[[list[float]], float] = sum,
    *,
    nonedge: float = 0.0,
) -> np.ndarray[Any, Any]:
    """Exact pure-Python float adjacency oracle (zero NumPy scalar overflow/warnings)."""
    n = len(nodelist)
    A: np.ndarray[Any, Any] = np.full((n, n), fill_value=nonedge, dtype=np.float64)
    if n == 0:
        return A
    idx = {u: i for i, u in enumerate(nodelist)}
    directed = G.is_directed()
    buckets: dict[tuple[int, int], list[float]] = {}
    for u, v, _, d in _iter_edges(G):
        if u not in idx or v not in idx:
            continue
        iu, iv = idx[u], idx[v]
        w = 1.0 if weight is None else _safe_float(d.get(weight, 1.0))
        buckets.setdefault((iu, iv), []).append(w)
        if not directed and iu != iv:
            buckets.setdefault((iv, iu), []).append(w)
    for (iu, iv), vals in buckets.items():
        A[iu, iv] = float(agg(vals))
    return A


def _ref_adj_fraction(
    G: nx.Graph,
    nodelist: list[Any],
    weight: str | None,
) -> list[list[Fraction]]:
    """Exact rational adjacency matrix (for finite numeric graphs)."""
    n = len(nodelist)
    A = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    idx = {u: i for i, u in enumerate(nodelist)}
    directed = G.is_directed()
    for u, v, _, d in _iter_edges(G):
        if u not in idx or v not in idx:
            continue
        iu, iv = idx[u], idx[v]
        w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
        A[iu][iv] += w
        if not directed and iu != iv:
            A[iv][iu] += w
    return A


def _fraction_to_float_saturated(val: Fraction) -> float:
    if val > _FLOAT64_MAX_FRAC:
        return float("inf")
    if val < -_FLOAT64_MAX_FRAC:
        return float("-inf")
    return float(val)


def _inspect_graph_metadata(
    G: nx.Graph,
    *,
    weight_regime: str,
    weight_arg: str | None,
    view_mode: str,
    frozen: bool,
    node_kind: str,
    topology: str,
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
    max_abs_w = 0.0

    for u, v, _, d in _iter_edges(G):
        if u == v:
            has_selfloops = True
        if None in d:
            has_none_decoy = True
        if weight_arg is None:
            max_abs_w = max(max_abs_w, 1.0)
            continue
        w = d.get(weight_arg, 1)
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
        fw = _safe_float(w)
        max_abs_w = max(max_abs_w, abs(fw))
        if fw < 0.0:
            has_negative = True
        elif fw == 0.0:
            has_zero = True

    is_exact_numeric = (has_decimal or has_fraction) and not has_nonfinite
    return {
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
        "is_exact_numeric": is_exact_numeric,
        "is_narrow_numpy": is_narrow_numpy,
        "has_none_decoy": has_none_decoy,
        "has_selfloops": has_selfloops,
        "max_abs_w": max_abs_w,
    }


# ---------------------------------------------------------------------------
# Generator: generate_hardened_matrix_iso_cases(seed=42, n_cases=100)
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
    """Populate edges on ``G`` according to ``topology``; returns topology hints."""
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
            if is_dir and rng.random() < 0.55:
                _emit(nodes[1], nodes[0], 1, 2)
            if rng.random() < 0.45:
                G.add_edge(nodes[0], nodes[0])
        return hints

    if topology == "tree":
        # Undirected tree or directed out-arborescence rooted at nodes[0].
        # Keep single edges so nx.is_tree(G) is True across all 4 classes.
        for i in range(1, n):
            parent = rng.randrange(0, i)
            G.add_edge(nodes[parent], nodes[i])
        hints["tree_root"] = nodes[0]
        return hints

    if topology == "dag":
        # Forward edges i < j form a guaranteed DAG.
        p = rng.uniform(0.40, 0.75)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < p:
                    _emit(nodes[i], nodes[j], 1, 2)
        if n >= 2 and G.number_of_edges() == 0:
            G.add_edge(nodes[0], nodes[1])
        # When edge-filtered, inject back-edges and a self-loop tagged for filtering
        # so the parent graph contains cycles while the viewed graph is a DAG!
        if view_mode in ("edge_subgraph", "subgraph_view") and n >= 3:
            back_edges: list[tuple[Any, Any]] = [(nodes[-1], nodes[0])]
            if n >= 4:
                back_edges.append((nodes[-2], nodes[1]))
            back_edges.append((nodes[0], nodes[0]))
            for u, v in back_edges:
                G.add_edge(u, v, _drop=True)
            hints["filter_dag_parent"] = True
        return hints

    if topology == "threshold":
        # Curated case 5 or 60% of threshold cases build a genuine threshold graph
        # (possibly with extra tagged edges filtered out by view_mode); remainder are
        # non-threshold graphs with cycles/chords.
        genuine = (case_index == 5) or (rng.random() < 0.65)
        if genuine:
            # Creation sequence: first is 'd', subsequent randomly 'd' or 'i'.
            seq = ["d"] + [rng.choice(("d", "i")) for _ in range(n - 1)]
            if n >= 2 and all(s == "i" for s in seq[1:]):
                seq[-1] = "d"
            added: list[Any] = []
            for node, sym in zip(nodes, seq):
                if sym == "d":
                    for prev in added:
                        if is_dir:
                            G.add_edge(node, prev)
                        else:
                            G.add_edge(node, prev)
                added.append(node)
            if view_mode in ("edge_subgraph", "subgraph_view") and n >= 3:
                # Add a decoy parallel or non-threshold edge tagged to be filtered.
                G.add_edge(nodes[0], nodes[0], _drop=True)
                if is_multi and n >= 2:
                    G.add_edge(nodes[0], nodes[-1], _drop=True)
        else:
            # Non-threshold P_4 / C_4 backbone + random edges.
            for i in range(n - 1):
                _emit(nodes[i], nodes[i + 1], 1, 2)
            if n >= 4:
                _emit(nodes[n - 1], nodes[0], 1, 2)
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
        # Curated #3: 6-node barbell (two K_3 cliques bridged by an edge) for
        # k_components + k_factor + minimum_cycle_basis; curated #16: K_5!
        if case_index == 3 and n == 6 and not is_dir:
            for a, b in ((0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)):
                G.add_edge(nodes[a], nodes[b])
            return hints
        if case_index in (9, 16) and n == 5 and not is_dir:
            for i in range(n):
                for j in range(i + 1, n):
                    G.add_edge(nodes[i], nodes[j])
            return hints
        p = rng.uniform(0.68, 0.95)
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
        p = rng.uniform(0.28, 0.52)
        for i in range(n):
            j_start = 0 if is_dir else i + 1
            for j in range(j_start, n):
                if i == j:
                    continue
                if rng.random() < p:
                    _emit(nodes[i], nodes[j], 1, 2)
        if rng.random() < 0.40:
            _emit(rng.choice(nodes), rng.choice(nodes[:1]), 1, 2)
        return hints

    if topology == "parallel":
        # Connected backbone + guaranteed parallel bundles + optional self-loops.
        for i in range(n - 1):
            _emit(nodes[i], nodes[i + 1], 2 if is_multi else 1, 3)
            if is_dir and rng.random() < 0.5:
                _emit(nodes[i + 1], nodes[i], 1, 2)
        if n >= 3:
            _emit(nodes[n - 1], nodes[0], 2 if is_multi else 1, 3)
        for i in range(n):
            j_start = 0 if is_dir else i + 1
            for j in range(j_start, n):
                if i == j or abs(i - j) == 1:
                    continue
                if rng.random() < 0.45:
                    _emit(nodes[i], nodes[j], 1, 3)
        if case_index == 13 or rng.random() < 0.55:
            _emit(nodes[0], nodes[0], 2 if is_multi else 1, 3)
        return hints

    raise ValueError(f"Unknown topology: {topology}")


def _assign_weights(
    G: nx.Graph,
    regime: str,
    rng: random.Random,
    *,
    case_index: int,
) -> tuple[str | None, bool]:
    """Assign edge weights for all 14 Suite #10 regimes.

    Returns ``(weight_arg, exact_weights)``.
    """
    edges = _iter_edges(G)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    if regime == "unweighted_none_decoy":
        for _, _, _, d in edges:
            d_any: dict[Any, Any] = d
            d_any[None] = 99
        return None, True

    if regime == "pos_int":
        for _, _, _, d in edges:
            d["weight"] = rng.randint(1, 9)
        return "weight", True

    if regime == "zero_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = 0 if rng.random() < 0.35 else rng.randint(1, 7)
        if nonloops and all(d["weight"] != 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = 0
        if nonloops and all(d["weight"] == 0 for _, _, _, d in nonloops):
            nonloops[-1][3]["weight"] = rng.randint(1, 5)
        return "weight", True

    if regime == "neg_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = (
                -rng.randint(1, 6) if rng.random() < 0.45 else rng.randint(1, 6)
            )
        if nonloops and all(d["weight"] >= 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = -rng.randint(1, 5)
        return "weight", True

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
            if not made_cancel and G.number_of_nodes() >= 2:
                ns = list(G.nodes())
                G.add_edge(ns[0], ns[1], weight=4)
                G.add_edge(ns[0], ns[1], weight=-4)
        else:
            for _, _, _, d in edges:
                d["weight"] = rng.randint(-5, 5)
        return "weight", True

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
        return "weight", False

    if regime == "extreme_1e308":
        for idx_e, (_, _, _, d) in enumerate(edges):
            if idx_e < 4 or rng.random() < 0.75:
                d["weight"] = 1e308
            else:
                d["weight"] = rng.choice((1e308, 5e307, 1.0))
        return "weight", False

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
        return "weight", True

    if regime == "decimal_float_mix":
        # Mix Decimal and float across DIFFERENT edge pairs (keeping each parallel
        # bundle homogeneous so Python's sum(ws) on parallel edges never hits
        # Decimal + float TypeError).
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
        return "weight", False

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
        return "weight", True

    if regime == "narrow_numpy_u8":
        for _, _, _, d in edges:
            d["weight"] = np.uint8(rng.randint(180, 250))
        return "weight", True

    if regime == "narrow_numpy_i8":
        for idx_e, (_, _, _, d) in enumerate(edges):
            if idx_e % 3 == 0 and case_index != 14:
                d["weight"] = np.int8(-rng.randint(70, 120))
            else:
                d["weight"] = np.int8(rng.randint(70, 120))
        return "weight", True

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
        return "weight", True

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
        return "weight", True

    raise ValueError(f"Unknown Suite #10 weight regime: {regime}")


def _apply_view_mode(
    G: nx.Graph,
    view_mode: str,
    frozen: bool,
    rng: random.Random,
    hints: dict[str, Any],
) -> nx.Graph:
    """Wrap ``G`` in the requested view mode (dropping edges/nodes) and optional freeze."""
    H: nx.Graph = G
    is_multi = G.is_multigraph()
    all_edges = _iter_edges(G)
    has_drop_tag = any(d.get("_drop", False) for _, _, _, d in all_edges)

    if view_mode == "edge_subgraph" and all_edges:
        if hints.get("filter_dag_parent") or has_drop_tag:
            kept = [
                (u, v, k) if is_multi else (u, v)
                for u, v, k, d in all_edges
                if not d.get("_drop", False)
            ]
        else:
            drop_count = max(1, int(len(all_edges) * rng.uniform(0.25, 0.40)))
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
        hide_nodes = [nodes_list[-1]] if len(nodes_list) >= 3 else []
        hide_edges: list[Any] = []
        if all_edges:
            drop_n = max(1, len(all_edges) // 4)
            sample = rng.sample(all_edges, k=min(drop_n, max(1, len(all_edges) - 1)))
            hide_edges = [(u, v, k) if is_multi else (u, v) for u, v, k, _ in sample]
        H = nx.restricted_view(G, hide_nodes, hide_edges)
    elif view_mode == "subgraph_view" and all_edges:
        if hints.get("filter_dag_parent") or has_drop_tag:
            drop_tagged: set[Any] = set()
            for u, v, k, d in all_edges:
                if not d.get("_drop", False):
                    continue
                if is_multi:
                    drop_tagged.add((u, v, k))
                    if not G.is_directed():
                        drop_tagged.add((v, u, k))
                else:
                    drop_tagged.add((u, v))
                    if not G.is_directed():
                        drop_tagged.add((v, u))
            if is_multi:

                def _keep_m(u: Any, v: Any, k: Any) -> bool:
                    return (u, v, k) not in drop_tagged

                H = nx.subgraph_view(G, filter_edge=_keep_m)
            else:

                def _keep_s(u: Any, v: Any) -> bool:
                    return (u, v) not in drop_tagged

                H = nx.subgraph_view(G, filter_edge=_keep_s)
        else:
            drop_n = max(1, len(all_edges) // 4)
            dropped_keys: set[Any] = set()
            for u, v, k, _ in rng.sample(
                all_edges, k=min(drop_n, max(1, len(all_edges) - 1))
            ):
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

    # Remove internal helper tag from parent edges (before freezing) so it does not
    # pollute edge dicts inspected by contraction/conversion checks.
    for _, _, _, d in all_edges:
        d.pop("_drop", None)

    if frozen:
        H = nx.freeze(H)
    return H


def generate_hardened_matrix_iso_cases(
    seed: int = 42,
    n_cases: int = 100,
) -> list[GraphCase]:
    """Generate ``n_cases`` deterministic brutal test cases for Suite #10 (``n <= 6``)."""
    rng = random.Random(seed + 100_000)
    cases: list[GraphCase] = []

    # 18 curated presets pinning every regime, view mode, graph class, node kind,
    # and structural corner case.
    # (gtype, topo, nkind, regime, n, view_mode, frozen)
    curated: list[tuple[str, str, str, str, int, str, bool]] = [
        ("Graph", "empty", "int", "unweighted_none_decoy", 0, "none", False),
        ("DiGraph", "singleton", "opaque", "pos_int", 1, "none", False),
        ("MultiGraph", "singleton_loop", "mixed", "narrow_numpy_u8", 1, "none", True),
        ("Graph", "dense_er", "mixed", "unweighted_none_decoy", 6, "none", False),
        ("Graph", "tree", "opaque", "pos_int", 6, "none", False),
        ("MultiGraph", "threshold", "str", "zero_and_pos", 5, "subgraph_view", False),
        ("MultiDiGraph", "dag", "opaque", "neg_and_pos", 6, "edge_subgraph", False),
        ("MultiGraph", "parallel", "mixed", "parallel_cancelling", 5, "none", False),
        (
            "MultiGraph",
            "combo_brutal",
            "int",
            "inf_nan_extreme",
            5,
            "edge_subgraph",
            False,
        ),
        ("Graph", "dense_er", "int", "extreme_1e308", 5, "none", False),
        ("DiGraph", "dense_er", "opaque", "decimal_only", 4, "none", False),
        (
            "MultiGraph",
            "combo_brutal",
            "mixed",
            "decimal_float_mix",
            6,
            "restricted_view",
            True,
        ),
        ("MultiDiGraph", "parallel", "str", "fraction", 4, "none", False),
        ("MultiGraph", "parallel", "opaque", "narrow_numpy_u8", 5, "none", False),
        (
            "MultiGraph",
            "parallel",
            "mixed",
            "narrow_numpy_i8",
            5,
            "subgraph_view",
            False,
        ),
        ("MultiDiGraph", "dense_er", "str", "narrow_numpy_f16", 4, "none", False),
        ("Graph", "dense_er", "int", "narrow_numpy_f32", 5, "none", False),
        ("MultiGraph", "parallel", "opaque", "extreme_1e308", 4, "none", False),
    ]

    # Overweight MultiGraph / MultiDiGraph to ~65% (13 / 20).
    weighted_gtypes = (
        ("Graph",) * 3 + ("DiGraph",) * 4 + ("MultiGraph",) * 6 + ("MultiDiGraph",) * 7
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
        "threshold",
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
    )
    view_modes = ("none", "none", "edge_subgraph", "restricted_view", "subgraph_view")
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
            frozen = rng.random() < 0.10

            if topo == "dag" and gtype in ("Graph", "MultiGraph"):
                gtype = "DiGraph" if gtype == "Graph" else "MultiDiGraph"
            if regime == "parallel_cancelling" and gtype in ("Graph", "DiGraph"):
                gtype = "MultiGraph" if gtype == "Graph" else "MultiDiGraph"
            if topo == "parallel" and gtype in ("Graph", "DiGraph"):
                gtype = "MultiGraph" if gtype == "Graph" else "MultiDiGraph"
            if topo == "tree":
                # Keep trees intact (don't disconnect via edge/node dropping views).
                view_mode = "none"

            if topo == "empty":
                n = 0
                view_mode = "none"
            elif topo in ("singleton", "singleton_loop"):
                n = 1
                view_mode = "none"
            elif topo == "two_node_edge":
                n = 2
            elif topo == "combo_brutal":
                n = rng.randint(4, 6)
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
        # Attach categorical node label "lbl" (2-3 distinct values) to every node.
        k_lbl = rng.choice((2, 3))
        for i_n, u in enumerate(G_raw.nodes()):
            G_raw.nodes[u]["lbl"] = label_palette[i_n % k_lbl]

        w_arg, exact = _assign_weights(G_raw, regime, rng, case_index=idx)
        G_final = _apply_view_mode(G_raw, view_mode, frozen, rng, hints)

        meta = _inspect_graph_metadata(
            G_final,
            weight_regime=regime,
            weight_arg=w_arg,
            view_mode=view_mode,
            frozen=frozen,
            node_kind=nkind,
            topology=topo,
        )
        if "tree_root" in hints and hints["tree_root"] in G_final:
            meta["tree_root"] = hints["tree_root"]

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
                exact_weights=exact,
                extra=meta,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Group 1: Matrix Conversion (_check_convert_matrix)
# ---------------------------------------------------------------------------


def _canonical_edge_weight_map(
    G: nx.Graph,
) -> dict[Any, list[float]]:
    """Map canonical edge pair to sorted list of float weights (for parity checks)."""
    directed = G.is_directed()
    out: dict[Any, list[float]] = {}
    for u, v, _, d in _iter_edges(G):
        key: Any = (u, v) if directed else tuple(sorted((u, v), key=total_order_key))
        out.setdefault(key, []).append(_safe_float(d.get("weight", 1.0)))
    return out


def _edge_weight_maps_equal(
    m1: dict[Any, list[float]],
    m2: dict[Any, list[float]],
) -> str | None:
    if m1.keys() != m2.keys():
        return f"edge keys differ: {len(m1)} vs {len(m2)}"
    for k, v1 in m1.items():
        v2 = m2[k]
        if len(v1) != len(v2):
            return f"edge {k!r} multiplicity differs: {len(v1)} vs {len(v2)}"
        # Sort finite values and count NaNs separately.
        nan1 = sum(1 for x in v1 if math.isnan(x))
        nan2 = sum(1 for x in v2 if math.isnan(x))
        if nan1 != nan2:
            return f"edge {k!r} NaN count differs: {nan1} vs {nan2}"
        fin1 = sorted(x for x in v1 if not math.isnan(x))
        fin2 = sorted(x for x in v2 if not math.isnan(x))
        for a, b in zip(fin1, fin2):
            if not _num_close(a, b, rel_tol=1e-6, abs_tol=1e-9):
                return f"edge {k!r} weight differs: {a!r} vs {b!r}"
    return None


def _find_independent_subset(G: nx.Graph, nodelist: list[Any]) -> list[Any]:
    """Return a non-empty subset of nodes with zero induced edges (incl. self-loops)."""
    chosen: list[Any] = []
    chosen_set: set[Any] = set()
    for u in nodelist:
        if G.has_edge(u, u):
            continue
        if any(G.has_edge(u, c) or G.has_edge(c, u) for c in chosen_set):
            continue
        chosen.append(u)
        chosen_set.add(u)
    return chosen


def _check_convert_matrix(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_multi = G.is_multigraph()
    is_dir = G.is_directed()
    has_nan = bool(meta["has_nan"])
    has_nonfinite = bool(meta["has_nonfinite"])
    is_narrow = bool(meta["is_narrow_numpy"])
    cls = GRAPH_CLASSES[case.graph_type]
    rtol = 1e-6 if is_narrow else FLOAT_TOL
    atol = 1e-7 if is_narrow else FLOAT_ABS_TOL

    # 1. to_numpy_array vs pure-Python _ref_adj (weight=None + weight="weight").
    curated = case.case_index < 18
    w_opts: list[str | None] = []
    if w_key is not None or meta["has_none_decoy"]:
        w_opts.append("weight")
    if not w_opts or curated or meta["has_none_decoy"] or case.case_index % 3 == 0:
        w_opts.append(None)

    a_np_cache: dict[str | None, np.ndarray] = {}
    for w_opt in w_opts:
        ref = _ref_adj(G, nodes, w_opt, sum)
        got = nx.to_numpy_array(G, nodelist=nodes, weight=w_opt)
        a_np_cache[w_opt] = got
        err = _arrays_close_nan_aware(got, ref, rtol=rtol, atol=atol)
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, f"to_numpy_array[w={w_opt}]", "match _ref_adj", err
                )
            )
            return diffs

    # Multigraph min/max aggregation (skip when NaN present).
    if (
        is_multi
        and w_key is not None
        and not has_nan
        and (curated or case.case_index % 3 == 0)
    ):
        for agg_name, agg_fn in (("min", min), ("max", max)):
            ref_agg = _ref_adj(G, nodes, w_key, agg_fn)
            got_agg = nx.to_numpy_array(
                G, nodelist=nodes, weight=w_key, multigraph_weight=agg_fn
            )
            err = _arrays_close_nan_aware(got_agg, ref_agg, rtol=rtol, atol=atol)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"to_numpy_array[agg={agg_name}]",
                        "match _ref_adj",
                        err,
                    )
                )
                return diffs

    # Subset nodelist + zero-edge independent-set nodelist.
    if n >= 2 and (curated or case.case_index % 3 == 0):
        sub_nodes = nodes[: max(1, n // 2)]
        ref_sub = _ref_adj(G, sub_nodes, w_key, sum)
        got_sub = nx.to_numpy_array(G, nodelist=sub_nodes, weight=w_key)
        err = _arrays_close_nan_aware(got_sub, ref_sub, rtol=rtol, atol=atol)
        if err is not None:
            diffs.append(
                _make_discrepancy(case, "to_numpy_array[nodelist_subset]", "match", err)
            )
            return diffs

        indep = _find_independent_subset(G, nodes)
        if indep:
            ref_ind = np.zeros((len(indep), len(indep)), dtype=np.float64)
            got_ind = nx.to_numpy_array(G, nodelist=indep, weight=w_key)
            err = _arrays_close_nan_aware(got_ind, ref_ind, rtol=rtol, atol=atol)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case, "to_numpy_array[indep_zero_edges]", "all zeros", err
                    )
                )
                return diffs

    # nonedge=np.nan roundtrip on finite simple graphs.
    if (
        n >= 1
        and not is_multi
        and not has_nonfinite
        and (curated or case.case_index % 2 == 0)
    ):
        A_nan = nx.to_numpy_array(G, nodelist=nodes, weight=w_key, nonedge=np.nan)
        ref_nan = _ref_adj(G, nodes, w_key, sum, nonedge=float("nan"))
        err = _arrays_close_nan_aware(A_nan, ref_nan, rtol=rtol, atol=atol)
        if err is not None:
            diffs.append(
                _make_discrepancy(case, "to_numpy_array[nonedge=nan]", "match", err)
            )
            return diffs
        H_rt = nx.from_numpy_array(
            A_nan, create_using=cls, nodelist=nodes, nonedge=np.nan
        )
        if set(H_rt.nodes()) != set(nodes):
            diffs.append(
                _make_discrepancy(
                    case, "from_numpy_array[nonedge=nan]_nodes", set(nodes), set(H_rt)
                )
            )
            return diffs
        A_rt = nx.to_numpy_array(H_rt, nodelist=nodes, weight="weight", nonedge=np.nan)
        err = _arrays_close_nan_aware(A_rt, A_nan, rtol=rtol, atol=atol)
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, "from_numpy_array[nonedge=nan]_roundtrip", "exact", err
                )
            )
            return diffs

    # 2. Cross-format sparse parity across all 5 formats (n >= 1).
    if n == 0:
        disc = _expect_exc(
            case,
            "to_scipy_sparse_array[empty]",
            nx.NetworkXError,
            lambda: nx.to_scipy_sparse_array(G),
        )
        if disc is not None:
            diffs.append(disc)
        return diffs

    run_sparse_check = (
        curated
        or is_narrow
        or meta["has_decimal"]
        or meta["is_exact_numeric"]
        or meta["has_none_decoy"]
        or has_nonfinite
        or float(meta["max_abs_w"]) >= 1e100
        or case.case_index % 2 == 0
    )
    if not run_sparse_check:
        return diffs

    if (
        case.case_index in (2, 3, 6, 9, 10, 12, 13, 14, 15, 16)
        or case.case_index % 10 == 0
    ):
        formats: tuple[str, ...] = ("csr", "csc", "coo", "dok", "lil")
    elif curated or case.case_index % 3 == 0:
        extra_fmt = ("csc", "coo", "dok", "lil")[case.case_index % 4]
        formats = ("csr", extra_fmt)
    else:
        formats = ("csr",)
    sparse_w_opts: list[str | None] = (
        w_opts
        if (case.case_index < 18 or meta["has_none_decoy"] or case.case_index % 6 == 0)
        else [w_key]
    )
    for w_opt in sparse_w_opts:
        A_np = a_np_cache.get(w_opt)
        if A_np is None:
            A_np = nx.to_numpy_array(G, nodelist=nodes, weight=w_opt)
        sparse_by_fmt: dict[str, Any] = {}
        for fmt in formats:
            try:
                S = nx.to_scipy_sparse_array(
                    G, nodelist=nodes, weight=w_opt, format=fmt
                )
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"to_scipy_sparse_array[fmt={fmt},w={w_opt}]",
                        "sparse array matching to_numpy_array",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                return diffs
            sparse_by_fmt[fmt] = S
            S_dense = np.asarray(S.toarray(), dtype=np.float64)
            err = _arrays_close_nan_aware(S_dense, A_np, rtol=rtol, atol=atol)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"to_scipy_sparse_array_parity[fmt={fmt},w={w_opt}]",
                        "match to_numpy_array",
                        err,
                    )
                )
                return diffs

        # from_scipy_sparse_array parity across available formats in ("coo", "csr", "csc").
        ref_map: dict[Any, list[float]] | None = None
        for fmt in ("coo", "csr", "csc"):
            if fmt not in sparse_by_fmt:
                continue
            H_sp = nx.from_scipy_sparse_array(
                sparse_by_fmt[fmt], parallel_edges=False, create_using=cls
            )
            if set(H_sp.nodes()) != set(range(n)):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"from_scipy_sparse_array[fmt={fmt}]_nodes",
                        set(range(n)),
                        set(H_sp.nodes()),
                    )
                )
                return diffs
            cur_map = _canonical_edge_weight_map(H_sp)
            if ref_map is None:
                ref_map = cur_map
            else:
                err_m = _edge_weight_maps_equal(ref_map, cur_map)
                if err_m is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"from_scipy_sparse_array_parity[coo_vs_{fmt},w={w_opt}]",
                            "identical edge weights",
                            err_m,
                        )
                    )
                    return diffs

        # Positive integer matrix parallel_edges=True multiplicity reproduction.
        S_csr = sparse_by_fmt["csr"]
        if S_csr.dtype.kind in ("i", "u") and (curated or case.case_index % 3 == 0):
            S_arr = np.asarray(S_csr.toarray(), dtype=np.float64)
            if bool(
                np.all(np.isfinite(S_arr))
                and np.all(S_arr >= 0.0)
                and np.all(S_arr <= 10.0)
                and np.all(S_arr == np.floor(S_arr))
            ):
                m_cls = nx.MultiDiGraph if is_dir else nx.MultiGraph
                H_par = nx.from_scipy_sparse_array(
                    S_csr, parallel_edges=True, create_using=m_cls
                )
                A_par = nx.to_numpy_array(H_par, nodelist=list(range(n)), weight=None)
                err = _arrays_close_nan_aware(
                    A_par, S_arr, rtol=FLOAT_TOL, atol=FLOAT_ABS_TOL
                )
                if err is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"from_scipy_sparse_array[parallel_edges=True,w={w_opt}]",
                            "exact multiplicity match",
                            err,
                        )
                    )
                    return diffs

    # Explicit unsummed duplicate COO check on multigraphs with finite weights.
    if (
        is_multi
        and not has_nonfinite
        and G.number_of_edges() >= 2
        and (case.case_index < 18 or case.case_index % 3 == 0)
    ):
        idx_c = {u: i for i, u in enumerate(nodes)}
        rows_c: list[int] = []
        cols_c: list[int] = []
        data_c: list[float] = []
        for u, v, _, d in _iter_edges(G):
            iu, iv = idx_c[u], idx_c[v]
            wv = 1.0 if w_key is None else _safe_float(d.get(w_key, 1.0))
            rows_c.append(iu)
            cols_c.append(iv)
            data_c.append(wv)
            if not is_dir and iu != iv:
                rows_c.append(iv)
                cols_c.append(iu)
                data_c.append(wv)
        raw_coo = sp_sparse.coo_array(
            (np.array(data_c, dtype=np.float64), (rows_c, cols_c)), shape=(n, n)
        )
        h_raw_coo = nx.from_scipy_sparse_array(
            raw_coo, parallel_edges=False, create_using=cls
        )
        h_raw_csr = nx.from_scipy_sparse_array(
            raw_coo.tocsr(), parallel_edges=False, create_using=cls
        )
        err_raw = _edge_weight_maps_equal(
            _canonical_edge_weight_map(h_raw_coo),
            _canonical_edge_weight_map(h_raw_csr),
        )
        if err_raw is not None:
            diffs.append(
                _make_discrepancy(
                    case,
                    "from_scipy_sparse_array[unsummed_coo_vs_csr]",
                    "identical edge weights",
                    err_raw,
                )
            )
            return diffs

    return diffs


# ---------------------------------------------------------------------------
# Group 2: Linear Algebra (_check_linalg)
# ---------------------------------------------------------------------------


def _check_linalg_matrices(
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
    is_narrow = bool(meta["is_narrow_numpy"])
    max_abs_w = float(meta["max_abs_w"])
    well_bounded = max_abs_w < 1e100
    eig_base_tol = 1e-5 if is_narrow else 1e-8

    curated = case.case_index < 18
    if not (
        curated
        or is_narrow
        or meta["has_decimal"]
        or meta["is_exact_numeric"]
        or not well_bounded
        or meta["has_none_decoy"]
        or case.case_index % 2 == 0
    ):
        return diffs
    w_opts: list[str | None] = []
    if w_key is not None:
        w_opts.append(w_key)
    if (
        w_key is None
        or meta["has_none_decoy"]
        or (curated and case.case_index % 2 == 0)
    ):
        w_opts.append(None)

    for w_opt in w_opts:
        A_frac = _ref_adj_fraction(G, nodes, w_opt)
        row_sums_frac = [sum(A_frac[i], Fraction(0)) for i in range(n)]
        col_sums_frac = [
            sum((A_frac[i][j] for i in range(n)), Fraction(0)) for j in range(n)
        ]
        max_abs_a_frac = max(
            (abs(A_frac[i][j]) for i in range(n) for j in range(n)),
            default=Fraction(0),
        )
        all_nonneg_A = all(A_frac[i][j] >= 0 for i in range(n) for j in range(n))
        max_row_abs_frac = max(
            (sum((abs(A_frac[i][j]) for j in range(n)), Fraction(0)) for i in range(n)),
            default=Fraction(0),
        )
        row_sums_safe = max_row_abs_frac < Fraction(10**300)
        A_f64 = np.array(
            [
                [_fraction_to_float_saturated(A_frac[i][j]) for j in range(n)]
                for i in range(n)
            ],
            dtype=np.float64,
        )

        # 1. laplacian_matrix
        try:
            L_sp = nx.laplacian_matrix(G, nodelist=nodes, weight=w_opt)
        except Exception as exc:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"laplacian_matrix[w={w_opt}]",
                    "valid Laplacian matrix",
                    f"{type(exc).__name__}: {exc}",
                )
            )
            return diffs
        L = np.asarray(L_sp.toarray(), dtype=np.float64)
        L_ref_frac = [
            [
                (row_sums_frac[i] - A_frac[i][i]) if i == j else -A_frac[i][j]
                for j in range(n)
            ]
            for i in range(n)
        ]
        if row_sums_safe:
            L_ref = np.array(
                [[float(L_ref_frac[i][j]) for j in range(n)] for i in range(n)],
                dtype=np.float64,
            )
            norm_L = max(1.0, _safe_fro_norm(L_ref))
            tol_L = eig_base_tol * norm_L
            err = _arrays_close_nan_aware(L, L_ref, rtol=eig_base_tol, atol=tol_L)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case, f"laplacian_matrix_parity[w={w_opt}]", "match L_ref", err
                    )
                )
                return diffs
            max_rsum = float(np.max(np.abs(L.sum(axis=1))))
            if max_rsum > tol_L:
                diffs.append(
                    _make_discrepancy(
                        case, f"laplacian_row_sums[w={w_opt}]", 0.0, max_rsum
                    )
                )
                return diffs
            if not is_dir and all_nonneg_A:
                sym_err = float(np.max(np.abs(L - L.T)))
                if sym_err > tol_L:
                    diffs.append(
                        _make_discrepancy(
                            case, f"laplacian_symmetric[w={w_opt}]", 0.0, sym_err
                        )
                    )
                    return diffs
                min_eig = float(np.min(np.linalg.eigvalsh(L)))
                if min_eig < -tol_L:
                    diffs.append(
                        _make_discrepancy(
                            case, f"laplacian_psd[w={w_opt}]", ">= 0", min_eig
                        )
                    )
                    return diffs
        else:
            # Overflowing 1e308 row sums: off-diagonal must still equal -A[i, j].
            for i in range(n):
                for j in range(n):
                    if i != j:
                        ev = _fraction_to_float_saturated(-A_frac[i][j])
                        if not _num_close(L[i, j], ev, rel_tol=1e-7, abs_tol=1e-9):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"laplacian_1e308_offdiag[w={w_opt}]",
                                    ev,
                                    float(L[i, j]),
                                )
                            )
                            return diffs

        # 2. normalized_laplacian_matrix (skip when any degree < 0).
        all_a_fin = bool(np.all(np.isfinite(A_f64)))
        if all(d >= 0 for d in row_sums_frac) and (
            curated or is_narrow or not well_bounded or case.case_index % 3 == 0
        ):
            try:
                NL_sp = nx.normalized_laplacian_matrix(G, nodelist=nodes, weight=w_opt)
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"normalized_laplacian_matrix[w={w_opt}]",
                        "valid normalized Laplacian",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                return diffs
            if all_a_fin:
                NL = np.asarray(NL_sp.toarray(), dtype=np.float64)
                # Scale A_frac by max_abs_a_frac so exact N_ref is finite even for 1e308.
                if max_abs_a_frac > 0:
                    A_s = np.array(
                        [
                            [float(A_frac[i][j] / max_abs_a_frac) for j in range(n)]
                            for i in range(n)
                        ],
                        dtype=np.float64,
                    )
                else:
                    A_s = np.zeros((n, n), dtype=np.float64)
                d_s = [
                    float(row_sums_frac[i] / max_abs_a_frac)
                    if max_abs_a_frac > 0
                    else 0.0
                    for i in range(n)
                ]
                inv_sqrt = np.array(
                    [
                        1.0 / math.sqrt(d_s[i]) if row_sums_frac[i] > 0 else 0.0
                        for i in range(n)
                    ],
                    dtype=np.float64,
                )
                NL_ref = np.diag(
                    [1.0 if row_sums_frac[i] > 0 else 0.0 for i in range(n)]
                ) - (inv_sqrt[:, None] * A_s * inv_sqrt[None, :])
                tol_nl = 1e-5 if is_narrow else 1e-8
                err = _arrays_close_nan_aware(NL, NL_ref, rtol=tol_nl, atol=tol_nl)
                if err is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"normalized_laplacian_parity[w={w_opt}]",
                            "match I_nz - D^-1/2 A D^-1/2",
                            err,
                        )
                    )
                    return diffs
                if not is_dir and all_nonneg_A:
                    sym_err = float(np.max(np.abs(NL - NL.T)))
                    if sym_err > tol_nl:
                        diffs.append(
                            _make_discrepancy(
                                case, f"norm_laplacian_sym[w={w_opt}]", 0.0, sym_err
                            )
                        )
                        return diffs
                    eigs_nl = np.linalg.eigvalsh(NL)
                    if (
                        float(np.min(eigs_nl)) < -tol_nl
                        or float(np.max(eigs_nl)) > 2.0 + tol_nl
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"norm_laplacian_spectrum[w={w_opt}]",
                                "[0, 2]",
                                (float(np.min(eigs_nl)), float(np.max(eigs_nl))),
                            )
                        )
                        return diffs

        # 3. directed_laplacian_matrix & directed_combinatorial_laplacian_matrix
        if (
            is_dir
            and not is_multi
            and all_nonneg_A
            and (curated or not well_bounded or case.case_index % 3 == 0)
        ):
            for dl_name, dl_fn, check_zero_sums in (
                ("directed_laplacian_matrix", nx.directed_laplacian_matrix, False),
                (
                    "directed_combinatorial_laplacian_matrix",
                    nx.directed_combinatorial_laplacian_matrix,
                    True,
                ),
            ):
                try:
                    DL = np.asarray(
                        dl_fn(
                            G,
                            nodelist=nodes,
                            weight=w_opt,
                            walk_type="pagerank",
                        ),
                        dtype=np.float64,
                    )
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{dl_name}[w={w_opt}]",
                            "finite symmetric matrix",
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                    return diffs
                if not bool(np.all(np.isfinite(DL))):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{dl_name}_finite[w={w_opt}]", "all finite", DL
                        )
                    )
                    return diffs
                norm_dl = max(1.0, _safe_fro_norm(DL))
                tol_dl = 1e-6 * norm_dl
                sym_err = float(np.max(np.abs(DL - DL.T)))
                if sym_err > tol_dl:
                    diffs.append(
                        _make_discrepancy(
                            case, f"{dl_name}_sym[w={w_opt}]", 0.0, sym_err
                        )
                    )
                    return diffs
                if check_zero_sums:
                    rs_err = float(np.max(np.abs(DL.sum(axis=1))))
                    cs_err = float(np.max(np.abs(DL.sum(axis=0))))
                    if rs_err > tol_dl or cs_err > tol_dl:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{dl_name}_zero_sums[w={w_opt}]",
                                0.0,
                                (rs_err, cs_err),
                            )
                        )
                        return diffs

        # 5. modularity_matrix / directed_modularity_matrix (simple graphs).
        if not is_multi and (curated or not well_bounded or case.case_index % 3 == 0):
            mod_fn = nx.directed_modularity_matrix if is_dir else nx.modularity_matrix
            mod_name = "directed_modularity_matrix" if is_dir else "modularity_matrix"
            try:
                B = np.asarray(
                    mod_fn(G, nodelist=nodes, weight=w_opt), dtype=np.float64
                )
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{mod_name}[w={w_opt}]",
                        "valid modularity matrix",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                return diffs
            total_m = sum(col_sums_frac, Fraction(0))
            if total_m == 0:
                B_ref_frac = A_frac
            else:
                B_ref_frac = [
                    [
                        A_frac[i][j] - (row_sums_frac[i] * col_sums_frac[j]) / total_m
                        for j in range(n)
                    ]
                    for i in range(n)
                ]
            B_ref = np.array(
                [
                    [_fraction_to_float_saturated(B_ref_frac[i][j]) for j in range(n)]
                    for i in range(n)
                ],
                dtype=np.float64,
            )
            all_b_fin = bool(np.all(np.isfinite(B_ref)))
            norm_B = max(1.0, _safe_fro_norm(B_ref)) if all_b_fin else 1.0
            tol_B = eig_base_tol * norm_B
            err = _arrays_close_nan_aware(B, B_ref, rtol=eig_base_tol, atol=tol_B)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case, f"{mod_name}_parity[w={w_opt}]", "match B_ref", err
                    )
                )
                return diffs
            if all_b_fin and total_m != 0 and float(np.max(np.abs(B_ref))) < 1e300:
                r_err = float(np.max(np.abs(B.sum(axis=1))))
                c_err = float(np.max(np.abs(B.sum(axis=0))))
                if r_err > tol_B or c_err > tol_B:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{mod_name}_zero_sums[w={w_opt}]",
                            0.0,
                            (r_err, c_err),
                        )
                    )
                    return diffs

        # 6. bethe_hessian_matrix (simple undirected Graph, always reads "weight").
        if (
            not is_dir
            and not is_multi
            and w_opt == w_opts[0]
            and (curated or not well_bounded or case.case_index % 3 == 0)
        ):
            try:
                BH_1 = np.asarray(
                    nx.bethe_hessian_matrix(G, r=1.0, nodelist=nodes).toarray(),
                    dtype=np.float64,
                )
                L_w = np.asarray(
                    nx.laplacian_matrix(G, nodelist=nodes, weight="weight").toarray(),
                    dtype=np.float64,
                )
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        "bethe_hessian_matrix[r=1]",
                        "equals laplacian_matrix",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                return diffs
            tol_bh = 1e-7 * (
                max(1.0, _safe_fro_norm(L_w)) if bool(np.all(np.isfinite(L_w))) else 1.0
            )
            err = _arrays_close_nan_aware(BH_1, L_w, rtol=1e-7, atol=tol_bh)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case, "bethe_hessian_r1_vs_laplacian", "exact equality", err
                    )
                )
                return diffs
            if well_bounded:
                try:
                    BH_def = np.asarray(
                        nx.bethe_hessian_matrix(G, nodelist=nodes).toarray(),
                        dtype=np.float64,
                    )
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "bethe_hessian_matrix[default_r]",
                            "no crash/warning",
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                    return diffs
                if not bool(np.all(np.isfinite(BH_def))):
                    diffs.append(
                        _make_discrepancy(
                            case, "bethe_hessian_default_finite", "all finite", BH_def
                        )
                    )
                    return diffs
                norm_bh = max(1.0, _safe_fro_norm(BH_def))
                sym_err = float(np.max(np.abs(BH_def - BH_def.T)))
                if sym_err > 1e-7 * norm_bh:
                    diffs.append(
                        _make_discrepancy(
                            case, "bethe_hessian_default_sym", 0.0, sym_err
                        )
                    )
                    return diffs

        # 8. adjacency_spectrum (trace & Schur inequality; skip 1e308 LAPACK overflow).
        if well_bounded and (curated or is_narrow or case.case_index % 3 == 0):
            try:
                eigs = nx.adjacency_spectrum(G, weight=w_opt)
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"adjacency_spectrum[w={w_opt}]",
                        "finite eigenvalues",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                return diffs
            if len(eigs) != n or not bool(np.all(np.isfinite(eigs))):
                diffs.append(
                    _make_discrepancy(
                        case, f"adjacency_spectrum_finite[w={w_opt}]", n, eigs
                    )
                )
                return diffs
            norm_A = _safe_fro_norm(A_f64)
            spec_tol = eig_base_tol * max(1.0, norm_A)
            tr_ref = float(np.trace(A_f64))
            eig_sum_r = float(np.sum(eigs).real)
            eig_sum_i = float(np.sum(eigs).imag)
            if abs(eig_sum_r - tr_ref) > spec_tol or abs(eig_sum_i) > spec_tol:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"adjacency_spectrum_trace[w={w_opt}]",
                        tr_ref,
                        complex(eig_sum_r, eig_sum_i),
                    )
                )
                return diffs
            schur_lhs = float(np.sum(np.abs(eigs) ** 2))
            schur_rhs = norm_A * norm_A
            schur_tol = spec_tol * max(1.0, norm_A)
            if schur_lhs > schur_rhs + schur_tol:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"adjacency_spectrum_schur[w={w_opt}]",
                        f"<= {schur_rhs}",
                        schur_lhs,
                    )
                )
                return diffs
            if not is_dir:
                if abs(schur_lhs - schur_rhs) > schur_tol:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"adjacency_spectrum_sym_fro[w={w_opt}]",
                            schur_rhs,
                            schur_lhs,
                        )
                    )
                    return diffs

    return diffs


def _check_linalg_magnetic(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    if not G.is_directed() or G.is_multigraph():
        return diffs
    if float(meta["max_abs_w"]) >= 1e100:
        return diffs
    eig_base_tol = 1e-5 if meta["is_narrow_numpy"] else 1e-8
    A_f64 = _ref_adj(G, nodes, w_key, sum)
    if not bool(np.all(A_f64 >= 0.0)):
        return diffs
    try:
        ML_q = nx.magnetic_laplacian_matrix(
            G, nodelist=nodes, q=0.25, weight=w_key
        ).toarray()
        ML_0 = nx.magnetic_laplacian_matrix(
            G, nodelist=nodes, q=0.0, weight=w_key
        ).toarray()
    except Exception as exc:
        diffs.append(
            _make_discrepancy(
                case,
                f"magnetic_laplacian_matrix[w={w_key}]",
                "Hermitian complex matrix",
                f"{type(exc).__name__}: {exc}",
            )
        )
        return diffs
    norm_m = max(1.0, _safe_fro_norm(ML_q))
    herm_err = float(np.max(np.abs(ML_q - ML_q.conj().T)))
    if herm_err > eig_base_tol * norm_m:
        diffs.append(
            _make_discrepancy(
                case, f"magnetic_laplacian_hermitian[w={w_key}]", 0.0, herm_err
            )
        )
        return diffs
    A_ns = A_f64.copy()
    np.fill_diagonal(A_ns, 0.0)
    A_sym = 0.5 * (A_ns + A_ns.T)
    L_sym = np.diag(A_sym.sum(axis=1)) - A_sym
    q0_err = float(np.max(np.abs(ML_0 - L_sym)))
    if q0_err > eig_base_tol * max(1.0, _safe_fro_norm(L_sym)):
        diffs.append(
            _make_discrepancy(
                case, f"magnetic_laplacian_q0[w={w_key}]", "D_s - A_s", q0_err
            )
        )
    return diffs


def _check_linalg_attr_matrix(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    well_bounded = float(meta["max_abs_w"]) < 1e100
    lbl_order = sorted({G.nodes[u]["lbl"] for u in nodes})
    if case.case_index < 18:
        attr_configs: list[tuple[str | None, str | None, bool, Any, list[Any]]] = [
            (None, None, False, None, nodes),
            (None, None, True, int, nodes),
            (None, "lbl", True, None, lbl_order),
        ]
        if w_key is not None and well_bounded:
            attr_configs.append(("weight", None, False, None, nodes))
            attr_configs.append(("weight", "lbl", True, None, lbl_order))
    else:
        attr_configs = []
        if case.case_index % 3 == 0:
            attr_configs.append((None, None, True, int, nodes))
        elif case.case_index % 3 == 1:
            attr_configs.append((None, "lbl", True, None, lbl_order))
        if w_key is not None and well_bounded:
            if (
                meta["is_narrow_numpy"]
                or meta["has_decimal"]
                or case.case_index % 2 == 0
            ):
                if case.case_index % 2 == 0:
                    attr_configs.append(("weight", None, False, None, nodes))
                else:
                    attr_configs.append(("weight", "lbl", True, None, lbl_order))

    for e_attr, n_attr, norm_flag, dt, rc_ord in attr_configs:
        tag = f"attr_matrix[e={e_attr},n={n_attr},norm={norm_flag},dt={dt}]"
        try:
            M_dense = np.asarray(
                nx.attr_matrix(
                    G,
                    edge_attr=e_attr,
                    node_attr=n_attr,
                    normalized=norm_flag,
                    rc_order=rc_ord,
                    dtype=dt,
                ),
                dtype=np.float64,
            )
            M_sparse = np.asarray(
                nx.attr_sparse_matrix(
                    G,
                    edge_attr=e_attr,
                    node_attr=n_attr,
                    normalized=norm_flag,
                    rc_order=rc_ord,
                    dtype=dt,
                ).toarray(),
                dtype=np.float64,
            )
        except Exception as exc:
            diffs.append(
                _make_discrepancy(
                    case,
                    tag,
                    "dense == sparse without crash/warning",
                    f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        tol_am = 1e-6 * max(1.0, _safe_fro_norm(M_dense))
        err = _arrays_close_nan_aware(M_dense, M_sparse, rtol=1e-6, atol=tol_am)
        if err is not None:
            diffs.append(
                _make_discrepancy(case, f"{tag}_parity", "dense == sparse", err)
            )
            continue
        if n_attr is None and not norm_flag:
            ref_am = _ref_adj(G, nodes, e_attr, sum)
            err = _arrays_close_nan_aware(M_dense, ref_am, rtol=1e-6, atol=tol_am)
            if err is not None:
                diffs.append(
                    _make_discrepancy(case, f"{tag}_vs_ref", "match _ref_adj", err)
                )
                continue
        if norm_flag:
            # Verify every row whose unnormalized sum != 0 sums to 1.0.
            norm_rsums = M_dense.sum(axis=1)
            if meta["has_negative"] and e_attr is not None:
                M_raw = np.asarray(
                    nx.attr_matrix(
                        G,
                        edge_attr=e_attr,
                        node_attr=n_attr,
                        normalized=False,
                        rc_order=rc_ord,
                    ),
                    dtype=np.float64,
                )
                raw_rsums = M_raw.sum(axis=1)
                nonzero_rows = [
                    r_idx
                    for r_idx in range(len(rc_ord))
                    if abs(float(raw_rsums[r_idx])) > 1e-12
                ]
            else:
                nonzero_rows = [
                    r_idx
                    for r_idx in range(len(rc_ord))
                    if bool(np.any(np.abs(M_dense[r_idx]) > 1e-12))
                ]
            for r_idx in nonzero_rows:
                if not math.isclose(
                    float(norm_rsums[r_idx]), 1.0, rel_tol=1e-6, abs_tol=1e-6
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{tag}_row_sum[{r_idx}]",
                            1.0,
                            float(norm_rsums[r_idx]),
                        )
                    )
                    break
    return diffs


def _check_linalg_algebraic_connectivity(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    if G.is_directed() or float(meta["max_abs_w"]) >= 1e100:
        return diffs
    if case.case_index >= 18 and case.case_index % 6 != 0:
        return diffs
    if True:
        # Build exact preprocessed absolute-weight Laplacian matching _preprocess_graph.
        idx_map = {u: i for i, u in enumerate(nodes)}
        A_abs = np.zeros((n, n), dtype=np.float64)
        H_abs = nx.Graph()
        H_abs.add_nodes_from(range(n))
        for u, v, _, d in _iter_edges(G):
            if u == v:
                continue
            iu, iv = idx_map[u], idx_map[v]
            w_val = 1.0 if w_key is None else abs(_safe_float(d.get(w_key, 1.0)))
            if w_val != 0.0:
                A_abs[iu, iv] += w_val
                A_abs[iv, iu] += w_val
        for i in range(n):
            for j in range(i + 1, n):
                if A_abs[i, j] > 0.0:
                    H_abs.add_edge(i, j)
        L_abs = np.diag(A_abs.sum(axis=1)) - A_abs

        if n < 2:
            disc = _expect_exc(
                case,
                "algebraic_connectivity[n<2]",
                nx.NetworkXError,
                lambda: nx.algebraic_connectivity(G, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
            disc = _expect_exc(
                case,
                "fiedler_vector[n<2]",
                nx.NetworkXError,
                lambda: nx.fiedler_vector(G, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
            ord_1 = nx.spectral_ordering(G, weight=w_key)
            if list(ord_1) != nodes:
                diffs.append(
                    _make_discrepancy(case, "spectral_ordering[n=1]", nodes, ord_1)
                )
                return diffs
        elif not nx.is_connected(H_abs):
            ac_disc = nx.algebraic_connectivity(G, weight=w_key)
            if ac_disc != 0.0:
                diffs.append(
                    _make_discrepancy(
                        case, "algebraic_connectivity[disconnected]", 0.0, ac_disc
                    )
                )
                return diffs
            disc = _expect_exc(
                case,
                "fiedler_vector[disconnected]",
                nx.NetworkXError,
                lambda: nx.fiedler_vector(G, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
            ord_d = nx.spectral_ordering(
                G,
                weight=w_key,
                method="tracemin_pcg" if case.case_index < 18 else "tracemin_lu",
                seed=case.seed + case.case_index,
            )
            if len(ord_d) != n or set(ord_d) != set(nodes):
                diffs.append(
                    _make_discrepancy(
                        case, "spectral_ordering[disconnected]", set(nodes), ord_d
                    )
                )
                return diffs
        else:
            eigs_abs = np.linalg.eigvalsh(L_abs)
            lam2_ref = float(eigs_abs[1])
            norm2_L = max(1.0, float(eigs_abs[-1]))
            all_methods = (
                ("tracemin_pcg", "tracemin_lu", "lanczos", "lobpcg")
                if n >= 3
                else ("tracemin_pcg", "tracemin_lu", "lanczos")
            )
            fast_methods = (
                ("tracemin_lu", "lanczos", "lobpcg")
                if n >= 3
                else ("tracemin_lu", "lanczos")
            )
            if case.case_index in (3, 4):
                methods_to_run: tuple[str, ...] = all_methods
            elif case.case_index in (5, 7):
                methods_to_run = fast_methods
            elif (
                case.case_index % 24 == 0
                and not meta["is_narrow_numpy"]
                and float(meta["max_abs_w"]) <= 20.0
            ):
                methods_to_run = ("tracemin_pcg",)
            else:
                methods_to_run = (fast_methods[case.case_index % len(fast_methods)],)
            for meth in methods_to_run:
                ac = nx.algebraic_connectivity(
                    G,
                    weight=w_key,
                    method=meth,
                    seed=case.seed + case.case_index,
                )
                if not math.isclose(ac, lam2_ref, rel_tol=1e-5, abs_tol=1e-5 * norm2_L):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"algebraic_connectivity[method={meth}]",
                            lam2_ref,
                            ac,
                        )
                    )
                    return diffs

            fv_method = (
                "tracemin_pcg"
                if case.case_index == 3
                else fast_methods[case.case_index % len(fast_methods)]
            )
            fv = np.asarray(
                nx.fiedler_vector(
                    G,
                    weight=w_key,
                    method=fv_method,
                    seed=case.seed + case.case_index,
                ),
                dtype=np.float64,
            )
            fv_norm = float(np.linalg.norm(fv, 2))
            if len(fv) != n or not bool(np.all(np.isfinite(fv))):
                diffs.append(_make_discrepancy(case, "fiedler_vector_finite", n, fv))
                return diffs
            if n >= 3 and abs(fv_norm - 1.0) > 1e-5:
                diffs.append(
                    _make_discrepancy(case, "fiedler_vector_unit_norm", 1.0, fv_norm)
                )
                return diffs
            ortho_err = abs(float(np.sum(fv))) / max(1.0, fv_norm * math.sqrt(n))
            if ortho_err > 1e-5:
                diffs.append(
                    _make_discrepancy(case, "fiedler_vector_ortho_1", 0.0, ortho_err)
                )
                return diffs
            resid = float(np.linalg.norm(L_abs @ fv - lam2_ref * fv, 2)) / (
                max(1e-12, fv_norm) * norm2_L
            )
            if resid > 1e-4:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"fiedler_vector_residual[method={fv_method}]",
                        "<= 1e-4",
                        resid,
                    )
                )
                return diffs

            if case.case_index < 18 or case.case_index % 6 == 0:
                sp_method = "tracemin_lu"
                ord_c = nx.spectral_ordering(
                    G, weight=w_key, method=sp_method, seed=case.seed + case.case_index
                )
                if len(ord_c) != n or set(ord_c) != set(nodes):
                    diffs.append(
                        _make_discrepancy(case, "spectral_ordering", set(nodes), ord_c)
                    )
                    return diffs

                bis_a, bis_b = nx.spectral_bisection(
                    G, weight=w_key, method=sp_method, seed=case.seed + case.case_index
                )
                if (
                    (bis_a & bis_b)
                    or (bis_a | bis_b) != set(nodes)
                    or not bis_a
                    or not bis_b
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "spectral_bisection",
                            "non-empty 2-partition of V",
                            (bis_a, bis_b),
                        )
                    )
                    return diffs

    return diffs


def _check_linalg(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    if len(nodes) == 0 or meta["has_nonfinite"]:
        return []
    diffs: list[OracleDiscrepancy] = []
    diffs.extend(_check_linalg_matrices(case, G, nodes, w_key, meta))
    diffs.extend(_check_linalg_magnetic(case, G, nodes, w_key, meta))
    diffs.extend(_check_linalg_attr_matrix(case, G, nodes, w_key, meta))
    diffs.extend(_check_linalg_algebraic_connectivity(case, G, nodes, w_key, meta))
    return diffs


# ---------------------------------------------------------------------------
# Group 3: Isomorphism (_check_isomorphism)
# ---------------------------------------------------------------------------


def _vf2_matcher(
    FG: nx.Graph,
    SG: nx.Graph,
    *,
    node_label: str | None,
) -> Any:
    nm = None if node_label is None else iso.categorical_node_match(node_label, None)
    if FG.is_directed():
        if FG.is_multigraph():
            return iso.MultiDiGraphMatcher(FG, SG, node_match=nm)
        return iso.DiGraphMatcher(FG, SG, node_match=nm)
    if FG.is_multigraph():
        return iso.MultiGraphMatcher(FG, SG, node_match=nm)
    return iso.GraphMatcher(FG, SG, node_match=nm)


def _relabel_copy(
    G: nx.Graph,
    cls: type[nx.Graph],
    rng: random.Random,
    *,
    tag: str,
    subset_nodes: list[Any] | None = None,
    drop_edges: int = 0,
) -> tuple[nx.Graph, dict[Any, Any]]:
    """Build a relabeled fresh concrete graph copy of ``G`` (or an induced/edge-dropped subgraph)."""
    src_nodes = list(G.nodes()) if subset_nodes is None else list(subset_nodes)
    src_set = set(src_nodes)
    perm = list(src_nodes)
    rng.shuffle(perm)
    relabel = {u: (tag, i) for i, u in enumerate(perm)}
    H: nx.Graph = cls()
    for u in perm:
        H.add_node(relabel[u], lbl=G.nodes[u].get("lbl"))
    raw_edges = [
        (u, v) for u, v, _, _ in _iter_edges(G) if u in src_set and v in src_set
    ]
    if drop_edges > 0 and raw_edges:
        k_drop = min(drop_edges, len(raw_edges))
        drop_idx = set(rng.sample(range(len(raw_edges)), k=k_drop))
        raw_edges = [e for i, e in enumerate(raw_edges) if i not in drop_idx]
    for u, v in raw_edges:
        H.add_edge(relabel[u], relabel[v])
    return H, relabel


def _validate_morphism(
    FG: nx.Graph,
    SG: nx.Graph,
    mapping: dict[Any, Any],
    mode: str,
    node_label: str | None,
) -> str | None:
    """Validate bijection/injection, label equality, and edge multiplicity constraints."""
    dom = set(mapping.keys())
    cod = set(mapping.values())
    if mode == "ISO":
        if dom != set(FG.nodes()) or cod != set(SG.nodes()) or len(mapping) != len(SG):
            return f"ISO bijection failed: len={len(mapping)}, |FG|={len(FG)}, |SG|={len(SG)}"
    else:
        if (
            not dom <= set(FG.nodes())
            or cod != set(SG.nodes())
            or len(mapping) != len(SG)
        ):
            return f"{mode} injection failed: len={len(mapping)}, |SG|={len(SG)}"

    if node_label is not None:
        for u_fg, u_sg in mapping.items():
            if FG.nodes[u_fg].get(node_label) != SG.nodes[u_sg].get(node_label):
                return f"label mismatch at {u_fg!r}->{u_sg!r}"

    mapped_fg = list(mapping.keys())
    directed = FG.is_directed()
    for i, u in enumerate(mapped_fg):
        mu = mapping[u]
        j_start = 0 if directed else i
        for j in range(j_start, len(mapped_fg)):
            v = mapped_fg[j]
            mv = mapping[v]
            c_fg = FG.number_of_edges(u, v)
            c_sg = SG.number_of_edges(mu, mv)
            if mode == "MONO":
                if c_fg < c_sg:
                    return (
                        f"MONO multiplicity violated on ({u!r},{v!r}): {c_fg} < {c_sg}"
                    )
            else:
                if c_fg != c_sg:
                    return f"{mode} multiplicity violated on ({u!r},{v!r}): {c_fg} != {c_sg}"
    return None


def _validate_tree_mapping(
    t1: nx.Graph,
    t2: nx.Graph,
    pairs: list[tuple[Any, Any]],
    *,
    root_pair: tuple[Any, Any] | None = None,
) -> str | None:
    if len(pairs) != len(t1):
        return f"mapping length {len(pairs)} != {len(t1)}"
    m = dict(pairs)
    if len(m) != len(t1) or set(m.keys()) != set(t1) or set(m.values()) != set(t2):
        return "mapping is not a bijection"
    if root_pair is not None and m.get(root_pair[0]) != root_pair[1]:
        return f"root mismatch: got {m.get(root_pair[0])!r}, expected {root_pair[1]!r}"
    return _validate_morphism(t1, t2, m, "ISO", None)


def _check_isomorphism(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    meta: dict[str, Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    cls = GRAPH_CLASSES[case.graph_type]
    rng_iso = random.Random(case.seed * 1009 + case.case_index + 7)

    # 1. Empty-graph contract for vf2pp vs VF2 (vf2pp.py:460 returns False intentionally).
    if n == 0:
        G_empty2 = cls()
        if (
            nx.vf2pp_is_isomorphic(G, G_empty2) is not False
            or nx.vf2pp_subgraph_is_isomorphic(G, G_empty2) is not False
            or nx.vf2pp_is_monomorphic(G, G_empty2) is not False
        ):
            diffs.append(
                _make_discrepancy(
                    case, "vf2pp_empty_contract", False, "returned True on empty graph"
                )
            )
            return diffs
        if _vf2_matcher(G, G_empty2, node_label=None).is_isomorphic() is not True:
            diffs.append(_make_discrepancy(case, "vf2_empty_contract", True, False))
        return diffs

    # Build positive & negative test pairs (FG, SG, tag, modes).
    # Cases 0..8 cover all 4 graph classes, views, node kinds, and structural topologies;
    # cases 9..17 vary weight regimes (VF2++ ignores edge weights).
    test_pairs: list[tuple[nx.Graph, nx.Graph, str, tuple[str, ...]]] = []
    curated = case.case_index < 9
    run_vf2pp = curated or (case.case_index % 3 == 0)

    if run_vf2pp:
        # (a) Positive ISO copy.
        if curated or case.case_index % 12 == 0:
            G_iso, _ = _relabel_copy(G, cls, rng_iso, tag="iso")
            test_pairs.append((G, G_iso, "pos_iso", ("ISO",)))

        # (b) Positive induced subgraph (n >= 2).
        if n >= 2 and (curated or case.case_index % 12 == 3):
            sub_n = max(1, n - 1)
            G_ind, _ = _relabel_copy(
                G, cls, rng_iso, tag="ind", subset_nodes=nodes[:sub_n]
            )
            test_pairs.append((G, G_ind, "pos_ind", ("IND",)))

        # (c) Positive edge-dropped spanning subgraph (MONO).
        if G.number_of_edges() >= 1 and (curated or case.case_index % 12 == 6):
            G_mono, _ = _relabel_copy(
                G, cls, rng_iso, tag="mono", drop_edges=min(2, G.number_of_edges())
            )
            test_pairs.append(
                (G, G_mono, "pos_mono", ("IND", "MONO") if curated else ("MONO",))
            )

        # (d) Random small graph of same class (negative/perturbed).
        if curated or case.case_index % 12 == 9 or not test_pairs:
            hi_n2 = min(4, n)
            lo_n2 = min(hi_n2, max(1, n - 1))
            n2 = rng_iso.randint(lo_n2, hi_n2)
            G_rand: nx.Graph = cls()
            r_nodes = [("q", i) for i in range(n2)]
            for i, u in enumerate(r_nodes):
                G_rand.add_node(u, lbl=("A", "B", "C")[i % 2])
            for i in range(n2):
                j_start = 0 if G.is_directed() else i
                for j in range(j_start, n2):
                    if rng_iso.random() < 0.40:
                        reps = rng_iso.randint(1, 2) if G.is_multigraph() else 1
                        for _ in range(reps):
                            G_rand.add_edge(r_nodes[i], r_nodes[j])
            if curated:
                rand_modes: tuple[str, ...] = (
                    ("ISO", "IND", "MONO") if n2 == n else ("IND", "MONO")
                )
            elif n2 == n:
                rand_modes = (("ISO", "IND", "MONO")[case.case_index % 3],)
            else:
                rand_modes = (("IND", "MONO")[case.case_index % 2],)
            test_pairs.append((G, G_rand, "rand", rand_modes))

    lbl_opts: tuple[str | None, ...] = (
        (None, "lbl")
        if case.case_index < 5
        else ((None,) if case.case_index % 2 == 0 else ("lbl",))
    )
    run_all_maps = (curated and case.case_index % 2 == 0 and n <= 4) or (
        case.case_index % 6 == 0 and n <= 4
    )
    check_bool_api = case.case_index < 6 or (case.case_index % 8 == 0)

    for FG, SG, pair_tag, modes in test_pairs:
        for lbl_opt in lbl_opts:
            matcher = _vf2_matcher(FG, SG, node_label=lbl_opt)
            for mode in modes:
                if mode == "ISO":
                    exp_b = bool(matcher.is_isomorphic())
                    single_m = nx.vf2pp_isomorphism(FG, SG, node_label=lbl_opt)
                    got_b = (
                        nx.vf2pp_is_isomorphic(FG, SG, node_label=lbl_opt)
                        if check_bool_api
                        else (single_m is not None)
                    )
                elif mode == "IND":
                    exp_b = bool(matcher.subgraph_is_isomorphic())
                    single_m = nx.vf2pp_subgraph_isomorphism(FG, SG, node_label=lbl_opt)
                    got_b = (
                        nx.vf2pp_subgraph_is_isomorphic(FG, SG, node_label=lbl_opt)
                        if check_bool_api
                        else (single_m is not None)
                    )
                else:
                    exp_b = bool(matcher.subgraph_is_monomorphic())
                    single_m = nx.vf2pp_monomorphism(FG, SG, node_label=lbl_opt)
                    got_b = (
                        nx.vf2pp_is_monomorphic(FG, SG, node_label=lbl_opt)
                        if check_bool_api
                        else (single_m is not None)
                    )

                if got_b != exp_b:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"vf2pp_vs_vf2[{pair_tag},{mode},lbl={lbl_opt}]",
                            exp_b,
                            got_b,
                        )
                    )
                    return diffs
                if (single_m is not None) != got_b:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"vf2pp_single_consistent[{pair_tag},{mode},lbl={lbl_opt}]",
                            got_b,
                            single_m,
                        )
                    )
                    return diffs
                if single_m is not None:
                    err = _validate_morphism(FG, SG, single_m, mode, lbl_opt)
                    if err is not None:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"vf2pp_single_valid[{pair_tag},{mode},lbl={lbl_opt}]",
                                "valid morphism",
                                err,
                            )
                        )
                        return diffs

                if run_all_maps:
                    if mode == "ISO":
                        gen_pp = nx.vf2pp_all_isomorphisms(FG, SG, node_label=lbl_opt)
                        gen_vf2 = matcher.isomorphisms_iter()
                    elif mode == "IND":
                        gen_pp = nx.vf2pp_all_subgraph_isomorphisms(
                            FG, SG, node_label=lbl_opt
                        )
                        gen_vf2 = matcher.subgraph_isomorphisms_iter()
                    else:
                        gen_pp = nx.vf2pp_all_monomorphisms(FG, SG, node_label=lbl_opt)
                        gen_vf2 = matcher.subgraph_monomorphisms_iter()

                    if len(FG) <= 4 and len(SG) <= 4:
                        set_pp = {frozenset(m.items()) for m in gen_pp}
                        set_vf2 = {frozenset(m.items()) for m in gen_vf2}
                        if set_pp != set_vf2:
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"vf2pp_all_parity[{pair_tag},{mode},lbl={lbl_opt}]",
                                    f"{len(set_vf2)} mappings",
                                    f"{len(set_pp)} mappings",
                                )
                            )
                            return diffs
                    else:
                        for m_item in itertools.islice(gen_pp, 25):
                            err = _validate_morphism(FG, SG, m_item, mode, lbl_opt)
                            if err is not None:
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"vf2pp_all_valid[{pair_tag},{mode},lbl={lbl_opt}]",
                                        "valid morphism",
                                        err,
                                    )
                                )
                                return diffs

    # 2. tree_isomorphism & rooted_tree_isomorphism
    if G.is_directed() or G.is_multigraph():
        disc = _expect_exc(
            case,
            "tree_isomorphism_not_impl",
            nx.NetworkXNotImplemented,
            lambda: iso.tree_isomorphism(G, G),
        )
        if disc is not None:
            diffs.append(disc)
            return diffs

    if nx.is_tree(G):
        if not G.is_directed() and not G.is_multigraph():
            T2, rmap = _relabel_copy(G, nx.Graph, rng_iso, tag="tree")
            pairs = iso.tree_isomorphism(G, T2)
            err = _validate_tree_mapping(G, T2, pairs)
            if err is not None:
                diffs.append(
                    _make_discrepancy(case, "tree_isomorphism[pos]", "bijection", err)
                )
                return diffs
            root1 = meta.get("tree_root", nodes[0])
            rpairs = iso.rooted_tree_isomorphism(G, root1, T2, rmap[root1])
            err = _validate_tree_mapping(G, T2, rpairs, root_pair=(root1, rmap[root1]))
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case, "rooted_tree_isomorphism[Graph_pos]", "bijection", err
                    )
                )
                return diffs

            if n >= 4:
                max_deg = max(d for _, d in G.degree())
                T_neg = nx.star_graph(n - 1) if max_deg <= 2 else nx.path_graph(n)
                if sorted(d for _, d in G.degree()) != sorted(
                    d for _, d in T_neg.degree()
                ):
                    neg_pairs = iso.tree_isomorphism(G, T_neg)
                    if neg_pairs != []:
                        diffs.append(
                            _make_discrepancy(
                                case, "tree_isomorphism[neg]", [], neg_pairs
                            )
                        )
                        return diffs

            # On curated tree case, also verify MultiGraph, DiGraph, and MultiDiGraph
            # out-arborescence rooted_tree_isomorphism + parallel-edge non-tree rejection.
            if case.case_index < 18 and n >= 3:
                for m_cls in (nx.MultiGraph, nx.DiGraph, nx.MultiDiGraph):
                    T_a: nx.Graph = m_cls()
                    T_a.add_nodes_from(G.nodes())
                    for u_e, v_e in nx.bfs_edges(G, root1):
                        T_a.add_edge(u_e, v_e)
                    T_b, rmap_b = _relabel_copy(T_a, m_cls, rng_iso, tag="rt")
                    rp = iso.rooted_tree_isomorphism(T_a, root1, T_b, rmap_b[root1])
                    err = _validate_tree_mapping(
                        T_a, T_b, rp, root_pair=(root1, rmap_b[root1])
                    )
                    if err is not None:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"rooted_tree_isomorphism[{m_cls.__name__}_pos]",
                                "bijection",
                                err,
                            )
                        )
                        return diffs
                    if m_cls in (nx.MultiGraph, nx.MultiDiGraph):
                        T_par = T_a.copy()
                        e0 = next(iter(T_a.edges()))
                        T_par.add_edge(e0[0], e0[1])
                        disc = _expect_exc(
                            case,
                            f"rooted_tree_isomorphism[{m_cls.__name__}_parallel_err]",
                            nx.NetworkXError,
                            partial(
                                iso.rooted_tree_isomorphism,
                                T_par,
                                root1,
                                T_par,
                                root1,
                            ),
                        )
                        if disc is not None:
                            diffs.append(disc)
                            return diffs
        elif isinstance(G, nx.DiGraph) and nx.is_arborescence(G):
            roots = [u for u, d in G.in_degree() if d == 0]
            if len(roots) == 1:
                r1 = roots[0]
                T2, rmap = _relabel_copy(G, cls, rng_iso, tag="arb")
                rp = iso.rooted_tree_isomorphism(G, r1, T2, rmap[r1])
                err = _validate_tree_mapping(G, T2, rp, root_pair=(r1, rmap[r1]))
                if err is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"rooted_tree_isomorphism[{case.graph_type}_pos]",
                            "bijection",
                            err,
                        )
                    )
                    return diffs
        elif not G.is_directed() and G.is_multigraph():
            r1 = meta.get("tree_root", nodes[0])
            T2, rmap = _relabel_copy(G, cls, rng_iso, tag="mtree")
            rp = iso.rooted_tree_isomorphism(G, r1, T2, rmap[r1])
            err = _validate_tree_mapping(G, T2, rp, root_pair=(r1, rmap[r1]))
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        "rooted_tree_isomorphism[MultiGraph_pos]",
                        "bijection",
                        err,
                    )
                )
                return diffs

    return diffs


# ---------------------------------------------------------------------------
# Group 4: Structure, D-Separation, Communities & Cycles
# ---------------------------------------------------------------------------


def _ref_lauritzen_d_separator(
    G: nx.DiGraph,
    X: set[Any],
    Y: set[Any],
    Z: set[Any],
) -> bool:
    """Independent Lauritzen ancestral-moral theorem oracle for d-separation."""
    # 1. Backward BFS over predecessors for ancestral set of X | Y | Z.
    anc: set[Any] = set(X | Y | Z)
    q: deque[Any] = deque(anc)
    while q:
        cur = q.popleft()
        for p in G.predecessors(cur):
            if p not in anc:
                anc.add(p)
                q.append(p)
    # 2. Build undirected moral graph on anc.
    adj: dict[Any, set[Any]] = {u: set() for u in anc}
    for v in anc:
        preds = [p for p in G.predecessors(v) if p in anc and p != v]
        for p in preds:
            adj[p].add(v)
            adj[v].add(p)
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                p1, p2 = preds[i], preds[j]
                adj[p1].add(p2)
                adj[p2].add(p1)
    # 3. Check reachability from X to Y in (anc - Z).
    visited: set[Any] = set(X)
    bfs: deque[Any] = deque(X)
    while bfs:
        u = bfs.popleft()
        if u in Y:
            return False
        for nbr in adj[u]:
            if nbr not in Z and nbr not in visited:
                visited.add(nbr)
                bfs.append(nbr)
    return True


def _ref_voterank(G: nx.Graph) -> list[Any]:
    """Exact independent Fraction-arithmetic VoteRank reference oracle."""
    nodes = list(G.nodes())
    num_nodes = len(nodes)
    if num_nodes == 0:
        return []
    is_dir = isinstance(G, nx.DiGraph)
    total_deg = (
        sum(d for _, d in G.out_degree())
        if isinstance(G, nx.DiGraph)
        else sum(d for _, d in G.degree()) - nx.number_of_selfloops(G)
    )
    if total_deg == 0:
        return []
    dec = Fraction(num_nodes, total_deg)
    ability: dict[Any, Fraction] = {u: Fraction(1) for u in nodes}
    elected: list[Any] = []
    elected_set: set[Any] = set()
    edge_list = list(G.edges())

    for _ in range(num_nodes):
        score: dict[Any, Fraction] = {u: Fraction(0) for u in nodes}
        for u, v in edge_list:
            score[u] += ability[v]
            if not is_dir and u != v:
                score[v] += ability[u]
        for u in elected_set:
            score[u] = Fraction(0)
        best = max(nodes, key=lambda x: score[x])
        if score[best] == 0:
            break
        elected.append(best)
        elected_set.add(best)
        ability[best] = Fraction(0)
        for _, nbr in G.edges(best):
            ability[nbr] = max(ability[nbr] - dec, Fraction(0))
    return elected


def _canonical_cycle(cyc: list[Any], *, directed: bool) -> tuple[Any, ...]:
    """Rotate cycle to lexicographically smallest start node under ``total_order_key``."""
    k = len(cyc)
    if k <= 1:
        return tuple(cyc)
    min_i = min(range(k), key=lambda i: total_order_key(cyc[i]))
    fwd = tuple(cyc[min_i:] + cyc[:min_i])
    if directed or k == 2:
        return fwd
    rev_list = list(reversed(cyc))
    min_r = min(range(k), key=lambda i: total_order_key(rev_list[i]))
    rev = tuple(rev_list[min_r:] + rev_list[:min_r])
    return min(
        fwd,
        rev,
        key=lambda t: tuple(total_order_key(x) for x in t),
    )


def _gf2_insert(basis: list[int], vec: int) -> bool:
    """Insert bitmask ``vec`` into GF(2) echelon basis; return True iff independent."""
    x = vec
    for b in basis:
        msb = b.bit_length() - 1
        if (x >> msb) & 1:
            x ^= b
    if x == 0:
        return False
    basis.append(x)
    basis.sort(reverse=True)
    return True


def _cycle_edge_bitmask(
    G: nx.Graph,
    cyc: list[Any],
    edge_bit: dict[frozenset[Any], int],
) -> int | None:
    """Return GF(2) edge bitmask if ``cyc`` is a valid simple cycle of ``G``, else None."""
    k = len(cyc)
    if k == 0 or len(set(cyc)) != k:
        return None
    if k == 1:
        ek = frozenset((cyc[0],))
        return edge_bit.get(ek)
    if k == 2:
        return None
    # Fast path: consecutive nodes form a cycle.
    if all(G.has_edge(cyc[i], cyc[(i + 1) % k]) for i in range(k)):
        mask = 0
        for i in range(k):
            mask ^= edge_bit[frozenset((cyc[i], cyc[(i + 1) % k]))]
        return mask
    # Fallback (per docstring, nodes may not be in cycle order): find Hamiltonian cycle
    # on the induced subgraph (k <= 6).
    start = cyc[0]
    for perm in itertools.permutations(cyc[1:]):
        order = (start, *perm)
        if all(G.has_edge(order[i], order[(i + 1) % k]) for i in range(k)):
            mask = 0
            for i in range(k):
                mask ^= edge_bit[frozenset((order[i], order[(i + 1) % k]))]
            return mask
    return None


def _exact_min_cycle_basis_weight(
    G: nx.Graph,
    edge_bit: dict[frozenset[Any], int],
) -> int:
    """Exact unweighted minimum cycle basis weight via binary matroid greedy over all simple cycles."""
    all_cycles: list[tuple[int, int]] = []
    nodes = list(G.nodes())
    # Self-loops (length 1).
    for u in nodes:
        if G.has_edge(u, u):
            all_cycles.append((1, edge_bit[frozenset((u,))]))
    # Simple cycles of length >= 3 via independent DFS (n <= 6).
    node_idx = {u: i for i, u in enumerate(nodes)}
    for s_idx, start in enumerate(nodes):
        visited = {start}
        path = [start]

        def _dfs(cur: Any, s_i: int = s_idx, s_node: Any = start) -> None:
            for nbr in G[cur]:
                if nbr == cur:
                    continue
                if nbr == s_node and len(path) >= 3:
                    # Emit each undirected cycle once (path[1] < path[-1] by index).
                    if node_idx[path[1]] < node_idx[path[-1]]:
                        mask = 0
                        for i in range(len(path)):
                            u_e = path[i]
                            v_e = path[(i + 1) % len(path)]
                            mask ^= edge_bit[frozenset((u_e, v_e))]
                        all_cycles.append((len(path), mask))
                elif nbr not in visited and node_idx[nbr] > s_i:
                    visited.add(nbr)
                    path.append(nbr)
                    _dfs(nbr)
                    path.pop()
                    visited.remove(nbr)

        _dfs(start)

    all_cycles.sort(key=lambda item: item[0])
    basis: list[int] = []
    total_wt = 0
    for length, mask in all_cycles:
        if _gf2_insert(basis, mask):
            total_wt += length
    return total_wt


def _is_tie_free_modularity_greedy(
    G: nx.Graph,
    weight: str | None,
    resolution: float,
) -> bool:
    """Return True iff greedy modularity maximization on simple undirected ``G`` has no ties."""
    comms = [frozenset([u]) for u in G.nodes()]
    cur_q = float(nx_comm.modularity(G, comms, weight=weight, resolution=resolution))
    while len(comms) > 1:
        dqs: list[float] = []
        best_pair: tuple[int, int] | None = None
        best_q = cur_q
        for i in range(len(comms)):
            for j in range(i + 1, len(comms)):
                merged = [c for idx_c, c in enumerate(comms) if idx_c not in (i, j)] + [
                    comms[i] | comms[j]
                ]
                q_cand = float(
                    nx_comm.modularity(G, merged, weight=weight, resolution=resolution)
                )
                dq = q_cand - cur_q
                dqs.append(dq)
                if q_cand > best_q:
                    best_q = q_cand
                    best_pair = (i, j)
        dqs.sort(reverse=True)
        if not dqs or dqs[0] <= -1e-9:
            return True
        if abs(dqs[0]) <= 1e-9:
            return False
        if len(dqs) >= 2 and (dqs[0] - dqs[1]) <= 1e-9:
            return False
        if best_pair is None:
            return True
        bi, bj = best_pair
        comms = [c for idx_c, c in enumerate(comms) if idx_c not in (bi, bj)] + [
            comms[bi] | comms[bj]
        ]
        cur_q = best_q
    return True


def _check_structure_community(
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
    node_set = set(nodes)
    well_bounded = float(meta["max_abs_w"]) < 1e100
    is_dec_flt_mix = bool(meta["has_decimal"] and meta["has_float"])
    curated = case.case_index < 18

    # 1. threshold
    if curated or meta["topology"] == "threshold" or case.case_index % 3 == 0:
        is_th = bool(nx_thresh.is_threshold_graph(G))
        if (is_dir or meta["has_selfloops"]) and is_th:
            diffs.append(
                _make_discrepancy(case, "is_threshold_graph_invalid", False, True)
            )
            return diffs
        seq = nx_thresh.find_creation_sequence(G)
        seq_verts = [v for v, _ in seq]
        if len(seq_verts) != len(set(seq_verts)) or not set(seq_verts) <= node_set:
            diffs.append(
                _make_discrepancy(
                    case, "find_creation_sequence_unique", "unique subset of V", seq
                )
            )
            return diffs
        if any(sym not in ("d", "i") for _, sym in seq):
            diffs.append(
                _make_discrepancy(case, "find_creation_sequence_syms", "d/i", seq)
            )
            return diffs
        T_th = nx_thresh.find_threshold_graph(G)
        if not nx_thresh.is_threshold_graph(T_th):
            diffs.append(
                _make_discrepancy(
                    case, "find_threshold_graph_is_threshold", True, False
                )
            )
            return diffs
        if set(T_th.nodes()) != set(seq_verts):
            diffs.append(
                _make_discrepancy(
                    case,
                    "find_threshold_graph_nodes",
                    set(seq_verts),
                    set(T_th.nodes()),
                )
            )
            return diffs
        for u_t, v_t in T_th.edges():
            if u_t == v_t or not (
                G.has_edge(u_t, v_t) or (is_dir and G.has_edge(v_t, u_t))
            ):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "find_threshold_graph_edge_in_G",
                        "edge in G (no view leakage)",
                        (u_t, v_t),
                    )
                )
                return diffs
        if is_th:
            if set(T_th.nodes()) != node_set:
                diffs.append(
                    _make_discrepancy(
                        case, "threshold_exact_nodes", node_set, set(T_th.nodes())
                    )
                )
                return diffs
            if {frozenset(e) for e in T_th.edges()} != {
                frozenset(e) for e in G.edges()
            }:
                diffs.append(
                    _make_discrepancy(
                        case,
                        "threshold_exact_edges",
                        list(G.edges()),
                        list(T_th.edges()),
                    )
                )
                return diffs

    # 2. quotient_graph & contracted_nodes / contracted_edge
    if n >= 2 and (
        curated
        or meta["is_narrow_numpy"]
        or meta["has_none_decoy"]
        or case.case_index % 3 == 0
    ):
        mid = max(2, n // 2 + 1)
        blocks = [nodes[:1], nodes[1:mid], nodes[mid:]]
        blocks = [b for b in blocks if b]
        block_fsets = [frozenset(b) for b in blocks]
        node_to_blk = {u: bf for bf in block_fsets for u in bf}

        q_w_opts: list[str | None] = []
        if (
            w_key is not None
            and not meta["has_nonfinite"]
            and not is_dec_flt_mix
            and well_bounded
        ):
            q_w_opts.append(w_key)
        if not q_w_opts or case.case_index < 18 or case.case_index % 5 == 0:
            q_w_opts.append(None)

        q_targets: list[type[nx.Graph] | None]
        if is_multi:
            simple_t: type[nx.Graph] = nx.DiGraph if is_dir else nx.Graph
            if case.case_index < 18 or meta["is_narrow_numpy"]:
                q_targets = [None, simple_t]
            else:
                q_targets = [simple_t] if case.case_index % 2 == 0 else [None]
        else:
            q_targets = [None]

        for q_w in q_w_opts:
            # Independent exact cross-edge weight sums between distinct blocks.
            ref_cross_cnt: dict[tuple[frozenset[Any], frozenset[Any]], int] = {}
            ref_cross_wt: dict[tuple[frozenset[Any], frozenset[Any]], float] = {}
            for u, v, _, d in _iter_edges(G):
                bu, bv = node_to_blk[u], node_to_blk[v]
                if bu == bv:
                    continue
                bpair = (
                    (bu, bv)
                    if is_dir
                    else (
                        (bu, bv)
                        if block_fsets.index(bu) < block_fsets.index(bv)
                        else (bv, bu)
                    )
                )
                w_val = 1.0 if q_w is None else _safe_float(d.get(q_w, 1.0))
                ref_cross_cnt[bpair] = ref_cross_cnt.get(bpair, 0) + 1
                ref_cross_wt[bpair] = ref_cross_wt.get(bpair, 0.0) + w_val

            for cu in q_targets:
                tag_q = f"quotient_graph[w={q_w},cu={cu.__name__ if cu else 'None'}]"
                try:
                    Q = nx.quotient_graph(G, blocks, weight=q_w, create_using=cu)
                except Exception as exc:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            tag_q,
                            "valid quotient graph",
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue
                if set(Q.nodes()) != set(block_fsets):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{tag_q}_nodes", set(block_fsets), set(Q.nodes())
                        )
                    )
                    continue
                q_failed = False
                for i_b, b1 in enumerate(block_fsets):
                    if q_failed:
                        break
                    j_start = 0 if is_dir else i_b + 1
                    for j_b in range(j_start, len(block_fsets)):
                        if i_b == j_b:
                            continue
                        b2 = block_fsets[j_b]
                        exp_cnt = ref_cross_cnt.get((b1, b2), 0)
                        has_e = Q.has_edge(b1, b2)
                        if has_e != (exp_cnt > 0):
                            diffs.append(
                                _make_discrepancy(
                                    case, f"{tag_q}_edge_presence", exp_cnt > 0, has_e
                                )
                            )
                            q_failed = True
                            break
                        if has_e:
                            exp_w = ref_cross_wt[(b1, b2)]
                            if Q.is_multigraph():
                                got_cnt = Q.number_of_edges(b1, b2)
                                if got_cnt != exp_cnt:
                                    diffs.append(
                                        _make_discrepancy(
                                            case, f"{tag_q}_mult", exp_cnt, got_cnt
                                        )
                                    )
                                    q_failed = True
                                    break
                                got_w = sum(
                                    1.0
                                    if q_w is None
                                    else _safe_float(ed.get(q_w, 1.0))
                                    for ed in Q[b1][b2].values()
                                )
                            else:
                                got_w = _safe_float(Q[b1][b2]["weight"])
                            if not _num_close(got_w, exp_w, rel_tol=1e-6, abs_tol=1e-7):
                                diffs.append(
                                    _make_discrepancy(
                                        case, f"{tag_q}_weight", exp_w, got_w
                                    )
                                )
                                q_failed = True
                                break

        # contracted_nodes (both self_loops=True and False).
        u_c, v_c = nodes[0], nodes[1]
        had_uv = G.has_edge(u_c, v_c) or (is_dir and G.has_edge(v_c, u_c))
        had_uu = G.has_edge(u_c, u_c)
        had_vv = G.has_edge(v_c, v_c)
        v_loops = G.number_of_edges(v_c, v_c)
        sl_flags: tuple[bool, ...] = (
            (True, False)
            if (case.case_index < 18 or meta["has_none_decoy"])
            else ((True,) if case.case_index % 2 == 0 else (False,))
        )
        for sl_flag in sl_flags:
            try:
                H_c = nx.contracted_nodes(G, u_c, v_c, self_loops=sl_flag, copy=True)
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"contracted_nodes[self_loops={sl_flag}]",
                        "contracted graph",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                break
            if len(H_c) != n - 1 or u_c not in H_c or v_c in H_c:
                diffs.append(
                    _make_discrepancy(
                        case, f"contracted_nodes_order[sl={sl_flag}]", n - 1, len(H_c)
                    )
                )
                break
            exp_loop = (had_uv or had_uu or had_vv) if sl_flag else (had_uu or had_vv)
            if H_c.has_edge(u_c, u_c) != exp_loop:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"contracted_nodes_loop[sl={sl_flag}]",
                        exp_loop,
                        H_c.has_edge(u_c, u_c),
                    )
                )
                break
            if is_multi and sl_flag:
                exp_m = G.number_of_edges() + (v_loops if is_dir else 0)
                if H_c.number_of_edges() != exp_m:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "contracted_nodes_multi_edges",
                            exp_m,
                            H_c.number_of_edges(),
                        )
                    )
                    break

        # contracted_edge on first non-loop edge.
        nonloop_edge = next(((u, v) for u, v, _, _ in _iter_edges(G) if u != v), None)
        if nonloop_edge is not None:
            try:
                H_ce = nx.contracted_edge(G, nonloop_edge, self_loops=False, copy=True)
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        "contracted_edge",
                        "contracted graph",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
            else:
                if len(H_ce) != n - 1:
                    diffs.append(
                        _make_discrepancy(
                            case, "contracted_edge_order", n - 1, len(H_ce)
                        )
                    )

    # 3. moral_graph + d_separation (Lauritzen Ancestral-Moral Theorem Oracle)
    if isinstance(G, nx.DiGraph) and (
        curated or meta["topology"] == "dag" or case.case_index % 2 == 0
    ):
        M = nx.moral_graph(G)
        if M.is_directed() or set(M.nodes()) != node_set:
            diffs.append(
                _make_discrepancy(case, "moral_graph_type_nodes", node_set, set(M))
            )
            return diffs
        for u, v, _, _ in _iter_edges(G):
            if not M.has_edge(u, v):
                diffs.append(
                    _make_discrepancy(
                        case, "moral_graph_edge_missing", (u, v), "absent"
                    )
                )
                return diffs
        expected_moral_pairs: set[frozenset[Any]] = set()
        for u, v, _, _ in _iter_edges(G):
            if u != v:
                expected_moral_pairs.add(frozenset((u, v)))
        for v in nodes:
            preds = [p for p in G.predecessors(v) if p != v]
            for p1, p2 in itertools.combinations(preds, 2):
                expected_moral_pairs.add(frozenset((p1, p2)))
                if not M.has_edge(p1, p2):
                    diffs.append(
                        _make_discrepancy(
                            case, "moral_graph_coparent_missing", (p1, p2), "absent"
                        )
                    )
                    return diffs
        got_moral_pairs = {frozenset((u, v)) for u, v in M.edges() if u != v}
        if got_moral_pairs != expected_moral_pairs:
            diffs.append(
                _make_discrepancy(
                    case,
                    "moral_graph_exact_edges",
                    expected_moral_pairs,
                    got_moral_pairs,
                )
            )
            return diffs

        if nx.is_directed_acyclic_graph(G):
            if n >= 2:
                X = {nodes[0]}
                Y = {nodes[-1]}
                rem = nodes[1:-1]
                # Test several conditioning sets Z against Lauritzen oracle.
                z_cands: list[set[Any]] = [set()]
                for r_node in rem:
                    z_cands.append({r_node})
                if len(rem) >= 2:
                    z_cands.append(set(rem[:2]))
                    z_cands.append(set(rem))
                for Z in z_cands:
                    got_dsep = nx.is_d_separator(G, X, Y, Z)
                    exp_dsep = _ref_lauritzen_d_separator(G, X, Y, Z)
                    if got_dsep != exp_dsep:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"is_d_separator[Z={Z!r}]",
                                exp_dsep,
                                got_dsep,
                            )
                        )
                        return diffs

                # Test find_minimal_d_separator & is_minimal_d_separator.
                constraints: list[tuple[set[Any], set[Any]]] = [(set(), set(nodes))]
                if len(rem) >= 2:
                    constraints.append(({rem[0]}, node_set - {rem[1]}))
                for inc_set, rest_set in constraints:
                    z_min = nx.find_minimal_d_separator(
                        G, X, Y, included=inc_set, restricted=rest_set
                    )
                    if z_min is not None:
                        if not (inc_set <= z_min <= rest_set) or not z_min.isdisjoint(
                            X | Y
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    "find_minimal_d_separator_bounds",
                                    (inc_set, rest_set),
                                    z_min,
                                )
                            )
                            return diffs
                        if not _ref_lauritzen_d_separator(G, X, Y, z_min):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    "find_minimal_d_separator_valid",
                                    True,
                                    False,
                                )
                            )
                            return diffs
                        if not nx.is_minimal_d_separator(
                            G, X, Y, z_min, included=inc_set, restricted=rest_set
                        ):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    "is_minimal_d_separator_consistent",
                                    True,
                                    False,
                                )
                            )
                            return diffs
                        for w_rem in z_min - inc_set:
                            if _ref_lauritzen_d_separator(G, X, Y, z_min - {w_rem}):
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        "find_minimal_d_separator_minimality",
                                        "minimal",
                                        f"still separates without {w_rem!r}",
                                    )
                                )
                                return diffs
                    else:
                        # Exhaustive proof that NO valid d-separator exists (<= 16 subsets).
                        avail = list((rest_set - (X | Y)) - inc_set)
                        for r_sz in range(len(avail) + 1):
                            for comb in itertools.combinations(avail, r_sz):
                                cand = inc_set | set(comb)
                                if _ref_lauritzen_d_separator(G, X, Y, cand):
                                    diffs.append(
                                        _make_discrepancy(
                                            case,
                                            "find_minimal_d_separator_missed",
                                            cand,
                                            None,
                                        )
                                    )
                                    return diffs
        elif n >= 2:
            disc = _expect_exc(
                case,
                "is_d_separator[cyclic]",
                nx.NetworkXError,
                lambda: nx.is_d_separator(G, {nodes[0]}, {nodes[-1]}, set()),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs

    # 4. k_factor, maximal_independent_set, dominating
    if (
        not is_dir
        and not is_multi
        and n >= 1
        and (curated or meta["has_none_decoy"] or case.case_index % 2 == 0)
    ):
        # Pass "weight" on unweighted/bounded finite non-mixed weights, else "__unit__".
        mw = (
            "weight"
            if (
                w_key is None
                or (not meta["has_nonfinite"] and not is_dec_flt_mix and well_bounded)
            )
            else "__unit__"
        )
        try:
            F_kf = nx.k_factor(G, k=1, matching_weight=mw)
        except nx.NetworkXUnfeasible:
            if not meta["has_selfloops"]:
                match_sz = len(
                    nx.max_weight_matching(G, maxcardinality=True, weight="__unit__")
                )
                if match_sz * 2 == n:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "k_factor_false_unfeasible",
                            "1-factor exists",
                            "NetworkXUnfeasible",
                        )
                    )
                    return diffs
        except Exception as exc:
            diffs.append(
                _make_discrepancy(
                    case,
                    "k_factor[k=1]",
                    "1-factor or Unfeasible",
                    f"{type(exc).__name__}: {exc}",
                )
            )
            return diffs
        else:
            if set(F_kf.nodes()) != node_set or not nx.is_k_regular(F_kf, 1):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "k_factor_valid",
                        "spanning 1-regular subgraph",
                        (set(F_kf.nodes()), list(F_kf.edges())),
                    )
                )
                return diffs
            for u_f, v_f in F_kf.edges():
                if not G.has_edge(u_f, v_f):
                    diffs.append(
                        _make_discrepancy(
                            case, "k_factor_subgraph", "edge in G", (u_f, v_f)
                        )
                    )
                    return diffs

    if not is_dir and (curated or case.case_index % 3 == 0):
        mis = nx.maximal_independent_set(G, seed=case.seed + case.case_index)
        if not mis <= node_set:
            diffs.append(_make_discrepancy(case, "mis_subset", node_set, mis))
            return diffs
        for u_m in mis:
            if G.has_edge(u_m, u_m):
                diffs.append(_make_discrepancy(case, "mis_no_selfloop", "no loop", u_m))
                return diffs
            for v_m in mis:
                if u_m != v_m and G.has_edge(u_m, v_m):
                    diffs.append(
                        _make_discrepancy(
                            case, "mis_independent", "no edge", (u_m, v_m)
                        )
                    )
                    return diffs
        for w_m in node_set - mis:
            if not G.has_edge(w_m, w_m) and not any(
                G.has_edge(w_m, s_m) for s_m in mis
            ):
                diffs.append(
                    _make_discrepancy(
                        case, "mis_maximal", "neighbor in MIS", (w_m, mis)
                    )
                )
                return diffs
        # Conflict check: nodes=[u] with self-loop or adjacent pair raises Unfeasible.
        loop_node = next((u for u in nodes if G.has_edge(u, u)), None)
        if loop_node is not None:
            disc = _expect_exc(
                case,
                "mis_selfloop_seed_unfeasible",
                nx.NetworkXUnfeasible,
                partial(nx.maximal_independent_set, G, nodes=[loop_node]),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
        adj_pair = next(((u, v) for u, v, _, _ in _iter_edges(G) if u != v), None)
        if adj_pair is not None:
            disc = _expect_exc(
                case,
                "mis_adjacent_seed_unfeasible",
                nx.NetworkXUnfeasible,
                partial(nx.maximal_independent_set, G, nodes=list(adj_pair)),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs

    # dominating_set / is_dominating_set / connected_dominating_set
    if curated or case.case_index % 3 == 0:
        dom = nx.dominating_set(G)
        if not dom <= node_set or not nx.is_dominating_set(G, dom):
            diffs.append(_make_discrepancy(case, "dominating_set_valid", True, dom))
            return diffs
        for v_d in node_set - dom:
            if not any(v_d in G[u_d] for u_d in dom):
                diffs.append(
                    _make_discrepancy(
                        case, "dominating_set_def", "dominated", (v_d, dom)
                    )
                )
                return diffs
        if n >= 1 and nx.is_dominating_set(G, set()):
            diffs.append(
                _make_discrepancy(case, "is_dominating_set_empty", False, True)
            )
            return diffs
        if not is_dir:
            if n == 0 or nx.is_connected(G):
                cdom = nx.connected_dominating_set(G)
                if not nx.is_connected_dominating_set(G, cdom):
                    diffs.append(
                        _make_discrepancy(case, "connected_dominating_set", True, cdom)
                    )
                    return diffs
                if n >= 1 and not nx.is_connected(G.subgraph(cdom)):
                    diffs.append(
                        _make_discrepancy(
                            case, "connected_dominating_set_conn", "connected", cdom
                        )
                    )
                    return diffs
            else:
                disc = _expect_exc(
                    case,
                    "connected_dominating_set[disconnected]",
                    nx.NetworkXError,
                    lambda: nx.connected_dominating_set(G),
                )
                if disc is not None:
                    diffs.append(disc)
                    return diffs

    # 5. approximation.node_connectivity & approximation.k_components
    if n == 0:
        for nc_name, nc_fn in (
            ("approx.node_connectivity[empty]", nx_approx.node_connectivity),
            ("nx.node_connectivity[empty]", nx.node_connectivity),
        ):
            disc = _expect_exc(
                case, nc_name, nx.NetworkXPointlessConcept, partial(nc_fn, G)
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
    elif n == 1:
        if nx_approx.node_connectivity(G) != 0 or nx.node_connectivity(G) != 0:
            diffs.append(
                _make_discrepancy(
                    case,
                    "node_connectivity[singleton]",
                    0,
                    (nx_approx.node_connectivity(G), nx.node_connectivity(G)),
                )
            )
            return diffs
    elif case.case_index <= 9 or case.case_index % 5 == 0:
        ka = nx_approx.node_connectivity(G)
        ke = nx.node_connectivity(G)
        if not (0 <= ka <= ke):
            diffs.append(
                _make_discrepancy(
                    case, "approx_node_connectivity_global", f"0 <= ka <= {ke}", ka
                )
            )
            return diffs
        non_adj_pairs = [
            (nodes[i], nodes[j])
            for i in range(n)
            for j in range(i + 1, n)
            if not G.has_edge(nodes[i], nodes[j])
            and (not is_dir or not G.has_edge(nodes[j], nodes[i]))
        ][:2]
        for s_p, t_p in non_adj_pairs:
            ka_l = nx_approx.node_connectivity(G, s_p, t_p)
            ke_l = nx.node_connectivity(G, s_p, t_p)
            if not (0 <= ka_l <= ke_l):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"approx_node_connectivity_local({s_p!r},{t_p!r})",
                        f"0 <= ka <= {ke_l}",
                        ka_l,
                    )
                )
                return diffs

    if not is_dir and (case.case_index <= 9 or case.case_index % 6 == 0):
        G_simple = nx.Graph()
        G_simple.add_nodes_from(nodes)
        G_simple.add_edges_from((u, v) for u, v, _, _ in _iter_edges(G) if u != v)
        kc_approx = nx_approx.k_components(G)
        kc_exact = nx.k_components(G_simple)
        for k_lvl in (1, 2):
            s_a = {frozenset(c) for c in kc_approx.get(k_lvl, [])}
            s_e = {frozenset(c) for c in kc_exact.get(k_lvl, [])}
            if s_a != s_e:
                diffs.append(
                    _make_discrepancy(case, f"approx_k_components[k={k_lvl}]", s_e, s_a)
                )
                return diffs
        conn_cache: dict[frozenset[Any], int] = {}
        for tag_kc, kc_dict in (("exact", kc_exact), ("approx", kc_approx)):
            for k_lvl, comps in kc_dict.items():
                for comp in comps:
                    if not comp <= node_set or len(comp) <= k_lvl:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{tag_kc}_k_components_size[k={k_lvl}]",
                                f"|c| > {k_lvl}",
                                comp,
                            )
                        )
                        return diffs
                    comp_key = frozenset(comp)
                    sub_conn = conn_cache.get(comp_key)
                    if sub_conn is None:
                        sub_conn = nx.node_connectivity(G_simple.subgraph(comp))
                        conn_cache[comp_key] = sub_conn
                    if sub_conn < k_lvl:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{tag_kc}_k_components_conn[k={k_lvl}]",
                                f">= {k_lvl}",
                                sub_conn,
                            )
                        )
                        return diffs

    # 6. Communities & VoteRank
    # girvan_newman
    if n >= 1 and (case.case_index <= 9 or case.case_index % 5 == 0):
        gn_iter = nx_comm.girvan_newman(G)
        prev_cnt = 0
        last_lvl: tuple[set[Any], ...] | None = None
        for lvl in itertools.islice(gn_iter, n + 1):
            union_v: set[Any] = set()
            for blk in lvl:
                if not blk or (union_v & blk):
                    diffs.append(
                        _make_discrepancy(
                            case, "girvan_newman_partition", "disjoint", lvl
                        )
                    )
                    return diffs
                union_v |= blk
            if union_v != node_set:
                diffs.append(
                    _make_discrepancy(case, "girvan_newman_cover", node_set, union_v)
                )
                return diffs
            if prev_cnt > 0 and len(lvl) <= prev_cnt:
                diffs.append(
                    _make_discrepancy(
                        case,
                        "girvan_newman_increasing",
                        f"> {prev_cnt}",
                        len(lvl),
                    )
                )
                return diffs
            prev_cnt = len(lvl)
            last_lvl = lvl
        if last_lvl is not None and len(last_lvl) != n:
            diffs.append(
                _make_discrepancy(
                    case, "girvan_newman_final_singletons", n, len(last_lvl)
                )
            )
            return diffs

    # asyn_fluidc
    if is_dir or is_multi:
        disc = _expect_exc(
            case,
            "asyn_fluidc_not_impl",
            nx.NetworkXNotImplemented,
            lambda: list(nx_comm.asyn_fluidc(G, 1, seed=case.seed)),
        )
        if disc is not None:
            diffs.append(disc)
            return diffs
    elif n >= 1:
        if nx.is_connected(G):
            k_fl = min(n, 2)
            fl_comms = list(
                nx_comm.asyn_fluidc(G, k_fl, seed=case.seed + case.case_index)
            )
            u_fl: set[Any] = set()
            ok_fl = len(fl_comms) == k_fl
            for blk in fl_comms:
                if not blk or (u_fl & blk):
                    ok_fl = False
                u_fl |= blk
            if not ok_fl or u_fl != node_set:
                diffs.append(
                    _make_discrepancy(
                        case, f"asyn_fluidc[k={k_fl}]", f"{k_fl}-partition", fl_comms
                    )
                )
                return diffs
        else:
            disc = _expect_exc(
                case,
                "asyn_fluidc[disconnected]",
                nx.NetworkXError,
                lambda: list(nx_comm.asyn_fluidc(G, 1, seed=case.seed)),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs

    # greedy_modularity_communities
    if (
        not meta["has_nonfinite"]
        and not meta["has_negative"]
        and (
            curated
            or meta["has_decimal"]
            or meta["is_exact_numeric"]
            or case.case_index % 3 == 0
        )
    ):
        res_list = (
            (0.5, 1.0, 1.5)
            if (case.case_index < 12 and case.case_index % 2 == 0)
            else (1.0,)
        )
        for res in res_list:
            comms = nx_comm.greedy_modularity_communities(
                G, weight=w_key, resolution=res
            )
            if n == 0:
                if comms != []:
                    diffs.append(
                        _make_discrepancy(case, "greedy_mod[empty]", [], comms)
                    )
                    return diffs
                continue
            u_cm: set[Any] = set()
            for blk in comms:
                if not blk or (u_cm & blk):
                    diffs.append(
                        _make_discrepancy(
                            case, f"greedy_mod_disjoint[res={res}]", "partition", comms
                        )
                    )
                    return diffs
                u_cm |= blk
            if u_cm != node_set:
                diffs.append(
                    _make_discrepancy(
                        case, f"greedy_mod_cover[res={res}]", node_set, u_cm
                    )
                )
                return diffs
            if any(len(comms[i]) < len(comms[i + 1]) for i in range(len(comms) - 1)):
                diffs.append(
                    _make_discrepancy(
                        case, f"greedy_mod_sorted[res={res}]", "descending len", comms
                    )
                )
                return diffs

            # On finite positive-weight graphs, verify merge local-optimality and
            # cross-check against naive_greedy_modularity_communities on simple Graph.
            if well_bounded and G.number_of_edges() > 0:
                tot_w = sum(
                    1.0 if w_key is None else _safe_float(d.get(w_key, 1.0))
                    for _, _, _, d in _iter_edges(G)
                )
                if tot_w > 0.0:
                    q_got = float(
                        nx_comm.modularity(G, comms, weight=w_key, resolution=res)
                    )
                    q_sing = float(
                        nx_comm.modularity(
                            G, [{u} for u in nodes], weight=w_key, resolution=res
                        )
                    )
                    if not math.isfinite(q_got) or q_got < q_sing - 1e-7:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"greedy_mod_ge_singletons[res={res}]",
                                f">= {q_sing}",
                                q_got,
                            )
                        )
                        return diffs
                    # Pairwise merge local-optimality (no single merge strictly improves Q).
                    if curated or case.case_index % 6 == 0:
                        for i_c in range(len(comms)):
                            for j_c in range(i_c + 1, len(comms)):
                                merged_p = [
                                    c
                                    for k_c, c in enumerate(comms)
                                    if k_c not in (i_c, j_c)
                                ] + [comms[i_c] | comms[j_c]]
                                q_m = float(
                                    nx_comm.modularity(
                                        G, merged_p, weight=w_key, resolution=res
                                    )
                                )
                                if q_m > q_got + 1e-7:
                                    diffs.append(
                                        _make_discrepancy(
                                            case,
                                            f"greedy_mod_local_opt[res={res}]",
                                            f"<= {q_got}",
                                            q_m,
                                        )
                                    )
                                    return diffs

                    if (
                        not is_dir
                        and not is_multi
                        and (case.case_index < 18 or case.case_index % 3 == 0)
                    ):
                        naive_c = nx_comm.naive_greedy_modularity_communities(
                            G, resolution=res, weight=w_key
                        )
                        q_naive = float(
                            nx_comm.modularity(G, naive_c, weight=w_key, resolution=res)
                        )
                        if _is_tie_free_modularity_greedy(G, w_key, res):
                            if {frozenset(c) for c in comms} != {
                                frozenset(c) for c in naive_c
                            } or not math.isclose(
                                q_got, q_naive, rel_tol=1e-7, abs_tol=1e-7
                            ):
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"greedy_vs_naive_mod[res={res}]",
                                        (naive_c, q_naive),
                                        (comms, q_got),
                                    )
                                )
                                return diffs
        if n >= 2 and (curated or case.case_index % 4 == 0):
            bn = min(2, n)
            c_bn = nx_comm.greedy_modularity_communities(
                G, weight=w_key, cutoff=1, best_n=bn
            )
            if not (1 <= len(c_bn) <= bn) or set().union(*c_bn) != node_set:
                diffs.append(
                    _make_discrepancy(
                        case, f"greedy_mod_best_n[best_n={bn}]", f"<= {bn} blocks", c_bn
                    )
                )
                return diffs

    # voterank: exact Fraction oracle across all 4 classes & views.
    if curated or case.case_index % 3 == 0:
        got_vr = nx.voterank(G)
        exp_vr = _ref_voterank(G)
        if got_vr != exp_vr:
            diffs.append(_make_discrepancy(case, "voterank_exact", exp_vr, got_vr))
            return diffs

    # 7. Cycles
    # simple_cycles vs recursive_simple_cycles (directed, pass G.copy()!)
    if (
        case.case_index < 9
        or (n <= 4 and case.case_index % 2 == 0)
        or (n == 5 and case.case_index % 5 == 0)
    ):
        sc_raw = list(nx.simple_cycles(G))
        sc_canon = [_canonical_cycle(c, directed=is_dir) for c in sc_raw]
        if len(sc_canon) != len(set(sc_canon)):
            diffs.append(
                _make_discrepancy(
                    case, "simple_cycles_unique", len(set(sc_canon)), len(sc_canon)
                )
            )
            return diffs
        sc_set = set(sc_canon)

        if is_dir:
            rc_raw = nx.recursive_simple_cycles(G.copy())
            rc_canon = [_canonical_cycle(c, directed=True) for c in rc_raw]
            if len(rc_canon) != len(set(rc_canon)) or set(rc_canon) != sc_set:
                diffs.append(
                    _make_discrepancy(
                        case,
                        "recursive_vs_simple_cycles",
                        len(sc_set),
                        (len(rc_canon), len(set(rc_canon))),
                    )
                )
                return diffs

        sc_b3_raw = list(nx.simple_cycles(G, length_bound=3))
        sc_b3_canon = [_canonical_cycle(c, directed=is_dir) for c in sc_b3_raw]
        exp_b3 = {c for c in sc_set if len(c) <= 3}
        if len(sc_b3_canon) != len(set(sc_b3_canon)) or set(sc_b3_canon) != exp_b3:
            diffs.append(
                _make_discrepancy(
                    case,
                    "simple_cycles[length_bound=3]",
                    len(exp_b3),
                    len(sc_b3_canon),
                )
            )
            return diffs

    # minimum_cycle_basis (undirected simple Graph, incl. {None: 99} decoy).
    if (
        not is_dir
        and not is_multi
        and (curated or meta["has_none_decoy"] or case.case_index % 3 == 0)
    ):
        cb = nx.minimum_cycle_basis(G, weight=None)
        c_comps = nx.number_connected_components(G) if n > 0 else 0
        exp_dim = G.number_of_edges() - n + c_comps
        if len(cb) != exp_dim:
            diffs.append(
                _make_discrepancy(case, "minimum_cycle_basis_dim", exp_dim, len(cb))
            )
            return diffs
        edge_bit: dict[frozenset[Any], int] = {}
        for idx_e, (u_e, v_e) in enumerate(G.edges()):
            edge_bit[frozenset((u_e, v_e))] = 1 << idx_e
        gf2_basis: list[int] = []
        for cyc in cb:
            mask = _cycle_edge_bitmask(G, cyc, edge_bit)
            if mask is None:
                diffs.append(
                    _make_discrepancy(
                        case, "minimum_cycle_basis_valid_cycle", "simple cycle", cyc
                    )
                )
                return diffs
            if not _gf2_insert(gf2_basis, mask):
                diffs.append(
                    _make_discrepancy(
                        case, "minimum_cycle_basis_gf2_indep", "independent", cb
                    )
                )
                return diffs
        if len(gf2_basis) != exp_dim:
            diffs.append(
                _make_discrepancy(
                    case, "minimum_cycle_basis_rank", exp_dim, len(gf2_basis)
                )
            )
            return diffs
        exact_wt = _exact_min_cycle_basis_weight(G, edge_bit)
        got_wt = sum(len(c) for c in cb)
        if got_wt != exact_wt:
            diffs.append(
                _make_discrepancy(
                    case, "minimum_cycle_basis_opt_weight", exact_wt, got_wt
                )
            )
            return diffs

    return diffs


# ---------------------------------------------------------------------------
# Group 5: Spanning Trees & Min-Cost Flow (_check_mst_mincost)
# ---------------------------------------------------------------------------


def _exact_fraction_det(M_in: list[list[Fraction]]) -> Fraction:
    """Exact rational determinant via Gauss elimination over Q (for ``n <= 6``)."""
    k = len(M_in)
    if k == 0:
        return Fraction(1)
    M = [row[:] for row in M_in]
    det = Fraction(1)
    for col in range(k):
        piv = -1
        for r in range(col, k):
            if M[r][col] != 0:
                piv = r
                break
        if piv == -1:
            return Fraction(0)
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, k):
            if M[r][col] != 0:
                fac = M[r][col] / pv
                for c in range(col, k):
                    M[r][c] -= fac * M[col][c]
    return det


def _ref_number_of_spanning_trees(
    G: nx.Graph,
    nodes: list[Any],
    weight: str | None,
    *,
    root: Any | None = None,
) -> Fraction:
    """Exact Kirchhoff/Tutte ``Fraction`` oracle (trees for ``n <= 5``, exact det for ``n == 6``)."""
    n = len(nodes)
    if n <= 1:
        return Fraction(1)
    is_dir = G.is_directed()
    idx = {u: i for i, u in enumerate(nodes)}

    # Sum parallel non-loop edge weights exactly.
    edge_wts: dict[tuple[int, int], Fraction] = {}
    for u, v, _, d in _iter_edges(G):
        if u == v:
            continue
        iu, iv = idx[u], idx[v]
        w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
        if is_dir:
            edge_wts[(iu, iv)] = edge_wts.get((iu, iv), Fraction(0)) + w
        else:
            a, b = (iu, iv) if iu < iv else (iv, iu)
            edge_wts[(a, b)] = edge_wts.get((a, b), Fraction(0)) + w

    if n <= 5:
        if not is_dir:
            elist = list(edge_wts.items())
            total = Fraction(0)
            for comb in itertools.combinations(elist, n - 1):
                # Union-find connectivity check.
                parent = list(range(n))

                def _find(x: int) -> int:
                    while parent[x] != x:
                        parent[x] = parent[parent[x]]
                        x = parent[x]
                    return x

                prod = Fraction(1)
                ok = True
                for (a, b), w_e in comb:
                    ra, rb = _find(a), _find(b)
                    if ra == rb:
                        ok = False
                        break
                    parent[ra] = rb
                    prod *= w_e
                if ok:
                    total += prod
            return total

        # Directed: spanning out-arborescences from root.
        assert root is not None
        r_idx = idx[root]
        non_roots = [i for i in range(n) if i != r_idx]
        in_opts: list[list[tuple[int, Fraction]]] = []
        for v_i in non_roots:
            opts = [(u_i, w_e) for (u_i, tgt), w_e in edge_wts.items() if tgt == v_i]
            if not opts:
                return Fraction(0)
            in_opts.append(opts)
        total_dir = Fraction(0)
        for choice in itertools.product(*in_opts):
            # Verify acyclicity: every non-root must reach r_idx by following chosen parents.
            par_map = {v_i: choice[pos][0] for pos, v_i in enumerate(non_roots)}
            acyclic = True
            for v_i in non_roots:
                cur = v_i
                steps = 0
                while cur != r_idx:
                    cur = par_map[cur]
                    steps += 1
                    if steps > n:
                        acyclic = False
                        break
                if not acyclic:
                    break
            if acyclic:
                prod = Fraction(1)
                for _, w_e in choice:
                    prod *= w_e
                total_dir += prod
        return total_dir

    # n >= 6: exact Fraction cofactor determinant.
    if is_dir:
        assert root is not None
        order = [idx[root]] + [i for i in range(n) if i != idx[root]]
        pos_map = {old: new for new, old in enumerate(order)}
        L_f = [[Fraction(0) for _ in range(n)] for _ in range(n)]
        for (u_i, v_i), w_e in edge_wts.items():
            pu, pv = pos_map[u_i], pos_map[v_i]
            L_f[pu][pv] -= w_e
            L_f[pv][pv] += w_e
        return _exact_fraction_det([row[1:] for row in L_f[1:]])

    L_u = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for (a, b), w_e in edge_wts.items():
        L_u[a][b] -= w_e
        L_u[b][a] -= w_e
        L_u[a][a] += w_e
        L_u[b][b] += w_e
    return _exact_fraction_det([row[1:] for row in L_u[1:]])


def _check_mst_mincost(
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
    well_bounded = float(meta["max_abs_w"]) < 1e100
    is_dec_flt_mix = bool(meta["has_decimal"] and meta["has_float"])

    # 1. number_of_spanning_trees
    if n == 0:
        disc = _expect_exc(
            case,
            "number_of_spanning_trees[empty]",
            nx.NetworkXPointlessConcept,
            lambda: nx.number_of_spanning_trees(G),
        )
        if disc is not None:
            diffs.append(disc)
        return diffs

    if not meta["has_nonfinite"]:
        nst_w_opts: list[str | None] = [None] if w_key is None else [w_key]
        if w_key is not None and (case.case_index < 10 or meta["has_none_decoy"]):
            nst_w_opts.append(None)
        if is_dir and case.case_index < 18:
            disc = _expect_exc(
                case,
                "number_of_spanning_trees[directed_no_root]",
                nx.NetworkXError,
                lambda: nx.number_of_spanning_trees(G),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs

        for w_opt in nst_w_opts:
            root_arg = nodes[0] if is_dir else None
            exact_nst = _ref_number_of_spanning_trees(G, nodes, w_opt, root=root_arg)
            try:
                got_nst = nx.number_of_spanning_trees(G, root=root_arg, weight=w_opt)
            except Exception as exc:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"number_of_spanning_trees[w={w_opt}]",
                        float(exact_nst)
                        if abs(exact_nst) <= _FLOAT64_MAX_FRAC
                        else "inf",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                return diffs
            if abs(exact_nst) > _FLOAT64_MAX_FRAC:
                if not (math.isinf(got_nst) and (got_nst > 0) == (exact_nst > 0)):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"number_of_spanning_trees_inf[w={w_opt}]",
                            float("inf") if exact_nst > 0 else float("-inf"),
                            got_nst,
                        )
                    )
                    return diffs
            else:
                exp_f = float(exact_nst)
                eff_max_w = 1.0 if w_opt is None else float(meta["max_abs_w"])
                if exact_nst == 0 and not meta["has_negative"]:
                    abs_t = 1e-9
                elif eff_max_w < 1e100:
                    scale_pow = max(1.0, eff_max_w) ** max(1, n - 1)
                    abs_t = (
                        1e-11 * scale_pow
                        if scale_pow < 1e150
                        else 1e-7 * max(1.0, abs(exp_f))
                    )
                else:
                    abs_t = 1e-7 * max(1.0, abs(exp_f))
                if not math.isclose(float(got_nst), exp_f, rel_tol=1e-6, abs_tol=abs_t):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"number_of_spanning_trees[w={w_opt}]",
                            exp_f,
                            got_nst,
                        )
                    )
                    return diffs

    # 2. random_spanning_tree (undirected, n >= 1)
    if not is_dir and (
        case.case_index < 10
        or case.case_index in (11, 13, 17)
        or case.case_index % 5 == 0
    ):
        if n == 1:
            T_1 = nx.random_spanning_tree(
                G, weight=w_key, seed=case.seed + case.case_index
            )
            if not nx.is_tree(T_1) or set(T_1.nodes()) != set(nodes):
                diffs.append(
                    _make_discrepancy(
                        case, "random_spanning_tree[n=1]", set(nodes), set(T_1)
                    )
                )
                return diffs
        elif not nx.is_connected(G):
            disc = _expect_exc(
                case,
                "random_spanning_tree[disconnected]",
                nx.NetworkXError,
                lambda: nx.random_spanning_tree(G, weight=w_key, seed=case.seed),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
        else:
            # Inspect non-loop edge weights (self-loops are ignored by random_spanning_tree).
            nonloop_ws: list[tuple[Any, Any, Any, float | None]] = []
            bad_nonloop = False
            for u, v, k, d in _iter_edges(G):
                if u == v:
                    continue
                raw_w = 1.0 if w_key is None else d.get(w_key, 1.0)
                if not _is_finite(raw_w):
                    bad_nonloop = True
                    nonloop_ws.append((u, v, k, None))
                else:
                    fw = _safe_float(raw_w)
                    if fw < 0.0:
                        bad_nonloop = True
                    nonloop_ws.append((u, v, k, fw))

            if bad_nonloop:
                disc = _expect_exc(
                    case,
                    "random_spanning_tree[invalid_wt]",
                    ValueError,
                    lambda: nx.random_spanning_tree(
                        G, weight=w_key, multiplicative=True, seed=case.seed
                    ),
                )
                if disc is not None:
                    diffs.append(disc)
                    return diffs
            else:
                pos_H = nx.Graph()
                pos_H.add_nodes_from(nodes)
                has_pos_edge = False
                for u, v, _, fw_opt in nonloop_ws:
                    if fw_opt is not None and fw_opt > 0.0:
                        pos_H.add_edge(u, v)
                        has_pos_edge = True
                mult_valid = nx.is_connected(pos_H)

                if mult_valid:
                    T_m = nx.random_spanning_tree(
                        G,
                        weight=w_key,
                        multiplicative=True,
                        seed=case.seed + case.case_index,
                    )
                    if not nx.is_tree(T_m) or set(T_m.nodes()) != set(nodes):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "random_spanning_tree[mult]_is_tree",
                                "spanning tree",
                                list(T_m.edges()),
                            )
                        )
                        return diffs
                    for u_t, v_t, k_t, _ in _iter_edges(T_m):
                        if not _has_edge(G, u_t, v_t, k_t):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    "random_spanning_tree[mult]_edge_in_G",
                                    "edge+key in G",
                                    (u_t, v_t, k_t),
                                )
                            )
                            return diffs
                        if w_key is not None:
                            ew = _safe_float(_edge_weight_attr(G, u_t, v_t, k_t, w_key))
                            if ew <= 0.0:
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        "random_spanning_tree[mult]_pos_wt",
                                        "> 0",
                                        ew,
                                    )
                                )
                                return diffs
                else:
                    disc = _expect_exc(
                        case,
                        "random_spanning_tree[mult_zero_total]",
                        ValueError,
                        lambda: nx.random_spanning_tree(
                            G, weight=w_key, multiplicative=True, seed=case.seed
                        ),
                    )
                    if disc is not None:
                        diffs.append(disc)
                        return diffs

                # Additive mode (selected curated cases or idx % 15 == 0 for runtime budget).
                if case.case_index in (4, 5, 11) or case.case_index % 15 == 0:
                    if has_pos_edge:
                        T_a = nx.random_spanning_tree(
                            G,
                            weight=w_key,
                            multiplicative=False,
                            seed=case.seed + case.case_index + 1,
                        )
                        if not nx.is_tree(T_a) or set(T_a.nodes()) != set(nodes):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    "random_spanning_tree[add]_is_tree",
                                    "spanning tree",
                                    list(T_a.edges()),
                                )
                            )
                            return diffs
                        for u_t, v_t, k_t, _ in _iter_edges(T_a):
                            if not _has_edge(G, u_t, v_t, k_t):
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        "random_spanning_tree[add]_edge_in_G",
                                        "edge+key in G",
                                        (u_t, v_t, k_t),
                                    )
                                )
                                return diffs
                    else:
                        disc = _expect_exc(
                            case,
                            "random_spanning_tree[add_zero_total]",
                            ValueError,
                            lambda: nx.random_spanning_tree(
                                G, weight=w_key, multiplicative=False, seed=case.seed
                            ),
                        )
                        if disc is not None:
                            diffs.append(disc)
                            return diffs

    # 3. network_simplex + cost_of_flow on directed finite homogeneous bounded instances.
    if is_dir and not meta["has_nonfinite"] and not is_dec_flt_mix and well_bounded:
        cls_dir = nx.MultiDiGraph if is_multi else nx.DiGraph
        H_parent: nx.Graph = cls_dir()
        H_parent.add_nodes_from(nodes)
        demands: dict[Any, int] = {u: 0 for u in nodes}
        seed_cost_frac = Fraction(0)
        cap_map: dict[tuple[Any, Any, Any], int] = {}
        wt_frac_map: dict[tuple[Any, Any, Any], Fraction] = {}

        for idx_e, (u, v, k, d) in enumerate(_iter_edges(G)):
            w_raw: Any = 1 if w_key is None else d.get(w_key, 1)
            cap = 4 + (idx_e % 3)
            seed_f = 1 if (u != v and idx_e % 2 == 0) else 0
            if u != v:
                demands[u] -= seed_f
                demands[v] += seed_f
                seed_cost_frac += Fraction(seed_f) * _to_fraction(w_raw)
            e_dict: dict[Any, Any] = {"weight": w_raw, "capacity": cap}
            if meta["has_none_decoy"]:
                e_dict[None] = 99
            if isinstance(H_parent, nx.MultiDiGraph):
                ek = H_parent.add_edge(u, v, key=k)
                H_parent[u][v][ek].update(e_dict)
                cap_map[(u, v, ek)] = cap
                wt_frac_map[(u, v, ek)] = _to_fraction(w_raw)
            else:
                H_parent.add_edge(u, v)
                H_parent[u][v].update(e_dict)
                cap_map[(u, v, None)] = cap
                wt_frac_map[(u, v, None)] = _to_fraction(w_raw)

        for u, dem in demands.items():
            H_parent.nodes[u]["demand"] = dem

        # Wrap in an edge-filtered view when the case uses a view mode.
        H_flow: nx.Graph = H_parent
        if meta["view_mode"] != "none" and n >= 2:
            if isinstance(H_parent, nx.MultiDiGraph):
                decoy_k = H_parent.add_edge(
                    nodes[0], nodes[-1], weight=999, capacity=999, _drop=True
                )

                def _keep_fm(u: Any, v: Any, k: Any) -> bool:
                    return not bool(H_parent[u][v][k].get("_drop", False))

                H_flow = nx.subgraph_view(H_parent, filter_edge=_keep_fm)
                assert decoy_k is not None
            elif not H_parent.has_edge(nodes[0], nodes[-1]):
                H_parent.add_edge(
                    nodes[0], nodes[-1], weight=999, capacity=999, _drop=True
                )

                def _keep_fs(u: Any, v: Any) -> bool:
                    return not bool(H_parent[u][v].get("_drop", False))

                H_flow = nx.subgraph_view(H_parent, filter_edge=_keep_fs)

        flow_cost, flow_dict = nx.network_simplex(
            H_flow, demand="demand", capacity="capacity", weight="weight"
        )
        cof = nx.cost_of_flow(H_flow, flow_dict, weight="weight")
        if not _num_close(cof, flow_cost, rel_tol=1e-9, abs_tol=1e-12):
            diffs.append(
                _make_discrepancy(case, "cost_of_flow_vs_simplex", flow_cost, cof)
            )
            return diffs

        # Exact Fraction verification of flow conservation, capacities, cost, and self-loops.
        net_in: dict[Any, Fraction] = {u: Fraction(0) for u in nodes}
        exact_cost = Fraction(0)
        for u, v, k, _ in _iter_edges(H_flow):
            f_val = flow_dict[u][v][k] if is_multi else flow_dict[u][v]
            f_frac = _to_fraction(f_val)
            cap_e = cap_map[(u, v, k)]
            if f_frac < 0 or f_frac > cap_e:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"network_simplex_cap({u!r},{v!r},{k!r})",
                        f"[0, {cap_e}]",
                        f_val,
                    )
                )
                return diffs
            w_f = wt_frac_map[(u, v, k)]
            exact_cost += f_frac * w_f
            if u == v:
                if w_f < 0 and f_frac != cap_e:
                    diffs.append(
                        _make_discrepancy(
                            case, "network_simplex_neg_selfloop_sat", cap_e, f_val
                        )
                    )
                    return diffs
                if w_f > 0 and f_frac != 0:
                    diffs.append(
                        _make_discrepancy(
                            case, "network_simplex_pos_selfloop_zero", 0, f_val
                        )
                    )
                    return diffs
            else:
                net_in[u] -= f_frac
                net_in[v] += f_frac

        for u in nodes:
            if net_in[u] != demands[u]:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"network_simplex_conservation({u!r})",
                        demands[u],
                        net_in[u],
                    )
                )
                return diffs

        if _to_fraction(flow_cost) != exact_cost:
            diffs.append(
                _make_discrepancy(
                    case, "network_simplex_exact_cost", exact_cost, flow_cost
                )
            )
            return diffs
        if exact_cost > seed_cost_frac:
            diffs.append(
                _make_discrepancy(
                    case,
                    "network_simplex_opt_bound",
                    f"<= {seed_cost_frac}",
                    exact_cost,
                )
            )
            return diffs

    return diffs


# ---------------------------------------------------------------------------
# Suite Entry Point
# ---------------------------------------------------------------------------


def check_hardened_matrix_iso(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run all 5 combinatorial oracle groups on ``case``."""
    G = case.graph
    nodes = list(G.nodes())
    w_key = _str_weight_arg(case)
    meta = case.extra

    diffs: list[OracleDiscrepancy] = []
    diffs.extend(_check_convert_matrix(case, G, nodes, w_key, meta))
    diffs.extend(_check_linalg(case, G, nodes, w_key, meta))
    diffs.extend(_check_isomorphism(case, G, nodes, meta))
    diffs.extend(_check_structure_community(case, G, nodes, w_key, meta))
    diffs.extend(_check_mst_mincost(case, G, nodes, w_key, meta))
    return diffs
