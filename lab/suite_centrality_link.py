"""Differential fuzzing & mathematical oracle Suite #8: Centrality & Link Analysis."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from heapq import heappop, heappush
from typing import Any

import numpy as np
import scipy as sp

import networkx as nx
from lab.generators import (
    GRAPH_CLASSES,
    NODE_KINDS,
    GraphCase,
    _add_edges_topology,
    _group_edge_bundles,
    _iter_edge_dicts,
    make_callable_weight,
    make_nodes,
    resolve_edge_weight,
)
from lab.oracles import (
    FLOAT_ABS_TOL,
    FLOAT_TOL,
    OracleDiscrepancy,
    _is_finite,
    _is_inf,
    _is_nan,
    _is_pos_inf,
    _make_discrepancy,
    _num_close,
    _to_fraction,
)
from networkx.algorithms.link_analysis import hits_alg, pagerank_alg

__all__ = [
    "generate_centrality_link_cases",
    "check_centrality_link",
]


# ---------------------------------------------------------------------------
# Case Generator
# ---------------------------------------------------------------------------


def _build_topology_cl(
    G: nx.Graph,
    nodes: list[Any],
    topology: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Populate edges for Suite #8 topologies (``n <= 6``)."""
    n = len(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    if topology == "two_node_edge":
        G.add_nodes_from(nodes)
        if n >= 2:
            reps = rng.randint(2, 3) if is_multi else 1
            for _ in range(reps):
                G.add_edge(nodes[0], nodes[1])
            if is_dir and rng.random() < 0.65:
                for _ in range(rng.randint(1, 2) if is_multi else 1):
                    G.add_edge(nodes[1], nodes[0])
            if rng.random() < 0.55:
                G.add_edge(nodes[0], nodes[0])
        return {}

    if topology == "strongly_connected":
        G.add_nodes_from(nodes)
        if n == 1:
            G.add_edge(nodes[0], nodes[0])
            return {"strongly_connected": True}
        if n >= 2:
            # Guaranteed Hamiltonian cycle (or edge for n=2) -> strongly connected.
            for i in range(n):
                u = nodes[i]
                v = nodes[(i + 1) % n]
                reps = rng.randint(1, 3) if is_multi else 1
                for _ in range(reps):
                    G.add_edge(u, v)
                if not is_dir and n == 2:
                    break
            p = rng.uniform(0.25, 0.65)
            for i in range(n):
                j_start = 0 if is_dir else i + 1
                for j in range(j_start, n):
                    if i == j or j == (i + 1) % n or (not is_dir and i == (j + 1) % n):
                        continue
                    if rng.random() < p:
                        reps = rng.randint(1, 2) if is_multi else 1
                        for _ in range(reps):
                            G.add_edge(nodes[i], nodes[j])
            if rng.random() < 0.45:
                u = rng.choice(nodes)
                for _ in range(rng.randint(1, 2) if is_multi else 1):
                    G.add_edge(u, u)
        return {"strongly_connected": True}

    return _add_edges_topology(G, nodes, topology, rng, max_parallel=3)


def _assign_centrality_weights(
    G: nx.Graph,
    regime: str,
    rng: random.Random,
    *,
    case_idx: int,
    extra: dict[str, Any],
) -> tuple[str | Callable[..., Any] | None, bool, bool]:
    """Attach edge weights for Suite #8 weight regimes.

    Returns ``(weight_arg, is_callable_hiding, exact_weights)``.
    """
    edges = _iter_edge_dicts(G)
    nodes = list(G.nodes())
    is_multi = G.is_multigraph()

    if regime == "unweighted":
        # Inject decoy `{None: ...}` attributes on curated case 7 and ~35% of
        # unweighted cases to verify unweighted functions ignore None keys.
        if case_idx == 7 or rng.random() < 0.35:
            for _, _, d in edges:
                any_d: dict[Any, Any] = d
                any_d[None] = rng.choice([0, 99, float("nan"), None])
            extra["has_none_key_decoy"] = True
        return None, False, True

    if regime == "pos_int":
        for _, _, d in edges:
            d["weight"] = rng.randint(1, 7)
        return "weight", False, True

    if regime == "pos_float":
        for _, _, d in edges:
            d["weight"] = round(rng.uniform(0.25, 6.0), 3)
        return "weight", False, False

    if regime == "missing_subset":
        for _, _, d in edges:
            if rng.random() < 0.55:
                d["weight"] = rng.randint(1, 6)
        return "weight", False, True

    if regime == "zero_and_pos":
        # On curated case 8, force a zero-weight cut disconnecting node 0 to
        # exercise current-flow zero-conductance disconnection handling.
        if case_idx == 8 and len(nodes) >= 3:
            u0 = nodes[0]
            for u, v, d in edges:
                if u != v and (u == u0 or v == u0):
                    d["weight"] = 0
                else:
                    d["weight"] = rng.randint(1, 6)
            extra["forced_zero_disconnect"] = True
        else:
            for _, _, d in edges:
                d["weight"] = 0 if rng.random() < 0.4 else rng.randint(1, 6)
            if edges and not any(d.get("weight") == 0 for _, _, d in edges):
                edges[0][2]["weight"] = 0
        return "weight", False, True

    if regime == "neg_and_pos":
        if case_idx == 3 and len(nodes) == 1:
            for _, _, d in edges:
                d["weight"] = -3
            return "weight", False, True
        for _, _, d in edges:
            d["weight"] = (
                -rng.randint(1, 4) if rng.random() < 0.4 else rng.randint(1, 6)
            )
        if edges and not any(d["weight"] < 0 for _, _, d in edges):
            edges[0][2]["weight"] = -2
        return "weight", False, True

    if regime == "parallel_cancelling":
        bundles, loops = _group_edge_bundles(G)
        if case_idx == 9 and len(nodes) >= 3 and is_multi:
            # Force all bundles incident to nodes[0] to cancel to 0.
            u0 = nodes[0]
            for u, v, dlist in bundles:
                if u == u0 or v == u0:
                    while len(dlist) < 2:
                        G.add_edge(u, v)
                        dlist = list(G[u][v].values())
                    val = rng.randint(1, 5)
                    dlist[0]["weight"] = val
                    dlist[1]["weight"] = -val
                    for d in dlist[2:]:
                        d["weight"] = 0
                else:
                    for d in dlist:
                        d["weight"] = rng.randint(1, 5)
            for _, d in loops:
                d["weight"] = rng.choice([-2, 0, 2])
            extra["forced_cancelling_disconnect"] = True
        elif case_idx == 4 and len(nodes) == 1 and is_multi:
            while len(loops) < 2:
                G.add_edge(nodes[0], nodes[0])
                _, loops = _group_edge_bundles(G)
            loops[0][1]["weight"] = 3
            loops[1][1]["weight"] = -3
            for _, d in loops[2:]:
                d["weight"] = 0
        else:
            for idx_b, (u, v, dlist) in enumerate(bundles):
                if is_multi and (idx_b == 0 or rng.random() < 0.45):
                    while len(dlist) < 2:
                        G.add_edge(u, v)
                        dlist = list(G[u][v].values())
                    val = rng.randint(1, 5)
                    dlist[0]["weight"] = val
                    dlist[1]["weight"] = -val
                    for d in dlist[2:]:
                        d["weight"] = rng.choice([0, rng.randint(1, 4)])
                else:
                    for d in dlist:
                        d["weight"] = rng.randint(1, 6)
            for _, d in loops:
                d["weight"] = rng.choice([-3, 0, 3])
        return "weight", False, True

    if regime == "nan_none_inf":
        bundles, loops = _group_edge_bundles(G)
        sub_mode = (
            "mixed"
            if case_idx in (13, 14)
            else rng.choice(("none_only", "nan_only", "inf_only", "mixed"))
        )
        extra["nan_none_inf_mode"] = sub_mode
        for idx_b, (u, v, dlist) in enumerate(bundles):
            if is_multi and idx_b == 0 and len(dlist) < 2:
                G.add_edge(u, v)
                dlist = list(G[u][v].values())
            if is_multi and idx_b == 0 and len(dlist) >= 2:
                # Explicitly inject [nan, pos_int] parallel bundle for order invariance.
                dlist[0]["weight"] = None if sub_mode == "none_only" else float("nan")
                dlist[1]["weight"] = rng.randint(1, 5)
                for d in dlist[2:]:
                    d["weight"] = rng.choice([float("nan"), float("inf"), None, 2])
                continue
            for d in dlist:
                r = rng.random()
                if r < 0.45:
                    if sub_mode == "none_only":
                        d["weight"] = None
                    elif sub_mode == "nan_only":
                        d["weight"] = float("nan")
                    elif sub_mode == "inf_only":
                        d["weight"] = rng.choice([float("inf"), float("-inf")])
                    else:
                        d["weight"] = rng.choice(
                            [float("nan"), None, float("inf"), float("-inf")]
                        )
                else:
                    d["weight"] = rng.randint(1, 6)
        if bundles and not any(
            d.get("weight") is None or not _is_finite(d.get("weight", 1))
            for _, _, dl in bundles
            for d in dl
        ):
            bad_val: Any = (
                None
                if sub_mode == "none_only"
                else (float("inf") if sub_mode == "inf_only" else float("nan"))
            )
            bundles[0][2][0]["weight"] = bad_val
        for _, d in loops:
            d["weight"] = rng.choice([1, float("nan"), None, float("inf")])
        return "weight", False, True

    if regime == "decimal_frac_snan":
        # Keep each graph homogeneous (Decimal or Fraction) because Python forbids
        # `Decimal + Fraction` in shortest-path addition.
        use_decimal = case_idx == 15 or rng.random() < 0.65
        extra["exact_num_kind"] = "decimal" if use_decimal else "fraction"
        extra["has_snan"] = False
        if use_decimal:
            for _, _, d in edges:
                d["weight"] = Decimal(rng.randint(1, 12)) / Decimal(4)
            if edges and (case_idx == 15 or rng.random() < 0.55):
                edges[0][2]["weight"] = (
                    Decimal("sNaN")
                    if case_idx == 15
                    else rng.choice(
                        [Decimal("sNaN"), Decimal("NaN"), Decimal("Infinity")]
                    )
                )
                extra["has_snan"] = True
        else:
            for _, _, d in edges:
                d["weight"] = Fraction(rng.randint(1, 10), rng.choice([1, 2, 4]))
        return "weight", False, True

    if regime == "narrow_numpy":
        for _, _, d in edges:
            kind = rng.choice(("uint8", "int8", "int16", "float16", "float32"))
            if kind == "uint8":
                d["weight"] = np.uint8(rng.randint(1, 15))
            elif kind == "int8":
                d["weight"] = np.int8(rng.randint(1, 15))
            elif kind == "int16":
                d["weight"] = np.int16(rng.randint(1, 15))
            elif kind == "float16":
                d["weight"] = np.float16(rng.randint(1, 16) * 0.25)
            else:
                d["weight"] = np.float32(rng.randint(1, 16) * 0.25)
        return "weight", False, True

    if regime == "callable_pos_and_hide":
        for _, _, d in edges:
            if rng.random() < 0.75:
                d["weight"] = rng.randint(1, 6)
            if rng.random() < 0.30:
                d["hidden"] = True
        wf = make_callable_weight(
            is_multi,
            is_directed=G.is_directed(),
            allow_none=True,
            attr="weight",
            default=2,
            scale=1.0,
            offset=0.0,
        )
        return wf, True, True

    raise ValueError(f"Unknown centrality_link weight regime: {regime}")


def generate_centrality_link_cases(
    seed: int = 42,
    n_cases: int = 100,
) -> list[GraphCase]:
    """Generate deterministic centrality & link-analysis differential test cases.

    Curated prefix (18 cases) plus randomized brutal mix up to ``n_cases``,
    all with ``n <= 6`` for exact brute-force and dense linear-algebra oracles.
    """
    rng = random.Random(seed + 70_000)
    cases: list[GraphCase] = []

    # (gtype, topo, nkind, regime, n, wrap_frozen_view)
    curated: list[tuple[str, str, str, str, int, bool]] = [
        ("Graph", "empty", "int", "unweighted", 0, False),
        ("DiGraph", "empty", "opaque", "pos_int", 0, False),
        ("Graph", "singleton", "opaque", "unweighted", 1, False),
        ("DiGraph", "singleton_loop", "mixed", "neg_and_pos", 1, False),
        ("MultiGraph", "singleton_loop", "str", "parallel_cancelling", 1, False),
        ("Graph", "two_node_edge", "opaque", "pos_int", 2, False),
        ("MultiGraph", "two_node_edge", "mixed", "zero_and_pos", 2, True),
        ("Graph", "strongly_connected", "int", "unweighted", 5, False),
        ("Graph", "strongly_connected", "str", "zero_and_pos", 5, False),
        ("MultiGraph", "strongly_connected", "opaque", "parallel_cancelling", 5, False),
        ("MultiGraph", "strongly_connected", "mixed", "pos_int", 5, True),
        ("MultiDiGraph", "dag", "opaque", "pos_float", 6, False),
        ("DiGraph", "strongly_connected", "int", "pos_int", 5, False),
        ("MultiGraph", "combo_brutal", "opaque", "nan_none_inf", 6, False),
        ("MultiDiGraph", "combo_brutal", "mixed", "nan_none_inf", 6, True),
        ("DiGraph", "dag", "str", "decimal_frac_snan", 5, False),
        ("MultiGraph", "strongly_connected", "int", "narrow_numpy", 5, False),
        ("MultiDiGraph", "combo_brutal", "opaque", "callable_pos_and_hide", 6, False),
    ]

    weighted_gtypes = (
        "Graph",
        "DiGraph",
        "MultiGraph",
        "MultiGraph",
        "MultiDiGraph",
        "MultiDiGraph",
    )
    all_topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "two_node_edge",
        "disconnected",
        "combo_brutal",
        "combo_brutal",
        "strongly_connected",
        "strongly_connected",
        "dag",
        "sparse_er",
        "dense_er",
        "parallel",
    )
    all_regimes = (
        "unweighted",
        "pos_int",
        "pos_float",
        "missing_subset",
        "zero_and_pos",
        "neg_and_pos",
        "parallel_cancelling",
        "nan_none_inf",
        "decimal_frac_snan",
        "narrow_numpy",
        "callable_pos_and_hide",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n, wrap_view = curated[idx]
        else:
            gtype = rng.choice(weighted_gtypes)
            topo = rng.choice(all_topos)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(all_regimes)
            wrap_view = rng.random() < 0.10

            if regime == "parallel_cancelling":
                if gtype not in ("MultiGraph", "MultiDiGraph"):
                    gtype = rng.choice(("MultiGraph", "MultiDiGraph"))
                if topo in ("empty", "singleton"):
                    topo = rng.choice(
                        ("parallel", "strongly_connected", "combo_brutal")
                    )
            if topo == "parallel" and gtype not in ("MultiGraph", "MultiDiGraph"):
                gtype = "MultiDiGraph" if gtype == "DiGraph" else "MultiGraph"
            if topo == "dag" and gtype in ("Graph", "MultiGraph"):
                gtype = "DiGraph" if gtype == "Graph" else "MultiDiGraph"
            if regime in ("nan_none_inf", "decimal_frac_snan") and topo in (
                "empty",
                "singleton",
            ):
                topo = rng.choice(("combo_brutal", "strongly_connected", "dag"))

            if topo == "empty":
                n = 0
            elif topo in ("singleton", "singleton_loop"):
                n = 1
            elif topo == "two_node_edge":
                n = 2
            elif topo == "combo_brutal":
                n = rng.randint(5, 6)
            else:
                n = rng.randint(3, 6)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _build_topology_cl(G, nodes, topo, rng)
        w_arg, is_hide, exact = _assign_centrality_weights(
            G, regime, rng, case_idx=idx, extra=extra
        )

        if wrap_view:
            G = nx.freeze(nx.restricted_view(G, [], []))
            extra["frozen_view"] = True

        cases.append(
            GraphCase(
                suite="centrality_link",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg=w_arg,
                weight_is_callable_hiding=is_hide,
                exact_weights=exact,
                extra=extra,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _classify_edge_weights(
    G: nx.Graph,
    weight_key: str | None,
    *,
    ignore_selfloops: bool = False,
) -> tuple[bool, bool, bool, bool, bool]:
    """Classify edge weights under ``weight_key``.

    Returns ``(has_none, has_nonfinite, has_neg, has_zero, all_pos_finite)``.
    """
    if weight_key is None:
        return False, False, False, False, True
    has_none = False
    has_nonfinite = False
    has_neg = False
    has_zero = False
    for u, v, d in _iter_edge_dicts(G):
        if ignore_selfloops and u == v:
            continue
        w = d.get(weight_key, 1)
        if w is None:
            has_none = True
            continue
        if isinstance(w, Decimal):
            if w.is_nan() or w.is_infinite():
                has_nonfinite = True
                continue
            fw = float(w)
        else:
            try:
                fw = float(w)
            except (TypeError, ValueError, OverflowError):
                has_nonfinite = True
                continue
            if not math.isfinite(fw):
                has_nonfinite = True
                continue
        if fw < 0.0:
            has_neg = True
        elif fw == 0.0:
            has_zero = True
    all_pos_finite = not (has_none or has_nonfinite or has_neg or has_zero)
    return has_none, has_nonfinite, has_neg, has_zero, all_pos_finite


def _build_sum_adjacency(
    G: nx.Graph,
    nodes: list[Any],
    weight_key: str | None,
    *,
    ignore_selfloops: bool = False,
) -> np.ndarray:
    """Build dense ``n x n`` float64 adjacency summing parallel edges."""
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    A = np.zeros((n, n), dtype=np.float64)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    for u in nodes:
        iu = idx[u]
        for v, ed in G[u].items():
            if ignore_selfloops and u == v:
                continue
            iv = idx[v]
            if not is_dir and iv < iu:
                continue
            if is_multi:
                if weight_key is None:
                    val = float(len(ed))
                else:
                    val = sum(float(d.get(weight_key, 1.0)) for d in ed.values())
            else:
                val = 1.0 if weight_key is None else float(ed.get(weight_key, 1.0))
            A[iu, iv] = val
            if not is_dir and iu != iv:
                A[iv, iu] = val
    return A


def _dicts_close(
    got: dict[Any, float],
    exp: dict[Any, float],
    *,
    tol: float = FLOAT_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
    vector_norm_scale: bool = False,
) -> str | None:
    """Return mismatch description if two node/edge float dicts disagree.

    When ``vector_norm_scale`` is True (for linear-algebra / iterative vector
    solvers), compares in the ``L_inf`` vector norm against ``tol * max(1, ||exp||_inf)``
    while still enforcing ``FLOAT_ABS_TOL`` if ``exp`` is the exact zero vector.
    """
    if got.keys() != exp.keys():
        return f"keys mismatch: got={set(got.keys())!r}, exp={set(exp.keys())!r}"
    eff_abs_tol = abs_tol
    if vector_norm_scale and exp:
        max_exp = max(abs(float(v)) for v in exp.values() if _is_finite(v))
        if max_exp > 0.0:
            eff_abs_tol = tol * max(1.0, max_exp)
    for k, ev in exp.items():
        gv = got[k]
        if not _num_close(gv, ev, tol=tol, abs_tol=eff_abs_tol):
            return f"key={k!r}: got={gv!r}, exp={ev!r}"
    return None


def _expect_exc(
    case: GraphCase,
    label: str,
    expected: type[BaseException] | tuple[type[BaseException], ...],
    fn: Callable[[], Any],
) -> OracleDiscrepancy | None:
    """Verify ``fn()`` raises an instance of ``expected``."""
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


# ---------------------------------------------------------------------------
# Oracle 1: PageRank (3-way + direct linear-system solve)
# ---------------------------------------------------------------------------


def _check_pagerank(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    solvers: tuple[tuple[str, Callable[..., dict[Any, float]]], ...] = (
        ("pagerank_scipy", pagerank_alg._pagerank_scipy),
        ("pagerank_numpy", pagerank_alg._pagerank_numpy),
        ("pagerank_python", pagerank_alg._pagerank_python),
    )

    if n == 0:
        for name, fn in solvers:
            out = fn(G, weight=w_key)
            if out != {}:
                diffs.append(_make_discrepancy(case, f"{name}[empty]", {}, out))
        return diffs

    has_none, has_nonfinite, _, _, _ = _classify_edge_weights(G, w_key)
    if has_none or has_nonfinite:
        if case.case_index >= 18 and case.case_index % 2 != 0:
            return diffs
        exp_exc: type[BaseException] | tuple[type[BaseException], ...]
        if has_none and has_nonfinite:
            exp_exc = (TypeError, ValueError)
        elif has_none:
            exp_exc = TypeError
        else:
            exp_exc = ValueError
        for name, fn in solvers:

            def _call(f: Callable[..., dict[Any, float]] = fn) -> dict[Any, float]:
                return f(G, weight=w_key)

            disc = _expect_exc(case, f"{name}_invalid_wt", exp_exc, _call)
            if disc is not None:
                diffs.append(disc)
        return diffs

    alpha = 0.85 if (case.case_index < 18 or case.case_index % 5 == 0) else 0.60
    pr_tol = 1e-11 if alpha > 0.70 else 1e-10
    A = _build_sum_adjacency(G, nodes, w_key)
    row_sums = A.sum(axis=1)
    dangling = row_sums == 0.0
    p = np.full(n, 1.0 / n, dtype=np.float64)
    P = np.zeros_like(A)
    for i in range(n):
        if dangling[i]:
            P[i, :] = p
        else:
            P[i, :] = A[i, :] / row_sums[i]
    M = alpha * P + (1.0 - alpha) * np.broadcast_to(p, (n, n))

    # Non-negative effective adjacency => unique strictly positive stationary vector
    # solving (I - alpha * P^T) x = (1 - alpha) * p.
    run_pr_scipy = case.case_index < 18 or (case.case_index % 8 == 0)
    run_pr_py = case.case_index < 18 or (case.case_index % 2 == 0)
    if bool(np.all(A >= 0.0)):
        x_ref = np.linalg.solve(np.eye(n) - alpha * P.T, (1.0 - alpha) * p)
        ref_dict = dict(zip(nodes, map(float, x_ref)))
        checks_pr: list[tuple[str, dict[Any, float]]] = [
            (
                "pagerank_numpy",
                pagerank_alg._pagerank_numpy(G, alpha=alpha, weight=w_key),
            ),
        ]
        if run_pr_py:
            checks_pr.append(
                (
                    "pagerank_python",
                    pagerank_alg._pagerank_python(
                        G, alpha=alpha, tol=pr_tol, max_iter=250, weight=w_key
                    ),
                )
            )
        if run_pr_scipy:
            checks_pr.append(
                (
                    "pagerank_scipy",
                    pagerank_alg._pagerank_scipy(
                        G, alpha=alpha, tol=pr_tol, max_iter=250, weight=w_key
                    ),
                )
            )
        for name, res in checks_pr:
            err = _dicts_close(res, ref_dict, vector_norm_scale=True)
            if err is not None:
                diffs.append(_make_discrepancy(case, f"{name}_vs_direct", "match", err))
                return diffs
            total = sum(res.values())
            if not _num_close(total, 1.0):
                diffs.append(_make_discrepancy(case, f"{name}_prob_sum", 1.0, total))
                return diffs
            if any(v < -FLOAT_ABS_TOL for v in res.values()):
                diffs.append(
                    _make_discrepancy(case, f"{name}_nonneg", ">= 0", min(res.values()))
                )
                return diffs
        return diffs

    # Signed weights: if iterative solvers converge, verify parity and M^T x = x.
    res_map: dict[str, dict[Any, float] | None] = {}
    signed_solvers: list[tuple[str, Callable[..., dict[Any, float]]]] = [
        ("pagerank_python", pagerank_alg._pagerank_python)
    ]
    if run_pr_scipy:
        signed_solvers.append(("pagerank_scipy", pagerank_alg._pagerank_scipy))
    for name, fn in signed_solvers:
        try:
            res = fn(G, alpha=alpha, tol=1e-11, max_iter=35, weight=w_key)
        except nx.PowerIterationFailedConvergence:
            res_map[name] = None
        else:
            if not all(math.isfinite(v) for v in res.values()):
                diffs.append(
                    _make_discrepancy(case, f"{name}_signed_finite", "finite", res)
                )
                return diffs
            xv = np.array([res[u] for u in nodes], dtype=np.float64)
            resid = float(np.max(np.abs(M.T @ xv - xv)))
            scale = max(1.0, float(np.max(np.abs(xv))))
            if resid > FLOAT_TOL * scale:
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_signed_fixedpt", f"<= {FLOAT_TOL}", resid / scale
                    )
                )
                return diffs
            res_map[name] = res
    pr_sp = res_map.get("pagerank_scipy")
    pr_py = res_map.get("pagerank_python")
    if pr_sp is not None and pr_py is not None:
        err = _dicts_close(pr_sp, pr_py, vector_norm_scale=True)
        if err is not None:
            diffs.append(
                _make_discrepancy(case, "pagerank_signed_scipy_vs_py", "match", err)
            )
    return diffs


# ---------------------------------------------------------------------------
# Oracle 2: HITS (4-way + dense SVD + eigen-residual)
# ---------------------------------------------------------------------------


def _hits_eigen_residual(M: np.ndarray, v: np.ndarray) -> float:
    """Return relative Rayleigh eigen-residual ``||Mv - lam v||_inf / denom``."""
    vnorm2 = float(v @ v)
    if vnorm2 == 0.0:
        return 0.0
    mv = M @ v
    lam = float((v @ mv) / vnorm2)
    denom = max(1.0, abs(lam) * float(np.max(np.abs(v))))
    return float(np.max(np.abs(mv - lam * v))) / denom


def _check_hits(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    if case.case_index >= 18 and case.case_index % 2 != 0 and n >= 2:
        return diffs

    def _run_all(
        normalized: bool,
        *,
        max_iter: int = 350,
        include_svd: bool = True,
        include_power: bool = True,
        include_python: bool = True,
    ) -> list[tuple[str, Callable[[], Any]]]:
        calls: list[tuple[str, Callable[[], Any]]] = [
            ("hits_numpy", lambda: hits_alg._hits_numpy(G, normalized=normalized)),
        ]
        if include_svd:
            calls.append(
                (
                    "hits_svd",
                    lambda: nx.hits(
                        G,
                        max_iter=max_iter,
                        tol=1e-11,
                        normalized=normalized,
                        method="svd",
                    ),
                )
            )
        if include_power:
            calls.append(
                (
                    "hits_power",
                    lambda: nx.hits(
                        G,
                        max_iter=max_iter,
                        tol=1e-11,
                        normalized=normalized,
                        method="power_iteration",
                    ),
                )
            )
        if include_python:
            calls.append(
                (
                    "hits_python",
                    lambda: hits_alg._hits_python(
                        G, max_iter=max_iter, tol=1e-11, normalized=normalized
                    ),
                )
            )
        return calls

    if n == 0:
        for norm in (True, False):
            for name, call in _run_all(norm):
                out = call()
                if out != ({}, {}):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{name}[empty,norm={norm}]", ({}, {}), out
                        )
                    )
        return diffs

    has_none, has_nonfinite, _, _, _ = _classify_edge_weights(G, "weight")
    if has_none or has_nonfinite:
        exp_exc: type[BaseException] | tuple[type[BaseException], ...]
        if has_none and has_nonfinite:
            exp_exc = (TypeError, ValueError)
        elif has_none:
            exp_exc = TypeError
        else:
            exp_exc = ValueError
        for name, call in _run_all(True):
            disc = _expect_exc(case, f"{name}_invalid_wt", exp_exc, call)
            if disc is not None:
                diffs.append(disc)
        return diffs

    A = _build_sum_adjacency(G, nodes, "weight")
    if not np.any(A):
        zeros = dict.fromkeys(nodes, 0.0)
        for norm in (True, False):
            for name, call in _run_all(norm):
                out = call()
                if out != (zeros, zeros):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{name}[zeroA,norm={norm}]", (zeros, zeros), out
                        )
                    )
                    return diffs
        return diffs

    # N == 1 nonzero self-loop (including negative self-loop).
    if n == 1:
        u0 = nodes[0]
        w0 = float(A[0, 0])
        for name, call in _run_all(True):
            h, a = call()
            if h != {u0: 1.0} or a != {u0: 1.0}:
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}[n1,norm=True]", ({u0: 1.0}, {u0: 1.0}), (h, a)
                    )
                )
                return diffs
        exp_a = -1.0 if w0 < 0.0 else 1.0
        for name, call in _run_all(False):
            h, a = call()
            if not (_num_close(h[u0], 1.0) and _num_close(a[u0], exp_a)):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{name}[n1,norm=False,w={w0}]",
                        ({u0: 1.0}, {u0: exp_a}),
                        (h, a),
                    )
                )
                return diffs
        return diffs

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s0 = float(s[0])
    s1 = float(s[1]) if len(s) > 1 else 0.0
    ratio_sq = (s1 / s0) ** 2 if s0 > 0.0 else 1.0
    unique_dom = (s0 - s1) > 1e-6 * s0
    iter_budget = 80 if case.case_index < 18 else 55
    fast_power_conv = ratio_sq <= 0.52
    nonneg_A = bool(np.all(A >= 0.0))
    u0_vec = np.abs(U[:, 0])
    v0_vec = np.abs(Vt[0, :])
    H_mat = A @ A.T
    A_mat = A.T @ A

    norms_hits: tuple[bool, ...] = (
        (True, False)
        if (case.case_index in (5, 10, 12, 16) or case.case_index % 10 == 0)
        else (True,)
    )
    for norm in norms_hits:
        run_svd = case.case_index < 18 or (case.case_index % 5 == 0)
        run_py = case.case_index < 18 or (norm and case.case_index % 2 == 0)
        run_pow = (case.case_index < 18 and (norm or case.case_index in (5, 10))) or (
            norm and case.case_index % 10 == 0
        )
        for name, call in _run_all(
            norm,
            max_iter=iter_budget,
            include_svd=run_svd,
            include_power=run_pow,
            include_python=run_py,
        ):
            try:
                h_d, a_d = call()
            except (nx.PowerIterationFailedConvergence, ZeroDivisionError) as exc:
                if nonneg_A and (name == "hits_numpy" or fast_power_conv):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{name}[norm={norm}]_unexpected_fail",
                            "converged",
                            f"raised {type(exc).__name__}: {exc}",
                        )
                    )
                    return diffs
                continue

            hv = np.array([h_d[u] for u in nodes], dtype=np.float64)
            av = np.array([a_d[u] for u in nodes], dtype=np.float64)
            if not (np.all(np.isfinite(hv)) and np.all(np.isfinite(av))):
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}[norm={norm}]_finite", "finite", (h_d, a_d)
                    )
                )
                return diffs

            if norm:
                if not (
                    _num_close(float(hv.sum()), 1.0)
                    and _num_close(float(av.sum()), 1.0)
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{name}[norm=True]_sum1",
                            (1.0, 1.0),
                            (float(hv.sum()), float(av.sum())),
                        )
                    )
                    return diffs

            rh = _hits_eigen_residual(H_mat, hv)
            ra = _hits_eigen_residual(A_mat, av)
            if rh > FLOAT_TOL or ra > FLOAT_TOL:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"{name}[norm={norm}]_eigen_resid",
                        f"<= {FLOAT_TOL}",
                        (rh, ra),
                    )
                )
                return diffs

            if nonneg_A and unique_dom:
                if norm:
                    h_ref = dict(zip(nodes, map(float, u0_vec / u0_vec.sum())))
                    a_ref = dict(zip(nodes, map(float, v0_vec / v0_vec.sum())))
                    err_h = _dicts_close(h_d, h_ref, vector_norm_scale=True)
                    err_a = _dicts_close(a_d, a_ref, vector_norm_scale=True)
                    if err_h is not None or err_a is not None:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{name}[norm=True]_vs_svd",
                                "match dense SVD",
                                f"h={err_h}, a={err_a}",
                            )
                        )
                        return diffs
                elif name == "hits_svd":
                    sign = 1.0 if float(av @ v0_vec) >= 0.0 else -1.0
                    a_exp = sign * v0_vec
                    h_exp = A @ a_exp
                    err_h = _dicts_close(
                        h_d, dict(zip(nodes, map(float, h_exp))), vector_norm_scale=True
                    )
                    err_a = _dicts_close(
                        a_d, dict(zip(nodes, map(float, a_exp))), vector_norm_scale=True
                    )
                    if err_h is not None or err_a is not None:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "hits_svd[norm=False]_vs_svd",
                                "match dense SVD",
                                f"h={err_h}, a={err_a}",
                            )
                        )
                        return diffs
                else:
                    h_ref = dict(zip(nodes, map(float, u0_vec / np.max(u0_vec))))
                    a_ref = dict(zip(nodes, map(float, v0_vec / np.max(v0_vec))))
                    err_h = _dicts_close(h_d, h_ref, vector_norm_scale=True)
                    err_a = _dicts_close(a_d, a_ref, vector_norm_scale=True)
                    if err_h is not None or err_a is not None:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{name}[norm=False]_vs_svd",
                                "match dense SVD",
                                f"h={err_h}, a={err_a}",
                            )
                        )
                        return diffs
    return diffs


# ---------------------------------------------------------------------------
# Oracle 3: Betweenness, Edge-Betweenness, Subset, Group (Brute-Force n <= 6)
# ---------------------------------------------------------------------------


def _effective_sp_adj_cl(
    G: nx.Graph,
    nodes: list[Any],
    weight_arg: str | Callable[..., Any] | None,
) -> dict[Any, dict[Any, Any]]:
    """Build effective shortest-path adjacency ignoring ``None`` and ``NaN`` weights."""
    adj: dict[Any, dict[Any, Any]] = {u: {} for u in nodes}
    for u in nodes:
        for v in G[u]:
            w = resolve_edge_weight(
                G, u, v, weight_arg, default=1, agg="min", ignore_nan=True
            )
            if w is not None:
                adj[u][v] = w
    return adj


def _ref_dijkstra_dists(
    nodes: list[Any],
    eff_adj: dict[Any, dict[Any, Any]],
    source: Any,
    *,
    exact: bool,
) -> dict[Any, Any]:
    """Independent Dijkstra shortest-path lengths for non-negative finite/+inf weights."""
    dist: dict[Any, Any] = {}
    c = 0
    zero: Any = Fraction(0) if exact else 0.0
    heap: list[tuple[Any, int, Any]] = [(zero, 0, source)]
    while heap:
        d, _, u = heappop(heap)
        if u in dist:
            continue
        dist[u] = d
        for v, w in eff_adj[u].items():
            if v in dist:
                continue
            if _is_pos_inf(w):
                nd: Any = float("inf")
            elif exact:
                nd = d + _to_fraction(w) if not _is_inf(d) else float("inf")
            else:
                nd = float(d) + float(w)
            c += 1
            heappush(heap, (nd, c, v))
    return dist


def _ref_all_shortest_paths_bf(
    nodes: list[Any],
    eff_adj: dict[Any, dict[Any, Any]],
    *,
    exact: bool,
) -> tuple[dict[tuple[Any, Any], list[tuple[Any, ...]]], bool]:
    """Brute-force enumerate all shortest simple paths for every ``(s, t)`` on ``n <= 6``.

    Returns ``(paths_map, has_float_near_tie)``.
    """
    all_dists: dict[Any, dict[Any, Any]] = {}
    for s in nodes:
        all_dists[s] = _ref_dijkstra_dists(nodes, eff_adj, s, exact=exact)

    paths_map: dict[tuple[Any, Any], list[tuple[Any, ...]]] = {}
    has_near_tie = False

    conv_adj: dict[Any, list[tuple[Any, Any]]] = {}
    for u in nodes:
        row: list[tuple[Any, Any]] = []
        for v, w in eff_adj[u].items():
            if u == v:
                continue
            row.append((v, _to_fraction(w) if exact else float(w)))
        conv_adj[u] = row

    zero: Any = Fraction(0) if exact else 0.0
    for s in nodes:
        ds = all_dists[s]
        for t in nodes:
            if s == t or t not in ds:
                continue
            opt = ds[t]
            found: list[tuple[Any, ...]] = []
            visited = {s}
            stack = [s]

            def dfs(u: Any, cur: Any) -> None:
                nonlocal has_near_tie
                for v, w in conv_adj[u]:
                    if v in visited:
                        continue
                    nxt = cur + w
                    if not exact and nxt > opt + 1e-11:
                        continue
                    if exact and nxt > opt:
                        continue
                    if v == t:
                        if exact or nxt == opt:
                            if nxt == opt:
                                found.append((*stack, t))
                        elif abs(nxt - opt) <= 1e-11 * max(1.0, abs(opt)):
                            has_near_tie = True
                    else:
                        visited.add(v)
                        stack.append(v)
                        dfs(v, nxt)
                        stack.pop()
                        visited.remove(v)

            dfs(s, zero)
            paths_map[(s, t)] = found
    return paths_map, has_near_tie


def _reverse_parallel_order(G: nx.Graph) -> nx.Graph:
    """Create a copy of MultiGraph/MultiDiGraph with reversed parallel edge order."""
    H: nx.Graph = nx.MultiDiGraph() if G.is_directed() else nx.MultiGraph()
    H.add_nodes_from(G.nodes(data=True))
    is_dir = G.is_directed()
    seen_pairs: set[Any] = set()
    for u in G:
        for v, kd in G[u].items():
            pair_key: Any = (u, v) if is_dir else frozenset((u, v))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            for _, attr in reversed(list(kd.items())):
                k = H.add_edge(u, v)
                H[u][v][k].update(attr)
    return H


def _check_betweenness_family(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    w_arg = case.weight_arg
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    eff_adj = _effective_sp_adj_cl(G, nodes, w_arg)
    all_eff_pos_finite = all(
        _is_finite(w) and float(w) > 0.0
        for nbrs in eff_adj.values()
        for w in nbrs.values()
    )
    if not all_eff_pos_finite:
        return diffs

    exact = case.exact_weights
    if exact:
        for nbrs in eff_adj.values():
            for w in nbrs.values():
                if not isinstance(w, (int, float, Decimal, Fraction, np.number)):
                    exact = False
                    break

    paths_map, has_near_tie = _ref_all_shortest_paths_bf(nodes, eff_adj, exact=exact)
    if has_near_tie:
        return diffs

    # 1. Node betweenness: endpoints=False/True x normalized=False/True
    is_curated = case.case_index < 18
    norm_modes: tuple[bool, ...] = (
        (False, True) if is_curated else ((case.case_index % 2 == 0),)
    )
    ep_modes: tuple[bool, ...] = (
        (False, True) if is_curated else ((case.case_index % 2 == 1),)
    )
    for endpoints in ep_modes:
        raw_node: dict[Any, float] = dict.fromkeys(nodes, 0.0)
        for (_, _), plist in paths_map.items():
            sig = len(plist)
            if sig == 0:
                continue
            inv_sig = 1.0 / sig
            for p in plist:
                span = p if endpoints else p[1:-1]
                for v in span:
                    raw_node[v] += inv_sig
        for normalized in norm_modes:
            got = nx.betweenness_centrality(
                G, normalized=normalized, weight=w_arg, endpoints=endpoints
            )
            N_eff = n if endpoints else n - 1
            if N_eff < 2:
                scale = 1.0
            elif normalized:
                scale = 1.0 / (N_eff * (N_eff - 1))
            else:
                scale = 1.0 if is_dir else 0.5
            exp = {v: val * scale for v, val in raw_node.items()}
            err = _dicts_close(got, exp)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"betweenness(ep={endpoints},norm={normalized})",
                        "match brute-force",
                        err,
                    )
                )
                return diffs

    # 2. Edge betweenness (full + MultiGraph parallel key-sum conservation)
    raw_edge: dict[Any, float] = {}
    for (_, _), plist in paths_map.items():
        sig = len(plist)
        if sig == 0:
            continue
        inv_sig = 1.0 / sig
        for p in plist:
            for a, b in zip(p[:-1], p[1:], strict=True):
                ekey: Any = (a, b) if is_dir else frozenset((a, b))
                raw_edge[ekey] = raw_edge.get(ekey, 0.0) + inv_sig

    for normalized in norm_modes:
        got_eb = nx.edge_betweenness_centrality(G, normalized=normalized, weight=w_arg)
        if n < 2:
            scale = 1.0
        elif normalized:
            scale = 1.0 / (n * (n - 1))
        else:
            scale = 1.0 if is_dir else 0.5

        if is_multi:
            agg_got: dict[Any, float] = {}
            for (u, v, k), val in got_eb.items():
                if u == v:
                    if not _num_close(val, 0.0):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"edge_betw_selfloop({u!r},{k!r})",
                                0.0,
                                val,
                            )
                        )
                        return diffs
                    continue
                ekey = (u, v) if is_dir else frozenset((u, v))
                agg_got[ekey] = agg_got.get(ekey, 0.0) + val
            all_nonloop_bundles = {
                ((u, v) if is_dir else frozenset((u, v)))
                for u, v in G.edges()
                if u != v
            }
            for ekey in all_nonloop_bundles:
                exp_v = raw_edge.get(ekey, 0.0) * scale
                got_v = agg_got.get(ekey, 0.0)
                if not _num_close(got_v, exp_v):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"edge_betw_multi_sum(norm={normalized},{ekey!r})",
                            exp_v,
                            got_v,
                        )
                    )
                    return diffs
            if not callable(w_arg):
                got_pairs = {(a, b) for a, b, _ in got_eb}
                for u in nodes:
                    for v, kd in G[u].items():
                        if u == v or (not is_dir and (u, v) not in got_pairs):
                            continue
                        ekey = (u, v) if is_dir else frozenset((u, v))
                        tot_exp = raw_edge.get(ekey, 0.0) * scale
                        if w_arg is None:
                            min_keys = list(kd.keys())
                        else:
                            w_eff = eff_adj[u].get(v)
                            min_keys = []
                            if w_eff is not None:
                                for k, attr in kd.items():
                                    kw = attr.get(w_arg, 1)
                                    if (
                                        kw is not None
                                        and not _is_nan(kw)
                                        and kw == w_eff
                                    ):
                                        min_keys.append(k)
                        share = tot_exp / len(min_keys) if min_keys else 0.0
                        for k in kd:
                            key_tuple = (u, v, k) if (u, v, k) in got_eb else (v, u, k)
                            if key_tuple not in got_eb:
                                continue
                            exp_k = share if k in min_keys else 0.0
                            if not _num_close(got_eb[key_tuple], exp_k):
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"edge_betw_multi_key({key_tuple!r})",
                                        exp_k,
                                        got_eb[key_tuple],
                                    )
                                )
                                return diffs
        else:
            for e, val in got_eb.items():
                u, v = e
                if u == v:
                    if not _num_close(val, 0.0):
                        diffs.append(
                            _make_discrepancy(
                                case, f"edge_betw_selfloop({e!r})", 0.0, val
                            )
                        )
                        return diffs
                    continue
                ekey = (u, v) if is_dir else frozenset((u, v))
                exp_v = raw_edge.get(ekey, 0.0) * scale
                if not _num_close(val, exp_v):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"edge_betw(norm={normalized},{e!r})",
                            exp_v,
                            val,
                        )
                    )
                    return diffs

    # 3. MultiGraph parallel-edge order invariance ([nan, 1] == [1, nan])
    if is_multi and not callable(w_arg) and n >= 2:
        G_rev = _reverse_parallel_order(G)
        bc_fwd = nx.betweenness_centrality(G, normalized=False, weight=w_arg)
        bc_rev = nx.betweenness_centrality(G_rev, normalized=False, weight=w_arg)
        err = _dicts_close(bc_fwd, bc_rev)
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, "betweenness_parallel_order_inv", "invariant", err
                )
            )
            return diffs

    # 4. betweenness_centrality_subset on proper subsets
    if n >= 3 and (is_curated or case.case_index % 2 == 0):
        mid = max(1, n // 2)
        subsets = (
            [
                (nodes[:mid], nodes[mid:]),
                (nodes[: mid + 1], nodes[max(0, mid - 1) :]),
            ]
            if is_curated
            else [(nodes[:mid], nodes[mid:])]
        )
        for S_sub, T_sub in subsets:
            raw_sub: dict[Any, float] = dict.fromkeys(nodes, 0.0)
            for s in S_sub:
                for t in T_sub:
                    if s == t:
                        continue
                    plist = paths_map.get((s, t), [])
                    if not plist:
                        continue
                    inv_sig = 1.0 / len(plist)
                    for p in plist:
                        for v in p[1:-1]:
                            raw_sub[v] += inv_sig
            for normalized in norm_modes:
                got_sub = nx.betweenness_centrality_subset(
                    G, S_sub, T_sub, normalized=normalized, weight=w_arg
                )
                N_eff = n - 1
                if N_eff < 2:
                    scale = 1.0
                elif normalized:
                    scale = 1.0 / (N_eff * (N_eff - 1))
                else:
                    scale = 1.0 if is_dir else 0.5
                exp_sub = {v: val * scale for v, val in raw_sub.items()}
                err = _dicts_close(got_sub, exp_sub)
                if err is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"betweenness_subset(norm={normalized})",
                            "match brute-force",
                            err,
                        )
                    )
                    return diffs

    # 5. group_betweenness_centrality & group_degree_centrality (+ duplicate invariance)
    if n >= 3 and (is_curated or case.case_index % 2 == 1):
        grp_sz = min(2, n - 2)
        C = nodes[:grp_sz]
        C_dup = [*C, C[0]]
        C_set = set(C)
        gbc_ep_modes: tuple[bool, ...] = (
            (False, True) if is_curated else ((case.case_index % 2 == 1),)
        )
        for endpoints in gbc_ep_modes:
            raw_gbc = 0.0
            for (s, t), plist in paths_map.items():
                if not plist:
                    continue
                if not endpoints and (s in C_set or t in C_set):
                    continue
                hit = sum(1 for p in plist if any(v in C_set for v in p))
                raw_gbc += hit / len(plist)
            Nscale = n if endpoints else (n - len(C_set))
            for normalized in norm_modes:
                if normalized:
                    exp_gbc = (
                        raw_gbc / (Nscale * (Nscale - 1)) if Nscale > 1 else raw_gbc
                    )
                else:
                    exp_gbc = raw_gbc if is_dir else raw_gbc / 2.0
                got_gbc = float(
                    nx.group_betweenness_centrality(
                        G, C, normalized=normalized, weight=w_arg, endpoints=endpoints
                    )
                )
                got_gbc_dup = float(
                    nx.group_betweenness_centrality(
                        G,
                        C_dup,
                        normalized=normalized,
                        weight=w_arg,
                        endpoints=endpoints,
                    )
                )
                if not _num_close(got_gbc, exp_gbc):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"group_betweenness(ep={endpoints},norm={normalized})",
                            exp_gbc,
                            got_gbc,
                        )
                    )
                    return diffs
                if not _num_close(got_gbc, got_gbc_dup):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"group_betweenness_dup(ep={endpoints},norm={normalized})",
                            got_gbc,
                            got_gbc_dup,
                        )
                    )
                    return diffs

    if n >= 2:
        S_deg = nodes[: max(1, n // 2)]
        S_deg_dup = [*S_deg, S_deg[0]]
        S_set = set(S_deg)
        nbrs_outside = {nbr for u in S_set for nbr in G.neighbors(u)} - S_set
        exp_gdc = len(nbrs_outside) / (n - len(S_set))
        got_gdc = nx.group_degree_centrality(G, S_deg)
        got_gdc_dup = nx.group_degree_centrality(G, S_deg_dup)
        if not _num_close(got_gdc, exp_gdc):
            diffs.append(
                _make_discrepancy(case, "group_degree_centrality", exp_gdc, got_gdc)
            )
            return diffs
        if not _num_close(got_gdc, got_gdc_dup):
            diffs.append(
                _make_discrepancy(case, "group_degree_dup_inv", got_gdc, got_gdc_dup)
            )
            return diffs

    return diffs


# ---------------------------------------------------------------------------
# Oracle 4: Closeness, Harmonic, Load, Reaching, Trophic
# ---------------------------------------------------------------------------


def _ref_newman_load_centrality(
    nodes: list[Any],
    eff_adj: dict[Any, dict[Any, Any]],
    *,
    exact: bool,
) -> tuple[dict[Any, Any], bool]:
    """Independent Newman shortest-path DAG equal-split DP for unnormalized load.

    Returns ``(raw_load_by_node, has_float_near_tie)``.
    """
    in_adj: dict[Any, list[tuple[Any, Any]]] = {u: [] for u in nodes}
    for p in nodes:
        for v, w in eff_adj[p].items():
            if p == v:
                continue
            in_adj[v].append((p, _to_fraction(w) if exact else float(w)))

    zero: Any = Fraction(0) if exact else 0.0
    one: Any = Fraction(1) if exact else 1.0
    raw: dict[Any, Any] = dict.fromkeys(nodes, zero)

    for s in nodes:
        d_s = _ref_dijkstra_dists(nodes, eff_adj, s, exact=exact)
        onodes = [
            v
            for v, dist_v in sorted(d_s.items(), key=lambda kv: kv[1], reverse=True)
            if dist_v > 0
        ]
        load_s: dict[Any, Any] = dict.fromkeys(d_s, one)
        for v in onodes:
            if exact:
                dv = d_s[v]
                preds = [p for p, w in in_adj[v] if p in d_s and d_s[p] + w == dv]
            else:
                dv_f = float(d_s[v])
                tol = 1e-11 * max(1.0, abs(dv_f))
                near_preds = [
                    p
                    for p, w in in_adj[v]
                    if p in d_s and abs((float(d_s[p]) + float(w)) - dv_f) <= tol
                ]
                if len(near_preds) != 1:
                    return {}, True
                preds = near_preds
            k_pred = len(preds)
            if k_pred > 0:
                share = load_s[v] / k_pred
                for p in preds:
                    if p == s:
                        continue
                    load_s[p] = load_s[p] + share
        for v, lv in load_s.items():
            raw[v] = raw[v] + (lv - one)
    return raw, False


def _check_closeness_harmonic_load_reaching_trophic(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    w_arg = case.weight_arg

    eff_adj = _effective_sp_adj_cl(G, nodes, w_arg)
    all_eff_nonneg = all(
        (_is_pos_inf(w) or (_is_finite(w) and float(w) >= 0.0))
        for nbrs in eff_adj.values()
        for w in nbrs.values()
    )
    all_eff_pos_finite = all(
        _is_finite(w) and float(w) > 0.0
        for nbrs in eff_adj.values()
        for w in nbrs.values()
    )

    # 1. Closeness & Harmonic (valid whenever all effective weights are >= 0 or +inf)
    all_d: dict[Any, dict[Any, Any]] | None = None
    if all_eff_nonneg:
        all_d = {v: _ref_dijkstra_dists(nodes, eff_adj, v, exact=False) for v in nodes}

        if case.case_index < 18 or case.case_index % 2 == 0:
            wf_modes: tuple[bool, ...] = (
                (True, False) if case.case_index < 18 else ((case.case_index % 4 == 0),)
            )
            for wf in wf_modes:
                exp_cc: dict[Any, float] = {}
                for u in nodes:
                    in_dists = [
                        float(all_d[v][u])
                        for v in nodes
                        if u in all_d[v] and _is_finite(all_d[v][u])
                    ]
                    totsp = sum(in_dists)
                    n_reach = len(in_dists)
                    if totsp > 0.0 and n > 1:
                        val = (n_reach - 1.0) / totsp
                        if wf:
                            val *= (n_reach - 1.0) / (n - 1.0)
                    else:
                        val = 0.0
                    exp_cc[u] = val
                got_cc = nx.closeness_centrality(G, distance=w_arg, wf_improved=wf)
                err = _dicts_close(got_cc, exp_cc)
                if err is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"closeness_centrality(wf={wf})",
                            "match Dijkstra",
                            err,
                        )
                    )
                    return diffs
                if n >= 1 and (case.case_index < 18 or case.case_index % 4 == 0):
                    u0 = nodes[0]
                    got_u0 = nx.closeness_centrality(
                        G, u=u0, distance=w_arg, wf_improved=wf
                    )
                    if not _num_close(got_u0, exp_cc[u0]):
                        diffs.append(
                            _make_discrepancy(
                                case, f"closeness_single(wf={wf})", exp_cc[u0], got_u0
                            )
                        )
                        return diffs

        if (
            case.case_index < 18
            or case.case_index % 2 == 1
            or case.weight_regime == "narrow_numpy"
        ):
            hc_specs: list[tuple[str, list[Any] | None, list[Any] | None]] = [
                ("full", None, None)
            ]
            if n >= 3 and (case.case_index < 18 or case.case_index % 2 == 0):
                hc_specs.append(("nbunch_lt_src", nodes[:1], nodes[: min(n, 4)]))
                hc_specs.append(("nbunch_gt_src", nodes[: min(n, 4)], nodes[:1]))
            for tag, nb, srcs in hc_specs:
                nb_set = set(nodes if nb is None else nb)
                src_set = set(nodes if srcs is None else srcs)
                exp_hc: dict[Any, float] = {}
                for u in nb_set:
                    total = 0.0
                    for v in src_set:
                        if u in all_d[v]:
                            dv = all_d[v][u]
                            if _is_finite(dv) and float(dv) > 0.0:
                                total += 1.0 / float(dv)
                    exp_hc[u] = total
                got_hc = nx.harmonic_centrality(
                    G, nbunch=nb, distance=w_arg, sources=srcs
                )
                err = _dicts_close(got_hc, exp_hc)
                if err is not None:
                    diffs.append(
                        _make_discrepancy(
                            case, f"harmonic_centrality[{tag}]", "match Dijkstra", err
                        )
                    )
                    return diffs

    # 2. Load centrality: independent Newman DAG DP + load_centrality(G, v=u) parity
    if all_eff_pos_finite and (case.case_index < 18 or case.case_index % 2 == 0):
        lc_exact = case.exact_weights
        if lc_exact:
            for nbrs in eff_adj.values():
                for w in nbrs.values():
                    if not isinstance(w, (int, float, Decimal, Fraction, np.number)):
                        lc_exact = False
                        break
        raw_load, lc_near_tie = _ref_newman_load_centrality(
            nodes, eff_adj, exact=lc_exact
        )
        lc_norms: tuple[bool, ...] = (
            (True, False) if case.case_index < 18 else ((case.case_index % 4 == 0),)
        )
        sample_nodes = (
            nodes if (case.case_index < 18 or n <= 1) else [nodes[case.case_index % n]]
        )
        for norm in lc_norms:
            lc_all = nx.load_centrality(G, normalized=norm, weight=w_arg)
            if set(lc_all.keys()) != set(nodes):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"load_centrality_keys(norm={norm})",
                        set(nodes),
                        set(lc_all),
                    )
                )
                return diffs
            if not lc_near_tie:
                if norm and n > 2:
                    denom = (n - 1) * (n - 2)
                    exp_lc = {u: float(raw_load[u] / denom) for u in nodes}
                else:
                    exp_lc = {u: float(raw_load[u]) for u in nodes}
                err_lc = _dicts_close(lc_all, exp_lc)
                if err_lc is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"load_centrality_ref(norm={norm})",
                            "match Newman DAG DP",
                            err_lc,
                        )
                    )
                    return diffs
            for u in sample_nodes:
                lc_u = nx.load_centrality(G, v=u, normalized=norm, weight=w_arg)
                if not _num_close(lc_all[u], lc_u):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"load_centrality_single({u!r},norm={norm})",
                            lc_all[u],
                            lc_u,
                        )
                    )
                    return diffs

    # 3. Local & Global Reaching Centrality
    has_none, has_nonfinite, _, _, all_pos_fin = _classify_edge_weights(G, w_key)
    if (
        n == 0
        or G.number_of_edges() == 0
        or (n == 1 and G.number_of_edges() > 0)
        or (w_key is not None and not all_pos_fin)
    ):
        if case.case_index < 18 or case.case_index % 3 == 0:
            disc = _expect_exc(
                case,
                "global_reaching_error",
                nx.NetworkXError,
                lambda: nx.global_reaching_centrality(G, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
            if n >= 1:
                disc2 = _expect_exc(
                    case,
                    "local_reaching_error",
                    nx.NetworkXError,
                    lambda: nx.local_reaching_centrality(G, nodes[0], weight=w_key),
                )
                if disc2 is not None:
                    diffs.append(disc2)
                    return diffs
    elif case.case_index < 18 or case.case_index % 3 == 1:
        rc_norms: tuple[bool, ...] = (
            (True, False) if case.case_index < 18 else ((case.case_index % 4 == 1),)
        )
        for norm in rc_norms:
            lrc_vals = [
                nx.local_reaching_centrality(G, u, weight=w_key, normalized=norm)
                for u in nodes
            ]
            if not all(math.isfinite(c) and c >= -FLOAT_ABS_TOL for c in lrc_vals):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"local_reaching_valid(norm={norm})",
                        "finite >= 0",
                        lrc_vals,
                    )
                )
                return diffs
            grc = nx.global_reaching_centrality(G, weight=w_key, normalized=norm)
            max_lrc = max(lrc_vals)
            exp_grc = sum(max_lrc - c for c in lrc_vals) / (n - 1)
            if not _num_close(grc, exp_grc):
                diffs.append(
                    _make_discrepancy(
                        case, f"global_reaching_identity(norm={norm})", exp_grc, grc
                    )
                )
                return diffs
            if w_key is None and is_dir:
                for u, got_u in zip(nodes, lrc_vals, strict=True):
                    reach = len(nx.descendants(G, u))
                    exp_u = reach / (n - 1)
                    if not _num_close(got_u, exp_u):
                        diffs.append(
                            _make_discrepancy(
                                case, f"local_reaching_unw_dir({u!r})", exp_u, got_u
                            )
                        )
                        return diffs
            elif w_key is None and not is_dir and all_d is not None:
                hc_unw = nx.harmonic_centrality(G)
                for u, got_u in zip(nodes, lrc_vals, strict=True):
                    exp_u = sum(
                        1.0 / float(d_uv)
                        for v, d_uv in all_d[u].items()
                        if v != u and float(d_uv) > 0.0
                    ) / (n - 1)
                    if not (
                        _num_close(got_u, exp_u)
                        and _num_close(got_u, hc_unw[u] / (n - 1))
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"local_reaching_unw_undir({u!r})",
                                exp_u,
                                got_u,
                            )
                        )
                        return diffs

    # 4. Trophic levels (basal-first key order + exact fixed-point residual)
    if not is_dir:
        if case.case_index < 18 or case.case_index % 3 == 0:
            disc = _expect_exc(
                case,
                "trophic_undirected",
                nx.NetworkXNotImplemented,
                lambda: nx.trophic_levels(G, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
        return diffs

    if n == 0 or (w_key is not None and (has_none or has_nonfinite)):
        disc = _expect_exc(
            case,
            "trophic_invalid",
            nx.NetworkXError,
            lambda: nx.trophic_levels(G, weight=w_key),
        )
        if disc is not None:
            diffs.append(disc)
        return diffs

    A_in = _build_sum_adjacency(G, nodes, w_key).T
    k_in = A_in.sum(axis=1)
    basal_mask = k_in == 0.0
    if not np.any(basal_mask):
        disc = _expect_exc(
            case,
            "trophic_no_basal",
            nx.NetworkXError,
            lambda: nx.trophic_levels(G, weight=w_key),
        )
        if disc is not None:
            diffs.append(disc)
        return diffs

    visited = basal_mask.copy()
    frontier = np.flatnonzero(basal_mask)
    while frontier.size:
        nbrs = np.any(A_in[:, frontier] != 0.0, axis=1) & ~visited
        visited |= nbrs
        frontier = np.flatnonzero(nbrs)
    if not np.all(visited):
        disc = _expect_exc(
            case,
            "trophic_unreachable_from_basal",
            nx.NetworkXError,
            lambda: nx.trophic_levels(G, weight=w_key),
        )
        if disc is not None:
            diffs.append(disc)
        return diffs

    nonbasal_mask = ~basal_mask
    P_nb = A_in[nonbasal_mask][:, nonbasal_mask] / k_in[nonbasal_mask][:, None]
    mat = np.eye(P_nb.shape[0]) - P_nb
    cond_ok = True
    if P_nb.shape[0] > 0:
        sv = np.linalg.svd(mat, compute_uv=False)
        if sv[-1] == 0.0:
            disc = _expect_exc(
                case,
                "trophic_singular",
                nx.NetworkXError,
                lambda: nx.trophic_levels(G, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
            return diffs
        cond_ok = (sv[0] / sv[-1]) < 1e6

    try:
        levels = nx.trophic_levels(G, weight=w_key)
    except nx.NetworkXError as exc:
        if cond_ok:
            diffs.append(
                _make_discrepancy(
                    case, "trophic_unexpected_error", "valid levels", str(exc)
                )
            )
        return diffs

    expected_key_order = [u for u, b in zip(nodes, basal_mask, strict=True) if b] + [
        u for u, b in zip(nodes, basal_mask, strict=True) if not b
    ]
    if list(levels.keys()) != expected_key_order:
        diffs.append(
            _make_discrepancy(
                case,
                "trophic_basal_first_order",
                expected_key_order,
                list(levels.keys()),
            )
        )
        return diffs

    s_vec = np.array([float(levels[u]) for u in nodes], dtype=np.float64)
    if not np.all(np.isfinite(s_vec)):
        diffs.append(_make_discrepancy(case, "trophic_finite", "finite", levels))
        return diffs

    for i, u in enumerate(nodes):
        if basal_mask[i]:
            if levels[u] != 1:
                diffs.append(
                    _make_discrepancy(case, f"trophic_basal_val({u!r})", 1, levels[u])
                )
                return diffs
        elif cond_ok:
            rhs = 1.0 + float(A_in[i] @ s_vec) / float(k_in[i])
            if not _num_close(float(levels[u]), rhs):
                diffs.append(
                    _make_discrepancy(
                        case, f"trophic_fixed_point({u!r})", rhs, levels[u]
                    )
                )
                return diffs

    return diffs


# ---------------------------------------------------------------------------
# Oracle 5: Current-Flow 3-Solver (full/lu/cg) + Subset + Pseudoinverse
# ---------------------------------------------------------------------------


def _check_current_flow(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()

    # 1. Directed graphs -> NetworkXNotImplemented for all 5 functions.
    if is_dir:
        if case.case_index >= 18 and case.case_index % 3 != 0:
            return diffs
        src_t = nodes[:1] if n >= 1 else []
        for name, call in (
            (
                "cf_closeness",
                lambda: nx.current_flow_closeness_centrality(G, weight=w_key),
            ),
            (
                "cf_betw",
                lambda: nx.current_flow_betweenness_centrality(G, weight=w_key),
            ),
            (
                "edge_cf_betw",
                lambda: nx.edge_current_flow_betweenness_centrality(G, weight=w_key),
            ),
            (
                "cf_betw_sub",
                lambda: nx.current_flow_betweenness_centrality_subset(
                    G, src_t, src_t, weight=w_key
                ),
            ),
            (
                "edge_cf_betw_sub",
                lambda: nx.edge_current_flow_betweenness_centrality_subset(
                    G, src_t, src_t, weight=w_key
                ),
            ),
        ):
            disc = _expect_exc(
                case, f"{name}_directed", nx.NetworkXNotImplemented, call
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
        return diffs

    # 2. Empty graph
    if n == 0:
        if nx.current_flow_closeness_centrality(G, weight=w_key) != {}:
            diffs.append(
                _make_discrepancy(
                    case,
                    "cf_closeness_empty",
                    {},
                    nx.current_flow_closeness_centrality(G),
                )
            )
            return diffs
        for name, call in (
            (
                "cf_betw",
                lambda: nx.current_flow_betweenness_centrality(G, weight=w_key),
            ),
            (
                "edge_cf_betw",
                lambda: nx.edge_current_flow_betweenness_centrality(G, weight=w_key),
            ),
            (
                "cf_betw_sub",
                lambda: nx.current_flow_betweenness_centrality_subset(
                    G, [], [], weight=w_key
                ),
            ),
            (
                "edge_cf_betw_sub",
                lambda: nx.edge_current_flow_betweenness_centrality_subset(
                    G, [], [], weight=w_key
                ),
            ),
        ):
            disc = _expect_exc(case, f"{name}_empty", nx.NetworkXPointlessConcept, call)
            if disc is not None:
                diffs.append(disc)
                return diffs
        return diffs

    # 3. Topologically disconnected
    if not nx.is_connected(G):
        if case.case_index >= 18 and case.case_index % 3 != 0:
            return diffs
        S_sub = nodes[:1]
        T_sub = nodes[-1:]
        for name, call in (
            (
                "cf_closeness",
                lambda: nx.current_flow_closeness_centrality(G, weight=w_key),
            ),
            (
                "cf_betw",
                lambda: nx.current_flow_betweenness_centrality(G, weight=w_key),
            ),
            (
                "edge_cf_betw",
                lambda: nx.edge_current_flow_betweenness_centrality(G, weight=w_key),
            ),
            (
                "cf_betw_sub",
                lambda: nx.current_flow_betweenness_centrality_subset(
                    G, S_sub, T_sub, weight=w_key
                ),
            ),
            (
                "edge_cf_betw_sub",
                lambda: nx.edge_current_flow_betweenness_centrality_subset(
                    G, S_sub, T_sub, weight=w_key
                ),
            ),
        ):
            disc = _expect_exc(case, f"{name}_disconnected", nx.NetworkXError, call)
            if disc is not None:
                diffs.append(disc)
                return diffs
        return diffs

    # 4. Singleton connected (with or without self-loops)
    if n == 1:
        u0 = nodes[0]
        if nx.current_flow_closeness_centrality(G, weight=w_key) != {u0: 1.0}:
            diffs.append(
                _make_discrepancy(
                    case,
                    "cf_closeness_singleton",
                    {u0: 1.0},
                    nx.current_flow_closeness_centrality(G, weight=w_key),
                )
            )
            return diffs
        if nx.current_flow_betweenness_centrality(G, weight=w_key) != {u0: 0.0}:
            diffs.append(
                _make_discrepancy(
                    case,
                    "cf_betw_singleton",
                    {u0: 0.0},
                    nx.current_flow_betweenness_centrality(G, weight=w_key),
                )
            )
            return diffs
        exp_e1 = {(u, v): 0.0 for u, v in G.edges()}
        if nx.edge_current_flow_betweenness_centrality(G, weight=w_key) != exp_e1:
            diffs.append(
                _make_discrepancy(
                    case,
                    "edge_cf_betw_singleton",
                    exp_e1,
                    nx.edge_current_flow_betweenness_centrality(G, weight=w_key),
                )
            )
            return diffs
        if nx.current_flow_betweenness_centrality_subset(
            G, [u0], [u0], weight=w_key
        ) != {u0: 0.0}:
            diffs.append(
                _make_discrepancy(
                    case,
                    "cf_betw_sub_singleton",
                    {u0: 0.0},
                    nx.current_flow_betweenness_centrality_subset(
                        G, [u0], [u0], weight=w_key
                    ),
                )
            )
            return diffs
        if (
            nx.edge_current_flow_betweenness_centrality_subset(
                G, [u0], [u0], weight=w_key
            )
            != exp_e1
        ):
            diffs.append(
                _make_discrepancy(
                    case,
                    "edge_cf_betw_sub_singleton",
                    exp_e1,
                    nx.edge_current_flow_betweenness_centrality_subset(
                        G, [u0], [u0], weight=w_key
                    ),
                )
            )
            return diffs
        return diffs

    # 5. Connected N >= 2: classify non-loop edge weights
    has_none, has_nonfinite, _, _, _ = _classify_edge_weights(
        G, w_key, ignore_selfloops=True
    )
    if has_none or has_nonfinite:
        return diffs

    W = _build_sum_adjacency(G, nodes, w_key, ignore_selfloops=True)
    if bool(np.any(W < 0.0)):
        return diffs

    visited = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for j in range(n):
            if j not in visited and W[cur, j] > 0.0:
                visited.add(j)
                stack.append(j)
    weighted_connected = len(visited) == n

    if not weighted_connected:
        S_sub = nodes[:1]
        T_sub = nodes[-1:]
        # Verify all 6 current-flow centrality entry points raise NetworkXError on
        # zero-weight cuts and cancelling parallel edges across all solvers.
        for solver in ("full", "lu", "cg"):

            def _call_cfc(s: str = solver) -> dict[Any, float]:
                return nx.current_flow_closeness_centrality(G, weight=w_key, solver=s)

            def _call_cf(s: str = solver) -> dict[Any, float]:
                return nx.current_flow_betweenness_centrality(G, weight=w_key, solver=s)

            def _call_ecf(s: str = solver) -> dict[Any, float]:
                return nx.edge_current_flow_betweenness_centrality(
                    G, weight=w_key, solver=s
                )

            def _call_acf(s: str = solver) -> dict[Any, float]:
                return nx.approximate_current_flow_betweenness_centrality(
                    G, weight=w_key, solver=s, seed=42
                )

            def _call_cf_sub(s: str = solver) -> dict[Any, float]:
                return nx.current_flow_betweenness_centrality_subset(
                    G, S_sub, T_sub, weight=w_key, solver=s
                )

            def _call_ecf_sub(s: str = solver) -> dict[Any, float]:
                return nx.edge_current_flow_betweenness_centrality_subset(
                    G, S_sub, T_sub, weight=w_key, solver=s
                )

            for name, call in (
                (f"cf_closeness_zero_disc[{solver}]", _call_cfc),
                (f"cf_betw_zero_disc[{solver}]", _call_cf),
                (f"edge_cf_betw_zero_disc[{solver}]", _call_ecf),
                (f"approx_cf_betw_zero_disc[{solver}]", _call_acf),
                (f"cf_betw_sub_zero_disc[{solver}]", _call_cf_sub),
                (f"edge_cf_betw_sub_zero_disc[{solver}]", _call_ecf_sub),
            ):
                disc = _expect_exc(case, name, nx.NetworkXError, call)
                if disc is not None:
                    diffs.append(disc)
                    return diffs
        return diffs

    # Valid positive-conductance connected graph -> exact Moore-Penrose pinv(L) oracle.
    L = np.diag(W.sum(axis=1)) - W
    Lp = np.linalg.pinv(L)
    is_curated = case.case_index < 18

    # 5a. Current-flow closeness oracle across solvers.
    exp_cfc: dict[Any, float] = {}
    for i, u in enumerate(nodes):
        tot_r = 0.0
        for j in range(n):
            tot_r += float(Lp[i, i] + Lp[j, j] - 2.0 * Lp[i, j])
        exp_cfc[u] = 1.0 / tot_r

    cfc_solvers: tuple[str, ...] = (
        ("full", "lu", "cg")
        if case.case_index in (5, 10)
        else (
            ("full",)
            if is_curated
            else (("full", "full", "full", "lu", "full", "cg")[case.case_index % 6],)
        )
    )
    for solver in cfc_solvers:
        got_cfc = nx.current_flow_closeness_centrality(G, weight=w_key, solver=solver)
        err = _dicts_close(got_cfc, exp_cfc, vector_norm_scale=True)
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, f"cf_closeness[{solver}]_vs_pinv", "match pinv(L)", err
                )
            )
            return diffs

    present_nonloop: list[tuple[int, int]] = []
    idx = {u: i for i, u in enumerate(nodes)}
    for u in nodes:
        iu = idx[u]
        for v in G[u]:
            iv = idx[v]
            if iu < iv:
                present_nonloop.append((iu, iv))

    def _ref_cf_subset(
        S_idx: list[int],
        T_idx: list[int],
        normalized: bool,
    ) -> tuple[dict[Any, float], dict[frozenset[Any], float]]:
        node_raw = [0.0] * n
        edge_raw: dict[frozenset[Any], float] = {
            frozenset((nodes[iu], nodes[iv])): 0.0 for iu, iv in present_nonloop
        }
        for iu, iv in present_nonloop:
            c = float(W[iu, iv])
            row = c * (Lp[iu, :] - Lp[iv, :])
            ekey = frozenset((nodes[iu], nodes[iv]))
            for s in S_idx:
                rs = float(row[s])
                for t in T_idx:
                    if s == t:
                        continue
                    flow = 0.5 * abs(rs - float(row[t]))
                    edge_raw[ekey] += flow
                    if iu != s and iu != t:
                        node_raw[iu] += flow
                    if iv != s and iv != t:
                        node_raw[iv] += flow
        nb_node = (n - 1.0) * (n - 2.0) if normalized else 2.0
        nb_edge = ((n - 1.0) * (n - 2.0) if n > 2 else 1.0) if normalized else 2.0
        if n < 3:
            node_out = dict.fromkeys(nodes, 0.0)
        else:
            node_out = {nodes[i]: node_raw[i] / nb_node for i in range(n)}
        edge_out = {ek: val / nb_edge for ek, val in edge_raw.items()}
        return node_out, edge_out

    def _check_edge_cf_dict(
        label: str,
        got_e: dict[tuple[Any, Any], float],
        exp_e: dict[frozenset[Any], float],
    ) -> OracleDiscrepancy | None:
        seen_nonloop: dict[frozenset[Any], float] = {}
        for (u, v), val in got_e.items():
            if u == v:
                if not _num_close(val, 0.0):
                    return _make_discrepancy(case, f"{label}_loop({u!r})", 0.0, val)
                continue
            ek = frozenset((u, v))
            if ek in seen_nonloop:
                return _make_discrepancy(
                    case,
                    f"{label}_dup_edge({u!r},{v!r})",
                    "unique undirected edge key",
                    (seen_nonloop[ek], val),
                )
            seen_nonloop[ek] = val
        err_e = _dicts_close(seen_nonloop, exp_e, vector_norm_scale=True)
        if err_e is not None:
            return _make_discrepancy(case, label, "match pinv(L)", err_e)
        return None

    # 5b. Full current-flow betweenness & edge current-flow betweenness across 3 solvers.
    all_idx = list(range(n))
    exp_node_t, exp_edge_t = _ref_cf_subset(all_idx, all_idx, True)
    exp_node_f, exp_edge_f = _ref_cf_subset(all_idx, all_idx, False)
    if is_curated or case.case_index % 2 == 0:
        full_solvers: tuple[str, ...] = (
            ("full", "lu", "cg")
            if case.case_index in (5, 10)
            else (
                ("full",)
                if is_curated
                else (
                    ("full", "full", "full", "lu", "full", "cg")[
                        (case.case_index // 2) % 6
                    ],
                )
            )
        )

        for solver in full_solvers:
            norm_full = True if is_curated else ((case.case_index // 2) % 2 == 0)
            exp_n = exp_node_t if norm_full else exp_node_f
            exp_e = exp_edge_t if norm_full else exp_edge_f
            got_cf = nx.current_flow_betweenness_centrality(
                G, normalized=norm_full, weight=w_key, solver=solver
            )
            err = _dicts_close(got_cf, exp_n, vector_norm_scale=True)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"cf_betw[{solver},norm={norm_full}]",
                        "match pinv(L)",
                        err,
                    )
                )
                return diffs
            got_ecf = nx.edge_current_flow_betweenness_centrality(
                G, normalized=norm_full, weight=w_key, solver=solver
            )
            disc = _check_edge_cf_dict(
                f"edge_cf_betw[{solver},norm={norm_full}]", got_ecf, exp_e
            )
            if disc is not None:
                diffs.append(disc)
                return diffs

    if is_curated:
        got_cf_f = nx.current_flow_betweenness_centrality(
            G, normalized=False, weight=w_key, solver="full"
        )
        err = _dicts_close(got_cf_f, exp_node_f, vector_norm_scale=True)
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, "cf_betw[full,norm=False]", "match pinv(L)", err
                )
            )
            return diffs
        got_ecf_f = nx.edge_current_flow_betweenness_centrality(
            G, normalized=False, weight=w_key, solver="full"
        )
        disc = _check_edge_cf_dict(
            "edge_cf_betw[full,norm=False]", got_ecf_f, exp_edge_f
        )
        if disc is not None:
            diffs.append(disc)
            return diffs

    # 5c. Subset current-flow betweenness (S=T=V, proper subsets, + duplicates).
    if is_curated or case.case_index % 2 == 1:
        mid = max(1, n // 2)
        all_specs: list[tuple[str, list[Any], list[Any]]] = [
            ("all_all", list(nodes), list(nodes)),
            ("proper", list(nodes[:mid]), list(nodes[mid:])),
            (
                "proper_dup",
                [*nodes[:mid], nodes[0]],
                [*nodes[mid:], nodes[-1]],
            ),
        ]
        subset_specs = (
            all_specs
            if is_curated
            else [all_specs[(case.case_index // 2) % len(all_specs)]]
        )
        for tag, S_list, T_list in subset_specs:
            S_uniq_idx = [idx[u] for u in dict.fromkeys(S_list)]
            T_uniq_idx = [idx[u] for u in dict.fromkeys(T_list)]
            if is_curated and tag == "proper" and case.case_index in (5, 10):
                solvers_sub: tuple[str, ...] = ("full", "lu", "cg")
                norms_sub: tuple[bool, ...] = (True, False)
            elif is_curated:
                solvers_sub = ("full",)
                norms_sub = (True,)
            else:
                solvers_sub = (
                    ("full", "full", "full", "lu", "full", "cg")[
                        (case.case_index // 2) % 6
                    ],
                )
                norms_sub = (((case.case_index // 2) % 2 == 0),)
            for norm in norms_sub:
                exp_sn, exp_se = _ref_cf_subset(S_uniq_idx, T_uniq_idx, norm)
                for solver in solvers_sub:
                    if not norm and is_curated and solver != "full":
                        continue
                    got_sn = nx.current_flow_betweenness_centrality_subset(
                        G, S_list, T_list, normalized=norm, weight=w_key, solver=solver
                    )
                    err = _dicts_close(got_sn, exp_sn, vector_norm_scale=True)
                    if err is not None:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"cf_betw_sub[{tag},{solver},norm={norm}]",
                                "match pinv(L)",
                                err,
                            )
                        )
                        return diffs
                    got_se = nx.edge_current_flow_betweenness_centrality_subset(
                        G, S_list, T_list, normalized=norm, weight=w_key, solver=solver
                    )
                    disc = _check_edge_cf_dict(
                        f"edge_cf_betw_sub[{tag},{solver},norm={norm}]", got_se, exp_se
                    )
                    if disc is not None:
                        diffs.append(disc)
                        return diffs

    return diffs


# ---------------------------------------------------------------------------
# Oracle 6: Spectral & Laplacian Centralities
# ---------------------------------------------------------------------------


def _check_spectral_and_laplacian(
    case: GraphCase,
    G: nx.Graph,
    nodes: list[Any],
    w_key: str | None,
) -> list[OracleDiscrepancy]:
    diffs: list[OracleDiscrepancy] = []
    n = len(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    has_none, has_nonfinite, has_neg, _, _ = _classify_edge_weights(G, w_key)

    # 1. Eigenvector centrality vs eigenvector_centrality_numpy + eigen-residual
    check_err_paths = case.case_index < 18 or case.case_index % 3 == 0
    if is_multi and check_err_paths:
        disc = _expect_exc(
            case,
            "eigenvector_multigraph",
            nx.NetworkXNotImplemented,
            lambda: nx.eigenvector_centrality(G, weight=w_key),
        )
        if disc is not None:
            diffs.append(disc)
            return diffs
    if n == 0:
        if not is_multi:
            disc = _expect_exc(
                case,
                "eigenvector_empty",
                nx.NetworkXPointlessConcept,
                lambda: nx.eigenvector_centrality(G, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
        disc_np = _expect_exc(
            case,
            "eigenvector_numpy_empty",
            nx.NetworkXPointlessConcept,
            lambda: nx.eigenvector_centrality_numpy(G, weight=w_key),
        )
        if disc_np is not None:
            diffs.append(disc_np)
            return diffs
    else:
        connected = nx.is_strongly_connected(G) if is_dir else nx.is_connected(G)
        if not connected:
            disc_np = _expect_exc(
                case,
                "eigenvector_numpy_disconnected",
                nx.AmbiguousSolution,
                lambda: nx.eigenvector_centrality_numpy(G, weight=w_key),
            )
            if disc_np is not None:
                diffs.append(disc_np)
                return diffs
        if has_none or has_nonfinite:
            if not is_multi:
                disc = _expect_exc(
                    case,
                    "eigenvector_invalid_wt",
                    nx.NetworkXError,
                    lambda: nx.eigenvector_centrality(G, weight=w_key),
                )
                if disc is not None:
                    diffs.append(disc)
                    return diffs
            if connected:
                disc_np = _expect_exc(
                    case,
                    "eigenvector_numpy_invalid_wt",
                    nx.NetworkXError,
                    lambda: nx.eigenvector_centrality_numpy(G, weight=w_key),
                )
                if disc_np is not None:
                    diffs.append(disc_np)
                    return diffs
        else:
            A = _build_sum_adjacency(G, nodes, w_key)
            if connected:
                A_nonneg = bool(np.all(A >= 0.0))
                G_nz = nx.DiGraph() if is_dir else nx.Graph()
                G_nz.add_nodes_from(range(n))
                for i in range(n):
                    for j in range(n):
                        if A[i, j] != 0.0:
                            G_nz.add_edge(i, j)
                nz_conn = (
                    nx.is_strongly_connected(G_nz) if is_dir else nx.is_connected(G_nz)
                )
                if A_nonneg and (n == 1 or nz_conn):
                    ev_np = nx.eigenvector_centrality_numpy(G, weight=w_key)
                    xv = np.array([ev_np[u] for u in nodes], dtype=np.float64)
                    if not np.all(np.isfinite(xv)):
                        diffs.append(
                            _make_discrepancy(
                                case, "eigenvector_numpy_finite", "finite", ev_np
                            )
                        )
                        return diffs
                    if not _num_close(float(np.linalg.norm(xv)), 1.0):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "eigenvector_numpy_unit_norm",
                                1.0,
                                float(np.linalg.norm(xv)),
                            )
                        )
                        return diffs
                    resid = _hits_eigen_residual(A.T, xv)
                    if resid > FLOAT_TOL:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                "eigenvector_numpy_resid",
                                f"<= {FLOAT_TOL}",
                                resid,
                            )
                        )
                        return diffs
                    if not is_multi and (
                        case.case_index < 18 or case.case_index % 2 == 0
                    ):
                        ev_py = nx.eigenvector_centrality(
                            G, max_iter=800, tol=1e-11, weight=w_key
                        )
                        err = _dicts_close(ev_py, ev_np, vector_norm_scale=True)
                        if err is not None:
                            diffs.append(
                                _make_discrepancy(
                                    case, "eigenvector_py_vs_numpy", "match", err
                                )
                            )
                            return diffs

    # 2. Katz centrality vs katz_centrality_numpy + linear residual
    if is_multi:
        if check_err_paths:
            for name, call in (
                ("katz_multigraph", lambda: nx.katz_centrality(G, weight=w_key)),
                (
                    "katz_numpy_multigraph",
                    lambda: nx.katz_centrality_numpy(G, weight=w_key),
                ),
            ):
                disc = _expect_exc(case, name, nx.NetworkXNotImplemented, call)
                if disc is not None:
                    diffs.append(disc)
                    return diffs
    elif n == 0:
        if (
            nx.katz_centrality(G, weight=w_key) != {}
            or nx.katz_centrality_numpy(G, weight=w_key) != {}
        ):
            diffs.append(_make_discrepancy(case, "katz_empty", {}, "non-empty"))
            return diffs
    elif has_none or has_nonfinite:
        for name, call in (
            ("katz_invalid_wt", lambda: nx.katz_centrality(G, weight=w_key)),
            (
                "katz_numpy_invalid_wt",
                lambda: nx.katz_centrality_numpy(G, weight=w_key),
            ),
        ):
            disc = _expect_exc(case, name, nx.NetworkXError, call)
            if disc is not None:
                diffs.append(disc)
                return diffs
    elif case.case_index < 18 or case.case_index % 2 == 0:
        A = _build_sum_adjacency(G, nodes, w_key)
        eigvals = np.linalg.eigvals(A.T)
        rho = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
        alpha_k = min(0.1, 0.4 / rho) if rho > 0.0 else 0.1
        beta_vec = np.ones(n, dtype=np.float64)
        M_k = np.eye(n) - alpha_k * A.T
        x_ref = np.linalg.solve(M_k, beta_vec)
        katz_norms: tuple[bool, ...] = (
            (False, True) if case.case_index < 18 else ((case.case_index % 2 == 0),)
        )
        for norm in katz_norms:
            got_kp = nx.katz_centrality(
                G, alpha=alpha_k, max_iter=500, tol=1e-11, normalized=norm, weight=w_key
            )
            got_kn = nx.katz_centrality_numpy(
                G, alpha=alpha_k, normalized=norm, weight=w_key
            )
            if norm:
                norm_val = float(np.linalg.norm(x_ref))
                if norm_val > 0.0 and np.all(A >= 0.0) and float(np.sum(x_ref)) < 0.0:
                    norm_val = -norm_val
                target_vec = x_ref / norm_val if norm_val != 0.0 else x_ref
            else:
                target_vec = x_ref
            exp_k = dict(zip(nodes, map(float, target_vec)))
            err_kp = _dicts_close(got_kp, exp_k, vector_norm_scale=True)
            err_kn = _dicts_close(got_kn, exp_k, vector_norm_scale=True)
            if err_kp is not None or err_kn is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"katz(norm={norm})_vs_solve",
                        "match direct solve",
                        f"py={err_kp}, np={err_kn}",
                    )
                )
                return diffs
            if not norm:
                xv = np.array([got_kn[u] for u in nodes], dtype=np.float64)
                lin_res = float(np.max(np.abs(M_k @ xv - beta_vec)))
                if lin_res > FLOAT_TOL * max(1.0, float(np.max(np.abs(xv)))):
                    diffs.append(
                        _make_discrepancy(
                            case, "katz_linear_resid", f"<= {FLOAT_TOL}", lin_res
                        )
                    )
                    return diffs

    # 3. Subgraph centrality (vs _exp, weight=0 & {None:...} invariance) & communicability
    if is_dir or is_multi:
        if check_err_paths:
            for name, call in (
                ("subgraph_unimpl", lambda: nx.subgraph_centrality(G)),
                ("subgraph_exp_unimpl", lambda: nx.subgraph_centrality_exp(G)),
                (
                    "comm_betw_unimpl",
                    lambda: nx.communicability_betweenness_centrality(G),
                ),
            ):
                disc = _expect_exc(case, name, nx.NetworkXNotImplemented, call)
                if disc is not None:
                    diffs.append(disc)
                    return diffs
    else:
        G_clean = nx.Graph()
        G_clean.add_nodes_from(nodes)
        G_clean.add_edges_from((u, v) for u, v in G.edges())
        sc_norms: tuple[bool, ...] = (
            (False, True) if case.case_index < 18 else ((case.case_index % 2 == 0),)
        )
        for norm in sc_norms:
            sc = nx.subgraph_centrality(G, normalized=norm)
            sc_exp = nx.subgraph_centrality_exp(G, normalized=norm)
            sc_clean = nx.subgraph_centrality(G_clean, normalized=norm)
            err1 = _dicts_close(sc, sc_exp, vector_norm_scale=True)
            err2 = _dicts_close(sc, sc_clean, vector_norm_scale=True)
            if err1 is not None or err2 is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"subgraph_centrality(norm={norm})",
                        "sc == sc_exp == sc_clean",
                        f"vs_exp={err1}, vs_clean={err2}",
                    )
                )
                return diffs

        if case.case_index < 18 or case.case_index % 3 == 0:
            cbc = nx.communicability_betweenness_centrality(G)
            cbc_clean = nx.communicability_betweenness_centrality(G_clean)
            err_c = _dicts_close(cbc, cbc_clean, vector_norm_scale=True)
            if err_c is not None:
                diffs.append(
                    _make_discrepancy(
                        case, "comm_betw_attr_invariance", "invariant", err_c
                    )
                )
                return diffs
            for u, val in cbc.items():
                if not math.isfinite(val) or val < -FLOAT_TOL or val > 1.0 + FLOAT_TOL:
                    diffs.append(
                        _make_discrepancy(
                            case, f"comm_betw_bounds({u!r})", "[0, 1] finite", val
                        )
                    )
                    return diffs
            if n >= 3:
                A_u = _build_sum_adjacency(G_clean, nodes, None)
                expA = sp.linalg.expm(A_u)
                scale_c = 1.0 / ((n - 1.0) * (n - 2.0))
                exp_cbc: dict[Any, float] = {}
                for i, u in enumerate(nodes):
                    A_r = A_u.copy()
                    A_r[i, :] = 0.0
                    A_r[:, i] = 0.0
                    expAr = sp.linalg.expm(A_r)
                    acc = 0.0
                    for p_i in range(n):
                        if p_i == i:
                            continue
                        for q_i in range(n):
                            if q_i in (i, p_i):
                                continue
                            denom = float(expA[p_i, q_i])
                            if denom != 0.0:
                                acc += (denom - float(expAr[p_i, q_i])) / denom
                    exp_cbc[u] = acc * scale_c
                err_ref = _dicts_close(cbc, exp_cbc, vector_norm_scale=True)
                if err_ref is not None:
                    diffs.append(
                        _make_discrepancy(
                            case, "comm_betw_vs_expm", "match expm oracle", err_ref
                        )
                    )
                    return diffs

    # 4. Laplacian centrality vs direct E_L(G) - E_L(G - v) eigenvalue-squared drop
    if n == 0:
        disc = _expect_exc(
            case,
            "laplacian_empty",
            nx.NetworkXPointlessConcept,
            lambda: nx.laplacian_centrality(G, weight=w_key),
        )
        if disc is not None:
            diffs.append(disc)
        return diffs

    if has_none or has_nonfinite:
        disc = _expect_exc(
            case,
            "laplacian_invalid_wt",
            nx.NetworkXError,
            lambda: nx.laplacian_centrality(G, weight=w_key),
        )
        if disc is not None:
            diffs.append(disc)
        return diffs

    if G.number_of_edges() == 0:
        disc = _expect_exc(
            case,
            "laplacian_no_edges_norm",
            ZeroDivisionError,
            lambda: nx.laplacian_centrality(G, normalized=True, weight=w_key),
        )
        if disc is not None:
            diffs.append(disc)
            return diffs
        lc_un = nx.laplacian_centrality(G, normalized=False, weight=w_key)
        if lc_un != dict.fromkeys(nodes, 0.0):
            diffs.append(
                _make_discrepancy(
                    case, "laplacian_no_edges_unnorm", dict.fromkeys(nodes, 0.0), lc_un
                )
            )
        return diffs

    if not is_dir:
        A_lap = _build_sum_adjacency(G, nodes, w_key, ignore_selfloops=True)
        L_full = np.diag(A_lap.sum(axis=1)) - A_lap
        e_full = float(np.sum(np.linalg.eigvalsh(L_full) ** 2))
        if e_full == 0.0:
            disc = _expect_exc(
                case,
                "laplacian_zero_energy_norm",
                ZeroDivisionError,
                lambda: nx.laplacian_centrality(G, normalized=True, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
            lc_un = nx.laplacian_centrality(G, normalized=False, weight=w_key)
            if lc_un != dict.fromkeys(nodes, 0.0):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "laplacian_zero_energy_unnorm",
                        dict.fromkeys(nodes, 0.0),
                        lc_un,
                    )
                )
            return diffs

        exp_unnorm: dict[Any, float] = {}
        for i, u in enumerate(nodes):
            keep = [j for j in range(n) if j != i]
            if keep:
                A_sub = A_lap[np.ix_(keep, keep)]
                L_sub = np.diag(A_sub.sum(axis=1)) - A_sub
                e_sub = float(np.sum(np.linalg.eigvalsh(L_sub) ** 2))
            else:
                e_sub = 0.0
            exp_unnorm[u] = e_full - e_sub
        exp_norm = {u: val / e_full for u, val in exp_unnorm.items()}

        lap_pairs: tuple[tuple[bool, dict[Any, float]], ...] = (
            ((False, exp_unnorm), (True, exp_norm))
            if case.case_index < 18
            else (
                ((False, exp_unnorm),)
                if case.case_index % 2 == 0
                else ((True, exp_norm),)
            )
        )
        for norm, exp_map in lap_pairs:
            got_lc = nx.laplacian_centrality(G, normalized=norm, weight=w_key)
            err = _dicts_close(got_lc, exp_map, vector_norm_scale=True)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"laplacian_undir(norm={norm})_vs_eigdrop",
                        "match E_L(G)-E_L(G-v)",
                        err,
                    )
                )
                return diffs
    elif not has_neg:
        G_clean_dir = nx.DiGraph()
        G_clean_dir.add_nodes_from(nodes)
        if is_multi:
            for u, nbrs in G.adjacency():
                for v, keydict in nbrs.items():
                    if w_key is None:
                        total_w = float(len(keydict))
                    else:
                        total_w = sum(
                            float(d.get(w_key, 1.0)) for d in keydict.values()
                        )
                    if total_w != 0.0:
                        G_clean_dir.add_edge(u, v, weight=total_w)
            dir_w_key: str | None = "weight"
        else:
            if w_key is None:
                G_clean_dir.add_edges_from((u, v) for u, v in G.edges())
            else:
                for u, v, d in _iter_edge_dicts(G):
                    G_clean_dir.add_edge(u, v, **{w_key: float(d.get(w_key, 1.0))})
            dir_w_key = w_key
        L_dir = np.asarray(
            nx.directed_laplacian_matrix(G_clean_dir, nodelist=nodes, weight=dir_w_key),
            dtype=np.float64,
        )
        e_full = float(np.sum(np.linalg.eigvalsh(L_dir) ** 2))
        if e_full == 0.0:
            disc = _expect_exc(
                case,
                "laplacian_dir_zero_energy_norm",
                ZeroDivisionError,
                lambda: nx.laplacian_centrality(G, normalized=True, weight=w_key),
            )
            if disc is not None:
                diffs.append(disc)
                return diffs
            lc_un = nx.laplacian_centrality(G, normalized=False, weight=w_key)
            if lc_un != dict.fromkeys(nodes, 0.0):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "laplacian_dir_zero_energy_unnorm",
                        dict.fromkeys(nodes, 0.0),
                        lc_un,
                    )
                )
            return diffs
        exp_dir_un: dict[Any, float] = {}
        for i, u in enumerate(nodes):
            keep = [j for j in range(n) if j != i]
            if keep:
                L_sub = L_dir[np.ix_(keep, keep)].copy()
                new_diag = L_dir.diagonal() - np.abs(L_dir[:, i])
                np.fill_diagonal(L_sub, new_diag[keep])
                e_sub = float(np.sum(np.linalg.eigvalsh(L_sub) ** 2))
            else:
                e_sub = 0.0
            exp_dir_un[u] = e_full - e_sub
        exp_dir_norm = {u: val / e_full for u, val in exp_dir_un.items()}
        lap_dir_pairs: tuple[tuple[bool, dict[Any, float]], ...] = (
            ((False, exp_dir_un), (True, exp_dir_norm))
            if case.case_index < 18
            else (
                ((False, exp_dir_un),)
                if case.case_index % 2 == 0
                else ((True, exp_dir_norm),)
            )
        )
        for norm, exp_map in lap_dir_pairs:
            got_lc = nx.laplacian_centrality(G, normalized=norm, weight=w_key)
            err = _dicts_close(got_lc, exp_map, vector_norm_scale=True)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"laplacian_dir(norm={norm})_vs_eigdrop",
                        "match directed eig drop",
                        err,
                    )
                )
                return diffs

    return diffs


# ---------------------------------------------------------------------------
# Main Suite Checker
# ---------------------------------------------------------------------------


def check_centrality_link(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run all 6 centrality & link-analysis differential oracle groups."""
    G = case.graph
    nodes = list(G.nodes())
    w_key: str | None = "weight" if callable(case.weight_arg) else case.weight_arg
    diffs: list[OracleDiscrepancy] = []

    for subcheck in (
        lambda: _check_pagerank(case, G, nodes, w_key),
        lambda: _check_hits(case, G, nodes),
        lambda: _check_betweenness_family(case, G, nodes),
        lambda: _check_closeness_harmonic_load_reaching_trophic(case, G, nodes, w_key),
        lambda: _check_current_flow(case, G, nodes, w_key),
        lambda: _check_spectral_and_laplacian(case, G, nodes, w_key),
    ):
        found = subcheck()
        if found:
            diffs.extend(found)
            return diffs

    return diffs
