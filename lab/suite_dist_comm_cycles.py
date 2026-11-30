"""Differential fuzzing Suite #9: distance, clustering, communities, arborescences, cycles, and k-edge.

Applies maximum combinatorial pressure across:
- Graph classes: Graph, DiGraph, MultiGraph, MultiDiGraph (10% wrapped in
  ``nx.freeze(nx.restricted_view(G, [], []))``)
- Node kinds: int, str, mixed, opaque (+ node literally named ``"weight"``)
- Topologies: empty, singleton, singleton_loop, two_node_edge, disconnected,
  combo_brutal, bipartite, sparse_er, dense_er, parallel
- Weight regimes: unweighted, pos_int, pos_float (incl. ill-conditioned),
  zero_and_pos, neg_and_pos, parallel_cancelling, nan_none_inf,
  decimal_frac_snan, narrow_numpy, node_named_weight
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from numbers import Integral
from typing import Any

import numpy as np
from scipy import linalg as sp_linalg

import networkx as nx
from lab.generators import (
    GRAPH_CLASSES,
    NODE_KINDS,
    GraphCase,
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
from networkx.algorithms import community as nx_comm
from networkx.algorithms import connectivity as nx_conn
from networkx.algorithms.flow import build_residual_network

Discrepancy = OracleDiscrepancy

_SUITE_NAME = "dist_cluster_comm_cycles"

__all__ = [
    "generate_dist_cluster_comm_cases",
    "check_dist_cluster_comm",
]


# ---------------------------------------------------------------------------
# Strict numeric & discrepancy helpers (sNaN / Decimal / Fraction / NumPy safe)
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
    """Return True iff ``x`` is NaN (including Decimal qNaN and sNaN) without raising."""
    if x is None or isinstance(x, (Integral, Fraction)):
        return False
    if isinstance(x, Decimal):
        return x.is_nan()
    try:
        return math.isnan(x)
    except (TypeError, ValueError, OverflowError):
        return False


def _is_snan(x: Any) -> bool:
    """Return True iff ``x`` is a signaling Decimal NaN."""
    return isinstance(x, Decimal) and x.is_snan()


def _is_inf(x: Any) -> bool:
    """Return True iff ``x`` is +/-inf without raising on Decimal/sNaN."""
    if x is None or isinstance(x, (Integral, Fraction)):
        return False
    if isinstance(x, Decimal):
        return x.is_infinite()
    try:
        return math.isinf(x)
    except (TypeError, ValueError, OverflowError):
        return False


def _is_pos_inf(x: Any) -> bool:
    return _is_inf(x) and not _is_nan(x) and bool(x > 0)


def _is_neg_inf(x: Any) -> bool:
    return _is_inf(x) and not _is_nan(x) and bool(x < 0)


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
    tol: float = FLOAT_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
    exact: bool = False,
) -> bool:
    """Strict numeric agreement check matching ``lab/oracles.py`` (never loosens tolerances)."""
    if _is_nan(a) or _is_nan(b):
        return False
    if _is_inf(a) or _is_inf(b):
        return _is_inf(a) and _is_inf(b) and bool((a > 0) == (b > 0))
    if exact:
        if type(a) in (int, float) and type(b) in (int, float):
            return bool(a == b)
        return bool(_to_fraction(a) == _to_fraction(b))
    if type(a) in (int, float) and type(b) in (int, float) and a == b:
        return True
    if type(a) is type(b) and isinstance(a, (Decimal, Fraction)) and a == b:
        return True
    eff_abs_tol = min(abs_tol, tol)
    if not (isinstance(a, Decimal) or isinstance(b, Decimal)):
        try:
            return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=eff_abs_tol)
        except OverflowError:
            pass
    fa = _to_fraction(a)
    fb = _to_fraction(b)
    ftol = Fraction(tol)
    fabs_tol = Fraction(eff_abs_tol)
    return abs(fa - fb) <= max(ftol * max(abs(fa), abs(fb)), fabs_tol)


def _iter_edges(G: nx.Graph) -> list[tuple[Any, Any, Any, dict[str, Any]]]:
    """Return ``[(u, v, key_or_None, attr_dict), ...]`` for any NetworkX graph."""
    if G.is_multigraph():
        return [(u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True)]
    return [(u, v, None, d) for u, v, d in G.edges(data=True)]


def _has_edge(G: nx.Graph, u: Any, v: Any, key: Any) -> bool:
    """Typed edge-membership check supporting both simple and multi graphs."""
    if isinstance(G, nx.MultiGraph):
        return bool(G.has_edge(u, v, key=key))
    return bool(G.has_edge(u, v))


def _str_weight_arg(case: GraphCase) -> str | None:
    """Narrow ``case.weight_arg`` to ``str | None`` for Suite #9 weight specs."""
    return case.weight_arg if isinstance(case.weight_arg, str) else None


def _analyze_weights(
    G: nx.Graph,
    weight_arg: str | None,
) -> dict[str, bool]:
    """Inspect all edge weights (non-loop & loop) without triggering sNaN traps."""
    info = {
        "has_none": False,
        "has_nan": False,
        "has_snan": False,
        "has_inf": False,
        "has_neg_nonloop": False,
        "has_neg_any": False,
        "has_zero_nonloop": False,
        "has_zero_any": False,
        "has_decimal": False,
        "has_fraction": False,
        "has_narrow_np": False,
        "has_narrow_np_int": False,
        "has_narrow_np_float": False,
        "all_finite_pos": True,
        "all_finite_nonneg": True,
        "all_finite": True,
    }
    if weight_arg is None:
        return info

    for u, v, _, d in _iter_edges(G):
        w = d.get(weight_arg, 1)
        if w is None:
            info["has_none"] = True
            info["all_finite"] = False
            info["all_finite_pos"] = False
            info["all_finite_nonneg"] = False
            continue
        if isinstance(w, Decimal):
            info["has_decimal"] = True
            if w.is_snan():
                info["has_snan"] = True
        if isinstance(w, Fraction):
            info["has_fraction"] = True
        if isinstance(w, (np.uint8, np.int8, np.int16)):
            info["has_narrow_np"] = True
            info["has_narrow_np_int"] = True
        elif isinstance(w, (np.float16, np.float32)):
            info["has_narrow_np"] = True
            info["has_narrow_np_float"] = True
        if _is_nan(w):
            info["has_nan"] = True
            info["all_finite"] = False
            info["all_finite_pos"] = False
            info["all_finite_nonneg"] = False
            continue
        if _is_inf(w):
            info["has_inf"] = True
            info["all_finite"] = False
            info["all_finite_pos"] = False
            info["all_finite_nonneg"] = False
            if _is_neg_inf(w):
                info["has_neg_any"] = True
                if u != v:
                    info["has_neg_nonloop"] = True
            continue
        wf = _to_fraction(w)
        if wf < 0:
            info["has_neg_any"] = True
            info["all_finite_pos"] = False
            info["all_finite_nonneg"] = False
            if u != v:
                info["has_neg_nonloop"] = True
        elif wf == 0:
            info["has_zero_any"] = True
            info["all_finite_pos"] = False
            if u != v:
                info["has_zero_nonloop"] = True
    return info


# ---------------------------------------------------------------------------
# Generator: generate_dist_cluster_comm_cases(seed=42, n_cases=100)
# ---------------------------------------------------------------------------


def _populate_topology(
    G: nx.Graph,
    nodes: list[Any],
    topology: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Populate graph edges for Suite #9 topologies."""
    n = len(nodes)
    extra: dict[str, Any] = {}
    G.add_nodes_from(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    def _emit(u: Any, v: Any, min_reps: int = 1, max_reps: int = 3) -> None:
        reps = rng.randint(min_reps, max_reps) if is_multi else 1
        for _ in range(reps):
            G.add_edge(u, v)

    if n == 0 or topology in ("empty", "singleton"):
        return extra

    if topology == "singleton_loop":
        _emit(nodes[0], nodes[0], 1, 3)
        return extra

    if topology == "two_node_edge":
        if n >= 2:
            _emit(nodes[0], nodes[1], 1, 3)
            if is_dir and rng.random() < 0.55:
                _emit(nodes[1], nodes[0], 1, 2)
            if rng.random() < 0.45:
                G.add_edge(nodes[0], nodes[0])
        return extra

    if topology == "bipartite":
        left_n = rng.randint(1, max(1, n - 1)) if n >= 2 else n
        left = nodes[:left_n]
        right = nodes[left_n:]
        p = rng.uniform(0.45, 0.85)
        for u in left:
            for v in right:
                if rng.random() < p:
                    _emit(u, v, 1, 2)
                    if is_dir and rng.random() < 0.45:
                        _emit(v, u, 1, 2)
        if not G.number_of_edges() and left and right:
            _emit(left[0], right[0], 1, 2)
        extra["top_nodes"] = set(left)
        extra["is_bipartite_topo"] = True
        return extra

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
                    if rng.random() < 0.5:
                        _emit(grp[i], grp[j], 1, 2)
        if rng.random() < 0.6:
            G.add_edge(nodes[0], nodes[0])
            if len(groups) >= 2 and len(groups[-1]) == 1:
                G.add_edge(groups[-1][0], groups[-1][0])
        return extra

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
                if is_dir and rng.random() < 0.5:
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
        return extra

    if topology == "sparse_er":
        p = rng.uniform(0.30, 0.50)
    elif topology == "dense_er":
        p = rng.uniform(0.65, 0.92)
    elif topology == "parallel":
        p = rng.uniform(0.45, 0.75)
    else:
        raise ValueError(f"Unknown topology: {topology}")

    if n >= 2 and rng.random() < 0.70:
        for i in range(n - 1):
            _emit(nodes[i], nodes[i + 1], 1, 2)
        if is_dir:
            _emit(nodes[n - 1], nodes[0], 1, 2)

    for i in range(n):
        j_start = 0 if is_dir else i + 1
        for j in range(j_start, n):
            if i == j:
                continue
            if rng.random() < p:
                _emit(nodes[i], nodes[j], 1, 3 if topology == "parallel" else 2)

    if topology == "parallel" and is_multi and n >= 2:
        _emit(nodes[0], nodes[1], 2, 3)

    if rng.random() < 0.50:
        u_loop = rng.choice(nodes)
        _emit(u_loop, u_loop, 1, 2)

    return extra


def _assign_weights(
    G: nx.Graph,
    regime: str,
    rng: random.Random,
    *,
    case_index: int,
) -> tuple[str | None, bool, dict[str, Any]]:
    """Assign edge weights for Suite #9 weight regimes."""
    edges = _iter_edges(G)
    extra: dict[str, Any] = {}

    if regime == "unweighted":
        return None, True, extra

    if regime == "pos_int":
        for _, _, _, d in edges:
            d["weight"] = rng.randint(1, 9)
        return "weight", True, extra

    if regime == "pos_float":
        ill_cond = (case_index == 7) or (rng.random() < 0.30)
        extra["ill_conditioned"] = ill_cond
        if ill_cond:
            pool = [1e-5, 1e-3, 0.125, 1.5, 100.0, 1e5]
            for idx_e, (_, _, _, d) in enumerate(edges):
                if idx_e == 0:
                    d["weight"] = 1e-5
                elif idx_e == 1:
                    d["weight"] = 1e5
                else:
                    d["weight"] = rng.choice(pool)
        else:
            for _, _, _, d in edges:
                d["weight"] = round(rng.uniform(0.25, 9.5), 3)
        return "weight", False, extra

    if regime == "zero_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = 0 if rng.random() < 0.35 else rng.randint(1, 8)
        if nonloops and all(d["weight"] != 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = 0
        return "weight", True, extra

    if regime == "neg_and_pos":
        nonloops = [(u, v, k, d) for u, v, k, d in edges if u != v]
        for _, _, _, d in edges:
            d["weight"] = rng.randint(-5, 6)
        if nonloops and all(d["weight"] >= 0 for _, _, _, d in nonloops):
            nonloops[0][3]["weight"] = -rng.randint(1, 4)
        return "weight", True, extra

    if regime == "parallel_cancelling":
        if G.is_multigraph():
            bundles: dict[Any, list[dict[str, Any]]] = {}
            is_dir = G.is_directed()
            for u, v, _, d in edges:
                if u == v:
                    d["weight"] = rng.choice([-2, 0, 2])
                    continue
                bkey: Any = (u, v) if is_dir else frozenset((u, v))
                bundles.setdefault(bkey, []).append(d)
            made_cancel = False
            for dlist in bundles.values():
                if len(dlist) >= 2 and (not made_cancel or rng.random() < 0.45):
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
                G.add_edge(ns[0], ns[1], weight=3)
                G.add_edge(ns[0], ns[1], weight=-3)
        else:
            for _, _, _, d in edges:
                d["weight"] = rng.randint(-4, 5)
        return "weight", True, extra

    if regime == "nan_none_inf":
        pool_bad: list[Any] = [None, float("nan"), float("inf"), float("-inf")]
        for _, _, _, d in edges:
            if rng.random() < 0.45:
                d["weight"] = rng.choice(pool_bad)
            else:
                d["weight"] = rng.randint(1, 7)
        if edges and not any(
            d["weight"] is None or _is_nan(d["weight"]) or _is_inf(d["weight"])
            for _, _, _, d in edges
        ):
            edges[0][3]["weight"] = rng.choice(pool_bad)
        return "weight", False, extra

    if regime == "decimal_frac_snan":
        include_snan = (case_index == 13) or (case_index != 12 and rng.random() < 0.50)
        extra["has_snan_target"] = include_snan
        finite_pool: list[Any] = [
            Decimal("0.25"),
            Decimal("1.5"),
            Decimal("2.75"),
            Decimal("4"),
            Fraction(1, 3),
            Fraction(3, 4),
            Fraction(5, 2),
        ]
        if include_snan:
            for _, _, _, d in edges:
                r = rng.random()
                if r < 0.25:
                    d["weight"] = Decimal("sNaN")
                elif r < 0.40:
                    d["weight"] = Decimal("NaN")
                elif r < 0.50:
                    d["weight"] = Decimal("Infinity")
                else:
                    d["weight"] = rng.choice(finite_pool)
            if edges and not any(_is_snan(d["weight"]) for _, _, _, d in edges):
                edges[0][3]["weight"] = Decimal("sNaN")
        else:
            use_dec = (case_index == 12) or (rng.random() < 0.5)
            dec_pool = [Decimal("0.5"), Decimal("1.25"), Decimal("2.5"), Decimal("4.0")]
            frac_pool = [Fraction(1, 3), Fraction(2, 5), Fraction(3, 4), Fraction(7, 2)]
            for _, _, _, d in edges:
                d["weight"] = rng.choice(dec_pool if use_dec else frac_pool)
        return "weight", not include_snan, extra

    if regime == "narrow_numpy":
        kind = rng.choice(("uint8", "int8", "int16", "float16", "float32"))
        extra["numpy_dtype"] = kind
        for _, _, _, d in edges:
            if kind == "uint8":
                d["weight"] = np.uint8(rng.randint(1, 20))
            elif kind == "int8":
                d["weight"] = np.int8(rng.randint(1, 15))
            elif kind == "int16":
                d["weight"] = np.int16(rng.randint(-8, 12))
            elif kind == "float16":
                d["weight"] = np.float16(rng.choice([0.5, 1.0, 1.5, 2.0, 3.5, 4.0]))
            else:
                d["weight"] = np.float32(rng.choice([0.25, 0.5, 1.25, 2.5, 4.0]))
        return "weight", True, extra

    if regime == "node_named_weight":
        for _, _, _, d in edges:
            d["weight"] = rng.randint(1, 8)
        return "weight", True, extra

    raise ValueError(f"Unknown weight regime: {regime}")


def generate_dist_cluster_comm_cases(
    seed: int = 42,
    n_cases: int = 100,
) -> list[GraphCase]:
    """Generate ``n_cases`` deterministic brutal test cases for Suite #9."""
    rng = random.Random(seed + 90_000)
    cases: list[GraphCase] = []

    curated: list[tuple[str, str, str, str, int, bool]] = [
        ("Graph", "empty", "int", "unweighted", 0, False),
        ("DiGraph", "singleton", "opaque", "pos_int", 1, False),
        ("MultiGraph", "singleton_loop", "mixed", "pos_int", 1, False),
        ("MultiDiGraph", "two_node_edge", "str", "neg_and_pos", 2, False),
        ("Graph", "bipartite", "opaque", "pos_int", 6, False),
        ("MultiGraph", "combo_brutal", "mixed", "parallel_cancelling", 6, False),
        ("MultiDiGraph", "combo_brutal", "opaque", "neg_and_pos", 5, False),
        ("Graph", "dense_er", "int", "pos_float", 6, True),
        ("DiGraph", "dense_er", "str", "node_named_weight", 5, False),
        ("MultiGraph", "parallel", "str", "node_named_weight", 5, True),
        ("Graph", "sparse_er", "int", "zero_and_pos", 6, False),
        ("MultiGraph", "parallel", "opaque", "nan_none_inf", 5, False),
        ("Graph", "dense_er", "mixed", "decimal_frac_snan", 5, False),
        ("MultiDiGraph", "sparse_er", "int", "decimal_frac_snan", 5, False),
        ("Graph", "combo_brutal", "opaque", "narrow_numpy", 6, False),
        ("DiGraph", "disconnected", "mixed", "pos_int", 6, False),
    ]

    all_gtypes = ("Graph", "DiGraph", "MultiGraph", "MultiDiGraph")
    all_topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "two_node_edge",
        "disconnected",
        "combo_brutal",
        "bipartite",
        "sparse_er",
        "dense_er",
        "parallel",
    )
    all_regimes = (
        "unweighted",
        "pos_int",
        "pos_float",
        "zero_and_pos",
        "neg_and_pos",
        "parallel_cancelling",
        "nan_none_inf",
        "decimal_frac_snan",
        "narrow_numpy",
        "node_named_weight",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n, freeze_view = curated[idx]
        else:
            gtype = rng.choice(all_gtypes)
            topo = rng.choice(all_topos)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(all_regimes)
            freeze_view = rng.random() < 0.10

            if regime == "parallel_cancelling":
                gtype = rng.choice(("MultiGraph", "MultiDiGraph"))
                if topo in ("empty", "singleton", "singleton_loop"):
                    topo = rng.choice(("parallel", "combo_brutal", "dense_er"))
            if topo == "parallel" and gtype in ("Graph", "DiGraph"):
                gtype = "MultiGraph" if gtype == "Graph" else "MultiDiGraph"
            if regime == "node_named_weight" and topo == "empty":
                topo = rng.choice(("sparse_er", "dense_er", "parallel"))

            if topo == "empty":
                n = 0
            elif topo in ("singleton", "singleton_loop"):
                n = 1
            elif topo == "two_node_edge":
                n = 2
            elif gtype in ("DiGraph", "MultiDiGraph"):
                n = rng.randint(3, 5) if rng.random() < 0.70 else rng.randint(6, 7)
            else:
                n = rng.randint(3, 6) if rng.random() < 0.80 else 7

        G: nx.Graph = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        if regime == "node_named_weight" and n >= 1:
            nodes[0] = "weight"
            if len(set(nodes)) < len(nodes):
                nodes = [
                    "weight" if i == 0 else (f"node_{i}" if x == "weight" else x)
                    for i, x in enumerate(nodes)
                ]

        extra = _populate_topology(G, nodes, topo, rng)
        w_arg, exact, w_extra = _assign_weights(G, regime, rng, case_index=idx)
        extra.update(w_extra)
        extra["is_frozen_view"] = freeze_view

        if n >= 2:
            k_term = min(n, rng.randint(2, max(2, min(4, n))))
            extra["steiner_terminals"] = list(rng.sample(nodes, k=k_term))
            extra["ssp_pair"] = (nodes[0], nodes[-1])
        else:
            extra["steiner_terminals"] = list(nodes)
            extra["ssp_pair"] = None

        if freeze_view:
            G = nx.freeze(nx.restricted_view(G, [], []))

        cases.append(
            GraphCase(
                suite=_SUITE_NAME,
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg=w_arg,
                exact_weights=exact,
                extra=extra,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Independent Reference Oracles
# ---------------------------------------------------------------------------


def _ref_bfs_all_pairs(
    G: nx.Graph,
    nodes: list[Any],
) -> dict[Any, dict[Any, int]]:
    """Exact unweighted all-pairs shortest-path lengths via independent BFS."""
    dist: dict[Any, dict[Any, int]] = {}
    for s in nodes:
        d_s: dict[Any, int] = {s: 0}
        q: deque[Any] = deque([s])
        while q:
            u = q.popleft()
            du = d_s[u]
            for v in G[u]:
                if v not in d_s:
                    d_s[v] = du + 1
                    q.append(v)
        dist[s] = d_s
    return dist


def _ref_weighted_all_pairs_nonneg(
    G: nx.Graph,
    nodes: list[Any],
    weight_arg: str,
    *,
    exact: bool = True,
) -> dict[Any, dict[Any, Fraction | float]]:
    """Exact all-pairs Dijkstra reference (Fraction when ``exact`` else float64)."""
    adj: dict[Any, list[tuple[Any, Fraction | float]]] = {u: [] for u in nodes}
    for u in nodes:
        for v in G[u]:
            if u == v:
                continue
            w = resolve_edge_weight(
                G, u, v, weight_arg, default=1, agg="min", ignore_nan=True
            )
            if w is None or _is_nan(w) or _is_pos_inf(w):
                continue
            adj[u].append((v, _to_fraction(w) if exact else float(w)))

    zero: Fraction | float = Fraction(0) if exact else 0.0
    dist: dict[Any, dict[Any, Fraction | float]] = {}
    for s in nodes:
        d_s: dict[Any, Fraction | float] = {s: zero}
        unsettled: set[Any] = {s}
        while unsettled:
            u = min(unsettled, key=lambda x: d_s[x])
            unsettled.remove(u)
            du = d_s[u]
            for v, wv in adj[u]:
                cand = du + wv
                if v not in d_s or cand < d_s[v]:
                    d_s[v] = cand
                    unsettled.add(v)
        dist[s] = d_s
    return dist


def _exact_fraction_solve(
    A_in: list[list[Fraction]],
    B_in: list[list[Fraction]],
) -> list[list[Fraction]] | None:
    """Exact Gauss-Jordan elimination over Q for small ill-conditioned matrices."""
    n = len(A_in)
    m = len(B_in[0])
    A = [row[:] for row in A_in]
    B = [row[:] for row in B_in]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv == -1:
            return None
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            B[col], B[piv] = B[piv], B[col]
        pv = A[col][col]
        for c in range(col, n):
            A[col][c] /= pv
        for c in range(m):
            B[col][c] /= pv
        for r in range(n):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                for c in range(col, n):
                    A[r][c] -= fac * A[col][c]
                for c in range(m):
                    B[r][c] -= fac * B[col][c]
    return B


def _ref_laplacian_pinv_fraction(
    L_frac: list[list[Fraction]],
) -> list[list[Fraction]] | None:
    """Exact pseudoinverse ``L^+ = (L + J/n)^(-1) - J/n`` when rank(L) == n - 1."""
    n = len(L_frac)
    if n == 0:
        return []
    if n == 1:
        return [[Fraction(0)]]
    inv_n = Fraction(1, n)
    M = [[L_frac[i][j] + inv_n for j in range(n)] for i in range(n)]
    I_mat = [
        [Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)
    ]
    M_inv = _exact_fraction_solve(M, I_mat)
    if M_inv is None:
        return None
    return [[M_inv[i][j] - inv_n for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------------------
# Oracle 1: Distance Measures, Wiener & Efficiency
# ---------------------------------------------------------------------------


def _check_distance_wiener_efficiency(
    case: GraphCase,
    diffs: list[OracleDiscrepancy],
    w_info: dict[str, bool] | None = None,
) -> None:
    G = case.graph
    nodes = list(G.nodes())
    n = len(nodes)
    w_arg = _str_weight_arg(case)
    if w_info is None:
        w_info = _analyze_weights(G, w_arg)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    # --- 1A. Efficiency (unweighted; undirected Graph/MultiGraph only) ---
    if is_dir:
        for name, fn in (
            ("global_efficiency", nx.global_efficiency),
            ("local_efficiency", nx.local_efficiency),
        ):
            try:
                out = fn(G)
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_directed", "NetworkXNotImplemented", out
                    )
                )
                return
            except nx.NetworkXNotImplemented:
                pass
    else:
        bfs_dist = _ref_bfs_all_pairs(G, nodes)
        if n < 2:
            ref_ge = 0.0
        else:
            ge_sum = Fraction(0)
            for u in nodes:
                for v, d_uv in bfs_dist[u].items():
                    if u != v and d_uv > 0:
                        ge_sum += Fraction(1, d_uv)
            ref_ge = float(ge_sum / Fraction(n * (n - 1)))
        got_ge = nx.global_efficiency(G)
        if not _num_close(got_ge, ref_ge):
            diffs.append(_make_discrepancy(case, "global_efficiency", ref_ge, got_ge))
            return

        if n == 0:
            ref_le = 0.0
        else:
            le_total = Fraction(0)
            for v in nodes:
                nbrs = [u for u in G[v] if u != v]
                k_nb = len(nbrs)
                if k_nb < 2:
                    continue
                sub = G.subgraph(nbrs)
                sub_dist = _ref_bfs_all_pairs(sub, nbrs)
                sub_sum = Fraction(0)
                for a in nbrs:
                    for b, d_ab in sub_dist[a].items():
                        if a != b and d_ab > 0:
                            sub_sum += Fraction(1, d_ab)
                le_total += sub_sum / Fraction(k_nb * (k_nb - 1))
            ref_le = float(le_total / Fraction(n))
        got_le = nx.local_efficiency(G)
        if not _num_close(got_le, ref_le):
            diffs.append(_make_discrepancy(case, "local_efficiency", ref_le, got_le))
            return

    # --- 1B. Unsupported type checks for Schultz / Gutman / Hyper-Wiener ---
    if is_dir or is_multi:
        for name, fn in (
            ("schultz_index", nx.schultz_index),
            ("gutman_index", nx.gutman_index),
            ("hyper_wiener_index", nx.hyper_wiener_index),
        ):
            try:
                out = fn(G, weight=w_arg)
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_unsupported", "NetworkXNotImplemented", out
                    )
                )
                return
            except nx.NetworkXNotImplemented:
                pass

    # --- 1C. Distance measures & Wiener family ---
    if n == 0:
        for name, fn in (
            ("eccentricity", nx.eccentricity),
            ("diameter", nx.diameter),
            ("radius", nx.radius),
        ):
            try:
                out = fn(G, weight=w_arg)
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_empty", "NetworkXPointlessConcept", out
                    )
                )
                return
            except (nx.NetworkXPointlessConcept, nx.NetworkXError):
                pass
        got_cent = nx.centroid(G, weight=w_arg)
        got_bary = nx.barycenter(G, weight=w_arg)
        if got_cent != [] or got_bary != []:
            diffs.append(
                _make_discrepancy(
                    case, "centroid_barycenter_empty", [], (got_cent, got_bary)
                )
            )
            return
        return

    # Select weight mode: weighted when finite non-neg, else unweighted.
    wm: str | None = (
        w_arg
        if (
            w_arg is not None and w_info["all_finite_nonneg"] and not w_info["has_snan"]
        )
        else None
    )
    label = "unw" if wm is None else f"w({case.weight_regime})"
    use_exact_sp = wm is None or case.exact_weights
    if wm is None:
        ref_d_int = _ref_bfs_all_pairs(G, nodes)
        ref_d: dict[Any, dict[Any, Fraction | float]] = {
            u: {v: Fraction(val) for v, val in row.items()}
            for u, row in ref_d_int.items()
        }
    else:
        ref_d = _ref_weighted_all_pairs_nonneg(G, nodes, wm, exact=use_exact_sp)

    all_reach = all(len(ref_d[u]) == n for u in nodes)

    if not all_reach:
        for name, fn in (
            ("eccentricity", nx.eccentricity),
            ("diameter", nx.diameter),
            ("radius", nx.radius),
            ("center", nx.center),
            ("periphery", nx.periphery),
        ):
            try:
                out = fn(G, weight=wm)
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_disconnected[{label}]", "NetworkXError", out
                    )
                )
                return
            except nx.NetworkXError:
                pass
        if not is_dir:
            for name, fn in (
                ("diameter", nx.diameter),
                ("radius", nx.radius),
                ("center", nx.center),
                ("periphery", nx.periphery),
            ):
                try:
                    out = fn(G, usebounds=True, weight=wm)
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{name}_usebounds_disconnected[{label}]",
                            "NetworkXError",
                            out,
                        )
                    )
                    return
                except nx.NetworkXError:
                    pass
        # KNOWN_BUG: NX_DIJKSTRA_NARROW_NUMPY
        # Raw Dijkstra (weighted.py:1206) preserves narrow NumPy int scalars
        # (np.int8/np.uint8), so centroid/barycenter (distance_measures.py:827
        # `sum(dists.values())`) overflows under -W error::RuntimeWarning on
        # graphs where a node reaches all nodes with sum > 127/255.
        if not (wm is not None and w_info["has_narrow_np_int"]):
            for name, fn in (
                ("barycenter", nx.barycenter),
                ("centroid", nx.centroid),
            ):
                try:
                    out = fn(G, weight=wm)
                    diffs.append(
                        _make_discrepancy(
                            case, f"{name}_disconnected[{label}]", "NetworkXNoPath", out
                        )
                    )
                    return
                except nx.NetworkXNoPath:
                    pass

        wi = nx.wiener_index(G, weight=wm)
        if not _is_pos_inf(wi):
            diffs.append(
                _make_discrepancy(
                    case, f"wiener_disconnected[{label}]", float("inf"), wi
                )
            )
            return
        if not is_dir and not is_multi:
            for name, fn in (
                ("schultz_index", nx.schultz_index),
                ("gutman_index", nx.gutman_index),
                ("hyper_wiener_index", nx.hyper_wiener_index),
            ):
                val = fn(G, weight=wm)
                if not _is_pos_inf(val):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{name}_disconnected[{label}]",
                            float("inf"),
                            val,
                        )
                    )
                    return
        return

    ref_ecc = {u: max(ref_d[u].values()) for u in nodes}
    ref_diam = max(ref_ecc.values())
    ref_rad = min(ref_ecc.values())
    ref_center = {u for u in nodes if ref_ecc[u] == ref_rad}
    ref_periph = {u for u in nodes if ref_ecc[u] == ref_diam}

    got_ecc = nx.eccentricity(G, weight=wm)
    if set(got_ecc.keys()) != set(nodes):
        diffs.append(
            _make_discrepancy(
                case, f"eccentricity_keys[{label}]", set(nodes), set(got_ecc.keys())
            )
        )
        return
    for u in nodes:
        if not _num_close(got_ecc[u], ref_ecc[u]):
            diffs.append(
                _make_discrepancy(
                    case, f"eccentricity[{label}]({u!r})", ref_ecc[u], got_ecc[u]
                )
            )
            return

    # Pass precomputed e=got_ecc for usebounds=False on randomized cases (avoiding
    # 4 redundant all-pairs Dijkstra sweeps) and e=None on curated cases.
    e_arg = None if case.case_index < 16 else got_ecc
    got_diam_f = nx.diameter(G, e=e_arg, usebounds=False, weight=wm)
    got_diam_t = nx.diameter(G, usebounds=True, weight=wm)
    if not _num_close(got_diam_f, ref_diam):
        diffs.append(
            _make_discrepancy(case, f"diameter[{label}]", ref_diam, got_diam_f)
        )
        return
    if not _num_close(got_diam_t, got_diam_f):
        diffs.append(
            _make_discrepancy(
                case, f"diameter_usebounds_parity[{label}]", got_diam_f, got_diam_t
            )
        )
        return

    got_rad_f = nx.radius(G, e=e_arg, usebounds=False, weight=wm)
    got_rad_t = nx.radius(G, usebounds=True, weight=wm)
    if not _num_close(got_rad_f, ref_rad):
        diffs.append(_make_discrepancy(case, f"radius[{label}]", ref_rad, got_rad_f))
        return
    if not _num_close(got_rad_t, got_rad_f):
        diffs.append(
            _make_discrepancy(
                case, f"radius_usebounds_parity[{label}]", got_rad_f, got_rad_t
            )
        )
        return

    got_ctr_f = set(nx.center(G, e=e_arg, usebounds=False, weight=wm))
    got_ctr_t = set(nx.center(G, usebounds=True, weight=wm))
    if use_exact_sp:
        if got_ctr_f != ref_center:
            diffs.append(
                _make_discrepancy(case, f"center[{label}]", ref_center, got_ctr_f)
            )
            return
        if got_ctr_t != got_ctr_f:
            diffs.append(
                _make_discrepancy(
                    case, f"center_usebounds_parity[{label}]", got_ctr_f, got_ctr_t
                )
            )
            return
    else:
        if not got_ctr_f or any(
            u not in ref_ecc or not _num_close(ref_ecc[u], ref_rad) for u in got_ctr_f
        ):
            diffs.append(
                _make_discrepancy(case, f"center_val[{label}]", ref_rad, got_ctr_f)
            )
            return
        if not got_ctr_t or any(
            u not in ref_ecc or not _num_close(ref_ecc[u], ref_rad) for u in got_ctr_t
        ):
            diffs.append(
                _make_discrepancy(
                    case, f"center_usebounds_val[{label}]", ref_rad, got_ctr_t
                )
            )
            return
        near_ctr = {u for u in nodes if _num_close(ref_ecc[u], ref_rad)}
        if len(near_ctr) == 1 and (got_ctr_f != ref_center or got_ctr_t != ref_center):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"center_unique[{label}]",
                    ref_center,
                    (got_ctr_f, got_ctr_t),
                )
            )
            return

    got_per_f = set(nx.periphery(G, e=e_arg, usebounds=False, weight=wm))
    got_per_t = set(nx.periphery(G, usebounds=True, weight=wm))
    if use_exact_sp:
        if got_per_f != ref_periph:
            diffs.append(
                _make_discrepancy(case, f"periphery[{label}]", ref_periph, got_per_f)
            )
            return
        if got_per_t != got_per_f:
            diffs.append(
                _make_discrepancy(
                    case, f"periphery_usebounds_parity[{label}]", got_per_f, got_per_t
                )
            )
            return
    else:
        if not got_per_f or any(
            u not in ref_ecc or not _num_close(ref_ecc[u], ref_diam) for u in got_per_f
        ):
            diffs.append(
                _make_discrepancy(case, f"periphery_val[{label}]", ref_diam, got_per_f)
            )
            return
        if not got_per_t or any(
            u not in ref_ecc or not _num_close(ref_ecc[u], ref_diam) for u in got_per_t
        ):
            diffs.append(
                _make_discrepancy(
                    case, f"periphery_usebounds_val[{label}]", ref_diam, got_per_t
                )
            )
            return
        near_per = {u for u in nodes if _num_close(ref_ecc[u], ref_diam)}
        if len(near_per) == 1 and (got_per_f != ref_periph or got_per_t != ref_periph):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"periphery_unique[{label}]",
                    ref_periph,
                    (got_per_f, got_per_t),
                )
            )
            return

    bary_sums: dict[Any, Fraction | float] = {
        u: (
            sum(ref_d[u].values(), Fraction(0))
            if use_exact_sp
            else sum(float(x) for x in ref_d[u].values())
        )
        for u in nodes
    }
    min_bary = min(bary_sums.values())
    ref_bary = {u for u in nodes if bary_sums[u] == min_bary}
    # KNOWN_BUG: NX_DIJKSTRA_NARROW_NUMPY
    # Raw Dijkstra (weighted.py:1206) preserves narrow NumPy int scalars
    # (np.int8/np.uint8), so centroid/barycenter (distance_measures.py:827
    # `sum(dists.values())`) overflows under -W error::RuntimeWarning
    # (repro: seed=24, case=93, DiGraph bipartite int8).
    if not (wm is not None and w_info["has_narrow_np_int"]):
        got_bary = set(nx.barycenter(G, weight=wm))
        got_cent = set(nx.centroid(G, weight=wm))
        if got_bary != got_cent:
            diffs.append(
                _make_discrepancy(
                    case, f"barycenter_vs_centroid[{label}]", got_cent, got_bary
                )
            )
            return
        if use_exact_sp and got_bary != ref_bary:
            diffs.append(
                _make_discrepancy(case, f"barycenter[{label}]", ref_bary, got_bary)
            )
            return
        if not got_bary:
            diffs.append(
                _make_discrepancy(
                    case, f"barycenter_nonempty[{label}]", ref_bary, got_bary
                )
            )
            return
        for u in got_bary:
            if u not in bary_sums or not _num_close(bary_sums[u], min_bary):
                diffs.append(
                    _make_discrepancy(
                        case, f"barycenter_val[{label}]", min_bary, bary_sums.get(u)
                    )
                )
                return
        if not use_exact_sp:
            near_bary = {u for u in nodes if _num_close(bary_sums[u], min_bary)}
            if len(near_bary) == 1 and got_bary != ref_bary:
                diffs.append(
                    _make_discrepancy(
                        case, f"barycenter_unique[{label}]", ref_bary, got_bary
                    )
                )
                return

    total_d: Fraction | float = (
        sum(bary_sums.values(), Fraction(0))
        if use_exact_sp
        else sum(float(x) for x in bary_sums.values())
    )
    ref_wiener = total_d if is_dir else total_d / 2
    got_wiener = nx.wiener_index(G, weight=wm)
    if not _num_close(got_wiener, ref_wiener):
        diffs.append(
            _make_discrepancy(case, f"wiener_index[{label}]", ref_wiener, got_wiener)
        )
        return

    if not is_dir and not is_multi:
        deg = dict(G.degree())
        s_tot: Fraction | float = Fraction(0) if use_exact_sp else 0.0
        g_tot: Fraction | float = Fraction(0) if use_exact_sp else 0.0
        hw_tot: Fraction | float = Fraction(0) if use_exact_sp else 0.0
        for u in nodes:
            du = deg[u]
            for v in nodes:
                dist_uv = ref_d[u][v]
                s_tot += dist_uv * (du + deg[v])
                g_tot += dist_uv * du * deg[v]
                hw_tot += dist_uv + dist_uv * dist_uv
        for name, fn, ref_v in (
            ("schultz_index", nx.schultz_index, s_tot / 2),
            ("gutman_index", nx.gutman_index, g_tot / 2),
            ("hyper_wiener_index", nx.hyper_wiener_index, hw_tot / 2),
        ):
            got_v = fn(G, weight=wm)
            if not _num_close(got_v, ref_v):
                diffs.append(_make_discrepancy(case, f"{name}[{label}]", ref_v, got_v))
                return


# ---------------------------------------------------------------------------
# Oracle 2: Resistance Distance, Effective Resistance & Kemeny Exact Identity
# ---------------------------------------------------------------------------


def _build_conductance_matrix(
    G: nx.Graph,
    nodes: list[Any],
    weight: str | None,
    invert_weight: bool,
    *,
    use_exact: bool = False,
) -> tuple[np.ndarray | None, list[list[Fraction]] | None, bool, bool]:
    """Build conductance adjacency matching NetworkX (self-loops ignored).

    When ``invert_weight=True``, ``1 / (+/-inf) == 0.0`` (open circuit), while
    ``0``, ``None``, ``NaN``, ``sNaN`` are invalid.
    When ``invert_weight=False``, ``None``, ``NaN``, ``sNaN``, ``+/-inf`` are invalid.
    """
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    A_np = np.zeros((n, n), dtype=float)
    A_frac: list[list[Fraction]] | None = (
        [[Fraction(0) for _ in range(n)] for _ in range(n)] if use_exact else None
    )
    all_pos = True
    for u, v, _, d in _iter_edges(G):
        if u == v:
            continue
        w = 1 if weight is None else d.get(weight, 1)
        if w is None or _is_nan(w):
            return None, None, False, True
        if _is_inf(w):
            if invert_weight:
                continue
            return None, None, False, True
        if use_exact and A_frac is not None:
            wf = _to_fraction(w)
            if invert_weight:
                if wf == 0:
                    return None, None, False, True
                cf = Fraction(1) / wf
            else:
                cf = wf
            if cf <= 0:
                all_pos = False
            iu, iv = idx[u], idx[v]
            A_frac[iu][iv] += cf
            A_frac[iv][iu] += cf
            c_flt = float(cf)
            A_np[iu, iv] += c_flt
            A_np[iv, iu] += c_flt
        else:
            w_flt = float(w)
            if invert_weight:
                if w_flt == 0.0:
                    return None, None, False, True
                c_flt = 1.0 / w_flt
            else:
                c_flt = w_flt
            if not math.isfinite(c_flt):
                return None, None, False, True
            if c_flt <= 0.0:
                all_pos = False
            iu, iv = idx[u], idx[v]
            A_np[iu, iv] += c_flt
            A_np[iv, iu] += c_flt
    return A_np, A_frac, all_pos, False


def _is_adj_connected_np(A: np.ndarray) -> bool:
    n = A.shape[0]
    if n <= 1:
        return True
    seen = {0}
    q: deque[int] = deque([0])
    while q:
        u = q.popleft()
        for v in range(n):
            if v not in seen and A[u, v] != 0.0:
                seen.add(v)
                q.append(v)
    return len(seen) == n


def _check_resistance_kemeny(
    case: GraphCase,
    diffs: list[OracleDiscrepancy],
    w_info: dict[str, bool] | None = None,
) -> None:
    G = case.graph
    nodes = list(G.nodes())
    n = len(nodes)
    w_arg = _str_weight_arg(case)
    if w_info is None:
        w_info = _analyze_weights(G, w_arg)
    is_dir = G.is_directed()

    if is_dir:
        for name, call in (
            ("resistance_distance", lambda: nx.resistance_distance(G, weight=w_arg)),
            (
                "effective_graph_resistance",
                lambda: nx.effective_graph_resistance(G, weight=w_arg),
            ),
            ("kemeny_constant", lambda: nx.kemeny_constant(G, weight=w_arg)),
        ):
            try:
                out = call()
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_directed", "NetworkXNotImplemented", out
                    )
                )
                return
            except nx.NetworkXNotImplemented:
                pass
        return

    if n == 0:
        for name, call in (
            ("resistance_distance", lambda: nx.resistance_distance(G, weight=w_arg)),
            (
                "effective_graph_resistance",
                lambda: nx.effective_graph_resistance(G, weight=w_arg),
            ),
            ("kemeny_constant", lambda: nx.kemeny_constant(G, weight=w_arg)),
        ):
            try:
                out = call()
                diffs.append(
                    _make_discrepancy(case, f"{name}_empty", "NetworkXError", out)
                )
                return
            except nx.NetworkXError:
                pass
        return

    # --- 2A. Resistance distance & Effective Graph Resistance ---
    if w_arg is None:
        weight_modes: list[tuple[str | None, bool]] = [(None, True)]
    elif case.case_index < 16 or case.weight_regime in (
        "parallel_cancelling",
        "nan_none_inf",
        "decimal_frac_snan",
        "narrow_numpy",
        "zero_and_pos",
    ):
        weight_modes = [(w_arg, True), (w_arg, False)]
    else:
        weight_modes = [(w_arg, case.case_index % 2 == 0)]
    is_ill_cond = bool(case.extra.get("ill_conditioned", False))
    check_pair_api = case.case_index < 16

    for wm, inv_w in weight_modes:
        label = f"{'unw' if wm is None else case.weight_regime},inv={inv_w}"
        use_exact = is_ill_cond and n <= 6
        A_np, A_frac, all_pos, has_invalid = _build_conductance_matrix(
            G, nodes, wm, inv_w, use_exact=use_exact
        )

        if has_invalid:
            if nx.is_connected(G) and n >= 2:
                for name, call in (
                    (
                        "resistance_distance",
                        lambda: nx.resistance_distance(
                            G, weight=wm, invert_weight=inv_w
                        ),
                    ),
                    (
                        "effective_graph_resistance",
                        lambda: nx.effective_graph_resistance(
                            G, weight=wm, invert_weight=inv_w
                        ),
                    ),
                ):
                    try:
                        out = call()
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{name}_invalid_wt[{label}]",
                                "NetworkXError/ZeroDivisionError/ValueError",
                                out,
                            )
                        )
                        return
                    except (
                        nx.NetworkXError,
                        ZeroDivisionError,
                        ValueError,
                        TypeError,
                        InvalidOperation,
                    ):
                        pass
            continue

        assert A_np is not None
        eff_conn = nx.is_connected(G) and _is_adj_connected_np(A_np)

        if not eff_conn:
            try:
                out = nx.resistance_distance(G, weight=wm, invert_weight=inv_w)
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"resistance_distance_disconnected[{label}]",
                        "NetworkXError",
                        out,
                    )
                )
                return
            except nx.NetworkXError:
                pass
            got_egr = nx.effective_graph_resistance(G, weight=wm, invert_weight=inv_w)
            if not _is_pos_inf(got_egr):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"effective_graph_resistance_disconnected[{label}]",
                        float("inf"),
                        got_egr,
                    )
                )
                return
            continue

        L_np = np.diag(A_np.sum(axis=1)) - A_np
        eig_L = sp_linalg.eigvalsh(L_np)
        max_abs_eig = float(np.max(np.abs(eig_L))) if n > 0 else 0.0
        if (
            not all_pos
            and n >= 2
            and max_abs_eig > 0
            and float(np.min(np.abs(np.sort(np.abs(eig_L))[1:]))) < 1e-8 * max_abs_eig
        ):
            continue

        if use_exact and A_frac is not None:
            L_frac = [[Fraction(0) for _ in range(n)] for _ in range(n)]
            for i in range(n):
                L_frac[i][i] = sum(A_frac[i], Fraction(0))
                for j in range(n):
                    if i != j:
                        L_frac[i][j] = -A_frac[i][j]
            L_pinv_frac = _ref_laplacian_pinv_fraction(L_frac)
            if L_pinv_frac is None:
                continue
            ref_R = [
                [
                    float(L_pinv_frac[i][i] + L_pinv_frac[j][j] - 2 * L_pinv_frac[i][j])
                    for j in range(n)
                ]
                for i in range(n)
            ]
            ref_egr = float(
                sum(
                    L_pinv_frac[i][i] + L_pinv_frac[j][j] - 2 * L_pinv_frac[i][j]
                    for i in range(n)
                    for j in range(i + 1, n)
                )
            )
        else:
            pinv_np = np.linalg.pinv(L_np)
            ref_R = [
                [
                    float(pinv_np[i, i] + pinv_np[j, j] - 2.0 * pinv_np[i, j])
                    for j in range(n)
                ]
                for i in range(n)
            ]
            ref_egr = sum(ref_R[i][j] for i in range(n) for j in range(i + 1, n))

        got_rd_all = nx.resistance_distance(G, weight=wm, invert_weight=inv_w)
        got_egr = nx.effective_graph_resistance(G, weight=wm, invert_weight=inv_w)

        sum_upper = 0.0
        for i, u in enumerate(nodes):
            for j, v in enumerate(nodes):
                got_val = got_rd_all[u][v]
                if not _num_close(got_val, ref_R[i][j]):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"resistance_distance_all[{label}]({u!r},{v!r})",
                            ref_R[i][j],
                            got_val,
                        )
                    )
                    return
                if i < j:
                    sum_upper += got_val

        if n >= 2 and check_pair_api:
            u0, v0 = nodes[0], nodes[-1]
            got_pair = nx.resistance_distance(G, u0, v0, weight=wm, invert_weight=inv_w)
            if not _num_close(got_pair, ref_R[0][n - 1]):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"resistance_distance_pair[{label}]({u0!r},{v0!r})",
                        ref_R[0][n - 1],
                        got_pair,
                    )
                )
                return

        if not _num_close(got_egr, ref_egr):
            diffs.append(
                _make_discrepancy(
                    case, f"effective_graph_resistance[{label}]", ref_egr, got_egr
                )
            )
            return
        if not _num_close(sum_upper, got_egr):
            diffs.append(
                _make_discrepancy(
                    case, f"resistance_sum_vs_egr[{label}]", sum_upper, got_egr
                )
            )
            return

    # --- 2B. Kemeny Constant vs Markov Fundamental Matrix tr((I - P + Pi)^(-1)) - 1 ---
    kem_wm = w_arg
    label = "unw" if kem_wm is None else case.weight_regime
    if kem_wm is not None and (
        w_info["has_none"]
        or w_info["has_nan"]
        or w_info["has_snan"]
        or w_info["has_inf"]
        or w_info["has_neg_any"]
    ):
        try:
            out = nx.kemeny_constant(G, weight=kem_wm)
            diffs.append(
                _make_discrepancy(
                    case, f"kemeny_invalid_or_neg[{label}]", "NetworkXError", out
                )
            )
            return
        except nx.NetworkXError:
            pass
        return

    idx = {u: i for i, u in enumerate(nodes)}
    A_kem = np.zeros((n, n), dtype=float)
    for u, v, _, d in _iter_edges(G):
        wt = 1.0 if kem_wm is None else float(d.get(kem_wm, 1))
        iu, iv = idx[u], idx[v]
        if iu == iv:
            A_kem[iu, iu] += wt
        else:
            A_kem[iu, iv] += wt
            A_kem[iv, iu] += wt

    if not nx.is_connected(G) or not _is_adj_connected_np(A_kem):
        try:
            out = nx.kemeny_constant(G, weight=kem_wm)
            diffs.append(
                _make_discrepancy(
                    case, f"kemeny_disconnected[{label}]", "NetworkXError", out
                )
            )
            return
        except nx.NetworkXError:
            pass
        return

    if n == 1:
        got_k = nx.kemeny_constant(G, weight=kem_wm)
        if not _num_close(got_k, 0.0):
            diffs.append(
                _make_discrepancy(case, f"kemeny_singleton[{label}]", 0.0, got_k)
            )
        return

    row_sums = A_kem.sum(axis=1)
    total_deg = float(row_sums.sum())
    if np.any(row_sums == 0.0) or total_deg == 0.0:
        return
    if is_ill_cond and n <= 6:
        A_kf = [[Fraction(0) for _ in range(n)] for _ in range(n)]
        for u, v, _, d in _iter_edges(G):
            wtf = Fraction(1) if kem_wm is None else _to_fraction(d.get(kem_wm, 1))
            iu, iv = idx[u], idx[v]
            if iu == iv:
                A_kf[iu][iu] += wtf
            else:
                A_kf[iu][iv] += wtf
                A_kf[iv][iu] += wtf
        rs_f = [sum(A_kf[i], Fraction(0)) for i in range(n)]
        td_f = sum(rs_f, Fraction(0))
        pi_f = [r / td_f for r in rs_f]
        M_f = [
            [
                (Fraction(1) if i == j else Fraction(0))
                - (A_kf[i][j] / rs_f[i])
                + pi_f[j]
                for j in range(n)
            ]
            for i in range(n)
        ]
        I_f = [
            [Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)
        ]
        Z_f = _exact_fraction_solve(M_f, I_f)
        if Z_f is None:
            return
        ref_kemeny = float(sum(Z_f[i][i] for i in range(n)) - Fraction(1))
    else:
        P_mat = A_kem / row_sums[:, None]
        pi_vec = row_sums / total_deg
        Pi_mat = np.broadcast_to(pi_vec, (n, n))
        Z_mat = sp_linalg.inv(np.eye(n) - P_mat + Pi_mat)
        ref_kemeny = float(np.trace(Z_mat) - 1.0)

    got_k = nx.kemeny_constant(G, weight=kem_wm)
    if not _num_close(got_k, ref_kemeny):
        diffs.append(
            _make_discrepancy(case, f"kemeny_constant[{label}]", ref_kemeny, got_k)
        )


# ---------------------------------------------------------------------------
# Oracle 3: Clustering & Triangles
# ---------------------------------------------------------------------------


def _check_clustering_triangles(
    case: GraphCase,
    diffs: list[OracleDiscrepancy],
    w_info: dict[str, bool] | None = None,
) -> None:
    G = case.graph
    nodes = list(G.nodes())
    n = len(nodes)
    w_arg = _str_weight_arg(case)
    if w_info is None:
        w_info = _analyze_weights(G, w_arg)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    nbrs_undir: dict[Any, set[Any]] = {u: set(G[u]) - {u} for u in nodes}

    # --- 3A. triangles (undirected Graph & MultiGraph) ---
    if is_dir:
        try:
            out = nx.triangles(G)
            diffs.append(
                _make_discrepancy(
                    case, "triangles_directed", "NetworkXNotImplemented", out
                )
            )
            return
        except nx.NetworkXNotImplemented:
            pass
    else:
        ref_tri: dict[Any, int] = dict.fromkeys(nodes, 0)
        for i in range(n):
            u = nodes[i]
            nu = nbrs_undir[u]
            for j in range(i + 1, n):
                v = nodes[j]
                if v not in nu:
                    continue
                nv = nbrs_undir[v]
                for k in range(j + 1, n):
                    w = nodes[k]
                    if w in nu and w in nv:
                        ref_tri[u] += 1
                        ref_tri[v] += 1
                        ref_tri[w] += 1

        got_tri_all = nx.triangles(G)
        if got_tri_all != ref_tri:
            diffs.append(_make_discrepancy(case, "triangles_all", ref_tri, got_tri_all))
            return
        got_tri_nodes = nx.triangles(G, nodes)
        if got_tri_nodes != got_tri_all:
            diffs.append(
                _make_discrepancy(
                    case, "triangles_all_vs_nodes", got_tri_all, got_tri_nodes
                )
            )
            return
        if nodes:
            u0 = nodes[0]
            got_tri_single = nx.triangles(G, u0)
            if got_tri_single != ref_tri[u0]:
                diffs.append(
                    _make_discrepancy(
                        case, f"triangles_single({u0!r})", ref_tri[u0], got_tri_single
                    )
                )
                return

    # --- 3B. square_clustering (undirected Graph & MultiGraph) ---
    if is_dir:
        try:
            out = nx.square_clustering(G)
            diffs.append(
                _make_discrepancy(
                    case, "square_clustering_directed", "NetworkXNotImplemented", out
                )
            )
            return
        except nx.NetworkXNotImplemented:
            pass
    else:
        ref_sq: dict[Any, float] = {}
        for v in nodes:
            nv_list = list(nbrs_undir[v])
            num = 0
            den = 0
            for i in range(len(nv_list)):
                u = nv_list[i]
                nu = nbrs_undir[u]
                for j in range(i + 1, len(nv_list)):
                    w = nv_list[j]
                    nw = nbrs_undir[w]
                    q_uw = len((nu & nw) - {v})
                    theta = 1 if w in nu else 0
                    a_uw = (len(nu) - 1 - q_uw - theta) + (len(nw) - 1 - q_uw - theta)
                    num += q_uw
                    den += q_uw + a_uw
            ref_sq[v] = 0.0 if den == 0 else num / den
        got_sq = nx.square_clustering(G)
        for v in nodes:
            if not _num_close(got_sq[v], ref_sq[v]):
                diffs.append(
                    _make_discrepancy(
                        case, f"square_clustering({v!r})", ref_sq[v], got_sq[v]
                    )
                )
                return

    # --- 3C. transitivity, clustering, average_clustering (simple Graph & DiGraph) ---
    if is_multi:
        for name, call in (
            ("transitivity", lambda: nx.transitivity(G)),
            ("clustering", lambda: nx.clustering(G)),
            ("average_clustering", lambda: nx.average_clustering(G)),
        ):
            try:
                out = call()
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_multigraph", "NetworkXNotImplemented", out
                    )
                )
                return
            except nx.NetworkXNotImplemented:
                pass
    else:
        tri_sum = 0
        triad_sum = 0
        for v in nodes:
            nv = set(G[v]) - {v}
            dv = len(nv)
            triad_sum += dv * (dv - 1)
            for u in nv:
                nu = set(G[u]) - {u}
                tri_sum += len(nv & nu)
        ref_trans = 0.0 if tri_sum == 0 else tri_sum / triad_sum
        got_trans = nx.transitivity(G)
        if not _num_close(got_trans, ref_trans):
            diffs.append(_make_discrepancy(case, "transitivity", ref_trans, got_trans))
            return

        if not isinstance(G, nx.DiGraph):
            ref_c_unw: dict[Any, float] = {}
            for v in nodes:
                nv = nbrs_undir[v]
                dv = len(nv)
                if dv < 2:
                    ref_c_unw[v] = 0.0
                else:
                    t2 = sum(len(nv & nbrs_undir[u]) for u in nv)
                    ref_c_unw[v] = t2 / (dv * (dv - 1))
        else:
            preds = {u: set(G.predecessors(u)) - {u} for u in nodes}
            succs = {u: set(G.successors(u)) - {u} for u in nodes}
            a_sym = {
                (a, b): int(b in succs[a]) + int(a in succs[b])
                for a in nodes
                for b in nodes
                if a != b
            }
            ref_c_unw = {}
            for v in nodes:
                dt = len(preds[v]) + len(succs[v])
                db = len(preds[v] & succs[v])
                denom = (dt * (dt - 1) - 2 * db) * 2
                if denom == 0:
                    ref_c_unw[v] = 0.0
                    continue
                t_val = 0
                for u in nodes:
                    if u == v or a_sym[(v, u)] == 0:
                        continue
                    for w in nodes:
                        if w in (v, u):
                            continue
                        t_val += a_sym[(v, u)] * a_sym[(u, w)] * a_sym[(w, v)]
                ref_c_unw[v] = t_val / denom

        got_c_unw = nx.clustering(G, weight=None)
        for v in nodes:
            if not _num_close(got_c_unw[v], ref_c_unw[v]):
                diffs.append(
                    _make_discrepancy(
                        case, f"clustering_unw({v!r})", ref_c_unw[v], got_c_unw[v]
                    )
                )
                return
        if n > 0:
            ref_avg = sum(ref_c_unw.values()) / n
            got_avg = nx.average_clustering(G, weight=None)
            if not _num_close(got_avg, ref_avg):
                diffs.append(
                    _make_discrepancy(case, "average_clustering_unw", ref_avg, got_avg)
                )
                return
            nz_vals = [val for val in ref_c_unw.values() if val != 0]
            if not nz_vals:
                try:
                    out = nx.average_clustering(G, weight=None, count_zeros=False)
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "average_clustering_allzeros_nozeros",
                            "ZeroDivisionError",
                            out,
                        )
                    )
                    return
                except ZeroDivisionError:
                    pass
            else:
                ref_avg_nz = sum(nz_vals) / len(nz_vals)
                got_avg_nz = nx.average_clustering(G, weight=None, count_zeros=False)
                if not _num_close(got_avg_nz, ref_avg_nz):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            "average_clustering_unw_nozeros",
                            ref_avg_nz,
                            got_avg_nz,
                        )
                    )
                    return

        # Weighted clustering (exact Fraction normalization + math.cbrt)
        if w_arg is not None and w_info["all_finite_nonneg"] and not w_info["has_snan"]:
            edge_wts: dict[tuple[Any, Any], Fraction] = {}
            max_w = Fraction(0)
            for u, v, _, d in _iter_edges(G):
                if u == v:
                    continue
                wf = _to_fraction(d.get(w_arg, 1))
                edge_wts[(u, v)] = wf
                if not is_dir:
                    edge_wts[(v, u)] = wf
                if wf > max_w:
                    max_w = wf

            ref_c_w: dict[Any, float] = {}
            if max_w == 0:
                ref_c_w = dict.fromkeys(nodes, 0.0)
            elif not isinstance(G, nx.DiGraph):
                for v in nodes:
                    nv = nbrs_undir[v]
                    dv = len(nv)
                    if dv < 2:
                        ref_c_w[v] = 0.0
                        continue
                    wt_sum = 0.0
                    for u in nv:
                        w_vu = edge_wts[(v, u)] / max_w
                        for w in nv & nbrs_undir[u]:
                            w_vw = edge_wts[(v, w)] / max_w
                            w_uw = edge_wts[(u, w)] / max_w
                            wt_sum += math.cbrt(float(w_vu * w_vw * w_uw))
                    ref_c_w[v] = wt_sum / (dv * (dv - 1))
            else:
                preds = {u: set(G.predecessors(u)) - {u} for u in nodes}
                succs = {u: set(G.successors(u)) - {u} for u in nodes}
                for v in nodes:
                    dt = len(preds[v]) + len(succs[v])
                    db = len(preds[v] & succs[v])
                    denom = (dt * (dt - 1) - 2 * db) * 2
                    if denom == 0:
                        ref_c_w[v] = 0.0
                        continue
                    t_w = 0.0
                    for u in nodes:
                        if u == v:
                            continue
                        w_vu_sum = math.cbrt(
                            float(edge_wts.get((v, u), Fraction(0)) / max_w)
                        ) + math.cbrt(float(edge_wts.get((u, v), Fraction(0)) / max_w))
                        if w_vu_sum == 0.0:
                            continue
                        for w in nodes:
                            if w in (v, u):
                                continue
                            w_uw_sum = math.cbrt(
                                float(edge_wts.get((u, w), Fraction(0)) / max_w)
                            ) + math.cbrt(
                                float(edge_wts.get((w, u), Fraction(0)) / max_w)
                            )
                            w_wv_sum = math.cbrt(
                                float(edge_wts.get((w, v), Fraction(0)) / max_w)
                            ) + math.cbrt(
                                float(edge_wts.get((v, w), Fraction(0)) / max_w)
                            )
                            t_w += w_vu_sum * w_uw_sum * w_wv_sum
                    ref_c_w[v] = t_w / denom

            got_c_w = nx.clustering(G, weight=w_arg)
            for v in nodes:
                if not _num_close(got_c_w[v], ref_c_w[v]):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"clustering_weighted[{case.weight_regime}]({v!r})",
                            ref_c_w[v],
                            got_c_w[v],
                        )
                    )
                    return
            if n > 0:
                ref_avg_w = sum(ref_c_w.values()) / n
                got_avg_w = nx.average_clustering(G, weight=w_arg)
                if not _num_close(got_avg_w, ref_avg_w):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"average_clustering_weighted[{case.weight_regime}]",
                            ref_avg_w,
                            got_avg_w,
                        )
                    )
                    return

    # --- 3D. bipartite.robins_alexander_clustering (undirected simple bipartite) ---
    if not is_dir and not is_multi and nx_bip.is_bipartite(G):
        c4_count = 0
        for a, b, c, d in itertools.combinations(nodes, 4):
            for x, y, z, t in ((a, b, c, d), (a, b, d, c), (a, c, b, d)):
                if (
                    y in nbrs_undir[x]
                    and z in nbrs_undir[y]
                    and t in nbrs_undir[z]
                    and x in nbrs_undir[t]
                ):
                    c4_count += 1
        l3_twice = 0
        for a in nodes:
            for b in nbrs_undir[a]:
                for c in nbrs_undir[b]:
                    if c == a:
                        continue
                    for d in nbrs_undir[c]:
                        if d != a and d != b:
                            l3_twice += 1
        l3 = l3_twice // 2
        ref_ra = 0.0 if l3 == 0 else (4 * c4_count) / l3
        got_ra = nx_bip.robins_alexander_clustering(G)
        if not _num_close(got_ra, ref_ra):
            diffs.append(
                _make_discrepancy(case, "robins_alexander_clustering", ref_ra, got_ra)
            )


# ---------------------------------------------------------------------------
# Oracle 4: Community Detection & Quality
# ---------------------------------------------------------------------------


def _validate_partition(
    nodes: list[Any],
    partition: list[set[Any]],
) -> str | None:
    seen: set[Any] = set()
    for block in partition:
        if not block:
            return "empty community block in partition"
        if not seen.isdisjoint(block):
            return f"overlapping block {block!r}"
        seen |= block
    if seen != set(nodes):
        return f"union {seen!r} != V {set(nodes)!r}"
    return None


def _ref_modularity(
    G: nx.Graph,
    partition: list[set[Any]],
    weight: str | None,
    *,
    exact: bool = True,
) -> Fraction | float:
    """Independent exact modularity from the adjacency-matrix definition."""
    nodes = list(G.nodes())
    if not nodes:
        return Fraction(0) if exact else 0.0
    comm_of = {u: cid for cid, blk in enumerate(partition) for u in blk}
    is_dir = G.is_directed()
    edges = _iter_edges(G)

    # Fast exact integer path (avoids Fraction object overhead on int / unweighted graphs).
    if weight is None or (
        exact and all(isinstance(d.get(weight, 1), Integral) for _, _, _, d in edges)
    ):
        in_i: dict[Any, int] = dict.fromkeys(nodes, 0)
        out_i: dict[Any, int] = dict.fromkeys(nodes, 0)
        intra_i = [0] * len(partition)
        for u, v, _, d in edges:
            wi = 1 if weight is None else int(d.get(weight, 1))
            if is_dir:
                out_i[u] += wi
                in_i[v] += wi
                if comm_of[u] == comm_of[v]:
                    intra_i[comm_of[u]] += wi
            else:
                out_i[u] += wi
                out_i[v] += wi
                if comm_of[u] == comm_of[v]:
                    intra_i[comm_of[u]] += wi
        if is_dir:
            mi = sum(out_i.values())
            if mi == 0:
                return Fraction(0)
            num = 0
            for cid, blk in enumerate(partition):
                k_out_i = sum(out_i[u] for u in blk)
                k_in_i = sum(in_i[u] for u in blk)
                num += intra_i[cid] * mi - k_out_i * k_in_i
            return Fraction(num, mi * mi)
        ds_i = sum(out_i.values())
        if ds_i == 0:
            return Fraction(0)
        num = 0
        for cid, blk in enumerate(partition):
            k_c_i = sum(out_i[u] for u in blk)
            num += 2 * intra_i[cid] * ds_i - k_c_i * k_c_i
        return Fraction(num, ds_i * ds_i)

    zero: Fraction | float = Fraction(0) if exact else 0.0
    in_deg: dict[Any, Fraction | float] = {u: zero for u in nodes}
    out_deg: dict[Any, Fraction | float] = {u: zero for u in nodes}
    intra_by_c: dict[int, Fraction | float] = {
        cid: zero for cid in range(len(partition))
    }

    for u, v, _, d in edges:
        raw = d.get(weight, 1)
        w: Fraction | float = _to_fraction(raw) if exact else float(raw)
        if is_dir:
            out_deg[u] += w
            in_deg[v] += w
            if comm_of[u] == comm_of[v]:
                intra_by_c[comm_of[u]] += w
        else:
            out_deg[u] += w
            out_deg[v] += w
            if comm_of[u] == comm_of[v]:
                intra_by_c[comm_of[u]] += w

    if is_dir:
        m = sum(out_deg.values(), zero)
        if m == 0:
            return zero
        q = zero
        for cid, blk in enumerate(partition):
            k_out = sum((out_deg[u] for u in blk), zero)
            k_in = sum((in_deg[u] for u in blk), zero)
            q += intra_by_c[cid] / m - (k_out * k_in) / (m * m)
        return q
    deg_sum = sum(out_deg.values(), zero)
    if deg_sum == 0:
        return zero
    m = deg_sum / 2
    q = zero
    for cid, blk in enumerate(partition):
        k_c = sum((out_deg[u] for u in blk), zero)
        q += intra_by_c[cid] / m - (k_c * k_c) / (deg_sum * deg_sum)
    return q


def _ref_cpm(
    G: nx.Graph,
    partition: list[set[Any]],
    weight: str | None,
    *,
    exact: bool = True,
) -> Fraction | float:
    """Independent Constant Potts Model quality for Leiden verification."""
    comm_of = {u: cid for cid, blk in enumerate(partition) for u in blk}
    is_dir = G.is_directed()
    edges = _iter_edges(G)
    if weight is None or (
        exact and all(isinstance(d.get(weight, 1), Integral) for _, _, _, d in edges)
    ):
        intra_i = [0] * len(partition)
        for u, v, _, d in edges:
            if comm_of[u] == comm_of[v]:
                intra_i[comm_of[u]] += 1 if weight is None else int(d.get(weight, 1))
        tot_i = 0
        for cid, blk in enumerate(partition):
            sz = len(blk)
            pairs = sz * (sz - 1) if is_dir else (sz * (sz - 1)) // 2
            tot_i += intra_i[cid] - pairs
        return Fraction(tot_i)

    zero: Fraction | float = Fraction(0) if exact else 0.0
    intra_by_c: dict[int, Fraction | float] = {
        cid: zero for cid in range(len(partition))
    }
    for u, v, _, d in edges:
        raw = d.get(weight, 1)
        w: Fraction | float = _to_fraction(raw) if exact else float(raw)
        if comm_of[u] == comm_of[v]:
            intra_by_c[comm_of[u]] += w
    total = zero
    for cid, blk in enumerate(partition):
        sz = len(blk)
        pairs = sz * (sz - 1) if is_dir else (sz * (sz - 1)) // 2
        total += intra_by_c[cid] - pairs
    return total


def _ref_partition_quality(
    G: nx.Graph,
    partition: list[set[Any]],
) -> tuple[float, float]:
    """Independent recomputation of ``partition_quality`` -> (coverage, performance)."""
    nodes = list(G.nodes())
    n = len(nodes)
    comm_of = {u: cid for cid, blk in enumerate(partition) for u in blk}
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    total_edges = G.number_of_edges()
    intra_edges = sum(1 for u, v, _, _ in _iter_edges(G) if comm_of[u] == comm_of[v])
    coverage = intra_edges / total_edges if total_edges else 0.0

    if is_multi:
        return coverage, -1.0

    total_pairs = n * (n - 1) if is_dir else n * (n - 1) // 2
    if total_pairs == 0:
        return coverage, 0.0
    intra_non_loop_edges = sum(
        1 for u, v, _, _ in _iter_edges(G) if u != v and comm_of[u] == comm_of[v]
    )
    inter_non_edges = 0
    if is_dir:
        for u in nodes:
            for v in nodes:
                if u != v and comm_of[u] != comm_of[v] and not G.has_edge(u, v):
                    inter_non_edges += 1
    else:
        for i in range(n):
            u = nodes[i]
            for j in range(i + 1, n):
                v = nodes[j]
                if comm_of[u] != comm_of[v] and not G.has_edge(u, v):
                    inter_non_edges += 1
    performance = (intra_non_loop_edges + inter_non_edges) / total_pairs
    return coverage, performance


def _ref_cut_weight(
    G: nx.Graph,
    part_a: set[Any],
    part_b: set[Any],
    weight: str | None,
) -> Fraction:
    """Exact undirected cut weight between ``part_a`` and ``part_b``."""
    total = Fraction(0)
    for u, v, _, d in _iter_edges(G):
        if u == v:
            continue
        if (u in part_a and v in part_b) or (u in part_b and v in part_a):
            total += Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
    return total


def _check_community_detection(
    case: GraphCase,
    diffs: list[OracleDiscrepancy],
    w_info: dict[str, bool] | None = None,
) -> None:
    G = case.graph
    nodes = list(G.nodes())
    n = len(nodes)
    w_arg = _str_weight_arg(case)
    if w_info is None:
        w_info = _analyze_weights(G, w_arg)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()
    seed = case.seed + case.case_index
    use_exact = case.exact_weights

    # --- 4A. Quality functions: modularity & partition_quality ---
    if n == 0:
        got_cov0, got_perf0 = nx_comm.partition_quality(G, [])
        exp_perf0 = -1.0 if is_multi else 0.0
        if not _num_close(got_cov0, 0.0) or not _num_close(got_perf0, exp_perf0):
            diffs.append(
                _make_discrepancy(
                    case,
                    "partition_quality_empty",
                    (0.0, exp_perf0),
                    (got_cov0, got_perf0),
                )
            )
            return
    if n >= 1:
        mid = max(1, n // 2)
        test_part: list[set[Any]] = (
            [set(nodes[:mid]), set(nodes[mid:])] if n >= 2 else [set(nodes)]
        )
        ref_cov, ref_perf = _ref_partition_quality(G, test_part)
        got_cov, got_perf = nx_comm.partition_quality(G, test_part)
        if not _num_close(got_cov, ref_cov) or not _num_close(got_perf, ref_perf):
            diffs.append(
                _make_discrepancy(
                    case,
                    "partition_quality",
                    (ref_cov, ref_perf),
                    (got_cov, got_perf),
                )
            )
            return

        mod_weights: list[str | None] = [None]
        if w_arg is not None and w_info["all_finite"] and not w_info["has_snan"]:
            mod_weights.append(w_arg)
        for wm in mod_weights:
            ref_q = _ref_modularity(G, test_part, wm, exact=(wm is None or use_exact))
            got_q = nx_comm.modularity(G, test_part, weight=wm)
            if not _num_close(got_q, ref_q):
                diffs.append(
                    _make_discrepancy(case, f"modularity[w={wm}]", ref_q, got_q)
                )
                return

    # --- 4B. Community detection algorithms ---
    if w_arg is not None and w_info["all_finite_nonneg"] and not w_info["has_snan"]:
        opt_wm: str | None = w_arg
    else:
        opt_wm = None
    wlabel = "unw" if opt_wm is None else case.weight_regime
    check_wrapper_parity = case.case_index < 16

    # 1. greedy_modularity_communities
    if n > 0:
        gmc = [set(c) for c in nx_comm.greedy_modularity_communities(G, weight=opt_wm)]
        err = _validate_partition(nodes, gmc)
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, f"greedy_modularity[{wlabel}]", "valid partition", err
                )
            )
            return

    # 2. louvain_partitions & louvain_communities (non-decreasing modularity)
    louvain_wm: str | None = opt_wm
    lv_label = "unw" if louvain_wm is None else case.weight_regime
    lp_levels = [
        [set(c) for c in lvl]
        for lvl in nx_comm.louvain_partitions(G, weight=louvain_wm, seed=seed)
    ]
    if lp_levels:
        prev_q: Fraction | float | None = None
        for lv_i, lvl in enumerate(lp_levels):
            err = _validate_partition(nodes, lvl)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"louvain_partitions[{lv_label},lvl={lv_i}]",
                        "valid partition",
                        err,
                    )
                )
                return
            cur_q = _ref_modularity(
                G, lvl, louvain_wm, exact=(louvain_wm is None or use_exact)
            )
            if prev_q is not None and cur_q < prev_q and not _num_close(cur_q, prev_q):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"louvain_monotone[{lv_label},lvl={lv_i}]",
                        f">= {float(prev_q)}",
                        float(cur_q),
                    )
                )
                return
            prev_q = cur_q
    if check_wrapper_parity:
        lc = [
            set(c) for c in nx_comm.louvain_communities(G, weight=louvain_wm, seed=seed)
        ]
        err = _validate_partition(nodes, lc)
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, f"louvain_communities[{lv_label}]", "valid partition", err
                )
            )
            return
        if lp_levels and {frozenset(c) for c in lp_levels[-1]} != {
            frozenset(c) for c in lc
        }:
            diffs.append(
                _make_discrepancy(
                    case, f"louvain_last_vs_communities[{lv_label}]", lp_levels[-1], lc
                )
            )
            return

    # 3. leiden_partitions & leiden_communities (metric="cpm" & "modularity")
    for metric in ("cpm", "modularity"):
        leiden_levels = [
            [set(c) for c in lvl]
            for lvl in nx_comm.leiden_partitions(
                G, weight=opt_wm, metric=metric, seed=seed
            )
        ]
        if leiden_levels:
            prev_lq: Fraction | float | None = None
            for lv_i, lvl in enumerate(leiden_levels):
                err = _validate_partition(nodes, lvl)
                if err is not None:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"leiden_partitions[{metric},{wlabel},lvl={lv_i}]",
                            "valid partition",
                            err,
                        )
                    )
                    return
                cur_lq = (
                    _ref_cpm(G, lvl, opt_wm, exact=(opt_wm is None or use_exact))
                    if metric == "cpm"
                    else _ref_modularity(
                        G, lvl, opt_wm, exact=(opt_wm is None or use_exact)
                    )
                )
                if (
                    prev_lq is not None
                    and cur_lq < prev_lq
                    and not _num_close(cur_lq, prev_lq)
                ):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"leiden_monotone[{metric},{wlabel},lvl={lv_i}]",
                            f">= {float(prev_lq)}",
                            float(cur_lq),
                        )
                    )
                    return
                prev_lq = cur_lq
        if check_wrapper_parity:
            leiden_c = [
                set(c)
                for c in nx_comm.leiden_communities(
                    G, weight=opt_wm, metric=metric, seed=seed
                )
            ]
            err = _validate_partition(nodes, leiden_c)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"leiden_communities[{metric},{wlabel}]",
                        "valid partition",
                        err,
                    )
                )
                return
            if leiden_levels and {frozenset(c) for c in leiden_levels[-1]} != {
                frozenset(c) for c in leiden_c
            }:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"leiden_last_vs_communities[{metric},{wlabel}]",
                        leiden_levels[-1],
                        leiden_c,
                    )
                )
                return

    # 4. asyn_lpa_communities & fast_label_propagation_communities
    for lpa_name, lpa_fn in (
        ("asyn_lpa", nx_comm.asyn_lpa_communities),
        ("fast_lpa", nx_comm.fast_label_propagation_communities),
    ):
        lpa_p = [set(c) for c in lpa_fn(G, weight=opt_wm, seed=seed)]
        err = _validate_partition(nodes, lpa_p)
        if err is not None:
            diffs.append(
                _make_discrepancy(case, f"{lpa_name}[{wlabel}]", "valid partition", err)
            )
            return

    # 5. label_propagation_communities (unweighted, undirected Graph & MultiGraph)
    if is_dir:
        try:
            out = list(nx_comm.label_propagation_communities(G))
            diffs.append(
                _make_discrepancy(case, "lpa_directed", "NetworkXNotImplemented", out)
            )
            return
        except nx.NetworkXNotImplemented:
            pass
    else:
        lpa_sync = [set(c) for c in nx_comm.label_propagation_communities(G)]
        err = _validate_partition(nodes, lpa_sync)
        if err is not None:
            diffs.append(_make_discrepancy(case, "lpa_sync", "valid partition", err))
            return

    # 6. kernighan_lin_bisection (undirected Graph & MultiGraph; final cut <= initial cut)
    if is_dir:
        try:
            out = nx_comm.kernighan_lin_bisection(G, seed=seed)
            diffs.append(
                _make_discrepancy(
                    case, "kernighan_lin_directed", "NetworkXNotImplemented", out
                )
            )
            return
        except nx.NetworkXNotImplemented:
            pass
    elif n >= 2:
        kl_wm: str | None = (
            w_arg
            if (w_arg is not None and w_info["all_finite"] and not w_info["has_snan"])
            else None
        )
        kl_label = "unw" if kl_wm is None else case.weight_regime
        mid = n // 2
        init_a = set(nodes[:mid])
        init_b = set(nodes[mid:])
        init_cut = _ref_cut_weight(G, init_a, init_b, kl_wm)
        res_a, res_b = nx_comm.kernighan_lin_bisection(
            G, partition=(init_a, init_b), weight=kl_wm, seed=seed
        )
        err = _validate_partition(nodes, [set(res_a), set(res_b)])
        if err is not None:
            diffs.append(
                _make_discrepancy(
                    case, f"kernighan_lin_part[{kl_label}]", "valid bisection", err
                )
            )
            return
        if abs(len(res_a) - len(res_b)) > 1:
            diffs.append(
                _make_discrepancy(
                    case,
                    f"kernighan_lin_balance[{kl_label}]",
                    "balanced (diff <= 1)",
                    (len(res_a), len(res_b)),
                )
            )
            return
        final_cut = _ref_cut_weight(G, set(res_a), set(res_b), kl_wm)
        if final_cut > init_cut and not _num_close(final_cut, init_cut):
            diffs.append(
                _make_discrepancy(
                    case,
                    f"kernighan_lin_cut_improved[{kl_label}]",
                    f"<= {float(init_cut)}",
                    float(final_cut),
                )
            )


# ---------------------------------------------------------------------------
# Oracle 5: Arborescences, Cycles, Steiner Tree & k-Edge Components
# ---------------------------------------------------------------------------


def _ref_arborescence_branching_bf(
    G: nx.DiGraph,
    nodes: list[Any],
    attr: str,
    mode: str,
) -> tuple[Fraction, Fraction | None]:
    """Exact cycle-pruned DFS brute-force over all in-edge combinations (``n <= 5``)."""
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    is_min = mode == "min"
    raw_edges = [
        (idx[u], idx[v], d.get(attr, 1))
        for u, v, _, d in _iter_edges(G)
        if u != v and d.get(attr, 1) is not None and not _is_nan(d.get(attr, 1))
    ]
    all_int = all(isinstance(w, Integral) for _, _, w in raw_edges)

    if all_int:
        best_pair_i: dict[tuple[int, int], int] = {}
        for iu, iv, w in raw_edges:
            wi = int(w)
            prev_i = best_pair_i.get((iu, iv))
            if prev_i is None or (wi < prev_i if is_min else wi > prev_i):
                best_pair_i[(iu, iv)] = wi
        opts_i: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for (iu, iv), wi in best_pair_i.items():
            opts_i[iv].append((iu, wi))

        parents_i = [-1] * n
        best_br_i = 0
        best_arb_i: int | None = None

        def _dfs_i(v: int, tot: int, cnt: int) -> None:
            nonlocal best_br_i, best_arb_i
            if v == n:
                if tot < best_br_i if is_min else tot > best_br_i:
                    best_br_i = tot
                if n > 0 and cnt == n - 1:
                    if best_arb_i is None or (
                        tot < best_arb_i if is_min else tot > best_arb_i
                    ):
                        best_arb_i = tot
                return
            parents_i[v] = -1
            _dfs_i(v + 1, tot, cnt)
            for p, w in opts_i[v]:
                # Incremental cycle check: walk ancestors of p; cycle iff v is reached.
                cur = p
                while cur != -1:
                    if cur == v:
                        break
                    cur = parents_i[cur]
                if cur == -1:
                    parents_i[v] = p
                    _dfs_i(v + 1, tot + w, cnt + 1)
            parents_i[v] = -1

        _dfs_i(0, 0, 0)
        return Fraction(best_br_i), (
            None if best_arb_i is None else Fraction(best_arb_i)
        )

    best_pair_f: dict[tuple[int, int], Fraction] = {}
    for iu, iv, w in raw_edges:
        wf = _to_fraction(w)
        prev_f = best_pair_f.get((iu, iv))
        if prev_f is None or (wf < prev_f if is_min else wf > prev_f):
            best_pair_f[(iu, iv)] = wf
    opts_f: list[list[tuple[int, Fraction]]] = [[] for _ in range(n)]
    for (iu, iv), wf in best_pair_f.items():
        opts_f[iv].append((iu, wf))

    parents_f = [-1] * n
    best_br_f = Fraction(0)
    best_arb_f: Fraction | None = None

    def _dfs_f(v: int, tot: Fraction, cnt: int) -> None:
        nonlocal best_br_f, best_arb_f
        if v == n:
            if tot < best_br_f if is_min else tot > best_br_f:
                best_br_f = tot
            if n > 0 and cnt == n - 1:
                if best_arb_f is None or (
                    tot < best_arb_f if is_min else tot > best_arb_f
                ):
                    best_arb_f = tot
            return
        parents_f[v] = -1
        _dfs_f(v + 1, tot, cnt)
        for p, wf in opts_f[v]:
            cur = p
            while cur != -1:
                if cur == v:
                    break
                cur = parents_f[cur]
            if cur == -1:
                parents_f[v] = p
                _dfs_f(v + 1, tot + wf, cnt + 1)
        parents_f[v] = -1

    _dfs_f(0, Fraction(0), 0)
    return best_br_f, best_arb_f


def _gf2_rank(vectors: list[int]) -> int:
    """Compute exact GF(2) rank of a list of bitmask vectors."""
    basis: dict[int, int] = {}
    for vec in vectors:
        v = vec
        while v:
            msb = v.bit_length() - 1
            if msb in basis:
                v ^= basis[msb]
            else:
                basis[msb] = v
                break
    return len(basis)


def _ref_mcb_exact(
    G: nx.Graph,
    nodes: list[Any],
    weight: str | None,
) -> tuple[int, Fraction]:
    """Exact minimum cycle basis via GF(2) cycle matroid greedy (including self-loops)."""
    edge_idx: dict[frozenset[Any], int] = {}
    edge_wt: dict[frozenset[Any], Fraction] = {}
    loop_cycles: list[tuple[Fraction, int]] = []
    for u, v, _, d in _iter_edges(G):
        ek = frozenset((u, v))
        if ek not in edge_idx:
            eid = len(edge_idx)
            edge_idx[ek] = eid
            w = Fraction(1) if weight is None else _to_fraction(d.get(weight, 1))
            edge_wt[ek] = w
            if u == v:
                loop_cycles.append((w, 1 << eid))

    n = len(nodes)
    n_comp = nx.number_connected_components(G)
    nullity = len(edge_idx) - n + n_comp
    if nullity <= 0:
        return 0, Fraction(0)

    nbrs = {u: set(G[u]) - {u} for u in nodes}
    n_pos = {u: i for i, u in enumerate(nodes)}
    cycles: list[tuple[Fraction, int]] = list(loop_cycles)
    seen_masks: set[int] = {m for _, m in loop_cycles}

    for start_idx, s in enumerate(nodes):
        stack: list[tuple[Any, int, list[Any], Fraction]] = [(s, 0, [s], Fraction(0))]
        while stack:
            cur, mask, path, wt_acc = stack.pop()
            for nxt in nbrs[cur]:
                if n_pos[nxt] < start_idx:
                    continue
                ek = frozenset((cur, nxt))
                bit = 1 << edge_idx[ek]
                if nxt == s:
                    if len(path) >= 3:
                        cmask = mask | bit
                        if cmask not in seen_masks:
                            seen_masks.add(cmask)
                            cycles.append((wt_acc + edge_wt[ek], cmask))
                elif nxt not in path:
                    stack.append((nxt, mask | bit, path + [nxt], wt_acc + edge_wt[ek]))

    cycles.sort(key=lambda item: item[0])
    basis: dict[int, int] = {}
    total_w = Fraction(0)
    picked = 0
    for cw, cmask in cycles:
        v = cmask
        while v:
            msb = v.bit_length() - 1
            if msb in basis:
                v ^= basis[msb]
            else:
                basis[msb] = v
                total_w += cw
                picked += 1
                break
        if picked == nullity:
            break
    return nullity, total_w


def _ref_steiner_opt(
    G: nx.Graph,
    nodes: list[Any],
    terminals: set[Any],
    weight: str | None,
) -> Fraction | None:
    """Exact minimum Steiner tree weight by enumerating Steiner subsets (``n <= 6``)."""
    if len(terminals) <= 1:
        return Fraction(0)
    non_terms = [u for u in nodes if u not in terminals]
    best: Fraction | None = None
    for r in range(len(non_terms) + 1):
        for extra_nodes in itertools.combinations(non_terms, r):
            sub_nodes = terminals | set(extra_nodes)
            edges_s: list[tuple[Fraction, Any, Any]] = []
            sub_list = list(sub_nodes)
            for i in range(len(sub_list)):
                u = sub_list[i]
                for j in range(i + 1, len(sub_list)):
                    v = sub_list[j]
                    if not G.has_edge(u, v):
                        continue
                    w = resolve_edge_weight(
                        G, u, v, weight, default=1, agg="min", ignore_nan=True
                    )
                    if w is None or _is_nan(w) or _is_inf(w):
                        continue
                    edges_s.append((_to_fraction(w), u, v))
            edges_s.sort(key=lambda item: item[0])
            parent = {u: u for u in sub_list}

            def _find(x: Any) -> Any:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            used = 0
            acc = Fraction(0)
            for wf, u, v in edges_s:
                ru, rv = _find(u), _find(v)
                if ru != rv:
                    parent[ru] = rv
                    used += 1
                    acc += wf
            if used == len(sub_list) - 1:
                if best is None or acc < best:
                    best = acc
    return best


def _canonical_cycle_key(
    cyc: list[Any],
    *,
    is_directed: bool,
) -> tuple[Any, ...]:
    """Canonical rotation (and reversal for undirected) key for a simple cycle."""
    k = len(cyc)
    if k == 0:
        return ()
    rots = [tuple(cyc[i:] + cyc[:i]) for i in range(k)]
    if not is_directed:
        rev = list(reversed(cyc))
        rots.extend(tuple(rev[i:] + rev[:i]) for i in range(k))
    return min(rots, key=lambda r: tuple(total_order_key(x) for x in r))


def _ref_simple_cycles(
    G: nx.Graph,
    nodes: list[Any],
) -> set[tuple[Any, ...]]:
    """Exact independent simple cycle enumeration for small graphs (``n <= 6``)."""
    is_dir = G.is_directed()
    n_pos = {u: i for i, u in enumerate(nodes)}
    found: set[tuple[Any, ...]] = set()
    for u in nodes:
        if G.has_edge(u, u):
            found.add((u,))
    nbrs = {u: set(G[u]) - {u} for u in nodes}
    min_len = 2 if is_dir else 3
    for start_idx, s in enumerate(nodes):
        stack: list[tuple[Any, list[Any]]] = [(s, [s])]
        while stack:
            cur, path = stack.pop()
            for nxt in nbrs[cur]:
                if n_pos[nxt] < start_idx:
                    continue
                if nxt == s:
                    if len(path) >= min_len:
                        found.add(_canonical_cycle_key(path, is_directed=is_dir))
                elif nxt not in path:
                    stack.append((nxt, path + [nxt]))
    return found


def _check_arborescences_cycles_steiner_kekc(
    case: GraphCase,
    diffs: list[OracleDiscrepancy],
    w_info: dict[str, bool] | None = None,
) -> None:
    G = case.graph
    nodes = list(G.nodes())
    n = len(nodes)
    w_arg = _str_weight_arg(case)
    if w_info is None:
        w_info = _analyze_weights(G, w_arg)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    # --- 5A. Arborescences & Branchings (DiGraph / MultiDiGraph, n <= 5 exact BF) ---
    if (
        isinstance(G, nx.DiGraph)
        and n <= 5
        and w_info["all_finite"]
        and not w_info["has_snan"]
    ):
        attr = "weight" if w_arg is None else w_arg
        for mode, br_fn, arb_fn in (
            ("min", nx.minimum_branching, nx.minimum_spanning_arborescence),
            ("max", nx.maximum_branching, nx.maximum_spanning_arborescence),
        ):
            ref_br_wt, ref_arb_wt = _ref_arborescence_branching_bf(G, nodes, attr, mode)

            B = br_fn(G, attr=attr)
            if set(B.nodes()) != set(nodes):
                diffs.append(
                    _make_discrepancy(
                        case, f"{mode}_branching_nodes", set(nodes), set(B.nodes())
                    )
                )
                return
            if n == 0:
                if B.number_of_edges() != 0:
                    diffs.append(
                        _make_discrepancy(
                            case, f"{mode}_branching_empty", 0, B.number_of_edges()
                        )
                    )
                    return
            elif not nx.is_branching(B):
                diffs.append(
                    _make_discrepancy(
                        case, f"{mode}_branching_valid", "is_branching", list(B.edges())
                    )
                )
                return
            got_br_wt = Fraction(0)
            for u, v, k, d in _iter_edges(B):
                if u == v:
                    diffs.append(
                        _make_discrepancy(
                            case, f"{mode}_branching_loop", "no self-loop", (u, v)
                        )
                    )
                    return
                if not _has_edge(G, u, v, k):
                    diffs.append(
                        _make_discrepancy(
                            case, f"{mode}_branching_edge", "in G", (u, v, k)
                        )
                    )
                    return
                got_br_wt += _to_fraction(d.get(attr, 1))
            if not _num_close(got_br_wt, ref_br_wt):
                diffs.append(
                    _make_discrepancy(
                        case, f"{mode}_branching_weight", ref_br_wt, got_br_wt
                    )
                )
                return

            if ref_arb_wt is None:
                try:
                    out = arb_fn(G, attr=attr)
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{mode}_arborescence_none",
                            "NetworkXException",
                            list(out.edges()),
                        )
                    )
                    return
                except nx.NetworkXException:
                    pass
            else:
                A_res = arb_fn(G, attr=attr)
                if not nx.is_arborescence(A_res) or set(A_res.nodes()) != set(nodes):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{mode}_arborescence_valid",
                            "spanning arborescence",
                            list(A_res.edges()),
                        )
                    )
                    return
                got_arb_wt = Fraction(0)
                for u, v, k, d in _iter_edges(A_res):
                    if u == v or not _has_edge(G, u, v, k):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{mode}_arborescence_edge",
                                "valid non-loop edge in G",
                                (u, v, k),
                            )
                        )
                        return
                    got_arb_wt += _to_fraction(d.get(attr, 1))
                if not _num_close(got_arb_wt, ref_arb_wt):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{mode}_arborescence_weight",
                            ref_arb_wt,
                            got_arb_wt,
                        )
                    )
                    return

    # --- 5B. Minimum Cycle Basis, simple_cycles, girth & shortest_simple_paths ---
    if is_dir or is_multi:
        for name, call in (
            ("minimum_cycle_basis", lambda: nx.minimum_cycle_basis(G, weight=w_arg)),
            ("girth", lambda: nx.girth(G)),
        ):
            try:
                out = call()
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_unsupported", "NetworkXNotImplemented", out
                    )
                )
                return
            except nx.NetworkXNotImplemented:
                pass
    else:
        mcb_wm: str | None = (
            w_arg
            if (
                w_arg is not None
                and w_info["all_finite_pos"]
                and not w_info["has_snan"]
            )
            else None
        )
        edge_idx: dict[frozenset[Any], int] = {}
        for u, v, _, _ in _iter_edges(G):
            ek = frozenset((u, v))
            if ek not in edge_idx:
                edge_idx[ek] = len(edge_idx)
        exp_nullity = len(edge_idx) - n + nx.number_connected_components(G)

        mcb = nx.minimum_cycle_basis(G, weight=mcb_wm)
        if len(mcb) != exp_nullity:
            diffs.append(
                _make_discrepancy(case, f"mcb_len[w={mcb_wm}]", exp_nullity, len(mcb))
            )
            return
        vecs: list[int] = []
        got_mcb_wt = Fraction(0)
        for cyc in mcb:
            if len(cyc) == 1:
                u0 = cyc[0]
                if not G.has_edge(u0, u0):
                    diffs.append(
                        _make_discrepancy(
                            case, f"mcb_loop_missing[w={mcb_wm}]", "self-loop in G", u0
                        )
                    )
                    return
                ek = frozenset((u0, u0))
                vecs.append(1 << edge_idx[ek])
                got_mcb_wt += (
                    Fraction(1)
                    if mcb_wm is None
                    else _to_fraction(G[u0][u0].get(mcb_wm, 1))
                )
                continue
            if len(cyc) < 3 or len(cyc) != len(set(cyc)):
                diffs.append(
                    _make_discrepancy(
                        case, f"mcb_simple_cycle[w={mcb_wm}]", "simple cycle", cyc
                    )
                )
                return
            mask = 0
            for idx_c in range(len(cyc)):
                u = cyc[idx_c]
                v = cyc[(idx_c + 1) % len(cyc)]
                if not G.has_edge(u, v):
                    diffs.append(
                        _make_discrepancy(
                            case, f"mcb_edge[w={mcb_wm}]", "edge in G", (u, v)
                        )
                    )
                    return
                ek = frozenset((u, v))
                mask |= 1 << edge_idx[ek]
                got_mcb_wt += (
                    Fraction(1)
                    if mcb_wm is None
                    else _to_fraction(G[u][v].get(mcb_wm, 1))
                )
            vecs.append(mask)
        if _gf2_rank(vecs) != exp_nullity:
            diffs.append(
                _make_discrepancy(
                    case, f"mcb_gf2_rank[w={mcb_wm}]", exp_nullity, _gf2_rank(vecs)
                )
            )
            return
        if n <= 6:
            _, ref_mcb_wt = _ref_mcb_exact(G, nodes, mcb_wm)
            if not _num_close(got_mcb_wt, ref_mcb_wt):
                diffs.append(
                    _make_discrepancy(
                        case, f"mcb_opt_weight[w={mcb_wm}]", ref_mcb_wt, got_mcb_wt
                    )
                )
                return

        got_girth = nx.girth(G)
        if n <= 6:
            ref_cycs = _ref_simple_cycles(G, nodes)
            ref_girth = min((len(c) for c in ref_cycs), default=math.inf)
            if got_girth != ref_girth:
                diffs.append(
                    _make_discrepancy(
                        case, "girth_vs_simple_cycles", ref_girth, got_girth
                    )
                )
                return

    if n <= 6 and not is_multi:
        ref_cycs = _ref_simple_cycles(G, nodes)
        got_cycs_raw = list(nx.simple_cycles(G))
        got_cycs_canon: list[tuple[Any, ...]] = []
        for cyc in got_cycs_raw:
            if not cyc or len(cyc) != len(set(cyc)):
                diffs.append(
                    _make_discrepancy(case, "simple_cycles_valid", "simple cycle", cyc)
                )
                return
            for idx_c in range(len(cyc)):
                u = cyc[idx_c]
                v = cyc[(idx_c + 1) % len(cyc)]
                if not G.has_edge(u, v):
                    diffs.append(
                        _make_discrepancy(
                            case, "simple_cycles_edge", "edge in G", (u, v)
                        )
                    )
                    return
            got_cycs_canon.append(_canonical_cycle_key(cyc, is_directed=is_dir))
        if len(got_cycs_canon) != len(set(got_cycs_canon)):
            diffs.append(
                _make_discrepancy(
                    case, "simple_cycles_duplicates", "unique cycles", got_cycs_raw
                )
            )
            return
        if set(got_cycs_canon) != ref_cycs:
            diffs.append(
                _make_discrepancy(
                    case,
                    "simple_cycles_vs_ref",
                    f"{len(ref_cycs)} cycles",
                    f"{len(got_cycs_canon)} cycles",
                )
            )
            return

    ssp_pair = case.extra.get("ssp_pair")
    if ssp_pair is not None:
        s_node, t_node = ssp_pair
        if is_multi:
            try:
                out = list(nx.shortest_simple_paths(G, s_node, t_node))
                diffs.append(
                    _make_discrepancy(
                        case,
                        "shortest_simple_paths_multi",
                        "NetworkXNotImplemented",
                        out,
                    )
                )
                return
            except nx.NetworkXNotImplemented:
                pass
        else:
            ssp_wm: str | None = (
                w_arg
                if (
                    w_arg is not None
                    and w_info["all_finite_nonneg"]
                    and not w_info["has_snan"]
                )
                else None
            )
            if not nx.has_path(G, s_node, t_node):
                try:
                    out = list(
                        nx.shortest_simple_paths(G, s_node, t_node, weight=ssp_wm)
                    )
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"shortest_simple_paths_nopath[w={ssp_wm}]",
                            "NetworkXNoPath",
                            out,
                        )
                    )
                    return
                except nx.NetworkXNoPath:
                    pass
            else:
                paths_cap = list(
                    itertools.islice(
                        nx.shortest_simple_paths(G, s_node, t_node, weight=ssp_wm), 10
                    )
                )
                if not paths_cap:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"shortest_simple_paths_nonempty[w={ssp_wm}]",
                            "non-empty simple path iterator",
                            [],
                        )
                    )
                    return
                if ssp_wm is None:
                    ref_dist_st: Fraction | float = Fraction(
                        _ref_bfs_all_pairs(G, nodes)[s_node][t_node]
                    )
                else:
                    ref_dist_st = _ref_weighted_all_pairs_nonneg(
                        G, nodes, ssp_wm, exact=case.exact_weights
                    )[s_node][t_node]
                seen_p: set[tuple[Any, ...]] = set()
                prev_pw: Fraction | None = None
                for idx_p, p in enumerate(paths_cap):
                    if (
                        not p
                        or p[0] != s_node
                        or p[-1] != t_node
                        or len(p) != len(set(p))
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"shortest_simple_paths_valid[w={ssp_wm}]",
                                "valid simple s->t path",
                                p,
                            )
                        )
                        return
                    pt = tuple(p)
                    if pt in seen_p:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"shortest_simple_paths_dup[w={ssp_wm}]",
                                "unique paths",
                                p,
                            )
                        )
                        return
                    seen_p.add(pt)
                    pw = Fraction(0)
                    for u, v in itertools.pairwise(p):
                        if not G.has_edge(u, v):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"shortest_simple_paths_edge[w={ssp_wm}]",
                                    "edge in G",
                                    (u, v),
                                )
                            )
                            return
                        pw += (
                            Fraction(1)
                            if ssp_wm is None
                            else _to_fraction(G[u][v].get(ssp_wm, 1))
                        )
                    if idx_p == 0 and not _num_close(pw, ref_dist_st):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"shortest_simple_paths_opt[w={ssp_wm}]",
                                float(ref_dist_st),
                                float(pw),
                            )
                        )
                        return
                    if (
                        prev_pw is not None
                        and pw < prev_pw
                        and not _num_close(pw, prev_pw)
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"shortest_simple_paths_monotone[w={ssp_wm}]",
                                f">= {float(prev_pw)}",
                                float(pw),
                            )
                        )
                        return
                    prev_pw = pw

    # --- 5C. Steiner Tree (method="kou" vs method="mehlhorn", 2(1 - 1/|T|) * OPT) ---
    terminals: list[Any] = case.extra.get("steiner_terminals", [])
    term_set = set(terminals)
    if is_dir:
        for meth in ("kou", "mehlhorn"):
            try:
                out = nx_approx.steiner_tree(G, terminals, method=meth)
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"steiner_tree_directed[{meth}]",
                        "NetworkXNotImplemented",
                        out,
                    )
                )
                return
            except nx.NetworkXNotImplemented:
                pass
    elif n >= 1:
        st_wm: str | None = (
            w_arg
            if (
                w_arg is not None
                and w_info["all_finite_nonneg"]
                and not w_info["has_snan"]
            )
            else None
        )
        is_conn = nx.is_connected(G)
        if not is_conn:
            try:
                out = nx_approx.steiner_tree(G, terminals, weight=st_wm, method="kou")
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"steiner_kou_disconnected[w={st_wm}]",
                        "NetworkXError",
                        list(out.edges()),
                    )
                )
                return
            except nx.NetworkXError:
                pass
        else:
            opt_wt = _ref_steiner_opt(G, nodes, term_set, st_wm) if n <= 6 else None
            k_t = len(term_set)
            approx_factor = (
                Fraction(2) * (Fraction(1) - Fraction(1, k_t))
                if k_t >= 2
                else Fraction(1)
            )
            for meth in ("kou", "mehlhorn"):
                T_st = nx_approx.steiner_tree(G, terminals, weight=st_wm, method=meth)
                if not term_set <= set(T_st.nodes()):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"steiner_covers_terminals[{meth},w={st_wm}]",
                            term_set,
                            set(T_st.nodes()),
                        )
                    )
                    return
                if T_st.number_of_nodes() >= 1 and not nx.is_tree(T_st):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"steiner_is_tree[{meth},w={st_wm}]",
                            "tree",
                            f"n={T_st.number_of_nodes()}, m={T_st.number_of_edges()}",
                        )
                    )
                    return
                st_wt = Fraction(0)
                for u, v, k, d in _iter_edges(T_st):
                    if u == v or not _has_edge(G, u, v, k):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"steiner_edge[{meth},w={st_wm}]",
                                "valid non-loop edge in G",
                                (u, v, k),
                            )
                        )
                        return
                    st_wt += (
                        Fraction(1) if st_wm is None else _to_fraction(d.get(st_wm, 1))
                    )
                if opt_wt is not None:
                    if st_wt < opt_wt and not _num_close(st_wt, opt_wt):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"steiner_below_opt[{meth},w={st_wm}]",
                                f">= {float(opt_wt)}",
                                float(st_wt),
                            )
                        )
                        return
                    upper = approx_factor * opt_wt
                    if st_wt > upper and not _num_close(st_wt, upper):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"steiner_approx_bound[{meth},w={st_wm}]",
                                f"<= {float(upper)} (opt={float(opt_wt)})",
                                float(st_wt),
                            )
                        )
                        return

    # --- 5D. k-Edge Components & k-Edge Subgraphs (k = 1..3) ---
    if is_multi:
        for k_val in (1, 2):
            for name, fn in (
                ("k_edge_components", nx.k_edge_components),
                ("k_edge_subgraphs", nx.k_edge_subgraphs),
            ):
                try:
                    out = list(fn(G, k_val))
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"{name}_multi(k={k_val})",
                            "NetworkXNotImplemented",
                            out,
                        )
                    )
                    return
                except nx.NetworkXNotImplemented:
                    pass
    else:
        H_aux = nx_conn.build_auxiliary_edge_connectivity(G)
        R_aux = build_residual_network(H_aux, "capacity")
        pair_lec: dict[tuple[Any, Any], int] = {}
        for i in range(n):
            u = nodes[i]
            j_start = 0 if is_dir else i + 1
            for j in range(j_start, n):
                if i == j:
                    continue
                v = nodes[j]
                val = int(
                    nx_conn.local_edge_connectivity(
                        G, u, v, auxiliary=H_aux, residual=R_aux, cutoff=3
                    )
                )
                pair_lec[(u, v)] = val
                if not is_dir:
                    pair_lec[(v, u)] = val

        for k_val in (1, 2, 3):
            kec = [set(c) for c in nx.k_edge_components(G, k_val)]
            err = _validate_partition(nodes, kec)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"k_edge_components_partition(k={k_val})",
                        "valid partition",
                        err,
                    )
                )
                return
            comp_of = {u: cid for cid, blk in enumerate(kec) for u in blk}
            for i in range(n):
                u = nodes[i]
                for j in range(i + 1, n):
                    v = nodes[j]
                    same_c = comp_of[u] == comp_of[v]
                    if is_dir:
                        exp_same = (
                            pair_lec[(u, v)] >= k_val and pair_lec[(v, u)] >= k_val
                        )
                    else:
                        exp_same = pair_lec[(u, v)] >= k_val
                    if same_c != exp_same:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"k_edge_components_pair(k={k_val},{u!r},{v!r})",
                                f"same={exp_same} (lec={pair_lec[(u, v)]},{pair_lec[(v, u)]})",
                                f"same={same_c}",
                            )
                        )
                        return

            kes = [set(c) for c in nx.k_edge_subgraphs(G, k_val)]
            err = _validate_partition(nodes, kes)
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"k_edge_subgraphs_partition(k={k_val})",
                        "valid partition",
                        err,
                    )
                )
                return
            for blk in kes:
                if len(blk) >= 2:
                    sub_ec = nx.edge_connectivity(G.subgraph(blk), cutoff=k_val)
                    if sub_ec < k_val:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"k_edge_subgraphs_conn(k={k_val})",
                                f">= {k_val}",
                                f"ec={sub_ec} on {blk!r}",
                            )
                        )
                        return
                    cids = {comp_of[u] for u in blk}
                    if len(cids) != 1:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"k_edge_subgraphs_refines_kec(k={k_val})",
                                "subset of single k-edge-component",
                                f"blk={blk!r} spans {cids!r}",
                            )
                        )
                        return
            kes_frozen = {frozenset(c) for c in kes}
            kec_frozen = {frozenset(c) for c in kec}
            if (k_val == 1 or (not is_dir and k_val == 2)) and kes_frozen != kec_frozen:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"k_edge_subgraphs_eq_kec(k={k_val})",
                        kec_frozen,
                        kes_frozen,
                    )
                )
                return
            blocks_by_cid: dict[int, list[set[Any]]] = {}
            for blk in kes:
                cid = comp_of[next(iter(blk))]
                blocks_by_cid.setdefault(cid, []).append(blk)
            for blks in blocks_by_cid.values():
                m_blks = len(blks)
                if m_blks < 2:
                    continue
                for r in range(2, m_blks + 1):
                    for combo in itertools.combinations(blks, r):
                        merged = set().union(*combo)
                        if r > 2 and len(merged) <= k_val:
                            continue
                        merged_ec = nx.edge_connectivity(
                            G.subgraph(merged), cutoff=k_val
                        )
                        if merged_ec >= k_val:
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"k_edge_subgraphs_maximal(k={k_val})",
                                    f"ec(union) < {k_val}",
                                    f"ec={merged_ec} on {combo!r}",
                                )
                            )
                            return


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def check_dist_cluster_comm(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run all 5 Suite #9 differential & mathematical invariant oracles on ``case``."""
    diffs: list[OracleDiscrepancy] = []
    w_info = _analyze_weights(case.graph, _str_weight_arg(case))
    _check_distance_wiener_efficiency(case, diffs, w_info)
    _check_resistance_kemeny(case, diffs, w_info)
    _check_clustering_triangles(case, diffs, w_info)
    _check_community_detection(case, diffs, w_info)
    _check_arborescences_cycles_steiner_kekc(case, diffs, w_info)
    return diffs
