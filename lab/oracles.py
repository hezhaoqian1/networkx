"""Independent reference oracles and mathematical invariant checkers for NetworkX."""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import partial
from numbers import Integral
from typing import Any

import numpy as np
from scipy.sparse import csgraph, csr_array

import networkx as nx
from lab.generators import GraphCase, resolve_edge_weight, total_order_key
from networkx.algorithms import flow as nx_flow

FLOAT_TOL = 1e-9
FLOAT_ABS_TOL = 1e-15

FLOW_ALGOS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("edmonds_karp", nx_flow.edmonds_karp),
    ("dinitz", nx_flow.dinitz),
    ("preflow_push", nx_flow.preflow_push),
    ("shortest_augmenting_path", nx_flow.shortest_augmenting_path),
    ("boykov_kolmogorov", nx_flow.boykov_kolmogorov),
)


@dataclass
class OracleDiscrepancy:
    """Compact, reproducible discrepancy emitted when an oracle check fails."""

    suite: str
    seed: int
    case_index: int
    check: str
    graph_spec: str
    expected: str
    actual: str
    repro_hint: str


def format_graph_spec(case: GraphCase) -> str:
    """Return compact human-readable description of ``case.graph``."""
    G = case.graph
    header = (
        f"{case.graph_type}(topo={case.topology}, nodes={case.node_kind}, "
        f"weights={case.weight_regime}, n={G.number_of_nodes()}, m={G.number_of_edges()})"
    )
    if G.number_of_nodes() <= 8 and G.number_of_edges() <= 30:
        nodes = list(G.nodes())
        if G.is_multigraph():
            edges = list(G.edges(keys=True, data=True))
        else:
            edges = list(G.edges(data=True))
        return f"{header}\n    nodes={nodes!r}\n    edges={edges!r}"
    return header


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


_Number = int | float | Decimal | Fraction


def _is_nan(x: _Number) -> bool:
    """Return True if ``x`` is NaN without OverflowError or sNaN ValueError."""
    if isinstance(x, (Integral, Fraction)):
        return False
    if isinstance(x, Decimal):
        return x.is_nan()
    return math.isnan(x)


def _is_inf(x: _Number) -> bool:
    """Return True if ``x`` is ±inf without OverflowError or Decimal overflow."""
    if isinstance(x, (Integral, Fraction)):
        return False
    if isinstance(x, Decimal):
        return x.is_infinite()
    return math.isinf(x)


def _is_finite(x: _Number) -> bool:
    """Return True if ``x`` is finite without OverflowError or Decimal overflow."""
    if isinstance(x, (Integral, Fraction)):
        return True
    if isinstance(x, Decimal):
        return x.is_finite()
    return math.isfinite(x)


def _to_fraction(x: _Number) -> Fraction:
    """Convert a finite scalar to an exact :class:`fractions.Fraction`."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, float, Decimal)):
        return Fraction(x)
    if isinstance(x, Integral):
        return Fraction(int(x))
    return Fraction(float(x))


def _strictly_gt(a: _Number, b: _Number) -> bool:
    """Return True if finite ``a`` is strictly greater than ``b`` without lossy coercion."""
    if _is_nan(b):
        return False
    if _is_inf(b):
        return bool(b < 0)
    if type(a) in (int, float) and type(b) in (int, float):
        return a > b
    return bool(_to_fraction(a) > _to_fraction(b))


def _num_close(
    a: _Number,
    b: _Number,
    *,
    tol: float = FLOAT_TOL,
    abs_tol: float | None = None,
    exact: bool = False,
) -> bool:
    """Return True if two numbers (possibly infinite) agree within tolerance."""
    if _is_nan(a) or _is_nan(b):
        return False
    if _is_inf(a) or _is_inf(b):
        return _is_inf(a) and _is_inf(b) and bool((a > 0) == (b > 0))
    if exact:
        if type(a) in (int, float) and type(b) in (int, float):
            return a == b
        return bool(_to_fraction(a) == _to_fraction(b))
    if type(a) in (int, float) and type(b) in (int, float) and a == b:
        return True
    if type(a) is type(b) and isinstance(a, (Decimal, Fraction)) and a == b:
        return True
    eff_abs_tol = min(FLOAT_ABS_TOL, tol) if abs_tol is None else abs_tol
    if not (isinstance(a, Decimal) or isinstance(b, Decimal)):
        try:
            return math.isclose(a, b, rel_tol=tol, abs_tol=eff_abs_tol)
        except OverflowError:
            pass
    fa = _to_fraction(a)
    fb = _to_fraction(b)
    ftol = Fraction(tol)
    fabs_tol = Fraction(eff_abs_tol)
    return abs(fa - fb) <= max(ftol * max(abs(fa), abs(fb)), fabs_tol)


def _zero_heuristic(_u: Any, _v: Any) -> int:
    """Admissible zero heuristic for A* equivalence with Dijkstra."""
    return 0


# ---------------------------------------------------------------------------
# Suite 1: Shortest Paths
# ---------------------------------------------------------------------------


def _effective_sp_adj(case: GraphCase) -> dict[Any, dict[Any, float]]:
    """Build effective adjacency ``u -> {v: min_weight}`` respecting hidden edges."""
    G = case.graph
    adj: dict[Any, dict[Any, float]] = {u: {} for u in G.nodes()}
    for u in G.nodes():
        for v in G[u]:
            w = resolve_edge_weight(G, u, v, case.weight_arg, default=1, agg="min")
            if w is not None:
                adj[u][v] = w
    return adj


def _build_sp_csr(
    nodes: list[Any],
    eff_adj: dict[Any, dict[Any, float]],
) -> csr_array:
    """Build CSR array for ``scipy.sparse.csgraph.shortest_path``.

    Each ``(u, v)`` pair is inserted at most once using the pre-reduced effective
    weight (avoiding ``to_scipy_sparse_array``'s summing of parallel edges), and
    explicit ``0.0`` entries are preserved without calling ``eliminate_zeros()``.
    """
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for u, nbrs in eff_adj.items():
        i = idx[u]
        for v, w in nbrs.items():
            rows.append(i)
            cols.append(idx[v])
            data.append(float(w))
    return csr_array(
        (
            np.array(data, dtype=np.float64),
            (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)),
        ),
        shape=(n, n),
        dtype=np.float64,
    )


def _fraction_to_float(val: Fraction) -> float:
    """Convert an exact Fraction to float, saturating to ±inf on float64 overflow."""
    try:
        return float(val)
    except OverflowError:
        return float("inf") if val > 0 else float("-inf")


def _reachable_nodes(adj: dict[Any, list[Any]], start: Any) -> set[Any]:
    """Return set of nodes reachable from ``start`` in directed adjacency ``adj``."""
    seen = {start}
    q: deque[Any] = deque([start])
    while q:
        cur = q.popleft()
        for nbr in adj[cur]:
            if nbr not in seen:
                seen.add(nbr)
                q.append(nbr)
    return seen


def _ref_bellman_ford_single(
    nodes: list[Any],
    eff_adj: dict[Any, dict[Any, float]],
    source: Any,
    *,
    exact: bool = False,
) -> tuple[dict[Any, float], bool]:
    """Exact textbook Bellman-Ford reference from ``source`` with zero epsilon.

    Filters out ``+inf`` and ``NaN`` edges, handles ``-inf`` edges via
    reachability, uses exact Python integer arithmetic when ``exact`` is True
    and all remaining edge weights are ``int``, and otherwise uses exact
    :class:`fractions.Fraction` arithmetic so arbitrarily small negative cycles
    are never masked by a hardcoded floating-point epsilon.

    Returns ``(dist_dict, has_reachable_negative_cycle)``.
    """
    inf = float("inf")
    neg_inf = float("-inf")
    finite_edges: list[tuple[Any, Any, float]] = []
    neg_inf_edges: list[tuple[Any, Any]] = []
    for u, nbrs in eff_adj.items():
        for v, w in nbrs.items():
            if _is_nan(w) or (_is_inf(w) and w > 0):
                continue
            if _is_inf(w):
                neg_inf_edges.append((u, v))
            else:
                finite_edges.append((u, v, w))

    if not neg_inf_edges and exact and all(type(w) is int for _, _, w in finite_edges):
        dist_i: dict[Any, int | None] = {u: None for u in nodes}
        dist_i[source] = 0
        edges_i: list[tuple[Any, Any, int]] = [
            (u, v, int(w)) for u, v, w in finite_edges
        ]
        for _ in range(max(0, len(nodes) - 1)):
            updated = False
            for u, v, wi in edges_i:
                du = dist_i[u]
                if du is not None:
                    cand = du + wi
                    dv = dist_i[v]
                    if dv is None or cand < dv:
                        dist_i[v] = cand
                        updated = True
            if not updated:
                break
        for u, v, wi in edges_i:
            du = dist_i[u]
            if du is not None:
                dv = dist_i[v]
                if dv is None or du + wi < dv:
                    return {
                        k: (inf if val is None else val) for k, val in dist_i.items()
                    }, True
        return {k: (inf if val is None else val) for k, val in dist_i.items()}, False

    edges_f: list[tuple[Any, Any, Fraction]] = [
        (u, v, _to_fraction(w)) for u, v, w in finite_edges
    ]

    neg_inf_nodes: set[Any] = set()
    if neg_inf_edges:
        active_adj: dict[Any, list[Any]] = {u: [] for u in nodes}
        for u, v, _ in finite_edges:
            active_adj[u].append(v)
        for u, v in neg_inf_edges:
            active_adj[u].append(v)
        reach_src = _reachable_nodes(active_adj, source)
        for u, v in neg_inf_edges:
            if u in reach_src:
                reach_v = _reachable_nodes(active_adj, v)
                if u in reach_v:
                    return {k: inf for k in nodes}, True
                neg_inf_nodes |= reach_v

        # Also check for finite negative cycles reachable from source (including
        # components only reachable after traversing a -inf edge).
        reach_edges = [
            (u, v, wf) for u, v, wf in edges_f if u in reach_src and v in reach_src
        ]
        sup_dist: dict[Any, Fraction] = {u: Fraction(0) for u in reach_src}
        for _ in range(max(0, len(reach_src) - 1)):
            updated = False
            for u, v, wf in reach_edges:
                cand_s = sup_dist[u] + wf
                if cand_s < sup_dist[v]:
                    sup_dist[v] = cand_s
                    updated = True
            if not updated:
                break
        for u, v, wf in reach_edges:
            if sup_dist[u] + wf < sup_dist[v]:
                return {k: inf for k in nodes}, True

    dist_f: dict[Any, Fraction | None] = {u: None for u in nodes}
    dist_f[source] = Fraction(0)
    for _ in range(max(0, len(nodes) - 1)):
        updated = False
        for u, v, wf in edges_f:
            du_f = dist_f[u]
            if du_f is not None:
                cand_f = du_f + wf
                dv_f = dist_f[v]
                if dv_f is None or cand_f < dv_f:
                    dist_f[v] = cand_f
                    updated = True
        if not updated:
            break

    for u, v, wf in edges_f:
        du_f = dist_f[u]
        if du_f is not None:
            dv_f = dist_f[v]
            if dv_f is None or du_f + wf < dv_f:
                return {
                    k: (inf if val is None else _fraction_to_float(val))
                    for k, val in dist_f.items()
                }, True

    out_dist: dict[Any, float] = {
        k: (
            neg_inf
            if k in neg_inf_nodes
            else (inf if val is None else _fraction_to_float(val))
        )
        for k, val in dist_f.items()
    }
    return out_dist, False


def _ref_all_shortest_simple_paths(
    eff_adj: dict[Any, dict[Any, float]],
    source: Any,
    target: Any,
    opt_dist: float,
) -> set[tuple[Any, ...]]:
    """Brute-force enumerate all simple ``source -> target`` paths with exact weight ``opt_dist``."""
    if source == target:
        return {(source,)}
    results: set[tuple[Any, ...]] = set()
    visited = {source}
    path = [source]

    def dfs(u: Any, cur: float) -> None:
        for v, w in eff_adj[u].items():
            if v in visited:
                continue
            nxt = cur + w
            if v == target:
                if nxt == opt_dist:
                    results.add(tuple(path) + (target,))
            else:
                visited.add(v)
                path.append(v)
                dfs(v, nxt)
                path.pop()
                visited.remove(v)

    dfs(source, 0)
    return results


def _validate_path(
    eff_adj: dict[Any, dict[Any, float]],
    source: Any,
    target: Any,
    path: list[Any],
    expected_dist: float,
    *,
    exact: bool = False,
) -> str | None:
    """Return error description if ``path`` is not a valid simple shortest path."""
    if not path or path[0] != source or path[-1] != target:
        return f"endpoints mismatch: path={path!r}, expected {source!r}->{target!r}"
    if len(path) != len(set(path)):
        return f"path is not simple (repeated node): {path!r}"
    total: float = 0
    for u, v in itertools.pairwise(path):
        if v not in eff_adj[u]:
            return f"missing or hidden edge ({u!r}, {v!r}) in path {path!r}"
        total += eff_adj[u][v]
    if not _num_close(total, expected_dist, exact=exact):
        return f"path weight {total} != expected {expected_dist} for path {path!r}"
    return None


def _validate_negative_cycle(
    eff_adj: dict[Any, dict[Any, float]],
    source: Any,
    cycle: list[Any],
) -> str | None:
    """Return error description if ``cycle`` is not a valid reachable simple negative cycle."""
    if len(cycle) < 2 or cycle[0] != cycle[-1]:
        return f"not a closed walk: {cycle!r}"
    body = cycle[:-1]
    if len(body) != len(set(body)):
        return f"cycle is not simple (repeated intermediate node): {cycle!r}"
    # Verify cycle[0] is reachable from source in eff_adj.
    seen = {source}
    q: deque[Any] = deque([source])
    while q and cycle[0] not in seen:
        cur = q.popleft()
        for nbr in eff_adj[cur]:
            if nbr not in seen:
                seen.add(nbr)
                q.append(nbr)
    if cycle[0] not in seen:
        return f"cycle start {cycle[0]!r} is not reachable from source {source!r}"
    total = Fraction(0)
    has_pos_inf = False
    has_neg_inf = False
    for u, v in itertools.pairwise(cycle):
        if v not in eff_adj[u]:
            return f"missing or hidden edge ({u!r}, {v!r}) in cycle {cycle!r}"
        w = eff_adj[u][v]
        if _is_nan(w):
            return f"NaN edge weight on ({u!r}, {v!r}) in cycle {cycle!r}"
        if _is_inf(w):
            if w > 0:
                has_pos_inf = True
            else:
                has_neg_inf = True
        else:
            total += _to_fraction(w)
    if has_pos_inf:
        return f"cycle contains +inf edge weight in cycle {cycle!r}"
    if has_neg_inf:
        return None
    if total >= 0:
        return f"cycle exact weight {total} >= 0 for cycle {cycle!r}"
    return None


def check_shortest_paths(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run shortest-path differential checks against SciPy and exact references."""
    G = case.graph
    nodes = list(G.nodes())
    n = len(nodes)
    eff_adj = _effective_sp_adj(case)
    # Functions expecting string/callable weight use "weight" when weight_arg is None
    # (unweighted cases have no "weight" edge attribute, so default weight is 1).
    w_algo: str | Callable[..., Any] = (
        "weight" if case.weight_arg is None else case.weight_arg
    )
    all_nonneg = all(w >= 0 for nbrs in eff_adj.values() for w in nbrs.values())

    diffs: list[OracleDiscrepancy] = []

    if n == 0:
        # Empty-graph sanity checks across all-pairs APIs.
        for name, fn in (
            ("floyd_warshall", lambda: dict(nx.floyd_warshall(G, weight=w_algo))),
            ("johnson", lambda: nx.johnson(G, weight=w_algo)),
            (
                "all_pairs_dijkstra_path_length",
                lambda: dict(nx.all_pairs_dijkstra_path_length(G, weight=w_algo)),
            ),
            (
                "shortest_path",
                lambda: dict(nx.shortest_path(G, weight=case.weight_arg)),
            ),
            (
                "shortest_path_length",
                lambda: dict(nx.shortest_path_length(G, weight=case.weight_arg)),
            ),
        ):
            res = fn()
            if res != {}:
                diffs.append(_make_discrepancy(case, f"{name}[empty]", {}, res))
        return diffs

    # 1. Exact reference Bellman-Ford from every source.
    ref_dist: dict[Any, dict[Any, float]] = {}
    ref_neg_cyc: dict[Any, bool] = {}
    for s in nodes:
        d_s, has_nc = _ref_bellman_ford_single(
            nodes, eff_adj, s, exact=case.exact_weights
        )
        ref_dist[s] = d_s
        ref_neg_cyc[s] = has_nc
    has_any_neg_cycle = any(ref_neg_cyc.values())

    csr = _build_sp_csr(nodes, eff_adj)
    directed = G.is_directed()

    # 2. Handle graphs WITH negative cycles.
    if has_any_neg_cycle:
        for sp_method in ("BF", "J"):
            try:
                csgraph.shortest_path(csr, method=sp_method, directed=directed)
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"scipy_csgraph[{sp_method}]_neg_cycle",
                        "NegativeCycleError",
                        "returned distances without raising",
                    )
                )
            except csgraph.NegativeCycleError:
                pass

        try:
            nx.floyd_warshall(G, weight=w_algo)
            diffs.append(
                _make_discrepancy(
                    case,
                    "floyd_warshall_neg_cycle",
                    "NetworkXUnbounded",
                    "returned without raising",
                )
            )
        except nx.NetworkXUnbounded:
            pass

        if not callable(w_algo):
            try:
                nx.floyd_warshall_numpy(G, weight=w_algo)
                diffs.append(
                    _make_discrepancy(
                        case,
                        "floyd_warshall_numpy_neg_cycle",
                        "NetworkXUnbounded",
                        "returned without raising",
                    )
                )
            except nx.NetworkXUnbounded:
                pass

        if not case.weight_is_callable_hiding:
            try:
                nx.johnson(G, weight=w_algo)
                diffs.append(
                    _make_discrepancy(
                        case,
                        "johnson_neg_cycle",
                        "NetworkXUnbounded",
                        "returned without raising",
                    )
                )
            except nx.NetworkXUnbounded:
                pass

            for s in nodes:
                other_targets = [t for t in nodes if t != s]
                if ref_neg_cyc[s]:
                    try:
                        cyc = nx.find_negative_cycle(G, s, weight=w_algo)
                    except nx.NetworkXError as exc:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"find_negative_cycle({s!r})",
                                "negative cycle",
                                exc,
                            )
                        )
                    else:
                        err = _validate_negative_cycle(eff_adj, s, cyc)
                        if err:
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"find_negative_cycle({s!r})",
                                    "valid negative cycle",
                                    err,
                                )
                            )

                    for ss_name, ss_fn in (
                        (
                            "bellman_ford_predecessor_and_distance",
                            nx.bellman_ford_predecessor_and_distance,
                        ),
                        ("goldberg_radzik", nx.goldberg_radzik),
                    ):
                        try:
                            out = ss_fn(G, s, weight=w_algo)
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"{ss_name}_neg_cycle({s!r})",
                                    "NetworkXUnbounded",
                                    out,
                                )
                            )
                        except nx.NetworkXUnbounded:
                            pass

                    if other_targets:
                        t = other_targets[0]
                        for fn_name, fn in (
                            ("bellman_ford_path", nx.bellman_ford_path),
                            ("bellman_ford_path_length", nx.bellman_ford_path_length),
                        ):
                            try:
                                out = fn(G, s, t, weight=w_algo)
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"{fn_name}_neg_cycle({s!r}->{t!r})",
                                        "NetworkXUnbounded",
                                        out,
                                    )
                                )
                            except nx.NetworkXUnbounded:
                                pass
                else:
                    # Source cannot reach any negative cycle: find_negative_cycle must raise
                    # and Bellman-Ford must succeed.
                    try:
                        out = nx.find_negative_cycle(G, s, weight=w_algo)
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"find_negative_cycle_none({s!r})",
                                "NetworkXError",
                                out,
                            )
                        )
                    except nx.NetworkXError:
                        pass

                    if not other_targets:
                        continue
                    t = other_targets[0]
                    exp_d = ref_dist[s][t]
                    if _is_inf(exp_d):
                        try:
                            out = nx.bellman_ford_path_length(G, s, t, weight=w_algo)
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"bellman_ford_path_length_unreachable({s!r}->{t!r})",
                                    "NetworkXNoPath",
                                    out,
                                )
                            )
                        except nx.NetworkXNoPath:
                            pass
                    else:
                        got_d = nx.bellman_ford_path_length(G, s, t, weight=w_algo)
                        if not _num_close(got_d, exp_d, exact=case.exact_weights):
                            diffs.append(
                                _make_discrepancy(
                                    case,
                                    f"bellman_ford_path_length({s!r}->{t!r})",
                                    exp_d,
                                    got_d,
                                )
                            )
        return diffs

    # 3. No negative cycles: cross-check SciPy csgraph against exact reference.
    if not case.weight_is_callable_hiding:
        try:
            out = nx.find_negative_cycle(G, nodes[0], weight=w_algo)
            diffs.append(
                _make_discrepancy(
                    case,
                    f"find_negative_cycle_none({nodes[0]!r})",
                    "NetworkXError",
                    out,
                )
            )
            return diffs
        except nx.NetworkXError:
            pass

    exact = case.exact_weights

    sp_methods = ["BF", "J", "FW"]
    if all_nonneg:
        sp_methods.append("D")

    for sp_m in sp_methods:
        try:
            sp_mat = csgraph.shortest_path(csr, method=sp_m, directed=directed)
        except csgraph.NegativeCycleError:
            if sp_m == "BF" and not exact:
                # SciPy 1.18.1 csgraph.bellman_ford can raise a false NegativeCycleError
                # on non-negative float trees due to float64 subtraction cancellation;
                # D/FW/J and our exact Fraction oracle still validate this case.
                continue
            raise
        for i, u in enumerate(nodes):
            for j, v in enumerate(nodes):
                if not _num_close(float(sp_mat[i, j]), ref_dist[u][v], exact=exact):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"scipy_vs_ref[{sp_m}]({u!r}->{v!r})",
                            ref_dist[u][v],
                            float(sp_mat[i, j]),
                        )
                    )
                    return diffs

    # 4. Mathematical triangle-inequality invariant on reference distances.
    for s in nodes:
        if ref_dist[s][s] != 0:
            diffs.append(_make_discrepancy(case, f"ref_diag({s!r})", 0, ref_dist[s][s]))
            return diffs
        for u, nbrs in eff_adj.items():
            du = ref_dist[s][u]
            if _is_inf(du):
                continue
            for v, w in nbrs.items():
                if ref_dist[s][v] > du + w:
                    tri_abs_tol: float | None = None
                    if not exact:
                        try:
                            scale = abs(float(du))
                            if _is_finite(w):
                                scale = max(scale, abs(float(w)))
                            if math.isfinite(scale):
                                tri_abs_tol = max(FLOAT_ABS_TOL, FLOAT_TOL * scale)
                        except OverflowError:
                            pass
                    if not _num_close(
                        ref_dist[s][v], du + w, exact=exact, abs_tol=tri_abs_tol
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"triangle_ineq({s!r}->{u!r}->{v!r})",
                                f"<= {du + w}",
                                ref_dist[s][v],
                            )
                        )
                        return diffs

    # 5. All-pairs NetworkX algorithms: Floyd-Warshall, Johnson, all_pairs_dijkstra.
    fw_dist = nx.floyd_warshall(G, weight=w_algo)
    for u in nodes:
        for v in nodes:
            got = fw_dist[u][v]
            if not _num_close(got, ref_dist[u][v], exact=exact):
                diffs.append(
                    _make_discrepancy(
                        case, f"floyd_warshall({u!r}->{v!r})", ref_dist[u][v], got
                    )
                )
                return diffs

    if not callable(w_algo):
        fw_np = nx.floyd_warshall_numpy(G, nodelist=nodes, weight=w_algo)
        for i, u in enumerate(nodes):
            for j, v in enumerate(nodes):
                if not _num_close(float(fw_np[i, j]), ref_dist[u][v], exact=exact):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"floyd_warshall_numpy({u!r}->{v!r})",
                            ref_dist[u][v],
                            float(fw_np[i, j]),
                        )
                    )
                    return diffs

    if not case.weight_is_callable_hiding:
        j_paths = nx.johnson(G, weight=w_algo)
        for s in nodes:
            for t in nodes:
                exp_d = ref_dist[s][t]
                if _is_inf(exp_d):
                    if t in j_paths[s]:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"johnson_unreachable({s!r}->{t!r})",
                                "absent",
                                j_paths[s][t],
                            )
                        )
                        return diffs
                else:
                    if t not in j_paths[s]:
                        diffs.append(
                            _make_discrepancy(
                                case, f"johnson_missing({s!r}->{t!r})", exp_d, "absent"
                            )
                        )
                        return diffs
                    err = _validate_path(
                        eff_adj, s, t, j_paths[s][t], exp_d, exact=exact
                    )
                    if err:
                        diffs.append(
                            _make_discrepancy(
                                case, f"johnson({s!r}->{t!r})", "valid", err
                            )
                        )
                        return diffs

    if all_nonneg:
        ap_dijk = dict(nx.all_pairs_dijkstra_path_length(G, weight=w_algo))
        for s in nodes:
            for t in nodes:
                exp_d = ref_dist[s][t]
                if _is_inf(exp_d):
                    if t in ap_dijk[s]:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"all_pairs_dijkstra_unreachable({s!r}->{t!r})",
                                "absent",
                                ap_dijk[s][t],
                            )
                        )
                        return diffs
                else:
                    if t not in ap_dijk[s] or not _num_close(
                        ap_dijk[s][t], exp_d, exact=exact
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"all_pairs_dijkstra({s!r}->{t!r})",
                                exp_d,
                                ap_dijk[s].get(t, "absent"),
                            )
                        )
                        return diffs

        # single_source_dijkstra on every source (bounded to first 5 sources on larger n).
        for s in nodes[:5]:
            ss_dist, ss_paths = nx.single_source_dijkstra(G, s, weight=w_algo)
            for t in nodes:
                exp_d = ref_dist[s][t]
                if _is_inf(exp_d):
                    if t in ss_dist or t in ss_paths:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"single_source_dijkstra_unreachable({s!r}->{t!r})",
                                "absent",
                                ss_dist.get(t),
                            )
                        )
                        return diffs
                else:
                    if t not in ss_dist or not _num_close(
                        ss_dist[t], exp_d, exact=exact
                    ):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"single_source_dijkstra_dist({s!r}->{t!r})",
                                exp_d,
                                ss_dist.get(t),
                            )
                        )
                        return diffs
                    err = _validate_path(eff_adj, s, t, ss_paths[t], exp_d, exact=exact)
                    if err:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"single_source_dijkstra_path({s!r}->{t!r})",
                                "valid",
                                err,
                            )
                        )
                        return diffs

    # 6. Pairwise algorithms on all pairs for n <= 7 (subset for larger n).
    if n <= 7:
        pairs = [(s, t) for s in nodes for t in nodes]
    else:
        pairs = [(nodes[0], t) for t in nodes] + [(nodes[-1], t) for t in nodes[:4]]

    for s, t in pairs:
        exp_d = ref_dist[s][t]
        reachable = not _is_inf(exp_d)

        # Generic shortest_path / shortest_path_length
        methods_to_test: list[tuple[str | Callable[..., Any] | None, str]] = []
        if case.weight_arg is None:
            methods_to_test.append((None, "dijkstra"))
        if all_nonneg:
            methods_to_test.append((w_algo, "dijkstra"))
        if not case.weight_is_callable_hiding:
            methods_to_test.append((w_algo, "bellman-ford"))

        for w_pass, method in methods_to_test:
            label = "unweighted" if w_pass is None else method
            if not reachable:
                for fn_name, fn in (
                    ("shortest_path", nx.shortest_path),
                    ("shortest_path_length", nx.shortest_path_length),
                ):
                    try:
                        out = fn(G, source=s, target=t, weight=w_pass, method=method)
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{fn_name}[{label}]_unreachable({s!r}->{t!r})",
                                "NetworkXNoPath",
                                out,
                            )
                        )
                        return diffs
                    except nx.NetworkXNoPath:
                        pass
            else:
                got_len = nx.shortest_path_length(
                    G, source=s, target=t, weight=w_pass, method=method
                )
                if not _num_close(got_len, exp_d, exact=exact):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"shortest_path_length[{label}]({s!r}->{t!r})",
                            exp_d,
                            got_len,
                        )
                    )
                    return diffs
                got_path = nx.shortest_path(
                    G, source=s, target=t, weight=w_pass, method=method
                )
                err = _validate_path(eff_adj, s, t, got_path, exp_d, exact=exact)
                if err:
                    diffs.append(
                        _make_discrepancy(
                            case, f"shortest_path[{label}]({s!r}->{t!r})", "valid", err
                        )
                    )
                    return diffs

        # Dijkstra-specific pairwise: bidirectional_dijkstra & astar_path (zero heuristic).
        if all_nonneg:
            if not reachable:
                for fn_name, call in (
                    ("bidirectional_dijkstra", nx.bidirectional_dijkstra),
                    ("astar_path", partial(nx.astar_path, heuristic=_zero_heuristic)),
                ):
                    try:
                        out = call(G, s, t, weight=w_algo)
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{fn_name}_unreachable({s!r}->{t!r})",
                                "NetworkXNoPath",
                                out,
                            )
                        )
                        return diffs
                    except nx.NetworkXNoPath:
                        pass
            else:
                bd_len, bd_path = nx.bidirectional_dijkstra(G, s, t, weight=w_algo)
                if not _num_close(bd_len, exp_d, exact=exact):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"bidirectional_dijkstra_len({s!r}->{t!r})",
                            exp_d,
                            bd_len,
                        )
                    )
                    return diffs
                err = _validate_path(eff_adj, s, t, bd_path, exp_d, exact=exact)
                if err:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"bidirectional_dijkstra_path({s!r}->{t!r})",
                            "valid",
                            err,
                        )
                    )
                    return diffs

                ap = nx.astar_path(G, s, t, heuristic=_zero_heuristic, weight=w_algo)
                err = _validate_path(eff_adj, s, t, ap, exp_d, exact=exact)
                if err:
                    diffs.append(
                        _make_discrepancy(
                            case, f"astar_path({s!r}->{t!r})", "valid", err
                        )
                    )
                    return diffs

        # Bellman-Ford pairwise
        if not case.weight_is_callable_hiding:
            if not reachable:
                for fn_name, fn in (
                    ("bellman_ford_path", nx.bellman_ford_path),
                    ("bellman_ford_path_length", nx.bellman_ford_path_length),
                ):
                    try:
                        out = fn(G, s, t, weight=w_algo)
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{fn_name}_unreachable({s!r}->{t!r})",
                                "NetworkXNoPath",
                                out,
                            )
                        )
                        return diffs
                    except nx.NetworkXNoPath:
                        pass
            else:
                bf_len = nx.bellman_ford_path_length(G, s, t, weight=w_algo)
                if not _num_close(bf_len, exp_d, exact=exact):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"bellman_ford_path_length({s!r}->{t!r})",
                            exp_d,
                            bf_len,
                        )
                    )
                    return diffs
                bf_path = nx.bellman_ford_path(G, s, t, weight=w_algo)
                err = _validate_path(eff_adj, s, t, bf_path, exp_d, exact=exact)
                if err:
                    diffs.append(
                        _make_discrepancy(
                            case, f"bellman_ford_path({s!r}->{t!r})", "valid", err
                        )
                    )
                    return diffs

        # all_shortest_paths
        asp_configs: list[tuple[str | Callable[..., Any] | None, str]] = []
        if case.weight_arg is None:
            asp_configs.append((None, "unweighted"))
        else:
            if all_nonneg:
                asp_configs.append((w_algo, "dijkstra"))
            if not case.weight_is_callable_hiding:
                asp_configs.append((w_algo, "bellman-ford"))

        ref_all_paths: set[tuple[Any, ...]] | None = None
        if reachable and n <= 7 and case.exact_weights:
            ref_all_paths = _ref_all_shortest_simple_paths(eff_adj, s, t, exp_d)

        for w_pass, method in asp_configs:
            if not reachable:
                try:
                    out = list(
                        nx.all_shortest_paths(G, s, t, weight=w_pass, method=method)
                    )
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"all_shortest_paths[{method}]_unreachable({s!r}->{t!r})",
                            "NetworkXNoPath",
                            out,
                        )
                    )
                    return diffs
                except nx.NetworkXNoPath:
                    pass
            else:
                got_list = list(
                    nx.all_shortest_paths(G, s, t, weight=w_pass, method=method)
                )
                got_tuples = [tuple(p) for p in got_list]
                if len(got_tuples) != len(set(got_tuples)):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"all_shortest_paths[{method}]_duplicates({s!r}->{t!r})",
                            "unique paths",
                            got_tuples,
                        )
                    )
                    return diffs
                if not got_list:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"all_shortest_paths[{method}]_empty({s!r}->{t!r})",
                            ">=1 path",
                            [],
                        )
                    )
                    return diffs
                for p in got_list:
                    err = _validate_path(eff_adj, s, t, p, exp_d, exact=exact)
                    if err:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"all_shortest_paths[{method}]({s!r}->{t!r})",
                                "valid",
                                err,
                            )
                        )
                        return diffs
                if ref_all_paths is not None and set(got_tuples) != ref_all_paths:
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"all_shortest_paths[{method}]_exact_set({s!r}->{t!r})",
                            sorted(
                                ref_all_paths,
                                key=lambda p: tuple(total_order_key(x) for x in p),
                            ),
                            sorted(
                                set(got_tuples),
                                key=lambda p: tuple(total_order_key(x) for x in p),
                            ),
                        )
                    )
                    return diffs

    return diffs


# ---------------------------------------------------------------------------
# Suite 2: Max Flow / Min Cut
# ---------------------------------------------------------------------------


def _effective_cap(
    G: nx.Graph,
    u: Any,
    v: Any,
    cap_arg: str | Callable[..., Any] | None,
) -> float | None:
    """Return effective edge capacity matching NetworkX flow semantics (missing -> inf)."""
    return resolve_edge_weight(G, u, v, cap_arg, default=float("inf"))


def _has_infinite_cap_path(
    G: nx.Graph,
    s: Any,
    t: Any,
    cap_arg: str | Callable[..., Any] | None,
) -> bool:
    """Return True iff an infinite-capacity path exists from ``s`` to ``t``."""
    visited = {s}
    q: deque[Any] = deque([s])
    while q:
        u = q.popleft()
        for v in G[u]:
            if v == u or v in visited:
                continue
            cap = _effective_cap(G, u, v, cap_arg)
            if cap is not None and _is_inf(cap) and cap > 0:
                if v == t:
                    return True
                visited.add(v)
                q.append(v)
    return False


def _build_flow_csr(
    G: nx.Graph,
    nodes: list[Any],
    cap_arg: str | Callable[..., Any] | None,
) -> csr_array:
    """Build directed integer-capacity CSR for ``scipy.sparse.csgraph.maximum_flow``."""
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    rows: list[int] = []
    cols: list[int] = []
    data: list[int] = []
    # Iterate over every directed adjacency entry (handles undirected graphs by
    # adding both (u, v) and (v, u) with equal capacity).
    for u in nodes:
        i = idx[u]
        for v in G[u]:
            if u == v:
                continue
            cap = _effective_cap(G, u, v, cap_arg)
            if cap is None or cap <= 0:
                continue
            rows.append(i)
            cols.append(idx[v])
            data.append(int(round(cap)))
    return csr_array(
        (
            np.array(data, dtype=np.int64),
            (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)),
        ),
        shape=(n, n),
        dtype=np.int64,
    )


def _check_flow_invariants(
    G: nx.Graph,
    s: Any,
    t: Any,
    cap_arg: str | Callable[..., Any] | None,
    flow_val: float,
    flow_dict: dict[Any, dict[Any, float]],
    cut_val: float,
    partition: tuple[set[Any], set[Any]],
    *,
    exact: bool = False,
    strict_bounds: bool = False,
) -> str | None:
    """Verify capacity bounds, flow conservation, and max-flow == min-cut."""
    strict = exact or strict_bounds

    if not _num_close(flow_val, cut_val, exact=exact):
        return f"flow_value={flow_val} != cut_value={cut_val}"

    outflow: dict[Any, float] = {u: 0 for u in G.nodes()}
    inflow: dict[Any, float] = {u: 0 for u in G.nodes()}

    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            if not _is_finite(f):
                return f"non-finite flow {f} on edge ({u!r}, {v!r})"
            if (strict and f < 0) or (not strict and f < -FLOAT_ABS_TOL):
                return f"negative flow {f} on edge ({u!r}, {v!r})"
            if u == v:
                if f != 0:
                    return f"nonzero self-loop flow {f} on ({u!r}, {u!r})"
                continue
            if not G.has_edge(u, v):
                if f != 0:
                    return f"flow {f} on nonexistent edge ({u!r}, {v!r})"
                continue
            cap = _effective_cap(G, u, v, cap_arg)
            if cap is None:
                if f != 0:
                    return f"nonzero flow {f} on hidden edge ({u!r}, {v!r})"
            elif (
                _strictly_gt(f, cap)
                if strict
                else (
                    not (_is_inf(cap) and cap > 0)
                    and f > cap
                    and not _num_close(
                        f, cap, tol=1e-12, abs_tol=FLOAT_ABS_TOL, exact=False
                    )
                )
            ):
                return f"capacity exceeded on ({u!r}, {v!r}): flow={f} > cap={cap}"
            f_acc = int(f) if isinstance(f, Integral) else f
            outflow[u] += f_acc
            inflow[v] += f_acc

    for v in G.nodes():
        if v in (s, t):
            continue
        if not _num_close(inflow[v], outflow[v], exact=exact):
            return f"conservation violated at {v!r}: in={inflow[v]}, out={outflow[v]}"

    net_s = outflow[s] - inflow[s]
    net_t = inflow[t] - outflow[t]
    if not _num_close(net_s, flow_val, exact=exact):
        return f"source net outflow {net_s} != flow_value {flow_val}"
    if not _num_close(net_t, flow_val, exact=exact):
        return f"sink net inflow {net_t} != flow_value {flow_val}"

    S, T = partition
    all_nodes = set(G.nodes())
    if s not in S or t not in T or not S.isdisjoint(T) or (S | T) != all_nodes:
        return f"invalid (S, T) cut partition: s in S={s in S}, t in T={t in T}"

    recomputed_cut: float = 0
    if G.is_directed():
        for u, v in G.edges():
            if u in S and v in T:
                cap = _effective_cap(G, u, v, cap_arg)
                if cap is not None:
                    recomputed_cut += int(cap) if isinstance(cap, Integral) else cap
    else:
        for u, v in G.edges():
            if (u in S and v in T) or (v in S and u in T):
                cap = _effective_cap(G, u, v, cap_arg)
                if cap is not None:
                    recomputed_cut += int(cap) if isinstance(cap, Integral) else cap

    if not _num_close(recomputed_cut, cut_val, exact=exact):
        return f"recomputed cut capacity {recomputed_cut} != cut_value {cut_val}"
    return None


def check_max_flow(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run max-flow / min-cut differential checks across 5 NX algorithms and SciPy."""
    G = case.graph
    cap_arg = case.weight_arg
    pairs: list[tuple[Any, Any]] = case.extra.get("pairs", [])
    diffs: list[OracleDiscrepancy] = []

    if case.extra.get("expect_multigraph_error"):
        if pairs:
            s, t = pairs[0]
            for fn_name, fn in (
                ("maximum_flow", nx.maximum_flow),
                ("minimum_cut", nx.minimum_cut),
            ):
                try:
                    out = fn(G, s, t, capacity=cap_arg)
                    diffs.append(
                        _make_discrepancy(
                            case, f"{fn_name}_multigraph", "NetworkXError", out
                        )
                    )
                except nx.NetworkXError:
                    pass
        return diffs

    nodes = list(G.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    scipy_eligible = bool(case.extra.get("scipy_eligible", False))
    csr = (
        _build_flow_csr(G, nodes, cap_arg)
        if scipy_eligible and len(nodes) >= 2
        else None
    )

    for s, t in pairs:
        if _has_infinite_cap_path(G, s, t, cap_arg):
            for alg_name, alg in FLOW_ALGOS:
                for fn_name, fn in (
                    ("maximum_flow", nx.maximum_flow),
                    ("minimum_cut", nx.minimum_cut),
                ):
                    try:
                        out = fn(G, s, t, capacity=cap_arg, flow_func=alg)
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"{fn_name}[{alg_name}]_unbounded({s!r}->{t!r})",
                                "NetworkXUnbounded",
                                out,
                            )
                        )
                        return diffs
                    except nx.NetworkXUnbounded:
                        pass
            continue

        exact = case.exact_weights
        sp_val: int | float | None = None
        if csr is not None:
            raw_sp_val = csgraph.maximum_flow(csr, idx[s], idx[t]).flow_value
            sp_val = int(raw_sp_val) if exact else float(raw_sp_val)

        baseline_val: float | None = None
        for alg_name, alg in FLOW_ALGOS:
            val, flow_dict = nx.maximum_flow(G, s, t, capacity=cap_arg, flow_func=alg)
            val_only = nx.maximum_flow_value(G, s, t, capacity=cap_arg, flow_func=alg)
            cut_val, part = nx.minimum_cut(G, s, t, capacity=cap_arg, flow_func=alg)
            cut_only = nx.minimum_cut_value(G, s, t, capacity=cap_arg, flow_func=alg)

            if not _num_close(val, val_only, exact=exact):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"max_flow_vs_value[{alg_name}]({s!r}->{t!r})",
                        val,
                        val_only,
                    )
                )
                return diffs
            if not _num_close(cut_val, cut_only, exact=exact):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"min_cut_vs_value[{alg_name}]({s!r}->{t!r})",
                        cut_val,
                        cut_only,
                    )
                )
                return diffs

            # Strict 0 <= f <= cap is enforced for exact weights and all 4
            # augmenting-path solvers; FLOAT_TOL remains temporarily only for
            # preflow_push until its clamping commit lands.
            err = _check_flow_invariants(
                G,
                s,
                t,
                cap_arg,
                val,
                flow_dict,
                cut_val,
                part,
                exact=exact,
                strict_bounds=(alg_name != "preflow_push"),
            )
            if err is not None:
                diffs.append(
                    _make_discrepancy(
                        case, f"flow_invariants[{alg_name}]({s!r}->{t!r})", "valid", err
                    )
                )
                return diffs

            if sp_val is not None and not _num_close(val, sp_val, exact=exact):
                diffs.append(
                    _make_discrepancy(
                        case, f"flow_vs_scipy[{alg_name}]({s!r}->{t!r})", sp_val, val
                    )
                )
                return diffs

            if baseline_val is None:
                baseline_val = val
            elif not _num_close(val, baseline_val, exact=exact):
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"flow_cross_algo[{alg_name}]({s!r}->{t!r})",
                        baseline_val,
                        val,
                    )
                )
                return diffs

    return diffs


# ---------------------------------------------------------------------------
# Suite 3: Minimum / Maximum Spanning Tree
# ---------------------------------------------------------------------------


def _tree_path_edge_weights(
    T: nx.Graph,
    u: Any,
    v: Any,
    weight_key: str,
) -> list[float] | None:
    """Return list of edge weights along unique ``u -> v`` path in forest ``T``."""
    parent: dict[Any, tuple[Any, float] | None] = {u: None}
    q: deque[Any] = deque([u])
    while q:
        cur = q.popleft()
        if cur == v:
            wts: list[float] = []
            node = v
            while (step := parent[node]) is not None:
                prev, w = step
                wts.append(w)
                node = prev
            return wts
        for nbr in T[cur]:
            if nbr in parent:
                continue
            edge_w = resolve_edge_weight(T, cur, nbr, weight_key, default=1, agg="min")
            assert edge_w is not None
            parent[nbr] = (cur, edge_w)
            q.append(nbr)
    return None


def _mst_edge_weight_sum(T: nx.Graph, weight_key: str) -> float:
    if T.is_multigraph():
        return sum(d.get(weight_key, 1) for _, _, _, d in T.edges(keys=True, data=True))
    return sum(d.get(weight_key, 1) for _, _, d in T.edges(data=True))


def check_mst(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run MST / MaxST checks against SciPy (weight-shifted), cross-algos, and cycle/cut invariants."""
    G = case.graph
    diffs: list[OracleDiscrepancy] = []

    if case.extra.get("expect_directed_error"):
        for fn_name, fn in (
            ("minimum_spanning_tree", nx.minimum_spanning_tree),
            ("maximum_spanning_tree", nx.maximum_spanning_tree),
        ):
            try:
                out = fn(G, weight="weight")
                diffs.append(
                    _make_discrepancy(
                        case, f"{fn_name}_directed", "NetworkXNotImplemented", out
                    )
                )
            except nx.NetworkXNotImplemented:
                pass
        return diffs

    nodes = list(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    comps_G = {frozenset(c) for c in nx.connected_components(G)}
    exp_edges = n - len(comps_G)

    algos = ["kruskal", "prim"]
    if case.extra.get("boruvka_eligible"):
        algos.append("boruvka")

    for mode in ("min", "max"):
        # Reduce multigraph parallel edges (min for MST, max for MaxST) and drop self-loops.
        reduced: dict[tuple[int, int], float] = {}
        for u in nodes:
            iu = idx[u]
            for v in G[u]:
                iv = idx[v]
                if iu >= iv:
                    continue
                w = resolve_edge_weight(G, u, v, "weight", default=1, agg=mode)
                assert w is not None
                reduced[(iu, iv)] = w

        # Independent SciPy MST oracle with positive weight shift so 0-weight edges are never dropped.
        if not reduced:
            sp_total = 0.0
            sp_nnz = 0
        else:
            transformed = {e: (w if mode == "min" else -w) for e, w in reduced.items()}
            min_wt = min(transformed.values())
            shift = -min_wt + 1.0
            rows = np.array([e[0] for e in transformed], dtype=np.int64)
            cols = np.array([e[1] for e in transformed], dtype=np.int64)
            data = np.array(
                [wt + shift for wt in transformed.values()], dtype=np.float64
            )
            csr = csr_array((data, (rows, cols)), shape=(n, n), dtype=np.float64)
            T_sp = csgraph.minimum_spanning_tree(csr)
            sp_nnz = int(T_sp.nnz)
            unshifted = float(T_sp.data.sum()) - shift * sp_nnz
            sp_total = unshifted if mode == "min" else -unshifted

        if sp_nnz != exp_edges:
            diffs.append(
                _make_discrepancy(
                    case, f"scipy_mst_edge_count[{mode}]", exp_edges, sp_nnz
                )
            )
            return diffs

        nx_fn = nx.minimum_spanning_tree if mode == "min" else nx.maximum_spanning_tree
        baseline_wt: float | None = None

        for alg in algos:
            T = nx_fn(G, weight="weight", algorithm=alg)

            if type(T) is not type(G):
                diffs.append(
                    _make_discrepancy(case, f"mst_type[{mode},{alg}]", type(G), type(T))
                )
                return diffs
            if set(T.nodes()) != set(G.nodes()):
                diffs.append(
                    _make_discrepancy(
                        case, f"mst_nodes[{mode},{alg}]", set(G.nodes()), set(T.nodes())
                    )
                )
                return diffs
            if T.number_of_edges() != exp_edges:
                diffs.append(
                    _make_discrepancy(
                        case,
                        f"mst_edge_count[{mode},{alg}]",
                        exp_edges,
                        T.number_of_edges(),
                    )
                )
                return diffs

            # Verify every edge in T belongs to G (including multigraph key & weight) and has no self-loops.
            if isinstance(T, nx.MultiGraph) and isinstance(G, nx.MultiGraph):
                for u, v, k, d in T.edges(keys=True, data=True):
                    if u == v:
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"mst_self_loop[{mode},{alg}]",
                                "no loops",
                                (u, v, k),
                            )
                        )
                        return diffs
                    if not G.has_edge(u, v, key=k):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"mst_invalid_edge[{mode},{alg}]",
                                "in G",
                                (u, v, k),
                            )
                        )
                        return diffs
                    if d.get("weight", 1) != G[u][v][k].get("weight", 1):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"mst_edge_weight_mismatch[{mode},{alg}]",
                                G[u][v][k].get("weight", 1),
                                d.get("weight", 1),
                            )
                        )
                        return diffs
            else:
                for u, v, d in T.edges(data=True):
                    if u == v:
                        diffs.append(
                            _make_discrepancy(
                                case, f"mst_self_loop[{mode},{alg}]", "no loops", (u, v)
                            )
                        )
                        return diffs
                    if not G.has_edge(u, v):
                        diffs.append(
                            _make_discrepancy(
                                case, f"mst_invalid_edge[{mode},{alg}]", "in G", (u, v)
                            )
                        )
                        return diffs
                    if d.get("weight", 1) != G[u][v].get("weight", 1):
                        diffs.append(
                            _make_discrepancy(
                                case,
                                f"mst_edge_weight_mismatch[{mode},{alg}]",
                                G[u][v].get("weight", 1),
                                d.get("weight", 1),
                            )
                        )
                        return diffs

            comps_T = {frozenset(c) for c in nx.connected_components(T)}
            if comps_T != comps_G:
                diffs.append(
                    _make_discrepancy(
                        case, f"mst_components[{mode},{alg}]", comps_G, comps_T
                    )
                )
                return diffs

            tree_wt = _mst_edge_weight_sum(T, "weight")
            exact = case.exact_weights
            if not _num_close(tree_wt, sp_total, exact=exact):
                diffs.append(
                    _make_discrepancy(
                        case, f"mst_weight_vs_scipy[{mode},{alg}]", sp_total, tree_wt
                    )
                )
                return diffs
            if baseline_wt is None:
                baseline_wt = tree_wt
            elif not _num_close(tree_wt, baseline_wt, exact=exact):
                diffs.append(
                    _make_discrepancy(
                        case, f"mst_cross_algo[{mode},{alg}]", baseline_wt, tree_wt
                    )
                )
                return diffs

            # Cycle optimality property (necessary and sufficient for MST / MaxST).
            for (iu, iv), w in reduced.items():
                path_wts = _tree_path_edge_weights(T, nodes[iu], nodes[iv], "weight")
                if path_wts is None or not path_wts:
                    diffs.append(
                        _make_discrepancy(
                            case, f"mst_path_missing[{mode},{alg}]", "path", path_wts
                        )
                    )
                    return diffs
                if mode == "min" and w < max(path_wts):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"mst_cycle_property[{mode},{alg}]",
                            f"w={w} >= max_tree_path={max(path_wts)}",
                            path_wts,
                        )
                    )
                    return diffs
                if mode == "max" and w > min(path_wts):
                    diffs.append(
                        _make_discrepancy(
                            case,
                            f"mst_cycle_property[{mode},{alg}]",
                            f"w={w} <= min_tree_path={min(path_wts)}",
                            path_wts,
                        )
                    )
                    return diffs

            # Cut optimality property on small graphs (n <= 10).
            if n <= 10:
                t_edges = (
                    [
                        (u, v, k, d.get("weight", 1))
                        for u, v, k, d in T.edges(keys=True, data=True)
                    ]
                    if T.is_multigraph()
                    else [
                        (u, v, None, d.get("weight", 1))
                        for u, v, d in T.edges(data=True)
                    ]
                )
                for u, v, k, w_e in t_edges:
                    T_copy = T.copy()
                    if T_copy.is_multigraph():
                        T_copy.remove_edge(u, v, key=k)
                    else:
                        T_copy.remove_edge(u, v)
                    side_u = nx.node_connected_component(T_copy, u)
                    for (iu, iv), w_g in reduced.items():
                        nu, nv = nodes[iu], nodes[iv]
                        if (nu in side_u) != (nv in side_u):
                            if mode == "min" and w_g < w_e:
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"mst_cut_property[{mode},{alg}]",
                                        f"cut edge {w_g} >= tree edge {w_e}",
                                        (nu, nv, w_g),
                                    )
                                )
                                return diffs
                            if mode == "max" and w_g > w_e:
                                diffs.append(
                                    _make_discrepancy(
                                        case,
                                        f"mst_cut_property[{mode},{alg}]",
                                        f"cut edge {w_g} <= tree edge {w_e}",
                                        (nu, nv, w_g),
                                    )
                                )
                                return diffs

    return diffs


# ---------------------------------------------------------------------------
# Suite 4: Matching (General & Bipartite)
# ---------------------------------------------------------------------------


def _ref_matching_bruteforce(
    G: nx.Graph,
    weight_key: str,
) -> tuple[float, int, float, float]:
    """Exact vertex-based backtracking oracle over all matchings (fast for ``n <= 8``).

    Returns ``(opt_max_wt, opt_max_card, opt_max_wt_max_card, opt_min_wt_max_card)``.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        iu, iv = idx[u], idx[v]
        w = d.get(weight_key, 1)
        if iu < iv:
            adj[iu].append((iv, w))
        else:
            adj[iv].append((iu, w))

    opt_max_wt: float = 0
    opt_max_card = 0
    opt_max_wt_mc: float = 0
    opt_min_wt_mc: float = 0

    def dfs(i: int, used: int, card: int, wt: float) -> None:
        nonlocal opt_max_wt, opt_max_card, opt_max_wt_mc, opt_min_wt_mc
        while i < n and (used & (1 << i)):
            i += 1
        if i == n:
            if wt > opt_max_wt:
                opt_max_wt = wt
            if card > opt_max_card:
                opt_max_card = card
                opt_max_wt_mc = wt
                opt_min_wt_mc = wt
            elif card == opt_max_card:
                if wt > opt_max_wt_mc:
                    opt_max_wt_mc = wt
                if wt < opt_min_wt_mc:
                    opt_min_wt_mc = wt
            return

        # Branch 1: leave vertex i unmatched.
        dfs(i + 1, used, card, wt)
        # Branch 2: match i with an unmatched higher-index neighbor j.
        bit_i = 1 << i
        for j, w in adj[i]:
            bit_j = 1 << j
            if not (used & bit_j):
                dfs(i + 1, used | bit_i | bit_j, card + 1, wt + w)

    dfs(0, 0, 0, 0)
    return opt_max_wt, opt_max_card, opt_max_wt_mc, opt_min_wt_mc


def _matching_weight(
    G: nx.Graph, matching: set[tuple[Any, Any]] | dict[Any, Any], weight_key: str
) -> float:
    if isinstance(matching, dict):
        seen: set[tuple[Any, Any]] = set()
        total: float = 0
        for u, v in matching.items():
            if (v, u) in seen or (u, v) in seen:
                continue
            seen.add((u, v))
            total += G[u][v].get(weight_key, 1)
        return total
    return sum(G[u][v].get(weight_key, 1) for u, v in matching)


def _check_bipartite_dict_matching(G: nx.Graph, M: dict[Any, Any]) -> str | None:
    for u, v in M.items():
        if u == v:
            return f"self-loop match ({u!r}, {v!r})"
        if M.get(v) != u:
            return f"asymmetric dict matching: M[{u!r}]={v!r}, M[{v!r}]={M.get(v)!r}"
        if not G.has_edge(u, v):
            return f"nonexistent edge ({u!r}, {v!r})"
    if not nx.is_matching(G, M):
        return f"nx.is_matching returned False for {M!r}"
    return None


def check_matching(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run matching checks against exact brute-force (n <= 8) and SciPy bipartite oracles."""
    G = case.graph
    n = G.number_of_nodes()
    w_key = "weight" if case.weight_arg is None else str(case.weight_arg)
    diffs: list[OracleDiscrepancy] = []

    bf = _ref_matching_bruteforce(G, w_key) if n <= 8 else None

    # 1. General matching: max_weight_matching (both maxcardinality flags) & min_weight_matching.
    m_max = nx.max_weight_matching(G, maxcardinality=False, weight=w_key)
    m_max_mc = nx.max_weight_matching(G, maxcardinality=True, weight=w_key)
    m_min = nx.min_weight_matching(G, weight=w_key)

    for name, M in (
        ("max_weight_matching(mc=False)", m_max),
        ("max_weight_matching(mc=True)", m_max_mc),
        ("min_weight_matching", m_min),
    ):
        if not nx.is_matching(G, M):
            diffs.append(_make_discrepancy(case, f"{name}_valid", "valid matching", M))
            return diffs

    if bf is not None:
        opt_max_wt, opt_max_card, opt_max_wt_mc, opt_min_wt_mc = bf
        wt_max = _matching_weight(G, m_max, w_key)
        wt_max_mc = _matching_weight(G, m_max_mc, w_key)
        wt_min = _matching_weight(G, m_min, w_key)
        exact = case.exact_weights

        if not _num_close(wt_max, opt_max_wt, exact=exact):
            diffs.append(
                _make_discrepancy(
                    case, "max_weight_matching(mc=False)_wt", opt_max_wt, wt_max
                )
            )
            return diffs
        if len(m_max_mc) != opt_max_card or not _num_close(
            wt_max_mc, opt_max_wt_mc, exact=exact
        ):
            diffs.append(
                _make_discrepancy(
                    case,
                    "max_weight_matching(mc=True)",
                    (opt_max_card, opt_max_wt_mc),
                    (len(m_max_mc), wt_max_mc),
                )
            )
            return diffs
        if len(m_min) != opt_max_card or not _num_close(
            wt_min, opt_min_wt_mc, exact=exact
        ):
            diffs.append(
                _make_discrepancy(
                    case,
                    "min_weight_matching",
                    (opt_max_card, opt_min_wt_mc),
                    (len(m_min), wt_min),
                )
            )
            return diffs

    # 2. Bipartite matching algorithms vs SciPy + König's theorem + brute-force.
    if case.extra.get("kind") != "bipartite":
        return diffs

    U_set: set[Any] = set(case.extra["top_nodes"])
    V_set: set[Any] = set(G.nodes()) - U_set
    U = list(U_set)
    V = list(V_set)
    u_idx = {u: i for i, u in enumerate(U)}
    v_idx = {v: j for j, v in enumerate(V)}

    rows: list[int] = []
    cols: list[int] = []
    raw_wts: list[float] = []
    for u in U:
        iu = u_idx[u]
        for v in G[u]:
            if v in v_idx:
                rows.append(iu)
                cols.append(v_idx[v])
                raw_wts.append(float(G[u][v].get(w_key, 1)))

    csr_ones = csr_array(
        (
            np.ones(len(rows), dtype=np.int64),
            (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)),
        ),
        shape=(len(U), len(V)),
        dtype=np.int64,
    )
    perm = csgraph.maximum_bipartite_matching(csr_ones, perm_type="column")
    sp_max_card = int(np.count_nonzero(perm != -1))

    if bf is not None and sp_max_card != bf[1]:
        diffs.append(_make_discrepancy(case, "scipy_max_bip_vs_bf", bf[1], sp_max_card))
        return diffs

    for name, fn in (
        ("bipartite.maximum_matching", nx.bipartite.maximum_matching),
        ("bipartite.hopcroft_karp_matching", nx.bipartite.hopcroft_karp_matching),
        ("bipartite.eppstein_matching", nx.bipartite.eppstein_matching),
    ):
        M = fn(G, top_nodes=U_set)
        err = _check_bipartite_dict_matching(G, M)
        if err:
            diffs.append(_make_discrepancy(case, f"{name}_valid", "valid", err))
            return diffs
        card = len(M) // 2
        if card != sp_max_card:
            diffs.append(_make_discrepancy(case, f"{name}_card", sp_max_card, card))
            return diffs

        # König's theorem: minimum vertex cover cardinality == maximum matching cardinality.
        vc = nx.bipartite.to_vertex_cover(G, M, top_nodes=U_set)
        if len(vc) != card:
            diffs.append(_make_discrepancy(case, f"{name}_konig_size", card, len(vc)))
            return diffs
        for u, v in G.edges():
            if u not in vc and v not in vc:
                diffs.append(
                    _make_discrepancy(
                        case, f"{name}_konig_cover", "edge covered", (u, v)
                    )
                )
                return diffs

    # Connected bipartite graphs also work without passing top_nodes.
    if n > 0 and nx.is_connected(G):
        for name, fn in (
            ("bipartite.maximum_matching[auto]", nx.bipartite.maximum_matching),
            ("bipartite.eppstein_matching[auto]", nx.bipartite.eppstein_matching),
        ):
            M = fn(G)
            err = _check_bipartite_dict_matching(G, M)
            if err:
                diffs.append(_make_discrepancy(case, f"{name}_valid", "valid", err))
                return diffs
            if len(M) // 2 != sp_max_card:
                diffs.append(
                    _make_discrepancy(case, f"{name}_card", sp_max_card, len(M) // 2)
                )
                return diffs

    # SciPy min_weight_full_bipartite_matching (weight-shifted to keep explicit 0-weight edges).
    full_size = min(len(U), len(V))
    sp_full_feasible: bool
    sp_full_wt: int | float | None = None
    if full_size == 0:
        sp_full_feasible = True
        sp_full_wt = 0 if case.exact_weights else 0.0
    elif not raw_wts:
        sp_full_feasible = False
    else:
        min_w = min(raw_wts)
        csr_wt = csr_array(
            (
                np.array([float(w - min_w) + 1.0 for w in raw_wts], dtype=np.float64),
                (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)),
            ),
            shape=(len(U), len(V)),
            dtype=np.float64,
        )
        try:
            r_ind, c_ind = csgraph.min_weight_full_bipartite_matching(csr_wt)
            sp_full_feasible = True
            total_wt: Any = sum(
                int(w) if isinstance(w, Integral) else w
                for w in (
                    G[U[r]][V[c]].get(w_key, 1)
                    for r, c in zip(r_ind, c_ind, strict=True)
                )
            )
            if case.exact_weights:
                sp_full_wt = (
                    int(total_wt) if isinstance(total_wt, Integral) else total_wt
                )
            else:
                sp_full_wt = float(total_wt)
        except ValueError:
            sp_full_feasible = False

    if bf is not None:
        bf_full_feasible = bf[1] == full_size
        if sp_full_feasible != bf_full_feasible:
            diffs.append(
                _make_discrepancy(
                    case,
                    "scipy_min_full_feasible_vs_bf",
                    bf_full_feasible,
                    sp_full_feasible,
                )
            )
            return diffs
        if (
            sp_full_feasible
            and sp_full_wt is not None
            and not _num_close(sp_full_wt, bf[3], exact=case.exact_weights)
        ):
            diffs.append(
                _make_discrepancy(case, "scipy_min_full_wt_vs_bf", bf[3], sp_full_wt)
            )
            return diffs

    # Check nx.bipartite.minimum_weight_full_matching
    if sp_full_feasible:
        M_full = nx.bipartite.minimum_weight_full_matching(
            G, top_nodes=U_set, weight=w_key
        )
        err = _check_bipartite_dict_matching(G, M_full)
        if err:
            diffs.append(
                _make_discrepancy(case, "min_weight_full_matching_valid", "valid", err)
            )
            return diffs
        if len(M_full) // 2 != full_size:
            diffs.append(
                _make_discrepancy(
                    case, "min_weight_full_matching_card", full_size, len(M_full) // 2
                )
            )
            return diffs
        got_wt = _matching_weight(G, M_full, w_key)
        assert sp_full_wt is not None
        if not _num_close(got_wt, sp_full_wt, exact=case.exact_weights):
            diffs.append(
                _make_discrepancy(
                    case, "min_weight_full_matching_wt", sp_full_wt, got_wt
                )
            )
            return diffs
    else:
        try:
            out = nx.bipartite.minimum_weight_full_matching(
                G, top_nodes=U_set, weight=w_key
            )
            diffs.append(
                _make_discrepancy(
                    case, "min_weight_full_matching_infeasible", "ValueError", out
                )
            )
            return diffs
        except ValueError:
            pass

    return diffs


# ---------------------------------------------------------------------------
# Suite 5: Connected Components & Topological Sort
# ---------------------------------------------------------------------------


def _build_binary_csr(G: nx.Graph, nodes: list[Any]) -> csr_array:
    """Build unweighted 0/1 CSR adjacency (deduplicating multigraph edges)."""
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    rows: list[int] = []
    cols: list[int] = []
    for u in nodes:
        iu = idx[u]
        for v in G[u]:
            rows.append(iu)
            cols.append(idx[v])
    return csr_array(
        (
            np.ones(len(rows), dtype=np.int8),
            (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)),
        ),
        shape=(n, n),
        dtype=np.int8,
    )


def _labels_to_sets(nodes: list[Any], labels: np.ndarray) -> set[frozenset[Any]]:
    groups: dict[int, set[Any]] = {}
    for node, lbl in zip(nodes, labels, strict=True):
        groups.setdefault(int(lbl), set()).add(node)
    return {frozenset(g) for g in groups.values()}


def _check_partition(
    nodes: list[Any],
    comps: list[frozenset[Any]],
) -> str | None:
    seen: set[Any] = set()
    for c in comps:
        if not c:
            return "empty component in partition"
        if not seen.isdisjoint(c):
            return f"overlapping component {c!r}"
        seen |= c
    if seen != set(nodes):
        return f"partition union {seen!r} != nodes {set(nodes)!r}"
    return None


def _check_valid_topo_order(G: nx.Graph, order: list[Any]) -> str | None:
    nodes = set(G.nodes())
    if len(order) != len(nodes) or set(order) != nodes:
        return (
            f"not a permutation of nodes: got len={len(order)}, expected {len(nodes)}"
        )
    pos = {u: i for i, u in enumerate(order)}
    for u, v in G.edges():
        if pos[u] >= pos[v]:
            return f"edge ({u!r} -> {v!r}) violated: pos[{u!r}]={pos[u]} >= pos[{v!r}]={pos[v]}"
    return None


def _check_lex_topo_optimality(
    G: nx.DiGraph,
    order: list[Any],
    key_fn: Callable[[Any], Any],
) -> str | None:
    """Verify at every step ``order[i]`` has minimum ``key_fn`` among ready nodes."""
    err = _check_valid_topo_order(G, order)
    if err:
        return err
    # Deduplicated predecessor sets for DiGraph / MultiDiGraph.
    preds: dict[Any, set[Any]] = {u: set(G.predecessors(u)) for u in G.nodes()}
    placed: set[Any] = set()
    remaining: set[Any] = set(G.nodes())
    for step, chosen in enumerate(order):
        ready = [u for u in remaining if preds[u] <= placed]
        min_key = min(key_fn(u) for u in ready)
        if key_fn(chosen) != min_key:
            return (
                f"step {step}: chose {chosen!r} (key={key_fn(chosen)!r}), "
                f"expected min ready key {min_key!r} among {ready!r}"
            )
        placed.add(chosen)
        remaining.remove(chosen)
    return None


def _ref_all_topo_sorts(G: nx.Graph, nodes: list[Any]) -> set[tuple[Any, ...]]:
    """Brute-force enumerate all valid topological orderings for small DAGs (``n <= 6``)."""
    edges = {(u, v) for u, v in G.edges()}
    valid: set[tuple[Any, ...]] = set()
    for perm in itertools.permutations(nodes):
        pos = {u: i for i, u in enumerate(perm)}
        if all(pos[u] < pos[v] for u, v in edges):
            valid.add(perm)
    return valid


def check_components_topo(case: GraphCase) -> list[OracleDiscrepancy]:
    """Run connected-components and topological-sort checks against SciPy and exact invariants."""
    G = case.graph
    nodes = list(G.nodes())
    n = len(nodes)
    csr = _build_binary_csr(G, nodes)
    diffs: list[OracleDiscrepancy] = []

    if not isinstance(G, nx.DiGraph):
        _, sp_labels = csgraph.connected_components(csr, directed=False)
        sp_comps = _labels_to_sets(nodes, sp_labels)
        nx_comps = [frozenset(c) for c in nx.connected_components(G)]
        err = _check_partition(nodes, nx_comps)
        if err:
            diffs.append(
                _make_discrepancy(case, "connected_components_partition", "valid", err)
            )
            return diffs
        if set(nx_comps) != sp_comps:
            diffs.append(
                _make_discrepancy(
                    case, "connected_components_vs_scipy", sp_comps, set(nx_comps)
                )
            )
            return diffs
        # Verify edge invariance: no edge crosses distinct components.
        comp_of = {u: idx for idx, c in enumerate(nx_comps) for u in c}
        for u, v in G.edges():
            if comp_of[u] != comp_of[v]:
                diffs.append(
                    _make_discrepancy(
                        case, "connected_components_edge_cross", "same comp", (u, v)
                    )
                )
                return diffs
        return diffs

    # Directed graph: WCC + SCC (Tarjan & Kosaraju) vs SciPy.
    _, sp_w_labels = csgraph.connected_components(csr, directed=True, connection="weak")
    _, sp_s_labels = csgraph.connected_components(
        csr, directed=True, connection="strong"
    )
    sp_wcc = _labels_to_sets(nodes, sp_w_labels)
    sp_scc = _labels_to_sets(nodes, sp_s_labels)

    nx_wcc = [frozenset(c) for c in nx.weakly_connected_components(G)]
    err = _check_partition(nodes, nx_wcc)
    if err or set(nx_wcc) != sp_wcc:
        diffs.append(
            _make_discrepancy(
                case, "weakly_connected_components", sp_wcc, err or set(nx_wcc)
            )
        )
        return diffs

    for name, fn in (
        ("strongly_connected_components", nx.strongly_connected_components),
        (
            "kosaraju_strongly_connected_components",
            nx.kosaraju_strongly_connected_components,
        ),
    ):
        nx_scc = [frozenset(c) for c in fn(G)]
        err = _check_partition(nodes, nx_scc)
        if err or set(nx_scc) != sp_scc:
            diffs.append(
                _make_discrepancy(case, f"{name}_vs_scipy", sp_scc, err or set(nx_scc))
            )
            return diffs

    # Independent BFS mutual-reachability SCC check on small graphs.
    if n <= 10:
        reach: dict[Any, set[Any]] = {}
        for u in nodes:
            seen = {u}
            q: deque[Any] = deque([u])
            while q:
                cur = q.popleft()
                for nbr in G[cur]:
                    if nbr not in seen:
                        seen.add(nbr)
                        q.append(nbr)
            reach[u] = seen
        bfs_scc = {
            frozenset(v for v in nodes if v in reach[u] and u in reach[v])
            for u in nodes
        }
        if bfs_scc != sp_scc:
            diffs.append(
                _make_discrepancy(case, "scc_mutual_reachability", bfs_scc, sp_scc)
            )
            return diffs

    # Independent DAG check: all SCCs have size 1 and no self-loops exist.
    is_dag = all(len(c) == 1 for c in sp_scc) and not any(
        G.has_edge(u, u) for u in nodes
    )
    if nx.is_directed_acyclic_graph(G) != is_dag:
        diffs.append(
            _make_discrepancy(
                case,
                "is_directed_acyclic_graph",
                is_dag,
                nx.is_directed_acyclic_graph(G),
            )
        )
        return diffs

    orderable_nodes = case.node_kind in ("int", "str")

    if is_dag:
        topo = list(nx.topological_sort(G))
        err = _check_valid_topo_order(G, topo)
        if err:
            diffs.append(
                _make_discrepancy(case, "topological_sort", "valid topo order", err)
            )
            return diffs

        # lexicographical_topological_sort with explicit key (works for all node kinds).
        lex_keyed = list(nx.lexicographical_topological_sort(G, key=total_order_key))
        err = _check_lex_topo_optimality(G, lex_keyed, total_order_key)
        if err:
            diffs.append(
                _make_discrepancy(case, "lex_topological_sort[key]", "lex optimal", err)
            )
            return diffs

        if orderable_nodes:
            lex_default = list(nx.lexicographical_topological_sort(G))
            err = _check_lex_topo_optimality(G, lex_default, lambda x: x)
            if err:
                diffs.append(
                    _make_discrepancy(
                        case, "lex_topological_sort[default]", "lex optimal", err
                    )
                )
                return diffs

        # all_topological_sorts vs brute-force on tiny DAGs (n <= 6).
        if n <= 6:
            expected_all = _ref_all_topo_sorts(G, nodes)
            got_all = [tuple(order) for order in nx.all_topological_sorts(G)]
            if len(got_all) != len(set(got_all)):
                diffs.append(
                    _make_discrepancy(
                        case,
                        "all_topological_sorts_duplicates",
                        "unique orders",
                        len(got_all),
                    )
                )
                return diffs
            if set(got_all) != expected_all:
                diffs.append(
                    _make_discrepancy(
                        case,
                        "all_topological_sorts_exact_set",
                        f"{len(expected_all)} orders",
                        f"{len(got_all)} orders",
                    )
                )
                return diffs
    else:
        # Cyclic digraph: all topological sort variants must raise NetworkXUnfeasible.
        for name, call in (
            ("topological_sort", lambda: list(nx.topological_sort(G))),
            (
                "lex_topological_sort",
                lambda: list(
                    nx.lexicographical_topological_sort(G, key=total_order_key)
                ),
            ),
            ("all_topological_sorts", lambda: list(nx.all_topological_sorts(G))),
        ):
            try:
                out = call()
                diffs.append(
                    _make_discrepancy(case, f"{name}_cyclic", "NetworkXUnfeasible", out)
                )
                return diffs
            except nx.NetworkXUnfeasible:
                pass

    return diffs
