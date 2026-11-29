"""Deterministic seeded random graph generators for differential testing."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import numpy as np

import networkx as nx

GRAPH_CLASSES: dict[str, type[nx.Graph]] = {
    "Graph": nx.Graph,
    "DiGraph": nx.DiGraph,
    "MultiGraph": nx.MultiGraph,
    "MultiDiGraph": nx.MultiDiGraph,
}

NODE_KINDS = ("int", "str", "mixed", "opaque")


@dataclass(eq=True, frozen=True)
class OpaqueNode:
    """Hashable, equality-comparable, non-orderable node label."""

    tag: str
    idx: int

    def __repr__(self) -> str:
        return f"OpaqueNode({self.tag!r}, {self.idx})"


@dataclass
class GraphCase:
    """Self-contained reproducible test case passed to oracle suites."""

    suite: str
    seed: int
    case_index: int
    graph: nx.Graph
    graph_type: str
    topology: str
    node_kind: str
    weight_regime: str
    weight_arg: str | Callable[..., Any] | None
    weight_is_callable_hiding: bool = False
    exact_weights: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


def make_nodes(n: int, node_kind: str) -> list[Any]:
    """Create ``n`` deterministic nodes of the requested hashable kind."""
    if node_kind == "int":
        return list(range(n))
    if node_kind == "str":
        return [f"n{i}" for i in range(n)]
    if node_kind == "mixed":
        nodes: list[Any] = []
        for i in range(n):
            mod = i % 3
            if mod == 0:
                nodes.append(i)
            elif mod == 1:
                nodes.append(f"s{i}")
            else:
                nodes.append((i, f"t{i}"))
        return nodes
    if node_kind == "opaque":
        return [OpaqueNode("v", i) for i in range(n)]
    raise ValueError(f"Unknown node_kind: {node_kind}")


def total_order_key(node: Any) -> tuple[str, str]:
    """Deterministic total-order sort key valid for all generated node kinds."""
    return (type(node).__qualname__, repr(node))


def _is_nan_val(x: Any) -> bool:
    """Return True if ``x`` is NaN across int, float, Decimal, and NumPy scalars."""
    if isinstance(x, int):
        return False
    if isinstance(x, float):
        return x != x
    if isinstance(x, Decimal):
        return x.is_nan()
    try:
        return bool(x != x)
    except TypeError:
        return False


def resolve_edge_weight(
    G: nx.Graph,
    u: Any,
    v: Any,
    weight_arg: str | Callable[..., Any] | None,
    *,
    default: Any = 1,
    agg: str = "min",
    ignore_nan: bool = True,
) -> Any | None:
    """Return effective edge weight between ``u`` and ``v`` matching NetworkX semantics.

    Returns ``None`` if a callable weight hides the edge or if no valid
    non-``None`` (and, when ``ignore_nan`` is True, non-NaN) weight remains. For
    multigraphs with a string attribute name, parallel edges are aggregated with
    ``min`` or ``max``.
    """
    edge_data = G[u][v]
    if weight_arg is None:
        return default
    if callable(weight_arg):
        val = weight_arg(u, v, edge_data)
        if val is None or (ignore_nan and _is_nan_val(val)):
            return None
        return val
    if G.is_multigraph():
        vals: list[Any] = []
        for attr in edge_data.values():
            w = attr.get(weight_arg, default)
            if w is None:
                continue
            if _is_nan_val(w):
                if ignore_nan:
                    continue
                return float("nan")
            vals.append(w)
        if not vals:
            return None
        return min(vals) if agg == "min" else max(vals)
    val = edge_data.get(weight_arg, default)
    if val is None or (ignore_nan and _is_nan_val(val)):
        return None
    return val


def make_callable_weight(
    is_multigraph: bool,
    *,
    is_directed: bool = False,
    allow_none: bool = False,
    attr: str = "weight",
    default: float = 1,
    scale: float = 1.0,
    offset: float = 0.0,
) -> Callable[[Any, Any, Any], float | None]:
    """Build a deterministic callable ``weight(u, v, d)`` for simple or multi graphs.

    When ``is_directed`` is True, adds a deterministic directional bias based on
    ``(u, v)`` so reversing edge endpoints changes the returned weight; undirected
    graphs remain strictly symmetric.
    """

    def _dir_bias(u: Any, v: Any) -> float:
        if is_directed and u != v and total_order_key(u) < total_order_key(v):
            return 1.0
        return 0.0

    def _weight_simple(u: Any, v: Any, d: dict[str, Any]) -> float | None:
        if allow_none and d.get("hidden", False):
            return None
        return d.get(attr, default) * scale + offset + _dir_bias(u, v)

    def _weight_multi(u: Any, v: Any, d: dict[Any, dict[str, Any]]) -> float | None:
        vals: list[float] = []
        for sub in d.values():
            if allow_none and sub.get("hidden", False):
                continue
            vals.append(sub.get(attr, default) * scale + offset)
        if not vals:
            return None
        return min(vals) + _dir_bias(u, v)

    return _weight_multi if is_multigraph else _weight_simple


def _add_edges_topology(
    G: nx.Graph,
    nodes: list[Any],
    topology: str,
    rng: random.Random,
    *,
    allow_self_loops: bool = True,
    max_parallel: int = 3,
) -> dict[str, Any]:
    """Populate edges on ``G`` according to ``topology``; returns extra metadata."""
    n = len(nodes)
    extra: dict[str, Any] = {}
    G.add_nodes_from(nodes)
    is_dir = G.is_directed()
    is_multi = G.is_multigraph()

    if n == 0 or topology == "empty":
        return extra

    if topology == "singleton":
        return extra

    if topology == "singleton_loop":
        if allow_self_loops:
            k = rng.randint(1, max_parallel) if is_multi else 1
            for _ in range(k):
                G.add_edge(nodes[0], nodes[0])
        return extra

    def _emit_edge(u: Any, v: Any) -> None:
        reps = rng.randint(1, max_parallel) if is_multi else 1
        for _ in range(reps):
            G.add_edge(u, v)

    if topology == "dag":
        # Edges strictly follow index order i < j, guaranteeing acyclicity.
        p = rng.uniform(0.25, 0.75)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < p:
                    _emit_edge(nodes[i], nodes[j])
        extra["is_dag"] = True
        return extra

    if topology == "bipartite":
        left_n = rng.randint(1, max(1, n - 1)) if n >= 2 else n
        left = nodes[:left_n]
        right = nodes[left_n:]
        p = rng.uniform(0.3, 0.85)
        for u in left:
            for v in right:
                if rng.random() < p:
                    _emit_edge(u, v)
                    if is_dir and rng.random() < 0.35:
                        _emit_edge(v, u)
        extra["top_nodes"] = set(left)
        return extra

    if topology == "combo_brutal":
        # Partition n >= 4 into 2 non-trivial components + 1 isolated vertex (n >= 5).
        if n >= 5:
            split = rng.randint(2, n - 3)
            groups = [nodes[:split], nodes[split : n - 1], [nodes[n - 1]]]
        elif n == 4:
            groups = [nodes[:2], nodes[2:]]
        elif n == 3:
            groups = [nodes[:2], [nodes[2]]]
        else:
            groups = [nodes]
        extra["components_hint"] = groups

        for grp in groups:
            if len(grp) <= 1:
                continue
            # Ensure a connected backbone within each non-trivial component.
            for k in range(len(grp) - 1):
                if is_multi and k == 0:
                    for _ in range(rng.randint(2, max(2, max_parallel))):
                        G.add_edge(grp[k], grp[k + 1])
                else:
                    _emit_edge(grp[k], grp[k + 1])
            for i in range(len(grp)):
                j_start = 0 if is_dir else i + 1
                for j in range(j_start, len(grp)):
                    if i == j or (j == i + 1):
                        continue
                    if rng.random() < 0.5:
                        _emit_edge(grp[i], grp[j])

        if allow_self_loops:
            # Self-loops on >= 1 node in component 0 and on isolated node (if any).
            loop_targets: list[Any] = [groups[0][0]]
            if len(groups[0]) > 1 and rng.random() < 0.5:
                loop_targets.append(groups[0][-1])
            if len(groups) >= 2 and len(groups[-1]) == 1:
                loop_targets.append(groups[-1][0])
            for u in loop_targets:
                reps = rng.randint(1, max_parallel) if is_multi else 1
                for _ in range(reps):
                    G.add_edge(u, u)
        return extra

    if topology == "disconnected":
        # Partition into 2-3 components, often leaving an isolated vertex.
        if n >= 3:
            split = rng.randint(1, n - 2)
            groups = [nodes[:split], nodes[split : n - 1], [nodes[n - 1]]]
        elif n == 2:
            groups = [[nodes[0]], [nodes[1]]]
        else:
            groups = [nodes]
        for grp in groups:
            if len(grp) <= 1:
                continue
            for i in range(len(grp)):
                j_start = 0 if is_dir else i + 1
                for j in range(j_start, len(grp)):
                    if i == j:
                        continue
                    if rng.random() < 0.55:
                        _emit_edge(grp[i], grp[j])
        if allow_self_loops and rng.random() < 0.4:
            u = rng.choice(nodes)
            G.add_edge(u, u)
        return extra

    if topology == "sparse_er":
        p = rng.uniform(0.18, 0.38)
    elif topology == "dense_er":
        p = rng.uniform(0.65, 0.95)
    elif topology == "self_loops":
        p = rng.uniform(0.3, 0.6)
    elif topology == "parallel":
        p = rng.uniform(0.35, 0.7)
    else:
        raise ValueError(f"Unknown topology: {topology}")

    for i in range(n):
        j_start = 0 if is_dir else i + 1
        for j in range(j_start, n):
            if i == j:
                continue
            if rng.random() < p:
                _emit_edge(nodes[i], nodes[j])

    if allow_self_loops and (topology == "self_loops" or rng.random() < 0.3):
        loop_count = rng.randint(1, max(1, n // 2))
        for u in rng.sample(nodes, k=min(loop_count, n)):
            _emit_edge(u, u)

    if topology == "parallel" and is_multi and n >= 2:
        # Ensure at least one genuine parallel pair exists.
        u, v = nodes[0], nodes[1]
        for _ in range(rng.randint(2, max_parallel + 1)):
            G.add_edge(u, v)

    return extra


def _iter_edge_dicts(G: nx.Graph) -> list[tuple[Any, Any, dict[str, Any]]]:
    """Return list of ``(u, v, attr_dict)`` for all edges in simple or multi graphs."""
    if G.is_multigraph():
        return [(u, v, d) for u, v, _, d in G.edges(keys=True, data=True)]
    return [(u, v, d) for u, v, d in G.edges(data=True)]


def _group_edge_bundles(
    G: nx.Graph,
) -> tuple[
    list[tuple[Any, Any, list[dict[str, Any]]]], list[tuple[Any, dict[str, Any]]]
]:
    """Split edges of ``G`` into non-loop ``(u, v, [attr_dicts])`` bundles and self-loops."""
    is_dir = G.is_directed()
    bundles: dict[Any, tuple[Any, Any, list[dict[str, Any]]]] = {}
    loops: list[tuple[Any, dict[str, Any]]] = []
    for u, v, d in _iter_edge_dicts(G):
        if u == v:
            loops.append((u, d))
            continue
        key: Any = (u, v) if is_dir else frozenset((u, v))
        if key not in bundles:
            bundles[key] = (u, v, [d])
        else:
            bundles[key][2].append(d)
    return list(bundles.values()), loops


def _assign_shortest_path_weights(
    G: nx.Graph,
    regime: str,
    rng: random.Random,
    *,
    is_dag: bool = False,
    components_hint: list[list[Any]] | None = None,
) -> tuple[str | Callable[..., Any] | None, bool, bool]:
    """Attach weights to ``G`` for shortest-path tests.

    Returns ``(weight_arg, is_callable_hiding, exact_weights)``.
    """
    edges = _iter_edge_dicts(G)

    if regime == "unweighted":
        return None, False, True

    if regime == "all_zero":
        for _, _, d in edges:
            d["weight"] = 0
        return "weight", False, True

    if regime == "missing_subset":
        for _, _, d in edges:
            if rng.random() < 0.55:
                d["weight"] = rng.randint(0, 6)
        return "weight", False, True

    if regime == "nonneg_int":
        for _, _, d in edges:
            d["weight"] = rng.randint(0, 9)
        return "weight", False, True

    if regime == "dyadic_float":
        for _, _, d in edges:
            d["weight"] = rng.randint(0, 16) * 0.25
        return "weight", False, True

    if regime == "nonneg_float":
        for _, _, d in edges:
            d["weight"] = round(rng.uniform(0.0, 10.0), 3)
        return "weight", False, False

    if regime == "neg_acyclic":
        # Directed graphs only: either DAG with negative ints or potential-reweighted
        # cyclic graph (guaranteed free of negative cycles).
        if is_dag:
            for _, _, d in edges:
                d["weight"] = rng.randint(-5, 6)
        else:
            potentials = {u: rng.randint(-6, 6) for u in G.nodes()}
            for u, v, d in edges:
                base = rng.randint(0, 4)
                d["weight"] = base + potentials[u] - potentials[v]
        return "weight", False, True

    if regime == "neg_cycle":
        for _, _, d in edges:
            d["weight"] = rng.randint(-4, 5)
        nodes = list(G.nodes())
        if len(nodes) >= 2 and G.is_directed():
            # Inject an explicit negative cycle on the first 2 or 3 nodes.
            cyc_len = min(len(nodes), rng.choice([2, 3]))
            cyc = nodes[:cyc_len]
            for idx in range(cyc_len):
                u = cyc[idx]
                v = cyc[(idx + 1) % cyc_len]
                w = -2 if idx == 0 else 0
                G.add_edge(u, v, weight=w)
        elif len(nodes) >= 2 and not G.is_directed():
            G.add_edge(nodes[0], nodes[1], weight=-2)
        elif len(nodes) == 1:
            G.add_edge(nodes[0], nodes[0], weight=-1)
        return "weight", False, True

    if regime == "parallel_mixed_nonneg":
        # Multigraph bundles mixing [None, 0, 1..7, +inf, NaN] with >= 1 finite
        # non-negative weight per non-loop bundle, plus 0/+inf/None self-loops.
        bundles, loops = _group_edge_bundles(G)
        if G.is_multigraph():
            for u, v, dlist in bundles:
                while len(dlist) < 2:
                    G.add_edge(u, v)
                    dlist = list(G[u][v].values())
                dlist[0]["weight"] = rng.randint(0, 7)
                extras = [None, 0, rng.randint(1, 7), float("inf"), float("nan")]
                for d in dlist[1:]:
                    d["weight"] = rng.choice(extras)
            if not loops and G.number_of_nodes() >= 1:
                u0 = next(iter(G.nodes()))
                G.add_edge(u0, u0, weight=0)
                G.add_edge(u0, u0, weight=float("inf"))
                G.add_edge(u0, u0, weight=None)
            else:
                for _, d in loops:
                    d["weight"] = rng.choice([0, float("inf"), None])
        else:
            for _, _, d in edges:
                d["weight"] = rng.randint(0, 7)
        return "weight", False, True

    if regime == "parallel_mixed_signed":
        # MultiDiGraph DAG or potential-reweighted cyclic graph mixing
        # [None, -5..5, 0, +inf, NaN] with >= 1 valid finite weight per bundle
        # and non-negative self-loops.
        potentials = {u: rng.randint(-5, 5) for u in G.nodes()}
        bundles, loops = _group_edge_bundles(G)
        for u, v, dlist in bundles:
            if G.is_multigraph() and len(dlist) < 2:
                G.add_edge(u, v)
                dlist = list(G[u][v].values())
            fin_w = (
                rng.randint(-5, 5)
                if is_dag
                else rng.randint(0, 4) + potentials[u] - potentials[v]
            )
            dlist[0]["weight"] = fin_w
            for d in dlist[1:]:
                alt_fin = (
                    rng.randint(-5, 5)
                    if is_dag
                    else rng.randint(0, 5) + potentials[u] - potentials[v]
                )
                d["weight"] = rng.choice([None, alt_fin, float("inf"), float("nan")])
        for _, d in loops:
            d["weight"] = rng.choice([0, rng.randint(1, 5), float("inf"), None])
        return "weight", False, True

    if regime == "disconnected_unreach_neg_cycle":
        # DiGraph/MultiDiGraph on combo_brutal: comp 0 has no negative cycle
        # (potential-reweighted + 0 self-loop), comp 1 has an explicit negative
        # cycle or negative self-loop (-2) mixed with parallel [None, 0, +inf, NaN].
        nodes = list(G.nodes())
        groups = components_hint or (
            [nodes[:2], nodes[2:]] if len(nodes) >= 4 else [nodes]
        )
        comp0 = set(groups[0]) if groups else set()
        comp1 = groups[1] if len(groups) >= 2 else []
        pot0 = {u: rng.randint(-4, 4) for u in comp0}
        bundles, loops = _group_edge_bundles(G)
        for u, v, dlist in bundles:
            if u in comp0 and v in comp0:
                dlist[0]["weight"] = rng.randint(0, 4) + pot0[u] - pot0[v]
                for d in dlist[1:]:
                    alt = rng.randint(0, 5) + pot0[u] - pot0[v]
                    d["weight"] = rng.choice([None, alt, float("inf"), float("nan")])
            else:
                dlist[0]["weight"] = rng.randint(-3, 4)
                for d in dlist[1:]:
                    d["weight"] = rng.choice([None, 0, float("inf"), float("nan")])
        for u, d in loops:
            d["weight"] = 0
        if groups and groups[0]:
            G.add_edge(groups[0][0], groups[0][0], weight=0)
        if len(comp1) >= 2:
            if rng.random() < 0.65:
                G.add_edge(comp1[0], comp1[1], weight=-2)
                G.add_edge(comp1[1], comp1[0], weight=0)
                if G.is_multigraph():
                    G.add_edge(comp1[0], comp1[1], weight=None)
                    G.add_edge(comp1[0], comp1[1], weight=float("nan"))
                    G.add_edge(comp1[0], comp1[1], weight=float("inf"))
            else:
                G.add_edge(comp1[0], comp1[0], weight=-2)
                if G.is_multigraph():
                    G.add_edge(comp1[0], comp1[0], weight=0)
                    G.add_edge(comp1[0], comp1[0], weight=float("inf"))
        elif len(comp1) == 1:
            G.add_edge(comp1[0], comp1[0], weight=-2)
        return "weight", False, True

    if regime == "neg_inf_dag":
        # DiGraph/MultiDiGraph on DAG mixing -inf, finite/zero, and +inf.
        nodes = list(G.nodes())
        if not edges and len(nodes) >= 2:
            G.add_edge(nodes[0], nodes[1])
            edges = _iter_edge_dicts(G)
        has_neg_inf = False
        for _, _, d in edges:
            r = rng.random()
            if r < 0.25:
                d["weight"] = float("-inf")
                has_neg_inf = True
            elif r < 0.45:
                d["weight"] = float("inf")
            elif r < 0.65:
                d["weight"] = 0
            else:
                d["weight"] = rng.randint(-3, 5)
        if not has_neg_inf and edges:
            edges[0][2]["weight"] = float("-inf")
        return "weight", False, True

    if regime == "nan_none_hidden":
        # Simple/all-NaN parallel bundles + {"weight": None} + finite detours.
        bundles, loops = _group_edge_bundles(G)
        is_multi = G.is_multigraph()
        for u, v, dlist in bundles:
            if is_multi and len(dlist) < 2 and rng.random() < 0.5:
                G.add_edge(u, v)
                dlist = list(G[u][v].values())
            r = rng.random()
            if r < 0.25:
                for d in dlist:
                    d["weight"] = rng.choice([float("nan"), None])
                dlist[0]["weight"] = float("nan")
            elif r < 0.45:
                for d in dlist:
                    d["weight"] = None
            elif r < 0.65 and is_multi and len(dlist) >= 2:
                dlist[0]["weight"] = rng.randint(0, 6)
                for d in dlist[1:]:
                    d["weight"] = rng.choice([float("nan"), None, rng.randint(0, 6)])
            else:
                dlist[0]["weight"] = rng.randint(0, 6)
                for d in dlist[1:]:
                    d["weight"] = rng.choice([rng.randint(0, 6), float("nan"), None])
        if bundles:
            has_all_nan = any(
                all(d["weight"] is None or _is_nan_val(d["weight"]) for d in dl)
                and any(_is_nan_val(d["weight"]) for d in dl)
                for _, _, dl in bundles
            )
            if not has_all_nan:
                for d in bundles[0][2]:
                    d["weight"] = float("nan")
            if len(bundles) >= 2:
                has_all_none = any(
                    all(d["weight"] is None for d in dl) for _, _, dl in bundles
                )
                if not has_all_none:
                    for d in bundles[1][2]:
                        d["weight"] = None
            if len(bundles) >= 3:
                has_fin = any(
                    any(
                        d["weight"] is not None and not _is_nan_val(d["weight"])
                        for d in dl
                    )
                    for _, _, dl in bundles
                )
                if not has_fin:
                    bundles[2][2][0]["weight"] = rng.randint(0, 5)
        for _, d in loops:
            d["weight"] = rng.choice([0, rng.randint(1, 5), float("nan"), None])
        return "weight", False, True

    if regime == "callable_num":
        for _, _, d in edges:
            if rng.random() < 0.7:
                d["cost"] = rng.randint(0, 8)
        wf = make_callable_weight(
            G.is_multigraph(),
            is_directed=G.is_directed(),
            allow_none=False,
            attr="cost",
            default=2,
            scale=0.5,
            offset=0.25,
        )
        return wf, False, True

    if regime == "callable_hide":
        for _, _, d in edges:
            if rng.random() < 0.75:
                d["weight"] = rng.randint(0, 7)
            if rng.random() < 0.35:
                d["hidden"] = True
        wf = make_callable_weight(
            G.is_multigraph(),
            is_directed=G.is_directed(),
            allow_none=True,
            attr="weight",
            default=1,
            scale=1.0,
            offset=0.0,
        )
        return wf, True, True

    raise ValueError(f"Unknown shortest-path weight regime: {regime}")


def generate_shortest_path_cases(seed: int, n_cases: int) -> list[GraphCase]:
    """Generate deterministic shortest-path test cases covering all graph/weight regimes."""
    rng = random.Random(seed)
    cases: list[GraphCase] = []

    # Curated edge-case presets so even small runs hit every major dimension.
    curated = [
        ("Graph", "empty", "int", "unweighted", 0),
        ("DiGraph", "singleton", "opaque", "nonneg_int", 1),
        ("MultiDiGraph", "singleton_loop", "mixed", "nonneg_int", 1),
        ("Graph", "disconnected", "str", "all_zero", 6),
        ("MultiGraph", "parallel", "opaque", "missing_subset", 5),
        ("DiGraph", "dag", "mixed", "neg_acyclic", 6),
        ("DiGraph", "disconnected", "int", "neg_cycle", 5),
        ("MultiDiGraph", "parallel", "str", "callable_num", 5),
        ("DiGraph", "sparse_er", "opaque", "callable_hide", 6),
        ("Graph", "dense_er", "int", "nonneg_float", 6),
        ("MultiGraph", "combo_brutal", "opaque", "parallel_mixed_nonneg", 6),
        ("MultiDiGraph", "combo_brutal", "mixed", "parallel_mixed_signed", 6),
        ("MultiDiGraph", "combo_brutal", "str", "disconnected_unreach_neg_cycle", 6),
        ("MultiDiGraph", "dag", "int", "neg_inf_dag", 5),
        ("DiGraph", "combo_brutal", "int", "nan_none_hidden", 6),
        ("MultiGraph", "combo_brutal", "opaque", "nan_none_hidden", 6),
    ]

    all_gtypes = ("Graph", "DiGraph", "MultiGraph", "MultiDiGraph")
    all_topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "disconnected",
        "sparse_er",
        "dense_er",
        "dag",
        "bipartite",
        "self_loops",
        "parallel",
        "combo_brutal",
        "combo_brutal",
    )
    all_regimes = (
        "unweighted",
        "missing_subset",
        "all_zero",
        "nonneg_int",
        "dyadic_float",
        "nonneg_float",
        "neg_acyclic",
        "neg_cycle",
        "parallel_mixed_nonneg",
        "parallel_mixed_signed",
        "disconnected_unreach_neg_cycle",
        "neg_inf_dag",
        "nan_none_hidden",
        "callable_num",
        "callable_hide",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n = curated[idx]
        else:
            gtype = rng.choice(all_gtypes)
            topo = rng.choice(all_topos)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(all_regimes)

            # Enforce valid combinations.
            if regime == "parallel_mixed_nonneg":
                gtype = rng.choice(("MultiGraph", "MultiDiGraph"))
                if topo in ("empty", "singleton", "singleton_loop"):
                    topo = "combo_brutal"
            elif regime == "parallel_mixed_signed":
                gtype = "MultiDiGraph"
                if topo in ("empty", "singleton", "singleton_loop"):
                    topo = rng.choice(("dag", "combo_brutal", "parallel"))
            elif regime == "disconnected_unreach_neg_cycle":
                gtype = rng.choice(("DiGraph", "MultiDiGraph"))
                topo = "combo_brutal"
            elif regime == "neg_inf_dag":
                gtype = rng.choice(("DiGraph", "MultiDiGraph"))
                topo = "dag"
            elif regime == "nan_none_hidden":
                if topo in ("empty", "singleton", "singleton_loop"):
                    topo = "combo_brutal"
            elif topo == "dag" and gtype in ("Graph", "MultiGraph"):
                gtype = "DiGraph" if gtype == "Graph" else "MultiDiGraph"
            if regime == "neg_acyclic" and gtype in ("Graph", "MultiGraph"):
                # Undirected negative edges are always negative 2-cycles.
                regime = "neg_cycle" if rng.random() < 0.4 else "nonneg_int"

            if topo == "empty":
                n = 0
            elif topo in ("singleton", "singleton_loop"):
                n = 1
            elif topo == "combo_brutal":
                n = rng.randint(5, 6) if regime == "all_zero" else rng.randint(5, 9)
            elif regime == "all_zero":
                n = rng.randint(2, 6)
            else:
                n = rng.randint(2, 9)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _add_edges_topology(G, nodes, topo, rng)
        w_arg, is_hide, exact = _assign_shortest_path_weights(
            G,
            regime,
            rng,
            is_dag=extra.get("is_dag", False),
            components_hint=extra.get("components_hint"),
        )
        cases.append(
            GraphCase(
                suite="shortest_paths",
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


def generate_max_flow_cases(seed: int, n_cases: int) -> list[GraphCase]:
    """Generate deterministic max-flow / min-cut test cases."""
    rng = random.Random(seed + 10_000)
    cases: list[GraphCase] = []

    curated = [
        ("DiGraph", "empty", "int", "int_cap", 0),
        ("Graph", "singleton_loop", "opaque", "int_cap", 1),
        ("DiGraph", "disconnected", "str", "int_cap", 6),
        ("DiGraph", "self_loops", "mixed", "zero_and_int", 6),
        ("Graph", "dense_er", "int", "int_cap", 6),
        ("DiGraph", "sparse_er", "opaque", "float_cap", 7),
        ("DiGraph", "dense_er", "int", "missing_subset", 5),
        ("Graph", "sparse_er", "str", "missing_subset", 6),
        ("DiGraph", "dense_er", "mixed", "callable_hide", 6),
        ("MultiDiGraph", "parallel", "int", "int_cap", 4),
        ("MultiGraph", "combo_brutal", "opaque", "int_cap", 6),
        ("DiGraph", "combo_brutal", "mixed", "neg_zero_inf_cap", 6),
        ("Graph", "combo_brutal", "str", "neg_zero_inf_cap", 6),
        ("DiGraph", "sparse_er", "int", "narrow_float_cap", 6),
    ]

    regimes = (
        "int_cap",
        "zero_and_int",
        "float_cap",
        "narrow_float_cap",
        "neg_zero_inf_cap",
        "missing_subset",
        "callable_num",
        "callable_hide",
    )
    topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "disconnected",
        "sparse_er",
        "dense_er",
        "dag",
        "bipartite",
        "self_loops",
        "combo_brutal",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n = curated[idx]
        else:
            if rng.random() < 0.10:
                gtype = rng.choice(("MultiGraph", "MultiDiGraph"))
                topo = rng.choice(("parallel", "combo_brutal"))
                n = rng.randint(5, 8) if topo == "combo_brutal" else rng.randint(2, 5)
            else:
                gtype = rng.choice(("Graph", "DiGraph"))
                topo = rng.choice(topos)
                if topo == "dag":
                    gtype = "DiGraph"
                if topo == "empty":
                    n = 0
                elif topo in ("singleton", "singleton_loop"):
                    n = 1
                elif topo == "combo_brutal":
                    n = rng.randint(5, 9)
                else:
                    n = rng.randint(2, 9)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(regimes)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _add_edges_topology(G, nodes, topo, rng)
        edges = _iter_edge_dicts(G)

        cap_arg: str | Callable[..., Any] | None = "capacity"
        is_hide = False
        exact = True
        scipy_eligible = not G.is_multigraph()

        if regime == "int_cap":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 20)
        elif regime == "zero_and_int":
            for _, _, d in edges:
                d["capacity"] = 0 if rng.random() < 0.35 else rng.randint(1, 15)
        elif regime == "float_cap":
            exact = False
            scipy_eligible = False
            for _, _, d in edges:
                d["capacity"] = round(rng.uniform(0.0, 12.0), 3)
        elif regime == "narrow_float_cap":
            exact = False
            scipy_eligible = False
            extra["float_tol"] = 1e-5
            for _, _, d in edges:
                val = 0.0 if rng.random() < 0.2 else round(rng.uniform(0.1, 12.0), 3)
                d["capacity"] = np.float32(val)
        elif regime == "neg_zero_inf_cap":
            scipy_eligible = False
            if n >= 1 and not G.has_edge(nodes[0], nodes[0]):
                G.add_edge(nodes[0], nodes[0])
                edges = _iter_edge_dicts(G)
            pool: list[Any] = [-5, 0, float("inf"), None, float("nan")]
            for _, _, d in edges:
                if rng.random() < 0.55:
                    d["capacity"] = rng.choice(pool)
                else:
                    d["capacity"] = rng.randint(1, 12)
        elif regime == "missing_subset":
            # Missing capacity means infinite capacity in NetworkX!
            scipy_eligible = False
            for _, _, d in edges:
                if rng.random() < 0.65:
                    d["capacity"] = rng.randint(0, 10)
        elif regime == "callable_num":
            for _, _, d in edges:
                if rng.random() < 0.75:
                    d["cap_val"] = rng.randint(0, 10)
            cap_arg = make_callable_weight(
                G.is_multigraph(),
                is_directed=G.is_directed(),
                allow_none=False,
                attr="cap_val",
                default=3,
                scale=2.0,
                offset=0.0,
            )
            # Callable produces integer-valued floats; keep SciPy check via int cast.
            scipy_eligible = not G.is_multigraph()
        elif regime == "callable_hide":
            is_hide = True
            for _, _, d in edges:
                d["capacity"] = rng.randint(0, 12)
                if rng.random() < 0.35:
                    d["hidden"] = True
            cap_arg = make_callable_weight(
                G.is_multigraph(),
                is_directed=G.is_directed(),
                allow_none=True,
                attr="capacity",
                default=4,
                scale=1.0,
                offset=0.0,
            )
            scipy_eligible = not G.is_multigraph()

        pairs: list[tuple[Any, Any]] = []
        if n >= 2:
            all_pairs = [(nodes[0], nodes[-1])]
            if n >= 3:
                all_pairs.append((nodes[1], nodes[-2]))
            if G.is_directed() and n >= 2:
                all_pairs.append((nodes[-1], nodes[0]))
            # Deduplicate preserving order.
            seen: set[tuple[Any, Any]] = set()
            for s, t in all_pairs:
                if s != t and (s, t) not in seen:
                    seen.add((s, t))
                    pairs.append((s, t))

        extra["pairs"] = pairs
        extra["self_pair"] = nodes[0] if n >= 1 else None
        extra["scipy_eligible"] = scipy_eligible
        extra["expect_multigraph_error"] = G.is_multigraph()

        cases.append(
            GraphCase(
                suite="max_flow",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg=cap_arg,
                weight_is_callable_hiding=is_hide,
                exact_weights=exact,
                extra=extra,
            )
        )
    return cases


def generate_mst_cases(seed: int, n_cases: int) -> list[GraphCase]:
    """Generate deterministic MST / MaxST test cases."""
    rng = random.Random(seed + 20_000)
    cases: list[GraphCase] = []

    curated = [
        ("Graph", "empty", "int", "unweighted", 0),
        ("Graph", "singleton_loop", "opaque", "nonneg_int", 1),
        ("Graph", "disconnected", "str", "missing_subset", 7),
        ("Graph", "dense_er", "mixed", "all_zero", 6),
        ("Graph", "dense_er", "int", "distinct_float", 7),
        ("Graph", "sparse_er", "opaque", "neg_and_pos_int", 7),
        ("MultiGraph", "parallel", "mixed", "neg_and_pos_int", 6),
        ("MultiGraph", "self_loops", "str", "missing_subset", 6),
        ("Graph", "bipartite", "opaque", "distinct_int", 7),
        ("DiGraph", "sparse_er", "int", "nonneg_int", 4),
        ("MultiGraph", "combo_brutal", "opaque", "parallel_inf_and_neg", 6),
        ("Graph", "combo_brutal", "mixed", "nan_mixed", 6),
        ("MultiGraph", "combo_brutal", "str", "nan_mixed", 6),
        ("Graph", "sparse_er", "int", "none_weight_error", 5),
    ]

    regimes = (
        "unweighted",
        "missing_subset",
        "all_zero",
        "nonneg_int",
        "neg_and_pos_int",
        "equal_tied",
        "distinct_int",
        "distinct_float",
        "parallel_inf_and_neg",
        "nan_mixed",
        "none_weight_error",
    )
    topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "disconnected",
        "sparse_er",
        "dense_er",
        "bipartite",
        "self_loops",
        "parallel",
        "combo_brutal",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n = curated[idx]
        else:
            if rng.random() < 0.04:
                gtype = rng.choice(("DiGraph", "MultiDiGraph"))
                topo = "sparse_er"
                n = rng.randint(2, 5)
                regime = rng.choice(regimes[:8])
            else:
                gtype = rng.choice(("Graph", "MultiGraph"))
                topo = rng.choice(topos)
                regime = rng.choice(regimes)
                if regime in ("nan_mixed", "none_weight_error") and topo in (
                    "empty",
                    "singleton",
                    "singleton_loop",
                ):
                    topo = "combo_brutal"
                if topo == "empty":
                    n = 0
                elif topo in ("singleton", "singleton_loop"):
                    n = 1
                elif topo == "combo_brutal":
                    n = rng.randint(5, 9)
                else:
                    n = rng.randint(2, 9)
            nkind = rng.choice(NODE_KINDS)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _add_edges_topology(G, nodes, topo, rng)
        edges = _iter_edge_dicts(G)

        exact = True
        boruvka_eligible = not G.is_multigraph() and not G.is_directed()

        if regime == "unweighted":
            # No weight attribute on any edge (defaults to 1).
            pass
        elif regime == "missing_subset":
            for _, _, d in edges:
                if rng.random() < 0.55:
                    d["weight"] = rng.randint(-4, 6)
        elif regime == "all_zero":
            for _, _, d in edges:
                d["weight"] = 0
        elif regime == "nonneg_int":
            for _, _, d in edges:
                d["weight"] = rng.randint(0, 8)
        elif regime == "neg_and_pos_int":
            for _, _, d in edges:
                d["weight"] = rng.randint(-6, 6)
        elif regime == "equal_tied":
            val = rng.choice([-3, 0, 1, 5])
            for _, _, d in edges:
                d["weight"] = val
        elif regime == "distinct_int":
            pool = list(range(-len(edges) - 2, len(edges) + 3))
            rng.shuffle(pool)
            for (_, _, d), w_int in zip(edges, pool[: len(edges)], strict=True):
                d["weight"] = w_int
        elif regime == "distinct_float":
            exact = False
            # Construct strictly distinct float weights.
            vals = [round(-5.0 + 0.371 * i, 4) for i in range(len(edges))]
            rng.shuffle(vals)
            for (_, _, d), w_flt in zip(edges, vals, strict=True):
                d["weight"] = w_flt
        elif regime == "parallel_inf_and_neg":
            if n >= 1 and not any(u == v for u, v, _ in edges):
                G.add_edge(nodes[0], nodes[0])
                edges = _iter_edge_dicts(G)
            nonloop_pool: list[Any] = [float("-inf"), -3, 0, 5, float("inf")]
            loop_pool: list[Any] = [float("-inf"), float("nan"), None]
            for u, v, d in edges:
                if u == v:
                    d["weight"] = rng.choice(loop_pool)
                elif rng.random() < 0.8:
                    d["weight"] = rng.choice(nonloop_pool)
        elif regime == "nan_mixed":
            nonloops = [(u, v, d) for u, v, d in edges if u != v]
            if not nonloops and n >= 2:
                G.add_edge(nodes[0], nodes[1])
                edges = _iter_edge_dicts(G)
                nonloops = [(u, v, d) for u, v, d in edges if u != v]
            has_nan = False
            for u, v, d in edges:
                if u == v:
                    d["weight"] = rng.choice([0, float("nan"), None])
                elif rng.random() < 0.3:
                    d["weight"] = float("nan")
                    has_nan = True
                else:
                    d["weight"] = rng.randint(-4, 6)
            if not has_nan and nonloops:
                nonloops[0][2]["weight"] = float("nan")
                has_nan = True
            extra["has_nan_nonloop"] = has_nan
        elif regime == "none_weight_error":
            nonloops = [(u, v, d) for u, v, d in edges if u != v]
            if not nonloops and n >= 2:
                G.add_edge(nodes[0], nodes[1])
                edges = _iter_edge_dicts(G)
                nonloops = [(u, v, d) for u, v, d in edges if u != v]
            for _, _, d in edges:
                d["weight"] = rng.randint(-3, 5)
            if nonloops:
                nonloops[0][2]["weight"] = None
                extra["expect_none_type_error"] = True

        extra["boruvka_eligible"] = boruvka_eligible
        extra["expect_directed_error"] = G.is_directed()

        cases.append(
            GraphCase(
                suite="mst",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg="weight",
                exact_weights=exact,
                extra=extra,
            )
        )
    return cases


def generate_matching_cases(seed: int, n_cases: int) -> list[GraphCase]:
    """Generate deterministic general and bipartite matching test cases."""
    rng = random.Random(seed + 30_000)
    cases: list[GraphCase] = []

    curated = [
        ("general", "empty", "int", "unweighted", 0),
        ("general", "singleton_loop", "opaque", "nonneg_int", 1),
        ("general", "self_loops", "mixed", "neg_and_pos_int", 6),
        ("general", "disconnected", "str", "missing_subset", 7),
        ("general", "dense_er", "int", "float_wt", 7),
        ("bipartite", "bipartite", "opaque", "neg_and_pos_int", 7),
        ("bipartite", "bipartite", "mixed", "nonneg_int", 6),
        ("bipartite", "bipartite", "str", "all_zero", 6),
        ("bipartite", "bipartite", "int", "missing_subset", 6),
        ("bipartite", "bipartite", "opaque", "float_wt", 6),
        ("general_multi", "combo_brutal", "opaque", "neg_and_pos_int", 6),
        ("bipartite_multi", "bipartite", "mixed", "neg_and_pos_int", 6),
        ("bipartite_multi_loop", "bipartite", "str", "nonneg_int", 5),
        ("general", "combo_brutal", "int", "inf_and_neg_int", 6),
    ]

    finite_regimes = (
        "unweighted",
        "missing_subset",
        "all_zero",
        "nonneg_int",
        "neg_and_pos_int",
        "float_wt",
    )
    general_regimes = (*finite_regimes, "inf_and_neg_int", "nan_and_int")
    bip_multi_regimes = (*finite_regimes, "nan_and_int")
    gen_topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "disconnected",
        "sparse_er",
        "dense_er",
        "self_loops",
        "combo_brutal",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            kind, topo, nkind, regime, n = curated[idx]
        else:
            r_kind = rng.random()
            if r_kind < 0.40:
                kind = "general"
            elif r_kind < 0.75:
                kind = "bipartite"
            elif r_kind < 0.83:
                kind = "general_multi"
            elif r_kind < 0.95:
                kind = "bipartite_multi"
            else:
                kind = "bipartite_multi_loop"

            nkind = rng.choice(NODE_KINDS)
            if kind == "general":
                regime = rng.choice(general_regimes)
                topo = rng.choice(gen_topos)
                if topo == "empty":
                    n = 0
                elif topo in ("singleton", "singleton_loop"):
                    n = 1
                elif topo == "combo_brutal":
                    n = rng.randint(5, 8)
                else:
                    n = rng.randint(2, 8)
            elif kind == "general_multi":
                regime = rng.choice(finite_regimes)
                topo = rng.choice(("parallel", "combo_brutal", "self_loops"))
                n = rng.randint(5, 8) if topo == "combo_brutal" else rng.randint(2, 7)
            elif kind == "bipartite":
                regime = rng.choice(finite_regimes)
                topo = "bipartite"
                n = rng.randint(2, 8)
            elif kind == "bipartite_multi":
                regime = rng.choice(bip_multi_regimes)
                topo = "bipartite"
                n = rng.randint(2, 8)
            else:
                regime = rng.choice(finite_regimes)
                topo = "bipartite"
                n = rng.randint(2, 7)

        is_multi = kind in ("general_multi", "bipartite_multi", "bipartite_multi_loop")
        gtype = "MultiGraph" if is_multi else "Graph"
        G: nx.Graph = nx.MultiGraph() if is_multi else nx.Graph()
        nodes = make_nodes(n, nkind)

        if kind in ("bipartite", "bipartite_multi", "bipartite_multi_loop"):
            G.add_nodes_from(nodes)
            left_n = rng.randint(1, max(1, n - 1)) if n >= 2 else n
            left = nodes[:left_n]
            right = nodes[left_n:]
            ensure_full = idx in (5, 7, 8, 9, 11) or (
                idx >= len(curated) and rng.random() < 0.65
            )
            if is_multi and n >= 4 and len(left) >= 2 and len(right) >= 2:
                # Build disconnected bipartite components with parallel bundles.
                l_split = len(left) // 2
                r_split = len(right) // 2
                blocks = [
                    (left[:l_split], right[:r_split]),
                    (left[l_split:], right[r_split:]),
                ]
                p = rng.uniform(0.4, 0.85) if ensure_full else rng.uniform(0.2, 0.5)
                for b_left, b_right in blocks:
                    for u in b_left:
                        for v in b_right:
                            if rng.random() < p:
                                for _ in range(rng.randint(1, 3)):
                                    G.add_edge(u, v)
                    if ensure_full and b_left and b_right:
                        for i in range(min(len(b_left), len(b_right))):
                            for _ in range(rng.randint(2, 3)):
                                G.add_edge(b_left[i], b_right[i])
            else:
                p = rng.uniform(0.35, 0.85) if ensure_full else rng.uniform(0.15, 0.45)
                for u in left:
                    for v in right:
                        if rng.random() < p:
                            reps = rng.randint(1, 3) if is_multi else 1
                            for _ in range(reps):
                                G.add_edge(u, v)
                if ensure_full and left and right:
                    k = min(len(left), len(right))
                    for i in range(k):
                        reps = rng.randint(2, 3) if is_multi else 1
                        for _ in range(reps):
                            G.add_edge(left[i], right[i])
            extra: dict[str, Any] = {
                "kind": "bipartite",
                "top_nodes": set(left),
                "expect_multigraph_error": is_multi,
            }
            if kind == "bipartite_multi_loop" and n >= 1:
                G.add_edge(nodes[0], nodes[0])
                extra["expect_bipartite_error"] = True
        else:
            extra = _add_edges_topology(G, nodes, topo, rng)
            extra["kind"] = "general"
            extra["expect_multigraph_error"] = is_multi

        edges = _iter_edge_dicts(G)
        exact = True
        weight_arg: str | None = "weight"

        if regime == "unweighted":
            weight_arg = "weight"  # missing attr defaults to 1
        elif regime == "missing_subset":
            for _, _, d in edges:
                if rng.random() < 0.55:
                    d["weight"] = rng.randint(-4, 7)
        elif regime == "all_zero":
            for _, _, d in edges:
                d["weight"] = 0
        elif regime == "nonneg_int":
            for _, _, d in edges:
                d["weight"] = rng.randint(0, 10)
        elif regime == "neg_and_pos_int":
            for _, _, d in edges:
                d["weight"] = rng.randint(-6, 6)
        elif regime == "float_wt":
            exact = False
            for _, _, d in edges:
                d["weight"] = round(rng.uniform(-5.0, 8.0), 3)
        elif regime == "inf_and_neg_int":
            has_inf = False
            for u, v, d in edges:
                r = rng.random()
                if r < 0.18:
                    d["weight"] = float("inf")
                    if u != v:
                        has_inf = True
                elif r < 0.36:
                    d["weight"] = float("-inf")
                    if u != v:
                        has_inf = True
                else:
                    d["weight"] = rng.randint(-5, 6)
            nonloops = [d for u, v, d in edges if u != v]
            if not has_inf and nonloops:
                nonloops[0]["weight"] = rng.choice([float("inf"), float("-inf")])
        elif regime == "nan_and_int":
            for _, _, d in edges:
                d["weight"] = rng.randint(-5, 6)
            if kind == "bipartite_multi":
                nonloops = [d for u, v, d in edges if u != v]
                if not nonloops and len(nodes) >= 2:
                    u0 = next(iter(extra["top_nodes"]))
                    v0 = next(v for v in nodes if v not in extra["top_nodes"])
                    G.add_edge(u0, v0, weight=float("nan"))
                    extra["expect_mwfm_nan_error"] = True
                elif nonloops:
                    nonloops[0]["weight"] = float("nan")
                    extra["expect_mwfm_nan_error"] = True
            elif n >= 1:
                # Place NaN on self-loops for general simple Graph so NaN-loop
                # ignoring is exercised cleanly on current HEAD (avoids MAT-1).
                G.add_edge(nodes[0], nodes[0], weight=float("nan"))

        cases.append(
            GraphCase(
                suite="matching",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg=weight_arg,
                exact_weights=exact,
                extra=extra,
            )
        )
    return cases


def generate_components_topo_cases(seed: int, n_cases: int) -> list[GraphCase]:
    """Generate deterministic connected-components and topological-sort test cases."""
    rng = random.Random(seed + 40_000)
    cases: list[GraphCase] = []

    curated = [
        ("DiGraph", "empty", "int", 0, False),
        ("Graph", "empty", "str", 0, False),
        ("DiGraph", "singleton", "opaque", 1, False),
        ("DiGraph", "singleton_loop", "mixed", 1, False),
        ("Graph", "disconnected", "opaque", 7, False),
        ("MultiGraph", "parallel", "mixed", 6, False),
        ("DiGraph", "dag", "int", 5, False),
        ("MultiDiGraph", "dag", "str", 5, False),
        ("DiGraph", "disconnected", "opaque", 7, False),
        ("MultiDiGraph", "dag", "mixed", 5, False),
        ("Graph", "combo_brutal", "opaque", 6, False),
        ("MultiGraph", "combo_brutal", "mixed", 6, False),
        ("DiGraph", "combo_brutal", "str", 6, False),
        ("MultiDiGraph", "dag", "mixed", 6, True),
    ]

    all_gtypes = ("Graph", "DiGraph", "MultiGraph", "MultiDiGraph")
    topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "disconnected",
        "sparse_er",
        "dense_er",
        "dag",
        "bipartite",
        "self_loops",
        "parallel",
        "combo_brutal",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, n, dag_weighted = curated[idx]
        else:
            gtype = rng.choice(all_gtypes)
            topo = rng.choice(topos)
            nkind = rng.choice(NODE_KINDS)
            if topo == "dag" and gtype in ("Graph", "MultiGraph"):
                gtype = "DiGraph" if gtype == "Graph" else "MultiDiGraph"
            if topo == "empty":
                n = 0
            elif topo in ("singleton", "singleton_loop"):
                n = 1
            elif topo == "dag":
                n = rng.randint(2, 6)
            elif topo == "combo_brutal":
                n = rng.randint(5, 9)
            else:
                n = rng.randint(2, 9)
            dag_weighted = topo == "dag" and rng.random() < 0.55

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _add_edges_topology(G, nodes, topo, rng)
        weight_regime = "unweighted"
        weight_arg: str | None = None
        if dag_weighted and topo == "dag":
            extra["dag_weighted"] = True
            weight_regime = "dag_mixed"
            weight_arg = "weight"
            pool: list[Any] = [None, float("nan"), -4, 0, 5]
            for _, _, d in _iter_edge_dicts(G):
                r = rng.random()
                if r < 0.15:
                    continue  # leave missing to test default_weight
                if r < 0.70:
                    d["weight"] = rng.choice(pool)
                else:
                    d["weight"] = rng.randint(-4, 6)
        cases.append(
            GraphCase(
                suite="components_topo",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=weight_regime,
                weight_arg=weight_arg,
                extra=extra,
            )
        )
    return cases


def _assign_feasible_mcf_demands(
    G: nx.Graph,
    rng: random.Random,
    *,
    cap_key: str = "capacity",
    demand_key: str = "demand",
) -> None:
    """Derive guaranteed-feasible integer node demands from a random flow on ``G``."""
    demands: dict[Any, int] = {u: 0 for u in G.nodes()}
    for u, v, d in _iter_edge_dicts(G):
        if u == v:
            continue
        cap = d.get(cap_key, float("inf"))
        if cap is None or _is_nan_val(cap) or cap <= 0:
            continue
        hi = 6 if cap == float("inf") else min(int(cap), 8)
        f = rng.randint(0, hi) if rng.random() < 0.65 else 0
        demands[u] -= f
        demands[v] += f
    for u, val in demands.items():
        G.nodes[u][demand_key] = val


def generate_min_cost_flow_cases(seed: int, n_cases: int) -> list[GraphCase]:
    """Generate deterministic min-cost-flow test cases across DiGraph/MultiDiGraph."""
    rng = random.Random(seed + 50_000)
    cases: list[GraphCase] = []

    curated = [
        ("DiGraph", "empty", "int", "int_pos_cost", 0),
        ("Graph", "sparse_er", "int", "int_pos_cost", 4),
        ("MultiGraph", "parallel", "opaque", "int_pos_cost", 4),
        ("DiGraph", "singleton", "opaque", "int_pos_cost", 1),
        ("MultiDiGraph", "singleton_loop", "mixed", "neg_self_loop_finite", 1),
        ("DiGraph", "singleton_loop", "str", "neg_self_loop_inf_unbounded", 1),
        ("DiGraph", "combo_brutal", "opaque", "int_pos_cost", 6),
        ("MultiDiGraph", "combo_brutal", "mixed", "neg_and_zero_cost", 6),
        ("MultiDiGraph", "disconnected_unbalanced", "str", "zero_and_inf_cap", 6),
        ("DiGraph", "dense_er", "int", "neg_cycle_inf_unbounded", 5),
        ("MultiDiGraph", "parallel", "opaque", "neg_cap_infeasible", 5),
        ("MultiDiGraph", "combo_brutal", "int", "numpy_int_types", 6),
        ("DiGraph", "combo_brutal", "int", "nan_inf_error", 6),
        ("MultiDiGraph", "parallel", "opaque", "nan_inf_error", 5),
        ("MultiDiGraph", "combo_brutal", "str", "nan_inf_error", 6),
        ("DiGraph", "sparse_er", "mixed", "nan_inf_error", 5),
        ("DiGraph", "combo_brutal", "opaque", "nan_inf_error", 5),
    ]

    topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "disconnected_balanced",
        "disconnected_unbalanced",
        "sparse_er",
        "dense_er",
        "self_loops",
        "parallel",
        "combo_brutal",
    )
    regimes = (
        "int_pos_cost",
        "neg_and_zero_cost",
        "zero_and_inf_cap",
        "neg_self_loop_finite",
        "neg_self_loop_inf_unbounded",
        "neg_cycle_inf_unbounded",
        "neg_cap_infeasible",
        "unbalanced_demand",
        "nan_inf_error",
        "numpy_int_types",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n = curated[idx]
        else:
            r_gt = rng.random()
            if r_gt < 0.46:
                gtype = "DiGraph"
            elif r_gt < 0.92:
                gtype = "MultiDiGraph"
            elif r_gt < 0.96:
                gtype = "Graph"
            else:
                gtype = "MultiGraph"

            nkind = rng.choice(NODE_KINDS)
            topo = rng.choice(topos)
            regime = rng.choice(regimes)

            if gtype in ("Graph", "MultiGraph"):
                topo = rng.choice(("sparse_er", "parallel", "combo_brutal"))
                regime = "int_pos_cost"
                n = rng.randint(5, 7) if topo == "combo_brutal" else rng.randint(2, 5)
            else:
                if regime in (
                    "neg_cycle_inf_unbounded",
                    "neg_cap_infeasible",
                    "nan_inf_error",
                ) and topo in ("empty", "singleton"):
                    topo = rng.choice(("sparse_er", "combo_brutal", "parallel"))
                elif (
                    regime
                    in (
                        "neg_self_loop_finite",
                        "neg_self_loop_inf_unbounded",
                        "unbalanced_demand",
                    )
                    and topo == "empty"
                ):
                    topo = rng.choice(("singleton_loop", "sparse_er", "combo_brutal"))

                if topo == "empty":
                    n = 0
                elif topo in ("singleton", "singleton_loop"):
                    n = 1
                elif topo in (
                    "combo_brutal",
                    "disconnected_balanced",
                    "disconnected_unbalanced",
                ):
                    n = rng.randint(5, 7)
                else:
                    n = rng.randint(2, 7)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        base_topo = (
            "combo_brutal"
            if topo in ("disconnected_balanced", "disconnected_unbalanced")
            else topo
        )
        extra = _add_edges_topology(G, nodes, base_topo, rng)
        edges = _iter_edge_dicts(G)

        if regime == "int_pos_cost":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 10)
                d["weight"] = rng.randint(1, 8)
        elif regime == "neg_and_zero_cost":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 10)
                d["weight"] = rng.randint(-5, 5)
        elif regime == "zero_and_inf_cap":
            for _, _, d in edges:
                r = rng.random()
                if r < 0.25:
                    d["capacity"] = 0
                elif r < 0.55:
                    if rng.random() < 0.5:
                        d["capacity"] = float("inf")
                    # else omit capacity (defaults to inf)
                else:
                    d["capacity"] = rng.randint(1, 8)
                d["weight"] = rng.randint(0, 6)
        elif regime == "neg_self_loop_finite":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 8)
                d["weight"] = rng.randint(-4, 5)
            if n >= 1:
                G.add_edge(
                    nodes[0],
                    nodes[0],
                    capacity=rng.randint(1, 8),
                    weight=-rng.randint(1, 5),
                )
        elif regime == "neg_self_loop_inf_unbounded":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 8)
                d["weight"] = rng.randint(0, 5)
            if n >= 1:
                if rng.random() < 0.5:
                    G.add_edge(
                        nodes[0],
                        nodes[0],
                        capacity=float("inf"),
                        weight=-rng.randint(1, 4),
                    )
                else:
                    G.add_edge(nodes[0], nodes[0], weight=-rng.randint(1, 4))
        elif regime == "neg_cycle_inf_unbounded":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 8)
                d["weight"] = rng.randint(0, 5)
            if n >= 2:
                cyc_len = min(n, rng.choice([2, 3]))
                cyc = nodes[:cyc_len]
                for i in range(cyc_len):
                    u = cyc[i]
                    v = cyc[(i + 1) % cyc_len]
                    w = -2 if i == 0 else 0
                    if rng.random() < 0.5:
                        G.add_edge(u, v, capacity=float("inf"), weight=w)
                    else:
                        G.add_edge(u, v, weight=w)
        elif regime == "neg_cap_infeasible":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 8)
                d["weight"] = rng.randint(-3, 5)
            if not edges and n >= 2:
                G.add_edge(nodes[0], nodes[1], capacity=-2, weight=1)
            elif edges:
                edges[0][2]["capacity"] = -rng.randint(1, 4)
        elif regime == "unbalanced_demand":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 8)
                d["weight"] = rng.randint(-3, 5)
        elif regime == "nan_inf_error":
            for _, _, d in edges:
                d["capacity"] = rng.randint(1, 8)
                d["weight"] = rng.randint(-2, 5)
            nonloops = [(u, v, d) for u, v, d in edges if u != v]
            if not nonloops and n >= 2:
                G.add_edge(nodes[0], nodes[1], capacity=3, weight=1)
                edges = _iter_edge_dicts(G)
                nonloops = [(u, v, d) for u, v, d in edges if u != v]
            curated_err_kinds = {
                12: "zero_cap_nan_wt",
                13: "zero_cap_nan_wt",
                14: "none_wt",
                15: "none_cap",
                16: "none_demand",
            }
            err_kind = curated_err_kinds.get(
                idx,
                rng.choice(
                    (
                        "nan_demand",
                        "none_demand",
                        "nan_cap",
                        "none_cap",
                        "nan_wt",
                        "zero_cap_nan_wt",
                        "none_wt",
                        "pos_inf_wt",
                    )
                ),
            )
            extra["nan_inf_kind"] = err_kind
            if err_kind == "nan_demand" and n >= 1:
                G.nodes[nodes[0]]["demand"] = float("nan")
            elif err_kind == "none_demand" and n >= 1:
                G.nodes[nodes[0]]["demand"] = None
            elif nonloops or edges:
                target_d = nonloops[0][2] if nonloops else edges[0][2]
                if err_kind == "nan_cap":
                    target_d["capacity"] = float("nan")
                elif err_kind == "none_cap":
                    target_d["capacity"] = None
                elif err_kind == "nan_wt":
                    target_d["capacity"] = rng.randint(1, 6)
                    target_d["weight"] = float("nan")
                elif err_kind == "zero_cap_nan_wt":
                    target_d["capacity"] = 0
                    target_d["weight"] = float("nan")
                elif err_kind == "none_wt":
                    target_d["capacity"] = rng.choice([0, rng.randint(1, 6)])
                    target_d["weight"] = None
                else:
                    target_d["capacity"] = rng.choice([0, rng.randint(1, 6)])
                    target_d["weight"] = float("inf")
        elif regime == "numpy_int_types":
            for _, _, d in edges:
                cap_cls = rng.choice((np.uint8, np.int32, np.int64))
                wt_cls = rng.choice((np.int32, np.int64))
                d["capacity"] = cap_cls(rng.randint(1, 10))
                d["weight"] = wt_cls(rng.randint(-4, 6))

        # Assign node demands according to topology & regime.
        if n >= 1 and regime != "nan_inf_error":
            if regime == "unbalanced_demand":
                for u in nodes:
                    G.nodes[u]["demand"] = rng.randint(-3, 3)
                if sum(G.nodes[u]["demand"] for u in nodes) == 0:
                    G.nodes[nodes[0]]["demand"] += 1
            elif topo == "disconnected_unbalanced":
                _assign_feasible_mcf_demands(G, rng)
                groups = extra.get("components_hint", [])
                if len(groups) >= 2:
                    delta = rng.randint(1, 5)
                    G.nodes[groups[0][0]]["demand"] += delta
                    G.nodes[groups[1][0]]["demand"] -= delta
            elif (
                topo == "disconnected_balanced"
                or regime in ("neg_self_loop_inf_unbounded", "neg_cycle_inf_unbounded")
                or rng.random() < 0.70
            ):
                _assign_feasible_mcf_demands(G, rng)
            else:
                # Random zero-sum demands (mix of feasible and capacity-infeasible).
                vals = [rng.randint(-5, 5) for _ in range(n - 1)]
                vals.append(-sum(vals))
                for u, dv in zip(nodes, vals, strict=True):
                    G.nodes[u]["demand"] = dv

            if regime == "numpy_int_types":
                for u in nodes:
                    d_cls = rng.choice((np.int32, np.int64))
                    G.nodes[u]["demand"] = d_cls(G.nodes[u].get("demand", 0))

        extra["mfmc_pair"] = (nodes[0], nodes[-1]) if n >= 2 else None
        extra["self_pair"] = nodes[0] if n >= 1 else None
        extra["expect_undirected_error"] = not G.is_directed()

        cases.append(
            GraphCase(
                suite="min_cost_flow",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg="weight",
                exact_weights=True,
                extra=extra,
            )
        )
    return cases


def generate_connectivity_cuts_cases(seed: int, n_cases: int) -> list[GraphCase]:
    """Generate deterministic edge-connectivity, Menger, and Stoer-Wagner test cases."""
    rng = random.Random(seed + 60_000)
    cases: list[GraphCase] = []

    curated = [
        ("Graph", "empty", "int", "unweighted", 0),
        ("DiGraph", "empty", "str", "unweighted", 0),
        ("MultiGraph", "singleton_loop", "opaque", "unweighted", 1),
        ("MultiDiGraph", "two_node_parallel", "mixed", "unweighted", 2),
        ("Graph", "two_node_disconnected", "int", "unweighted", 2),
        ("Graph", "dense_er", "opaque", "zero_and_int", 6),
        ("Graph", "dense_er", "str", "pos_inf_and_int", 6),
        ("Graph", "dense_er", "mixed", "float32_wt", 6),
        ("Graph", "dense_er", "int", "neg_wt_error", 5),
        ("Graph", "dense_er", "opaque", "nan_wt_error", 5),
        ("Graph", "dense_er", "str", "none_wt_error", 5),
        ("MultiGraph", "combo_brutal", "mixed", "unweighted", 6),
        ("MultiDiGraph", "combo_brutal", "str", "unweighted", 6),
    ]

    all_gtypes = ("Graph", "DiGraph", "MultiGraph", "MultiDiGraph")
    topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "two_node_disconnected",
        "two_node_parallel",
        "disconnected",
        "sparse_er",
        "dense_er",
        "self_loops",
        "parallel",
        "combo_brutal",
    )
    sw_regimes = (
        "unweighted",
        "zero_and_int",
        "pos_inf_and_int",
        "float32_wt",
        "neg_wt_error",
        "nan_wt_error",
        "none_wt_error",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n = curated[idx]
        else:
            gtype = rng.choice(all_gtypes)
            topo = rng.choice(topos)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(sw_regimes) if gtype == "Graph" else "unweighted"

            if topo == "empty":
                n = 0
            elif topo in ("singleton", "singleton_loop"):
                n = 1
            elif topo in ("two_node_disconnected", "two_node_parallel"):
                n = 2
            elif topo == "combo_brutal":
                n = rng.randint(5, 7)
            else:
                n = rng.randint(3, 7)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra: dict[str, Any] = {}
        if topo == "two_node_disconnected":
            G.add_nodes_from(nodes)
            if rng.random() < 0.5 and n >= 1:
                G.add_edge(nodes[0], nodes[0])
        elif topo == "two_node_parallel":
            G.add_nodes_from(nodes)
            if n >= 2:
                reps = rng.randint(2, 4) if G.is_multigraph() else 1
                for _ in range(reps):
                    G.add_edge(nodes[0], nodes[1])
                if G.is_directed() and rng.random() < 0.5:
                    for _ in range(rng.randint(1, 3) if G.is_multigraph() else 1):
                        G.add_edge(nodes[1], nodes[0])
                if rng.random() < 0.4:
                    G.add_edge(nodes[0], nodes[0])
        else:
            extra = _add_edges_topology(G, nodes, topo, rng)

        # Guarantee curated Stoer-Wagner Graph cases (indices 5..10) are connected
        # so weighted / error weight regimes are exercised thoroughly.
        if idx in (5, 6, 7, 8, 9, 10) and n >= 2:
            for i in range(n - 1):
                if not G.has_edge(nodes[i], nodes[i + 1]):
                    G.add_edge(nodes[i], nodes[i + 1])

        exact = True
        edges = _iter_edge_dicts(G)
        if regime == "unweighted":
            pass
        elif regime == "zero_and_int":
            for _, _, d in edges:
                d["weight"] = 0 if rng.random() < 0.3 else rng.randint(1, 8)
        elif regime == "pos_inf_and_int":
            for _, _, d in edges:
                d["weight"] = float("inf") if rng.random() < 0.3 else rng.randint(0, 6)
        elif regime == "float32_wt":
            exact = False
            extra["float_tol"] = 1e-5
            for _, _, d in edges:
                val = 0.0 if rng.random() < 0.2 else round(rng.uniform(0.1, 8.0), 3)
                d["weight"] = np.float32(val)
        elif regime == "neg_wt_error":
            nonloops = [(u, v, d) for u, v, d in edges if u != v]
            for _, _, d in edges:
                d["weight"] = rng.randint(0, 6)
            if nonloops:
                nonloops[0][2]["weight"] = -rng.randint(1, 5)
        elif regime == "nan_wt_error":
            nonloops = [(u, v, d) for u, v, d in edges if u != v]
            for _, _, d in edges:
                d["weight"] = rng.randint(0, 6)
            if nonloops:
                nonloops[0][2]["weight"] = float("nan")
        elif regime == "none_wt_error":
            nonloops = [(u, v, d) for u, v, d in edges if u != v]
            for _, _, d in edges:
                d["weight"] = rng.randint(0, 6)
            if nonloops:
                nonloops[0][2]["weight"] = None

        pairs: list[tuple[Any, Any]] = []
        if n >= 2:
            cand_pairs = [(nodes[0], nodes[-1])]
            if n >= 3:
                cand_pairs.append((nodes[1], nodes[-2]))
            if G.is_directed():
                cand_pairs.append((nodes[-1], nodes[0]))
            elif n >= 4:
                cand_pairs.append((nodes[0], nodes[n // 2]))
            seen_p: set[tuple[Any, Any]] = set()
            for s, t in cand_pairs:
                if s != t and (s, t) not in seen_p:
                    seen_p.add((s, t))
                    pairs.append((s, t))

        extra["pairs"] = pairs[:3]
        extra["self_pair"] = nodes[0] if n >= 1 else None

        cases.append(
            GraphCase(
                suite="connectivity_cuts",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime=regime,
                weight_arg="weight",
                exact_weights=exact,
                extra=extra,
            )
        )
    return cases
