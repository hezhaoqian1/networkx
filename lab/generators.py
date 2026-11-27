"""Deterministic seeded random graph generators for differential testing."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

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


def resolve_edge_weight(
    G: nx.Graph,
    u: Any,
    v: Any,
    weight_arg: str | Callable[..., Any] | None,
    *,
    default: float = 1,
    agg: str = "min",
) -> float | None:
    """Return effective edge weight between ``u`` and ``v`` matching NetworkX semantics.

    Returns ``None`` if a callable weight hides the edge. For multigraphs with a
    string attribute name, parallel edges are aggregated with ``min`` or ``max``.
    """
    edge_data = G[u][v]
    if weight_arg is None:
        return default
    if callable(weight_arg):
        return weight_arg(u, v, edge_data)
    if G.is_multigraph():
        vals = [attr.get(weight_arg, default) for attr in edge_data.values()]
        return min(vals) if agg == "min" else max(vals)
    return edge_data.get(weight_arg, default)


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


def _assign_shortest_path_weights(
    G: nx.Graph,
    regime: str,
    rng: random.Random,
    *,
    is_dag: bool = False,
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

    # Curated edge-case presets so even --cases 10 hits every major dimension.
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
            if topo == "empty":
                n = 0
            elif topo in ("singleton", "singleton_loop"):
                n = 1
            else:
                n = rng.randint(2, 7) if rng.random() < 0.85 else rng.randint(8, 11)

            # Enforce valid combinations.
            if topo == "dag" and gtype in ("Graph", "MultiGraph"):
                gtype = "DiGraph" if gtype == "Graph" else "MultiDiGraph"
            if regime == "neg_acyclic" and gtype in ("Graph", "MultiGraph"):
                # Undirected negative edges are always negative 2-cycles.
                regime = "neg_cycle" if rng.random() < 0.4 else "nonneg_int"

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _add_edges_topology(G, nodes, topo, rng)
        w_arg, is_hide, exact = _assign_shortest_path_weights(
            G, regime, rng, is_dag=extra.get("is_dag", False)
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
    ]

    regimes = (
        "int_cap",
        "zero_and_int",
        "float_cap",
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
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n = curated[idx]
        else:
            if rng.random() < 0.05:
                gtype = rng.choice(("MultiGraph", "MultiDiGraph"))
                topo = "parallel"
                n = rng.randint(2, 5)
            else:
                gtype = rng.choice(("Graph", "DiGraph"))
                topo = rng.choice(topos)
                if topo == "dag":
                    gtype = "DiGraph"
                if topo == "empty":
                    n = 0
                elif topo in ("singleton", "singleton_loop"):
                    n = 1
                else:
                    n = rng.randint(2, 10)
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
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, regime, n = curated[idx]
        else:
            if rng.random() < 0.04:
                gtype = rng.choice(("DiGraph", "MultiDiGraph"))
                topo = "sparse_er"
                n = rng.randint(2, 5)
            else:
                gtype = rng.choice(("Graph", "MultiGraph"))
                topo = rng.choice(topos)
                if topo == "empty":
                    n = 0
                elif topo in ("singleton", "singleton_loop"):
                    n = 1
                else:
                    n = rng.randint(2, 10)
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(regimes)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _add_edges_topology(G, nodes, topo, rng)
        edges = _iter_edge_dicts(G)

        exact = True
        boruvka_eligible = False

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
            boruvka_eligible = not G.is_multigraph() and not G.is_directed()
        elif regime == "distinct_float":
            exact = False
            # Construct strictly distinct float weights.
            vals = [round(-5.0 + 0.371 * i, 4) for i in range(len(edges))]
            rng.shuffle(vals)
            for (_, _, d), w_flt in zip(edges, vals, strict=True):
                d["weight"] = w_flt
            boruvka_eligible = not G.is_multigraph() and not G.is_directed()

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
    ]

    regimes = (
        "unweighted",
        "missing_subset",
        "all_zero",
        "nonneg_int",
        "neg_and_pos_int",
        "float_wt",
    )
    gen_topos = (
        "empty",
        "singleton",
        "singleton_loop",
        "disconnected",
        "sparse_er",
        "dense_er",
        "self_loops",
    )

    for idx in range(n_cases):
        if idx < len(curated):
            kind, topo, nkind, regime, n = curated[idx]
        else:
            kind = "bipartite" if rng.random() < 0.5 else "general"
            nkind = rng.choice(NODE_KINDS)
            regime = rng.choice(regimes)
            if kind == "bipartite":
                topo = "bipartite"
                n = rng.randint(2, 8)
            else:
                topo = rng.choice(gen_topos)
                if topo == "empty":
                    n = 0
                elif topo in ("singleton", "singleton_loop"):
                    n = 1
                else:
                    n = rng.randint(2, 8)

        G = nx.Graph()
        nodes = make_nodes(n, nkind)

        if kind == "bipartite":
            G.add_nodes_from(nodes)
            left_n = rng.randint(1, max(1, n - 1)) if n >= 2 else n
            left = nodes[:left_n]
            right = nodes[left_n:]
            # Mix sparse (possibly infeasible for full matching) and dense (feasible).
            ensure_full = idx in (5, 7, 8, 9) or (
                idx >= len(curated) and rng.random() < 0.65
            )
            p = rng.uniform(0.35, 0.85) if ensure_full else rng.uniform(0.15, 0.45)
            for u in left:
                for v in right:
                    if rng.random() < p:
                        G.add_edge(u, v)
            if ensure_full and left and right:
                # Guarantee at least one full matching exists.
                k = min(len(left), len(right))
                for i in range(k):
                    G.add_edge(left[i], right[i])
            extra: dict[str, Any] = {"kind": "bipartite", "top_nodes": set(left)}
        else:
            extra = _add_edges_topology(G, nodes, topo, rng)
            extra["kind"] = "general"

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

        cases.append(
            GraphCase(
                suite="matching",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type="Graph",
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
        ("DiGraph", "empty", "int", 0),
        ("Graph", "empty", "str", 0),
        ("DiGraph", "singleton", "opaque", 1),
        ("DiGraph", "singleton_loop", "mixed", 1),
        ("Graph", "disconnected", "opaque", 7),
        ("MultiGraph", "parallel", "mixed", 6),
        ("DiGraph", "dag", "int", 5),
        ("MultiDiGraph", "dag", "str", 5),
        ("DiGraph", "disconnected", "opaque", 7),
        ("MultiDiGraph", "dag", "mixed", 5),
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
    )

    for idx in range(n_cases):
        if idx < len(curated):
            gtype, topo, nkind, n = curated[idx]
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
            else:
                n = rng.randint(2, 10)

        G = GRAPH_CLASSES[gtype]()
        nodes = make_nodes(n, nkind)
        extra = _add_edges_topology(G, nodes, topo, rng)
        cases.append(
            GraphCase(
                suite="components_topo",
                seed=seed,
                case_index=idx,
                graph=G,
                graph_type=gtype,
                topology=topo,
                node_kind=nkind,
                weight_regime="unweighted",
                weight_arg=None,
                extra=extra,
            )
        )
    return cases
