"""Functions related to graph covers."""

import functools
import inspect
from collections.abc import Mapping

import networkx as nx
from networkx.algorithms.bipartite.matching import hopcroft_karp_matching
from networkx.algorithms.covering import min_edge_cover as _min_edge_cover
from networkx.utils import not_implemented_for

__all__ = ["min_edge_cover"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@nx._dispatchable(name="bipartite_min_edge_cover")
def min_edge_cover(G, matching_algorithm=None):
    """Returns a set of edges which constitutes
    the minimum edge cover of the graph.

    The smallest edge cover can be found in polynomial time by finding
    a maximum matching and extending it greedily so that all nodes
    are covered.

    Parameters
    ----------
    G : NetworkX graph
        An undirected bipartite graph.

    matching_algorithm : function
        A function that returns a maximum cardinality matching in a
        given bipartite graph. The function must take one input, the
        graph ``G``, and return a dictionary mapping each node to its
        mate. If not specified,
        :func:`~networkx.algorithms.bipartite.matching.hopcroft_karp_matching`
        will be used. Other possibilities include
        :func:`~networkx.algorithms.bipartite.matching.eppstein_matching`,

    Returns
    -------
    set
        A set of the edges in a minimum edge cover of the graph, given as
        pairs of nodes. It contains both the edges `(u, v)` and `(v, u)`
        for given nodes `u` and `v` among the edges of minimum edge cover.

    Notes
    -----
    An edge cover of a graph is a set of edges such that every node of
    the graph is incident to at least one edge of the set.
    A minimum edge cover is an edge covering of smallest cardinality.

    Due to its implementation, the worst-case running time of this algorithm
    is bounded by the worst-case running time of the function
    ``matching_algorithm``.
    """
    if G.order() == 0:  # Special case for the empty graph
        return set()
    base_algorithm = (
        hopcroft_karp_matching if matching_algorithm is None else matching_algorithm
    )

    def _unwrap_algorithm(func, _seen=None):
        if _seen is None:
            _seen = set()
        while id(func) not in _seen:
            _seen.add(id(func))
            if isinstance(func, functools.partial):
                return functools.partial(
                    _unwrap_algorithm(func.func, _seen), *func.args, **func.keywords
                )
            orig = getattr(func, "orig_func", None)
            if callable(orig):
                func = orig
            elif hasattr(func, "__wrapped__"):
                func = func.__wrapped__
            else:
                break
        return func

    def _accepts_top_nodes(func):
        try:
            sig = inspect.signature(_unwrap_algorithm(func))
        except (TypeError, ValueError):
            return False
        param = sig.parameters.get("top_nodes")
        if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD and p.name != "backend_kwargs"
            for p in sig.parameters.values()
        )

    def _matching(g):
        try:
            return base_algorithm(g)
        except nx.AmbiguousSolution:
            if nx.is_connected(g):
                raise
            color = nx.bipartite.color(g)
            top_nodes = {n for n, c in color.items() if c == 1}
            if _accepts_top_nodes(base_algorithm):
                return base_algorithm(g, top_nodes=top_nodes)
            matching = None
            for comp in nx.connected_components(g):
                comp_matching = base_algorithm(g.subgraph(comp))
                if matching is None:
                    matching = (
                        dict(comp_matching)
                        if isinstance(comp_matching, Mapping)
                        else set(comp_matching)
                    )
                else:
                    matching.update(comp_matching)
            return {} if matching is None else matching

    return _min_edge_cover(G, matching_algorithm=_matching)
