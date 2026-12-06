"""
Algorithms for finding optimum branchings and spanning arborescences.

This implementation is based on:

    J. Edmonds, Optimum branchings, J. Res. Natl. Bur. Standards 71B (1967),
    233–240. URL: http://archive.org/details/jresv71Bn4p233

"""

# TODO: Implement method from Gabow, Galil, Spence and Tarjan:
#
# @article{
#    year={1986},
#    issn={0209-9683},
#    journal={Combinatorica},
#    volume={6},
#    number={2},
#    doi={10.1007/BF02579168},
#    title={Efficient algorithms for finding minimum spanning trees in
#        undirected and directed graphs},
#    url={https://doi.org/10.1007/BF02579168},
#    publisher={Springer-Verlag},
#    keywords={68 B 15; 68 C 05},
#    author={Gabow, Harold N. and Galil, Zvi and Spencer, Thomas and Tarjan,
#        Robert E.},
#    pages={109-122},
#    language={English}
# }
import decimal
import math
import string
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from numbers import Integral
from operator import itemgetter
from queue import PriorityQueue
from typing import Any

import networkx as nx
from networkx.utils import py_random_state

from .recognition import is_arborescence, is_branching

__all__ = [
    "branching_weight",
    "greedy_branching",
    "maximum_branching",
    "minimum_branching",
    "minimal_branching",
    "maximum_spanning_arborescence",
    "minimum_spanning_arborescence",
    "ArborescenceIterator",
]

KINDS = {"max", "min"}

STYLES = {
    "branching": "branching",
    "arborescence": "arborescence",
    "spanning arborescence": "arborescence",
}

INF = float("inf")
_EXACT_FLOAT_INT_LIMIT = 1 << 53
_MAX_EXACT_DEC_EXP = 1000


def _is_nan(x):
    if isinstance(x, Decimal):
        return x.is_nan()
    return bool(x != x)


def _unwrap_weight(w):
    t = type(w)
    if t is int or t is float:
        return w
    if isinstance(w, Integral):
        return int(w)
    dtype = getattr(w, "dtype", None)
    if dtype is not None and getattr(w, "ndim", 0) == 0:
        kind = getattr(dtype, "kind", None)
        if kind in ("b", "i", "u"):
            return int(w)
        if kind == "f" and getattr(dtype, "itemsize", 8) <= 8:
            return float(w)
    return w


def _compute_precision_plan(
    n,
    edge_count,
    has_float,
    has_inf_float,
    max_abs_float,
    min_pos_float,
    has_int,
    max_abs_int,
    min_pos_int,
    has_fraction,
    has_decimal,
    has_inf_decimal,
    dec_max_adj,
    dec_min_exp,
    dec_max_abs_exp,
    has_other,
):
    """Determine whether exact Fraction or widened Decimal context is needed."""
    if has_other:
        return ("fast", 0, None, None, 0)

    scale = 4 * max(1, n)
    if (has_float or has_inf_float) and not has_decimal and not has_inf_decimal:
        if has_inf_float or has_fraction:
            return ("fraction", 0, None, None, 0)
        if has_int and max_abs_int >= _EXACT_FLOAT_INT_LIMIT:
            return ("fraction", 0, None, None, 0)
        if has_float:
            eff_max = max_abs_float
            eff_min_pos = min_pos_float
            if has_int:
                int_max_f = float(max_abs_int)
                if int_max_f > eff_max:
                    eff_max = int_max_f
                if min_pos_int is not None:
                    int_min_f = float(min_pos_int)
                    if int_min_f < eff_min_pos:
                        eff_min_pos = int_min_f
            if eff_max > sys.float_info.max / scale:
                return ("fraction", 0, None, None, 0)
            bound = scale * eff_max
            if (
                not math.isfinite(bound)
                or (eff_min_pos < INF and bound + eff_min_pos == bound)
                or (has_int and bound >= _EXACT_FLOAT_INT_LIMIT)
            ):
                return ("fraction", 0, None, None, 0)
    elif has_decimal or has_inf_decimal:
        has_mixed_float = has_float or has_inf_float
        has_any_inf = has_inf_decimal or has_inf_float
        dec_ctx = decimal.getcontext()
        if has_int and max_abs_int > 0:
            int_adj = (max_abs_int.bit_length() * 30103) // 100000 + 1
            if dec_max_adj is None or int_adj > dec_max_adj:
                dec_max_adj = int_adj
            if dec_min_exp is None or 0 < dec_min_exp:
                dec_min_exp = 0
            if int_adj > dec_max_abs_exp:
                dec_max_abs_exp = int_adj
        if has_float and max_abs_float > 0.0:
            if dec_max_adj is None or 308 > dec_max_adj:
                dec_max_adj = 308
            if dec_min_exp is None or -1074 < dec_min_exp:
                dec_min_exp = -1074
        if has_fraction:
            if dec_min_exp is None or -28 < dec_min_exp:
                dec_min_exp = -28
        dec_needs_exact = False
        dec_needed_prec = 0
        dec_extra_digits = 0
        if dec_max_adj is not None and dec_min_exp is not None:
            dec_extra_digits = (
                2 * len(str(max(1, scale * max(1, edge_count)))) + 8
                if has_any_inf
                else len(str(max(1, scale))) + 4
            )
            dec_needed_prec = (dec_max_adj - dec_min_exp) + dec_extra_digits
            dec_needs_exact = (
                dec_needed_prec > dec_ctx.prec
                or dec_max_adj + dec_extra_digits > dec_ctx.Emax
                or dec_min_exp - dec_extra_digits < dec_ctx.Emin
            )
        if (
            dec_needs_exact or has_fraction or has_any_inf or has_mixed_float
        ) and dec_max_abs_exp <= _MAX_EXACT_DEC_EXP:
            return ("fraction", 0, None, None, 0)
        if dec_needs_exact or has_fraction or has_any_inf or has_mixed_float:
            return (
                "dec_localctx",
                dec_needed_prec,
                dec_max_adj,
                dec_min_exp,
                dec_extra_digits,
            )

    return ("fast", 0, None, None, 0)


def _exact_branching_key(
    G, attr="weight", default=1, *, minimum=True, mode="fast", dec_ctx_params=None
):
    """Compute a priority-queue comparison key for an arborescence."""
    if attr is None:
        w = G.number_of_edges()
        return w if minimum else -w
    if mode == "fast":
        w = branching_weight(G, attr=attr, default=default)
        return w if minimum else -w
    if mode == "fraction":
        inf_balance = 0
        total = Fraction(0)
        for _, _, data in G.edges(data=True):
            w = _unwrap_weight(data.get(attr, default))
            if isinstance(w, Decimal):
                if w.is_infinite():
                    inf_balance += 1 if w > 0 else -1
                else:
                    total += Fraction(w)
            elif isinstance(w, float) and math.isinf(w):
                inf_balance += 1 if w > 0 else -1
            else:
                total += w if type(w) is Fraction else Fraction(w)
        return (inf_balance, total) if minimum else (-inf_balance, -total)
    # mode == "dec_localctx"
    dec_needed_prec, dec_max_adj, dec_min_exp, dec_extra_digits = dec_ctx_params
    with decimal.localcontext() as ctx:
        ctx.prec = min(decimal.MAX_PREC, max(ctx.prec, dec_needed_prec))
        if dec_max_adj is not None and dec_min_exp is not None:
            ctx.Emax = min(
                decimal.MAX_EMAX, max(ctx.Emax, dec_max_adj + dec_extra_digits)
            )
            ctx.Emin = max(
                decimal.MIN_EMIN, min(ctx.Emin, dec_min_exp - dec_extra_digits)
            )
        inf_balance = 0
        total_dec = Decimal(0)
        for _, _, data in G.edges(data=True):
            w = _unwrap_weight(data.get(attr, default))
            if isinstance(w, float):
                w = Decimal.from_float(w)
            elif isinstance(w, Fraction):
                w = Decimal(w.numerator) / Decimal(w.denominator)
            if isinstance(w, Decimal) and w.is_infinite():
                inf_balance += 1 if w > 0 else -1
            else:
                total_dec += w
        return (inf_balance, total_dec) if minimum else (-inf_balance, -total_dec)


@py_random_state(1)
def random_string(L=15, seed=None):
    return "".join([seed.choice(string.ascii_letters) for n in range(L)])


@nx._dispatchable(edge_attrs={"attr": "default"})
def branching_weight(G, attr="weight", default=1):
    """
    Returns the total weight of a branching.

    You must access this function through the networkx.algorithms.tree module.

    Parameters
    ----------
    G : DiGraph
        The directed graph.
    attr : str
        The attribute to use as weights. If None, then each edge will be
        treated equally with a weight of 1.
    default : float
        When `attr` is not None, then if an edge does not have that attribute,
        `default` specifies what value it should take.

    Returns
    -------
    weight: int or float
        The total weight of the branching.

    Examples
    --------
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from([(0, 1, 2), (1, 2, 4), (2, 3, 3), (3, 4, 2)])
    >>> nx.tree.branching_weight(G)
    11

    """
    if attr is None:
        return G.number_of_edges()
    vals = [_unwrap_weight(edge[2].get(attr, default)) for edge in G.edges(data=True)]
    try:
        return sum(vals)
    except TypeError:
        if any(isinstance(w, Decimal) for w in vals):
            return sum(
                (
                    Decimal.from_float(float(w)) if isinstance(w, float) else w
                    for w in vals
                ),
                Decimal(0),
            )
        raise
    except OverflowError:
        has_pos_inf = False
        has_neg_inf = False
        exact = Fraction(0)
        for w in vals:
            if isinstance(w, float):
                if math.isnan(w):
                    return math.nan
                if math.isinf(w):
                    if w > 0:
                        has_pos_inf = True
                    else:
                        has_neg_inf = True
                    continue
            exact += w if type(w) is Fraction else Fraction(w)
        if has_pos_inf and has_neg_inf:
            return math.nan
        if has_pos_inf:
            return math.inf
        if has_neg_inf:
            return -math.inf
        try:
            return float(exact)
        except OverflowError:
            return -math.inf if exact.numerator < 0 else math.inf


@py_random_state(4)
@nx._dispatchable(edge_attrs={"attr": "default"}, returns_graph=True)
def greedy_branching(G, attr="weight", default=1, kind="max", seed=None):
    """
    Returns a branching obtained through a greedy algorithm.

    This algorithm is wrong, and cannot give a proper optimal branching.
    However, we include it for pedagogical reasons, as it can be helpful to
    see what its outputs are.

    The output is a branching, and possibly, a spanning arborescence. However,
    it is not guaranteed to be optimal in either case.

    Parameters
    ----------
    G : DiGraph
        The directed graph to scan.
    attr : str
        The attribute to use as weights. If None, then each edge will be
        treated equally with a weight of 1.
    default : float
        When `attr` is not None, then if an edge does not have that attribute,
        `default` specifies what value it should take.
    kind : str
        The type of optimum to search for: 'min' or 'max' greedy branching.
    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    B : directed graph
        The greedily obtained branching.

    """
    if kind not in KINDS:
        raise nx.NetworkXException("Unknown value for `kind`.")

    if kind == "min":
        reverse = False
    else:
        reverse = True

    if attr is None:
        edges = [(u, v, 1) for u, v in G.edges()]
    else:
        edges = [(u, v, data.get(attr, default)) for (u, v, data) in G.edges(data=True)]

    # We sort by weight, but also by nodes to normalize behavior across runs.
    try:
        edges.sort(key=itemgetter(2, 0, 1), reverse=reverse)
    except TypeError:
        # This will fail in Python 3.x if the nodes are of varying types.
        # In that case, we use the arbitrary order.
        edges.sort(key=itemgetter(2), reverse=reverse)

    # The branching begins with a forest of no edges.
    B = nx.DiGraph()
    B.add_nodes_from(G)

    # Now we add edges greedily so long we maintain the branching.
    uf = nx.utils.UnionFind()
    for i, (u, v, w) in enumerate(edges):
        if uf[u] == uf[v]:
            # Adding this edge would form a directed cycle.
            continue
        elif B.in_degree(v) == 1:
            # The edge would increase the degree to be greater than one.
            continue
        else:
            # If attr was None, then don't insert weights...
            B.add_edge(u, v)
            if attr is not None:
                B[u][v][attr] = w
            uf.union(u, v)

    return B


def _edmonds_branching(
    G,
    attr="weight",
    default=1,
    preserve_attrs=False,
    partition=None,
    *,
    kind="max",
    require_positive=True,
):
    #######################################
    ### Data Structure Helper Functions ###
    #######################################

    def edmonds_add_edge(G, edge_index, u, v, key, d):
        """
        Adds an edge to `G` while also updating the edge index.

        This algorithm requires the use of an external dictionary to track
        the edge keys since it is possible that the source or destination
        node of an edge will be changed and the default key-handling
        capabilities of the MultiDiGraph class do not account for this.

        Parameters
        ----------
        G : MultiDiGraph
            The graph to insert an edge into.
        edge_index : dict
            A mapping from integers to the edges of the graph.
        u : node
            The source node of the new edge.
        v : node
            The destination node of the new edge.
        key : int
            The key to use from `edge_index`.
        d : dict
            Attributes to store on the new edge.
        """

        if key in edge_index:
            uu, vv, _ = edge_index[key]
            if (u != uu) or (v != vv):
                raise nx.NetworkXException(f"Key {key!r} is already in use.")

        G.add_edge(u, v, key)
        G.succ[u][v][key].update(d)
        edge_index[key] = (u, v, G.succ[u][v][key])

    def edmonds_remove_node(G, edge_index, n):
        """
        Remove a node from the graph, updating the edge index to match.

        Parameters
        ----------
        G : MultiDiGraph
            The graph to remove an edge from.
        edge_index : dict
            A mapping from integers to the edges of the graph.
        n : node
            The node to remove from `G`.
        """
        keys = set()
        for keydict in G.pred[n].values():
            keys.update(keydict)
        for keydict in G.succ[n].values():
            keys.update(keydict)

        for key in keys:
            del edge_index[key]

        G.remove_node(n)

    #######################
    ### Algorithm Setup ###
    #######################

    # Use unique sentinel keys internally so user edge attributes never collide
    # with working weights, candidate flags, or partition metadata.
    work_attr = object()
    candidate_attr = object()
    part_attr = object()
    new_node_base_name = "edmonds new node base name "

    G_original = G
    G = nx.MultiDiGraph()
    G.__networkx_cache__ = None  # Disable caching

    # A dict to reliably track mutations to the edges using the key of the edge.
    G_edge_index = {}
    orig_weights = {}
    orig_keys = {}
    included_targets = set()
    is_multigraph = G_original.is_multigraph()
    edge_iter = (
        G_original.edges(keys=True, data=True)
        if is_multigraph
        else G_original.edges(data=True)
    )
    has_float = False
    has_inf_float = False
    max_abs_float = 0.0
    min_pos_float = INF
    has_int = False
    max_abs_int = 0
    min_pos_int = None
    has_fraction = False
    has_decimal = False
    has_inf_decimal = False
    dec_max_adj = None
    dec_min_exp = None
    dec_max_abs_exp = 0
    has_other = False
    # Each edge is given an arbitrary numerical key
    for key, edge in enumerate(edge_iter):
        if is_multigraph:
            u, v, orig_key, data = edge
        else:
            u, v, data = edge

        if partition is not None:
            part_status = data.get(partition)
            if part_status == nx.EdgePartition.EXCLUDED:
                continue
            is_included = part_status == nx.EdgePartition.INCLUDED
        else:
            part_status = None
            is_included = False
        if u == v and not is_included:
            continue

        if attr is None:
            work_w = -1 if kind == "min" else 1
        else:
            orig_w = data.get(attr, default)
            if _is_nan(orig_w):
                if is_included:
                    raise ValueError(
                        f"NaN found as an included edge weight on edge {(u, v)!r}."
                    )
                continue
            orig_weights[key] = orig_w
            work_w = _unwrap_weight(orig_w)
            if kind == "min":
                work_w = (
                    work_w.copy_negate() if isinstance(work_w, Decimal) else -work_w
                )

            tw = type(work_w)
            if tw is float:
                if math.isfinite(work_w):
                    has_float = True
                    aw = abs(work_w)
                    if aw > max_abs_float:
                        max_abs_float = aw
                    if 0.0 < aw < min_pos_float:
                        min_pos_float = aw
                else:
                    has_inf_float = True
            elif tw is int:
                has_int = True
                aw = abs(work_w)
                if aw > max_abs_int:
                    max_abs_int = aw
                if aw > 0 and (min_pos_int is None or aw < min_pos_int):
                    min_pos_int = aw
            elif isinstance(work_w, Fraction):
                has_fraction = True
            elif isinstance(work_w, Decimal):
                if work_w.is_finite():
                    has_decimal = True
                    if work_w:
                        adj = work_w.adjusted()
                        exp = work_w.as_tuple().exponent
                        if isinstance(exp, int):
                            if dec_max_adj is None or adj > dec_max_adj:
                                dec_max_adj = adj
                            if dec_min_exp is None or exp < dec_min_exp:
                                dec_min_exp = exp
                            abs_exp = max(abs(adj), abs(exp))
                            if abs_exp > dec_max_abs_exp:
                                dec_max_abs_exp = abs_exp
                elif work_w.is_infinite():
                    has_inf_decimal = True
            else:
                has_other = True

        if is_included:
            if v in included_targets:
                raise nx.NetworkXException(
                    f"Node {v!r} cannot have more than one included incoming edge."
                )
            included_targets.add(v)

        if is_multigraph:
            orig_keys[key] = orig_key

        d = {work_attr: work_w}

        if partition is not None and part_status is not None:
            d[part_attr] = part_status

        if preserve_attrs:
            for d_k, d_v in data.items():
                if d_k != attr:
                    d[d_k] = d_v

        edmonds_add_edge(G, G_edge_index, u, v, key, d)

    if included_targets:
        for v in included_targets:
            to_remove = [
                (u, key)
                for u, _, key, d in G.in_edges(v, keys=True, data=True)
                if d.get(part_attr) != nx.EdgePartition.INCLUDED
            ]
            for u, key in to_remove:
                G.remove_edge(u, v, key)
                del G_edge_index[key]

    if attr is not None and G_edge_index:
        (
            precision_mode,
            dec_needed_prec,
            dec_max_adj,
            dec_min_exp,
            dec_extra_digits,
        ) = _compute_precision_plan(
            len(G_original),
            len(G_edge_index),
            has_float,
            has_inf_float,
            max_abs_float,
            min_pos_float,
            has_int,
            max_abs_int,
            min_pos_int,
            has_fraction,
            has_decimal,
            has_inf_decimal,
            dec_max_adj,
            dec_min_exp,
            dec_max_abs_exp,
            has_other,
        )
    else:
        precision_mode = "fast"
        dec_needed_prec = 0
        dec_extra_digits = 0

    if precision_mode == "fraction":
        pos_inf_marker = object()
        neg_inf_marker = object()
        finite_sum = Fraction(0)
        has_any_inf = False
        converted = []
        for _, _, d in G_edge_index.values():
            w = d[work_attr]
            if isinstance(w, Decimal):
                if w.is_infinite():
                    has_any_inf = True
                    converted.append((d, pos_inf_marker if w > 0 else neg_inf_marker))
                else:
                    q = Fraction(w)
                    finite_sum += abs(q)
                    converted.append((d, q))
            elif isinstance(w, float) and math.isinf(w):
                has_any_inf = True
                converted.append((d, pos_inf_marker if w > 0 else neg_inf_marker))
            else:
                q = w if type(w) is Fraction else Fraction(w)
                finite_sum += abs(q)
                converted.append((d, q))
        if has_any_inf:
            inf_frac = 2 * max(1, len(G_original)) * finite_sum + 1
            for d, val in converted:
                if val is pos_inf_marker:
                    d[work_attr] = inf_frac
                elif val is neg_inf_marker:
                    d[work_attr] = -inf_frac
                else:
                    d[work_attr] = val
        else:
            for d, val in converted:
                d[work_attr] = val

    level = 0  # Stores the number of contracted nodes

    # These are the buckets from the paper.
    #
    # In the paper, G^i are modified versions of the original graph.
    # D^i and E^i are the nodes and edges of the maximal edges that are
    # consistent with G^i. In this implementation, D^i and E^i are stored
    # together as the graph B^i. We will have strictly more B^i then the
    # paper will have.
    #
    # Note that the data in graphs and branchings are tuples with the graph as
    # the first element and the edge index as the second.
    B = nx.MultiDiGraph()
    B_edge_index = {}
    graphs = []  # G^i list
    branchings = []  # B^i list
    selected_nodes = set()  # D^i bucket
    uf = nx.utils.UnionFind()

    # A list of lists of edge indices. Each list is a circuit for graph G^i.
    # Note the edge list is not required to be a circuit in G^0.
    circuits = []

    # Stores the index of the minimum edge in the circuit found in G^i and B^i.
    # The ordering of the edges seems to preserver the weight ordering from
    # G^0. So even if the circuit does not form a circuit in G^0, it is still
    # true that the minimum edges in circuit G^0 (despite their weights being
    # different)
    minedge_circuit = []

    ###########################
    ### Algorithm Structure ###
    ###########################

    # Each step listed in the algorithm is an inner function. Thus, the overall
    # loop structure is:
    #
    # while True:
    #     step_I1()
    #     if cycle detected:
    #         step_I2()
    #     elif every node of G is in D and E is a branching:
    #         break

    ##################################
    ### Algorithm Helper Functions ###
    ##################################

    def edmonds_find_desired_edge(v):
        """
        Find the edge directed towards v with maximal weight.

        If an edge partition exists in this graph, return the included
        edge if it exists and never return any excluded edge.

        Note: There can only be one included edge for each vertex otherwise
        the edge partition is empty.

        Parameters
        ----------
        v : node
            The node to search for the maximal weight incoming edge.
        """
        edge = None
        max_weight = -INF
        for u, _, key, data in G.in_edges(v, data=True, keys=True):
            # Skip excluded edges
            if (
                partition is not None
                and data.get(part_attr) == nx.EdgePartition.EXCLUDED
            ):
                continue

            new_weight = data[work_attr]
            if _is_nan(new_weight):
                continue

            # Return the included edge
            if (
                partition is not None
                and data.get(part_attr) == nx.EdgePartition.INCLUDED
            ):
                max_weight = new_weight
                edge = (u, v, key, new_weight, data)
                break

            # Find the best open edge
            if edge is None or new_weight > max_weight:
                max_weight = new_weight
                edge = (u, v, key, new_weight, data)

        return edge, max_weight

    def edmonds_step_I2(v, desired_edge, level):
        """
        Perform step I2 from Edmonds' paper

        First, check if the last step I1 created a cycle. If it did not, do nothing.
        If it did, store the cycle for later reference and contract it.

        Parameters
        ----------
        v : node
            The current node to consider
        desired_edge : edge
            The minimum desired edge to remove from the cycle.
        level : int
            The current level, i.e. the number of cycles that have already been removed.
        """
        u = desired_edge[0]

        Q_nodes = nx.shortest_path(B, v, u)
        Q_edges = [
            list(B[Q_nodes[i]][vv].keys())[0] for i, vv in enumerate(Q_nodes[1:])
        ]
        Q_edges.append(desired_edge[2])  # Add the new edge key to complete the circuit

        # Get the edge in the circuit with the minimum weight.
        # Also, save the incoming weights for each node.
        minweight = INF
        minedge = None
        Q_incoming_weight = {}
        for edge_key in Q_edges:
            u, v, data = B_edge_index[edge_key]
            w = data[work_attr]
            # We cannot remove an included edge, even if it is the
            # minimum edge in the circuit
            Q_incoming_weight[v] = w
            if (
                partition is not None
                and data.get(part_attr) == nx.EdgePartition.INCLUDED
            ):
                continue
            if minedge is None or w < minweight:
                minweight = w
                minedge = edge_key

        if minedge is None:
            raise nx.NetworkXException(
                "Cannot find a branching with the given partition."
            )

        circuits.append(Q_edges)
        minedge_circuit.append(minedge)
        graphs.append((G.copy(), G_edge_index.copy()))
        branchings.append((B.copy(), B_edge_index.copy()))

        # Mutate the graph to contract the circuit
        new_node = new_node_base_name + str(level)
        G.add_node(new_node)
        new_edges = []
        for u, v, key, data in G.edges(data=True, keys=True):
            if u in Q_incoming_weight:
                if v in Q_incoming_weight:
                    # Circuit edge. For the moment do nothing,
                    # eventually it will be removed.
                    continue
                else:
                    # Outgoing edge from a node in the circuit.
                    # Make it come from the new node instead
                    dd = data.copy()
                    new_edges.append((new_node, v, key, dd))
            else:
                if v in Q_incoming_weight:
                    # Incoming edge to the circuit.
                    # Update its weight
                    w = data[work_attr]
                    q_in = Q_incoming_weight[v]
                    if minweight == q_in:
                        pass
                    elif w == q_in:
                        w = minweight
                    elif w >= minweight:
                        w = (w - q_in) + minweight
                    else:
                        w = w + (minweight - q_in)
                    dd = data.copy()
                    dd[work_attr] = w
                    new_edges.append((u, new_node, key, dd))
                else:
                    # Outside edge. No modification needed
                    continue

        for node in Q_nodes:
            edmonds_remove_node(G, G_edge_index, node)
            edmonds_remove_node(B, B_edge_index, node)

        selected_nodes.difference_update(set(Q_nodes))

        for u, v, key, data in new_edges:
            edmonds_add_edge(G, G_edge_index, u, v, key, data)
            if candidate_attr in data:
                del data[candidate_attr]
                edmonds_add_edge(B, B_edge_index, u, v, key, data)
                uf.union(u, v)

    def is_root(G, u, edgekeys):
        """
        Returns True if `u` is a root node in G.

        Node `u` is a root node if its in-degree over the specified edges is zero.

        Parameters
        ----------
        G : Graph
            The current graph.
        u : node
            The node in `G` to check if it is a root.
        edgekeys : iterable of edges
            The edges for which to check if `u` is a root of.
        """
        if u not in G:
            raise nx.NetworkXException(f"{u!r} not in G")

        for v in G.pred[u]:
            for edgekey in G.pred[u][v]:
                if edgekey in edgekeys:
                    return False, edgekey
        else:
            return True, None

    ctx_mgr = (
        decimal.localcontext() if precision_mode == "dec_localctx" else nullcontext()
    )
    with ctx_mgr as ctx:
        if ctx is not None:
            ctx.prec = min(decimal.MAX_PREC, max(ctx.prec, dec_needed_prec))
            if dec_max_adj is not None and dec_min_exp is not None:
                ctx.Emax = min(
                    decimal.MAX_EMAX, max(ctx.Emax, dec_max_adj + dec_extra_digits)
                )
                ctx.Emin = max(
                    decimal.MIN_EMIN, min(ctx.Emin, dec_min_exp - dec_extra_digits)
                )
            if has_float or has_inf_float or has_fraction:
                for _, _, d in G_edge_index.values():
                    w = d[work_attr]
                    if isinstance(w, float):
                        d[work_attr] = Decimal.from_float(w)
                    elif isinstance(w, Fraction):
                        d[work_attr] = Decimal(w.numerator) / Decimal(w.denominator)
            if has_inf_decimal or has_inf_float:
                finite_dec_sum = Decimal(0)
                inf_dicts = []
                for _, _, d in G_edge_index.values():
                    w = d[work_attr]
                    if isinstance(w, Decimal) and w.is_infinite():
                        inf_dicts.append((d, w > 0))
                    else:
                        finite_dec_sum += abs(w)
                inf_dec = (
                    Decimal(3 * max(1, len(G_original))) * finite_dec_sum
                    if finite_dec_sum > 0
                    else Decimal(1)
                )
                for d, is_pos in inf_dicts:
                    d[work_attr] = inf_dec if is_pos else -inf_dec

        nodes = iter(list(G.nodes))
        while True:
            try:
                v = next(nodes)
            except StopIteration:
                # If there are no more new nodes to consider, then we should
                # meet stopping condition (b) from the paper:
                #   (b) every node of G^i is in D^i and E^i is a branching
                assert len(G) == len(B)
                if len(B):
                    assert is_branching(B)

                graphs.append((G.copy(), G_edge_index.copy()))
                branchings.append((B.copy(), B_edge_index.copy()))
                circuits.append([])
                minedge_circuit.append(None)

                break
            else:
                #####################
                ### BEGIN STEP I1 ###
                #####################

                # This is a very simple step, so I don't think it needs a method of it's own
                if v in selected_nodes:
                    continue

            selected_nodes.add(v)
            B.add_node(v)
            desired_edge, desired_edge_weight = edmonds_find_desired_edge(v)

            # There might be no desired edge if all edges are excluded or
            # v is the last node to be added to B, the ultimate root of the branching
            if desired_edge is not None and (
                not require_positive
                or desired_edge_weight > 0
                or (
                    partition is not None
                    and desired_edge[4].get(part_attr) == nx.EdgePartition.INCLUDED
                )
            ):
                u = desired_edge[0]
                # Flag adding the edge will create a circuit before merging the two
                # connected components of u and v in B
                circuit = uf[u] == uf[v]
                dd = {work_attr: desired_edge_weight}
                if partition is not None and desired_edge[4].get(part_attr) is not None:
                    dd[part_attr] = desired_edge[4].get(part_attr)

                edmonds_add_edge(B, B_edge_index, u, v, desired_edge[2], dd)
                G[u][v][desired_edge[2]][candidate_attr] = True
                uf.union(u, v)

                ###################
                ### END STEP I1 ###
                ###################

                #####################
                ### BEGIN STEP I2 ###
                #####################

                if circuit:
                    edmonds_step_I2(v, desired_edge, level)
                    nodes = iter(list(G.nodes()))
                    level += 1

                ###################
                ### END STEP I2 ###
                ###################

    #####################
    ### BEGIN STEP I3 ###
    #####################

    # Create a new graph of the same class as the input graph
    H = G_original.__class__()

    # Start with the branching edges in the last level.
    edges = set(branchings[level][1])
    while level > 0:
        level -= 1

        # The current level is i, and we start counting from 0.
        #
        # We need the node at level i+1 that results from merging a circuit
        # at level i. basename_0 is the first merged node and this happens
        # at level 1. That is basename_0 is a node at level 1 that results
        # from merging a circuit at level 0.

        merged_node = new_node_base_name + str(level)
        circuit = circuits[level]
        isroot, edgekey = is_root(graphs[level + 1][0], merged_node, edges)
        edges.update(circuit)

        if isroot:
            minedge = minedge_circuit[level]
            if minedge is None:
                raise nx.NetworkXException(
                    "Cannot find a branching with the given partition."
                )

            # Remove the edge in the cycle with minimum weight
            edges.remove(minedge)
        else:
            # We have identified an edge at the next higher level that
            # transitions into the merged node at this level. That edge
            # transitions to some corresponding node at the current level.
            #
            # We want to remove an edge from the cycle that transitions
            # into the corresponding node, otherwise the result would not
            # be a branching.

            G, G_edge_index = graphs[level]
            target = G_edge_index[edgekey][1]
            for edgekey in circuit:
                u, v, data = G_edge_index[edgekey]
                if v == target:
                    break
            else:
                raise nx.NetworkXException(
                    "Couldn't find edge incoming to merged node."
                )

            edges.remove(edgekey)

    H.add_nodes_from(G_original)
    for edgekey in edges:
        u, v, d = graphs[0][1][edgekey]
        dd = {} if attr is None else {attr: orig_weights[edgekey]}

        if preserve_attrs:
            for key, value in d.items():
                if key not in (work_attr, candidate_attr, part_attr):
                    dd[key] = value

        if is_multigraph:
            orig_k = orig_keys[edgekey]
            H.add_edge(u, v, key=orig_k)
            H[u][v][orig_k].update(dd)
        else:
            H.add_edge(u, v)
            H[u][v].update(dd)

    ###################
    ### END STEP I3 ###
    ###################

    return H


@nx._dispatchable(preserve_edge_attrs=True, returns_graph=True)
def maximum_branching(
    G,
    attr="weight",
    default=1,
    preserve_attrs=False,
    partition=None,
):
    return _edmonds_branching(
        G,
        attr=attr,
        default=default,
        preserve_attrs=preserve_attrs,
        partition=partition,
        kind="max",
        require_positive=True,
    )


@nx._dispatchable(preserve_edge_attrs=True, returns_graph=True)
def minimum_branching(
    G, attr="weight", default=1, preserve_attrs=False, partition=None
):
    return _edmonds_branching(
        G,
        attr=attr,
        default=default,
        preserve_attrs=preserve_attrs,
        partition=partition,
        kind="min",
        require_positive=True,
    )


@nx._dispatchable(preserve_edge_attrs=True, returns_graph=True)
def minimal_branching(
    G, /, *, attr="weight", default=1, preserve_attrs=False, partition=None
):
    """
    Returns a minimal branching from `G`.

    A minimal branching is a branching similar to a minimal arborescence but
    without the requirement that the result is actually a spanning arborescence.
    This allows minimal branchinges to be computed over graphs which may not
    have arborescence (such as multiple components).

    Parameters
    ----------
    G : (multi)digraph-like
        The graph to be searched.
    attr : str
        The edge attribute used in determining optimality.
    default : float
        The value of the edge attribute used if an edge does not have
        the attribute `attr`.
    preserve_attrs : bool
        If True, preserve the other attributes of the original graph (that are not
        passed to `attr`)
    partition : str
        The key for the edge attribute containing the partition
        data on the graph. Edges can be included, excluded or open using the
        `EdgePartition` enum.

    Returns
    -------
    B : (multi)digraph-like
        A minimal branching.
    """
    return _edmonds_branching(
        G,
        attr=attr,
        default=default,
        preserve_attrs=preserve_attrs,
        partition=partition,
        kind="min",
        require_positive=False,
    )


@nx._dispatchable(preserve_edge_attrs=True, returns_graph=True)
def maximum_spanning_arborescence(
    G, attr="weight", default=1, preserve_attrs=False, partition=None
):
    B = _edmonds_branching(
        G,
        attr=attr,
        default=default,
        preserve_attrs=preserve_attrs,
        partition=partition,
        kind="max",
        require_positive=False,
    )

    if not is_arborescence(B):
        raise nx.NetworkXException("No maximum spanning arborescence in G.")

    return B


@nx._dispatchable(preserve_edge_attrs=True, returns_graph=True)
def minimum_spanning_arborescence(
    G, attr="weight", default=1, preserve_attrs=False, partition=None
):
    B = minimal_branching(
        G,
        attr=attr,
        default=default,
        preserve_attrs=preserve_attrs,
        partition=partition,
    )

    if not is_arborescence(B):
        raise nx.NetworkXException("No minimum spanning arborescence in G.")

    return B


docstring_branching = """
Returns a {kind} {style} from G.

Parameters
----------
G : (multi)digraph-like
    The graph to be searched.
attr : str
    The edge attribute used to in determining optimality.
default : float
    The value of the edge attribute used if an edge does not have
    the attribute `attr`.
preserve_attrs : bool
    If True, preserve the other attributes of the original graph (that are not
    passed to `attr`)
partition : str
    The key for the edge attribute containing the partition
    data on the graph. Edges can be included, excluded or open using the
    `EdgePartition` enum.

Returns
-------
B : (multi)digraph-like
    A {kind} {style}.
"""

docstring_arborescence = (
    docstring_branching
    + """
Raises
------
NetworkXException
    If the graph does not contain a {kind} {style}.

"""
)

maximum_branching.__doc__ = docstring_branching.format(
    kind="maximum", style="branching"
)

minimum_branching.__doc__ = (
    docstring_branching.format(kind="minimum", style="branching")
    + """
See Also
--------
    minimal_branching
"""
)

maximum_spanning_arborescence.__doc__ = docstring_arborescence.format(
    kind="maximum", style="spanning arborescence"
)

minimum_spanning_arborescence.__doc__ = docstring_arborescence.format(
    kind="minimum", style="spanning arborescence"
)


class ArborescenceIterator:
    """
    Iterate over all spanning arborescences of a graph in either increasing or
    decreasing cost.

    Notes
    -----
    This iterator uses the partition scheme from [1]_ (included edges,
    excluded edges and open edges). It generates minimum spanning
    arborescences using a modified Edmonds' Algorithm which respects the
    partition of edges. For arborescences with the same weight, ties are
    broken arbitrarily.

    References
    ----------
    .. [1] G.K. Janssens, K. Sörensen, An algorithm to generate all spanning
           trees in order of increasing cost, Pesquisa Operacional, 2005-08,
           Vol. 25 (2), p. 219-229,
           https://www.scielo.br/j/pope/a/XHswBwRwJyrfL88dmMwYNWp/?lang=en
    """

    @dataclass(order=True)
    class Partition:
        """
        This dataclass represents a partition and stores a dict with the edge
        data and the weight of the minimum spanning arborescence of the
        partition dict.
        """

        mst_weight: Any
        partition_dict: dict = field(compare=False)

        def __copy__(self):
            return ArborescenceIterator.Partition(
                self.mst_weight, self.partition_dict.copy()
            )

    def __init__(self, G, weight="weight", minimum=True, init_partition=None):
        """
        Initialize the iterator

        Parameters
        ----------
        G : nx.DiGraph
            The directed graph which we need to iterate trees over

        weight : String, default = "weight"
            The edge attribute used to store the weight of the edge

        minimum : bool, default = True
            Return the trees in increasing order while true and decreasing order
            while false.

        init_partition : tuple, default = None
            In the case that certain edges have to be included or excluded from
            the arborescences, `init_partition` should be in the form
            `(included_edges, excluded_edges)` where each edges is a
            `(u, v)`-tuple inside an iterable such as a list or set.

        """
        if not G.is_directed():
            raise nx.NetworkXNotImplemented("not implemented for undirected type")
        self.G = G.copy()
        self.weight = weight
        self.minimum = minimum
        self.method = (
            minimum_spanning_arborescence if minimum else maximum_spanning_arborescence
        )
        # Randomly create a key for an edge attribute to hold the partition data
        self.partition_key = (
            "ArborescenceIterators super secret partition attribute name"
        )
        if init_partition is not None:
            included_edges, excluded_edges = init_partition
            partition_dict = {}
            is_multigraph = self.G.is_multigraph()
            expected_len = 3 if is_multigraph else 2

            def _has_uv(u, v):
                try:
                    return self.G.has_edge(u, v)
                except TypeError:
                    return False

            def _has_exact_edge(e):
                if len(e) != expected_len:
                    return False
                u, v = e[0], e[1]
                if not _has_uv(u, v):
                    return False
                if not is_multigraph:
                    return True
                k = e[2]
                try:
                    return k in self.G[u][v]
                except TypeError:
                    return False

            for e in included_edges:
                if is_multigraph and len(e) == 2:
                    u, v = e[0], e[1]
                    if not _has_uv(u, v):
                        raise nx.NetworkXError(f"Included edge {e!r} is not in G.")
                    if len(self.G[u][v]) > 1:
                        raise nx.NetworkXError(
                            f"Ambiguous 2-tuple edge {e!r} in included "
                            "partition of a multigraph; specify a 3-tuple "
                            "(u, v, key)."
                        )
                    edge_key = (u, v, next(iter(self.G[u][v])))
                elif _has_exact_edge(e):
                    edge_key = (e[0], e[1], e[2]) if is_multigraph else (e[0], e[1])
                else:
                    raise nx.NetworkXError(f"Included edge {e!r} is not in G.")
                if edge_key[0] == edge_key[1]:
                    raise nx.NetworkXError(
                        f"Self-loop edge {e!r} cannot be included in an arborescence."
                    )
                partition_dict[edge_key] = nx.EdgePartition.INCLUDED

            for e in excluded_edges:
                if is_multigraph and len(e) == 2:
                    u, v = e[0], e[1]
                    keys = [(u, v, k) for k in self.G[u][v]] if _has_uv(u, v) else []
                elif _has_exact_edge(e):
                    keys = [(e[0], e[1], e[2]) if is_multigraph else (e[0], e[1])]
                else:
                    keys = []
                for edge_key in keys:
                    if partition_dict.get(edge_key) == nx.EdgePartition.INCLUDED:
                        raise nx.NetworkXError(
                            f"Edge {e!r} cannot be both included and excluded."
                        )
                    partition_dict[edge_key] = nx.EdgePartition.EXCLUDED

            self.init_partition = ArborescenceIterator.Partition(0, partition_dict)
        else:
            self.init_partition = None
        self.partition_queue = None
        self._exhausted = False

    def _select_key_precision(self):
        """Determine priority-queue weight precision mode once per iteration."""
        if self.weight is None:
            return "fast", None

        has_float = False
        has_inf_float = False
        max_abs_float = 0.0
        min_pos_float = INF
        has_int = False
        max_abs_int = 0
        min_pos_int = None
        has_fraction = False
        has_decimal = False
        has_inf_decimal = False
        dec_max_adj = None
        dec_min_exp = None
        dec_max_abs_exp = 0
        has_other = False
        edge_count = 0

        for u, v, data in self.G.edges(data=True):
            if u == v:
                continue
            orig_w = data.get(self.weight, 1)
            if _is_nan(orig_w):
                continue
            edge_count += 1
            w = _unwrap_weight(orig_w)
            tw = type(w)
            if tw is float:
                if math.isfinite(w):
                    has_float = True
                    aw = abs(w)
                    if aw > max_abs_float:
                        max_abs_float = aw
                    if 0.0 < aw < min_pos_float:
                        min_pos_float = aw
                else:
                    has_inf_float = True
            elif tw is int:
                has_int = True
                aw = abs(w)
                if aw > max_abs_int:
                    max_abs_int = aw
                if aw > 0 and (min_pos_int is None or aw < min_pos_int):
                    min_pos_int = aw
            elif isinstance(w, Fraction):
                has_fraction = True
            elif isinstance(w, Decimal):
                if w.is_finite():
                    has_decimal = True
                    if w:
                        adj = w.adjusted()
                        exp = w.as_tuple().exponent
                        if isinstance(exp, int):
                            if dec_max_adj is None or adj > dec_max_adj:
                                dec_max_adj = adj
                            if dec_min_exp is None or exp < dec_min_exp:
                                dec_min_exp = exp
                            abs_exp = max(abs(adj), abs(exp))
                            if abs_exp > dec_max_abs_exp:
                                dec_max_abs_exp = abs_exp
                elif w.is_infinite():
                    has_inf_decimal = True
            else:
                has_other = True

        (
            mode,
            dec_needed_prec,
            dec_max_adj,
            dec_min_exp,
            dec_extra_digits,
        ) = _compute_precision_plan(
            len(self.G),
            edge_count,
            has_float,
            has_inf_float,
            max_abs_float,
            min_pos_float,
            has_int,
            max_abs_int,
            min_pos_int,
            has_fraction,
            has_decimal,
            has_inf_decimal,
            dec_max_adj,
            dec_min_exp,
            dec_max_abs_exp,
            has_other,
        )
        dec_params = (
            (dec_needed_prec, dec_max_adj, dec_min_exp, dec_extra_digits)
            if mode == "dec_localctx"
            else None
        )
        return mode, dec_params

    def __iter__(self):
        """
        Returns
        -------
        ArborescenceIterator
            The iterator object for this graph
        """
        return self

    def __next__(self):
        """
        Returns
        -------
        (multi)Graph
            The spanning tree of next greatest weight, which ties broken
            arbitrarily.
        """
        if self._exhausted:
            raise StopIteration
        if self.partition_queue is None:
            queue = PriorityQueue()
            self._clear_partition(self.G)
            self._key_mode, self._dec_ctx_params = self._select_key_precision()

            # Write the initial partition if it exists.
            if self.init_partition is not None:
                self._write_partition(self.init_partition)

            if len(self.G) > 0:
                try:
                    mst = self.method(
                        self.G,
                        self.weight,
                        partition=self.partition_key,
                        preserve_attrs=True,
                    )
                except nx.NetworkXNotImplemented:
                    raise
                except nx.NetworkXException:
                    pass
                else:
                    mst_key = _exact_branching_key(
                        mst,
                        attr=self.weight,
                        minimum=self.minimum,
                        mode=self._key_mode,
                        dec_ctx_params=self._dec_ctx_params,
                    )
                    queue.put(
                        self.Partition(
                            mst_key,
                            (
                                {}
                                if self.init_partition is None
                                else self.init_partition.partition_dict
                            ),
                        )
                    )
            self.partition_queue = queue
        if self.partition_queue.empty():
            self._exhausted = True
            self.G = None
            self.partition_queue = None
            raise StopIteration

        partition = self.partition_queue.get()
        self._write_partition(partition)
        next_arborescence = self.method(
            self.G,
            self.weight,
            partition=self.partition_key,
            preserve_attrs=True,
        )
        self._partition(partition, next_arborescence)

        self._clear_partition(next_arborescence)
        return next_arborescence

    def _partition(self, partition, partition_arborescence):
        """
        Create new partitions based of the minimum spanning tree of the
        current minimum partition.

        Parameters
        ----------
        partition : Partition
            The Partition instance used to generate the current minimum spanning
            tree.
        partition_arborescence : nx.Graph
            The minimum spanning arborescence of the input partition.
        """
        # create two new partitions with the data from the input partition dict
        p1 = self.Partition(0, partition.partition_dict.copy())
        p2 = self.Partition(0, partition.partition_dict.copy())
        edges = (
            partition_arborescence.edges(keys=True)
            if self.G.is_multigraph()
            else partition_arborescence.edges()
        )
        for e in edges:
            # determine if the edge was open or included
            if e not in partition.partition_dict:
                # This is an open edge
                p1.partition_dict[e] = nx.EdgePartition.EXCLUDED
                p2.partition_dict[e] = nx.EdgePartition.INCLUDED

                try:
                    self._write_partition(p1)
                    p1_mst = self.method(
                        self.G,
                        self.weight,
                        partition=self.partition_key,
                        preserve_attrs=True,
                    )

                    p1.mst_weight = _exact_branching_key(
                        p1_mst,
                        attr=self.weight,
                        minimum=self.minimum,
                        mode=self._key_mode,
                        dec_ctx_params=self._dec_ctx_params,
                    )
                    self.partition_queue.put(p1.__copy__())
                except nx.NetworkXException:
                    pass

                p1.partition_dict = p2.partition_dict.copy()

    def _write_partition(self, partition):
        """
        Writes the desired partition into the graph to calculate the minimum
        spanning tree. Also, if one incoming edge is included, mark all others
        as excluded so that if that vertex is merged during Edmonds' algorithm
        we cannot still pick another of that vertex's included edges.

        Parameters
        ----------
        partition : Partition
            A Partition dataclass describing a partition on the edges of the
            graph.
        """
        if self.G.is_multigraph():
            for u, v, k, d in self.G.edges(keys=True, data=True):
                if (u, v, k) in partition.partition_dict:
                    d[self.partition_key] = partition.partition_dict[(u, v, k)]
                else:
                    d[self.partition_key] = nx.EdgePartition.OPEN
        else:
            for u, v, d in self.G.edges(data=True):
                if (u, v) in partition.partition_dict:
                    d[self.partition_key] = partition.partition_dict[(u, v)]
                else:
                    d[self.partition_key] = nx.EdgePartition.OPEN

        for n in self.G:
            included_count = 0
            excluded_count = 0
            for u, v, d in self.G.in_edges(nbunch=n, data=True):
                if d.get(self.partition_key) == nx.EdgePartition.INCLUDED:
                    included_count += 1
                elif d.get(self.partition_key) == nx.EdgePartition.EXCLUDED:
                    excluded_count += 1
            if included_count > 1:
                nx._clear_cache(self.G)
                raise nx.NetworkXException(
                    f"Node {n!r} cannot have more than one included incoming edge."
                )
            # Check that if there is an included edges, all other incoming ones
            # are excluded. If not fix it!
            if included_count == 1 and excluded_count != self.G.in_degree(n) - 1:
                for u, v, d in self.G.in_edges(nbunch=n, data=True):
                    if d.get(self.partition_key) != nx.EdgePartition.INCLUDED:
                        d[self.partition_key] = nx.EdgePartition.EXCLUDED

        nx._clear_cache(self.G)

    def _clear_partition(self, G):
        """
        Removes partition data from the graph
        """
        for u, v, d in G.edges(data=True):
            if self.partition_key in d:
                del d[self.partition_key]
        nx._clear_cache(G)
