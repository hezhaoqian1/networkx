"""
=================================
Travelling Salesman Problem (TSP)
=================================

Implementation of approximate algorithms
for solving and approximating the TSP problem.

Categories of algorithms which are implemented:

- Christofides (provides a 3/2-approximation of TSP)
- Greedy
- Simulated Annealing (SA)
- Threshold Accepting (TA)
- Asadpour Asymmetric Traveling Salesman Algorithm

The Travelling Salesman Problem tries to find, given the weight
(distance) between all points where a salesman has to visit, the
route so that:

- The total distance (cost) which the salesman travels is minimized.
- The salesman returns to the starting point.
- Note that for a complete graph, the salesman visits each point once.

The function `travelling_salesman_problem` allows for incomplete
graphs by finding all-pairs shortest paths, effectively converting
the problem to a complete graph problem. It calls one of the
approximate methods on that problem and then converts the result
back to the original graph using the previously found shortest paths.

TSP is an NP-hard problem in combinatorial optimization,
important in operations research and theoretical computer science.

http://en.wikipedia.org/wiki/Travelling_salesman_problem
"""

import decimal
import math
import sys
from decimal import Decimal
from fractions import Fraction
from numbers import Integral

import networkx as nx
from networkx.algorithms.tree.mst import random_spanning_tree
from networkx.utils import not_implemented_for, pairwise, py_random_state

__all__ = [
    "traveling_salesman_problem",
    "christofides",
    "asadpour_atsp",
    "greedy_tsp",
    "simulated_annealing_tsp",
    "threshold_accepting_tsp",
]


def _is_nan(x):
    if isinstance(x, Decimal):
        return x.is_nan()
    return bool(x != x)


def _is_finite(x):
    if isinstance(x, (int, Fraction)):
        return True
    if isinstance(x, Decimal):
        return x.is_finite()
    return math.isfinite(x)


def _normalize_weight(w):
    if isinstance(w, (str, bytes, bytearray, memoryview)):
        return w
    if isinstance(w, bool):
        return int(w)
    if isinstance(w, (int, Fraction, Decimal)):
        return w
    if isinstance(w, Integral):
        return int(w)
    if hasattr(w, "item") and callable(w.item):
        item = w.item()
        if isinstance(item, bool):
            return int(item)
        if isinstance(item, (int, float)):
            return item
    if isinstance(w, float) or hasattr(w, "__float__"):
        return float(w)
    return w


def _min_edge_weight(G, u, v, weight):
    if weight is None:
        return 1
    if G.is_multigraph():
        return min(
            (
                _normalize_weight(w)
                for d in G[u][v].values()
                if (w := d.get(weight, 1)) is not None and not _is_nan(w)
            ),
            default=None,
        )
    w = G[u][v].get(weight, 1)
    return None if w is None or _is_nan(w) else _normalize_weight(w)


def _cycle_cost(G, cycle, weight):
    total = 0
    for u, v in pairwise(cycle):
        w = _min_edge_weight(G, u, v, weight)
        if w is None:
            return math.inf
        total += w
    return total


def _cost_diff(a, b):
    if _is_nan(a) or _is_nan(b):
        return math.nan
    a_fin = _is_finite(a)
    b_fin = _is_finite(b)
    if not a_fin or not b_fin:
        if not a_fin and not b_fin:
            if (a > 0) == (b > 0):
                return math.nan
            return math.inf if a > 0 else -math.inf
        if not a_fin:
            return math.inf if a > 0 else -math.inf
        return -math.inf if b > 0 else math.inf
    if isinstance(a, Decimal) and isinstance(b, float):
        return a - Decimal.from_float(b)
    if isinstance(a, float) and isinstance(b, Decimal):
        return Decimal.from_float(a) - b
    return a - b


def _cost_lt(a, b):
    if _is_nan(a) or _is_nan(b):
        return False
    if isinstance(a, Decimal) and isinstance(b, float):
        return a < Decimal.from_float(b)
    if isinstance(a, float) and isinstance(b, Decimal):
        return Decimal.from_float(a) < b
    return a < b


def _cost_le(a, b):
    if _is_nan(a) or _is_nan(b):
        return False
    if isinstance(a, Decimal) and isinstance(b, float):
        return a <= Decimal.from_float(b)
    if isinstance(a, float) and isinstance(b, Decimal):
        return Decimal.from_float(a) <= b
    return a <= b


def _decay_param(value, alpha):
    if _is_nan(value) or _is_nan(alpha):
        return math.nan
    val_fin = _is_finite(value)
    alpha_fin = _is_finite(alpha)
    if not val_fin or not alpha_fin:
        if not val_fin and not alpha_fin:
            return math.inf if (value > 0) == (alpha < 0) else -math.inf
        if not val_fin:
            if alpha == 1:
                return math.nan
            return math.inf if (value > 0) == (alpha < 1) else -math.inf
        if value == 0:
            return math.nan
        return math.inf if (value > 0) == (alpha < 0) else -math.inf
    if isinstance(value, Decimal) and isinstance(alpha, float):
        return value - value * Decimal.from_float(alpha)
    if isinstance(value, float) and isinstance(alpha, Decimal):
        d_value = Decimal.from_float(value)
        return d_value - d_value * alpha
    if isinstance(value, Decimal) and isinstance(alpha, Fraction):
        return value - value * (Decimal(alpha.numerator) / Decimal(alpha.denominator))
    if isinstance(value, Fraction) and isinstance(alpha, Decimal):
        return value * (1 - Fraction(alpha))
    if isinstance(value, Fraction) and isinstance(alpha, float):
        return value * (1 - Fraction(alpha))
    if isinstance(value, float) and isinstance(alpha, Fraction):
        return Fraction(value) * (1 - alpha)
    try:
        return value - value * alpha
    except OverflowError:
        return Fraction(value) * (1 - Fraction(alpha))


def _sa_accept_prob(delta, temp):
    if _is_nan(delta) or _is_nan(temp):
        return math.nan
    if temp == 0:
        if delta > 0:
            return 0.0
        if delta < 0:
            return math.inf
        return math.nan
    delta_fin = _is_finite(delta)
    temp_fin = _is_finite(temp)
    if not delta_fin or not temp_fin:
        if not delta_fin and not temp_fin:
            return math.nan
        if not delta_fin:
            return 0.0 if (delta > 0) == (temp > 0) else math.inf
        return 1.0
    if isinstance(delta, Decimal) or isinstance(temp, Decimal):
        if isinstance(delta, Fraction) or isinstance(temp, Fraction):
            q = Fraction(delta) / Fraction(temp)
            try:
                ratio = float(q)
            except OverflowError:
                return 0.0 if q > 0 else math.inf
        else:
            d_delta = Decimal.from_float(delta) if isinstance(delta, float) else delta
            d_temp = Decimal.from_float(temp) if isinstance(temp, float) else temp
            try:
                ratio = float(d_delta / d_temp)
            except decimal.Overflow:
                if isinstance(d_delta, Decimal) and isinstance(d_temp, Decimal):
                    return 0.0 if (delta > 0) == (temp > 0) else math.inf
                q = Fraction(delta) / Fraction(temp)
                try:
                    ratio = float(q)
                except OverflowError:
                    return 0.0 if q > 0 else math.inf
    elif isinstance(delta, Fraction) or isinstance(temp, Fraction):
        q = Fraction(delta) / Fraction(temp)
        try:
            ratio = float(q)
        except OverflowError:
            return 0.0 if q > 0 else math.inf
    else:
        try:
            ratio = float(delta) / float(temp)
        except OverflowError:
            q = Fraction(delta) / Fraction(temp)
            try:
                ratio = float(q)
            except OverflowError:
                return 0.0 if q > 0 else math.inf
    try:
        return math.exp(-ratio)
    except OverflowError:
        return 0.0 if ratio > 0 else math.inf


def swap_two_nodes(soln, seed):
    """Swap two nodes in `soln` to give a neighbor solution.

    Parameters
    ----------
    soln : list of nodes
        Current cycle of nodes

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    list
        The solution after move is applied. (A neighbor solution.)

    Notes
    -----
        This function assumes that the incoming list `soln` is a cycle
        (that the first and last element are the same) and also that
        we don't want any move to change the first node in the list
        (and thus not the last node either).

        The input list is changed as well as returned. Make a copy if needed.

    See Also
    --------
        move_one_node
    """
    a, b = seed.sample(range(1, len(soln) - 1), k=2)
    soln[a], soln[b] = soln[b], soln[a]
    return soln


def move_one_node(soln, seed):
    """Move one node to another position to give a neighbor solution.

    The node to move and the position to move to are chosen randomly.
    The first and last nodes are left untouched as soln must be a cycle
    starting at that node.

    Parameters
    ----------
    soln : list of nodes
        Current cycle of nodes

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    list
        The solution after move is applied. (A neighbor solution.)

    Notes
    -----
        This function assumes that the incoming list `soln` is a cycle
        (that the first and last element are the same) and also that
        we don't want any move to change the first node in the list
        (and thus not the last node either).

        The input list is changed as well as returned. Make a copy if needed.

    See Also
    --------
        swap_two_nodes
    """
    a, b = seed.sample(range(1, len(soln) - 1), k=2)
    soln.insert(b, soln.pop(a))
    return soln


@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def christofides(G, weight="weight", tree=None):
    """Approximate a solution of the traveling salesman problem

    Compute a 3/2-approximation of the traveling salesman problem
    in a complete undirected graph using Christofides [1]_ algorithm.

    Parameters
    ----------
    G : Graph
        `G` should be a complete weighted undirected graph.
        The distance between all pairs of nodes should be included.

    weight : string, optional (default="weight")
        Edge data key corresponding to the edge weight.
        If any edge does not have this attribute the weight is set to 1.

    tree : NetworkX graph or None (default: None)
        A minimum spanning tree of G. Or, if None, the minimum spanning
        tree is computed using :func:`networkx.minimum_spanning_tree`

    Returns
    -------
    list
        List of nodes in `G` along a cycle with a 3/2-approximation of
        the minimal Hamiltonian cycle.

    References
    ----------
    .. [1] Christofides, Nicos. "Worst-case analysis of a new heuristic for
       the travelling salesman problem." No. RR-388. Carnegie-Mellon Univ
       Pittsburgh Pa Management Sciences Research Group, 1976.
    """
    if len(G) < 2:
        raise nx.NetworkXError("G must have at least two nodes.")
    if G.is_multigraph():
        H = nx.Graph()
        H.add_nodes_from(G)
        for u, nbrs in G.adj.items():
            for v in nbrs:
                if u != v and not H.has_edge(u, v):
                    w = _min_edge_weight(G, u, v, weight)
                    if w is not None:
                        H.add_edge(u, v)
                        if weight is not None:
                            H[u][v][weight] = w
        G = H
    else:
        # Remove selfloops if necessary
        loop_nodes = nx.nodes_with_selfloops(G)
        try:
            node = next(loop_nodes)
        except StopIteration:
            pass
        else:
            G = G.copy()
            G.remove_edge(node, node)
            G.remove_edges_from((n, n) for n in loop_nodes)
    # Check that G is a complete graph
    N = len(G) - 1
    # This check ignores selfloops which is what we want here.
    if any(len(nbrdict) != N for n, nbrdict in G.adj.items()):
        raise nx.NetworkXError("G must be a complete graph.")

    if tree is None:
        tree = nx.minimum_spanning_tree(G, weight=weight)
    L = G.copy()
    L.remove_nodes_from([v for v, degree in tree.degree if not (degree % 2)])
    MG = nx.MultiGraph()
    MG.add_edges_from(tree.edges)
    edges = nx.min_weight_matching(L, weight=weight)
    MG.add_edges_from(edges)
    return _shortcutting(nx.eulerian_circuit(MG))


def _shortcutting(circuit):
    """Remove duplicate nodes in the path"""
    nodes = []
    for u, v in circuit:
        if v in nodes:
            continue
        if not nodes:
            nodes.append(u)
        nodes.append(v)
    nodes.append(nodes[0])
    return nodes


@nx._dispatchable(edge_attrs="weight")
def traveling_salesman_problem(
    G, weight="weight", nodes=None, cycle=True, method=None, **kwargs
):
    """Find the shortest path in `G` connecting specified nodes

    This function allows approximate solution to the traveling salesman
    problem on networks that are not complete graphs and/or where the
    salesman does not need to visit all nodes.

    This function proceeds in two steps. First, it creates a complete
    graph using the all-pairs shortest_paths between nodes in `nodes`.
    Edge weights in the new graph are the lengths of the paths
    between each pair of nodes in the original graph.
    Second, an algorithm (default: `christofides` for undirected and
    `asadpour_atsp` for directed) is used to approximate the minimal Hamiltonian
    cycle on this new graph. The available algorithms are:

     - christofides
     - greedy_tsp
     - simulated_annealing_tsp
     - threshold_accepting_tsp
     - asadpour_atsp

    Once the Hamiltonian Cycle is found, this function post-processes to
    accommodate the structure of the original graph. If `cycle` is ``False``,
    the biggest weight edge is removed to make a Hamiltonian path.
    Then each edge on the new complete graph used for that analysis is
    replaced by the shortest_path between those nodes on the original graph.
    If the input graph `G` includes edges with weights that do not adhere to
    the triangle inequality, such as when `G` is not a complete graph (i.e
    length of non-existent edges is infinity), then the returned path may
    contain some repeating nodes (other than the starting node).

    Parameters
    ----------
    G : NetworkX graph
        A possibly weighted graph

    nodes : collection of nodes (default=G.nodes)
        collection (list, set, etc.) of nodes to visit

    weight : string, optional (default="weight")
        Edge data key corresponding to the edge weight.
        If any edge does not have this attribute the weight is set to 1.

    cycle : bool (default: True)
        Indicates whether a cycle should be returned, or a path.
        Note: the cycle is the approximate minimal cycle.
        The path simply removes the biggest edge in that cycle.

    method : function (default: None)
        A function that returns a cycle on all nodes and approximates
        the solution to the traveling salesman problem on a complete
        graph. The returned cycle is then used to find a corresponding
        solution on `G`. `method` should be callable; take inputs
        `G`, and `weight`; and return a list of nodes along the cycle.

        Provided options include :func:`christofides`, :func:`greedy_tsp`,
        :func:`simulated_annealing_tsp` and :func:`threshold_accepting_tsp`.

        If `method is None`: use :func:`christofides` for undirected `G` and
        :func:`asadpour_atsp` for directed `G`.

    **kwargs : dict
        Other keyword arguments to be passed to the `method` function passed in.

    Returns
    -------
    list
        List of nodes in `G` along a path with an approximation of the minimal
        path through `nodes`.

    Raises
    ------
    NetworkXError
        If `G` is a directed graph it has to be strongly connected or the
        complete version cannot be generated.

    Examples
    --------
    >>> tsp = nx.approximation.traveling_salesman_problem
    >>> G = nx.cycle_graph(9)
    >>> G[4][5]["weight"] = 5  # all other weights are 1
    >>> tsp(G, nodes=[3, 6])
    [3, 2, 1, 0, 8, 7, 6, 7, 8, 0, 1, 2, 3]
    >>> path = tsp(G, cycle=False)
    >>> path in ([4, 3, 2, 1, 0, 8, 7, 6, 5], [5, 6, 7, 8, 0, 1, 2, 3, 4])
    True

    While no longer required, you can still build (curry) your own function
    to provide parameter values to the methods.

    >>> SA_tsp = nx.approximation.simulated_annealing_tsp
    >>> method = lambda G, weight: SA_tsp(G, "greedy", weight=weight, temp=500)
    >>> path = tsp(G, cycle=False, method=method)
    >>> path in ([4, 3, 2, 1, 0, 8, 7, 6, 5], [5, 6, 7, 8, 0, 1, 2, 3, 4])
    True

    Otherwise, pass other keyword arguments directly into the tsp function.

    >>> path = tsp(
    ...     G,
    ...     cycle=False,
    ...     method=nx.approximation.simulated_annealing_tsp,
    ...     init_cycle="greedy",
    ...     temp=500,
    ... )
    >>> path in ([4, 3, 2, 1, 0, 8, 7, 6, 5], [5, 6, 7, 8, 0, 1, 2, 3, 4])
    True
    """
    if method is None:
        if G.is_directed():
            method = asadpour_atsp
        else:
            method = christofides
    if nodes is None:
        nodes = list(G.nodes)
    else:
        nodes = list(dict.fromkeys(nodes))
        for u in nodes:
            if u not in G:
                raise nx.NodeNotFound(f"Node {u} is not in G")

    if len(nodes) == 0:
        return []
    if len(nodes) == 1:
        return list(nodes)

    if G.is_directed():
        # If visiting all nodes, G must be strongly connected
        if len(nodes) == len(G) and not nx.is_strongly_connected(G):
            raise nx.NetworkXError("G is not strongly connected")
        GG = nx.DiGraph()
    else:
        GG = nx.Graph()

    dist = {}
    path = {}
    for n, (d, p) in nx.all_pairs_dijkstra(G, weight=weight):
        dist[n] = d
        path[n] = p

    weight_key = weight if isinstance(weight, str) else "weight"
    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            if v not in dist[u]:
                msg = (
                    "G is not strongly connected"
                    if G.is_directed()
                    else "G is not connected"
                )
                raise nx.NetworkXError(msg)
            # Ensure that the weight attribute on GG has the
            # same name as the input graph
            GG.add_edge(u, v)
            GG[u][v][weight_key] = dist[u][v]

    best_GG = method(GG, weight=weight_key, **kwargs)
    if len(best_GG) > 1 and best_GG[0] != best_GG[-1]:
        best_GG = list(best_GG) + [best_GG[0]]

    if not cycle and len(best_GG) > 1:
        # find and remove the biggest edge
        (u, v) = max(pairwise(best_GG), key=lambda x: dist[x[0]][x[1]])
        pos = best_GG.index(u) + 1
        while best_GG[pos] != v:
            pos = best_GG.index(u, pos) + 1
        best_GG = best_GG[pos:-1] + best_GG[:pos]

    if not best_GG:
        return []
    best_path = []
    for u, v in pairwise(best_GG):
        best_path.extend(path[u][v][:-1])
    best_path.append(best_GG[-1])
    return best_path


@not_implemented_for("undirected")
@py_random_state(2)
@nx._dispatchable(edge_attrs="weight", mutates_input=True)
def asadpour_atsp(G, weight="weight", seed=None, source=None):
    """
    Returns an approximate solution to the traveling salesman problem.

    This approximate solution is one of the best known approximations for the
    asymmetric traveling salesman problem developed by Asadpour et al,
    [1]_. The algorithm first solves the Held-Karp relaxation to find a lower
    bound for the weight of the cycle. Next, it constructs an exponential
    distribution of undirected spanning trees where the probability of an
    edge being in the tree corresponds to the weight of that edge using a
    maximum entropy rounding scheme. Next we sample that distribution
    $2 \\lceil \\ln n \\rceil$ times and save the minimum sampled tree once the
    direction of the arcs is added back to the edges. Finally, we augment
    then short circuit that graph to find the approximate tour for the
    salesman.

    Parameters
    ----------
    G : nx.DiGraph
        The graph should be a complete weighted directed graph. The
        distance between all paris of nodes should be included and the triangle
        inequality should hold. That is, the direct edge between any two nodes
        should be the path of least cost.

    weight : string, optional (default="weight")
        Edge data key corresponding to the edge weight.
        If any edge does not have this attribute the weight is set to 1.

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    source : node label (default=`None`)
        If given, return the cycle starting and ending at the given node.

    Returns
    -------
    cycle : list of nodes
        Returns the cycle (list of nodes) that a salesman can follow to minimize
        the total weight of the trip.

    Raises
    ------
    NetworkXError
        If `G` is not complete or has less than two nodes, the algorithm raises
        an exception.

    NetworkXError
        If `source` is not `None` and is not a node in `G`, the algorithm raises
        an exception.

    NetworkXNotImplemented
        If `G` is an undirected graph.

    References
    ----------
    .. [1] A. Asadpour, M. X. Goemans, A. Madry, S. O. Gharan, and A. Saberi,
       An o(log n/log log n)-approximation algorithm for the asymmetric
       traveling salesman problem, Operations research, 65 (2017),
       pp. 1043–1061

    Examples
    --------
    >>> import networkx as nx
    >>> import networkx.algorithms.approximation as approx
    >>> G = nx.complete_graph(3, create_using=nx.DiGraph)
    >>> nx.set_edge_attributes(
    ...     G,
    ...     {(0, 1): 2, (1, 2): 2, (2, 0): 2, (0, 2): 1, (2, 1): 1, (1, 0): 1},
    ...     "weight",
    ... )
    >>> tour = approx.asadpour_atsp(G, source=0)
    >>> tour
    [0, 2, 1, 0]
    """
    from math import ceil, exp
    from math import log as ln

    # Check that G is a complete graph
    N = len(G) - 1
    if N < 1:
        raise nx.NetworkXError("G must have at least two nodes")
    # This check ignores selfloops which is what we want here.
    if any(len(nbrdict) - (n in nbrdict) != N for n, nbrdict in G.adj.items()):
        raise nx.NetworkXError("G is not a complete DiGraph")
    # Check that the source vertex, if given, is in the graph
    if source is not None and source not in G.nodes:
        raise nx.NetworkXError("Given source node not in G.")
    # handle 2 node case
    if N == 1:
        if source is None:
            return list(G)
        return [source, next(n for n in G if n != source)]

    opt_hk, z_star = held_karp_ascent(G, weight)

    # Test to see if the ascent method found an integer solution or a fractional
    # solution. If it is integral then z_star is a nx.Graph, otherwise it is
    # a dict
    if not isinstance(z_star, dict):
        # Here we are using the shortcutting method to go from the list of edges
        # returned from eulerian_circuit to a list of nodes
        return _shortcutting(nx.eulerian_circuit(z_star, source=source))

    # Create the undirected support of z_star
    z_support = nx.MultiGraph()
    for u, v in z_star:
        if (u, v) not in z_support.edges:
            w_uv = _min_edge_weight(G, u, v, weight)
            w_vu = _min_edge_weight(G, v, u, weight)
            if w_uv is None:
                edge_weight = math.inf if w_vu is None else w_vu
            elif w_vu is None:
                edge_weight = w_uv
            else:
                edge_weight = min(w_uv, w_vu)
            if weight is None:
                z_support.add_edge(u, v)
            else:
                z_support.add_edge(u, v, **{weight: edge_weight})

    # Create the exponential distribution of spanning trees
    gamma = spanning_tree_distribution(z_support, z_star)

    # Write the lambda values to the edges of z_support under a distinct key
    z_support = nx.Graph(z_support)
    lambda_key = "_asadpour_lambda"
    while lambda_key == weight:
        lambda_key += "_"
    lambda_dict = {
        (u, v): exp(gamma[(u, v)] if (u, v) in gamma else gamma[(v, u)])
        for u, v in z_support.edges()
    }
    nx.set_edge_attributes(z_support, lambda_dict, lambda_key)
    del gamma, lambda_dict

    # Sample 2 * ceil( ln(n) ) spanning trees and record the minimum one
    minimum_sampled_tree = None
    minimum_sampled_tree_weight = math.inf
    for _ in range(2 * ceil(ln(G.number_of_nodes()))):
        sampled_tree = random_spanning_tree(z_support, lambda_key, seed=seed)
        sampled_tree_weight = sum(
            1 if weight is None else z_support[u][v][weight]
            for u, v in sampled_tree.edges()
        )
        if (
            minimum_sampled_tree is None
            or sampled_tree_weight < minimum_sampled_tree_weight
        ):
            minimum_sampled_tree = sampled_tree.copy()
            minimum_sampled_tree_weight = sampled_tree_weight

    if minimum_sampled_tree is None:
        raise nx.NetworkXError("Unable to sample spanning tree from z_support.")

    # Orient the edges in that tree to keep the cost of the tree the same.
    t_star = nx.MultiDiGraph()
    for u, v in minimum_sampled_tree.edges():
        w_uv = _min_edge_weight(G, u, v, weight)
        w_vu = _min_edge_weight(G, v, u, weight)
        if w_vu is None or (w_uv is not None and w_uv <= w_vu):
            if weight is None:
                t_star.add_edge(u, v)
            else:
                t_star.add_edge(u, v, **{weight: math.inf if w_uv is None else w_uv})
        else:
            if weight is None:
                t_star.add_edge(v, u)
            else:
                t_star.add_edge(v, u, **{weight: w_vu})

    # Find the node demands needed to neutralize the flow of t_star in G
    node_demands = {n: t_star.out_degree(n) - t_star.in_degree(n) for n in t_star}
    flow_G = nx.DiGraph()
    for n, demand in node_demands.items():
        flow_G.add_node(n, demand=demand)
    for u, v, d in G.edges(data=True):
        if u != v:
            w = 1 if weight is None else d.get(weight, 1)
            if w is not None and not _is_nan(w):
                w = _normalize_weight(w)
                if _is_finite(w):
                    if not flow_G.has_edge(u, v) or w < flow_G[u][v]["weight"]:
                        flow_G.add_edge(u, v, weight=w)

    # Scale finite IEEE-754 float costs to exact Python ints via dyadic scaling
    # so network_simplex does not suffer floating-point pivoting instability.
    has_float = False
    all_int_float = True
    for _, _, d in flow_G.edges(data=True):
        w = d["weight"]
        if isinstance(w, float) and math.isfinite(w):
            has_float = True
        elif not isinstance(w, int):
            all_int_float = False
    if has_float and all_int_float:
        ratios = {}
        max_shift = 0
        for u, v, d in flow_G.edges(data=True):
            w = d["weight"]
            if isinstance(w, float):
                num, den = w.as_integer_ratio()
                shift = den.bit_length() - 1
                ratios[(u, v)] = (num, shift)
                if shift > max_shift:
                    max_shift = shift
        for u, v, d in flow_G.edges(data=True):
            w = d["weight"]
            if isinstance(w, float):
                num, shift = ratios[(u, v)]
                d["weight"] = num << (max_shift - shift)
            else:
                d["weight"] = w << max_shift

    # Find the min_cost_flow
    flow_dict = nx.min_cost_flow(flow_G, demand="demand", weight="weight")

    # Build the flow into t_star
    for u, values in flow_dict.items():
        for v, flow in values.items():
            if flow > 0:
                for _ in range(flow):
                    t_star.add_edge(u, v)

    # Return the shortcut eulerian circuit
    circuit = nx.eulerian_circuit(t_star, source=source)
    return _shortcutting(circuit)


@nx._dispatchable(edge_attrs="weight", mutates_input=True, returns_graph=True)
def held_karp_ascent(G, weight="weight"):
    """
    Minimizes the Held-Karp relaxation of the TSP for `G`

    Solves the Held-Karp relaxation of the input complete digraph and scales
    the output solution for use in the Asadpour [1]_ ASTP algorithm.

    The Held-Karp relaxation defines the lower bound for solutions to the
    ATSP, although it does return a fractional solution. This is used in the
    Asadpour algorithm as an initial solution which is later rounded to a
    integral tree within the spanning tree polytopes. This function solves
    the relaxation with the branch and bound method in [2]_.

    Parameters
    ----------
    G : nx.DiGraph
        The graph should be a complete weighted directed graph.
        The distance between all paris of nodes should be included.

    weight : string, optional (default="weight")
        Edge data key corresponding to the edge weight.
        If any edge does not have this attribute the weight is set to 1.

    Returns
    -------
    OPT : float
        The cost for the optimal solution to the Held-Karp relaxation
    z : dict or nx.Graph
        A symmetrized and scaled version of the optimal solution to the
        Held-Karp relaxation for use in the Asadpour algorithm.

        If an integral solution is found, then that is an optimal solution for
        the ATSP problem and that is returned instead.

    References
    ----------
    .. [1] A. Asadpour, M. X. Goemans, A. Madry, S. O. Gharan, and A. Saberi,
       An o(log n/log log n)-approximation algorithm for the asymmetric
       traveling salesman problem, Operations research, 65 (2017),
       pp. 1043–1061

    .. [2] M. Held, R. M. Karp, The traveling-salesman problem and minimum
           spanning trees, Operations Research, 1970-11-01, Vol. 18 (6),
           pp.1138-1162
    """
    import numpy as np
    import scipy as sp

    if len(G) < 2:
        raise nx.NetworkXError("G must have at least two nodes")

    if len(G) == 2:
        u, v = G.nodes()
        if not (G.has_edge(u, v) and G.has_edge(v, u)):
            raise nx.NetworkXError("G is not a complete DiGraph")
        w_uv = _min_edge_weight(G, u, v, weight)
        w_vu = _min_edge_weight(G, v, u, weight)
        if w_uv is None or w_vu is None or not (_is_finite(w_uv) and _is_finite(w_vu)):
            raise nx.NetworkXError("No minimum 1-arborescence found in G.")
        tour = nx.DiGraph()
        if weight is None:
            tour.add_edge(u, v)
            tour.add_edge(v, u)
        else:
            tour.add_edge(u, v, **{weight: w_uv})
            tour.add_edge(v, u, **{weight: w_vu})
        return float(w_uv + w_vu), tour

    w_key = weight if weight is not None else "_held_karp_weight"

    # Build a working copy without self-loops, hidden (weight=None / NaN), or
    # unreachable (+inf) edges so the input graph G is never mutated.
    H = nx.DiGraph()
    H.add_nodes_from(G)
    original_edge_weights = {}
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        w = 1 if weight is None else d.get(weight, 1)
        if w is None or _is_nan(w):
            continue
        w = _normalize_weight(w)
        if not _is_finite(w):
            if w < 0:
                raise nx.NetworkXError(
                    "Held-Karp LP is unbounded (negative infinite edge weight)."
                )
            continue
        if (u, v) not in original_edge_weights or w < original_edge_weights[(u, v)]:
            original_edge_weights[(u, v)] = w
            H.add_edge(u, v, **{w_key: w})

    # Promote mixed Decimal+int or Fraction+int edge weights consistently so
    # rational/decimal dual steps never degrade to float or raise TypeError.
    has_float = any(isinstance(w, float) for w in original_edge_weights.values())
    has_decimal = any(isinstance(w, Decimal) for w in original_edge_weights.values())
    has_fraction = any(isinstance(w, Fraction) for w in original_edge_weights.values())
    use_decimal = has_decimal and not has_float and not has_fraction
    use_fraction = has_fraction and not has_float and not has_decimal
    if use_decimal:
        for (u, v), w in original_edge_weights.items():
            if isinstance(w, int):
                dw = Decimal(w)
                original_edge_weights[(u, v)] = dw
                H[u][v][w_key] = dw
        pi_dict = {n: Decimal(0) for n in H}
    elif use_fraction:
        for (u, v), w in original_edge_weights.items():
            if isinstance(w, int):
                fw = Fraction(w)
                original_edge_weights[(u, v)] = fw
                H[u][v][w_key] = fw
        pi_dict = {n: Fraction(0) for n in H}
    else:
        pi_dict = {n: 0 for n in H}

    # For extreme float weights near sys.float_info.max (e.g. +/-1e308), apply
    # an exact power-of-2 exponent shift so intermediate sums, dual variables,
    # and arborescence weights never overflow float64 without mantissa loss.
    unscaled_edge_weights = original_edge_weights
    exp_shift = 0
    if has_float and not use_decimal and not use_fraction:
        max_abs_w = max(
            (abs(w) for w in original_edge_weights.values() if isinstance(w, float)),
            default=0.0,
        )
        if max_abs_w > sys.float_info.max / (64 * len(H)):
            exp_shift = max(16, int(math.ceil(math.log2(len(H)))) + 8)
            unscaled_edge_weights = dict(original_edge_weights)
            for (u, v), w in unscaled_edge_weights.items():
                sw = math.ldexp(float(w), -exp_shift)
                original_edge_weights[(u, v)] = sw
                H[u][v][w_key] = sw

    # Cache numeric-category flags once original_edge_weights is finalized;
    # pi_has_float / pi_has_decimal are updated in O(1) per entry on pi updates.
    orig_has_float = any(isinstance(w, float) for w in original_edge_weights.values())
    orig_has_decimal = any(
        isinstance(w, Decimal) for w in original_edge_weights.values()
    )
    pi_has_float = False
    pi_has_decimal = use_decimal

    # Map each node to its index, even for non-integer node labels.
    nodes_list = list(H)
    node_pos = {u: i for i, u in enumerate(nodes_list)}
    n_root = nodes_list[0]
    finite_edges = list(H.edges())

    # Any feasible Held-Karp LP solution must traverse every proper cut in both
    # directions, so the finite-weight subgraph must be strongly connected.
    if not nx.is_strongly_connected(H):
        raise nx.NetworkXError("Held-Karp LP is infeasible (no valid tour).")

    def _sum_weights(vals):
        if use_decimal or use_fraction:
            return sum(vals)
        items = list(vals)
        if not items:
            return 0
        if any(isinstance(x, float) for x in items):
            try:
                return math.fsum(items)
            except OverflowError:
                if all(math.isfinite(x) for x in items):
                    exact = sum((Fraction(x) for x in items), Fraction(0))
                    try:
                        return float(exact)
                    except OverflowError:
                        return math.inf if exact > 0 else -math.inf
                return sum(items)
            except ValueError:
                return math.nan
        return sum(items)

    pred_bound = _sum_weights(
        max(original_edge_weights[(u, v)] for u in H.predecessors(v)) for v in H
    )
    succ_bound = _sum_weights(
        max(original_edge_weights[(u, v)] for v in H.successors(u)) for u in H
    )
    if pred_bound <= succ_bound:
        dual_upper_bound = pred_bound
        dual_upper_scale = sum(
            max(abs(original_edge_weights[(u, v)]) for u in H.predecessors(v))
            for v in H
        )
    else:
        dual_upper_bound = succ_bound
        dual_upper_scale = sum(
            max(abs(original_edge_weights[(u, v)]) for v in H.successors(u)) for u in H
        )

    def _tol_value(scale, rel_tol, extra=None):
        if _is_nan(scale):
            return 0
        if (
            orig_has_float
            or pi_has_float
            or (extra is not None and isinstance(extra, float))
        ):
            if not _is_finite(scale):
                return rel_tol * sys.float_info.max
            return rel_tol * scale
        if (
            orig_has_decimal
            or pi_has_decimal
            or (extra is not None and isinstance(extra, Decimal))
        ):
            ctx = decimal.getcontext()
            guard = 4 if rel_tol <= 1e-11 else 7
            exp = max(1, ctx.prec - guard)
            if not _is_finite(scale):
                return Decimal(1).scaleb(ctx.Emax - exp)
            return Decimal(1).scaleb(-exp) * scale
        return 0

    def _arb_key(arb):
        return tuple(sorted((node_pos[u], node_pos[v]) for u, v in arb.edges()))

    def _min_1_arborescence(weight_fn):
        """Find a single minimum-weight finite 1-arborescence of H under weight_fn."""
        in_to_root = [(u, n_root) for u, v in finite_edges if v == n_root]
        if not in_to_root:
            return None, None
        other_nodes = [u for u in H if u != n_root]
        inner_edges = [(u, v) for u, v in finite_edges if u != n_root and v != n_root]
        best_weight = None
        best_key = None
        best_arb = None
        for _, r in ((u, v) for u, v in finite_edges if u == n_root):
            in_candidates = [u for u, _ in in_to_root if u != r]
            if not in_candidates:
                continue
            out_w = weight_fn(n_root, r)
            if not _is_finite(out_w):
                continue
            in_scored = []
            for u_in in in_candidates:
                w_in = weight_fn(u_in, n_root)
                if _is_finite(w_in):
                    in_scored.append((w_in, node_pos[u_in], u_in))
            if not in_scored:
                continue
            in_w, _, u_in_best = min(in_scored)

            G_r = nx.DiGraph()
            G_r.add_nodes_from(other_nodes)
            for u, v in inner_edges:
                if v == r:
                    continue
                w_e = weight_fn(u, v)
                if _is_finite(w_e):
                    G_r.add_edge(u, v, _w=w_e)
            if len(nx.descendants(G_r, r)) != len(other_nodes) - 1:
                continue
            arb = nx.minimum_spanning_arborescence(G_r, attr="_w")
            arb.add_edge(n_root, r, _w=out_w)
            arb.add_edge(u_in_best, n_root, _w=in_w)
            total = _sum_weights(weight_fn(u, v) for u, v in arb.edges())
            if not _is_finite(total):
                continue
            key = _arb_key(arb)
            if (
                best_arb is None
                or total < best_weight
                or (total == best_weight and key < best_key)
            ):
                best_weight = total
                best_key = key
                best_arb = arb
        return best_weight, best_arb

    def _edge_scale(u, v):
        orig = original_edge_weights[(u, v)]
        p = pi_dict[u]
        if not (_is_finite(orig) and _is_finite(p)):
            return 0
        return abs(orig) + abs(p)

    def k_pi():
        """
        Find the set of minimum 1-Arborescences for H at point pi.

        Returns
        -------
        list
            The canonically ordered list of minimum 1-Arborescences
        """
        candidates = []
        minimum_1_arborescence_weight = None
        minimum_1_arborescence_scale = 0

        # n_root is node '1' in the Held and Karp paper
        n = n_root
        other_nodes = [u for u in nodes_list if u != n]
        out_candidates = [
            (v, d[w_key], _edge_scale(n, v))
            for _, v, d in H.edges(n, data=True)
            if _is_finite(d[w_key])
        ]
        in_all = [
            (u, n, d[w_key], _edge_scale(u, n))
            for u, _, d in H.in_edges(n, data=True)
            if _is_finite(d[w_key])
        ]
        if not out_candidates or not in_all:
            return []

        pi_scale = max((abs(p) for p in pi_dict.values()), default=0)

        def _tol(scale):
            return _tol_value(scale, 1e-12)

        # Evaluate roots ordered by their (out_w + min_in_w) lower bound so
        # minimum_1_arborescence_weight is tight immediately.
        root_entries = []
        for root, out_w, out_scale in out_candidates:
            in_edges = [e for e in in_all if e[0] != root]
            if not in_edges:
                continue
            _, _, min_in_w, min_in_scale = min(in_edges, key=lambda x: x[2])
            min_edges = [
                (u, v, w, e_scale)
                for u, v, w, e_scale in in_edges
                if w <= min_in_w + _tol(max(min_in_scale, e_scale))
            ]
            max_min_in_scale = max(e_scale for _, _, _, e_scale in min_edges)
            root_entries.append(
                (
                    _sum_weights([out_w, min_in_w]),
                    node_pos[root],
                    root,
                    out_w,
                    out_scale,
                    min_in_w,
                    max_min_in_scale,
                    min_edges,
                )
            )
        root_entries.sort(key=lambda x: (x[0], x[1]))

        inner_edges = [
            (u, v, d[w_key])
            for u, v, d in H.edges(data=True)
            if u != n and v != n and _is_finite(d[w_key])
        ]

        for (
            _,
            _,
            root,
            out_w,
            out_scale,
            min_in_w,
            max_min_in_scale,
            min_edges,
        ) in root_entries:
            G_r = nx.DiGraph()
            G_r.add_nodes_from(other_nodes)
            for u, v, w in inner_edges:
                if v != root:
                    G_r.add_edge(u, v, **{w_key: w})
            if len(nx.descendants(G_r, root)) != len(other_nodes) - 1:
                continue
            if minimum_1_arborescence_weight is not None:
                try:
                    mst_arb = nx.minimum_spanning_arborescence(G_r, attr=w_key)
                except nx.NetworkXException:
                    continue
                mst_w = _sum_weights(w for _, _, w in mst_arb.edges(data=w_key))
                if _is_finite(mst_w):
                    mst_scale = sum(_edge_scale(u, v) for u, v in mst_arb.edges())
                    mst_break_scale = max(
                        minimum_1_arborescence_scale,
                        mst_scale + out_scale + max_min_in_scale + 4 * pi_scale,
                    )
                    if _sum_weights([mst_w, out_w, min_in_w]) > (
                        minimum_1_arborescence_weight + _tol(mst_break_scale)
                    ):
                        continue
            try:
                arb_iter = iter(nx.ArborescenceIterator(G_r, weight=w_key))
            except nx.NetworkXException:
                continue

            for arb in arb_iter:
                arb_weight = _sum_weights(w for _, _, w in arb.edges(data=w_key))
                if _is_nan(arb_weight):
                    continue
                if not _is_finite(arb_weight) and arb_weight > 0:
                    break
                arb_scale = sum(_edge_scale(u, v) for u, v in arb.edges())
                if minimum_1_arborescence_weight is not None and _is_finite(arb_weight):
                    break_scale = max(
                        minimum_1_arborescence_scale,
                        arb_scale + out_scale + max_min_in_scale + 4 * pi_scale,
                    )
                    if _sum_weights([arb_weight, out_w, min_in_w]) > (
                        minimum_1_arborescence_weight + _tol(break_scale)
                    ):
                        break
                arb.add_edge(n, root, **{w_key: out_w})
                arb_scale_with_out = arb_scale + out_scale

                for u, v, w, e_scale in min_edges:
                    new_arb = arb.copy()
                    new_arb.add_edge(u, v, **{w_key: w})
                    new_arb_weight = _sum_weights(
                        ew for _, _, ew in new_arb.edges(data=w_key)
                    )
                    new_arb_scale = arb_scale_with_out + e_scale
                    if not _is_finite(new_arb_weight):
                        continue
                    if minimum_1_arborescence_weight is None:
                        candidates = [(new_arb_weight, new_arb_scale, new_arb)]
                        minimum_1_arborescence_weight = new_arb_weight
                        minimum_1_arborescence_scale = new_arb_scale
                    else:
                        cur_tol = _tol(max(minimum_1_arborescence_scale, new_arb_scale))
                        if new_arb_weight < minimum_1_arborescence_weight - cur_tol:
                            candidates = [(new_arb_weight, new_arb_scale, new_arb)]
                            minimum_1_arborescence_weight = new_arb_weight
                            minimum_1_arborescence_scale = new_arb_scale
                        elif new_arb_weight <= minimum_1_arborescence_weight + cur_tol:
                            candidates.append((new_arb_weight, new_arb_scale, new_arb))
                            if new_arb_weight < minimum_1_arborescence_weight:
                                minimum_1_arborescence_weight = new_arb_weight
                                minimum_1_arborescence_scale = new_arb_scale

        if not candidates:
            return []
        best = {}
        for arb_w, cand_scale, arb in candidates:
            if arb_w <= minimum_1_arborescence_weight + _tol(
                max(minimum_1_arborescence_scale, cand_scale)
            ):
                key = _arb_key(arb)
                if key not in best:
                    best[key] = arb
        return [best[key] for key in sorted(best)]

    def direction_of_ascent():
        """
        Find the direction of ascent at point pi.

        See [1]_ for more information.

        Returns
        -------
        dict
            A mapping from the nodes of the graph which represents the direction
            of ascent.

        References
        ----------
        .. [1] M. Held, R. M. Karp, The traveling-salesman problem and minimum
           spanning trees, Operations Research, 1970-11-01, Vol. 18 (6),
           pp.1138-1162
        """
        # 1. Set d equal to the zero n-vector.
        d = {n: 0 for n in H}
        # 2. Find a 1-Arborescence T^k such that k is in K(pi, d).
        minimum_1_arborescences = k_pi()
        if not minimum_1_arborescences:
            raise nx.NetworkXError("No minimum 1-arborescence found in G.")
        while True:
            # Reduce K(pi) to K(pi, d)
            # Find the arborescences in K(pi) which increase the least in
            # direction d
            min_k_d_weight = None
            min_k_ds = []
            for arborescence in minimum_1_arborescences:
                weighted_cost = sum(d[n] * (deg - 2) for n, deg in arborescence.degree)
                if min_k_d_weight is None or weighted_cost < min_k_d_weight:
                    min_k_d_weight = weighted_cost
                    min_k_ds = [arborescence]
                elif weighted_cost == min_k_d_weight:
                    min_k_ds.append(arborescence)

            if not min_k_ds:
                raise nx.NetworkXError("No minimum 1-arborescence found in G.")

            # 3. If sum of d_i * v_{i, k} is greater than zero, terminate
            if min_k_d_weight > 0:
                return d, min_k_ds
            # 4. d_i = d_i + v_{i, k}
            for n, deg in min_k_ds[0].degree:
                d[n] += deg - 2
            # Check that we do not need to terminate because the direction
            # of ascent does not exist. This is done with linear
            # programming.
            c = np.full(len(minimum_1_arborescences), -1, dtype=int)
            a_eq = np.empty((len(H) + 1, len(minimum_1_arborescences)), dtype=int)
            b_eq = np.zeros(len(H) + 1, dtype=int)
            b_eq[len(H)] = 1
            for arb_count, arborescence in enumerate(minimum_1_arborescences):
                for n, deg in arborescence.degree:
                    a_eq[node_pos[n]][arb_count] = deg - 2
                a_eq[len(H)][arb_count] = 1
            program_result = sp.optimize.linprog(
                c, A_eq=a_eq, b_eq=b_eq, method="highs-ds"
            )
            # If the constants exist, then the direction of ascent doesn't
            if program_result.success:
                # There is no direction of ascent
                return None, minimum_1_arborescences

            # 5. GO TO 2

    def find_epsilon(k, d):
        """
        Given the direction of ascent at pi, find the maximum distance we can go
        in that direction.

        Parameters
        ----------
        k : set
            The set of 1-arborescences which have the minimum rate of increase
            in the direction of ascent

        d : dict
            The direction of ascent

        Returns
        -------
        float or None
            The distance we can travel in direction `d`, or None if unbounded
            by single-edge exchanges.
        """
        min_epsilon = None
        for e_u, e_v, e_w in H.edges(data=w_key):
            if (e_u, e_v) in k.edges or not _is_finite(e_w):
                continue
            # Now, I have found a condition which MUST be true for the edges to
            # be a valid substitute. The edge in the graph which is the
            # substitute is the one with the same terminated end. This can be
            # checked rather simply.
            #
            # Find the edge within k which is the substitute. Because k is a
            # 1-arborescence, we know that they is only one such edges
            # leading into every vertex.
            if len(k.in_edges(e_v, data=w_key)) > 1:
                raise Exception
            sub_u, sub_v, sub_w = next(iter(k.in_edges(e_v, data=w_key)))
            if d[e_u] >= d[sub_u]:
                continue
            edge_scale = _edge_scale(e_u, e_v) + _edge_scale(sub_u, sub_v)
            edge_tol = _tol_value(edge_scale, 1e-12)
            if e_w <= sub_w + edge_tol:
                continue
            k.add_edge(e_u, e_v, **{w_key: e_w})
            k.remove_edge(sub_u, sub_v)
            if (
                max(deg for _, deg in k.in_degree()) <= 1
                and len(H) == k.number_of_edges()
                and nx.is_weakly_connected(k)
            ):
                # Ascent method calculation
                epsilon = (sub_w - e_w) / (d[e_u] - d[sub_u])
                if epsilon > 0 and (min_epsilon is None or epsilon < min_epsilon):
                    min_epsilon = epsilon
            # Revert to the original graph
            k.remove_edge(e_u, e_v)
            k.add_edge(sub_u, sub_v, **{w_key: sub_w})

        return min_epsilon

    seen_arbs = {}

    def _record_arb(arb):
        key = _arb_key(arb)
        if key not in seen_arbs:
            seen_arbs[key] = tuple(arb.degree(u) - 2 for u in nodes_list)
            return True
        return False

    def _exact_rref_solve(rows, n_vars, free_vals=None):
        pivots = []
        for coeffs, rhs in rows:
            c = list(coeffs)
            r = rhs
            for pcol, pc, pr in pivots:
                factor = c[pcol]
                if factor != 0:
                    for j in range(pcol, n_vars):
                        c[j] -= factor * pc[j]
                    r -= factor * pr
            pcol = next((j for j in range(n_vars) if c[j] != 0), None)
            if pcol is None:
                continue
            inv = Fraction(1) / c[pcol]
            for j in range(pcol, n_vars):
                c[j] *= inv
            r *= inv
            for i in range(len(pivots)):
                opcol, opc, opr = pivots[i]
                factor = opc[pcol]
                if factor != 0:
                    for j in range(pcol, n_vars):
                        opc[j] -= factor * c[j]
                    opr -= factor * r
                    pivots[i] = (opcol, opc, opr)
            pivots.append((pcol, c, r))
            if len(pivots) == n_vars:
                break
        sol = [Fraction(0)] * n_vars
        pivot_cols = {pcol for pcol, _, _ in pivots}
        if free_vals is not None:
            for j in range(n_vars):
                if j not in pivot_cols:
                    sol[j] = free_vals[j]
        for pcol, pc, pr in pivots:
            val = pr
            for j in range(pcol + 1, n_vars):
                if j not in pivot_cols and pc[j] != 0:
                    val -= pc[j] * sol[j]
            sol[pcol] = val
        return sol

    def _k_pi_exact(w_fr, pi_fr, L_exact):
        """Enumerate all exact minimum 1-arborescences at exact optimal dual pi_fr."""
        other_nodes = [u for u in nodes_list if u != n_root]
        inner_edges = [
            (u, v, w_fr[(u, v)] + pi_fr[u])
            for u, v in finite_edges
            if u != n_root and v != n_root
        ]
        out_edges = [
            (v, w_fr[(n_root, v)] + pi_fr[n_root])
            for u, v in finite_edges
            if u == n_root
        ]
        in_edges_all = [
            (u, w_fr[(u, n_root)] + pi_fr[u]) for u, v in finite_edges if v == n_root
        ]
        if not out_edges or not in_edges_all:
            return []
        best = {}
        for root, out_w in out_edges:
            in_cands = [(u, w) for u, w in in_edges_all if u != root]
            if not in_cands:
                continue
            min_in_w = min(w for _, w in in_cands)
            max_arb_w = L_exact - out_w - min_in_w
            G_r = nx.DiGraph()
            G_r.add_nodes_from(other_nodes)
            for u, v, w in inner_edges:
                if v != root:
                    G_r.add_edge(u, v, _w=w)
            if len(nx.descendants(G_r, root)) != len(other_nodes) - 1:
                continue
            try:
                mst_arb = nx.minimum_spanning_arborescence(G_r, attr="_w")
            except nx.NetworkXException:
                continue
            mst_w = sum((d["_w"] for _, _, d in mst_arb.edges(data=True)), Fraction(0))
            if mst_w > max_arb_w:
                continue
            try:
                arb_iter = iter(nx.ArborescenceIterator(G_r, weight="_w"))
            except nx.NetworkXException:
                continue
            for arb in arb_iter:
                arb_weight = sum(
                    (d["_w"] for _, _, d in arb.edges(data=True)), Fraction(0)
                )
                if arb_weight > max_arb_w:
                    break
                needed_in = L_exact - arb_weight - out_w
                for u_in, in_w in in_cands:
                    if in_w != needed_in:
                        continue
                    new_arb = nx.DiGraph()
                    new_arb.add_nodes_from(nodes_list)
                    for eu, ev in arb.edges():
                        new_arb.add_edge(eu, ev, **{w_key: w_fr[(eu, ev)] + pi_fr[eu]})
                    new_arb.add_edge(n_root, root, **{w_key: out_w})
                    new_arb.add_edge(u_in, n_root, **{w_key: in_w})
                    key = _arb_key(new_arb)
                    if key not in best:
                        best[key] = new_arb
        return [best[key] for key in sorted(best)]

    def _exact_cutting_plane():
        """Resolve exact rational Held-Karp optimum via cutting planes when
        subgradient ascent zig-zags on a ridge or ill-conditioned corridor.

        Returns exact optimal k_max list on certified optimality, or None if
        exact resolution cannot proceed.
        """
        n = len(nodes_list)
        try:
            w_fr = {(u, v): Fraction(w) for (u, v), w in original_edge_weights.items()}
            pi_fr = {u: Fraction(pi_dict[u]) for u in nodes_list}
        except (TypeError, ValueError, OverflowError):
            return None
        avg_init = sum(pi_fr.values(), Fraction(0)) / n
        pi_fr = {u: pi_fr[u] - avg_init for u in nodes_list}

        def _arb_weight_fr(key):
            return sum(
                (w_fr[(nodes_list[i], nodes_list[j])] for i, j in key), Fraction(0)
            )

        def _is_zero_in_conv(tight_vs):
            if not tight_vs:
                return False
            if any(all(v == 0 for v in v_a) for v_a in tight_vs):
                return True
            k_cnt = len(tight_vs)
            c_feas = np.zeros(k_cnt)
            a_eq = np.empty((n + 1, k_cnt))
            b_eq = np.zeros(n + 1)
            b_eq[n] = 1.0
            for col, v_a in enumerate(tight_vs):
                for row_i in range(n):
                    a_eq[row_i, col] = float(v_a[row_i])
                a_eq[n, col] = 1.0
            res_feas = sp.optimize.linprog(
                c_feas, A_eq=a_eq, b_eq=b_eq, method="highs-ds"
            )
            return bool(
                res_feas.success and np.max(np.abs(a_eq @ res_feas.x - b_eq)) <= 1e-9
            )

        for _ in range(300):
            L_cur, a_cur = _min_1_arborescence(lambda u, v: w_fr[(u, v)] + pi_fr[u])
            if a_cur is None:
                raise nx.NetworkXError("No minimum 1-arborescence found in G.")
            _record_arb(a_cur)
            keys = list(seen_arbs)
            items = [(key, _arb_weight_fr(key), seen_arbs[key]) for key in keys]
            rhs_exact = [
                w_a + sum(pi_fr[nodes_list[i]] * v_a[i] for i in range(n)) - L_cur
                for _, w_a, v_a in items
            ]
            nz = [abs(r) for r in rhs_exact if r != 0]
            scale = max(nz) if nz else Fraction(1)
            c = np.zeros(n)
            c[0] = -1.0
            A_ub = np.zeros((len(items), n))
            b_ub = np.zeros(len(items))
            for idx, ((_, _, v_a), r) in enumerate(zip(items, rhs_exact)):
                A_ub[idx, 0] = 1.0
                for j in range(1, n):
                    A_ub[idx, j] = -float(v_a[j])
                b_ub[idx] = float(r / scale)
            res = sp.optimize.linprog(
                c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * n, method="highs-ds"
            )
            if res.status == 3:
                res_ray = sp.optimize.linprog(
                    c,
                    A_ub=A_ub,
                    b_ub=np.zeros(len(items)),
                    bounds=[(None, None)] + [(-1.0, 1.0)] * (n - 1),
                    method="highs-ds",
                )
                if not res_ray.success or res_ray.x[0] <= 1e-12:
                    res_ray = sp.optimize.linprog(
                        c,
                        A_ub=A_ub,
                        b_ub=b_ub,
                        bounds=[(None, None)] + [(-1.0, 1.0)] * (n - 1),
                        method="highs-ds",
                    )
                if not res_ray.success:
                    return None
                d_ray = {nodes_list[0]: Fraction(0)}
                for j in range(1, n):
                    d_ray[nodes_list[j]] = Fraction(
                        float(res_ray.x[j])
                    ).limit_denominator(10**6)
                avg_ray = sum(d_ray.values(), Fraction(0)) / n
                d_ray = {u: d_ray[u] - avg_ray for u in nodes_list}
                if (
                    min(
                        sum(d_ray[nodes_list[i]] * v_a[i] for i in range(n))
                        for _, _, v_a in items
                    )
                    <= 0
                ):
                    d_ray = {nodes_list[0]: Fraction(0)}
                    for j in range(1, n):
                        d_ray[nodes_list[j]] = Fraction(float(res_ray.x[j]))
                    avg_ray = sum(d_ray.values(), Fraction(0)) / n
                    d_ray = {u: d_ray[u] - avg_ray for u in nodes_list}
                min_slope, a_ray = _min_1_arborescence(lambda u, v: d_ray[u])
                if a_ray is None or min_slope > 0:
                    raise nx.NetworkXError(
                        "Held-Karp LP is infeasible (no valid tour)."
                    )
                if not _record_arb(a_ray):
                    return None
                continue
            if not res.success:
                return None

            def _master_eval(pi_vec):
                min_val = None
                min_idx = None
                for idx, (_, w_a, v_a) in enumerate(items):
                    val = w_a + sum(pi_vec[nodes_list[i]] * v_a[i] for i in range(n))
                    if min_val is None or val < min_val:
                        min_val = val
                        min_idx = idx
                return min_val, min_idx

            def _build_pi_from_sol(sol):
                pi_c = {nodes_list[0]: pi_fr[nodes_list[0]]}
                for j in range(1, n):
                    pi_c[nodes_list[j]] = pi_fr[nodes_list[j]] + sol[j]
                avg_c = sum(pi_c.values(), Fraction(0)) / n
                for u in nodes_list:
                    pi_c[u] -= avg_c
                return pi_c, L_cur + sol[0]

            margs = np.abs(res.ineqlin.marginals)
            resids = np.abs(res.ineqlin.residual)
            order = sorted(
                range(len(items)),
                key=lambda i: (-margs[i], resids[i]),
            )
            pos_marg_indices = [idx for idx in order if margs[idx] > 1e-12]
            tight_indices = [
                idx for idx in order if margs[idx] > 1e-12 or resids[idx] < 1e-9
            ]

            def _rows_for(indices):
                out = []
                for idx in indices:
                    _, _, v_a = items[idx]
                    coeffs = [Fraction(1)] + [Fraction(-v_a[j]) for j in range(1, n)]
                    out.append((coeffs, rhs_exact[idx]))
                return out

            free_vals_ld = [
                Fraction(float(res.x[j])).limit_denominator(10**9) * scale
                for j in range(n)
            ]
            free_vals_exact = [Fraction(float(res.x[j])) * scale for j in range(n)]

            pi_cand = None
            L_cand = None
            exact_master_opt = False

            for base_indices in (tight_indices, pos_marg_indices):
                if not base_indices:
                    continue
                for fvals in (free_vals_ld, free_vals_exact):
                    row_indices = list(base_indices)
                    for _ in range(n):
                        sol = _exact_rref_solve(
                            _rows_for(row_indices), n, free_vals=fvals
                        )
                        cand_pi, cand_L = _build_pi_from_sol(sol)
                        m_val, m_idx = _master_eval(cand_pi)
                        if m_val >= cand_L:
                            is_exact = bool(pos_marg_indices) and all(
                                items[idx][1]
                                + sum(
                                    cand_pi[nodes_list[i]] * items[idx][2][i]
                                    for i in range(n)
                                )
                                == cand_L
                                for idx in pos_marg_indices
                            )
                            if is_exact:
                                pi_cand = cand_pi
                                L_cand = cand_L
                                exact_master_opt = True
                                break
                            if pi_cand is None or m_val > L_cand:
                                pi_cand = cand_pi
                                L_cand = m_val
                            break
                        if m_idx in row_indices:
                            break
                        row_indices.append(m_idx)
                    if exact_master_opt:
                        break
                if exact_master_opt:
                    break

            pi_lp, _ = _build_pi_from_sol(free_vals_exact)
            L_lp, _ = _master_eval(pi_lp)
            if pi_cand is None or (not exact_master_opt and L_lp > L_cand):
                pi_cand = pi_lp
                L_cand = L_lp

            L_min, a_new = _min_1_arborescence(lambda u, v: w_fr[(u, v)] + pi_cand[u])
            if a_new is None:
                return None
            if L_min == L_cand:
                if exact_master_opt or _is_zero_in_conv(
                    [
                        v_a
                        for _, w_a, v_a in items
                        if w_a + sum(pi_cand[nodes_list[i]] * v_a[i] for i in range(n))
                        == L_min
                    ]
                ):
                    k_exact = _k_pi_exact(w_fr, pi_cand, L_min)
                    if k_exact:
                        return k_exact
                    return None
                if L_min > L_cur:
                    pi_fr = pi_cand
                    continue
                return None
            added = _record_arb(a_new)
            if L_min > L_cur:
                pi_fr = pi_cand
            elif not added:
                return None
        return None

    def _exact_step_distance(k_ref, d, candidate_t):
        """Resolve exact ascent step size along d using convex duality."""
        L_0 = _sum_weights(
            original_edge_weights[(u, v)] + pi_dict[u] for u, v in k_ref.edges()
        )
        m = sum(d[u] for u, _ in k_ref.edges())
        max_abs_d = max((abs(v) for v in d.values()), default=0)
        float_cap = (
            sys.float_info.max / (4 * max_abs_d * len(H))
            if max_abs_d > 0
            else sys.float_info.max
        )
        if use_decimal:
            fallback_cap = Decimal(str(float_cap))
        elif use_fraction:
            fallback_cap = Fraction(float_cap)
        else:
            fallback_cap = float_cap
        t = candidate_t
        if t is None or not _is_finite(t):
            min_slope, k_min_d = _min_1_arborescence(lambda u, v: d[u])
            if k_min_d is None or min_slope > 0:
                raise nx.NetworkXError("Held-Karp LP is infeasible (no valid tour).")
            w_pi_min = _sum_weights(
                original_edge_weights[(u, v)] + pi_dict[u] for u, v in k_min_d.edges()
            )
            if _is_finite(w_pi_min):
                if w_pi_min > L_0:
                    t = (w_pi_min - L_0) / (m - min_slope)
                else:
                    scale_0 = sum(_edge_scale(u, v) for u, v in k_ref.edges()) + sum(
                        abs(p) for p in pi_dict.values()
                    )
                    tol_0 = _tol_value(scale_0, 1e-12)
                    t = (2 * tol_0) / (m - min_slope) if tol_0 > 0 else 0
            else:
                t = None

            if (
                t is None
                or not _is_finite(t)
                or (isinstance(t, float) and t > float_cap)
            ):
                if _is_finite(dual_upper_bound) and dual_upper_bound > L_0:
                    t_ub = 2 * (dual_upper_bound - L_0) / m
                    if _is_finite(t_ub) and t_ub > 0:
                        t = min(t_ub, float_cap) if isinstance(t_ub, float) else t_ub
                    else:
                        t = fallback_cap
                else:
                    t = fallback_cap
        elif isinstance(t, float) and t > float_cap:
            t = float_cap

        if t <= 0:
            return t

        halvings = 0
        while True:
            L_t, k_t = _min_1_arborescence(
                lambda u, v: original_edge_weights[(u, v)] + pi_dict[u] + t * d[u]
            )
            L_ref_t = _sum_weights(
                original_edge_weights[(u, v)] + pi_dict[u] + t * d[u]
                for u, v in k_ref.edges()
            )
            if (
                k_t is None
                or L_t is None
                or not (_is_finite(L_t) and _is_finite(L_ref_t))
            ):
                t_half = t / 2
                if t_half == t or t_half <= 0 or halvings >= 2200:
                    return t_half if t_half > 0 else 0
                t = t_half
                halvings += 1
                continue
            _record_arb(k_t)
            pi_t_scale = sum(abs(pi_dict[u] + t * d[u]) for u in H)
            scale_ref_t = (
                sum(
                    abs(original_edge_weights[(u, v)]) + abs(pi_dict[u] + t * d[u])
                    for u, v in k_ref.edges()
                )
                + pi_t_scale
            )
            scale_t = (
                sum(
                    abs(original_edge_weights[(u, v)]) + abs(pi_dict[u] + t * d[u])
                    for u, v in k_t.edges()
                )
                + pi_t_scale
            )
            tol_t = _tol_value(max(scale_ref_t, scale_t), 1e-12, extra=t)
            if L_t >= L_ref_t - tol_t:
                break
            slope_t = sum(d[u] for u, _ in k_t.edges())
            if slope_t >= m:
                break
            w_pi_kt = _sum_weights(
                original_edge_weights[(u, v)] + pi_dict[u] for u, v in k_t.edges()
            )
            t_next = (w_pi_kt - L_0) / (m - slope_t) if _is_finite(w_pi_kt) else None
            if t_next is not None and _is_finite(t_next) and 0 < t_next < t:
                t = t_next
            else:
                t_cand = t / 2
                if t_next is not None and _is_finite(t_next) and t_next <= 0:
                    scale_0 = sum(_edge_scale(u, v) for u, v in k_ref.edges()) + sum(
                        abs(p) for p in pi_dict.values()
                    )
                    tol_0 = _tol_value(scale_0, 1e-12, extra=t)
                    if tol_0 > 0:
                        t_bound = (2 * tol_0) / (m - slope_t)
                        if 0 < t_bound < t_cand:
                            t_cand = t_bound
                if (
                    t_cand == t
                    or t_cand <= 0
                    or halvings >= 2200
                    or all(pi_dict[u] + t_cand * d[u] == pi_dict[u] for u in H)
                ):
                    return t_cand if t_cand > 0 else 0
                t = t_cand
                halvings += 1
        return t

    dir_ascent, k_d = direction_of_ascent()
    ascent_iters = 0
    while dir_ascent is not None:
        for k in k_d:
            _record_arb(k)
        if ascent_iters >= 8 and ascent_iters % 8 == 0:
            k_exact = _exact_cutting_plane()
            if k_exact is not None:
                k_d = k_exact
                break
        ascent_iters += 1
        k_ref = min(
            k_d,
            key=lambda k: _sum_weights(
                original_edge_weights[(u, v)] + pi_dict[u] for u, v in k.edges()
            ),
        )
        epsilons = [
            eps for k in k_d if (eps := find_epsilon(k, dir_ascent)) is not None
        ]
        max_distance = min(epsilons) if epsilons else None
        max_distance = _exact_step_distance(k_ref, dir_ascent, max_distance)
        pi_has_float = False
        pi_has_decimal = False
        for n, v in dir_ascent.items():
            pi_val = pi_dict[n] + max_distance * v
            pi_dict[n] = pi_val
            if isinstance(pi_val, float):
                pi_has_float = True
            elif isinstance(pi_val, Decimal):
                pi_has_decimal = True
        L_after = _sum_weights(
            original_edge_weights[(u, v)] + pi_dict[u] for u, v in k_ref.edges()
        )
        scale_after = sum(
            abs(original_edge_weights[(u, v)]) + abs(pi_dict[u])
            for u, v in k_ref.edges()
        ) + sum(abs(p) for p in pi_dict.values())
        if (
            _is_finite(dual_upper_bound)
            and _is_finite(dual_upper_scale)
            and L_after
            > dual_upper_bound + _tol_value(max(dual_upper_scale, scale_after), 1e-9)
        ):
            raise nx.NetworkXError("Held-Karp LP is infeasible (no valid tour).")
        changed = False
        for u, v, d in H.edges(data=True):
            new_w = original_edge_weights[(u, v)] + pi_dict[u]
            if new_w != d[w_key]:
                changed = True
                d[w_key] = new_w
        if not changed:
            k_exact = _exact_cutting_plane()
            k_d = k_exact if k_exact is not None else k_pi()
            break
        dir_ascent, k_d = direction_of_ascent()

    # k_d is no longer an individual 1-arborescence but rather a set of
    # minimal 1-arborescences at the maximum point of the polytope and should
    # be reflected as such
    k_max = k_d

    # Search for a cycle within k_max. If multiple tours exist (e.g. tied within
    # floating-point tolerance), pick the minimum unscaled-weight tour, breaking
    # exact ties deterministically by k_max canonical order.
    best_tour = None
    best_tour_weight = None
    for k in k_max:
        if len([n for n in k if k.degree(n) == 2]) == H.order():
            tour_weight = _sum_weights(
                1 if weight is None else unscaled_edge_weights[(u, v)]
                for u, v in k.edges()
            )
            if best_tour is None or tour_weight < best_tour_weight:
                best_tour = k
                best_tour_weight = tour_weight
    if best_tour is not None:
        # Tour found: restore original edge weights on best_tour before returning
        for u, v, d in best_tour.edges(data=True):
            if weight is None:
                d.pop(w_key, None)
            else:
                d[weight] = unscaled_edge_weights[(u, v)]
        return float(best_tour_weight), best_tour

    # Capture the Held-Karp dual bound at pi before overwriting edge weights
    # on k_max with the unshifted original weights.
    opt_hk_raw = _sum_weights(w for _, _, w in next(iter(k_max)).edges(data=w_key))
    try:
        opt_hk = float(opt_hk_raw)
    except OverflowError:
        opt_hk = math.inf if opt_hk_raw > 0 else -math.inf
    if exp_shift:
        try:
            opt_hk = math.ldexp(opt_hk, exp_shift)
        except OverflowError:
            opt_hk = math.inf if opt_hk > 0 else -math.inf

    # Restore original edge weights on every member of k_max at the maximum
    # point. Also average the number of times each edge appears in the set
    # of minimal 1-arborescences.
    x_star = {}
    size_k_max = len(k_max)
    for u, v in H.edges():
        edge_count = 0
        for k in k_max:
            if (u, v) in k.edges():
                edge_count += 1
                if weight is None:
                    k[u][v].pop(w_key, None)
                else:
                    k[u][v][weight] = unscaled_edge_weights[(u, v)]
        x_star[(u, v)] = edge_count / size_k_max
    # Now symmetrize the edges in x_star and scale them according to (5) in
    # reference [1]
    z_star = {}
    scale_factor = (H.order() - 1) / H.order()
    for u, v in x_star:
        frequency = x_star[(u, v)] + x_star.get((v, u), 0)
        if frequency > 0:
            val = scale_factor * frequency
            z_star[(u, v)] = val
            z_star[(v, u)] = val
    del x_star
    # Return the optimal weight and the z dict
    return opt_hk, z_star


@nx._dispatchable
def spanning_tree_distribution(G, z):
    """
    Find the asadpour exponential distribution of spanning trees.

    Solves the Maximum Entropy Convex Program in the Asadpour algorithm [1]_
    using the approach in section 7 to build an exponential distribution of
    undirected spanning trees.

    This algorithm ensures that the probability of any edge in a spanning
    tree is proportional to the sum of the probabilities of the tress
    containing that edge over the sum of the probabilities of all spanning
    trees of the graph.

    Parameters
    ----------
    G : nx.MultiGraph
        The undirected support graph for the Held Karp relaxation

    z : dict
        The output of `held_karp_ascent()`, a scaled version of the Held-Karp
        solution.

    Returns
    -------
    gamma : dict
        The probability distribution which approximately preserves the marginal
        probabilities of `z`.
    """
    from math import exp
    from math import log as ln

    def q(e):
        """
        The value of q(e) is described in the Asadpour paper is "the
        probability that edge e will be included in a spanning tree T that is
        chosen with probability proportional to exp(gamma(T))" which
        basically means that it is the total probability of the edge appearing
        across the whole distribution.

        Parameters
        ----------
        e : tuple
            The `(u, v)` tuple describing the edge we are interested in

        Returns
        -------
        float
            The probability that a spanning tree chosen according to the
            current values of gamma will include edge `e`.
        """
        # Create the laplacian matrices
        for u, v, d in G.edges(data=True):
            d[lambda_key] = exp(gamma[(u, v)])
        G_Kirchhoff = nx.number_of_spanning_trees(G, weight=lambda_key)
        G_e = nx.contracted_edge(G, e, self_loops=False)
        G_e_Kirchhoff = nx.number_of_spanning_trees(G_e, weight=lambda_key)

        # Multiply by the weight of the contracted edge since it is not included
        # in the total weight of the contracted graph.
        return exp(gamma[(e[0], e[1])]) * G_e_Kirchhoff / G_Kirchhoff

    # initialize gamma to the zero dict
    gamma = {}
    for u, v, _ in G.edges:
        gamma[(u, v)] = 0

    # set epsilon
    EPSILON = 0.2

    # pick an edge attribute name that is unlikely to be in the graph
    lambda_key = "spanning_tree_distribution's secret attribute name for lambda"

    while True:
        # We need to know that know that no values of q_e are greater than
        # (1 + epsilon) * z_e, however changing one gamma value can increase the
        # value of a different q_e, so we have to complete the for loop without
        # changing anything for the condition to be meet
        in_range_count = 0
        # Search for an edge with q_e > (1 + epsilon) * z_e
        for u, v in gamma:
            e = (u, v)
            q_e = q(e)
            z_e = z[e] if e in z else z[(e[1], e[0])]
            if q_e > (1 + EPSILON) * z_e:
                delta = ln(
                    (q_e * (1 - (1 + EPSILON / 2) * z_e))
                    / ((1 - q_e) * (1 + EPSILON / 2) * z_e)
                )
                gamma[e] -= delta
                # Check that delta had the desired effect
                new_q_e = q(e)
                desired_q_e = (1 + EPSILON / 2) * z_e
                if round(new_q_e, 8) != round(desired_q_e, 8):
                    raise nx.NetworkXError(
                        f"Unable to modify probability for edge ({u}, {v})"
                    )
            else:
                in_range_count += 1
        # Check if the for loop terminated without changing any gamma
        if in_range_count == len(gamma):
            break

    # Remove the new edge attributes
    for _, _, d in G.edges(data=True):
        if lambda_key in d:
            del d[lambda_key]

    return gamma


@nx._dispatchable(edge_attrs="weight")
def greedy_tsp(G, weight="weight", source=None):
    """Return a low cost cycle starting at `source` and its cost.

    This approximates a solution to the traveling salesman problem.
    It finds a cycle of all the nodes that a salesman can visit in order
    to visit many nodes while minimizing total distance.
    It uses a simple greedy algorithm.
    In essence, this function returns a large cycle given a source point
    for which the total cost of the cycle is minimized.

    Parameters
    ----------
    G : Graph
        The Graph should be a complete weighted undirected graph.
        The distance between all pairs of nodes should be included.

    weight : string, optional (default="weight")
        Edge data key corresponding to the edge weight.
        If any edge does not have this attribute the weight is set to 1.

    source : node, optional (default: first node in list(G))
        Starting node.  If None, defaults to ``next(iter(G))``

    Returns
    -------
    cycle : list of nodes
        Returns the cycle (list of nodes) that a salesman
        can follow to minimize total weight of the trip.

    Raises
    ------
    NetworkXError
        If `G` is not complete, the algorithm raises an exception.

    Examples
    --------
    >>> from networkx.algorithms import approximation as approx
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     {
    ...         ("A", "B", 3),
    ...         ("A", "C", 17),
    ...         ("A", "D", 14),
    ...         ("B", "A", 3),
    ...         ("B", "C", 12),
    ...         ("B", "D", 16),
    ...         ("C", "A", 13),
    ...         ("C", "B", 12),
    ...         ("C", "D", 4),
    ...         ("D", "A", 14),
    ...         ("D", "B", 15),
    ...         ("D", "C", 2),
    ...     }
    ... )
    >>> cycle = approx.greedy_tsp(G, source="D")
    >>> cost = sum(G[n][nbr]["weight"] for n, nbr in nx.utils.pairwise(cycle))
    >>> cycle
    ['D', 'C', 'B', 'A', 'D']
    >>> cost
    31

    Notes
    -----
    This implementation of a greedy algorithm is based on the following:

    - The algorithm adds a node to the solution at every iteration.
    - The algorithm selects a node not already in the cycle whose connection
      to the previous node adds the least cost to the cycle.

    A greedy algorithm does not always give the best solution.
    However, it can construct a first feasible solution which can
    be passed as a parameter to an iterative improvement algorithm such
    as Simulated Annealing, or Threshold Accepting.

    Time complexity: It has a running time $O(|V|^2)$
    """
    # Check that G is a complete graph
    N = len(G) - 1
    if N < 1:
        raise nx.NetworkXError("G must have at least two nodes.")
    # This check ignores selfloops which is what we want here.
    if any(len(nbrdict) - (n in nbrdict) != N for n, nbrdict in G.adj.items()):
        raise nx.NetworkXError("G must be a complete graph.")

    if source is None:
        source = nx.utils.arbitrary_element(G)
    elif source not in G:
        raise nx.NetworkXError("Given source node not in G.")

    if G.number_of_nodes() == 2:
        neighbor = next(n for n in G.neighbors(source) if n != source)
        return [source, neighbor, source]

    nodeset = set(G)
    nodeset.remove(source)
    cycle = [source]
    next_node = source
    while nodeset:
        curr = next_node
        next_node = min(
            nodeset,
            key=lambda n: (
                (1, 0)
                if (w := _min_edge_weight(G, curr, n, weight)) is None
                else (0, w)
            ),
        )
        cycle.append(next_node)
        nodeset.remove(next_node)
    cycle.append(cycle[0])
    return cycle


@py_random_state(9)
@nx._dispatchable(edge_attrs="weight")
def simulated_annealing_tsp(
    G,
    init_cycle,
    weight="weight",
    source=None,
    temp=100,
    move="1-1",
    max_iterations=10,
    N_inner=100,
    alpha=0.01,
    seed=None,
):
    """Returns an approximate solution to the traveling salesman problem.

    This function uses simulated annealing to approximate the minimal cost
    cycle through the nodes. Starting from a suboptimal solution, simulated
    annealing perturbs that solution, occasionally accepting changes that make
    the solution worse to escape from a locally optimal solution. The chance
    of accepting such changes decreases over the iterations to encourage
    an optimal result.  In summary, the function returns a cycle starting
    at `source` for which the total cost is minimized. It also returns the cost.

    The chance of accepting a proposed change is related to a parameter called
    the temperature (annealing has a physical analogue of steel hardening
    as it cools). As the temperature is reduced, the chance of moves that
    increase cost goes down.

    Parameters
    ----------
    G : Graph
        `G` should be a complete weighted graph.
        The distance between all pairs of nodes should be included.

    init_cycle : list of all nodes or "greedy"
        The initial solution (a cycle through all nodes returning to the start).
        This argument has no default to make you think about it.
        If "greedy", use `greedy_tsp(G, weight)`.
        Other common starting cycles are `list(G) + [next(iter(G))]` or the final
        result of `simulated_annealing_tsp` when doing `threshold_accepting_tsp`.

    weight : string, optional (default="weight")
        Edge data key corresponding to the edge weight.
        If any edge does not have this attribute the weight is set to 1.

    source : node, optional (default: first node in list(G))
        Starting node.  If None, defaults to ``next(iter(G))``

    temp : int, optional (default=100)
        The algorithm's temperature parameter. It represents the initial
        value of temperature

    move : "1-1" or "1-0" or function, optional (default="1-1")
        Indicator of what move to use when finding new trial solutions.
        Strings indicate two special built-in moves:

        - "1-1": 1-1 exchange which transposes the position
          of two elements of the current solution.
          The function called is ``swap_two_nodes``.
          For example if we apply 1-1 exchange in the solution
          ``A = [3, 2, 1, 4, 3]``
          we can get the following by the transposition of 1 and 4 elements:
          ``A' = [3, 2, 4, 1, 3]``
        - "1-0": 1-0 exchange which moves an node in the solution
          to a new position.
          The function called is ``move_one_node``.
          For example if we apply 1-0 exchange in the solution
          ``A = [3, 2, 1, 4, 3]``
          we can transfer the fourth element to the second position:
          ``A' = [3, 4, 2, 1, 3]``

        You may provide your own functions to enact a move from
        one solution to a neighbor solution. The function must take
        the solution as input along with a `seed` input to control
        random number generation (see the `seed` input here).
        Your function should maintain the solution as a cycle with
        equal first and last node and all others appearing once.
        Your function should return the new solution.

    max_iterations : int, optional (default=10)
        Declared done when this number of consecutive iterations of
        the outer loop occurs without any change in the best cost solution.

    N_inner : int, optional (default=100)
        The number of iterations of the inner loop.

    alpha : float between (0, 1), optional (default=0.01)
        Percentage of temperature decrease in each iteration
        of outer loop

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    cycle : list of nodes
        Returns the cycle (list of nodes) that a salesman
        can follow to minimize total weight of the trip.

    Raises
    ------
    NetworkXError
        If `G` is not complete the algorithm raises an exception.

    Examples
    --------
    >>> from networkx.algorithms import approximation as approx
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     {
    ...         ("A", "B", 3),
    ...         ("A", "C", 17),
    ...         ("A", "D", 14),
    ...         ("B", "A", 3),
    ...         ("B", "C", 12),
    ...         ("B", "D", 16),
    ...         ("C", "A", 13),
    ...         ("C", "B", 12),
    ...         ("C", "D", 4),
    ...         ("D", "A", 14),
    ...         ("D", "B", 15),
    ...         ("D", "C", 2),
    ...     }
    ... )
    >>> cycle = approx.simulated_annealing_tsp(G, "greedy", source="D")
    >>> cost = sum(G[n][nbr]["weight"] for n, nbr in nx.utils.pairwise(cycle))
    >>> cycle
    ['D', 'C', 'B', 'A', 'D']
    >>> cost
    31
    >>> incycle = ["D", "B", "A", "C", "D"]
    >>> cycle = approx.simulated_annealing_tsp(G, incycle, source="D")
    >>> cost = sum(G[n][nbr]["weight"] for n, nbr in nx.utils.pairwise(cycle))
    >>> cycle
    ['D', 'C', 'B', 'A', 'D']
    >>> cost
    31

    Notes
    -----
    Simulated Annealing is a metaheuristic local search algorithm.
    The main characteristic of this algorithm is that it accepts
    even solutions which lead to the increase of the cost in order
    to escape from low quality local optimal solutions.

    This algorithm needs an initial solution. If not provided, it is
    constructed by a simple greedy algorithm. At every iteration, the
    algorithm selects thoughtfully a neighbor solution.
    Consider $c(x)$ cost of current solution and $c(x')$ cost of a
    neighbor solution.
    If $c(x') - c(x) <= 0$ then the neighbor solution becomes the current
    solution for the next iteration. Otherwise, the algorithm accepts
    the neighbor solution with probability $p = exp - ([c(x') - c(x)] / temp)$.
    Otherwise the current solution is retained.

    `temp` is a parameter of the algorithm and represents temperature.

    Time complexity:
    For $N_i$ iterations of the inner loop and $N_o$ iterations of the
    outer loop, this algorithm has running time $O(N_i * N_o * |V|)$.

    For more information and how the algorithm is inspired see:
    http://en.wikipedia.org/wiki/Simulated_annealing
    """
    if len(G) < 2:
        raise nx.NetworkXError("G must have at least two nodes.")
    if move == "1-1":
        move = swap_two_nodes
    elif move == "1-0":
        move = move_one_node
    if init_cycle == "greedy":
        # Construct an initial solution using a greedy algorithm.
        cycle = greedy_tsp(G, weight=weight, source=source)
        if G.number_of_nodes() == 2:
            return cycle

    else:
        cycle = list(init_cycle)
        if not cycle:
            raise nx.NetworkXError("init_cycle must not be empty.")
        if source is None:
            source = cycle[0]
        elif source != cycle[0]:
            raise nx.NetworkXError("source must be first node in init_cycle")
        if cycle[0] != cycle[-1]:
            raise nx.NetworkXError("init_cycle must be a cycle. (return to start)")

        if len(cycle) - 1 != len(G) or len(set(G.nbunch_iter(cycle))) != len(G):
            raise nx.NetworkXError("init_cycle should be a cycle over all nodes in G.")

        # Check that G is a complete graph
        N = len(G) - 1
        # This check ignores selfloops which is what we want here.
        if any(len(nbrdict) - (n in nbrdict) != N for n, nbrdict in G.adj.items()):
            raise nx.NetworkXError("G must be a complete graph.")

        if G.number_of_nodes() == 2:
            neighbor = next(n for n in G.neighbors(source) if n != source)
            return [source, neighbor, source]

    # Find the cost of initial solution
    cost = _cycle_cost(G, cycle, weight)

    count = 0
    best_cycle = cycle.copy()
    best_cost = cost
    while count <= max_iterations and _cost_lt(0, temp):
        count += 1
        for i in range(N_inner):
            adj_sol = move(cycle.copy(), seed)
            adj_cost = _cycle_cost(G, adj_sol, weight)
            delta = _cost_diff(adj_cost, cost)
            if _cost_le(delta, 0):
                # Set current solution the adjacent solution.
                cycle = adj_sol
                cost = adj_cost

                if _cost_lt(cost, best_cost):
                    count = 0
                    best_cycle = cycle.copy()
                    best_cost = cost
            else:
                # Accept even a worse solution with probability p.
                p = _sa_accept_prob(delta, temp)
                if p >= seed.random():
                    cycle = adj_sol
                    cost = adj_cost
        temp = _decay_param(temp, alpha)

    return best_cycle


@py_random_state(9)
@nx._dispatchable(edge_attrs="weight")
def threshold_accepting_tsp(
    G,
    init_cycle,
    weight="weight",
    source=None,
    threshold=1,
    move="1-1",
    max_iterations=10,
    N_inner=100,
    alpha=0.1,
    seed=None,
):
    """Returns an approximate solution to the traveling salesman problem.

    This function uses threshold accepting methods to approximate the minimal cost
    cycle through the nodes. Starting from a suboptimal solution, threshold
    accepting methods perturb that solution, accepting any changes that make
    the solution no worse than increasing by a threshold amount. Improvements
    in cost are accepted, but so are changes leading to small increases in cost.
    This allows the solution to leave suboptimal local minima in solution space.
    The threshold is decreased slowly as iterations proceed helping to ensure
    an optimum. In summary, the function returns a cycle starting at `source`
    for which the total cost is minimized.

    Parameters
    ----------
    G : Graph
        `G` should be a complete weighted graph.
        The distance between all pairs of nodes should be included.

    init_cycle : list or "greedy"
        The initial solution (a cycle through all nodes returning to the start).
        This argument has no default to make you think about it.
        If "greedy", use `greedy_tsp(G, weight)`.
        Other common starting cycles are `list(G) + [next(iter(G))]` or the final
        result of `simulated_annealing_tsp` when doing `threshold_accepting_tsp`.

    weight : string, optional (default="weight")
        Edge data key corresponding to the edge weight.
        If any edge does not have this attribute the weight is set to 1.

    source : node, optional (default: first node in list(G))
        Starting node.  If None, defaults to ``next(iter(G))``

    threshold : int, optional (default=1)
        The algorithm's threshold parameter. It represents the initial
        threshold's value

    move : "1-1" or "1-0" or function, optional (default="1-1")
        Indicator of what move to use when finding new trial solutions.
        Strings indicate two special built-in moves:

        - "1-1": 1-1 exchange which transposes the position
          of two elements of the current solution.
          The function called is ``swap_two_nodes``.
          For example if we apply 1-1 exchange in the solution
          ``A = [3, 2, 1, 4, 3]``
          we can get the following by the transposition of 1 and 4 elements:
          ``A' = [3, 2, 4, 1, 3]``
        - "1-0": 1-0 exchange which moves an node in the solution
          to a new position.
          The function called is ``move_one_node``.
          For example if we apply 1-0 exchange in the solution
          ``A = [3, 2, 1, 4, 3]``
          we can transfer the fourth element to the second position:
          ``A' = [3, 4, 2, 1, 3]``

        You may provide your own functions to enact a move from
        one solution to a neighbor solution. The function must take
        the solution as input along with a `seed` input to control
        random number generation (see the `seed` input here).
        Your function should maintain the solution as a cycle with
        equal first and last node and all others appearing once.
        Your function should return the new solution.

    max_iterations : int, optional (default=10)
        Declared done when this number of consecutive iterations of
        the outer loop occurs without any change in the best cost solution.

    N_inner : int, optional (default=100)
        The number of iterations of the inner loop.

    alpha : float between (0, 1), optional (default=0.1)
        Percentage of threshold decrease when there is at
        least one acceptance of a neighbor solution.
        If no inner loop moves are accepted the threshold remains unchanged.

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    cycle : list of nodes
        Returns the cycle (list of nodes) that a salesman
        can follow to minimize total weight of the trip.

    Raises
    ------
    NetworkXError
        If `G` is not complete the algorithm raises an exception.

    Examples
    --------
    >>> from networkx.algorithms import approximation as approx
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from(
    ...     {
    ...         ("A", "B", 3),
    ...         ("A", "C", 17),
    ...         ("A", "D", 14),
    ...         ("B", "A", 3),
    ...         ("B", "C", 12),
    ...         ("B", "D", 16),
    ...         ("C", "A", 13),
    ...         ("C", "B", 12),
    ...         ("C", "D", 4),
    ...         ("D", "A", 14),
    ...         ("D", "B", 15),
    ...         ("D", "C", 2),
    ...     }
    ... )
    >>> cycle = approx.threshold_accepting_tsp(G, "greedy", source="D")
    >>> cost = sum(G[n][nbr]["weight"] for n, nbr in nx.utils.pairwise(cycle))
    >>> cycle
    ['D', 'C', 'B', 'A', 'D']
    >>> cost
    31
    >>> incycle = ["D", "B", "A", "C", "D"]
    >>> cycle = approx.threshold_accepting_tsp(G, incycle, source="D")
    >>> cost = sum(G[n][nbr]["weight"] for n, nbr in nx.utils.pairwise(cycle))
    >>> cycle
    ['D', 'C', 'B', 'A', 'D']
    >>> cost
    31

    Notes
    -----
    Threshold Accepting is a metaheuristic local search algorithm.
    The main characteristic of this algorithm is that it accepts
    even solutions which lead to the increase of the cost in order
    to escape from low quality local optimal solutions.

    This algorithm needs an initial solution. This solution can be
    constructed by a simple greedy algorithm. At every iteration, it
    selects thoughtfully a neighbor solution.
    Consider $c(x)$ cost of current solution and $c(x')$ cost of
    neighbor solution.
    If $c(x') - c(x) <= threshold$ then the neighbor solution becomes the current
    solution for the next iteration, where the threshold is named threshold.

    In comparison to the Simulated Annealing algorithm, the Threshold
    Accepting algorithm does not accept very low quality solutions
    (due to the presence of the threshold value). In the case of
    Simulated Annealing, even a very low quality solution can
    be accepted with probability $p$.

    Time complexity:
    It has a running time $O(m * n * |V|)$ where $m$ and $n$ are the number
    of times the outer and inner loop run respectively.

    For more information and how algorithm is inspired see:
    https://doi.org/10.1016/0021-9991(90)90201-B

    See Also
    --------
    simulated_annealing_tsp

    """
    if len(G) < 2:
        raise nx.NetworkXError("G must have at least two nodes.")
    if move == "1-1":
        move = swap_two_nodes
    elif move == "1-0":
        move = move_one_node
    if init_cycle == "greedy":
        # Construct an initial solution using a greedy algorithm.
        cycle = greedy_tsp(G, weight=weight, source=source)
        if G.number_of_nodes() == 2:
            return cycle

    else:
        cycle = list(init_cycle)
        if not cycle:
            raise nx.NetworkXError("init_cycle must not be empty.")
        if source is None:
            source = cycle[0]
        elif source != cycle[0]:
            raise nx.NetworkXError("source must be first node in init_cycle")
        if cycle[0] != cycle[-1]:
            raise nx.NetworkXError("init_cycle must be a cycle. (return to start)")

        if len(cycle) - 1 != len(G) or len(set(G.nbunch_iter(cycle))) != len(G):
            raise nx.NetworkXError("init_cycle is not all and only nodes.")

        # Check that G is a complete graph
        N = len(G) - 1
        # This check ignores selfloops which is what we want here.
        if any(len(nbrdict) - (n in nbrdict) != N for n, nbrdict in G.adj.items()):
            raise nx.NetworkXError("G must be a complete graph.")

        if G.number_of_nodes() == 2:
            neighbor = next(n for n in G.neighbors(source) if n != source)
            return [source, neighbor, source]

    # Find the cost of initial solution
    cost = _cycle_cost(G, cycle, weight)

    count = 0
    best_cycle = cycle.copy()
    best_cost = cost
    while count <= max_iterations:
        count += 1
        accepted = False
        for i in range(N_inner):
            adj_sol = move(cycle.copy(), seed)
            adj_cost = _cycle_cost(G, adj_sol, weight)
            delta = _cost_diff(adj_cost, cost)
            if _cost_le(delta, threshold):
                accepted = True

                # Set current solution the adjacent solution.
                cycle = adj_sol
                cost = adj_cost

                if _cost_lt(cost, best_cost):
                    count = 0
                    best_cycle = cycle.copy()
                    best_cost = cost
        if accepted:
            threshold = _decay_param(threshold, alpha)

    return best_cycle
