"""Graph diameter, radius, eccentricity and other properties."""

import math
import sys
from collections.abc import Mapping

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = [
    "eccentricity",
    "diameter",
    "harmonic_diameter",
    "radius",
    "periphery",
    "center",
    "centroid",
    "barycenter",
    "resistance_distance",
    "kemeny_constant",
    "effective_graph_resistance",
]


def _float_epsilon(x):
    """Return machine epsilon for inexact float scalars, or None for exact types."""
    if type(x) is int:
        return None
    if type(x) is float or isinstance(x, float):
        return sys.float_info.epsilon
    dtype = getattr(x, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", None) == "f":
        import numpy as np

        return float(np.finfo(dtype).eps)
    return None


def _unwrap_edge_scalar(x):
    """Unwrap 0-d scalar wrappers (e.g. NumPy scalars) matching Dijkstra."""
    if getattr(x, "ndim", None) == 0:
        item_fn = getattr(x, "item", None)
        if callable(item_fn):
            return item_fn()
    return x


def _edge_weight_epsilon(x):
    """Return machine epsilon for a raw edge weight after Dijkstra scalar unwrapping."""
    x = _unwrap_edge_scalar(x)
    if x is None or type(x) is int:
        return None
    if type(x) is float:
        return None if x != x else sys.float_info.epsilon
    return _float_epsilon(x)


def _extrema_bounding(G, compute="diameter", weight=None):
    """Compute requested extreme distance metric of undirected graph G

    Computation is based on smart lower and upper bounds, and in practice
    linear in the number of nodes, rather than quadratic (except for some
    border cases such as complete graphs or circle shaped graphs).

    Parameters
    ----------
    G : NetworkX graph
       An undirected graph

    compute : string denoting the requesting metric
       "diameter" for the maximal eccentricity value,
       "radius" for the minimal eccentricity value,
       "periphery" for the set of nodes with eccentricity equal to the diameter,
       "center" for the set of nodes with eccentricity equal to the radius,
       "eccentricities" for the maximum distance from each node to all other nodes in G

    weight : string, function, or None
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

        If this is None, every edge has weight/distance/cost 1.

        Weights stored as floating point values can lead to small round-off
        errors in distances. Use integer weights to avoid this.

        Weights should be positive, since they are distances.

    Returns
    -------
    value : value of the requested metric
       int for "diameter" and "radius" or
       list of nodes for "center" and "periphery" or
       dictionary of eccentricity values keyed by node for "eccentricities"

    Raises
    ------
    NetworkXError
        If the graph consists of multiple components
    ValueError
        If `compute` is not one of "diameter", "radius", "periphery", "center", or "eccentricities".

    Notes
    -----
    This algorithm was proposed in [1]_ and discussed further in [2]_ and [3]_.

    References
    ----------
    .. [1] F. W. Takes, W. A. Kosters,
       "Determining the diameter of small world networks."
       Proceedings of the 20th ACM international conference on Information and
       knowledge management, 2011
       https://dl.acm.org/doi/abs/10.1145/2063576.2063748
    .. [2] F. W. Takes, W. A. Kosters,
       "Computing the Eccentricity Distribution of Large Graphs."
       Algorithms, 2013
       https://www.mdpi.com/1999-4893/6/1/100
    .. [3] M. Borassi, P. Crescenzi, M. Habib, W. A. Kosters, A. Marino, F. W. Takes,
       "Fast diameter and radius BFS-based computation in (weakly connected)
       real-world graphs: With an application to the six degrees of separation
       games."
       Theoretical Computer Science, 2015
       https://www.sciencedirect.com/science/article/pii/S0304397515001644
    """
    if len(G) == 0:
        raise nx.NetworkXPointlessConcept(f"Cannot compute {compute} of a null graph.")

    # init variables
    degrees = dict(G.degree())  # start with the highest degree node
    minlowernode = max(degrees, key=degrees.get)
    N = len(degrees)  # number of nodes
    # alternate between smallest lower and largest upper bound
    high = False
    # status variables
    ecc_lower = dict.fromkeys(G, 0)
    ecc_upper = dict.fromkeys(G, None)
    candidates = set(G)

    # bound extremes across ruled-out nodes and all nodes
    ro_minlower = None
    ro_maxlower = None
    ro_minupper = None
    ro_maxupper = None
    minlower = None
    maxlower = None
    minupper = None
    maxupper = None

    evaluated = set()
    float_eps = None
    applied_eps = None
    lower_factor = 1.0
    upper_factor = 1.0
    exact_float_grid = False

    # Determine float_eps before iteration 1 updates bounds or rules out nodes.
    inspect_weight = None
    if weight is not None:
        raw_float_eps = None
        grid_ok = True
        grid_min_lsb = None
        grid_max_msb = None
        hop_bits = (2 * N).bit_length()

        def _record_weight(val):
            nonlocal raw_float_eps, grid_ok, grid_min_lsb, grid_max_msb
            val = _unwrap_edge_scalar(val)
            if val is None:
                return None
            t_val = type(val)
            if t_val is float:
                if val != val:
                    return None
                eps = sys.float_info.epsilon
                if raw_float_eps is None or eps > raw_float_eps:
                    raw_float_eps = eps
                if grid_ok:
                    if not math.isfinite(val) or val < 0.0:
                        grid_ok = False
                    elif val > 0.0:
                        num, den = val.as_integer_ratio()
                        if den == 1:
                            lsb = (num & -num).bit_length() - 1
                            msb = num.bit_length()
                        else:
                            p = den.bit_length() - 1
                            lsb = -p
                            msb = num.bit_length() - p
                        if grid_min_lsb is None or lsb < grid_min_lsb:
                            grid_min_lsb = lsb
                        if grid_max_msb is None or msb > grid_max_msb:
                            grid_max_msb = msb
                        if (
                            grid_max_msb - grid_min_lsb + hop_bits > 53
                            or grid_max_msb + hop_bits > 1023
                        ):
                            grid_ok = False
                return val
            if t_val is int:
                if grid_ok:
                    if val < 0:
                        grid_ok = False
                    elif val > 0:
                        lsb = (val & -val).bit_length() - 1
                        msb = val.bit_length()
                        if grid_min_lsb is None or lsb < grid_min_lsb:
                            grid_min_lsb = lsb
                        if grid_max_msb is None or msb > grid_max_msb:
                            grid_max_msb = msb
                        if (
                            grid_max_msb - grid_min_lsb + hop_bits > 53
                            or grid_max_msb + hop_bits > 1023
                        ):
                            grid_ok = False
                return val
            grid_ok = False
            eps = _float_epsilon(val)
            if eps is not None and (raw_float_eps is None or eps > raw_float_eps):
                raw_float_eps = eps
            return val

        if callable(weight):

            def _inspect_weight(u, v, d):
                w = weight(u, v, d)
                if u != v and w is not None:
                    _record_weight(w)
                return w

            inspect_weight = _inspect_weight
        else:
            is_uniform_pos_float = True
            uniform_w = None
            for u, v, val in G.edges(data=weight, default=1):
                if u == v:
                    if val is None:
                        continue
                    uval = _unwrap_edge_scalar(val)
                    if type(uval) is int:
                        if uval < 0:
                            is_uniform_pos_float = False
                    elif type(uval) is float:
                        if uval < 0.0:
                            is_uniform_pos_float = False
                    else:
                        is_uniform_pos_float = False
                    continue
                uval = _record_weight(val)
                if is_uniform_pos_float:
                    if type(uval) is float and uval > 0.0 and math.isfinite(uval):
                        if uniform_w is None:
                            uniform_w = uval
                        elif uval != uniform_w:
                            is_uniform_pos_float = False
                    else:
                        is_uniform_pos_float = False

            if grid_ok and raw_float_eps == sys.float_info.epsilon:
                exact_float_grid = True
            else:
                float_eps = raw_float_eps
                if (
                    float_eps is not None
                    and is_uniform_pos_float
                    and uniform_w is not None
                    and N > 1
                    and N <= (1 << 50)
                    and uniform_w <= sys.float_info.max / (2 * N)
                ):
                    hop_result = _extrema_bounding(G, compute=compute, weight=None)
                    if compute in ("center", "periphery"):
                        return hop_result
                    if compute in ("diameter", "radius"):
                        acc = 0
                        for _ in range(hop_result):
                            acc += uniform_w
                        return acc
                    if compute == "eccentricities":
                        max_hops = max(hop_result.values())
                        hop_to_dist = [0]
                        acc = 0
                        for _ in range(max_hops):
                            acc += uniform_w
                            hop_to_dist.append(acc)
                        return {v: hop_to_dist[k] for v, k in hop_result.items()}
                    return hop_result

    # repeat the following until there are no more candidates
    while candidates:
        if high:
            current = maxuppernode  # select node with largest upper bound
        else:
            current = minlowernode  # select node with smallest lower bound
        high = not high

        # get distances from/to current node and derive eccentricity
        iter_weight = (
            inspect_weight if (not evaluated and inspect_weight is not None) else weight
        )
        dist = nx.shortest_path_length(G, source=current, weight=iter_weight)

        if len(dist) != N:
            msg = "Cannot compute metric because graph is not connected."
            raise nx.NetworkXError(msg)
        current_ecc = max(dist.values())

        if weight is not None:
            if not evaluated and inspect_weight is not None:
                if grid_ok and raw_float_eps == sys.float_info.epsilon:
                    exact_float_grid = True
                else:
                    float_eps = raw_float_eps
            for val in dist.values():
                if type(val) is int:
                    continue
                if type(val) is float:
                    if exact_float_grid:
                        continue
                    eps = sys.float_info.epsilon
                else:
                    eps = _float_epsilon(val)
                if eps is not None and (float_eps is None or eps > float_eps):
                    float_eps = eps
            if float_eps is not None and float_eps != applied_eps:
                applied_eps = float_eps
                # Account for up to N-2 path additions plus triangle-bound rounding
                lower_factor = (1.0 - float_eps) ** (N + 1)
                try:
                    upper_factor = (1.0 + 2.0 * float_eps) ** (N + 1)
                except OverflowError:
                    upper_factor = math.inf
                if evaluated:
                    # Defensive fallback if a wider float precision is first observed
                    # after iteration 1 (e.g., custom numeric addition or backend):
                    # re-admit unevaluated nodes with fresh bounds and rebuild ro_*.
                    candidates = set(G) - evaluated
                    for i in candidates:
                        ecc_lower[i] = 0
                        ecc_upper[i] = None
                    ro_minlower = ro_minupper = min(ecc_lower[v] for v in evaluated)
                    ro_maxlower = ro_maxupper = max(ecc_lower[v] for v in evaluated)

        # (re)set bound extremes from ruled-out nodes before scanning candidates
        minlower = ro_minlower
        maxlower = ro_maxlower
        minupper = ro_minupper
        maxupper = ro_maxupper
        maxuppernode = None
        minlowernode = None

        # update node bounds
        ecc_lower[current] = current_ecc
        ecc_upper[current] = current_ecc
        if float_eps is None:
            for i in candidates:
                if i != current:
                    # update eccentricity bounds
                    d = dist[i]
                    ecc_lower[i] = max(ecc_lower[i], d, current_ecc - d)
                    new_upp = current_ecc + d
                    if ecc_upper[i] is None or new_upp < ecc_upper[i]:
                        ecc_upper[i] = new_upp

                # update min/max values of lower and upper bounds
                if minlower is None or ecc_lower[i] < minlower:
                    minlower = ecc_lower[i]
                if maxlower is None or ecc_lower[i] > maxlower:
                    maxlower = ecc_lower[i]
                if minupper is None or ecc_upper[i] < minupper:
                    minupper = ecc_upper[i]
                if maxupper is None or ecc_upper[i] > maxupper:
                    maxupper = ecc_upper[i]
        else:
            ce_f = float(current_ecc)
            ce_scaled = ce_f * lower_factor
            ce_finite = math.isfinite(ce_f)
            for i in candidates:
                if i != current:
                    d_f = float(dist[i])
                    if ce_finite and math.isfinite(d_f):
                        low_d = d_f * lower_factor
                        if low_d > 0.0:
                            low_d = max(0.0, math.nextafter(low_d, -math.inf))
                        low_diff = ce_scaled - d_f
                        if low_diff > 0.0:
                            low_diff = max(0.0, math.nextafter(low_diff, -math.inf))
                        else:
                            low_diff = 0.0
                        cand_low = low_d if low_d >= low_diff else low_diff
                        if cand_low > ecc_lower[i]:
                            ecc_lower[i] = cand_low

                        new_upp = (ce_f + d_f) * upper_factor
                        if new_upp > 0.0 and math.isfinite(new_upp):
                            new_upp = math.nextafter(new_upp, math.inf)
                    else:
                        new_upp = math.inf
                    if ecc_upper[i] is None or new_upp < ecc_upper[i]:
                        ecc_upper[i] = new_upp

                # update min/max values of lower and upper bounds
                if minlower is None or ecc_lower[i] < minlower:
                    minlower = ecc_lower[i]
                if maxlower is None or ecc_lower[i] > maxlower:
                    maxlower = ecc_lower[i]
                if minupper is None or ecc_upper[i] < minupper:
                    minupper = ecc_upper[i]
                if maxupper is None or ecc_upper[i] > maxupper:
                    maxupper = ecc_upper[i]

        # update candidate set
        if compute == "diameter":
            if maxlower >= maxupper:
                break
            ruled_out = {
                i
                for i in candidates
                if ecc_upper[i] <= maxlower and 2 * ecc_lower[i] > maxupper
            }
        elif compute == "radius":
            if minlower >= minupper:
                break
            ruled_out = {
                i
                for i in candidates
                if ecc_lower[i] >= minupper and ecc_upper[i] + 1 <= 2 * minlower
            }
        elif compute == "periphery":
            ruled_out = {
                i
                for i in candidates
                if ecc_upper[i] < maxlower
                and ecc_lower[i] < maxlower
                and (maxlower >= maxupper or ecc_lower[i] > maxupper)
            }
        elif compute == "center":
            ruled_out = {
                i
                for i in candidates
                if ecc_lower[i] > minupper
                and ecc_upper[i] > minupper
                and (minlower >= minupper or ecc_upper[i] + 1 < 2 * minlower)
            }
        elif compute == "eccentricities":
            ruled_out = set()
        else:
            msg = "compute must be one of 'diameter', 'radius', 'periphery', 'center', 'eccentricities'"
            raise ValueError(msg)

        if float_eps is None:
            ruled_out.update(i for i in candidates if ecc_lower[i] == ecc_upper[i])
        ruled_out.add(current)
        evaluated.add(current)
        for i in ruled_out:
            low = ecc_lower[i]
            upp = ecc_upper[i]
            if ro_minlower is None or low < ro_minlower:
                ro_minlower = low
            if ro_maxlower is None or low > ro_maxlower:
                ro_maxlower = low
            if ro_minupper is None or upp < ro_minupper:
                ro_minupper = upp
            if ro_maxupper is None or upp > ro_maxupper:
                ro_maxupper = upp
        candidates -= ruled_out

        #        for i in ruled_out:
        #            print("removing %g: ecc_u: %g maxl: %g ecc_l: %g maxu: %g"%
        #                    (i,ecc_upper[i],maxlower,ecc_lower[i],maxupper))
        #        print("node %g: ecc_u: %g maxl: %g ecc_l: %g maxu: %g"%
        #                    (4,ecc_upper[4],maxlower,ecc_lower[4],maxupper))
        #        print("NODE 4: %g"%(ecc_upper[4] <= maxlower))
        #        print("NODE 4: %g"%(2 * ecc_lower[4] >= maxupper))
        #        print("NODE 4: %g"%(ecc_upper[4] <= maxlower
        #                            and 2 * ecc_lower[4] >= maxupper))

        # updating maxuppernode and minlowernode for selection in next round
        for i in candidates:
            if (
                minlowernode is None
                or (
                    ecc_lower[i] == ecc_lower[minlowernode]
                    and degrees[i] > degrees[minlowernode]
                )
                or (ecc_lower[i] < ecc_lower[minlowernode])
            ):
                minlowernode = i

            if (
                maxuppernode is None
                or (
                    ecc_upper[i] == ecc_upper[maxuppernode]
                    and degrees[i] > degrees[maxuppernode]
                )
                or (ecc_upper[i] > ecc_upper[maxuppernode])
            ):
                maxuppernode = i

        # print status update
    #        print (" min=" + str(minlower) + "/" + str(minupper) +
    #        " max=" + str(maxlower) + "/" + str(maxupper) +
    #        " candidates: " + str(len(candidates)))
    #        print("cand:",candidates)
    #        print("ecc_l",ecc_lower)
    #        print("ecc_u",ecc_upper)
    #        wait = input("press Enter to continue")

    # return the correct value of the requested metric
    if compute == "diameter":
        return maxlower
    if compute == "radius":
        return minupper
    if compute == "periphery":
        p = [v for v in G if ecc_lower[v] == maxlower]
        return p
    if compute == "center":
        c = [v for v in G if ecc_upper[v] == minupper]
        return c
    if compute == "eccentricities":
        return ecc_lower
    return None


@nx._dispatchable(edge_attrs="weight")
def eccentricity(G, v=None, sp=None, weight=None):
    """Returns the eccentricity of nodes in G.

    The eccentricity of a node v is the maximum distance from v to
    all other nodes in G.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    v : node, optional
       Return value of specified node

    sp : dict of dicts, optional
       All pairs shortest path lengths as a dictionary of dictionaries

    weight : string, function, or None (default=None)
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

        If this is None, every edge has weight/distance/cost 1.

        Weights stored as floating point values can lead to small round-off
        errors in distances. Use integer weights to avoid this.

        Weights should be positive, since they are distances.

    Returns
    -------
    ecc : dictionary
       A dictionary of eccentricity values keyed by node.

    Raises
    ------
    NetworkXPointlessConcept
        If G is a null graph.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> dict(nx.eccentricity(G))
    {1: 2, 2: 3, 3: 2, 4: 2, 5: 3}

    >>> dict(
    ...     nx.eccentricity(G, v=[1, 5])
    ... )  # This returns the eccentricity of node 1 & 5
    {1: 2, 5: 3}

    """
    #    if v is None:                # none, use entire graph
    #        nodes=G.nodes()
    #    elif v in G:               # is v a single node
    #        nodes=[v]
    #    else:                      # assume v is a container of nodes
    #        nodes=v

    if len(G) == 0:
        raise nx.NetworkXPointlessConcept(
            "Cannot compute eccentricity of a null graph."
        )

    order = G.order()
    e = {}
    for n in G.nbunch_iter(v):
        if sp is None:
            length = nx.shortest_path_length(G, source=n, weight=weight)

            L = len(length)
        else:
            try:
                length = sp[n]
                L = len(length)
            except TypeError as err:
                raise nx.NetworkXError('Format of "sp" is invalid.') from err
        if L != order:
            if G.is_directed():
                msg = (
                    "Found infinite path length because the digraph is not"
                    " strongly connected"
                )
            else:
                msg = "Found infinite path length because the graph is not connected"
            raise nx.NetworkXError(msg)

        e[n] = max(length.values())

    if v in G:
        return e[v]  # return single value
    return e


@nx._dispatchable(edge_attrs="weight")
def diameter(G, e=None, usebounds=False, weight=None):
    """Returns the diameter of the graph G.

    The diameter is the maximum eccentricity.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    e : eccentricity dictionary, optional
      A precomputed dictionary of eccentricities.

    usebounds : bool, optional
        If `True`, use extrema bounding (see Notes) when computing the diameter
        for undirected graphs. Extrema bounding may accelerate the
        distance calculation for some graphs. `usebounds` is ignored if `G` is
        directed or if `e` is not `None`. Default is `False`.

    weight : string, function, or None
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

        If this is None, every edge has weight/distance/cost 1.

        Weights stored as floating point values can lead to small round-off
        errors in distances. Use integer weights to avoid this.

        Weights should be positive, since they are distances.

    Returns
    -------
    d : integer
       Diameter of graph

    Raises
    ------
    NetworkXError
        If G has multiple components.
    NetworkXPointlessConcept
        If G is a null graph.

    Notes
    -----
    When ``usebounds=True``, the computation makes use of smart lower
    and upper bounds and is often linear in the number of nodes, rather than
    quadratic (except for some border cases such as complete graphs or circle
    shaped-graphs).

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> nx.diameter(G)
    3

    See Also
    --------
    eccentricity
    """
    if usebounds is True and e is None and not G.is_directed():
        return _extrema_bounding(G, compute="diameter", weight=weight)
    if e is None:
        e = eccentricity(G, weight=weight)
    return max(e.values())


@nx._dispatchable(edge_attrs="weight")
def harmonic_diameter(G, sp=None, *, weight=None):
    """Returns the harmonic diameter of the graph G.

    The harmonic diameter of a graph is the harmonic mean of the distances
    between all pairs of distinct vertices. Graphs that are not strongly
    connected have infinite diameter and mean distance, making such
    measures not useful. Restricting the diameter or mean distance to
    finite distances yields paradoxical values (e.g., a perfect match
    would have diameter one). The harmonic mean handles gracefully
    infinite distances (e.g., a perfect match has harmonic diameter equal
    to the number of vertices minus one), making it possible to assign a
    meaningful value to all graphs.

    Note that in [1] the harmonic diameter is called "connectivity length":
    however, "harmonic diameter" is a more standard name from the
    theory of metric spaces. The name "harmonic mean distance" is perhaps
    a more descriptive name, but is not used in the literature, so we use the
    name "harmonic diameter" here.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    sp : dict of dicts, optional
       All-pairs shortest path lengths as a dictionary of dictionaries

    weight : string, function, or None (default=None)
        If None, every edge has weight/distance 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If a function, the weight of an edge is the value returned by the function.
        The function must accept exactly three positional arguments:
        the two endpoints of an edge and the dictionary of edge attributes for
        that edge. The function must return a number.

    Returns
    -------
    hd : float
       Harmonic diameter of graph

    References
    ----------
    .. [1] Massimo Marchiori and Vito Latora, "Harmony in the small-world".
           *Physica A: Statistical Mechanics and Its Applications*
           285(3-4), pages 539-546, 2000.
           <https://doi.org/10.1016/S0378-4371(00)00311-3>
    """
    order = G.order()

    scaled_sum = 0
    scale_exp = 0
    for n in G:
        if sp is None:
            length = nx.single_source_dijkstra_path_length(G, n, weight=weight)
        else:
            try:
                length = sp[n]
                len(length)
            except TypeError as err:
                raise nx.NetworkXError('Format of "sp" is invalid.') from err

        for d in length.values():
            # Note that this will skip the zero distance from n to itself,
            # as it should be, but also zero-weight paths in weighted graphs.
            if d == 0:
                continue
            is_inexact = type(d) is float or (
                type(d) is not int
                and (
                    isinstance(d, float)
                    or getattr(getattr(d, "dtype", None), "kind", None) == "f"
                )
            )
            if not is_inexact and scale_exp == 0:
                scaled_sum += 1 / d
                continue
            df = float(d)
            if not math.isfinite(df):
                if math.isnan(df):
                    scaled_sum = math.nan
                continue
            if (
                scale_exp == 0
                and 1e-100 <= abs(df) <= 1e100
                and abs(scaled_sum) < 1e150
            ):
                scaled_sum += 1.0 / df
                continue
            m, e = math.frexp(df)
            if scaled_sum == 0:
                scale_exp = e
                scaled_sum = 1.0 / m
            else:
                if math.isnan(scaled_sum):
                    continue
                if scale_exp - e > 500:
                    scaled_sum = math.ldexp(float(scaled_sum), e - scale_exp)
                    scale_exp = e
                    scaled_sum += 1.0 / m
                else:
                    scaled_sum = float(scaled_sum) + math.ldexp(1.0 / m, scale_exp - e)
                if abs(scaled_sum) > 1e150:
                    scaled_sum = math.ldexp(scaled_sum, -500)
                    scale_exp -= 500

    if scaled_sum != 0:
        if scale_exp == 0:
            return order * (order - 1) / scaled_sum
        try:
            return math.ldexp(order * (order - 1) / scaled_sum, scale_exp)
        except OverflowError:
            return math.copysign(math.inf, scaled_sum)
    if order > 1:
        return math.inf
    return math.nan


@nx._dispatchable(edge_attrs="weight")
def periphery(G, e=None, usebounds=False, weight=None):
    """Returns the periphery of the graph G.

    The periphery is the set of nodes with eccentricity equal to the diameter.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    e : eccentricity dictionary, optional
      A precomputed dictionary of eccentricities.

    usebounds : bool, optional
        If `True`, use extrema bounding (see Notes) when computing the periphery
        for undirected graphs. Extrema bounding may accelerate the
        distance calculation for some graphs. `usebounds` is ignored if `G` is
        directed or if `e` is not `None`. Default is `False`.

    weight : string, function, or None
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

        If this is None, every edge has weight/distance/cost 1.

        Weights stored as floating point values can lead to small round-off
        errors in distances. Use integer weights to avoid this.

        Weights should be positive, since they are distances.

    Returns
    -------
    p : list
       List of nodes in periphery

    Notes
    -----
    When ``usebounds=True``, the computation makes use of smart lower
    and upper bounds and is often linear in the number of nodes, rather than
    quadratic (except for some border cases such as complete graphs or circle
    shaped-graphs).

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> nx.periphery(G)
    [2, 5]

    See Also
    --------
    centroid
    center
    """
    if usebounds is True and e is None and not G.is_directed():
        return _extrema_bounding(G, compute="periphery", weight=weight)
    if e is None:
        e = eccentricity(G, weight=weight)
    diameter = max(e.values())
    p = [v for v in e if e[v] == diameter]
    return p


@nx._dispatchable(edge_attrs="weight")
def radius(G, e=None, usebounds=False, weight=None):
    """Returns the radius of the graph G.

    The radius is the minimum eccentricity.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    e : eccentricity dictionary, optional
      A precomputed dictionary of eccentricities.

    usebounds : bool, optional
        If `True`, use extrema bounding (see Notes) when computing the radius
        for undirected graphs. Extrema bounding may accelerate the
        distance calculation for some graphs. `usebounds` is ignored if `G` is
        directed or if `e` is not `None`. Default is `False`.

    weight : string, function, or None
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

        If this is None, every edge has weight/distance/cost 1.

        Weights stored as floating point values can lead to small round-off
        errors in distances. Use integer weights to avoid this.

        Weights should be positive, since they are distances.

    Returns
    -------
    r : integer
       Radius of graph

    Raises
    ------
    NetworkXError
        If G has multiple components.
    NetworkXPointlessConcept
        If G is a null graph.

    Notes
    -----
    When ``usebounds=True``, the computation makes use of smart lower
    and upper bounds and is often linear in the number of nodes, rather than
    quadratic (except for some border cases such as complete graphs or circle
    shaped-graphs).

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> nx.radius(G)
    2

    """
    if usebounds is True and e is None and not G.is_directed():
        return _extrema_bounding(G, compute="radius", weight=weight)
    if e is None:
        e = eccentricity(G, weight=weight)
    return min(e.values())


@nx._dispatchable(edge_attrs="weight")
def center(G, e=None, usebounds=False, weight=None):
    """Returns the center of the graph G.

    The center is the set of nodes with eccentricity equal to radius.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    e : eccentricity dictionary, optional
      A precomputed dictionary of eccentricities.

    usebounds : bool, optional
        If `True`, use extrema bounding (see Notes) when computing the center
        for undirected graphs. Extrema bounding may accelerate the
        distance calculation for some graphs. `usebounds` is ignored if `G` is
        directed or if `e` is not `None`. Default is `False`.

    weight : string, function, or None
        If this is a string, then edge weights will be accessed via the
        edge attribute with this key (that is, the weight of the edge
        joining `u` to `v` will be ``G.edges[u, v][weight]``). If no
        such edge attribute exists, the weight of the edge is assumed to
        be one.

        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly three
        positional arguments: the two endpoints of an edge and the
        dictionary of edge attributes for that edge. The function must
        return a number.

        If this is None, every edge has weight/distance/cost 1.

        Weights stored as floating point values can lead to small round-off
        errors in distances. Use integer weights to avoid this.

        Weights should be positive, since they are distances.

    Returns
    -------
    c : list
       List of nodes in center

    Notes
    -----
    When ``usebounds=True``, the computation makes use of smart lower
    and upper bounds and is often linear in the number of nodes, rather than
    quadratic (except for some border cases such as complete graphs or circle
    shaped-graphs).

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> list(nx.center(G))
    [1, 3, 4]

    See Also
    --------
    :func:`~networkx.algorithms.tree.distance_measures.center` : tree center
    centroid
    periphery
    :func:`~networkx.algorithms.tree.distance_measures.centroid` : tree centroid
    """
    if usebounds is True and e is None and not G.is_directed():
        return _extrema_bounding(G, compute="center", weight=weight)
    if e is None and weight is None and not G.is_directed() and nx.is_tree(G):
        return nx.tree.center(G)
    if e is None:
        e = eccentricity(G, weight=weight)
    radius = min(e.values())
    p = [v for v in e if e[v] == radius]
    return p


@nx._dispatchable(edge_attrs="weight", mutates_input={"attr": 2})
def centroid(G, weight=None, attr=None, sp=None):
    r"""Calculate centroid of a connected graph, optionally with edge weights.

    The :dfn:`centroid` of a
    :func:`connected <networkx.algorithms.components.is_connected>` graph
    :math:`G` is the subgraph induced by the set of its nodes :math:`v`
    minimizing the objective function

    .. math::

        \sum_{u \in V(G)} d_G(u, v),

    where :math:`d_G` is the (possibly weighted) :func:`path length
    <networkx.algorithms.shortest_paths.generic.shortest_path_length>`.
    This quantity is also known as the :dfn:`barycenter` or :dfn:`median`.
    See [West01]_, p. 78.

    .. versionchanged:: 3.7
       ``centroid()`` is created by a renaming of ``barycenter()``.
       The old name still works to call this function.

    Parameters
    ----------
    G : :class:`networkx.Graph`
        The connected graph :math:`G`.
    weight : :class:`str`, optional
        Passed through to
        :func:`~networkx.algorithms.shortest_paths.generic.shortest_path_length`.
    attr : :class:`str`, optional
        If given, write the value of the objective function to each node's
        `attr` attribute. Otherwise do not store the value.
    sp : dict of dicts, optional
       All pairs shortest path lengths as a dictionary of dictionaries

    Returns
    -------
    list
        Nodes of `G` that induce the centroid of `G`.

    Raises
    ------
    NetworkXNoPath
        If `G` is disconnected. `G` may appear disconnected to
        :func:`centroid` if `sp` is given but is missing shortest path
        lengths for any pairs.
    ValueError
        If `sp` and `weight` are both given.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> nx.centroid(G)
    [1, 3, 4]

    See Also
    --------
    center
    periphery
    :func:`~networkx.algorithms.tree.distance_measures.centroid` : tree centroid
    """
    if sp is not None and weight is not None:
        raise ValueError("Cannot use both sp, weight arguments together")

    if len(G) == 0:
        if sp is not None and not isinstance(sp, Mapping):
            raise nx.NetworkXError('Format of "sp" is invalid.')
        return []

    if weight is None and attr is None and sp is None:
        if not G.is_directed() and nx.is_tree(G):
            return nx.tree.centroid(G)

    if sp is None:
        sp_iter = nx.shortest_path_length(G, weight=weight)
    else:
        if not isinstance(sp, Mapping):
            raise nx.NetworkXError('Format of "sp" is invalid.')
        sp_iter = ((v, sp.get(v, {})) for v in G)
    smallest, centroid_vertices, n = None, [], len(G)
    barycentricities = {} if attr is not None else None
    for v, dists in sp_iter:
        if not isinstance(dists, Mapping):
            raise nx.NetworkXError('Format of "sp" is invalid.')
        if len(dists) < n:
            raise nx.NetworkXNoPath(
                f"Input graph {G} is disconnected, so every induced subgraph "
                "has infinite barycentricity."
            )
        barycentricity = sum(dists.values())
        if barycentricities is not None:
            barycentricities[v] = barycentricity
        if smallest is None or barycentricity < smallest:
            smallest = barycentricity
            centroid_vertices = [v]
        elif barycentricity == smallest:
            centroid_vertices.append(v)
    if barycentricities is not None:
        for v, barycentricity in barycentricities.items():
            G.nodes[v][attr] = barycentricity
        nx._clear_cache(G)
    return centroid_vertices


barycenter = centroid


def _conductance_adjacency(G, node_list, weight, invert_weight):
    """Build float64 conductance CSR adjacency matrix with self-loops removed."""
    import numpy as np

    H = G.copy()
    H.remove_edges_from(
        list(nx.selfloop_edges(H, keys=True))
        if H.is_multigraph()
        else list(nx.selfloop_edges(H))
    )
    if invert_weight and weight is not None:
        edges_iter = (
            (d for _, _, _, d in H.edges(keys=True, data=True))
            if H.is_multigraph()
            else (d for _, _, d in H.edges(data=True))
        )
        for d in edges_iter:
            w = d.get(weight, 1)
            if isinstance(w, np.number):
                w = w.item()
            if w is None:
                raise nx.NetworkXError("The weights of graph G must be finite.")
            try:
                is_zero = w == 0
            except (TypeError, ValueError, ArithmeticError) as err:
                raise nx.NetworkXError(
                    "The weights of graph G must be finite."
                ) from err
            if is_zero:
                raise ZeroDivisionError("division by zero")
            try:
                d[weight] = 1 / w
            except ZeroDivisionError:
                raise
            except (TypeError, ValueError, ArithmeticError) as err:
                raise nx.NetworkXError(
                    "The weights of graph G must be finite."
                ) from err

    try:
        A = nx.adjacency_matrix(H, nodelist=node_list, dtype=float, weight=weight)
    except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
        raise nx.NetworkXError("The weights of graph G must be finite.") from err
    if len(A.data) and not np.all(np.isfinite(A.data)):
        raise nx.NetworkXError("The weights of graph G must be finite.")
    A.eliminate_zeros()
    return A


def _householder_deflate_laplacian(L_dense):
    """Project out the constant nullspace vector 1/sqrt(n) via Householder reflection."""
    import numpy as np

    n = L_dense.shape[0]
    u = np.full(n, 1.0 / math.sqrt(n), dtype=float)
    u[0] += 1.0
    u /= np.linalg.norm(u)
    w = L_dense @ u
    p = 2.0 * w - (2.0 * float(u @ w)) * u
    Lh = L_dense - np.outer(u, p) - np.outer(p, u)
    Lred = Lh[1:, 1:]
    return 0.5 * (Lred + Lred.T)


def _psd_star_mesh_ldlt_factors(A_csr):
    """Subtraction-free Kron/star-mesh LDL^T factorization of a connected positive-
    conductance Laplacian, returning ``(d_mant, d_exp, M_T)`` where each pivot is
    ``d_k = d_mant[k] * 2**d_exp[k]`` and
    ``R(i, j) = sum_k (M_T[i, k] - M_T[j, k]) ** 2 / d_k``.
    """
    import numpy as np

    n = A_csr.shape[0]
    W = A_csr.toarray().astype(float, copy=True)
    np.fill_diagonal(W, 0.0)
    d_exp = np.empty(n - 1, dtype=np.int64)
    d_mant = np.empty(n - 1, dtype=float)
    P = np.zeros((n - 1, n), dtype=float)
    order = np.arange(n)
    w_shift = 0
    big_thresh = 8e307
    small_thresh = 2.0**-500

    for k in range(n - 1):
        rem = W[k:, k:]
        rem_max = float(np.max(rem))
        if 0.0 < rem_max < small_thresh:
            _, e_rem = math.frexp(rem_max)
            W[k:, k:] = np.ldexp(rem, -e_rem)
            w_shift += e_rem
            rem = W[k:, k:]

        piv_rel = int(np.argmax(rem.max(axis=1)))
        if piv_rel != 0:
            piv = k + piv_rel
            W[[k, piv], :] = W[[piv, k], :]
            W[:, [k, piv]] = W[:, [piv, k]]
            order[[k, piv]] = order[[piv, k]]
            P[:k, [k, piv]] = P[:k, [piv, k]]

        w = W[k, k + 1 :].copy()
        w_max = float(np.max(w))
        if w_max == 0.0:
            d_mant[k] = 0.5
            d_exp[k] = -1074 + w_shift
            P[k, n - 1] = 1.0
            continue

        w_norm = w / w_max
        s_norm = float(np.sum(w_norm))
        p = w_norm / s_norm

        m1, e1 = math.frexp(w_max)
        m2, e2 = math.frexp(s_norm)
        m_tot, e_tot = math.frexp(m1 * m2)
        d_mant[k] = m_tot
        d_exp[k] = e1 + e2 + e_tot + w_shift
        P[k, k + 1 :] = p

        # Symmetric subtraction-free Schur complement: min(w_a, w_b) * (max(w_a, w_b) / d_k)
        upd = np.outer(w, p)
        upd = np.where(w[:, None] <= w[None, :], upd, upd.T)
        np.fill_diagonal(upd, 0.0)
        sub = W[k + 1 :, k + 1 :]
        if sub.size:
            while float(np.max(sub)) > big_thresh or float(np.max(upd)) > big_thresh:
                sub *= 0.5
                upd *= 0.5
                w_shift += 1
            sub += upd

    # Anchored backward substitution eliminates spurious O(eps) cancellation on
    # strongly-coupled clusters sharing identical hitting probabilities.
    M_T = np.zeros((n, n - 1), dtype=float)
    for c in range(n - 2, -1, -1):
        M_T[c, c] = 1.0
        if c + 1 < n - 1:
            p_row = P[c, c + 1 : n]
            j_rel = int(np.argmax(p_row))
            anchor = M_T[c + 1 + j_rel, c + 1 :]
            diffs = M_T[c + 1 : n, c + 1 :] - anchor[None, :]
            M_T[c, c + 1 :] = anchor + (p_row @ diffs)

    M_T = M_T[np.argsort(order)]
    return d_mant, d_exp, M_T


def _psd_star_mesh_ldlt(A_csr):
    """Subtraction-free Kron/star-mesh LDL^T factorization of a connected positive-
    conductance Laplacian, returning ``(inv_sqrt_d, M_T)`` such that
    ``R(i, j) = sum_k ((M_T[i, k] - M_T[j, k]) * inv_sqrt_d[k]) ** 2``.
    """
    import numpy as np

    d_mant, d_exp, M_T = _psd_star_mesh_ldlt_factors(A_csr)
    half_exp = d_exp // 2
    rem_exp = (d_exp - 2 * half_exp).astype(np.int32)
    d_rem = np.ldexp(d_mant, rem_exp)
    with np.errstate(over="ignore", under="ignore"):
        inv_sqrt_d = np.ldexp(
            1.0 / np.sqrt(d_rem), np.clip(-half_exp, -1100, 1100).astype(np.int32)
        )
    return inv_sqrt_d, M_T


@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def resistance_distance(G, nodeA=None, nodeB=None, weight=None, invert_weight=True):
    """Returns the resistance distance between pairs of nodes in graph G.

    The resistance distance between two nodes of a graph is akin to treating
    the graph as a grid of resistors with a resistance equal to the provided
    weight [1]_, [2]_.

    If weight is not provided, then a weight of 1 is used for all edges.

    If two nodes are the same, the resistance distance is zero.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    nodeA : node or None, optional (default=None)
      A node within graph G.
      If None, compute resistance distance using all nodes as source nodes.

    nodeB : node or None, optional (default=None)
      A node within graph G.
      If None, compute resistance distance using all nodes as target nodes.

    weight : string or None, optional (default=None)
       The edge data key used to compute the resistance distance.
       If None, then each edge has weight 1.

    invert_weight : boolean (default=True)
        Proper calculation of resistance distance requires building the
        Laplacian matrix with the reciprocal of the weight. Not required
        if the weight is already inverted. Weight cannot be zero.

    Returns
    -------
    rd : dict or float
       If `nodeA` and `nodeB` are given, resistance distance between `nodeA`
       and `nodeB`. If `nodeA` or `nodeB` is unspecified (the default), a
       dictionary of nodes with resistance distances as the value.

    Raises
    ------
    NetworkXNotImplemented
        If `G` is a directed graph.

    NetworkXError
        If `G` is not connected, or contains no nodes,
        or `nodeA` is not in `G` or `nodeB` is not in `G`.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> round(nx.resistance_distance(G, 1, 3), 10)
    0.625

    Notes
    -----
    The implementation is based on Theorem A in [2]_. Self-loops are ignored.
    Multi-edges are contracted in one edge with weight equal to the harmonic sum of the weights.

    References
    ----------
    .. [1] Wikipedia
       "Resistance distance."
       https://en.wikipedia.org/wiki/Resistance_distance
    .. [2] D. J. Klein and M. Randic.
        Resistance distance.
        J. of Math. Chem. 12:81-95, 1993.
    """
    import numpy as np
    import scipy as sp

    if len(G) == 0:
        raise nx.NetworkXError("Graph G must contain at least one node.")
    if not nx.is_connected(G):
        raise nx.NetworkXError("Graph G must be strongly connected.")
    if nodeA is not None and nodeA not in G:
        raise nx.NetworkXError("Node A is not in graph G.")
    if nodeB is not None and nodeB not in G:
        raise nx.NetworkXError("Node B is not in graph G.")

    node_list = list(G)
    node_to_idx = {n: i for i, n in enumerate(node_list)}

    # Compute resistance distance using the Pseudo-inverse of the Laplacian
    # Self-loops are ignored
    A = _conductance_adjacency(G, node_list, weight, invert_weight)
    if len(G) == 1:
        Linv_scaled = np.zeros((1, 1), dtype=float)
        max_w = 1.0
    else:
        if (
            sp.sparse.csgraph.connected_components(
                A, directed=False, return_labels=False
            )
            > 1
        ):
            raise nx.NetworkXError("Graph G must be strongly connected.")
        all_positive = bool(np.all(A.data > 0))
        abs_data = np.abs(A.data)
        max_w = float(np.max(abs_data))
        min_w = float(np.min(abs_data))
        if all_positive and max_w / min_w > 1e4:
            inv_sqrt_d, M_T = _psd_star_mesh_ldlt(A)
            if nodeA is not None and nodeB is not None:
                i = node_to_idx[nodeA]
                j = node_to_idx[nodeB]
                with np.errstate(over="ignore", under="ignore"):
                    scaled = (M_T[i] - M_T[j]) * inv_sqrt_d
                    return float(np.sum(scaled * scaled))
            if nodeA is not None:
                i = node_to_idx[nodeA]
                with np.errstate(over="ignore", under="ignore"):
                    scaled = (M_T - M_T[i]) * inv_sqrt_d
                    dists = np.sum(scaled * scaled, axis=1)
                return {n: float(dists[j]) for n, j in node_to_idx.items()}
            if nodeB is not None:
                j = node_to_idx[nodeB]
                with np.errstate(over="ignore", under="ignore"):
                    scaled = (M_T - M_T[j]) * inv_sqrt_d
                    dists = np.sum(scaled * scaled, axis=1)
                return {n: float(dists[i]) for n, i in node_to_idx.items()}
            d = {}
            with np.errstate(over="ignore", under="ignore"):
                for n, i in node_to_idx.items():
                    scaled = (M_T - M_T[i]) * inv_sqrt_d
                    row = np.sum(scaled * scaled, axis=1)
                    d[n] = {n2: float(row[j]) for n2, j in node_to_idx.items()}
            return d

        A_scaled = A.copy()
        A_scaled.data = A_scaled.data / max_w
        D = sp.sparse.dia_array((A_scaled.sum(axis=1), 0), shape=A.shape).tocsr()
        L_scaled = D - A_scaled
        if len(L_scaled.data) and not np.all(np.isfinite(L_scaled.data)):
            raise nx.NetworkXError("The weights of graph G must be finite.")
        Linv_scaled = np.linalg.pinv(L_scaled.toarray(), hermitian=True)

    # Return relevant distances
    if nodeA is not None and nodeB is not None:
        i = node_to_idx[nodeA]
        j = node_to_idx[nodeB]
        return (
            Linv_scaled.item(i, i)
            + Linv_scaled.item(j, j)
            - Linv_scaled.item(i, j)
            - Linv_scaled.item(j, i)
        ) / max_w

    elif nodeA is not None:
        i = node_to_idx[nodeA]
        d = {}
        for n, j in node_to_idx.items():
            d[n] = (
                Linv_scaled.item(i, i)
                + Linv_scaled.item(j, j)
                - Linv_scaled.item(i, j)
                - Linv_scaled.item(j, i)
            ) / max_w
        return d

    elif nodeB is not None:
        j = node_to_idx[nodeB]
        d = {}
        for n, i in node_to_idx.items():
            d[n] = (
                Linv_scaled.item(i, i)
                + Linv_scaled.item(j, j)
                - Linv_scaled.item(i, j)
                - Linv_scaled.item(j, i)
            ) / max_w
        return d

    else:
        d = {}
        for n, i in node_to_idx.items():
            d[n] = {}
            for n2, j in node_to_idx.items():
                d[n][n2] = (
                    Linv_scaled.item(i, i)
                    + Linv_scaled.item(j, j)
                    - Linv_scaled.item(i, j)
                    - Linv_scaled.item(j, i)
                ) / max_w
        return d


@not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def effective_graph_resistance(G, weight=None, invert_weight=True):
    """Returns the Effective graph resistance of G.

    Also known as the Kirchhoff index.

    The effective graph resistance is defined as the sum
    of the resistance distance of every node pair in G [1]_.

    If weight is not provided, then a weight of 1 is used for all edges.

    The effective graph resistance of a disconnected graph is infinite.

    Parameters
    ----------
    G : NetworkX graph
       A graph

    weight : string or None, optional (default=None)
       The edge data key used to compute the effective graph resistance.
       If None, then each edge has weight 1.

    invert_weight : boolean (default=True)
        Proper calculation of resistance distance requires building the
        Laplacian matrix with the reciprocal of the weight. Not required
        if the weight is already inverted. Weight cannot be zero.

    Returns
    -------
    RG : float
        The effective graph resistance of `G`.

    Raises
    ------
    NetworkXNotImplemented
        If `G` is a directed graph.

    NetworkXError
        If `G` does not contain any nodes.

    Examples
    --------
    >>> G = nx.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> round(nx.effective_graph_resistance(G), 10)
    10.25

    Notes
    -----
    The implementation is based on Theorem 2.2 in [2]_. Self-loops are ignored.
    Multi-edges are contracted in one edge with weight equal to the harmonic sum of the weights.

    References
    ----------
    .. [1] Wolfram
       "Kirchhoff Index."
       https://mathworld.wolfram.com/KirchhoffIndex.html
    .. [2] W. Ellens, F. M. Spieksma, P. Van Mieghem, A. Jamakovic, R. E. Kooij.
        Effective graph resistance.
        Lin. Alg. Appl. 435:2491-2506, 2011.
    """
    import numpy as np
    import scipy as sp

    if len(G) == 0:
        raise nx.NetworkXError("Graph G must contain at least one node.")

    # Disconnected graphs have infinite Effective graph resistance
    if not nx.is_connected(G):
        return float("inf")

    # Strip self-loops and build float64 conductance adjacency matrix
    A = _conductance_adjacency(G, list(G), weight, invert_weight)
    n = G.number_of_nodes()
    if n == 1:
        return 0.0
    if (
        sp.sparse.csgraph.connected_components(A, directed=False, return_labels=False)
        > 1
    ):
        return float("inf")

    all_positive = bool(np.all(A.data > 0))
    abs_data = np.abs(A.data)
    max_w = float(np.max(abs_data))
    min_w = float(np.min(abs_data))
    if all_positive and max_w / min_w > 1e4:
        inv_sqrt_d, M_T = _psd_star_mesh_ldlt(A)
        xc = M_T - M_T.mean(axis=0, keepdims=True)
        with np.errstate(over="ignore", under="ignore"):
            scaled = xc * inv_sqrt_d[None, :]
            return float(np.sum(scaled * scaled) * n)

    A_scaled = A.copy()
    A_scaled.data = A_scaled.data / max_w
    D = sp.sparse.dia_array((A_scaled.sum(axis=1), 0), shape=A.shape).tocsr()
    L_scaled = D - A_scaled
    if len(L_scaled.data) and not np.all(np.isfinite(L_scaled.data)):
        raise nx.NetworkXError("The weights of graph G must be finite.")

    # Deflate the constant nullspace vector analytically before eigendecomposition
    L_red = _householder_deflate_laplacian(L_scaled.toarray())
    mu = sp.linalg.eigvalsh(L_red)
    if not all_positive:
        tol = n * np.finfo(float).eps * float(np.max(np.abs(mu)))
        mu = mu[np.abs(mu) > tol]

    # Compute Effective graph resistance based on spectrum of the Laplacian
    # Self-loops are ignored
    with np.errstate(over="ignore"):
        return float((np.sum(1.0 / mu) / max_w) * n)


@nx.utils.not_implemented_for("directed")
@nx._dispatchable(edge_attrs="weight")
def kemeny_constant(G, *, weight=None):
    """Returns the Kemeny constant of the given graph.

    The *Kemeny constant* (or Kemeny's constant) of a graph `G`
    can be computed by regarding the graph as a Markov chain.
    The Kemeny constant is then the expected number of time steps
    to transition from a starting state i to a random destination state
    sampled from the Markov chain's stationary distribution.
    The Kemeny constant is independent of the chosen initial state [1]_.

    The Kemeny constant measures the time needed for spreading
    across a graph. Low values indicate a closely connected graph
    whereas high values indicate a spread-out graph.

    If weight is not provided, then a weight of 1 is used for all edges.

    Since `G` represents a Markov chain, the weights must be positive.

    Parameters
    ----------
    G : NetworkX graph

    weight : string or None, optional (default=None)
       The edge data key used to compute the Kemeny constant.
       If None, then each edge has weight 1.

    Returns
    -------
    float
        The Kemeny constant of the graph `G`.

    Raises
    ------
    NetworkXNotImplemented
        If the graph `G` is directed.

    NetworkXError
        If the graph `G` is not connected, or contains no nodes,
        or has edges with negative weights.

    Examples
    --------
    >>> G = nx.complete_graph(5)
    >>> round(nx.kemeny_constant(G), 10)
    3.2

    Notes
    -----
    The implementation is based on equation (3.3) in [2]_.
    Self-loops are allowed and indicate a Markov chain where
    the state can remain the same. Multi-edges are contracted
    in one edge with weight equal to the sum of the weights.

    References
    ----------
    .. [1] Wikipedia
       "Kemeny's constant."
       https://en.wikipedia.org/wiki/Kemeny%27s_constant
    .. [2] Lovász L.
        Random walks on graphs: A survey.
        Paul Erdös is Eighty, vol. 2, Bolyai Society,
        Mathematical Studies, Keszthely, Hungary (1993), pp. 1-46
    """
    import numpy as np
    import scipy as sp

    if len(G) == 0:
        raise nx.NetworkXError("Graph G must contain at least one node.")
    if not nx.is_connected(G):
        raise nx.NetworkXError("Graph G must be connected.")
    if weight is not None:
        try:
            is_neg = nx.is_negatively_weighted(G, weight=weight)
        except (TypeError, ValueError, ArithmeticError) as err:
            raise nx.NetworkXError("The weights of graph G must be finite.") from err
        if is_neg:
            raise nx.NetworkXError("The weights of graph G must be nonnegative.")

    # Compute matrix H = D^-1/2 A D^-1/2
    try:
        A = nx.adjacency_matrix(G, dtype=float, weight=weight)
    except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
        raise nx.NetworkXError("The weights of graph G must be finite.") from err
    if len(A.data) and not np.all(np.isfinite(A.data)):
        raise nx.NetworkXError("The weights of graph G must be finite.")
    if len(G) == 1:
        return 0.0
    A.eliminate_zeros()
    if (
        sp.sparse.csgraph.connected_components(A, directed=False, return_labels=False)
        > 1
    ):
        raise nx.NetworkXError("Graph G must be connected.")
    # Per-node binary-exponent scaling avoids both overflow and underflow
    # when edge weights span extreme orders of magnitude.
    n = A.shape[0]
    A_coo = A.tocoo()
    rows = A_coo.row
    cols = A_coo.col
    data = A_coo.data
    row_max = np.zeros(n, dtype=float)
    np.maximum.at(row_max, rows, data)
    _, exps = np.frexp(row_max)
    exps = exps.astype(np.int64)
    d_tilde = np.bincount(rows, weights=np.ldexp(data, -exps[rows]), minlength=n)
    exp_sum = exps[rows] + exps[cols]
    h_data = (
        np.ldexp(data, -(exp_sum // 2))
        * np.where(exp_sum & 1, math.sqrt(0.5), 1.0)
        / np.sqrt(d_tilde[rows] * d_tilde[cols])
    )
    H = sp.sparse.coo_array((h_data, (rows, cols)), shape=(n, n)).toarray()

    # Compute eigenvalues of H
    eig = np.sort(sp.linalg.eigvalsh(H))

    # Fast spectral path when the spectral gap 1 - eig[-2] is well-conditioned
    if eig[-2] <= 1.0 - 1e-4:
        return float(np.sum(1 / (1 - eig[:-1])))

    # Subtraction-free commute-time fallback when 1 - eig[-2] suffers cancellation:
    #   K(G) = (1 / (2V)) * sum_{i,j} deg_i deg_j R(i, j)
    #        = sum_k (sum_i deg_i (M_T[i, k] - mu_k)^2) / d_k
    # where deg_i = sum_j A[i, j] includes self-loops and L = D - A excludes them.
    deg_m, deg_e_delta = np.frexp(d_tilde)
    deg_exp = exps + deg_e_delta
    v_shift = int(np.max(deg_exp))
    with np.errstate(under="ignore"):
        v_scaled = float(
            np.sum(
                np.ldexp(deg_m, np.maximum(deg_exp - v_shift, -1100).astype(np.int32))
            )
        )
    v_m, v_e_delta = math.frexp(v_scaled)
    v_exp = v_shift + v_e_delta
    with np.errstate(under="ignore"):
        pi = np.ldexp(deg_m / v_m, np.maximum(deg_exp - v_exp, -1100).astype(np.int32))

    d_mant, d_exp, M_T = _psd_star_mesh_ldlt_factors(A)
    max_e = int(np.max(deg_exp))
    cand = np.flatnonzero(deg_exp == max_e)
    i_max = int(cand[int(np.argmax(deg_m[cand]))])

    # Anchor column shifts at the highest-degree node to avoid 1 - mu cancellation
    Z = M_T - M_T[i_max : i_max + 1, :]
    mu_z = pi @ Z
    diff = Z - mu_z[None, :]
    row_idx, col_idx = np.nonzero(diff)
    if row_idx.size == 0:
        return 0.0
    dm, de = np.frexp(diff[row_idx, col_idx])
    exp_nz = deg_exp[row_idx] - d_exp[col_idx] + 2 * de.astype(np.int64)
    mant_nz = (deg_m[row_idx] / d_mant[col_idx]) * (dm * dm)
    with np.errstate(over="ignore", under="ignore"):
        terms = np.ldexp(mant_nz, np.clip(exp_nz, -1100, 1100).astype(np.int32))
        return float(np.sum(terms))
