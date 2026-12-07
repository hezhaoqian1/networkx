"""Trophic levels"""

import math
from fractions import Fraction

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["trophic_levels", "trophic_differences", "trophic_incoherence_parameter"]


def _sum_shifted_weights(ws):
    """Return ``(scaled_sum, shift)`` with ``scaled_sum * 2**(-shift) == sum(ws)``."""
    try:
        return math.fsum(ws), 0
    except OverflowError:
        pair_max = max(abs(w) for w in ws)
        pair_shift = -math.frexp(pair_max)[1]
        s = math.fsum(math.ldexp(w, pair_shift) for w in ws)
        if abs(s) < 1e-150:
            return float(sum((Fraction(w) for w in ws), Fraction(0))), 0
        return s, pair_shift


@not_implemented_for("undirected")
@nx._dispatchable(edge_attrs="weight")
def trophic_levels(G, weight="weight"):
    r"""Compute the trophic levels of nodes.

    The trophic level of a node $i$ is

    .. math::

        s_i = 1 + \frac{1}{k^{in}_i} \sum_{j} a_{ij} s_j

    where $k^{in}_i$ is the in-degree of i

    .. math::

        k^{in}_i = \sum_{j} a_{ij}

    and nodes with $k^{in}_i = 0$ have $s_i = 1$ by convention.

    These are calculated using the method outlined in Levine [1]_.

    Parameters
    ----------
    G : DiGraph
        A directed networkx graph

    Returns
    -------
    nodes : dict
        Dictionary of nodes with trophic level as the value.

    References
    ----------
    .. [1] Stephen Levine (1980) J. theor. Biol. 83, 195-207
    """

    import numpy as np

    nodelist = list(G)
    if not nodelist:
        raise nx.NetworkXError(
            "This graph has no basal nodes (nodes with no incoming edges)."
            "Trophic levels are not defined without at least one basal node."
        )

    if G.is_multigraph():
        node_idx = {node: idx for idx, node in enumerate(nodelist)}
        n_nodes = len(nodelist)
        a = np.zeros((n_nodes, n_nodes), dtype=float)
        if weight is None:
            for v_idx, v in enumerate(nodelist):
                for u, keydict in G._pred[v].items():
                    a[v_idx, node_idx[u]] = float(len(keydict))
        else:
            for v_idx, v in enumerate(nodelist):
                bundles = []
                row_max_exp = None
                for u, keydict in G._pred[v].items():
                    ws = []
                    for d in keydict.values():
                        raw_w = d.get(weight, 1)
                        if raw_w is None:
                            raise nx.NetworkXError(
                                "Edge weights must be finite numbers."
                            )
                        try:
                            fw = float(raw_w)
                        except (TypeError, ValueError, OverflowError) as err:
                            raise nx.NetworkXError(
                                "Edge weights must be finite numbers."
                            ) from err
                        if not math.isfinite(fw):
                            raise nx.NetworkXError(
                                "Edge weights must be finite numbers."
                            )
                        ws.append(fw)
                    s_uv, pair_shift = _sum_shifted_weights(ws)
                    if s_uv == 0.0:
                        continue
                    if s_uv < 0.0:
                        raise nx.NetworkXError(
                            "Trophic levels are not defined for graphs with negative edge weights."
                        )
                    true_exp = math.frexp(abs(s_uv))[1] - pair_shift
                    if row_max_exp is None or true_exp > row_max_exp:
                        row_max_exp = true_exp
                    bundles.append((node_idx[u], s_uv, pair_shift))
                if bundles:
                    row_shift = (
                        -row_max_exp
                        if (
                            row_max_exp is not None
                            and (row_max_exp > 500 or row_max_exp < -500)
                        )
                        else 0
                    )
                    for u_idx, s_uv, pair_shift in bundles:
                        a[v_idx, u_idx] = math.ldexp(s_uv, row_shift - pair_shift)
    else:
        G_mat = G
        if weight is None and any(None in d for _, _, d in G.edges(data=True)):
            G_mat = nx.DiGraph()
            G_mat.add_nodes_from(G)
            G_mat.add_edges_from(G.edges())

        # find adjacency matrix (transposed so row i has incoming weights to node i)
        try:
            a = nx.to_numpy_array(
                G_mat,
                nodelist=nodelist,
                weight=weight,
                dtype=float,
            ).T
        except (TypeError, ValueError, OverflowError) as err:
            raise nx.NetworkXError("Edge weights must be finite numbers.") from err

    if not np.all(np.isfinite(a)):
        raise nx.NetworkXError("Edge weights must be finite numbers.")
    if np.any(a < 0):
        raise nx.NetworkXError(
            "Trophic levels are not defined for graphs with negative edge weights."
        )

    row_max = np.max(np.abs(a), axis=1)
    mask = (row_max > 1e150) | ((row_max > 0) & (row_max < 1e-150))
    if np.any(mask):
        _, exps = np.frexp(row_max[mask])
        a[mask] = np.ldexp(a[mask], -exps[:, None])

    # classify basal vs non-basal nodes from weighted in-degree
    rowsum = np.sum(a, axis=1)
    basal_mask = rowsum == 0
    if not np.any(basal_mask):
        raise nx.NetworkXError(
            "This graph has no basal nodes (nodes with no incoming edges)."
            "Trophic levels are not defined without at least one basal node."
        )

    # every node must be reachable from a basal node via nonzero-weight edges
    visited = basal_mask.copy()
    frontier = np.flatnonzero(basal_mask)
    while frontier.size:
        neighbors = np.any(a[:, frontier] != 0, axis=1) & ~visited
        visited |= neighbors
        frontier = np.flatnonzero(neighbors)

    if not np.all(visited):
        raise nx.NetworkXError(
            "Trophic levels are only defined for graphs where every node has a path "
            "from a basal node (basal nodes are nodes with no incoming edges)."
        )

    # drop rows/columns where weighted in-degree is zero
    nonbasal_mask = ~basal_mask
    p = a[nonbasal_mask][:, nonbasal_mask]
    # normalise so sum of in-degree weights is 1 along each row
    p = p / rowsum[nonbasal_mask][:, np.newaxis]

    # calculate trophic levels
    nn = p.shape[0]
    a_noself = a.copy()
    np.fill_diagonal(a_noself, 0.0)
    i_minus_p = -p
    np.fill_diagonal(
        i_minus_p, np.sum(a_noself, axis=1)[nonbasal_mask] / rowsum[nonbasal_mask]
    )
    try:
        y = np.linalg.solve(i_minus_p, np.ones(nn)) + 1
    except np.linalg.LinAlgError as err:
        # LinAlgError is raised when there is a non-basal node
        msg = (
            "Trophic levels are only defined for graphs where every "
            + "node has a path from a basal node (basal nodes are nodes "
            + "with no incoming edges)."
        )
        raise nx.NetworkXError(msg) from err

    levels = {node_id: 1 for node_id, is_basal in zip(nodelist, basal_mask) if is_basal}
    nonbasal_nodes = [
        node_id for node_id, is_basal in zip(nodelist, basal_mask) if not is_basal
    ]
    for nonbasal_idx, node_id in enumerate(nonbasal_nodes):
        levels[node_id] = y.item(nonbasal_idx)

    return levels


@not_implemented_for("undirected")
@nx._dispatchable(edge_attrs="weight")
def trophic_differences(G, weight="weight"):
    r"""Compute the trophic differences of the edges of a directed graph.

    The trophic difference $x_ij$ for each edge is defined in Johnson et al.
    [1]_ as:

    .. math::
        x_ij = s_j - s_i

    Where $s_i$ is the trophic level of node $i$.

    Parameters
    ----------
    G : DiGraph
        A directed networkx graph

    Returns
    -------
    diffs : dict
        Dictionary of edges with trophic differences as the value.

    References
    ----------
    .. [1] Samuel Johnson, Virginia Dominguez-Garcia, Luca Donetti, Miguel A.
        Munoz (2014) PNAS "Trophic coherence determines food-web stability"
    """
    levels = trophic_levels(G, weight=weight)
    diffs = {}
    for e in G.edges:
        diffs[e] = levels[e[1]] - levels[e[0]]
    return diffs


@not_implemented_for("undirected")
@nx._dispatchable(edge_attrs="weight")
def trophic_incoherence_parameter(G, weight="weight", cannibalism=False):
    r"""Compute the trophic incoherence parameter of a graph.

    Trophic coherence is defined as the homogeneity of the distribution of
    trophic distances: the more similar, the more coherent. This is measured by
    the standard deviation of the trophic differences and referred to as the
    trophic incoherence parameter $q$ by [1].

    Parameters
    ----------
    G : DiGraph
        A directed networkx graph

    cannibalism : Boolean
        If set to False, self edges are not considered in the calculation

    Returns
    -------
    trophic_incoherence_parameter : float
        The trophic coherence of a graph

    References
    ----------
    .. [1] Samuel Johnson, Virginia Dominguez-Garcia, Luca Donetti, Miguel A.
        Munoz (2014) PNAS "Trophic coherence determines food-web stability"
    """
    import numpy as np

    if cannibalism:
        diffs = trophic_differences(G, weight=weight)
    else:
        # If no cannibalism, remove self-edges
        if G.is_multigraph():
            self_loops = list(nx.selfloop_edges(G, keys=True))
        else:
            self_loops = list(nx.selfloop_edges(G))
        if self_loops:
            # Make a copy so we do not change G's edges in memory
            G_2 = G.copy()
            G_2.remove_edges_from(self_loops)
        else:
            # Avoid copy otherwise
            G_2 = G
        diffs = trophic_differences(G_2, weight=weight)
    if not diffs:
        return float("nan")
    return float(np.std(list(diffs.values())))
