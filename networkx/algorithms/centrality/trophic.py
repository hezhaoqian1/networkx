"""Trophic levels"""

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["trophic_levels", "trophic_differences", "trophic_incoherence_parameter"]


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

    G_mat = G
    if weight is None and any(None in d for _, _, d in G.edges(data=True)):
        G_mat = nx.MultiDiGraph() if G.is_multigraph() else nx.DiGraph()
        G_mat.add_nodes_from(G)
        G_mat.add_edges_from(G.edges())

    # find adjacency matrix (transposed so row i has incoming weights to node i)
    try:
        a = nx.to_numpy_array(
            G_mat,
            nodelist=nodelist,
            weight=weight,
            dtype=float,
            multigraph_weight=lambda ws: sum(map(float, ws)),
        ).T
    except (TypeError, ValueError, OverflowError) as err:
        raise nx.NetworkXError("Edge weights must be finite numbers.") from err

    if not np.all(np.isfinite(a)):
        raise nx.NetworkXError("Edge weights must be finite numbers.")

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
    i = np.eye(nn)
    try:
        n = np.linalg.inv(i - p)
    except np.linalg.LinAlgError as err:
        # LinAlgError is raised when there is a non-basal node
        msg = (
            "Trophic levels are only defined for graphs where every "
            + "node has a path from a basal node (basal nodes are nodes "
            + "with no incoming edges)."
        )
        raise nx.NetworkXError(msg) from err
    y = n.sum(axis=1) + 1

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
