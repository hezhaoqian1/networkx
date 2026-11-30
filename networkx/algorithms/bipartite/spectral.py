"""
Spectral bipartivity measure.
"""

import math

import networkx as nx

__all__ = ["spectral_bipartivity"]


def _adjacency_array(G, nodelist, weight):
    if weight is None and any(None in d for _, _, d in G.edges(data=True)):
        if G.is_multigraph():
            G_mat = nx.MultiDiGraph() if G.is_directed() else nx.MultiGraph()
        else:
            G_mat = nx.DiGraph() if G.is_directed() else nx.Graph()
        G_mat.add_nodes_from(nodelist)
        G_mat.add_edges_from(G.edges())
        return nx.to_numpy_array(G_mat, nodelist, weight=None)
    return nx.to_numpy_array(G, nodelist, weight=weight)


def _symmetric_components(A):
    """Yield ``(indices, is_bipartite)`` for each connected component of ``A != 0``."""
    import numpy as np

    n = A.shape[0]
    color = [-1] * n
    for start in range(n):
        if color[start] != -1:
            continue
        comp = [start]
        color[start] = 0
        is_bip = True
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            c_next = 1 - color[u]
            for v in np.flatnonzero(A[u]):
                vi = int(v)
                if color[vi] == -1:
                    color[vi] = c_next
                    comp.append(vi)
                elif color[vi] != c_next:
                    is_bip = False
        yield comp, is_bip


def _power_of_two_scale(B):
    import numpy as np

    max_abs = float(np.max(np.abs(B)))
    if max_abs == 0.0 or 1e-100 <= max_abs <= 1e100:
        return 1.0
    _, exp = math.frexp(max_abs)
    return math.ldexp(1.0, max(-1022, min(1023, exp - 1)))


def _safe_exp_scaled(diff, scale):
    import numpy as np

    if scale > 1.0:
        diff = np.maximum(diff, -750.0 / scale)
    return np.exp(diff * scale)


def _bipartivity_from_spectrum(w, weights, scale):
    import numpy as np

    m_pos = float(np.max(w))
    m_neg = float(np.max(-w))
    s_pos = float(weights @ _safe_exp_scaled(w - m_pos, scale))
    s_neg = float(weights @ _safe_exp_scaled(-w - m_neg, scale))
    if s_neg == 0.0:
        return 0.5
    if s_pos == 0.0:
        return float("inf")
    log_s = math.log(s_neg) - math.log(s_pos)
    delta = m_neg - m_pos
    if delta == 0.0:
        log_ratio = log_s
    elif delta > 0.0:
        max_delta = 709.78 - log_s
        if max_delta <= 0.0 or (scale > 1.0 and delta > max_delta / scale):
            return float("inf")
        log_ratio = log_s + delta * scale
    else:
        min_delta = -750.0 - log_s
        if min_delta >= 0.0 or (scale > 1.0 and delta < min_delta / scale):
            return 0.5
        log_ratio = log_s + delta * scale
    if log_ratio > 709.78:
        return float("inf")
    if log_ratio < -750.0:
        return 0.5
    return 0.5 * (1.0 + math.exp(log_ratio))


@nx._dispatchable(edge_attrs="weight")
def spectral_bipartivity(G, nodes=None, weight="weight"):
    """Returns the spectral bipartivity.

    Parameters
    ----------
    G : NetworkX graph

    nodes : list or container  optional(default is all nodes)
      Nodes to return value of spectral bipartivity contribution.

    weight : string or None  optional (default = 'weight')
      Edge data key to use for edge weights. If None, weights set to 1.

    Returns
    -------
    sb : float or dict
       A single number if the keyword nodes is not specified, or
       a dictionary keyed by node with the spectral bipartivity contribution
       of that node as the value.

    Examples
    --------
    >>> from networkx.algorithms import bipartite
    >>> G = nx.path_graph(4)
    >>> bipartite.spectral_bipartivity(G)
    1.0

    Notes
    -----
    This implementation uses Numpy (dense) matrices which are not efficient
    for storing large sparse graphs.

    See Also
    --------
    color

    References
    ----------
    .. [1] E. Estrada and J. A. Rodríguez-Velázquez, "Spectral measures of
       bipartivity in complex networks", PhysRev E 72, 046105 (2005)
    """
    import numpy as np

    nodelist = list(G)  # ordering of nodes in matrix
    if not nodelist:
        if nodes is None:
            return float("nan")
        for n in nodes:
            raise KeyError(n)
        return {}

    A = _adjacency_array(G, nodelist, weight)
    if (not G.is_directed() or np.array_equal(A, A.T)) and np.all(np.isfinite(A)):
        comps = list(_symmetric_components(A))
        if nodes is None:
            if all(is_bip for _, is_bip in comps):
                return 1.0
            eig_blocks = []
            for comp, is_bip in comps:
                if len(comp) == 1 and is_bip:
                    eig_blocks.append((np.array([0.0]), 1.0))
                    continue
                B = A[np.ix_(comp, comp)]
                scale_c = _power_of_two_scale(B)
                w_c = np.linalg.eigvalsh(B if scale_c == 1.0 else B / scale_c)
                if is_bip:
                    w_c = 0.5 * (w_c - w_c[::-1])
                eig_blocks.append((w_c, scale_c))
            scale = max(sc for _, sc in eig_blocks)
            w = np.concatenate(
                [w_c if sc == scale else w_c * (sc / scale) for w_c, sc in eig_blocks]
            )
            return _bipartivity_from_spectrum(w, np.ones_like(w), scale)

        index = dict(zip(nodelist, range(len(nodelist))))
        req_nodes = list(nodes)
        req_indices = {n: index[n] for n in req_nodes}
        if not req_nodes:
            return {}
        needed = set(req_indices.values())
        diag_ratio = {}
        for comp, is_bip in comps:
            comp_needed = [
                local_i for local_i, global_i in enumerate(comp) if global_i in needed
            ]
            if not comp_needed:
                continue
            if is_bip:
                for local_i in comp_needed:
                    diag_ratio[comp[local_i]] = 1.0
            else:
                B = A[np.ix_(comp, comp)]
                scale = _power_of_two_scale(B)
                w, V = np.linalg.eigh(B if scale == 1.0 else B / scale)
                V2 = V * V
                for local_i in comp_needed:
                    p = V2[local_i]
                    nz = p > 0
                    diag_ratio[comp[local_i]] = _bipartivity_from_spectrum(
                        w[nz], p[nz], scale
                    )
        return {n: diag_ratio[req_indices[n]] for n in req_nodes}

    import scipy as sp

    expA = sp.linalg.expm(A)
    expmA = sp.linalg.expm(-A)
    coshA = 0.5 * (expA + expmA)
    if nodes is None:
        # return single number for entire graph
        return float(coshA.diagonal().sum() / expA.diagonal().sum())
    else:
        # contribution for individual nodes
        index = dict(zip(nodelist, range(len(nodelist))))
        sb = {}
        for n in nodes:
            i = index[n]
            sb[n] = coshA.item(i, i) / expA.item(i, i)
        return sb
