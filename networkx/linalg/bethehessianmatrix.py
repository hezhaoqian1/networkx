"""Bethe Hessian or deformed Laplacian matrix of graphs."""

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["bethe_hessian_matrix"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@nx._dispatchable
def bethe_hessian_matrix(G, r=None, nodelist=None):
    r"""Returns the Bethe Hessian matrix of G.

    The Bethe Hessian is a family of matrices parametrized by r, defined as
    H(r) = (r^2 - 1) I - r A + D where A is the adjacency matrix, D is the
    diagonal matrix of node degrees, and I is the identify matrix. It is equal
    to the graph laplacian when the regularizer r = 1.

    The default choice of regularizer should be the ratio [2]_

    .. math::
      r_m = \left(\sum k_i \right)^{-1}\left(\sum k_i^2 \right) - 1

    Parameters
    ----------
    G : Graph
       A NetworkX graph
    r : float
       Regularizer parameter
    nodelist : list, optional
       The rows and columns are ordered according to the nodes in nodelist.
       If nodelist is None, then the ordering is produced by ``G.nodes()``.

    Returns
    -------
    H : scipy.sparse.csr_array
      The Bethe Hessian matrix of `G`, with parameter `r`.

    Examples
    --------
    >>> k = [3, 2, 2, 1, 0]
    >>> G = nx.havel_hakimi_graph(k)
    >>> H = nx.bethe_hessian_matrix(G)
    >>> H.toarray()
    array([[ 3.5625, -1.25  , -1.25  , -1.25  ,  0.    ],
           [-1.25  ,  2.5625, -1.25  ,  0.    ,  0.    ],
           [-1.25  , -1.25  ,  2.5625,  0.    ,  0.    ],
           [-1.25  ,  0.    ,  0.    ,  1.5625,  0.    ],
           [ 0.    ,  0.    ,  0.    ,  0.    ,  0.5625]])

    See Also
    --------
    bethe_hessian_spectrum
    adjacency_matrix
    laplacian_matrix

    References
    ----------
    .. [1] A. Saade, F. Krzakala and L. Zdeborová
       "Spectral Clustering of Graphs with the Bethe Hessian",
       Advances in Neural Information Processing Systems, 2014.
    .. [2] C. M. Le, E. Levina
       "Estimating the number of communities in networks by spectral methods"
       arXiv:1507.00827, 2015.
    """
    import numpy as np
    import scipy as sp

    if nodelist is None:
        nodelist = list(G)
    A = nx.to_scipy_sparse_array(G, nodelist=nodelist, dtype=float, format="csr")
    n, m = A.shape
    with np.errstate(over="ignore", invalid="ignore"):
        diag = A.diagonal()
        if np.any(diag != 0):
            A_coo = A.tocoo()
            off = A_coo.row != A_coo.col
            A_off = sp.sparse.csr_array(
                (A_coo.data[off], (A_coo.row[off], A_coo.col[off])),
                shape=(n, m),
                dtype=A.dtype,
            )
            d_off = A_off.sum(axis=1)
            d = None
        else:
            A_off = None
            d_off = None
            d = A.sum(axis=1)
        if r is None:
            max_a = float(np.max(np.abs(A.data))) if A.nnz else 0.0
            if np.isfinite(max_a) and (max_a > 1e150 or (0.0 < max_a < 1e-150)):
                A_scaled = A.copy()
                A_scaled.data /= max_a
                d_s = A_scaled.sum(axis=1)
                d_sum_s = float(d_s.sum())
                r = (
                    float(
                        np.float64((d_s * (d_s / d_sum_s)).sum()) * np.float64(max_a)
                        - 1.0
                    )
                    if d_sum_s != 0.0
                    else 1.0
                )
            else:
                d_full = A.sum(axis=1) if d is None else d
                d_sum = float(d_full.sum())
                r = float((d_full * (d_full / d_sum)).sum() - 1) if d_sum != 0 else 1.0
        r_arr = np.asarray(
            r, dtype=complex if isinstance(r, complex | np.complexfloating) else float
        )
        r_val = r_arr.item()
        r_sq = (r_arr**2).item()
        if A_off is not None and d_off is not None:
            if not np.isfinite(r_arr):
                A_off.eliminate_zeros()
            if r_val == 1.0:
                diag_vals = np.where(np.isnan(diag), np.nan, d_off).astype(
                    r_arr.dtype, copy=False
                )
            elif not np.isfinite(r_sq) and not np.iscomplexobj(r_arr):
                diag_vals = (r_arr - 1) * ((r_arr - diag) + 1.0) + d_off
            else:
                diag_vals = (r_sq - 1) + (
                    d_off + np.where(diag != 0, (1 - r_arr) * diag, 0)
                )
            D = sp.sparse.dia_array((diag_vals, 0), shape=(m, n)).tocsr()
            return D - r_val * A_off
        if not np.isfinite(r_arr):
            A.eliminate_zeros()
        D = sp.sparse.dia_array(
            (A.sum(axis=1) if d is None else d, 0), shape=(m, n)
        ).tocsr()
        I = sp.sparse.eye_array(m, n, format="csr")
        return (r_sq - 1) * I - r_val * A + D
