"""Functions for computing measures of structural holes."""

import decimal
import math
from decimal import Decimal
from decimal import Overflow as DecimalOverflow
from fractions import Fraction
from itertools import chain
from numbers import Integral

import networkx as nx
from networkx.classes.coreviews import UnionAdjacency

__all__ = ["constraint", "local_constraint", "effective_size"]

_MAX_EXACT_FLOAT_INT = 1 << 53
_MAX_EXACT_DEC_EXP = 1000
_MAX_DEC_PREC = 10000
_MIN_FAST_DEC = Decimal("1e-150")
_MAX_FAST_DEC = Decimal("1e150")


def _is_nan(x):
    if type(x) is float:
        return math.isnan(x)
    if type(x) is int:
        return False
    if isinstance(x, Decimal):
        return x.is_nan()
    try:
        return math.isnan(x)
    except (TypeError, OverflowError, ValueError):
        return bool(x != x)


def _unwrap_weight(val):
    tv = type(val)
    if tv is int or tv is float:
        return val
    if isinstance(val, Decimal):
        if val.is_nan():
            return float("nan")
        if val.is_infinite():
            return float("-inf") if val.is_signed() else float("inf")
        return val
    if isinstance(val, Fraction):
        return val
    if isinstance(val, Integral):
        return int(val)
    item = getattr(val, "item", None)
    if callable(item):
        unwrapped = item()
        tu = type(unwrapped)
        if tu is int or tu is float:
            return unwrapped
        if isinstance(unwrapped, Integral):
            return int(unwrapped)
        val = unwrapped
    return float(val)


def _raw_edge_weights(G, u, v, weight):
    if v not in G[u]:
        return ()
    if G.is_multigraph():
        return tuple(_unwrap_weight(d.get(weight, 1)) for d in G[u][v].values())
    return (_unwrap_weight(G[u][v].get(weight, 1)),)


def _fraction_to_float(q):
    try:
        return float(q)
    except OverflowError:
        return float("-inf") if q < 0 else float("inf")


def _decimal_to_float(d):
    if d.is_nan():
        return float("nan")
    if d.is_infinite():
        return float("-inf") if d.is_signed() else float("inf")
    return float(d)


def _decimal_context_for_values(values):
    ctx = decimal.getcontext().copy()
    ctx.Emax = decimal.MAX_EMAX
    ctx.Emin = decimal.MIN_EMIN
    ctx.traps[DecimalOverflow] = False
    max_adj = None
    min_exp = None
    max_sig = 0
    count_vals = 0
    for val in values:
        if isinstance(val, Decimal):
            if val.is_finite() and val != 0:
                count_vals += 1
                adj = val.adjusted()
                tup = val.as_tuple()
                exp = tup.exponent
                if isinstance(exp, int):
                    if max_adj is None or adj > max_adj:
                        max_adj = adj
                    if min_exp is None or exp < min_exp:
                        min_exp = exp
                sig = len(tup.digits)
                if sig > max_sig:
                    max_sig = sig
        elif isinstance(val, Integral) and val != 0:
            count_vals += 1
            iv = abs(int(val))
            int_adj = (iv.bit_length() * 30103) // 100000 + 1
            if max_adj is None or int_adj > max_adj:
                max_adj = int_adj
            if min_exp is None or 0 < min_exp:
                min_exp = 0
            if int_adj > max_sig:
                max_sig = int_adj
    extra = len(str(max(count_vals, 1))) + 20
    needed = max(64, max_sig + extra)
    if max_adj is not None and min_exp is not None:
        span_needed = (max_adj - min_exp) + extra
        if span_needed > needed:
            needed = span_needed
    ctx.prec = min(decimal.MAX_PREC, max(ctx.prec, min(needed, _MAX_DEC_PREC)))
    return ctx


def _to_decimal_value(val):
    if isinstance(val, Decimal):
        return val
    if isinstance(val, Integral):
        return Decimal(int(val))
    if type(val) is float:
        if math.isinf(val):
            return Decimal("-Infinity") if val < 0 else Decimal("Infinity")
        return Decimal.from_float(val)
    if isinstance(val, Fraction):
        return Decimal(val.numerator) / Decimal(val.denominator)
    fv = float(val)
    if math.isinf(fv):
        return Decimal("-Infinity") if fv < 0 else Decimal("Infinity")
    return Decimal.from_float(fv)


def _fsum_or_inf(vals):
    """Exact float64 sum of float-like values, handling NaN and +/-inf cleanly."""
    vals = list(vals)
    if not vals:
        return 0.0
    has_pos_inf = False
    has_neg_inf = False
    for x in vals:
        if math.isnan(x):
            return float("nan")
        if math.isinf(x):
            if x > 0:
                has_pos_inf = True
            else:
                has_neg_inf = True
    if has_pos_inf or has_neg_inf:
        if has_pos_inf and has_neg_inf:
            return float("nan")
        return float("inf") if has_pos_inf else float("-inf")
    try:
        return math.fsum(vals)
    except OverflowError:
        exact = sum((Fraction(x) for x in vals), Fraction(0))
        return _fraction_to_float(exact)


def _safe_mul(a, b):
    if (a == 0 and not _is_nan(b)) or (b == 0 and not _is_nan(a)):
        return 0.0
    return a * b


def _is_fast_decimal_weight(w):
    return w.is_finite() and (
        w == 0 or (not w.is_signed() and _MIN_FAST_DEC <= w <= _MAX_FAST_DEC)
    )


def _is_fast_float_weight(w):
    tw = type(w)
    if tw is int:
        return w >= 0 and w.bit_length() <= 53
    if tw is float:
        return math.isfinite(w) and (w == 0.0 or 1e-150 <= w <= 1e150)
    if isinstance(w, Decimal):
        return _is_fast_decimal_weight(w)
    if isinstance(w, float):
        fw = float(w)
        return math.isfinite(fw) and (fw == 0.0 or 1e-150 <= fw <= 1e150)
    if isinstance(w, bool):
        return False
    dtype = getattr(w, "dtype", None)
    if dtype is not None and getattr(w, "ndim", None) == 0:
        kind = getattr(dtype, "kind", None)
        if kind == "f":
            if dtype.itemsize > 8:
                return False
            fw = float(w)
            return math.isfinite(fw) and (fw == 0.0 or 1e-150 <= fw <= 1e150)
        if kind in ("i", "u"):
            iw = int(w)
            return iw >= 0 and iw.bit_length() <= 53
    return False


def _sum_raw_weights_exact(ws):
    """Sum unwrapped edge weights without premature float overflow or scale loss."""
    if not ws:
        return 0
    has_pos_inf = False
    has_neg_inf = False
    has_float = False
    has_decimal = False
    has_fraction = False
    has_large_int = False
    has_huge_dec = False
    for x in ws:
        tx = type(x)
        if tx is float:
            if math.isnan(x):
                return float("nan")
            if math.isinf(x):
                if x > 0:
                    has_pos_inf = True
                else:
                    has_neg_inf = True
            has_float = True
        elif tx is int:
            if abs(x) > _MAX_EXACT_FLOAT_INT:
                has_large_int = True
        elif isinstance(x, Decimal):
            has_decimal = True
            if x != 0 and abs(x.adjusted()) > _MAX_EXACT_DEC_EXP:
                has_huge_dec = True
        elif isinstance(x, Fraction):
            has_fraction = True
        else:
            has_float = True

    if has_pos_inf or has_neg_inf:
        if has_pos_inf and has_neg_inf:
            return float("nan")
        return float("inf") if has_pos_inf else float("-inf")

    if has_float and not has_decimal and not has_fraction and not has_large_int:
        try:
            return math.fsum(ws)
        except OverflowError:
            exact = sum((Fraction(x) for x in ws), Fraction(0))
            return _fraction_to_float(exact)

    if has_decimal and not has_float and not has_fraction:
        with decimal.localcontext(_decimal_context_for_values(ws)):
            acc = Decimal(0)
            for x in ws:
                acc += _to_decimal_value(x)
            return acc

    if not has_float and not has_decimal:
        if has_fraction:
            return sum(ws, Fraction(0))
        return sum(ws)

    if has_huge_dec:
        with decimal.localcontext(_decimal_context_for_values(ws)):
            acc = Decimal(0)
            for x in ws:
                acc += _to_decimal_value(x)
            return _decimal_to_float(acc) if has_float else acc

    exact = sum((Fraction(x) for x in ws), Fraction(0))
    return _fraction_to_float(exact) if has_float else exact


def _row_normalized_weights(G, u, nbrs, weight, *, need_sum=True, need_max=False):
    """Compute exact per-row normalized mutual weights ``(p_map, m_map, nan_sum, nan_max)``."""
    edge_lists = {}
    has_inf = False
    all_float_or_small_int = True
    has_decimal = False
    has_negative = False
    has_huge_dec = False
    for w in nbrs:
        ws = _raw_edge_weights(G, u, w, weight) + _raw_edge_weights(G, w, u, weight)
        edge_lists[w] = ws
        for x in ws:
            tx = type(x)
            if tx is float:
                if math.isnan(x):
                    nan_map = dict.fromkeys(nbrs, float("nan"))
                    return (
                        nan_map if need_sum else None,
                        dict(nan_map) if need_max else None,
                        True,
                        True,
                    )
                if math.isinf(x):
                    has_inf = True
                elif x < 0.0:
                    has_negative = True
            elif tx is int:
                if abs(x) > _MAX_EXACT_FLOAT_INT:
                    all_float_or_small_int = False
                elif x < 0:
                    has_negative = True
            elif isinstance(x, Decimal):
                has_decimal = True
                if not _is_fast_decimal_weight(x):
                    all_float_or_small_int = False
                if x != 0 and abs(x.adjusted()) > _MAX_EXACT_DEC_EXP:
                    has_huge_dec = True
            else:
                all_float_or_small_int = False

    if has_inf:
        pos_inf_nbrs = set()
        neg_inf_nbrs = set()
        fin_lists = {}
        for w, ws in edge_lists.items():
            w_pos = any(type(x) is float and x == math.inf for x in ws)
            w_neg = any(type(x) is float and x == -math.inf for x in ws)
            if w_pos and w_neg:
                nan_map = dict.fromkeys(nbrs, float("nan"))
                return (
                    nan_map if need_sum else None,
                    dict(nan_map) if need_max else None,
                    True,
                    True,
                )
            if w_pos:
                pos_inf_nbrs.add(w)
            elif w_neg:
                neg_inf_nbrs.add(w)
            else:
                fin_lists[w] = ws

        inf_nbrs = pos_inf_nbrs | neg_inf_nbrs
        p_map = None
        nan_sum = False
        if need_sum:
            if pos_inf_nbrs and neg_inf_nbrs:
                nan_sum = True
                p_map = dict.fromkeys(nbrs, float("nan"))
            else:
                p_map = {w: (float("nan") if w in inf_nbrs else 0.0) for w in nbrs}

        m_map = None
        if need_max:
            if pos_inf_nbrs:
                m_map = {w: (float("nan") if w in inf_nbrs else 0.0) for w in nbrs}
            elif not fin_lists:
                m_map = dict.fromkeys(nbrs, float("nan"))
            else:
                _, fin_m, _, _ = _row_normalized_weights(
                    G, u, list(fin_lists), weight, need_sum=False, need_max=True
                )
                # Compute sign of finite max without overflow
                if has_huge_dec:
                    all_fin_vals = [x for ws in fin_lists.values() for x in ws]
                    with decimal.localcontext(
                        _decimal_context_for_values(all_fin_vals)
                    ):
                        fin_max = max(
                            sum((_to_decimal_value(x) for x in ws), Decimal(0))
                            for ws in fin_lists.values()
                        )
                else:
                    fin_max = max(
                        sum((Fraction(x) for x in ws), Fraction(0))
                        for ws in fin_lists.values()
                    )
                if fin_max == 0:
                    m_map = dict.fromkeys(nbrs, 0.0)
                else:
                    neg_inf_ratio = float("-inf") if fin_max > 0 else float("inf")
                    m_map = {
                        w: (neg_inf_ratio if w in neg_inf_nbrs else fin_m[w])
                        for w in nbrs
                    }

        return p_map, m_map, nan_sum, False

    if all_float_or_small_int and not (has_decimal and has_negative):
        try:
            mw_f = {w: math.fsum(ws) for w, ws in edge_lists.items()}
            row_sum_f = (
                math.fsum(x for ws in edge_lists.values() for x in ws)
                if need_sum
                else 0.0
            )
            row_max_f = max(mw_f.values()) if need_max else 0.0
        except OverflowError:
            pass
        else:
            p_map = None
            if need_sum:
                if row_sum_f == 0.0:
                    p_map = dict.fromkeys(nbrs, 0.0)
                else:
                    p_map = {w: mw_f[w] / row_sum_f for w in nbrs}
            m_map = None
            if need_max:
                if row_max_f == 0.0:
                    m_map = dict.fromkeys(nbrs, 0.0)
                else:
                    m_map = {w: mw_f[w] / row_max_f for w in nbrs}
            return p_map, m_map, False, False

    if has_huge_dec:
        all_vals = [x for ws in edge_lists.values() for x in ws]
        with decimal.localcontext(_decimal_context_for_values(all_vals)):
            dec_zero = Decimal(0)
            mw_d = {
                w: sum((_to_decimal_value(x) for x in ws), dec_zero)
                for w, ws in edge_lists.items()
            }
            p_map = None
            if need_sum:
                row_sum_d = sum(mw_d.values(), dec_zero)
                if row_sum_d == 0:
                    p_map = dict.fromkeys(nbrs, 0.0)
                else:
                    p_map = {w: _decimal_to_float(mw_d[w] / row_sum_d) for w in nbrs}
            m_map = None
            if need_max:
                row_max_d = max(mw_d.values())
                if row_max_d == 0:
                    m_map = dict.fromkeys(nbrs, 0.0)
                else:
                    m_map = {w: _decimal_to_float(mw_d[w] / row_max_d) for w in nbrs}
            return p_map, m_map, False, False

    frac_zero = Fraction(0)
    mw_q = {
        w: sum((Fraction(x) for x in ws), frac_zero) for w, ws in edge_lists.items()
    }
    p_map = None
    if need_sum:
        row_sum_q = sum(mw_q.values(), frac_zero)
        if row_sum_q == 0:
            p_map = dict.fromkeys(nbrs, 0.0)
        else:
            p_map = {w: _fraction_to_float(mw_q[w] / row_sum_q) for w in nbrs}
    m_map = None
    if need_max:
        row_max_q = max(mw_q.values())
        if row_max_q == 0:
            m_map = dict.fromkeys(nbrs, 0.0)
        else:
            m_map = {w: _fraction_to_float(mw_q[w] / row_max_q) for w in nbrs}
    return p_map, m_map, False, False


def _is_union_adj_view(adj):
    seen = set()
    while adj is not None and id(adj) not in seen:
        seen.add(id(adj))
        if isinstance(adj, UnionAdjacency):
            return True
        adj = getattr(adj, "_atlas", None)
    return False


def _csr_row_dicts(M):
    indptr = M.indptr
    indices = M.indices
    data = M.data
    return [
        {
            int(indices[idx]): float(data[idx])
            for idx in range(int(indptr[i]), int(indptr[i + 1]))
        }
        for i in range(M.shape[0])
    ]


def _normalized_mutual_weight_matrices(G, weight, A, *, need_max=False):
    """Build row-normalized mutual weight CSR matrices aligned to adjacency ``A``."""
    import numpy as np
    import scipy.sparse as sp

    n = A.shape[0]
    indptr = A.indptr
    indices = A.indices
    rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(indptr))

    use_fast_scipy = weight is None
    if not use_fast_scipy and (
        G.is_directed() or not _is_union_adj_view(getattr(G, "_adj", None))
    ):
        use_fast_scipy = all(
            _is_fast_float_weight(w) for _, _, w in G.edges(data=weight, default=1)
        )

    if use_fast_scipy:
        P = nx.adjacency_matrix(G, weight=weight, dtype=float)
        M = (P + P.T).tocsr()
        mutual_weights, rows = _align_to_adjacency(M, A)
        with np.errstate(invalid="ignore", over="ignore"):
            row_sums = np.asarray(mutual_weights.sum(axis=1), dtype=float).ravel()
        M1 = _normalize_csr_rows(mutual_weights, row_sums)
        nan_sum = np.isnan(row_sums)
        M2 = None
        nan_max = None
        if need_max:
            row_max = _structural_row_max(mutual_weights, rows, indptr)
            M2 = _normalize_csr_rows(mutual_weights, row_max)
            nan_max = np.isnan(row_max)
            M2.eliminate_zeros()
        M1.eliminate_zeros()
        return M1, M2, nan_sum, nan_max, rows

    nodes_list = list(G)
    data1 = np.empty(A.nnz, dtype=float)
    data2 = np.empty(A.nnz, dtype=float) if need_max else None
    nan_sum = np.zeros(n, dtype=bool)
    nan_max = np.zeros(n, dtype=bool) if need_max else None

    for iu, u in enumerate(nodes_list):
        start = int(indptr[iu])
        stop = int(indptr[iu + 1])
        if start == stop:
            continue
        nbr_nodes = [nodes_list[int(j)] for j in indices[start:stop]]
        p_map, m_map, u_nan_sum, u_nan_max = _row_normalized_weights(
            G, u, nbr_nodes, weight, need_sum=True, need_max=need_max
        )
        nan_sum[iu] = u_nan_sum
        for offset, w in enumerate(nbr_nodes):
            data1[start + offset] = p_map[w]
        if need_max:
            nan_max[iu] = u_nan_max
            for offset, w in enumerate(nbr_nodes):
                data2[start + offset] = m_map[w]

    M1 = sp.csr_array((data1, indices.copy(), indptr.copy()), shape=A.shape)
    M1.eliminate_zeros()
    M2 = None
    if need_max:
        M2 = sp.csr_array((data2, indices.copy(), indptr.copy()), shape=A.shape)
        M2.eliminate_zeros()
    return M1, M2, nan_sum, nan_max, rows


def _structural_adjacency(G):
    P = nx.adjacency_matrix(G, weight=None)
    A = ((P + P.T) > 0).tocsr()
    A.eliminate_zeros()
    return A


def _align_to_adjacency(M, A):
    import numpy as np
    import scipy.sparse as sp

    n = A.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(A.indptr))
    if A.nnz:
        data = np.asarray(M[rows, A.indices], dtype=float).ravel()
    else:
        data = np.empty(0, dtype=float)
    return sp.csr_array((data, A.indices.copy(), A.indptr.copy()), shape=A.shape), rows


def _structural_row_max(M, rows, indptr):
    import numpy as np

    n = M.shape[0]
    row_max = np.full(n, -np.inf, dtype=float)
    if M.nnz:
        is_nan = np.isnan(M.data)
        if np.any(is_nan):
            not_nan = ~is_nan
            np.maximum.at(row_max, rows[not_nan], M.data[not_nan])
            row_max[rows[is_nan]] = float("nan")
        else:
            np.maximum.at(row_max, rows, M.data)
    row_max[np.diff(indptr) == 0] = 0.0
    return row_max


def _normalize_csr_rows(M, denom):
    import numpy as np

    M = M.tocsr().astype(float, copy=True)
    row_denoms = np.repeat(np.asarray(denom, dtype=float), np.diff(M.indptr))
    with np.errstate(invalid="ignore", over="ignore"):
        np.divide(M.data, row_denoms, out=M.data, where=row_denoms != 0)
    M.data[row_denoms == 0] = 0.0
    return M


def _isolated_mask(M):
    import numpy as np

    coo = M.tocoo()
    off_diag = (coo.row != coo.col) & (coo.data != 0)
    has_off_diag = np.zeros(M.shape[0], dtype=bool)
    has_off_diag[coo.row[off_diag]] = True
    return ~has_off_diag


def _triangle_nan_mask(A, M, *, transpose=False):
    """Return a boolean node mask where a structural triangle touches a NaN entry in ``M``."""
    import numpy as np
    import scipy.sparse as sp

    n = A.shape[0]
    is_nan = np.isnan(M.data)
    m_rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(M.indptr))
    nan_mat = sp.csr_array(
        (
            np.ones(int(np.count_nonzero(is_nan)), dtype=np.intp),
            (m_rows[is_nan], M.indices[is_nan]),
        ),
        shape=A.shape,
    )
    A_int = A.astype(np.intp)
    right = nan_mat.T if transpose else nan_mat
    return np.asarray(((A_int @ right).multiply(A_int)).sum(axis=1)).ravel() > 0


@nx._dispatchable(edge_attrs="weight")
def mutual_weight(G, u, v, weight=None):
    """Returns the sum of the weights of the edge from `u` to `v` and
    the edge from `v` to `u` in `G`.

    `weight` is the edge data key that represents the edge weight. If
    the specified key is `None` or is not in the edge data for an edge,
    that edge is assumed to have weight 1.

    Pre-conditions: `u` and `v` must both be in `G`.

    """
    if weight is None:
        if G.is_multigraph():
            a_uv = len(G[u][v]) if v in G[u] else 0
            a_vu = len(G[v][u]) if u in G[v] else 0
        else:
            a_uv = 1 if v in G[u] else 0
            a_vu = 1 if u in G[v] else 0
        return a_uv + a_vu
    ws = _raw_edge_weights(G, u, v, weight) + _raw_edge_weights(G, v, u, weight)
    return _sum_raw_weights_exact(ws)


@nx._dispatchable(edge_attrs="weight")
def normalized_mutual_weight(G, u, v, norm=sum, weight=None):
    """Returns normalized mutual weight of the edges from `u` to `v`
    with respect to the mutual weights of the neighbors of `u` in `G`.

    `norm` specifies how the normalization factor is computed. It must
    be a function that takes a single argument and returns a number.
    The argument will be an iterable of mutual weights
    of pairs ``(u, w)``, where ``w`` ranges over each (in- and
    out-)neighbor of ``u``. Commons values for `normalization` are
    ``sum`` and ``max``.

    `weight` can be ``None`` or a string, if None, all edge weights
    are considered equal. Otherwise holds the name of the edge
    attribute used as weight.

    """
    nbrs = set(nx.all_neighbors(G, u))
    if not nbrs:
        return 0
    if weight is None or norm not in (sum, max):
        scale = norm(mutual_weight(G, u, w, weight) for w in nbrs)
        if _is_nan(scale):
            return float("nan")
        return 0 if scale == 0 else mutual_weight(G, u, v, weight) / scale

    if norm is sum:
        p_map, _, nan_sum, _ = _row_normalized_weights(
            G, u, nbrs, weight, need_sum=True, need_max=False
        )
        if nan_sum:
            return float("nan")
        return p_map.get(v, 0.0)

    _, m_map, _, nan_max = _row_normalized_weights(
        G, u, nbrs, weight, need_sum=False, need_max=True
    )
    if nan_max:
        return float("nan")
    return m_map.get(v, 0.0)


@nx._dispatchable(edge_attrs="weight")
def effective_size(G, nodes=None, weight=None):
    r"""Returns the effective size of all nodes in the graph ``G``.

    The *effective size* of a node's ego network is based on the concept
    of redundancy. A person's ego network has redundancy to the extent
    that her contacts are connected to each other as well. The
    nonredundant part of a person's relationships is the effective
    size of her ego network [1]_.  Formally, the effective size of a
    node $u$, denoted $e(u)$, is defined by

    .. math::

       e(u) = \sum_{v \in N(u) \setminus \{u\}}
       \left(1 - \sum_{w \in N(v)} p_{uw} m_{vw}\right)

    where $N(u)$ is the set of neighbors of $u$ and $p_{uw}$ is the
    normalized mutual weight of the (directed or undirected) edges
    joining $u$ and $v$, for each vertex $u$ and $v$ [1]_. And $m_{vw}$
    is the mutual weight of $v$ and $w$ divided by $v$ highest mutual
    weight with any of its neighbors. The *mutual weight* of $u$ and $v$
    is the sum of the weights of edges joining them (edge weights are
    assumed to be one if the graph is unweighted).

    For the case of unweighted and undirected graphs, Borgatti proposed
    a simplified formula to compute effective size [2]_

    .. math::

       e(u) = n - \frac{2t}{n}

    where `t` is the number of ties in the ego network (not including
    ties to ego) and `n` is the number of nodes (excluding ego).

    Parameters
    ----------
    G : NetworkX graph
        The graph containing ``v``. Directed graphs are treated like
        undirected graphs when computing neighbors of ``v``.

    nodes : container, optional
        Container of nodes in the graph ``G`` to compute the effective size.
        If None, the effective size of every node is computed.

    weight : None or string, optional
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.

    Returns
    -------
    dict
        Dictionary with nodes as keys and the effective size of the node as values.

    Notes
    -----
    Isolated nodes, including nodes which only have self-loop edges, do not
    have a well-defined effective size::

        >>> G = nx.path_graph(3)
        >>> G.add_edge(4, 4)
        >>> nx.effective_size(G)
        {0: 1.0, 1: 2.0, 2: 1.0, 4: nan}

    Burt also defined the related concept of *efficiency* of a node's ego
    network, which is its effective size divided by the degree of that
    node [1]_. So you can easily compute efficiency:

    >>> G = nx.DiGraph()
    >>> G.add_edges_from([(0, 1), (0, 2), (1, 0), (2, 1)])
    >>> esize = nx.effective_size(G)
    >>> efficiency = {n: v / G.degree(n) for n, v in esize.items()}

    See also
    --------
    constraint

    References
    ----------
    .. [1] Burt, Ronald S.
           *Structural Holes: The Social Structure of Competition.*
           Cambridge: Harvard University Press, 1995.

    .. [2] Borgatti, S.
           "Structural Holes: Unpacking Burt's Redundancy Measures"
           CONNECTIONS 20(1):35-38.
           http://www.analytictech.com/connections/v20(1)/holes.htm

    """

    def _node_effective_size(G, v, nbrs, weight=None):
        nmw = normalized_mutual_weight
        if weight is None:
            p_v = {w: nmw(G, v, w, weight=None) for w in nbrs}
            return _fsum_or_inf(
                chain(
                    (float(len(nbrs)),),
                    (
                        -_safe_mul(p_v[w], nmw(G, u, w, norm=max, weight=None))
                        for u in nbrs
                        for w in nbrs
                    ),
                )
            )
        p_v, _, nan_sum, _ = _row_normalized_weights(
            G, v, nbrs, weight, need_sum=True, need_max=False
        )
        if nan_sum or any(_is_nan(val) for val in p_v.values()):
            return float("nan")
        terms = [float(len(nbrs))]
        for u in nbrs:
            u_nbrs = set(nx.all_neighbors(G, u))
            _, m_u, _, nan_max = _row_normalized_weights(
                G, u, u_nbrs, weight, need_sum=False, need_max=True
            )
            if nan_max:
                return float("nan")
            for w in nbrs:
                if w in m_u:
                    terms.append(-_safe_mul(p_v[w], m_u[w]))
        return _fsum_or_inf(terms)

    if len(G) == 0 and nodes is None:
        return {}

    # Check if scipy is available
    try:
        # Needed for sparse normalization
        import numpy as np

        # make sure nx.adjacency_matrix will not raise
        import scipy as sp

        has_scipy = True
    except:
        has_scipy = False

    if nodes is None and has_scipy:
        # In order to compute effective size of all nodes,
        # algorithms based on sparse matrices can be much faster
        A = _structural_adjacency(G)

        mutual_weights1, mutual_weights2, nan_sum, nan_max, rows = (
            _normalized_mutual_weight_matrices(G, weight, A, need_max=True)
        )

        # Calculate effective sizes strictly over structural neighbors
        n = A.shape[0]
        effective_size = np.zeros(n, dtype=float)
        if A.nnz:
            has_signed = (
                mutual_weights1.nnz > 0 and bool(np.any(mutual_weights1.data < 0))
            ) or (
                mutual_weights2.nnz > 0
                and bool(
                    np.any((mutual_weights2.data < 0) | (mutual_weights2.data > 1.0))
                )
            )
            if has_signed:
                p_rows = _csr_row_dicts(mutual_weights1)
                m_rows = _csr_row_dicts(mutual_weights2)
                for iu in range(n):
                    start = int(A.indptr[iu])
                    stop = int(A.indptr[iu + 1])
                    if start == stop:
                        continue
                    p_u = p_rows[iu]
                    u_nbrs = A.indices[start:stop]
                    effective_size[iu] = _fsum_or_inf(
                        chain(
                            (float(stop - start),),
                            (
                                -_safe_mul(p_uw, m_v[iw])
                                for iv in u_nbrs
                                for m_v in (m_rows[int(iv)],)
                                for iw, p_uw in p_u.items()
                                if iw in m_v
                            ),
                        )
                    )
            else:
                with np.errstate(invalid="ignore", over="ignore"):
                    prod = (mutual_weights1 @ mutual_weights2.T).tocsr()
                    r = 1.0 - np.asarray(prod[rows, A.indices], dtype=float).ravel()
                    np.add.at(effective_size, rows, r)

            m1_has_nan = nan_sum.copy()
            if mutual_weights1.nnz:
                m1_nan = np.isnan(mutual_weights1.data)
                if np.any(m1_nan):
                    m1_rows = np.repeat(
                        np.arange(n, dtype=np.intp), np.diff(mutual_weights1.indptr)
                    )
                    m1_has_nan[m1_rows[m1_nan]] = True
            nbr_has_nan_max = (A @ nan_max.astype(np.intp)) > 0
            if mutual_weights2.nnz and np.any(np.isnan(mutual_weights2.data)):
                nbr_has_nan_max |= _triangle_nan_mask(
                    A, mutual_weights2, transpose=True
                )
            effective_size[m1_has_nan | nbr_has_nan_max] = float("nan")

        # Special treatment: isolated nodes (ignoring selfloops) marked with "nan"
        effective_size[_isolated_mask(A)] = float("nan")
        # Use tolist() to automatically convert numpy scalars -> Python scalars
        return dict(zip(G, effective_size.tolist()))

    # Results for only requested nodes
    effective_size = {}
    if nodes is None:
        nodes = G
    # Use Borgatti's simplified formula for simple unweighted undirected graphs
    if not G.is_directed() and not G.is_multigraph() and weight is None:
        for v in nodes:
            nbrs = G[v]
            if len(nbrs) == 0:
                effective_size[v] = float("nan")
                continue
            if v in nbrs or any(u in G[u] for u in nbrs):
                if len(nbrs) == 1 and v in nbrs:
                    effective_size[v] = float("nan")
                else:
                    effective_size[v] = _node_effective_size(G, v, nbrs, weight)
                continue
            E = nx.ego_graph(G, v, center=False, undirected=True)
            effective_size[v] = len(E) - (2 * E.size()) / len(E)
    else:
        for v in nodes:
            # Effective size is not defined for isolated nodes, including nodes
            # with only self-edges
            nbrs = set(nx.all_neighbors(G, v))
            if all(u == v for u in nbrs):
                effective_size[v] = float("nan")
                continue
            effective_size[v] = _node_effective_size(G, v, nbrs, weight)
    return effective_size


@nx._dispatchable(edge_attrs="weight")
def constraint(G, nodes=None, weight=None):
    r"""Returns the constraint on all nodes in the graph ``G``.

    The *constraint* is a measure of the extent to which a node *v* is
    invested in those nodes that are themselves invested in the
    neighbors of *v*. Formally, the *constraint on v*, denoted `c(v)`,
    is defined by

    .. math::

       c(v) = \sum_{w \in N(v) \setminus \{v\}} \ell(v, w)

    where $N(v)$ is the subset of the neighbors of `v` that are either
    predecessors or successors of `v` and $\ell(v, w)$ is the local
    constraint on `v` with respect to `w` [1]_. For the definition of local
    constraint, see :func:`local_constraint`.

    Parameters
    ----------
    G : NetworkX graph
        The graph containing ``v``. This can be either directed or undirected.

    nodes : container, optional
        Container of nodes in the graph ``G`` to compute the constraint. If
        None, the constraint of every node is computed.

    weight : None or string, optional
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.

    Returns
    -------
    dict
        Dictionary with nodes as keys and the constraint on the node as values.

    See also
    --------
    local_constraint

    References
    ----------
    .. [1] Burt, Ronald S.
           "Structural holes and good ideas".
           American Journal of Sociology (110): 349–399.

    """

    if len(G) == 0 and nodes is None:
        return {}

    # Check if scipy is available
    try:
        # Needed for sparse normalization
        import numpy as np

        # make sure nx.adjacency_matrix will not raise
        import scipy as sp

        has_scipy = True
    except:
        has_scipy = False

    if nodes is None and has_scipy:
        # In order to compute constraint of all nodes,
        # algorithms based on sparse matrices can be much faster
        A = _structural_adjacency(G)

        mutual_weights, _, nan_sum, _, rows = _normalized_mutual_weight_matrices(
            G, weight, A, need_max=False
        )

        # Calculate local constraints and constraints strictly over structural neighbors
        n = A.shape[0]
        constraints = np.zeros(n, dtype=float)
        if A.nnz:
            has_signed = mutual_weights.nnz > 0 and bool(
                np.any(mutual_weights.data < 0)
            )
            if has_signed:
                p_rows = _csr_row_dicts(mutual_weights)
                for iu in range(n):
                    start = int(A.indptr[iu])
                    stop = int(A.indptr[iu + 1])
                    if start == stop:
                        continue
                    p_u = p_rows[iu]
                    lc_terms = []
                    for iv_raw in A.indices[start:stop]:
                        iv = int(iv_raw)
                        total = _fsum_or_inf(
                            chain(
                                (p_u.get(iv, 0.0),),
                                (
                                    _safe_mul(p_uw, p_rows[iw][iv])
                                    for iw, p_uw in p_u.items()
                                    if iv in p_rows[iw]
                                ),
                            )
                        )
                        lc_terms.append(total * total)
                    constraints[iu] = _fsum_or_inf(lc_terms)
            else:
                with np.errstate(invalid="ignore", over="ignore"):
                    total = (mutual_weights + mutual_weights @ mutual_weights).tocsr()
                    lc = np.asarray(total[rows, A.indices], dtype=float).ravel() ** 2
                    np.add.at(constraints, rows, lc)

            m1_has_nan = nan_sum.copy()
            if mutual_weights.nnz:
                m1_nan = np.isnan(mutual_weights.data)
                if np.any(m1_nan):
                    m1_rows = np.repeat(
                        np.arange(n, dtype=np.intp), np.diff(mutual_weights.indptr)
                    )
                    m1_has_nan[m1_rows[m1_nan]] = True
                    m1_has_nan |= _triangle_nan_mask(A, mutual_weights, transpose=False)
            nbr_has_nan_sum = (A @ nan_sum.astype(np.intp)) > 0
            constraints[m1_has_nan | nbr_has_nan_sum] = float("nan")

        # Special treatment: isolated nodes (ignoring selfloops) marked with "nan"
        constraints[_isolated_mask(A)] = float("nan")
        # Use tolist() to automatically convert numpy scalars -> Python scalars
        return dict(zip(G, constraints.tolist()))

    # Result for only requested nodes
    constraint = {}
    if nodes is None:
        nodes = G
    for v in nodes:
        # Constraint is not defined for isolated nodes
        nbrs = set(nx.all_neighbors(G, v))
        if not nbrs:
            constraint[v] = float("nan")
            continue
        constraint[v] = _fsum_or_inf(local_constraint(G, v, n, weight) for n in nbrs)
    return constraint


@nx._dispatchable(edge_attrs="weight")
def local_constraint(G, u, v, weight=None):
    r"""Returns the local constraint on the node ``u`` with respect to
    the node ``v`` in the graph ``G``.

    Formally, the *local constraint on u with respect to v*, denoted
    $\ell(u, v)$, is defined by

    .. math::

       \ell(u, v) = \left(p_{uv} + \sum_{w \in N(v)} p_{uw} p_{wv}\right)^2,

    where $N(v)$ is the set of neighbors of $v$ and $p_{uv}$ is the
    normalized mutual weight of the (directed or undirected) edges
    joining $u$ and $v$, for each vertex $u$ and $v$ [1]_. The *mutual
    weight* of $u$ and $v$ is the sum of the weights of edges joining
    them (edge weights are assumed to be one if the graph is
    unweighted).

    Parameters
    ----------
    G : NetworkX graph
        The graph containing ``u`` and ``v``. This can be either
        directed or undirected.

    u : node
        A node in the graph ``G``.

    v : node
        A node in the graph ``G``.

    weight : None or string, optional
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.

    Returns
    -------
    float
        The constraint of the node ``v`` in the graph ``G``.

    See also
    --------
    constraint

    References
    ----------
    .. [1] Burt, Ronald S.
           "Structural holes and good ideas".
           American Journal of Sociology (110): 349–399.

    """
    nmw = normalized_mutual_weight
    direct = nmw(G, u, v, weight=weight)
    total = _fsum_or_inf(
        chain(
            (direct,),
            (
                _safe_mul(nmw(G, u, w, weight=weight), nmw(G, w, v, weight=weight))
                for w in set(nx.all_neighbors(G, u))
            ),
        )
    )
    return total * total
