"""
Spectral bipartivity measure.
"""

import math

import networkx as nx

__all__ = ["spectral_bipartivity"]


def _sum_exact_weights(ws):
    if len(ws) == 1:
        return ws[0]
    if all(isinstance(x, int) for x in ws):
        return sum(ws)
    import decimal
    from decimal import Decimal
    from fractions import Fraction

    has_dec = any(isinstance(x, Decimal) for x in ws)
    if not has_dec or all(
        not isinstance(x, Decimal) or abs(x.adjusted()) <= 5000 for x in ws
    ):
        return sum((Fraction(x) for x in ws), Fraction(0))

    ctx = decimal.Context(prec=80, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN)
    with decimal.localcontext(ctx):
        decs = []
        for x in ws:
            if isinstance(x, Decimal):
                decs.append(x)
            elif isinstance(x, int):
                decs.append(Decimal(x))
            elif isinstance(x, float):
                decs.append(Decimal.from_float(x))
            else:
                decs.append(Decimal(x.numerator) / Decimal(x.denominator))
        decs.sort(key=abs, reverse=True)
        total = Decimal(0)
        for x in decs:
            total += x
        return total


def _extract_exact_adj(G, nodelist, weight):
    from decimal import Decimal
    from fractions import Fraction

    import numpy as np

    index = dict(zip(nodelist, range(len(nodelist))))
    is_directed = G.is_directed()
    raw = {}
    for u, v, d in G.edges(data=True):
        w = 1 if weight is None else d.get(weight, 1)
        if isinstance(w, np.number | np.bool_):
            w = w.item()
        if isinstance(w, bool):
            w = int(w)
        elif isinstance(w, float):
            if not math.isfinite(w):
                return None
        elif isinstance(w, Decimal):
            if not w.is_finite():
                return None
        elif not isinstance(w, int | Fraction):
            return None
        iu = index[u]
        iv = index[v]
        key = (iu, iv) if is_directed or iu <= iv else (iv, iu)
        raw.setdefault(key, []).append(w)

    exact = {}
    for (iu, iv), ws in raw.items():
        total = _sum_exact_weights(ws)
        if total != 0:
            exact[(iu, iv)] = total
            if not is_directed and iu != iv:
                exact[(iv, iu)] = total
    return exact


def _exact_bit_exp(val):
    from decimal import Decimal
    from fractions import Fraction

    if val == 0:
        return -10000
    if isinstance(val, int):
        return abs(val).bit_length()
    if isinstance(val, float):
        return math.frexp(val)[1]
    if isinstance(val, Fraction):
        return abs(val.numerator).bit_length() - val.denominator.bit_length() + 1
    if isinstance(val, Decimal):
        digits = val.as_tuple().digits
        idx = 0
        n_dig = len(digits)
        while idx < n_dig and digits[idx] == 0:
            idx += 1
        sub = digits[idx : idx + 6]
        if not sub:
            return -10000
        lead = 0
        for dg in sub:
            lead = lead * 10 + dg
        mant = lead / (10 ** (len(sub) - 1))
        return (
            int(math.floor(val.adjusted() * 3.3219280948873626 + math.log2(mant))) + 1
        )
    return 0


def _scale_exact_to_float(val, scale_exp):
    import decimal
    from decimal import Decimal
    from fractions import Fraction

    if val == 0:
        return 0.0
    if isinstance(val, float):
        if math.frexp(val)[1] - scale_exp < -1080:
            return 0.0
        return math.ldexp(val, -scale_exp)
    if isinstance(val, int):
        av = abs(val)
        b = av.bit_length()
        if b - scale_exp < -1080:
            return 0.0
        if b <= 1020:
            return math.ldexp(float(val), -scale_exp)
        s = b - 100
        q = av >> s
        if av != (q << s):
            q |= 1
        q_flt = float(q) if val > 0 else -float(q)
        return math.ldexp(q_flt, s - scale_exp)
    if isinstance(val, Fraction):
        num, den = val.numerator, val.denominator
        b = abs(num).bit_length() - den.bit_length()
        if b - scale_exp < -1080:
            return 0.0
        if scale_exp >= 0:
            return float(Fraction(num, den << scale_exp))
        return float(Fraction(num << (-scale_exp), den))
    if _exact_bit_exp(val) - scale_exp < -1080:
        return 0.0
    ctx = decimal.Context(prec=50, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN)
    with decimal.localcontext(ctx):
        return float(val * (Decimal(2) ** (-scale_exp)))


def _is_support_bipartite(k, edges):
    """Return True if the undirected support of ``edges`` on ``0..k-1`` is 2-colorable."""
    adj = [[] for _ in range(k)]
    for u, v in edges:
        if u == v:
            return False
        adj[u].append(v)
        adj[v].append(u)
    color = [-1] * k
    for start in range(k):
        if color[start] != -1:
            continue
        color[start] = 0
        queue = [start]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            c_next = 1 - color[u]
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = c_next
                    queue.append(v)
                elif color[v] != c_next:
                    return False
    return True


def _balance_exponents(k, exps):
    """Power-of-2 diagonal similarity balancing in exact integer bit-exponent space."""
    out_off = [[] for _ in range(k)]
    in_off = [[] for _ in range(k)]
    for iu, iv, exp in exps:
        if iu != iv:
            out_off[iu].append((iv, exp))
            in_off[iv].append((iu, exp))
    d = [0] * k
    max_iter = min(400, max(60, 4 * k))
    for _ in range(max_iter):
        changed = False
        for i in range(k):
            if not out_off[i] or not in_off[i]:
                continue
            di = d[i]
            er = max(exp + di - d[j] for j, exp in out_off[i])
            ec = max(exp + d[j] - di for j, exp in in_off[i])
            diff = ec - er
            shift = diff // 2 if diff >= 0 else -((-diff) // 2)
            if shift != 0:
                d[i] = di + shift
                changed = True
        if not changed:
            break
    return d


def _exact_block_to_array(adj_out, comp):
    import numpy as np

    k = len(comp)
    local = {g: i for i, g in enumerate(comp)}
    entries = []
    max_exp = -10000
    for iu, u in enumerate(comp):
        for v, val in adj_out[u]:
            iv = local.get(v)
            if iv is not None:
                entries.append((iu, iv, val))
                exp = _exact_bit_exp(val)
                if exp > max_exp:
                    max_exp = exp
    scale_exp = max_exp if max_exp > 300 else 0
    B = np.zeros((k, k), dtype=float)
    for iu, iv, val in entries:
        B[iu, iv] = _scale_exact_to_float(val, scale_exp)
    return B, scale_exp


def _exact_scc_block(adj_out, comp):
    """Convert an exact SCC block into a balanced float array and exact metadata."""
    import numpy as np

    k = len(comp)
    local = {g: i for i, g in enumerate(comp)}
    entries = []
    for iu, u in enumerate(comp):
        for v, val in adj_out[u]:
            iv = local.get(v)
            if iv is not None:
                entries.append((iu, iv, val))
    if k == 1:
        B = np.zeros((1, 1), dtype=float)
        if not entries:
            return B, 0, True, True, False
        val = entries[0][2]
        exp = _exact_bit_exp(val)
        scale_exp = exp if exp > 300 else 0
        scaled = _scale_exact_to_float(val, scale_exp)
        B[0, 0] = scaled
        return B, scale_exp, False, val >= 0, scaled == 0.0

    is_bip = _is_support_bipartite(k, ((iu, iv) for iu, iv, _ in entries))
    is_nonneg = all(val >= 0 for _, _, val in entries)
    exps = [(iu, iv, _exact_bit_exp(val)) for iu, iv, val in entries]
    d = _balance_exponents(k, exps)
    max_exp = max(exp + d[iu] - d[iv] for iu, iv, exp in exps) if exps else -10000
    scale_exp = max_exp if max_exp > 300 else 0

    B = np.zeros((k, k), dtype=float)
    has_underflow = False
    for iu, iv, val in entries:
        scaled = _scale_exact_to_float(val, scale_exp - (d[iu] - d[iv]))
        if scaled == 0.0:
            has_underflow = True
        B[iu, iv] = scaled
    return B, scale_exp, is_bip, is_nonneg, has_underflow


def _adjacency_array(G, nodelist, weight):
    import numpy as np

    if weight is None and any(None in d for _, _, d in G.edges(data=True)):
        if G.is_multigraph():
            G_mat = nx.MultiDiGraph() if G.is_directed() else nx.MultiGraph()
        else:
            G_mat = nx.DiGraph() if G.is_directed() else nx.Graph()
        G_mat.add_nodes_from(nodelist)
        G_mat.add_edges_from(G.edges())
        return nx.to_numpy_array(G_mat, nodelist, weight=None), None
    try:
        A = nx.to_numpy_array(G, nodelist, weight=weight)
    except ArithmeticError as err:
        if not isinstance(err, OverflowError):
            import decimal

            if not isinstance(err, decimal.DecimalException):
                raise
        exact = _extract_exact_adj(G, nodelist, weight)
        if exact is not None:
            return None, exact
        raise
    if np.all(np.isfinite(A)):
        return A, None
    exact = _extract_exact_adj(G, nodelist, weight)
    if exact is not None:
        return None, exact
    return A, None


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


def _symmetric_components_adj(adj_out):
    """Yield ``(indices, is_bipartite)`` from symmetric adjacency lists."""
    n = len(adj_out)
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
            for vi, _ in adj_out[u]:
                if color[vi] == -1:
                    color[vi] = c_next
                    comp.append(vi)
                elif color[vi] != c_next:
                    is_bip = False
        yield comp, is_bip


def _strongly_connected_components(adj):
    """Iterative Tarjan's algorithm yielding SCC index lists."""
    n = len(adj)
    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack = []
    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            u, edge_idx = call_stack[-1]
            nbrs = adj[u]
            if edge_idx < len(nbrs):
                call_stack[-1] = (u, edge_idx + 1)
                v = nbrs[edge_idx]
                if indices[v] == -1:
                    indices[v] = lowlink[v] = index_counter
                    index_counter += 1
                    stack.append(v)
                    on_stack[v] = True
                    call_stack.append((v, 0))
                elif on_stack[v] and indices[v] < lowlink[u]:
                    lowlink[u] = indices[v]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == indices[u]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    yield comp


def _is_block_bipartite(B):
    """Return True if the undirected nonzero support of ``B`` is 2-colorable."""
    import numpy as np

    k = B.shape[0]
    if np.any(np.diag(B) != 0):
        return False
    nz = (B != 0) | (B.T != 0)
    color = [-1] * k
    for start in range(k):
        if color[start] != -1:
            continue
        color[start] = 0
        queue = [start]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            c_next = 1 - color[u]
            for v in np.flatnonzero(nz[u]):
                vi = int(v)
                if color[vi] == -1:
                    color[vi] = c_next
                    queue.append(vi)
                elif color[vi] != c_next:
                    return False
    return True


def _power_of_two_exp(B):
    import numpy as np

    max_abs = float(np.max(np.abs(B)))
    if max_abs == 0.0 or 1e-100 <= max_abs <= 1e100:
        return 0
    _, exp = math.frexp(max_abs)
    return max(-1022, min(1023, exp - 1))


def _safe_exp_scaled(diff, scale, scale_exp=0):
    import numpy as np

    if scale == 1.0 and scale_exp == 0:
        return np.exp(diff)
    scale_m, scale_e = math.frexp(scale)
    total_e = scale_e + scale_exp
    if total_e <= 1:
        return np.exp(diff * math.ldexp(scale_m, total_e))
    if total_e >= 1085:
        return np.where(diff == 0.0, 1.0, 0.0)
    limit = math.ldexp(-750.0 / scale_m, -total_e)
    clamped = np.maximum(diff, limit)
    if total_e <= 1023:
        return np.exp(clamped * math.ldexp(scale_m, total_e))
    scaled = (clamped * math.ldexp(1.0, 1000)) * math.ldexp(scale_m, total_e - 1000)
    return np.exp(scaled)


def _bipartivity_from_spectrum(w, weights, scale=1.0, *, scale_exp=0):
    import numpy as np

    m_pos = float(np.max(w))
    m_neg = float(np.max(-w))
    s_pos = float(weights @ _safe_exp_scaled(w - m_pos, scale, scale_exp))
    s_neg = float(weights @ _safe_exp_scaled(-w - m_neg, scale, scale_exp))
    if s_neg == 0.0:
        return 0.5
    if s_pos == 0.0:
        return float("inf")
    log_s = math.log(s_neg) - math.log(s_pos)
    delta = m_neg - m_pos
    if delta == 0.0:
        log_ratio = log_s
    else:
        scale_m, scale_e = math.frexp(scale)
        dm, de = math.frexp(delta)
        prod_m = dm * scale_m
        prod_e = de + scale_e + scale_exp
        if prod_e > 20:
            return float("inf") if delta > 0.0 else 0.5
        if prod_e < -1074:
            log_ratio = log_s
        else:
            log_ratio = log_s + math.ldexp(prod_m, prod_e)
    if log_ratio > 709.78:
        return float("inf")
    if log_ratio < -750.0:
        return 0.5
    return 0.5 * (1.0 + math.exp(log_ratio))


def _scaled_diff(a, pa, b, pb):
    """Return ``a * 2**pa - b * 2**pb``, clamping huge magnitudes to +/-inf."""
    if pa == 0 and pb == 0 and abs(a) < 1e300 and abs(b) < 1e300:
        return a - b
    if a == 0.0 and b == 0.0:
        return 0.0
    if a == 0.0:
        mb, eb = math.frexp(b)
        eb += pb
        if eb > 20:
            return math.copysign(float("inf"), -mb)
        if eb < -1074:
            return 0.0
        return math.ldexp(-mb, eb)
    if b == 0.0:
        ma, ea = math.frexp(a)
        ea += pa
        if ea > 20:
            return math.copysign(float("inf"), ma)
        if ea < -1074:
            return 0.0
        return math.ldexp(ma, ea)
    ma, ea = math.frexp(a)
    ea += pa
    mb, eb = math.frexp(b)
    eb += pb
    emax = ea if ea >= eb else eb
    if ea - eb > 60:
        if ea > 20:
            return math.copysign(float("inf"), ma)
        if ea < -1074:
            return 0.0
        return math.ldexp(ma, ea)
    if eb - ea > 60:
        if eb > 20:
            return math.copysign(float("inf"), -mb)
        if eb < -1074:
            return 0.0
        return math.ldexp(-mb, eb)
    diff_m = math.ldexp(ma, ea - emax) - math.ldexp(mb, eb - emax)
    if diff_m == 0.0:
        return 0.0
    dm, de = math.frexp(diff_m)
    etot = de + emax
    if etot > 20:
        return math.copysign(float("inf"), dm)
    if etot < -1074:
        return 0.0
    return math.ldexp(dm, etot)


def _ratio_from_shifted(pos_term, neg_term):
    """Compute ``0.5 * (1 + neg / pos)`` from ``(coeff, mu, scale_exp)`` terms."""
    c_pos, mu_pos, p_pos = pos_term
    c_neg, mu_neg, p_neg = neg_term
    if c_pos == 0.0:
        if c_neg == 0.0:
            return float("nan")
        return math.copysign(float("inf"), c_neg)
    if c_neg == 0.0:
        return 0.5
    sign = 1.0 if (c_neg > 0.0) == (c_pos > 0.0) else -1.0
    log_c = math.log(abs(c_neg)) - math.log(abs(c_pos))
    delta = _scaled_diff(mu_neg, p_neg, mu_pos, p_pos)
    if delta == float("inf"):
        return math.copysign(float("inf"), sign)
    if delta == float("-inf"):
        return 0.5
    log_ratio = log_c + delta
    if log_ratio > 709.78:
        return math.copysign(float("inf"), sign)
    if log_ratio < -750.0:
        return 0.5
    return 0.5 * (1.0 + sign * math.exp(log_ratio))


def _sum_shifted_terms(terms):
    """Sum ``(coeff, mu, scale_exp)`` terms in shifted log-space."""
    rem = [(c, mu, p) for c, mu, p in terms if c != 0.0]
    while rem:
        max_mu, max_p = rem[0][1], rem[0][2]
        for _, mu, p in rem[1:]:
            if _scaled_diff(mu, p, max_mu, max_p) > 0.0:
                max_mu, max_p = mu, p
        contribs = []
        dropped = []
        for term in rem:
            c, mu, p = term
            diff = _scaled_diff(mu, p, max_mu, max_p)
            if diff < -750.0:
                dropped.append(term)
            else:
                contribs.append(c * math.exp(diff))
        total = math.fsum(contribs)
        if total != 0.0:
            return total, max_mu, max_p
        rem = dropped
    return 0.0, 0.0, 0


def _balance_pow2(B, max_iter=None):
    """Exact power-of-2 diagonal similarity balancing preserving diag(exp(B))."""
    import numpy as np

    k = B.shape[0]
    if max_iter is None:
        max_iter = min(400, max(60, 8 * k))
    nz_i, nz_j = np.nonzero(B)
    nnz = nz_i.size
    if nnz == 0:
        return B.astype(float, copy=True)
    if nnz <= 4 * k:
        out_off = [[] for _ in range(k)]
        in_off = [[] for _ in range(k)]
        for i, j in zip(nz_i.tolist(), nz_j.tolist()):
            if i != j:
                e = math.log2(abs(float(B[i, j])))
                out_off[i].append((j, e))
                in_off[j].append((i, e))
        d = [0.0] * k
        active = [i for i in range(k) if out_off[i] and in_off[i]]
        for _ in range(max_iter):
            max_delta = 0.0
            for i in active:
                di = d[i]
                er = max(e - d[j] for j, e in out_off[i]) + di
                ec = max(e + d[j] for j, e in in_off[i]) - di
                delta = 0.5 * (ec - er)
                if abs(delta) > 1e-6:
                    d[i] = di + delta
                    if abs(delta) > max_delta:
                        max_delta = abs(delta)
            if max_delta <= 1e-3:
                break
        d0 = d[0]
        shifts = [int(round(x - d0)) for x in d]
    else:
        with np.errstate(divide="ignore"):
            L = np.log2(np.abs(B))
        np.fill_diagonal(L, -np.inf)
        d_arr = np.zeros(k, dtype=float)
        active = np.flatnonzero(
            np.any(np.isfinite(L), axis=1) & np.any(np.isfinite(L), axis=0)
        ).tolist()
        for _ in range(max_iter):
            max_delta = 0.0
            for i in active:
                di = float(d_arr[i])
                er = float(np.max(L[i] - d_arr)) + di
                ec = float(np.max(L[:, i] + d_arr)) - di
                delta = 0.5 * (ec - er)
                if abs(delta) > 1e-6:
                    d_arr[i] = di + delta
                    if abs(delta) > max_delta:
                        max_delta = abs(delta)
            if max_delta <= 1e-3:
                break
        shifts = np.rint(d_arr - d_arr[0]).astype(int).tolist()
    if not any(shifts):
        return B.astype(float, copy=True)
    A = np.zeros((k, k), dtype=float)
    for i, j in zip(nz_i.tolist(), nz_j.tolist()):
        s = shifts[i] - shifts[j]
        val = float(B[i, j])
        _, ev = math.frexp(val)
        if ev + s > 1024:
            A[i, j] = math.copysign(float("inf"), val)
        elif ev + s < -1075:
            A[i, j] = 0.0
        else:
            A[i, j] = math.ldexp(val, s)
    return A


def _balance_block(B, has_underflow):
    """Balance an SCC block while safeguarding moderate-scale support and norm."""
    import numpy as np

    max_abs = float(np.max(np.abs(B)))
    if max_abs == 0.0:
        return B, 0.0, has_underflow
    orig_nz = B != 0
    B_bal = _balance_pow2(B)
    bal_finite = bool(np.all(np.isfinite(B_bal)))
    bal_ok = bal_finite and bool(np.array_equal(B_bal != 0, orig_nz))
    if max_abs <= 1e6:
        if bal_ok:
            bal_max = float(np.max(np.abs(B_bal)))
            if bal_max <= max_abs:
                return B_bal, bal_max, has_underflow
        return B, max_abs, has_underflow
    if not bal_ok:
        has_underflow = True
    if not bal_finite:
        return B, max_abs, has_underflow
    return B_bal, float(np.max(np.abs(B_bal))), has_underflow


def _safe_expm(M, *, require_pos_diag=False):
    import numpy as np
    import scipy as sp

    k = M.shape[0]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        E = sp.linalg.expm(M)
    diag = E.diagonal()
    if not np.all(np.isfinite(diag)):
        return None
    if abs(math.fsum(diag.tolist())) > k * (1.0 + 1e-6):
        return None
    if require_pos_diag and np.any(diag <= 0.0):
        return None
    return E


def _symmetric_block_trace_terms(B, base_exp, is_bip):
    import numpy as np

    exp_c = _power_of_two_exp(B)
    B_scaled = B if exp_c == 0 else B * math.ldexp(1.0, -exp_c)
    w = np.linalg.eigvalsh(B_scaled)
    if is_bip:
        w = 0.5 * (w - w[::-1])
    total_exp = base_exp + exp_c
    m_pos = float(np.max(w))
    s_pos = float(np.sum(_safe_exp_scaled(w - m_pos, 1.0, total_exp)))
    if is_bip:
        term = (s_pos, m_pos, total_exp)
        return term, term
    m_neg = float(np.max(-w))
    s_neg = float(np.sum(_safe_exp_scaled(-w - m_neg, 1.0, total_exp)))
    return (s_pos, m_pos, total_exp), (s_neg, m_neg, total_exp)


def _symmetric_block_node_ratios(B, base_exp, comp, comp_needed, diag_ratio):
    import numpy as np

    exp_c = _power_of_two_exp(B)
    w, V = np.linalg.eigh(B if exp_c == 0 else B * math.ldexp(1.0, -exp_c))
    V2 = V * V
    total_exp = base_exp + exp_c
    for local_i in comp_needed:
        p = V2[local_i]
        nz = p > 0
        diag_ratio[comp[local_i]] = _bipartivity_from_spectrum(
            w[nz], p[nz], 1.0, scale_exp=total_exp
        )


def _skew_symmetric_trace(B):
    """Return ``trace(exp(B))`` for a moderate-scale real skew-symmetric ``B``."""
    import numpy as np

    w = np.linalg.eigvalsh(1j * B)
    return math.fsum(math.cos(float(x)) for x in w)


def _eig_cond_info(B_norm):
    """Return ``(eigvals, vl, vr, kappas)`` where ``kappas[j] = 1 / |u_j^H v_j|``."""
    import numpy as np
    import scipy as sp

    try:
        ev, vl, vr = sp.linalg.eig(B_norm, left=True, right=True)
    except sp.linalg.LinAlgError:
        return None
    k = B_norm.shape[0]
    kappas = []
    for j in range(k):
        u = vl[:, j]
        v = vr[:, j]
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu == 0.0 or nv == 0.0:
            kappas.append(float("inf"))
        else:
            s = float(abs(np.vdot(u, v))) / (nu * nv)
            kappas.append(1.0 / s if s > 0.0 else float("inf"))
    return ev, vl, vr, kappas


def _shifted_eig_trace(ev, mu, scale):
    terms = []
    for z in ev:
        dr = (float(z.real) - mu) * scale
        if dr > -745.0:
            di = float(z.imag) * scale
            terms.append(math.exp(dr) * math.cos(di))
    return math.fsum(terms)


def _nonsymmetric_asymptotic_terms(B, base_exp, is_bip, is_nonneg):
    """Return ``(pos_term, neg_term)`` or ``None`` if unresolved at large scale."""
    import numpy as np

    if not is_nonneg:
        return None
    k = B.shape[0]
    max_abs = float(np.max(np.abs(B)))
    if max_abs == 0.0:
        term = (float(k), 0.0, 0)
        return term, term
    _, q = math.frexp(max_abs)
    B_norm = B * math.ldexp(1.0, -q)
    p_tot = base_exp + q
    eig_info = _eig_cond_info(B_norm)
    if eig_info is None:
        return None
    ev, _, _, kappas = eig_info
    order = np.argsort(ev.real)[::-1]
    dom_idx = int(order[0])
    mu_pos = float(ev[dom_idx].real)
    second_re = float(ev[int(order[1])].real)
    mu_neg = float(-ev[int(order[-1])].real)
    kappa_dom = kappas[dom_idx]
    base_tol = 1e-12 * k * max(abs(mu_pos), abs(mu_neg), 1.0)
    tol_dom = base_tol * max(kappa_dom, 1.0)

    if (
        math.isfinite(tol_dom)
        and mu_pos > tol_dom
        and mu_pos - second_re > tol_dom
        and _scaled_diff(mu_pos, p_tot, second_re, p_tot) > 750.0
    ):
        if is_bip:
            term = (1.0, mu_pos, p_tot)
            return term, term
        if (
            mu_pos - mu_neg > tol_dom
            and _scaled_diff(mu_pos, p_tot, mu_neg, p_tot) > 750.0
        ):
            return (1.0, mu_pos, p_tot), (0.0, 0.0, 0)

    max_kappa = max(kappas)
    if p_tot <= 35 and math.isfinite(max_kappa):
        scale = math.ldexp(1.0, p_tot)
        norm_f = float(np.linalg.norm(B_norm, "fro"))
        err_est = k * 1e-15 * norm_f * max_kappa * scale
        if k * err_est < 1e-6:
            c_pos = _shifted_eig_trace(ev, mu_pos, scale)
            if c_pos >= 0.5:
                p_term = (c_pos, mu_pos, p_tot)
                if is_bip:
                    return p_term, p_term
                if (
                    math.isfinite(tol_dom)
                    and mu_pos - mu_neg > tol_dom
                    and _scaled_diff(mu_pos, p_tot, mu_neg, p_tot) > 750.0
                ):
                    return p_term, (0.0, 0.0, 0)
                c_neg = _shifted_eig_trace(-ev, mu_neg, scale)
                return p_term, (c_neg, mu_neg, p_tot)

    return None


def _nonsymmetric_asymptotic_node_ratios(
    B, base_exp, is_nonneg, comp, comp_needed, diag_ratio
):
    import numpy as np

    if not is_nonneg:
        for local_i in comp_needed:
            diag_ratio[comp[local_i]] = float("nan")
        return
    k = B.shape[0]
    max_abs = float(np.max(np.abs(B)))
    if max_abs == 0.0:
        for local_i in comp_needed:
            diag_ratio[comp[local_i]] = 1.0
        return
    _, q = math.frexp(max_abs)
    B_norm = B * math.ldexp(1.0, -q)
    p_tot = base_exp + q
    eig_info = _eig_cond_info(B_norm)
    if eig_info is None:
        for local_i in comp_needed:
            diag_ratio[comp[local_i]] = float("nan")
        return
    ev, vl, vr, kappas = eig_info
    order = np.argsort(ev.real)[::-1]
    dom_idx = int(order[0])
    mu_pos = float(ev[dom_idx].real)
    second_re = float(ev[int(order[1])].real)
    mu_neg = float(-ev[int(order[-1])].real)
    kappa_dom = kappas[dom_idx]
    base_tol = 1e-12 * k * max(abs(mu_pos), abs(mu_neg), 1.0)
    tol_dom = base_tol * max(kappa_dom, 1.0)
    gap_neg = _scaled_diff(mu_pos, p_tot, mu_neg, p_tot)
    if (
        math.isfinite(tol_dom)
        and mu_pos > tol_dom
        and mu_pos - second_re > tol_dom
        and _scaled_diff(mu_pos, p_tot, second_re, p_tot) > 750.0
        and mu_pos - mu_neg > tol_dom
        and gap_neg > 750.0
    ):
        u = vl[:, dom_idx]
        v = vr[:, dom_idx]
        denom = float(abs(np.vdot(u, v)))
        sep = mu_pos - second_re
        norm_f = float(np.linalg.norm(B_norm, "fro"))
        res_tol = max(1e-12 / k, 1e-12 * k * norm_f * max(kappa_dom, 1.0) ** 2 / sep)
        for local_i in comp_needed:
            res_i = float(abs(u[local_i] * v[local_i])) / denom if denom > 0.0 else 0.0
            if res_i > res_tol and gap_neg + math.log(res_i - res_tol) > 750.0:
                diag_ratio[comp[local_i]] = 0.5
            else:
                diag_ratio[comp[local_i]] = float("nan")
    else:
        for local_i in comp_needed:
            diag_ratio[comp[local_i]] = float("nan")


def _symmetric_spectral_bipartivity(nodelist, comps, get_block, nodes):
    import numpy as np

    if nodes is None:
        if all(is_bip for _, is_bip in comps):
            return 1.0
        eig_blocks = []
        for comp, is_bip in comps:
            if len(comp) == 1 and is_bip:
                eig_blocks.append((np.array([0.0]), 0))
                continue
            B, base_exp = get_block(comp)
            exp_c = _power_of_two_exp(B)
            w_c = np.linalg.eigvalsh(B if exp_c == 0 else B * math.ldexp(1.0, -exp_c))
            if is_bip:
                w_c = 0.5 * (w_c - w_c[::-1])
            eig_blocks.append((w_c, base_exp + exp_c))
        nonzero_exps = [e for w_c, e in eig_blocks if np.any(w_c)]
        max_exp = max(nonzero_exps) if nonzero_exps else 0
        scaled_ws = []
        for w_c, e in eig_blocks:
            diff_e = e - max_exp
            if diff_e == 0 or not np.any(w_c):
                scaled_ws.append(w_c)
            elif diff_e < -1080:
                scaled_ws.append(np.zeros_like(w_c))
            else:
                scaled_ws.append(w_c * math.ldexp(1.0, diff_e))
        w = np.concatenate(scaled_ws)
        return _bipartivity_from_spectrum(w, np.ones_like(w), 1.0, scale_exp=max_exp)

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
            B, base_exp = get_block(comp)
            _symmetric_block_node_ratios(B, base_exp, comp, comp_needed, diag_ratio)
    return {n: diag_ratio[req_indices[n]] for n in req_nodes}


def _nonsymmetric_spectral_bipartivity(nodelist, A, exact, nodes):
    import numpy as np

    n = len(nodelist)
    if exact is not None:
        adj_out = [[] for _ in range(n)]
        for (u, v), val in exact.items():
            adj_out[u].append((v, val))
        adj = [[v for v, _ in nbrs] for nbrs in adj_out]

        def get_block(comp):
            return _exact_scc_block(adj_out, comp)
    else:
        adj = [np.flatnonzero(A[u]).tolist() for u in range(n)]

        def get_block(comp):
            B = A[np.ix_(comp, comp)]
            if len(comp) == 1:
                d = float(B[0, 0])
                return B, 0, d == 0.0, d >= 0.0, False
            return B, 0, _is_block_bipartite(B), bool(np.all(B >= 0.0)), False

    sccs = list(_strongly_connected_components(adj))

    if nodes is not None:
        index = dict(zip(nodelist, range(n)))
        req_nodes = list(nodes)
        req_indices = {node: index[node] for node in req_nodes}
        if not req_nodes:
            return {}
        needed = set(req_indices.values())
        diag_ratio = {}
        for comp in sccs:
            comp_needed = [
                local_i for local_i, global_i in enumerate(comp) if global_i in needed
            ]
            if not comp_needed:
                continue
            B, base_exp, is_bip, is_nonneg, has_underflow = get_block(comp)
            k = len(comp)
            if k == 1:
                d = float(B[0, 0])
                diag_ratio[comp[0]] = (
                    1.0
                    if d == 0.0
                    else _ratio_from_shifted((1.0, d, base_exp), (1.0, -d, base_exp))
                )
                continue
            if not has_underflow and np.array_equal(B, B.T):
                if is_bip:
                    for local_i in comp_needed:
                        diag_ratio[comp[local_i]] = 1.0
                else:
                    _symmetric_block_node_ratios(
                        B, base_exp, comp, comp_needed, diag_ratio
                    )
                continue
            if is_bip and is_nonneg:
                for local_i in comp_needed:
                    diag_ratio[comp[local_i]] = 1.0
                continue
            B, max_abs, has_underflow = _balance_block(B, has_underflow)
            if not has_underflow and np.array_equal(B, B.T):
                if is_bip:
                    for local_i in comp_needed:
                        diag_ratio[comp[local_i]] = 1.0
                else:
                    _symmetric_block_node_ratios(
                        B, base_exp, comp, comp_needed, diag_ratio
                    )
                continue
            if (
                not has_underflow
                and base_exp == 0
                and np.array_equal(B, -B.T)
                and k * k * 1e-15 * max_abs < 1e-6
            ):
                w_sk, V_sk = np.linalg.eigh(1j * B)
                cos_w = np.cos(w_sk)
                for local_i in comp_needed:
                    probs = np.abs(V_sk[local_i]) ** 2
                    diag_val = float(math.fsum((probs * cos_w).tolist()))
                    diag_ratio[comp[local_i]] = float("nan") if diag_val == 0.0 else 1.0
                continue
            if is_bip:
                if not has_underflow and base_exp == 0 and max_abs <= 1e6:
                    mu = float(np.max(np.linalg.eigvals(B).real))
                    E_pos = _safe_expm(B - mu * np.eye(k), require_pos_diag=is_nonneg)
                    if E_pos is not None:
                        for local_i in comp_needed:
                            diag_ratio[comp[local_i]] = (
                                float("nan")
                                if float(E_pos[local_i, local_i]) == 0.0
                                else 1.0
                            )
                        continue
                for local_i in comp_needed:
                    diag_ratio[comp[local_i]] = 1.0
                continue
            solved = False
            if not has_underflow and base_exp == 0 and max_abs <= 1e6:
                ev = np.linalg.eigvals(B)
                mu_pos = float(np.max(ev.real))
                mu_neg = float(np.max(-ev.real))
                if not (is_nonneg and mu_neg > mu_pos + 1e-5 * max(mu_pos, 1.0)):
                    E_pos = _safe_expm(
                        B - mu_pos * np.eye(k), require_pos_diag=is_nonneg
                    )
                    E_neg = _safe_expm(-B - mu_neg * np.eye(k))
                    if E_pos is not None and E_neg is not None:
                        ratios = {
                            local_i: _ratio_from_shifted(
                                (float(E_pos[local_i, local_i]), mu_pos, 0),
                                (float(E_neg[local_i, local_i]), mu_neg, 0),
                            )
                            for local_i in comp_needed
                        }
                        if not is_nonneg or all(
                            -1e-6 <= r <= 1.0 + 1e-6 for r in ratios.values()
                        ):
                            for local_i, r in ratios.items():
                                diag_ratio[comp[local_i]] = r
                            solved = True
            if not solved:
                if has_underflow:
                    for local_i in comp_needed:
                        diag_ratio[comp[local_i]] = float("nan")
                else:
                    _nonsymmetric_asymptotic_node_ratios(
                        B, base_exp, is_nonneg, comp, comp_needed, diag_ratio
                    )
        return {node: diag_ratio[req_indices[node]] for node in req_nodes}

    # Whole-graph (nodes is None): classify blocks first so purely trivial /
    # non-negative-bipartite graphs return 1.0 without any expm/eigvals calls.
    blocks = []
    all_exact_one = True
    for comp in sccs:
        B, base_exp, is_bip, is_nonneg, has_underflow = get_block(comp)
        k = len(comp)
        if k == 1:
            d = float(B[0, 0])
            is_one = d == 0.0
            blocks.append((B, base_exp, False, is_one, True, has_underflow))
            if not is_one:
                all_exact_one = False
        else:
            is_sym = (not has_underflow) and bool(np.array_equal(B, B.T))
            blocks.append((B, base_exp, is_sym, is_bip, is_nonneg, has_underflow))
            if not (is_bip and (is_sym or is_nonneg)):
                all_exact_one = False
    if all_exact_one:
        return 1.0

    pos_terms = []
    neg_terms = []
    for B, base_exp, is_sym, is_bip, is_nonneg, has_underflow in blocks:
        k = B.shape[0]
        if k == 1:
            d = float(B[0, 0])
            if d == 0.0:
                pos_terms.append((1.0, 0.0, 0))
                neg_terms.append((1.0, 0.0, 0))
            else:
                pos_terms.append((1.0, d, base_exp))
                neg_terms.append((1.0, -d, base_exp))
            continue
        if is_sym:
            p_term, n_term = _symmetric_block_trace_terms(B, base_exp, is_bip)
            pos_terms.append(p_term)
            neg_terms.append(n_term)
            continue
        B, max_abs, has_underflow = _balance_block(B, has_underflow)
        if not has_underflow and np.array_equal(B, B.T):
            p_term, n_term = _symmetric_block_trace_terms(B, base_exp, is_bip)
            pos_terms.append(p_term)
            neg_terms.append(n_term)
            continue
        if (
            not has_underflow
            and base_exp == 0
            and np.array_equal(B, -B.T)
            and k * k * 1e-15 * max_abs < 1e-6
        ):
            term = (_skew_symmetric_trace(B), 0.0, 0)
            pos_terms.append(term)
            neg_terms.append(term)
            continue
        if is_bip:
            term = None
            if not has_underflow and base_exp == 0 and max_abs <= 1e6:
                mu = float(np.max(np.linalg.eigvals(B).real))
                E_pos = _safe_expm(B - mu * np.eye(k), require_pos_diag=is_nonneg)
                if E_pos is not None:
                    term = (float(math.fsum(E_pos.diagonal().tolist())), mu, 0)
            if term is None:
                if has_underflow:
                    return float("nan")
                res = _nonsymmetric_asymptotic_terms(B, base_exp, True, is_nonneg)
                if res is None:
                    return float("nan")
                p_term, n_term = res
            else:
                p_term = n_term = term
            pos_terms.append(p_term)
            neg_terms.append(n_term)
            continue
        p_term = None
        n_term = None
        if not has_underflow and base_exp == 0 and max_abs <= 1e6:
            ev = np.linalg.eigvals(B)
            mu_pos = float(np.max(ev.real))
            mu_neg = float(np.max(-ev.real))
            if not (is_nonneg and mu_neg > mu_pos + 1e-5 * max(mu_pos, 1.0)):
                E_pos = _safe_expm(B - mu_pos * np.eye(k), require_pos_diag=is_nonneg)
                E_neg = _safe_expm(-B - mu_neg * np.eye(k))
                if E_pos is not None and E_neg is not None:
                    cand_p = (float(math.fsum(E_pos.diagonal().tolist())), mu_pos, 0)
                    cand_n = (float(math.fsum(E_neg.diagonal().tolist())), mu_neg, 0)
                    if not is_nonneg or (
                        -1e-6 <= _ratio_from_shifted(cand_p, cand_n) <= 1.0 + 1e-6
                    ):
                        p_term, n_term = cand_p, cand_n
        if p_term is None:
            if has_underflow:
                return float("nan")
            res = _nonsymmetric_asymptotic_terms(B, base_exp, False, is_nonneg)
            if res is None:
                return float("nan")
            p_term, n_term = res
        pos_terms.append(p_term)
        neg_terms.append(n_term)

    return _ratio_from_shifted(
        _sum_shifted_terms(pos_terms), _sum_shifted_terms(neg_terms)
    )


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

    A, exact = _adjacency_array(G, nodelist, weight)
    if exact is not None:
        is_sym = not G.is_directed() or all(
            exact.get((v, u)) == val for (u, v), val in exact.items()
        )
        if is_sym:
            adj_out = [[] for _ in range(len(nodelist))]
            for (u, v), val in exact.items():
                adj_out[u].append((v, val))
            comps = list(_symmetric_components_adj(adj_out))
            return _symmetric_spectral_bipartivity(
                nodelist,
                comps,
                lambda comp: _exact_block_to_array(adj_out, comp),
                nodes,
            )
        return _nonsymmetric_spectral_bipartivity(nodelist, None, exact, nodes)

    if np.all(np.isfinite(A)):
        if not G.is_directed() or np.array_equal(A, A.T):
            comps = list(_symmetric_components(A))
            return _symmetric_spectral_bipartivity(
                nodelist, comps, lambda comp: (A[np.ix_(comp, comp)], 0), nodes
            )
        return _nonsymmetric_spectral_bipartivity(nodelist, A, None, nodes)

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
