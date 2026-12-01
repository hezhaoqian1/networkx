# Helpers for current-flow betweenness and current-flow closeness
# Lazy computations for inverse Laplacian and flow-matrix rows.
import heapq
import math
from decimal import MAX_EMAX, MIN_EMIN, ROUND_FLOOR, Context, Decimal, localcontext
from fractions import Fraction
from numbers import Integral

import networkx as nx

_LOG10_2 = math.log10(2.0)


def _to_exact_value(w):
    """Convert finite numeric ``w`` to an exact ``int``, ``Decimal``, or ``Fraction``."""
    t = type(w)
    if t is int:
        return w
    if t is float:
        return Fraction(w)
    if isinstance(w, (Decimal, Fraction)):
        return w
    if isinstance(w, Integral):
        return int(w)
    as_ratio = getattr(w, "as_integer_ratio", None)
    if callable(as_ratio):
        return Fraction(*as_ratio())
    return Fraction(float(w))


def _edge_weight(ed, weight, is_multigraph):
    if is_multigraph:
        if weight is None:
            return float(len(ed))
        return sum(float(d.get(weight, 1.0)) for d in ed.values())
    return 1.0 if weight is None else float(ed.get(weight, 1.0))


def _weight_to_frexp(val):
    """Return ``(mantissa, exp2)`` for finite numeric ``val``, or raise NetworkXError."""
    t = type(val)
    if t is float:
        if not math.isfinite(val):
            raise nx.NetworkXError("Edge weights must be finite numbers.")
        return math.frexp(val)
    if t is int or t is bool or isinstance(val, Integral):
        iv = int(val)
        if iv == 0:
            return 0.0, 0
        b = iv.bit_length()
        if b <= 53:
            return math.frexp(float(iv))
        m, dm = math.frexp(iv / (1 << b))
        return m, b + dm
    if isinstance(val, Fraction):
        if val == 0:
            return 0.0, 0
        p, q = val.numerator, val.denominator
        shift = p.bit_length() - q.bit_length()
        ratio = p / (q << shift) if shift >= 0 else (p << -shift) / q
        m, dm = math.frexp(ratio)
        return m, shift + dm
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise nx.NetworkXError("Edge weights must be finite numbers.")
        if val == 0:
            return 0.0, 0
        adj = val.adjusted()
        if -10000 <= adj <= 10000:
            f = Fraction(val)
            p, q = f.numerator, f.denominator
            shift = p.bit_length() - q.bit_length()
            ratio = p / (q << shift) if shift >= 0 else (p << -shift) / q
            m, dm = math.frexp(ratio)
            return m, shift + dm
        _, digits, _ = val.as_tuple()
        lead = digits[:50]
        mant_dec = Decimal((0, lead, -(len(lead) - 1)))
        sign = -1.0 if val.is_signed() else 1.0
        prec = max(50, len(str(abs(adj))) + 30)
        with localcontext(Context(prec=prec)):
            total_log2 = adj * (Decimal(10).ln() / Decimal(2).ln())
            exp_int = int(total_log2.to_integral_value(rounding=ROUND_FLOOR))
            ratio = float(mant_dec * (Decimal(2) ** (total_log2 - exp_int)))
        m, dm = math.frexp(ratio)
        return math.copysign(m, sign), exp_int + dm
    as_ratio = getattr(val, "as_integer_ratio", None)
    if callable(as_ratio):
        try:
            p, q = as_ratio()
        except (TypeError, ValueError, OverflowError) as err:
            raise nx.NetworkXError("Edge weights must be finite numbers.") from err
        if p == 0:
            return 0.0, 0
        shift = p.bit_length() - q.bit_length()
        ratio = p / (q << shift) if shift >= 0 else (p << -shift) / q
        m, dm = math.frexp(ratio)
        return m, shift + dm
    try:
        w = float(val)
    except (TypeError, ValueError, OverflowError) as err:
        raise nx.NetworkXError("Edge weights must be finite numbers.") from err
    if not math.isfinite(w):
        raise nx.NetworkXError("Edge weights must be finite numbers.")
    return math.frexp(w)


def _exact_approx_adj(val):
    if isinstance(val, Decimal):
        return val.adjusted()
    if isinstance(val, Fraction):
        p, q = abs(val.numerator), val.denominator
        return math.floor((p.bit_length() - q.bit_length()) * _LOG10_2)
    return Decimal(int(val)).adjusted()


def _sum_exact_cluster(cluster):
    if any(isinstance(v, Fraction) for v in cluster):
        return sum((Fraction(v) for v in cluster), Fraction(0))
    decs = [v if isinstance(v, Decimal) else Decimal(int(v)) for v in cluster]
    max_adj = max(d.adjusted() for d in decs)
    min_exp = min(exp for d in decs if isinstance(exp := d.as_tuple().exponent, int))
    prec = max(50, (max_adj - min_exp) + len(str(len(decs))) + 20)
    with localcontext(Context(prec=prec, Emax=MAX_EMAX, Emin=MIN_EMIN)):
        acc = Decimal(0)
        for d in decs:
            acc += d
    return acc


def _sum_exact_to_frexp(raw_vals):
    """Return ``(mantissa, exp2)`` for the order-independent exact sum of finite
    nonzero ``int`` / ``Decimal`` / ``Fraction`` values."""
    if all(isinstance(v, int) for v in raw_vals):
        return _weight_to_frexp(sum(raw_vals))
    if not any(isinstance(v, Decimal) for v in raw_vals):
        return _weight_to_frexp(sum((Fraction(v) for v in raw_vals), Fraction(0)))
    if all(
        not isinstance(v, Decimal) or -10000 <= v.adjusted() <= 10000 for v in raw_vals
    ):
        return _weight_to_frexp(sum((Fraction(v) for v in raw_vals), Fraction(0)))

    heap = [(-_exact_approx_adj(v), i, v) for i, v in enumerate(raw_vals)]
    heapq.heapify(heap)
    counter = len(raw_vals)

    while heap:
        neg_adj, _, first = heapq.heappop(heap)
        leader_adj = -neg_adj
        cluster = [first]
        while heap and leader_adj - (-heap[0][0]) <= 10000:
            cluster.append(heapq.heappop(heap)[2])

        if len(cluster) == 1:
            return _weight_to_frexp(first)

        acc = _sum_exact_cluster(cluster)
        if acc != 0:
            acc_adj = _exact_approx_adj(acc)
            if not heap or acc_adj - (-heap[0][0]) > 10000:
                return _weight_to_frexp(acc)
            heapq.heappush(heap, (-acc_adj, counter, acc))
            counter += 1

    return 0.0, 0


def _validated_edge_weight_frexp(ed, weight, is_multigraph):
    if is_multigraph:
        terms = []
        raw_vals = []
        has_neg = False
        has_pos = False
        for d in ed.values():
            raw = d.get(weight, 1)
            m, e = _weight_to_frexp(raw)
            if m != 0.0:
                terms.append((m, e))
                raw_vals.append(raw)
                if m < 0.0:
                    has_neg = True
                else:
                    has_pos = True
        if not terms:
            return 0.0, 0
        if has_neg and has_pos:
            return _sum_exact_to_frexp([_to_exact_value(w) for w in raw_vals])
        e_max = max(e for _, e in terms)
        total_m = math.fsum(math.ldexp(m, e - e_max) for m, e in terms)
        if total_m == 0.0:
            return 0.0, 0
        m_sum, dm = math.frexp(total_m)
        return m_sum, e_max + dm
    return _weight_to_frexp(ed.get(weight, 1))


def _check_weighted_connected(G, weight):
    """Validate non-self-loop edge weights and weighted connectivity of G."""
    if weight is None or G.number_of_nodes() < 2:
        return
    is_multigraph = G.is_multigraph()
    adj = G._adj
    seen_nodes = set()
    has_negative = False
    nonzero_adj = {u: [] for u in adj}
    for u, nbrs in adj.items():
        seen_nodes.add(u)
        for v, ed in nbrs.items():
            if v in seen_nodes:
                continue
            m, _ = _validated_edge_weight_frexp(ed, weight, is_multigraph)
            if m < 0.0:
                has_negative = True
            if m != 0.0:
                nonzero_adj[u].append(v)
                nonzero_adj[v].append(u)

    start = next(iter(adj))
    visited = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in nonzero_adj[u]:
            if v not in visited:
                visited.add(v)
                stack.append(v)
    if len(visited) != G.number_of_nodes():
        raise nx.NetworkXError("Graph not connected.")
    if has_negative:
        raise nx.NetworkXError("Edge weights must be non-negative.")


def _laplacian_matrix(G, nodelist, weight):
    if weight is None:
        if any(None in d for _, _, d in G.edges(data=True)):
            U = nx.MultiGraph() if G.is_multigraph() else nx.Graph()
            U.add_nodes_from(G)
            U.add_edges_from(G.edges())
            G = U
        return nx.laplacian_matrix(G, nodelist=nodelist, weight=weight).asformat("csc")
    import scipy as sp

    A = nx.to_scipy_sparse_array(
        G, nodelist=nodelist, weight=weight, dtype=float, format="csr"
    )
    D = sp.sparse.dia_array((A.sum(axis=1), 0), shape=A.shape).tocsr()
    return (D - A).asformat("csc")


def _scaled_laplacian_and_weights(G, nodelist, weight, dtype=float):
    """Return ``(L_csc, scaled_weights, shift)`` where all conductances are
    scaled by ``2**shift`` so ``L_csc`` avoids overflow/underflow."""
    if weight is None:
        L = _laplacian_matrix(G, nodelist=nodelist, weight=None).astype(dtype)
        return L, None, 0

    import numpy as np
    import scipy as sp

    nodes = list(nodelist)
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    is_multigraph = G.is_multigraph()
    adj = G._adj

    edge_terms = []
    min_exp = 0
    max_exp = 0
    has_nonzero = False
    for u, nbrs in adj.items():
        if u not in idx:
            continue
        iu = idx[u]
        for v, ed in nbrs.items():
            if v not in idx:
                continue
            iv = idx[v]
            if iu >= iv:
                continue
            m, e = _validated_edge_weight_frexp(ed, weight, is_multigraph)
            if m != 0.0:
                edge_terms.append((iu, iv, m, e))
                if not has_nonzero:
                    min_exp = e
                    max_exp = e
                    has_nonzero = True
                else:
                    if e < min_exp:
                        min_exp = e
                    if e > max_exp:
                        max_exp = e

    finfo = np.finfo(np.dtype(dtype))
    safe_half = max(1, min(450, int(finfo.maxexp) // 2 - 14))
    max_safe = int(finfo.maxexp) - max(20, int(math.ceil(math.log2(max(2, n)))) + 4)
    if not has_nonzero or (-safe_half <= min_exp and max_exp <= safe_half):
        shift = 0
    else:
        shift = -((max_exp + min_exp) // 2)
        if max_exp + shift > max_safe:
            shift = max_safe - max_exp

    scaled_weights = {}
    deg = [0.0] * n
    rows = []
    cols = []
    data = []
    for iu, iv, m, e in edge_terms:
        w_scaled = math.ldexp(m, e + shift)
        scaled_weights[(iu, iv)] = w_scaled
        deg[iu] += w_scaled
        deg[iv] += w_scaled
        rows.append(iu)
        cols.append(iv)
        data.append(-w_scaled)
        rows.append(iv)
        cols.append(iu)
        data.append(-w_scaled)
    for i, d_val in enumerate(deg):
        if d_val != 0.0:
            rows.append(i)
            cols.append(i)
            data.append(d_val)

    L = sp.sparse.coo_array((data, (rows, cols)), shape=(n, n), dtype=dtype).tocsc()
    return L, scaled_weights, shift


@nx._dispatchable(edge_attrs="weight")
def flow_matrix_row(G, weight=None, dtype=float, solver="lu"):
    # Generate a row of the current-flow matrix
    import numpy as np

    solvername = {
        "full": FullInverseLaplacian,
        "lu": SuperLUInverseLaplacian,
        "cg": CGInverseLaplacian,
    }
    if nx.number_of_selfloops(G):
        G = G.copy()
        G.remove_edges_from(list(nx.selfloop_edges(G)))
    n = G.number_of_nodes()
    L, scaled_weights, _ = _scaled_laplacian_and_weights(
        G, nodelist=range(n), weight=weight, dtype=dtype
    )
    C = solvername[solver](L, dtype=dtype)  # initialize solver
    w = C.w  # w is the Laplacian matrix width
    scalar_type = np.dtype(dtype).type
    # row-by-row flow matrix
    is_multigraph = G.is_multigraph()
    for u, v in sorted((u, v) for u, nbrs in G.adj.items() for v in nbrs if u < v):
        c = (
            _edge_weight(G.adj[u][v], None, is_multigraph)
            if scaled_weights is None
            else scaled_weights.get((u, v), 0.0)
        )
        if c == 0.0:
            row = np.zeros(n, dtype=dtype)
        else:
            # get only the rows needed in the inverse laplacian
            # and subtract potentials before multiplying by conductance
            rows = C.get_rows(u, v)
            row = scalar_type(c) * (rows[u % w] - rows[v % w])
        yield row, (u, v)


# Class to compute the inverse laplacian only for specified rows
# Allows computation of the current-flow matrix without storing entire
# inverse laplacian matrix
class InverseLaplacian:
    def __init__(self, L, width=None, dtype=None):
        global np
        import numpy as np

        (n, n) = L.shape
        self.dtype = dtype
        self.n = n
        if width is None:
            self.w = self.width(L)
        else:
            self.w = width
        self.C = np.zeros((self.w, n), dtype=dtype)
        self.L1 = L[1:, 1:]
        self.init_solver(L)

    def init_solver(self, L):
        pass

    def solve(self, r):
        raise nx.NetworkXError("Implement solver")

    def solve_inverse(self, r):
        raise nx.NetworkXError("Implement solver")

    def get_rows(self, r1, r2):
        for r in range(r1, r2 + 1):
            self.C[r % self.w, 1:] = self.solve_inverse(r)
        return self.C

    def get_row(self, r):
        self.C[r % self.w, 1:] = self.solve_inverse(r)
        return self.C[r % self.w]

    def width(self, L):
        m = 0
        for i, row in enumerate(L):
            w = 0
            y = np.nonzero(row)[-1]
            if len(y) > 0:
                v = y - i
                w = v.max() - v.min() + 1
                m = max(w, m)
        return m


class FullInverseLaplacian(InverseLaplacian):
    def init_solver(self, L):
        self.IL = np.zeros(L.shape, dtype=self.dtype)
        self.IL[1:, 1:] = np.linalg.inv(self.L1.todense())

    def solve(self, rhs):
        s = np.zeros(rhs.shape, dtype=self.dtype)
        s = self.IL @ rhs
        return s

    def solve_inverse(self, r):
        return self.IL[r, 1:]


class SuperLUInverseLaplacian(InverseLaplacian):
    def init_solver(self, L):
        import scipy as sp

        self.lusolve = sp.sparse.linalg.factorized(self.L1.tocsc())

    def solve_inverse(self, r):
        rhs = np.zeros(self.n, dtype=self.dtype)
        rhs[r] = 1
        return self.lusolve(rhs[1:])

    def solve(self, rhs):
        s = np.zeros(rhs.shape, dtype=self.dtype)
        s[1:] = self.lusolve(rhs[1:])
        return s


class CGInverseLaplacian(InverseLaplacian):
    def init_solver(self, L):
        global sp
        import scipy as sp

        ilu = sp.sparse.linalg.spilu(self.L1.tocsc())
        n = self.n - 1
        self.M = sp.sparse.linalg.LinearOperator(shape=(n, n), matvec=ilu.solve)

    def solve(self, rhs):
        s = np.zeros(rhs.shape, dtype=self.dtype)
        s[1:] = sp.sparse.linalg.cg(self.L1, rhs[1:], M=self.M, atol=0)[0]
        return s

    def solve_inverse(self, r):
        rhs = np.zeros(self.n, self.dtype)
        rhs[r] = 1
        return sp.sparse.linalg.cg(self.L1, rhs[1:], M=self.M, atol=0)[0]
