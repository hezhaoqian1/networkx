# Helpers for current-flow betweenness and current-flow closeness
# Lazy computations for inverse Laplacian and flow-matrix rows.
import math

import networkx as nx


def _edge_weight(ed, weight, is_multigraph):
    if is_multigraph:
        if weight is None:
            return float(len(ed))
        return sum(float(d.get(weight, 1.0)) for d in ed.values())
    return 1.0 if weight is None else float(ed.get(weight, 1.0))


def _validated_edge_weight(ed, weight, is_multigraph):
    if is_multigraph:
        total = 0.0
        for d in ed.values():
            try:
                w = float(d.get(weight, 1.0))
            except (TypeError, ValueError, OverflowError) as err:
                raise nx.NetworkXError("Edge weights must be finite numbers.") from err
            if not math.isfinite(w):
                raise nx.NetworkXError("Edge weights must be finite numbers.")
            total += w
        if not math.isfinite(total):
            raise nx.NetworkXError("Edge weights must be finite numbers.")
        return total
    try:
        w = float(ed.get(weight, 1.0))
    except (TypeError, ValueError, OverflowError) as err:
        raise nx.NetworkXError("Edge weights must be finite numbers.") from err
    if not math.isfinite(w):
        raise nx.NetworkXError("Edge weights must be finite numbers.")
    return w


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
            w = _validated_edge_weight(ed, weight, is_multigraph)
            if w < 0:
                has_negative = True
            if w != 0:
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
    L = _laplacian_matrix(G, nodelist=range(n), weight=weight)
    L = L.astype(dtype)
    C = solvername[solver](L, dtype=dtype)  # initialize solver
    w = C.w  # w is the Laplacian matrix width
    # row-by-row flow matrix
    is_multigraph = G.is_multigraph()
    for u, v in sorted((u, v) for u, nbrs in G.adj.items() for v in nbrs if u < v):
        B = np.zeros(w, dtype=dtype)
        c = _edge_weight(G.adj[u][v], weight, is_multigraph)
        B[u % w] = c
        B[v % w] = -c
        # get only the rows needed in the inverse laplacian
        # and multiply to get the flow matrix row
        row = B @ C.get_rows(u, v)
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
