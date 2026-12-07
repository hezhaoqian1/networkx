"""
Stoer-Wagner minimum cut algorithm.
"""

import decimal
import math
from contextlib import nullcontext
from decimal import Decimal
from fractions import Fraction
from itertools import islice

import networkx as nx

from ...utils import BinaryHeap, arbitrary_element, not_implemented_for

__all__ = ["stoer_wagner"]

_EXACT_FLOAT_INT_LIMIT = 1 << 53
_MAX_EXACT_DEC_EXP = 1000
_MAX_SAFE_FLOAT_EXP_SPAN = 40


def _has_float_span_loss(total, min_pos, m):
    if min_pos >= math.inf or total <= 0.0:
        return False
    if total + min_pos == total:
        return True
    sum_exp = math.frexp(total)[1]
    if sum_exp < -1020:
        return False
    min_exp = math.frexp(min_pos)[1]
    max_span = min(_MAX_SAFE_FLOAT_EXP_SPAN, max(0, 53 - max(1, m.bit_length())))
    return sum_exp - min_exp >= max_span


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@nx._dispatchable(edge_attrs="weight")
def stoer_wagner(G, weight="weight", heap=BinaryHeap):
    r"""Returns the weighted minimum edge cut using the Stoer-Wagner algorithm.

    Determine the minimum edge cut of a connected graph using the
    Stoer-Wagner algorithm. In weighted cases, all weights must be
    nonnegative.

    The running time of the algorithm depends on the type of heaps used:

    ============== =============================================
    Type of heap   Running time
    ============== =============================================
    Binary heap    $O(n (m + n) \log n)$
    Fibonacci heap $O(nm + n^2 \log n)$
    Pairing heap   $O(2^{2 \sqrt{\log \log n}} nm + n^2 \log n)$
    ============== =============================================

    Parameters
    ----------
    G : NetworkX graph
        Edges of the graph are expected to have an attribute named by the
        weight parameter below. If this attribute is not present, the edge is
        considered to have unit weight.

    weight : string
        Name of the weight attribute of the edges. If the attribute is not
        present, unit weight is assumed. Default value: 'weight'.

    heap : class
        Type of heap to be used in the algorithm. It should be a subclass of
        ``MinHeap`` or implement a compatible interface.

        If a stock heap implementation is to be used, ``BinaryHeap`` is
        recommended over ``PairingHeap`` for Python implementations without
        optimized attribute accesses (e.g., CPython) despite a slower
        asymptotic running time. For Python implementations with optimized
        attribute accesses (e.g., PyPy), ``PairingHeap`` provides better
        performance. Default value: ``BinaryHeap``.

    Returns
    -------
    cut_value : integer or float
        The sum of weights of edges in a minimum cut.

    partition : pair of node lists
        A partitioning of the nodes that defines a minimum cut.

    Raises
    ------
    NetworkXNotImplemented
        If the graph is directed or a multigraph.

    NetworkXError
        If the graph has less than two nodes, is not connected or has a
        negative-weighted edge.

    Examples
    --------
    >>> G = nx.Graph()
    >>> G.add_edge("x", "a", weight=3)
    >>> G.add_edge("x", "b", weight=1)
    >>> G.add_edge("a", "c", weight=3)
    >>> G.add_edge("b", "c", weight=5)
    >>> G.add_edge("b", "d", weight=4)
    >>> G.add_edge("d", "e", weight=2)
    >>> G.add_edge("c", "y", weight=2)
    >>> G.add_edge("e", "y", weight=3)
    >>> cut_value, partition = nx.stoer_wagner(G)
    >>> cut_value
    4
    """
    n = len(G)
    if n < 2:
        raise nx.NetworkXError("graph has less than two nodes.")
    if not nx.is_connected(G):
        raise nx.NetworkXError("graph is not connected.")

    # Make a copy of the graph for internal use.
    edges = []
    has_float = False
    has_large_int = False
    has_fraction = False
    has_decimal = False
    has_inf_float = False
    has_inf_decimal = False
    int_sum = 0
    float_sum = 0.0
    min_pos_float = math.inf
    dec_max_adj = None
    dec_min_exp = None
    dec_max_abs_exp = 0
    for u, v, e in G.edges(data=True):
        if u == v:
            continue
        w = 1 if weight is None else e.get(weight, 1)
        if callable(getattr(w, "item", None)):
            w = w.item()
        if getattr(getattr(w, "dtype", None), "kind", None) == "f":
            w = float(w)
        if w is None:
            raise nx.NetworkXError("graph has an edge with weight None.")
        if isinstance(w, bool):
            w = int(w)
        is_nan = getattr(w, "is_nan", None)
        if is_nan() if callable(is_nan) else w != w:
            raise nx.NetworkXError("graph has a NaN-weighted edge.")
        if w < 0:
            raise nx.NetworkXError("graph has a negative-weighted edge.")
        t_w = type(w)
        if t_w is int:
            int_sum += w
            if w >= _EXACT_FLOAT_INT_LIMIT:
                has_large_int = True
        elif t_w is float:
            if math.isinf(w):
                has_inf_float = True
            else:
                has_float = True
                float_sum += w
                if 0.0 < w < min_pos_float:
                    min_pos_float = w
        elif isinstance(w, Decimal):
            if w.is_infinite():
                has_inf_decimal = True
            else:
                has_decimal = True
                if w:
                    adj = w.adjusted()
                    exp = w.as_tuple().exponent
                    if isinstance(exp, int):
                        if dec_max_adj is None or adj > dec_max_adj:
                            dec_max_adj = adj
                        if dec_min_exp is None or exp < dec_min_exp:
                            dec_min_exp = exp
                        abs_exp = max(abs(exp), abs(adj))
                        if abs_exp > dec_max_abs_exp:
                            dec_max_abs_exp = abs_exp
        elif isinstance(w, Fraction):
            has_fraction = True
        elif isinstance(w, float):
            w = float(w)
            if math.isinf(w):
                has_inf_float = True
            else:
                has_float = True
                float_sum += w
                if 0.0 < w < min_pos_float:
                    min_pos_float = w
        edges.append((u, v, {"weight": w}))

    m = len(edges)
    if int_sum >= _EXACT_FLOAT_INT_LIMIT:
        has_large_int = True

    has_float_int_loss = False
    if has_float and int_sum > 0:
        if has_large_int or not math.isfinite(float_sum):
            has_float_int_loss = True
        else:
            combined = float_sum + float(int_sum)
            has_float_int_loss = (
                not math.isfinite(combined)
                or combined >= _EXACT_FLOAT_INT_LIMIT
                or _has_float_span_loss(combined, min_pos_float, m)
            )

    has_float_loss = has_float and (
        not math.isfinite(float_sum)
        or has_float_int_loss
        or has_fraction
        or _has_float_span_loss(float_sum, min_pos_float, m)
    )

    has_any_decimal = has_decimal or has_inf_decimal
    has_any_float = has_float or has_inf_float
    dec_needed_prec = 0
    dec_needs_exact = False
    if has_any_decimal:
        dec_ctx = decimal.getcontext()
        if int_sum > 0:
            int_adj = (int_sum.bit_length() * 30103) // 100000 + 1
            if dec_max_adj is None or int_adj > dec_max_adj:
                dec_max_adj = int_adj
            if dec_min_exp is None or 0 < dec_min_exp:
                dec_min_exp = 0
            if int_adj > dec_max_abs_exp:
                dec_max_abs_exp = int_adj
        if has_float or has_fraction:
            frac_extra = max(28, dec_ctx.prec)
            for _, _, d in edges:
                w = d["weight"]
                if isinstance(w, float) and math.isfinite(w) and w != 0.0:
                    dw = Decimal.from_float(w)
                    adj = dw.adjusted()
                    exp = dw.as_tuple().exponent
                    if isinstance(exp, int):
                        if dec_max_adj is None or adj > dec_max_adj:
                            dec_max_adj = adj
                        if dec_min_exp is None or exp < dec_min_exp:
                            dec_min_exp = exp
                elif isinstance(w, Fraction) and w != 0:
                    num_adj = (abs(w.numerator).bit_length() * 30103) // 100000 + 1
                    den_adj = (w.denominator.bit_length() * 30103) // 100000 + 1
                    frac_min_exp = -den_adj - frac_extra
                    if dec_max_adj is None or num_adj > dec_max_adj:
                        dec_max_adj = num_adj
                    if dec_min_exp is None or frac_min_exp < dec_min_exp:
                        dec_min_exp = frac_min_exp
        if dec_max_adj is not None and dec_min_exp is not None:
            extra_digits = len(str(m)) + 2
            dec_needed_prec = (dec_max_adj - dec_min_exp) + extra_digits
            dec_needs_exact = (
                dec_needed_prec > dec_ctx.prec
                or dec_max_adj + extra_digits > dec_ctx.Emax
                or dec_min_exp < dec_ctx.Emin
            )

    has_inf = has_inf_float or has_inf_decimal
    use_exact = (
        (has_float_loss and not has_any_decimal)
        or (has_inf_float and (has_large_int or has_fraction) and not has_any_decimal)
        or (
            dec_needs_exact
            and not has_any_float
            and dec_max_abs_exp <= _MAX_EXACT_DEC_EXP
        )
        or (has_any_decimal and has_fraction and dec_max_abs_exp <= _MAX_EXACT_DEC_EXP)
    )
    convert_to_decimal = (
        has_any_decimal and not use_exact and (has_any_float or has_fraction)
    )
    use_dec_localctx = dec_needs_exact and not use_exact

    big_m = None
    if use_exact:
        exact_finite_sum = Fraction(0)
        exact_edges = []
        for u, v, d in edges:
            w = d["weight"]
            if (
                w.is_infinite()
                if isinstance(w, Decimal)
                else isinstance(w, float) and math.isinf(w)
            ):
                exact_edges.append((u, v, None))
            else:
                fw = Fraction(w)
                exact_finite_sum += fw
                exact_edges.append((u, v, fw))
        if has_inf:
            big_m = exact_finite_sum + 1
        edges = [
            (u, v, {"weight": big_m if fw is None else fw}) for u, v, fw in exact_edges
        ]

    cut_value = float("inf")
    best_phase = None
    contractions = []  # contracted node pairs

    # Repeatedly pick a pair of nodes to contract until only one node is left.
    ctx_mgr = decimal.localcontext() if use_dec_localctx else nullcontext()
    with ctx_mgr as ctx:
        if ctx is not None:
            ctx.prec = min(decimal.MAX_PREC, max(ctx.prec, dec_needed_prec))
            if dec_max_adj is not None and dec_min_exp is not None:
                ctx.Emax = min(
                    decimal.MAX_EMAX, max(ctx.Emax, dec_max_adj + len(str(m)) + 4)
                )
                ctx.Emin = max(decimal.MIN_EMIN, min(ctx.Emin, dec_min_exp - 4))
        if convert_to_decimal:
            edges = [
                (
                    u,
                    v,
                    {
                        "weight": (
                            Decimal.from_float(w)
                            if isinstance(w, float)
                            else (
                                Decimal(w.numerator) / Decimal(w.denominator)
                                if isinstance(w, Fraction)
                                else w
                            )
                        )
                    },
                )
                for u, v, d in edges
                for w in (d["weight"],)
            ]
        G = nx.Graph(edges)
        G.__networkx_cache__ = None  # Disable caching
        nodes = set(G)
        for i in range(n - 1):
            # Pick an arbitrary node u and create a set A = {u}.
            u = arbitrary_element(G)
            A = {u}
            # Repeatedly pick the node "most tightly connected" to A and add it to
            # A. The tightness of connectivity of a node not in A is defined by the
            # of edges connecting it to nodes in A.
            h = heap()  # min-heap emulating a max-heap
            for v, e in G[u].items():
                h.insert(v, -e["weight"])
            # Repeat until all but one node has been added to A.
            for j in range(n - i - 2):
                u = h.pop()[0]
                A.add(u)
                for v, e in G[u].items():
                    if v not in A:
                        h.insert(v, h.get(v, 0) - e["weight"])
            # A and the remaining node v define a "cut of the phase". There is a
            # minimum cut of the original graph that is also a cut of the phase.
            # Due to contractions in earlier phases, v may in fact represent
            # multiple nodes in the original graph.
            v, w = h.min()
            w = -w
            if best_phase is None or w < cut_value:
                cut_value = w
                best_phase = i
            # Contract v and the last node added to A.
            contractions.append((u, v))
            for w, e in G[v].items():
                if w != u:
                    if w not in G[u]:
                        G.add_edge(u, w, weight=e["weight"])
                    else:
                        G[u][w]["weight"] += e["weight"]
            G.remove_node(v)

    if use_exact:
        if big_m is not None and cut_value >= big_m:
            cut_value = (
                Decimal("Infinity")
                if has_inf_decimal and not has_inf_float and not has_float
                else float("inf")
            )
        elif has_decimal and not has_float and not has_fraction:
            with decimal.localcontext() as ctx:
                ctx.prec = min(decimal.MAX_PREC, max(ctx.prec, dec_needed_prec))
                if dec_max_adj is not None and dec_min_exp is not None:
                    ctx.Emax = min(
                        decimal.MAX_EMAX, max(ctx.Emax, dec_max_adj + len(str(m)) + 4)
                    )
                    ctx.Emin = max(decimal.MIN_EMIN, min(ctx.Emin, dec_min_exp - 4))
                cut_value = Decimal(cut_value.numerator) / Decimal(
                    cut_value.denominator
                )
        elif has_fraction:
            pass
        elif has_float:
            try:
                f_val = float(cut_value)
            except OverflowError:
                cut_value = (
                    cut_value.numerator if cut_value.denominator == 1 else cut_value
                )
            else:
                if (
                    has_large_int
                    and cut_value >= _EXACT_FLOAT_INT_LIMIT
                    and Fraction(f_val) != cut_value
                ):
                    cut_value = (
                        cut_value.numerator if cut_value.denominator == 1 else cut_value
                    )
                else:
                    cut_value = f_val
        else:
            cut_value = cut_value.numerator

    # Recover the optimal partitioning from the contractions.
    G = nx.Graph(islice(contractions, best_phase))
    v = contractions[best_phase][1]
    G.add_node(v)
    reachable = set(nx.single_source_shortest_path_length(G, v))
    partition = (list(reachable), list(nodes - reachable))

    return cut_value, partition
