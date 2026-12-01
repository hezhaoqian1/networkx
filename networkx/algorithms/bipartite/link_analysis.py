import heapq
import itertools
import math
from decimal import MAX_EMAX, MIN_EMIN, ROUND_FLOOR, Context, Decimal, localcontext
from fractions import Fraction
from numbers import Integral

import networkx as nx

__all__ = ["birank"]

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


def _weight_to_frexp(val):
    """Return ``(mantissa, exp2)`` for finite numeric ``val``."""
    t = type(val)
    if t is float:
        if not math.isfinite(val):
            raise ValueError("non-finite weight")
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
            raise ValueError("non-finite weight")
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
            raise ValueError("non-finite weight") from err
        if p == 0:
            return 0.0, 0
        shift = p.bit_length() - q.bit_length()
        ratio = p / (q << shift) if shift >= 0 else (p << -shift) / q
        m, dm = math.frexp(ratio)
        return m, shift + dm
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError("non-finite weight")
    return math.frexp(fv)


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


def _normalized_biadjacency(G, bottom, top, weight):
    """Build degree-normalized biadjacency matrix ``S = D_u^{-1/2} W D_p^{-1/2}``
    without intermediate overflow/underflow on extreme float or exact weights."""
    import numpy as np
    import scipy as sp

    bottom_count = len(bottom)
    top_count = len(top)

    if weight is None:
        W = nx.bipartite.biadjacency_matrix(G, bottom, top, weight=None, dtype=float)
        p_degrees = W.sum(axis=0, dtype=float)
        p_degrees[p_degrees == 0] = 1.0
        D_p = sp.sparse.dia_array(
            ([1.0 / np.sqrt(p_degrees)], [0]),
            shape=(top_count, top_count),
            dtype=float,
        )
        u_degrees = W.sum(axis=1, dtype=float)
        u_degrees[u_degrees == 0] = 1.0
        D_u = sp.sparse.dia_array(
            ([1.0 / np.sqrt(u_degrees)], [0]),
            shape=(bottom_count, bottom_count),
            dtype=float,
        )
        return D_u.tocsr() @ W @ D_p.tocsr()

    if G.number_of_edges() == 0:
        return sp.sparse.csr_array((bottom_count, top_count), dtype=float)

    row_index = dict(zip(bottom, itertools.count()))
    col_index = dict(zip(top, itertools.count()))
    is_multigraph = G.is_multigraph()
    hi_limit = 1e140 if is_multigraph else 1e150

    fast_ok = True
    raw_entries = []
    for u, v, d in G.edges(bottom, data=True):
        if u in row_index and v in col_index:
            r = row_index[u]
            c = col_index[v]
            w = d.get(weight, 1)
            raw_entries.append((r, c, w))
            if fast_ok:
                tw = type(w)
                if tw is float:
                    if not (
                        math.isfinite(w)
                        and 0.0 <= w <= hi_limit
                        and (w == 0.0 or w >= 1e-150)
                    ):
                        fast_ok = False
                elif tw is int or tw is bool:
                    if not (0 <= w <= hi_limit):
                        fast_ok = False
                else:
                    fast_ok = False

    if not raw_entries:
        return sp.sparse.csr_array((bottom_count, top_count), dtype=float)

    if fast_ok:
        rows, cols, data = zip(*raw_entries)
        W = sp.sparse.coo_array(
            (data, (rows, cols)), shape=(bottom_count, top_count), dtype=float
        ).tocsr()
        p_degrees = W.sum(axis=0, dtype=float)
        p_degrees[p_degrees == 0] = 1.0
        D_p = sp.sparse.dia_array(
            ([1.0 / np.sqrt(p_degrees)], [0]),
            shape=(top_count, top_count),
            dtype=float,
        )
        u_degrees = W.sum(axis=1, dtype=float)
        u_degrees[u_degrees == 0] = 1.0
        D_u = sp.sparse.dia_array(
            ([1.0 / np.sqrt(u_degrees)], [0]),
            shape=(bottom_count, bottom_count),
            dtype=float,
        )
        return D_u.tocsr() @ W @ D_p.tocsr()

    entries = []
    if is_multigraph:
        grouped = {}
        for r, c, w in raw_entries:
            try:
                m, e = _weight_to_frexp(w)
            except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
                raise nx.NetworkXAlgorithmError(
                    "Edge weights must be finite and non-negative."
                ) from err
            if m != 0.0:
                grouped.setdefault((r, c), []).append((m, e, w))
        for (r, c), items in grouped.items():
            has_neg = any(m < 0.0 for m, _, _ in items)
            has_pos = any(m > 0.0 for m, _, _ in items)
            if has_neg and has_pos:
                m_ij, e_ij = _sum_exact_to_frexp(
                    [_to_exact_value(w) for _, _, w in items]
                )
            else:
                e_max = max(e for _, e, _ in items)
                total_m = math.fsum(math.ldexp(m, e - e_max) for m, e, _ in items)
                if total_m == 0.0:
                    m_ij, e_ij = 0.0, 0
                else:
                    m_ij, dm = math.frexp(total_m)
                    e_ij = e_max + dm
            if m_ij < 0.0:
                raise nx.NetworkXAlgorithmError(
                    "Edge weights must be finite and non-negative."
                )
            if m_ij > 0.0:
                entries.append((r, c, m_ij, e_ij))
    else:
        for r, c, w in raw_entries:
            try:
                m, e = _weight_to_frexp(w)
            except (TypeError, ValueError, OverflowError, ArithmeticError) as err:
                raise nx.NetworkXAlgorithmError(
                    "Edge weights must be finite and non-negative."
                ) from err
            if m < 0.0:
                raise nx.NetworkXAlgorithmError(
                    "Edge weights must be finite and non-negative."
                )
            if m > 0.0:
                entries.append((r, c, m, e))

    if not entries:
        return sp.sparse.csr_array((bottom_count, top_count), dtype=float)

    row_max_e = [None] * bottom_count
    col_max_e = [None] * top_count
    for r, c, _, e in entries:
        re = row_max_e[r]
        if re is None or e > re:
            row_max_e[r] = e
        ce = col_max_e[c]
        if ce is None or e > ce:
            col_max_e[c] = e

    # Choose even per-row (2*k_i) and per-col (2*l_j) binary exponents so that
    # e_ij <= 2*k_i and e_ij <= 2*l_j, guaranteeing e_ij - (k_i + l_j) <= 0.
    k_row = [0 if e is None else (e + 1) // 2 for e in row_max_e]
    l_col = [0 if e is None else (e + 1) // 2 for e in col_max_e]

    u_deg = [0.0] * bottom_count
    p_deg = [0.0] * top_count
    for r, c, m, e in entries:
        u_deg[r] += math.ldexp(m, e - 2 * k_row[r])
        p_deg[c] += math.ldexp(m, e - 2 * l_col[c])

    u_inv_sqrt = [0.0 if d == 0.0 else 1.0 / math.sqrt(d) for d in u_deg]
    p_inv_sqrt = [0.0 if d == 0.0 else 1.0 / math.sqrt(d) for d in p_deg]

    s_rows = []
    s_cols = []
    s_data = []
    for r, c, m, e in entries:
        s_rows.append(r)
        s_cols.append(c)
        s_data.append(
            math.ldexp(m, e - k_row[r] - l_col[c]) * u_inv_sqrt[r] * p_inv_sqrt[c]
        )

    return sp.sparse.coo_array(
        (s_data, (s_rows, s_cols)), shape=(bottom_count, top_count), dtype=float
    ).tocsr()


@nx._dispatchable(edge_attrs="weight")
def birank(
    G,
    nodes,
    *,
    alpha=None,
    beta=None,
    top_personalization=None,
    bottom_personalization=None,
    max_iter=100,
    tol=1.0e-6,
    weight="weight",
):
    r"""Compute the BiRank score for nodes in a bipartite network.

    Given the bipartite sets $U$ and $P$, the BiRank algorithm seeks to satisfy
    the following recursive relationships between the scores of nodes $j \in P$
    and $i \in U$:

    .. math::

        p_j = \alpha \sum_{i \in U} \frac{w_{ij}}{\sqrt{d_i}\sqrt{d_j}} u_i
        + (1 - \alpha) p_j^0

        u_i = \beta \sum_{j \in P} \frac{w_{ij}}{\sqrt{d_i}\sqrt{d_j}} p_j
        + (1 - \beta) u_i^0

    where

    * $p_j$ and $u_i$ are the BiRank scores of nodes $j \in P$ and $i \in U$.
    * $w_{ij}$ is the weight of the edge between nodes $i \in U$ and $j \in P$
      (With a value of 0 if no edge exists).
    * $d_i$ and $d_j$ are the weighted degrees of nodes $i \in U$ and $j \in P$,
      respectively.
    * $p_j^0$ and $u_i^0$ are personalization values that can encode a priori
      weights for the nodes $j \in P$ and $i \in U$, respectively. Akin to the
      personalization vector used by PageRank.
    * $\alpha$ and $\beta$ are damping hyperparameters applying to nodes in $P$
      and $U$ respectively. They can take values in the interval $[0, 1]$, and
      are analogous to those used by PageRank.

    Below are two use cases for this algorithm.

    1. Personalized Recommendation System
        Given a bipartite graph representing users and items, BiRank can be used
        as a collaborative filtering algorithm to recommend items to users.
        Previous ratings are encoded as edge weights, and the specific ratings
        of an individual user on a set of items is used as the personalization
        vector over items. See the example below for an implementation of this
        on a toy dataset provided in [1]_.

    2. Popularity Prediction
        Given a bipartite graph representing user interactions with items, e.g.
        commits to a GitHub repository, BiRank can be used to predict the
        popularity of a given item. Edge weights should encode the strength of
        the interaction signal. This could be a raw count, or weighted by a time
        decay function like that specified in Eq. (15) of [1]_. The
        personalization vectors can be used to encode existing popularity
        signals, for example, the monthly download count of a repository's
        package.

    Parameters
    ----------
    G : graph
        A bipartite network

    nodes : iterable of nodes
        Container with all nodes belonging to the first bipartite node set
        ('top'). The nodes in this set use the hyperparameter `alpha`, and the
        personalization dictionary `top_personalization`. The nodes in the second
        bipartite node set ('bottom') are automatically determined by taking the
        complement of 'top' with respect to the graph `G`.

    alpha : float, optional (default=0.80 if top_personalization not empty, else 1)
        Damping factor for the 'top' nodes. Must be in the interval $[0, 1]$.
        Larger alpha and beta generally reduce the effect of the personalizations
        and increase the number of iterations before convergence. Choice of value
        is largely dependent on use case, and experimentation is recommended.

    beta : float, optional (default=0.80 if bottom_personalization not empty, else 1)
        Damping factor for the 'bottom' nodes. Must be in the interval $[0, 1]$.
        Larger alpha and beta generally reduce the effect of the personalizations
        and increase the number of iterations before convergence. Choice of value
        is largely dependent on use case, and experimentation is recommended.

    top_personalization : dict, optional (default=None)
        Dictionary keyed by nodes in 'top' to that node's personalization value.
        Unspecified nodes in 'top' will be assigned a personalization value of 0.
        Personalization values are used to encode a priori weights for a given node,
        and should be non-negative.

    bottom_personalization : dict, optional (default=None)
        Dictionary keyed by nodes in 'bottom' to that node's personalization value.
        Unspecified nodes in 'bottom' will be assigned a personalization value of 0.
        Personalization values are used to encode a priori weights for a given node,
        and should be non-negative.

    max_iter : int, optional (default=100)
        Maximum number of iterations in power method eigenvalue solver.

    tol : float, optional (default=1.0e-6)
        Error tolerance used to check convergence in power method solver. The
        iteration will stop after a tolerance of both ``len(top) * tol`` and
        ``len(bottom) * tol`` is reached for nodes in 'top' and 'bottom'
        respectively.

    weight : string or None, optional (default='weight')
        Edge data key to use as weight.

    Returns
    -------
    birank : dictionary
        Dictionary keyed by node to that node's BiRank score.

    Raises
    ------
    NetworkXAlgorithmError
        If the parameters `alpha` or `beta` are not in the interval [0, 1],
        if either of the bipartite sets are empty, or if negative values are
        provided in the personalization dictionaries.

    PowerIterationFailedConvergence
        If the algorithm fails to converge to the specified tolerance
        within the specified number of iterations of the power iteration
        method.

    Examples
    --------
    Construct a bipartite graph with user-item ratings and use BiRank to
    recommend items to a user (user 1). The example below uses the `rating`
    edge attribute as the weight of the edges. The `top_personalization` vector
    is used to encode the user's previous ratings on items.

    Creation of graph, bipartite sets for the example.

    >>> elist = [
    ...     ("u1", "p1", 5),
    ...     ("u2", "p1", 5),
    ...     ("u2", "p2", 4),
    ...     ("u3", "p1", 3),
    ...     ("u3", "p3", 2),
    ... ]
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from(elist, weight="rating")
    >>> product_nodes = ("p1", "p2", "p3")
    >>> user = "u1"

    First, we create a personalization vector for the user based on on their
    ratings of past items. In this case they have only rated one item (p1, with
    a rating of 5) in the past.

    >>> user_personalization = {
    ...     product: rating
    ...     for _, product, rating in G.edges(nbunch=user, data="rating")
    ... }
    >>> user_personalization
    {'p1': 5}

    Calculate the BiRank score of all nodes in the graph, filter for the items
    that the user has not rated yet, and sort the results by score.

    >>> user_birank_results = nx.bipartite.birank(
    ...     G, product_nodes, top_personalization=user_personalization, weight="rating"
    ... )
    >>> user_birank_results = filter(
    ...     lambda item: item[0][0] == "p" and user not in G.neighbors(item[0]),
    ...     user_birank_results.items(),
    ... )
    >>> user_birank_results = sorted(
    ...     user_birank_results, key=lambda item: item[1], reverse=True
    ... )
    >>> user_recommendations = {
    ...     product: round(score, 5) for product, score in user_birank_results
    ... }
    >>> user_recommendations
    {'p2': 1.44818, 'p3': 1.04811}

    We find that user 1 should be recommended item p2 over item p3. This is due
    to the fact that user 2 rated also rated p1 highly, while user 3 did not.
    Thus user 2's tastes are inferred to be similar to user 1's, and carry more
    weight in the recommendation.

    See Also
    --------
    :func:`~networkx.algorithms.link_analysis.pagerank_alg.pagerank`
    :func:`~networkx.algorithms.link_analysis.hits_alg.hits`
    :func:`~networkx.algorithms.bipartite.centrality.betweenness_centrality`
    :func:`~networkx.algorithms.bipartite.basic.sets`
    :func:`~networkx.algorithms.bipartite.basic.is_bipartite`

    Notes
    -----
    The `nodes` input parameter must contain all nodes in one bipartite
    node set, but the dictionary returned contains all nodes from both
    bipartite node sets. See :mod:`bipartite documentation
    <networkx.algorithms.bipartite>` for further details on how
    bipartite graphs are handled in NetworkX.

    In the case a personalization dictionary is not provided for top (bottom)
    `alpha` (`beta`) will default to 1. This is because a damping factor
    without a non-zero entry in the personalization vector will lead to the
    algorithm converging to the zero vector.

    References
    ----------
    .. [1] Xiangnan He, Ming Gao, Min-Yen Kan, and Dingxian Wang. 2017.
       BiRank: Towards Ranking on Bipartite Graphs. IEEE Trans. on Knowl.
       and Data Eng. 29, 1 (January 2017), 57–71.
       https://arxiv.org/pdf/1708.04396

    """
    import numpy as np

    # Initialize the sets of top and bottom nodes
    top_set = set(nodes)
    top = list(top_set)
    bottom = list(set(G) - top_set)
    top_count = len(top)
    bottom_count = len(bottom)

    if top_count == 0 or bottom_count == 0:
        raise nx.NetworkXAlgorithmError(
            "The BiRank algorithm requires a bipartite graph with at least one"
            "node in each set."
        )

    # Clean the personalization dictionaries
    top_personalization = _clean_personalization_dict(top_personalization)
    bottom_personalization = _clean_personalization_dict(bottom_personalization)

    # Set default values for alpha and beta if not provided
    if alpha is None:
        alpha = 0.8 if top_personalization else 1
    if beta is None:
        beta = 0.8 if bottom_personalization else 1

    if not (0 <= alpha <= 1):
        raise nx.NetworkXAlgorithmError("alpha must be in the interval [0, 1]")
    if not (0 <= beta <= 1):
        raise nx.NetworkXAlgorithmError("beta must be in the interval [0, 1]")

    # Initialize query vectors
    p0 = np.array([top_personalization.get(n, 0) for n in top], dtype=float)
    u0 = np.array([bottom_personalization.get(n, 0) for n in bottom], dtype=float)

    # Construct degree normalized biadjacency matrix `S` and its transpose
    S = _normalized_biadjacency(G, bottom, top, weight)
    S_T = S.T

    # Initialize birank vectors for iteration
    p = np.ones(top_count, dtype=float) / top_count
    u = beta * (S @ p) + (1 - beta) * u0

    # Iterate until convergence
    for _ in range(max_iter):
        p_last = p
        u_last = u
        p = alpha * (S_T @ u) + (1 - alpha) * p0
        u = beta * (S @ p) + (1 - beta) * u0

        # Continue iterating if the error (absolute if less than 1, relative otherwise)
        # is above the tolerance threshold for either p or u
        err_u = np.absolute((u_last - u) / np.maximum(1.0, u_last)).sum()
        if not (err_u < len(u) * tol):
            continue
        err_p = np.absolute((p_last - p) / np.maximum(1.0, p_last)).sum()
        if not (err_p < len(p) * tol):
            continue

        # Handle edge case where if both alpha and beta are 1, scale is
        # indeterminate, so normalization is required to return consistent results
        if alpha == 1 and beta == 1:
            p_norm = np.linalg.norm(p, 1)
            if p_norm > 0:
                p = p / p_norm
            u_norm = np.linalg.norm(u, 1)
            if u_norm > 0:
                u = u / u_norm

        # If both error thresholds pass, return a single dictionary mapping
        # nodes to their scores
        return dict(
            zip(itertools.chain(top, bottom), map(float, itertools.chain(p, u)))
        )

    # If we reach this point, we have not converged
    raise nx.PowerIterationFailedConvergence(max_iter)


def _clean_personalization_dict(personalization):
    """Filter out zero values from the personalization dictionary,
    handle case where None is passed, ensure values are finite and non-negative."""
    if personalization is None:
        return {}
    for value in personalization.values():
        try:
            if isinstance(value, Decimal):
                valid = value.is_finite() and math.isfinite(float(value)) and value >= 0
            else:
                valid = math.isfinite(value) and value >= 0
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise nx.NetworkXAlgorithmError(
                "Personalization values must be finite and non-negative."
            )
    return {node: value for node, value in personalization.items() if value != 0}
