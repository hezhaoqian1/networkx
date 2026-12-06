"""Percolation centrality measures."""

import math
from decimal import ROUND_FLOOR, Context, Decimal, localcontext
from fractions import Fraction
from numbers import Integral

import networkx as nx
from networkx.algorithms.centrality.betweenness import _SIGMA_FLOAT_LIMIT
from networkx.algorithms.centrality.betweenness import (
    _single_source_dijkstra_path_basic as dijkstra,
)
from networkx.algorithms.centrality.betweenness import (
    _single_source_shortest_path_basic as shortest_path,
)

__all__ = ["percolation_centrality"]


def _state_to_frexp(val):
    """Return ``(mantissa, exp2)`` for finite numeric ``val``, or ``(nonfinite, None)``."""
    t = type(val)
    if t is float:
        if not math.isfinite(val):
            return val, None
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
            if val.is_nan():
                return float("nan"), None
            return float("-inf") if val.is_signed() else float("inf"), None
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
        except (OverflowError, ValueError):
            fv = float(val)
            if not math.isfinite(fv):
                return fv, None
            return math.frexp(fv)
        if p == 0:
            return 0.0, 0
        shift = p.bit_length() - q.bit_length()
        ratio = p / (q << shift) if shift >= 0 else (p << -shift) / q
        m, dm = math.frexp(ratio)
        return m, shift + dm
    fv = float(val)
    if not math.isfinite(fv):
        return fv, None
    return math.frexp(fv)


def _normalize_states(G, raw_states):
    """Convert and scale percolation states without premature float overflow/underflow."""
    parsed = {u: _state_to_frexp(raw_states[u]) for u in G}
    if not parsed:
        return {}
    if any(e is None for _, e in parsed.values()):
        out = {}
        for u, (m, e) in parsed.items():
            if e is None:
                out[u] = m
            else:
                try:
                    out[u] = math.ldexp(m, e)
                except OverflowError:
                    out[u] = math.copysign(float("inf"), m)
        return out
    nonzero_exps = [e for m, e in parsed.values() if m != 0.0 and e is not None]
    if not nonzero_exps:
        return dict.fromkeys(parsed, 0.0)
    max_exp = max(nonzero_exps)
    shift = -max_exp if (max_exp > 500 or max_exp < -500) else 0
    return {
        u: (0.0 if m == 0.0 or e is None else math.ldexp(m, e + shift))
        for u, (m, e) in parsed.items()
    }


@nx._dispatchable(node_attrs="attribute", edge_attrs="weight")
def percolation_centrality(G, attribute="percolation", states=None, weight=None):
    r"""Compute the percolation centrality for nodes.

    Percolation centrality of a node $v$, at a given time, is defined
    as the proportion of ‘percolated paths’ that go through that node.

    This measure quantifies relative impact of nodes based on their
    topological connectivity, as well as their percolation states.

    Percolation states of nodes are used to depict network percolation
    scenarios (such as during infection transmission in a social network
    of individuals, spreading of computer viruses on computer networks, or
    transmission of disease over a network of towns) over time. In this
    measure usually the percolation state is expressed as a decimal
    between 0.0 and 1.0.

    When all nodes are in the same percolated state this measure is
    equivalent to betweenness centrality.

    Parameters
    ----------
    G : graph
      A NetworkX graph.

    attribute : None or string, optional (default='percolation')
      Name of the node attribute to use for percolation state, used
      if `states` is None. If a node does not set the attribute the
      state of that node will be set to the default value of 1.
      If all nodes do not have the attribute all nodes will be set to
      1 and the centrality measure will be equivalent to betweenness centrality.

    states : None or dict, optional (default=None)
      Specify percolation states for the nodes, nodes as keys states
      as values.

    weight : None or string, optional (default=None)
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.
      The weight of an edge is treated as the length or distance between the two sides.


    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with percolation centrality as the value.

    See Also
    --------
    betweenness_centrality

    Notes
    -----
    The algorithm is from Mahendra Piraveenan, Mikhail Prokopenko, and
    Liaquat Hossain [1]_
    Pair dependencies are calculated and accumulated using [2]_

    For weighted graphs the edge weights must be greater than zero.
    Zero edge weights can produce an infinite number of equal length
    paths between pairs of nodes.

    References
    ----------
    .. [1] Mahendra Piraveenan, Mikhail Prokopenko, Liaquat Hossain
       Percolation Centrality: Quantifying Graph-Theoretic Impact of Nodes
       during Percolation in Networks
       http://journals.plos.org/plosone/article?id=10.1371/journal.pone.0053095
    .. [2] Ulrik Brandes:
       A Faster Algorithm for Betweenness Centrality.
       Journal of Mathematical Sociology 25(2):163-177, 2001.
       https://doi.org/10.1080/0022250X.2001.9990249
    """
    percolation = dict.fromkeys(G, 0.0)  # b[v]=0 for v in G

    nodes = G

    if states is None:
        if attribute is None:
            states = dict.fromkeys(G, 1.0)
        else:
            states = nx.get_node_attributes(nodes, attribute, default=1)

    states = _normalize_states(G, states)

    # sum of percolation states for nodes in G
    p_sigma_x_t = sum(states.values())

    n = len(G)
    if n <= 2 or p_sigma_x_t == 0:
        return percolation

    for s in nodes:
        # single source shortest paths
        if weight is None:  # use BFS
            S, P, sigma, _ = shortest_path(G, s)
        else:  # use Dijkstra's algorithm
            S, P, sigma, _ = dijkstra(G, s, weight)
        # accumulation
        percolation = _accumulate_percolation(
            percolation, S, P, sigma, s, states, p_sigma_x_t
        )

    for v in percolation:
        percolation[v] *= 1 / (n - 2)

    return percolation


def _accumulate_percolation(percolation, S, P, sigma, s, states, p_sigma_x_t):
    delta = dict.fromkeys(S, 0)
    while S:
        w = S.pop()
        sw = sigma[w]
        if sw <= _SIGMA_FLOAT_LIMIT:
            coeff = (1 + delta[w]) / sw
            for v in P[w]:
                delta[v] += sigma[v] * coeff
        else:
            scale = 1 + delta[w]
            for v in P[w]:
                delta[v] += (sigma[v] / sw) * scale
        if w != s:
            # percolation weight
            denom = p_sigma_x_t - states[w]
            if denom != 0 and states[s] != 0:
                percolation[w] += delta[w] * (states[s] / denom)
    return percolation
