"""Lukes Algorithm for exact optimal weighted tree partitioning."""

from copy import deepcopy
from functools import lru_cache
from random import choice

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["lukes_partitioning"]

D_EDGE_W = "weight"
D_EDGE_VALUE = 1.0
D_NODE_W = "weight"
D_NODE_VALUE = 1
PKEY = "partitions"
BEST_KEY = None
CLUSTER_EVAL_CACHE_SIZE = 2048


@nx._dispatchable(node_attrs="node_weight", edge_attrs="edge_weight")
def lukes_partitioning(G, max_size, node_weight=None, edge_weight=None):
    """Optimal partitioning of a weighted tree using the Lukes algorithm.

    This algorithm partitions a connected, acyclic graph featuring integer
    node weights and float edge weights. The resulting clusters are such
    that the total weight of the nodes in each cluster does not exceed
    max_size and that the weight of the edges that are cut by the partition
    is minimum. The algorithm is based on [1]_.

    Parameters
    ----------
    G : NetworkX graph

    max_size : int
        Maximum weight a partition can have in terms of sum of
        node_weight for all nodes in the partition

    edge_weight : key
        Edge data key to use as weight. If None, the weights are all
        set to one.

    node_weight : key
        Node data key to use as weight. If None, the weights are all
        set to one. The data must be int.

    Returns
    -------
    partition : list
        A list of sets of nodes representing the clusters of the
        partition.

    Raises
    ------
    NotATree
        If G is not a tree.
    TypeError
        If any of the values of node_weight is not int.

    References
    ----------
    .. [1] Lukes, J. A. (1974).
       "Efficient Algorithm for the Partitioning of Trees."
       IBM Journal of Research and Development, 18(3), 217–224.

    """
    # First sanity check and tree preparation
    if not nx.is_tree(G):
        raise nx.NotATree("lukes_partitioning works only on trees")
    if nx.is_directed(G):
        if not nx.is_arborescence(G):
            raise nx.NotATree(
                "lukes_partitioning works only on arborescences for directed graphs"
            )
        root = next(n for n, d in G.in_degree() if d == 0)
        t_G = deepcopy(G)
    else:
        root = choice(list(G.nodes))
        # this has the desirable side effect of not inheriting attributes
        t_G = nx.dfs_tree(G, root)

    # Since we do not want to screw up the original graph,
    # if we have a blank attribute, we make a deepcopy
    if edge_weight is None or node_weight is None:
        safe_G = deepcopy(G)
        if edge_weight is None:
            nx.set_edge_attributes(safe_G, D_EDGE_VALUE, D_EDGE_W)
            edge_weight = D_EDGE_W
        if node_weight is None:
            nx.set_node_attributes(safe_G, D_NODE_VALUE, D_NODE_W)
            node_weight = D_NODE_W
    else:
        safe_G = G

    # Second sanity check
    # The values of node_weight MUST BE non-negative int and <= max_size.
    for n in safe_G:
        w = safe_G.nodes[n].get(node_weight, D_NODE_VALUE)
        if not isinstance(w, int) or isinstance(w, bool):
            raise TypeError(
                "lukes_partitioning needs integer "
                f"values for node_weight ({node_weight})"
            )
        if w < 0:
            raise ValueError(
                f"lukes_partitioning needs non-negative node_weight values (got {w})"
            )
        if w > max_size:
            raise ValueError(
                f"node {n!r} has weight {w} exceeding max_size ({max_size})"
            )

    if len(t_G) == 1:
        return [{root}]

    # SUBROUTINES -----------------------
    # these functions are defined here for two reasons:
    # - brevity: we can leverage global "safe_G"
    # - caching: signatures are hashable

    @not_implemented_for("undirected")
    # this is intended to be called only on t_G
    def _leaves(gr):
        for x in gr.nodes:
            if not nx.descendants(gr, x):
                yield x

    @not_implemented_for("undirected")
    def _a_parent_of_leaves_only(gr):
        tleaves = set(_leaves(gr))
        for n in set(gr.nodes) - tleaves:
            if all(x in tleaves for x in nx.descendants(gr, n)):
                return n

    @lru_cache(CLUSTER_EVAL_CACHE_SIZE)
    def _value_of_cluster(cluster):
        valid_edges = [e for e in safe_G.edges if e[0] in cluster and e[1] in cluster]
        return sum(safe_G.edges[e].get(edge_weight, D_EDGE_VALUE) for e in valid_edges)

    def _value_of_partition(partition):
        return sum(_value_of_cluster(frozenset(c)) for c in partition)

    def _pivot(partition, node):
        ccx = [c for c in partition if node in c]
        assert len(ccx) == 1
        return ccx[0]

    def _merge(partition_1, partition_2, x, i):
        ccx = _pivot(partition_1, x)
        cci = _pivot(partition_2, i)
        merged_xi = ccx.union(cci)
        cp1 = [c for c in partition_1 if c != ccx]
        cp2 = [c for c in partition_2 if c != cci]
        option = [merged_xi] + cp1 + cp2
        return option, _value_of_partition(option)

    # INITIALIZATION -----------------------
    leaves = set(_leaves(t_G))
    for lv in leaves:
        t_G.nodes[lv][PKEY] = {}
        slot = safe_G.nodes[lv].get(node_weight, D_NODE_VALUE)
        t_G.nodes[lv][PKEY][slot] = [{lv}]
        t_G.nodes[lv][PKEY][BEST_KEY] = [{lv}]

    for inner in [x for x in t_G.nodes if x not in leaves]:
        t_G.nodes[inner][PKEY] = {}
        slot = safe_G.nodes[inner].get(node_weight, D_NODE_VALUE)
        t_G.nodes[inner][PKEY][slot] = [{inner}]
    nx._clear_cache(t_G)

    # CORE ALGORITHM -----------------------
    while True:
        x_node = _a_parent_of_leaves_only(t_G)
        best_partition = None
        bp_buffer = {}
        x_descendants = nx.descendants(t_G, x_node)
        for i_node in x_descendants:
            x_parts = t_G.nodes[x_node][PKEY]
            i_parts = t_G.nodes[i_node][PKEY]
            i_best = i_parts[BEST_KEY]

            # Option 1: cut edge (x_node, i_node) and concatenate with i_node's best
            for a, part1 in x_parts.items():
                if a is BEST_KEY:
                    continue
                part = part1 + i_best
                value = _value_of_partition(part)
                if a not in bp_buffer or bp_buffer[a][1] < value:
                    bp_buffer[a] = (part, value)

            # Option 2: keep edge (x_node, i_node) and merge their clusters
            for a, part1 in x_parts.items():
                if a is BEST_KEY:
                    continue
                for b, part2 in i_parts.items():
                    if b is BEST_KEY:
                        continue
                    j = a + b
                    if j > max_size:
                        continue
                    part, value = _merge(part1, part2, x_node, i_node)
                    if j not in bp_buffer or bp_buffer[j][1] < value:
                        bp_buffer[j] = (part, value)

            # as illustrated in Lukes, once we finished a child, we can
            # discharge the partitions we found into the graph
            # (the key phrase is make all x == x')
            # so that they are used by the subsequent children
            t_G.nodes[x_node][PKEY] = {
                w: best_part_for_vl for w, (best_part_for_vl, _) in bp_buffer.items()
            }
            best_partition = max(bp_buffer.values(), key=lambda item: item[1])[0]
            bp_buffer.clear()

        # the absolute best partition for this node
        # across all weights is stored at BEST_KEY
        t_G.nodes[x_node][PKEY][BEST_KEY] = best_partition
        t_G.remove_nodes_from(x_descendants)

        if x_node == root:
            # the BEST_KEY-labeled partition of root
            # is the optimal one for the whole tree
            return t_G.nodes[root][PKEY][BEST_KEY]
