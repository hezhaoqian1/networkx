"""
Tests for Group Centrality Measures
"""

import itertools
import math
from functools import partial
from unittest.mock import patch

import pytest

import networkx as nx
from networkx.algorithms.centrality import group as group_centrality


class TestGroupBetweennessCentrality:
    def test_group_betweenness_single_node(self):
        """
        Group betweenness centrality for single node group
        """
        G = nx.path_graph(5)
        C = [1]
        b = nx.group_betweenness_centrality(
            G, C, weight=None, normalized=False, endpoints=False
        )
        b_answer = 3.0
        assert b == b_answer

    def test_group_betweenness_guard_against_keyerror(self):
        """
        Check for KeyErrors in D[u][v] inside group_betweenness_centrality
        """
        G = nx.path_graph(6, create_using=nx.DiGraph)
        # y_in_Dx is enforced by the loop bounds. (KeyError if not enforced)
        # Also checks v_in_Dy, y_in_Dv, x_in_Dv and v_in_Dx. Note: do not need x_in_Dy
        assert 2 == nx.group_betweenness_centrality(G, [2, 3, 4], normalized=False)

    def test_small_graph_and_group(self):
        # NScale == 0 or 1 gives trouble with denominator
        G = nx.path_graph(4)
        gbc_normed = nx.group_betweenness_centrality(G, [0, 1, 3], normalized=True)
        gbc_raw = nx.group_betweenness_centrality(G, [0, 1, 3], normalized=False)
        assert gbc_normed == gbc_raw  # both gbcs zero (Nscale = 1)

    @pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
    def test_group_betweenness_with_endpoints(self, create_using):
        """
        Impact of endpoints on group betweenness centrality
        """
        G = nx.path_graph(5, create_using=create_using)
        nx.add_path(G, [3, 2, 1])  # only affects DiGraph
        C = [1]
        gbc = nx.group_betweenness_centrality(G, C, normalized=False, endpoints=False)
        assert gbc == 3
        egbc = nx.group_betweenness_centrality(G, C, normalized=False, endpoints=True)
        assert egbc == (9 if G.is_directed() else 7)

        C = [2]
        gbc = nx.group_betweenness_centrality(G, C, normalized=False, endpoints=False)
        assert gbc == (5 if G.is_directed() else 4)
        egbc = nx.group_betweenness_centrality(G, C, normalized=False, endpoints=True)
        assert egbc == (11 if G.is_directed() else 8)

    @pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
    def test_group_betweenness_endpoints_normalized(self, create_using):
        G = nx.path_graph(7, create_using=create_using)
        C = [1, 3, 5]  # check group of length >2
        ans = 0.5 if G.is_directed() else 1  # for DiGraph, only one way (half) cross C
        gbc = nx.group_betweenness_centrality(G, C, normalized=True, endpoints=False)
        assert gbc == ans
        ngbc = nx.group_betweenness_centrality(G, C, normalized=True, endpoints=True)
        assert ngbc == ans

    def test_group_betweenness_normalized(self):
        """
        Group betweenness centrality for group with more than
        1 node and normalized
        """
        G = nx.path_graph(5)
        C = [1, 3]
        assert nx.group_betweenness_centrality(G, C, normalized=True) == 1

    @pytest.mark.parametrize(
        "create_using, gbc, ngbc",
        [(nx.Graph, 6, 1), (nx.DiGraph, 7, 7 / 12)],
    )
    def test_group_betweenness_normalized_connected(self, create_using, gbc, ngbc):
        """
        Normalization for group with 3 nodes
        """
        G = nx.path_graph(7, create_using=create_using)
        nx.add_path(G, [6, 5, 4])  # only affects DiGraph
        C = [1, 3, 5]
        assert nx.group_betweenness_centrality(G, C, normalized=False) == gbc
        ngbc = pytest.approx(ngbc)
        assert nx.group_betweenness_centrality(G, C, normalized=True) == ngbc
        # undirected: 4*3/2=6 nongroup node-pairs, 6 reachable through C. 6/6=1
        # directed: 4*2=12 nongroup node-pairs, 7 of them through C. 7/12=0.58333

    @pytest.mark.parametrize(
        "create_using, gbc, ngbc",
        [(nx.Graph, 6, 6 / 15), (nx.DiGraph, 6, 6 / 30)],
    )
    def test_group_betweenness_normalized_disconnected(self, create_using, gbc, ngbc):
        # disconnected
        G = nx.path_graph(5, create_using=create_using)
        nx.add_path(G, range(6, 11))
        nx.add_path(G, [3, 2, 1])  # only affects DiGraph
        C = [1, 3, 7, 9]
        assert nx.group_betweenness_centrality(G, C, normalized=False) == gbc
        assert nx.group_betweenness_centrality(G, C, normalized=True) == ngbc
        # undirected: 6*5/2=15 nongroup node-pairs, 6 reachable through C. 6/15=0.4
        # directed: 6*5=30 nongroup node-pairs. 6 reachable through C. 6/30=0.2

    def test_two_group_betweenness_value_zero(self):
        """
        Group betweenness centrality value of 0
        """
        G = nx.cycle_graph(7)
        C = [[0, 1, 6], [0, 1, 5]]
        b = nx.group_betweenness_centrality(G, C, weight=None, normalized=False)
        b_answer = [0.0, 3.0]
        assert b == b_answer

    def test_group_betweenness_value_zero(self):
        """
        Group betweenness centrality value of 0
        """
        G = nx.cycle_graph(6)
        C = [0, 1, 5]
        b = nx.group_betweenness_centrality(G, C, weight=None, normalized=False)
        b_answer = 0.0
        assert b == b_answer

    def test_group_betweenness_many_groups(self):
        """
        Group betweenness centrality with single graph over many groups.
        Also checks that singleton groups equal regular betweenness values.
        """
        G = nx.path_graph(5)
        G.remove_edge(0, 1)

        bc = nx.betweenness_centrality(G, normalized=False)
        gbc_singletons = [0, 0, 2, 2, 0]
        assert list(bc.values()) == gbc_singletons

        many_groups = [[node] for node in G]
        results = nx.group_betweenness_centrality(G, many_groups, normalized=False)
        assert results == gbc_singletons

    def test_group_betweenness_disconnected_graph(self):
        """
        Group betweenness centrality in a disconnected graph
        """
        G = nx.path_graph(5)
        G.remove_edge(0, 1)
        C = [1]
        b = nx.group_betweenness_centrality(G, C, weight=None, normalized=False)
        b_answer = 0.0
        assert b == b_answer

    def test_group_betweenness_many_groups_directed_graph(self):
        """
        Group betweenness centrality with directed graph over many groups.
        Also checks that singleton groups equal regular betweenness values.
        """
        G = nx.path_graph(5, create_using=nx.DiGraph)
        G.remove_edge(0, 1)

        bc = nx.betweenness_centrality(G, normalized=False)
        gbc_singletons = [0, 0, 2, 2, 0]
        assert list(bc.values()) == gbc_singletons

        many_groups = [[node] for node in G]
        results = nx.group_betweenness_centrality(G, many_groups, normalized=False)
        assert results == gbc_singletons

    def test_group_betweenness_order_dependent(self):
        # see gh-8931
        G = nx.path_graph(5, create_using=nx.DiGraph)
        nx.add_path(G, range(6, 11))
        nx.add_path(G, [3, 2, 1])  # only affects DiGraph
        C = [1, 3, 7, 9]
        b_order1 = nx.group_betweenness_centrality(G, C, normalized=False)
        C = [9, 7, 3, 1]
        b_order2 = nx.group_betweenness_centrality(G, C, normalized=False)
        assert b_order1 == b_order2

    def test_group_betweenness_all_group_orders_agree(self):
        G = nx.path_graph(5, create_using=nx.DiGraph)
        nx.add_path(G, range(6, 11))
        nx.add_path(G, [3, 2, 1])  # only affects DiGraph
        C = [1, 3, 7, 9]
        b_order1 = nx.group_betweenness_centrality(G, C, normalized=False)
        assert all(
            nx.group_betweenness_centrality(G, group, normalized=False) == b_order1
            for group in itertools.permutations(C, 4)
        )

    def test_group_betweenness_order_dependent_smaller(self):
        G = nx.DiGraph([(1, 0), (1, 5), (2, 0), (2, 3), (3, 2), (5, 3)])
        C = [2, 3]
        b_order1 = nx.group_betweenness_centrality(G, C, normalized=False)
        C = [3, 2]
        b_order2 = nx.group_betweenness_centrality(G, C, normalized=False)
        assert b_order1 == b_order2

    def test_group_betweenness_node_not_in_graph(self):
        """
        Node(s) in C not in graph, raises NodeNotFound exception
        """
        with pytest.raises(nx.NodeNotFound):
            nx.group_betweenness_centrality(nx.path_graph(5), [4, 7, 8])

    def test_group_betweenness_directed_weighted(self):
        """
        Group betweenness centrality in a directed and weighted graph
        """
        G = nx.DiGraph()
        G.add_edge(1, 0, weight=1)
        G.add_edge(0, 2, weight=2)
        G.add_edge(1, 2, weight=3)
        G.add_edge(3, 1, weight=4)
        G.add_edge(2, 3, weight=1)
        G.add_edge(4, 3, weight=6)
        G.add_edge(2, 4, weight=7)
        C = [1, 2]
        b = nx.group_betweenness_centrality(G, C, weight="weight", normalized=False)
        b_answer = 5.0
        assert b == b_answer

    def test_group_betweenness_disconnected_directed_graph(self):
        """
        GBC check of disconnected directed graph (from gh-8666 comment)
        """
        # unweighted version
        G = nx.DiGraph([(1, 0), (1, 5), (2, 0), (2, 3), (3, 2), (5, 3)])
        G.add_node(4)
        C = [3, 4, 2]
        assert 1 == nx.group_betweenness_centrality(G, C, normalized=False)

        # weighted version
        G = nx.DiGraph()
        G.add_node(4)
        G.add_weighted_edges_from(
            [(1, 0, 2), (1, 5, 4), (2, 0, 1), (2, 3, 5), (3, 2, 2), (5, 3, 3)]
        )
        ans = nx.group_betweenness_centrality(G, C, weight="weight", normalized=False)
        assert ans == 1

    def test_group_betweenness_no_paths_through_group(self):
        """
        GBC sanity check when no paths pass through group (regression test for gh-8827)
        """
        # The non-group nodes 3, 4 and 5 have no shortest path between them that also
        # has an interior node in C, so the group betweenness is 0.
        G = nx.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (2, 3), (3, 4), (4, 5)])
        assert 0 == nx.group_betweenness_centrality(G, [0, 1, 2], normalized=False)

    def test_group_betweenness_directed_ground_truth(self):
        """
        GBC check against exhaustive counting for directed graph (see gh-8827)
        """
        G = nx.DiGraph(
            [
                (0, 6),
                (1, 3),
                (1, 6),
                (2, 5),
                (2, 6),
                (2, 7),
                (3, 1),
                (3, 4),
                (4, 0),
                (4, 2),
                (4, 5),
                (4, 7),
                (5, 1),
                (5, 7),
                (6, 0),
                (6, 1),
                (6, 7),
                (7, 2),
                (7, 4),
                (7, 6),
            ]
        )

        b = nx.group_betweenness_centrality(G, [1, 2, 3], normalized=False)
        assert b == pytest.approx(8 / 3)

    def test_group_betweenness_weight_hidden_edges_disconnected(self):
        # Directed cycle disconnected by callable weight returning None
        G_di = nx.cycle_graph(4, create_using=nx.DiGraph)
        G_di_removed = G_di.copy()
        G_di_removed.remove_edge(0, 1)

        def hide_01(u, v, d):
            return None if (u, v) == (0, 1) else 1

        for endpoints in (False, True):
            for normalized in (False, True):
                for group in ([2], [2, 3], [[0], [1], [2], [3]], [[0, 1], [2, 3]]):
                    got = nx.group_betweenness_centrality(
                        G_di,
                        group,
                        normalized=normalized,
                        weight=hide_01,
                        endpoints=endpoints,
                    )
                    expected = nx.group_betweenness_centrality(
                        G_di_removed,
                        group,
                        normalized=normalized,
                        endpoints=endpoints,
                    )
                    assert got == pytest.approx(expected)

        # Singleton groups match regular betweenness_centrality
        bc = nx.betweenness_centrality(G_di, normalized=False, weight=hide_01)
        assert nx.group_betweenness_centrality(
            G_di, [[n] for n in G_di], normalized=False, weight=hide_01
        ) == pytest.approx([bc[n] for n in G_di])

        # Directed cycle disconnected by None or NaN string weight attribute
        for hidden_val in (None, float("nan")):
            G_attr = nx.cycle_graph(4, create_using=nx.DiGraph)
            G_attr[0][1]["w"] = hidden_val
            assert nx.group_betweenness_centrality(
                G_attr, [2], normalized=False, weight="w"
            ) == pytest.approx(2.0)
            assert nx.group_betweenness_centrality(
                G_attr, [2, 3], normalized=False, weight="w"
            ) == pytest.approx(1.0)

        # Undirected path disconnected by None/NaN/callable weight
        for hidden_val in (None, float("nan")):
            G_u = nx.path_graph(4)
            G_u[1][2]["w"] = hidden_val
            assert nx.group_betweenness_centrality(
                G_u, [1], normalized=False, weight="w"
            ) == pytest.approx(0.0)
            assert nx.group_betweenness_centrality(
                G_u, [1, 2], normalized=False, weight="w"
            ) == pytest.approx(0.0)

        G_u_call = nx.path_graph(4)

        def hide_12(u, v, d):
            return None if {u, v} == {1, 2} else 1

        assert nx.group_betweenness_centrality(
            G_u_call, [1], normalized=False, weight=hide_12
        ) == pytest.approx(0.0)

        # MultiGraph and MultiDiGraph with all parallel cut edges hidden vs one active
        MG_disc = nx.MultiGraph(
            [
                (0, 1, {"w": 1}),
                (1, 2, {"w": None}),
                (1, 2, {"w": float("nan")}),
                (2, 3, {"w": 1}),
            ]
        )
        assert nx.group_betweenness_centrality(
            MG_disc, [1], normalized=False, weight="w"
        ) == pytest.approx(0.0)

        MG_conn = nx.MultiGraph(
            [
                (0, 1, {"w": 1}),
                (1, 2, {"w": None}),
                (1, 2, {"w": 1}),
                (2, 3, {"w": 1}),
            ]
        )
        assert nx.group_betweenness_centrality(
            MG_conn, [1], normalized=False, weight="w"
        ) == pytest.approx(2.0)

        MDG_disc = nx.MultiDiGraph(
            [
                (0, 1, {"w": None}),
                (0, 1, {"w": float("nan")}),
                (1, 2, {"w": 1}),
                (2, 3, {"w": 1}),
                (3, 0, {"w": 1}),
            ]
        )
        assert nx.group_betweenness_centrality(
            MDG_disc, [2], normalized=False, weight="w"
        ) == pytest.approx(2.0)

        # Asymmetric callable weight on undirected Graph
        G_asym = nx.cycle_graph(4)

        def asym_w(u, v, d):
            return 1 if (u, v) in {(1, 2), (2, 3), (3, 0)} else None

        assert nx.group_betweenness_centrality(
            G_asym, [2], normalized=False, weight=asym_w
        ) == pytest.approx(1.0)

    def test_group_betweenness_insertion_order_invariance(self):
        edges = [
            (0, 5),
            (1, 5),
            (1, 6),
            (2, 4),
            (2, 5),
            (3, 4),
            (3, 5),
            (3, 6),
            (4, 6),
            (5, 6),
        ]
        G1 = nx.Graph()
        G1.add_nodes_from(range(7))
        G1.add_edges_from(edges)
        G2 = nx.Graph(edges)

        for group in ([5, 6, 4], [4, 5, 6], [6, 4, 5]):
            b1 = nx.group_betweenness_centrality(G1, group, normalized=True)
            b2 = nx.group_betweenness_centrality(G2, group, normalized=True)
            assert b1 == pytest.approx(1.0)
            assert b2 == pytest.approx(1.0)

    def test_group_betweenness_missing_and_container_nodes(self):
        G = nx.path_graph(4)
        with pytest.raises(nx.NodeNotFound):
            nx.group_betweenness_centrality(G, [999])
        with pytest.raises(nx.NodeNotFound):
            nx.group_betweenness_centrality(G, (999,))
        with pytest.raises(nx.NodeNotFound):
            nx.group_betweenness_centrality(G, [[999]])

        # String node not in graph must not be iterated character-by-character.
        G_str = nx.path_graph(["a", "b", "c"])
        with pytest.raises(nx.NodeNotFound):
            nx.group_betweenness_centrality(G_str, ["ab"])

        # List of tuple-groups on an int-node graph remains a list of groups.
        assert nx.group_betweenness_centrality(
            nx.path_graph(5), [(1, 2), (2, 3)], normalized=False
        ) == nx.group_betweenness_centrality(
            nx.path_graph(5), [[1, 2], [2, 3]], normalized=False
        )

        # Tuple and frozenset nodes present in G work as single or multiple groups.
        G_grid = nx.grid_2d_graph(2, 3)
        single = nx.group_betweenness_centrality(
            G_grid, [(0, 1), (1, 1)], normalized=False
        )
        multi = nx.group_betweenness_centrality(
            G_grid, [[(0, 1), (1, 1)], [(0, 0)]], normalized=False
        )
        assert isinstance(single, float)
        assert multi[0] == pytest.approx(single)
        with pytest.raises(nx.NodeNotFound):
            nx.group_betweenness_centrality(G_grid, [(0, 1), (9, 9)])

        f0, f1, f2 = frozenset({0}), frozenset({1}), frozenset({2})
        G_fs = nx.Graph([(f0, f1), (f1, f2)])
        assert nx.group_betweenness_centrality(
            G_fs, [f1], normalized=False
        ) == pytest.approx(1.0)
        assert nx.group_betweenness_centrality(
            G_fs, [[f1], [f0]], normalized=False
        ) == pytest.approx([1.0, 0.0])


def check_prominent(
    b_exp, g_exp, b, g, G, k, weight=None, normalized=True, endpoints=False
):
    assert len(g) == k
    kwargs = {"weight": weight, "normalized": normalized, "endpoints": endpoints}

    # check that b_exp is GBC of g_exp (input validation)
    b_exp_calc = nx.group_betweenness_centrality(G, g_exp, **kwargs)
    assert b_exp_calc == pytest.approx(b_exp)

    # check that b is GBC of g (check that prominent_group gbc matches GBC)
    b_calc = nx.group_betweenness_centrality(G, g, **kwargs)
    assert b == pytest.approx(b_calc)

    assert b == pytest.approx(b_exp)
    # we don't test g = g_exp because ties can occur (tie by b_calc check above)


def brute_force_prominent(G, k, wt=None, norm=True, ep=False):
    # cnt used to avoid comparing nodes in max
    cnt = itertools.count()

    GBC = partial(
        nx.group_betweenness_centrality, G, weight=wt, normalized=norm, endpoints=ep
    )
    m = max((GBC(nodes), next(cnt), nodes) for nodes in itertools.combinations(G, k))
    max_GBC, _, max_group = m
    return max_GBC, max_group


class TestProminentGroup:
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")

    @pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
    def test_prominent_group_single_node(self, create_using):
        G = nx.path_graph(5, create_using=create_using)
        k = 1
        b, g = nx.prominent_group(G, k, normalized=False, endpoints=False)
        assert b == 4
        assert nx.group_betweenness_centrality(G, g, normalized=False) == b
        GBC = partial(nx.group_betweenness_centrality, G, normalized=False)
        assert GBC(g) == b
        max_gbc, max_group = max((GBC([n]), [n]) for n in G)
        assert g == max_group
        assert b == max_gbc
        check_prominent(4, [2], b, g, G, k, normalized=False)

    def test_prominent_group_check_for_keyerror(self):
        # Check for KeyErrors in D[u][v] inside prominent_group
        G = nx.path_graph(6, create_using=nx.DiGraph)
        k = 3
        # y_in_Dx is enforced by the loop bounds. (KeyError if not enforced)
        # This checks v_in_Dy, y_in_Dv, x_in_Dv and v_in_Dx. Note: do not need x_in_Dy
        b, g = nx.prominent_group(G, k, normalized=False)
        check_prominent(3, [2, 4, 0], b, g, G, k, normalized=False)

    def test_small_graph_and_group(self):
        # NScale == 0 or 1 gives trouble with denominator
        G = nx.path_graph(4)
        gbc_normed = nx.prominent_group(G, k=3, normalized=True)
        gbc_raw = nx.prominent_group(G, k=3, normalized=False)
        assert gbc_normed == gbc_raw  # both gbcs zero (Nscale = 1)

    def test_prominent_group_with_excluded_nodes(self):
        G = nx.path_graph(5)
        k = 1
        b, g = nx.prominent_group(G, k, normalized=False, C=[2])
        check_prominent(3, [1], b, g, G, k, normalized=False)

        b, g = nx.prominent_group(G, k, normalized=False, C=[1])
        check_prominent(4, [2], b, g, G, k, normalized=False)

    @pytest.mark.parametrize(
        "cls, k, norm, ep, b_exp, g_exp",
        [
            (nx.Graph, 3, True, True, 0.952381, [1, 3, 6]),
            (nx.Graph, 3, True, False, 0.833333, [1, 3, 6]),
            (nx.Graph, 3, False, True, 20, [1, 3, 6]),
            (nx.Graph, 3, False, False, 5, [1, 3, 6]),
            (nx.Graph, 2, True, True, 0.8095238, [2, 5]),
            (nx.Graph, 2, True, False, 0.6, [2, 5]),
            (nx.Graph, 2, False, True, 17, [2, 5]),
            (nx.Graph, 2, False, False, 6, [2, 5]),
            (nx.DiGraph, 3, True, True, 0.9761904, [2, 4, 6]),
            (nx.DiGraph, 3, True, False, 0.9166666, [2, 4, 6]),
            (nx.DiGraph, 3, False, True, 41, [2, 4, 6]),
            (nx.DiGraph, 3, False, False, 11, [2, 4, 6]),
            (nx.DiGraph, 2, True, True, 0.904762, [2, 5]),
            (nx.DiGraph, 2, True, False, 0.8, [2, 5]),
            (nx.DiGraph, 2, False, True, 38, [2, 5]),
            (nx.DiGraph, 2, False, False, 16, [2, 5]),
        ],
    )
    def test_prom_group_normalized_endpoints(self, cls, k, norm, ep, b_exp, g_exp):
        G = nx.cycle_graph(7, create_using=cls)

        b, g = nx.prominent_group(G, k, normalized=norm, endpoints=ep)
        check_prominent(b_exp, g_exp, b, g, G, k, normalized=norm, endpoints=ep)

        true_gbc, true_grp = brute_force_prominent(G, k, norm=norm, ep=ep)
        assert b == pytest.approx(true_gbc)

    @pytest.mark.parametrize(
        "create_using, gbc, ngbc",
        [(nx.Graph, 5, 0.833333), (nx.DiGraph, 5, 0.833333)],
    )
    def test_prominent_group_connected_graph(self, create_using, gbc, ngbc):
        G = nx.cycle_graph(7)
        nx.add_path(G, [6, 5, 4])  # only affects DiGraph
        k = 3
        b, g = nx.prominent_group(G, k, normalized=False)
        check_prominent(gbc, [1, 3, 5], b, g, G, k, normalized=False)

        b, g = nx.prominent_group(G, k, normalized=True)
        check_prominent(ngbc, [1, 3, 5], b, g, G, k, normalized=True)

    @pytest.mark.parametrize(
        "create_using, gbc, ngbc",
        [(nx.Graph, 6, 1), (nx.DiGraph, 7, 7 / 12)],
    )
    def test_prominent_group_disconnected_graph(self, create_using, gbc, ngbc):
        G = nx.path_graph(6)
        G.remove_edge(0, 1)
        k = 1
        b, g = nx.prominent_group(G, k, normalized=False)
        check_prominent(4, [3], b, g, G, k, normalized=False)

        b, g = nx.prominent_group(G, k, normalized=True)
        check_prominent(0.4, [3], b, g, G, k, normalized=True)

    def test_prominent_group_excluded_node_not_in_graph(self):
        with pytest.raises(nx.NodeNotFound):
            nx.prominent_group(nx.path_graph(5), 1, C=[10])

    def test_prominent_group_weighted(self):
        G = nx.Graph()
        G.add_edge(1, 0, weight=1)  # 0-2-4
        G.add_edge(0, 2, weight=2)  # | |/
        G.add_edge(1, 2, weight=3)  # 1-3
        G.add_edge(3, 1, weight=4)
        G.add_edge(2, 3, weight=1)
        G.add_edge(4, 3, weight=6)
        G.add_edge(2, 4, weight=7)
        k = 2
        b, g = nx.prominent_group(G, k, weight="weight", normalized=False)
        check_prominent(2, [1, 2], b, g, G, k, weight="weight", normalized=False)

        b, g = nx.prominent_group(G, k, weight="weight", normalized=True)
        check_prominent(0.6666666, [1, 2], b, g, G, k, weight="weight", normalized=True)

    def test_prominent_group_directed_weighted(self):
        G = nx.DiGraph()
        G.add_edge(1, 0, weight=1)  # 0->2->4
        G.add_edge(0, 2, weight=2)  # ^  |  |
        G.add_edge(1, 2, weight=3)  # |  v  v
        G.add_edge(3, 1, weight=4)  # 1<-3-/
        G.add_edge(2, 3, weight=1)
        G.add_edge(4, 3, weight=6)
        G.add_edge(2, 4, weight=7)
        k = 2
        b, g = nx.prominent_group(G, k, weight="weight", normalized=False)
        check_prominent(5, [1, 2], b, g, G, k, weight="weight", normalized=False)

        b, g = nx.prominent_group(G, k, weight="weight", normalized=True)
        check_prominent(0.8333333, [1, 2], b, g, G, k, weight="weight", normalized=True)

    def test_prominent_group_greedy_algorithm(self):
        G = nx.cycle_graph(7)
        k = 2
        b, g = nx.prominent_group(G, k, normalized=False, endpoints=False, greedy=True)
        check_prominent(6, [6, 3], b, g, G, k, normalized=False)

        b, g = nx.prominent_group(G, k, normalized=False, endpoints=True, greedy=True)
        check_prominent(17, [6, 3], b, g, G, k, normalized=False, endpoints=True)

        b, g = nx.prominent_group(G, k, normalized=True, endpoints=False, greedy=True)
        check_prominent(0.6, [6, 3], b, g, G, k, normalized=True)

        b, g = nx.prominent_group(G, k, normalized=True, endpoints=True, greedy=True)
        check_prominent(0.8095238, [6, 3], b, g, G, k, normalized=True, endpoints=True)

    def test_prominent_group_directed_greedy_algorithm(self):
        G = nx.cycle_graph(7, create_using=nx.DiGraph)
        k = 2
        b, g = nx.prominent_group(G, k, normalized=False, endpoints=False, greedy=True)
        check_prominent(16, [6, 3], b, g, G, k, normalized=False)

        b, g = nx.prominent_group(G, k, normalized=False, endpoints=True, greedy=True)
        check_prominent(38, [6, 3], b, g, G, k, normalized=False, endpoints=True)

        b, g = nx.prominent_group(G, k, normalized=True, endpoints=False, greedy=True)
        check_prominent(0.8, [6, 3], b, g, G, k, normalized=True)

        b, g = nx.prominent_group(G, k, normalized=True, endpoints=True, greedy=True)
        check_prominent(0.904762, [6, 3], b, g, G, k, normalized=True, endpoints=True)


class TestGroupClosenessCentrality:
    def test_group_closeness_single_node(self):
        """
        Group closeness centrality for a single node group
        """
        G = nx.path_graph(5)
        c = nx.group_closeness_centrality(G, [1])
        c_answer = nx.closeness_centrality(G, 1)
        assert c == c_answer

    def test_group_closeness_disconnected(self):
        """
        Group closeness centrality for a disconnected graph
        """
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3, 4])
        c = nx.group_closeness_centrality(G, [1, 2])
        c_answer = 0
        assert c == c_answer

    def test_group_closeness_multiple_node(self):
        """
        Group closeness centrality for a group with more than
        1 node
        """
        G = nx.path_graph(4)
        c = nx.group_closeness_centrality(G, [1, 2])
        c_answer = 1
        assert c == c_answer

    def test_group_closeness_node_not_in_graph(self):
        """
        Node(s) in S not in graph, raises NodeNotFound exception
        """
        with pytest.raises(nx.NodeNotFound):
            nx.group_closeness_centrality(nx.path_graph(5), [6, 7, 8])

    def test_group_closeness_directed_callable_weight(self):
        D = nx.DiGraph([(0, 1), (1, 2)])

        def w_fn(u, v, d):
            return 10 if (u, v) == (0, 1) else 1

        got = nx.group_closeness_centrality(D, [2], weight=w_fn)
        assert got == pytest.approx(2 / 12)
        assert got == pytest.approx(nx.closeness_centrality(D, 2, distance=w_fn))

        MD = nx.MultiDiGraph([(0, 1, {"w": 10}), (0, 1, {"w": 20}), (1, 2, {"w": 1})])

        def mw_fn(u, v, d):
            return min(attr["w"] for attr in d.values()) if (u, v) == (0, 1) else 1

        assert nx.group_closeness_centrality(MD, [2], weight=mw_fn) == pytest.approx(
            2 / 12
        )


class TestGroupDegreeCentrality:
    def test_group_degree_centrality_single_node(self):
        """
        Group degree centrality for a single node group
        """
        G = nx.path_graph(4)
        d = nx.group_degree_centrality(G, [1])
        d_answer = nx.degree_centrality(G)[1]
        assert d == d_answer

    def test_group_degree_centrality_multiple_node(self):
        """
        Group degree centrality for group with more than
        1 node
        """
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3, 4, 5, 6, 7, 8])
        G.add_edges_from(
            [(1, 2), (1, 3), (1, 6), (1, 7), (1, 8), (2, 3), (2, 4), (2, 5)]
        )
        d = nx.group_degree_centrality(G, [1, 2])
        d_answer = 1
        assert d == d_answer

    def test_group_in_degree_centrality(self):
        """
        Group in-degree centrality in a DiGraph
        """
        G = nx.DiGraph()
        G.add_nodes_from([1, 2, 3, 4, 5, 6, 7, 8])
        G.add_edges_from(
            [(1, 2), (1, 3), (1, 6), (1, 7), (1, 8), (2, 3), (2, 4), (2, 5)]
        )
        d = nx.group_in_degree_centrality(G, [1, 2])
        d_answer = 0
        assert d == d_answer

    def test_group_out_degree_centrality(self):
        """
        Group out-degree centrality in a DiGraph
        """
        G = nx.DiGraph()
        G.add_nodes_from([1, 2, 3, 4, 5, 6, 7, 8])
        G.add_edges_from(
            [(1, 2), (1, 3), (1, 6), (1, 7), (1, 8), (2, 3), (2, 4), (2, 5)]
        )
        d = nx.group_out_degree_centrality(G, [1, 2])
        d_answer = 1
        assert d == d_answer

    def test_group_degree_centrality_node_not_in_graph(self):
        """
        Node(s) in S not in graph, raises NetworkXError
        """
        with pytest.raises(nx.NetworkXError):
            nx.group_degree_centrality(nx.path_graph(5), [6, 7, 8])

    def test_group_degree_centrality_duplicate_nodes(self):
        G = nx.path_graph(3)
        assert nx.group_degree_centrality(G, [0, 0]) == 0.5
        assert nx.group_degree_centrality(G, [0, 0, 0]) == 0.5
        assert nx.group_degree_centrality(G, [0, 0, 0, 0]) == 0.5
        assert nx.group_degree_centrality(G, (n for n in [0, 0])) == 0.5

        with pytest.raises(ZeroDivisionError):
            nx.group_degree_centrality(G, [0, 1, 2])
        with pytest.raises(nx.NetworkXError):
            nx.group_degree_centrality(G, [0, 0, 99])

        DG = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        assert nx.group_in_degree_centrality(
            DG, [0, 0, 0]
        ) == nx.group_in_degree_centrality(DG, [0])
        assert nx.group_out_degree_centrality(
            DG, [0, 0, 0]
        ) == nx.group_out_degree_centrality(DG, [0])

    def test_group_betweenness_centrality_duplicate_nodes(self):
        G = nx.path_graph(5)
        assert nx.group_betweenness_centrality(
            G, [1, 1], normalized=False
        ) == nx.group_betweenness_centrality(G, [1], normalized=False)
        assert nx.group_betweenness_centrality(
            G, [[1, 1], [1, 2, 1]], normalized=False
        ) == nx.group_betweenness_centrality(G, [[1], [1, 2]], normalized=False)


def test_prominent_group_weight_hidden_edges_disconnected():
    # Directed cycle disconnected by callable weight or None/NaN edge attribute
    G_di = nx.cycle_graph(4, create_using=nx.DiGraph)
    G_di_removed = G_di.copy()
    G_di_removed.remove_edge(0, 1)

    def hide_01(u, v, d):
        return None if (u, v) == (0, 1) else 1

    for k in (1, 2):
        for endpoints in (False, True):
            for normalized in (False, True):
                for greedy in (False, True):
                    b, g = nx.prominent_group(
                        G_di,
                        k,
                        weight=hide_01,
                        endpoints=endpoints,
                        normalized=normalized,
                        greedy=greedy,
                    )
                    b_exp, g_exp = nx.prominent_group(
                        G_di_removed,
                        k,
                        endpoints=endpoints,
                        normalized=normalized,
                        greedy=greedy,
                    )
                    assert b == pytest.approx(b_exp)
                    check_prominent(
                        b_exp,
                        g_exp,
                        b,
                        g,
                        G_di,
                        k,
                        weight=hide_01,
                        normalized=normalized,
                        endpoints=endpoints,
                    )

    for hidden_val in (None, float("nan")):
        G_attr = nx.cycle_graph(4, create_using=nx.DiGraph)
        G_attr[0][1]["w"] = hidden_val
        b, g = nx.prominent_group(G_attr, 1, weight="w", normalized=False)
        assert b == pytest.approx(2.0)
        assert nx.group_betweenness_centrality(
            G_attr, g, weight="w", normalized=False
        ) == pytest.approx(b)

    # Undirected path disconnected by hidden edge weight
    G_u = nx.path_graph(6)
    G_u[0][1]["w"] = None
    b_u, g_u = nx.prominent_group(G_u, 1, weight="w", normalized=False)
    assert b_u == pytest.approx(4.0)
    assert g_u == [3]
    assert nx.group_betweenness_centrality(
        G_u, g_u, weight="w", normalized=False
    ) == pytest.approx(4.0)


def test_prominent_group_insertion_order_invariance():
    edges = [
        (0, 5),
        (1, 5),
        (1, 6),
        (2, 4),
        (2, 5),
        (3, 4),
        (3, 5),
        (3, 6),
        (4, 6),
        (5, 6),
    ]
    G1 = nx.Graph()
    G1.add_nodes_from(range(7))
    G1.add_edges_from(edges)
    G2 = nx.Graph(edges)

    for greedy in (False, True):
        b1, g1 = nx.prominent_group(G1, 3, greedy=greedy)
        b2, g2 = nx.prominent_group(G2, 3, greedy=greedy)
        assert b1 == pytest.approx(1.0)
        assert b2 == pytest.approx(1.0)
        assert nx.group_betweenness_centrality(G1, g1) == pytest.approx(b1)
        assert nx.group_betweenness_centrality(G2, g2) == pytest.approx(b2)


def test_prominent_group_exact_candidate_count_zero_gbc_and_k0():
    # len(tops) == k - len(Grp) must not prune away the only valid group.
    for greedy in (False, True):
        b, g = nx.prominent_group(nx.path_graph(4), k=2, C={0, 3}, greedy=greedy)
        assert b == pytest.approx(1.0)
        assert set(g) == {1, 2}

        # Zero-GBC graph must still return a valid k-node group.
        b_empty, g_empty = nx.prominent_group(nx.empty_graph(5), k=2, greedy=greedy)
        assert b_empty == 0.0
        assert len(g_empty) == 2
        assert len(set(g_empty)) == 2

        # k=0 returns empty group with 0.0 centrality.
        for endpoints in (False, True):
            assert nx.prominent_group(
                nx.path_graph(4), k=0, endpoints=endpoints, greedy=greedy
            ) == (0.0, [])


def test_prominent_group_disconnected_and_directed_no_endpoints():
    # Disconnected K_7 + P_4: clique nodes have 0 non-endpoint betweenness,
    # whereas nodes 8 and 9 are bridges on P_4.
    G_disc = nx.Graph(itertools.combinations(range(7), 2))
    nx.add_path(G_disc, [7, 8, 9, 10])
    for greedy in (False, True):
        b, g = nx.prominent_group(G_disc, k=1, endpoints=False, greedy=greedy)
        assert g in ([8], [9])
        assert b == pytest.approx(4 / 90)
        assert nx.group_betweenness_centrality(
            G_disc, g, endpoints=False
        ) == pytest.approx(b)

    # Disconnected & directed multi-node groups vs brute-force oracle.
    D = nx.DiGraph(itertools.permutations(range(4), 2))
    nx.add_path(D, [4, 5, 6, 7])
    for k in (1, 2):
        b_exp, g_exp = brute_force_prominent(D, k, norm=False, ep=False)
        b, g = nx.prominent_group(D, k, normalized=False, endpoints=False)
        check_prominent(b_exp, g_exp, b, g, D, k, normalized=False, endpoints=False)

    # With excluded nodes C on disconnected directed graph.
    b_c, g_c = nx.prominent_group(D, k=1, C={5}, normalized=False, endpoints=False)
    assert g_c == [6]
    assert b_c == pytest.approx(2.0)


def test_prominent_group_disconnected_branch_and_bound_pruning():
    # Adding an isolated node enables track_extra (endpoints=False, not connected).
    # The admissible heuristic must keep branch-and-bound pruning tight rather than
    # collapsing into exhaustive search.
    G_conn = nx.gnp_random_graph(18, 0.25, seed=42)
    b_conn, _ = nx.prominent_group(G_conn, k=3, normalized=False, endpoints=False)

    G_iso = nx.disjoint_union(G_conn, nx.empty_graph(1))
    with patch.object(
        group_centrality,
        "_update_pb_sigma",
        wraps=group_centrality._update_pb_sigma,
    ) as mock_update:
        b_iso, g_iso = nx.prominent_group(G_iso, k=3, normalized=False, endpoints=False)
        assert mock_update.call_count <= 25
    assert b_iso == pytest.approx(b_conn)
    assert nx.group_betweenness_centrality(
        G_iso, g_iso, normalized=False, endpoints=False
    ) == pytest.approx(b_iso)

    # Disjoint cliques have zero non-endpoint betweenness everywhere; pruning
    # must stay tight when score == 0.
    G_cliques = nx.disjoint_union(nx.complete_graph(8), nx.complete_graph(8))
    with patch.object(
        group_centrality,
        "_update_pb_sigma",
        wraps=group_centrality._update_pb_sigma,
    ) as mock_update:
        b_cliques, g_cliques = nx.prominent_group(
            G_cliques, k=3, normalized=False, endpoints=False
        )
        assert mock_update.call_count <= 40
    assert b_cliques == pytest.approx(0.0)
    assert len(g_cliques) == 3
    assert len(set(g_cliques)) == 3


def test_prominent_group_track_extra_exact_oracle():
    # Path + isolated node exercises negative marginal score gains (where adding
    # endpoints shrinks non-endpoint pairs covered by existing group members).
    G_path_iso = nx.disjoint_union(nx.path_graph(5), nx.empty_graph(1))
    for k in (1, 2, 3):
        b_exp, g_exp = brute_force_prominent(G_path_iso, k, norm=False, ep=False)
        b, g = nx.prominent_group(G_path_iso, k, normalized=False, endpoints=False)
        check_prominent(
            b_exp, g_exp, b, g, G_path_iso, k, normalized=False, endpoints=False
        )

    # Weakly connected (non-strongly-connected) directed graph with cycles + bridge.
    DG = nx.DiGraph(
        [
            (0, 1),
            (1, 2),
            (2, 0),
            (1, 3),
            (3, 4),
            (4, 5),
            (5, 3),
            (2, 4),
            (5, 6),
        ]
    )
    for k in (1, 2, 3):
        for ep in (False, True):
            for norm in (False, True):
                b_exp, g_exp = brute_force_prominent(DG, k, norm=norm, ep=ep)
                b, g = nx.prominent_group(DG, k, normalized=norm, endpoints=ep)
                check_prominent(
                    b_exp, g_exp, b, g, DG, k, normalized=norm, endpoints=ep
                )

    # Disconnected weighted graph with asymmetric callable weight.
    G_w = nx.disjoint_union(nx.cycle_graph(5), nx.path_graph(3))

    def asym_weight(u, v, d):
        return 1.5 if u < v else 2.5

    for k in (2, 3):
        b_exp, g_exp = brute_force_prominent(
            G_w, k, wt=asym_weight, norm=False, ep=False
        )
        b, g = nx.prominent_group(
            G_w, k, weight=asym_weight, normalized=False, endpoints=False
        )
        check_prominent(
            b_exp,
            g_exp,
            b,
            g,
            G_w,
            k,
            weight=asym_weight,
            normalized=False,
            endpoints=False,
        )


@pytest.mark.parametrize(
    ("dtype_name", "w_leg", "w_direct"),
    [
        ("uint8", 200, 250),
        ("int8", 100, 120),
        ("uint16", 40000, 50000),
        ("int16", 20000, 25000),
        ("float16", 40000.0, 50000.0),
    ],
)
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_group_centrality_narrow_numpy_weights(dtype_name, w_leg, w_direct, graph_cls):
    import warnings

    np = pytest.importorskip("numpy")
    dtype = getattr(np, dtype_name)

    # 4-node graph where 0-1-2 has leg sum 2*w_leg > w_direct (would wrap below w_direct
    # on narrow NumPy dtypes), plus node 3 attached to 2 via w_leg.
    G = graph_cls()
    G_ref = graph_cls()
    edges = [
        (0, 1, w_leg),
        (1, 2, w_leg),
        (0, 2, w_direct),
        (2, 3, w_leg),
    ]
    if G.is_directed():
        edges += [
            (1, 0, w_leg),
            (2, 1, w_leg),
            (2, 0, w_direct),
            (3, 2, w_leg),
        ]
    for u, v, w in edges:
        G.add_edge(u, v, weight=dtype(w))
        G_ref.add_edge(u, v, weight=dtype(w).item())

    def wf(u, v, d):
        if G.is_multigraph():
            return min(attr["weight"] for attr in d.values())
        return d["weight"]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        for endpoints in (False, True):
            for normalized in (False, True):
                for group in ([1], [2], [[1], [1, 2]]):
                    exp = nx.group_betweenness_centrality(
                        G_ref,
                        group,
                        normalized=normalized,
                        weight="weight",
                        endpoints=endpoints,
                    )
                    assert nx.group_betweenness_centrality(
                        G,
                        group,
                        normalized=normalized,
                        weight="weight",
                        endpoints=endpoints,
                    ) == pytest.approx(exp)
                    assert nx.group_betweenness_centrality(
                        G,
                        group,
                        normalized=normalized,
                        weight=wf,
                        endpoints=endpoints,
                    ) == pytest.approx(exp)

        for endpoints in (False, True):
            for greedy in (False, True):
                exp_b, _ = nx.prominent_group(
                    G_ref,
                    1,
                    weight="weight",
                    endpoints=endpoints,
                    normalized=True,
                    greedy=greedy,
                )
                got_b, got_g = nx.prominent_group(
                    G,
                    1,
                    weight="weight",
                    endpoints=endpoints,
                    normalized=True,
                    greedy=greedy,
                )
                assert got_b == pytest.approx(exp_b)
                assert nx.group_betweenness_centrality(
                    G_ref, got_g, weight="weight", endpoints=endpoints, normalized=True
                ) == pytest.approx(exp_b)

                got_bc, got_gc = nx.prominent_group(
                    G,
                    1,
                    weight=wf,
                    endpoints=endpoints,
                    normalized=True,
                    greedy=greedy,
                )
                assert got_bc == pytest.approx(exp_b)
                assert nx.group_betweenness_centrality(
                    G_ref, got_gc, weight="weight", endpoints=endpoints, normalized=True
                ) == pytest.approx(exp_b)

        exp_gcc = nx.group_closeness_centrality(G_ref, [0], weight="weight")
        assert nx.group_closeness_centrality(G, [0], weight="weight") == pytest.approx(
            exp_gcc
        )
        assert nx.group_closeness_centrality(G, [0], weight=wf) == pytest.approx(
            exp_gcc
        )


def test_group_betweenness_sigma_overflow():
    # 650-layer 3-wide directed graph: sigma(0, t) = 3**650 > DBL_MAX.
    # Group spanning layers (0, 325, 649) also exercises all three _update_pb_sigma
    # branches and _group_preprocessing with pair counts exceeding DBL_MAX.
    L = 650
    s = 0
    t = 1 + 3 * L
    DG = nx.DiGraph()
    DG.add_nodes_from(range(t + 1))
    for j in range(3):
        DG.add_edge(s, 1 + j, weight=1.0)
        DG.add_edge(1 + 3 * (L - 1) + j, t, weight=1.0)
    for i in range(L - 1):
        base = 1 + 3 * i
        nxt = base + 3
        for j in range(3):
            for k in range(3):
                DG.add_edge(base + j, nxt + k, weight=1.0)

    mid = L // 2
    chosen = (0, mid, L - 1)
    single_grp = [1 + 3 * mid]
    multi_grp = [1 + 3 * i for i in chosen]

    exp_single = (1 + 3 * mid) * (1 + 3 * (L - 1 - mid)) / 3
    sizes = {-1: 1, L: 1, **{i: (2 if i in chosen else 3) for i in range(L)}}
    exp_multi = 0.0
    for a in range(-1, L):
        sa = sizes[a]
        for b in range(a + 1, L + 1):
            r = (a < 0 < b) + (a < mid < b) + (a < L - 1 < b)
            if r:
                exp_multi += sa * sizes[b] * (1.0 - (2.0 / 3.0) ** r)

    for weight in (None, "weight"):
        got_single, got_multi = nx.group_betweenness_centrality(
            DG, [single_grp, multi_grp], normalized=False, weight=weight
        )
        assert math.isfinite(got_single)
        assert math.isfinite(got_multi)
        assert got_single == pytest.approx(exp_single)
        assert got_multi == pytest.approx(exp_multi)


def _add_weighted_path(graph_cls, weights):
    G = graph_cls()
    for u, w in enumerate(weights):
        G.add_edge(u, u + 1, weight=w)
    return G


@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
@pytest.mark.parametrize(
    ("weights", "groups", "ks"),
    [
        ([0.1, 0.2, 0.3], [[1, 3], [3, 1], [0, 2], [1]], (2,)),
        ([0.1, 0.2, 0.3, 0.4], [[1, 3], [1, 4], [1, 2, 4], [2]], (2, 3)),
    ],
)
def test_group_betweenness_float_non_associativity_paths(
    graph_cls, weights, groups, ks
):
    G = _add_weighted_path(graph_cls, weights)
    G_ref = nx.path_graph(len(weights) + 1, create_using=graph_cls)

    def callable_w(u, v, d):
        if G.is_multigraph():
            return min(attr["weight"] for attr in d.values())
        return d["weight"]

    for endpoints in (False, True):
        for normalized in (False, True):
            for w in ("weight", callable_w):
                got_list = nx.group_betweenness_centrality(
                    G, groups, weight=w, normalized=normalized, endpoints=endpoints
                )
                exp_list = nx.group_betweenness_centrality(
                    G_ref, groups, normalized=normalized, endpoints=endpoints
                )
                assert got_list == pytest.approx(exp_list)
                if normalized:
                    assert all(0.0 <= val <= 1.0 for val in got_list)

                single_got = nx.group_betweenness_centrality(
                    G, groups[0], weight=w, normalized=normalized, endpoints=endpoints
                )
                assert single_got == pytest.approx(exp_list[0])

            for k in ks:
                for greedy in (False, True):
                    exp_b, _ = nx.prominent_group(
                        G_ref,
                        k,
                        normalized=normalized,
                        endpoints=endpoints,
                        greedy=greedy,
                    )
                    for w in ("weight", callable_w):
                        got_b, got_g = nx.prominent_group(
                            G,
                            k,
                            weight=w,
                            normalized=normalized,
                            endpoints=endpoints,
                            greedy=greedy,
                        )
                        assert got_b == pytest.approx(exp_b)
                        if normalized:
                            assert 0.0 <= got_b <= 1.0
                        assert nx.group_betweenness_centrality(
                            G,
                            got_g,
                            weight=w,
                            normalized=normalized,
                            endpoints=endpoints,
                        ) == pytest.approx(got_b)


def test_group_betweenness_float_disconnected_selfloops_and_excluded():
    G = _add_weighted_path(nx.Graph, [0.1, 0.2, 0.3])
    G.add_edge(1, 1, weight=0.05)
    G.add_edge(2, 2, weight=0.1)
    G.add_node(4)
    G.add_weighted_edges_from([(5, 6, 0.1), (6, 7, 0.2), (7, 8, 0.3)])

    G_ref = nx.path_graph(4)
    G_ref.add_node(4)
    nx.add_path(G_ref, [5, 6, 7, 8])

    for endpoints in (False, True):
        for normalized in (False, True):
            for group in ([1, 3], [1, 3, 6, 8]):
                got = nx.group_betweenness_centrality(
                    G,
                    group,
                    weight="weight",
                    normalized=normalized,
                    endpoints=endpoints,
                )
                exp = nx.group_betweenness_centrality(
                    G_ref, group, normalized=normalized, endpoints=endpoints
                )
                assert got == pytest.approx(exp)

            for greedy in (False, True):
                for excluded in (None, {2, 6}):
                    exp_b, _ = nx.prominent_group(
                        G_ref,
                        2,
                        C=excluded,
                        normalized=normalized,
                        endpoints=endpoints,
                        greedy=greedy,
                    )
                    got_b, got_g = nx.prominent_group(
                        G,
                        2,
                        weight="weight",
                        C=excluded,
                        normalized=normalized,
                        endpoints=endpoints,
                        greedy=greedy,
                    )
                    assert got_b == pytest.approx(exp_b)
                    assert nx.group_betweenness_centrality(
                        G,
                        got_g,
                        weight="weight",
                        normalized=normalized,
                        endpoints=endpoints,
                    ) == pytest.approx(got_b)

    # Mixed int-weighted component (processed first) + isolated node + float component
    # exercises the late switch from exact-int preprocessing to DAG evaluation.
    G_mix = nx.Graph()
    G_mix.add_weighted_edges_from([(0, 1, 1), (1, 2, 2), (2, 3, 3)])
    G_mix.add_node(4)
    G_mix.add_weighted_edges_from([(5, 6, 0.1), (6, 7, 0.2), (7, 8, 0.3)])
    for endpoints in (False, True):
        for normalized in (False, True):
            got_mix = nx.group_betweenness_centrality(
                G_mix,
                [[], [1], [6], [1, 3], [6, 8], [1, 3, 6, 8]],
                weight="weight",
                normalized=normalized,
                endpoints=endpoints,
            )
            exp_mix = nx.group_betweenness_centrality(
                G_ref,
                [[], [1], [6], [1, 3], [6, 8], [1, 3, 6, 8]],
                normalized=normalized,
                endpoints=endpoints,
            )
            assert got_mix == pytest.approx(exp_mix)
            exp_b, _ = nx.prominent_group(
                G_ref, 2, normalized=normalized, endpoints=endpoints
            )
            got_b, got_g = nx.prominent_group(
                G_mix, 2, weight="weight", normalized=normalized, endpoints=endpoints
            )
            assert got_b == pytest.approx(exp_b)
            assert nx.group_betweenness_centrality(
                G_mix,
                got_g,
                weight="weight",
                normalized=normalized,
                endpoints=endpoints,
            ) == pytest.approx(got_b)


def test_group_betweenness_float_tied_and_subpath_inconsistent():
    # Tied float paths with non-associative prefix/suffix:
    # 0-1 (0.1), 1-2 (0.2), 1-3 (0.2), 2-4 (0.3), 3-4 (0.3).
    G_tie = nx.Graph(
        [
            (0, 1, {"weight": 0.1}),
            (1, 2, {"weight": 0.2}),
            (1, 3, {"weight": 0.2}),
            (2, 4, {"weight": 0.3}),
            (3, 4, {"weight": 0.3}),
        ]
    )
    G_tie_ref = nx.Graph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)])
    for group in ([1, 4], [2, 4], [1, 2, 4], [2, 3]):
        for endpoints in (False, True):
            for normalized in (False, True):
                assert nx.group_betweenness_centrality(
                    G_tie,
                    group,
                    weight="weight",
                    normalized=normalized,
                    endpoints=endpoints,
                ) == pytest.approx(
                    nx.group_betweenness_centrality(
                        G_tie_ref, group, normalized=normalized, endpoints=endpoints
                    )
                )

    # Bellman subpath-optimality violation under IEEE-754 float64:
    # From s=1: 1->2->4 (0.2+0.3 == 0.5) ties 1->3->4 (0.25+0.25 == 0.5).
    # From s=0: (0.1+0.2)+0.3 == 0.6000000000000001 > 0.6 == (0.1+0.25)+0.25,
    # so only 0->1->3->4->5 is in P[0].
    DG = nx.DiGraph(
        [
            (0, 1, {"weight": 0.1}),
            (1, 2, {"weight": 0.2}),
            (2, 4, {"weight": 0.3}),
            (1, 3, {"weight": 0.25}),
            (3, 4, {"weight": 0.25}),
            (4, 5, {"weight": 0.1}),
        ]
    )
    # All reachable ordered non-group pairs for C={1, 2, 4} are (0, 3), (0, 5), (3, 5).
    # All 3 have their unique shortest path passing through {1, 2, 4}.
    perms = list(itertools.permutations([1, 2, 4]))
    vals = [
        nx.group_betweenness_centrality(DG, p, weight="weight", normalized=False)
        for p in perms
    ]
    assert vals == pytest.approx([3.0] * len(perms))
    vals_ep = [
        nx.group_betweenness_centrality(
            DG, p, weight="weight", normalized=False, endpoints=True
        )
        for p in perms
    ]
    assert vals_ep == pytest.approx([14.0] * len(perms))
    # For C={2, 5}, only (1, 4) has a shortest path passing through 2 (1 of 2 paths);
    # (0, 4) uniquely traverses 0->1->3->4 and avoids 2.
    assert nx.group_betweenness_centrality(
        DG, [2, 5], weight="weight", normalized=False
    ) == pytest.approx(0.5)

    # Singleton groups match betweenness_centrality exactly.
    bc = nx.betweenness_centrality(DG, weight="weight", normalized=False)
    assert nx.group_betweenness_centrality(
        DG, [[n] for n in DG], weight="weight", normalized=False
    ) == pytest.approx([bc[n] for n in DG])

    # prominent_group matches brute-force over group_betweenness_centrality.
    for k in (1, 2, 3):
        for endpoints in (False, True):
            for normalized in (False, True):
                b_exp, g_exp = brute_force_prominent(
                    DG, k, wt="weight", norm=normalized, ep=endpoints
                )
                b, g = nx.prominent_group(
                    DG, k, weight="weight", normalized=normalized, endpoints=endpoints
                )
                check_prominent(
                    b_exp,
                    g_exp,
                    b,
                    g,
                    DG,
                    k,
                    weight="weight",
                    normalized=normalized,
                    endpoints=endpoints,
                )


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.MultiGraph])
def test_group_betweenness_absorbed_float_weight_int_distances(graph_cls):
    # All settled shortest-path distances D[s][v] are exact ints, yet edge (1, 2)
    # has float weight 10 * (0.1 + 0.2) == 3.0000000000000004 absorbed into a
    # tied relaxation from s=0 (5 + 3.0000000000000004 == 8.0 == D[0][2]),
    # breaking Bellman subpath optimality for Puzis's distance-sum checks.
    G = graph_cls(
        [
            (0, 1, {"weight": 5}),
            (0, 2, {"weight": 8}),
            (1, 2, {"weight": 10 * (0.1 + 0.2)}),
            (1, 3, {"weight": 1}),
            (3, 2, {"weight": 2}),
        ]
    )

    def callable_w(u, v, d):
        if G.is_multigraph():
            return min(attr["weight"] for attr in d.values())
        return d["weight"]

    for w in ("weight", callable_w):
        assert nx.group_betweenness_centrality(
            G, [1, 2], weight=w, normalized=True
        ) == pytest.approx(1.0)
        assert nx.group_betweenness_centrality(
            G, [1, 2, 3], weight=w, normalized=False
        ) == pytest.approx(0.0)
        assert nx.group_betweenness_centrality(
            G, [1, 2], weight=w, normalized=True, endpoints=True
        ) == pytest.approx(1.0)
        b, g = nx.prominent_group(G, 2, weight=w, normalized=True)
        assert b == pytest.approx(1.0)
        assert g == [1, 2]


def test_prominent_group_absorbed_float_weight_argmax():
    # Int-only component (10, 11, 13) precedes the absorbed-float component so
    # callable weights also exercise late switching from exact-int to DAG mode.
    DG = nx.DiGraph(
        [
            (10, 11, {"weight": 1}),
            (11, 13, {"weight": 1}),
            (10, 13, {"weight": 2}),
            (0, 1, {"weight": 5}),
            (0, 2, {"weight": 8}),
            (1, 2, {"weight": 10 * (0.1 + 0.2)}),
            (1, 3, {"weight": 1}),
            (3, 2, {"weight": 2}),
            (2, 4, {"weight": 1}),
        ]
    )

    def callable_w(u, v, d):
        return d["weight"]

    for w in ("weight", callable_w):
        assert nx.group_betweenness_centrality(
            DG, [2, 1], weight=w, normalized=False
        ) == pytest.approx(3.0)
        assert nx.group_betweenness_centrality(
            DG, [2, 11], weight=w, normalized=False
        ) == pytest.approx(3.5)
        for greedy in (False, True):
            b, g = nx.prominent_group(DG, 2, weight=w, normalized=False, greedy=greedy)
            assert b == pytest.approx(3.5)
            assert g == [2, 11]


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.MultiGraph])
def test_group_betweenness_mixed_large_int_and_float_weight(graph_cls):
    # 2**55 + 3.0 == float(2**55) == 2**55 in IEEE-754 float64, so edge (1, 2)
    # is absorbed into D[0][2] == 2**55 (int) while 1-3-2 (weight 2) beats it
    # from s=1, leaving every settled D[s][v] as an exact int.
    G = graph_cls(
        [
            (0, 1, {"weight": 2**55}),
            (0, 2, {"weight": 2**55}),
            (1, 2, {"weight": 3.0}),
            (1, 3, {"weight": 1}),
            (3, 2, {"weight": 1}),
            (2, 4, {"weight": 1}),
        ]
    )

    def callable_w(u, v, d):
        if G.is_multigraph():
            return min(attr["weight"] for attr in d.values())
        return d["weight"]

    for w in ("weight", callable_w):
        raw = nx.group_betweenness_centrality(G, [1, 2], weight=w, normalized=False)
        norm = nx.group_betweenness_centrality(G, [1, 2], weight=w, normalized=True)
        assert raw == pytest.approx(3.0)
        assert norm == pytest.approx(1.0)
        assert norm <= 1.0
        b, _ = nx.prominent_group(G, 2, weight=w, normalized=True)
        assert b == pytest.approx(1.0)
        assert b <= 1.0
