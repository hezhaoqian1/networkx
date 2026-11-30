"""
Tests for the temporal aspect of the Temporal VF2 isomorphism algorithm.
"""

from datetime import date, datetime, timedelta

import pytest

import networkx as nx
from networkx.algorithms import isomorphism as iso


def provide_g1_edgelist():
    return [(0, 1), (0, 2), (1, 2), (2, 4), (1, 3), (3, 4), (4, 5)]


def put_same_time(G, att_name):
    for e in G.edges(data=True):
        e[2][att_name] = date(2015, 1, 1)
    return G


def put_same_datetime(G, att_name):
    for e in G.edges(data=True):
        e[2][att_name] = datetime(2015, 1, 1)
    return G


def put_sequence_time(G, att_name):
    current_date = date(2015, 1, 1)
    for e in G.edges(data=True):
        current_date += timedelta(days=1)
        e[2][att_name] = current_date
    return G


def put_time_config_0(G, att_name):
    G[0][1][att_name] = date(2015, 1, 2)
    G[0][2][att_name] = date(2015, 1, 2)
    G[1][2][att_name] = date(2015, 1, 3)
    G[1][3][att_name] = date(2015, 1, 1)
    G[2][4][att_name] = date(2015, 1, 1)
    G[3][4][att_name] = date(2015, 1, 3)
    G[4][5][att_name] = date(2015, 1, 3)
    return G


def put_time_config_1(G, att_name):
    G[0][1][att_name] = date(2015, 1, 2)
    G[0][2][att_name] = date(2015, 1, 1)
    G[1][2][att_name] = date(2015, 1, 3)
    G[1][3][att_name] = date(2015, 1, 1)
    G[2][4][att_name] = date(2015, 1, 2)
    G[3][4][att_name] = date(2015, 1, 4)
    G[4][5][att_name] = date(2015, 1, 3)
    return G


def put_time_config_2(G, att_name):
    G[0][1][att_name] = date(2015, 1, 1)
    G[0][2][att_name] = date(2015, 1, 1)
    G[1][2][att_name] = date(2015, 1, 3)
    G[1][3][att_name] = date(2015, 1, 2)
    G[2][4][att_name] = date(2015, 1, 2)
    G[3][4][att_name] = date(2015, 1, 3)
    G[4][5][att_name] = date(2015, 1, 2)
    return G


class TestTimeRespectingGraphMatcher:
    """
    A test class for the undirected temporal graph matcher.
    """

    def provide_g1_topology(self):
        G1 = nx.Graph()
        G1.add_edges_from(provide_g1_edgelist())
        return G1

    def provide_g2_path_3edges(self):
        G2 = nx.Graph()
        G2.add_edges_from([(0, 1), (1, 2), (2, 3)])
        return G2

    def test_timdelta_zero_timeRespecting_returnsTrue(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_same_time(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta()
        gm = iso.TimeRespectingGraphMatcher(G1, G2, temporal_name, d)
        assert gm.subgraph_is_isomorphic()

    def test_timdelta_zero_datetime_timeRespecting_returnsTrue(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_same_datetime(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta()
        gm = iso.TimeRespectingGraphMatcher(G1, G2, temporal_name, d)
        assert gm.subgraph_is_isomorphic()

    def test_attNameStrange_timdelta_zero_timeRespecting_returnsTrue(self):
        G1 = self.provide_g1_topology()
        temporal_name = "strange_name"
        G1 = put_same_time(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta()
        gm = iso.TimeRespectingGraphMatcher(G1, G2, temporal_name, d)
        assert gm.subgraph_is_isomorphic()

    def test_notTimeRespecting_returnsFalse(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_sequence_time(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta()
        gm = iso.TimeRespectingGraphMatcher(G1, G2, temporal_name, d)
        assert not gm.subgraph_is_isomorphic()

    def test_timdelta_one_config0_returns_no_embeddings(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_time_config_0(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta(days=1)
        gm = iso.TimeRespectingGraphMatcher(G1, G2, temporal_name, d)
        count_match = len(list(gm.subgraph_isomorphisms_iter()))
        assert count_match == 0

    def test_timdelta_one_config1_returns_four_embedding(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_time_config_1(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta(days=1)
        gm = iso.TimeRespectingGraphMatcher(G1, G2, temporal_name, d)
        count_match = len(list(gm.subgraph_isomorphisms_iter()))
        assert count_match == 4

    def test_timdelta_one_config2_returns_ten_embeddings(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_time_config_2(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta(days=1)
        gm = iso.TimeRespectingGraphMatcher(G1, G2, temporal_name, d)
        L = list(gm.subgraph_isomorphisms_iter())
        count_match = len(list(gm.subgraph_isomorphisms_iter()))
        assert count_match == 10


class TestDiTimeRespectingGraphMatcher:
    """
    A test class for the directed time-respecting graph matcher.
    """

    def provide_g1_topology(self):
        G1 = nx.DiGraph()
        G1.add_edges_from(provide_g1_edgelist())
        return G1

    def provide_g2_path_3edges(self):
        G2 = nx.DiGraph()
        G2.add_edges_from([(0, 1), (1, 2), (2, 3)])
        return G2

    def test_timdelta_zero_same_dates_returns_true(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_same_time(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta()
        gm = iso.TimeRespectingDiGraphMatcher(G1, G2, temporal_name, d)
        assert gm.subgraph_is_isomorphic()

    def test_attNameStrange_timdelta_zero_same_dates_returns_true(self):
        G1 = self.provide_g1_topology()
        temporal_name = "strange"
        G1 = put_same_time(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta()
        gm = iso.TimeRespectingDiGraphMatcher(G1, G2, temporal_name, d)
        assert gm.subgraph_is_isomorphic()

    def test_timdelta_one_config0_returns_no_embeddings(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_time_config_0(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta(days=1)
        gm = iso.TimeRespectingDiGraphMatcher(G1, G2, temporal_name, d)
        count_match = len(list(gm.subgraph_isomorphisms_iter()))
        assert count_match == 0

    def test_timdelta_one_config1_returns_one_embedding(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_time_config_1(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta(days=1)
        gm = iso.TimeRespectingDiGraphMatcher(G1, G2, temporal_name, d)
        count_match = len(list(gm.subgraph_isomorphisms_iter()))
        assert count_match == 1

    def test_timdelta_one_config2_returns_two_embeddings(self):
        G1 = self.provide_g1_topology()
        temporal_name = "date"
        G1 = put_time_config_2(G1, temporal_name)
        G2 = self.provide_g2_path_3edges()
        d = timedelta(days=1)
        gm = iso.TimeRespectingDiGraphMatcher(G1, G2, temporal_name, d)
        count_match = len(list(gm.subgraph_isomorphisms_iter()))
        assert count_match == 2

    @pytest.mark.parametrize("falsy_node", [0, "", False])
    def test_falsy_node_labels_in_two_hop(self, falsy_node):
        # Node 1 has incoming edge (2, 1) at day 2 and outgoing edge (1, falsy_node)
        # at day 1, violating directed flow at node 1. Ordering G2 as [2, 1, falsy_node]
        # forces falsy_node to be added last, exercising two_hop_pred -> succs(..., falsy_node).
        G1 = nx.DiGraph()
        G1.add_edge(2, 1, date=date(2015, 1, 2))
        G1.add_edge(1, falsy_node, date=date(2015, 1, 1))
        G2 = nx.DiGraph()
        G2.add_nodes_from([2, 1, falsy_node])
        G2.add_edges_from([(2, 1), (1, falsy_node)])
        gm = iso.TimeRespectingDiGraphMatcher(G1, G2, "date", timedelta(days=5))
        assert not gm.is_isomorphic()
        assert not gm.subgraph_is_isomorphic()

        # Symmetric case exercising two_hop_succ -> preds(..., falsy_node):
        # (falsy_node, 1) at day 2 and (1, 2) at day 1 violates directed flow at node 1.
        G1_rev = nx.DiGraph()
        G1_rev.add_edge(falsy_node, 1, date=date(2015, 1, 2))
        G1_rev.add_edge(1, 2, date=date(2015, 1, 1))
        G2_rev = nx.DiGraph()
        G2_rev.add_nodes_from([2, 1, falsy_node])
        G2_rev.add_edges_from([(falsy_node, 1), (1, 2)])
        gm_rev = iso.TimeRespectingDiGraphMatcher(
            G1_rev, G2_rev, "date", timedelta(days=5)
        )
        assert not gm_rev.is_isomorphic()
        assert not gm_rev.subgraph_is_isomorphic()

    @pytest.mark.parametrize("node_order", [(0, 1), (1, 0)])
    def test_directed_selfloop_and_reciprocal_order_invariance(self, node_order):
        # Self-loop at day 1 preceded by incoming edge at day 2 violates flow at node 1.
        G1 = nx.DiGraph()
        G1.add_edge(0, 1, date=date(2015, 1, 2))
        G1.add_edge(1, 1, date=date(2015, 1, 1))
        G2 = nx.DiGraph()
        G2.add_nodes_from(node_order)
        G2.add_edges_from([(0, 1), (1, 1)])
        gm = iso.TimeRespectingDiGraphMatcher(G1, G2, "date", timedelta(days=5))
        assert not gm.is_isomorphic()

        # Self-loop at day 2 followed by outgoing edge at day 1 violates flow at node 0.
        G1_out = nx.DiGraph()
        G1_out.add_edge(0, 0, date=date(2015, 1, 2))
        G1_out.add_edge(0, 1, date=date(2015, 1, 1))
        G2_out = nx.DiGraph()
        G2_out.add_nodes_from(node_order)
        G2_out.add_edges_from([(0, 0), (0, 1)])
        gm_out = iso.TimeRespectingDiGraphMatcher(
            G1_out, G2_out, "date", timedelta(days=5)
        )
        assert not gm_out.is_isomorphic()

        # Self-loop respecting flow and delta succeeds in either node order.
        G1_ok = nx.DiGraph()
        G1_ok.add_edge(0, 1, date=date(2015, 1, 1))
        G1_ok.add_edge(1, 1, date=date(2015, 1, 2))
        gm_ok = iso.TimeRespectingDiGraphMatcher(G1_ok, G2, "date", timedelta(days=1))
        assert gm_ok.is_isomorphic()

        # Reciprocal 2-cycle with unequal dates violates directed flow at one endpoint.
        G1_rec = nx.DiGraph()
        G1_rec.add_edge(0, 1, date=date(2015, 1, 1))
        G1_rec.add_edge(1, 0, date=date(2015, 1, 2))
        G2_rec = nx.DiGraph()
        G2_rec.add_nodes_from(node_order)
        G2_rec.add_edges_from([(0, 1), (1, 0)])
        gm_rec = iso.TimeRespectingDiGraphMatcher(
            G1_rec, G2_rec, "date", timedelta(days=5)
        )
        assert not gm_rec.is_isomorphic()


class TestMultiGraphTimeRespectingMatchers:
    def test_multigraph_parallel_edges(self):
        G1 = nx.MultiGraph()
        G1.add_edge(0, 1, date=date(2015, 1, 1))
        G1.add_edge(0, 1, date=date(2015, 1, 2))
        G1.add_edge(1, 2, date=date(2015, 1, 2))

        G2 = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
        gm_ok = iso.TimeRespectingGraphMatcher(G1, G2, "date", timedelta(days=1))
        assert gm_ok.is_isomorphic()
        assert gm_ok.subgraph_is_isomorphic()

        gm_tight = iso.TimeRespectingGraphMatcher(G1, G2, "date", timedelta(days=0))
        assert not gm_tight.is_isomorphic()

    def test_multigraph_selfloop_and_node_order(self):
        # Two parallel self-loops whose timestamps differ by more than delta.
        G1_single = nx.MultiGraph()
        G1_single.add_edge(0, 0, date=date(2015, 1, 1))
        G1_single.add_edge(0, 0, date=date(2015, 1, 4))
        G2_single = nx.MultiGraph([(0, 0), (0, 0)])
        assert not iso.TimeRespectingGraphMatcher(
            G1_single, G2_single, "date", timedelta(days=1)
        ).is_isomorphic()
        assert iso.TimeRespectingGraphMatcher(
            G1_single, G2_single, "date", timedelta(days=3)
        ).is_isomorphic()

        # Simple graph self-loop vs adjacent edge must fail regardless of node order.
        for cls in (nx.Graph, nx.MultiGraph):
            G1 = cls()
            G1.add_edge(0, 1, date=date(2015, 1, 5))
            G1.add_edge(1, 1, date=date(2015, 1, 1))
            for node_order in ((0, 1), (1, 0)):
                G2 = cls()
                G2.add_nodes_from(node_order)
                G2.add_edges_from([(0, 1), (1, 1)])
                gm = iso.TimeRespectingGraphMatcher(G1, G2, "date", timedelta(days=1))
                assert not gm.is_isomorphic()

    def test_multidigraph_parallel_edges_and_selfloops(self):
        G1 = nx.MultiDiGraph()
        G1.add_edge(0, 1, date=date(2015, 1, 1))
        G1.add_edge(0, 1, date=date(2015, 1, 2))
        G1.add_edge(1, 2, date=date(2015, 1, 2))
        G2 = nx.MultiDiGraph([(0, 1), (0, 1), (1, 2)])

        assert iso.TimeRespectingDiGraphMatcher(
            G1, G2, "date", timedelta(days=1)
        ).is_isomorphic()
        assert not iso.TimeRespectingDiGraphMatcher(
            G1, G2, "date", timedelta(days=0)
        ).is_isomorphic()

        # One incoming parallel edge occurs after outgoing edge -> not time-respecting.
        G1_bad_flow = nx.MultiDiGraph()
        G1_bad_flow.add_edge(0, 1, date=date(2015, 1, 1))
        G1_bad_flow.add_edge(0, 1, date=date(2015, 1, 3))
        G1_bad_flow.add_edge(1, 2, date=date(2015, 1, 2))
        assert not iso.TimeRespectingDiGraphMatcher(
            G1_bad_flow, G2, "date", timedelta(days=5)
        ).is_isomorphic()

        # Two parallel self-loops on a MultiDiGraph node with different dates violate flow.
        G1_loops = nx.MultiDiGraph()
        G1_loops.add_edge(0, 0, date=date(2015, 1, 1))
        G1_loops.add_edge(0, 0, date=date(2015, 1, 2))
        G2_loops = nx.MultiDiGraph([(0, 0), (0, 0)])
        assert not iso.TimeRespectingDiGraphMatcher(
            G1_loops, G2_loops, "date", timedelta(days=5)
        ).is_isomorphic()

        # Missing datetime (None) on multigraph edge raises ValueError.
        G1_none = nx.MultiGraph()
        G1_none.add_edge(0, 1, date=date(2015, 1, 1))
        G1_none.add_edge(0, 1, date=None)
        G2_none = nx.MultiGraph([(0, 1), (0, 1)])
        with pytest.raises(ValueError, match="Datetime not supplied"):
            iso.TimeRespectingGraphMatcher(
                G1_none, G2_none, "date", timedelta(days=1)
            ).is_isomorphic()
