import pytest

import networkx as nx


class TestClosenessVitality:
    def test_unweighted(self):
        G = nx.cycle_graph(3)
        vitality = nx.closeness_vitality(G)
        assert vitality == {0: 2, 1: 2, 2: 2}

    def test_weighted(self):
        G = nx.Graph()
        nx.add_cycle(G, [0, 1, 2], weight=2)
        vitality = nx.closeness_vitality(G, weight="weight")
        assert vitality == {0: 4, 1: 4, 2: 4}

    def test_unweighted_digraph(self):
        G = nx.DiGraph(nx.cycle_graph(3))
        vitality = nx.closeness_vitality(G)
        assert vitality == {0: 4, 1: 4, 2: 4}

    def test_weighted_digraph(self):
        G = nx.DiGraph()
        nx.add_cycle(G, [0, 1, 2], weight=2)
        nx.add_cycle(G, [2, 1, 0], weight=2)
        vitality = nx.closeness_vitality(G, weight="weight")
        assert vitality == {0: 8, 1: 8, 2: 8}

    def test_weighted_multidigraph(self):
        G = nx.MultiDiGraph()
        nx.add_cycle(G, [0, 1, 2], weight=2)
        nx.add_cycle(G, [2, 1, 0], weight=2)
        vitality = nx.closeness_vitality(G, weight="weight")
        assert vitality == {0: 8, 1: 8, 2: 8}

    def test_disconnecting_graph(self):
        """Tests that the closeness vitality of a node whose removal
        disconnects the graph is negative infinity.

        """
        G = nx.path_graph(3)
        assert nx.closeness_vitality(G, node=1) == -float("inf")

    @pytest.mark.parametrize(
        "cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    def test_empty_graph(self, cls):
        G = cls()
        assert nx.closeness_vitality(G) == {}
        with pytest.raises(nx.NodeNotFound):
            nx.closeness_vitality(G, node=0)

    @pytest.mark.parametrize(
        "cls", (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    )
    def test_single_node_graph(self, cls):
        G = nx.empty_graph(1, create_using=cls)
        assert nx.closeness_vitality(G) == {0: 0.0}
        assert nx.closeness_vitality(G, node=0) == 0.0

        G.add_edge(0, 0, weight=2.0)
        assert nx.closeness_vitality(G, weight="weight") == {0: 0.0}
        assert nx.closeness_vitality(G, node=0, weight="weight") == 0.0

    def test_node_not_found(self):
        for G in (
            nx.cycle_graph(3),
            nx.DiGraph(nx.cycle_graph(3)),
            nx.empty_graph(1),
        ):
            with pytest.raises(nx.NodeNotFound):
                nx.closeness_vitality(G, node=99)
