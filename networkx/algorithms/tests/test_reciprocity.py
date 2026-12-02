import pytest

import networkx as nx


class TestReciprocity:
    # test overall reciprocity by passing whole graph
    def test_reciprocity_digraph(self):
        DG = nx.DiGraph([(1, 2), (2, 1)])
        reciprocity = nx.reciprocity(DG)
        assert reciprocity == 1.0

    # test empty graph's overall reciprocity which will throw an error
    def test_overall_reciprocity_empty_graph(self):
        with pytest.raises(nx.NetworkXError):
            DG = nx.DiGraph()
            nx.overall_reciprocity(DG)

    # test for reciprocity for a list of nodes
    def test_reciprocity_graph_nodes(self):
        DG = nx.DiGraph([(1, 2), (2, 3), (3, 2)])
        reciprocity = nx.reciprocity(DG, [1, 2])
        expected_reciprocity = {1: 0.0, 2: 0.6666666666666666}
        assert reciprocity == expected_reciprocity

    # test for reciprocity for a single node
    def test_reciprocity_graph_node(self):
        DG = nx.DiGraph([(1, 2), (2, 3), (3, 2)])
        reciprocity = nx.reciprocity(DG, 2)
        assert reciprocity == 0.6666666666666666

    # test for reciprocity for an isolated node
    def test_reciprocity_graph_isolated_nodes(self):
        with pytest.raises(nx.NetworkXError):
            DG = nx.DiGraph([(1, 2)])
            DG.add_node(4)
            nx.reciprocity(DG, 4)

    @pytest.mark.parametrize("graph_type", [nx.Graph, nx.MultiGraph, nx.MultiDiGraph])
    def test_reciprocity_not_implemented_for_graph_types(self, graph_type):
        G = graph_type([(0, 1), (1, 0)])
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.reciprocity(G)
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.reciprocity(G, 0)
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.overall_reciprocity(G)

    def test_reciprocity_selfloops(self):
        DG_loop_only = nx.DiGraph([(0, 0)])
        assert nx.overall_reciprocity(DG_loop_only) == 1.0
        assert nx.reciprocity(DG_loop_only) == 1.0
        assert nx.reciprocity(DG_loop_only, 0) == 1.0

        DG_mixed = nx.DiGraph([(0, 1), (0, 0)])
        assert nx.overall_reciprocity(DG_mixed) == 0.5
        assert nx.reciprocity(DG_mixed, 0) == 0.5
        assert nx.reciprocity(DG_mixed, 1) == 0.0
        assert nx.reciprocity(DG_mixed, [0, 1]) == {0: 0.5, 1: 0.0}

        DG_full = nx.DiGraph([(0, 1), (1, 0), (0, 0)])
        assert nx.overall_reciprocity(DG_full) == 1.0
        assert nx.reciprocity(DG_full, [0, 1]) == {0: 1.0, 1: 1.0}

    def test_reciprocity_missing_string_and_bytes_nodes(self):
        DG_ab = nx.DiGraph([("a", "b"), ("b", "a")])
        assert nx.reciprocity(DG_ab, "a") == 1.0
        for missing in ("ab", "z", ""):
            with pytest.raises(nx.NetworkXError):
                nx.reciprocity(DG_ab, missing)

        # Container queries still filter cleanly
        assert nx.reciprocity(DG_ab, ["a", "z"]) == {"a": 1.0}
        assert nx.reciprocity(DG_ab, ("a", "b")) == {"a": 1.0, "b": 1.0}
        assert nx.reciprocity(DG_ab, {"a", "z"}) == {"a": 1.0}
        assert nx.reciprocity(DG_ab, (n for n in ["a", "z"])) == {"a": 1.0}

        # Existing multi-char string node (with self-loop) and isolated string node
        DG_str = nx.DiGraph([("ab", "cd"), ("cd", "ab"), ("ab", "ab")])
        DG_str.add_node("iso")
        assert nx.reciprocity(DG_str, "ab") == 1.0
        with pytest.raises(nx.NetworkXError):
            nx.reciprocity(DG_str, "iso")
        with pytest.raises(nx.NetworkXError):
            nx.reciprocity(DG_str, "abcd")

        # bytes iterates to ints (ord('a')=97, ord('b')=98); must not unpack
        DG_97 = nx.DiGraph([(97, 98), (98, 97)])
        for missing_b in (b"ab", b"a", b""):
            with pytest.raises(nx.NetworkXError):
                nx.reciprocity(DG_97, missing_b)

        # Existing bytes nodes still work; missing bytes raise NetworkXError
        DG_bytes = nx.DiGraph([(b"a", b"b"), (b"b", b"a")])
        assert nx.reciprocity(DG_bytes, b"a") == 1.0
        with pytest.raises(nx.NetworkXError):
            nx.reciprocity(DG_bytes, b"ab")
        assert nx.reciprocity(DG_bytes, [b"a", b"ab"]) == {b"a": 1.0}

        # Empty and disconnected DiGraphs reject missing str/bytes
        DG_empty = nx.DiGraph()
        with pytest.raises(nx.NetworkXError):
            nx.reciprocity(DG_empty, "a")
        with pytest.raises(nx.NetworkXError):
            nx.reciprocity(DG_empty, b"a")

        DG_disc = nx.DiGraph([("a", "b"), ("c", "d")])
        with pytest.raises(nx.NetworkXError):
            nx.reciprocity(DG_disc, "ac")
