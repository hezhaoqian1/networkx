import pytest

import networkx as nx
from networkx.algorithms import bipartite


class TestMinEdgeCover:
    """Tests for :func:`networkx.algorithms.bipartite.min_edge_cover`"""

    def test_empty_graph(self):
        G = nx.Graph()
        assert bipartite.min_edge_cover(G) == set()

    def test_graph_single_edge(self):
        G = nx.Graph()
        G.add_edge(0, 1)
        assert bipartite.min_edge_cover(G) == {(0, 1), (1, 0)}

    def test_bipartite_default(self):
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3, 4], bipartite=0)
        G.add_nodes_from(["a", "b", "c"], bipartite=1)
        G.add_edges_from([(1, "a"), (1, "b"), (2, "b"), (2, "c"), (3, "c"), (4, "a")])
        min_cover = bipartite.min_edge_cover(G)
        assert nx.is_edge_cover(G, min_cover)
        assert len(min_cover) == 8

    def test_bipartite_explicit(self):
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3, 4], bipartite=0)
        G.add_nodes_from(["a", "b", "c"], bipartite=1)
        G.add_edges_from([(1, "a"), (1, "b"), (2, "b"), (2, "c"), (3, "c"), (4, "a")])
        min_cover = bipartite.min_edge_cover(G, bipartite.eppstein_matching)
        assert nx.is_edge_cover(G, min_cover)
        assert len(min_cover) == 8

    def test_disconnected_bipartite(self):
        G = nx.Graph([(0, 1), (2, 3)])
        min_cover = bipartite.min_edge_cover(G)
        assert min_cover == {(0, 1), (1, 0), (2, 3), (3, 2)}

        H = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (7, 8)])
        cover = bipartite.min_edge_cover(H)
        assert nx.is_edge_cover(H, cover)
        assert len(cover) == 10

    def test_non_bipartite_raises(self):
        with pytest.raises(nx.NetworkXError):
            bipartite.min_edge_cover(nx.complete_graph(3))
        H = nx.union(nx.complete_graph(3), nx.path_graph(2), rename=("a", "b"))
        with pytest.raises(nx.NetworkXError):
            bipartite.min_edge_cover(H)

    def test_isolated_node_raises(self):
        G = nx.Graph([(0, 1)])
        G.add_node(2)
        with pytest.raises(nx.NetworkXException):
            bipartite.min_edge_cover(G)

    def test_connected_matches_hopcroft_karp(self):
        for G in (
            nx.davis_southern_women_graph(),
            nx.bipartite.random_graph(6, 6, 0.5, seed=13),
        ):
            expected = nx.min_edge_cover(
                G, matching_algorithm=bipartite.hopcroft_karp_matching
            )
            assert bipartite.min_edge_cover(G) == expected

    @pytest.mark.parametrize(
        "matching_algorithm",
        (
            None,
            bipartite.eppstein_matching,
            bipartite.hopcroft_karp_matching,
            lambda g: bipartite.eppstein_matching(g),
        ),
    )
    def test_disconnected_bipartite_explicit_matching_algorithms(
        self, matching_algorithm
    ):
        G = nx.Graph([(0, 1), (2, 3)])
        cover = bipartite.min_edge_cover(G, matching_algorithm=matching_algorithm)
        assert cover == {(0, 1), (1, 0), (2, 3), (3, 2)}

        H = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (7, 8)])
        cover_h = bipartite.min_edge_cover(H, matching_algorithm=matching_algorithm)
        assert nx.is_edge_cover(H, cover_h)
        assert len(cover_h) == 10

        # Empty graph returns empty set; isolated node and non-bipartite raise.
        assert (
            bipartite.min_edge_cover(nx.Graph(), matching_algorithm=matching_algorithm)
            == set()
        )
        G_iso = nx.Graph([(0, 1)])
        G_iso.add_node(2)
        with pytest.raises(nx.NetworkXException):
            bipartite.min_edge_cover(G_iso, matching_algorithm=matching_algorithm)
        G_nonbip = nx.union(nx.complete_graph(3), nx.path_graph(2), rename=("a", "b"))
        with pytest.raises(nx.NetworkXError):
            bipartite.min_edge_cover(G_nonbip, matching_algorithm=matching_algorithm)

    def test_multigraph_not_implemented(self):
        MG = nx.MultiGraph([(0, 1), (2, 3)])
        with pytest.raises(nx.NetworkXNotImplemented):
            bipartite.min_edge_cover(MG, matching_algorithm=bipartite.eppstein_matching)

    def test_connected_ambiguous_solution_reraised(self):
        def always_ambiguous(g):
            raise nx.AmbiguousSolution("connected ambiguity")

        with pytest.raises(nx.AmbiguousSolution, match="connected ambiguity"):
            bipartite.min_edge_cover(
                nx.Graph([(0, 1)]), matching_algorithm=always_ambiguous
            )

    def test_disconnected_positional_only_and_partial_matching(self):
        from functools import partial

        def pos_only(g, top_nodes=None, /):
            return bipartite.eppstein_matching(g, top_nodes=top_nodes)

        def set_returning(g):
            m = bipartite.eppstein_matching(g)
            return {(u, v) for u, v in m.items() if u < v}

        G = nx.Graph([(0, 1), (2, 3)])
        assert bipartite.min_edge_cover(G, matching_algorithm=pos_only) == {
            (0, 1),
            (1, 0),
            (2, 3),
            (3, 2),
        }
        assert bipartite.min_edge_cover(
            G, matching_algorithm=partial(bipartite.eppstein_matching)
        ) == {(0, 1), (1, 0), (2, 3), (3, 2)}
        cover_set = bipartite.min_edge_cover(G, matching_algorithm=set_returning)
        assert nx.is_edge_cover(G, cover_set)
        assert len(cover_set) == 2

    def test_disconnected_dispatchable_one_arg_and_mapping_return(self):
        from functools import partial
        from types import MappingProxyType

        from networkx.utils.backends import _registered_algorithms

        two_arg_top_nodes = []
        reg_before = set(_registered_algorithms)
        try:

            @nx._dispatchable
            def one_arg_dispatchable(G):
                return bipartite.eppstein_matching(G)

            @nx._dispatchable
            def two_arg_dispatchable(G, top_nodes=None):
                if top_nodes is not None:
                    two_arg_top_nodes.append(top_nodes)
                return bipartite.eppstein_matching(G, top_nodes=top_nodes)

            def mapping_returning(G):
                return MappingProxyType(bipartite.eppstein_matching(G))

            G = nx.Graph([(0, 1), (2, 3)])
            expected = {(0, 1), (1, 0), (2, 3), (3, 2)}
            for algo in (
                one_arg_dispatchable,
                partial(one_arg_dispatchable),
                two_arg_dispatchable,
                partial(two_arg_dispatchable),
                mapping_returning,
            ):
                assert bipartite.min_edge_cover(G, matching_algorithm=algo) == expected
            assert len(two_arg_top_nodes) == 2
        finally:
            for name in set(_registered_algorithms) - reg_before:
                _registered_algorithms.pop(name, None)
