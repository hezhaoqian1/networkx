import math
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx


def validate_grid_path(r, c, s, t, p):
    assert isinstance(p, list)
    assert p[0] == s
    assert p[-1] == t
    s = ((s - 1) // c, (s - 1) % c)
    t = ((t - 1) // c, (t - 1) % c)
    assert len(p) == abs(t[0] - s[0]) + abs(t[1] - s[1]) + 1
    p = [((u - 1) // c, (u - 1) % c) for u in p]
    for u in p:
        assert 0 <= u[0] < r
        assert 0 <= u[1] < c
    for u, v in zip(p[:-1], p[1:]):
        assert (abs(v[0] - u[0]), abs(v[1] - u[1])) in [(0, 1), (1, 0)]


class TestGenericPath:
    @classmethod
    def setup_class(cls):
        from networkx import convert_node_labels_to_integers as cnlti

        cls.grid = cnlti(nx.grid_2d_graph(4, 4), first_label=1, ordering="sorted")
        cls.cycle = nx.cycle_graph(7)
        cls.directed_cycle = nx.cycle_graph(7, create_using=nx.DiGraph())
        cls.neg_weights = nx.DiGraph()
        cls.neg_weights.add_edge(0, 1, weight=1)
        cls.neg_weights.add_edge(0, 2, weight=3)
        cls.neg_weights.add_edge(1, 3, weight=1)
        cls.neg_weights.add_edge(2, 3, weight=-2)

    def test_sentinel_trick_all_algorithms(self):
        def reconstruct_path(pred, source, target):
            path = [target]
            while path[-1] != source:
                path.append(pred[path[-1]])
            return list(reversed(path))

        # Build the test graph inline
        G = nx.Graph()
        G.add_edge("A", "B", weight=1)
        G.add_edge("B", "C", weight=1)
        G.add_edge("C", "D", weight=1)
        G.add_edge("D", "E", weight=1)

        source = "A"
        targets = {"C", "D", "E"}
        expected_target = "C"  # A-B-C is closest

        sentinel = "_sentinel_"
        G.add_node(sentinel)
        for t in targets:
            G.add_edge(t, sentinel, weight=0)

        # shortest_path: Dijkstra (default)
        path = nx.shortest_path(G, source=source, target=sentinel, weight="weight")
        assert path[-2] == expected_target

        # shortest_path: Bellman-Ford
        path = nx.shortest_path(
            G, source=source, target=sentinel, weight="weight", method="bellman-ford"
        )
        assert path[-2] == expected_target

        # shortest_path: Unweighted (BFS)
        path = nx.shortest_path(G, source=source, target=sentinel, weight=None)
        assert path[-2] == expected_target

        # bidirectional_dijkstra
        _, path = nx.bidirectional_dijkstra(G, source, sentinel, weight="weight")
        assert path[-2] == expected_target

        # goldberg_radzik
        pred, _ = nx.goldberg_radzik(G, source, weight="weight")
        path = reconstruct_path(pred, source, sentinel)
        assert path[-2] == expected_target

        # astar_path with zero heuristic
        path = nx.astar_path(
            G, source, sentinel, heuristic=lambda u, v: 0, weight="weight"
        )
        assert path[-2] == expected_target

        # johnson (all-pairs shortest paths)
        paths = nx.johnson(G, weight="weight")
        assert paths[source][sentinel][-2] == expected_target

        # floyd_warshall_predecessor_and_distance
        pred, _ = nx.floyd_warshall_predecessor_and_distance(G, weight="weight")
        path = reconstruct_path(pred[source], source, sentinel)
        assert path[-2] == expected_target

    def test_shortest_path(self):
        assert nx.shortest_path(self.cycle, 0, 3) == [0, 1, 2, 3]
        assert nx.shortest_path(self.cycle, 0, 4) == [0, 6, 5, 4]
        validate_grid_path(4, 4, 1, 12, nx.shortest_path(self.grid, 1, 12))
        assert nx.shortest_path(self.directed_cycle, 0, 3) == [0, 1, 2, 3]
        # now with weights
        assert nx.shortest_path(self.cycle, 0, 3, weight="weight") == [0, 1, 2, 3]
        assert nx.shortest_path(self.cycle, 0, 4, weight="weight") == [0, 6, 5, 4]
        validate_grid_path(
            4, 4, 1, 12, nx.shortest_path(self.grid, 1, 12, weight="weight")
        )
        assert nx.shortest_path(self.directed_cycle, 0, 3, weight="weight") == [
            0,
            1,
            2,
            3,
        ]
        # weights and method specified
        assert nx.shortest_path(
            self.directed_cycle, 0, 3, weight="weight", method="dijkstra"
        ) == [0, 1, 2, 3]
        assert nx.shortest_path(
            self.directed_cycle, 0, 3, weight="weight", method="bellman-ford"
        ) == [0, 1, 2, 3]
        # when Dijkstra's will probably (depending on precise implementation)
        # incorrectly return [0, 1, 3] instead
        assert nx.shortest_path(
            self.neg_weights, 0, 3, weight="weight", method="bellman-ford"
        ) == [0, 2, 3]
        # confirm bad method rejection
        pytest.raises(ValueError, nx.shortest_path, self.cycle, method="SPAM")
        # confirm absent source rejection
        pytest.raises(nx.NodeNotFound, nx.shortest_path, self.cycle, 8)

    def test_shortest_path_target(self):
        answer = {0: [0, 1], 1: [1], 2: [2, 1]}
        sp = nx.shortest_path(nx.path_graph(3), target=1)
        assert sp == answer
        # with weights
        sp = nx.shortest_path(nx.path_graph(3), target=1, weight="weight")
        assert sp == answer
        # weights and method specified
        sp = nx.shortest_path(
            nx.path_graph(3), target=1, weight="weight", method="dijkstra"
        )
        assert sp == answer
        sp = nx.shortest_path(
            nx.path_graph(3), target=1, weight="weight", method="bellman-ford"
        )
        assert sp == answer

    def test_shortest_path_length(self):
        assert nx.shortest_path_length(self.cycle, 0, 3) == 3
        assert nx.shortest_path_length(self.grid, 1, 12) == 5
        assert nx.shortest_path_length(self.directed_cycle, 0, 4) == 4
        # now with weights
        assert nx.shortest_path_length(self.cycle, 0, 3, weight="weight") == 3
        assert nx.shortest_path_length(self.grid, 1, 12, weight="weight") == 5
        assert nx.shortest_path_length(self.directed_cycle, 0, 4, weight="weight") == 4
        # weights and method specified
        assert (
            nx.shortest_path_length(
                self.cycle, 0, 3, weight="weight", method="dijkstra"
            )
            == 3
        )
        assert (
            nx.shortest_path_length(
                self.cycle, 0, 3, weight="weight", method="bellman-ford"
            )
            == 3
        )
        # confirm bad method rejection
        pytest.raises(ValueError, nx.shortest_path_length, self.cycle, method="SPAM")
        # confirm absent source rejection
        pytest.raises(nx.NodeNotFound, nx.shortest_path_length, self.cycle, 8)

    def test_shortest_path_length_target(self):
        answer = {0: 1, 1: 0, 2: 1}
        sp = nx.shortest_path_length(nx.path_graph(3), target=1)
        assert sp == answer
        # with weights
        sp = nx.shortest_path_length(nx.path_graph(3), target=1, weight="weight")
        assert sp == answer
        # weights and method specified
        sp = nx.shortest_path_length(
            nx.path_graph(3), target=1, weight="weight", method="dijkstra"
        )
        assert sp == answer
        sp = nx.shortest_path_length(
            nx.path_graph(3), target=1, weight="weight", method="bellman-ford"
        )
        assert sp == answer

    def test_single_source_shortest_path(self):
        p = nx.shortest_path(self.cycle, 0)
        assert p[3] == [0, 1, 2, 3]
        assert p == nx.single_source_shortest_path(self.cycle, 0)
        p = nx.shortest_path(self.grid, 1)
        validate_grid_path(4, 4, 1, 12, p[12])
        # now with weights
        p = nx.shortest_path(self.cycle, 0, weight="weight")
        assert p[3] == [0, 1, 2, 3]
        assert p == nx.single_source_dijkstra_path(self.cycle, 0)
        p = nx.shortest_path(self.grid, 1, weight="weight")
        validate_grid_path(4, 4, 1, 12, p[12])
        # weights and method specified
        p = nx.shortest_path(self.cycle, 0, method="dijkstra", weight="weight")
        assert p[3] == [0, 1, 2, 3]
        assert p == nx.single_source_shortest_path(self.cycle, 0)
        p = nx.shortest_path(self.cycle, 0, method="bellman-ford", weight="weight")
        assert p[3] == [0, 1, 2, 3]
        assert p == nx.single_source_shortest_path(self.cycle, 0)

    def test_single_source_shortest_path_length(self):
        ans = nx.shortest_path_length(self.cycle, 0)
        assert ans == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == nx.single_source_shortest_path_length(self.cycle, 0)
        ans = nx.shortest_path_length(self.grid, 1)
        assert ans[16] == 6
        # now with weights
        ans = nx.shortest_path_length(self.cycle, 0, weight="weight")
        assert ans == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == nx.single_source_dijkstra_path_length(self.cycle, 0)
        ans = nx.shortest_path_length(self.grid, 1, weight="weight")
        assert ans[16] == 6
        # weights and method specified
        ans = dict(
            nx.shortest_path_length(self.cycle, 0, weight="weight", method="dijkstra")
        )
        assert ans == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == nx.single_source_dijkstra_path_length(self.cycle, 0)
        ans = dict(
            nx.shortest_path_length(
                self.cycle, 0, weight="weight", method="bellman-ford"
            )
        )
        assert ans == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == nx.single_source_bellman_ford_path_length(self.cycle, 0)

    def test_single_source_all_shortest_paths(self):
        cycle_ans = {0: [[0]], 1: [[0, 1]], 2: [[0, 1, 2], [0, 3, 2]], 3: [[0, 3]]}
        ans = dict(nx.single_source_all_shortest_paths(nx.cycle_graph(4), 0))
        assert sorted(ans[2]) == cycle_ans[2]
        ans = dict(nx.single_source_all_shortest_paths(self.grid, 1))
        grid_ans = [
            [1, 2, 3, 7, 11],
            [1, 2, 6, 7, 11],
            [1, 2, 6, 10, 11],
            [1, 5, 6, 7, 11],
            [1, 5, 6, 10, 11],
            [1, 5, 9, 10, 11],
        ]
        assert sorted(ans[11]) == grid_ans
        ans = dict(
            nx.single_source_all_shortest_paths(nx.cycle_graph(4), 0, weight="weight")
        )
        assert sorted(ans[2]) == cycle_ans[2]
        ans = dict(
            nx.single_source_all_shortest_paths(
                nx.cycle_graph(4), 0, method="bellman-ford", weight="weight"
            )
        )
        assert sorted(ans[2]) == cycle_ans[2]
        ans = dict(nx.single_source_all_shortest_paths(self.grid, 1, weight="weight"))
        assert sorted(ans[11]) == grid_ans
        ans = dict(
            nx.single_source_all_shortest_paths(
                self.grid, 1, method="bellman-ford", weight="weight"
            )
        )
        assert sorted(ans[11]) == grid_ans
        G = nx.cycle_graph(4)
        G.add_node(4)
        ans = dict(nx.single_source_all_shortest_paths(G, 0))
        assert sorted(ans[2]) == [[0, 1, 2], [0, 3, 2]]
        ans = dict(nx.single_source_all_shortest_paths(G, 4))
        assert sorted(ans[4]) == [[4]]

    def test_all_pairs_shortest_path(self):
        # shortest_path w/o source and target returns a generator instead of
        # a dict beginning in version 3.5. Only the first call needed changed here.
        p = dict(nx.shortest_path(self.cycle))
        assert p[0][3] == [0, 1, 2, 3]
        assert p == dict(nx.all_pairs_shortest_path(self.cycle))
        p = dict(nx.shortest_path(self.grid))
        validate_grid_path(4, 4, 1, 12, p[1][12])
        # now with weights
        p = dict(nx.shortest_path(self.cycle, weight="weight"))
        assert p[0][3] == [0, 1, 2, 3]
        assert p == dict(nx.all_pairs_dijkstra_path(self.cycle))
        p = dict(nx.shortest_path(self.grid, weight="weight"))
        validate_grid_path(4, 4, 1, 12, p[1][12])
        # weights and method specified
        p = dict(nx.shortest_path(self.cycle, weight="weight", method="dijkstra"))
        assert p[0][3] == [0, 1, 2, 3]
        assert p == dict(nx.all_pairs_dijkstra_path(self.cycle))
        p = dict(nx.shortest_path(self.cycle, weight="weight", method="bellman-ford"))
        assert p[0][3] == [0, 1, 2, 3]
        assert p == dict(nx.all_pairs_bellman_ford_path(self.cycle))

    def test_all_pairs_shortest_path_length(self):
        ans = dict(nx.shortest_path_length(self.cycle))
        assert ans[0] == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == dict(nx.all_pairs_shortest_path_length(self.cycle))
        ans = dict(nx.shortest_path_length(self.grid))
        assert ans[1][16] == 6
        # now with weights
        ans = dict(nx.shortest_path_length(self.cycle, weight="weight"))
        assert ans[0] == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == dict(nx.all_pairs_dijkstra_path_length(self.cycle))
        ans = dict(nx.shortest_path_length(self.grid, weight="weight"))
        assert ans[1][16] == 6
        # weights and method specified
        ans = dict(
            nx.shortest_path_length(self.cycle, weight="weight", method="dijkstra")
        )
        assert ans[0] == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == dict(nx.all_pairs_dijkstra_path_length(self.cycle))
        ans = dict(
            nx.shortest_path_length(self.cycle, weight="weight", method="bellman-ford")
        )
        assert ans[0] == {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 2, 6: 1}
        assert ans == dict(nx.all_pairs_bellman_ford_path_length(self.cycle))

    def test_all_pairs_all_shortest_paths(self):
        ans = dict(nx.all_pairs_all_shortest_paths(nx.cycle_graph(4)))
        assert sorted(ans[1][3]) == [[1, 0, 3], [1, 2, 3]]
        ans = dict(nx.all_pairs_all_shortest_paths(nx.cycle_graph(4)), weight="weight")
        assert sorted(ans[1][3]) == [[1, 0, 3], [1, 2, 3]]
        ans = dict(
            nx.all_pairs_all_shortest_paths(nx.cycle_graph(4)),
            method="bellman-ford",
            weight="weight",
        )
        assert sorted(ans[1][3]) == [[1, 0, 3], [1, 2, 3]]
        G = nx.cycle_graph(4)
        G.add_node(4)
        ans = dict(nx.all_pairs_all_shortest_paths(G))
        assert sorted(ans[4][4]) == [[4]]

    def test_has_path(self):
        G = nx.Graph()
        nx.add_path(G, range(3))
        nx.add_path(G, range(3, 5))
        assert nx.has_path(G, 0, 2)
        assert not nx.has_path(G, 0, 4)

    def test_has_path_singleton(self):
        G = nx.empty_graph(1)
        assert nx.has_path(G, 0, 0)

    def test_all_shortest_paths(self):
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2, 3])
        nx.add_path(G, [0, 10, 20, 3])
        assert [[0, 1, 2, 3], [0, 10, 20, 3]] == sorted(nx.all_shortest_paths(G, 0, 3))
        # with weights
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2, 3])
        nx.add_path(G, [0, 10, 20, 3])
        assert [[0, 1, 2, 3], [0, 10, 20, 3]] == sorted(
            nx.all_shortest_paths(G, 0, 3, weight="weight")
        )
        # weights and method specified
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2, 3])
        nx.add_path(G, [0, 10, 20, 3])
        assert [[0, 1, 2, 3], [0, 10, 20, 3]] == sorted(
            nx.all_shortest_paths(G, 0, 3, weight="weight", method="dijkstra")
        )
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2, 3])
        nx.add_path(G, [0, 10, 20, 3])
        assert [[0, 1, 2, 3], [0, 10, 20, 3]] == sorted(
            nx.all_shortest_paths(G, 0, 3, weight="weight", method="bellman-ford")
        )

    def test_all_shortest_paths_8833_regression(self):
        # Regression test for https://github.com/networkx/networkx/issues/8833
        G = nx.Graph()
        G.add_edge(0, 1, weight=0)
        G.add_edge(1, 2, weight=100)
        assert [[0, 1, 2]] == sorted(nx.all_shortest_paths(G, 0, 2, weight="weight"))

    def test_all_shortest_paths_raise(self):
        with pytest.raises(nx.NetworkXNoPath):
            G = nx.path_graph(4)
            G.add_node(4)
            list(nx.all_shortest_paths(G, 0, 4))

    def test_bad_method(self):
        with pytest.raises(ValueError):
            G = nx.path_graph(2)
            list(nx.all_shortest_paths(G, 0, 1, weight="weight", method="SPAM"))

    def test_single_source_all_shortest_paths_bad_method(self):
        with pytest.raises(ValueError, match="method not supported"):
            G = nx.path_graph(2)
            dict(
                nx.single_source_all_shortest_paths(
                    G, 0, weight="weight", method="SPAM"
                )
            )
        with pytest.raises(ValueError, match="method not supported"):
            nx.single_source_all_shortest_paths(nx.path_graph(2), 0, method="SPAM")

    def test_all_pairs_all_shortest_paths_bad_method(self):
        with pytest.raises(ValueError, match="method not supported"):
            list(nx.all_pairs_all_shortest_paths(nx.Graph(), method="bogus"))
        with pytest.raises(ValueError, match="method not supported"):
            nx.all_pairs_all_shortest_paths(nx.Graph(), method="bogus")
        with pytest.raises(ValueError, match="method not supported"):
            nx.all_pairs_all_shortest_paths(nx.Graph(), weight="weight", method="bogus")
        with pytest.raises(ValueError, match="method not supported"):
            nx.all_shortest_paths(nx.path_graph(2), 0, 1, method="bogus")

    def test_all_shortest_paths_zero_weight_edge(self):
        g = nx.Graph()
        nx.add_path(g, [0, 1, 3])
        nx.add_path(g, [0, 1, 2, 3])
        g.edges[1, 2]["weight"] = 0
        paths30d = list(
            nx.all_shortest_paths(g, 3, 0, weight="weight", method="dijkstra")
        )
        paths03d = list(
            nx.all_shortest_paths(g, 0, 3, weight="weight", method="dijkstra")
        )
        paths30b = list(
            nx.all_shortest_paths(g, 3, 0, weight="weight", method="bellman-ford")
        )
        paths03b = list(
            nx.all_shortest_paths(g, 0, 3, weight="weight", method="bellman-ford")
        )
        assert sorted(paths03d) == sorted(p[::-1] for p in paths30d)
        assert sorted(paths03d) == sorted(p[::-1] for p in paths30b)
        assert sorted(paths03b) == sorted(p[::-1] for p in paths30b)

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford"])
    def test_all_shortest_paths_zero_weight_incident_to_source(self, method):
        G2 = nx.Graph([(0, 1, {"weight": 0})])
        assert list(
            nx.all_shortest_paths(G2, 0, 0, weight="weight", method=method)
        ) == [[0]]

        G3 = nx.Graph([(0, 1, {"weight": 0}), (0, 2, {"weight": 1})])
        assert list(
            nx.all_shortest_paths(G3, 0, 2, weight="weight", method=method)
        ) == [[0, 2]]

        G3_tied = nx.Graph(
            [(0, 1, {"weight": 0}), (1, 2, {"weight": 1}), (0, 2, {"weight": 1})]
        )
        paths = list(
            nx.all_shortest_paths(G3_tied, 0, 2, weight="weight", method=method)
        )
        assert sorted(paths) == [[0, 1, 2], [0, 2]]

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford"])
    def test_all_shortest_paths_directed_zero_weight_cycle_at_source(self, method):
        D = nx.DiGraph(
            [(0, 1, {"weight": 0}), (1, 0, {"weight": 0}), (0, 2, {"weight": 1})]
        )
        assert list(nx.all_shortest_paths(D, 0, 0, weight="weight", method=method)) == [
            [0]
        ]
        assert list(nx.all_shortest_paths(D, 0, 2, weight="weight", method=method)) == [
            [0, 2]
        ]

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford"])
    @pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph])
    def test_all_shortest_paths_multigraph_zero_weight_at_source(
        self, graph_cls, method
    ):
        G = graph_cls()
        G.add_edge(0, 1, weight=0)
        G.add_edge(0, 1, weight=5)
        if G.is_directed():
            G.add_edge(1, 0, weight=0)
        G.add_edge(0, 2, weight=1)
        assert list(nx.all_shortest_paths(G, 0, 0, weight="weight", method=method)) == [
            [0]
        ]
        assert list(nx.all_shortest_paths(G, 0, 2, weight="weight", method=method)) == [
            [0, 2]
        ]

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford"])
    def test_single_source_all_shortest_paths_zero_weight_at_source(self, method):
        G = nx.Graph(
            [(0, 1, {"weight": 0}), (1, 2, {"weight": 1}), (0, 2, {"weight": 1})]
        )
        got = {
            target: sorted(paths)
            for target, paths in nx.single_source_all_shortest_paths(
                G, 0, weight="weight", method=method
            )
        }
        assert got == {0: [[0]], 1: [[0, 1]], 2: [[0, 1, 2], [0, 2]]}

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford"])
    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
    def test_shortest_path_target_directed_callable_weight(self, graph_cls, method):
        G = graph_cls()
        G.add_edge(0, 1, weight=10)
        G.add_edge(0, 2, weight=1)
        G.add_edge(2, 1, weight=1)

        seen_edges = []

        def asymmetric_weight(u, v, d):
            seen_edges.append((u, v))
            if (u, v) == (0, 2):
                return 100
            if G.is_multigraph():
                return min(attr["weight"] for attr in d.values())
            return d["weight"]

        paths = nx.shortest_path(G, target=1, weight=asymmetric_weight, method=method)
        assert paths == {0: [0, 1], 1: [1], 2: [2, 1]}
        assert seen_edges and all(G.has_edge(u, v) for u, v in seen_edges)

        seen_edges.clear()
        lengths = nx.shortest_path_length(
            G, target=1, weight=asymmetric_weight, method=method
        )
        assert lengths == {0: 10, 1: 0, 2: 1}
        assert seen_edges and all(G.has_edge(u, v) for u, v in seen_edges)

        if method == "dijkstra":

            def hide_edge(u, v, d):
                if (u, v) == (0, 2):
                    return None
                if G.is_multigraph():
                    return min(attr["weight"] for attr in d.values())
                return d["weight"]

            assert nx.shortest_path(G, target=1, weight=hide_edge, method=method) == {
                0: [0, 1],
                1: [1],
                2: [2, 1],
            }
            assert nx.shortest_path_length(
                G, target=1, weight=hide_edge, method=method
            ) == {0: 10, 1: 0, 2: 1}


class TestAverageShortestPathLength:
    def test_cycle_graph(self):
        ans = nx.average_shortest_path_length(nx.cycle_graph(7))
        assert ans == pytest.approx(2, abs=1e-7)

    def test_path_graph(self):
        ans = nx.average_shortest_path_length(nx.path_graph(5))
        assert ans == pytest.approx(2, abs=1e-7)

    def test_weighted(self):
        G = nx.Graph()
        nx.add_cycle(G, range(7), weight=2)
        ans = nx.average_shortest_path_length(G, weight="weight")
        assert ans == pytest.approx(4, abs=1e-7)
        G = nx.Graph()
        nx.add_path(G, range(5), weight=2)
        ans = nx.average_shortest_path_length(G, weight="weight")
        assert ans == pytest.approx(4, abs=1e-7)

    def test_specified_methods(self):
        G = nx.Graph()
        nx.add_cycle(G, range(7), weight=2)
        ans = nx.average_shortest_path_length(G, weight="weight", method="dijkstra")
        assert ans == pytest.approx(4, abs=1e-7)
        ans = nx.average_shortest_path_length(G, weight="weight", method="bellman-ford")
        assert ans == pytest.approx(4, abs=1e-7)
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall"
        )
        assert ans == pytest.approx(4, abs=1e-7)

        G = nx.Graph()
        nx.add_path(G, range(5), weight=2)
        ans = nx.average_shortest_path_length(G, weight="weight", method="dijkstra")
        assert ans == pytest.approx(4, abs=1e-7)
        ans = nx.average_shortest_path_length(G, weight="weight", method="bellman-ford")
        assert ans == pytest.approx(4, abs=1e-7)
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall"
        )
        assert ans == pytest.approx(4, abs=1e-7)

    def test_directed_not_strongly_connected(self):
        G = nx.DiGraph([(0, 1)])
        with pytest.raises(nx.NetworkXError, match="Graph is not strongly connected"):
            nx.average_shortest_path_length(G)

    def test_undirected_not_connected(self):
        g = nx.Graph()
        g.add_nodes_from(range(3))
        g.add_edge(0, 1)
        pytest.raises(nx.NetworkXError, nx.average_shortest_path_length, g)

    def test_trivial_graph(self):
        """Tests that the trivial graph has average path length zero,
        since there is exactly one path of length zero in the trivial
        graph.

        For more information, see issue #1960.

        """
        G = nx.trivial_graph()
        assert nx.average_shortest_path_length(G) == 0

    def test_null_graph(self):
        with pytest.raises(nx.NetworkXPointlessConcept):
            nx.average_shortest_path_length(nx.null_graph())

    def test_bad_method(self):
        with pytest.raises(ValueError):
            G = nx.path_graph(2)
            nx.average_shortest_path_length(G, weight="weight", method="SPAM")

    def test_weight_none_explicit_method(self):
        G = nx.path_graph(3)
        G[0][1][None] = 100
        G[1][2][None] = 100
        for method in ("dijkstra", "bellman-ford", "floyd-warshall"):
            ans = nx.average_shortest_path_length(G, weight=None, method=method)
            assert ans == pytest.approx(4 / 3)
        with pytest.raises(ValueError, match="method not supported"):
            nx.average_shortest_path_length(G, weight=None, method="SPAM")

    @pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.Graph, nx.MultiDiGraph])
    def test_single_node_negative_self_loop(self, graph_cls):
        G = graph_cls()
        G.add_edge(0, 0, weight=-1)
        if G.is_multigraph():
            G.add_edge(0, 0, weight=5)
        for method in ("bellman-ford", "floyd-warshall", "floyd-warshall-numpy"):
            with pytest.raises(nx.NetworkXUnbounded):
                nx.average_shortest_path_length(G, weight="weight", method=method)
        with pytest.raises(ValueError):
            nx.average_shortest_path_length(G, weight="weight", method="dijkstra")
        assert (
            nx.average_shortest_path_length(G, weight=None, method="floyd-warshall")
            == 0
        )
        assert (
            nx.average_shortest_path_length(G, weight="weight", method="unweighted")
            == 0
        )

        # Callable weight returning -1 vs None on 1-node self-loop
        with pytest.raises(nx.NetworkXUnbounded):
            nx.average_shortest_path_length(
                G, weight=lambda u, v, d: -1, method="bellman-ford"
            )
        assert (
            nx.average_shortest_path_length(
                G, weight=lambda u, v, d: None, method="bellman-ford"
            )
            == 0
        )

        # Non-negative self-loop returns 0
        G_pos = graph_cls()
        G_pos.add_edge(0, 0, weight=2)
        assert (
            nx.average_shortest_path_length(
                G_pos, weight="weight", method="bellman-ford"
            )
            == 0
        )

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    def test_callable_weight_and_hidden_disconnect(self, method):
        G = nx.path_graph(3)

        def hide_bridge(u, v, d):
            return None if {u, v} == {0, 1} else 1

        with pytest.raises(nx.NetworkXError, match="Graph is not connected"):
            nx.average_shortest_path_length(G, weight=hide_bridge, method=method)

        D = nx.cycle_graph(3, create_using=nx.DiGraph)

        def hide_arc(u, v, d):
            return None if (u, v) == (0, 1) else 1

        with pytest.raises(nx.NetworkXError, match="Graph is not strongly connected"):
            nx.average_shortest_path_length(D, weight=hide_arc, method=method)

        C = nx.cycle_graph(4)
        ans = nx.average_shortest_path_length(
            C, weight=lambda u, v, d: 2 * d.get("weight", 1), method=method
        )
        assert ans == pytest.approx(8 / 3)

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    @pytest.mark.parametrize(
        "special", [None, float("nan"), Decimal("sNaN"), float("inf")]
    )
    def test_special_edge_weights(self, method, special):
        # Disconnecting edge with special weight raises NetworkXError
        G = nx.path_graph(3)
        G[0][1]["weight"] = special
        G[1][2]["weight"] = 1
        with pytest.raises(nx.NetworkXError, match="Graph is not connected"):
            nx.average_shortest_path_length(G, weight="weight", method=method)

        # Non-bridge chord with special weight is skipped cleanly
        D = nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 1}),
                (0, 2, {"weight": special}),
            ]
        )
        assert nx.average_shortest_path_length(D, weight="weight", method=method) == (
            pytest.approx(1.5)
        )

        # MultiGraph with one special parallel edge and one finite parallel edge
        M = nx.MultiGraph()
        M.add_edge(0, 1, weight=special)
        M.add_edge(0, 1, weight=5)
        M.add_edge(1, 2, weight=2)
        assert nx.average_shortest_path_length(M, weight="weight", method=method) == (
            pytest.approx(28 / 6)
        )

        # MultiGraph where all parallel edges on a bridge are special disconnects graph
        M_disc = nx.MultiGraph()
        M_disc.add_edge(0, 1, weight=special)
        M_disc.add_edge(0, 1, weight=None)
        M_disc.add_edge(1, 2, weight=2)
        with pytest.raises(nx.NetworkXError, match="Graph is not connected"):
            nx.average_shortest_path_length(M_disc, weight="weight", method=method)

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    def test_undirected_asymmetric_callable_weight(self, method):
        G = nx.path_graph(3)
        M = nx.MultiGraph()
        M.add_edge(0, 1, w=1)
        M.add_edge(0, 1, w=10)
        M.add_edge(1, 2, w=1)
        M.add_edge(1, 2, w=10)

        def asym_weight(u, v, d):
            return 1 if u < v else 10

        def multi_weight(u, v, d):
            vals = [a["w"] for a in d.values()]
            return min(vals) if u < v else max(vals)

        ans = nx.average_shortest_path_length(G, weight=asym_weight, method=method)
        assert ans == pytest.approx(44 / 6)
        ans = nx.average_shortest_path_length(M, weight=multi_weight, method=method)
        assert ans == pytest.approx(44 / 6)

        def one_way(u, v, d):
            return 1 if u < v else None

        for graph in (G, M):
            with pytest.raises(nx.NetworkXError, match="Graph is not connected."):
                nx.average_shortest_path_length(graph, weight=one_way, method=method)

    def test_undirected_asymmetric_callable_negative_cycle(self):
        def neg_weight(u, v, d):
            return 5 if u < v else -10

        for graph in (nx.Graph([(0, 1)]), nx.MultiGraph([(0, 1)])):
            with pytest.raises(nx.NetworkXUnbounded):
                nx.average_shortest_path_length(
                    graph, weight=neg_weight, method="bellman-ford"
                )

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    def test_large_finite_float_weights_no_overflow(self, method):
        G = nx.path_graph(3)
        for u, v in G.edges():
            G[u][v]["weight"] = 5e307
        ans = nx.average_shortest_path_length(G, weight="weight", method=method)
        assert math.isfinite(ans)
        assert ans == pytest.approx((4 / 3) * 5e307)

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    def test_exact_decimal_and_fraction_weights(self, method):
        G_dec = nx.path_graph(4)
        for u, v in G_dec.edges():
            G_dec[u][v]["weight"] = Decimal("1.5")
        ans_dec = nx.average_shortest_path_length(G_dec, weight="weight", method=method)
        assert isinstance(ans_dec, Decimal)
        assert ans_dec == Decimal("2.5")

        G_frac = nx.path_graph(4)
        for u, v in G_frac.edges():
            G_frac[u][v]["weight"] = Fraction(1, 3)
        ans_frac = nx.average_shortest_path_length(
            G_frac, weight="weight", method=method
        )
        assert isinstance(ans_frac, Fraction)
        assert ans_frac == Fraction(5, 9)

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    def test_huge_int_and_exact_weights_no_overflow_error(self, method):
        # 10**400 on P_3 must return +inf rather than raising OverflowError.
        G = nx.path_graph(3)
        for u, v in G.edges():
            G[u][v]["weight"] = 10**400
        assert nx.average_shortest_path_length(G, weight="weight", method=method) == (
            math.inf
        )

        # Representable huge int ratio (10**308 on P_3 -> 4/3 * 1e308).
        G_rep = nx.path_graph(3)
        for u, v in G_rep.edges():
            G_rep[u][v]["weight"] = 10**308
        assert nx.average_shortest_path_length(
            G_rep, weight="weight", method=method
        ) == pytest.approx((4 / 3) * 1e308, rel=1e-15)

        # Exact Decimal and Fraction huge weights stay exact.
        G_dec = nx.path_graph(3)
        for u, v in G_dec.edges():
            G_dec[u][v]["weight"] = Decimal("1e400")
        ans_dec = nx.average_shortest_path_length(G_dec, weight="weight", method=method)
        assert isinstance(ans_dec, Decimal)
        assert ans_dec == Decimal("8e400") / 6

        G_frac = nx.path_graph(3)
        for u, v in G_frac.edges():
            G_frac[u][v]["weight"] = Fraction(10**400, 1)
        ans_frac = nx.average_shortest_path_length(
            G_frac, weight="weight", method=method
        )
        assert isinstance(ans_frac, Fraction)
        assert ans_frac == Fraction(4 * 10**400, 3)

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    def test_mixed_extreme_1e308_and_1e_minus308_weights(self, method):
        # Star/tree where power-of-2 rescaling is skipped due to 1e-308 underflow,
        # and 0-1-2 path sum (2e308) overflows float64, yet exact average is 1.0e308.
        G = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (1, 3, {"weight": 1e-308}),
            ]
        )
        ans = nx.average_shortest_path_length(G, weight="weight", method=method)
        assert ans == pytest.approx(1.0e308, rel=1e-15)

        # Negative cycle hidden by float64 cancellation must still be caught.
        G_neg = nx.DiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": -1e308}),
                (2, 0, {"weight": -1e-308}),
            ]
        )
        expected_exc = ValueError if method == "dijkstra" else nx.NetworkXUnbounded
        with pytest.raises(expected_exc):
            nx.average_shortest_path_length(G_neg, weight="weight", method=method)

    def test_average_values_mixed_huge_int_fraction_and_float(self):
        from networkx.algorithms.shortest_paths.generic import _average_values

        assert _average_values([1e308, 2 * 10**308, 10**308], 4) == pytest.approx(
            1.0e308, rel=1e-15
        )
        assert _average_values([2 * 10**308, 1.0, 10**308, 10**308], 4) == (
            pytest.approx(1.0e308, rel=1e-15)
        )
        assert _average_values([1.0, 2 * 10**308, 10**308, 10**308], 4) == (
            pytest.approx(1.0e308, rel=1e-15)
        )
        assert _average_values([10**308, 1.0, 10**308, 10**308], 4) == pytest.approx(
            0.75e308, rel=1e-15
        )
        assert _average_values([1.0, 10**308, 10**308, 10**308], 4) == pytest.approx(
            0.75e308, rel=1e-15
        )
        assert _average_values(
            [1e308, Fraction(2 * 10**308, 1), Fraction(10**308, 1)], 4
        ) == pytest.approx(1.0e308, rel=1e-15)
        assert _average_values([10**400, 1.0], 2) == math.inf
        assert _average_values([1.0, 10**400], 2) == math.inf
        assert _average_values([-(10**400), 1.0], 2) == -math.inf

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    @pytest.mark.parametrize("nodes", [[0, 1, 2, 3], [3, 1, 0, 2]])
    def test_mixed_huge_int_and_float_weights(self, method, nodes):
        G = nx.Graph()
        G.add_nodes_from(nodes)
        G.add_weighted_edges_from([(0, 1, 10**308), (1, 2, 10**308), (1, 3, 1.0)])
        assert nx.average_shortest_path_length(
            G, weight="weight", method=method
        ) == pytest.approx(1.0e308, rel=1e-15)

        G2 = nx.Graph()
        G2.add_nodes_from(nodes)
        G2.add_weighted_edges_from([(0, 1, 10**400), (1, 2, 10**400), (1, 3, 1.0)])
        assert (
            nx.average_shortest_path_length(G2, weight="weight", method=method)
            == math.inf
        )

    @pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "floyd-warshall"])
    @pytest.mark.parametrize("extra_weight", [10**20, Fraction(1, 10**308)])
    def test_mixed_extreme_float_with_large_int_or_fraction_weights(
        self, method, extra_weight
    ):
        G = nx.Graph(
            [
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1e308}),
                (1, 3, {"weight": extra_weight}),
            ]
        )
        assert nx.average_shortest_path_length(
            G, weight="weight", method=method
        ) == pytest.approx(1.0e308, rel=1e-15)


class TestAverageShortestPathLengthNumpy:
    @classmethod
    def setup_class(cls):
        global np
        import pytest

        np = pytest.importorskip("numpy")

    def test_specified_methods_numpy(self):
        G = nx.Graph()
        nx.add_cycle(G, range(7), weight=2)
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall-numpy"
        )
        np.testing.assert_almost_equal(ans, 4)

        G = nx.Graph()
        nx.add_path(G, range(5), weight=2)
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall-numpy"
        )
        np.testing.assert_almost_equal(ans, 4)

    def test_numpy_callable_and_special_weights(self):
        G = nx.path_graph(3)
        G[0][1][None] = 100
        G[1][2][None] = 100
        ans = nx.average_shortest_path_length(
            G, weight=None, method="floyd-warshall-numpy"
        )
        np.testing.assert_almost_equal(ans, 4 / 3)

        C = nx.cycle_graph(4)
        ans = nx.average_shortest_path_length(
            C, weight=lambda u, v, d: 2, method="floyd-warshall-numpy"
        )
        np.testing.assert_almost_equal(ans, 8 / 3)

        with pytest.raises(nx.NetworkXError, match="Graph is not connected"):
            nx.average_shortest_path_length(
                G,
                weight=lambda u, v, d: None if {u, v} == {0, 1} else 1,
                method="floyd-warshall-numpy",
            )

        for special in (None, float("nan"), float("inf")):
            H = nx.path_graph(3)
            H[0][1]["weight"] = special
            H[1][2]["weight"] = 1
            with pytest.raises(nx.NetworkXError, match="Graph is not connected"):
                nx.average_shortest_path_length(
                    H, weight="weight", method="floyd-warshall-numpy"
                )

        ans = nx.average_shortest_path_length(
            G,
            weight=lambda u, v, d: 1 if u < v else 10,
            method="floyd-warshall-numpy",
        )
        np.testing.assert_almost_equal(ans, 44 / 6)

        with pytest.raises(nx.NetworkXError, match="Graph is not connected."):
            nx.average_shortest_path_length(
                G,
                weight=lambda u, v, d: 1 if u < v else None,
                method="floyd-warshall-numpy",
            )

    @pytest.mark.parametrize(
        "method", ["dijkstra", "bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
    )
    @pytest.mark.parametrize(
        ("weight_val", "expected"),
        [
            ("uint8_50", 250 / 3),
            ("uint8_200", 1000 / 3),
            ("int8_30", 50.0),
            ("float16_15000", 25000.0),
        ],
    )
    def test_narrow_numpy_scalar_weights_no_overflow(
        self, method, weight_val, expected
    ):
        val_map = {
            "uint8_50": np.uint8(50),
            "uint8_200": np.uint8(200),
            "int8_30": np.int8(30),
            "float16_15000": np.float16(15000),
        }
        G = nx.path_graph(4)
        for u, v in G.edges():
            G[u][v]["weight"] = val_map[weight_val]
        ans = nx.average_shortest_path_length(G, weight="weight", method=method)
        assert ans == pytest.approx(expected)

    def test_large_finite_float_weights_floyd_warshall_numpy(self):
        G = nx.path_graph(3)
        for u, v in G.edges():
            G[u][v]["weight"] = 5e307
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall-numpy"
        )
        assert math.isfinite(ans)
        assert ans == pytest.approx((4 / 3) * 5e307)

        # Callable returning narrow NumPy scalar
        P4 = nx.path_graph(4)
        ans_call = nx.average_shortest_path_length(
            P4, weight=lambda u, v, d: np.uint8(50), method="dijkstra"
        )
        assert ans_call == pytest.approx(250 / 3)

    @pytest.mark.parametrize(
        ("graph_fn", "n"),
        [(nx.path_graph, 3), (nx.complete_graph, 5)],
    )
    def test_subnormal_float_weights_floyd_warshall_numpy(self, graph_fn, n):
        G = graph_fn(n)
        for u, v in G.edges():
            G[u][v]["weight"] = 5e-324
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall-numpy"
        )
        expected = nx.average_shortest_path_length(
            G, weight="weight", method="dijkstra"
        )
        assert expected == 5e-324
        assert ans == 5e-324

    def test_tiny_normal_float_precision_floyd_warshall_numpy(self):
        G = nx.complete_graph(100)
        for u, v in G.edges():
            G[u][v]["weight"] = 1e-308
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall-numpy"
        )
        assert ans == pytest.approx(1e-308, rel=1e-14, abs=0.0)

    @pytest.mark.parametrize("tiny", [1e-300, 1e-307])
    def test_mixed_extreme_float_weights_floyd_warshall_numpy(self, tiny):
        G = nx.path_graph(3)
        G[0][1]["weight"] = 5e307
        G[1][2]["weight"] = tiny
        ans = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall-numpy"
        )
        assert math.isfinite(ans)
        assert ans == pytest.approx((2 / 3) * 5e307, rel=1e-14)

        K5 = nx.complete_graph(5)
        for u, v in K5.edges():
            K5[u][v]["weight"] = 8e307
        K5[0][1]["weight"] = tiny
        ans_k5 = nx.average_shortest_path_length(
            K5, weight="weight", method="floyd-warshall-numpy"
        )
        assert math.isfinite(ans_k5)
        assert ans_k5 == pytest.approx((18 / 20) * 8e307, rel=1e-14)

    def test_floyd_warshall_numpy_huge_cancelling_and_mixed_extreme_weights(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Cancelling +/-10**400 must return exact 0.0 (no RuntimeWarning or NaN).
            G_cancel = nx.DiGraph(
                [
                    (0, 1, {"weight": 10**400}),
                    (1, 2, {"weight": -(10**400)}),
                    (2, 0, {"weight": 0}),
                ]
            )
            assert (
                nx.average_shortest_path_length(
                    G_cancel, weight="weight", method="floyd-warshall-numpy"
                )
                == 0.0
            )

            # Cancelling +/-10**400 with nonzero residue (+6 -> exact avg 3.0).
            G_res = nx.DiGraph(
                [
                    (0, 1, {"weight": 10**400}),
                    (1, 2, {"weight": -(10**400) + 6}),
                    (2, 0, {"weight": 0}),
                ]
            )
            assert (
                nx.average_shortest_path_length(
                    G_res, weight="weight", method="floyd-warshall-numpy"
                )
                == 3.0
            )

            # Positive 10**400 on P_3 returns +inf without RuntimeWarning.
            G_inf = nx.path_graph(3)
            for u, v in G_inf.edges():
                G_inf[u][v]["weight"] = 10**400
            assert (
                nx.average_shortest_path_length(
                    G_inf, weight="weight", method="floyd-warshall-numpy"
                )
                == math.inf
            )

            # Finite 10**308, Decimal("1e308"), Fraction(10**308) on P_3 -> exact 4/3 * 1e308.
            for w in (10**308, Decimal("1e308"), Fraction(10**308, 1)):
                G_p3 = nx.path_graph(3)
                for u, v in G_p3.edges():
                    G_p3[u][v]["weight"] = w
                ans = nx.average_shortest_path_length(
                    G_p3, weight="weight", method="floyd-warshall-numpy"
                )
                assert isinstance(ans, float)
                assert math.isfinite(ans)
                assert ans == pytest.approx((4 / 3) * 1e308, rel=1e-15)

            # Mixed 1e308 + 1e-308 star/tree -> exact 1.0e308.
            G_mix = nx.Graph(
                [
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": 1e308}),
                    (1, 3, {"weight": 1e-308}),
                ]
            )
            assert nx.average_shortest_path_length(
                G_mix, weight="weight", method="floyd-warshall-numpy"
            ) == pytest.approx(1.0e308, rel=1e-15)

            # Hidden negative cycle with mixed 1e308 + 1e-308 raises NetworkXUnbounded.
            G_neg = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e308}),
                    (1, 2, {"weight": -1e308}),
                    (2, 0, {"weight": -1e-308}),
                ]
            )
            with pytest.raises(nx.NetworkXUnbounded):
                nx.average_shortest_path_length(
                    G_neg, weight="weight", method="floyd-warshall-numpy"
                )

    def test_floyd_warshall_numpy_mixed_huge_int_and_extreme_float_weights(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            for nodes in ([0, 1, 2, 3], [3, 1, 0, 2]):
                G = nx.Graph()
                G.add_nodes_from(nodes)
                G.add_weighted_edges_from(
                    [(0, 1, 10**308), (1, 2, 10**308), (1, 3, 1.0)]
                )
                assert nx.average_shortest_path_length(
                    G, weight="weight", method="floyd-warshall-numpy"
                ) == pytest.approx(1.0e308, rel=1e-15)

                G2 = nx.Graph()
                G2.add_nodes_from(nodes)
                G2.add_weighted_edges_from(
                    [(0, 1, 10**400), (1, 2, 10**400), (1, 3, 1.0)]
                )
                assert (
                    nx.average_shortest_path_length(
                        G2, weight="weight", method="floyd-warshall-numpy"
                    )
                    == math.inf
                )

            for extra_weight in (10**20, Fraction(1, 10**308)):
                G_mix = nx.Graph(
                    [
                        (0, 1, {"weight": 1e308}),
                        (1, 2, {"weight": 1e308}),
                        (1, 3, {"weight": extra_weight}),
                    ]
                )
                assert nx.average_shortest_path_length(
                    G_mix, weight="weight", method="floyd-warshall-numpy"
                ) == pytest.approx(1.0e308, rel=1e-15)


@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.MultiGraph])
@pytest.mark.parametrize("method", ["dijkstra", "bellman-ford"])
def test_shortest_path_target_only_undirected_asymmetric_callable_weight(
    graph_cls, method
):
    G = graph_cls([(0, 1), (1, 2)])

    def asym(u, v, d):
        return 1 if u < v else 10

    assert nx.shortest_path_length(G, target=2, weight=asym, method=method)[0] == 2
    assert nx.shortest_path(G, target=2, weight=asym, method=method)[0] == [0, 1, 2]

    H = graph_cls([(0, 1), (1, 2), (0, 3), (3, 2)])

    def asym_path(u, v, d):
        if (u, v) in {(0, 1), (1, 2)}:
            return 1
        if (u, v) in {(2, 3), (3, 0)}:
            return 2
        return 10

    assert nx.shortest_path(H, target=2, weight=asym_path, method=method)[0] == [
        0,
        1,
        2,
    ]
    assert nx.shortest_path_length(H, target=2, weight=asym_path, method=method)[0] == 2


@pytest.mark.parametrize(
    "method", ["bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
@pytest.mark.parametrize(
    ("kind", "w01", "w12", "w20", "expected"),
    [
        pytest.param("float_1e20", 1e20, 1.0, -1e20, 0.5, id="float_1e20"),
        pytest.param("float_1e308", 1e308, 1.0, -1e308, 0.5, id="float_1e308"),
        pytest.param("int_1e20", 10**20, 1, -(10**20), 0.5, id="int_1e20"),
        pytest.param(
            "decimal_1e30",
            Decimal("1e30"),
            Decimal("1"),
            Decimal("-1e30"),
            Decimal("0.5"),
            id="decimal_1e30",
        ),
        pytest.param(
            "fraction_1e20",
            Fraction(10**20, 1),
            Fraction(1, 1),
            Fraction(-(10**20), 1),
            Fraction(1, 2),
            id="fraction_1e20",
        ),
    ],
)
def test_average_shortest_path_length_catastrophic_cancellation(
    method, kind, w01, w12, w20, expected
):
    import decimal
    import warnings

    if method == "floyd-warshall-numpy":
        pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # DiGraph and MultiDiGraph (with parallel edge + non-negative self-loop)
            for graph_cls in (nx.DiGraph, nx.MultiDiGraph):
                G = graph_cls()
                G.add_edge(0, 1, weight=w01)
                G.add_edge(1, 2, weight=w12)
                G.add_edge(2, 0, weight=w20)
                if graph_cls is nx.MultiDiGraph:
                    G.add_edge(0, 1, weight=w01 + w12 + w12)
                    G.add_edge(0, 0, weight=w12)
                ans = nx.average_shortest_path_length(G, weight="weight", method=method)
                if method == "floyd-warshall-numpy":
                    assert isinstance(ans, float)
                    assert ans == float(expected)
                elif kind == "decimal_1e30":
                    assert isinstance(ans, Decimal)
                    assert ans == expected
                elif kind == "fraction_1e20":
                    assert isinstance(ans, Fraction)
                    assert ans == expected
                else:
                    assert isinstance(ans, float)
                    assert ans == expected

            # Callable weight returning cancelling values
            G_call = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
            w_map = {(0, 1): w01, (1, 2): w12, (2, 0): w20}
            ans_call = nx.average_shortest_path_length(
                G_call,
                weight=lambda u, v, d, wm=w_map: wm[(u, v)],
                method=method,
            )
            if method == "floyd-warshall-numpy":
                assert isinstance(ans_call, float)
                assert ans_call == float(expected)
            elif kind == "decimal_1e30":
                assert isinstance(ans_call, Decimal)
                assert ans_call == expected
            elif kind == "fraction_1e20":
                assert isinstance(ans_call, Fraction)
                assert ans_call == expected
            else:
                assert isinstance(ans_call, float)
                assert ans_call == expected


@pytest.mark.parametrize(
    "method", ["dijkstra", "bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
def test_average_shortest_path_length_cancellation_edge_cases(method):
    import decimal
    import warnings

    if method == "floyd-warshall-numpy":
        pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Residue cancellation with NO small edge: 10**20 + (-(10**20) + 6) + 0
            if method != "dijkstra":
                for w1, w2, w3, exp in (
                    (10**20, -(10**20) + 6, 0, 3.0),
                    (
                        Fraction(10**20, 1),
                        Fraction(-(10**20) + 6, 1),
                        Fraction(0, 1),
                        Fraction(3, 1),
                    ),
                    (
                        Decimal("1000000000000000000000000000000"),
                        Decimal("-999999999999999999999999999994"),
                        Decimal("0"),
                        Decimal("3"),
                    ),
                ):
                    G_res = nx.DiGraph(
                        [
                            (0, 1, {"weight": w1}),
                            (1, 2, {"weight": w2}),
                            (2, 0, {"weight": w3}),
                        ]
                    )
                    ans = nx.average_shortest_path_length(
                        G_res, weight="weight", method=method
                    )
                    if method == "floyd-warshall-numpy":
                        assert isinstance(ans, float)
                        assert ans == float(exp)
                    elif isinstance(exp, Decimal):
                        assert isinstance(ans, Decimal)
                        assert ans == exp
                    elif isinstance(exp, Fraction):
                        assert isinstance(ans, Fraction)
                        assert ans == exp
                    else:
                        assert ans == exp

            # Hidden negative cycle under cancellation:
            # dijkstra -> ValueError; other weighted methods -> NetworkXUnbounded
            G_neg = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e20}),
                    (1, 2, {"weight": -1.0}),
                    (2, 0, {"weight": -1e20}),
                ]
            )
            expected_exc = ValueError if method == "dijkstra" else nx.NetworkXUnbounded
            with pytest.raises(expected_exc):
                nx.average_shortest_path_length(G_neg, weight="weight", method=method)

            # Undirected Graph & MultiGraph with cancelling negative edge
            for graph_cls in (nx.Graph, nx.MultiGraph):
                UG = graph_cls()
                UG.add_edge(0, 1, weight=1e20)
                UG.add_edge(1, 2, weight=-1e20)
                UG.add_edge(2, 0, weight=1.0)
                with pytest.raises(expected_exc):
                    nx.average_shortest_path_length(UG, weight="weight", method=method)

            # Disconnected graph with cancelling weights raises NetworkXError
            G_disc = nx.DiGraph(
                [
                    (0, 1, {"weight": 1e20}),
                    (1, 2, {"weight": 1.0}),
                    (2, 0, {"weight": -1e20}),
                ]
            )
            G_disc.add_node(3)
            with pytest.raises(nx.NetworkXError):
                nx.average_shortest_path_length(G_disc, weight="weight", method=method)


def test_average_values_cancellation_and_decimal_trap():
    import decimal

    from networkx.algorithms.shortest_paths.generic import _average_values

    assert _average_values([1e20, 1.0, -1e20], 2) == 0.5
    assert _average_values([1e308, 1e308, -1e308, 1.0], 2) == pytest.approx(
        0.5e308, rel=1e-15
    )
    assert _average_values([1e308, 1.0, -1e308], 2) == 0.5
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        ans = _average_values([Decimal("1e30"), Decimal("1"), Decimal("-1e30")], 2)
        assert isinstance(ans, Decimal)
        assert ans == Decimal("0.5")
        ans2 = _average_values(
            [
                Decimal("1000000000000000000000000000000"),
                Decimal("-999999999999999999999999999994"),
            ],
            2,
        )
        assert isinstance(ans2, Decimal)
        assert ans2 == Decimal("3")


@pytest.mark.parametrize(
    "method", ["bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
def test_average_shortest_path_length_random_signed_johnson_no_exact_fallback(
    monkeypatch, method
):
    from random import Random

    if method == "floyd-warshall-numpy":
        pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import generic

    orig_exact = generic._average_shortest_path_length_exact_fraction
    exact_calls = 0

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    monkeypatch.setattr(
        generic, "_average_shortest_path_length_exact_fraction", _spy_exact
    )

    rng = Random(53)
    for _ in range(50):
        n = rng.randint(5, 10)
        pot = [rng.uniform(0.1, 10.0) for _ in range(n)]
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for u in range(n):
            v_next = (u + 1) % n
            G.add_edge(u, v_next, weight=rng.uniform(0.1, 10.0) + pot[u] - pot[v_next])
            for v in range(n):
                if u != v and v != v_next and rng.random() < 0.45:
                    G.add_edge(u, v, weight=rng.uniform(0.1, 10.0) + pot[u] - pot[v])
        nx.average_shortest_path_length(G, weight="weight", method=method)

    assert exact_calls == 0


@pytest.mark.parametrize(
    "method", ["bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
def test_aspl_decimal_zero_mixed_cancelling_ints(method):
    import decimal
    import warnings

    from networkx.algorithms.shortest_paths.generic import _average_values

    if method == "floyd-warshall-numpy":
        pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            avg_val = _average_values([10**30, Decimal("0"), 1, -(10**30)], 2)
            assert isinstance(avg_val, Decimal)
            assert avg_val == Decimal("0.5")

            G1 = nx.DiGraph(
                [
                    (0, 1, {"weight": 10**30}),
                    (1, 2, {"weight": Decimal("0")}),
                    (2, 3, {"weight": 1}),
                    (3, 0, {"weight": -(10**30)}),
                ]
            )
            ans1 = nx.average_shortest_path_length(G1, weight="weight", method=method)
            if method == "floyd-warshall-numpy":
                assert isinstance(ans1, float)
                assert ans1 == 0.5
            else:
                assert isinstance(ans1, Decimal)
                assert ans1 == Decimal("0.5")

            G2 = nx.DiGraph(
                [
                    (0, 1, {"weight": 10**30}),
                    (1, 2, {"weight": Decimal("0")}),
                    (2, 0, {"weight": -(10**30) + 6}),
                ]
            )
            ans2 = nx.average_shortest_path_length(G2, weight="weight", method=method)
            if method == "floyd-warshall-numpy":
                assert isinstance(ans2, float)
                assert ans2 == 3.0
            else:
                assert isinstance(ans2, Decimal)
                assert ans2 == Decimal("3")


@pytest.mark.parametrize(
    "method", ["bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
def test_aspl_illegal_mixed_decimal_float_and_fraction_raises(method):
    import decimal

    if method == "floyd-warshall-numpy":
        pytest.importorskip("numpy")

    G_df = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1e30")}),
            (1, 2, {"weight": Decimal("1")}),
            (2, 0, {"weight": Decimal("-1e30")}),
            (0, 2, {"weight": 1e31}),
        ]
    )
    with pytest.raises(TypeError):
        nx.average_shortest_path_length(G_df, weight="weight", method=method)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        expected_exc = decimal.FloatOperation if method == "bellman-ford" else TypeError
        with pytest.raises(expected_exc):
            nx.average_shortest_path_length(G_df, weight="weight", method=method)

    G_dq = nx.DiGraph(
        [
            (0, 1, {"weight": Decimal("1e30")}),
            (1, 2, {"weight": Decimal("1")}),
            (2, 0, {"weight": Decimal("-1e30")}),
            (0, 2, {"weight": Fraction(10**31, 1)}),
        ]
    )
    if method == "floyd-warshall-numpy":
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            ans = nx.average_shortest_path_length(G_dq, weight="weight", method=method)
            assert isinstance(ans, float)
            assert ans == 0.5
    else:
        with pytest.raises(TypeError):
            nx.average_shortest_path_length(G_dq, weight="weight", method=method)
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            with pytest.raises(TypeError):
                nx.average_shortest_path_length(G_dq, weight="weight", method=method)


@pytest.mark.parametrize(
    "method", ["bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
def test_aspl_extreme_scale_ratio_no_inf_gt_inf(method):
    import warnings

    if method == "floyd-warshall-numpy":
        pytest.importorskip("numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # cancel_scale=1e308, min_pos=1e298, n=100 triggers inf > inf in product form
        G = nx.DiGraph()
        G.add_nodes_from(range(100))
        for i in range(100):
            G.add_edge(i, (i + 1) % 100, weight=1e298)
        G[0][1]["weight"] = 1e308
        G[2][3]["weight"] = -1e308

        ans = nx.average_shortest_path_length(G, weight="weight", method=method)
        assert ans == 4.9e299

        # Subnormal safety: 1e-305 + 5e-324 + (-1e-305)
        G_sub = nx.DiGraph(
            [
                (0, 1, {"weight": 1e-305}),
                (1, 2, {"weight": 5e-324}),
                (2, 0, {"weight": -1e-305}),
            ]
        )
        ans_sub = nx.average_shortest_path_length(G_sub, weight="weight", method=method)
        assert ans_sub == 5e-324 / 2


@pytest.mark.parametrize(
    "method", ["bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
def test_aspl_extreme_exponent_decimal_cancellation(method):
    import decimal
    import warnings

    if method == "floyd-warshall-numpy":
        pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            G = nx.DiGraph(
                [
                    (0, 1, {"weight": Decimal("1e50000")}),
                    (1, 2, {"weight": Decimal("1")}),
                    (2, 0, {"weight": Decimal("-1e50000")}),
                ]
            )
            ans = nx.average_shortest_path_length(G, weight="weight", method=method)
            if method == "floyd-warshall-numpy":
                assert isinstance(ans, float)
                assert ans == 0.5
            else:
                assert isinstance(ans, Decimal)
                assert ans == Decimal("0.5")

            G_neg = nx.DiGraph(
                [
                    (0, 1, {"weight": Decimal("1e50000")}),
                    (1, 2, {"weight": Decimal("-1")}),
                    (2, 0, {"weight": Decimal("-1e50000")}),
                ]
            )
            with pytest.raises(nx.NetworkXUnbounded):
                nx.average_shortest_path_length(G_neg, weight="weight", method=method)


def test_average_values_streaming_o1_memory_and_exactness():
    import decimal
    import tracemalloc

    from networkx.algorithms.shortest_paths.generic import _average_values

    # Streaming float, int, Decimal, and Fraction generators must stay O(1) memory.
    n_items = 200_000
    tracemalloc.start()
    avg_f = _average_values((float(i % 97) * 0.5 for i in range(n_items)), n_items)
    _, peak_f = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_f < 1_000_000
    expected_f = sum(float(i % 97) * 0.5 for i in range(n_items)) / n_items
    assert math.isclose(avg_f, expected_f, rel_tol=1e-15, abs_tol=0.0)

    tracemalloc.start()
    avg_i = _average_values((i % 97 for i in range(n_items)), n_items)
    _, peak_i = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_i < 1_000_000
    assert avg_i == sum(i % 97 for i in range(n_items)) / n_items

    n_exact = 50_000
    tracemalloc.start()
    avg_d = _average_values((Decimal("1.5") for _ in range(n_exact)), n_exact)
    _, peak_d = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_d < 1_000_000
    assert isinstance(avg_d, Decimal) and avg_d == Decimal("1.5")

    tracemalloc.start()
    avg_q = _average_values((Fraction(1, 3) for _ in range(n_exact)), n_exact)
    _, peak_q = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_q < 1_000_000
    assert isinstance(avg_q, Fraction) and avg_q == Fraction(1, 3)

    # average_shortest_path_length on cycle_graph(300) must stay O(V), not O(V^2).
    for wval, expected in (
        (1.5, 1.5 * 300 * 300 / (4 * 299)),
        (1, 300 * 300 / (4 * 299)),
        (Decimal("1.5"), Decimal("1.5") * (300 * 300) / (4 * 299)),
    ):
        G = nx.cycle_graph(300)
        for u, v in G.edges():
            G[u][v]["weight"] = wval
        tracemalloc.start()
        ans = nx.average_shortest_path_length(G, weight="weight", method="dijkstra")
        _, peak_g = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak_g < 1_000_000
        if isinstance(expected, Decimal):
            assert isinstance(ans, Decimal) and ans == expected
        else:
            assert math.isclose(ans, expected, rel_tol=1e-15, abs_tol=0.0)

    # Single-pass generators with cancellation, overflow, nonfinite, and type errors.
    assert _average_values(iter([1e20, 1.0, -1e20]), 2) == 0.5
    assert _average_values(iter([1e308, 1e308, -1e308, 1.0]), 2) == pytest.approx(
        0.5e308, rel=1e-15
    )
    assert _average_values(iter([1e308, 1.0, -1e308]), 2) == 0.5
    assert _average_values(
        iter([1e308, Fraction(2 * 10**308, 1), Fraction(10**308, 1)]), 4
    ) == pytest.approx(1.0e308, rel=1e-15)
    assert _average_values(iter([math.inf, 1.0]), 2) == math.inf
    assert _average_values(iter([-math.inf, 1.0]), 2) == -math.inf
    assert math.isnan(_average_values(iter([math.inf, -math.inf]), 2))
    assert math.isnan(_average_values(iter([math.nan, 1.0]), 2))

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        ans_ext = _average_values(
            iter([Decimal("1e50000"), Decimal("1"), Decimal("-1e50000")]), 2
        )
        assert isinstance(ans_ext, Decimal) and ans_ext == Decimal("0.5")
        ans_mix = _average_values(iter([10**30, Decimal("0"), 1, -(10**30)]), 2)
        assert isinstance(ans_mix, Decimal) and ans_mix == Decimal("0.5")
        with pytest.raises(TypeError):
            _average_values(iter([Decimal("1"), 1.0]), 2)
        with pytest.raises(TypeError):
            _average_values(iter([Decimal("1"), Fraction(1, 2)]), 2)


def test_average_shortest_path_length_numpy_avoids_ravel_tolist_spike():
    import tracemalloc

    pytest.importorskip("numpy")

    G = nx.cycle_graph(400)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.5
    tracemalloc.start()
    ans = nx.average_shortest_path_length(
        G, weight="weight", method="floyd-warshall-numpy"
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # A is 400x400 float64 (~1.28 MB); avoiding A.ravel().tolist() prevents ~6+ MB spike.
    assert peak < 4_000_000
    assert math.isclose(ans, 1.5 * 400 * 400 / (4 * 399), rel_tol=1e-15, abs_tol=0.0)


@pytest.mark.parametrize("kind", ["dec_dyadic", "dec_2dp", "frac_dyadic", "frac_small"])
def test_aspl_signed_ordinary_decimal_and_fraction_fast_path(monkeypatch, kind):
    import decimal
    from random import Random

    pytest.importorskip("numpy")
    from networkx.algorithms.shortest_paths import dense, generic

    def _forbid_exact(*args, **kwargs):
        raise AssertionError("unexpected exact fallback on ordinary signed weights")

    monkeypatch.setattr(
        generic, "_average_shortest_path_length_exact_fraction", _forbid_exact
    )
    monkeypatch.setattr(dense, "floyd_warshall_predecessor_and_distance", _forbid_exact)

    rng = Random(77)
    n = 15
    pot = [rng.randint(-5, 5) for _ in range(n)]
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u in range(n):
        v_next = (u + 1) % n
        targets = [v_next] + [
            x for x in range(n) if x != u and x != v_next and rng.random() < 0.35
        ]
        for v in targets:
            b = rng.randint(1, 6) + pot[u] - pot[v]
            if kind == "dec_dyadic":
                w = Decimal(b) / Decimal(2)
            elif kind == "dec_2dp":
                w = Decimal(b * 10 + rng.randint(1, 9)) / Decimal(10)
            elif kind == "frac_dyadic":
                w = Fraction(b, 2)
            else:
                w = Fraction(b * 3 + rng.randint(1, 2), 3)
            G.add_edge(u, v, weight=w)

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        ans_np = nx.average_shortest_path_length(
            G, weight="weight", method="floyd-warshall-numpy"
        )
    ans_bf = nx.average_shortest_path_length(G, weight="weight", method="bellman-ford")
    assert isinstance(ans_np, float)
    if kind in ("dec_dyadic", "frac_dyadic"):
        assert ans_np == float(ans_bf)
    else:
        assert math.isclose(ans_np, float(ans_bf), rel_tol=1e-13, abs_tol=0.0)


def test_aspl_signed_lossy_decimal_and_fraction_still_exact():
    import decimal

    pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # High-precision Decimal residue cancellation (17 digits > float64 15-digit span)
        G_dec = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("1.0000000000000001")}),
                (1, 2, {"weight": Decimal("-1.0")}),
                (2, 0, {"weight": Decimal("0")}),
            ]
        )
        ans_dec = nx.average_shortest_path_length(
            G_dec, weight="weight", method="floyd-warshall-numpy"
        )
        assert math.isclose(ans_dec, 0.5e-16, rel_tol=1e-15, abs_tol=0.0)

        # Large-numerator Fraction residue cancellation
        G_frac = nx.DiGraph(
            [
                (0, 1, {"weight": Fraction(10**14, 3)}),
                (1, 2, {"weight": Fraction(-(10**14) + 3, 3)}),
                (2, 0, {"weight": Fraction(0, 1)}),
            ]
        )
        ans_frac = nx.average_shortest_path_length(
            G_frac, weight="weight", method="floyd-warshall-numpy"
        )
        assert ans_frac == 0.5


def test_aspl_signed_multi_denom_frac_14digit_dec_and_mixed_float_frac():
    import decimal

    pytest.importorskip("numpy")

    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True

        # Blocker 1A: multi-denominator Fraction catastrophic cancellation
        G_1a = nx.DiGraph(
            [
                (0, 1, {"weight": Fraction(1, 2_000_000_001)}),
                (1, 2, {"weight": Fraction(1, 2_000_000_003)}),
                (2, 3, {"weight": Fraction(-1, 1_000_000_001)}),
                (3, 0, {"weight": Fraction(0, 1)}),
            ]
        )
        ans_1a = nx.average_shortest_path_length(
            G_1a, weight="weight", method="floyd-warshall-numpy"
        )
        exp_1a = float(
            nx.average_shortest_path_length(
                G_1a, weight="weight", method="bellman-ford"
            )
        )
        assert math.isclose(ans_1a, exp_1a, rel_tol=1e-14, abs_tol=0.0)

        # Blocker 1B: 4-edge Fraction finite-difference cancellation
        k = 1_000_000
        G_1b = nx.DiGraph(
            [
                (0, 1, {"weight": Fraction(1, k)}),
                (1, 2, {"weight": Fraction(-3, k + 1)}),
                (2, 3, {"weight": Fraction(3, k + 2)}),
                (3, 4, {"weight": Fraction(-1, k + 3)}),
                (4, 0, {"weight": Fraction(0, 1)}),
            ]
        )
        ans_1b = nx.average_shortest_path_length(
            G_1b, weight="weight", method="floyd-warshall-numpy"
        )
        exp_1b = float(
            nx.average_shortest_path_length(
                G_1b, weight="weight", method="bellman-ford"
            )
        )
        assert math.isclose(ans_1b, exp_1b, rel_tol=1e-14, abs_tol=0.0)

        # Blocker 2A & 2B: 14-digit Decimal residue cancellation
        G_2a = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("9.9999999999999")}),
                (1, 2, {"weight": Decimal("-9.9999999999998")}),
                (2, 0, {"weight": Decimal("0")}),
            ]
        )
        ans_2a = nx.average_shortest_path_length(
            G_2a, weight="weight", method="floyd-warshall-numpy"
        )
        assert math.isclose(ans_2a, 5e-14, rel_tol=1e-14, abs_tol=0.0)

        G_2b = nx.DiGraph(
            [
                (0, 1, {"weight": Decimal("9999999999999.1")}),
                (1, 2, {"weight": Decimal("-9999999999999.0")}),
                (2, 0, {"weight": Decimal("0")}),
            ]
        )
        ans_2b = nx.average_shortest_path_length(
            G_2b, weight="weight", method="floyd-warshall-numpy"
        )
        assert math.isclose(ans_2b, 0.05, rel_tol=1e-14, abs_tol=0.0)

    # Blocker 3: signed mixed float + Fraction cancellation
    G_3 = nx.DiGraph(
        [
            (0, 1, {"weight": Fraction(1, 3)}),
            (1, 2, {"weight": -float(Fraction(1, 3))}),
            (2, 0, {"weight": 0.0}),
        ]
    )
    ans_3 = nx.average_shortest_path_length(
        G_3, weight="weight", method="floyd-warshall-numpy"
    )
    exp_3 = float((Fraction(1, 3) + Fraction(-float(Fraction(1, 3)))) / 2)
    assert math.isclose(ans_3, exp_3, rel_tol=1e-14, abs_tol=0.0)


def test_average_values_flush_to_other_handles_fsum_overflow():
    import sys

    from networkx.algorithms.shortest_paths.generic import _average_values

    class _CustomScalar:
        def __init__(self, val):
            self.val = val

        def __radd__(self, other):
            return _CustomScalar(other + self.val)

        def __add__(self, other):
            return _CustomScalar(self.val + other)

        def __truediv__(self, other):
            return self.val / other

    # Two floats whose pairwise sum stays finite (hi=DBL_MAX, lo=1e292)
    # but math.fsum([lo, hi]) raises OverflowError inside _flush_to_other.
    vals = [sys.float_info.max, 1e292, _CustomScalar(0.0)]
    res = _average_values(iter(vals), 2)
    assert math.isinf(res) and res > 0
