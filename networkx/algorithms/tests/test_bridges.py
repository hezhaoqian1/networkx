"""Unit tests for bridge-finding algorithms."""

import pytest

import networkx as nx


class TestBridges:
    """Unit tests for the bridge-finding function."""

    def test_single_bridge(self):
        edges = [
            # DFS tree edges.
            (1, 2),
            (2, 3),
            (3, 4),
            (3, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (5, 9),
            (9, 10),
            # Nontree edges.
            (1, 3),
            (1, 4),
            (2, 5),
            (5, 10),
            (6, 8),
        ]
        G = nx.Graph(edges)
        source = 1
        bridges = list(nx.bridges(G, source))
        assert bridges == [(5, 6)]

    def test_barbell_graph(self):
        # The (3, 0) barbell graph has two triangles joined by a single edge.
        G = nx.barbell_graph(3, 0)
        source = 0
        bridges = list(nx.bridges(G, source))
        assert bridges == [(2, 3)]

    def test_multiedge_bridge(self):
        edges = [
            (0, 1),
            (0, 2),
            (1, 2),
            (1, 2),
            (2, 3),
            (3, 4),
            (3, 4),
        ]
        G = nx.MultiGraph(edges)
        assert list(nx.bridges(G)) == [(2, 3)]


class TestHasBridges:
    """Unit tests for the has bridges function."""

    def test_single_bridge(self):
        edges = [
            # DFS tree edges.
            (1, 2),
            (2, 3),
            (3, 4),
            (3, 5),
            (5, 6),  # The only bridge edge
            (6, 7),
            (7, 8),
            (5, 9),
            (9, 10),
            # Nontree edges.
            (1, 3),
            (1, 4),
            (2, 5),
            (5, 10),
            (6, 8),
        ]
        G = nx.Graph(edges)
        assert nx.has_bridges(G)  # Default root
        assert nx.has_bridges(G, root=1)  # arbitrary root in G

    def test_has_bridges_raises_root_not_in_G(self):
        G = nx.Graph()
        G.add_nodes_from([1, 2, 3])
        with pytest.raises(nx.NodeNotFound):
            nx.has_bridges(G, root=6)

    def test_multiedge_bridge(self):
        edges = [
            (0, 1),
            (0, 2),
            (1, 2),
            (1, 2),
            (2, 3),
            (3, 4),
            (3, 4),
        ]
        G = nx.MultiGraph(edges)
        assert nx.has_bridges(G)
        # Make every edge a multiedge
        G.add_edges_from([(0, 1), (0, 2), (2, 3)])
        assert not nx.has_bridges(G)

    def test_bridges_multiple_components(self):
        G = nx.Graph()
        nx.add_path(G, [0, 1, 2])  # One connected component
        nx.add_path(G, [4, 5, 6])  # Another connected component
        assert list(nx.bridges(G, root=4)) == [(4, 5), (5, 6)]


class TestLocalBridges:
    """Unit tests for the local_bridge function."""

    @classmethod
    def setup_class(cls):
        cls.BB = nx.barbell_graph(4, 0)
        cls.square = nx.cycle_graph(4)
        cls.tri = nx.cycle_graph(3)

    def test_nospan(self):
        expected = {(3, 4), (4, 3)}
        assert next(nx.local_bridges(self.BB, with_span=False)) in expected
        assert set(nx.local_bridges(self.square, with_span=False)) == self.square.edges
        assert list(nx.local_bridges(self.tri, with_span=False)) == []

    def test_no_weight(self):
        inf = float("inf")
        expected = {(3, 4, inf), (4, 3, inf)}
        assert next(nx.local_bridges(self.BB)) in expected
        expected = {(u, v, 3) for u, v in self.square.edges}
        assert set(nx.local_bridges(self.square)) == expected
        assert list(nx.local_bridges(self.tri)) == []

    def test_weight(self):
        inf = float("inf")
        G = self.square.copy()

        G.edges[1, 2]["weight"] = 2
        expected = {(u, v, 5 - wt) for u, v, wt in G.edges(data="weight", default=1)}
        assert set(nx.local_bridges(G, weight="weight")) == expected

        expected = {(u, v, 6) for u, v in G.edges}
        lb = nx.local_bridges(G, weight=lambda u, v, d: 2)
        assert set(lb) == expected

    def test_selfloops(self):
        inf = float("inf")
        G1 = nx.Graph([(0, 0), (0, 1)])
        assert {frozenset(e) for e in nx.local_bridges(G1, with_span=False)} == {
            frozenset((0, 1))
        }
        res1 = list(nx.local_bridges(G1, with_span=True))
        assert len(res1) == 1
        assert frozenset(res1[0][:2]) == frozenset((0, 1))
        assert res1[0][2] == inf

        G2 = nx.Graph([(0, 1), (1, 2), (1, 1)])
        assert {frozenset(e) for e in nx.local_bridges(G2, with_span=False)} == {
            frozenset((0, 1)),
            frozenset((1, 2)),
        }
        res2 = list(nx.local_bridges(G2, with_span=True))
        assert {(frozenset((u, v)), span) for u, v, span in res2} == {
            (frozenset((0, 1)), inf),
            (frozenset((1, 2)), inf),
        }

        # Isolated self-loop must never be yielded
        G3 = nx.Graph([(0, 0)])
        assert list(nx.local_bridges(G3, with_span=False)) == []
        assert list(nx.local_bridges(G3, with_span=True)) == []

    def test_weight_none_ignores_none_edge_attr(self):
        G = nx.cycle_graph(4)
        G.edges[0, 1][None] = 99
        expected = {(u, v, 3) for u, v in G.edges}
        assert set(nx.local_bridges(G, with_span=True, weight=None)) == expected

    def test_with_span_truthy_and_falsy(self):
        expected_with_span = {(u, v, 3) for u, v in self.square.edges}
        assert set(nx.local_bridges(self.square, with_span=1)) == expected_with_span
        assert set(nx.local_bridges(self.square, with_span=0)) == self.square.edges

        np = pytest.importorskip("numpy")
        assert (
            set(nx.local_bridges(self.square, with_span=np.bool_(True)))
            == expected_with_span
        )
        assert (
            set(nx.local_bridges(self.square, with_span=np.bool_(False)))
            == self.square.edges
        )

    def test_graph_types_not_implemented(self):
        DG = nx.DiGraph([(0, 1), (1, 2)])
        MG = nx.MultiGraph([(0, 1), (1, 2)])
        MDG = nx.MultiDiGraph([(0, 1), (1, 2)])
        for invalid in (DG, DG.reverse(copy=False), MG, MDG):
            with pytest.raises(nx.NetworkXNotImplemented):
                nx.local_bridges(invalid)

    def test_negative_selfloops_ignored(self):
        inf = float("inf")
        G = nx.cycle_graph(4)
        for u, v in G.edges():
            G[u][v]["weight"] = 1
        G.add_edge(0, 0, weight=-3)
        G.add_edge(2, 2, weight=-1)
        G.add_edge(10, 11, weight=2)
        G.add_edge(10, 10, weight=-5)

        expected = {
            (frozenset((0, 1)), 3),
            (frozenset((1, 2)), 3),
            (frozenset((2, 3)), 3),
            (frozenset((3, 0)), 3),
            (frozenset((10, 11)), inf),
        }
        res_attr = list(nx.local_bridges(G, with_span=True, weight="weight"))
        assert {(frozenset((u, v)), span) for u, v, span in res_attr} == expected

        def safe_weight(u, v, d):
            assert u != v
            return d.get("weight", 1)

        res_fn = list(nx.local_bridges(G, with_span=True, weight=safe_weight))
        assert {(frozenset((u, v)), span) for u, v, span in res_fn} == expected

        # Subgraph view and undirected view preserve behavior
        sub = G.subgraph([0, 1, 2, 3])
        res_sub = list(nx.local_bridges(sub, with_span=True, weight="weight"))
        assert {(frozenset((u, v)), span) for u, v, span in res_sub} == {
            (e, s) for e, s in expected if s == 3
        }
        DG = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0), (2, 2)])
        for u, v in DG.edges():
            DG[u][v]["weight"] = -1 if u == v else 1
        res_view = list(
            nx.local_bridges(
                DG.to_undirected(as_view=True), with_span=True, weight="weight"
            )
        )
        assert {(frozenset((u, v)), span) for u, v, span in res_view} == {
            (e, s) for e, s in expected if s == 3
        }

    def test_negative_non_loop_weights_raise(self):
        # Negative edge hidden behind high-weight prefix inside triangles
        G = nx.Graph()
        G.add_edge(0, 1, weight=1)
        G.add_edge(0, 2, weight=1)
        G.add_edge(2, 3, weight=1)
        G.add_edge(3, 1, weight=1)
        G.add_edge(0, 4, weight=10)
        G.add_edge(4, 5, weight=-20)
        G.add_edge(5, 0, weight=10)
        G.add_edge(5, 1, weight=10)
        G.add_edge(4, 1, weight=10)

        with pytest.raises(ValueError, match="negative weights"):
            next(nx.local_bridges(G, with_span=True, weight="weight"))
        with pytest.raises(ValueError, match="negative weights"):
            list(
                nx.local_bridges(
                    G, with_span=True, weight=lambda u, v, d: d.get("weight", 1)
                )
            )

        # Asymmetric callable returning a negative weight in one direction
        C4 = nx.cycle_graph(4)
        with pytest.raises(ValueError, match="negative weights"):
            list(
                nx.local_bridges(
                    C4, with_span=True, weight=lambda u, v, d: -1 if u > v else 1
                )
            )

        # Asymmetric UnionAdjacency view (DG.to_undirected(as_view=True)):
        # Pass backend="networkx" so test-backend conversion does not
        # materialize a symmetric Graph copy that drops the reverse edge dict.
        # 1. Reverse negative edge hidden behind triangle prefix (silent wrong span)
        DG_hidden = nx.DiGraph()
        DG_hidden.add_edge(0, 1, weight=1)
        DG_hidden.add_edge(0, 2, weight=1)
        DG_hidden.add_edge(2, 3, weight=1)
        DG_hidden.add_edge(3, 1, weight=1)
        DG_hidden.add_edge(0, 4, weight=10)
        DG_hidden.add_edge(4, 5, weight=10)
        DG_hidden.add_edge(5, 4, weight=-20)
        DG_hidden.add_edge(5, 0, weight=10)
        DG_hidden.add_edge(5, 1, weight=10)
        DG_hidden.add_edge(4, 1, weight=10)
        U_hidden = DG_hidden.to_undirected(as_view=True)
        for wt in ("weight", lambda u, v, d: d.get("weight", 1)):
            with pytest.raises(ValueError, match="negative weights"):
                next(
                    nx.local_bridges(
                        U_hidden, with_span=True, weight=wt, backend="networkx"
                    )
                )

        # 2. Reverse negative edge on first local bridge (must not partially yield)
        DG_partial = nx.DiGraph()
        DG_partial.add_edge(0, 1, weight=1)
        DG_partial.add_edge(1, 0, weight=-5)
        DG_partial.add_edge(1, 2, weight=1)
        DG_partial.add_edge(2, 3, weight=1)
        DG_partial.add_edge(3, 0, weight=1)
        U_partial = DG_partial.to_undirected(as_view=True)
        for wt in ("weight", lambda u, v, d: d.get("weight", 1)):
            with pytest.raises(ValueError, match="negative weights"):
                next(
                    nx.local_bridges(
                        U_partial, with_span=True, weight=wt, backend="networkx"
                    )
                )

        # Negative edge in a disconnected component also raises when computing spans
        G_disc = nx.cycle_graph(4)
        G_disc.add_edge(10, 11, weight=-1)
        with pytest.raises(ValueError, match="negative weights"):
            list(nx.local_bridges(G_disc, with_span=True, weight="weight"))

        # Filtering out the negative edge via subgraph_view succeeds
        view = nx.subgraph_view(G, filter_edge=lambda u, v: {u, v} != {4, 5})
        res_view = list(nx.local_bridges(view, with_span=True, weight="weight"))
        assert {(frozenset((u, v)), span) for u, v, span in res_view} == {
            (frozenset((0, 2)), 3),
            (frozenset((2, 3)), 3),
            (frozenset((1, 3)), 3),
        }

        # with_span=False and weight=None do not inspect edge weights
        assert {
            frozenset(e) for e in nx.local_bridges(G, with_span=False, weight="weight")
        } == {frozenset((0, 2)), frozenset((2, 3)), frozenset((1, 3))}
        assert {
            (frozenset((u, v)), span)
            for u, v, span in nx.local_bridges(G, with_span=True, weight=None)
        } == {
            (frozenset((0, 2)), 3),
            (frozenset((2, 3)), 3),
            (frozenset((1, 3)), 3),
        }

        # Negative infinity and NumPy negative scalar
        G_ninf = nx.cycle_graph(4)
        G_ninf[1][2]["weight"] = float("-inf")
        with pytest.raises(ValueError, match="negative weights"):
            list(nx.local_bridges(G_ninf, with_span=True, weight="weight"))

        np = pytest.importorskip("numpy")
        G_np = nx.cycle_graph(4)
        G_np[1][2]["weight"] = np.float32(-1.0)
        with pytest.raises(ValueError, match="negative weights"):
            list(nx.local_bridges(G_np, with_span=True, weight="weight"))

    def test_zero_none_and_nan_weights(self):
        import decimal
        from decimal import Decimal

        inf = float("inf")
        G_zero = nx.cycle_graph(4)
        G_zero[0][1]["weight"] = 0
        G_zero[1][2]["weight"] = -0.0
        G_zero[2][3]["weight"] = 2
        G_zero[3][0]["weight"] = 0
        assert {
            (frozenset((u, v)), span)
            for u, v, span in nx.local_bridges(G_zero, with_span=True, weight="weight")
        } == {
            (frozenset((0, 1)), 2),
            (frozenset((1, 2)), 2),
            (frozenset((2, 3)), 0),
            (frozenset((3, 0)), 2),
        }

        # Callable returning None hides edge even if stored attribute is negative
        G_hide = nx.cycle_graph(4)
        G_hide[1][2]["weight"] = -10
        res_hide = list(
            nx.local_bridges(
                G_hide,
                with_span=True,
                weight=lambda u, v, d: None if d.get("weight", 1) < 0 else 1,
            )
        )
        assert {(frozenset((u, v)), span) for u, v, span in res_hide} == {
            (frozenset((0, 1)), inf),
            (frozenset((1, 2)), 3),
            (frozenset((2, 3)), inf),
            (frozenset((3, 0)), inf),
        }

        # NaN (float, Decimal NaN, Decimal sNaN) skipped cleanly without raising
        for nan_val in (float("nan"), Decimal("NaN"), Decimal("sNaN")):
            G_nan = nx.cycle_graph(4)
            for u, v in G_nan.edges():
                G_nan[u][v]["weight"] = (
                    Decimal("1") if isinstance(nan_val, Decimal) else 1
                )
            G_nan[1][2]["weight"] = nan_val
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                res_nan = list(nx.local_bridges(G_nan, with_span=True, weight="weight"))
            assert {(frozenset((u, v)), span) for u, v, span in res_nan} == {
                (frozenset((0, 1)), inf),
                (
                    frozenset((1, 2)),
                    Decimal("3") if isinstance(nan_val, Decimal) else 3,
                ),
                (frozenset((2, 3)), inf),
                (frozenset((3, 0)), inf),
            }
