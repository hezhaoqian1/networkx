"""
Tests for closeness centrality.
"""

import pytest

import networkx as nx


@pytest.fixture()
def undirected_G():
    G = nx.fast_gnp_random_graph(n=100, p=0.6, seed=123)
    cc = nx.closeness_centrality(G)
    return G, cc


@pytest.mark.parametrize("precompute_sp", (True, False))
class TestClosenessCentrality:
    @pytest.mark.parametrize(
        ("wf_improved", "expected"),
        [
            (False, {0: 0.5, 1: 0.75, 2: 0.75, 3: 0.5, 4: 0.667, 5: 1.0, 6: 0.667}),
            (
                True,
                {0: 0.25, 1: 0.375, 2: 0.375, 3: 0.25, 4: 0.222, 5: 0.333, 6: 0.222},
            ),
        ],
    )
    def test_wf_improved(self, wf_improved, expected, precompute_sp):
        G = nx.union(nx.path_graph(4), nx.path_graph([4, 5, 6]))
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, wf_improved=wf_improved, sp=sp)
        assert all(c[n] == pytest.approx(expected[n], abs=1e-3) for n in G)

    @pytest.mark.parametrize(
        ("reverse", "expected"),
        [
            (False, {0: 0.0, 1: 0.500, 2: 0.667}),
            (True, {0: 0.667, 1: 0.500, 2: 0.0}),
        ],
    )
    def test_digraph(self, reverse, expected, precompute_sp):
        G = nx.path_graph(3, create_using=nx.DiGraph)
        if reverse:
            G = G.reverse()
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, sp=sp)
        assert all(c[n] == pytest.approx(expected[n], abs=1e-3) for n in G)

    def test_k5_closeness(self, precompute_sp):
        G = nx.complete_graph(5)
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, sp=sp)
        assert all(v == pytest.approx(1, abs=1e-3) for v in c.values())

    def test_p3_closeness(self, precompute_sp):
        G = nx.path_graph(3)
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, sp=sp)
        expected = {0: 0.667, 1: 1.000, 2: 0.667}
        assert all(c[n] == pytest.approx(expected[n], abs=1e-3) for n in G)

    def test_krackhardt_closeness(self, precompute_sp):
        G = nx.krackhardt_kite_graph()
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, sp=sp)
        expected = {
            0: 0.529,
            1: 0.529,
            2: 0.500,
            3: 0.600,
            4: 0.500,
            5: 0.643,
            6: 0.643,
            7: 0.600,
            8: 0.429,
            9: 0.310,
        }
        assert all(c[n] == pytest.approx(expected[n], abs=1e-3) for n in G)

    def test_florentine_families_closeness(self, precompute_sp):
        G = nx.florentine_families_graph()
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, sp=sp)
        expected = {
            "Acciaiuoli": 0.368,
            "Albizzi": 0.483,
            "Barbadori": 0.4375,
            "Bischeri": 0.400,
            "Castellani": 0.389,
            "Ginori": 0.333,
            "Guadagni": 0.467,
            "Lamberteschi": 0.326,
            "Medici": 0.560,
            "Pazzi": 0.286,
            "Peruzzi": 0.368,
            "Ridolfi": 0.500,
            "Salviati": 0.389,
            "Strozzi": 0.4375,
            "Tornabuoni": 0.483,
        }
        assert all(c[n] == pytest.approx(expected[n], abs=1e-3) for n in G)

    def test_les_miserables_closeness(self, precompute_sp):
        G = nx.les_miserables_graph()
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, sp=sp)
        expected = {
            "Napoleon": 0.302,
            "Myriel": 0.429,
            "MlleBaptistine": 0.413,
            "MmeMagloire": 0.413,
            "CountessDeLo": 0.302,
            "Geborand": 0.302,
            "Champtercier": 0.302,
            "Cravatte": 0.302,
            "Count": 0.302,
            "OldMan": 0.302,
            "Valjean": 0.644,
            "Labarre": 0.394,
            "Marguerite": 0.413,
            "MmeDeR": 0.394,
            "Isabeau": 0.394,
            "Gervais": 0.394,
            "Listolier": 0.341,
            "Tholomyes": 0.392,
            "Fameuil": 0.341,
            "Blacheville": 0.341,
            "Favourite": 0.341,
            "Dahlia": 0.341,
            "Zephine": 0.341,
            "Fantine": 0.461,
            "MmeThenardier": 0.461,
            "Thenardier": 0.517,
            "Cosette": 0.478,
            "Javert": 0.517,
            "Fauchelevent": 0.402,
            "Bamatabois": 0.427,
            "Perpetue": 0.318,
            "Simplice": 0.418,
            "Scaufflaire": 0.394,
            "Woman1": 0.396,
            "Judge": 0.404,
            "Champmathieu": 0.404,
            "Brevet": 0.404,
            "Chenildieu": 0.404,
            "Cochepaille": 0.404,
            "Pontmercy": 0.373,
            "Boulatruelle": 0.342,
            "Eponine": 0.396,
            "Anzelma": 0.352,
            "Woman2": 0.402,
            "MotherInnocent": 0.398,
            "Gribier": 0.288,
            "MmeBurgon": 0.344,
            "Jondrette": 0.257,
            "Gavroche": 0.514,
            "Gillenormand": 0.442,
            "Magnon": 0.335,
            "MlleGillenormand": 0.442,
            "MmePontmercy": 0.315,
            "MlleVaubois": 0.308,
            "LtGillenormand": 0.365,
            "Marius": 0.531,
            "BaronessT": 0.352,
            "Mabeuf": 0.396,
            "Enjolras": 0.481,
            "Combeferre": 0.392,
            "Prouvaire": 0.357,
            "Feuilly": 0.392,
            "Courfeyrac": 0.400,
            "Bahorel": 0.394,
            "Bossuet": 0.475,
            "Joly": 0.394,
            "Grantaire": 0.358,
            "MotherPlutarch": 0.285,
            "Gueulemer": 0.463,
            "Babet": 0.463,
            "Claquesous": 0.452,
            "Montparnasse": 0.458,
            "Toussaint": 0.402,
            "Child1": 0.342,
            "Child2": 0.342,
            "Brujon": 0.380,
            "MmeHucheloup": 0.353,
        }
        assert all(c[n] == pytest.approx(expected[n], abs=1e-3) for n in G)

    def test_weighted_closeness(self, precompute_sp):
        edges = [
            ("s", "u", 10),
            ("s", "x", 5),
            ("u", "v", 1),
            ("u", "x", 2),
            ("v", "y", 1),
            ("x", "u", 3),
            ("x", "v", 5),
            ("x", "y", 2),
            ("y", "s", 7),
            ("y", "v", 6),
        ]
        G = nx.Graph()
        G.add_weighted_edges_from(edges)
        sp = (
            dict(nx.all_pairs_dijkstra_path_length(G), distance="weight")
            if precompute_sp
            else None
        )
        c = nx.closeness_centrality(G, distance="weight", sp=sp)
        expected = {"y": 0.200, "x": 0.286, "s": 0.138, "u": 0.235, "v": 0.200}
        assert all(c[n] == pytest.approx(expected[n], abs=1e-3) for n in G)

    @pytest.mark.parametrize("reverse", (True, False))
    def test_directed_cycle(self, reverse, precompute_sp):
        G = nx.cycle_graph(5, create_using=nx.DiGraph)
        if reverse:
            G = G.reverse()
        sp = dict(nx.all_pairs_shortest_path_length(G)) if precompute_sp else None
        c = nx.closeness_centrality(G, sp=sp)
        assert all(c[n] == pytest.approx(0.4, abs=1e-3) for n in G)


class TestIncrementalClosenessCentrality:
    @staticmethod
    def pick_add_edge(G):
        u = nx.utils.arbitrary_element(G)
        possible_nodes = set(G) - (set(G.neighbors(u)) | {u})
        v = nx.utils.arbitrary_element(possible_nodes)
        return (u, v)

    @staticmethod
    def pick_remove_edge(G):
        u = nx.utils.arbitrary_element(G)
        possible_nodes = list(G.neighbors(u))
        v = nx.utils.arbitrary_element(possible_nodes)
        return (u, v)

    def test_directed_raises(self):
        dir_G = nx.gn_graph(n=5)
        prev_cc = None
        edge = self.pick_add_edge(dir_G)
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.incremental_closeness_centrality(dir_G, edge, prev_cc, insertion=True)

    def test_wrong_size_prev_cc_raises(self, undirected_G):
        G, prev_cc = undirected_G
        edge = self.pick_add_edge(G)
        prev_cc.pop(0)
        with pytest.raises(nx.NetworkXError):
            nx.incremental_closeness_centrality(G, edge, prev_cc, insertion=True)

    def test_wrong_nodes_prev_cc_raises(self, undirected_G):
        G, prev_cc = undirected_G

        edge = self.pick_add_edge(G)
        num_nodes = len(prev_cc)
        prev_cc.pop(0)
        prev_cc[num_nodes] = 0.5
        with pytest.raises(nx.NetworkXError):
            nx.incremental_closeness_centrality(G, edge, prev_cc, insertion=True)

    def test_zero_centrality(self):
        G = nx.path_graph(3)
        prev_cc = nx.closeness_centrality(G)
        edge = self.pick_remove_edge(G)
        test_cc = nx.incremental_closeness_centrality(G, edge, prev_cc, insertion=False)
        G.remove_edges_from([edge])
        real_cc = nx.closeness_centrality(G)
        shared_items = set(test_cc.items()) & set(real_cc.items())
        assert len(shared_items) == len(real_cc)
        assert 0 in test_cc.values()

    def test_incremental(self, undirected_G):
        # Check that incremental and regular give same output
        G, _ = undirected_G
        prev_cc = None
        for i in range(5):
            if i % 2 == 0:
                # Remove an edge
                insert = False
                edge = self.pick_remove_edge(G)
            else:
                # Add an edge
                insert = True
                edge = self.pick_add_edge(G)

            test_cc = nx.incremental_closeness_centrality(G, edge, prev_cc, insert)

            if insert:
                G.add_edges_from([edge])
            else:
                G.remove_edges_from([edge])

            real_cc = nx.closeness_centrality(G)

            assert set(test_cc.items()) == set(real_cc.items())

            prev_cc = test_cc

    def test_prev_cc_none_preserves_graph_and_wf_improved(self):
        G = nx.union(nx.path_graph(3), nx.path_graph([3, 4]))
        G[1][2]["weight"] = 7

        # Edge insertion with prev_cc=None and wf_improved=False
        H_ins = G.copy()
        H_ins.add_edge(0, 2)
        expected_ins = nx.closeness_centrality(H_ins, wf_improved=False)
        got_ins = nx.incremental_closeness_centrality(
            G, (0, 2), prev_cc=None, insertion=True, wf_improved=False
        )
        assert not G.has_edge(0, 2)
        assert got_ins == pytest.approx(expected_ins)

        # Edge removal with prev_cc=None and wf_improved=False
        H_rem = G.copy()
        H_rem.remove_edge(1, 2)
        expected_rem = nx.closeness_centrality(H_rem, wf_improved=False)
        got_rem = nx.incremental_closeness_centrality(
            G, (1, 2), prev_cc=None, insertion=False, wf_improved=False
        )
        assert G.has_edge(1, 2)
        assert G[1][2] == {"weight": 7}
        assert got_rem == pytest.approx(expected_rem)

    def test_insertion_existing_edge_preserves_graph(self):
        G = nx.union(nx.path_graph(3), nx.path_graph([3, 4]))
        G[0][1]["weight"] = 5
        prev_cc = nx.closeness_centrality(G)

        got = nx.incremental_closeness_centrality(
            G, (0, 1), prev_cc=prev_cc, insertion=True
        )
        assert G.has_edge(0, 1)
        assert G[0][1] == {"weight": 5}
        assert got == prev_cc
        assert got is not prev_cc

        got_no_prev = nx.incremental_closeness_centrality(
            G, (0, 1), prev_cc=None, insertion=True, wf_improved=False
        )
        assert G.has_edge(0, 1)
        assert G[0][1] == {"weight": 5}
        assert got_no_prev == pytest.approx(
            nx.closeness_centrality(G, wf_improved=False)
        )

        for missing_edge in [(99, 0), (0, 99)]:
            for prev in (prev_cc, None):
                with pytest.raises(nx.NodeNotFound):
                    nx.incremental_closeness_centrality(
                        G, missing_edge, prev_cc=prev, insertion=True
                    )
                assert 99 not in G

        MG = nx.MultiGraph()
        MG.add_edge(0, 1, key="k0", weight=5)
        MG.add_edge(1, 2, key="k1", weight=2)
        mg_prev = nx.closeness_centrality(MG)
        mg_got = nx.incremental_closeness_centrality(
            MG, (0, 1), prev_cc=mg_prev, insertion=True
        )
        assert dict(MG[0][1]) == {"k0": {"weight": 5}}
        assert mg_got == mg_prev

    def test_removal_preserves_edge_attrs_and_missing_raises(self):
        G = nx.path_graph(4)
        G[1][2]["color"] = "blue"
        G[1][2]["weight"] = 3
        prev_cc = nx.closeness_centrality(G)

        got = nx.incremental_closeness_centrality(
            G, (1, 2), prev_cc=prev_cc, insertion=False
        )
        assert G.has_edge(1, 2)
        assert G[1][2] == {"color": "blue", "weight": 3}

        H = G.copy()
        H.remove_edge(1, 2)
        assert got == pytest.approx(nx.closeness_centrality(H))

        with pytest.raises(nx.NetworkXError):
            nx.incremental_closeness_centrality(
                G, (0, 3), prev_cc=prev_cc, insertion=False
            )

        MG = nx.MultiGraph()
        MG.add_edge(0, 1, key="k0", label="a")
        MG.add_edge(1, 2, key="k1", label="b")
        MG.add_edge(1, 2, key="k2", label="c")
        MG.add_edge(2, 3, key="k3", label="d")
        mg_prev = nx.closeness_centrality(MG)

        # Single edge with custom key and attributes
        got_single = nx.incremental_closeness_centrality(
            MG, (0, 1), prev_cc=mg_prev, insertion=False
        )
        assert dict(MG[0][1]) == {"k0": {"label": "a"}}
        MH = MG.copy()
        MH.remove_edge(0, 1, key="k0")
        assert got_single == pytest.approx(nx.closeness_centrality(MH))

        # Parallel edge removal preserves both keys and attrs
        got_par = nx.incremental_closeness_centrality(
            MG, (1, 2), prev_cc=mg_prev, insertion=False
        )
        assert dict(MG[1][2]) == {"k1": {"label": "b"}, "k2": {"label": "c"}}
        assert got_par == pytest.approx(mg_prev)

        # Non-existing edge insertion on MultiGraph restores cleanly
        got_ins = nx.incremental_closeness_centrality(
            MG, (0, 3), prev_cc=mg_prev, insertion=True
        )
        assert not MG.has_edge(0, 3)
        MH2 = MG.copy()
        MH2.add_edge(0, 3)
        assert got_ins == pytest.approx(nx.closeness_centrality(MH2))

        with pytest.raises(nx.NetworkXError):
            nx.incremental_closeness_centrality(
                MG, (0, 3), prev_cc=mg_prev, insertion=False
            )


@pytest.mark.parametrize("graph_cls", [nx.DiGraph, nx.MultiDiGraph])
def test_directed_callable_distance(graph_cls):
    G = graph_cls()
    G.add_edge(0, 1, w=2)
    if G.is_multigraph():
        G.add_edge(0, 1, w=10)
    G.add_edge(1, 2, w=3)

    def weight(u, v, d):
        if G.is_multigraph():
            base = min(edge_attr["w"] for edge_attr in d.values())
        else:
            base = d["w"]
        return base if (u, v) in {(0, 1), (1, 2)} else 100

    expected = nx.closeness_centrality(
        G, sp=dict(nx.all_pairs_dijkstra_path_length(G, weight=weight))
    )
    assert expected == pytest.approx({0: 0.0, 1: 0.25, 2: 0.25})
    assert nx.closeness_centrality(G, distance=weight) == pytest.approx(expected)
    assert nx.closeness_centrality(G, u=2, distance=weight) == pytest.approx(0.25)


@pytest.mark.parametrize("precompute_sp", (False, True))
def test_closeness_infinite_and_decimal_edge_weights(precompute_sp):
    import warnings
    from decimal import Decimal

    for inf_val in (float("inf"), Decimal("Infinity")):
        G = nx.Graph([(0, 1, {"weight": inf_val}), (1, 2, {"weight": 1})])
        sp = (
            dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
            if precompute_sp
            else None
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            cc_wf = nx.closeness_centrality(
                G, distance="weight", wf_improved=True, sp=sp
            )
            cc_raw = nx.closeness_centrality(
                G, distance="weight", wf_improved=False, sp=sp
            )
            cc_u1 = nx.closeness_centrality(G, u=1, distance="weight", sp=sp)
        assert cc_wf == pytest.approx({0: 0.0, 1: 0.5, 2: 0.5})
        assert cc_raw == pytest.approx({0: 0.0, 1: 1.0, 2: 1.0})
        assert cc_u1 == pytest.approx(0.5)

    # Directed graph: +inf incoming path from 0 must not poison node 2's finite path from 1
    D = nx.DiGraph([(0, 1, {"weight": float("inf")}), (1, 2, {"weight": 1})])
    sp_d = (
        dict(nx.all_pairs_dijkstra_path_length(D, weight="weight"))
        if precompute_sp
        else None
    )
    assert nx.closeness_centrality(
        D, distance="weight", wf_improved=True, sp=sp_d
    ) == pytest.approx({0: 0.0, 1: 0.0, 2: 0.5})
    assert nx.closeness_centrality(
        D, distance="weight", wf_improved=False, sp=sp_d
    ) == pytest.approx({0: 0.0, 1: 0.0, 2: 1.0})

    # MultiGraph with all-inf parallel edges vs mixed inf+finite parallel edges
    M_inf = nx.MultiGraph(
        [
            (0, 1, {"weight": float("inf")}),
            (0, 1, {"weight": float("inf")}),
            (1, 2, {"weight": 1}),
        ]
    )
    sp_m = (
        dict(nx.all_pairs_dijkstra_path_length(M_inf, weight="weight"))
        if precompute_sp
        else None
    )
    assert nx.closeness_centrality(M_inf, distance="weight", sp=sp_m) == pytest.approx(
        {0: 0.0, 1: 0.5, 2: 0.5}
    )

    # Valid Decimal distances must not raise TypeError
    G_dec = nx.Graph([(0, 1, {"weight": Decimal("1.5")}), (1, 2, {"weight": 1})])
    G_flt = nx.Graph([(0, 1, {"weight": 1.5}), (1, 2, {"weight": 1.0})])
    sp_dec = (
        dict(nx.all_pairs_dijkstra_path_length(G_dec, weight="weight"))
        if precompute_sp
        else None
    )
    assert nx.closeness_centrality(
        G_dec, distance="weight", sp=sp_dec
    ) == pytest.approx(nx.closeness_centrality(G_flt, distance="weight"), abs=1e-12)


def test_closeness_narrow_numpy_weights():
    import warnings

    np = pytest.importorskip("numpy")

    G16 = nx.Graph([(0, 1, {"weight": np.float16(1.0)}), (1, 2, {"weight": 1})])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got16 = nx.closeness_centrality(G16, distance="weight")
    expected16 = nx.closeness_centrality(nx.path_graph(3))
    for n in G16:
        assert type(got16[n]) is float
        assert got16[n] == pytest.approx(expected16[n], abs=1e-12)

    # 5 * int8(30) in totsp must not overflow int8 with RuntimeWarning
    G8 = nx.star_graph(5)
    G8_ref = nx.star_graph(5)
    for u, v in G8.edges():
        G8[u][v]["weight"] = np.int8(30)
        G8_ref[u][v]["weight"] = 30.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got8 = nx.closeness_centrality(G8, distance="weight")
    assert got8 == pytest.approx(
        nx.closeness_centrality(G8_ref, distance="weight"), abs=1e-12
    )


@pytest.mark.parametrize("precompute_sp", (False, True))
def test_closeness_extreme_float_weights(precompute_sp):
    import warnings

    def _run(G, distance="weight", wf_improved=True, u=None):
        sp = (
            dict(nx.all_pairs_dijkstra_path_length(G, weight=distance))
            if precompute_sp
            else None
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            return nx.closeness_centrality(
                G, u=u, distance=distance, wf_improved=wf_improved, sp=sp
            )

    # Star graph with 1e308 edges: center sum overflows naive float sum to inf -> 0.0
    G_star = nx.star_graph(3)
    for u, v in G_star.edges():
        G_star[u][v]["weight"] = 1e308
    for wf in (True, False):
        cc = _run(G_star, wf_improved=wf)
        assert cc[0] == pytest.approx(1e-308, rel=1e-12, abs=0)
        if wf:
            assert cc[0] > cc[1] > 0.0
            assert cc[1] == pytest.approx(1e-308 / 3.0, rel=1e-12, abs=0)
        else:
            assert cc[1] == pytest.approx(1e-308, rel=1e-12, abs=0)

    # Star graph with 0.6e308: all 2-hop distances (1.2e308) finite, sums overflow float64
    G_star2 = nx.star_graph(3)
    for u, v in G_star2.edges():
        G_star2[u][v]["weight"] = 0.6e308
    cc2 = _run(G_star2, wf_improved=True)
    assert cc2[0] == pytest.approx((5.0 / 3.0) * 1e-308, rel=1e-12, abs=0)
    assert cc2[1] == pytest.approx(1e-308, rel=1e-12, abs=0)
    assert cc2[0] > cc2[1] > 0.0

    # Disconnected star with 1e308 + MultiGraph parallel edges & self-loop
    MG = nx.MultiGraph()
    for leaf in (1, 2, 3):
        MG.add_edge(0, leaf, weight=1e308)
        MG.add_edge(0, leaf, weight=1.5e308)
    MG.add_edge(0, 0, weight=1e308)
    MG.add_node(4)
    cc_mg_wf = _run(MG, wf_improved=True)
    cc_mg_raw = _run(MG, wf_improved=False)
    assert cc_mg_raw[0] == pytest.approx(1e-308, rel=1e-12, abs=0)
    assert cc_mg_wf[0] == pytest.approx(0.75e-308, rel=1e-12, abs=0)
    assert cc_mg_wf[4] == 0.0


@pytest.mark.parametrize("precompute_sp", (False, True))
def test_closeness_large_exact_int_decimal_and_fraction_weights(precompute_sp):
    import warnings
    from decimal import Decimal
    from fractions import Fraction

    def _run(G, distance="weight", wf_improved=True, u=None):
        sp = (
            dict(nx.all_pairs_dijkstra_path_length(G, weight=distance))
            if precompute_sp
            else None
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            return nx.closeness_centrality(
                G, u=u, distance=distance, wf_improved=wf_improved, sp=sp
            )

    # Values exceeding float64 max (10**400, Fraction(10**400), Decimal("1e400"))
    for huge_val in (10**400, Fraction(10**400, 1), Decimal("1e400")):
        G_huge = nx.path_graph(3)
        for u, v in G_huge.edges():
            G_huge[u][v]["weight"] = huge_val
        assert _run(G_huge) == {0: 0.0, 1: 0.0, 2: 0.0}

        # Mixing huge finite edge with weight 1 must NOT silently drop the huge edge
        one = Decimal("1") if isinstance(huge_val, Decimal) else 1
        G_mix = nx.Graph([(0, 1, {"weight": huge_val}), (1, 2, {"weight": one})])
        cc_mix = _run(G_mix)
        assert cc_mix == {0: 0.0, 1: 0.0, 2: 0.0}

    # Exact values just past float64 max (10**309) whose reciprocal is nonzero subnormal
    for sub_val in (10**309, Fraction(10**309, 1), Decimal("1e309")):
        G_sub = nx.path_graph(3)
        for u, v in G_sub.edges():
            G_sub[u][v]["weight"] = sub_val
        G_sub.add_node(3)
        cc_raw = _run(G_sub, wf_improved=False)
        cc_wf = _run(G_sub, wf_improved=True)
        assert cc_raw[1] == pytest.approx(1e-309, rel=1e-10, abs=0)
        assert cc_raw[0] == pytest.approx(2 / (3 * 10**309), rel=1e-10, abs=0)
        assert cc_raw[1] > cc_raw[0] > 0.0
        assert cc_wf[1] == pytest.approx((2 / 3) * 1e-309, rel=1e-10, abs=0)
        assert cc_wf[3] == 0.0

    # Decimal sNaN is still treated as non-finite
    G_snan = nx.Graph([(0, 1, {"weight": Decimal("sNaN")}), (1, 2, {"weight": 1})])
    if precompute_sp:
        sp_snan = {
            0: {0: 0, 1: Decimal("sNaN")},
            1: {1: 0, 0: Decimal("sNaN"), 2: 1},
            2: {2: 0, 1: 1, 0: Decimal("sNaN")},
        }
        assert nx.closeness_centrality(G_snan, sp=sp_snan) == pytest.approx(
            {0: 0.0, 1: 0.5, 2: 0.5}
        )

    # Directed & MultiDiGraph callable distance returning 1e308 and 10**309
    for graph_cls in (nx.DiGraph, nx.MultiDiGraph):
        for val, exp_center in ((1e308, 0.5e-308), (10**309, 0.5e-309)):
            GD = graph_cls()
            GD.add_edge(0, 2, w=val)
            GD.add_edge(1, 2, w=val)
            if GD.is_multigraph():
                GD.add_edge(0, 2, w=val)

            def dist_fn(u, v, d, is_multi=GD.is_multigraph()):
                if is_multi:
                    return min(attr["w"] for attr in d.values())
                return d["w"]

            cc_d = _run(GD, distance=dist_fn, wf_improved=True)
            assert cc_d[2] == pytest.approx(2.0 * exp_center, rel=1e-10, abs=0)
            assert cc_d[0] == 0.0
            assert cc_d[1] == 0.0
