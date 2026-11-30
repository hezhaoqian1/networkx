import pytest

import networkx as nx
from networkx.algorithms import flow
from networkx.utils import pairwise

flow_funcs = [
    flow.boykov_kolmogorov,
    flow.edmonds_karp,
    flow.dinitz,
    flow.preflow_push,
    flow.shortest_augmenting_path,
]


def is_path(G, path):
    return all(v in G[u] for u, v in pairwise(path))


def are_edge_disjoint_paths(G, paths):
    if not paths:
        return False
    for path in paths:
        assert is_path(G, path)
    paths_edges = [list(pairwise(p)) for p in paths]
    num_of_edges = sum(len(e) for e in paths_edges)
    num_unique_edges = len(set.union(*[set(es) for es in paths_edges]))
    if num_of_edges == num_unique_edges:
        return True
    return False


def are_node_disjoint_paths(G, paths):
    if not paths:
        return False
    for path in paths:
        assert is_path(G, path)
    # first and last nodes are source and target
    st = {paths[0][0], paths[0][-1]}
    num_of_nodes = len([n for path in paths for n in path if n not in st])
    num_unique_nodes = len({n for path in paths for n in path if n not in st})
    if num_of_nodes == num_unique_nodes:
        return True
    return False


def test_graph_from_pr_2053():
    G = nx.Graph()
    G.add_edges_from(
        [
            ("A", "B"),
            ("A", "D"),
            ("A", "F"),
            ("A", "G"),
            ("B", "C"),
            ("B", "D"),
            ("B", "G"),
            ("C", "D"),
            ("C", "E"),
            ("C", "Z"),
            ("D", "E"),
            ("D", "F"),
            ("E", "F"),
            ("E", "Z"),
            ("F", "Z"),
            ("G", "Z"),
        ]
    )
    for flow_func in flow_funcs:
        kwargs = {"flow_func": flow_func}
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        # edge disjoint paths
        edge_paths = list(nx.edge_disjoint_paths(G, "A", "Z", **kwargs))
        assert are_edge_disjoint_paths(G, edge_paths), errmsg
        assert nx.edge_connectivity(G, "A", "Z") == len(edge_paths), errmsg
        # node disjoint paths
        node_paths = list(nx.node_disjoint_paths(G, "A", "Z", **kwargs))
        assert are_node_disjoint_paths(G, node_paths), errmsg
        assert nx.node_connectivity(G, "A", "Z") == len(node_paths), errmsg


def test_florentine_families():
    G = nx.florentine_families_graph()
    for flow_func in flow_funcs:
        kwargs = {"flow_func": flow_func}
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        # edge disjoint paths
        edge_dpaths = list(nx.edge_disjoint_paths(G, "Medici", "Strozzi", **kwargs))
        assert are_edge_disjoint_paths(G, edge_dpaths), errmsg
        assert nx.edge_connectivity(G, "Medici", "Strozzi") == len(edge_dpaths), errmsg
        # node disjoint paths
        node_dpaths = list(nx.node_disjoint_paths(G, "Medici", "Strozzi", **kwargs))
        assert are_node_disjoint_paths(G, node_dpaths), errmsg
        assert nx.node_connectivity(G, "Medici", "Strozzi") == len(node_dpaths), errmsg


def test_karate():
    G = nx.karate_club_graph()
    for flow_func in flow_funcs:
        kwargs = {"flow_func": flow_func}
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        # edge disjoint paths
        edge_dpaths = list(nx.edge_disjoint_paths(G, 0, 33, **kwargs))
        assert are_edge_disjoint_paths(G, edge_dpaths), errmsg
        assert nx.edge_connectivity(G, 0, 33) == len(edge_dpaths), errmsg
        # node disjoint paths
        node_dpaths = list(nx.node_disjoint_paths(G, 0, 33, **kwargs))
        assert are_node_disjoint_paths(G, node_dpaths), errmsg
        assert nx.node_connectivity(G, 0, 33) == len(node_dpaths), errmsg


def test_petersen_disjoint_paths():
    G = nx.petersen_graph()
    for flow_func in flow_funcs:
        kwargs = {"flow_func": flow_func}
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        # edge disjoint paths
        edge_dpaths = list(nx.edge_disjoint_paths(G, 0, 6, **kwargs))
        assert are_edge_disjoint_paths(G, edge_dpaths), errmsg
        assert 3 == len(edge_dpaths), errmsg
        # node disjoint paths
        node_dpaths = list(nx.node_disjoint_paths(G, 0, 6, **kwargs))
        assert are_node_disjoint_paths(G, node_dpaths), errmsg
        assert 3 == len(node_dpaths), errmsg


def test_octahedral_disjoint_paths():
    G = nx.octahedral_graph()
    for flow_func in flow_funcs:
        kwargs = {"flow_func": flow_func}
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        # edge disjoint paths
        edge_dpaths = list(nx.edge_disjoint_paths(G, 0, 5, **kwargs))
        assert are_edge_disjoint_paths(G, edge_dpaths), errmsg
        assert 4 == len(edge_dpaths), errmsg
        # node disjoint paths
        node_dpaths = list(nx.node_disjoint_paths(G, 0, 5, **kwargs))
        assert are_node_disjoint_paths(G, node_dpaths), errmsg
        assert 4 == len(node_dpaths), errmsg


def test_icosahedral_disjoint_paths():
    G = nx.icosahedral_graph()
    for flow_func in flow_funcs:
        kwargs = {"flow_func": flow_func}
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        # edge disjoint paths
        edge_dpaths = list(nx.edge_disjoint_paths(G, 0, 6, **kwargs))
        assert are_edge_disjoint_paths(G, edge_dpaths), errmsg
        assert 5 == len(edge_dpaths), errmsg
        # node disjoint paths
        node_dpaths = list(nx.node_disjoint_paths(G, 0, 6, **kwargs))
        assert are_node_disjoint_paths(G, node_dpaths), errmsg
        assert 5 == len(node_dpaths), errmsg


def test_cutoff_disjoint_paths():
    G = nx.icosahedral_graph()
    for flow_func in flow_funcs:
        kwargs = {"flow_func": flow_func}
        errmsg = f"Assertion failed in function: {flow_func.__name__}"
        for cutoff in [2, 4]:
            kwargs["cutoff"] = cutoff
            # edge disjoint paths
            edge_dpaths = list(nx.edge_disjoint_paths(G, 0, 6, **kwargs))
            assert are_edge_disjoint_paths(G, edge_dpaths), errmsg
            assert cutoff == len(edge_dpaths), errmsg
            # node disjoint paths
            node_dpaths = list(nx.node_disjoint_paths(G, 0, 6, **kwargs))
            assert are_node_disjoint_paths(G, node_dpaths), errmsg
            assert cutoff == len(node_dpaths), errmsg


def test_missing_source_edge_paths():
    with pytest.raises(nx.NetworkXError):
        G = nx.path_graph(4)
        list(nx.edge_disjoint_paths(G, 10, 1))


def test_missing_source_node_paths():
    with pytest.raises(nx.NetworkXError):
        G = nx.path_graph(4)
        list(nx.node_disjoint_paths(G, 10, 1))


def test_missing_target_edge_paths():
    with pytest.raises(nx.NetworkXError):
        G = nx.path_graph(4)
        list(nx.edge_disjoint_paths(G, 1, 10))


def test_missing_target_node_paths():
    with pytest.raises(nx.NetworkXError):
        G = nx.path_graph(4)
        list(nx.node_disjoint_paths(G, 1, 10))


def test_not_weakly_connected_edges():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.DiGraph()
        nx.add_path(G, [1, 2, 3])
        nx.add_path(G, [4, 5])
        list(nx.edge_disjoint_paths(G, 1, 5))


def test_not_weakly_connected_nodes():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.DiGraph()
        nx.add_path(G, [1, 2, 3])
        nx.add_path(G, [4, 5])
        list(nx.node_disjoint_paths(G, 1, 5))


def test_not_connected_edges():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        nx.add_path(G, [4, 5])
        list(nx.edge_disjoint_paths(G, 1, 5))


def test_not_connected_nodes():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.Graph()
        nx.add_path(G, [1, 2, 3])
        nx.add_path(G, [4, 5])
        list(nx.node_disjoint_paths(G, 1, 5))


def test_isolated_edges():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.Graph()
        G.add_node(1)
        nx.add_path(G, [4, 5])
        list(nx.edge_disjoint_paths(G, 1, 5))


def test_isolated_nodes():
    with pytest.raises(nx.NetworkXNoPath):
        G = nx.Graph()
        G.add_node(1)
        nx.add_path(G, [4, 5])
        list(nx.node_disjoint_paths(G, 1, 5))


def test_invalid_auxiliary():
    with pytest.raises(nx.NetworkXError):
        G = nx.complete_graph(5)
        list(nx.node_disjoint_paths(G, 0, 3, auxiliary=G))


@pytest.mark.parametrize("flow_func", flow_funcs)
def test_edge_disjoint_paths_multigraph(flow_func):
    G_par = nx.MultiGraph([(0, 1), (0, 1), (0, 1)])
    paths = list(nx.edge_disjoint_paths(G_par, 0, 1, flow_func=flow_func))
    assert paths == [[0, 1], [0, 1], [0, 1]]

    for graph_cls in (nx.MultiGraph, nx.MultiDiGraph):
        G = graph_cls([(0, 1)] * 3 + [(1, 2)] * 2)
        paths = list(nx.edge_disjoint_paths(G, 0, 2, flow_func=flow_func))
        assert paths == [[0, 1, 2], [0, 1, 2]]


@pytest.mark.parametrize("flow_func", flow_funcs)
@pytest.mark.parametrize("cutoff", [1, 2])
def test_disjoint_paths_direct_edge_cutoff(flow_func, cutoff):
    G = nx.Graph([(0, 1), (0, 2), (2, 1), (0, 3), (3, 1)])
    edge_paths = list(
        nx.edge_disjoint_paths(G, 0, 1, flow_func=flow_func, cutoff=cutoff)
    )
    assert len(edge_paths) == cutoff
    assert are_edge_disjoint_paths(G, edge_paths)

    node_paths = list(
        nx.node_disjoint_paths(G, 0, 1, flow_func=flow_func, cutoff=cutoff)
    )
    assert len(node_paths) == cutoff
    assert are_node_disjoint_paths(G, node_paths)


@pytest.mark.parametrize("flow_func", flow_funcs)
@pytest.mark.parametrize("cutoff", [0, -1])
def test_disjoint_paths_nonpositive_cutoff(flow_func, cutoff):
    G = nx.Graph([(0, 1), (0, 2), (2, 1)])
    edge_paths = list(
        nx.edge_disjoint_paths(G, 0, 1, flow_func=flow_func, cutoff=cutoff)
    )
    assert edge_paths == []
    node_paths = list(
        nx.node_disjoint_paths(G, 0, 1, flow_func=flow_func, cutoff=cutoff)
    )
    assert node_paths == []


@pytest.mark.parametrize("flow_func", flow_funcs)
def test_disjoint_paths_same_source_target_raises(flow_func):
    for G in (nx.path_graph(3), nx.empty_graph(1)):
        with pytest.raises(nx.NetworkXError):
            list(nx.edge_disjoint_paths(G, 0, 0, flow_func=flow_func))
        with pytest.raises(nx.NetworkXError):
            list(nx.node_disjoint_paths(G, 0, 0, flow_func=flow_func))
    G_loop = nx.path_graph(3)
    G_loop.add_edge(0, 0)
    with pytest.raises(nx.NetworkXError):
        list(nx.edge_disjoint_paths(G_loop, 0, 0, flow_func=flow_func))
    with pytest.raises(nx.NetworkXError):
        list(nx.node_disjoint_paths(G_loop, 0, 0, flow_func=flow_func))


def test_edge_disjoint_paths_lifo_tie_breaking_and_aux_order():
    G = nx.Graph(
        [
            ("s", "a"),
            ("s", "b"),
            ("a", "u"),
            ("b", "u"),
            ("u", "c"),
            ("u", "d"),
            ("c", "t"),
            ("d", "t"),
        ]
    )
    assert list(nx.edge_disjoint_paths(G, "s", "t")) == [
        ["s", "a", "u", "d", "t"],
        ["s", "b", "u", "c", "t"],
    ]

    H = nx.algorithms.connectivity.build_auxiliary_edge_connectivity(
        nx.Graph([(0, 1), (2, 1), (2, 0)])
    )
    assert list(H[2]) == [0, 1]


def test_edge_disjoint_paths_hub_order_multigraph_and_circulation():
    # Verify exact FIFO at source and LIFO at inner hub on a degree-50 hub graph.
    d = 50
    G = nx.DiGraph()
    for i in range(d):
        G.add_edge("s", f"a{i}")
        G.add_edge(f"a{i}", "h")
    for i in range(d):
        G.add_edge("h", f"b{i}")
        G.add_edge(f"b{i}", "t")
    paths = list(nx.edge_disjoint_paths(G, "s", "t"))
    assert paths == [["s", f"a{i}", "h", f"b{d - 1 - i}", "t"] for i in range(d)]

    # Verify MultiGraph parallel edges (flow > 1) preserve FIFO at s and LIFO at h.
    MG = nx.MultiDiGraph(
        [("s", "a")] * 2
        + [("s", "b")] * 3
        + [("a", "h")] * 2
        + [("b", "h")] * 3
        + [("h", "c")] * 2
        + [("h", "d")] * 3
        + [("c", "t")] * 2
        + [("d", "t")] * 3
    )
    expected_mg = [
        ["s", "a", "h", "d", "t"],
        ["s", "a", "h", "d", "t"],
        ["s", "b", "h", "d", "t"],
        ["s", "b", "h", "c", "t"],
        ["s", "b", "h", "c", "t"],
    ]
    assert list(nx.edge_disjoint_paths(MG, "s", "t")) == expected_mg
    assert list(nx.edge_disjoint_paths(MG, "s", "t", cutoff=3)) == expected_mg[:3]

    # Verify circulation returning to s stays synchronized with outer FIFO draining.
    G_circ = nx.DiGraph([("s", "a"), ("a", "s"), ("s", "b"), ("b", "t")])
    R = nx.DiGraph(flow_value=1)
    R.add_edge("s", "a", capacity=1, flow=1)
    R.add_edge("a", "s", capacity=1, flow=1)
    R.add_edge("s", "b", capacity=1, flow=1)
    R.add_edge("b", "t", capacity=1, flow=1)
    circ_paths = list(
        nx.edge_disjoint_paths(G_circ, "s", "t", flow_func=lambda *a, **kw: R)
    )
    assert circ_paths == [["s", "b", "t"]]


@pytest.mark.parametrize("flow_func", flow_funcs)
def test_disjoint_paths_fractional_nan_and_inf_cutoff(flow_func):
    from decimal import Decimal
    from fractions import Fraction

    K5 = nx.complete_graph(5)

    for nan_or_neg_inf in (
        float("nan"),
        Decimal("NaN"),
        Decimal("sNaN"),
        float("-inf"),
        Decimal("-Infinity"),
    ):
        assert (
            list(
                nx.edge_disjoint_paths(
                    K5, 0, 4, flow_func=flow_func, cutoff=nan_or_neg_inf
                )
            )
            == []
        )
        assert (
            list(
                nx.node_disjoint_paths(
                    K5, 0, 4, flow_func=flow_func, cutoff=nan_or_neg_inf
                )
            )
            == []
        )

    for cutoff in (1.5, 2.0, Decimal("1.5"), Fraction(3, 2)):
        ep = list(nx.edge_disjoint_paths(K5, 0, 4, flow_func=flow_func, cutoff=cutoff))
        assert len(ep) == 2
        assert are_edge_disjoint_paths(K5, ep)

        np_paths = list(
            nx.node_disjoint_paths(K5, 0, 4, flow_func=flow_func, cutoff=cutoff)
        )
        assert len(np_paths) == 2
        assert are_node_disjoint_paths(K5, np_paths)

    for pos_inf in (float("inf"), Decimal("Infinity")):
        ep = list(nx.edge_disjoint_paths(K5, 0, 4, flow_func=flow_func, cutoff=pos_inf))
        assert len(ep) == 4
        assert are_edge_disjoint_paths(K5, ep)

        np_paths = list(
            nx.node_disjoint_paths(K5, 0, 4, flow_func=flow_func, cutoff=pos_inf)
        )
        assert len(np_paths) == 4
        assert are_node_disjoint_paths(K5, np_paths)


def test_disjoint_paths_numpy_float16_cutoff_no_warning():
    import warnings

    np = pytest.importorskip("numpy")

    MG70 = nx.MultiGraph([(0, 1)] * 70000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ep = list(nx.edge_disjoint_paths(MG70, 0, 1, cutoff=np.float16(1.5)))
        ep_nan = list(nx.edge_disjoint_paths(MG70, 0, 1, cutoff=np.float16("nan")))
    assert ep == [[0, 1], [0, 1]]
    assert ep_nan == []

    K5 = nx.complete_graph(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert len(list(nx.edge_disjoint_paths(K5, 0, 4, cutoff=np.float16(1.5)))) == 2
        assert list(nx.edge_disjoint_paths(K5, 0, 4, cutoff=np.float16("nan"))) == []
        assert (
            len(list(nx.edge_disjoint_paths(K5, 0, 4, cutoff=np.float16("inf")))) == 4
        )
        assert len(list(nx.node_disjoint_paths(K5, 0, 4, cutoff=np.float16(1.5)))) == 2
        assert list(nx.node_disjoint_paths(K5, 0, 4, cutoff=np.float16("nan"))) == []
        assert (
            len(list(nx.node_disjoint_paths(K5, 0, 4, cutoff=np.float16("inf")))) == 4
        )
