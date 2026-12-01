from itertools import product

import pytest

import networkx as nx

EWL = "e_weight"
NWL = "n_weight"


# first test from the Lukes original paper
def paper_1_case(float_edge_wt=False, explicit_node_wt=True, directed=False):
    # problem-specific constants
    limit = 3

    # configuration
    if float_edge_wt:
        shift = 0.001
    else:
        shift = 0

    if directed:
        example_1 = nx.DiGraph()
    else:
        example_1 = nx.Graph()

    # graph creation
    example_1.add_edge(1, 2, **{EWL: 3 + shift})
    example_1.add_edge(1, 4, **{EWL: 2 + shift})
    example_1.add_edge(2, 3, **{EWL: 4 + shift})
    example_1.add_edge(2, 5, **{EWL: 6 + shift})

    # node weights
    if explicit_node_wt:
        nx.set_node_attributes(example_1, 1, NWL)
        wtu = NWL
    else:
        wtu = None

    # partitioning
    clusters_1 = {
        frozenset(x)
        for x in nx.community.lukes_partitioning(
            example_1, limit, node_weight=wtu, edge_weight=EWL
        )
    }

    return clusters_1


# second test from the Lukes original paper
def paper_2_case(explicit_edge_wt=True, directed=False):
    # problem specific constants
    byte_block_size = 32

    # configuration
    if directed:
        example_2 = nx.DiGraph()
    else:
        example_2 = nx.Graph()

    if explicit_edge_wt:
        edic = {EWL: 1}
        wtu = EWL
    else:
        edic = {}
        wtu = None

    # graph creation
    example_2.add_edge("name", "home_address", **edic)
    example_2.add_edge("name", "education", **edic)
    example_2.add_edge("education", "bs", **edic)
    example_2.add_edge("education", "ms", **edic)
    example_2.add_edge("education", "phd", **edic)
    example_2.add_edge("name", "telephone", **edic)
    example_2.add_edge("telephone", "home", **edic)
    example_2.add_edge("telephone", "office", **edic)
    example_2.add_edge("office", "no1", **edic)
    example_2.add_edge("office", "no2", **edic)

    example_2.nodes["name"][NWL] = 20
    example_2.nodes["education"][NWL] = 10
    example_2.nodes["bs"][NWL] = 1
    example_2.nodes["ms"][NWL] = 1
    example_2.nodes["phd"][NWL] = 1
    example_2.nodes["home_address"][NWL] = 8
    example_2.nodes["telephone"][NWL] = 8
    example_2.nodes["home"][NWL] = 8
    example_2.nodes["office"][NWL] = 4
    example_2.nodes["no1"][NWL] = 1
    example_2.nodes["no2"][NWL] = 1

    # partitioning
    clusters_2 = {
        frozenset(x)
        for x in nx.community.lukes_partitioning(
            example_2, byte_block_size, node_weight=NWL, edge_weight=wtu
        )
    }

    return clusters_2


def test_paper_1_case():
    ground_truth = {frozenset([1, 4]), frozenset([2, 3, 5])}

    tf = (True, False)
    for flt, nwt, drc in product(tf, tf, tf):
        part = paper_1_case(flt, nwt, drc)
        assert part == ground_truth


def test_paper_2_case():
    ground_truth = {
        frozenset(["education", "bs", "ms", "phd"]),
        frozenset(["name", "home_address"]),
        frozenset(["telephone", "home", "office", "no1", "no2"]),
    }

    tf = (True, False)
    for ewt, drc in product(tf, tf):
        part = paper_2_case(ewt, drc)
        assert part == ground_truth


def test_mandatory_tree():
    not_a_tree = nx.complete_graph(4)

    with pytest.raises(nx.NotATree):
        nx.community.lukes_partitioning(not_a_tree, 5)


def test_mandatory_integrality():
    byte_block_size = 32

    ex_1_broken = nx.DiGraph()

    ex_1_broken.add_edge(1, 2, **{EWL: 3.2})
    ex_1_broken.add_edge(1, 4, **{EWL: 2.4})
    ex_1_broken.add_edge(2, 3, **{EWL: 4.0})
    ex_1_broken.add_edge(2, 5, **{EWL: 6.3})

    ex_1_broken.nodes[1][NWL] = 1.2  # !
    ex_1_broken.nodes[2][NWL] = 1
    ex_1_broken.nodes[3][NWL] = 1
    ex_1_broken.nodes[4][NWL] = 1
    ex_1_broken.nodes[5][NWL] = 2

    with pytest.raises(TypeError):
        nx.community.lukes_partitioning(
            ex_1_broken, byte_block_size, node_weight=NWL, edge_weight=EWL
        )


def test_single_node_tree():
    assert nx.community.lukes_partitioning(nx.empty_graph(1), 5) == [{0}]
    DG = nx.empty_graph(1, create_using=nx.DiGraph)
    assert nx.community.lukes_partitioning(DG, 5) == [{0}]


def test_directed_non_arborescence_raises_not_a_tree():
    G = nx.DiGraph([(0, 1), (2, 1)])
    with pytest.raises(nx.NotATree):
        nx.community.lukes_partitioning(G, 2)


def test_node_weight_validation():
    # Internal node weight > max_size
    G_internal = nx.DiGraph([(0, 1), (1, 2)])
    nx.set_node_attributes(G_internal, {0: 1, 1: 10, 2: 1}, NWL)
    with pytest.raises(ValueError, match="exceeding max_size"):
        nx.community.lukes_partitioning(G_internal, 5, node_weight=NWL)

    # Leaf node weight > max_size
    G_leaf = nx.DiGraph([(0, 1), (1, 2)])
    nx.set_node_attributes(G_leaf, {0: 1, 1: 1, 2: 10}, NWL)
    with pytest.raises(ValueError, match="exceeding max_size"):
        nx.community.lukes_partitioning(G_leaf, 5, node_weight=NWL)

    # Single-node tree exceeding max_size
    with pytest.raises(ValueError, match="exceeding max_size"):
        nx.community.lukes_partitioning(nx.empty_graph(1), 0)

    # Negative node weight
    G_neg = nx.path_graph(2)
    nx.set_node_attributes(G_neg, {0: -1, 1: 1}, NWL)
    with pytest.raises(ValueError, match="non-negative"):
        nx.community.lukes_partitioning(G_neg, 5, node_weight=NWL)

    # Boolean node weight
    G_bool = nx.path_graph(2)
    nx.set_node_attributes(G_bool, {0: True, 1: 1}, NWL)
    with pytest.raises(TypeError):
        nx.community.lukes_partitioning(G_bool, 5, node_weight=NWL)


def test_missing_edge_and_node_weights_use_defaults():
    G = nx.DiGraph()
    G.add_edge(0, 1, w=10.0)
    G.add_edge(1, 2)  # missing 'w' defaults to 1.0
    G.nodes[0]["nw"] = 1  # nodes 1, 2 missing 'nw' default to 1
    part = {
        frozenset(c)
        for c in nx.community.lukes_partitioning(
            G, 2, node_weight="nw", edge_weight="w"
        )
    }
    assert part == {frozenset({0, 1}), frozenset({2})}


def test_zero_weight_internal_node(monkeypatch):
    DG = nx.DiGraph()
    DG.add_edge(0, 1, w=100)
    DG.add_edge(1, 2, w=10)
    nx.set_node_attributes(DG, {0: 1, 1: 0, 2: 2}, "nw")

    expected = {frozenset({0, 1}), frozenset({2})}
    part_dir = {
        frozenset(c)
        for c in nx.community.lukes_partitioning(
            DG, 2, node_weight="nw", edge_weight="w"
        )
    }
    assert part_dir == expected

    UG = DG.to_undirected()
    for root in UG.nodes:
        monkeypatch.setattr(
            nx.algorithms.community.lukes, "choice", lambda seq, r=root: r
        )
        part_undir = {
            frozenset(c)
            for c in nx.community.lukes_partitioning(
                UG, 2, node_weight="nw", edge_weight="w"
            )
        }
        assert part_undir == expected


def test_zero_weight_leaves_and_branches(monkeypatch):
    DG = nx.DiGraph()
    DG.add_edge(0, 1, w=100)
    DG.add_edge(1, 2, w=10)
    DG.add_edge(1, 3, w=50)
    DG.add_edge(2, 4, w=200)
    nx.set_node_attributes(DG, {0: 2, 1: 0, 2: 2, 3: 0, 4: 0}, "nw")

    expected = {frozenset({0, 1, 3}), frozenset({2, 4})}
    part_dir = {
        frozenset(c)
        for c in nx.community.lukes_partitioning(
            DG, 2, node_weight="nw", edge_weight="w"
        )
    }
    assert part_dir == expected

    UG = DG.to_undirected()
    for root in UG.nodes:
        monkeypatch.setattr(
            nx.algorithms.community.lukes, "choice", lambda seq, r=root: r
        )
        part_undir = {
            frozenset(c)
            for c in nx.community.lukes_partitioning(
                UG, 2, node_weight="nw", edge_weight="w"
            )
        }
        assert part_undir == expected

    # Zero-weight leaf attached to a full-capacity internal node
    DG_leaf = nx.DiGraph()
    DG_leaf.add_edge(0, 1, w=10)
    DG_leaf.add_edge(1, 2, w=100)
    nx.set_node_attributes(DG_leaf, {0: 2, 1: 2, 2: 0}, "nw")
    expected_leaf = {frozenset({0}), frozenset({1, 2})}
    assert {
        frozenset(c)
        for c in nx.community.lukes_partitioning(
            DG_leaf, 2, node_weight="nw", edge_weight="w"
        )
    } == expected_leaf

    UG_leaf = DG_leaf.to_undirected()
    for root in UG_leaf.nodes:
        monkeypatch.setattr(
            nx.algorithms.community.lukes, "choice", lambda seq, r=root: r
        )
        assert {
            frozenset(c)
            for c in nx.community.lukes_partitioning(
                UG_leaf, 2, node_weight="nw", edge_weight="w"
            )
        } == expected_leaf


def test_all_zero_weight_tree(monkeypatch):
    DG = nx.DiGraph()
    DG.add_edge(0, 1, w=5)
    DG.add_edge(1, 2, w=10)
    DG.add_edge(1, 3, w=7)
    nx.set_node_attributes(DG, 0, "nw")

    expected = {frozenset({0, 1, 2, 3})}
    for max_size in (0, 2):
        assert {
            frozenset(c)
            for c in nx.community.lukes_partitioning(
                DG, max_size, node_weight="nw", edge_weight="w"
            )
        } == expected

        UG = DG.to_undirected()
        for root in UG.nodes:
            monkeypatch.setattr(
                nx.algorithms.community.lukes, "choice", lambda seq, r=root: r
            )
            assert {
                frozenset(c)
                for c in nx.community.lukes_partitioning(
                    UG, max_size, node_weight="nw", edge_weight="w"
                )
            } == expected


def test_directed_views_and_freeze():
    DG = nx.DiGraph()
    DG.add_edge(1, 2, **{EWL: 3})
    DG.add_edge(1, 4, **{EWL: 2})
    DG.add_edge(2, 3, **{EWL: 4})
    DG.add_edge(2, 5, **{EWL: 6})
    nx.set_node_attributes(DG, 1, NWL)

    expected = {frozenset([1, 4]), frozenset([2, 3, 5])}

    DG_extra = DG.copy()
    DG_extra.add_edge(5, 99, **{EWL: 1})
    DG_extra.nodes[99][NWL] = 1

    views = [
        nx.subgraph_view(DG),
        nx.subgraph_view(DG_extra, filter_node=lambda n: n != 99),
        nx.restricted_view(DG, [], []),
        nx.restricted_view(DG_extra, [99], []),
        nx.freeze(DG.copy()),
        nx.reverse_view(DG.reverse()),
    ]
    for view in views:
        part_explicit = {
            frozenset(c)
            for c in nx.community.lukes_partitioning(
                view, 3, node_weight=NWL, edge_weight=EWL
            )
        }
        assert part_explicit == expected

        part_default = {frozenset(c) for c in nx.community.lukes_partitioning(view, 3)}
        assert nx.community.is_partition(view, part_default)
        assert all(len(c) <= 3 for c in part_default)


def test_decimal_and_fraction_edge_weights_with_missing_default():
    from decimal import Decimal
    from fractions import Fraction

    for w1, w3 in [
        (Decimal("10.5"), Decimal("0.5")),
        (Fraction(21, 2), Fraction(1, 2)),
    ]:
        DG = nx.DiGraph()
        DG.add_edge(0, 1, w=w1)
        DG.add_edge(1, 2)  # missing 'w' defaults to 1
        DG.add_edge(2, 3, w=w3)
        expected = {frozenset({0, 1, 2}), frozenset({3})}

        part_dir = {
            frozenset(c)
            for c in nx.community.lukes_partitioning(DG, 3, edge_weight="w")
        }
        assert part_dir == expected

        UG = DG.to_undirected()
        part_undir = {
            frozenset(c)
            for c in nx.community.lukes_partitioning(UG, 3, edge_weight="w")
        }
        assert part_undir == expected


def test_numpy_integer_node_weights():
    import warnings

    np = pytest.importorskip("numpy")

    for dtype in (np.int8, np.uint8, np.int64):
        DG = nx.DiGraph([(0, 1, {"w": 10}), (1, 2, {"w": 100})])
        nx.set_node_attributes(DG, {0: dtype(1), 1: dtype(1), 2: dtype(1)}, NWL)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            part = {
                frozenset(c)
                for c in nx.community.lukes_partitioning(
                    DG, 2, node_weight=NWL, edge_weight="w"
                )
            }
        assert part == {frozenset({0}), frozenset({1, 2})}

    # Narrow uint8(200) + uint8(200) must NOT wrap to 144 <= max_size=250
    DG_u8 = nx.DiGraph([(0, 1, {"w": 50}), (1, 2, {"w": 10})])
    nx.set_node_attributes(
        DG_u8, {0: np.uint8(200), 1: np.uint8(200), 2: np.uint8(40)}, NWL
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        part_u8 = {
            frozenset(c)
            for c in nx.community.lukes_partitioning(
                DG_u8, 250, node_weight=NWL, edge_weight="w"
            )
        }
    assert part_u8 == {frozenset({0}), frozenset({1, 2})}

    # Narrow int8(100) + int8(100) must NOT wrap to -56 <= max_size=120
    DG_i8 = nx.DiGraph([(0, 1, {"w": 50}), (1, 2, {"w": 10})])
    nx.set_node_attributes(
        DG_i8, {0: np.int8(100), 1: np.int8(100), 2: np.int8(10)}, NWL
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        part_i8 = {
            frozenset(c)
            for c in nx.community.lukes_partitioning(
                DG_i8, 120, node_weight=NWL, edge_weight="w"
            )
        }
    assert part_i8 == {frozenset({0}), frozenset({1, 2})}

    # np.bool_ and np.float64 are still rejected with TypeError
    for bad_w in (np.bool_(True), np.float64(1.0)):
        G_bad = nx.path_graph(2)
        nx.set_node_attributes(G_bad, {0: bad_w, 1: 1}, NWL)
        with pytest.raises(TypeError):
            nx.community.lukes_partitioning(G_bad, 5, node_weight=NWL)

    # Negative np.int8 is rejected with ValueError
    G_neg = nx.path_graph(2)
    nx.set_node_attributes(G_neg, {0: np.int8(-1), 1: np.int8(1)}, NWL)
    with pytest.raises(ValueError, match="non-negative"):
        nx.community.lukes_partitioning(G_neg, 5, node_weight=NWL)
