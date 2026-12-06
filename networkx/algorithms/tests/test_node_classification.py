from decimal import Decimal

import pytest

import networkx as nx
from networkx.algorithms import node_classification

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


class TestHarmonicFunction:
    def test_path_graph(self):
        G = nx.path_graph(4)
        label_name = "label"
        G.nodes[0][label_name] = "A"
        G.nodes[3][label_name] = "B"
        predicted = node_classification.harmonic_function(G, label_name=label_name)
        assert predicted[0] == "A"
        assert predicted[1] == "A"
        assert predicted[2] == "B"
        assert predicted[3] == "B"

    def test_no_labels(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.path_graph(4)
            node_classification.harmonic_function(G)

    def test_no_nodes(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph()
            node_classification.harmonic_function(G)

    def test_no_edges(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph()
            G.add_node(1)
            G.add_node(2)
            node_classification.harmonic_function(G)

    def test_digraph(self):
        with pytest.raises(nx.NetworkXNotImplemented):
            G = nx.DiGraph()
            G.add_edge(0, 1)
            G.add_edge(1, 2)
            G.add_edge(2, 3)
            label_name = "label"
            G.nodes[0][label_name] = "A"
            G.nodes[3][label_name] = "B"
            node_classification.harmonic_function(G)

    def test_one_labeled_node(self):
        G = nx.path_graph(4)
        label_name = "label"
        G.nodes[0][label_name] = "A"
        predicted = node_classification.harmonic_function(G, label_name=label_name)
        assert predicted[0] == "A"
        assert predicted[1] == "A"
        assert predicted[2] == "A"
        assert predicted[3] == "A"

    def test_nodes_all_labeled(self):
        G = nx.karate_club_graph()
        label_name = "club"
        predicted = node_classification.harmonic_function(G, label_name=label_name)
        for i in range(len(G)):
            assert predicted[i] == G.nodes[i][label_name]

    def test_labeled_nodes_are_not_changed(self):
        G = nx.karate_club_graph()
        label_name = "club"
        label_removed = {0, 1, 2, 3, 4, 5, 6, 7}
        for i in label_removed:
            del G.nodes[i][label_name]
        predicted = node_classification.harmonic_function(G, label_name=label_name)
        label_not_removed = set(range(len(G))) - label_removed
        for i in label_not_removed:
            assert predicted[i] == G.nodes[i][label_name]


class TestLocalAndGlobalConsistency:
    def test_path_graph(self):
        G = nx.path_graph(4)
        label_name = "label"
        G.nodes[0][label_name] = "A"
        G.nodes[3][label_name] = "B"
        predicted = node_classification.local_and_global_consistency(
            G, label_name=label_name
        )
        assert predicted[0] == "A"
        assert predicted[1] == "A"
        assert predicted[2] == "B"
        assert predicted[3] == "B"

    def test_no_labels(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.path_graph(4)
            node_classification.local_and_global_consistency(G)

    def test_no_nodes(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph()
            node_classification.local_and_global_consistency(G)

    def test_no_edges(self):
        with pytest.raises(nx.NetworkXError):
            G = nx.Graph()
            G.add_node(1)
            G.add_node(2)
            node_classification.local_and_global_consistency(G)

    def test_digraph(self):
        with pytest.raises(nx.NetworkXNotImplemented):
            G = nx.DiGraph()
            G.add_edge(0, 1)
            G.add_edge(1, 2)
            G.add_edge(2, 3)
            label_name = "label"
            G.nodes[0][label_name] = "A"
            G.nodes[3][label_name] = "B"
            node_classification.local_and_global_consistency(G)

    def test_one_labeled_node(self):
        G = nx.path_graph(4)
        label_name = "label"
        G.nodes[0][label_name] = "A"
        predicted = node_classification.local_and_global_consistency(
            G, label_name=label_name
        )
        assert predicted[0] == "A"
        assert predicted[1] == "A"
        assert predicted[2] == "A"
        assert predicted[3] == "A"

    def test_nodes_all_labeled(self):
        G = nx.karate_club_graph()
        label_name = "club"
        predicted = node_classification.local_and_global_consistency(
            G, alpha=0, label_name=label_name
        )
        for i in range(len(G)):
            assert predicted[i] == G.nodes[i][label_name]


@pytest.mark.parametrize(
    "func",
    [
        node_classification.harmonic_function,
        node_classification.local_and_global_consistency,
    ],
)
class TestNodeClassificationEdgeCases:
    def test_ragged_tuple_labels(self, func):
        G = nx.path_graph(4)
        G.nodes[0]["label"] = (1, 2)
        G.nodes[3]["label"] = (3, 4, 5)
        predicted = func(G)
        assert predicted == [(1, 2), (1, 2), (3, 4, 5), (3, 4, 5)]

    def test_equal_length_tuple_labels(self, func):
        G = nx.path_graph(4)
        G.nodes[0]["label"] = ("cat", 1)
        G.nodes[3]["label"] = ("dog", 2)
        predicted = func(G)
        assert predicted == [("cat", 1), ("cat", 1), ("dog", 2), ("dog", 2)]
        assert all(isinstance(lbl, tuple) for lbl in predicted)

    def test_mixed_int_and_str_labels(self, func):
        G = nx.path_graph(4)
        G.nodes[0]["label"] = 0
        G.nodes[3]["label"] = "B"
        predicted = func(G)
        assert predicted == [0, 0, "B", "B"]
        assert type(predicted[0]) is int
        assert type(predicted[3]) is str

    @pytest.mark.parametrize("weight", [np.float16(1.0), Decimal("1.5"), np.uint8(200)])
    def test_non_float64_edge_weights(self, func, weight):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, weight, "weight")
        G.nodes[0]["label"] = "A"
        G.nodes[3]["label"] = "B"
        predicted = func(G)
        assert predicted == ["A", "A", "B", "B"]

    def test_multigraph_and_isolated_node(self, func):
        G = nx.MultiGraph([(0, 1), (0, 1), (1, 2), (2, 3), (2, 3)])
        G.add_node(4)
        G.nodes[0]["label"] = "A"
        G.nodes[3]["label"] = "B"
        predicted = func(G)
        assert len(predicted) == 5
        assert predicted[0] == "A"
        assert predicted[1] == "A"
        assert predicted[2] == "B"
        assert predicted[3] == "B"

    def test_dispatchable_preserves_weight_edge_attr(self, func):
        assert func.preserve_edge_attrs == {"G": {"weight": 1}}

    def test_positive_weights_affect_prediction(self, func):
        G_a = nx.Graph([(0, 1, {"weight": 10.0}), (1, 2, {"weight": 1.0})])
        G_a.nodes[0]["label"] = "A"
        G_a.nodes[2]["label"] = "B"
        assert func(G_a)[1] == "A"

        G_b = nx.Graph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 10.0})])
        G_b.nodes[0]["label"] = "A"
        G_b.nodes[2]["label"] = "B"
        assert func(G_b)[1] == "B"

    @pytest.mark.parametrize("bad_weight", [-1.0, np.nan, np.inf, -np.inf])
    def test_invalid_edge_weights_raise(self, func, bad_weight):
        G = nx.Graph([(0, 1, {"weight": bad_weight}), (1, 2, {"weight": 1.0})])
        G.nodes[0]["label"] = "A"
        G.nodes[2]["label"] = "B"
        with pytest.raises(nx.NetworkXError, match="finite and non-negative"):
            func(G)

    def test_multigraph_net_negative_and_overflow_weights_raise(self, func):
        MG_neg = nx.MultiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (0, 1, {"weight": -2.0}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        MG_neg.nodes[0]["label"] = "A"
        MG_neg.nodes[2]["label"] = "B"
        with pytest.raises(nx.NetworkXError, match="finite and non-negative"):
            func(MG_neg)

        MG_inf = nx.MultiGraph(
            [
                (0, 1, {"weight": 1e308}),
                (0, 1, {"weight": 1e308}),
                (1, 2, {"weight": 1.0}),
            ]
        )
        MG_inf.nodes[0]["label"] = "A"
        MG_inf.nodes[2]["label"] = "B"
        with pytest.raises(nx.NetworkXError, match="finite and non-negative"):
            func(MG_inf)

    def test_zero_and_canceling_parallel_weights(self, func):
        G_zero = nx.Graph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 0.0})])
        G_zero.nodes[0]["label"] = "A"
        G_zero.nodes[2]["label"] = "B"
        assert func(G_zero) == ["A", "A", "B"]

        MG_cancel = nx.MultiGraph(
            [
                (0, 1, {"weight": 1.0}),
                (1, 2, {"weight": 2.0}),
                (1, 2, {"weight": -2.0}),
            ]
        )
        MG_cancel.nodes[0]["label"] = "A"
        MG_cancel.nodes[2]["label"] = "B"
        assert func(MG_cancel) == ["A", "A", "B"]

    @pytest.mark.parametrize("bad_weight", [-1.0, np.nan, np.inf])
    def test_unlabeled_error_precedes_weight_validation(self, func, bad_weight):
        G = nx.Graph([(0, 1, {"weight": bad_weight})])
        with pytest.raises(nx.NetworkXError, match="No node on the input graph"):
            func(G)
