"""Unit tests for the traveling_salesman module."""

import decimal
import math
import random
from decimal import Decimal
from fractions import Fraction

import pytest

import networkx as nx
import networkx.algorithms.approximation as nx_app

pairwise = nx.utils.pairwise


def test_christofides_hamiltonian():
    random.seed(42)
    G = nx.complete_graph(20)
    for u, v in G.edges():
        G[u][v]["weight"] = random.randint(0, 10)

    H = nx.Graph()
    H.add_edges_from(pairwise(nx_app.christofides(G)))
    H.remove_edges_from(nx.find_cycle(H))
    assert len(H.edges) == 0

    tree = nx.minimum_spanning_tree(G, weight="weight")
    H = nx.Graph()
    H.add_edges_from(pairwise(nx_app.christofides(G, tree)))
    H.remove_edges_from(nx.find_cycle(H))
    assert len(H.edges) == 0


def test_christofides_incomplete_graph():
    G = nx.complete_graph(10)
    G.remove_edge(0, 1)
    pytest.raises(nx.NetworkXError, nx_app.christofides, G)


def test_christofides_ignore_selfloops():
    G = nx.complete_graph(5)
    G.add_edge(3, 3)
    cycle = nx_app.christofides(G)
    assert len(cycle) - 1 == len(G) == len(set(cycle))


# set up graphs for other tests
class TestBase:
    @classmethod
    def setup_class(cls):
        cls.DG = nx.DiGraph()
        cls.DG.add_weighted_edges_from(
            {
                ("A", "B", 3),
                ("A", "C", 17),
                ("A", "D", 14),
                ("B", "A", 3),
                ("B", "C", 12),
                ("B", "D", 16),
                ("C", "A", 13),
                ("C", "B", 12),
                ("C", "D", 4),
                ("D", "A", 14),
                ("D", "B", 15),
                ("D", "C", 2),
            }
        )
        cls.DG_cycle = ["D", "C", "B", "A", "D"]
        cls.DG_cost = 31.0

        cls.DG2 = nx.DiGraph()
        cls.DG2.add_weighted_edges_from(
            {
                ("A", "B", 3),
                ("A", "C", 17),
                ("A", "D", 14),
                ("B", "A", 30),
                ("B", "C", 2),
                ("B", "D", 16),
                ("C", "A", 33),
                ("C", "B", 32),
                ("C", "D", 34),
                ("D", "A", 14),
                ("D", "B", 15),
                ("D", "C", 2),
            }
        )
        cls.DG2_cycle = ["D", "A", "B", "C", "D"]
        cls.DG2_cost = 53.0

        cls.unweightedUG = nx.complete_graph(5, nx.Graph())
        cls.unweightedDG = nx.complete_graph(5, nx.DiGraph())

        cls.incompleteUG = nx.Graph()
        cls.incompleteUG.add_weighted_edges_from({(0, 1, 1), (1, 2, 3)})
        cls.incompleteDG = nx.DiGraph()
        cls.incompleteDG.add_weighted_edges_from({(0, 1, 1), (1, 2, 3)})

        cls.UG = nx.Graph()
        cls.UG.add_weighted_edges_from(
            {
                ("A", "B", 3),
                ("A", "C", 17),
                ("A", "D", 14),
                ("B", "C", 12),
                ("B", "D", 16),
                ("C", "D", 4),
            }
        )
        cls.UG_cycle = ["D", "C", "B", "A", "D"]
        cls.UG_cost = 33.0

        cls.UG2 = nx.Graph()
        cls.UG2.add_weighted_edges_from(
            {
                ("A", "B", 1),
                ("A", "C", 15),
                ("A", "D", 5),
                ("B", "C", 16),
                ("B", "D", 8),
                ("C", "D", 3),
            }
        )
        cls.UG2_cycle = ["D", "C", "B", "A", "D"]
        cls.UG2_cost = 25.0


def validate_solution(soln, cost, exp_soln, exp_cost):
    assert soln == exp_soln
    assert cost == exp_cost


def validate_symmetric_solution(soln, cost, exp_soln, exp_cost):
    assert soln == exp_soln or soln == exp_soln[::-1]
    assert cost == exp_cost


class TestGreedyTSP(TestBase):
    def test_greedy(self):
        cycle = nx_app.greedy_tsp(self.DG, source="D")
        cost = sum(self.DG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, ["D", "C", "B", "A", "D"], 31.0)

        cycle = nx_app.greedy_tsp(self.DG2, source="D")
        cost = sum(self.DG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, ["D", "C", "B", "A", "D"], 78.0)

        cycle = nx_app.greedy_tsp(self.UG, source="D")
        cost = sum(self.UG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, ["D", "C", "B", "A", "D"], 33.0)

        cycle = nx_app.greedy_tsp(self.UG2, source="D")
        cost = sum(self.UG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, ["D", "C", "A", "B", "D"], 27.0)

    def test_not_complete_graph(self):
        pytest.raises(nx.NetworkXError, nx_app.greedy_tsp, self.incompleteUG)
        pytest.raises(nx.NetworkXError, nx_app.greedy_tsp, self.incompleteDG)

    def test_not_weighted_graph(self):
        nx_app.greedy_tsp(self.unweightedUG)
        nx_app.greedy_tsp(self.unweightedDG)

    def test_two_nodes(self):
        G = nx.Graph()
        G.add_weighted_edges_from({(1, 2, 1)})
        cycle = nx_app.greedy_tsp(G)
        cost = sum(G[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, [1, 2, 1], 2)

    def test_ignore_selfloops(self):
        G = nx.complete_graph(5)
        G.add_edge(3, 3)
        cycle = nx_app.greedy_tsp(G)
        assert len(cycle) - 1 == len(G) == len(set(cycle))


class TestSimulatedAnnealingTSP(TestBase):
    tsp = staticmethod(nx_app.simulated_annealing_tsp)

    def test_simulated_annealing_directed(self):
        cycle = self.tsp(self.DG, "greedy", source="D", seed=42)
        cost = sum(self.DG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, self.DG_cycle, self.DG_cost)

        initial_sol = ["D", "B", "A", "C", "D"]
        cycle = self.tsp(self.DG, initial_sol, source="D", seed=42)
        cost = sum(self.DG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, self.DG_cycle, self.DG_cost)

        initial_sol = ["D", "A", "C", "B", "D"]
        cycle = self.tsp(self.DG, initial_sol, move="1-0", source="D", seed=42)
        cost = sum(self.DG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, self.DG_cycle, self.DG_cost)

        cycle = self.tsp(self.DG2, "greedy", source="D", seed=42)
        cost = sum(self.DG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, self.DG2_cycle, self.DG2_cost)

        cycle = self.tsp(self.DG2, "greedy", move="1-0", source="D", seed=42)
        cost = sum(self.DG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, self.DG2_cycle, self.DG2_cost)

    def test_simulated_annealing_undirected(self):
        cycle = self.tsp(self.UG, "greedy", source="D", seed=42)
        cost = sum(self.UG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, self.UG_cycle, self.UG_cost)

        cycle = self.tsp(self.UG2, "greedy", source="D", seed=42)
        cost = sum(self.UG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_symmetric_solution(cycle, cost, self.UG2_cycle, self.UG2_cost)

        cycle = self.tsp(self.UG2, "greedy", move="1-0", source="D", seed=42)
        cost = sum(self.UG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_symmetric_solution(cycle, cost, self.UG2_cycle, self.UG2_cost)

    def test_error_on_input_order_mistake(self):
        # see issue #4846 https://github.com/networkx/networkx/issues/4846
        pytest.raises(TypeError, self.tsp, self.UG, weight="weight")
        pytest.raises(nx.NetworkXError, self.tsp, self.UG, "weight")

    def test_not_complete_graph(self):
        pytest.raises(nx.NetworkXError, self.tsp, self.incompleteUG, "greedy", source=0)
        pytest.raises(nx.NetworkXError, self.tsp, self.incompleteDG, "greedy", source=0)

    def test_ignore_selfloops(self):
        G = nx.complete_graph(5)
        G.add_edge(3, 3)
        cycle = self.tsp(G, "greedy")
        assert len(cycle) - 1 == len(G) == len(set(cycle))

    def test_not_weighted_graph(self):
        self.tsp(self.unweightedUG, "greedy")
        self.tsp(self.unweightedDG, "greedy")

    def test_two_nodes(self):
        G = nx.Graph()
        G.add_weighted_edges_from({(1, 2, 1)})

        cycle = self.tsp(G, "greedy", source=1, seed=42)
        cost = sum(G[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, [1, 2, 1], 2)

        cycle = self.tsp(G, [1, 2, 1], source=1, seed=42)
        cost = sum(G[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        validate_solution(cycle, cost, [1, 2, 1], 2)

    def test_failure_of_costs_too_high_when_iterations_low(self):
        # Simulated Annealing Version:
        # set number of moves low and alpha high
        cycle = self.tsp(
            self.DG2, "greedy", source="D", move="1-0", alpha=1, N_inner=1, seed=42
        )
        cost = sum(self.DG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        assert cost > self.DG2_cost

        # Try with an incorrect initial guess
        initial_sol = ["D", "A", "B", "C", "D"]
        cycle = self.tsp(
            self.DG,
            initial_sol,
            source="D",
            move="1-0",
            alpha=0.1,
            N_inner=1,
            max_iterations=1,
            seed=42,
        )
        cost = sum(self.DG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        assert cost > self.DG_cost


class TestThresholdAcceptingTSP(TestSimulatedAnnealingTSP):
    tsp = staticmethod(nx_app.threshold_accepting_tsp)

    def test_failure_of_costs_too_high_when_iterations_low(self):
        # Threshold Version:
        # set number of moves low and number of iterations low
        cycle = self.tsp(
            self.DG2,
            "greedy",
            source="D",
            move="1-0",
            N_inner=1,
            max_iterations=1,
            seed=4,
        )
        cost = sum(self.DG2[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        assert cost > self.DG2_cost

        # set threshold too low
        initial_sol = ["D", "A", "B", "C", "D"]
        cycle = self.tsp(
            self.DG, initial_sol, source="D", move="1-0", threshold=-3, seed=42
        )
        cost = sum(self.DG[n][nbr]["weight"] for n, nbr in pairwise(cycle))
        assert cost > self.DG_cost


# Tests for function traveling_salesman_problem
def test_TSP_method():
    G = nx.cycle_graph(9)
    G[4][5]["weight"] = 10

    # Test using the old currying method
    def sa_tsp(G, weight):
        return nx_app.simulated_annealing_tsp(G, "greedy", weight, source=4, seed=1)

    path = nx_app.traveling_salesman_problem(
        G,
        method=sa_tsp,
        cycle=False,
    )
    assert path == [4, 3, 2, 1, 0, 8, 7, 6, 5]


def test_TSP_unweighted():
    G = nx.cycle_graph(9)
    path = nx_app.traveling_salesman_problem(G, nodes=[3, 6], cycle=False)
    assert path in ([3, 4, 5, 6], [6, 5, 4, 3])

    cycle = nx_app.traveling_salesman_problem(G, nodes=[3, 6])
    assert cycle in ([3, 4, 5, 6, 5, 4, 3], [6, 5, 4, 3, 4, 5, 6])


def test_TSP_weighted():
    G = nx.cycle_graph(9)
    G[0][1]["weight"] = 2
    G[1][2]["weight"] = 2
    G[2][3]["weight"] = 2
    G[3][4]["weight"] = 4
    G[4][5]["weight"] = 5
    G[5][6]["weight"] = 4
    G[6][7]["weight"] = 2
    G[7][8]["weight"] = 2
    G[8][0]["weight"] = 2
    tsp = nx_app.traveling_salesman_problem

    # path between 3 and 6
    expected_paths = ([3, 2, 1, 0, 8, 7, 6], [6, 7, 8, 0, 1, 2, 3])
    # cycle between 3 and 6
    expected_cycles = (
        [3, 2, 1, 0, 8, 7, 6, 7, 8, 0, 1, 2, 3],
        [6, 7, 8, 0, 1, 2, 3, 2, 1, 0, 8, 7, 6],
    )
    # path through all nodes
    expected_tourpaths = ([5, 6, 7, 8, 0, 1, 2, 3, 4], [4, 3, 2, 1, 0, 8, 7, 6, 5])

    # Check default method
    cycle = tsp(G, nodes=[3, 6], weight="weight")
    assert cycle in expected_cycles

    path = tsp(G, nodes=[3, 6], weight="weight", cycle=False)
    assert path in expected_paths

    tourpath = tsp(G, weight="weight", cycle=False)
    assert tourpath in expected_tourpaths

    # Check all methods
    methods = [
        (nx_app.christofides, {}),
        (nx_app.greedy_tsp, {}),
        (
            nx_app.simulated_annealing_tsp,
            {"init_cycle": "greedy"},
        ),
        (
            nx_app.threshold_accepting_tsp,
            {"init_cycle": "greedy"},
        ),
    ]
    for method, kwargs in methods:
        cycle = tsp(G, nodes=[3, 6], weight="weight", method=method, **kwargs)
        assert cycle in expected_cycles

        path = tsp(
            G, nodes=[3, 6], weight="weight", method=method, cycle=False, **kwargs
        )
        assert path in expected_paths

        tourpath = tsp(G, weight="weight", method=method, cycle=False, **kwargs)
        assert tourpath in expected_tourpaths


def test_TSP_incomplete_graph_short_path():
    G = nx.cycle_graph(9)
    G.add_edges_from([(4, 9), (9, 10), (10, 11), (11, 0)])
    G[4][5]["weight"] = 5

    cycle = nx_app.traveling_salesman_problem(G)
    assert len(cycle) == 17 and len(set(cycle)) == 12

    # make sure that cutting one edge out of complete graph formulation
    # cuts out many edges out of the path of the TSP
    path = nx_app.traveling_salesman_problem(G, cycle=False)
    assert len(path) == 13 and len(set(path)) == 12


def test_TSP_alternate_weight():
    G = nx.complete_graph(9)
    G[0][1]["weight"] = 2
    G[1][2]["weight"] = 2
    G[2][3]["weight"] = 2
    G[3][4]["weight"] = 4
    G[4][5]["weight"] = 5
    G[5][6]["weight"] = 4
    G[6][7]["weight"] = 2
    G[7][8]["weight"] = 2
    G[8][0]["weight"] = 2

    H = nx.complete_graph(9)
    H[0][1]["distance"] = 2
    H[1][2]["distance"] = 2
    H[2][3]["distance"] = 2
    H[3][4]["distance"] = 4
    H[4][5]["distance"] = 5
    H[5][6]["distance"] = 4
    H[6][7]["distance"] = 2
    H[7][8]["distance"] = 2
    H[8][0]["distance"] = 2

    assert nx_app.traveling_salesman_problem(
        G, weight="weight"
    ) == nx_app.traveling_salesman_problem(H, weight="distance")


def test_held_karp_ascent():
    """
    Test the Held-Karp relaxation with the ascent method
    """
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Adjacency matrix from page 1153 of the 1970 Held and Karp paper
    # which have been edited to be directional, but also symmetric
    G_array = np.array(
        [
            [0, 97, 60, 73, 17, 52],
            [97, 0, 41, 52, 90, 30],
            [60, 41, 0, 21, 35, 41],
            [73, 52, 21, 0, 95, 46],
            [17, 90, 35, 95, 0, 81],
            [52, 30, 41, 46, 81, 0],
        ]
    )

    solution_edges = [(1, 3), (2, 4), (3, 2), (4, 0), (5, 1), (0, 5)]

    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    opt_hk, z_star = tsp.held_karp_ascent(G)

    # Check that the optimal weights are the same
    assert round(opt_hk, 2) == 207.00
    # Check that the z_stars are the same
    solution = nx.DiGraph()
    solution.add_edges_from(solution_edges)
    # Use undirected edges for `edges_equal` because the graph is symmetric.
    assert nx.utils.edges_equal(z_star.edges, solution.edges)


def test_ascent_fractional_solution():
    """
    Test the ascent method using a modified version of Figure 2 on page 1140
    in 'The Traveling Salesman Problem and Minimum Spanning Trees' by Held and
    Karp
    """
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # This version of Figure 2 has all of the edge weights multiplied by 100
    # and is a complete directed graph with infinite edge weights for the
    # edges not listed in the original graph
    G_array = np.array(
        [
            [0, 100, 100, 100000, 100000, 1],
            [100, 0, 100, 100000, 1, 100000],
            [100, 100, 0, 1, 100000, 100000],
            [100000, 100000, 1, 0, 100, 100],
            [100000, 1, 100000, 100, 0, 100],
            [1, 100000, 100000, 100, 100, 0],
        ]
    )

    solution_z_star = {
        (0, 1): 5 / 12,
        (0, 2): 5 / 12,
        (0, 5): 5 / 6,
        (1, 0): 5 / 12,
        (1, 2): 1 / 3,
        (1, 4): 5 / 6,
        (2, 0): 5 / 12,
        (2, 1): 1 / 3,
        (2, 3): 5 / 6,
        (3, 2): 5 / 6,
        (3, 4): 1 / 3,
        (3, 5): 1 / 2,
        (4, 1): 5 / 6,
        (4, 3): 1 / 3,
        (4, 5): 1 / 2,
        (5, 0): 5 / 6,
        (5, 3): 1 / 2,
        (5, 4): 1 / 2,
    }

    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    opt_hk, z_star = tsp.held_karp_ascent(G)

    # Check that the optimal weights are the same
    assert round(opt_hk, 2) == 303.00
    # Check that the z_stars are the same
    assert {key: round(z_star[key], 4) for key in z_star} == {
        key: round(solution_z_star[key], 4) for key in solution_z_star
    }


def test_ascent_method_asymmetric():
    """
    Tests the ascent method using a truly asymmetric graph for which the
    solution has been brute forced
    """
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G_array = np.array(
        [
            [0, 26, 63, 59, 69, 31, 41],
            [62, 0, 91, 53, 75, 87, 47],
            [47, 82, 0, 90, 15, 9, 18],
            [68, 19, 5, 0, 58, 34, 93],
            [11, 58, 53, 55, 0, 61, 79],
            [88, 75, 13, 76, 98, 0, 40],
            [41, 61, 55, 88, 46, 45, 0],
        ]
    )

    solution_edges = [(0, 1), (1, 3), (3, 2), (2, 5), (5, 6), (4, 0), (6, 4)]

    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    opt_hk, z_star = tsp.held_karp_ascent(G)

    # Check that the optimal weights are the same
    assert round(opt_hk, 2) == 190.00
    # Check that the z_stars match.
    solution = nx.DiGraph()
    solution.add_edges_from(solution_edges)
    assert nx.utils.edges_equal(z_star.edges, solution.edges, directed=True)


def test_ascent_method_asymmetric_2():
    """
    Tests the ascent method using a truly asymmetric graph for which the
    solution has been brute forced
    """
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G_array = np.array(
        [
            [0, 45, 39, 92, 29, 31],
            [72, 0, 4, 12, 21, 60],
            [81, 6, 0, 98, 70, 53],
            [49, 71, 59, 0, 98, 94],
            [74, 95, 24, 43, 0, 47],
            [56, 43, 3, 65, 22, 0],
        ]
    )

    solution_edges = [(0, 5), (5, 4), (1, 3), (3, 0), (2, 1), (4, 2)]

    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    opt_hk, z_star = tsp.held_karp_ascent(G)

    # Check that the optimal weights are the same
    assert round(opt_hk, 2) == 144.00
    # Check that the z_stars match.
    solution = nx.DiGraph()
    solution.add_edges_from(solution_edges)
    assert nx.utils.edges_equal(z_star.edges, solution.edges, directed=True)


def test_held_karp_ascent_asymmetric_3():
    """
    Tests the ascent method using a truly asymmetric graph with a fractional
    solution for which the solution has been brute forced.

    In this graph their are two different optimal, integral solutions (which
    are also the overall atsp solutions) to the Held Karp relaxation. However,
    this particular graph has two different tours of optimal value and the
    possible solutions in the held_karp_ascent function are not stored in an
    ordered data structure.
    """
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G_array = np.array(
        [
            [0, 1, 5, 2, 7, 4],
            [7, 0, 7, 7, 1, 4],
            [4, 7, 0, 9, 2, 1],
            [7, 2, 7, 0, 4, 4],
            [5, 5, 4, 4, 0, 3],
            [3, 9, 1, 3, 4, 0],
        ]
    )

    solution1_edges = [(0, 3), (1, 4), (2, 5), (3, 1), (4, 2), (5, 0)]

    solution2_edges = [(0, 3), (3, 1), (1, 4), (4, 5), (2, 0), (5, 2)]

    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    opt_hk, z_star = tsp.held_karp_ascent(G)

    assert round(opt_hk, 2) == 13.00
    # Check that the z_stars are the same
    solution1 = nx.DiGraph()
    solution1.add_edges_from(solution1_edges)
    solution2 = nx.DiGraph()
    solution2.add_edges_from(solution2_edges)
    assert nx.utils.edges_equal(
        z_star.edges, solution1.edges, directed=True
    ) or nx.utils.edges_equal(z_star.edges, solution2.edges, directed=True)


def test_held_karp_ascent_fractional_asymmetric():
    """
    Tests the ascent method using a truly asymmetric graph with a fractional
    solution for which the solution has been brute forced
    """
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G_array = np.array(
        [
            [0, 100, 150, 100000, 100000, 1],
            [150, 0, 100, 100000, 1, 100000],
            [100, 150, 0, 1, 100000, 100000],
            [100000, 100000, 1, 0, 150, 100],
            [100000, 2, 100000, 100, 0, 150],
            [2, 100000, 100000, 150, 100, 0],
        ]
    )

    solution_z_star = {
        (0, 1): 5 / 12,
        (0, 2): 5 / 12,
        (0, 5): 5 / 6,
        (1, 0): 5 / 12,
        (1, 2): 5 / 12,
        (1, 4): 5 / 6,
        (2, 0): 5 / 12,
        (2, 1): 5 / 12,
        (2, 3): 5 / 6,
        (3, 2): 5 / 6,
        (3, 4): 5 / 12,
        (3, 5): 5 / 12,
        (4, 1): 5 / 6,
        (4, 3): 5 / 12,
        (4, 5): 5 / 12,
        (5, 0): 5 / 6,
        (5, 3): 5 / 12,
        (5, 4): 5 / 12,
    }

    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    opt_hk, z_star = tsp.held_karp_ascent(G)

    # Check that the optimal weights are the same
    assert round(opt_hk, 2) == 304.00
    # Check that the z_stars are the same
    assert {key: round(z_star[key], 4) for key in z_star} == {
        key: round(solution_z_star[key], 4) for key in solution_z_star
    }


def test_spanning_tree_distribution():
    """
    Test that we can create an exponential distribution of spanning trees such
    that the probability of each tree is proportional to the product of edge
    weights.

    Results of this test have been confirmed with hypothesis testing from the
    created distribution.

    This test uses the symmetric, fractional Held Karp solution.
    """
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    z_star = {
        (0, 1): 5 / 12,
        (0, 2): 5 / 12,
        (0, 5): 5 / 6,
        (1, 0): 5 / 12,
        (1, 2): 1 / 3,
        (1, 4): 5 / 6,
        (2, 0): 5 / 12,
        (2, 1): 1 / 3,
        (2, 3): 5 / 6,
        (3, 2): 5 / 6,
        (3, 4): 1 / 3,
        (3, 5): 1 / 2,
        (4, 1): 5 / 6,
        (4, 3): 1 / 3,
        (4, 5): 1 / 2,
        (5, 0): 5 / 6,
        (5, 3): 1 / 2,
        (5, 4): 1 / 2,
    }

    solution_gamma = {
        (0, 1): -0.6383,
        (0, 2): -0.6827,
        (0, 5): 0,
        (1, 2): -1.0781,
        (1, 4): 0,
        (2, 3): 0,
        (5, 3): -0.2820,
        (5, 4): -0.3327,
        (4, 3): -0.9927,
    }

    # The undirected support of z_star
    G = nx.MultiGraph()
    for u, v in z_star:
        if (u, v) in G.edges or (v, u) in G.edges:
            continue
        G.add_edge(u, v)

    gamma = tsp.spanning_tree_distribution(G, z_star)

    assert {key: round(gamma[key], 4) for key in gamma} == solution_gamma


def test_asadpour_tsp():
    """
    Test the complete asadpour tsp algorithm with the fractional, symmetric
    Held Karp solution. This test also uses an incomplete graph as input.
    """
    # This version of Figure 2 has all of the edge weights multiplied by 100
    # and the 0 weight edges have a weight of 1.
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    edge_list = [
        (0, 1, 100),
        (0, 2, 100),
        (0, 5, 1),
        (1, 2, 100),
        (1, 4, 1),
        (2, 3, 1),
        (3, 4, 100),
        (3, 5, 100),
        (4, 5, 100),
        (1, 0, 100),
        (2, 0, 100),
        (5, 0, 1),
        (2, 1, 100),
        (4, 1, 1),
        (3, 2, 1),
        (4, 3, 100),
        (5, 3, 100),
        (5, 4, 100),
    ]

    G = nx.DiGraph()
    G.add_weighted_edges_from(edge_list)

    tour = nx_app.traveling_salesman_problem(
        G, weight="weight", method=nx_app.asadpour_atsp, seed=19
    )

    # Check that the returned list is a valid tour. Because this is an
    # incomplete graph, the conditions are not as strict. We need the tour to
    #
    #   Start and end at the same node
    #   Pass through every vertex at least once
    #   Have a total cost at most ln(6) / ln(ln(6)) = 3.0723 times the optimal
    #
    # For the second condition it is possible to have the tour pass through the
    # same vertex more then. Imagine that the tour on the complete version takes
    # an edge not in the original graph. In the output this is substituted with
    # the shortest path between those vertices, allowing vertices to appear more
    # than once.
    #
    # Even though we are using a fixed seed, multiple tours have been known to
    # be returned. The first two are from the original development of this test,
    # and the third one from issue #5913 on GitHub. If other tours are returned,
    # add it on the list of expected tours.
    expected_tours = [
        [0, 2, 3, 5, 4, 1, 0],
        [1, 4, 5, 0, 2, 3, 2, 1],
        [3, 2, 0, 1, 4, 5, 3],
        [3, 2, 1, 0, 5, 4, 3],
    ]

    assert tour in expected_tours


def test_asadpour_real_world():
    """
    This test uses airline prices between the six largest cities in the US.

        * New York City -> JFK
        * Los Angeles -> LAX
        * Chicago -> ORD
        * Houston -> IAH
        * Phoenix -> PHX
        * Philadelphia -> PHL

    Flight prices from August 2021 using Delta or American airlines to get
    nonstop flight. The brute force solution found the optimal tour to cost $872

    This test also uses the `source` keyword argument to ensure that the tour
    always starts at city 0.
    """
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G_array = np.array(
        [
            # JFK  LAX  ORD  IAH  PHX  PHL
            [0, 243, 199, 208, 169, 183],  # JFK
            [277, 0, 217, 123, 127, 252],  # LAX
            [297, 197, 0, 197, 123, 177],  # ORD
            [303, 169, 197, 0, 117, 117],  # IAH
            [257, 127, 160, 117, 0, 319],  # PHX
            [183, 332, 217, 117, 319, 0],  # PHL
        ]
    )

    node_list = ["JFK", "LAX", "ORD", "IAH", "PHX", "PHL"]

    expected_tours = [
        ["JFK", "LAX", "PHX", "ORD", "IAH", "PHL", "JFK"],
        ["JFK", "ORD", "PHX", "LAX", "IAH", "PHL", "JFK"],
    ]

    G = nx.from_numpy_array(G_array, nodelist=node_list, create_using=nx.DiGraph)

    tour = nx_app.traveling_salesman_problem(
        G, weight="weight", method=nx_app.asadpour_atsp, seed=37, source="JFK"
    )

    assert tour in expected_tours


def test_asadpour_real_world_path():
    """
    This test uses airline prices between the six largest cities in the US. This
    time using a path, not a cycle.

        * New York City -> JFK
        * Los Angeles -> LAX
        * Chicago -> ORD
        * Houston -> IAH
        * Phoenix -> PHX
        * Philadelphia -> PHL

    Flight prices from August 2021 using Delta or American airlines to get
    nonstop flight. The brute force solution found the optimal tour to cost $872
    """
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G_array = np.array(
        [
            # JFK  LAX  ORD  IAH  PHX  PHL
            [0, 243, 199, 208, 169, 183],  # JFK
            [277, 0, 217, 123, 127, 252],  # LAX
            [297, 197, 0, 197, 123, 177],  # ORD
            [303, 169, 197, 0, 117, 117],  # IAH
            [257, 127, 160, 117, 0, 319],  # PHX
            [183, 332, 217, 117, 319, 0],  # PHL
        ]
    )

    node_list = ["JFK", "LAX", "ORD", "IAH", "PHX", "PHL"]

    expected_paths = [
        ["ORD", "PHX", "LAX", "IAH", "PHL", "JFK"],
        ["JFK", "PHL", "IAH", "ORD", "PHX", "LAX"],
    ]

    G = nx.from_numpy_array(G_array, nodelist=node_list, create_using=nx.DiGraph)

    path = nx_app.traveling_salesman_problem(
        G, weight="weight", cycle=False, method=nx_app.asadpour_atsp, seed=56
    )

    assert path in expected_paths


def test_asadpour_disconnected_graph():
    """
    Test that the proper exception is raised when asadpour_atsp is given an
    disconnected graph.
    """

    G = nx.complete_graph(4, create_using=nx.DiGraph)
    # have to set edge weights so that if the exception is not raised, the
    # function will complete and we will fail the test
    nx.set_edge_attributes(G, 1, "weight")
    G.add_node(5)

    pytest.raises(nx.NetworkXError, nx_app.asadpour_atsp, G)


def test_asadpour_incomplete_graph():
    """
    Test that the proper exception is raised when asadpour_atsp is given an
    incomplete graph
    """

    G = nx.complete_graph(4, create_using=nx.DiGraph)
    # have to set edge weights so that if the exception is not raised, the
    # function will complete and we will fail the test
    nx.set_edge_attributes(G, 1, "weight")
    G.remove_edge(0, 1)

    pytest.raises(nx.NetworkXError, nx_app.asadpour_atsp, G)


def test_asadpour_empty_graph():
    """
    Test the asadpour_atsp function with an empty graph
    """
    G = nx.DiGraph()

    pytest.raises(nx.NetworkXError, nx_app.asadpour_atsp, G)


def test_asadpour_small_graphs():
    # 1 node
    G = nx.path_graph(1, create_using=nx.DiGraph)
    with pytest.raises(nx.NetworkXError, match="at least two nodes"):
        nx_app.asadpour_atsp(G)

    # 2 nodes
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 7), (1, 0, 8)])
    assert nx_app.asadpour_atsp(G) in [[0, 1], [1, 0]]
    assert nx_app.asadpour_atsp(G, source=1) == [1, 0]
    assert nx_app.asadpour_atsp(G, source=0) == [0, 1]


@pytest.mark.slow
def test_asadpour_integral_held_karp():
    """
    This test uses an integral held karp solution and the held karp function
    will return a graph rather than a dict, bypassing most of the asadpour
    algorithm.

    At first glance, this test probably doesn't look like it ensures that we
    skip the rest of the asadpour algorithm, but it does. We are not fixing a
    see for the random number generator, so if we sample any spanning trees
    the approximation would be different basically every time this test is
    executed but it is not since held karp is deterministic and we do not
    reach the portion of the code with the dependence on random numbers.
    """
    np = pytest.importorskip("numpy")

    G_array = np.array(
        [
            [0, 26, 63, 59, 69, 31, 41],
            [62, 0, 91, 53, 75, 87, 47],
            [47, 82, 0, 90, 15, 9, 18],
            [68, 19, 5, 0, 58, 34, 93],
            [11, 58, 53, 55, 0, 61, 79],
            [88, 75, 13, 76, 98, 0, 40],
            [41, 61, 55, 88, 46, 45, 0],
        ]
    )

    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)

    for _ in range(2):
        tour = nx_app.traveling_salesman_problem(G, method=nx_app.asadpour_atsp)

        assert [1, 3, 2, 5, 2, 6, 4, 0, 1] == tour


def test_directed_tsp_impossible():
    """
    Test the asadpour algorithm with a graph without a hamiltonian circuit
    """
    pytest.importorskip("numpy")

    # In this graph, once we leave node 0 we cannot return
    edges = [
        (0, 1, 10),
        (0, 2, 11),
        (0, 3, 12),
        (1, 2, 4),
        (1, 3, 6),
        (2, 1, 3),
        (2, 3, 2),
        (3, 1, 5),
        (3, 2, 1),
    ]

    G = nx.DiGraph()
    G.add_weighted_edges_from(edges)

    pytest.raises(nx.NetworkXError, nx_app.traveling_salesman_problem, G)


def test_simulated_annealing_rejected_move_no_inplace_mutation():
    # [0, 1, 2, 3, 0] (cost 40) is a strict local minimum under 1-1 swaps
    # (all 1-swap neighbors cost >= 2011), while 2-swap [0, 2, 3, 1, 0] costs 13.
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (0, 1, 10),
            (1, 2, 10),
            (2, 3, 10),
            (3, 0, 10),
            (0, 2, 1),
            (3, 1, 1),
            (1, 0, 1),
            (2, 1, 1000),
            (1, 3, 1000),
            (0, 3, 1000),
            (3, 2, 1000),
            (2, 0, 1000),
        ]
    )
    init = [0, 1, 2, 3, 0]
    cycle = nx_app.simulated_annealing_tsp(
        G,
        init,
        source=0,
        temp=1e-12,
        move="1-1",
        max_iterations=5,
        N_inner=50,
        seed=42,
    )
    assert cycle == [0, 1, 2, 3, 0]


def test_threshold_accepting_rejected_move_no_inplace_mutation():
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (0, 1, 10),
            (1, 2, 10),
            (2, 3, 10),
            (3, 0, 10),
            (0, 2, 1),
            (3, 1, 1),
            (1, 0, 1),
            (2, 1, 1000),
            (1, 3, 1000),
            (0, 3, 1000),
            (3, 2, 1000),
            (2, 0, 1000),
        ]
    )
    init = [0, 1, 2, 3, 0]
    cycle = nx_app.threshold_accepting_tsp(
        G,
        init,
        source=0,
        threshold=0,
        move="1-1",
        max_iterations=5,
        N_inner=50,
        seed=42,
    )
    assert cycle == [0, 1, 2, 3, 0]


def test_two_node_self_loop_tsp():
    G = nx.Graph()
    G.add_edge(0, 0, weight=1)
    G.add_edge(0, 1, weight=5)

    assert nx_app.greedy_tsp(G, source=0) == [0, 1, 0]
    assert nx_app.simulated_annealing_tsp(G, [0, 1, 0], source=0) == [0, 1, 0]
    assert nx_app.simulated_annealing_tsp(G, "greedy", source=0) == [0, 1, 0]
    assert nx_app.threshold_accepting_tsp(G, [0, 1, 0], source=0) == [0, 1, 0]
    assert nx_app.threshold_accepting_tsp(G, "greedy", source=0) == [0, 1, 0]


def _asymmetric_fractional_metric_graph():
    base = nx.DiGraph()
    base.add_weighted_edges_from(
        [
            (0, 1, 100),
            (1, 2, 100),
            (2, 0, 100),
            (1, 0, 150),
            (2, 1, 150),
            (0, 2, 150),
            (3, 5, 100),
            (5, 4, 100),
            (4, 3, 100),
            (5, 3, 150),
            (4, 5, 150),
            (3, 4, 150),
            (0, 5, 1),
            (5, 0, 2),
            (1, 4, 1),
            (4, 1, 2),
            (2, 3, 1),
            (3, 2, 1),
        ]
    )
    dist = dict(nx.all_pairs_dijkstra_path_length(base))
    G = nx.DiGraph()
    for u in range(6):
        for v in range(6):
            if u != v:
                G.add_edge(u, v, weight=dist[u][v])
    return G


def test_asadpour_fractional_source_no_mutation_and_orientation():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G = _asymmetric_fractional_metric_graph()
    orig_nodes = {n: dict(d) for n, d in G.nodes(data=True)}
    orig_edges = {(u, v): dict(d) for u, v, d in G.edges(data=True)}

    # With seed=1, the first sampled tree has weight 401 while a later sample has
    # weight 203, verifying minimum-weight tree selection, orientation, source
    # preservation, and zero input mutation.
    tour = nx_app.asadpour_atsp(G, source=0, seed=1)

    assert tour[0] == 0 and tour[-1] == 0
    assert len(tour) == len(G) + 1
    assert set(tour) == set(G)
    assert {n: dict(d) for n, d in G.nodes(data=True)} == orig_nodes
    assert {(u, v): dict(d) for u, v, d in G.edges(data=True)} == orig_edges
    cost = sum(G[u][v]["weight"] for u, v in pairwise(tour))
    assert cost <= 310


def test_asadpour_fractional_custom_weight():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    base = _asymmetric_fractional_metric_graph()
    G = nx.DiGraph()
    for u, v, d in base.edges(data=True):
        c = d["weight"]
        G.add_edge(u, v, cost=c, weight=500 - c)

    orig_nodes = {n: dict(d) for n, d in G.nodes(data=True)}
    orig_edges = {(u, v): dict(d) for u, v, d in G.edges(data=True)}

    tour = nx_app.asadpour_atsp(G, weight="cost", source=0, seed=19)

    assert tour[0] == 0 and tour[-1] == 0
    assert len(tour) == len(G) + 1
    assert set(tour) == set(G)
    assert {n: dict(d) for n, d in G.nodes(data=True)} == orig_nodes
    assert {(u, v): dict(d) for u, v, d in G.edges(data=True)} == orig_edges
    cost = sum(G[u][v]["cost"] for u, v in pairwise(tour))
    assert cost <= 310


def test_held_karp_ascent_four_node_no_nonetype_crash():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Non-Hamiltonian infeasible LP graphs (every 1-arborescence has out_deg(1) >= 2)
    # must raise NetworkXError rather than crashing or returning a bogus finite bound.
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [(0, 1, 1), (1, 0, 1), (1, 2, 1), (1, 3, 1), (2, 0, 1), (3, 0, 1)]
    )
    orig_edges = {(u, v): dict(d) for u, v, d in G.edges(data=True)}
    with pytest.raises(nx.NetworkXError):
        tsp.held_karp_ascent(G)
    assert {(u, v): dict(d) for u, v, d in G.edges(data=True)} == orig_edges

    # Complete 4-node graph with infinite weights on non-cycle edges (also LP-infeasible)
    C = nx.complete_graph(4, create_using=nx.DiGraph)
    for u, v in C.edges():
        C[u][v]["weight"] = float("inf")
    for u, v in [(0, 1), (1, 2), (1, 3), (2, 0), (3, 0)]:
        C[u][v]["weight"] = 1.0
    orig_c = {(u, v): dict(d) for u, v, d in C.edges(data=True)}
    with pytest.raises(nx.NetworkXError):
        tsp.held_karp_ascent(C)
    assert {(u, v): dict(d) for u, v, d in C.edges(data=True)} == orig_c

    # Strongly connected 5-node graph with a cycle cover whose Held-Karp LP is
    # still infeasible (subtour cut {0, 4} = 0) must terminate and raise NetworkXError.
    S = nx.DiGraph()
    S.add_weighted_edges_from(
        [
            (0, 1, 10.0),
            (0, 2, 10.0),
            (0, 4, 2.0),
            (1, 2, 20.0),
            (2, 1, 10.0),
            (2, 3, 20.0),
            (2, 4, 5.0),
            (3, 0, 2.0),
            (3, 1, 1.0),
            (3, 2, 1.0),
            (4, 0, 10.0),
        ]
    )
    with pytest.raises(nx.NetworkXError):
        tsp.held_karp_ascent(S)

    # Valid Hamiltonian 4-node graph with infinite weights on unused edges returns
    # the exact optimal tour without crashing or mutating input.
    H = nx.complete_graph(4, create_using=nx.DiGraph)
    for u, v in H.edges():
        H[u][v]["weight"] = float("inf")
    for u, v, w in [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0), (1, 3, 2.0)]:
        H[u][v]["weight"] = w
    orig_h = {(u, v): dict(d) for u, v, d in H.edges(data=True)}
    opt_h, z_h = tsp.held_karp_ascent(H)
    assert opt_h == pytest.approx(4.0)
    assert isinstance(z_h, nx.DiGraph)
    assert nx.utils.edges_equal(
        z_h.edges, [(0, 1), (1, 2), (2, 3), (3, 0)], directed=True
    )
    assert {(u, v): dict(d) for u, v, d in H.edges(data=True)} == orig_h


def test_held_karp_ascent_pruning_exact_lower_bound():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G = nx.complete_graph(4, create_using=nx.DiGraph)
    weights = {
        (0, 1): 1,
        (0, 2): 1,
        (0, 3): 1,
        (1, 0): 1,
        (2, 0): 100,
        (3, 0): 100,
        (1, 2): 1,
        (1, 3): 10,
        (2, 1): 10,
        (2, 3): 1,
        (3, 1): 10,
        (3, 2): 10,
    }
    for (u, v), w in weights.items():
        G[u][v]["weight"] = w

    opt_hk, z_star = tsp.held_karp_ascent(G)
    assert opt_hk == pytest.approx(13.0)
    assert not isinstance(z_star, dict)
    assert {(u, v): d["weight"] for u, v, d in G.edges(data=True)} == weights


def test_held_karp_ascent_custom_weight_and_unweighted():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Custom weight="cost" with adversarial decoy "weight"
    G = nx.complete_graph(4, create_using=nx.DiGraph)
    costs = {
        (0, 1): 1,
        (0, 2): 1,
        (0, 3): 1,
        (1, 0): 1,
        (2, 0): 100,
        (3, 0): 100,
        (1, 2): 1,
        (1, 3): 10,
        (2, 1): 10,
        (2, 3): 1,
        (3, 1): 10,
        (3, 2): 10,
    }
    for (u, v), c in costs.items():
        G[u][v]["cost"] = c
        G[u][v]["weight"] = 101 - c
    orig_edges = {(u, v): dict(d) for u, v, d in G.edges(data=True)}

    opt_hk, z_star = tsp.held_karp_ascent(G, weight="cost")
    assert opt_hk == pytest.approx(13.0)
    assert {(u, v): dict(d) for u, v, d in G.edges(data=True)} == orig_edges

    # Unweighted complete DiGraph: no KeyError and no spurious weight attrs leaked
    U = nx.complete_graph(4, create_using=nx.DiGraph)
    opt_u, z_u = tsp.held_karp_ascent(U)
    assert opt_u == pytest.approx(4.0)
    assert all(d == {} for _, _, d in U.edges(data=True))


def test_held_karp_ascent_no_mutation_on_integral_return():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G_array = np.array(
        [
            [0, 97, 60, 73, 17, 52],
            [97, 0, 41, 52, 90, 30],
            [60, 41, 0, 21, 35, 41],
            [73, 52, 21, 0, 95, 46],
            [17, 90, 35, 95, 0, 81],
            [52, 30, 41, 46, 81, 0],
        ]
    )
    G = nx.from_numpy_array(G_array, create_using=nx.DiGraph)
    orig_edges = {(u, v): dict(d) for u, v, d in G.edges(data=True)}

    opt_hk, z_star = tsp.held_karp_ascent(G)
    assert round(opt_hk, 2) == 207.00
    assert {(u, v): dict(d) for u, v, d in G.edges(data=True)} == orig_edges
    for u, v, d in z_star.edges(data=True):
        assert d["weight"] == orig_edges[(u, v)]["weight"]


def test_held_karp_ascent_small_graphs():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G2 = nx.DiGraph()
    G2.add_weighted_edges_from([(0, 1, 7), (1, 0, 8)])
    opt_hk, z_star = tsp.held_karp_ascent(G2)
    assert opt_hk == pytest.approx(15.0)
    assert nx.utils.edges_equal(z_star.edges, [(0, 1), (1, 0)], directed=True)
    assert z_star[0][1]["weight"] == 7
    assert z_star[1][0]["weight"] == 8
    assert nx.utils.edges_equal(G2.edges, [(0, 1), (1, 0)], directed=True)

    with pytest.raises(nx.NetworkXError):
        tsp.held_karp_ascent(nx.DiGraph())

    G1 = nx.DiGraph()
    G1.add_node(0)
    with pytest.raises(nx.NetworkXError):
        tsp.held_karp_ascent(G1)


def test_held_karp_ascent_scale_aware_tolerance_and_selfloops():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Tiny weights (1e-15 scale) must not be swallowed by an absolute floor.
    G_tiny = nx.complete_graph(4, create_using=nx.DiGraph)
    tiny_weights = {
        (0, 1): 1e-15,
        (0, 2): 1e-15,
        (0, 3): 1e-15,
        (1, 0): 1e-15,
        (2, 0): 1e-13,
        (3, 0): 1e-13,
        (1, 2): 1e-15,
        (1, 3): 1e-14,
        (2, 1): 1e-14,
        (2, 3): 1e-15,
        (3, 1): 1e-14,
        (3, 2): 1e-14,
    }
    for (u, v), w in tiny_weights.items():
        G_tiny[u][v]["weight"] = w
    opt_tiny, z_tiny = tsp.held_karp_ascent(G_tiny)
    assert opt_tiny == pytest.approx(1.3e-14, rel=1e-12, abs=0)
    assert not isinstance(z_tiny, dict)

    # A single huge decoy edge (1e15) must not inflate tolerance for small tour edges.
    G_mixed = nx.complete_graph(4, create_using=nx.DiGraph)
    mixed_weights = {
        (0, 1): 1.0,
        (1, 2): 1.0,
        (2, 3): 1.0,
        (3, 0): 1.0,
        (0, 2): 1.5,
        (2, 1): 1.5,
        (1, 3): 1.5,
        (3, 2): 1.5,
        (0, 3): 1.5,
        (1, 0): 1.5,
        (2, 0): 1.5,
        (3, 1): 1e15,
    }
    for (u, v), w in mixed_weights.items():
        G_mixed[u][v]["weight"] = w
    G_mixed.add_edge(0, 0, weight=0.1)
    G_mixed.add_edge(1, 1, weight=0.1)
    orig_mixed = {(u, v): dict(d) for u, v, d in G_mixed.edges(data=True)}
    opt_mixed, z_mixed = tsp.held_karp_ascent(G_mixed)
    assert opt_mixed == pytest.approx(4.0, rel=1e-12, abs=0)
    assert not isinstance(z_mixed, dict)
    assert all(u != v for u, v in z_mixed.edges())
    assert {(u, v): dict(d) for u, v, d in G_mixed.edges(data=True)} == orig_mixed

    # Large weights (1e12 scale) must preserve exact optimal selection.
    G_large = nx.complete_graph(4, create_using=nx.DiGraph)
    for u, v in G_large.edges():
        G_large[u][v]["weight"] = 1e12 + 100.0
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        G_large[u][v]["weight"] = 1e12
    opt_large, z_large = tsp.held_karp_ascent(G_large)
    assert opt_large == pytest.approx(4e12, rel=1e-12, abs=0)
    assert not isinstance(z_large, dict)


def test_traveling_salesman_problem_weight_none():
    G = nx.Graph()
    G.add_edge(0, 1, weight=100)
    G.add_edge(0, 2, weight=1)
    G.add_edge(2, 3, weight=1)
    G.add_edge(3, 1, weight=1)
    path = nx_app.traveling_salesman_problem(G, nodes=[0, 1], weight=None, cycle=False)
    assert path in ([0, 1], [1, 0])


def test_asadpour_fractional_hidden_reverse_edge_symmetrized_z_star():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G = _asymmetric_fractional_metric_graph()
    # Node 0 precedes node 2, (2, 0) is in the fractional support, and (0, 2)
    # is not required by the support. Hiding (0, 2) via weight=None must not
    # produce an asymmetric z_star or raise KeyError in spanning_tree_distribution.
    G[0][2]["weight"] = None

    tour = nx_app.asadpour_atsp(G, source=0, seed=19)
    assert tour[0] == 0 and tour[-1] == 0
    assert len(tour) == len(G) + 1
    assert set(tour) == set(G)
    assert all(G[u][v]["weight"] is not None for u, v in pairwise(tour))

    _, z_star = tsp.held_karp_ascent(G)
    assert isinstance(z_star, dict)
    assert (2, 0) in z_star
    assert (0, 2) in z_star
    assert z_star[(0, 2)] == pytest.approx(z_star[(2, 0)])

    # Direct spanning_tree_distribution call with a half-keyed dict
    z_half = dict(z_star)
    del z_half[(0, 2)]
    z_support = nx.MultiGraph()
    for u, v in z_star:
        if (u, v) not in z_support.edges:
            z_support.add_edge(u, v)
    gamma = tsp.spanning_tree_distribution(z_support, z_half)
    assert len(gamma) == z_support.number_of_edges()


def test_held_karp_ascent_two_node_nonfinite_weights():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    for bad_weight in (
        float("inf"),
        float("-inf"),
        float("nan"),
        Decimal("NaN"),
        Decimal("sNaN"),
    ):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, bad_weight), (1, 0, 1.0)])
        with pytest.raises(nx.NetworkXError, match="No minimum 1-arborescence"):
            tsp.held_karp_ascent(G)


def test_held_karp_ascent_four_node_hamiltonian_deterministic():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    edges = [
        (0, 1, 10),
        (0, 3, 1),
        (1, 0, 1),
        (1, 2, 10),
        (2, 3, 10),
        (3, 0, 10),
        (3, 1, 1),
        (3, 2, 1),
    ]
    G_complete = nx.complete_graph(4, create_using=nx.DiGraph)
    for u, v in G_complete.edges():
        G_complete[u][v]["weight"] = math.inf
    for u, v, w in edges:
        G_complete[u][v]["weight"] = w

    G_incomplete = nx.DiGraph()
    G_incomplete.add_weighted_edges_from(edges)

    expected_tour = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for graph in (G_complete, G_incomplete):
        for _ in range(10):
            opt_hk, z_star = tsp.held_karp_ascent(graph)
            assert opt_hk == pytest.approx(40.0)
            assert isinstance(z_star, nx.DiGraph)
            assert nx.utils.edges_equal(z_star.edges, expected_tour, directed=True)

    tour = nx_app.asadpour_atsp(G_complete, source=0, seed=0)
    assert tour == [0, 1, 2, 3, 0]
    assert sum(G_complete[u][v]["weight"] for u, v in pairwise(tour)) == pytest.approx(
        40.0
    )

    # Non-comparable mixed node labels must also be handled deterministically.
    mapping = {0: 0, 1: "a", 2: 2, 3: "b"}
    G_mixed = nx.relabel_nodes(G_complete, mapping)
    opt_m, z_m = tsp.held_karp_ascent(G_mixed)
    assert opt_m == pytest.approx(40.0)
    assert isinstance(z_m, nx.DiGraph)
    assert nx.utils.edges_equal(
        z_m.edges,
        [(mapping[u], mapping[v]) for u, v in expected_tour],
        directed=True,
    )


@pytest.mark.parametrize("nan_val", [float("nan"), Decimal("NaN"), Decimal("sNaN")])
def test_held_karp_ascent_unused_nan_edges(nan_val):
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Add unused NaN/sNaN edge FIRST so min(out_weights) would hit it first if unfiltered.
    G = nx.DiGraph()
    G.add_edge(0, 2, weight=nan_val)
    G.add_edge(2, 0, weight=nan_val)
    G.add_weighted_edges_from(
        [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
            (3, 0, 1.0),
            (0, 3, 5.0),
            (1, 0, 5.0),
            (1, 3, 5.0),
            (2, 1, 5.0),
            (3, 1, 5.0),
            (3, 2, 5.0),
        ]
    )
    opt_hk, z_star = tsp.held_karp_ascent(G)
    assert opt_hk == pytest.approx(4.0)
    assert isinstance(z_star, nx.DiGraph)
    assert nx.utils.edges_equal(
        z_star.edges, [(0, 1), (1, 2), (2, 3), (3, 0)], directed=True
    )

    tour = nx_app.asadpour_atsp(G, source=0, seed=0)
    assert tour == [0, 1, 2, 3, 0]

    # Fractional Asadpour graph with an unused NaN/sNaN edge must also succeed
    # cleanly through _edge_weight and flow_G without ValueError/InvalidOperation.
    F = _asymmetric_fractional_metric_graph()
    F[0][2]["weight"] = nan_val
    ftour = nx_app.asadpour_atsp(F, source=0, seed=19)
    assert ftour[0] == 0 and ftour[-1] == 0
    assert len(ftour) == len(F) + 1
    assert set(ftour) == set(F)
    assert (0, 2) not in list(pairwise(ftour))


def test_held_karp_ascent_decimal_and_fraction_weights():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    raw_edges = [
        (0, 1, 10),
        (0, 3, 1),
        (1, 0, 1),
        (1, 2, 10),
        (2, 3, 10),
        (3, 0, 10),
        (3, 1, 1),
        (3, 2, 1),
    ]
    expected_tour = [(0, 1), (1, 2), (2, 3), (3, 0)]

    for wrap, inf_val in (
        (lambda x: Decimal(str(x)), Decimal("Infinity")),
        (lambda x: Fraction(x, 1), math.inf),
    ):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(u, v, wrap(w)) for u, v, w in raw_edges])
        orig_g = {(u, v): dict(d) for u, v, d in G.edges(data=True)}
        opt_hk, z_star = tsp.held_karp_ascent(G)
        assert opt_hk == pytest.approx(40.0)
        assert isinstance(z_star, nx.DiGraph)
        assert nx.utils.edges_equal(z_star.edges, expected_tour, directed=True)
        assert {(u, v): dict(d) for u, v, d in G.edges(data=True)} == orig_g

        C = nx.complete_graph(4, create_using=nx.DiGraph)
        for u, v in C.edges():
            C[u][v]["weight"] = inf_val
        for u, v, w in raw_edges:
            C[u][v]["weight"] = wrap(w)
        opt_c, z_c = tsp.held_karp_ascent(C)
        assert opt_c == pytest.approx(40.0)
        assert isinstance(z_c, nx.DiGraph)
        assert nx.utils.edges_equal(z_c.edges, expected_tour, directed=True)

    # Fractional asymmetric graph exercising non-terminating (1/3) dual steps
    base = _asymmetric_fractional_metric_graph()
    for wrap in (lambda x: Decimal(str(x)), lambda x: Fraction(x, 1)):
        F = nx.DiGraph()
        for u, v, d in base.edges(data=True):
            F.add_edge(u, v, weight=wrap(d["weight"]))
        opt_f, z_f = tsp.held_karp_ascent(F)
        assert opt_f == pytest.approx(304.0, rel=1e-9)
        assert isinstance(z_f, dict)


def test_held_karp_ascent_huge_unused_edges_feasible():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # 7-node feasible Hamiltonian graph where min_slope <= 0 arborescence
    # picks two 1e308 unused edges (summing to inf) when candidate_t == inf.
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (0, 4, 1.0),
            (4, 1, 1.0),
            (1, 2, 1.0),
            (2, 6, 1.0),
            (6, 3, 1.0),
            (4, 5, 1.0),
            (5, 0, 1.0),
            (0, 3, 10.0),
            (3, 1, 1e308),
            (3, 2, 1e308),
            (1, 4, 10.0),
            (3, 6, 10.0),
            (6, 2, 10.0),
            (2, 1, 10.0),
        ]
    )
    opt_hk, z_star = tsp.held_karp_ascent(G)
    assert math.isfinite(opt_hk)
    assert opt_hk == pytest.approx(52.0)
    assert isinstance(z_star, nx.DiGraph)
    assert nx.utils.edges_equal(
        z_star.edges,
        [(0, 3), (3, 6), (6, 2), (2, 1), (1, 4), (4, 5), (5, 0)],
        directed=True,
    )

    # Also test when both predecessor-max and successor-max sums overflow to inf
    G2 = G.copy()
    G2.add_edge(6, 5, weight=1e308)
    opt_hk2, z_star2 = tsp.held_karp_ascent(G2)
    assert math.isfinite(opt_hk2)
    assert opt_hk2 == pytest.approx(52.0)
    assert isinstance(z_star2, nx.DiGraph)


def test_held_karp_ascent_low_precision_numpy_floats():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Low-precision np.float32 / np.float16 must be promoted to Python float so
    # NEP 50 arithmetic does not stall or lose precision during dual ascent.
    raw_edges = [
        (0, 1, 10),
        (0, 3, 1),
        (1, 0, 1),
        (1, 2, 10),
        (2, 3, 10),
        (3, 0, 10),
        (3, 1, 1),
        (3, 2, 1),
    ]
    for dtype in (np.float32, np.float16):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(u, v, dtype(w)) for u, v, w in raw_edges])
        opt_hk, z_star = tsp.held_karp_ascent(G)
        assert opt_hk == pytest.approx(40.0)
        assert isinstance(z_star, nx.DiGraph)
        assert nx.utils.edges_equal(
            z_star.edges, [(0, 1), (1, 2), (2, 3), (3, 0)], directed=True
        )

    # Non-terminating fractional step with np.float16 weights
    base = _asymmetric_fractional_metric_graph()
    F16 = nx.DiGraph()
    for u, v, d in base.edges(data=True):
        F16.add_edge(u, v, weight=np.float16(d["weight"]))
    opt_16, z_16 = tsp.held_karp_ascent(F16)
    assert opt_16 == pytest.approx(304.0, rel=1e-3)
    assert isinstance(z_16, dict)

    # Large np.float16 weights where NEP 50 float16 rounding would stall ascent
    H16 = nx.complete_graph(4, create_using=nx.DiGraph)
    for u, v in H16.edges():
        H16[u][v]["weight"] = np.float16(1024.0)
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        H16[u][v]["weight"] = np.float16(1022.0)
    H16[0][2]["weight"] = np.float16(1000.0)
    H16[0][3]["weight"] = np.float16(1000.0)
    opt_h16, _ = tsp.held_karp_ascent(H16)
    assert opt_h16 == pytest.approx(4069.0)


def test_held_karp_ascent_tolerance_slack_step_distance():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Near-tied arborescences with large opposing weights into/out of node 1 so
    # every tour cancels +1e6 / -1e6 (true optimum 3.0) while edge scales differ.
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (0, 1, 1e6),
            (2, 1, 1e6),
            (3, 1, 1e6),
            (1, 2, -1e6 + 1.0 + 5e-7),
            (1, 3, -1e6 + 1.0),
            (1, 0, -1e6 + 1.0),
            (2, 0, 1.0),
            (3, 0, 1.0),
            (0, 3, 1.0),
            (3, 2, 1.0 + 1e-13),
            (2, 3, 1.0),
            (0, 2, 1.0),
        ]
    )
    opt_hk, _ = tsp.held_karp_ascent(G)
    assert math.isfinite(opt_hk)
    assert opt_hk == pytest.approx(3.0, abs=2e-6)


@pytest.mark.parametrize("neg_inf", [-math.inf, Decimal("-Infinity")])
def test_held_karp_ascent_negative_inf_rejected(neg_inf):
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # -inf on an edge NOT incident to n_root (node 0) must raise NetworkXError.
    G = nx.complete_graph(4, create_using=nx.DiGraph)
    for u, v in G.edges():
        G[u][v]["weight"] = Decimal("1") if isinstance(neg_inf, Decimal) else 1.0
    G[2][3]["weight"] = neg_inf
    with pytest.raises(nx.NetworkXError):
        tsp.held_karp_ascent(G)


def test_held_karp_ascent_mixed_decimal_and_fraction_with_int():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Mixed Decimal + int + missing default weight (1) requiring dual ascent
    G_dec = nx.DiGraph()
    G_dec.add_weighted_edges_from(
        [
            (0, 1, Decimal("10")),
            (0, 3, 1),
            (1, 2, Decimal("10")),
            (2, 3, 10),
            (3, 0, Decimal("10")),
            (3, 1, 1),
        ]
    )
    # Missing weight attributes default to int 1
    G_dec.add_edge(1, 0)
    G_dec.add_edge(3, 2)
    orig_dec = {(u, v): dict(d) for u, v, d in G_dec.edges(data=True)}
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        opt_d, z_d = tsp.held_karp_ascent(G_dec)
    assert opt_d == pytest.approx(40.0)
    assert isinstance(z_d, nx.DiGraph)
    assert nx.utils.edges_equal(
        z_d.edges, [(0, 1), (1, 2), (2, 3), (3, 0)], directed=True
    )
    assert {(u, v): dict(d) for u, v, d in G_dec.edges(data=True)} == orig_dec

    # Mixed Fraction + int + missing default weight must remain exact Fraction
    # (no float degradation when taking rational steps)
    G_fr = nx.DiGraph()
    G_fr.add_weighted_edges_from(
        [
            (0, 1, Fraction(1) + Fraction(1, 10**13)),
            (1, 3, 1),
            (3, 2, 1),
            (2, 0, Fraction(1)),
            (0, 2, Fraction(1)),
            (2, 3, 1),
            (3, 1, Fraction(1)),
            (1, 2, 10),
            (2, 1, 10),
            (0, 3, 10),
            (3, 0, 10),
        ]
    )
    G_fr.add_edge(1, 0)  # default int 1
    opt_f, z_f = tsp.held_karp_ascent(G_fr)
    assert opt_f == 4.0
    assert isinstance(z_f, nx.DiGraph)
    assert nx.utils.edges_equal(
        z_f.edges, [(0, 2), (2, 3), (3, 1), (1, 0)], directed=True
    )


def test_held_karp_ascent_exact_fraction_and_high_prec_decimal():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # 1e-13 difference on pure Fraction: lexicographically earlier tour costs
    # 4 + 1e-13 while true optimal tour costs exact 4.
    G_eps = nx.DiGraph()
    G_eps.add_weighted_edges_from(
        [
            (0, 1, Fraction(1) + Fraction(1, 10**13)),
            (1, 3, Fraction(1)),
            (3, 2, Fraction(1)),
            (2, 0, Fraction(1)),
            (0, 2, Fraction(1)),
            (2, 3, Fraction(1)),
            (3, 1, Fraction(1)),
            (1, 0, Fraction(1)),
            (1, 2, Fraction(10)),
            (2, 1, Fraction(10)),
            (0, 3, Fraction(10)),
            (3, 0, Fraction(10)),
        ]
    )
    opt_eps, z_eps = tsp.held_karp_ascent(G_eps)
    assert opt_eps == 4.0
    assert isinstance(z_eps, nx.DiGraph)
    assert nx.utils.edges_equal(
        z_eps.edges, [(0, 2), (2, 3), (3, 1), (1, 0)], directed=True
    )

    # 10**15 cancellation on both Fraction and default-precision (28-digit) Decimal:
    # lexicographically earlier tour costs 200 while optimal tour costs 2.
    big = 10**15
    for wrap in (lambda x: Fraction(x, 1), lambda x: Decimal(str(x))):
        G_cancel = nx.DiGraph()
        G_cancel.add_weighted_edges_from(
            [
                (0, 1, wrap(big)),
                (0, 2, wrap(big)),
                (0, 3, wrap(big)),
                (2, 0, wrap(-big)),
                (2, 1, wrap(-big)),
                (2, 3, wrap(-big)),
                (1, 3, wrap(100)),
                (3, 2, wrap(100)),
                (3, 1, wrap(1)),
                (1, 0, wrap(1)),
                (1, 2, wrap(1000)),
                (3, 0, wrap(1000)),
            ]
        )
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.FloatOperation] = True
            opt_c, z_c = tsp.held_karp_ascent(G_cancel)
        assert opt_c == 2.0
        assert isinstance(z_c, nx.DiGraph)
        assert nx.utils.edges_equal(
            z_c.edges, [(0, 2), (2, 3), (3, 1), (1, 0)], directed=True
        )

    # Decimal with FloatOperation trap on fractional polytope + Decimal("Infinity")
    base = _asymmetric_fractional_metric_graph()
    F_dec = nx.DiGraph()
    for u, v, d in base.edges(data=True):
        F_dec.add_edge(u, v, weight=Decimal(str(d["weight"])))
    F_dec[0][2]["weight"] = Decimal("Infinity")
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        opt_fd, z_fd = tsp.held_karp_ascent(F_dec)
    assert opt_fd == pytest.approx(304.0, rel=1e-9)
    assert isinstance(z_fd, dict)

    # Exact Fraction ridge zig-zag graph must terminate with exact optimum 271/14
    rng = random.Random(42)
    for _ in range(3):
        n = rng.choice([4, 5, 6, 7])
        G_zz = nx.DiGraph()
        perm = list(range(n))
        rng.shuffle(perm)
        for i in range(n):
            G_zz.add_edge(
                perm[i],
                perm[(i + 1) % n],
                weight=Fraction(rng.randint(-50, 100), rng.choice([1, 2, 3, 7])),
            )
        for u in range(n):
            for v in range(n):
                if u != v and not G_zz.has_edge(u, v) and rng.random() < 0.7:
                    G_zz.add_edge(
                        u,
                        v,
                        weight=Fraction(
                            rng.randint(-50, 100), rng.choice([1, 2, 3, 7])
                        ),
                    )
    opt_zz, z_zz = tsp.held_karp_ascent(G_zz)
    assert opt_zz == pytest.approx(271 / 14, rel=1e-12, abs=0)
    assert isinstance(z_zz, nx.DiGraph)


def test_held_karp_ascent_extreme_cancelling_floats():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [
            (0, 1, 1e308),
            (0, 2, 1e308),
            (0, 3, 1e308 - 1e295),
            (1, 2, 1.0),
            (1, 3, 1.0),
            (1, 0, 1.0),
            (2, 3, -1e308),
            (2, 0, -1e308),
            (2, 1, -1e308),
            (3, 0, 1.0),
            (3, 1, 1.0),
            (3, 2, 1.0),
        ]
    )
    opt_hk, z_star = tsp.held_karp_ascent(G)
    assert math.isfinite(opt_hk)
    expected = (1e308 - 1e295) - 1e308
    assert opt_hk == pytest.approx(expected, rel=1e-12, abs=0)
    assert opt_hk == pytest.approx(-1e295, rel=1e-3, abs=0)
    assert isinstance(z_star, nx.DiGraph)


def test_held_karp_ascent_rank_deficient_raw86():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    raw86_edges = [
        (0, 5, Fraction(41, 1)),
        (0, 3, Fraction(47, 3)),
        (5, 2, Fraction(98, 1)),
        (5, 1, Fraction(-37, 7)),
        (5, 3, Fraction(-52, 3)),
        (2, 3, Fraction(76, 3)),
        (2, 0, Fraction(49, 1)),
        (3, 1, Fraction(89, 3)),
        (3, 2, Fraction(19, 1)),
        (1, 4, Fraction(20, 1)),
        (1, 0, Fraction(-50, 1)),
        (1, 2, Fraction(-7, 1)),
        (1, 3, Fraction(-57, 7)),
        (1, 5, Fraction(-44, 1)),
        (4, 0, Fraction(40, 1)),
    ]
    expected_tour = [(0, 5), (5, 2), (2, 3), (3, 1), (1, 4), (4, 0)]

    # Unscaled exact Fraction (triggers uncentered d_ray false infeasible bug)
    G_fr = nx.DiGraph()
    G_fr.add_weighted_edges_from(raw86_edges)
    opt_fr, z_fr = tsp.held_karp_ascent(G_fr)
    assert opt_fr == pytest.approx(254.0, rel=1e-12, abs=0)
    assert isinstance(z_fr, nx.DiGraph)
    assert nx.utils.edges_equal(z_fr.edges, expected_tour, directed=True)

    # Scaled by 21 across Fraction, int, float, Decimal (FloatOperation trap & prec=10)
    scaled_edges = [(u, v, int(21 * w)) for u, v, w in raw86_edges]
    for wrap in (
        lambda x: Fraction(x, 1),
        int,
        float,
    ):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(u, v, wrap(w)) for u, v, w in scaled_edges])
        opt_hk, z_star = tsp.held_karp_ascent(G)
        assert opt_hk == pytest.approx(5334.0, rel=1e-12, abs=0)
        assert isinstance(z_star, nx.DiGraph)
        assert nx.utils.edges_equal(z_star.edges, expected_tour, directed=True)

    for prec in (28, 10):
        G_dec = nx.DiGraph()
        G_dec.add_weighted_edges_from([(u, v, Decimal(w)) for u, v, w in scaled_edges])
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            ctx.traps[decimal.FloatOperation] = True
            opt_dec, z_dec = tsp.held_karp_ascent(G_dec)
        assert opt_dec == pytest.approx(5334.0, rel=1e-9, abs=0)
        assert isinstance(z_dec, nx.DiGraph)
        assert nx.utils.edges_equal(z_dec.edges, expected_tour, directed=True)


def test_held_karp_ascent_rejects_string_and_buffer_weights():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    bad_weights = [
        "2.5",
        b"2.5",
        bytearray(b"2.5"),
        memoryview(b"2.5"),
        np.str_("2.5"),
        np.bytes_(b"2.5"),
    ]
    for bad_w in bad_weights:
        G4 = nx.complete_graph(4, create_using=nx.DiGraph)
        for u, v in G4.edges():
            G4[u][v]["weight"] = 1.0
        G4[0][1]["weight"] = bad_w
        with pytest.raises(TypeError):
            tsp.held_karp_ascent(G4)

        G2 = nx.DiGraph()
        G2.add_weighted_edges_from([(0, 1, bad_w), (1, 0, 1.0)])
        with pytest.raises(TypeError):
            tsp.held_karp_ascent(G2)


def test_held_karp_ascent_numeric_state_transition_parity():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # 1. Non-trivial n=25 sparse integer-weighted directed graph where the first
    # ascent step is non-dyadic (19/3), transitioning pi_dict from int to float
    # with a 1-ULP float tie (1 + 2*(19/3) vs 20 - 19/3) that requires cached
    # pi_has_float to update immediately.
    n = 25
    edges25 = {(i, (i + 1) % n): 10 for i in range(n)}
    edges25[(2, 3)] = 20
    edges25[(3, 4)] = 20
    edges25[(1, 3)] = 1
    edges25[(1, 4)] = 1
    for i in range(0, n, 6):
        edges25[(i, (i + 7) % n)] = 150 + i
    G25 = nx.DiGraph()
    G25.add_weighted_edges_from((u, v, w) for (u, v), w in edges25.items())
    expected_tour25 = [(i, (i + 1) % n) for i in range(n)]
    opt25, sol25 = tsp.held_karp_ascent(G25)
    assert opt25 == pytest.approx(270.0, rel=1e-12, abs=0)
    assert isinstance(sol25, nx.DiGraph)
    assert nx.utils.edges_equal(sol25.edges, expected_tour25, directed=True)

    # 2. Exact parity across int, float, mixed int+float, Decimal (with
    # FloatOperation trap), Fraction, and weight=None on a non-dyadic step graph.
    m = 6
    edges6 = {(i, (i + 1) % m): 10 for i in range(m)}
    edges6[(2, 3)] = 20
    edges6[(3, 4)] = 20
    edges6[(1, 3)] = 1
    edges6[(1, 4)] = 1
    for u, v, w in [(0, 3, 120), (3, 0, 130), (5, 2, 140)]:
        edges6[(u, v)] = w
    expected_tour6 = [(i, (i + 1) % m) for i in range(m)]
    expected_opt6 = float((m - 2) * 10 + 2 * 20)

    for label, make_w in (
        ("int", lambda idx, w: int(w)),
        ("float", lambda idx, w: float(w)),
        ("mixed", lambda idx, w: float(w) if idx % 2 == 0 else int(w)),
        ("Decimal", lambda idx, w: Decimal(w)),
        ("Fraction", lambda idx, w: Fraction(w, 1)),
    ):
        G = nx.DiGraph()
        for idx, ((u, v), w) in enumerate(edges6.items()):
            G.add_edge(u, v, weight=make_w(idx, w))
        if label == "Decimal":
            with decimal.localcontext() as ctx:
                ctx.traps[decimal.FloatOperation] = True
                opt, sol = tsp.held_karp_ascent(G)
        else:
            opt, sol = tsp.held_karp_ascent(G)
        assert opt == pytest.approx(expected_opt6, rel=1e-12, abs=0)
        assert isinstance(sol, nx.DiGraph)
        assert nx.utils.edges_equal(sol.edges, expected_tour6, directed=True)

    G_unw = nx.DiGraph()
    G_unw.add_edges_from(edges6)
    opt_u, sol_u = tsp.held_karp_ascent(G_unw, weight=None)
    assert opt_u == pytest.approx(float(m), rel=1e-12, abs=0)
    assert isinstance(sol_u, nx.DiGraph)
    assert nx.utils.edges_equal(sol_u.edges, expected_tour6, directed=True)

    # 3. Mixed int + extreme 1e308 float exercises exp_shift before flag caching.
    G_shift = nx.DiGraph()
    G_shift.add_weighted_edges_from(
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 2, 1e308), (2, 0, 1e308)]
    )
    opt_s, sol_s = tsp.held_karp_ascent(G_shift)
    assert opt_s == pytest.approx(4.0, rel=1e-12, abs=0)
    assert isinstance(sol_s, nx.DiGraph)
    assert nx.utils.edges_equal(
        sol_s.edges, [(0, 1), (1, 2), (2, 3), (3, 0)], directed=True
    )


def test_tsp_two_node_directed_and_single_node():
    # Complete 2-node DiGraph with asymmetric weights
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 10), (1, 0, 2)])

    # Direct asadpour_atsp 2-node contract remains untouched ([u, v])
    assert nx_app.asadpour_atsp(G, source=0) == [0, 1]

    # traveling_salesman_problem must close the cycle for cycle=True
    cyc = nx_app.traveling_salesman_problem(G, cycle=True)
    assert cyc in ([0, 1, 0], [1, 0, 1])

    # traveling_salesman_problem must drop the heaviest leg and keep both nodes
    path = nx_app.traveling_salesman_problem(G, cycle=False)
    assert path == [1, 0]

    # Reversed asymmetry: (1, 0) heavier -> keep (0, 1)
    G_rev = nx.DiGraph()
    G_rev.add_weighted_edges_from([(0, 1, 2), (1, 0, 10)])
    assert nx_app.traveling_salesman_problem(G_rev, cycle=False) == [0, 1]

    # Incomplete directed graph with 2 target nodes
    D = nx.DiGraph()
    D.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 5), (3, 0, 5)])
    cyc_sub = nx_app.traveling_salesman_problem(D, nodes=[0, 2], cycle=True)
    assert cyc_sub in ([0, 1, 2, 3, 0], [2, 3, 0, 1, 2])
    path_sub = nx_app.traveling_salesman_problem(D, nodes=[0, 2], cycle=False)
    assert path_sub == [0, 1, 2]

    # Single-node subsets and 1-node graphs
    for graph in (
        nx.path_graph(3),
        nx.cycle_graph(3, create_using=nx.DiGraph),
        nx.empty_graph(1),
        nx.empty_graph(1, create_using=nx.DiGraph),
    ):
        for cyc_flag in (True, False):
            assert nx_app.traveling_salesman_problem(
                graph, nodes=[0], cycle=cyc_flag
            ) == [0]
            assert nx_app.traveling_salesman_problem(
                graph, nodes=[0, 0], cycle=cyc_flag
            ) == [0]


def test_tsp_callable_weight_disconnected_and_repeated_node_cycle_false():
    # Callable weight on undirected Graph and directed DiGraph
    G = nx.cycle_graph(6)
    for u, v in G.edges():
        G[u][v]["cost"] = 1
    G[2][3]["cost"] = 10

    G_pre = nx.cycle_graph(6)
    for u, v in G_pre.edges():
        G_pre[u][v]["weight"] = 2 * G[u][v]["cost"]

    def w_fn(u, v, d):
        return 2 * d["cost"]

    p_call = nx_app.traveling_salesman_problem(G, weight=w_fn, cycle=False)
    p_ref = nx_app.traveling_salesman_problem(G_pre, weight="weight", cycle=False)
    assert p_call in (p_ref, p_ref[::-1])
    assert set(p_call) == set(G)

    c_call = nx_app.traveling_salesman_problem(G, weight=w_fn, cycle=True)
    assert c_call[0] == c_call[-1] and set(c_call) == set(G)

    # Directed graph with callable weight
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    D = nx.DiGraph()
    D.add_edges_from(
        [
            (0, 1, {"cost": 1}),
            (1, 2, {"cost": 1}),
            (2, 0, {"cost": 5}),
            (0, 2, {"cost": 10}),
            (2, 1, {"cost": 10}),
            (1, 0, {"cost": 10}),
        ]
    )
    dp = nx_app.traveling_salesman_problem(D, weight=w_fn, cycle=False)
    assert dp == [0, 1, 2]
    dc = nx_app.traveling_salesman_problem(D, weight=w_fn, cycle=True)
    assert dc[0] == dc[-1] and set(dc) == {0, 1, 2}

    # Non-string hashable attribute key
    G_intkey = nx.cycle_graph(4)
    for u, v in G_intkey.edges():
        G_intkey[u][v][0] = 1
    G_intkey[1][2][0] = 10
    p_intkey = nx_app.traveling_salesman_problem(G_intkey, weight=0, cycle=False)
    assert p_intkey in ([2, 3, 0, 1], [1, 0, 3, 2])

    # Disconnected undirected graph raises NetworkXError (not KeyError)
    G_disc = nx.Graph([(0, 1), (2, 3)])
    with pytest.raises(nx.NetworkXError, match="not connected"):
        nx_app.traveling_salesman_problem(G_disc)
    with pytest.raises(nx.NetworkXError, match="not connected"):
        nx_app.traveling_salesman_problem(G_disc, nodes=[0, 2])

    # Directed graph broken by hidden weight=None edge raises NetworkXError
    D_hidden = nx.DiGraph()
    D_hidden.add_edge(0, 1, weight=1)
    D_hidden.add_edge(1, 0, weight=None)
    with pytest.raises(nx.NetworkXError, match="not strongly connected"):
        nx_app.traveling_salesman_problem(D_hidden)

    # cycle=False when best_GG repeats node u before heaviest edge (u, v)
    G_rep = nx.complete_graph(4)
    for u, v in G_rep.edges():
        G_rep[u][v]["weight"] = 1
    G_rep[1][3]["weight"] = 100

    def non_simple_method(GG, weight="weight"):
        return [0, 1, 2, 1, 3, 0]

    rep_path = nx_app.traveling_salesman_problem(
        G_rep, cycle=False, method=non_simple_method
    )
    assert rep_path == [3, 0, 1, 2, 1]


def test_tsp_multigraph_and_multidigraph_solvers():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    # Complete MultiGraph with heavy parallel edges added both before and after
    # light edges, hidden None/NaN parallel edges, and multiple parallel self-loops.
    MG = nx.MultiGraph()
    base_edges = [
        ("A", "B", 1),
        ("B", "C", 1),
        ("C", "D", 1),
        ("D", "A", 1),
        ("A", "C", 20),
        ("B", "D", 20),
    ]
    for u, v, w in base_edges:
        MG.add_edge(u, v, key="heavy_first", weight=100)
        MG.add_edge(u, v, key="none_edge", weight=None)
        MG.add_edge(u, v, key="nan_edge", weight=float("nan"))
        MG.add_edge(u, v, key="best", weight=w)
        MG.add_edge(u, v, key="heavy_last", weight=200)
    # Multiple parallel self-loops on same node + colliding key="weight"
    MG.add_edge("A", "A", key=0, weight=1)
    MG.add_edge("A", "A", key=1, weight=2)
    MG.add_edge("A", "B", key="weight", weight=50)

    def mg_cost(G, cyc):
        return sum(
            min(
                d["weight"]
                for d in G[u][v].values()
                if d.get("weight", 1) is not None and not math.isnan(d.get("weight", 1))
            )
            for u, v in pairwise(cyc)
        )

    for cyc in (
        nx_app.christofides(MG),
        nx_app.christofides(nx.subgraph_view(MG)),
    ):
        assert cyc[0] == cyc[-1]
        assert len(cyc) == len(MG) + 1
        assert set(cyc) == set(MG)
        assert mg_cost(MG, cyc) == 4

    # MultiGraph with explicit MultiGraph MST passed via tree=
    MG_finite = nx.MultiGraph()
    for u, v, w in base_edges:
        MG_finite.add_edge(u, v, key="heavy", weight=100)
        MG_finite.add_edge(u, v, key="best", weight=w)
    MG_finite.add_edge("A", "A", key=0, weight=1)
    MG_finite.add_edge("A", "A", key=1, weight=2)
    cyc_tree = nx_app.christofides(MG_finite, tree=nx.minimum_spanning_tree(MG_finite))
    assert cyc_tree[0] == cyc_tree[-1]
    assert len(cyc_tree) == len(MG_finite) + 1
    assert set(cyc_tree) == set(MG_finite)
    assert mg_cost(MG_finite, cyc_tree) == 4

    g_cyc = nx_app.greedy_tsp(MG, source="A")
    assert g_cyc in (["A", "B", "C", "D", "A"], ["A", "D", "C", "B", "A"])
    assert mg_cost(MG, g_cyc) == 4

    sa_cyc = nx_app.simulated_annealing_tsp(
        MG, ["A", "C", "B", "D", "A"], source="A", seed=42
    )
    assert sa_cyc[0] == sa_cyc[-1] == "A"
    assert mg_cost(MG, sa_cyc) == 4

    ta_cyc = nx_app.threshold_accepting_tsp(
        MG, ["A", "C", "B", "D", "A"], source="A", seed=42
    )
    assert ta_cyc[0] == ta_cyc[-1] == "A"
    assert mg_cost(MG, ta_cyc) == 4

    # Complete MultiDiGraph (2-node, 4-node integral, 6-node fractional)
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    MD2 = nx.MultiDiGraph()
    MD2.add_edge(0, 1, key=0, weight=100)
    MD2.add_edge(0, 1, key=1, weight=3)
    MD2.add_edge(0, 1, key=2, weight=50)
    MD2.add_edge(1, 0, key="weight", weight=4)
    MD2.add_edge(1, 0, key=1, weight=80)
    opt2, sol2 = tsp.held_karp_ascent(MD2)
    assert opt2 == pytest.approx(7.0)
    assert sol2[0][1]["weight"] == 3 and sol2[1][0]["weight"] == 4

    MD4 = nx.MultiDiGraph()
    for u in range(4):
        for v in range(4):
            if u != v:
                w = 1 if v == (u + 1) % 4 else 20
                MD4.add_edge(u, v, key="best", weight=w)
                MD4.add_edge(u, v, key="decoy_last", weight=500)
                MD4.add_edge(u, v, key="none_edge", weight=None)
    MD4.add_edge(0, 0, key=0, weight=1)
    MD4.add_edge(0, 0, key=1, weight=2)

    opt4, sol4 = tsp.held_karp_ascent(MD4)
    assert opt4 == pytest.approx(4.0)
    assert nx.utils.edges_equal(
        sol4.edges, [(0, 1), (1, 2), (2, 3), (3, 0)], directed=True
    )

    assert nx_app.asadpour_atsp(MD4, source=0, seed=0) == [0, 1, 2, 3, 0]
    assert nx_app.greedy_tsp(MD4, source=0) == [0, 1, 2, 3, 0]
    assert nx_app.simulated_annealing_tsp(MD4, [0, 2, 1, 3, 0], source=0, seed=42) == [
        0,
        1,
        2,
        3,
        0,
    ]
    assert nx_app.threshold_accepting_tsp(MD4, [0, 2, 1, 3, 0], source=0, seed=42) == [
        0,
        1,
        2,
        3,
        0,
    ]

    # Reverse view of MultiDiGraph
    MD4_rev = nx.reverse_view(MD4)
    assert nx_app.asadpour_atsp(MD4_rev, source=0, seed=0) == [0, 3, 2, 1, 0]
    assert nx_app.greedy_tsp(MD4_rev, source=0) == [0, 3, 2, 1, 0]

    # Fractional Asadpour MultiDiGraph with heavy decoy parallel edge added LAST
    base_frac = _asymmetric_fractional_metric_graph()
    MD_frac = nx.MultiDiGraph()
    for u, v, d in base_frac.edges(data=True):
        MD_frac.add_edge(u, v, key="best", weight=d["weight"])
        MD_frac.add_edge(u, v, key="decoy", weight=d["weight"] + 1000)
    ftour = nx_app.asadpour_atsp(MD_frac, source=0, seed=19)
    assert ftour[0] == ftour[-1] == 0
    assert len(ftour) == len(MD_frac) + 1
    assert set(ftour) == set(MD_frac)
    fcost = sum(
        min(d["weight"] for d in MD_frac[u][v].values()) for u, v in pairwise(ftour)
    )
    assert fcost <= 310


def test_tsp_decimal_fraction_and_narrow_numpy_weights():
    np = pytest.importorskip("numpy")

    base = nx.DiGraph()
    base.add_weighted_edges_from(
        [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 0, 1),
            (0, 2, 10),
            (2, 1, 10),
            (1, 3, 10),
            (3, 2, 10),
            (0, 3, 10),
            (1, 0, 10),
            (2, 0, 10),
            (3, 1, 10),
        ]
    )

    # Decimal weights (starting from optimal tour so SA proposes delta > 0 moves
    # and exercises math.exp(-float(delta) / float(temp)), and TA decays threshold)
    G_dec = nx.DiGraph()
    for u, v, d in base.edges(data=True):
        G_dec.add_edge(u, v, weight=Decimal(str(d["weight"])))
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert nx_app.greedy_tsp(G_dec, source=0) == [0, 1, 2, 3, 0]
        assert nx_app.simulated_annealing_tsp(
            G_dec, [0, 1, 2, 3, 0], source=0, temp=100, N_inner=50, seed=42
        ) == [0, 1, 2, 3, 0]
        assert nx_app.threshold_accepting_tsp(
            G_dec, [0, 2, 1, 3, 0], source=0, threshold=15, N_inner=50, seed=42
        ) == [0, 1, 2, 3, 0]

    # Fraction and huge int weights (10**400)
    for wrap in (lambda x: Fraction(x, 3), lambda x: x * 10**400):
        G_num = nx.DiGraph()
        for u, v, d in base.edges(data=True):
            G_num.add_edge(u, v, weight=wrap(d["weight"]))
        assert nx_app.greedy_tsp(G_num, source=0) == [0, 1, 2, 3, 0]
        assert nx_app.simulated_annealing_tsp(
            G_num, [0, 2, 1, 3, 0], source=0, N_inner=50, seed=42
        ) == [0, 1, 2, 3, 0]
        assert nx_app.threshold_accepting_tsp(
            G_num, [0, 2, 1, 3, 0], source=0, N_inner=50, seed=42
        ) == [0, 1, 2, 3, 0]

    # Narrow unsigned/signed NumPy weights (uint8 sums > 255 and subtraction < 0
    # must not wrap around or emit RuntimeWarning)
    for dtype, lo, hi in ((np.uint8, 50, 200), (np.int8, 20, 100), (np.float16, 1, 20)):
        G_np = nx.DiGraph()
        for u in range(4):
            for v in range(4):
                if u != v:
                    w = dtype(lo if v == (u + 1) % 4 else hi)
                    G_np.add_edge(u, v, weight=w)
        assert nx_app.greedy_tsp(G_np, source=0) == [0, 1, 2, 3, 0]
        assert nx_app.simulated_annealing_tsp(
            G_np, [0, 2, 1, 3, 0], source=0, N_inner=50, seed=42
        ) == [0, 1, 2, 3, 0]
        assert nx_app.threshold_accepting_tsp(
            G_np, [0, 2, 1, 3, 0], source=0, N_inner=50, seed=42
        ) == [0, 1, 2, 3, 0]


def test_tsp_nodes_missing_raises_node_not_found():
    G = nx.path_graph(3)
    with pytest.raises(nx.NodeNotFound):
        nx_app.traveling_salesman_problem(G, nodes=[0, 99])
    with pytest.raises(nx.NodeNotFound):
        nx_app.traveling_salesman_problem(G, nodes=[99])

    D = nx.cycle_graph(3, create_using=nx.DiGraph)
    with pytest.raises(nx.NodeNotFound):
        nx_app.traveling_salesman_problem(D, nodes=[0, 99])
    with pytest.raises(nx.NodeNotFound):
        nx_app.traveling_salesman_problem(D, nodes=[99])

    D_nc = nx.path_graph(3, create_using=nx.DiGraph)
    with pytest.raises(nx.NodeNotFound):
        nx_app.traveling_salesman_problem(D_nc, nodes=[0, 99])


def test_asadpour_fractional_narrow_numpy_weights_no_overflow():
    import warnings

    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    base = _asymmetric_fractional_metric_graph()
    ref_tour = nx_app.asadpour_atsp(base, source=0, seed=19)

    for dtype in (np.uint8, np.float16):
        G_np = nx.DiGraph()
        for u, v, d in base.edges(data=True):
            G_np.add_edge(u, v, weight=dtype(d["weight"]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tour_np = nx_app.asadpour_atsp(G_np, source=0, seed=19)
        assert tour_np == ref_tour


def test_tsp_local_search_nonfinite_and_decimal_threshold():
    def make_complete_4(opt_w, heavy_w, none_edge=None):
        G = nx.DiGraph()
        for u in range(4):
            for v in range(4):
                if u != v:
                    w = opt_w if v == (u + 1) % 4 else heavy_w
                    G.add_edge(u, v, weight=w)
        if none_edge is not None:
            G[none_edge[0]][none_edge[1]]["weight"] = None
        return G

    # Huge int (10**400) and huge Fraction(10**400, 3) with a None edge must not
    # raise OverflowError when computing _cost_diff against math.inf.
    for opt_w, heavy_w in (
        (10**400, 10 * 10**400),
        (Fraction(10**400, 3), Fraction(10 * 10**400, 3)),
    ):
        G_huge = make_complete_4(opt_w, heavy_w, none_edge=(0, 2))
        for init in ([0, 2, 1, 3, 0], [0, 1, 2, 3, 0]):
            assert nx_app.simulated_annealing_tsp(
                G_huge, init, source=0, N_inner=50, seed=42
            ) == [0, 1, 2, 3, 0]
            assert nx_app.threshold_accepting_tsp(
                G_huge, init, source=0, N_inner=50, seed=42
            ) == [0, 1, 2, 3, 0]

    # Decimal("Infinity") edges must not raise decimal.InvalidOperation on inf - inf
    G_dinf = make_complete_4(Decimal("1"), Decimal("Infinity"))
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        for init in ([0, 2, 1, 3, 0], [0, 1, 2, 3, 0]):
            assert nx_app.simulated_annealing_tsp(
                G_dinf, init, source=0, N_inner=50, seed=42
            ) == [0, 1, 2, 3, 0]
            assert nx_app.threshold_accepting_tsp(
                G_dinf, init, source=0, N_inner=50, seed=42
            ) == [0, 1, 2, 3, 0]

    # threshold_accepting_tsp with Decimal threshold and float weights
    G_flt = make_complete_4(1.0, 10.0)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert nx_app.threshold_accepting_tsp(
            G_flt,
            [0, 2, 1, 3, 0],
            source=0,
            threshold=Decimal("15"),
            alpha=Decimal("0.1"),
            N_inner=50,
            seed=42,
        ) == [0, 1, 2, 3, 0]
        assert nx_app.threshold_accepting_tsp(
            G_flt,
            [0, 2, 1, 3, 0],
            source=0,
            threshold=Decimal("15"),
            N_inner=50,
            seed=42,
        ) == [0, 1, 2, 3, 0]


def test_tsp_local_search_mixed_decimal_alpha_and_large_scale():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    def make_complete_4(opt_w, heavy_w):
        G = nx.DiGraph()
        for u in range(4):
            for v in range(4):
                if u != v:
                    w = opt_w if v == (u + 1) % 4 else heavy_w
                    G.add_edge(u, v, weight=w)
        return G

    # Float temp/threshold with Decimal alpha must not raise TypeError/FloatOperation
    G_flt = make_complete_4(1.0, 5.0)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert nx_app.simulated_annealing_tsp(
            G_flt,
            [0, 1, 2, 3, 0],
            temp=100.0,
            alpha=Decimal("0.01"),
            N_inner=5,
            seed=42,
        ) == [0, 1, 2, 3, 0]
        assert nx_app.threshold_accepting_tsp(
            G_flt,
            [0, 1, 2, 3, 0],
            threshold=15.0,
            alpha=Decimal("0.1"),
            N_inner=5,
            seed=42,
        ) == [0, 1, 2, 3, 0]

    # Huge 10**400 weights with 10**400 threshold / temp must not raise OverflowError
    big = 10**400
    G_big = make_complete_4(big, 2 * big)
    assert nx_app.simulated_annealing_tsp(
        G_big, [0, 1, 2, 3, 0], source=0, temp=big, N_inner=50, seed=42
    ) == [0, 1, 2, 3, 0]
    assert nx_app.simulated_annealing_tsp(
        G_big, [0, 2, 1, 3, 0], source=0, temp=big, N_inner=50, seed=42
    ) == [0, 1, 2, 3, 0]
    assert nx_app.threshold_accepting_tsp(
        G_big, [0, 2, 1, 3, 0], source=0, threshold=big, N_inner=50, seed=42
    ) == [0, 1, 2, 3, 0]
    assert nx_app.threshold_accepting_tsp(
        G_big, [0, 1, 2, 3, 0], source=0, threshold=10 * big, N_inner=50, seed=42
    ) == [0, 1, 2, 3, 0]

    # Direct checks for _sa_accept_prob and _decay_param across huge/mixed/nonfinite inputs
    assert tsp._sa_accept_prob(big, big) == pytest.approx(math.exp(-1))
    assert tsp._sa_accept_prob(1, big) == 1.0
    assert tsp._sa_accept_prob(big, 1) == 0.0
    assert tsp._sa_accept_prob(Fraction(big, 3), Fraction(big, 3)) == pytest.approx(
        math.exp(-1)
    )
    assert tsp._sa_accept_prob(Fraction(1, big), Fraction(1, big)) == pytest.approx(
        math.exp(-1)
    )
    assert tsp._sa_accept_prob(Decimal("1e400"), Decimal("1e400")) == pytest.approx(
        math.exp(-1)
    )
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        assert tsp._sa_accept_prob(Decimal("10"), 10.0) == pytest.approx(math.exp(-1))
        assert tsp._sa_accept_prob(10.0, Decimal("10")) == pytest.approx(math.exp(-1))
        assert tsp._sa_accept_prob(Decimal("10"), Fraction(10, 1)) == pytest.approx(
            math.exp(-1)
        )
        assert tsp._sa_accept_prob(Fraction(10, 1), Decimal("10")) == pytest.approx(
            math.exp(-1)
        )
        assert tsp._decay_param(Decimal("100"), Fraction(1, 10)) == Decimal("90")
        assert tsp._decay_param(Fraction(100, 1), Decimal("0.1")) == Fraction(90, 1)
        assert tsp._decay_param(0, Decimal("0.1")) == Decimal("0")
        assert tsp._decay_param(0.0, Decimal("0.1")) == Decimal("0")

    assert math.isnan(tsp._sa_accept_prob(float("nan"), 10.0))
    assert math.isnan(tsp._sa_accept_prob(Decimal("sNaN"), 10.0))
    assert math.isnan(tsp._sa_accept_prob(math.inf, math.inf))
    assert tsp._sa_accept_prob(math.inf, 10.0) == 0.0
    assert tsp._sa_accept_prob(10.0, math.inf) == 1.0
    assert tsp._sa_accept_prob(10.0, 0) == 0.0
    assert tsp._sa_accept_prob(-1000.0, 1.0) == math.inf
    assert tsp._decay_param(Fraction(big, 1), 0.5) == Fraction(big, 2)
    assert tsp._decay_param(100.0, Fraction(1, 4)) == Fraction(75, 1)


def test_asadpour_float_weights_dyadic_scaling():
    import networkx.algorithms.approximation.traveling_salesman as tsp

    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    base = _asymmetric_fractional_metric_graph()

    # Scaling by non-dyadic floats (0.1 and 1/3) previously caused network_simplex
    # inside asadpour_atsp to loop indefinitely or return corrupt flows.
    for scale, seeds in ((0.1, range(15)), (1 / 3.0, range(10))):
        G = nx.DiGraph()
        for u, v, d in base.edges(data=True):
            G.add_edge(u, v, weight=d["weight"] * scale)
        orig_edges = {(u, v): dict(d) for u, v, d in G.edges(data=True)}
        for seed in seeds:
            tour = nx_app.asadpour_atsp(G, source=0, seed=seed)
            assert tour[0] == 0 and tour[-1] == 0
            assert len(tour) == len(G) + 1
            assert set(tour) == set(G)
            cost = sum(G[u][v]["weight"] for u, v in pairwise(tour))
            assert math.isfinite(cost)
            assert cost <= 304 * scale * 3.1
        assert {(u, v): dict(d) for u, v, d in G.edges(data=True)} == orig_edges

    # traveling_salesman_problem with custom weight="cost" and decoy "weight"
    for scale in (0.1, 1 / 3.0):
        G_cost = nx.DiGraph()
        for u, v, d in base.edges(data=True):
            c = d["weight"] * scale
            G_cost.add_edge(u, v, cost=c, weight=(500 - d["weight"]) * scale)
        tour = nx_app.traveling_salesman_problem(
            G_cost, weight="cost", method=nx_app.asadpour_atsp, source=0, seed=2
        )
        assert tour[0] == 0 and tour[-1] == 0
        assert set(tour) == set(G_cost)
        cost = sum(G_cost[u][v]["cost"] for u, v in pairwise(tour))
        assert cost <= 304 * scale * 3.1

    # Mixed int + float weights on a fractional Held-Karp instance
    G_mixed = nx.DiGraph()
    for u, v, d in base.edges(data=True):
        raw = d["weight"]
        w = raw // 10 if raw % 10 == 0 else raw * 0.1
        G_mixed.add_edge(u, v, weight=w)
    _, z_mixed = tsp.held_karp_ascent(G_mixed)
    assert isinstance(z_mixed, dict)
    for seed in (1, 2, 8, 13):
        tour = nx_app.asadpour_atsp(G_mixed, source=0, seed=seed)
        assert tour[0] == 0 and tour[-1] == 0
        assert len(tour) == len(G_mixed) + 1
        assert set(tour) == set(G_mixed)

    # Wide dynamic range (1e300 decoy edge alongside 1e-300 edges) in flow_G
    G_wide = nx.DiGraph()
    for u, v, d in base.edges(data=True):
        G_wide.add_edge(u, v, weight=d["weight"] * 1e-300)
    G_wide[0][3]["weight"] = 1e300
    _, z_wide = tsp.held_karp_ascent(G_wide)
    assert isinstance(z_wide, dict)
    tour_wide = nx_app.asadpour_atsp(G_wide, source=0, seed=2)
    assert tour_wide[0] == 0 and tour_wide[-1] == 0
    assert len(tour_wide) == len(G_wide) + 1
    assert set(tour_wide) == set(G_wide)
    assert (0, 3) not in list(pairwise(tour_wide))

    # MultiDiGraph with parallel float/int weights and missing default weight=1
    MG = nx.MultiDiGraph()
    for u, v, d in base.edges(data=True):
        raw = d["weight"]
        if raw == 1:
            MG.add_edge(u, v)  # defaults to int 1
            MG.add_edge(u, v, weight=0.1)
        else:
            MG.add_edge(u, v, weight=raw * 0.1)
    tour_mg = nx_app.asadpour_atsp(MG, source=0, seed=2)
    assert tour_mg[0] == 0 and tour_mg[-1] == 0
    assert len(tour_mg) == len(MG) + 1
    assert set(tour_mg) == set(MG)


def test_tsp_small_graphs_and_missing_source():
    for cls in (nx.Graph, nx.MultiGraph):
        for n in (0, 1):
            G = nx.complete_graph(n, create_using=cls)
            with pytest.raises(nx.NetworkXError, match="at least two nodes"):
                nx_app.christofides(G)
            if n == 1:
                G_loop = G.copy()
                G_loop.add_edge(0, 0, weight=1)
                with pytest.raises(nx.NetworkXError, match="at least two nodes"):
                    nx_app.christofides(G_loop)

    for cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        for n in (0, 1):
            G = nx.complete_graph(n, create_using=cls)
            graphs = [G]
            if n == 1:
                G_loop = G.copy()
                G_loop.add_edge(0, 0, weight=1)
                graphs.append(G_loop)
            init = [] if n == 0 else [0, 0]
            for g in graphs:
                with pytest.raises(nx.NetworkXError, match="at least two nodes"):
                    nx_app.greedy_tsp(g)
                for solver in (
                    nx_app.simulated_annealing_tsp,
                    nx_app.threshold_accepting_tsp,
                ):
                    with pytest.raises(nx.NetworkXError, match="at least two nodes"):
                        solver(g, "greedy")
                    with pytest.raises(nx.NetworkXError, match="at least two nodes"):
                        solver(g, init)

    # Missing (including unhashable) source raises NetworkXError for all n >= 2
    for cls in (nx.Graph, nx.DiGraph):
        for n in (2, 3, 5):
            G = nx.complete_graph(n, create_using=cls)
            for bad_source in (99, []):
                with pytest.raises(nx.NetworkXError, match="source"):
                    nx_app.greedy_tsp(G, source=bad_source)
                for solver in (
                    nx_app.simulated_annealing_tsp,
                    nx_app.threshold_accepting_tsp,
                ):
                    with pytest.raises(nx.NetworkXError, match="source"):
                        solver(G, "greedy", source=bad_source)

    # Empty init_cycle raises NetworkXError (not IndexError) on valid graphs
    G3 = nx.complete_graph(3)
    for solver in (nx_app.simulated_annealing_tsp, nx_app.threshold_accepting_tsp):
        with pytest.raises(nx.NetworkXError, match="empty"):
            solver(G3, [])
        with pytest.raises(nx.NetworkXError, match="empty"):
            solver(G3, (x for x in ()))


def test_tsp_empty_digraph_and_single_scc_subset():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    # Empty directed graphs match empty undirected graphs and return []
    for cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        for cycle in (True, False):
            assert nx_app.traveling_salesman_problem(cls(), cycle=cycle) == []
            assert nx_app.traveling_salesman_problem(cls(), nodes=[], cycle=cycle) == []

    # Non-strongly-connected DiGraph with 0 or 1 requested nodes
    D_path = nx.path_graph(3, create_using=nx.DiGraph)
    for cycle in (True, False):
        assert nx_app.traveling_salesman_problem(D_path, nodes=[], cycle=cycle) == []
        assert nx_app.traveling_salesman_problem(D_path, nodes=[0], cycle=cycle) == [0]
    with pytest.raises(nx.NodeNotFound):
        nx_app.traveling_salesman_problem(D_path, nodes=[99])

    # Strict subset inside a single SCC succeeds even when full DiGraph is not SC
    D = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (1, 2, {"weight": 2}),
            (2, 0, {"weight": 5}),
            (2, 3, {"weight": 1}),  # sink outside subset
        ]
    )
    D.add_node(4)  # isolated node outside subset
    cyc = nx_app.traveling_salesman_problem(D, nodes=[0, 1, 2], cycle=True, seed=0)
    assert cyc[0] == cyc[-1]
    assert set(cyc) == {0, 1, 2}
    path = nx_app.traveling_salesman_problem(D, nodes=[0, 1, 2], cycle=False, seed=0)
    assert path == [0, 1, 2]
    # Duplicate nodes in strict subset
    path_dup = nx_app.traveling_salesman_problem(
        D, nodes=[0, 1, 2, 0], cycle=False, seed=0
    )
    assert path_dup == [0, 1, 2]

    # Shortest path connecting subset detours through node 3 outside `nodes`
    D_detour = nx.DiGraph(
        [
            (0, 1, {"weight": 1}),
            (1, 2, {"weight": 1}),
            (2, 3, {"weight": 2}),
            (3, 0, {"weight": 2}),
            (3, 4, {"weight": 1}),
        ]
    )
    cyc_det = nx_app.traveling_salesman_problem(
        D_detour, nodes=[0, 1, 2], cycle=True, seed=0
    )
    assert cyc_det[0] == cyc_det[-1]
    assert {0, 1, 2, 3}.issubset(cyc_det)
    path_det = nx_app.traveling_salesman_problem(
        D_detour, nodes=[0, 1, 2], cycle=False, seed=0
    )
    assert path_det == [0, 1, 2]

    # MultiDiGraph with parallel edges and self-loops
    MD = nx.MultiDiGraph()
    MD.add_edge(0, 1, weight=10)
    MD.add_edge(0, 1, weight=1)
    MD.add_edge(1, 2, weight=1)
    MD.add_edge(2, 0, weight=5)
    MD.add_edge(0, 0, weight=0)
    MD.add_edge(2, 3, weight=1)
    md_cyc = nx_app.traveling_salesman_problem(MD, nodes=[0, 1, 2], cycle=True, seed=0)
    assert md_cyc[0] == md_cyc[-1] and set(md_cyc) == {0, 1, 2}
    assert nx_app.traveling_salesman_problem(
        MD, nodes=[0, 1, 2], cycle=False, seed=0
    ) == [0, 1, 2]

    # Unreachable strict subsets and full non-SC DiGraph still raise NetworkXError
    with pytest.raises(nx.NetworkXError, match="not strongly connected"):
        nx_app.traveling_salesman_problem(D)
    with pytest.raises(nx.NetworkXError, match="not strongly connected"):
        nx_app.traveling_salesman_problem(D, nodes=[0, 3])
    with pytest.raises(nx.NetworkXError, match="not strongly connected"):
        nx_app.traveling_salesman_problem(D, nodes=[0, 4])
    D_hidden = D.copy()
    D_hidden[2][0]["weight"] = None
    with pytest.raises(nx.NetworkXError, match="not strongly connected"):
        nx_app.traveling_salesman_problem(D_hidden, nodes=[0, 1, 2])
