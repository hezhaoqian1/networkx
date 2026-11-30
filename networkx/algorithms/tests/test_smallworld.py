import pytest

pytest.importorskip("numpy")

import networkx as nx
from networkx import lattice_reference, omega, random_reference, sigma

rng = 42


def test_random_reference():
    G = nx.connected_watts_strogatz_graph(50, 6, 0.1, seed=rng)
    Gr = random_reference(G, niter=1, seed=rng)
    C = nx.average_clustering(G)
    Cr = nx.average_clustering(Gr)
    assert C > Cr

    with pytest.raises(nx.NetworkXError):
        next(random_reference(nx.Graph()))
    with pytest.raises(nx.NetworkXNotImplemented):
        next(random_reference(nx.DiGraph()))

    H = nx.Graph(((0, 1), (2, 3)))
    Hl = random_reference(H, niter=1, seed=rng)


def test_lattice_reference():
    G = nx.connected_watts_strogatz_graph(50, 6, 1, seed=rng)
    Gl = lattice_reference(G, niter=1, seed=rng)
    L = nx.average_shortest_path_length(G)
    Ll = nx.average_shortest_path_length(Gl)
    assert Ll > L

    pytest.raises(nx.NetworkXError, lattice_reference, nx.Graph())
    pytest.raises(nx.NetworkXNotImplemented, lattice_reference, nx.DiGraph())

    H = nx.Graph(((0, 1), (2, 3)))
    Hl = lattice_reference(H, niter=1)


def test_sigma():
    Gs = nx.connected_watts_strogatz_graph(50, 6, 0.1, seed=rng)
    Gr = nx.connected_watts_strogatz_graph(50, 6, 1, seed=rng)
    sigmas = sigma(Gs, niter=1, nrand=2, seed=rng)
    sigmar = sigma(Gr, niter=1, nrand=2, seed=rng)
    assert sigmar < sigmas


def test_omega():
    Gl = nx.connected_watts_strogatz_graph(50, 6, 0, seed=rng)
    Gr = nx.connected_watts_strogatz_graph(50, 6, 1, seed=rng)
    Gs = nx.connected_watts_strogatz_graph(50, 6, 0.1, seed=rng)
    omegal = omega(Gl, niter=1, nrand=1, seed=rng)
    omegar = omega(Gr, niter=1, nrand=1, seed=rng)
    omegas = omega(Gs, niter=1, nrand=1, seed=rng)
    assert omegal < omegas and omegas < omegar

    # Test that omega lies within the [-1, 1] bounds
    G_barbell = nx.barbell_graph(5, 1)
    G_karate = nx.karate_club_graph()

    omega_barbell = nx.omega(G_barbell)
    omega_karate = nx.omega(G_karate, nrand=2)

    omegas = (omegal, omegar, omegas, omega_barbell, omega_karate)

    for o in omegas:
        assert -1 <= o <= 1


@pytest.mark.parametrize("f", (nx.random_reference, nx.lattice_reference))
def test_graph_no_edges(f):
    G = nx.Graph()
    G.add_nodes_from([0, 1, 2, 3])
    with pytest.raises(nx.NetworkXError, match="Graph has fewer that 2 edges"):
        f(G)


@pytest.mark.parametrize("f", (random_reference, lattice_reference))
@pytest.mark.parametrize(
    "G",
    [
        nx.star_graph(4),
        nx.union(nx.complete_graph(3), nx.empty_graph([3])),
        nx.Graph([(0, 0), (1, 1), (2, 2), (3, 3)]),
    ],
)
def test_no_disjoint_edges_terminates(f, G):
    H = f(G, niter=1, seed=rng)
    assert H is not G
    assert set(H) == set(G)
    assert H.number_of_edges() == G.number_of_edges()
    assert dict(H.degree()) == dict(G.degree())


def test_lattice_reference_distance_non_increasing():
    import numpy as np

    G = nx.watts_strogatz_graph(12, 4, 0.2, seed=2)
    n = len(G)
    D = np.array(
        [[min(abs(i - j), n - abs(i - j)) for j in range(n)] for i in range(n)]
    )
    Gl = lattice_reference(G, niter=5, seed=2)
    initial_dist = sum(D[u, v] for u, v in G.edges())
    final_dist = sum(D[u, v] for u, v in Gl.edges())
    assert final_dist <= initial_dist

    # Explicit D on P4 where the only valid swap (0,1),(2,3) -> (0,2),(1,3)
    # strictly increases distance (2 -> 200), while the buggy formula comparing
    # D[0,3] + D[1,2] == 0 wrongly accepts it (and no absorbing trap hides it).
    H = nx.path_graph(4)
    D_custom = np.array(
        [
            [0.0, 1.0, 100.0, 0.0],
            [1.0, 0.0, 0.0, 100.0],
            [100.0, 0.0, 0.0, 1.0],
            [0.0, 100.0, 1.0, 0.0],
        ]
    )
    Hl = lattice_reference(H, niter=1, D=D_custom, connectivity=True, seed=0)
    assert sum(D_custom[u, v] for u, v in Hl.edges()) <= sum(
        D_custom[u, v] for u, v in H.edges()
    )


def test_has_disjoint_edges():
    from networkx.algorithms.smallworld import _has_disjoint_edges

    # Graphs with no two vertex-disjoint non-self-loop edges -> False
    assert not _has_disjoint_edges(nx.Graph())
    assert not _has_disjoint_edges(nx.Graph([(0, 1)]))
    assert not _has_disjoint_edges(nx.star_graph(4))
    assert not _has_disjoint_edges(nx.union(nx.complete_graph(3), nx.empty_graph([3])))
    assert not _has_disjoint_edges(nx.Graph([(0, 0), (1, 1), (2, 2), (3, 3)]))
    assert not _has_disjoint_edges(nx.Graph([(0, 1), (1, 2), (2, 0), (0, 0)]))

    # Graphs with at least two vertex-disjoint non-self-loop edges -> True
    assert _has_disjoint_edges(nx.path_graph(4))
    assert _has_disjoint_edges(nx.complete_graph(4))
    assert _has_disjoint_edges(nx.Graph([(0, 1), (2, 3)]))
    # K3 + pendant attached to each vertex (exercises u_nbrs, v_nbrs, and disjoint branches)
    for attach in (0, 1, 2):
        G = nx.complete_graph(3)
        G.add_edge(attach, 3)
        assert _has_disjoint_edges(G)
    # Exercises len(u_nbrs) == 2 and len(v_nbrs) == 2 cap branches
    assert _has_disjoint_edges(nx.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 2)]))
    assert _has_disjoint_edges(nx.Graph([(0, 1), (1, 2), (1, 3), (1, 4), (0, 2)]))


def test_random_reference_seeded_parity_and_swap_budget():
    # Exact pre-18030f57 seeded parity on karate_club_graph (niter=1, seed=42)
    G_karate = nx.karate_club_graph()
    Gr_karate = random_reference(G_karate, niter=1, seed=42)
    expected_karate_edges = [
        (0, 6),
        (0, 7),
        (0, 9),
        (0, 13),
        (0, 15),
        (0, 16),
        (0, 17),
        (0, 19),
        (0, 20),
        (0, 21),
        (0, 22),
        (0, 25),
        (0, 28),
        (0, 30),
        (0, 32),
        (0, 33),
        (1, 2),
        (1, 4),
        (1, 7),
        (1, 18),
        (1, 23),
        (1, 26),
        (1, 27),
        (1, 28),
        (1, 33),
        (2, 3),
        (2, 10),
        (2, 12),
        (2, 19),
        (2, 21),
        (2, 23),
        (2, 27),
        (2, 30),
        (2, 32),
        (3, 10),
        (3, 15),
        (3, 31),
        (3, 32),
        (3, 33),
        (4, 17),
        (4, 18),
        (5, 14),
        (5, 23),
        (5, 25),
        (5, 33),
        (6, 24),
        (6, 31),
        (6, 33),
        (7, 13),
        (7, 33),
        (8, 11),
        (8, 29),
        (8, 30),
        (8, 31),
        (8, 33),
        (9, 32),
        (10, 13),
        (12, 33),
        (13, 32),
        (13, 33),
        (14, 32),
        (16, 33),
        (19, 33),
        (20, 26),
        (22, 33),
        (23, 24),
        (23, 33),
        (24, 29),
        (25, 32),
        (27, 32),
        (27, 33),
        (28, 33),
        (29, 31),
        (29, 32),
        (30, 32),
        (31, 32),
        (31, 33),
        (32, 33),
    ]
    assert sorted(tuple(sorted(e)) for e in Gr_karate.edges()) == expected_karate_edges
    assert sigma(G_karate, niter=10, nrand=5, seed=42) == pytest.approx(
        1.1212728143541921, rel=1e-12, abs=0
    )

    # Exact pre-18030f57 parity & non-degraded rewiring on sparse/hub graphs
    G_path6 = nx.path_graph(6)
    Gr_path6 = random_reference(G_path6, niter=1, seed=42)
    assert sorted(tuple(sorted(e)) for e in Gr_path6.edges()) == [
        (0, 3),
        (1, 2),
        (1, 4),
        (2, 3),
        (4, 5),
    ]
    orig_path6 = {tuple(sorted(e)) for e in G_path6.edges()}
    # Avoid premature ntries budget exhaustion across seeds on path_graph(6)
    total_rewired_path6 = sum(
        len(
            {
                tuple(sorted(e))
                for e in random_reference(G_path6, niter=1, seed=s).edges()
            }
            - orig_path6
        )
        for s in range(20)
    )
    assert total_rewired_path6 == 59

    G_wheel10 = nx.wheel_graph(10)
    Gr_wheel10 = random_reference(G_wheel10, niter=1, seed=42)
    assert sorted(tuple(sorted(e)) for e in Gr_wheel10.edges()) == [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (0, 6),
        (0, 7),
        (0, 8),
        (0, 9),
        (1, 4),
        (1, 5),
        (2, 6),
        (2, 7),
        (3, 4),
        (3, 7),
        (5, 9),
        (6, 8),
        (8, 9),
    ]
