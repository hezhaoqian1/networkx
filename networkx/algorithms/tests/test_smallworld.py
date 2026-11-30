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
