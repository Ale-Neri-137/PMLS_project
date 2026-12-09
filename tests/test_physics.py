import numpy as np

from dreamingnetz.kernel import cross_energy_swap
from dreamingnetz.ladders import build_edge_list_two_sided_nearest_beta
from dreamingnetz.model import build_A_and_Jdiag, build_G_t, compute_E_from_M, compute_M_from_σ_ξ


def test_cross_energies_give_the_joint_metropolis_ratio():
    xi = np.array([[1, 1], [1, -1], [1, 1], [-1, -1]], dtype=np.int8)
    spins = np.array([[1, -1, -1, 1], [1, 1, 1, -1]], dtype=np.int8)
    m = compute_M_from_σ_ξ(spins, xi)
    g0, g1 = build_G_t(xi, 0.0), build_G_t(xi, 0.5)
    np.testing.assert_array_equal(g0, np.eye(2))
    matrices = [build_A_and_Jdiag(g, xi)[0] for g in (g0, g1)]
    e0, e1 = (compute_E_from_M(m, g, len(xi)) for g in (g0, g1))
    beta0, beta1 = 0.4, 1.5
    p, new0, new1 = cross_energy_swap(4, 2, *spins, *m, e0[0], e1[1], beta0, beta1, *matrices)
    backward, _, _ = cross_energy_swap(
        4, 2, *spins[::-1], *m[::-1], e0[1], e1[0], beta0, beta1, *matrices
    )
    np.testing.assert_allclose([new0, new1], [e0[1], e1[0]])
    np.testing.assert_allclose(
        p / backward, np.exp(beta0 * (e0[0] - e0[1]) + beta1 * (e1[1] - e1[0]))
    )


def test_two_sided_graph_with_unequal_row_lengths():
    rows = ([0.25, 1.0], [0.25, 0.5, 1.0], [0.25, 0.9])
    edges = build_edge_list_two_sided_nearest_beta(rows, np.array([0, 2, 5, 7]))
    assert {tuple(edge) for edge in edges} == {
        (0, 2),
        (0, 3),
        (1, 4),
        (0, 5),
        (2, 5),
        (3, 5),
        (4, 6),
    }
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert build_edge_list_two_sided_nearest_beta(rows[:1], np.array([0, 2])).shape == (0, 2)
