from dataclasses import replace

import numpy as np
import pytest

from dreamingnetz import RunConfig, SysConfig, load_series, load_system, run_pool
from dreamingnetz.analysis import paired_row
from dreamingnetz.model import build_G_t, compute_E_from_M, compute_M_from_σ_ξ


@pytest.fixture
def system():
    return SysConfig(
        N=16,
        P=3,
        t_grid=np.array([0.0, 0.5]),
        K=np.array([3, 4]),
        beta_by_t=(np.array([0.3, 0.7, 1.2]), np.array([0.3, 0.6, 0.8, 1.2])),
        c=0.0,
        mu_to_store=np.arange(3),
        master_seed=137,
    )


def test_resume_reproduces_the_whole_trajectory(tmp_path, system):
    first = RunConfig(tmp_path / "first", 3, 2, 5, 5)
    whole = replace(first, run_root=tmp_path / "whole", chunk_size=11, N_data_target=11)
    run_pool(first, system)
    interrupted = first.run_root / "r000" / "timeseries" / "000000005.E.npy"
    np.save(interrupted, np.empty((2, 1, system.R)))
    run_pool(replace(first, N_data_target=11), system)
    run_pool(whole, system)
    one, two = first.run_root / "r000", whole.run_root / "r000"
    for key in ("energy", "magnetization", "overlap", "walkers"):
        np.testing.assert_array_equal(load_series(one, key), load_series(two, key))
    with np.load(one / "checkpoint.npz") as resumed, np.load(two / "checkpoint.npz") as continuous:
        for name in resumed.files:
            np.testing.assert_array_equal(resumed[name], continuous[name])


def test_observables_match_the_final_spins(tmp_path, system):
    run_pool(RunConfig(tmp_path, 2, 1, 6, 6), system)
    d = tmp_path / "r000"
    xi = np.load(d / "disorder.npz")["ξ"]
    energies, mattis = load_series(d, "energy"), load_series(d, "magnetization")
    history = load_series(d, "walkers")
    np.testing.assert_array_equal(
        np.sort(history, axis=-1), np.broadcast_to(np.arange(system.R), history.shape)
    )
    with np.load(d / "checkpoint.npz") as state:
        spins = state["Σ"][np.arange(2)[:, None], state["Ψ"]]
        np.testing.assert_array_equal(history[:, -1, :], state["Ψ"])
    for chain in (0, 1):
        m = compute_M_from_σ_ξ(spins[chain], xi)
        np.testing.assert_allclose(mattis[chain, -1], m, atol=1e-12)
        for row, t in enumerate(system.t_grid):
            slots = slice(system.k_start[row], system.k_start[row + 1])
            expected = compute_E_from_M(m[slots], build_G_t(xi, t), system.N)
            np.testing.assert_allclose(energies[chain, -1, slots], expected, atol=1e-12)
    np.testing.assert_allclose(load_series(d, "overlap")[-1], (spins[0] * spins[1]).mean(axis=1))


def test_sampling_cadence_is_fixed_for_a_saved_run(tmp_path, system):
    run = RunConfig(tmp_path, 0, 1, 2, 2)
    run_pool(run, system)
    with pytest.raises(ValueError, match="sampling_interval"):
        run_pool(replace(run, sampling_interval=2, N_data_target=4), system)
    assert load_series(tmp_path / "r000", "overlap").shape[0] == 2


def test_paired_runs_use_identical_disorder(tmp_path, system):
    a, b = tmp_path / "a", tmp_path / "b"
    run_pool(RunConfig(a, 0, 1, 2, 2), system)
    run_pool(RunConfig(b, 0, 1, 2, 2), replace(system, master_seed=9))
    np.testing.assert_array_equal(load_system(a / "r000").K, system.K)
    with pytest.raises(ValueError, match="patterns"):
        paired_row(a / "r000", b / "r000")
