"""Run two replica-exchange chains for each independent disorder realization."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from filelock import FileLock

from .kernel import sample_replicas
from .ladders import build_edge_list_two_sided_nearest_beta
from .model import (
    SysConfig,
    _make_seed_matrix,
    build_couplings_for_t_grid,
    compute_E_from_M,
    compute_M_from_σ_ξ,
    init_spins,
    sample_ξ,
)
from .storage import committed_chunks, save_npz, system_parameters, write_chunk


@dataclass(frozen=True)
class RunConfig:
    run_root: str | Path
    equilibration_time: int
    sampling_interval: int
    chunk_size: int
    N_data_target: int

    def __post_init__(self):
        if (
            self.equilibration_time < 0
            or min(self.sampling_interval, self.chunk_size, self.N_data_target) < 1
        ):
            raise ValueError(
                "use a non-negative warmup and positive sampling interval, chunk size and target"
            )


def _initial_state(system, rid, xi, G, edges):
    spins = init_spins(system, rid, xi)
    overlaps = np.stack([compute_M_from_σ_ξ(chain, xi) for chain in spins])
    energies = np.empty((2, system.R))
    for row, matrix in enumerate(G):
        slots = slice(system.k_start[row], system.k_start[row + 1])
        for chain in range(2):
            energies[chain, slots] = compute_E_from_M(overlaps[chain, slots], matrix, system.N)
    return dict(
        Σ=spins,
        M=overlaps,
        Ξ=energies,
        Ψ=np.tile(np.arange(system.R, dtype=np.int64), (2, 1)),
        seeds=_make_seed_matrix(system, rid),
        swap_count=np.zeros((2, system.R - 1), dtype=np.int64),
        vertical_swap_count=np.zeros((2, len(edges)), dtype=np.int64),
        vertical_swap_attempt=np.zeros((2, len(edges)), dtype=np.int64),
        edge_order=np.arange(len(edges), dtype=np.int64),
    )


def _sample(system, state, xi, A, diagonal, edges, warmup, interval, samples):
    energy = np.empty((2, samples, system.R))
    magnetization = np.empty((2, samples, system.R, len(system.mu_to_store)))
    overlap = np.empty((samples, system.R))
    walkers = np.empty((2, samples, system.R), dtype=np.int32)
    sample_replicas(
        system.N,
        system.P,
        system.R,
        1 / system.N,
        system.K,
        state["Σ"],
        state["M"],
        state["Ξ"],
        state["Ψ"],
        A,
        xi,
        diagonal,
        system.beta,
        state["seeds"],
        warmup,
        interval,
        samples,
        energy,
        magnetization,
        system.mu_to_store,
        overlap,
        state["swap_count"],
        state["vertical_swap_count"],
        state["vertical_swap_attempt"],
        edges,
        walkers,
        state["edge_order"],
    )
    return dict(energy=energy, magnetization=magnetization, overlap=overlap, walkers=walkers)


def _metadata(run, system):
    return dict(
        **system_parameters(system),
        equilibration_time=run.equilibration_time,
        sampling_interval=run.sampling_interval,
    )


def _check_metadata(path, expected):
    with np.load(path, allow_pickle=False) as saved:
        for key, value in expected.items():
            if key not in saved or not np.array_equal(saved[key], value):
                raise ValueError(
                    f"{path.parent}: {key} differs or is missing from the saved configuration"
                )


def _run_one(directory, rid, run, system, edges):
    metadata = _metadata(run, system)
    config_path = directory / "sysconfig.npz"
    checkpoint = directory / "checkpoint.npz"
    if config_path.exists():
        _check_metadata(config_path, metadata)
    elif checkpoint.exists():
        raise ValueError(f"missing configuration in {directory}")

    xi = sample_ξ(system.N, system.P, system.master_seed, rid, system.c)
    for name, key, value in [("edges", "edge_list", edges), ("disorder", "ξ", xi)]:
        path = directory / f"{name}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved[key], value):
                    raise ValueError(f"{name} differs in {directory}")
        elif checkpoint.exists():
            raise ValueError(f"missing {name} in {directory}")
        else:
            save_npz(path, **{key: value})
    if not config_path.exists():
        save_npz(config_path, **metadata)

    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as z:
            done = int(z["n_done"])
        committed_chunks(directory, done, recover=True)
        if done >= run.N_data_target:
            return done
    elif any((directory / "timeseries").glob("*.npy")):
        raise ValueError(f"sample files in {directory} have no checkpoint")

    G, A, diagonal = build_couplings_for_t_grid(xi, system.t_grid)
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as z:
            state = {k: z[k] for k in z.files if k not in {"n_done", "equilibrated"}}
    else:
        done = 0
        state = _initial_state(system, rid, xi, G, edges)
        if run.equilibration_time:
            _sample(system, state, xi, A, diagonal, edges, run.equilibration_time, 1, 0)
        for key in ("swap_count", "vertical_swap_count", "vertical_swap_attempt"):
            state[key].fill(0)
        state["edge_order"] = np.arange(len(edges), dtype=np.int64)
        save_npz(checkpoint, **state, n_done=done, equilibrated=True)

    while done < run.N_data_target:
        size = min(run.chunk_size, run.N_data_target - done)
        block = _sample(system, state, xi, A, diagonal, edges, 0, run.sampling_interval, size)
        write_chunk(directory, done, block)
        done += size
        save_npz(checkpoint, **state, n_done=done, equilibrated=True)
    return done


def run_disorder(rid, *, run, system, edges):
    directory = Path(run.run_root) / f"r{rid:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".run.lock"):
        done = _run_one(directory, rid, run, system, edges)
    return {"rid": rid, "rdir": str(directory), "n_written": done}


def run_pool(run: RunConfig, sys_for_fresh: SysConfig, R_workers=1, R_total=1, start_method=None):
    """Run or extend one simulation per disorder, in parallel when requested."""
    if min(R_workers, R_total) < 1:
        raise ValueError("workers and realizations must be positive")
    root = Path(run.run_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "edges.npz"
    with FileLock(root / ".graph.lock"):
        parameters = root / "parameters.npz"
        expected = _metadata(run, sys_for_fresh)
        if parameters.exists():
            _check_metadata(parameters, expected)
        else:
            for existing in root.glob("r[0-9]*/sysconfig.npz"):
                _check_metadata(existing, expected)
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                edges = z["edge_list"]
        else:
            edges = build_edge_list_two_sided_nearest_beta(
                sys_for_fresh.beta_by_t, sys_for_fresh.k_start
            )
            save_npz(path, edge_list=edges)
        if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
            raise ValueError("edge_list must be an integer array with shape (edges, 2)")
        edges = np.ascontiguousarray(edges, dtype=np.int64)
        if (
            np.any(edges < 0)
            or np.any(edges >= sys_for_fresh.R)
            or np.any(edges[:, 0] == edges[:, 1])
        ):
            raise ValueError("invalid replica-exchange edge")
        if not parameters.exists():
            save_npz(parameters, **expected)
    worker = partial(run_disorder, run=run, system=sys_for_fresh, edges=edges)
    if R_workers == 1:
        return [worker(rid) for rid in range(R_total)]
    with ProcessPoolExecutor(max_workers=R_workers, mp_context=get_context(start_method)) as pool:
        return list(pool.map(worker, range(R_total)))
