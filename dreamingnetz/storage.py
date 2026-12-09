"""Simulation files. A checkpoint commits all samples before its n_done index."""

import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .model import SysConfig


SERIES = {
    "energy": ("E", 1),
    "magnetization": ("m_sel", 1),
    "overlap": ("q01", 0),
    "walkers": ("walkers", 1),
}
CHUNK_NAME = re.compile(r"([0-9]+)\.(E|q01|m_sel|walkers)\.npy")


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False)
    try:
        with tmp:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save_npz(path, **arrays):
    _atomic(path, lambda stream: np.savez_compressed(stream, **arrays))


def write_chunk(directory, start, buffers):
    for name, data in buffers.items():
        suffix, _ = SERIES[name]
        path = directory / "timeseries" / f"{start:09d}.{suffix}.npy"
        _atomic(path, lambda stream: np.save(stream, data, allow_pickle=False))


def system_parameters(system):
    return dict(
        N=system.N,
        P=system.P,
        t_grid=system.t_grid,
        K=system.K,
        beta=system.beta,
        c=system.c,
        mu=system.mu_to_store,
        master_seed=system.master_seed,
        spin_init_mode=system.spin_init_mode,
    )


def load_system(directory):
    with np.load(Path(directory) / "sysconfig.npz", allow_pickle=False) as z:
        rows = tuple(np.split(z["beta"], np.cumsum(z["K"])[:-1]))
        return SysConfig(
            N=int(z["N"]),
            P=int(z["P"]),
            t_grid=z["t_grid"],
            K=z["K"],
            beta_by_t=rows,
            c=float(z["c"]),
            mu_to_store=z["mu"],
            master_seed=int(z["master_seed"]),
            spin_init_mode=str(z["spin_init_mode"].item()),
        )


def committed_chunks(directory, count, *, recover=False, walkers=True):
    """Return complete, contiguous chunks covered by the checkpoint."""
    base = Path(directory) / "timeseries"
    if count < 0:
        raise ValueError("invalid negative checkpoint index")
    groups = {}
    uncommitted = []
    for path in base.glob("*.npy"):
        match = CHUNK_NAME.fullmatch(path.name)
        if match:
            start = int(match[1])
            if start < count:
                groups.setdefault(start, {})[match[2]] = path
            elif recover:
                uncommitted.append(path)
    chunks = []
    cursor = 0
    required = {"E", "m_sel", "q01"}
    if walkers:
        required.add("walkers")
    for start, files in sorted(groups.items()):
        if start != cursor or not required.issubset(files):
            raise ValueError(f"incomplete sample block at {base}, index {cursor}")
        q = np.load(files["q01"], mmap_mode="r", allow_pickle=False)
        if q.ndim != 2 or not len(q):
            raise ValueError(f"invalid overlap array in block {start}")
        length, nodes = q.shape
        for key in required - {"q01"}:
            a = np.load(files[key], mmap_mode="r", allow_pickle=False)
            if a.shape[:3] != (2, length, nodes) or a.ndim != (4 if key == "m_sel" else 3):
                raise ValueError(f"invalid {key} array in block {start}")
        cursor += length
        chunks.append(files)
    if count != cursor:
        raise ValueError(f"checkpoint covers {count} samples but complete blocks cover {cursor}")
    for path in uncommitted:
        path.unlink()
    return chunks


def load_series(directory, name, *, slots=slice(None)):
    """Load one observable by slot, up to the last committed sample.

    Energy, magnetization and walkers use (chain, sample, slot, ...).
    The overlap between the chains uses (sample, slot).
    """
    directory = Path(directory)
    suffix, axis = SERIES[name]
    with np.load(directory / "checkpoint.npz", allow_pickle=False) as z:
        count = int(z["n_done"])
    if count == 0:
        raise ValueError(f"no samples in {directory}")
    chunks = committed_chunks(directory, count, walkers=name == "walkers")
    selection = (slice(None),) * (axis + 1) + (slots,)
    parts = [
        np.load(files[suffix], mmap_mode="r", allow_pickle=False)[selection] for files in chunks
    ]
    return np.concatenate(parts, axis=axis)
