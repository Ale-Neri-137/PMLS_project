"""Compare temperature tempering with temperature-and-dreaming tempering."""

import argparse
from pathlib import Path

import numpy as np

from .model import SysConfig
from .simulation import RunConfig, run_pool


def read_ladders(path):
    table = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=float))
    if table.dtype.names != ("dreaming", "beta") or not len(table):
        raise ValueError("the ladder CSV needs the columns dreaming,beta")
    dreaming = np.unique(table["dreaming"])
    rows = tuple(table["beta"][table["dreaming"] == t] for t in dreaming)
    if dreaming[0] != 0:
        raise ValueError("the comparison requires a t=0 row")
    return dreaming, rows


def run_comparison(
    output,
    *,
    spins=40,
    patterns=4,
    samples=400,
    realizations=3,
    workers=1,
    warmup=60,
    interval=1,
    seed=137,
    ladders=None,
):
    """Run both samplers with identical patterns and t=0 temperature nodes."""
    if ladders is None:
        dreaming = np.array([0.0, 0.25, 0.5])
        rows = tuple(np.geomspace(0.45, 2.0, size) for size in (6, 7, 6))
    else:
        dreaming, rows = read_ladders(ladders)
    if len(rows) < 2:
        raise ValueError("the two-dimensional run requires at least two dreaming rows")
    runs = []
    for name, ts, betas in (
        ("temperature", dreaming[:1], rows[:1]),
        ("temperature_and_dreaming", dreaming, rows),
    ):
        system = SysConfig(
            N=spins,
            P=patterns,
            t_grid=ts,
            K=np.array([len(r) for r in betas]),
            beta_by_t=betas,
            c=0.0,
            mu_to_store=np.arange(patterns),
            master_seed=seed,
        )
        run = RunConfig(
            Path(output) / name,
            equilibration_time=warmup,
            sampling_interval=interval,
            chunk_size=256,
            N_data_target=samples,
        )
        runs.append(run_pool(run, system, R_workers=workers, R_total=realizations))
    return [(Path(a["rdir"]), Path(b["rdir"])) for a, b in zip(*runs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/example"))
    parser.add_argument("--spins", type=int, default=40)
    parser.add_argument("--patterns", type=int, default=4)
    parser.add_argument("--samples", type=int, default=400, help="target samples per chain")
    parser.add_argument("--realizations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=60, help="tempering steps before measurement")
    parser.add_argument("--interval", type=int, default=1, help="tempering steps per saved sample")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--ladders", type=Path, help="CSV with columns dreaming,beta")
    args = parser.parse_args()
    pairs = run_comparison(**vars(args))
    print(f"{len(pairs)} paired disorder realizations in {args.output}")


if __name__ == "__main__":
    main()
