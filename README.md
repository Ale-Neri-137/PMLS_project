# DreamingNetz

At low temperature a Hopfield network can spend a long time near one stored memory. I tested whether a configuration decorrelates faster if it can visit a different Hamiltonian and then return. The simulation compares ordinary parallel tempering in temperature with a second scheme that also exchanges configurations along the *dreaming* parameter $t$. At $t=0$ both sample the Hopfield model.

## What the comparison showed

I simulated 500 spins storing 20 patterns, with two independent chains for each of 28 disorder realizations. The clearest difference is in the lower panels below. For some sets of patterns the overlap with an individual memory stayed correlated for hundreds of sampling intervals in temperature-only tempering. Adding dreaming exchanges shortened those long correlations at low temperature.

![Integrated autocorrelation times against temperature at zero dreaming. Columns compare temperature-only and two-dimensional tempering. Rows show inter-chain overlap and overlap with one stored pattern.](figures/autocorrelation_at_t0.png)

The gain in decorrelation only weakly tracked the change in hot-to-cold transport. Some realizations decorrelated faster even when walkers reached the cold end less often. One possible explanation is that a visit to a higher-$t$ Hamiltonian helps a configuration leave a memory basin. [Transport versus autocorrelation](figures/transport_vs_autocorrelation.png) · [Technical note in Italian](reports/sampling_note_it.pdf) · [Presentation](reports/presentation.pdf)

## Model and sampler

For a pattern matrix $\xi$ and Ising spins $\sigma$, the Mattis overlaps are $m=\xi^\mathsf{T}\sigma/N$. With $C=\xi^\mathsf{T}\xi/N$, the energy used for local spin flips and replica exchanges is

$$
H_t(\sigma)=-\frac N2 m^\mathsf{T}(1+t)(I+tC)^{-1}m .
$$

Each row of the exchange graph has its own temperature ladder. Adjacent rows connect at nearby inverse temperatures, and the hottest slots connect across all rows. An exchange between rows evaluates each configuration under both Hamiltonians. The study used 111 slots across five rows, at $t=0,\ 0.05,\ 0.11,\ 0.25,\ 0.50$. [Exchange graph](figures/exchange_graph.png) · [Temperature ladders](data/temperature_ladders.csv)

The dreaming model follows [Fachechi, Agliari and Barra](https://arxiv.org/abs/1810.12217). The exchange design draws on [Delacour et al.](https://arxiv.org/abs/2506.14781).

## Run a comparison

From the repository root, with Python 3.10 or later, run

```bash
python -m pip install -e .
python -m dreamingnetz.compare_samplers
```

The example runs 40 spins, four patterns and three paired disorder realizations. Both samplers use the same patterns, the same $t=0$ ladder and six local Metropolis sweeps per slot per tempering step. Each run saves energies, Mattis overlaps, inter-chain overlaps and walker positions under `runs/example/`. Increase `--samples` to extend a run from its checkpoint. Use `--help` for the sampling, grid and parallel-worker options.

## Explore the simulations

- [Sampling and replica transport](notebooks/sampling_and_transport.ipynb) compares autocorrelation times, counts hot-to-cold passages and maps the reactive current on the graph.
- [Memory retrieval](notebooks/memory_retrieval.ipynb) follows the overlap with individual patterns and the agreement between the two chains.

Each notebook runs the small comparison if needed. To open them locally, install `python -m pip install -e ".[notebooks]"` and run `jupyter lab`. To run the tests, install `python -m pip install -e ".[test]"` and run `python -m pytest`.
