"""Quenched patterns, Mattis overlaps and the dreaming Hamiltonian."""

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .random import derive_xorshift_state


@dataclass(frozen=True)
class SysConfig:
    """A quenched system with one inverse-temperature ladder per dreaming value."""

    N: int
    P: int
    t_grid: NDArray[np.float64]
    K: NDArray[np.int64]
    beta_by_t: tuple[NDArray[np.float64], ...]
    c: float
    mu_to_store: NDArray[np.int64]
    master_seed: int
    spin_init_mode: str = "random"
    B: int = field(init=False)
    R: int = field(init=False)
    k_start: NDArray[np.int64] = field(init=False)
    beta: NDArray[np.float64] = field(init=False)
    b_of_r: NDArray[np.int64] = field(init=False)

    def __post_init__(self):
        if self.N <= 0 or self.P <= 0:
            raise ValueError("N, P must be positive")
        c = float(self.c)
        if not 0.0 <= c <= 1.0:
            raise ValueError("c must be in [0,1]")
        object.__setattr__(self, "c", c)
        t_grid = np.ascontiguousarray(np.asarray(self.t_grid, dtype=np.float64))
        if t_grid.ndim != 1 or t_grid.size == 0:
            raise ValueError("t_grid must be 1D and non-empty")
        if not np.all(np.isfinite(t_grid)) or np.any(t_grid < 0.0):
            raise ValueError("t_grid must contain finite, non-negative values")
        B = int(t_grid.size)
        object.__setattr__(self, "t_grid", t_grid)
        object.__setattr__(self, "B", B)
        K = np.ascontiguousarray(np.asarray(self.K, dtype=np.int64))
        if K.ndim != 1 or K.size != B:
            raise ValueError("K must be 1D with same length as t_grid")
        if np.any(K <= 0):
            raise ValueError("All K_b must be positive")
        object.__setattr__(self, "K", K)
        mu = np.ascontiguousarray(np.asarray(self.mu_to_store, dtype=np.int64))
        if mu.size == 0:
            mu = np.array([0], dtype=np.int64)
        if np.any((mu < 0) | (mu >= self.P)):
            raise ValueError("mu_to_store contains indices out of range [0,P)")
        object.__setattr__(self, "mu_to_store", np.unique(mu))
        k_start = np.r_[0, np.cumsum(K)]
        R = int(k_start[B])
        object.__setattr__(self, "k_start", np.ascontiguousarray(k_start))
        object.__setattr__(self, "R", R)
        if len(self.beta_by_t) != B:
            raise ValueError("beta_by_t must have length B")
        beta_flat = np.empty(R, dtype=np.float64)
        beta_by_t_norm = []
        for b in range(B):
            bet = np.ascontiguousarray(np.asarray(self.beta_by_t[b], dtype=np.float64))
            if bet.ndim != 1 or bet.size != K[b]:
                raise ValueError(f"beta_by_t[{b}] must be 1D of length K[{b}]={K[b]}")
            if not np.all(np.isfinite(bet)) or np.any(bet < 0.0):
                raise ValueError(f"beta_by_t[{b}] must contain finite, non-negative values")
            if np.any(np.diff(bet) < 0.0):
                raise ValueError(f"beta_by_t[{b}] must be nondecreasing (hot to cold)")
            beta_flat[k_start[b] : k_start[b + 1]] = bet
            beta_by_t_norm.append(bet)
        object.__setattr__(self, "beta", np.ascontiguousarray(beta_flat))
        object.__setattr__(self, "beta_by_t", tuple(beta_by_t_norm))
        b_of_r = np.repeat(np.arange(B, dtype=np.int64), K)
        object.__setattr__(self, "b_of_r", np.ascontiguousarray(b_of_r))


def sample_ξ(N, P, master_seed, rid, c: float = 0.0):
    """Draw quenched patterns with correlation c and a realization-specific seed."""
    if c == 0.0:
        seed0 = derive_xorshift_state(master_seed, (rid, "ξ"))[0]
    else:
        c_tag = np.float64(c).view(np.uint64).item()
        seed0 = derive_xorshift_state(master_seed, (rid, "ξ", c_tag))[0]
    rng = np.random.default_rng(int(seed0))
    if c == 0.0:
        return (rng.integers(0, 2, size=(N, P), dtype=np.int8) * 2 - 1).astype(np.int8)
    p = 0.5 * (1.0 - np.sqrt(c))
    eta = np.empty(N, dtype=np.int8)
    eta[: N // 2] = 1
    eta[N // 2 :] = -1
    rng.shuffle(eta)
    flip = rng.random((N, P)) < p
    s = np.where(flip, -1, 1).astype(np.int8)
    return (eta[:, None] * s).astype(np.int8)


def init_spins(sys: SysConfig, rid: int, xi: np.ndarray) -> np.ndarray:
    """
    Returns Σ with shape (2, R, N), dtype=int8.
    """
    Σ = np.empty((2, sys.R, sys.N), dtype=np.int8)
    if sys.spin_init_mode == "random":
        for chain in (0, 1):
            for r in range(sys.R):
                rng = np.random.default_rng(
                    int(derive_xorshift_state(sys.master_seed, (rid, chain, r, "sigma"))[0])
                )
                Σ[chain, r] = (rng.integers(0, 2, size=sys.N, dtype=np.int8) * 2 - 1).astype(
                    np.int8
                )
    elif sys.spin_init_mode.startswith("corrupted"):
        target = xi[:, 0]
        try:
            noise_level = float(sys.spin_init_mode.split("_")[1])
        except Exception:
            noise_level = 0.1
        base_config = np.tile(target, (sys.R, 1)).astype(np.int8)
        for chain in (0, 1):
            rng = np.random.default_rng(
                int(derive_xorshift_state(sys.master_seed, (rid, chain, "sigma_init"))[0])
            )
            flips = rng.random(size=(sys.R, sys.N)) < noise_level
            modifiers = np.where(flips, -1, 1).astype(np.int8)
            Σ[chain] = base_config * modifiers
    else:
        raise ValueError(f"Unknown spin_init_mode: {sys.spin_init_mode!r}")
    return Σ


def _make_seed_matrix(sys: SysConfig, rid: int) -> np.ndarray:
    """Two independent chains, with one RNG stream per slot, per row and for inter-row exchange."""
    seeds = np.empty((2, sys.R + sys.B + 1, 2), dtype=np.uint64)
    for chain in (0, 1):
        for r in range(sys.R):
            seeds[chain, r] = derive_xorshift_state(sys.master_seed, (rid, chain, r, "spin"))
        for b in range(sys.B):
            seeds[chain, sys.R + b] = derive_xorshift_state(
                sys.master_seed, (rid, chain, b, "hswap")
            )
        seeds[chain, sys.R + sys.B] = derive_xorshift_state(sys.master_seed, (rid, chain, "vswap"))
    return seeds


def build_G_t(ξ: np.ndarray, t: float) -> np.ndarray:
    """Compute (1 + t)(I + t C)^{-1} for the quenched pattern matrix."""
    ξf = np.ascontiguousarray(ξ, dtype=np.float64)
    N, P = ξf.shape
    C = ξf.T @ ξf / N
    I = np.eye(P, dtype=np.float64)
    G = np.linalg.solve(I + t * C, (1.0 + t) * I)
    return 0.5 * (G + G.T)


def build_A_and_Jdiag(G: np.ndarray, ξ: np.ndarray):
    """Precompute local-field coefficients and diagonal self-couplings for spin flips."""
    Gf = np.ascontiguousarray(G, dtype=np.float64)
    ξf = np.ascontiguousarray(ξ, dtype=np.float64)
    N = ξf.shape[0]
    A = ξf @ Gf.T
    Jd = (A * ξf).sum(axis=1) / float(N)
    A = np.ascontiguousarray(A, dtype=np.float64)
    Jd = np.ascontiguousarray(Jd, dtype=np.float64)
    return (A, Jd)


def build_couplings_for_t_grid(ξ: np.ndarray, t_grid: np.ndarray):
    """
    Returns:
      G_all : (B, P, P) float64
      A_all : (B, N, P) float64
      d_all : (B, N)    float64   (J_diag per t)
    """
    t_grid = np.ascontiguousarray(np.asarray(t_grid, dtype=np.float64))
    B = t_grid.size
    N, P = ξ.shape
    G_all = np.empty((B, P, P), dtype=np.float64)
    A_all = np.empty((B, N, P), dtype=np.float64)
    d_all = np.empty((B, N), dtype=np.float64)
    for b in range(B):
        Gb = build_G_t(ξ, float(t_grid[b]))
        Ab, db = build_A_and_Jdiag(Gb, ξ)
        G_all[b] = Gb
        A_all[b] = Ab
        d_all[b] = db
    return (np.ascontiguousarray(G_all), np.ascontiguousarray(A_all), np.ascontiguousarray(d_all))


def compute_M_from_σ_ξ(σ: np.ndarray, ξ: np.ndarray) -> np.ndarray:
    """
    σ: (L, N) ±1 int8   (L can be K_b or R)
    ξ: (N, P) ±1 int8
    Returns M: (L, P) float64 with M[l,mu] = (1/N) Σ_i σ[l,i] ξ[i,mu]
    """
    N, P = ξ.shape
    S = σ.astype(np.float64, copy=False)
    X = ξ.astype(np.float64, copy=False)
    return S @ X / float(N)


def compute_E_from_M(M: np.ndarray, G: np.ndarray, N: int) -> np.ndarray:
    """
    M: (L, P) ; G: (P, P)
    E_l = -N/2 * M_l^T G M_l
    """
    MG = M @ G
    return -0.5 * N * np.einsum("lp,lp->l", M, MG)
