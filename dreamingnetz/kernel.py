"""Metropolis dynamics and replica exchange for the dreaming Hopfield model.

I maps each graph slot to its current walker. Spins, overlaps and energies
are indexed by walker; beta and the coupling matrix are indexed by slot.
"""

import math
import numpy as np
from numba import njit, int32, int64, uint64
from .random import xorshift128p_next_float, next_uint_bounded


@njit(nogil=True, fastmath=True, cache=True)
def metropolis_sweep(N, P, invN, σ, m, A, ξ, d, β, seed):
    """Attempt N single-spin flips and return the change in total energy."""
    ΔE = 0.0
    for _ in range(N):
        j = int64(next_uint_bounded(seed, np.uint64(N)))
        σ_j = σ[j]
        Aj = A[j]
        ξj = ξ[j]
        h_j = 0.0
        J_jj = d[j]
        for μ in range(P):
            h_j += Aj[μ] * m[μ]
        ΔH = 2 * (h_j * σ_j - J_jj)
        if ΔH <= 0.0 or xorshift128p_next_float(seed) < math.exp(-β * ΔH):
            m -= 2.0 * σ_j * invN * ξj
            σ[j] = -σ_j
            ΔE += ΔH
    return ΔE


@njit(nogil=True, inline="always", fastmath=True, cache=True)
def recompute_overlaps(N, P, invN, sigma, xi, m_out):
    """Recompute all Mattis overlaps from a spin configuration."""
    for mu in range(P):
        dot = 0.0
        for i in range(N):
            dot += sigma[i] * xi[i, mu]
        m_out[mu] = dot * invN


@njit(nogil=True, inline="always", fastmath=True, cache=True)
def energy(N, P, sigma, m, A):
    """Evaluate the Hamiltonian of a configuration in one dreaming row."""
    total_h_sigma = 0.0
    for i in range(N):
        h_i = 0.0
        for mu in range(P):
            h_i += A[i, mu] * m[mu]
        total_h_sigma += h_i * sigma[i]
    return -0.5 * total_h_sigma


@njit(nogil=True, inline="always", fastmath=False, cache=True)
def swap_probability(E_1, E_2, β_k1, β_k2):
    """Metropolis probability for swapping temperatures in the same row."""
    exponent = (β_k2 - β_k1) * (E_2 - E_1)
    if exponent > 0:
        return 1.0
    else:
        return math.exp(exponent)


@njit(nogil=True, cache=True)
def attempt_swaps(parity, R, k_start, E, I, β, seed_array, swap_count):
    """Attempt disjoint even or odd edges in every temperature ladder."""
    for b in range(k_start.shape[0] - 1):
        for k1 in range(k_start[b] + np.int64(parity), k_start[b + 1] - 1, 2):
            k2 = k1 + 1
            p = swap_probability(E[I[k1]], E[I[k2]], β[k1], β[k2])
            if p >= 1.0 or xorshift128p_next_float(seed_array[R + b]) < p:
                I_k1 = I[k1]
                I_k2 = I[k2]
                I[k1], I[k2] = (I_k2, I_k1)
                swap_count[k1] += 1


@njit(nogil=True, fastmath=False, cache=True)
def cross_energy_swap(N, P, σ_1, σ_2, m_1, m_2, E_1, E_2, β_k1, β_k2, A_b1, A_b2):
    """Return the exchange probability and both energies after an inter-row swap."""
    E_1_prop = energy(N, P, σ_2, m_2, A_b1)
    E_2_prop = energy(N, P, σ_1, m_1, A_b2)
    exponent = β_k1 * E_1 + β_k2 * E_2 - (β_k1 * E_1_prop + β_k2 * E_2_prop)
    if exponent > 0:
        return (1.0, E_1_prop, E_2_prop)
    else:
        return (math.exp(exponent), E_1_prop, E_2_prop)


@njit(nogil=False, inline="always", cache=True)
def shuffle_inplace_int64(order, rng_state):
    for i in range(order.shape[0] - 1, 0, -1):
        j = int64(next_uint_bounded(rng_state, uint64(i + 1)))
        tmp = order[i]
        order[i] = order[j]
        order[j] = tmp


@njit(nogil=False, cache=True)
def maximal_matching(edge_list, seed, order, mark, token_arr, out_e):
    """Write a random maximal set of vertex-disjoint edges into out_e."""
    E = edge_list.shape[0]
    shuffle_inplace_int64(order, seed)
    token = int32(token_arr[0] + 1)
    if token == 0:
        for v in range(mark.shape[0]):
            mark[v] = int32(0)
        token = int32(1)
    token_arr[0] = token
    n = int64(0)
    for ii in range(E):
        e = order[ii]
        u = edge_list[e, 0]
        v = edge_list[e, 1]
        if mark[u] != token and mark[v] != token:
            mark[u] = token
            mark[v] = token
            out_e[n] = e
            n += 1
    return n


@njit(nogil=True, cache=True)
def attempt_vertical_swaps(
    N,
    P,
    σ,
    m,
    E,
    I,
    A,
    β,
    seed_array,
    vertical_swap_count,
    vertical_swap_attempt,
    edge_list,
    order,
    mark,
    token_arr,
    out_e,
    b_of_r,
):
    """Exchange configurations across dreaming rows on a random matching."""
    n = maximal_matching(edge_list, seed_array[-1], order, mark, token_arr, out_e)
    for i in range(n):
        r_1, r_2 = (edge_list[out_e[i], 0], edge_list[out_e[i], 1])
        b_1, b_2 = (b_of_r[r_1], b_of_r[r_2])
        vertical_swap_attempt[out_e[i]] += 1
        p, E_1_prop, E_2_prop = cross_energy_swap(
            N,
            P,
            σ[I[r_1]],
            σ[I[r_2]],
            m[I[r_1]],
            m[I[r_2]],
            E[I[r_1]],
            E[I[r_2]],
            β[r_1],
            β[r_2],
            A[b_1],
            A[b_2],
        )
        if p >= 1.0 or xorshift128p_next_float(seed_array[-1]) < p:
            I_r1 = I[r_1]
            I_r2 = I[r_2]
            I[r_1], I[r_2] = (I_r2, I_r1)
            vertical_swap_count[out_e[i]] += 1
            E[I[r_1]] = E_1_prop
            E[I[r_2]] = E_2_prop


@njit(nogil=True, fastmath=True, cache=True)
def tempering_step(
    N,
    P,
    R,
    invN,
    k_start,
    σ,
    m,
    E,
    I,
    A,
    ξ,
    d,
    β,
    seed_array,
    swap_count,
    vertical_swap_count,
    vertical_swap_attempt,
    edge_list,
    order,
    mark,
    token_arr,
    out_e,
    b_of_r,
):
    """Advance one chain by six local sweeps per slot and three exchange passes."""
    for phase in range(3):
        for slot in range(R):
            walker = I[slot]
            row = b_of_r[slot]
            for _ in range(2):
                E[walker] += metropolis_sweep(
                    N, P, invN, σ[walker], m[walker], A[row], ξ, d[row], β[slot], seed_array[slot]
                )
        if phase < 2:
            attempt_swaps(phase, R, k_start, E, I, β, seed_array, swap_count)
        else:
            attempt_vertical_swaps(
                N,
                P,
                σ,
                m,
                E,
                I,
                A,
                β,
                seed_array,
                vertical_swap_count,
                vertical_swap_attempt,
                edge_list,
                order,
                mark,
                token_arr,
                out_e,
                b_of_r,
            )


@njit(nogil=False, cache=True)
def sample_replicas(
    N,
    P,
    R,
    invN,
    K,
    Σ,
    M,
    Ξ,
    Ψ,
    A,
    ξ,
    d,
    β,
    seed_matrix,
    equilibration_time,
    sampling_interval,
    N_data,
    E_ts,
    m_ts,
    μ_to_store,
    q01_ts,
    replica_swap_count,
    replica_vertical_swap_count,
    replica_vertical_swap_attempt,
    edge_list,
    walker_history=None,
    edge_order=None,
):
    """Evolve two independent chains on the same patterns and sample by slot."""
    k_start = np.ascontiguousarray(np.hstack((np.array([0]), np.cumsum(K))))
    b_of_r = np.empty(R, dtype=np.int64)
    for b in range(K.shape[0]):
        for r in range(k_start[b], k_start[b + 1]):
            b_of_r[r] = b
    order = np.arange(len(edge_list), dtype=np.int64) if edge_order is None else edge_order
    mark = np.zeros(R, dtype=np.int32)
    token_arr = np.array([1], dtype=np.int32)
    out_e = np.empty(len(edge_list), dtype=np.int64)
    for chain in range(2):
        for _ in range(equilibration_time):
            tempering_step(
                N,
                P,
                R,
                invN,
                k_start,
                Σ[chain],
                M[chain],
                Ξ[chain],
                Ψ[chain],
                A,
                ξ,
                d,
                β,
                seed_matrix[chain],
                replica_swap_count[chain],
                replica_vertical_swap_count[chain],
                replica_vertical_swap_attempt[chain],
                edge_list,
                order,
                mark,
                token_arr,
                out_e,
                b_of_r,
            )
    for n in range(N_data):
        for chain in range(2):
            for _ in range(sampling_interval):
                tempering_step(
                    N,
                    P,
                    R,
                    invN,
                    k_start,
                    Σ[chain],
                    M[chain],
                    Ξ[chain],
                    Ψ[chain],
                    A,
                    ξ,
                    d,
                    β,
                    seed_matrix[chain],
                    replica_swap_count[chain],
                    replica_vertical_swap_count[chain],
                    replica_vertical_swap_attempt[chain],
                    edge_list,
                    order,
                    mark,
                    token_arr,
                    out_e,
                    b_of_r,
                )
        for α in range(2):
            for r in range(R):
                recompute_overlaps(N, P, invN, Σ[α, Ψ[α, r]], ξ, M[α, Ψ[α, r]])
                Ξ[α, Ψ[α, r]] = energy(N, P, Σ[α, Ψ[α, r]], M[α, Ψ[α, r]], A[b_of_r[r]])
        for r in range(R):
            E_ts[0, n, r] = Ξ[0, Ψ[0, r]]
            E_ts[1, n, r] = Ξ[1, Ψ[1, r]]
            for p in range(μ_to_store.shape[0]):
                μ = μ_to_store[p]
                m_ts[0, n, r, p] = M[0, Ψ[0, r], μ]
                m_ts[1, n, r, p] = M[1, Ψ[1, r], μ]
            q_01_res = 0.0
            for i in range(N):
                q_01_res += Σ[0, Ψ[0, r], i] * Σ[1, Ψ[1, r], i]
            q01_ts[n, r] = q_01_res / N
        if walker_history is not None:
            walker_history[:, n, :] = Ψ
