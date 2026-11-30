"""Deterministic excitation signals and stochastic noise generators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Standard primitive polynomials (1-indexed feedback tap positions) for maximal-length LFSRs.
_LFSR_TAPS: dict[int, tuple[int, ...]] = {
    3: (3, 2),
    4: (4, 3),
    5: (5, 3),
    6: (6, 5),
    7: (7, 6),
    8: (8, 6, 5, 4),
    9: (9, 5),
    10: (10, 7),
    11: (11, 9),
    12: (12, 11, 10, 4),
    13: (13, 12, 11, 8),
    14: (14, 13, 12, 2),
    15: (15, 14),
    16: (16, 15, 13, 4),
}


def prbs(
    n_samples: int,
    amplitude: float = 1.0,
    offset: float = 0.0,
    n_bits: int = 9,
    hold: int = 1,
    warmup: int = 0,
    initial_state: int | None = None,
) -> np.ndarray:
    """Generate a deterministic Pseudo-Random Binary Sequence (PRBS) via an LFSR.

    Parameters
    ----------
    n_samples : int
        Total number of discrete samples to generate.
    amplitude : float, default=1.0
        Half-amplitude of the binary levels ``offset +/- amplitude``.
    offset : float, default=0.0
        Constant bias added after step ``warmup``.
    n_bits : int, default=9
        Shift-register length in ``{3, ..., 16}`` (period ``2**n_bits - 1``).
    hold : int, default=1
        Number of consecutive sample intervals each binary state is held.
    warmup : int, default=0
        Number of leading samples fixed at ``0.0`` before PRBS excitation begins.
    initial_state : int | None, default=None
        Non-zero integer bitmask in ``[1, 2**n_bits - 1]``. Defaults to all ones.

    Returns
    -------
    u : np.ndarray, shape (n_samples,)
        Excitation signal.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if n_bits not in _LFSR_TAPS:
        raise ValueError(f"n_bits must be in {sorted(_LFSR_TAPS)}, got {n_bits}.")
    if hold < 1:
        raise ValueError("hold must be >= 1.")
    if warmup < 0:
        raise ValueError("warmup must be >= 0.")

    mask = (1 << n_bits) - 1
    state = mask if initial_state is None else (initial_state & mask)
    if state == 0:
        raise ValueError("initial_state must produce a non-zero n_bits register.")

    taps = _LFSR_TAPS[n_bits]
    u = np.zeros(n_samples, dtype=np.float64)
    active_samples = max(0, n_samples - warmup)
    if active_samples == 0:
        return u

    n_switches = (active_samples + hold - 1) // hold
    levels = np.empty(n_switches, dtype=np.float64)
    for idx in range(n_switches):
        out_bit = state & 1
        levels[idx] = offset + (amplitude if out_bit == 1 else -amplitude)
        feedback = 0
        for tap in taps:
            feedback ^= (state >> (n_bits - tap)) & 1
        state = ((state >> 1) | (feedback << (n_bits - 1))) & mask

    expanded = np.repeat(levels, hold)[:active_samples]
    u[warmup:] = expanded
    return u


def step_sequence(
    n_samples: int,
    levels: Sequence[float],
    switch_indices: Sequence[int],
    initial_value: float = 0.0,
) -> np.ndarray:
    """Build a piecewise-constant multi-step reference or input profile.

    Parameters
    ----------
    n_samples : int
        Total sequence length.
    levels : Sequence[float]
        Target amplitude applied starting at each index in ``switch_indices``.
    switch_indices : Sequence[int]
        0-based sample indices where each level takes effect (non-decreasing).
    initial_value : float, default=0.0
        Signal value prior to ``switch_indices[0]``.

    Returns
    -------
    signal : np.ndarray, shape (n_samples,)
        Piecewise-constant sequence.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if len(levels) != len(switch_indices):
        raise ValueError("levels and switch_indices must have the same length.")

    signal = np.full(n_samples, float(initial_value), dtype=np.float64)
    for level, start in zip(levels, switch_indices):
        idx = max(0, int(start))
        if idx < n_samples:
            signal[idx:] = float(level)
    return signal


def white_noise(
    n_samples: int,
    std: float = 1.0,
    n_channels: int | None = None,
    rng: np.random.Generator | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Generate zero-mean Gaussian white noise.

    Parameters
    ----------
    n_samples : int
        Number of discrete time steps.
    std : float, default=1.0
        Standard deviation ``sigma`` of the Gaussian sequence.
    n_channels : int | None, default=None
        If ``None``, returns a 1D array of shape ``(n_samples,)``; otherwise returns
        shape ``(n_samples, n_channels)``.
    rng : np.random.Generator | None, default=None
        Explicit random generator; if ``None``, creates ``np.random.default_rng(seed)``.
    seed : int, default=42
        Fallback seed when ``rng`` is ``None``.

    Returns
    -------
    e : np.ndarray, shape (n_samples,) or (n_samples, n_channels)
        Gaussian white-noise sequence.
    """
    gen = np.random.default_rng(seed) if rng is None else rng
    shape: int | tuple[int, int] = n_samples if n_channels is None else (n_samples, n_channels)
    return float(std) * gen.standard_normal(shape)


def colored_noise(
    n_samples: int,
    c_poly: Sequence[float],
    d_poly: Sequence[float] = (1.0,),
    std: float = 1.0,
    rng: np.random.Generator | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ARMA colored noise ``v(k) = (C(q^-1) / D(q^-1)) e(k)``.

    Parameters
    ----------
    n_samples : int
        Number of samples.
    c_poly : Sequence[float]
        Monic numerator polynomial ``[1, c_1, ..., c_{nc}]`` in ``q^-1``.
    d_poly : Sequence[float], default=(1.0,)
        Monic denominator polynomial ``[1, d_1, ..., d_{nd}]`` in ``q^-1``.
    std : float, default=1.0
        Standard deviation of the driving white-noise innovation ``e(k)``.
    rng : np.random.Generator | None, default=None
        Random generator instance.
    seed : int, default=42
        Fallback seed when ``rng`` is ``None``.

    Returns
    -------
    v : np.ndarray, shape (n_samples,)
        Colored disturbance sequence.
    e : np.ndarray, shape (n_samples,)
        Underlying white-noise innovation sequence.
    """
    c_arr = np.asarray(c_poly, dtype=np.float64)
    d_arr = np.asarray(d_poly, dtype=np.float64)
    if c_arr.ndim != 1 or c_arr.size == 0 or not np.isclose(c_arr[0], 1.0):
        raise ValueError("c_poly must be 1D and monic (c_poly[0] == 1.0).")
    if d_arr.ndim != 1 or d_arr.size == 0 or not np.isclose(d_arr[0], 1.0):
        raise ValueError("d_poly must be 1D and monic (d_poly[0] == 1.0).")

    e = white_noise(n_samples=n_samples, std=std, rng=rng, seed=seed)
    v = np.zeros(n_samples, dtype=np.float64)
    nc = c_arr.size - 1
    nd = d_arr.size - 1

    for k in range(n_samples):
        ma_term = e[k]
        for j in range(1, nc + 1):
            if k - j >= 0:
                ma_term += c_arr[j] * e[k - j]
        ar_term = 0.0
        for i in range(1, nd + 1):
            if k - i >= 0:
                ar_term -= d_arr[i] * v[k - i]
        v[k] = ma_term + ar_term

    return v, e
