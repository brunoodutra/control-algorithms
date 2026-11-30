"""Excitation and noise signals.

All randomness is drawn from an explicit :class:`numpy.random.Generator`
(``np.random.default_rng(seed)``) so every experiment is reproducible.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "PRBS_TAPS",
    "prbs",
    "prbs_with_hold",
    "random_binary",
    "square_wave",
    "step_sequence",
    "white_noise",
    "colored_noise",
]

#: Feedback taps (1-based register positions) of maximal-length Fibonacci
#: LFSRs, ``x^n + x^m + 1`` style, for register lengths 2..18.
PRBS_TAPS: dict[int, tuple[int, ...]] = {
    2: (2, 1),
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
    17: (17, 14),
    18: (18, 11),
}


def _lfsr_bits(n_bits: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Return ``n_out`` bits of a maximal-length LFSR with a random non-zero seed."""
    if n_bits not in PRBS_TAPS:
        raise ValueError(f"n_bits must be in {sorted(PRBS_TAPS)}.")
    taps = PRBS_TAPS[n_bits]
    register = rng.integers(0, 2, size=n_bits)
    while not register.any():
        register = rng.integers(0, 2, size=n_bits)
    out = np.empty(n_out, dtype=int)
    for k in range(n_out):
        out[k] = register[-1]
        feedback = 0
        for tap in taps:
            feedback ^= int(register[tap - 1])
        register = np.concatenate(([feedback], register[:-1]))
    return out


def prbs(
    n_samples: int,
    rng: np.random.Generator,
    n_bits: int = 9,
    hold: int = 1,
    low: float = -1.0,
    high: float = 1.0,
) -> np.ndarray:
    """Pseudo-random binary sequence from a maximal-length shift register.

    The register (length ``n_bits``, period ``2**n_bits - 1`` bits) is seeded
    with a random non-zero state drawn from ``rng``; each bit is held for
    ``hold`` samples (clock period ``T_b = hold * Ts``).

    Parameters
    ----------
    n_samples : int
        Output length ``N``.
    rng : np.random.Generator
        Source of the initial register state.
    n_bits : int, default 9
        Register length (2..18).
    hold : int, default 1
        Samples per bit.
    low, high : float
        The two output levels.

    Returns
    -------
    u : np.ndarray, shape (N,)
        Sequence taking only the values ``low`` and ``high``.
    """
    if hold < 1:
        raise ValueError("hold must be >= 1.")
    n_out = -(-n_samples // hold)
    bits = _lfsr_bits(n_bits, n_out, rng)
    seq = np.repeat(bits, hold)[:n_samples]
    return np.where(seq == 1, high, low).astype(float)


def prbs_with_hold(
    n_samples: int,
    rng: np.random.Generator,
    low: float = 0.0,
    high: float = 1.8,
    initial_value: float = 0.0,
    n_bits: int = 9,
    hold: int = 1,
    n_initial: int = 50,
) -> np.ndarray:
    """PRBS preceded by a constant rest period (``create_prbs`` in ``identi_com_prbs.m``).

    ``identi_com_prbs.m`` calls ``create_prbs(0, 1.8, 0, 9, 1, nit, 50)``; the
    function body is not part of the source tree, so the argument meaning is
    inferred as ``(low, high, initial_value, n_bits, hold, n_samples,
    n_initial)``: ``n_initial`` samples at ``initial_value`` followed by a
    ``n_bits`` shift-register PRBS between ``low`` and ``high`` with ``hold``
    samples per bit.

    Parameters
    ----------
    n_samples : int
        Total length ``N`` (rest period included).
    rng : np.random.Generator
    low, high : float
        PRBS levels.
    initial_value : float
        Level of the rest period.
    n_bits : int
        Register length.
    hold : int
        Samples per bit.
    n_initial : int
        Length of the rest period.

    Returns
    -------
    u : np.ndarray, shape (N,)
    """
    u = np.full(n_samples, float(initial_value))
    if n_samples > n_initial:
        u[n_initial:] = prbs(n_samples - n_initial, rng, n_bits, hold, low, high)
    return u


def random_binary(
    n_samples: int,
    rng: np.random.Generator,
    high: float = 2.0,
    low: float = 0.5,
    p_low: float = 0.2,
) -> np.ndarray:
    """Independent random binary signal (``MQ_coelho.m``).

    Reproduces ``if rand > 0.2, u = 2; else u = 0.5; end`` sample by sample.

    Parameters
    ----------
    n_samples : int
        Output length ``N``.
    rng : np.random.Generator
    high, low : float
        Output levels.
    p_low : float
        Threshold: ``u = high`` when a uniform draw exceeds ``p_low``.

    Returns
    -------
    u : np.ndarray, shape (N,)
    """
    draws = rng.random(n_samples)
    return np.where(draws > p_low, high, low).astype(float)


def square_wave(
    n_samples: int,
    amplitude: float = 2.5,
    half_period: int = 60,
    n_initial: int = 50,
    initial_value: float = 0.0,
) -> np.ndarray:
    """Square wave with an initial rest period (the loop in ``identi_com_prbs.m``).

    Reproduces the MATLAB counter exactly: ``x = 1; j = 1``; for each sample
    after the rest period output ``+amplitude`` if ``x == 1`` else
    ``-amplitude``, then ``j = j + 1`` and, if ``j > half_period``, flip ``x``
    and reset ``j = 0``. Hence the first half cycle lasts ``half_period``
    samples and the following ones ``half_period + 1`` samples.

    Parameters
    ----------
    n_samples : int
        Output length ``N``.
    amplitude : float
    half_period : int
    n_initial : int
        Samples held at ``initial_value`` before the wave starts.
    initial_value : float

    Returns
    -------
    u : np.ndarray, shape (N,)
    """
    u = np.full(n_samples, float(initial_value))
    x, j = 1, 1
    for i in range(n_initial, n_samples):
        u[i] = amplitude if x == 1 else -amplitude
        j += 1
        if j > half_period:
            x = -x
            j = 0
    return u


def step_sequence(
    n_samples: int,
    steps: Sequence[tuple[int, float]],
    initial_value: float = 0.0,
) -> np.ndarray:
    """Piecewise-constant sequence.

    Parameters
    ----------
    n_samples : int
        Output length ``N``.
    steps : sequence of (start_index, value)
        From ``start_index`` (0-based) on, the signal equals ``value`` until
        the next step. Later entries override earlier ones.
    initial_value : float
        Value before the first step.

    Returns
    -------
    u : np.ndarray, shape (N,)

    Examples
    --------
    MATLAB ``u(1:300)=1; u(301:600)=2`` is
    ``step_sequence(600, [(0, 1.0), (300, 2.0)])``.
    """
    u = np.full(n_samples, float(initial_value))
    for start, value in sorted(steps, key=lambda s: s[0]):
        u[start:] = value
    return u


def white_noise(
    n_samples: int,
    rng: np.random.Generator,
    variance: float | Sequence[float] = 1.0,
    n_channels: int | None = None,
) -> np.ndarray:
    """Zero-mean Gaussian white noise.

    Parameters
    ----------
    n_samples : int
        Length ``N``.
    rng : np.random.Generator
    variance : float or sequence of float
        Variance (per channel if a sequence is given).
    n_channels : int, optional
        Number of channels. ``None`` returns a 1-D array (unless ``variance``
        is a sequence).

    Returns
    -------
    e : np.ndarray, shape (N,) or (N, n_channels)
    """
    var = np.atleast_1d(np.asarray(variance, dtype=float))
    if n_channels is None and var.size == 1 and np.ndim(variance) == 0:
        return rng.standard_normal(n_samples) * np.sqrt(var[0])
    n_ch = n_channels if n_channels is not None else var.size
    std = np.broadcast_to(np.sqrt(var), (n_ch,))
    return rng.standard_normal((n_samples, n_ch)) * std


def colored_noise(
    n_samples: int,
    rng: np.random.Generator,
    num: np.ndarray,
    den: np.ndarray,
    variance: float = 1.0,
) -> np.ndarray:
    """White noise filtered by ``H(q^-1) = num(q^-1) / den(q^-1)``.

    ``den(q^-1) v(k) = num(q^-1) e(k)`` with ``e`` white, zero initial
    conditions. Example (washout filter of ``gera_ruido.txt``,
    ``v_f(k) = e^{-w_c T_s} v_f(k-1) + v(k) - v(k-1)``)::

        colored_noise(N, rng, num=[1, -1], den=[1, -np.exp(-wc * Ts)])

    Parameters
    ----------
    n_samples : int
        Length ``N``.
    rng : np.random.Generator
    num : np.ndarray, shape (nc + 1,)
        Numerator, ascending powers of ``q^{-1}``.
    den : np.ndarray, shape (nd + 1,)
        Denominator with ``den[0] != 0``, ascending powers of ``q^{-1}``.
    variance : float
        Variance of the driving white noise ``e``.

    Returns
    -------
    v : np.ndarray, shape (N,)
    """
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    e = white_noise(n_samples, rng, variance)
    v = np.zeros(n_samples)
    for k in range(n_samples):
        acc = 0.0
        for i, ci in enumerate(num):
            if k - i >= 0:
                acc += ci * e[k - i]
        for i in range(1, len(den)):
            if k - i >= 0:
                acc -= den[i] * v[k - i]
        v[k] = acc / den[0]
    return v
