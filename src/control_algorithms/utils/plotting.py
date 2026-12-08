"""Consistent Matplotlib figures for the notebooks.

Every function builds and returns a :class:`matplotlib.figure.Figure`; none
calls ``plt.show()``.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

__all__ = [
    "apply_style",
    "plot_output_comparison",
    "plot_input",
    "plot_residuals",
    "autocorrelation",
    "plot_parameter_trajectories",
    "plot_singular_values",
    "plot_pole_zero",
    "plot_tracking",
]

_STYLE: dict[str, object] = {
    "figure.figsize": (9.0, 4.0),
    "figure.dpi": 100,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "font.size": 10,
}


def apply_style() -> None:
    """Apply the shared rcParams (grid, no top/right spines, compact legends)."""
    plt.rcParams.update(_STYLE)


def _time_axis(n: int, ts: float | None) -> tuple[np.ndarray, str]:
    if ts is None:
        return np.arange(n), "Sample k"
    return np.arange(n) * ts, "Time [s]"


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x.reshape(-1, 1) if x.ndim == 1 else x


def plot_output_comparison(
    y: np.ndarray,
    y_hat: np.ndarray | Sequence[np.ndarray],
    ts: float | None = None,
    labels: Sequence[str] | None = None,
    u: np.ndarray | None = None,
    reference: np.ndarray | None = None,
    title: str = "Measured vs. estimated output",
) -> Figure:
    """Plot measured output against one or more model outputs.

    Parameters
    ----------
    y : np.ndarray, shape (N,) or (N, ny)
        Measured output.
    y_hat : np.ndarray, shape like ``y``, or sequence of them
        Estimated/simulated outputs.
    ts : float, optional
        Sampling period (time axis in seconds when given).
    labels : sequence of str, optional
        Legend labels for the estimates.
    u : np.ndarray, shape (N,) or (N, nu), optional
        If given, a second panel shows the input.
    reference : np.ndarray, shape like ``y``, optional
        Reference trajectory (dashed).
    title : str

    Returns
    -------
    Figure
    """
    apply_style()
    y2 = _as_2d(y)
    estimates = [y_hat] if isinstance(y_hat, np.ndarray) else list(y_hat)
    estimates = [_as_2d(e) for e in estimates]
    labels = list(labels) if labels is not None else [f"estimate {i + 1}" for i in range(len(estimates))]
    ny = y2.shape[1]
    n_rows = ny + (1 if u is not None else 0)
    fig, axes = plt.subplots(n_rows, 1, sharex=True, figsize=(9.0, 2.6 * n_rows), squeeze=False)
    t, xlabel = _time_axis(y2.shape[0], ts)
    for i in range(ny):
        ax = axes[i, 0]
        ax.plot(t, y2[:, i], color="k", label="measured")
        for est, lab in zip(estimates, labels):
            ax.plot(t[: est.shape[0]], est[:, i], "--", label=lab)
        if reference is not None:
            ax.plot(t, _as_2d(reference)[:, i], ":", color="gray", label="reference")
        ax.set_ylabel(f"y{i + 1}" if ny > 1 else "y")
        ax.legend(loc="best")
    if u is not None:
        u2 = _as_2d(u)
        ax = axes[-1, 0]
        for j in range(u2.shape[1]):
            ax.step(t[: u2.shape[0]], u2[:, j], where="post", label=f"u{j + 1}" if u2.shape[1] > 1 else "u")
        ax.set_ylabel("u")
        ax.legend(loc="best")
    axes[-1, 0].set_xlabel(xlabel)
    axes[0, 0].set_title(title)
    fig.tight_layout()
    return fig


def plot_input(u: np.ndarray, ts: float | None = None, title: str = "Input / control effort") -> Figure:
    """Staircase plot of input or control effort.

    Parameters
    ----------
    u : np.ndarray, shape (N,) or (N, nu)
    ts : float, optional
    title : str

    Returns
    -------
    Figure
    """
    apply_style()
    u2 = _as_2d(u)
    fig, ax = plt.subplots(figsize=(9.0, 2.8))
    t, xlabel = _time_axis(u2.shape[0], ts)
    for j in range(u2.shape[1]):
        ax.step(t, u2[:, j], where="post", label=f"u{j + 1}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("u")
    ax.set_title(title)
    if u2.shape[1] > 1:
        ax.legend(loc="best")
    fig.tight_layout()
    return fig


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Normalized sample autocorrelation ``r(tau) / r(0)``, ``tau = 0..max_lag``.

    Parameters
    ----------
    x : np.ndarray, shape (N,)
    max_lag : int

    Returns
    -------
    r : np.ndarray, shape (max_lag + 1,)
    """
    x = np.asarray(x, dtype=float).ravel()
    x = x - x.mean()
    n = x.size
    r0 = float(x @ x)
    if r0 == 0.0:
        return np.zeros(max_lag + 1)
    return np.array([float(x[: n - k] @ x[k:]) / r0 for k in range(max_lag + 1)])


def plot_residuals(
    residuals: np.ndarray,
    ts: float | None = None,
    max_lag: int = 25,
    title: str = "Residuals",
) -> Figure:
    """Residual time series and autocorrelation with 95 % bounds ``+-1.96/sqrt(N)``.

    Parameters
    ----------
    residuals : np.ndarray, shape (N,)
    ts : float, optional
    max_lag : int
    title : str

    Returns
    -------
    Figure
    """
    apply_style()
    e = np.asarray(residuals, dtype=float).ravel()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.2))
    t, xlabel = _time_axis(e.size, ts)
    ax1.plot(t, e, color="C3")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("e(k)")
    ax1.set_title(title)
    r = autocorrelation(e, max_lag)
    lags = np.arange(max_lag + 1)
    ax2.vlines(lags, 0, r, color="C0")
    ax2.plot(lags, r, "o", color="C0", markersize=3)
    bound = 1.96 / np.sqrt(e.size)
    ax2.axhline(bound, ls="--", color="gray")
    ax2.axhline(-bound, ls="--", color="gray")
    ax2.set_xlabel("Lag")
    ax2.set_ylabel("Normalized autocorrelation")
    ax2.set_title("Residual whiteness (95 % bounds)")
    fig.tight_layout()
    return fig


def plot_parameter_trajectories(
    theta: np.ndarray,
    ts: float | None = None,
    names: Sequence[str] | None = None,
    true_values: np.ndarray | None = None,
    title: str = "Parameter estimates",
) -> Figure:
    """Plot recursive parameter estimates over time.

    Parameters
    ----------
    theta : np.ndarray, shape (N, p)
    ts : float, optional
    names : sequence of str, optional
        Parameter labels (LaTeX allowed).
    true_values : np.ndarray, shape (p,), optional
        Drawn as dotted horizontal lines.
    title : str

    Returns
    -------
    Figure
    """
    apply_style()
    th = _as_2d(theta)
    names = list(names) if names is not None else [f"theta{i + 1}" for i in range(th.shape[1])]
    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    t, xlabel = _time_axis(th.shape[0], ts)
    for i in range(th.shape[1]):
        (line,) = ax.plot(t, th[:, i], label=names[i])
        if true_values is not None:
            ax.axhline(float(np.ravel(true_values)[i]), ls=":", color=line.get_color())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("value")
    ax.set_title(title)
    ax.legend(loc="best", ncol=min(4, th.shape[1]))
    fig.tight_layout()
    return fig


def plot_singular_values(
    singular_values: np.ndarray,
    order: int | None = None,
    log_scale: bool = True,
    title: str = "Singular values",
) -> Figure:
    """Bar plot of singular values (subspace order selection).

    Parameters
    ----------
    singular_values : np.ndarray, shape (r,)
    order : int, optional
        Selected order; bars beyond it are drawn in gray.
    log_scale : bool
    title : str

    Returns
    -------
    Figure
    """
    apply_style()
    s = np.asarray(singular_values, dtype=float).ravel()
    idx = np.arange(1, s.size + 1)
    colors = ["C0" if (order is None or i <= order) else "0.7" for i in idx]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.bar(idx, s, color=colors)
    if log_scale and np.all(s > 0):
        ax.set_yscale("log")
    ax.set_xlabel("Index i")
    ax.set_ylabel(r"$\sigma_i$")
    ax.set_title(title)
    ax.set_xticks(idx)
    fig.tight_layout()
    return fig


def plot_pole_zero(
    poles: np.ndarray | Sequence[np.ndarray],
    zeros: np.ndarray | Sequence[np.ndarray] | None = None,
    labels: Sequence[str] | None = None,
    discrete: bool = True,
    title: str = "Pole-zero map",
) -> Figure:
    """Pole-zero map (``x`` poles, ``o`` zeros) with the unit circle when discrete.

    Parameters
    ----------
    poles : np.ndarray, shape (n,), or sequence of them (one per model)
    zeros : np.ndarray, shape (m,), or sequence of them, optional
    labels : sequence of str, optional
        One label per model.
    discrete : bool
        Draw the unit circle.
    title : str

    Returns
    -------
    Figure
    """
    apply_style()
    pole_sets = [np.atleast_1d(poles)] if isinstance(poles, np.ndarray) else [np.atleast_1d(p) for p in poles]
    if zeros is None:
        zero_sets: list[np.ndarray] = [np.array([]) for _ in pole_sets]
    elif isinstance(zeros, np.ndarray):
        zero_sets = [np.atleast_1d(zeros)]
    else:
        zero_sets = [np.atleast_1d(z) for z in zeros]
    labels = list(labels) if labels is not None else [f"model {i + 1}" for i in range(len(pole_sets))]
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    if discrete:
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), color="gray", lw=0.8)
    for i, (p, z) in enumerate(zip(pole_sets, zero_sets)):
        color = f"C{i}"
        ax.plot(np.real(p), np.imag(p), "x", color=color, markersize=9, mew=2, label=f"{labels[i]} poles")
        if z.size:
            ax.plot(np.real(z), np.imag(z), "o", mfc="none", color=color, markersize=8, label=f"{labels[i]} zeros")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def plot_tracking(
    reference: np.ndarray,
    outputs: dict[str, np.ndarray],
    controls: dict[str, np.ndarray],
    ts: float | None = None,
    disturbance: np.ndarray | None = None,
    title: str = "Reference tracking and control effort",
) -> Figure:
    """Closed-loop output against the reference (top) and control effort (bottom).

    Parameters
    ----------
    reference : np.ndarray, shape (N,)
        Reference trajectory ``r(k)`` (dashed black).
    outputs : dict of str to np.ndarray, shape (N,)
        Output ``y(k)`` of each controller/scenario, keyed by legend label.
    controls : dict of str to np.ndarray, shape (N,)
        Control signal ``u(k)`` of each controller/scenario (staircase).
    ts : float, optional
        Sampling period (time axis in seconds when given).
    disturbance : np.ndarray, shape (N,), optional
        Load disturbance, drawn dotted in the control panel.
    title : str

    Returns
    -------
    Figure
    """
    apply_style()
    r = np.asarray(reference, dtype=float).ravel()
    t, xlabel = _time_axis(r.size, ts)
    fig, (ax_y, ax_u) = plt.subplots(2, 1, sharex=True, figsize=(9.0, 5.2),
                                     gridspec_kw={"height_ratios": [3, 2]})
    ax_y.step(t, r, where="post", color="k", ls="--", lw=1.0, label="reference r")
    for i, (label, y) in enumerate(outputs.items()):
        y = np.asarray(y, dtype=float).ravel()
        ax_y.plot(t[: y.size], y, color=f"C{i}", label=label)
    ax_y.set_ylabel("y")
    ax_y.set_title(title)
    ax_y.legend(loc="best", fontsize=9)
    for i, (label, u) in enumerate(controls.items()):
        u = np.asarray(u, dtype=float).ravel()
        ax_u.step(t[: u.size], u, where="post", color=f"C{i}", label=label)
    if disturbance is not None:
        ax_u.step(t, np.asarray(disturbance, dtype=float).ravel(), where="post", color="gray",
                  ls=":", label="load disturbance d")
    ax_u.set_ylabel("u")
    ax_u.set_xlabel(xlabel)
    if len(controls) > 1 or disturbance is not None:
        ax_u.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig
