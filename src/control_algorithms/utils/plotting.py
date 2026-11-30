"""Consistent Matplotlib styling and diagnostic figures for control and identification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
)


def apply_plot_style() -> None:
    """Configure crisp, publication-style Matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 115,
            "savefig.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.6,
        }
    )


def plot_io_comparison(
    t: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray | Mapping[str, np.ndarray],
    u: np.ndarray | None = None,
    *,
    true_label: str = "True plant",
    pred_label: str = "Model estimate",
    y_label: str = "Output",
    u_label: str = "Input",
    title: str = "Input-Output Model Validation",
) -> tuple[plt.Figure, np.ndarray]:
    """Plot true vs. predicted outputs (SISO or MIMO) and optional input channels.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Time vector in seconds.
    y_true : np.ndarray, shape (N,) or (N, n_y)
        Measured/true output trajectory.
    y_pred : np.ndarray | Mapping[str, np.ndarray]
        Single predicted array or mapping ``{label: array}`` of multiple predictions.
    u : np.ndarray | None, default=None
        Optional input array of shape ``(N,)`` or ``(N, n_u)``.
    true_label, pred_label, y_label, u_label, title : str
        Axis and legend labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    axes : np.ndarray
        1D array of subplot axes.
    """
    apply_plot_style()
    yt = np.asarray(y_true, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
    n_y = yt.shape[1]

    preds: dict[str, np.ndarray] = {}
    if isinstance(y_pred, Mapping):
        for name, arr in y_pred.items():
            a = np.asarray(arr, dtype=np.float64)
            preds[name] = a[:, None] if a.ndim == 1 else a
    else:
        a = np.asarray(y_pred, dtype=np.float64)
        preds[pred_label] = a[:, None] if a.ndim == 1 else a

    has_u = u is not None
    u_mat = None
    if has_u:
        u_arr = np.asarray(u, dtype=np.float64)
        u_mat = u_arr[:, None] if u_arr.ndim == 1 else u_arr

    n_rows = n_y + (1 if has_u else 0)
    fig, axes_raw = plt.subplots(n_rows, 1, figsize=(9.0, 2.5 * n_rows), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes_raw)

    linestyles = ["--", "-.", ":"]
    for ch in range(n_y):
        ax = axes[ch]
        ax.plot(t, yt[:, ch], color="#222222", linewidth=1.6, alpha=0.85, label=true_label)
        for idx, (label, p_arr) in enumerate(preds.items()):
            color = PALETTE[idx % len(PALETTE)]
            ls = linestyles[idx % len(linestyles)]
            ax.plot(t, p_arr[:, ch], color=color, linestyle=ls, linewidth=1.7, label=label)
        ch_suffix = f" $y_{{{ch + 1}}}(k)$" if n_y > 1 else ""
        ax.set_ylabel(f"{y_label}{ch_suffix}")
        if ch == 0:
            ax.set_title(title)
        ax.legend(loc="best")

    if has_u and u_mat is not None:
        ax_u = axes[-1]
        for j in range(u_mat.shape[1]):
            lbl = f"$u_{{{j + 1}}}(k)$" if u_mat.shape[1] > 1 else "$u(k)$"
            ax_u.step(t, u_mat[:, j], where="post", color=PALETTE[(j + 2) % len(PALETTE)], linewidth=1.4, label=lbl)
        ax_u.set_ylabel(u_label)
        ax_u.legend(loc="best")

    axes[-1].set_xlabel("Time (s)")
    return fig, axes


def plot_parameter_convergence(
    t: np.ndarray,
    theta_history: np.ndarray,
    param_names: Sequence[str] | None = None,
    theta_true: Sequence[float] | np.ndarray | None = None,
    trace_p: np.ndarray | None = None,
    *,
    title: str = "Recursive Parameter Convergence",
) -> tuple[plt.Figure, np.ndarray]:
    """Plot parameter trajectories ``theta_hat(k)`` and optional covariance trace ``tr(P_k)``.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Time vector in seconds.
    theta_history : np.ndarray, shape (N, d)
        Estimated parameter vector at each step.
    param_names : Sequence[str] | None, default=None
        LaTeX/text names for each of the ``d`` parameters.
    theta_true : Sequence[float] | np.ndarray | None, default=None
        Optional ground-truth parameter vector of shape ``(d,)`` or trajectory ``(N, d)``.
    trace_p : np.ndarray | None, default=None
        Optional covariance matrix trace ``tr(P_k)`` of shape ``(N,)``.
    title : str
        Plot title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    axes : np.ndarray
        1D array of subplot axes.
    """
    apply_plot_style()
    th = np.asarray(theta_history, dtype=np.float64)
    n_params = th.shape[1]
    names = [f"$\\hat{{\\theta}}_{{{i + 1}}}$" for i in range(n_params)] if param_names is None else list(param_names)

    n_rows = 2 if trace_p is not None else 1
    fig, axes_raw = plt.subplots(n_rows, 1, figsize=(9.0, 2.8 * n_rows), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes_raw)

    ax0 = axes[0]
    for i in range(n_params):
        color = PALETTE[i % len(PALETTE)]
        ax0.plot(t, th[:, i], color=color, label=names[i])
        if theta_true is not None:
            tt = np.asarray(theta_true, dtype=np.float64)
            if tt.ndim == 1:
                ax0.axhline(tt[i], color=color, linestyle=":", linewidth=1.2, alpha=0.8)
            else:
                ax0.plot(t, tt[:, i], color=color, linestyle=":", linewidth=1.3, alpha=0.85)
    ax0.set_ylabel("Parameter value")
    ax0.set_title(title)
    ax0.legend(loc="best", ncol=min(4, n_params))

    if trace_p is not None:
        ax1 = axes[1]
        ax1.semilogy(t, np.maximum(np.asarray(trace_p, dtype=np.float64), 1e-16), color="#222222")
        ax1.set_ylabel("$\\mathrm{tr}(P_k)$")

    axes[-1].set_xlabel("Time (s)")
    return fig, axes


def plot_residuals(
    t: np.ndarray,
    residuals: np.ndarray,
    max_lag: int = 30,
    confidence: float = 0.99,
    *,
    title: str = "Residual Whiteness and Error Diagnostics",
) -> tuple[plt.Figure, np.ndarray]:
    """Plot time-domain prediction residuals and normalized sample autocorrelation (ACF).

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Time vector in seconds.
    residuals : np.ndarray, shape (N,)
        Prediction error sequence ``e(k) = y(k) - y_hat(k)``.
    max_lag : int, default=30
        Maximum non-negative lag displayed in the autocorrelation plot.
    confidence : float, default=0.99
        Confidence level for asymptotic white-noise bounds.
    title : str
        Figure suptitle.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    axes : np.ndarray
        Array of 2 subplot axes ``[ax_time, ax_acf]``.
    """
    apply_plot_style()
    res = np.asarray(residuals, dtype=np.float64).ravel()
    centered = res - np.mean(res)
    n = centered.size
    denom = float(np.dot(centered, centered))
    lags = np.arange(0, min(max_lag, n - 1) + 1)
    acf = np.array(
        [1.0 if lag == 0 else (float(np.dot(centered[:-lag], centered[lag:])) / max(denom, 1e-15)) for lag in lags]
    )
    z_val = float(norm.ppf(0.5 * (1.0 + confidence)))
    bound = z_val / np.sqrt(max(n, 1))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), constrained_layout=True)
    axes[0].plot(t, res, color=PALETTE[0], linewidth=1.2)
    axes[0].axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Residual $e(k)$")
    axes[0].set_title("Prediction Error")

    markerline, stemlines, baseline = axes[1].stem(lags, acf)
    plt.setp(markerline, markersize=4, color=PALETTE[1])
    plt.setp(stemlines, linewidth=1.2, color=PALETTE[1])
    plt.setp(baseline, linewidth=0.8, color="#222222")
    axes[1].axhline(bound, color="#555555", linestyle="--", linewidth=1.0, label=f"{int(confidence * 100)}% bound")
    axes[1].axhline(-bound, color="#555555", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("Lag $\\tau$ (samples)")
    axes[1].set_ylabel("Normalized ACF")
    axes[1].set_title("Residual Autocorrelation")
    axes[1].legend(loc="upper right")
    fig.suptitle(title, fontsize=11)
    return fig, axes


def plot_poles_zeros(
    poles: np.ndarray,
    zeros: np.ndarray | None = None,
    *,
    poles_est: np.ndarray | None = None,
    zeros_est: np.ndarray | None = None,
    unit_circle: bool = True,
    title: str = "Pole-Zero Map",
) -> tuple[plt.Figure, plt.Axes]:
    """Plot true and optional estimated poles/zeros in the complex z-plane or s-plane.

    Parameters
    ----------
    poles : np.ndarray
        Complex pole locations.
    zeros : np.ndarray | None, default=None
        Complex zero locations.
    poles_est, zeros_est : np.ndarray | None, default=None
        Optional estimated pole/zero locations for visual comparison.
    unit_circle : bool, default=True
        Draw the discrete-time stability boundary ``|z| = 1``.
    title : str, default="Pole-Zero Map"
        Subplot title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    ax : matplotlib.axes.Axes
        Complex-plane axes.
    """
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(5.0, 4.6), constrained_layout=True)
    if unit_circle:
        theta = np.linspace(0.0, 2.0 * np.pi, 300)
        ax.plot(np.cos(theta), np.sin(theta), color="#666666", linestyle="--", linewidth=1.1, label="$|z| = 1$")
    ax.axhline(0.0, color="#888888", linewidth=0.8)
    ax.axvline(0.0, color="#888888", linewidth=0.8)

    p = np.asarray(poles, dtype=np.complex128)
    ax.scatter(p.real, p.imag, marker="x", s=70, linewidths=2.0, color="#222222", label="True poles")
    if zeros is not None and np.size(zeros) > 0:
        z = np.asarray(zeros, dtype=np.complex128)
        ax.scatter(z.real, z.imag, marker="o", s=65, facecolors="none", edgecolors="#222222", linewidths=1.8, label="True zeros")

    if poles_est is not None and np.size(poles_est) > 0:
        pe = np.asarray(poles_est, dtype=np.complex128)
        ax.scatter(pe.real, pe.imag, marker="+", s=80, linewidths=2.0, color=PALETTE[1], label="Estimated poles")
    if zeros_est is not None and np.size(zeros_est) > 0:
        ze = np.asarray(zeros_est, dtype=np.complex128)
        ax.scatter(ze.real, ze.imag, marker="s", s=55, facecolors="none", edgecolors=PALETTE[1], linewidths=1.6, label="Estimated zeros")

    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best")
    return fig, ax
