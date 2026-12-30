"""Fuzzy inference for control: Mamdani rules and interpolation of gains."""

from __future__ import annotations

import numpy as np

__all__ = ["FuzzyGainScheduler", "MamdaniController", "additive_rules", "triangular_partition"]


def _centers(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=float).ravel()
    if centers.size < 2 or np.any(np.diff(centers) <= 0.0):
        raise ValueError("centers must be increasing, and at least two.")
    return centers


def triangular_partition(x: float | np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Memberships of ``x`` in triangular sets that cross at 0.5 and add up to 1.

    The first and the last sets stay at 1 outside the range of the centers.

    Parameters
    ----------
    x : float or np.ndarray, shape (m,)
    centers : np.ndarray, shape (n,)
        Points where each set is equal to 1, in increasing order.

    Returns
    -------
    np.ndarray, shape (n,) or (m, n)
    """
    centers = _centers(centers)
    return np.stack([np.interp(x, centers, row) for row in np.eye(centers.size)], axis=-1)


def additive_rules(n: int) -> np.ndarray:
    """Table of ``n`` by ``n`` rules, ``n`` odd: index of the output set ``i + j - (n - 1) / 2``, saturated.

    With the sets ordered from negative to positive, the output grows with both inputs.
    """
    if n < 3 or n % 2 == 0:
        raise ValueError("n must be odd and at least 3.")
    i, j = np.mgrid[0:n, 0:n]
    return np.clip(i + j - (n - 1) // 2, 0, n - 1)


class MamdaniController:
    """Two inputs and one output, triangular sets and a complete table of rules.

    Parameters
    ----------
    x1_centers, x2_centers : np.ndarray, shapes (n1,) and (n2,)
        Centers of the input sets. Inputs outside the range are saturated.
    u_centers : np.ndarray, shape (n3,)
        Centers of the output sets.
    rules : np.ndarray of int, shape (n1, n2)
        Index of the output set of each rule.
    method : {"centroid", "singleton"}
        ``"centroid"``: minimum for AND, output sets scaled by the rule, joined by
        their maximum, and centre of area. ``"singleton"``: product for AND and mean of
        the centers weighted by the rules, which is an interpolation of the table.
    points : int
        Points of the output axis for the centre of area.
    """

    def __init__(
        self,
        x1_centers: np.ndarray,
        x2_centers: np.ndarray,
        u_centers: np.ndarray,
        rules: np.ndarray,
        method: str = "centroid",
        points: int = 1001,
    ) -> None:
        self.x1_centers, self.x2_centers, self.u_centers = _centers(x1_centers), _centers(x2_centers), _centers(u_centers)
        self.rules = np.asarray(rules, dtype=int)
        if self.rules.shape != (self.x1_centers.size, self.x2_centers.size):
            raise ValueError("rules must have one line per set of x1 and one column per set of x2.")
        if self.rules.min() < 0 or self.rules.max() >= self.u_centers.size:
            raise ValueError("a rule points to an output set that does not exist.")
        if method not in ("centroid", "singleton"):
            raise ValueError("method must be 'centroid' or 'singleton'.")
        self.method = method
        # The end sets are completed outside the range, so that the output can reach the end centers.
        first, last = 2 * self.u_centers[0] - self.u_centers[1], 2 * self.u_centers[-1] - self.u_centers[-2]
        axis = np.concatenate([[first], self.u_centers, [last]])
        self._u = np.linspace(first, last, points)
        self._sets = np.stack([np.interp(self._u, axis, row) for row in np.eye(axis.size)[1:-1]])

    def firing(self, x1: float, x2: float) -> np.ndarray:
        """Strength of each rule, shape (n1, n2)."""
        mu1, mu2 = triangular_partition(float(x1), self.x1_centers), triangular_partition(float(x2), self.x2_centers)
        return np.minimum.outer(mu1, mu2) if self.method == "centroid" else np.outer(mu1, mu2)

    def __call__(self, x1: float, x2: float) -> float:
        strength = self.firing(x1, x2)
        if self.method == "singleton":
            return float(np.sum(strength * self.u_centers[self.rules]))         # the strengths add up to 1
        level = np.zeros(self.u_centers.size)
        np.maximum.at(level, self.rules.ravel(), strength.ravel())
        area = np.max(level[:, None] * self._sets, axis=0)
        return float(np.sum(area * self._u) / np.sum(area))


class FuzzyGainScheduler:
    """Gains of a controller interpolated between designs made at some operating points.

    With triangular sets, the weighted mean is a linear interpolation between neighbours.

    Parameters
    ----------
    centers : np.ndarray, shape (n,)
        Values of the scheduling variable where the designs were made.
    gains : np.ndarray, shape (n, m)
        One line of gains for each design.
    """

    def __init__(self, centers: np.ndarray, gains: np.ndarray) -> None:
        self.centers, self.gains = _centers(centers), np.atleast_2d(np.asarray(gains, dtype=float))
        if self.gains.shape[0] != self.centers.size:
            raise ValueError("gains must have one line per center.")

    def __call__(self, z: float) -> np.ndarray:
        """Gains for the operating point ``z``, shape (m,)."""
        return triangular_partition(float(z), self.centers) @ self.gains
