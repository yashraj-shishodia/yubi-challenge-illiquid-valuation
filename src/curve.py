"""Nelson-Siegel-Svensson (NSS) sovereign zero-coupon yield curve fitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple, Union
import numpy as np
from scipy.optimize import minimize

from src.schemas import YieldCurvePoint


@dataclass(frozen=True)
class NSSParameters:
    """Immutable parameters of a Nelson-Siegel-Svensson yield curve."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float


def _loading_1(t: np.ndarray, tau: float) -> np.ndarray:
    """Compute (1 - exp(-t/tau)) / (t/tau) with smooth small-t Taylor fallback."""
    x = np.maximum(t, 0.0) / max(tau, 1e-6)
    out = np.empty_like(x, dtype=np.float64)
    small = x < 1e-5
    xs = x[small]
    out[small] = 1.0 - 0.5 * xs + (xs * xs) / 6.0
    xl = x[~small]
    out[~small] = (1.0 - np.exp(-xl)) / xl
    return out


def _loading_2(t: np.ndarray, tau: float) -> np.ndarray:
    """Compute ((1 - exp(-t/tau)) / (t/tau)) - exp(-t/tau)."""
    x = np.maximum(t, 0.0) / max(tau, 1e-6)
    return _loading_1(t, tau) - np.exp(-x)


def _design_matrix(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    """Construct N x 4 NSS factor loading matrix for given decay parameters."""
    ones = np.ones_like(t, dtype=np.float64)
    l1 = _loading_1(t, tau1)
    l2 = _loading_2(t, tau1)
    l3 = _loading_2(t, tau2)
    return np.column_stack([ones, l1, l2, l3])


class NelsonSiegelSvenssonCurve:
    """Stable NSS sovereign zero-coupon yield curve fitter and interpolator."""

    def __init__(self, params: NSSParameters) -> None:
        self.params = params

    @classmethod
    def fit(cls, points: Sequence[YieldCurvePoint]) -> "NelsonSiegelSvenssonCurve":
        """Fit NSS parameters to observed sovereign curve points via grid + L-BFGS-B."""
        if len(points) < 3:
            raise ValueError("At least 3 yield curve points are required to fit NSS curve")

        tenors = np.array([p.tenor_years for p in points], dtype=np.float64)
        rates = np.array([p.zero_rate for p in points], dtype=np.float64)

        best_loss = float("inf")
        best_theta = np.array([float(np.mean(rates)), 0.0, 0.0, 0.0, 2.0, 8.0], dtype=np.float64)

        # Coarse 2D grid over (tau1, tau2) with closed-form ridge OLS for betas.
        # This guarantees reliable starting points on normal, flat, and inverted curves.
        reg = np.diag([0.0, 1e-6, 1e-5, 1e-5])
        tau1_grid = (0.5, 1.5, 3.0, 6.0)
        tau2_grid = (1.2, 3.5, 8.0, 15.0)
        candidates = []

        for tau1 in tau1_grid:
            for tau2 in tau2_grid:
                if abs(tau1 - tau2) < 0.2:
                    continue
                x_mat = _design_matrix(tenors, tau1, tau2)
                betas = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ rates)
                betas = np.clip(
                    betas,
                    np.array([0.005, -0.15, -0.20, -0.20]),
                    np.array([0.25, 0.15, 0.20, 0.20]),
                )
                pred = x_mat @ betas
                loss = float(np.mean((pred - rates) ** 2))
                candidates.append((loss, np.array([betas[0], betas[1], betas[2], betas[3], tau1, tau2])))

        candidates.sort(key=lambda item: item[0])
        top_starts = [item[1] for item in candidates[:3]]

        bounds = [
            (0.005, 0.25),   # beta0: long-run rate
            (-0.15, 0.15),   # beta1: slope
            (-0.20, 0.20),   # beta2: medium-term curvature
            (-0.20, 0.20),   # beta3: second hump
            (0.15, 15.0),    # tau1
            (0.25, 30.0),    # tau2
        ]

        def objective(theta: np.ndarray) -> float:
            b0, b1, b2, b3, t1, t2 = theta
            x_mat = _design_matrix(tenors, float(t1), float(t2))
            pred = x_mat @ np.array([b0, b1, b2, b3], dtype=np.float64)
            mse = float(np.mean((pred - rates) ** 2))
            # Mild regularization prevents parameter collinearity on flat curves
            penalty = 1e-8 * float(b2 * b2 + b3 * b3)
            return mse + penalty

        for start in top_starts:
            res = minimize(
                objective,
                x0=start,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 400, "ftol": 1e-13},
            )
            if float(res.fun) < best_loss:
                best_loss = float(res.fun)
                best_theta = res.x.copy()

        params = NSSParameters(
            beta0=float(best_theta[0]),
            beta1=float(best_theta[1]),
            beta2=float(best_theta[2]),
            beta3=float(best_theta[3]),
            tau1=float(best_theta[4]),
            tau2=float(best_theta[5]),
        )
        return cls(params)

    def zero_rate(self, tenor_years: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Evaluate fitted sovereign zero-coupon rate at scalar or array tenor(s)."""
        scalar = np.ndim(tenor_years) == 0
        t_arr = np.atleast_1d(np.asarray(tenor_years, dtype=np.float64))
        t_arr = np.maximum(t_arr, 1e-6)
        p = self.params
        x_mat = _design_matrix(t_arr, p.tau1, p.tau2)
        betas = np.array([p.beta0, p.beta1, p.beta2, p.beta3], dtype=np.float64)
        rates = x_mat @ betas
        if scalar:
            return float(rates[0])
        return rates

    def discount_factor(self, tenor_years: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Compute sovereign zero-coupon discount factor exp(-r(t) * t)."""
        r = self.zero_rate(tenor_years)
        if np.ndim(tenor_years) == 0:
            return float(np.exp(-float(r) * max(float(tenor_years), 0.0)))
        t_arr = np.maximum(np.asarray(tenor_years, dtype=np.float64), 0.0)
        return np.exp(-np.asarray(r, dtype=np.float64) * t_arr)

    def shock(self, parallel_shift_bps: float) -> "NelsonSiegelSvenssonCurve":
        """Return a new curve shifted in parallel by parallel_shift_bps."""
        p = self.params
        shifted = NSSParameters(
            beta0=p.beta0 + parallel_shift_bps / 10000.0,
            beta1=p.beta1,
            beta2=p.beta2,
            beta3=p.beta3,
            tau1=p.tau1,
            tau2=p.tau2,
        )
        return NelsonSiegelSvenssonCurve(shifted)


def default_indian_gsec_curve(
    regime_shift_bps: float = 0.0,
    shape: str = "normal",
) -> NelsonSiegelSvenssonCurve:
    """Build a realistic Indian G-Sec sovereign zero curve (normal, flat, or inverted)."""
    tenors = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
    if shape == "normal":
        base_rates = (0.0645, 0.0655, 0.0668, 0.0678, 0.0686, 0.0698, 0.0706, 0.0715, 0.0724, 0.0729, 0.0732)
    elif shape == "flat":
        base_rates = tuple(0.0700 for _ in tenors)
    elif shape == "inverted":
        base_rates = (0.0785, 0.0772, 0.0755, 0.0735, 0.0720, 0.0702, 0.0692, 0.0684, 0.0678, 0.0675, 0.0672)
    else:
        raise ValueError(f"Unsupported curve shape: {shape}")

    shift = regime_shift_bps / 10000.0
    points = [YieldCurvePoint(tenor_years=t, zero_rate=r + shift) for t, r in zip(tenors, base_rates)]
    return NelsonSiegelSvenssonCurve.fit(points)
