"""Continuous dynamical systems (ODE solver, Monte Carlo uncertainty bands, phase portraits, bifurcations)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import root

ODERhsFn = Callable[[float, NDArray[np.float64], Mapping[str, float]], Sequence[float] | NDArray[np.float64]]
ODEMethod = Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"]


@dataclass
class ODEResult:
    """Structured output of a single continuous ODE integration."""

    t: NDArray[np.float64]
    y: NDArray[np.float64]  # shape (n_states, n_points)
    state_names: list[str]
    method: str
    params: dict[str, float]
    success: bool
    message: str
    nfev: int

    def to_dataframe(self) -> pd.DataFrame:
        """Convert solution trajectories into a tidy pandas DataFrame."""
        data: dict[str, object] = {"t": self.t}
        for i, name in enumerate(self.state_names):
            data[name] = self.y[i]
        return pd.DataFrame(data)


@dataclass
class ODEEnsembleResult:
    """Monte Carlo parameter-uncertainty ensemble trajectories with 50% and 95% confidence bands."""

    t: NDArray[np.float64]
    mean: NDArray[np.float64]      # (n_states, n_points)
    median: NDArray[np.float64]
    lower_95: NDArray[np.float64]
    upper_95: NDArray[np.float64]
    lower_50: NDArray[np.float64]
    upper_50: NDArray[np.float64]
    trajectories: NDArray[np.float64]  # (n_success, n_states, n_points)
    state_names: list[str]
    param_samples: pd.DataFrame
    n_requested: int
    n_succeeded: int

    def to_dataframe(self, state_index: int = 0) -> pd.DataFrame:
        """Export summary statistics for a single state variable."""
        return pd.DataFrame(
            {
                "t": self.t,
                "mean": self.mean[state_index],
                "median": self.median[state_index],
                "lower_95": self.lower_95[state_index],
                "upper_95": self.upper_95[state_index],
                "lower_50": self.lower_50[state_index],
                "upper_50": self.upper_50[state_index],
            }
        )


@dataclass
class EquilibriumPoint:
    """Fixed point of a 2D autonomous dynamical system with Jacobian stability classification."""

    coords: NDArray[np.float64]
    eigenvalues: NDArray[np.complex128]
    stability: str


@dataclass
class PhasePortraitResult:
    """2D vector field, integrated trajectories, and classified equilibria."""

    X: NDArray[np.float64]
    Y: NDArray[np.float64]
    U: NDArray[np.float64]
    V: NDArray[np.float64]
    speed: NDArray[np.float64]
    trajectories: list[NDArray[np.float64]]  # list of (2, n_pts)
    equilibria: list[EquilibriumPoint]
    state_names: tuple[str, str]
    params: dict[str, float] = field(default_factory=dict)


@dataclass
class BifurcationResult:
    """1D control-parameter bifurcation scan capturing steady states & oscillation extrema."""

    param_name: str
    param_values: NDArray[np.float64]
    scatter_params: NDArray[np.float64]
    scatter_extrema: NDArray[np.float64]
    mean_values: NDArray[np.float64]
    amplitude_values: NDArray[np.float64]
    state_name: str


def _classify_2d_eigenvalues(eigvals: NDArray[np.complex128], tol: float = 1e-6) -> str:
    """Classify a 2D equilibrium from the eigenvalues of its Jacobian matrix."""
    re = np.real(eigvals)
    im = np.imag(eigvals)
    has_imag = bool(np.any(np.abs(im) > tol))
    if np.all(re < -tol):
        return "stable_focus" if has_imag else "stable_node"
    if np.all(re > tol):
        return "unstable_focus" if has_imag else "unstable_node"
    if re[0] * re[1] < -tol**2:
        return "saddle"
    if has_imag and np.all(np.abs(re) <= tol):
        return "center"
    return "degenerate"


def _numerical_jacobian_2d(
    rhs_2d: ODERhsFn,
    pt: NDArray[np.float64],
    params: Mapping[str, float],
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Central-difference 2x2 Jacobian of an autonomous 2D ODE system."""
    jac = np.zeros((2, 2), dtype=float)
    for j in range(2):
        step = np.zeros(2, dtype=float)
        step[j] = eps
        f_plus = np.asarray(rhs_2d(0.0, pt + step, params), dtype=float)
        f_minus = np.asarray(rhs_2d(0.0, pt - step, params), dtype=float)
        jac[:, j] = (f_plus - f_minus) / (2.0 * eps)
    return jac


class ODESystem:
    """MCM A-track continuous dynamical system solver, uncertainty propagator, and phase analyzer."""

    @staticmethod
    def solve(
        rhs: ODERhsFn,
        y0: Sequence[float],
        t_span: tuple[float, float],
        *,
        params: Mapping[str, float] | None = None,
        state_names: Sequence[str] | None = None,
        t_eval: NDArray[np.float64] | None = None,
        n_points: int = 300,
        method: ODEMethod = "RK45",
        rtol: float = 1e-6,
        atol: float = 1e-9,
    ) -> ODEResult:
        """Integrate an ODE system dy/dt = rhs(t, y, params) using SciPy solve_ivp."""
        y0_arr = np.asarray(y0, dtype=float).ravel()
        if y0_arr.size == 0:
            raise ValueError("y0 must contain at least one initial state value.")
        p_dict = dict(params) if params is not None else {}
        names = (
            list(state_names)
            if state_names is not None
            else [f"y{i + 1}" for i in range(y0_arr.size)]
        )
        if len(names) != y0_arr.size:
            raise ValueError("state_names length must match len(y0).")

        if t_eval is None:
            t_eval = np.linspace(float(t_span[0]), float(t_span[1]), int(n_points))

        sol = solve_ivp(
            fun=lambda t, y: rhs(t, y, p_dict),
            t_span=(float(t_span[0]), float(t_span[1])),
            y0=y0_arr,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        return ODEResult(
            t=sol.t.copy(),
            y=sol.y.copy(),
            state_names=names,
            method=method,
            params=p_dict,
            success=bool(sol.success),
            message=str(sol.message),
            nfev=int(sol.nfev),
        )

    @staticmethod
    def monte_carlo_ensemble(
        rhs: ODERhsFn,
        y0: Sequence[float],
        t_span: tuple[float, float],
        *,
        base_params: Mapping[str, float],
        param_std_frac: float | Mapping[str, float] = 0.10,
        param_bounds: Mapping[str, tuple[float, float]] | None = None,
        n_trials: int = 60,
        state_names: Sequence[str] | None = None,
        n_points: int = 250,
        method: ODEMethod = "RK45",
        rtol: float = 1e-5,
        atol: float = 1e-8,
        seed: int | None = 42,
    ) -> ODEEnsembleResult:
        """Propagate parametric uncertainty through an ODE via Monte Carlo simulation."""
        if n_trials < 5:
            raise ValueError("n_trials must be >= 5.")
        y0_arr = np.asarray(y0, dtype=float).ravel()
        names = (
            list(state_names)
            if state_names is not None
            else [f"y{i + 1}" for i in range(y0_arr.size)]
        )
        t_eval = np.linspace(float(t_span[0]), float(t_span[1]), int(n_points))
        rng = np.random.default_rng(seed)

        bounds = dict(param_bounds) if param_bounds is not None else {}
        trajs: list[NDArray[np.float64]] = []
        sampled_rows: list[dict[str, float]] = []

        for _ in range(n_trials):
            p_draw: dict[str, float] = {}
            for key, base_val in base_params.items():
                if isinstance(param_std_frac, Mapping):
                    frac = float(param_std_frac.get(key, 0.0))
                else:
                    frac = float(param_std_frac)
                if frac > 0.0:
                    sigma = abs(float(base_val)) * frac
                    val = float(rng.normal(float(base_val), sigma))
                else:
                    val = float(base_val)
                if key in bounds:
                    lo, hi = bounds[key]
                    val = float(np.clip(val, lo, hi))
                elif float(base_val) > 0.0:
                    val = max(1e-9, val)
                p_draw[key] = val

            res = ODESystem.solve(
                rhs,
                y0_arr,
                t_span,
                params=p_draw,
                state_names=names,
                t_eval=t_eval,
                method=method,
                rtol=rtol,
                atol=atol,
            )
            if res.success and res.y.shape == (y0_arr.size, t_eval.size):
                trajs.append(res.y)
                sampled_rows.append(p_draw)

        if not trajs:
            raise RuntimeError("All Monte Carlo ODE integrations failed.")

        stack = np.stack(trajs, axis=0)  # (n_success, n_states, n_points)
        return ODEEnsembleResult(
            t=t_eval,
            mean=np.mean(stack, axis=0),
            median=np.median(stack, axis=0),
            lower_95=np.percentile(stack, 2.5, axis=0),
            upper_95=np.percentile(stack, 97.5, axis=0),
            lower_50=np.percentile(stack, 25.0, axis=0),
            upper_50=np.percentile(stack, 75.0, axis=0),
            trajectories=stack,
            state_names=names,
            param_samples=pd.DataFrame(sampled_rows),
            n_requested=int(n_trials),
            n_succeeded=len(trajs),
        )

    @staticmethod
    def phase_portrait(
        rhs_2d: ODERhsFn,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        params: Mapping[str, float] | None = None,
        state_names: tuple[str, str] = ("x", "y"),
        grid_size: int = 24,
        initial_conditions: Sequence[tuple[float, float]] | None = None,
        t_max: float = 18.0,
        find_equilibria_seeds: Sequence[tuple[float, float]] | None = None,
        method: ODEMethod = "RK45",
    ) -> PhasePortraitResult:
        """Compute 2D vector field, phase trajectories, and Jacobian-classified equilibria."""
        p_dict = dict(params) if params is not None else {}
        xs = np.linspace(float(x_range[0]), float(x_range[1]), int(grid_size))
        ys = np.linspace(float(y_range[0]), float(y_range[1]), int(grid_size))
        X, Y = np.meshgrid(xs, ys)
        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                deriv = np.asarray(rhs_2d(0.0, np.array([X[i, j], Y[i, j]]), p_dict), dtype=float)
                U[i, j], V[i, j] = float(deriv[0]), float(deriv[1])
        speed = np.hypot(U, V)

        # Integrate trajectories from initial conditions
        trajs: list[NDArray[np.float64]] = []
        if initial_conditions is None:
            x_span = x_range[1] - x_range[0]
            y_span = y_range[1] - y_range[0]
            initial_conditions = [
                (x_range[0] + fx * x_span, y_range[0] + fy * y_span)
                for fx in (0.2, 0.5, 0.8)
                for fy in (0.2, 0.8)
            ]

        for ic in initial_conditions:
            sol = ODESystem.solve(
                rhs_2d,
                ic,
                (0.0, float(t_max)),
                params=p_dict,
                n_points=300,
                method=method,
            )
            if sol.success:
                trajs.append(sol.y)

        # Locate & classify equilibria within the phase window
        if find_equilibria_seeds is None:
            gx = np.linspace(x_range[0], x_range[1], 5)
            gy = np.linspace(y_range[0], y_range[1], 5)
            seeds = [(float(a), float(b)) for a in gx for b in gy]
        else:
            seeds = list(find_equilibria_seeds)

        equilibria: list[EquilibriumPoint] = []
        x_lo, x_hi = float(x_range[0]), float(x_range[1])
        y_lo, y_hi = float(y_range[0]), float(y_range[1])
        eps_margin = 1e-4

        for seed_pt in seeds:
            sol_root = root(
                lambda z: np.asarray(rhs_2d(0.0, z, p_dict), dtype=float),
                np.asarray(seed_pt, dtype=float),
            )
            if not sol_root.success:
                continue
            cand = sol_root.x
            residual = float(np.linalg.norm(rhs_2d(0.0, cand, p_dict)))
            if residual > 1e-5:
                continue
            if not (x_lo - eps_margin <= cand[0] <= x_hi + eps_margin and y_lo - eps_margin <= cand[1] <= y_hi + eps_margin):
                continue
            # Deduplicate close equilibria
            if any(np.linalg.norm(cand - eq.coords) < 1e-3 for eq in equilibria):
                continue
            jac = _numerical_jacobian_2d(rhs_2d, cand, p_dict)
            eigvals = np.linalg.eigvals(jac).astype(np.complex128)
            equilibria.append(
                EquilibriumPoint(
                    coords=cand.copy(),
                    eigenvalues=eigvals,
                    stability=_classify_2d_eigenvalues(eigvals),
                )
            )

        return PhasePortraitResult(
            X=X,
            Y=Y,
            U=U,
            V=V,
            speed=speed,
            trajectories=trajs,
            equilibria=equilibria,
            state_names=state_names,
            params=p_dict,
        )

    @staticmethod
    def bifurcation_scan(
        rhs: ODERhsFn,
        y0: Sequence[float],
        t_span: tuple[float, float],
        *,
        param_name: str,
        param_values: Sequence[float],
        base_params: Mapping[str, float],
        state_index: int = 0,
        state_name: str | None = None,
        transient_frac: float = 0.55,
        n_points: int = 500,
        method: ODEMethod = "RK45",
    ) -> BifurcationResult:
        """Sweep a control parameter and record asymptotic extrema (steady states & limit cycles)."""
        p_vals = np.asarray(param_values, dtype=float)
        scat_p: list[float] = []
        scat_y: list[float] = []
        means: list[float] = []
        amps: list[float] = []

        cut = int(round(transient_frac * n_points))
        curr_y0 = np.asarray(y0, dtype=float).copy()

        for val in p_vals:
            p = dict(base_params)
            p[param_name] = float(val)
            res = ODESystem.solve(rhs, curr_y0, t_span, params=p, n_points=n_points, method=method)
            tail = res.y[state_index, cut:]
            if res.success and tail.size > 5:
                curr_y0 = res.y[:, -1].copy()
            means.append(float(np.mean(tail)))
            amp = float(np.max(tail) - np.min(tail))
            amps.append(amp)

            if amp < 1e-4:
                scat_p.append(float(val))
                scat_y.append(float(tail[-1]))
            else:
                # Local maxima and minima in the post-transient segment
                peaks = np.where((tail[1:-1] > tail[:-2]) & (tail[1:-1] >= tail[2:]))[0] + 1
                troughs = np.where((tail[1:-1] < tail[:-2]) & (tail[1:-1] <= tail[2:]))[0] + 1
                extrema = np.unique(np.round(np.concatenate([tail[peaks], tail[troughs]]), 4))
                if extrema.size == 0:
                    extrema = np.array([float(np.min(tail)), float(np.max(tail))])
                for ex in extrema[:12]:
                    scat_p.append(float(val))
                    scat_y.append(float(ex))

        return BifurcationResult(
            param_name=param_name,
            param_values=p_vals,
            scatter_params=np.asarray(scat_p, dtype=float),
            scatter_extrema=np.asarray(scat_y, dtype=float),
            mean_values=np.asarray(means, dtype=float),
            amplitude_values=np.asarray(amps, dtype=float),
            state_name=state_name or f"y{state_index + 1}",
        )


# ---------------------------------------------------------------------------
# Built-in Classic MCM A-Track Dynamical System Presets
# ---------------------------------------------------------------------------


def lotka_volterra(t: float, y: NDArray[np.float64], p: Mapping[str, float]) -> list[float]:
    """Predator-prey ecological model with optional logistic carrying capacity K."""
    prey, pred = float(y[0]), float(y[1])
    alpha = float(p.get("alpha", 1.1))
    beta = float(p.get("beta", 0.4))
    delta = float(p.get("delta", 0.15))
    gamma = float(p.get("gamma", 0.45))
    k_cap = float(p.get("K", 12.0))
    dprey = alpha * prey * (1.0 - prey / k_cap) - beta * prey * pred
    dpred = delta * prey * pred - gamma * pred
    return [dprey, dpred]


def seir_epidemic(t: float, y: NDArray[np.float64], p: Mapping[str, float]) -> list[float]:
    """Normalized SEIR compartmental epidemic model (S + E + I + R = 1)."""
    s, e, i_st, _r = float(y[0]), float(y[1]), float(y[2]), float(y[3])
    beta = float(p.get("beta", 0.48))
    sigma = float(p.get("sigma", 0.20))
    gamma = float(p.get("gamma", 0.12))
    ds = -beta * s * i_st
    de = beta * s * i_st - sigma * e
    di = sigma * e - gamma * i_st
    dr = gamma * i_st
    return [ds, de, di, dr]


def van_der_pol(t: float, y: NDArray[np.float64], p: Mapping[str, float]) -> list[float]:
    """Van der Pol nonlinear relaxation oscillator (classic Hopf/limit-cycle benchmark)."""
    x_val, v_val = float(y[0]), float(y[1])
    mu = float(p.get("mu", 1.2))
    return [v_val, mu * (1.0 - x_val**2) * v_val - x_val]
