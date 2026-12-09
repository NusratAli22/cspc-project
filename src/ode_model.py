"""SEI-growth model of capacity fade, solved as an ODE.

Physics (see Methods): the SEI layer grows by diffusion through itself,
    dL/dn = k / L,        L(0) = L0,
whose exact solution is L(n) = sqrt(L0^2 + 2 k n). Capacity is lost in
proportion to SEI growth, C(n) = C0 - alpha * (L(n) - L0).

Only combinations of alpha, k and L0 can be measured from capacity data,
so we use units where 2k = 1. Then L(n) = sqrt(n0 + n) with n0 = L0^2 and
    C(n) = C0 - beta * (sqrt(n + n0) - sqrt(n0)),
with three fitted parameters: C0 (start capacity), beta (fade strength)
and n0 (how "old" the SEI already is at the first clean cycle).
The model below gets L(n) by solving the ODE numerically with solve_ivp;
tests/test_ode.py checks it against the exact solution.

Usage:
    python src/ode_model.py results/filtered_cycles.csv results/ode_fits.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit


def sei_rhs(n, L, k):
    """Right-hand side of the ODE: dL/dn = k / L."""
    return k / L


def solve_sei(n, k, L0):
    """SEI thickness at cycles n, by numerical integration."""
    n = np.asarray(n, dtype=float)
    sol = solve_ivp(sei_rhs, (0.0, float(n.max())), [L0], args=(k,),
                    t_eval=n, rtol=1e-8, atol=1e-10)
    return sol.y[0]


def exact_sei(n, k, L0):
    """Exact solution L(n) = sqrt(L0^2 + 2 k n), used to check solve_sei."""
    return np.sqrt(L0 ** 2 + 2 * k * np.asarray(n, dtype=float))


def capacity_model(n, c0, beta, n0):
    """Capacity from the ODE solution, in units where 2k = 1 (so k = 0.5)."""
    L = solve_sei(n, k=0.5, L0=np.sqrt(n0))
    return c0 - beta * (L - np.sqrt(n0))


def fit_ode(n, c):
    """Fit C0, beta, n0 to one battery; returns params and AIC (3 parameters)."""
    n = np.asarray(n, dtype=float)
    c = np.asarray(c, dtype=float)
    # starting guess; the beta guess must be positive even if a battery
    # happens to end slightly higher than it started (e.g. a low first cycle)
    beta0 = max((c.max() - c.min()) / np.sqrt(max(n[-1], 1)), 1e-3)
    p0 = [c.max(), beta0, 1.0]
    bounds = ([0.0, 0.0, 1e-3], [5.0, 5.0, 1e4])
    params, _ = curve_fit(capacity_model, n, c, p0=p0, bounds=bounds)
    resid = c - capacity_model(n, *params)
    aic = len(c) * np.log(np.sum(resid ** 2) / len(c)) + 2 * 3
    rmse = np.sqrt(np.mean(resid ** 2))
    return params, aic, rmse


def fit_all(table):
    """One row per battery with the fitted SEI-model parameters."""
    rows = []
    for battery, s in table.groupby("battery_id"):
        s = s.sort_values("cycle")
        n = (s["cycle"] - s["cycle"].iloc[0]).to_numpy(dtype=float)
        c = s["capacity_filtered"].to_numpy(dtype=float)
        (c0, beta, n0), aic, rmse = fit_ode(n, c)
        rows.append({"battery_id": battery, "n_cycles": len(c), "c0": c0,
                     "beta": beta, "n0": n0, "rmse_Ah": rmse, "aic": aic})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    table = pd.read_csv(in_path)
    out = fit_all(table)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Fitted the SEI model to {len(out)} batteries; "
          f"median RMSE {1000 * out['rmse_Ah'].median():.1f} mAh")
