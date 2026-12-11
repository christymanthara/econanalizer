"""Long-only portfolio construction.

Max Sharpe, minimum CVaR, minimum variance, equal risk contribution, hierarchical
risk parity, maximum diversification, and Black-Litterman all honor sum(w) = 1,
per-asset bounds, and asset-class caps. Hierarchical risk parity is the López de
Prado recursion, then projected onto those constraints. Equal-weight and thesis
books are reported as specified and are not projected onto the caps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from portfolio_engine import (
    TRADING_DAYS,
    annualized_mean,
    annualized_volatility,
    historical_cvar,
    sharpe_ratio,
)

@dataclass(frozen=True)
class GroupConstraint:
    name: str
    indices: tuple[int, ...]
    min_weight: float
    max_weight: float


def groups_and_bounds(spec, columns) -> tuple[list[tuple[float, float]], list[GroupConstraint]]:
    hmap = spec.holding_map()
    bounds = []
    classes: dict[str, list[int]] = {}
    for i, column in enumerate(columns):
        holding = hmap[column]
        lo = max(0.0, float(holding.min_weight))
        hi = min(1.0, float(holding.max_weight))
        if hi < lo:
            raise ValueError(f"{column}: maximum weight is below the minimum.")
        bounds.append((lo, hi))
        classes.setdefault(holding.asset_class or "Unclassified", []).append(i)
    groups = []
    for name, indices in classes.items():
        cap = spec.asset_class_caps.get(name)
        if cap is None:
            continue
        groups.append(GroupConstraint(name, tuple(indices), float(cap[0]), float(cap[1])))
    return bounds, groups


def _group_matrix(n_assets: int, groups: list[GroupConstraint], n_vars: int | None = None):
    width = n_assets if n_vars is None else n_vars
    rows = []
    rhs = []
    for group in groups:
        if group.max_weight < 1.0 - 1e-12:
            row = np.zeros(width)
            row[list(group.indices)] = 1.0
            rows.append(row)
            rhs.append(group.max_weight)
        if group.min_weight > 1e-12:
            row = np.zeros(width)
            row[list(group.indices)] = -1.0
            rows.append(row)
            rhs.append(-group.min_weight)
    if not rows:
        return None, None
    return np.vstack(rows), np.asarray(rhs, dtype=float)


def _feasible(weights: np.ndarray, bounds, groups, tol: float = 1e-6) -> bool:
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    if abs(float(weights.sum()) - 1.0) > 1e-5:
        return False
    if np.any(weights < lo - tol) or np.any(weights > hi + tol):
        return False
    for group in groups:
        total = float(weights[list(group.indices)].sum())
        if total < group.min_weight - tol or total > group.max_weight + tol:
            return False
    return True


def _pin_sum(weights: np.ndarray) -> np.ndarray:
    weights = weights.astype(float).copy()
    if weights.sum() == 0:
        return weights
    residual = 1.0 - float(weights.sum())
    if abs(residual) < 1e-12:
        return weights
    weights[int(np.argmax(weights))] += residual
    return weights


def any_feasible(bounds, groups) -> np.ndarray | None:
    n = len(bounds)
    a_ub, b_ub = _group_matrix(n, groups)
    result = linprog(
        np.zeros(n),
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=np.ones((1, n)),
        b_eq=np.array([1.0]),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return None
    weights = np.clip(result.x, [b[0] for b in bounds], [b[1] for b in bounds])
    return _pin_sum(weights)


def project_weights(target, bounds, groups) -> np.ndarray | None:
    """L1 projection onto the long-only mandate. None when the set is empty."""
    target = np.asarray(target, dtype=float)
    n = len(target)
    # x = [w | positive deviation | negative deviation]
    cost = np.concatenate([np.zeros(n), np.ones(n), np.ones(n)])
    a_eq = np.zeros((n + 1, 3 * n))
    a_eq[:n, :n] = np.eye(n)
    a_eq[:n, n : 2 * n] = -np.eye(n)
    a_eq[:n, 2 * n :] = np.eye(n)
    a_eq[n, :n] = 1.0
    b_eq = np.concatenate([target, [1.0]])
    a_ub, b_ub = _group_matrix(n, groups, n_vars=3 * n)
    lo = [b[0] for b in bounds]
    hi = [b[1] for b in bounds]
    var_bounds = list(zip(lo, hi)) + [(0, None)] * (2 * n)
    result = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=var_bounds, method="highs")
    if not result.success:
        return None
    weights = np.clip(result.x[:n], lo, hi)
    weights = _pin_sum(weights)
    if not _feasible(weights, bounds, groups, tol=1e-5):
        return None
    return weights


def _starts(returns: pd.DataFrame, bounds, groups, thesis, seed: int) -> list[np.ndarray]:
    n = returns.shape[1]
    rng = np.random.default_rng(seed)
    raw = [np.full(n, 1.0 / n)]
    if thesis is not None:
        raw.append(np.asarray(thesis, dtype=float))
    vol = returns.std(ddof=1).replace(0, np.nan).to_numpy(dtype=float)
    inverse = np.where(np.isfinite(vol) & (vol > 0), 1.0 / vol, 0.0)
    if inverse.sum() > 0:
        raw.append(inverse)
    scores = []
    for column in returns.columns:
        scores.append(sharpe_ratio(returns[column], 0.0))
    scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=-1e9)
    spike = np.zeros(n)
    spike[int(np.argmax(scores))] = 1.0
    raw.append(spike)
    for _ in range(8):
        raw.append(rng.dirichlet(np.ones(n)))
    starts = []
    seen = set()
    for weights in raw:
        projected = project_weights(weights, bounds, groups)
        if projected is None:
            continue
        key = tuple(np.round(projected, 6))
        if key in seen:
            continue
        seen.add(key)
        starts.append(projected)
    if not starts:
        feasible = any_feasible(bounds, groups)
        if feasible is not None:
            starts.append(feasible)
    return starts


def _slsqp_constraints(groups: list[GroupConstraint]):
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    for group in groups:
        idx = np.asarray(group.indices, dtype=int)
        lo = group.min_weight
        hi = group.max_weight
        constraints.append({"type": "ineq", "fun": lambda w, idx=idx, hi=hi: hi - np.sum(w[idx])})
        constraints.append({"type": "ineq", "fun": lambda w, idx=idx, lo=lo: np.sum(w[idx]) - lo})
    return constraints


def _series(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    return pd.Series(returns.to_numpy(dtype=float) @ weights, index=returns.index)


def _sharpe_of(returns, weights, risk_free_rate: float, mean_annual=None) -> float:
    if mean_annual is None:
        return sharpe_ratio(_series(returns, weights), risk_free_rate)
    volatility = annualized_volatility(_series(returns, weights))
    if not np.isfinite(volatility) or volatility <= 0:
        return float("nan")
    return float((float(np.dot(weights, mean_annual)) - risk_free_rate) / volatility)


def optimize_max_sharpe(
    returns: pd.DataFrame,
    risk_free_rate: float,
    bounds,
    groups,
    thesis=None,
    seed: int = 42,
    mean_annual=None,
):
    """Maximize Sharpe. `mean_annual` replaces the sample mean (Black-Litterman posterior)."""
    starts = _starts(returns, bounds, groups, thesis, seed)
    if not starts:
        return None, False, "No long-only portfolio satisfies the bounds and asset-class caps."
    constraints = _slsqp_constraints(groups)
    target = None if mean_annual is None else np.asarray(mean_annual, dtype=float)

    def objective(weights):
        value = _sharpe_of(returns, weights, risk_free_rate, target)
        if not np.isfinite(value):
            return 1e6
        return -float(value)

    best = None
    best_score = -np.inf
    solver_ok = False
    for start in starts:
        score = _sharpe_of(returns, start, risk_free_rate, target)
        if np.isfinite(score) and score > best_score:
            best_score = float(score)
            best = start
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 400, "ftol": 1e-12, "disp": False},
        )
        candidate = project_weights(result.x, bounds, groups)
        if candidate is None:
            continue
        score = _sharpe_of(returns, candidate, risk_free_rate, target)
        if np.isfinite(score) and score > best_score + 1e-12:
            best_score = float(score)
            best = candidate
            solver_ok = bool(result.success)
    if best is None:
        return None, False, "Sharpe maximization did not find a feasible portfolio."
    message = "Maximized the in-sample Sharpe ratio."
    if target is not None:
        message = "Maximized Sharpe on the supplied expected-return vector."
    if not solver_ok:
        message += " Used the best feasible start."
    return best, True, message


def optimize_min_volatility(returns: pd.DataFrame, bounds, groups, thesis=None, seed: int = 42):
    starts = _starts(returns, bounds, groups, thesis, seed)
    if not starts:
        return None, False, "No long-only portfolio satisfies the bounds and asset-class caps."
    cov = returns.cov().to_numpy(dtype=float) * TRADING_DAYS
    cov = cov + np.eye(cov.shape[0]) * 1e-10
    constraints = _slsqp_constraints(groups)

    def objective(weights):
        return float(weights @ cov @ weights)

    def jacobian(weights):
        return 2.0 * cov @ weights

    best = None
    best_score = np.inf
    for start in starts:
        score = objective(start)
        if score < best_score:
            best_score = score
            best = start
        result = minimize(
            objective,
            start,
            jac=jacobian,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 400, "ftol": 1e-12, "disp": False},
        )
        candidate = project_weights(result.x, bounds, groups)
        if candidate is None:
            continue
        score = objective(candidate)
        if score < best_score - 1e-15:
            best_score = score
            best = candidate
    if best is None:
        return None, False, "Minimum-volatility optimization did not find a feasible portfolio."
    return best, True, "Minimized in-sample annualized variance."


def optimize_min_cvar(returns: pd.DataFrame, bounds, groups, alpha: float = 0.95, thesis=None):
    """Rockafellar–Uryasev linear program for empirical CVaR.

    Minimizes zeta + 1/((1-alpha) T) * sum(u_t)
    subject to u_t >= -r_t'w - zeta, u_t >= 0, and the mandate constraints.
    """
    matrix = returns.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    n_obs, n_assets = matrix.shape
    if n_obs < 3:
        return None, False, "Not enough return scenarios for a CVaR optimization."
    if any_feasible(bounds, groups) is None:
        return None, False, "No long-only portfolio satisfies the bounds and asset-class caps."
    n_vars = n_assets + 1 + n_obs
    cost = np.zeros(n_vars)
    cost[n_assets] = 1.0
    cost[n_assets + 1 :] = 1.0 / ((1.0 - alpha) * n_obs)
    scenario = np.zeros((n_obs, n_vars))
    scenario[:, :n_assets] = -matrix
    scenario[:, n_assets] = -1.0
    scenario[:, n_assets + 1 :] = -np.eye(n_obs)
    a_group, b_group = _group_matrix(n_assets, groups, n_vars=n_vars)
    if a_group is None:
        a_ub = scenario
        b_ub = np.zeros(n_obs)
    else:
        a_ub = np.vstack([scenario, a_group])
        b_ub = np.concatenate([np.zeros(n_obs), b_group])
    a_eq = np.zeros((1, n_vars))
    a_eq[0, :n_assets] = 1.0
    lo = [b[0] for b in bounds]
    hi = [b[1] for b in bounds]
    var_bounds = list(zip(lo, hi)) + [(None, None)] + [(0.0, None)] * n_obs
    result = linprog(
        cost,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=np.array([1.0]),
        bounds=var_bounds,
        method="highs",
    )
    if not result.success:
        return None, False, f"Minimum-CVaR program failed: {result.message}"
    weights = np.clip(result.x[:n_assets], lo, hi)
    weights = _pin_sum(weights)
    if not _feasible(weights, bounds, groups, tol=1e-5):
        projected = project_weights(weights, bounds, groups)
        if projected is None:
            return None, False, "Minimum-CVaR solution could not be made feasible."
        weights = projected
    return weights, True, f"Minimized historical CVaR at {alpha:.0%} (Rockafellar–Uryasev)."


def _extreme_return(mu: np.ndarray, bounds, groups, sense: str) -> np.ndarray | None:
    cost = -mu if sense == "max" else mu
    a_ub, b_ub = _group_matrix(len(mu), groups)
    result = linprog(
        cost,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=np.ones((1, len(mu))),
        b_eq=np.array([1.0]),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return None
    weights = project_weights(result.x, bounds, groups)
    return weights


def efficient_frontier(returns: pd.DataFrame, risk_free_rate: float, bounds, groups, n_points: int = 25, seed: int = 42) -> pd.DataFrame:
    """Minimum-variance portfolios across the feasible range of expected return."""
    mu_daily = returns.mean().to_numpy(dtype=float)
    mu = mu_daily * TRADING_DAYS
    low = _extreme_return(mu, bounds, groups, "min")
    high = _extreme_return(mu, bounds, groups, "max")
    if low is None or high is None:
        return pd.DataFrame(columns=["expected_return", "volatility", "sharpe", "cvar"])
    low_return = float(mu @ low)
    high_return = float(mu @ high)
    if high_return < low_return:
        low_return, high_return = high_return, low_return
    if abs(high_return - low_return) < 1e-8:
        targets = np.array([low_return])
    else:
        targets = np.linspace(low_return, high_return, int(n_points))
    cov = returns.cov().to_numpy(dtype=float) * TRADING_DAYS
    cov = cov + np.eye(cov.shape[0]) * 1e-10
    rows = []
    constraints = _slsqp_constraints(groups)
    start = project_weights(np.full(len(mu), 1.0 / len(mu)), bounds, groups)
    if start is None:
        start = low

    def variance(weights):
        return float(weights @ cov @ weights)

    for target in targets:
        target = float(target)
        extra = list(constraints)
        extra.append(
            {
                "type": "ineq",
                "fun": lambda w, target=target, mu=mu: float(w @ mu) - target,
            }
        )
        result = minimize(
            variance,
            start,
            jac=lambda w: 2.0 * cov @ w,
            method="SLSQP",
            bounds=bounds,
            constraints=extra,
            options={"maxiter": 300, "ftol": 1e-12, "disp": False},
        )
        candidate = project_weights(result.x, bounds, groups)
        if candidate is None or float(mu @ candidate) < target - 1e-4:
            continue
        port = _series(returns, candidate)
        rows.append(
            {
                "expected_return": annualized_mean(port),
                "volatility": annualized_volatility(port),
                "sharpe": sharpe_ratio(port, risk_free_rate),
                "cvar": historical_cvar(port),
            }
        )
        start = candidate
    if not rows:
        return pd.DataFrame(columns=["expected_return", "volatility", "sharpe", "cvar"])
    frame = pd.DataFrame(rows).drop_duplicates(subset=["volatility", "expected_return"]).sort_values("volatility")
    return frame.reset_index(drop=True)


def _annual_cov(returns: pd.DataFrame) -> np.ndarray:
    cov = returns.cov().to_numpy(dtype=float) * TRADING_DAYS
    jitter = 1e-8 * float(np.mean(np.diag(cov))) if cov.size else 1e-8
    return cov + np.eye(cov.shape[0]) * max(jitter, 1e-12)


def risk_contributions(returns: pd.DataFrame, weights) -> pd.DataFrame:
    """Capital weight and share of variance for each holding.

    Risk share is w_i * (Sigma w)_i / (w' Sigma w), which sums to 1.
    """
    aligned = pd.Series(weights, dtype=float)
    if isinstance(weights, pd.Series):
        aligned = weights.reindex(returns.columns).fillna(0.0).astype(float)
    else:
        aligned = pd.Series(np.asarray(weights, dtype=float), index=returns.columns)
    total = float(aligned.sum())
    aligned = aligned / total if total > 0 else pd.Series(1.0 / len(aligned), index=aligned.index)
    cov = returns.cov().to_numpy(dtype=float)
    vector = aligned.to_numpy(dtype=float)
    raw = vector * (cov @ vector)
    denominator = float(raw.sum())
    share = raw / denominator if abs(denominator) > 1e-18 else np.zeros_like(raw)
    return pd.DataFrame({"ticker": list(returns.columns), "weight": vector, "risk_share": share})


def _erc_objective(weights: np.ndarray, cov: np.ndarray) -> float:
    variance = float(weights @ cov @ weights)
    if variance <= 1e-18:
        return 1e6
    contributions = weights * (cov @ weights)
    target = variance / len(weights)
    return float(np.sum((contributions - target) ** 2) / (variance**2))


def optimize_risk_parity(returns: pd.DataFrame, bounds, groups, thesis=None, seed: int = 42):
    """Equal risk contribution: make w_i * (Sigma w)_i as equal as the bounds allow."""
    starts = _starts(returns, bounds, groups, thesis, seed)
    if not starts:
        return None, False, "No long-only portfolio satisfies the bounds and asset-class caps."
    cov = _annual_cov(returns)
    constraints = _slsqp_constraints(groups)
    best = None
    best_score = np.inf
    for start in starts:
        score = _erc_objective(start, cov)
        if score < best_score:
            best_score = score
            best = start
        result = minimize(
            lambda w, cov=cov: _erc_objective(w, cov),
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-14, "disp": False},
        )
        candidate = project_weights(result.x, bounds, groups)
        if candidate is None:
            continue
        score = _erc_objective(candidate, cov)
        if score < best_score - 1e-15:
            best_score = score
            best = candidate
    if best is None:
        return None, False, "Risk parity did not find a feasible portfolio."
    return best, True, "Equal risk contribution within the long-only bounds and class caps."


def _quasi_diagonal(link: np.ndarray) -> list[int]:
    """Leaf order from a scipy linkage matrix (López de Prado quasi-diagonalization)."""
    n = int(link[-1, 3])
    order = [int(link[-1, 0]), int(link[-1, 1])]
    guard = 0
    while max(order) >= n:
        expanded = []
        for item in order:
            if item < n:
                expanded.append(int(item))
            else:
                row = link[int(item) - n]
                expanded.extend([int(row[0]), int(row[1])])
        order = expanded
        guard += 1
        if guard > n + 2:
            break
    return order


def _cluster_variance(cov: pd.DataFrame, items: list[str]) -> float:
    block = cov.loc[items, items].to_numpy(dtype=float)
    diag = np.diag(block).astype(float)
    diag = np.where(diag > 1e-18, diag, 1e-18)
    inverse = 1.0 / diag
    inverse = inverse / inverse.sum()
    return float(inverse @ block @ inverse)


def _recursive_bisection(cov: pd.DataFrame, ordered: list[str]) -> pd.Series:
    weights = pd.Series(1.0, index=ordered, dtype=float)
    clusters = [list(ordered)]
    while clusters:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue
        split = len(cluster) // 2
        left, right = cluster[:split], cluster[split:]
        left_var = _cluster_variance(cov, left)
        right_var = _cluster_variance(cov, right)
        denom = left_var + right_var
        alpha = 0.5 if denom <= 1e-18 else 1.0 - left_var / denom
        weights.loc[left] *= alpha
        weights.loc[right] *= 1.0 - alpha
        clusters.extend([left, right])
    return weights


def hierarchical_risk_parity(returns: pd.DataFrame) -> pd.Series:
    """HRP weights in the original column order. Long-only and fully invested."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    if returns.shape[1] == 1:
        return pd.Series(1.0, index=returns.columns)
    corr = returns.corr().fillna(0.0).clip(-0.999, 0.999)
    for name in corr.columns:
        corr.loc[name, name] = 1.0
    distance = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    link = linkage(condensed, method="single")
    order = _quasi_diagonal(link)
    names = [returns.columns[i] for i in order]
    cov = returns.cov().fillna(0.0)
    weights = _recursive_bisection(cov, names)
    weights = weights.reindex(returns.columns).fillna(0.0)
    if float(weights.sum()) <= 0:
        weights[:] = 1.0 / len(weights)
    return weights / float(weights.sum())


def optimize_hrp(returns: pd.DataFrame, bounds, groups):
    raw = hierarchical_risk_parity(returns).to_numpy(dtype=float)
    projected = project_weights(raw, bounds, groups)
    if projected is None:
        return raw, True, "Hierarchical risk parity (single linkage). Mandate caps were infeasible, so the uncapped HRP book is shown."
    shift = float(np.abs(projected - raw).sum())
    if shift > 0.02:
        return projected, True, "Hierarchical risk parity, projected onto the mandate bounds and class caps."
    return projected, True, "Hierarchical risk parity (López de Prado), within the mandate bounds."


def _diversification_ratio(weights: np.ndarray, cov: np.ndarray, sigma: np.ndarray) -> float:
    portfolio_vol = float(np.sqrt(max(weights @ cov @ weights, 0.0)))
    if portfolio_vol <= 1e-12:
        return float("nan")
    return float(np.dot(weights, sigma) / portfolio_vol)


def optimize_max_diversification(returns: pd.DataFrame, bounds, groups, thesis=None, seed: int = 42):
    """Maximize sum(w_i sigma_i) / sigma_p under the long-only mandate."""
    starts = _starts(returns, bounds, groups, thesis, seed)
    if not starts:
        return None, False, "No long-only portfolio satisfies the bounds and asset-class caps."
    cov = returns.cov().to_numpy(dtype=float)
    sigma = returns.std(ddof=1).to_numpy(dtype=float)
    sigma = np.where(sigma > 1e-12, sigma, 1e-12)
    constraints = _slsqp_constraints(groups)

    def objective(weights):
        ratio = _diversification_ratio(weights, cov, sigma)
        if not np.isfinite(ratio):
            return 1e6
        return -ratio

    best = None
    best_score = -np.inf
    for start in starts:
        score = _diversification_ratio(start, cov, sigma)
        if np.isfinite(score) and score > best_score:
            best_score = float(score)
            best = start
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 400, "ftol": 1e-12, "disp": False},
        )
        candidate = project_weights(result.x, bounds, groups)
        if candidate is None:
            continue
        score = _diversification_ratio(candidate, cov, sigma)
        if np.isfinite(score) and score > best_score + 1e-12:
            best_score = float(score)
            best = candidate
    if best is None:
        return None, False, "Maximum diversification did not find a feasible portfolio."
    return best, True, "Maximized the diversification ratio under the long-only bounds and class caps."


def _as_fraction(value, percent_key_was_used: bool = False) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    number = float(value)
    if percent_key_was_used or abs(number) > 1.5:
        return number / 100.0
    return number


def normalize_views(views, columns) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, list[str]]:
    """Turn view records into P, Q, and confidences. Q is an annual total return or a spread."""
    names = list(columns)
    index = {name: i for i, name in enumerate(names)}
    rows = []
    queries = []
    confidences = []
    notes = []
    for raw in views or []:
        if not isinstance(raw, dict):
            continue
        ticker = str(raw.get("ticker") or "").strip()
        if not ticker or ticker.lower() == "nan":
            continue
        if ticker not in index:
            notes.append(f"Black-Litterman skipped {ticker}: it is not in the portfolio.")
            continue
        kind = str(raw.get("view") or raw.get("kind") or "absolute").strip().lower()
        confidence = raw.get("confidence", raw.get("confidence_pct", 0.5))
        confidence = _as_fraction(confidence, "confidence_pct" in raw and "confidence" not in raw)
        if confidence is None:
            confidence = 0.5
        confidence = min(max(confidence, 0.0), 0.999)
        if confidence <= 0.01:
            notes.append(f"Black-Litterman ignored the {ticker} view because confidence is about zero.")
            continue
        if "expected_return" in raw and raw.get("expected_return") not in (None, ""):
            query = _as_fraction(raw.get("expected_return"), False)
        else:
            query = _as_fraction(raw.get("expected_return_pct"), True)
        if query is None or not np.isfinite(query):
            notes.append(f"Black-Litterman skipped {ticker}: missing expected return.")
            continue
        row = np.zeros(len(names))
        if kind.startswith("rel"):
            other = str(raw.get("relative_ticker") or raw.get("relative") or "").strip()
            if other not in index:
                notes.append(f"Black-Litterman skipped the relative view on {ticker}: unknown second ticker.")
                continue
            row[index[ticker]] = 1.0
            row[index[other]] = -1.0
        else:
            row[index[ticker]] = 1.0
        rows.append(row)
        queries.append(query)
        confidences.append(confidence)
    if not rows:
        return None, None, None, notes
    return np.vstack(rows), np.asarray(queries, dtype=float), np.asarray(confidences, dtype=float), notes


def _posterior_mean(pi: np.ndarray, cov: np.ndarray, pick: np.ndarray, query: np.ndarray, confidence: np.ndarray, tau: float) -> np.ndarray:
    prior_cov = tau * cov
    base = np.einsum("ij,jk,ik->i", pick, prior_cov, pick)
    omega = np.maximum(base * (1.0 - confidence) / np.maximum(confidence, 1e-6), 1e-12)
    scaled = (pick.T * (1.0 / omega)) @ pick
    left = np.eye(len(pi)) + prior_cov @ scaled
    right = pi + prior_cov @ (pick.T @ (query / omega))
    return np.linalg.solve(left, right)


def black_litterman_posterior(returns: pd.DataFrame, equilibrium_weights, views, risk_free_rate: float, tau: float = 0.05):
    """Equilibrium prior pi = rf + delta * Sigma @ w, blended with absolute or relative views.

    Confidence of 50% recovers the He-Litterman view variance. Higher confidence
    pulls the posterior toward the view. Returns annual total expected returns.
    """
    weights = np.asarray(equilibrium_weights, dtype=float)
    weights = weights / weights.sum()
    cov = _annual_cov(returns)
    historical = returns.mean().to_numpy(dtype=float) * TRADING_DAYS
    excess = float(weights @ historical) - risk_free_rate
    variance = float(weights @ cov @ weights)
    if variance > 1e-12 and excess > 0:
        delta = excess / variance
        origin = "delta from the prior book's historical excess return"
    else:
        delta = 2.5
        origin = "delta set to 2.5 because the prior excess return was not positive"
    prior = risk_free_rate + delta * (cov @ weights)
    pick, query, confidence, notes = normalize_views(views, returns.columns)
    if pick is None:
        note = f"Black-Litterman prior only ({origin})."
        if notes:
            note = note + " " + " ".join(notes)
        return prior, note
    posterior = _posterior_mean(prior, cov, pick, query, confidence, tau)
    note = f"Black-Litterman posterior from {len(query)} view(s); {origin}; tau={tau:g}."
    if notes:
        note = note + " " + " ".join(notes)
    return posterior, note


def optimize_black_litterman(
    returns: pd.DataFrame,
    risk_free_rate: float,
    bounds,
    groups,
    equilibrium_weights,
    views,
    seed: int = 42,
):
    posterior, note = black_litterman_posterior(returns, equilibrium_weights, views, risk_free_rate)
    weights, success, message = optimize_max_sharpe(
        returns,
        risk_free_rate,
        bounds,
        groups,
        equilibrium_weights,
        seed,
        mean_annual=posterior,
    )
    if weights is None:
        return None, False, note
    return weights, success, f"{note} {message}"
