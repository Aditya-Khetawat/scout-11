"""Empirical Bayes hierarchical shrinkage (Beta-Binomial & Normal-Normal DerSimonian-Laird)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

Z_90 = 1.6448536269514722


@dataclass(frozen=True)
class BetaPrior:
    alpha0: float
    beta0: float
    mean: float
    strength_m: float
    n_prior_players: int


@dataclass(frozen=True)
class NormalPrior:
    mu0: float
    tau2: float
    within_unit_var: float
    shrinkage_k: float
    n_prior_players: int


def fit_beta_binomial_prior(
    successes: np.ndarray,
    trials: np.ndarray,
    min_trials: float = 60.0,
) -> BetaPrior:
    """Estimate Beta(alpha0, beta0) prior parameters via trial-weighted method of moments."""
    mask = np.isfinite(successes) & np.isfinite(trials) & (trials >= min_trials) & (trials > 0)
    if np.sum(mask) < 3:
        # Fallback weakly informative prior when reference sample is tiny
        tot_n = float(np.sum(trials[trials > 0])) if np.any(trials > 0) else 1.0
        tot_k = float(np.sum(successes[trials > 0])) if np.any(trials > 0) else 0.25
        mu = float(np.clip(tot_k / tot_n, 1e-3, 1.0 - 1e-3))
        m = 20.0
        return BetaPrior(alpha0=mu * m, beta0=(1.0 - mu) * m, mean=mu, strength_m=m, n_prior_players=int(np.sum(mask)))

    k = successes[mask].astype(float)
    n = trials[mask].astype(float)
    p_hat = np.clip(k / n, 0.0, 1.0)

    sum_n = float(np.sum(n))
    mu = float(np.clip(np.sum(k) / sum_n, 1e-4, 1.0 - 1e-4))
    v_obs = float(np.sum(n * (p_hat - mu) ** 2) / sum_n)
    # Expected binomial sampling variance averaged with weights w_i = n_i / sum(n)
    v_noise = float(len(n) * mu * (1.0 - mu) / sum_n)
    tau2 = max(v_obs - v_noise, 1e-6)
    m = max((mu * (1.0 - mu) / tau2) - 1.0, 5.0)
    alpha0 = mu * m
    beta0 = (1.0 - mu) * m
    return BetaPrior(
        alpha0=float(alpha0),
        beta0=float(beta0),
        mean=float(mu),
        strength_m=float(m),
        n_prior_players=int(len(n)),
    )


def fit_normal_eb_prior(
    estimates: np.ndarray,
    sample_sizes: np.ndarray,
    within_unit_var: float,
    min_trials: float = 60.0,
) -> NormalPrior:
    """Estimate Normal-Normal hierarchical prior (mu0, tau2) via DerSimonian-Laird."""
    s2 = max(float(within_unit_var), 1e-6)
    mask = np.isfinite(estimates) & np.isfinite(sample_sizes) & (sample_sizes >= min_trials) & (sample_sizes > 0)
    if np.sum(mask) < 3:
        valid = np.isfinite(estimates) & np.isfinite(sample_sizes) & (sample_sizes > 0)
        mu0 = float(np.average(estimates[valid], weights=sample_sizes[valid])) if np.any(valid) else 0.0
        tau2 = s2 / 60.0
        return NormalPrior(
            mu0=mu0,
            tau2=float(tau2),
            within_unit_var=s2,
            shrinkage_k=60.0,
            n_prior_players=int(np.sum(mask)),
        )

    y = estimates[mask].astype(float)
    n = sample_sizes[mask].astype(float)
    v = n / s2
    sum_v = float(np.sum(v))
    mu_fe = float(np.sum(v * y) / sum_v)
    q = float(np.sum(v * (y - mu_fe) ** 2))
    c = sum_v - float(np.sum(v**2) / sum_v)
    df = len(y) - 1
    if c > 0 and q > df:
        tau2 = max((q - df) / c, 1e-4 * s2)
    else:
        tau2 = 1e-3 * s2

    re_w = 1.0 / (tau2 + (s2 / n))
    mu0 = float(np.sum(re_w * y) / np.sum(re_w))
    k_shrink = float(s2 / tau2)
    return NormalPrior(
        mu0=mu0,
        tau2=float(tau2),
        within_unit_var=s2,
        shrinkage_k=k_shrink,
        n_prior_players=int(len(y)),
    )


def shrink_beta_binomial_with_roles(
    df: pd.DataFrame,
    success_col: str,
    trial_col: str,
    role_col: str,
    min_prior_trials: float = 60.0,
    min_role_peers: int = 12,
    excluded_roles: tuple[str, ...] = ("insufficient_sample", "non_batter", "non_bowler", "occasional_bowler"),
) -> pd.DataFrame:
    """Apply role-stratified Beta-Binomial shrinkage with competition fallback."""
    if df.empty:
        return pd.DataFrame()

    k_arr = df[success_col].fillna(0.0).to_numpy(dtype=float)
    n_arr = df[trial_col].fillna(0.0).to_numpy(dtype=float)
    roles = df[role_col].fillna("insufficient_sample").astype(str).to_numpy()

    global_prior = fit_beta_binomial_prior(k_arr, n_arr, min_trials=min_prior_trials)
    role_priors: dict[str, tuple[BetaPrior, str]] = {}
    for role in np.unique(roles):
        if role in excluded_roles:
            role_priors[role] = (global_prior, "competition_fallback")
            continue
        r_mask = roles == role
        r_qual = r_mask & (n_arr >= min_prior_trials)
        if np.sum(r_qual) >= min_role_peers:
            role_priors[role] = (
                fit_beta_binomial_prior(k_arr[r_mask], n_arr[r_mask], min_trials=min_prior_trials),
                f"role:{role}",
            )
        else:
            role_priors[role] = (global_prior, "competition_fallback")

    records: list[dict[str, Any]] = []
    for i in range(len(df)):
        k_i = float(max(0.0, k_arr[i]))
        n_i = float(max(0.0, n_arr[i]))
        k_i = min(k_i, n_i)
        prior, prior_scope = role_priors[roles[i]]
        alpha_post = prior.alpha0 + k_i
        beta_post = prior.beta0 + max(0.0, n_i - k_i)
        post_mean = alpha_post / (alpha_post + beta_post)
        raw_mean = (k_i / n_i) if n_i > 0 else np.nan
        shrink_w = n_i / (n_i + prior.strength_m) if n_i > 0 else 0.0
        ci_low, ci_high = beta_dist.ppf([0.05, 0.95], alpha_post, beta_post)

        records.append(
            {
                "raw_estimate": float(raw_mean) if np.isfinite(raw_mean) else np.nan,
                "posterior_mean": float(post_mean),
                "ci_lower_90": float(ci_low),
                "ci_upper_90": float(ci_high),
                "posterior_sd": float(np.sqrt((alpha_post * beta_post) / (((alpha_post + beta_post) ** 2) * (alpha_post + beta_post + 1.0)))),
                "prior_mean": float(prior.mean),
                "prior_strength": float(prior.strength_m),
                "shrinkage_weight": float(shrink_w),
                "shrinkage_amount": float(1.0 - shrink_w),
                "sample_size": float(n_i),
                "effective_sample_size": float(n_i + prior.strength_m),
                "prior_scope": prior_scope,
                "prior_n_players": int(prior.n_prior_players),
            }
        )
    return pd.DataFrame(records, index=df.index)


def shrink_normal_with_roles(
    df: pd.DataFrame,
    estimate_col: str,
    trial_col: str,
    role_col: str,
    within_unit_var: float,
    min_prior_trials: float = 60.0,
    min_role_peers: int = 12,
    excluded_roles: tuple[str, ...] = ("insufficient_sample", "non_batter", "non_bowler", "occasional_bowler"),
) -> pd.DataFrame:
    """Apply role-stratified Normal-Normal DerSimonian-Laird Empirical Bayes shrinkage."""
    if df.empty:
        return pd.DataFrame()

    y_arr = df[estimate_col].to_numpy(dtype=float)
    n_arr = df[trial_col].fillna(0.0).to_numpy(dtype=float)
    roles = df[role_col].fillna("insufficient_sample").astype(str).to_numpy()

    global_prior = fit_normal_eb_prior(y_arr, n_arr, within_unit_var=within_unit_var, min_trials=min_prior_trials)
    role_priors: dict[str, tuple[NormalPrior, str]] = {}
    for role in np.unique(roles):
        if role in excluded_roles:
            role_priors[role] = (global_prior, "competition_fallback")
            continue
        r_mask = roles == role
        r_qual = r_mask & np.isfinite(y_arr) & (n_arr >= min_prior_trials)
        if np.sum(r_qual) >= min_role_peers:
            role_priors[role] = (
                fit_normal_eb_prior(
                    y_arr[r_mask],
                    n_arr[r_mask],
                    within_unit_var=within_unit_var,
                    min_trials=min_prior_trials,
                ),
                f"role:{role}",
            )
        else:
            role_priors[role] = (global_prior, "competition_fallback")

    records: list[dict[str, Any]] = []
    for i in range(len(df)):
        n_i = float(max(0.0, n_arr[i]))
        y_i = float(y_arr[i]) if np.isfinite(y_arr[i]) else np.nan
        prior, prior_scope = role_priors[roles[i]]
        if n_i > 0 and np.isfinite(y_i):
            w_i = n_i / (n_i + prior.shrinkage_k)
            post_mean = w_i * y_i + (1.0 - w_i) * prior.mu0
        else:
            w_i = 0.0
            post_mean = prior.mu0

        post_var = 1.0 / ((1.0 / prior.tau2) + (n_i / prior.within_unit_var))
        post_sd = float(np.sqrt(max(post_var, 1e-9)))
        ci_low = post_mean - Z_90 * post_sd
        ci_high = post_mean + Z_90 * post_sd

        records.append(
            {
                "raw_estimate": float(y_i) if np.isfinite(y_i) else np.nan,
                "posterior_mean": float(post_mean),
                "ci_lower_90": float(ci_low),
                "ci_upper_90": float(ci_high),
                "posterior_sd": post_sd,
                "prior_mean": float(prior.mu0),
                "prior_strength": float(prior.shrinkage_k),
                "shrinkage_weight": float(w_i),
                "shrinkage_amount": float(1.0 - w_i),
                "sample_size": float(n_i),
                "effective_sample_size": float(n_i + prior.shrinkage_k),
                "prior_scope": prior_scope,
                "prior_n_players": int(prior.n_prior_players),
            }
        )
    return pd.DataFrame(records, index=df.index)
