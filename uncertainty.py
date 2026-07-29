"""
uncertainty.py — Confidence & Uncertainty Agent

Every probability estimate from a finite sample (a month or year of history) is
just that — an estimate. This agent wraps point estimates with confidence
intervals so the framework doesn't present false precision.

Methods used (all proven, standard techniques):
  - Wilson score interval: for proportions estimated from binomial-style data
    (e.g., "occurred on X of Y days"). More reliable than the naive normal
    approximation, especially for small samples or extreme proportions near
    0 or 1.
  - Bootstrap resampling: for rate-based estimates (Poisson/Weibull/Gamma
    parameters), resample the inter-arrival times with replacement, refit,
    and take the empirical interval of the resulting probability estimates.
    Works even when the underlying distribution has no closed-form CI.
"""

import numpy as np
from scipy import stats


def wilson_score_interval(successes: int, n: int, confidence=0.95):
    """Wilson score interval for a binomial proportion. Returns (low, high)."""
    if n == 0:
        return (0.0, 1.0)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = successes / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    margin = (z / denom) * np.sqrt((p_hat * (1 - p_hat) / n) + (z**2 / (4 * n**2)))
    return (max(0.0, center - margin), min(1.0, center + margin))


def bootstrap_probability_ci(inter_arrival_days: np.ndarray, days_window: float,
                              fit_and_predict_fn, n_bootstrap=500, confidence=0.95,
                              seed=42):
    """
    Generic bootstrap CI for a probability derived from inter-arrival times.

    fit_and_predict_fn: a function(inter_arrivals_array) -> probability estimate
        (e.g., re-fits a Poisson/Weibull model on the resampled data and
        computes P(occurs within days_window)).

    Returns dict with point estimate, CI bounds, and the bootstrap distribution
    stats (std error).
    """
    rng = np.random.default_rng(seed)
    n = len(inter_arrival_days)
    if n < 3:
        return {
            "point_estimate": None,
            "ci_low": None,
            "ci_high": None,
            "std_error": None,
            "note": "insufficient data for bootstrap (need >= 3 inter-arrival observations)",
        }

    point_estimate = fit_and_predict_fn(inter_arrival_days)

    boot_estimates = []
    for _ in range(n_bootstrap):
        resample = rng.choice(inter_arrival_days, size=n, replace=True)
        try:
            est = fit_and_predict_fn(resample)
            if est is not None and not np.isnan(est):
                boot_estimates.append(est)
        except Exception:
            continue

    if len(boot_estimates) < 30:
        return {
            "point_estimate": point_estimate,
            "ci_low": None,
            "ci_high": None,
            "std_error": None,
            "note": f"bootstrap produced too few valid fits ({len(boot_estimates)}) for a reliable CI",
        }

    alpha = 1 - confidence
    boot_estimates = np.array(boot_estimates)
    ci_low = float(np.percentile(boot_estimates, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_estimates, 100 * (1 - alpha / 2)))
    std_error = float(boot_estimates.std())

    return {
        "point_estimate": point_estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std_error": std_error,
        "n_bootstrap_successful": len(boot_estimates),
        "confidence_level": confidence,
        "note": "",
    }


def add_confidence_to_single_query(model, features, days_window, confidence=0.95):
    """
    Convenience wrapper: given a FittedModel and its EventFeatures, produce a
    bootstrap CI around P(occurs within days_window), using the same model
    family as the point estimate.
    """
    model_name = model.model_name

    def _refit_and_predict(inter_arrivals_sample):
        if model_name == "poisson":
            rate = 1 / inter_arrivals_sample.mean() if inter_arrivals_sample.mean() > 0 else 0
            return 1 - np.exp(-rate * days_window)
        elif model_name in ("weibull", "gamma"):
            dist = stats.weibull_min if model_name == "weibull" else stats.gamma
            try:
                shape, loc, scale = dist.fit(inter_arrivals_sample, floc=0)
                return float(dist.cdf(days_window, shape, scale=scale))
            except Exception:
                return None
        else:
            rate = 1 / inter_arrivals_sample.mean() if inter_arrivals_sample.mean() > 0 else 0
            return 1 - np.exp(-rate * days_window)

    if len(features.inter_arrival_days) < 3:
        # too little data for bootstrap; fall back to Wilson interval on
        # occurrence-day proportion as a rougher but still valid alternative
        days_with_event = features.n_occurrences  # approx, treats each occurrence as a "day"
        low, high = wilson_score_interval(
            min(features.n_occurrences, int(features.observation_period_days)),
            int(features.observation_period_days)
        )
        return {
            "point_estimate": model.prob_at_least_one_in_window(days_window),
            "ci_low": low,
            "ci_high": high,
            "method": "Wilson score interval (fallback; insufficient data for bootstrap)",
        }

    result = bootstrap_probability_ci(
        features.inter_arrival_days, days_window, _refit_and_predict
    )
    result["method"] = "bootstrap resampling of inter-arrival times"
    return result


if __name__ == "__main__":
    from ingestion import from_csv
    from features import extract_all_features
    from distribution_fit import fit_all_events

    result = from_csv("synthetic_event_log.csv")
    feats = extract_all_features(result)
    models = fit_all_events(feats)

    eid = "event_070"
    ci = add_confidence_to_single_query(models[eid], feats[eid], days_window=30)
    print(f"{eid} P(occurs within 30 days):")
    print(f"  point estimate: {ci['point_estimate']:.4f}")
    if ci.get("ci_low") is not None:
        print(f"  95% CI: [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]")
    print(f"  method: {ci['method']}")
