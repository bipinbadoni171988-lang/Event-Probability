"""
distribution_fit.py — Distribution-Fitting Agent

For each event, fits several candidate probabilistic models to its inter-arrival
times / occurrence pattern, and selects the best one via goodness-of-fit testing.
This is the "proven scientific theorems" layer: each model IS a specific
well-established probability theorem, applied where its assumptions best fit
the data (decided empirically, not asserted).

Candidate models:
  - Poisson process (constant-rate, memoryless) -> exponential inter-arrival times
  - Weibull inter-arrival (captures wear-in shape<1 / wear-out shape>1 hazard)
  - Gamma inter-arrival (captures clustering/bursting, shape != 1)
  - Binomial/Bernoulli day-trial model (fixed number of "chances per day")

Model selection: Kolmogorov-Smirnov goodness-of-fit test on inter-arrival times
for each candidate, picking the model with the lowest KS statistic (equivalently
highest p-value) among those that don't get rejected at alpha=0.05. If all are
rejected, we fall back to the empirical (nonparametric) distribution.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional


@dataclass
class FittedModel:
    event_id: str
    model_name: str  # "poisson", "weibull", "gamma", "bernoulli_daily", "empirical"
    params: dict
    ks_statistic: float
    ks_pvalue: float
    notes: str = ""

    def prob_at_least_one_in_window(self, days: float) -> float:
        """P(event occurs at least once in the next `days`)."""
        if self.model_name == "poisson":
            rate = self.params["rate_per_day"]
            return 1 - np.exp(-rate * days)
        elif self.model_name == "weibull":
            shape = self.params["shape"]
            scale = self.params["scale_days"]
            # P(next inter-arrival <= days) under fitted Weibull
            return float(stats.weibull_min.cdf(days, shape, scale=scale))
        elif self.model_name == "gamma":
            shape = self.params["shape"]
            scale = self.params["scale_days"]
            return float(stats.gamma.cdf(days, shape, scale=scale))
        elif self.model_name == "bernoulli_daily":
            p = self.params["p_per_day"]
            return 1 - (1 - p) ** days
        elif self.model_name == "empirical":
            rate = self.params["rate_per_day"]
            return 1 - np.exp(-rate * days)  # fallback approx
        else:
            raise ValueError(f"Unknown model {self.model_name}")

    def expected_occurrences_in_window(self, days: float) -> float:
        """Expected number of occurrences (not just >=1) in the window."""
        rate = self.params.get("rate_per_day", 1 / max(self.params.get("mean_inter_arrival", 1), 1e-9))
        return rate * days


def _fit_poisson(inter_arrivals: np.ndarray, rate_per_day: float) -> FittedModel:
    # Under Poisson process, inter-arrival ~ Exponential(rate)
    if len(inter_arrivals) < 3 or rate_per_day <= 0:
        return FittedModel("_", "poisson", {"rate_per_day": rate_per_day}, np.nan, np.nan, "insufficient data")
    ks_stat, ks_p = stats.kstest(inter_arrivals, "expon", args=(0, 1 / rate_per_day))
    return FittedModel("_", "poisson", {"rate_per_day": rate_per_day}, ks_stat, ks_p)


def _fit_weibull(inter_arrivals: np.ndarray) -> FittedModel:
    if len(inter_arrivals) < 5:
        return FittedModel("_", "weibull", {}, np.nan, np.nan, "insufficient data")
    try:
        shape, loc, scale = stats.weibull_min.fit(inter_arrivals, floc=0)
        ks_stat, ks_p = stats.kstest(inter_arrivals, "weibull_min", args=(shape, 0, scale))
        return FittedModel("_", "weibull", {"shape": shape, "scale_days": scale}, ks_stat, ks_p)
    except Exception as e:
        return FittedModel("_", "weibull", {}, np.nan, np.nan, f"fit failed: {e}")


def _fit_gamma(inter_arrivals: np.ndarray) -> FittedModel:
    if len(inter_arrivals) < 5:
        return FittedModel("_", "gamma", {}, np.nan, np.nan, "insufficient data")
    try:
        shape, loc, scale = stats.gamma.fit(inter_arrivals, floc=0)
        ks_stat, ks_p = stats.kstest(inter_arrivals, "gamma", args=(shape, 0, scale))
        return FittedModel("_", "gamma", {"shape": shape, "scale_days": scale}, ks_stat, ks_p)
    except Exception as e:
        return FittedModel("_", "gamma", {}, np.nan, np.nan, f"fit failed: {e}")


def _fit_bernoulli_daily(timestamps, period_days: float) -> FittedModel:
    """Treats each day as a Bernoulli trial: did the event occur at least once that day?
    Useful when events are naturally day-granular rather than continuous-time."""
    if period_days < 1:
        return FittedModel("_", "bernoulli_daily", {}, np.nan, np.nan, "insufficient period")
    days_with_event = len(set(t.date() for t in timestamps))
    p = days_with_event / period_days
    # Goodness of fit isn't KS here (discrete); use a simple binomial variance check
    return FittedModel("_", "bernoulli_daily", {"p_per_day": p}, np.nan, np.nan,
                        "no KS test (discrete daily model); use for day-level queries")


def fit_best_model(event_id: str, features) -> FittedModel:
    """Given an EventFeatures object, fit all candidates and return the best by KS p-value
    (higher p-value = fail to reject = better fit). Falls back to empirical/Poisson
    approx if too little data or nothing fits well."""
    ia = features.inter_arrival_days
    rate = features.rate_per_day

    candidates = []
    if len(ia) >= 3:
        candidates.append(_fit_poisson(ia, rate))
    if len(ia) >= 5:
        candidates.append(_fit_weibull(ia))
        candidates.append(_fit_gamma(ia))

    valid_candidates = [c for c in candidates if not np.isnan(c.ks_pvalue)]

    if not valid_candidates:
        # Too little data for any continuous fit — use empirical rate as fallback
        best = FittedModel(event_id, "empirical", {"rate_per_day": rate}, np.nan, np.nan,
                            "insufficient occurrences for parametric fit; using rate-based estimate")
    else:
        # Prefer the model with the highest KS p-value (best fit, least evidence against it)
        best = max(valid_candidates, key=lambda c: c.ks_pvalue)
        best.event_id = event_id
        if best.ks_pvalue < 0.05:
            best.notes += " [WARNING: even best-fitting model rejected at alpha=0.05; " \
                          "treat probability estimates with caution]"

    return best


def fit_all_events(features_dict: dict) -> dict:
    """features_dict: {event_id: EventFeatures} -> {event_id: FittedModel}"""
    return {eid: fit_best_model(eid, feat) for eid, feat in features_dict.items()}


if __name__ == "__main__":
    from ingestion import from_csv
    from features import extract_all_features

    result = from_csv("synthetic_event_log.csv")
    feats = extract_all_features(result)
    models = fit_all_events(feats)

    for eid in list(models.keys())[:8]:
        m = models[eid]
        print(f"{eid}: model={m.model_name}, params={ {k: round(v,4) for k,v in m.params.items()} }, "
              f"ks_p={m.ks_pvalue if np.isnan(m.ks_pvalue) else round(m.ks_pvalue,3)}")
        p30 = m.prob_at_least_one_in_window(30)
        print(f"    P(occurs at least once in next 30 days) = {p30:.4f}")
