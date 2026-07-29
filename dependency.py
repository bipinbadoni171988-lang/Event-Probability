"""
dependency.py — Dependency Discovery Agent

Detects statistical relationships between pairs of the (up to) 100 events, so
the Inference Agent knows when it's safe to multiply marginals (independence)
vs. when it must use conditional/joint probabilities (dependence) vs. when two
events are mutually exclusive.

Method:
  1. Discretize the observation period into daily bins -> binary occurrence
     vector per event (1 = occurred that day, 0 = did not).
  2. For every pair, build a 2x2 contingency table and run a Chi-square test
     of independence (proven theorem: Pearson's chi-square test, 1900).
  3. Compute normalized Mutual Information as an effect-size companion to the
     p-value (statistical significance alone doesn't tell you strength).
  4. Flag mutual exclusivity separately: pairs that (near-)never co-occur on
     the same day despite both being reasonably frequent.
  5. Correct for multiple comparisons (100 events -> 4950 pairs) using
     Benjamini-Hochberg FDR correction, since testing thousands of pairs at
     raw alpha=0.05 would produce hundreds of false positives by chance alone.
  6. For pairs found dependent, estimate directional conditional probabilities
     P(B occurs within K days | A occurred) empirically from the data, since
     the chi-square test only tells us THAT they're related, not HOW.

Output: a sparse dependency graph containing only pairs that survive FDR
correction, each annotated with relationship type and estimated conditional
probabilities.
"""

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import chi2_contingency
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DependencyEdge:
    event_a: str
    event_b: str
    relationship: str  # "dependent", "mutually_exclusive"
    chi2_stat: float
    p_value: float
    p_value_adj: float  # after FDR correction
    mutual_info_normalized: float  # 0 (independent) to 1 (fully determined)
    p_b_given_a: Optional[float] = None  # P(B occurs within window | A occurred), empirical
    p_a_given_b: Optional[float] = None
    p_b_baseline: Optional[float] = None  # unconditional P(B occurs in a given window)
    p_a_baseline: Optional[float] = None
    window_days: int = 3
    notes: str = ""


def _daily_occurrence_matrix(features_dict, period_start, period_end):
    """Returns a DataFrame: rows=days, columns=event_id, values=0/1 occurred that day."""
    n_days = int((period_end - period_start).total_seconds() / 86400) + 1
    day_index = pd.date_range(period_start.normalize(), periods=n_days, freq="D")
    mat = pd.DataFrame(0, index=day_index, columns=list(features_dict.keys()), dtype=int)
    for eid, feat in features_dict.items():
        for t in feat.timestamps:
            day = pd.Timestamp(t).normalize()
            if day in mat.index:
                mat.loc[day, eid] = 1
    return mat


def _mutual_info_normalized(x: np.ndarray, y: np.ndarray) -> float:
    """Normalized mutual information for two binary vectors, in [0, 1].
    0 = independent, 1 = one fully determines the other.
    Computed directly from the 2x2 joint distribution (fast, no sklearn call
    overhead — matters here since this runs ~5000 times for 100 events)."""
    n = len(x)
    if n == 0 or x.sum() == 0 or y.sum() == 0 or x.sum() == n or y.sum() == n:
        return 0.0

    def _entropy(p):
        p = p[p > 0]
        return -np.sum(p * np.log(p))

    # joint counts for the 4 cells of the 2x2 table
    n11 = np.sum((x == 1) & (y == 1))
    n10 = np.sum((x == 1) & (y == 0))
    n01 = np.sum((x == 0) & (y == 1))
    n00 = np.sum((x == 0) & (y == 0))
    joint_p = np.array([n11, n10, n01, n00], dtype=float) / n

    px = np.array([x.sum(), n - x.sum()], dtype=float) / n
    py = np.array([y.sum(), n - y.sum()], dtype=float) / n

    h_x = _entropy(px)
    h_y = _entropy(py)
    h_xy = _entropy(joint_p)
    mi = h_x + h_y - h_xy  # mutual information

    denom = min(h_x, h_y)
    if denom <= 0:
        return 0.0
    return float(np.clip(mi / denom, 0.0, 1.0))


def _benjamini_hochberg(pvalues: np.ndarray, alpha=0.05) -> np.ndarray:
    """Returns adjusted p-values (BH-FDR corrected)."""
    n = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adj = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity (running minimum from the end)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n)
    out[order] = adj
    return out


def _windowed_occurrence_matrix(mat, window_days):
    """Roll each column forward: 1 if the event occurred at least once in the
    next `window_days` days (inclusive of today). This is what actually matters
    for detecting triggered/delayed relationships, since a same-day-only test
    misses events that respond with a lag."""
    if window_days <= 1:
        return mat
    rolled = mat[::-1].rolling(window=window_days, min_periods=1).max().astype(int)[::-1]
    return rolled


def discover_dependencies(features_dict, period_start, period_end,
                           window_days=3, fdr_alpha=0.05,
                           min_occurrences=5, mutual_exclusivity_threshold=0.02):
    """
    Main entry point. Returns list of DependencyEdge objects (only significant
    pairs after FDR correction), plus the daily occurrence matrix for reuse.

    Dependency testing uses a windowed occurrence matrix (event occurred within
    `window_days`) rather than same-day-only bins, since real trigger effects
    (A causes B soon after, not necessarily same-day) would otherwise be missed
    by a same-day chi-square test.
    """
    mat = _daily_occurrence_matrix(features_dict, period_start, period_end)
    windowed_mat = _windowed_occurrence_matrix(mat, window_days)

    # Only test pairs with enough occurrences to make chi-square valid
    eligible = [eid for eid, feat in features_dict.items() if feat.n_occurrences >= min_occurrences]

    pairs = list(combinations(eligible, 2))
    raw_results = []

    # Pre-extract all columns as a single numpy matrix for fast slicing
    windowed_values = windowed_mat[eligible].values  # shape (n_days, n_eligible)
    col_idx = {eid: i for i, eid in enumerate(eligible)}
    n_days_total = windowed_values.shape[0]

    for a, b in pairs:
        xa = windowed_values[:, col_idx[a]]
        xb = windowed_values[:, col_idx[b]]

        # fast 2x2 contingency table via boolean masks instead of pd.crosstab
        n11 = int(np.sum((xa == 1) & (xb == 1)))
        n10 = int(np.sum((xa == 1) & (xb == 0)))
        n01 = int(np.sum((xa == 0) & (xb == 1)))
        n00 = int(np.sum((xa == 0) & (xb == 0)))

        if (n10 + n11 == 0) or (n01 + n11 == 0) or (n00 + n01 == 0) or (n00 + n10 == 0):
            continue  # one of them never/always occurs -> degenerate, skip

        table = np.array([[n00, n01], [n10, n11]])
        try:
            chi2, p, dof, expected = chi2_contingency(table, correction=True)
        except ValueError:
            continue

        # check minimum expected frequency assumption (rule of thumb: all >=5)
        if (expected < 5).any():
            # chi-square unreliable here; still record but flag it
            note = "low expected cell counts; chi-square approximation may be unreliable"
        else:
            note = ""

        nmi = _mutual_info_normalized(xa, xb)

        # mutual exclusivity check: both fairly frequent individually, but
        # essentially never co-occur on the same day
        co_occur_rate = n11 / n_days_total
        a_rate = xa.mean()
        b_rate = xb.mean()
        expected_co_occur_if_independent = a_rate * b_rate
        is_mutually_exclusive = (
            co_occur_rate < mutual_exclusivity_threshold
            and expected_co_occur_if_independent > mutual_exclusivity_threshold * 3
            and a_rate > 0.01 and b_rate > 0.01
        )

        raw_results.append({
            "a": a, "b": b, "chi2": chi2, "p": p, "nmi": nmi,
            "mutually_exclusive": is_mutually_exclusive, "note": note,
        })

    if not raw_results:
        return [], mat

    pvals = np.array([r["p"] for r in raw_results])
    adj_pvals = _benjamini_hochberg(pvals, alpha=fdr_alpha)

    edges = []
    for r, adj_p in zip(raw_results, adj_pvals):
        if adj_p >= fdr_alpha:
            continue  # not significant after correction -> treat as independent

        a, b = r["a"], r["b"]
        xa, xb = mat[a].values, mat[b].values

        relationship = "mutually_exclusive" if r["mutually_exclusive"] else "dependent"

        p_a_baseline = float(xa.mean())
        p_b_baseline = float(xb.mean())

        p_b_given_a, p_a_given_b = None, None
        if relationship == "dependent":
            p_b_given_a = _conditional_prob_within_window(features_dict[a].timestamps,
                                                            features_dict[b].timestamps,
                                                            period_end, window_days)
            p_a_given_b = _conditional_prob_within_window(features_dict[b].timestamps,
                                                            features_dict[a].timestamps,
                                                            period_end, window_days)

        edges.append(DependencyEdge(
            event_a=a, event_b=b, relationship=relationship,
            chi2_stat=r["chi2"], p_value=r["p"], p_value_adj=adj_p,
            mutual_info_normalized=r["nmi"],
            p_b_given_a=p_b_given_a, p_a_given_b=p_a_given_b,
            p_b_baseline=p_b_baseline, p_a_baseline=p_a_baseline,
            window_days=window_days, notes=r["note"],
        ))

    return edges, mat


def _conditional_prob_within_window(trigger_times, target_times, period_end, window_days):
    """Empirical estimate of P(target occurs within `window_days` after a trigger
    occurrence), averaged over all trigger occurrences that had a full window
    remaining in the observation period."""
    if not trigger_times or not target_times:
        return 0.0
    target_times_sorted = sorted(target_times)
    hits = 0
    valid_triggers = 0
    for tt in trigger_times:
        window_end = tt + pd.Timedelta(days=window_days)
        if window_end > period_end:
            continue  # incomplete window, skip to avoid bias
        valid_triggers += 1
        # any target occurrence in (tt, window_end]?
        if any(tt < target_t <= window_end for target_t in target_times_sorted):
            hits += 1
    if valid_triggers == 0:
        return 0.0
    return hits / valid_triggers


def build_dependency_graph_summary(edges):
    lines = [f"Found {len(edges)} significant relationships (after FDR correction):"]
    for e in sorted(edges, key=lambda x: x.p_value_adj)[:20]:
        if e.relationship == "dependent":
            lines.append(
                f"  {e.event_a} <-> {e.event_b}: DEPENDENT "
                f"(p_adj={e.p_value_adj:.4f}, NMI={e.mutual_info_normalized:.3f}) | "
                f"P({e.event_b} within {e.window_days}d | {e.event_a})={e.p_b_given_a:.3f} "
                f"vs baseline {e.p_b_baseline:.3f}"
            )
        else:
            lines.append(
                f"  {e.event_a} <-> {e.event_b}: MUTUALLY EXCLUSIVE "
                f"(p_adj={e.p_value_adj:.4f})"
            )
    if len(edges) > 20:
        lines.append(f"  ... and {len(edges) - 20} more")
    return "\n".join(lines)


if __name__ == "__main__":
    from ingestion import from_csv
    from features import extract_all_features

    result = from_csv("synthetic_event_log.csv")
    feats = extract_all_features(result)
    edges, mat = discover_dependencies(feats, result.period_start, result.period_end)
    print(build_dependency_graph_summary(edges))
