"""
features.py — Feature Extraction Agent

Converts each event's raw timestamp list into statistical features that
downstream agents (distribution fitting, dependency discovery) consume.

Features per event:
  - n_occurrences
  - observation_period_days
  - rate_per_day (mean occurrences per day)
  - inter_arrival_times (days, as np.array)
  - mean_inter_arrival, std_inter_arrival, cv (coefficient of variation)
  - recency_weighted_rate (exponentially weighted, recent activity counts more)
  - trend_slope (linear regression of occurrence count over time -> increasing/decreasing?)
  - hourly_histogram / weekday_histogram (basic seasonality signal)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class EventFeatures:
    event_id: str
    n_occurrences: int
    observation_period_days: float
    rate_per_day: float
    inter_arrival_days: np.ndarray
    mean_inter_arrival: float
    std_inter_arrival: float
    cv: float  # coefficient of variation of inter-arrival times
    recency_weighted_rate: float
    trend_slope: float
    weekday_histogram: np.ndarray  # length 7, normalized
    hourly_histogram: np.ndarray  # length 24, normalized
    timestamps: list = field(default_factory=list)


def _recency_weighted_rate(timestamps, period_end, half_life_days=30.0):
    """More recent occurrences count more, older ones decay exponentially.
    Returns an effective occurrences-per-day estimate."""
    if not timestamps:
        return 0.0
    ages_days = np.array([(period_end - t).total_seconds() / 86400 for t in timestamps])
    weights = 0.5 ** (ages_days / half_life_days)
    # weighted count, normalized by the "effective window" the weights represent
    effective_window = half_life_days / np.log(2)  # integral of decay from 0 to inf
    return float(weights.sum() / effective_window)


def _trend_slope(timestamps, period_start, period_end):
    """Fit occurrence-count-over-time to detect increasing/decreasing trend.
    Splits the period into 10 bins and regresses bin-count vs bin-index."""
    if len(timestamps) < 3:
        return 0.0
    total_days = (period_end - period_start).total_seconds() / 86400
    if total_days <= 0:
        return 0.0
    n_bins = 10
    bin_edges = pd.date_range(period_start, period_end, periods=n_bins + 1)
    counts, _ = np.histogram(
        [pd.Timestamp(t).value for t in timestamps],
        bins=[b.value for b in bin_edges],
    )
    x = np.arange(n_bins)
    if counts.std() == 0:
        return 0.0
    slope = np.polyfit(x, counts, 1)[0]
    return float(slope)


def extract_features(event_id, timestamps, period_start, period_end) -> EventFeatures:
    timestamps = sorted(timestamps)
    n = len(timestamps)
    period_days = max((period_end - period_start).total_seconds() / 86400, 1e-9)
    rate = n / period_days

    if n >= 2:
        inter_arrivals = np.array([
            (timestamps[i + 1] - timestamps[i]).total_seconds() / 86400
            for i in range(n - 1)
        ])
        mean_ia = float(inter_arrivals.mean())
        std_ia = float(inter_arrivals.std())
        cv = std_ia / mean_ia if mean_ia > 0 else 0.0
    else:
        inter_arrivals = np.array([])
        mean_ia, std_ia, cv = float("nan"), float("nan"), float("nan")

    recency_rate = _recency_weighted_rate(timestamps, period_end)
    trend = _trend_slope(timestamps, period_start, period_end)

    weekdays = np.array([t.weekday() for t in timestamps])
    weekday_hist = np.bincount(weekdays, minlength=7).astype(float)
    weekday_hist = weekday_hist / weekday_hist.sum() if weekday_hist.sum() > 0 else weekday_hist

    hours = np.array([t.hour for t in timestamps])
    hourly_hist = np.bincount(hours, minlength=24).astype(float)
    hourly_hist = hourly_hist / hourly_hist.sum() if hourly_hist.sum() > 0 else hourly_hist

    return EventFeatures(
        event_id=event_id,
        n_occurrences=n,
        observation_period_days=period_days,
        rate_per_day=rate,
        inter_arrival_days=inter_arrivals,
        mean_inter_arrival=mean_ia,
        std_inter_arrival=std_ia,
        cv=cv,
        recency_weighted_rate=recency_rate,
        trend_slope=trend,
        weekday_histogram=weekday_hist,
        hourly_histogram=hourly_hist,
        timestamps=timestamps,
    )


def extract_all_features(ingestion_result) -> dict:
    """Returns {event_id: EventFeatures} for every event in an IngestionResult."""
    out = {}
    for eid, times in ingestion_result.events.items():
        out[eid] = extract_features(
            eid, times, ingestion_result.period_start, ingestion_result.period_end
        )
    return out


if __name__ == "__main__":
    from ingestion import from_csv
    result = from_csv("synthetic_event_log.csv")
    feats = extract_all_features(result)
    for eid in list(feats.keys())[:3]:
        f = feats[eid]
        print(f"{eid}: n={f.n_occurrences}, rate/day={f.rate_per_day:.4f}, "
              f"cv={f.cv:.2f}, trend={f.trend_slope:.3f}, recency_rate={f.recency_weighted_rate:.4f}")
