"""
synthetic_data.py

Generates a realistic timestamped event log for 100 events over the past year,
with a deliberate mix of:
  - independent Poisson-rate events
  - Weibull-hazard events (wear-in / wear-out patterns)
  - correlated event pairs (some causal-ish, some coincidental)
  - a few mutually-exclusive "category" events

This exists purely so the framework can be built and tested end-to-end before
real data is plugged in. Swap this out for your real ingestion once you have data.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)

N_EVENTS = 100
PERIOD_DAYS = 365
END_DATE = datetime(2026, 7, 28)
START_DATE = END_DATE - timedelta(days=PERIOD_DAYS)


def _poisson_process_times(rate_per_day, days, start_date):
    """Generate event timestamps as a homogeneous Poisson process."""
    n_expected = int(rate_per_day * days)
    if n_expected <= 0:
        return []
    # inter-arrival times are exponential
    inter_arrivals = RNG.exponential(scale=1 / rate_per_day, size=n_expected * 3)
    times = np.cumsum(inter_arrivals)
    times = times[times <= days]
    return [start_date + timedelta(days=float(t)) for t in times]


def _weibull_process_times(shape, scale_days, days, start_date):
    """Generate timestamps where inter-arrival times follow a Weibull distribution
    (models wear-in shape<1 or wear-out shape>1 behavior)."""
    times = []
    t = 0.0
    while t <= days:
        gap = RNG.weibull(shape) * scale_days
        t += gap
        if t <= days:
            times.append(start_date + timedelta(days=float(t)))
    return times


def generate_dataset(n_events=N_EVENTS, seed=42):
    global RNG
    RNG = np.random.default_rng(seed)

    events = {}
    event_meta = {}

    # --- 70 independent events: mix of Poisson and Weibull generators ---
    for i in range(70):
        eid = f"event_{i:03d}"
        if i % 2 == 0:
            rate = RNG.uniform(0.02, 0.5)  # occurrences per day
            events[eid] = _poisson_process_times(rate, PERIOD_DAYS, START_DATE)
            event_meta[eid] = {"generator": "poisson", "true_rate": rate}
        else:
            shape = RNG.uniform(0.5, 2.5)
            scale = RNG.uniform(5, 60)
            events[eid] = _weibull_process_times(shape, scale, PERIOD_DAYS, START_DATE)
            event_meta[eid] = {"generator": "weibull", "shape": shape, "scale": scale}

    # --- 20 events in 10 dependent pairs: B's occurrence probability rises
    #     shortly after A occurs (simulates a trigger relationship) ---
    for pair_idx in range(10):
        a_id = f"event_{70 + pair_idx*2:03d}"
        b_id = f"event_{71 + pair_idx*2:03d}"

        rate_a = RNG.uniform(0.05, 0.2)
        a_times = _poisson_process_times(rate_a, PERIOD_DAYS, START_DATE)
        events[a_id] = a_times
        event_meta[a_id] = {"generator": "poisson", "true_rate": rate_a}

        # B occurs at baseline rate, PLUS extra events shortly after each A
        base_rate_b = RNG.uniform(0.02, 0.1)
        b_times = _poisson_process_times(base_rate_b, PERIOD_DAYS, START_DATE)
        trigger_prob = RNG.uniform(0.4, 0.85)
        for at in a_times:
            if RNG.random() < trigger_prob:
                delay = RNG.exponential(scale=2.0)  # days
                bt = at + timedelta(days=float(delay))
                if bt <= END_DATE:
                    b_times.append(bt)
        events[b_id] = sorted(b_times)
        event_meta[b_id] = {
            "generator": "poisson+triggered",
            "true_rate": base_rate_b,
            "triggered_by": a_id,
            "trigger_prob": trigger_prob,
        }

    # --- 10 mutually exclusive "category" events: on any day at most one fires ---
    category_ids = [f"event_{90 + i:03d}" for i in range(10)]
    n_days_active = int(PERIOD_DAYS * 0.3)
    active_days = RNG.choice(PERIOD_DAYS, size=n_days_active, replace=False)
    chosen_category = RNG.integers(0, 10, size=n_days_active)
    for cid in category_ids:
        events[cid] = []
        event_meta[cid] = {"generator": "categorical_exclusive"}
    for day_offset, cat in zip(active_days, chosen_category):
        eid = category_ids[cat]
        ts = START_DATE + timedelta(days=int(day_offset), hours=float(RNG.uniform(0, 24)))
        events[eid].append(ts)
    for cid in category_ids:
        events[cid] = sorted(events[cid])

    # Build a long-format DataFrame: event_id, timestamp
    rows = []
    for eid, times in events.items():
        for t in times:
            rows.append({"event_id": eid, "timestamp": t})
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    return df, event_meta


if __name__ == "__main__":
    df, meta = generate_dataset()
    print(f"Generated {len(df)} total event occurrences across {df['event_id'].nunique()} events")
    print(df.head(10))
    import os
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_event_log.csv")
    df.to_csv(out_path, index=False)
    print("Saved to synthetic_event_log.csv")
