"""
ingestion.py — Ingestion Agent

Responsible for turning arbitrary raw event-log input into a unified internal
representation: a dict of {event_id: sorted list of pandas.Timestamp}.

Supports:
  - CSV/DataFrame with columns like (event_id, timestamp) under various names
  - Wide format (one column per event, values are timestamps or blank)
  - Flexible column-name detection to reduce friction with real-world exports
"""

import pandas as pd
import numpy as np


CANDIDATE_ID_COLS = ["event_id", "event", "event_name", "id", "name", "category"]
CANDIDATE_TIME_COLS = ["timestamp", "time", "date", "datetime", "occurred_at", "ts"]


class IngestionResult:
    def __init__(self, events: dict, period_start, period_end, warnings=None):
        self.events = events  # {event_id: [pd.Timestamp, ...]}
        self.period_start = period_start
        self.period_end = period_end
        self.warnings = warnings or []

    def summary(self):
        lines = [f"Ingested {len(self.events)} events over "
                 f"{(self.period_end - self.period_start).days} days"]
        for eid, times in list(self.events.items())[:5]:
            lines.append(f"  {eid}: {len(times)} occurrences")
        if len(self.events) > 5:
            lines.append(f"  ... and {len(self.events) - 5} more")
        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"  - {w}" for w in self.warnings)
        return "\n".join(lines)


def _detect_columns(df: pd.DataFrame):
    id_col = next((c for c in df.columns if c.lower() in CANDIDATE_ID_COLS), None)
    time_col = next((c for c in df.columns if c.lower() in CANDIDATE_TIME_COLS), None)
    return id_col, time_col


def from_long_dataframe(df: pd.DataFrame, id_col=None, time_col=None) -> IngestionResult:
    """Long format: one row per occurrence, with an event identifier column and a
    timestamp column. Column names are auto-detected if not given."""
    warnings = []
    if id_col is None or time_col is None:
        detected_id, detected_time = _detect_columns(df)
        id_col = id_col or detected_id
        time_col = time_col or detected_time
    if id_col is None or time_col is None:
        raise ValueError(
            f"Could not detect event-id / timestamp columns. "
            f"Available columns: {list(df.columns)}. "
            f"Pass id_col= and time_col= explicitly."
        )

    df = df[[id_col, time_col]].copy()
    df.columns = ["event_id", "timestamp"]
    df["event_id"] = df["event_id"].astype(str)

    before = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    dropped = df["timestamp"].isna().sum()
    if dropped:
        warnings.append(f"Dropped {dropped}/{before} rows with unparseable timestamps")
    df = df.dropna(subset=["timestamp"])

    events = {}
    for eid, grp in df.groupby("event_id"):
        events[eid] = sorted(grp["timestamp"].tolist())

    if not events:
        raise ValueError("No valid events after parsing.")

    period_start = min(min(v) for v in events.values())
    period_end = max(max(v) for v in events.values())

    n_events = len(events)
    if n_events > 100:
        warnings.append(f"Found {n_events} distinct events (>100). Framework will process all, "
                         f"but was designed with ~100 in mind — performance may need tuning.")

    return IngestionResult(events, period_start, period_end, warnings)


def from_wide_dataframe(df: pd.DataFrame, time_col_hint=None) -> IngestionResult:
    """Wide format: each column is an event, cell values are timestamps (or NaN/blank
    if it didn't occur that row). Less common but supported for convenience."""
    warnings = []
    events = {}
    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        valid = parsed.dropna()
        if len(valid) > 0:
            events[str(col)] = sorted(valid.tolist())
    if not events:
        raise ValueError("No parseable timestamp columns found in wide-format input.")
    period_start = min(min(v) for v in events.values())
    period_end = max(max(v) for v in events.values())
    return IngestionResult(events, period_start, period_end, warnings)


def from_csv(path: str, format="long", **kwargs) -> IngestionResult:
    df = pd.read_csv(path)
    if format == "long":
        return from_long_dataframe(df, **kwargs)
    elif format == "wide":
        return from_wide_dataframe(df, **kwargs)
    else:
        raise ValueError("format must be 'long' or 'wide'")


if __name__ == "__main__":
    result = from_csv("synthetic_event_log.csv")
    print(result.summary())
