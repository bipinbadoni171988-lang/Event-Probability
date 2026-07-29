"""
orchestrator.py — Orchestrator Agent

Ties together the full pipeline:
  Ingestion -> Feature Extraction -> Distribution Fitting -> Dependency
  Discovery -> Inference (+ Uncertainty on demand)

This is the single entry point most users should interact with. It runs the
analysis once (which is the expensive part — fitting 100 models and testing
~5000 pairs) and then exposes a fast query interface on top.
"""

import time
from ingestion import from_csv, from_long_dataframe, from_wide_dataframe, IngestionResult
from features import extract_all_features
from distribution_fit import fit_all_events
from dependency import discover_dependencies, build_dependency_graph_summary
from inference import InferenceEngine
from uncertainty import add_confidence_to_single_query


class EventProbabilityFramework:
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.ingestion_result = None
        self.features = None
        self.models = None
        self.dependency_edges = None
        self.daily_matrix = None
        self.engine = None
        self._built = False

    def _log(self, msg):
        if self.verbose:
            print(f"[orchestrator] {msg}")

    # ---- Loading data ----
    def load_csv(self, path, format="long", **kwargs):
        self.ingestion_result = from_csv(path, format=format, **kwargs)
        return self

    def load_dataframe(self, df, format="long", **kwargs):
        if format == "long":
            self.ingestion_result = from_long_dataframe(df, **kwargs)
        else:
            self.ingestion_result = from_wide_dataframe(df, **kwargs)
        return self

    def load_ingestion_result(self, ingestion_result: IngestionResult):
        self.ingestion_result = ingestion_result
        return self

    # ---- Running the pipeline ----
    def build(self, dependency_window_days=3, fdr_alpha=0.05, min_occurrences_for_dependency=5):
        """Runs the full pipeline. Must be called after load_* and before querying."""
        if self.ingestion_result is None:
            raise RuntimeError("No data loaded. Call load_csv() or load_dataframe() first.")

        t0 = time.time()
        self._log(self.ingestion_result.summary())

        self._log("Extracting features per event...")
        self.features = extract_all_features(self.ingestion_result)

        self._log("Fitting distribution models per event (Poisson / Weibull / Gamma)...")
        self.models = fit_all_events(self.features)

        self._log("Discovering dependencies (chi-square + FDR correction across all pairs)...")
        self.dependency_edges, self.daily_matrix = discover_dependencies(
            self.features,
            self.ingestion_result.period_start,
            self.ingestion_result.period_end,
            window_days=dependency_window_days,
            fdr_alpha=fdr_alpha,
            min_occurrences=min_occurrences_for_dependency,
        )
        self._log(f"Found {len(self.dependency_edges)} significant relationships "
                   f"out of {len(self.models) * (len(self.models) - 1) // 2} possible pairs.")

        self.engine = InferenceEngine(self.models, self.dependency_edges)
        self._built = True
        self._log(f"Build complete in {time.time() - t0:.2f}s. Ready for queries.")
        return self

    def _require_built(self):
        if not self._built:
            raise RuntimeError("Call .build() before querying.")

    # ---- Query API (delegates to InferenceEngine, adds uncertainty on request) ----
    def probability(self, event_id, days=30, with_confidence=False):
        self._require_built()
        result = self.engine.p_single(event_id, days=days)
        if with_confidence:
            ci = add_confidence_to_single_query(self.models[event_id], self.features[event_id], days)
            result["confidence_interval"] = ci
        return result

    def joint_probability(self, event_a, event_b, days=30):
        self._require_built()
        return self.engine.p_joint(event_a, event_b, days=days)

    def conditional_probability(self, event_a, event_b, days=30):
        self._require_built()
        return self.engine.p_conditional(event_a, event_b, days=days)

    def union_probability(self, event_ids, days=30):
        self._require_built()
        return self.engine.p_union(event_ids, days=days)

    def relationship(self, event_a, event_b):
        self._require_built()
        return self.engine.relationship(event_a, event_b)

    # ---- Reporting ----
    def dependency_summary(self):
        self._require_built()
        return build_dependency_graph_summary(self.dependency_edges)

    def event_report(self, event_id):
        """Full diagnostic report for a single event: features, fitted model, and
        every detected relationship it's part of."""
        self._require_built()
        if event_id not in self.models:
            raise ValueError(f"Unknown event: {event_id}")
        feat = self.features[event_id]
        model = self.models[event_id]
        related = [e for e in self.dependency_edges if event_id in (e.event_a, e.event_b)]

        lines = [
            f"=== Report: {event_id} ===",
            f"Occurrences: {feat.n_occurrences} over {feat.observation_period_days:.0f} days",
            f"Rate: {feat.rate_per_day:.4f}/day (recency-weighted: {feat.recency_weighted_rate:.4f}/day)",
            f"Trend: {'increasing' if feat.trend_slope > 0.01 else 'decreasing' if feat.trend_slope < -0.01 else 'stable'} "
            f"(slope={feat.trend_slope:.3f})",
            f"Best-fit model: {model.model_name} {model.params}",
            f"Goodness of fit p-value: {model.ks_pvalue}",
        ]
        if related:
            lines.append(f"Relationships detected ({len(related)}):")
            for e in related:
                other = e.event_b if e.event_a == event_id else e.event_a
                lines.append(f"  - {e.relationship} with {other} (p_adj={e.p_value_adj:.4f})")
        else:
            lines.append("No significant relationships detected with other events.")
        return "\n".join(lines)

    def top_events_by_probability(self, days=30, top_n=10):
        """Ranks all events by P(occurs within `days`), descending."""
        self._require_built()
        scored = [(eid, self.engine.p_single(eid, days)["probability"]) for eid in self.models]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_n]


if __name__ == "__main__":
    fw = EventProbabilityFramework(verbose=True)
    fw.load_csv("synthetic_event_log.csv").build()

    print("\n" + "=" * 60)
    print(fw.event_report("event_070"))

    print("\n" + "=" * 60)
    print("Top 10 events most likely to occur in next 14 days:")
    for eid, p in fw.top_events_by_probability(days=14, top_n=10):
        print(f"  {eid}: {p:.4f}")

    print("\n" + "=" * 60)
    print("Joint probability (dependent pair):")
    print(fw.joint_probability("event_070", "event_071", days=3))

    print("\n" + "=" * 60)
    print("Single event with confidence interval:")
    print(fw.probability("event_070", days=30, with_confidence=True))
