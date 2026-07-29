"""
inference.py — Inference Agent

The query layer. Given fitted per-event models (distribution_fit.py) and the
discovered dependency graph (dependency.py), answers probability queries:

  - P(event A occurs within N days)                         [single]
  - P(event A occurs AND event B occurs within N days)       [joint]
  - P(event A occurs | event B occurred)                     [conditional]
  - P(at least one of {A, B, C, ...} occurs within N days)   [union, via inclusion-exclusion
                                                                for small sets, or
                                                                independence-based approx
                                                                for large sets]

Core theorems applied here:
  - Multiplication rule under independence: P(A and B) = P(A) * P(B)
  - Bayes' theorem for conditional queries when only one direction is known:
        P(A|B) = P(B|A) * P(A) / P(B)
  - Inclusion-exclusion principle for P(A or B) = P(A) + P(B) - P(A and B)
  - For dependent pairs, uses the empirically-estimated conditional probability
    from the dependency graph directly rather than assuming independence.
"""

import numpy as np
from itertools import combinations


class InferenceEngine:
    def __init__(self, fitted_models: dict, dependency_edges: list, window_days_default=30):
        self.models = fitted_models
        self.window_days_default = window_days_default
        # index edges both directions for O(1) lookup
        self.edge_lookup = {}
        for e in dependency_edges:
            self.edge_lookup[(e.event_a, e.event_b)] = e
            self.edge_lookup[(e.event_b, e.event_a)] = e

    def _check_event(self, event_id):
        if event_id not in self.models:
            raise ValueError(f"Unknown event_id: {event_id}. "
                              f"Available: {list(self.models.keys())[:5]}...")

    def p_single(self, event_id, days=None) -> dict:
        """P(event occurs at least once within `days`)."""
        self._check_event(event_id)
        days = days or self.window_days_default
        model = self.models[event_id]
        prob = model.prob_at_least_one_in_window(days)
        return {
            "query": f"P({event_id} occurs within {days} days)",
            "probability": prob,
            "model_used": model.model_name,
            "model_params": model.params,
            "goodness_of_fit_pvalue": model.ks_pvalue,
        }

    def relationship(self, event_a, event_b) -> str:
        """Returns 'dependent', 'mutually_exclusive', or 'independent' (default
        if no significant relationship was detected)."""
        edge = self.edge_lookup.get((event_a, event_b))
        return edge.relationship if edge else "independent"

    def p_joint(self, event_a, event_b, days=None) -> dict:
        """P(A occurs within `days` AND B occurs within `days`)."""
        self._check_event(event_a)
        self._check_event(event_b)
        days = days or self.window_days_default
        p_a = self.p_single(event_a, days)["probability"]
        p_b = self.p_single(event_b, days)["probability"]

        edge = self.edge_lookup.get((event_a, event_b))

        if edge is None:
            # No detected relationship -> assume independence (multiplication rule)
            p_joint = p_a * p_b
            method = "independence assumption (multiplication rule): P(A)*P(B)"
        elif edge.relationship == "mutually_exclusive":
            p_joint = 0.0
            method = "mutually exclusive (detected empirically): P(A and B) = 0"
        else:
            # Dependent: use empirical conditional probability if the window matches,
            # otherwise fall back to a scaled estimate with a caveat.
            if edge.window_days == days:
                p_b_given_a = edge.p_b_given_a
            else:
                # scale naive proportionally as an approximation; flag uncertainty
                p_b_given_a = min(1.0, edge.p_b_given_a * (days / edge.window_days))
            p_joint = p_a * p_b_given_a
            method = (f"dependency-adjusted: P(A) * P(B|A), using empirical "
                      f"P({event_b}|{event_a})={p_b_given_a:.3f} "
                      f"(measured over a {edge.window_days}-day window"
                      + ("" if edge.window_days == days else ", rescaled to requested window — treat as approximate")
                      + ")")

        return {
            "query": f"P({event_a} AND {event_b} both occur within {days} days)",
            "probability": p_joint,
            "p_a_marginal": p_a,
            "p_b_marginal": p_b,
            "relationship_detected": edge.relationship if edge else "independent",
            "method": method,
        }

    def p_conditional(self, event_a, event_b, days=None) -> dict:
        """P(A occurs within `days` | B occurred). Uses Bayes' theorem:
        P(A|B) = P(B|A) * P(A) / P(B), falling back to the marginal P(A) if
        no dependency was detected (independence implies conditioning on B
        doesn't change A's probability)."""
        self._check_event(event_a)
        self._check_event(event_b)
        days = days or self.window_days_default

        edge = self.edge_lookup.get((event_a, event_b))
        p_a = self.p_single(event_a, days)["probability"]

        if edge is None:
            return {
                "query": f"P({event_a} within {days} days | {event_b} occurred)",
                "probability": p_a,
                "method": "no dependency detected -> independence assumed, "
                          "so conditioning does not change the probability",
            }
        elif edge.relationship == "mutually_exclusive":
            return {
                "query": f"P({event_a} within {days} days | {event_b} occurred)",
                "probability": 0.0,
                "method": "mutually exclusive: if B occurred, A cannot",
            }
        else:
            # direct empirical estimate is available in the right direction
            if edge.event_a == event_b and edge.event_b == event_a:
                pass
            if (event_b, event_a) == (edge.event_a, edge.event_b):
                p_a_given_b = edge.p_a_given_b
            elif (event_a, event_b) == (edge.event_a, edge.event_b):
                p_a_given_b = edge.p_b_given_a
            else:
                p_a_given_b = None

            if p_a_given_b is not None:
                return {
                    "query": f"P({event_a} within {days} days | {event_b} occurred)",
                    "probability": p_a_given_b,
                    "method": f"direct empirical estimate over a {edge.window_days}-day "
                              f"post-trigger window"
                              + ("" if edge.window_days == days else " (window differs from request; treat as approximate)"),
                }
            else:
                # shouldn't normally hit this branch given symmetric lookup, but
                # fall back to Bayes' theorem using baseline rates as a safety net
                p_b = edge.p_b_baseline if event_b == edge.event_b else edge.p_a_baseline
                p_b_given_a = edge.p_b_given_a
                p_a_given_b_bayes = (p_b_given_a * p_a) / p_b if p_b > 0 else p_a
                return {
                    "query": f"P({event_a} within {days} days | {event_b} occurred)",
                    "probability": min(1.0, p_a_given_b_bayes),
                    "method": "derived via Bayes' theorem from the opposite-direction "
                              "empirical estimate",
                }

    def p_union(self, event_ids: list, days=None) -> dict:
        """P(at least one of the given events occurs within `days`).
        Uses exact inclusion-exclusion for <=4 events (2^n - 1 terms is still cheap);
        for larger sets, uses the independence-based complement approximation:
        P(union) ~ 1 - prod(1 - P(each)), which is exact under independence and
        a reasonable approximation otherwise, with a caveat noted for detected
        dependencies within the set."""
        for eid in event_ids:
            self._check_event(eid)
        days = days or self.window_days_default
        n = len(event_ids)

        probs = {eid: self.p_single(eid, days)["probability"] for eid in event_ids}

        # flag if any pair within the set has a detected dependency, since that
        # affects accuracy of the approximation
        dependent_pairs = [
            (a, b) for a, b in combinations(event_ids, 2)
            if self.relationship(a, b) != "independent"
        ]

        if n <= 4 and not dependent_pairs:
            # exact inclusion-exclusion under independence
            prob_none = 1.0
            for eid in event_ids:
                prob_none *= (1 - probs[eid])
            p_at_least_one = 1 - prob_none
            method = "exact inclusion-exclusion (all pairs independent)"
        else:
            prob_none = 1.0
            for eid in event_ids:
                prob_none *= (1 - probs[eid])
            p_at_least_one = 1 - prob_none
            method = "independence-based approximation: 1 - prod(1 - P(each))"
            if dependent_pairs:
                method += (f" [CAVEAT: {len(dependent_pairs)} pair(s) in this set have a "
                          f"detected statistical dependency ({dependent_pairs[:3]}...); "
                          f"true probability may differ from this approximation]")

        return {
            "query": f"P(at least one of {event_ids} occurs within {days} days)",
            "probability": p_at_least_one,
            "individual_probabilities": probs,
            "dependent_pairs_in_set": dependent_pairs,
            "method": method,
        }


if __name__ == "__main__":
    from ingestion import from_csv
    from features import extract_all_features
    from distribution_fit import fit_all_events
    from dependency import discover_dependencies

    result = from_csv("synthetic_event_log.csv")
    feats = extract_all_features(result)
    models = fit_all_events(feats)
    edges, mat = discover_dependencies(feats, result.period_start, result.period_end)

    engine = InferenceEngine(models, edges)

    print("--- Single event query ---")
    print(engine.p_single("event_070", days=30))

    print("\n--- Joint query (known dependent pair) ---")
    print(engine.p_joint("event_070", "event_071", days=3))

    print("\n--- Conditional query ---")
    print(engine.p_conditional("event_071", "event_070", days=3))

    print("\n--- Union query ---")
    print(engine.p_union(["event_000", "event_005", "event_010"], days=14))
