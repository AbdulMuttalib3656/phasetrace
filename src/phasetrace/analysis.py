from __future__ import annotations


def classify_case(probability, threshold, target):
    predicted = probability >= threshold
    if predicted and target == "escalation":
        return "true_early_warning"
    if predicted and target == "recovery":
        return "recoverable_warning"
    if not predicted and target == "escalation":
        return "missed_escalation"
    return "correct_recovery"


def summarize_failures(predictions):
    out = {}
    for p in predictions:
        k = classify_case(p["probability_escalation"], p.get("threshold", 0.5), p["target"])
        out[k] = out.get(k, 0) + 1
    return out
