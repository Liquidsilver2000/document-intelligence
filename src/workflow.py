"""Deterministic app settings, result filters, and export helpers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "n_documents": 900,
    "confidence_cutoff": 0.60,
    "workflow": "1 · Inputs",
    "result_filter": "Review at current cutoff",
    "selected_document": None,
}
RESULT_FILTERS = [
    "All test documents",
    "Review at current cutoff",
    "Automatically accepted",
    "Misclassified",
    "Ambiguous dates",
    "Missing target fields",
]


def reset_settings() -> dict[str, Any]:
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    base = reset_settings() if reference is None else reference
    labels = {
        "seed": "random seed",
        "n_documents": "document count",
        "confidence_cutoff": "confidence cutoff",
    }
    changes = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "n_documents":
                before = f"{before:,} documents"
                after = f"{after:,} documents"
            elif key == "confidence_cutoff":
                before = f"{before:.2f}"
                after = f"{after:.2f}"
            changes.append(f"{label}: {before} → {after}")
    return changes


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if filter_name == "All test documents":
        return results.copy()
    if filter_name == "Review at current cutoff":
        return results.loc[results["route"] == "review"].copy()
    if filter_name == "Automatically accepted":
        return results.loc[results["route"] == "automatic"].copy()
    if filter_name == "Misclassified":
        return results.loc[~results["class_correct"]].copy()
    if filter_name == "Ambiguous dates":
        return results.loc[results["date_status"] == "ambiguous"].copy()
    if filter_name == "Missing target fields":
        missing = results[["date_normalized", "total_normalized", "reference_normalized"]] == ""
        return results.loc[missing.any(axis=1)].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    ordered = [
        "document_id",
        "split",
        "template_family",
        "true_class",
        "predicted_class",
        "baseline_class",
        "confidence",
        "route",
        "review_reason",
        "class_correct",
        "date_normalized",
        "extracted_date",
        "date_status",
        "date_exact",
        "total_normalized",
        "extracted_total",
        "total_status",
        "total_exact",
        "reference_normalized",
        "extracted_reference",
        "reference_status",
        "reference_exact",
        "text",
    ]
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.8f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    payload = {
        "project": "Document Intelligence",
        "data_kind": "fictional invoices, letters, and statements",
        "settings": settings,
        "split": "four training and two held-out template families per class",
        "model": "word/bigram TF-IDF plus balanced logistic regression; training templates only",
        "confidence_rule": "automatic when maximum class probability meets the cutoff; otherwise review",
        "date_rule": "numeric dates with both components ≤12 are ambiguous and not guessed",
        "field_scoring": (
            "exact match after normalization; missing truth and missing extraction both normalize to empty"
        ),
        "baseline": "deterministic keyword counts on identical held-out documents",
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
