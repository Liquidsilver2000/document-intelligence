"""Settings, filters, CSV/JSON exports, and reset correctness."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def test_reset_returns_independent_default_copy():
    changed = reset_settings()
    changed["seed"] = 99
    assert reset_settings() == DEFAULT_SETTINGS
    assert DEFAULT_SETTINGS["seed"] == 42
    assert DEFAULT_SETTINGS["confidence_cutoff"] == 0.60


def test_settings_changes_describe_all_changes():
    current = {"seed": 7, "n_documents": 1080, "confidence_cutoff": 0.85}
    assert settings_changes(current) == [
        "random seed: 42 → 7",
        "document count: 900 documents → 1,080 documents",
        "confidence cutoff: 0.60 → 0.85",
    ]


def test_unchanged_settings_have_no_change_message():
    assert settings_changes(reset_settings()) == []


def test_all_documents_filter(routed60):
    filtered = filter_results(routed60, "All test documents")
    assert len(filtered) == 300
    assert filtered is not routed60


def test_review_and_automatic_filters_are_complements(routed60):
    review = filter_results(routed60, "Review at current cutoff")
    automatic = filter_results(routed60, "Automatically accepted")
    assert len(review) == 86
    assert len(automatic) == 214
    assert len(review) + len(automatic) == len(routed60)
    assert (review["route"] == "review").all()
    assert (automatic["route"] == "automatic").all()


def test_misclassified_filter(routed60):
    filtered = filter_results(routed60, "Misclassified")
    assert not filtered["class_correct"].any()
    assert len(filtered) == (~routed60["class_correct"]).sum()


def test_ambiguous_date_filter(routed60):
    filtered = filter_results(routed60, "Ambiguous dates")
    assert (filtered["date_status"] == "ambiguous").all()
    assert len(filtered) == (routed60["date_status"] == "ambiguous").sum()


def test_missing_field_filter(routed60):
    filtered = filter_results(routed60, "Missing target fields")
    expected = (routed60[["date_normalized", "total_normalized", "reference_normalized"]] == "").any(axis=1)
    assert len(filtered) == expected.sum()
    assert (filtered[["date_normalized", "total_normalized", "reference_normalized"]] == "").any(axis=1).all()


def test_unknown_filter_is_rejected(routed60):
    with pytest.raises(ValueError, match="Unknown result filter"):
        filter_results(routed60, "Not a filter")


def test_csv_round_trip_has_filtered_rows_and_plain_text(routed60):
    review = filter_results(routed60, "Review at current cutoff")
    exported = pd.read_csv(io.BytesIO(results_to_csv(review)))
    assert len(exported) == 86
    assert exported["document_id"].tolist() == review["document_id"].tolist()
    assert exported["text"].tolist() == review["text"].tolist()
    assert "extracted_date" in exported
    assert "confidence" in exported


def test_empty_csv_keeps_header(routed60):
    exported = pd.read_csv(io.BytesIO(results_to_csv(routed60.iloc[0:0])))
    assert exported.empty
    assert "document_id" in exported
    assert "text" in exported


def test_csv_missing_required_column_is_rejected(routed60):
    with pytest.raises(ValueError, match="missing columns"):
        results_to_csv(routed60.drop(columns="confidence"))


def test_json_round_trip_preserves_reproducible_settings():
    settings = {"seed": 42, "n_documents": 900, "confidence_cutoff": 0.60}
    payload = json.loads(settings_to_json(settings))
    assert payload["project"] == "Document Intelligence"
    assert payload["settings"] == settings
    assert "held-out template families" in payload["split"]
    assert "not guessed" in payload["date_rule"]
    assert "missing truth" in payload["field_scoring"]
