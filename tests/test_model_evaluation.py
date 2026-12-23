"""Independent model, baseline, threshold, and field metric checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from src.evaluation import (
    class_metrics,
    confusion_table,
    field_metrics,
    scenario_table,
    threshold_metrics,
)
from src.model import fit_document_model, keyword_baseline, routed_documents


def test_model_run_is_reproducible(documents, run):
    repeated = fit_document_model(documents, seed=42)
    pd.testing.assert_frame_equal(run.test_documents, repeated.test_documents)
    assert run.vectorizer.vocabulary_ == repeated.vectorizer.vocabulary_
    assert run.vocabulary_size == repeated.vocabulary_size


def test_model_has_no_template_overlap_and_uses_training_vocabulary(documents, run):
    train = documents.loc[documents["split"] == "train"]
    test = documents.loc[documents["split"] == "test"]
    assert set(train["template_family"]).isdisjoint(test["template_family"])
    assert "remit" in test.iloc[0]["text"].lower() or "remit" in " ".join(test["text"].head(50)).lower()
    assert "remit" not in run.vectorizer.vocabulary_
    assert run.train_documents == 600
    assert len(run.test_documents) == 300


def test_keyword_baseline_matches_independent_counts():
    texts = pd.Series(
        [
            "invoice invoice tax payment",
            "dear customer sincerely regards",
            "statement balance balance activity",
            "unrelated words",
        ]
    )
    assert keyword_baseline(texts).tolist() == ["invoice", "letter", "statement", "invoice"]


def test_overall_macro_f1_matches_independent_calculation(routed60):
    metrics = threshold_metrics(routed60, 0.60)
    expected = f1_score(routed60["true_class"], routed60["predicted_class"], average="macro")
    assert metrics["overall_macro_f1"] == expected


def test_confusion_matrix_matches_independent_calculation(routed60):
    actual = confusion_table(routed60)
    expected = confusion_matrix(
        routed60["true_class"], routed60["predicted_class"], labels=["invoice", "letter", "statement"]
    )
    np.testing.assert_array_equal(actual.to_numpy(), expected)
    assert actual.to_numpy().sum() == len(routed60)


def test_threshold_metrics_match_independent_counts(routed60):
    metrics = threshold_metrics(routed60, 0.60)
    automatic = routed60["confidence"] >= 0.60
    accepted = routed60.loc[automatic]
    assert metrics["accepted"] == int(automatic.sum()) == 214
    assert metrics["review"] == int((~automatic).sum()) == 86
    assert metrics["automatic_coverage"] == automatic.mean()
    assert metrics["accepted_accuracy"] == (accepted["predicted_class"] == accepted["true_class"]).mean()
    assert metrics["field_macro_exact"] == np.mean(
        [routed60[f"{field}_exact"].mean() for field in ("date", "total", "reference")]
    )


def test_higher_cutoff_cannot_expand_automatic_set(run):
    low = routed_documents(run, 0.60)
    high = routed_documents(run, 0.85)
    low_auto = set(low.loc[low["route"] == "automatic", "document_id"])
    high_auto = set(high.loc[high["route"] == "automatic", "document_id"])
    assert high_auto <= low_auto
    assert (low["route"] == "automatic").sum() == 214
    assert (high["route"] == "automatic").sum() == 41
    pd.testing.assert_series_equal(low["confidence"], high["confidence"])


def test_cutoff_does_not_change_predictions_or_fields(run):
    low = routed_documents(run, 0.60)
    high = routed_documents(run, 0.85)
    pd.testing.assert_series_equal(low["predicted_class"], high["predicted_class"])
    for field in ("date", "total", "reference"):
        pd.testing.assert_series_equal(low[f"extracted_{field}"], high[f"extracted_{field}"])
        assert low[f"{field}_exact"].mean() == high[f"{field}_exact"].mean()


@pytest.mark.parametrize("cutoff", [0.49, 0.96])
def test_invalid_cutoff_is_rejected(run, cutoff):
    with pytest.raises(ValueError, match="confidence_cutoff must be between"):
        routed_documents(run, cutoff)


def test_no_accepted_documents_returns_nan_accuracy(run):
    frame = run.test_documents.copy()
    frame["route"] = "review"
    metrics = threshold_metrics(frame, 0.95)
    assert metrics["accepted"] == 0
    assert metrics["review"] == len(frame)
    assert metrics["automatic_coverage"] == 0
    assert np.isnan(metrics["accepted_accuracy"])


def test_field_metrics_separate_present_and_missing_truth(routed60):
    metrics = field_metrics(routed60).set_index("field")
    for field in ("date", "total", "reference"):
        truth = routed60[f"{field}_normalized"]
        exact = routed60[f"{field}_exact"]
        present = truth != ""
        assert metrics.loc[field, "exact_match_all"] == exact.mean()
        assert metrics.loc[field, "present_support"] == present.sum()
        assert metrics.loc[field, "present_only_exact"] == exact.loc[present].mean()
        assert metrics.loc[field, "missing_support"] == (~present).sum()
        assert metrics.loc[field, "missing_correct"] == exact.loc[~present].mean()


def test_missing_truth_and_missing_extraction_is_an_exact_match(run):
    missing = run.test_documents["date_normalized"] == ""
    assert (run.test_documents.loc[missing, "extracted_date"] == "").all()
    assert run.test_documents.loc[missing, "date_exact"].all()


def test_class_metrics_have_complete_support(routed60):
    metrics = class_metrics(routed60)
    assert metrics["class"].tolist() == ["invoice", "letter", "statement"]
    assert metrics["support"].tolist() == [100, 100, 100]
    assert metrics[["precision", "recall", "f1"]].apply(lambda column: column.between(0, 1)).all().all()


def test_scenario_table_has_cutoffs_and_identical_condition_baseline(run):
    scenarios = scenario_table(run, 0.60)
    assert scenarios["method"].tolist() == [
        "TF-IDF logistic · cutoff 0.60",
        "TF-IDF logistic · cutoff 0.85",
        "Keyword-count baseline",
    ]
    test = run.test_documents
    expected_baseline = f1_score(test["true_class"], test["baseline_class"], average="macro")
    assert scenarios.iloc[2]["overall_macro_f1"] == expected_baseline
    assert scenarios.iloc[0]["overall_macro_f1"] == scenarios.iloc[1]["overall_macro_f1"]
    assert np.isnan(scenarios.iloc[2]["automatic_coverage"])
    assert np.isnan(scenarios.iloc[2]["accepted"])
    assert np.isnan(scenarios.iloc[2]["review"])


def test_ambiguous_dates_are_visible_evaluation_failures(run):
    ambiguous = run.test_documents["date_status"] == "ambiguous"
    assert ambiguous.sum() > 0
    assert (run.test_documents.loc[ambiguous, "extracted_date"] == "").all()
    assert run.test_documents.loc[ambiguous, "date_normalized"].ne("").all()
    assert not run.test_documents.loc[ambiguous, "date_exact"].any()
