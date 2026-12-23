"""Synthetic corpus, schema, variation, and split checks."""

from __future__ import annotations

import pandas as pd
import pytest

from data.generate_data import CLASSES, generate_documents
from src.preprocessing import REQUIRED_COLUMNS


def test_generation_is_reproducible(documents):
    repeated = generate_documents(seed=42, n_documents=900)
    pd.testing.assert_frame_equal(documents, repeated)


def test_seed_changes_content_but_not_document_ids(documents):
    changed = generate_documents(seed=43, n_documents=900)
    assert documents["document_id"].equals(changed["document_id"])
    assert not documents["text"].equals(changed["text"])


def test_default_schema_and_balanced_classes(documents):
    assert len(documents) == 900
    assert set(REQUIRED_COLUMNS).issubset(documents.columns)
    assert documents["document_id"].is_unique
    assert documents["document_id"].str.fullmatch(r"DOC-\d{5}").all()
    assert documents["true_class"].value_counts().to_dict() == {
        "invoice": 300,
        "letter": 300,
        "statement": 300,
    }
    assert not documents.isna().any().any()


def test_six_template_families_per_class(documents):
    counts = documents.groupby("true_class")["template_family"].nunique()
    assert counts.to_dict() == {"invoice": 6, "letter": 6, "statement": 6}
    family_sizes = documents.groupby("template_family").size()
    assert len(family_sizes) == 18
    assert (family_sizes == 50).all()


def test_template_families_are_strictly_disjoint(documents):
    train = set(documents.loc[documents["split"] == "train", "template_family"])
    test = set(documents.loc[documents["split"] == "test", "template_family"])
    assert train.isdisjoint(test)
    assert len(train) == 12
    assert len(test) == 6
    assert all(family.endswith(("t05", "t06")) for family in test)


def test_train_test_sizes_and_class_balance(documents):
    assert documents["split"].value_counts().to_dict() == {"train": 600, "test": 300}
    counts = documents.groupby(["split", "true_class"]).size()
    assert all(
        counts.loc[(split, label)] == (200 if split == "train" else 100)
        for split in ("train", "test")
        for label in CLASSES
    )


def test_currency_date_and_whitespace_variation(documents):
    assert documents["currency"].nunique() == 3
    assert documents["date_style"].nunique() == 5
    assert documents["whitespace_style"].nunique() == 4
    assert documents["total_raw"].str.contains(",", regex=False).any()
    assert documents["total_raw"].str.contains("€", regex=False).any()
    assert documents["total_raw"].str.contains("£", regex=False).any()
    assert documents["text"].str.contains("\u00a0", regex=False).any()
    assert documents["text"].str.contains("  ", regex=False).any()


def test_missing_fields_are_explicit_and_consistent(documents):
    for field in ("date", "total", "reference"):
        missing = documents[f"{field}_missing"]
        assert missing.sum() > 0
        assert (documents.loc[missing, f"{field}_normalized"] == "").all()
        assert documents.loc[~missing, f"{field}_normalized"].ne("").all()
        assert documents.loc[missing, "text"].str.contains("not", case=False).all()


def test_reference_truth_is_uppercase(documents):
    present = documents["reference_normalized"] != ""
    normalized = documents.loc[present, "reference_normalized"]
    assert normalized.str.upper().equals(normalized)
    assert normalized.str.match(r"(INV|LTR|ST)[-/]\d{4}[-/]\d{5}").all()


@pytest.mark.parametrize("seed", [0, 1_000_000])
def test_invalid_seed_is_rejected(seed):
    with pytest.raises(ValueError, match="seed must be between"):
        generate_documents(seed=seed)


@pytest.mark.parametrize("size", [179, 20_001])
def test_invalid_dataset_size_is_rejected(size):
    with pytest.raises(ValueError, match="n_documents must be between"):
        generate_documents(n_documents=size)


def test_documents_contain_no_remote_links_or_email_addresses(documents):
    assert not documents["text"].str.contains(r"https?://", regex=True).any()
    assert not documents["text"].str.contains(r"\b[^\s]+@[^\s]+\b", regex=True).any()
