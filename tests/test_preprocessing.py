"""Extraction rules, ambiguous inputs, and plain-text safety checks."""

from __future__ import annotations

import pytest

from src.preprocessing import (
    annotate_document,
    classification_text,
    document_preview,
    extract_fields,
    normalize_date,
    normalize_total,
    validate_documents,
)


def test_validation_rejects_template_leakage(documents):
    changed = documents.copy()
    changed.loc[changed.index[0], "split"] = "train"
    changed.loc[changed.index[1], "split"] = "test"
    changed.loc[changed.index[1], "template_family"] = changed.iloc[0]["template_family"]
    with pytest.raises(ValueError, match="leak across train/test"):
        validate_documents(changed)


def test_validation_rejects_duplicate_ids(documents):
    changed = documents.copy()
    changed.loc[changed.index[1], "document_id"] = changed.iloc[0]["document_id"]
    with pytest.raises(ValueError, match="must be unique"):
        validate_documents(changed)


def test_validation_rejects_missing_columns(documents):
    with pytest.raises(ValueError, match="Missing document columns"):
        validate_documents(documents.drop(columns="text"))


def test_validation_rejects_empty_document_text(documents):
    changed = documents.copy()
    changed.loc[changed.index[0], "text"] = "  "
    with pytest.raises(ValueError, match="non-empty text"):
        validate_documents(changed)


def test_classification_removes_class_coded_reference_identifiers():
    text = "Invoice INV-2025-00001 and LTR/2025/00002 and ST-2025-00003"
    cleaned = classification_text(text)
    assert "INV-2025" not in cleaned
    assert "LTR/2025" not in cleaned
    assert "ST-2025" not in cleaned
    assert cleaned.count("referencecode") == 3
    assert "Invoice" in cleaned


@pytest.mark.parametrize("raw", ["03/04/2025", "12/11/2025", "01/01/2026"])
def test_ambiguous_numeric_dates_are_not_guessed(raw):
    normalized, status = normalize_date(raw)
    assert normalized == ""
    assert status == "ambiguous"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("15/04/2025", "2025-04-15"),
        ("04/15/2025", "2025-04-15"),
        ("2025-04-15", "2025-04-15"),
        ("15 April 2025", "2025-04-15"),
        ("April 15, 2025", "2025-04-15"),
        ("15 Apr 2025", "2025-04-15"),
    ],
)
def test_unambiguous_dates_normalize_to_iso(raw, expected):
    assert normalize_date(raw) == (expected, "extracted")


def test_invalid_numeric_date_is_rejected():
    assert normalize_date("13/13/2025") == ("", "invalid")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$1,234.56", "USD 1234.56"),
        ("USD 1234.56", "USD 1234.56"),
        ("1,234.56 USD", "USD 1234.56"),
        ("€1.234,56", "EUR 1234.56"),
        ("£1,234.56", "GBP 1234.56"),
        ("EUR 1234.56", "EUR 1234.56"),
        ("USD 1,234", "USD 1234.00"),
    ],
)
def test_currency_separators_normalize(raw, expected):
    assert normalize_total(raw) == (expected, "extracted")


def test_duplicate_totals_use_labeled_total_not_decoys():
    text = (
        "Previous balance: USD 900.00\n"
        "Subtotal: USD 1,000.00\n"
        "Tax: USD 100.00\n"
        "Total due: USD 1,100.00\n"
        "Opening balance: USD 800.00"
    )
    fields = extract_fields(text)
    assert fields["total"].normalized == "USD 1100.00"
    assert fields["total"].raw == "USD 1,100.00"


def test_missing_labels_and_whitespace_placeholders_are_missing():
    assert all(item.status == "missing" for item in extract_fields("No labeled fields").values())
    fields = extract_fields("Date:\t[not  supplied]\nTotal due: [not\tsupplied]")
    assert fields["date"].status == "missing"
    assert fields["total"].status == "missing"
    assert fields["date"].normalized == ""
    assert fields["total"].normalized == ""


def test_reference_extraction_normalizes_case():
    fields = extract_fields("Reference: ltr/2025/00042")
    assert fields["reference"].normalized == "LTR/2025/00042"
    assert fields["reference"].status == "extracted"


def test_plain_text_annotation_preserves_untrusted_text_without_html_encoding():
    text = "Date: 2025-01-02\n<script>alert('x')</script>\nTotal due: USD 10.00"
    annotated = annotate_document(text, extract_fields(text))
    assert "【DATE】2025-01-02【/DATE】" in annotated
    assert "【TOTAL】USD 10.00【/TOTAL】" in annotated
    assert "<script>alert('x')</script>" in annotated
    assert "&lt;script&gt;" not in annotated
    assert "<mark" not in annotated


def test_annotation_uses_original_offsets_for_all_fields():
    text = "Reference: INV-2025-00001\nInvoice date: 2025-01-02\nTotal due: $10.00"
    fields = extract_fields(text)
    annotated = annotate_document(text, fields)
    for name in ("REFERENCE", "DATE", "TOTAL"):
        assert f"【{name}】" in annotated
        assert f"【/{name}】" in annotated


def test_document_preview_normalizes_whitespace_and_bounds_length():
    preview = document_preview("A  long\n" + "x" * 200, length=100)
    assert "\n" not in preview
    assert "  " not in preview
    assert len(preview) == 100
    assert preview.endswith("…")
