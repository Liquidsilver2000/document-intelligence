"""Validation, plain-text annotation, and deterministic field extraction rules."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation

import pandas as pd

TEXT_COLUMN = "text"
TRUTH_COLUMNS = [
    "true_class",
    "date_normalized",
    "total_normalized",
    "reference_normalized",
]
REQUIRED_COLUMNS = ["document_id", "template_family", "split", "text", *TRUTH_COLUMNS]
FIELD_NAMES = ["date", "total", "reference"]
DATE_LABELS = [
    "Invoice date",
    "Date issued",
    "Billing date",
    "Charge date",
    "Written on",
    "Decision date",
    "Issued on",
    "Dated",
    "Statement date",
    "Summary date",
    "Period ending",
    "Date of statement",
    "Generated on",
    "Summary issued",
    "Issued",
    "Date",
]
TOTAL_LABELS = [
    "Total due",
    "Amount due",
    "Grand total",
    "Balance due",
    "Total payable",
    "Please pay",
    "Requested amount",
    "Approved amount",
    "Fee total",
    "Amount",
    "Requested total",
    "Amount requested",
    "Closing balance",
    "New balance",
    "Ending balance",
    "Balance at close",
    "Final balance",
]
REFERENCE_LABELS = [
    "Invoice number",
    "Invoice",
    "Ref",
    "Document",
    "Number",
    "Reference",
    "Letter ID",
    "Correspondence ref",
    "Reference code",
    "Statement ID",
    "Statement number",
    "Statement",
    "Account ref",
    "Statement ref",
]
MONTH_FORMATS = ["%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%d %b %Y"]


@dataclass(frozen=True)
class FieldExtraction:
    raw: str
    normalized: str
    status: str
    start: int = -1
    end: int = -1


def validate_documents(documents: pd.DataFrame) -> None:
    missing = set(REQUIRED_COLUMNS).difference(documents.columns)
    if missing:
        raise ValueError(f"Missing document columns: {sorted(missing)}")
    if documents["document_id"].duplicated().any():
        raise ValueError("document_id values must be unique")
    if documents["text"].isna().any() or (documents["text"].str.strip() == "").any():
        raise ValueError("Every document must contain non-empty text")
    train = set(documents.loc[documents["split"] == "train", "template_family"])
    test = set(documents.loc[documents["split"] == "test", "template_family"])
    overlap = train.intersection(test)
    if overlap:
        raise ValueError(f"Template families leak across train/test: {sorted(overlap)}")
    if not train or not test:
        raise ValueError("Both train and test template families are required")


def normalize_model_text(text: str) -> str:
    """Normalize whitespace only; simulator truth and identifiers never become labels."""
    return " ".join(text.split())


def classification_text(text: str) -> str:
    """Remove class-coded reference identifiers before fitting or scoring text features."""
    normalized = normalize_model_text(text)
    return re.sub(
        r"(?:INV|LTR|ST)[-/]\d{2,4}[-/]\d{3,}",
        " referencecode ",
        normalized,
        flags=re.IGNORECASE,
    )


def label_pattern(labels: list[str]) -> str:
    alternatives = [r"\s+".join(re.escape(part) for part in label.split()) for label in labels]
    return "(?:" + "|".join(sorted(alternatives, key=len, reverse=True)) + ")"


def labeled_value(text: str, labels: list[str]) -> tuple[str, int, int] | None:
    pattern = rf"(?im)^\s*{label_pattern(labels)}\s*:\s*([^\r\n]+)"
    match = re.search(pattern, text)
    if not match:
        return None
    raw_with_space = match.group(1)
    leading = len(raw_with_space) - len(raw_with_space.lstrip())
    trailing = len(raw_with_space) - len(raw_with_space.rstrip())
    start = match.start(1) + leading
    end = match.end(1) - trailing
    return text[start:end], start, end


def normalize_date(raw: str) -> tuple[str, str]:
    value = " ".join(raw.strip().split())
    numeric = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", value)
    if numeric:
        first, second, year = (int(part) for part in numeric.groups())
        if first <= 12 and second <= 12:
            return "", "ambiguous"
        if first > 12 and second <= 12:
            day, month = first, second
        elif second > 12 and first <= 12:
            month, day = first, second
        else:
            return "", "invalid"
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d"), "extracted"
        except ValueError:
            return "", "invalid"
    for pattern in MONTH_FORMATS:
        try:
            return datetime.strptime(value, pattern).strftime("%Y-%m-%d"), "extracted"
        except ValueError:
            continue
    return "", "invalid"


def normalize_total(raw: str) -> tuple[str, str]:
    value = raw.strip()
    currency_match = re.search(r"\b(USD|EUR|GBP)\b", value, flags=re.IGNORECASE)
    symbols = {"$": "USD", "€": "EUR", "£": "GBP"}
    currency = currency_match.group(1).upper() if currency_match else ""
    if not currency:
        currency = next((code for symbol, code in symbols.items() if symbol in value), "")
    number = re.sub(r"[^0-9,.-]", "", value)
    if not number or not re.search(r"\d", number):
        return "", "invalid"
    if "." in number and "," in number:
        if number.rfind(",") > number.rfind("."):
            number = number.replace(".", "").replace(",", ".")
        else:
            number = number.replace(",", "")
    elif "," in number:
        if re.search(r",\d{2}$", number):
            number = number.replace(".", "").replace(",", ".")
        else:
            number = number.replace(",", "")
    elif number.count(".") > 1 or (number.count(".") == 1 and not re.search(r"\.\d{2}$", number)):
        number = number.replace(".", "")
    try:
        amount = Decimal(number).quantize(Decimal("0.01"))
    except InvalidOperation:
        return "", "invalid"
    normalized = f"{currency} {amount:.2f}".strip()
    return normalized, "extracted"


def normalize_reference(raw: str) -> tuple[str, str]:
    match = re.search(r"(?:INV|LTR|ST)[-/]\d{2,4}[-/]\d{3,}", raw, flags=re.IGNORECASE)
    if not match:
        return "", "invalid"
    return match.group(0).upper(), "extracted"


def extract_one(text: str, field: str) -> FieldExtraction:
    labels = {"date": DATE_LABELS, "total": TOTAL_LABELS, "reference": REFERENCE_LABELS}[field]
    found = labeled_value(text, labels)
    if not found:
        return FieldExtraction("", "", "missing")
    raw, start, end = found
    placeholder = " ".join(raw.strip().lower().split())
    if placeholder in {"", "[not supplied]", "n/a", "none", "null"}:
        return FieldExtraction(raw, "", "missing", start, end)
    normalizers = {"date": normalize_date, "total": normalize_total, "reference": normalize_reference}
    normalized, status = normalizers[field](raw)
    return FieldExtraction(raw, normalized, status, start, end)


def extract_fields(text: str) -> dict[str, FieldExtraction]:
    return {field: extract_one(text, field) for field in FIELD_NAMES}


def annotate_document(text: str, fields: dict[str, FieldExtraction]) -> str:
    """Insert visible field markers while retaining plain text; never create HTML."""
    annotated = text
    spans = sorted(
        (field for field in fields.values() if field.start >= 0 and field.end > field.start),
        key=lambda field: field.start,
        reverse=True,
    )
    names = {id(fields[field]): field.upper() for field in FIELD_NAMES}
    for extraction in spans:
        name = names[id(extraction)]
        raw = annotated[extraction.start : extraction.end]
        replacement = f"【{name}】{raw}【/{name}】"
        annotated = annotated[: extraction.start] + replacement + annotated[extraction.end :]
    return annotated


def document_preview(text: str, length: int = 120) -> str:
    normalized = normalize_model_text(text)
    return normalized if len(normalized) <= length else normalized[: length - 1] + "…"
