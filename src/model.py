"""TF-IDF classification, keyword baseline, confidence, and rule extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data.generate_data import CLASSES
from src.preprocessing import classification_text, extract_fields, normalize_model_text, validate_documents

BASELINE_KEYWORDS = {
    "invoice": ["invoice", "billing", "payment", "subtotal", "tax", "charge"],
    "letter": ["letter", "dear", "sincerely", "regards", "correspondence", "request"],
    "statement": ["statement", "balance", "summary", "activity", "transactions", "account"],
}


@dataclass
class DocumentRun:
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    test_documents: pd.DataFrame
    vocabulary_size: int
    train_documents: int


def keyword_baseline(texts: pd.Series) -> np.ndarray:
    """Transparent deterministic keyword-count baseline on the same test documents."""
    predictions = []
    for text in texts:
        normalized = normalize_model_text(text).lower()
        scores = {
            label: sum(normalized.count(keyword) for keyword in keywords)
            for label, keywords in BASELINE_KEYWORDS.items()
        }
        predictions.append(max(CLASSES, key=lambda label: (scores[label], -CLASSES.index(label))))
    return np.array(predictions)


def fit_document_model(documents: pd.DataFrame, seed: int = 42) -> DocumentRun:
    """Fit transformations on training templates only and score unseen test templates."""
    validate_documents(documents)
    train = documents.loc[documents["split"] == "train"].copy()
    test = documents.loc[documents["split"] == "test"].copy().reset_index(drop=True)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.97,
        max_features=8_000,
        sublinear_tf=True,
    )
    train_text = train["text"].map(classification_text)
    test_text = test["text"].map(classification_text)
    train_matrix = vectorizer.fit_transform(train_text)
    test_matrix = vectorizer.transform(test_text)
    classifier = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1_200,
        random_state=seed,
    )
    classifier.fit(train_matrix, train["true_class"])
    probabilities = classifier.predict_proba(test_matrix)
    best = probabilities.argmax(axis=1)
    test["predicted_class"] = classifier.classes_[best]
    test["confidence"] = probabilities.max(axis=1)
    for index, label in enumerate(classifier.classes_):
        test[f"probability_{label}"] = probabilities[:, index]
    test["baseline_class"] = keyword_baseline(test["text"])
    test["class_correct"] = test["predicted_class"] == test["true_class"]
    extractions = [extract_fields(text) for text in test["text"]]
    for field in ("date", "total", "reference"):
        test[f"extracted_{field}"] = [item[field].normalized for item in extractions]
        test[f"extracted_{field}_raw"] = [item[field].raw for item in extractions]
        test[f"{field}_status"] = [item[field].status for item in extractions]
        test[f"{field}_exact"] = test[f"extracted_{field}"] == test[f"{field}_normalized"]
    return DocumentRun(
        vectorizer=vectorizer,
        classifier=classifier,
        test_documents=test,
        vocabulary_size=len(vectorizer.vocabulary_),
        train_documents=len(train),
    )


def routed_documents(run: DocumentRun, confidence_cutoff: float) -> pd.DataFrame:
    """Apply a decision-only cutoff to cached predictions without refitting."""
    if not 0.5 <= confidence_cutoff <= 0.95:
        raise ValueError("confidence_cutoff must be between 0.50 and 0.95")
    routed = run.test_documents.copy()
    routed["route"] = np.where(routed["confidence"] >= confidence_cutoff, "automatic", "review")
    routed["review_reason"] = np.where(
        routed["route"] == "review",
        "Low class confidence",
        "",
    )
    ambiguous = routed["date_status"] == "ambiguous"
    routed.loc[ambiguous & (routed["route"] == "review"), "review_reason"] += "; ambiguous date"
    routed.loc[ambiguous & (routed["route"] == "automatic"), "review_reason"] = (
        "Automatic class; ambiguous date remains flagged"
    )
    routed["review_reason"] = routed["review_reason"].str.removeprefix("; ")
    return routed
