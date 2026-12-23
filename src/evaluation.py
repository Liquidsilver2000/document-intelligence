"""Classification, confidence-routing, field, and baseline evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from data.generate_data import CLASSES
from src.model import DocumentRun, routed_documents
from src.preprocessing import FIELD_NAMES


def threshold_metrics(documents: pd.DataFrame, cutoff: float) -> dict[str, float | int]:
    automatic = documents["route"] == "automatic"
    accepted = documents.loc[automatic]
    exact = {field: float(documents[f"{field}_exact"].mean()) for field in FIELD_NAMES}
    return {
        "cutoff": cutoff,
        "automatic_coverage": float(automatic.mean()),
        "accepted_accuracy": float(accepted["class_correct"].mean()) if len(accepted) else float("nan"),
        "overall_macro_f1": float(
            f1_score(documents["true_class"], documents["predicted_class"], average="macro")
        ),
        "date_exact": exact["date"],
        "total_exact": exact["total"],
        "reference_exact": exact["reference"],
        "field_macro_exact": float(np.mean(list(exact.values()))),
        "accepted": int(automatic.sum()),
        "review": int((~automatic).sum()),
    }


def scenario_table(run: DocumentRun, current_cutoff: float) -> pd.DataFrame:
    rows = []
    for cutoff in sorted({0.60, 0.85, current_cutoff}):
        metrics = threshold_metrics(routed_documents(run, cutoff), cutoff)
        rows.append({"method": f"TF-IDF logistic · cutoff {cutoff:.2f}", **metrics})
    test = run.test_documents
    rows.append(
        {
            "method": "Keyword-count baseline",
            "cutoff": float("nan"),
            "automatic_coverage": float("nan"),
            "accepted_accuracy": float("nan"),
            "overall_macro_f1": float(f1_score(test["true_class"], test["baseline_class"], average="macro")),
            "date_exact": float("nan"),
            "total_exact": float("nan"),
            "reference_exact": float("nan"),
            "field_macro_exact": float("nan"),
            "accepted": float("nan"),
            "review": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def field_metrics(documents: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in FIELD_NAMES:
        truth = documents[f"{field}_normalized"]
        exact = documents[f"{field}_exact"]
        present = truth != ""
        missing = ~present
        rows.append(
            {
                "field": field,
                "exact_match_all": float(exact.mean()),
                "present_support": int(present.sum()),
                "present_only_exact": float(exact.loc[present].mean()) if present.any() else float("nan"),
                "missing_support": int(missing.sum()),
                "missing_correct": float(exact.loc[missing].mean()) if missing.any() else float("nan"),
                "ambiguous": int((documents[f"{field}_status"] == "ambiguous").sum()),
                "invalid": int((documents[f"{field}_status"] == "invalid").sum()),
            }
        )
    return pd.DataFrame(rows)


def class_metrics(documents: pd.DataFrame) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        documents["true_class"],
        documents["predicted_class"],
        labels=CLASSES,
        zero_division=0,
    )
    return pd.DataFrame(
        {"class": CLASSES, "precision": precision, "recall": recall, "f1": f1, "support": support}
    )


def confusion_table(documents: pd.DataFrame, prediction_column: str = "predicted_class") -> pd.DataFrame:
    matrix = confusion_matrix(documents["true_class"], documents[prediction_column], labels=CLASSES)
    return pd.DataFrame(matrix, index=CLASSES, columns=CLASSES)


def baseline_macro_f1(documents: pd.DataFrame) -> float:
    return float(f1_score(documents["true_class"], documents["baseline_class"], average="macro"))
