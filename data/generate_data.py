"""Generate fictional invoices, letters, and statements with disjoint template families."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["invoice", "letter", "statement"]
FAMILIES_PER_CLASS = 6
TRAIN_FAMILIES = 4


def format_date(value: datetime, style: str, rng: np.random.Generator) -> str:
    if style == "iso":
        return value.strftime("%Y-%m-%d")
    if style == "long":
        return value.strftime("%d %B %Y")
    if style == "month_first":
        return value.strftime("%B %d, %Y")
    if style == "numeric":
        pattern = "%m/%d/%Y" if rng.random() < 0.5 else "%d/%m/%Y"
        return value.strftime(pattern)
    return value.strftime("%d %b %Y")


def amount_style(rng: np.random.Generator) -> tuple[str, str]:
    styles = ["us_symbol", "us_code", "us_suffix", "euro", "pound", "plain_code"]
    style = str(rng.choice(styles))
    currency = {"euro": "EUR", "pound": "GBP"}.get(style, "USD")
    return style, currency


def format_amount(amount: float, style: str, currency: str) -> str:
    if style == "us_symbol":
        return f"${amount:,.2f}"
    if style == "us_code":
        return f"USD {amount:,.2f}"
    if style == "us_suffix":
        return f"{amount:,.2f} USD"
    if style == "plain_code":
        return f"{currency} {amount:.2f}"
    european = f"{amount:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    if style == "euro":
        return f"€{european}"
    if style == "pound":
        return f"£{amount:,.2f}"
    raise ValueError(f"Unknown amount style: {style}")


def apply_whitespace(text: str, style: str) -> str:
    if style == "double_spaces":
        return text.replace(" ", "  ")
    if style == "tab_labels":
        return text.replace(": ", ":\t")
    if style == "nonbreaking":
        return text.replace(" ", "\u00a0")
    return text


def optional(values: dict[str, str], key: str) -> str:
    return values[key] or "[not supplied]"


def build_text(document_class: str, family: int, values: dict[str, str]) -> str:
    """Render one of six layouts per class; families five and six are test-only."""
    date = optional(values, "date")
    total = optional(values, "total")
    reference = optional(values, "reference")
    due = values["due"]
    subtotal = values["subtotal"]
    tax = values["tax"]
    opening = values["opening"]
    name = values["name"]
    if document_class == "invoice":
        layouts = [
            [
                "INVOICE",
                f"Invoice number: {reference}",
                f"Invoice date: {date}",
                f"Due date: {due}",
                f"Bill to: {name}",
                f"Subtotal: {subtotal}",
                f"Tax: {tax}",
                f"Total due: {total}",
                "Payment is due within 14 days.",
            ],
            [
                "Billing notice",
                f"Ref: {reference}",
                f"Issued: {date}",
                f"Customer: {name}",
                f"Amount due: {total}",
                f"Due date: {due}",
                "Thank you for your prompt payment.",
            ],
            [
                "Aster Services",
                f"Document: {reference}",
                f"Date issued: {date}",
                f"Subtotal: {subtotal}",
                f"Tax: {tax}",
                f"Grand total: {total}",
                f"Account: {name}",
                "Questions? Retain this billing record.",
            ],
            [
                "Service reminder",
                f"Invoice: {reference}",
                f"Invoice date: {date}",
                f"Balance due: {total}",
                f"Payment deadline: {due}",
                f"For: {name}",
                "This notice concerns consulting services.",
            ],
            [
                "Services rendered",
                f"Customer account: {name}",
                f"Reference: {reference}",
                f"Billing date: {date}",
                f"Previous charge: {opening}",
                f"Total payable: {total}",
                f"Pay by: {due}",
                "Remit using the account reference.",
            ],
            [
                "Account charge",
                f"Number: {reference}",
                f"Charge date: {date}",
                f"Earlier balance: {opening}",
                f"Please pay: {total}",
                f"Customer: {name}",
                f"Payment deadline: {due}",
                "Keep this charge for your records.",
            ],
        ]
    elif document_class == "letter":
        layouts = [
            [
                "LETTER",
                f"Reference: {reference}",
                f"Date: {date}",
                f"Dear {name},",
                "Regarding your recent request, we confirm the enclosed decision.",
                f"Requested amount: {total}",
                "Sincerely, Aster Support",
            ],
            [
                "Customer correspondence",
                f"Ref: {reference}",
                f"Written on: {date}",
                f"To {name}",
                "We are writing about your service inquiry.",
                f"Approved amount: {total}",
                "Regards, Customer Care",
            ],
            [
                "Notice of decision",
                f"Letter ID: {reference}",
                f"Decision date: {date}",
                f"Dear {name}",
                "This letter explains the outcome of your review.",
                f"Fee total: {total}",
                "Contact us with your reference.",
            ],
            [
                "Service response",
                f"Reference: {reference}",
                f"Date: {date}",
                f"Hello {name}",
                "Thank you for contacting the support team.",
                f"Amount: {total}",
                "Yours faithfully, Response Desk",
            ],
            [
                "Policy update",
                f"Correspondence ref: {reference}",
                f"Issued on: {date}",
                f"Dear {name}",
                "We confirm a change to your requested service arrangement.",
                f"Requested total: {total}",
                "Kind regards, Policy Team",
            ],
            [
                "Account message",
                f"Reference code: {reference}",
                f"Dated: {date}",
                f"To: {name}",
                "This message responds to your recent written request.",
                f"Amount requested: {total}",
                "Regards, Account Support",
            ],
        ]
    elif document_class == "statement":
        layouts = [
            [
                "BANK STATEMENT",
                f"Statement ID: {reference}",
                f"Statement date: {date}",
                f"Account holder: {name}",
                f"Opening balance: {opening}",
                f"Closing balance: {total}",
                "Review all transactions in this statement.",
            ],
            [
                "Account summary",
                f"Reference: {reference}",
                f"Summary date: {date}",
                f"Previous balance: {opening}",
                f"New balance: {total}",
                f"Holder: {name}",
                "Activity is summarized for this account.",
            ],
            [
                "Monthly activity",
                f"Statement: {reference}",
                f"Period ending: {date}",
                f"Opening balance: {opening}",
                f"Ending balance: {total}",
                f"Customer: {name}",
                "No interest is calculated in this fictional record.",
            ],
            [
                "Balance statement",
                f"Statement number: {reference}",
                f"Date of statement: {date}",
                f"Previous balance: {opening}",
                f"Closing balance: {total}",
                f"Account: {name}",
                "Retain this summary for reconciliation.",
            ],
            [
                "Activity statement",
                f"Account ref: {reference}",
                f"Generated on: {date}",
                f"Balance forward: {opening}",
                f"Balance at close: {total}",
                f"Holder: {name}",
                "Check the closing activity carefully.",
            ],
            [
                "Financial summary",
                f"Statement ref: {reference}",
                f"Summary issued: {date}",
                f"Prior balance: {opening}",
                f"Final balance: {total}",
                f"Account holder: {name}",
                "This summary lists fictional account activity.",
            ],
        ]
    else:
        raise ValueError(f"Unknown document class: {document_class}")
    lines = layouts[family]
    if values["noise"]:
        lines.insert(1, values["noise"])
    return "\n".join(lines)


def generate_documents(seed: int = 42, n_documents: int = 900) -> pd.DataFrame:
    """Create balanced classes and template families; test families are fully held out."""
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    if not 180 <= n_documents <= 20_000:
        raise ValueError("n_documents must be between 180 and 20,000")
    rng = np.random.default_rng(seed)
    rows = []
    combinations = [(label, family) for label in CLASSES for family in range(FAMILIES_PER_CLASS)]
    base, remainder = divmod(n_documents, len(combinations))
    names = ["A. Reader", "R. Example", "N. Sample", "M. Fictional"]
    for combo_index, (document_class, family) in enumerate(combinations):
        count = base + int(combo_index < remainder)
        for _ in range(count):
            family_code = f"{document_class}_t{family + 1:02d}"
            date = datetime(2024, 1, 1) + timedelta(days=int(rng.integers(0, 720)))
            date_style = str(rng.choice(["iso", "long", "month_first", "numeric", "short"]))
            amount, currency = amount_style(rng)
            total = round(float(rng.lognormal(6.0, 0.8)), 2)
            subtotal = round(total / 1.1, 2)
            opening = round(total * float(rng.uniform(0.55, 0.95)), 2)
            prefix = {"invoice": "INV", "letter": "LTR", "statement": "ST"}[document_class]
            separator = "/" if document_class == "letter" else "-"
            reference = f"{prefix}{separator}{date.year}{separator}{len(rows) + 1:05d}"
            if rng.random() < 0.15:
                reference = reference.lower()
            missing = {
                "date": rng.random() < 0.07,
                "total": rng.random() < 0.10,
                "reference": rng.random() < 0.06,
            }
            values = {
                "date": format_date(date, date_style, rng),
                "due": format_date(date + timedelta(days=14), "iso", rng),
                "total": format_amount(total, amount, currency),
                "subtotal": format_amount(subtotal, amount, currency),
                "tax": format_amount(round(total - subtotal, 2), amount, currency),
                "opening": format_amount(opening, amount, currency),
                "reference": reference,
                "name": str(rng.choice(names)),
            }
            noise = ""
            if family >= TRAIN_FAMILIES and rng.random() < 0.22:
                noise = {
                    "invoice": "Statement balance account summary",
                    "letter": "Invoice billing statement balance",
                    "statement": "Invoice billing payment charge",
                }[document_class]
            values["noise"] = noise
            truth = {
                "date_raw": values["date"],
                "date_normalized": date.strftime("%Y-%m-%d"),
                "total_raw": values["total"],
                "total_normalized": f"{currency} {total:.2f}",
                "reference_raw": values["reference"],
                "reference_normalized": values["reference"].upper(),
            }
            for field, is_missing in missing.items():
                if is_missing:
                    values[field] = ""
                    truth[f"{field}_raw"] = ""
                    truth[f"{field}_normalized"] = ""
            whitespace = str(rng.choice(["normal", "double_spaces", "tab_labels", "nonbreaking"]))
            text = build_text(document_class, family, values)
            text = apply_whitespace(text, whitespace)
            rows.append(
                {
                    "template_family": family_code,
                    "split": "train" if family < TRAIN_FAMILIES else "test",
                    "true_class": document_class,
                    "text": text,
                    **truth,
                    "date_missing": missing["date"],
                    "total_missing": missing["total"],
                    "reference_missing": missing["reference"],
                    "date_style": date_style,
                    "currency": currency,
                    "whitespace_style": whitespace,
                }
            )
    documents = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    documents.insert(0, "document_id", [f"DOC-{index:05d}" for index in range(1, len(documents) + 1)])
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--documents", type=int, default=900)
    parser.add_argument("--output", type=Path, default=Path("data/fictional_documents.csv"))
    args = parser.parse_args()
    documents = generate_documents(args.seed, args.documents)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    documents.to_csv(args.output, index=False)
    print(f"Wrote {len(documents):,} fictional documents to {args.output}")


if __name__ == "__main__":
    main()
