"""Streamlit dashboard for fictional document classification and field extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from data.generate_data import generate_documents
from src.evaluation import (
    class_metrics,
    confusion_table,
    field_metrics,
    scenario_table,
    threshold_metrics,
)
from src.model import fit_document_model, routed_documents
from src.preprocessing import annotate_document, document_preview, extract_fields
from src.visualization import (
    class_distribution_figure,
    confidence_figure,
    confusion_figure,
    field_accuracy_figure,
    probability_figure,
)
from src.workflow import (
    DEFAULT_SETTINGS,
    RESULT_FILTERS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = ["1 · Inputs", "2 · Preparation", "3 · Analysis", "4 · Evaluation", "5 · Compare"]
st.set_page_config(
    page_title="Document Intelligence", page_icon="◆", layout="wide", initial_sidebar_state="auto"
)
st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label {
    display:inline-flex;
    align-items:center;
    width:fit-content;
    max-width:100%;
    color:#42DCE8;
    background:rgba(66,220,232,.08);
    border:1px solid rgba(66,220,232,.35);
    border-radius:999px;
    padding:7px 16px;
    font-size:11px;
    line-height:1.4;
    font-weight:700;
    letter-spacing:1.25px;
    text-transform:uppercase;
    white-space:normal;
    overflow-wrap:anywhere;
    margin:0 0 20px;
}
h1 {
    color:#F8FAFC!important;
    font-size:clamp(24px,4vw,44px)!important;
    font-weight:800!important;
    line-height:1.18!important;
    margin:0 0 8px!important;
    max-width:980px;
}
</style>""",unsafe_allow_html=True)
st.markdown(
    """
<style>
:root {
    --navy: #080C16; --panel: rgba(16, 24, 39, 0.84); --cyan: #42DCE8;
    --orange: #FFAD66; --heading: #F4F8FB; --muted: #A9BACA;
    --border: rgba(66, 220, 232, 0.22);
}
.stApp { background: var(--navy); color: var(--heading); }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.25rem, 4vw, 4.4rem); max-width: 980px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-block; color: var(--cyan); border: 1px solid var(--border); border-radius: 999px;
    padding: 0.25rem 0.72rem; font-size: 0.77rem; font-weight: 700;
    letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 1.25rem;
}
.lede { font-size: 1.16rem; max-width: 790px; color: #C5D1DD; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums;
    border-top: 1px solid var(--border); padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] { color: var(--heading); font-size: 2rem; font-variant-numeric: tabular-nums; }
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stCodeBlock"] { border: 1px solid var(--border); border-radius: 10px; }
[data-testid="stCodeBlock"] code { color: #D7E4ED; font-size: 0.87rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }
    [data-testid="stRadio"] > div { flex-direction: row; flex-wrap: wrap; gap: 0.35rem; }
    [data-testid="stRadio"] label { padding: 0.45rem 0.6rem; }
    h1 { font-size: 2rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating fictional documents and held-out template splits…")
def load_dataset(seed: int, n_documents: int):
    return generate_documents(seed=seed, n_documents=n_documents)


@st.cache_data(show_spinner="Fitting training-only TF-IDF and extracting held-out fields…")
def evaluate_model(documents: pd.DataFrame, seed: int):
    return fit_document_model(documents, seed=seed)


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def generate_sample() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.active_documents = int(st.session_state.documents_input)
    st.session_state.selected_document = None


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.active_documents = defaults["n_documents"]
    st.session_state.seed_input = defaults["seed"]
    st.session_state.documents_input = defaults["n_documents"]
    st.session_state.confidence_cutoff = defaults["confidence_cutoff"]
    st.session_state.workflow = "5 · Compare"
    st.session_state.result_filter = defaults["result_filter"]
    st.session_state.selected_document = None


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False


def select_document() -> None:
    st.session_state.selected_document = st.session_state.document_select


for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("active_documents", DEFAULT_SETTINGS["n_documents"]),
    ("workflow", DEFAULT_SETTINGS["workflow"]),
    ("result_filter", DEFAULT_SETTINGS["result_filter"]),
    ("show_case", False),
    ("selected_document", None),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption("Documents change only when you explicitly generate a sample.")
    st.number_input("Random seed", min_value=1, max_value=999_999, value=42, key="seed_input")
    st.selectbox(
        "Dataset scale",
        options=[720, 900, 1080],
        index=1,
        format_func=lambda value: f"{value:,} documents",
        key="documents_input",
    )
    st.button("Generate fixed sample", on_click=generate_sample, width="stretch")
    st.divider()
    st.slider(
        "Confidence cutoff",
        min_value=0.50,
        max_value=0.95,
        value=0.60,
        step=0.05,
        key="confidence_cutoff",
        help="Automatic routing when maximum class probability meets this value; otherwise review.",
    )
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 900 documents, and cutoff 0.60.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "Fictional documents only. Confidence routing is an educational decision rule, "
        "not a deployed compliance, payment, or customer-service system."
    )

documents = load_dataset(int(st.session_state.active_seed), int(st.session_state.active_documents))
run = evaluate_model(documents, int(st.session_state.active_seed))
cutoff = float(st.session_state.confidence_cutoff)
routed = routed_documents(run, cutoff)
alternative_cutoff = 0.85 if cutoff == 0.60 else 0.60
alternative = routed_documents(run, alternative_cutoff)
current_metrics = threshold_metrics(routed, cutoff)
alternative_metrics = threshold_metrics(alternative, alternative_cutoff)
confusion = confusion_table(routed)
ordered_documents = routed.sort_values(["confidence", "document_id"])
if st.session_state.selected_document not in set(routed["document_id"]):
    st.session_state.selected_document = str(ordered_documents.iloc[0]["document_id"])
selected_id = str(st.session_state.selected_document)
selected = routed.loc[routed["document_id"] == selected_id].iloc[0]
selected_fields = extract_fields(selected["text"])


def percent(value: float) -> str:
    return "N/A" if not np.isfinite(value) else f"{value:.2%}"


def metric_delta(current: float, alternative_value: float, suffix: str) -> str:
    if not np.isfinite(current) or not np.isfinite(alternative_value):
        return f"N/A vs {suffix}"
    return f"{(current - alternative_value) * 100:+.2f} pp vs {suffix}"


@st.dialog("Document Intelligence · Case study", width="large", on_dismiss=close_case)
def show_case_study() -> None:
    st.markdown("## Executive summary")
    st.write(
        f"This educational simulation asks which held-out documents can be routed automatically. "
        f"At cutoff {cutoff:.2f}, automatic coverage is {current_metrics['automatic_coverage']:.2%}, "
        f"accepted accuracy is {percent(current_metrics['accepted_accuracy'])}, and overall macro F1 "
        f"is {current_metrics['overall_macro_f1']:.3f}. Field macro exact match is "
        f"{current_metrics['field_macro_exact']:.2%}, measured independently of routing."
    )
    st.markdown("## Problem")
    st.write(
        "A lower confidence cutoff processes more documents but can accept more classification "
        "errors. A higher cutoff is more selective and sends more cases to review. The experiment "
        "compares 0.60 and 0.85 without retraining or changing the fixed predictions."
    )
    st.markdown("## Data")
    st.write(
        f"Seed {st.session_state.active_seed} produced {len(documents):,} fictional invoices, "
        f"letters, and statements across 18 template families. Four families per class form "
        f"{run.train_documents:,} training documents; two completely unseen families per class form "
        f"{len(routed):,} test documents. Dates, currency separators, references, whitespace, "
        "missing fields, and cross-class distractor phrases vary."
    )
    st.markdown("## Method")
    st.write(
        "Word and bigram TF-IDF is fitted on training templates only, followed by balanced "
        "logistic regression. Class-coded reference identifiers are removed from model text. "
        "Rules extract labeled dates, totals, and references. Numeric dates with two components "
        "at most 12 are flagged ambiguous rather than guessed. A keyword-count baseline uses "
        "the same held-out documents."
    )
    st.markdown("## Measured results")
    comparison = scenario_table(run, cutoff)
    display = comparison[
        ["method", "automatic_coverage", "accepted_accuracy", "overall_macro_f1", "field_macro_exact"]
    ].copy()
    for column in ("automatic_coverage", "accepted_accuracy", "field_macro_exact"):
        display[column] = display[column].map(lambda value: percent(value))
    display["overall_macro_f1"] = display["overall_macro_f1"].map(lambda value: f"{value:.3f}")
    display.columns = ["Method", "Automatic coverage", "Accepted accuracy", "Macro F1", "Field exact"]
    st.dataframe(display, hide_index=True, width="stretch")
    st.markdown("## Limitations")
    st.write(
        "Synthetic templates cannot establish real-world accuracy or business impact. Maximum "
        "softmax probability is not guaranteed calibration. Template holdout tests layout "
        "generalization, not temporal drift or new document classes. Rules depend on known labels "
        "and can miss unlabeled fields. Ambiguous-date flags do not automatically change class routing."
    )
    st.markdown("## Guided experiment")
    st.write(
        f"Compare cutoffs 0.60 and 0.85, then inspect {selected_id}. Its confidence is "
        f"{selected['confidence']:.3f}, predicted class is {selected['predicted_class']}, and current "
        f"route is {selected['route']}. Its highlighted fields and selected confusion-matrix cell "
        "share the same document selection."
    )
    if st.button("Close case study", type="primary"):
        close_case()
        st.rerun()


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Document Intelligence")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Explore a document-routing decision: how much uncertainty should trigger '
        "human review, and what happens on invoice, letter, and statement layouts "
        "never seen in training?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → compare confidence cutoffs 0.60 and 0.85.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed documents · seed {st.session_state.active_seed} · '
    f"{len(documents):,} records · {len(routed):,} held out · cutoff {cutoff:.2f} · {selected_id}</div>",
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow

if workflow == "1 · Inputs":
    st.subheader("Routing at a glance")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Automatic coverage",
        percent(current_metrics["automatic_coverage"]),
        delta=metric_delta(
            current_metrics["automatic_coverage"],
            alternative_metrics["automatic_coverage"],
            f"cutoff {alternative_cutoff:.2f}",
        ),
        delta_color="off",
    )
    kpi2.metric(
        "Accepted accuracy",
        percent(current_metrics["accepted_accuracy"]),
        delta=metric_delta(
            current_metrics["accepted_accuracy"],
            alternative_metrics["accepted_accuracy"],
            f"cutoff {alternative_cutoff:.2f}",
        ),
        delta_color="off",
    )
    kpi3.metric(
        "Overall macro F1",
        f"{current_metrics['overall_macro_f1']:.3f}",
        delta=(
            f"{current_metrics['overall_macro_f1'] - alternative_metrics['overall_macro_f1']:+.3f} "
            f"vs cutoff {alternative_cutoff:.2f}"
        ),
        delta_color="off",
    )
    kpi4.metric(
        "Field macro exact match",
        percent(current_metrics["field_macro_exact"]),
        delta=metric_delta(
            current_metrics["field_macro_exact"],
            alternative_metrics["field_macro_exact"],
            f"cutoff {alternative_cutoff:.2f}",
        ),
        delta_color="off",
    )
    st.subheader("Confidence distribution and routing")
    st.plotly_chart(confidence_figure(routed, selected_id, cutoff))
    st.markdown(
        f"**How to read this:** {current_metrics['accepted']:,} documents are automatic and "
        f"{current_metrics['review']:,} enter review at {cutoff:.2f}. Overall macro F1 and field "
        "exact match use all held-out documents, so changing a routing cutoff does not retrain "
        "the classifier or alter those scores. The selected document is marked independently."
    )
    with st.expander("Table alternative · routing and confidence summary"):
        summary = routed.groupby("route").agg(
            documents=("document_id", "size"),
            minimum_confidence=("confidence", "min"),
            median_confidence=("confidence", "median"),
            maximum_confidence=("confidence", "max"),
        )
        st.dataframe(summary.reset_index(), hide_index=True, width="stretch")
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Lowest-confidence review examples")
        review = routed.loc[routed["route"] == "review"].nsmallest(12, "confidence")
        if review.empty:
            st.info(
                "No documents are in the review queue at this cutoff. "
                "Lower the cutoff only after inspecting errors."
            )
        else:
            display = review[
                ["document_id", "true_class", "predicted_class", "confidence", "template_family"]
            ].copy()
            display["confidence"] = display["confidence"].map(lambda value: f"{value:.3f}")
            st.dataframe(display, hide_index=True, width="stretch")
    with right:
        st.subheader("Selected document")
        st.write(
            f"**{selected_id}** · true {selected['true_class']} · predicted "
            f"{selected['predicted_class']} · confidence {selected['confidence']:.3f} · "
            f"route **{selected['route']}**."
        )
        st.button("Inspect highlighted fields and confusion matrix", on_click=open_analysis)

elif workflow == "2 · Preparation":
    st.subheader("Inputs → disjoint templates and text features")
    st.write(
        "Every preview is fictional. Template families—not random rows—define the split. "
        "TF-IDF and logistic regression see four families per class; evaluation uses two "
        "completely different families per class."
    )
    preview = documents.copy()
    preview["text_preview"] = preview["text"].map(document_preview)
    columns = [
        "document_id",
        "template_family",
        "split",
        "true_class",
        "date_style",
        "currency",
        "whitespace_style",
        "text_preview",
    ]
    st.dataframe(preview[columns].head(15), hide_index=True, width="stretch")
    quality_left, quality_right = st.columns([1, 1.35])
    with quality_left:
        st.markdown("### Data and split checks")
        train_templates = set(documents.loc[documents["split"] == "train", "template_family"])
        test_templates = set(documents.loc[documents["split"] == "test", "template_family"])
        checks = pd.DataFrame(
            [
                {"Check": "Documents", "Value": len(documents)},
                {"Check": "Template families", "Value": documents["template_family"].nunique()},
                {
                    "Check": "Train / test documents",
                    "Value": (
                        f"{(documents['split'] == 'train').sum()} / {(documents['split'] == 'test').sum()}"
                    ),
                },
                {"Check": "Template overlap", "Value": len(train_templates & test_templates)},
                {"Check": "Missing dates", "Value": int(documents["date_missing"].sum())},
                {"Check": "Missing totals", "Value": int(documents["total_missing"].sum())},
                {"Check": "Missing references", "Value": int(documents["reference_missing"].sum())},
                {"Check": "TF-IDF vocabulary", "Value": run.vocabulary_size},
            ]
        )
        checks["Value"] = checks["Value"].astype(str)
        st.dataframe(checks, hide_index=True, width="stretch")
        st.caption("Truth columns and class-coded reference identifiers are not model features.")
    with quality_right:
        st.plotly_chart(class_distribution_figure(documents))
    st.markdown("### Template-family allocation")
    allocation = (
        documents.groupby(["true_class", "template_family", "split"]).size().reset_index(name="documents")
    )
    st.dataframe(allocation, hide_index=True, width="stretch")
    st.info(
        "Modeling assumption: lexical patterns can generalize across layouts. Maximum class "
        "probability is used as a routing score, but it is not guaranteed to be calibrated. "
        "Held-out templates test layout generalization—not new classes, temporal drift, or real accuracy."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → highlighted fields and classification")
    st.write(
        "Select a held-out document. The plain-text field markers, extraction table, class "
        "probabilities, confidence marker, and orange confusion-matrix cell use the same selection."
    )
    options = ordered_documents["document_id"].tolist()
    st.selectbox(
        "Selected held-out document",
        options=options,
        index=options.index(selected_id),
        format_func=lambda value: (
            f"{value} · {routed.loc[routed['document_id'] == value, 'true_class'].iloc[0]} → "
            f"{routed.loc[routed['document_id'] == value, 'predicted_class'].iloc[0]} · "
            f"{routed.loc[routed['document_id'] == value, 'confidence'].iloc[0]:.3f}"
        ),
        key="document_select",
        on_change=select_document,
    )
    selected_id = str(st.session_state.selected_document)
    selected = routed.loc[routed["document_id"] == selected_id].iloc[0]
    selected_fields = extract_fields(selected["text"])
    st.markdown(
        f"<div class='decision-callout'><strong>{selected_id}</strong> · {selected['template_family']}<br>"
        f"True · <strong>{selected['true_class']}</strong> · Predicted · "
        f"<strong>{selected['predicted_class']}</strong><br>Confidence · "
        f"<strong>{selected['confidence']:.4f}</strong> · Route · <strong>{selected['route']}</strong><br>"
        f"Review note · <strong>{selected['review_reason'] or 'None'}</strong></div>",
        unsafe_allow_html=True,
    )
    text_left, chart_right = st.columns([1.25, 1])
    with text_left:
        st.markdown("### Plain-text field highlights")
        st.code(annotate_document(selected["text"], selected_fields), language=None, wrap_lines=True)
        with st.expander("Unannotated plain-text document"):
            st.code(selected["text"], language=None, wrap_lines=True)
        field_rows = []
        for field, extraction in selected_fields.items():
            field_rows.append(
                {
                    "Field": field,
                    "Highlighted raw text": extraction.raw,
                    "Normalized extraction": extraction.normalized,
                    "Normalized truth": selected[f"{field}_normalized"],
                    "Status": extraction.status,
                    "Exact": bool(selected[f"{field}_exact"]),
                }
            )
        field_table = pd.DataFrame(field_rows).astype(str)
        st.dataframe(field_table, hide_index=True, width="stretch")
    with chart_right:
        st.markdown("### Confusion matrix · selected cell outlined")
        st.plotly_chart(confusion_figure(confusion, selected["true_class"], selected["predicted_class"]))
        st.markdown("### Selected class probabilities")
        st.plotly_chart(probability_figure(selected))
    with st.expander("Table alternative · full confusion matrix"):
        st.dataframe(confusion.reset_index(names="actual_class"), hide_index=True, width="stretch")

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → routing, classes, and fields")
    st.write(
        "Classification and field extraction are measured separately. The keyword baseline "
        "uses identical test documents. Cutoffs change routing only; overall macro F1 and "
        "field exact match therefore remain fixed across cutoff scenarios."
    )
    scenarios = scenario_table(run, cutoff)
    display = scenarios.copy()
    for column in ("automatic_coverage", "accepted_accuracy", "field_macro_exact"):
        display[column] = display[column].map(lambda value: percent(value))
    for column in ("overall_macro_f1", "date_exact", "total_exact", "reference_exact"):
        display[column] = display[column].map(
            lambda value: "N/A" if not np.isfinite(value) else f"{value:.3f}"
        )
    for column in ("accepted", "review"):
        display[column] = display[column].map(
            lambda value: "N/A" if not np.isfinite(value) else f"{int(value):,}"
        )
    st.dataframe(display.drop(columns=["cutoff"]), hide_index=True, width="stretch")
    evaluation_left, evaluation_right = st.columns([1, 1.2])
    with evaluation_left:
        st.markdown("### Per-class performance")
        per_class = class_metrics(routed).copy()
        for column in ("precision", "recall", "f1"):
            per_class[column] = per_class[column].map(lambda value: f"{value:.3f}")
        st.dataframe(per_class, hide_index=True, width="stretch")
        st.markdown("### Confusion matrix")
        st.dataframe(confusion.reset_index(names="actual_class"), hide_index=True, width="stretch")
    with evaluation_right:
        fields = field_metrics(routed)
        st.plotly_chart(field_accuracy_figure(fields))
        st.dataframe(fields, hide_index=True, width="stretch")
    st.subheader("A case where the method performs poorly")
    ambiguous = routed.loc[routed["date_status"] == "ambiguous"]
    st.write(
        f"There are **{len(ambiguous):,} ambiguous held-out dates**. A value such as 03/04/2025 "
        "can mean 4 March or 3 April; the rule returns no normalized date instead of guessing. "
        "Separately, cross-class distractor phrases in unseen invoice layouts cause confident "
        "statement errors at lower review thresholds. Neither field status nor a class label explains intent."
    )
    if ambiguous.empty:
        st.info("No ambiguous dates are present in this held-out sample.")
    else:
        display = ambiguous[["document_id", "extracted_date_raw", "true_class", "predicted_class"]].head(12)
        st.dataframe(display, hide_index=True, width="stretch")

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → confidence cutoffs 0.60 versus 0.85")
    st.write(
        "Both scenarios reuse the same fixed documents, training-only TF-IDF features, "
        "probabilities, and extracted fields. Only the routing threshold changes."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 900 documents · cutoff 0.60",
    )
    scenarios = scenario_table(run, cutoff)
    display = scenarios[
        [
            "method",
            "automatic_coverage",
            "accepted_accuracy",
            "overall_macro_f1",
            "field_macro_exact",
            "accepted",
            "review",
        ]
    ].copy()
    for column in ("automatic_coverage", "accepted_accuracy", "field_macro_exact"):
        display[column] = display[column].map(lambda value: percent(value))
    display["overall_macro_f1"] = display["overall_macro_f1"].map(lambda value: f"{value:.3f}")
    for column in ("accepted", "review"):
        display[column] = display[column].map(
            lambda value: "N/A" if not np.isfinite(value) else f"{int(value):,}"
        )
    display.columns = ["Method", "Coverage", "Accepted acc.", "Macro F1", "Field exact", "Accepted", "Review"]
    st.dataframe(display, hide_index=True, width="stretch")
    at_060 = scenarios.loc[np.isclose(scenarios["cutoff"], 0.60)].iloc[0]
    at_085 = scenarios.loc[np.isclose(scenarios["cutoff"], 0.85)].iloc[0]
    st.markdown(
        f"**Plain-language reading:** raising the cutoff from 0.60 to 0.85 changes automatic "
        f"coverage from **{at_060['automatic_coverage']:.2%}** to **{at_085['automatic_coverage']:.2%}**, "
        f"and accepted accuracy from **{percent(at_060['accepted_accuracy'])}** to "
        f"**{percent(at_085['accepted_accuracy'])}**. The higher cutoff is much more selective, "
        "not automatically better: review workload rises, and the small accepted subset can hide "
        "errors still present in overall macro F1."
    )
    current_settings = {
        "seed": int(st.session_state.active_seed),
        "n_documents": int(st.session_state.active_documents),
        "confidence_cutoff": cutoff,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n" + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success(
            "No settings changed: this is the default cutoff-0.60 scenario with seed 42 and 900 documents."
        )
    st.markdown("### Selected document across cutoffs")
    route_rows = []
    for scenario_cutoff in sorted({0.60, 0.85, cutoff}):
        scenario = routed_documents(run, scenario_cutoff)
        row = scenario.loc[scenario["document_id"] == selected_id].iloc[0]
        route_rows.append(
            {
                "Cutoff": f"{scenario_cutoff:.2f}",
                "Document": selected_id,
                "Confidence": f"{row['confidence']:.4f}",
                "Route": row["route"],
                "Class correct": bool(row["class_correct"]),
            }
        )
    st.dataframe(pd.DataFrame(route_rows).astype(str), hide_index=True, width="stretch")
    st.subheader("Export the current routed results")
    st.selectbox("Filter held-out documents", RESULT_FILTERS, key="result_filter")
    filtered = filter_results(routed, st.session_state.result_filter)
    if filtered.empty:
        st.info(
            "No records match this filter at the current cutoff. Choose another filter; "
            "an empty CSV keeps its header."
        )
    st.write(
        f"**{len(filtered):,} documents** ready to export. Routes reflect cutoff {cutoff:.2f}; "
        "scores and extractions reflect the fixed model run."
    )
    export_settings = {
        **current_settings,
        "selected_document": selected_id,
        "result_filter": st.session_state.result_filter,
        "train_documents": run.train_documents,
        "test_documents": len(routed),
        "training_templates": sorted(
            documents.loc[documents["split"] == "train", "template_family"].unique().tolist()
        ),
        "test_templates": sorted(
            documents.loc[documents["split"] == "test", "template_family"].unique().tolist()
        ),
        "vocabulary_size": run.vocabulary_size,
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered documents · CSV",
        data=results_to_csv(filtered),
        file_name="document_intelligence_results.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="document_intelligence_settings.json",
        mime="application/json",
        width="stretch",
    )
    with st.expander("Preview exported rows"):
        st.dataframe(filtered.drop(columns=["text"]).head(25), hide_index=True, width="stretch")

st.markdown("---")
st.caption(
    "Sital Nayee · Constellations of Intelligence · Document Intelligence. "
    "Fictional documents and educational simulation only; no real processing, "
    "business-impact, or deployment claims."
)
