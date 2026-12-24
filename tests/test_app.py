"""Streamlit smoke and guided-workflow interaction tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()


def control(app: AppTest, kind: str, key: str):
    return next(item for item in getattr(app, kind) if item.key == key)


def button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


def all_text(app: AppTest) -> str:
    values = []
    for kind in ("markdown", "text", "caption", "info", "success", "subheader", "title"):
        values.extend(str(item.value) for item in getattr(app, kind))
    return "\n".join(values)


def test_default_dashboard_is_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Document Intelligence"
    assert [metric.value for metric in app.metric] == ["71.33%", "92.06%", "0.917", "97.67%"]
    rendered_text = all_text(app).casefold()
    assert "synthetic demonstration" in rendered_text
    assert "educational simulation" in rendered_text
    assert "Fixed documents · seed 42 · 900 records · 300 held out · cutoff 0.60" in all_text(app)


def test_guided_buttons_open_compare_and_analysis():
    app = make_app()
    button(app, "Open guided experiment").click().run()
    assert app.session_state.workflow == "5 · Compare"
    assert "Guided experiment → confidence cutoffs 0.60 versus 0.85" in all_text(app)
    button(app, "Reset everything").click().run()
    button(app, "Inspect highlighted fields and confusion matrix").click().run()
    assert app.session_state.workflow == "3 · Analysis"
    assert "Analysis → highlighted fields and classification" in all_text(app)


def test_preparation_reveals_records_variation_and_disjoint_templates():
    app = make_app()
    control(app, "radio", "workflow").set_value("2 · Preparation").run()
    assert not app.exception
    assert app.dataframe[0].value.shape[0] == 15
    text = all_text(app)
    assert "Data and split checks" in text
    assert "Template-family allocation" in text
    assert "Modeling assumption: lexical patterns" in text
    allocation = app.dataframe[-1].value
    assert len(allocation) == 18
    assert set(allocation["split"]) == {"train", "test"}


def test_shared_document_selection_updates_field_detail():
    app = make_app()
    control(app, "radio", "workflow").set_value("3 · Analysis").run()
    document_control = control(app, "selectbox", "document_select")
    chosen = document_control.options[-1].split(" · ")[0]
    document_control.set_value(chosen).run()
    assert app.session_state.selected_document == chosen
    assert chosen in all_text(app)
    field_table = app.dataframe[0].value
    assert field_table["Field"].tolist() == ["date", "total", "reference"]
    assert "Normalized extraction" in field_table
    assert "Status" in field_table


def test_evaluation_separates_classes_fields_and_ambiguous_dates():
    app = make_app()
    control(app, "radio", "workflow").set_value("4 · Evaluation").run()
    assert not app.exception
    scenarios = app.dataframe[0].value
    assert scenarios["method"].tolist() == [
        "TF-IDF logistic · cutoff 0.60",
        "TF-IDF logistic · cutoff 0.85",
        "Keyword-count baseline",
    ]
    text = all_text(app)
    assert "Per-class performance" in text
    assert "A case where the method performs poorly" in text
    assert "ambiguous held-out dates" in text


def test_compare_and_export_filter_use_current_routes():
    app = make_app()
    control(app, "radio", "workflow").set_value("5 · Compare").run()
    assert "**86 documents** ready to export" in all_text(app)
    control(app, "selectbox", "result_filter").set_value("Ambiguous dates").run()
    assert "**21 documents** ready to export" in all_text(app)
    assert "No settings changed" in all_text(app)


def test_cutoff_changes_routing_without_changing_fixed_data_or_macro_f1():
    app = make_app()
    control(app, "slider", "confidence_cutoff").set_value(0.85).run()
    assert app.session_state.active_seed == 42
    assert app.session_state.active_documents == 900
    assert [metric.value for metric in app.metric] == ["13.67%", "100.00%", "0.917", "97.67%"]
    assert "cutoff 0.85" in all_text(app)


def test_data_seed_changes_only_after_explicit_generation():
    app = make_app()
    control(app, "number_input", "seed_input").set_value(43).run()
    assert app.session_state.active_seed == 42
    control(app, "selectbox", "documents_input").set_value(720).run()
    assert app.session_state.active_documents == 900
    button(app, "Generate fixed sample").click().run()
    assert app.session_state.active_seed == 43
    assert app.session_state.active_documents == 720
    assert "Fixed documents · seed 43 · 720 records · 240 held out" in all_text(app)


def test_one_click_default_and_full_reset_restore_controls_and_metrics():
    app = make_app()
    control(app, "slider", "confidence_cutoff").set_value(0.85).run()
    control(app, "number_input", "seed_input").set_value(7).run()
    button(app, "Generate fixed sample").click().run()
    button(app, "One-click default scenario").click().run()
    assert app.session_state.active_seed == 42
    assert app.session_state.active_documents == 900
    assert app.session_state.confidence_cutoff == 0.60
    assert app.session_state.workflow == "5 · Compare"
    button(app, "Reset everything").click().run()
    assert app.session_state.workflow == "1 · Inputs"
    assert app.session_state.show_case is False
    assert [metric.value for metric in app.metric] == ["71.33%", "92.06%", "0.917", "97.67%"]


def test_case_study_dialog_opens_and_explicit_close_updates_state():
    app = make_app()
    button(app, "View Case Study").click().run()
    assert app.session_state.show_case is True
    text = all_text(app)
    assert "Executive summary" in text
    assert "Measured results" in text
    assert "Guided experiment" in text
    button(app, "Close case study").click().run()
    assert app.session_state.show_case is False
    assert not app.exception


def test_document_strings_are_rendered_with_plain_text_code_blocks():
    source = Path("app.py").read_text(encoding="utf-8")
    assert 'st.code(annotate_document(selected["text"], selected_fields)' in source
    assert 'st.code(selected["text"]' in source
    assert 'st.markdown(selected["text"]' not in source
    assert 'st.write(selected["text"]' not in source
