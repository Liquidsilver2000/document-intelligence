"""Chart-domain and coordinated-selection regression checks."""

from __future__ import annotations

import numpy as np

from src.evaluation import confusion_table
from src.visualization import (
    class_distribution_figure,
    confidence_figure,
    confusion_figure,
    probability_figure,
)


def test_confidence_chart_includes_every_document_and_selected_line(routed60):
    selected_id = routed60.sort_values("confidence").iloc[0]["document_id"]
    figure = confidence_figure(routed60, selected_id, 0.60)
    assert sum(len(trace.x) for trace in figure.data) == len(routed60)
    minimum = routed60["confidence"].min()
    maximum = routed60["confidence"].max()
    assert figure.layout.xaxis.range[0] <= minimum
    assert figure.layout.xaxis.range[1] >= maximum
    assert len(figure.layout.shapes) == 3
    annotations = {annotation.text for annotation in figure.layout.annotations}
    assert annotations == {"Cutoff 0.60", "Alt 0.85", "Selected"}


def test_confusion_chart_outlines_only_the_selected_cell(routed60):
    table = confusion_table(routed60)
    selected = routed60.iloc[0]
    figure = confusion_figure(table, selected["true_class"], selected["predicted_class"])
    assert len(figure.layout.shapes) == 1
    assert len(figure.data[0].x) == 3
    assert len(figure.data[0].y) == 3
    assert np.sum(figure.data[0].z) == len(routed60)


def test_selected_probability_chart_contains_all_classes(routed60):
    selected = routed60.iloc[0]
    figure = probability_figure(selected)
    assert figure.data[0].x == ("invoice", "letter", "statement")
    assert np.isclose(np.sum(figure.data[0].y), 1)
    expected = tuple("" if label == selected["predicted_class"] else "/" for label in figure.data[0].x)
    assert figure.data[0].marker.pattern.shape == expected


def test_class_distribution_chart_preserves_train_test_counts(documents):
    figure = class_distribution_figure(documents)
    assert sum(sum(trace.y) for trace in figure.data) == len(documents)
    assert [sum(trace.y) for trace in figure.data] == [600, 300]
