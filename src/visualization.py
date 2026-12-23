"""Accessible Plotly views for confidence, fields, and document classifications."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

CYAN = "#42DCE8"
ORANGE = "#FFAD66"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"
PALETTE = ["#42DCE8", "#FFAD66", "#B7A6FF", "#7EDB9A"]


def style_figure(figure: go.Figure, height: int = 390) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 58, "r": 24, "t": 52, "b": 54},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
        colorway=PALETTE,
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def confidence_figure(documents: pd.DataFrame, selected_id: str, cutoff: float) -> go.Figure:
    figure = go.Figure()
    for route, label, color in (
        ("automatic", "Automatic", CYAN),
        ("review", "Review", ORANGE),
    ):
        group = documents.loc[documents["route"] == route]
        figure.add_trace(
            go.Histogram(
                x=group["confidence"],
                xbins={"start": 0.30, "end": 1.0, "size": 0.025},
                name=label,
                opacity=0.64,
                marker={"color": color},
                hovertemplate="Confidence %{x:.3f}<br>Documents %{y}<extra></extra>",
            )
        )
    figure.update_layout(barmode="overlay")
    figure.add_vline(x=cutoff, line_color=TEXT, line_dash="dash", annotation_text=f"Cutoff {cutoff:.2f}")
    alternative = 0.85 if cutoff == 0.60 else 0.60
    figure.add_vline(
        x=alternative,
        line_color=MUTED,
        line_dash="dot",
        annotation_text=f"Alt {alternative:.2f}",
        annotation_position="bottom left",
    )
    selected = documents.loc[documents["document_id"] == selected_id]
    if not selected.empty:
        confidence = float(selected.iloc[0]["confidence"])
        figure.add_vline(x=confidence, line_color=ORANGE, line_width=2, annotation_text="Selected")
    figure.update_xaxes(title="Maximum predicted class probability", range=[0.30, 1.01])
    figure.update_yaxes(title="Held-out documents")
    return style_figure(figure, height=410)


def confusion_figure(table: pd.DataFrame, actual: str, predicted: str) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=table.to_numpy(),
            x=[f"Pred: {label}" for label in table.columns],
            y=[f"Actual: {label}" for label in table.index],
            colorscale=[[0, "#101827"], [1, CYAN]],
            text=table.to_numpy(),
            texttemplate="%{text}",
            colorbar={"title": "Documents"},
            hovertemplate="%{y}<br>%{x}<br>Count %{z}<extra></extra>",
        )
    )
    if actual in table.index and predicted in table.columns:
        row = list(table.index).index(actual)
        column = list(table.columns).index(predicted)
        figure.add_shape(
            type="rect",
            x0=column - 0.45,
            x1=column + 0.45,
            y0=row - 0.45,
            y1=row + 0.45,
            line={"color": ORANGE, "width": 3},
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )
    figure.update_xaxes(title="Predicted class")
    figure.update_yaxes(title="True class")
    return style_figure(figure, height=390)


def probability_figure(selected: pd.Series) -> go.Figure:
    classes = ["invoice", "letter", "statement"]
    values = [float(selected[f"probability_{label}"]) for label in classes]
    colors = [CYAN if label == selected["predicted_class"] else MUTED for label in classes]
    figure = go.Figure(
        go.Bar(
            x=classes,
            y=values,
            marker={
                "color": colors,
                "pattern": {
                    "shape": ["" if label == selected["predicted_class"] else "/" for label in classes]
                },
            },
            text=[f"{value:.1%}" for value in values],
            textposition="outside",
            hovertemplate="%{x}<br>Probability %{y:.3f}<extra></extra>",
        )
    )
    figure.update_layout(showlegend=False)
    figure.update_xaxes(title="Document class")
    figure.update_yaxes(title="Predicted probability", range=[0, 1.08], tickformat=".0%")
    return style_figure(figure, height=350)


def class_distribution_figure(documents: pd.DataFrame) -> go.Figure:
    counts = documents.groupby(["true_class", "split"]).size().unstack(fill_value=0)
    figure = go.Figure()
    for split, color, pattern in (("train", CYAN, ""), ("test", ORANGE, "/")):
        figure.add_trace(
            go.Bar(
                x=counts.index,
                y=counts[split],
                name=f"{split.title()} templates",
                marker={"color": color, "pattern": {"shape": pattern}},
                text=counts[split],
                textposition="outside",
            )
        )
    figure.update_layout(barmode="group")
    figure.update_xaxes(title="True document class")
    figure.update_yaxes(title="Generated documents")
    return style_figure(figure, height=350)


def field_accuracy_figure(metrics: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for column, label, color, pattern in (
        ("exact_match_all", "All rows", CYAN, ""),
        ("present_only_exact", "Truth present", ORANGE, "/"),
    ):
        figure.add_trace(
            go.Bar(
                x=metrics["field"],
                y=metrics[column],
                name=label,
                marker={"color": color, "pattern": {"shape": pattern}},
                text=[f"{value:.1%}" for value in metrics[column]],
                textposition="outside",
            )
        )
    figure.update_layout(barmode="group")
    figure.update_xaxes(title="Extracted field")
    figure.update_yaxes(title="Exact match after normalization", range=[0, 1.08], tickformat=".0%")
    return style_figure(figure, height=360)
