"""Aggregate results over seeds: summary printout and publication-style figures.

Expected input structures::

    dict_metrics_seed[seed][split][f"loss_{split}"] -> [[loss_total, loss_ce, loss_mse], ...] per epoch
    dict_metrics_seed[seed][split][f"acc_{split}"]  -> [balanced_accuracy, ...] per epoch
    dict_win_rate_seed[seed][split][class_key]      -> [GC, SM, IG] win-rates

where ``split`` is ``"train"`` or ``"test"`` and ``class_key`` is a class index or ``"overall"``.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# defect classes in the win-rate dicts (index 2, "good", has no defect pixels)
CLASS_NAME_MAP = {0: "crack", 1: "cut", 3: "hole", 4: "print"}

SPLITS = ("train", "test")
METHODS = ("GC", "SM", "IG")
METHOD_COLORS = {"GC": "#1f77b4", "SM": "#ff7f0e", "IG": "#2ca02c"}
# one color per training-curve series
CURVE_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
# position of each loss in an epoch's [loss_total, loss_ce, loss_mse] list
LOSS_INDEX = {"loss_total": 0, "loss_ce": 1, "loss_mse": 2}

LEGEND_RIGHT = dict(x=1.02, y=1.0, xanchor="left", yanchor="top", orientation="v")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _stack_metric(dict_metrics_seed: dict, split: str, metric: str) -> np.ndarray:
    """Return one metric for all seeds as a (n_seeds, n_epochs) array.

    Args:
        metric: ``"acc"`` or a key of ``LOSS_INDEX``.
    """
    seeds = sorted(dict_metrics_seed)
    if metric == "acc":
        rows = [dict_metrics_seed[s][split][f"acc_{split}"] for s in seeds]
    else:
        i = LOSS_INDEX[metric]
        rows = [
            [epoch[i] for epoch in dict_metrics_seed[s][split][f"loss_{split}"]]
            for s in seeds
        ]
    return np.asarray(rows, dtype=float)


def _win_rate_keys(win_rates: dict) -> list:
    """Return ``"overall"`` followed by the sorted class keys."""
    return ["overall"] + sorted(k for k in win_rates if k != "overall")


def _class_label(key, class_name_map: dict | None) -> str:
    """Return a readable name for a win-rate key."""
    if class_name_map and key in class_name_map:
        return class_name_map[key]
    return str(key)


def _add_mean_std_trace(
    fig, row: int, col: int, values: np.ndarray, name: str, color: str
) -> None:
    """Add the mean over seeds as a line and mean ± 1 std as a shaded band.

    Args:
        values: (n_seeds, n_epochs) array.
    """
    mean, std = values.mean(axis=0), values.std(axis=0)
    epochs = np.arange(1, values.shape[1] + 1)

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=mean,
            mode="lines+markers",
            name=name,
            line=dict(color=color),
            customdata=std[:, None],
            hovertemplate="epoch=%{x}<br>mean=%{y:.6f}<br>std=%{customdata[0]:.6f}<extra></extra>",
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([epochs, epochs[::-1]]),
            y=np.concatenate([mean + std, (mean - std)[::-1]]),
            fill="toself",
            fillcolor=color,
            line=dict(width=0),
            opacity=0.15,
            showlegend=False,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )


def _apply_publication_style(fig: go.Figure) -> go.Figure:
    """Use a white background, a black frame around each subplot and no grid."""
    fig.update_layout(paper_bgcolor="white", plot_bgcolor="white")
    axis_style = dict(
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=True,
        showgrid=False,
        zeroline=False,
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def _save(fig: go.Figure, cf, name: str) -> None:
    """Save ``fig`` as SVG and PNG in the config's visualize folder."""
    fig.write_image(cf.figure_path(name, "svg"))
    fig.write_image(cf.figure_path(name, "png"))


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def plot_accuracy_loss_across_seeds(dict_metrics_seed: dict, cf) -> go.Figure:
    """Plot balanced accuracy (top) and total loss (bottom) for train and test.

    Each subplot shows the mean ± 1 std over seeds per epoch. Saved as
    ``loss_accuracy.svg/.png``.
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Train Accuracy",
            "Test Accuracy",
            "Train Loss_total",
            "Test Loss_total",
        ),
        horizontal_spacing=0.12,
        vertical_spacing=0.14,
    )
    colors = iter(CURVE_COLORS)
    for row, (metric, label) in enumerate(
        (("acc", "Accuracy"), ("loss_total", "Loss_total")), start=1
    ):
        for col, split in enumerate(SPLITS, start=1):
            values = _stack_metric(dict_metrics_seed, split, metric)
            _add_mean_std_trace(
                fig, row, col, values, f"{split.title()} {label} (mean)", next(colors)
            )
            fig.update_xaxes(title_text="Epoch", row=row, col=col)
            fig.update_yaxes(title_text=label, row=row, col=col)

    fig.update_layout(
        title="Mean ± 1 std across seeds",
        height=900,
        width=1200,
        margin=dict(l=60, r=220, t=90, b=60),
        legend=LEGEND_RIGHT,
    )
    _apply_publication_style(fig)
    _save(fig, cf, "loss_accuracy")
    return fig


def plot_accuracy_across_seeds(dict_metrics_seed: dict, cf) -> go.Figure:
    """Plot balanced accuracy (mean ± 1 std over seeds) for train and test.

    Saved as ``accuracy_plot.svg/.png``.
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Train Accuracy", "Test Accuracy"),
        horizontal_spacing=0.12,
    )
    for col, split in enumerate(SPLITS, start=1):
        values = _stack_metric(dict_metrics_seed, split, "acc")
        _add_mean_std_trace(
            fig,
            1,
            col,
            values,
            f"{split.title()} Accuracy (mean)",
            CURVE_COLORS[col - 1],
        )
        fig.update_xaxes(title_text="Epoch", row=1, col=col)
        fig.update_yaxes(title_text="Accuracy", range=[0, 1], row=1, col=col)

    fig.update_layout(
        title="Accuracy (mean ± 1 std across seeds)",
        height=500,
        width=1100,
        margin=dict(l=60, r=220, t=90, b=50),
        legend=LEGEND_RIGHT,
    )
    _apply_publication_style(fig)
    _save(fig, cf, "accuracy_plot")
    return fig


def plot_winrate_boxplots(
    dict_win_rate_seed: dict, cf, class_name_map: dict | None = None
) -> go.Figure:
    """Plot win-rate box plots over seeds: train (top row), test (bottom row).

    Columns are "overall" followed by each defect class; each subplot has one
    box per method. Saved as ``win_rate.svg/.png``.
    """
    seeds = sorted(dict_win_rate_seed)
    keys = _win_rate_keys(dict_win_rate_seed[seeds[0]]["train"])
    cols = len(keys)

    fig = make_subplots(
        rows=2,
        cols=cols,
        subplot_titles=[_class_label(k, class_name_map) for k in keys],
        vertical_spacing=0.12,
        horizontal_spacing=0.04,
        shared_yaxes=True,
    )
    for row, split in enumerate(SPLITS, start=1):
        for col, key in enumerate(keys, start=1):
            for j, method in enumerate(METHODS):
                fig.add_trace(
                    go.Box(
                        y=[float(dict_win_rate_seed[s][split][key][j]) for s in seeds],
                        name=method,
                        legendgroup=method,
                        marker_color=METHOD_COLORS[method],
                        boxmean=True,
                        showlegend=(
                            row == 1 and col == 1
                        ),  # one legend entry per method
                    ),
                    row=row,
                    col=col,
                )

    fig.update_layout(
        height=750,
        width=max(1100, 230 * cols),
        title="Win-rate distribution across seeds",
        legend=LEGEND_RIGHT,
        margin=dict(l=40, r=220, t=90, b=40),
    )
    fig.update_yaxes(range=[0, 1])
    fig.update_yaxes(title_text="win_rate (P(rank=1))", row=1, col=1)

    # row labels
    for text, y in (("Train", 1.08), ("Test", 0.48)):
        fig.add_annotation(
            text=text,
            x=0.5,
            y=y,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=14),
        )

    _apply_publication_style(fig)
    _save(fig, cf, "win_rate")
    return fig


def print_mean_std_metrics(
    dict_metrics_seed: dict,
    dict_win_rate_seed: dict,
    class_name_map: dict | None = None,
) -> None:
    """Print mean ± std over seeds of the per-epoch metrics and of the win-rates."""
    print("=" * 80)
    print("METRICS ACROSS SEEDS (mean ± std)")
    print("=" * 80)

    metrics = (
        ("Acc", "acc"),
        ("Loss_total", "loss_total"),
        ("Loss_CE", "loss_ce"),
        ("Loss_MSE", "loss_mse"),
    )
    for split in SPLITS:
        print(f"\n[{split.upper()}]")
        stacked = {
            label: _stack_metric(dict_metrics_seed, split, key)
            for label, key in metrics
        }
        n_epochs = stacked["Acc"].shape[1]
        for ep in range(n_epochs):
            parts = [
                f"{label}: {v[:, ep].mean():.4f} ± {v[:, ep].std():.4f}"
                for label, v in stacked.items()
            ]
            print(f"Epoch {ep + 1:02d} | " + " | ".join(parts))

    print("\n" + "=" * 80)
    print("WIN-RATE ACROSS SEEDS (mean ± std)")
    print("=" * 80)

    seeds = sorted(dict_win_rate_seed)
    for split in SPLITS:
        print(f"\n[{split.upper()}]")
        for key in _win_rate_keys(dict_win_rate_seed[seeds[0]][split]):
            win_rates = np.stack(
                [dict_win_rate_seed[s][split][key] for s in seeds]
            )  # (S, 3)
            mean, std = win_rates.mean(axis=0), win_rates.std(axis=0)
            print(f"\nClass: {_class_label(key, class_name_map)}")
            print(
                "  "
                + " | ".join(
                    f"{m}: {mean[j]:.4f} ± {std[j]:.4f}" for j, m in enumerate(METHODS)
                )
            )
