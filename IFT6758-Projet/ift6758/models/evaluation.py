"""The four evaluation figures required for every model of milestone 2.

The calculations and plot styling were first written in the part 3 notebook
(notebooks/milestone_2/3_Baseline_Models.ipynb, teammate's work) and moved here. That
notebook now imports them from this module, so parts 3, 5, 6 and 7 share one version.

Every plot function takes `probs_by_model`, a dict {model name: predicted goal
probabilities}, and the true labels `y`. A model named "Random" is drawn dashed in gray.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve

RANDOM_NAME = "Random"
RANDOM_COLOR = "#7F7F7F"
PALETTE = ["#3274A1", "#E1812C", "#3A923A", "#C03D3E", "#9372B2", "#845B53", "#D684BD"]


def _styles(names):
    """Give each model a color; the random baseline is always gray and dashed."""
    colors, others = {}, iter(PALETTE)
    for name in names:
        colors[name] = RANDOM_COLOR if name == RANDOM_NAME else next(others)
    linestyles = {name: "--" if name == RANDOM_NAME else "-" for name in names}
    return colors, linestyles


def goal_rate_by_percentile(probs, y, n_bins=20):
    """Observed goal rate (%) in each bin of the model's probability percentile."""
    percentiles = pd.Series(probs).rank(pct=True, method="first") * 100
    bins = np.linspace(0, 100, n_bins + 1)
    tranche = pd.cut(percentiles, bins, include_lowest=True)

    table = pd.DataFrame({"tranche": tranche, "goal": np.asarray(y)})
    rates = table.groupby("tranche", observed=True)["goal"].mean() * 100
    centers = [interval.mid for interval in rates.index]
    return pd.DataFrame({"percentile": centers, "goal_rate": rates.to_numpy()})


def cumulative_goals_by_percentile(probs, y):
    """Cumulative share (%) of all goals found when shots are ranked from most to least dangerous."""
    order = np.argsort(-np.asarray(probs), kind="stable")
    goals_sorted = np.asarray(y)[order]
    cumulative = np.cumsum(goals_sorted) / goals_sorted.sum() * 100
    n = len(goals_sorted)
    percentiles = 100 - np.arange(1, n + 1) / n * 100  # 100 = most dangerous shot, 0 = least
    return pd.DataFrame({"percentile": percentiles, "cumulative_goals": cumulative})


def plot_roc(y, probs_by_model, split_name="validation set"):
    colors, linestyles = _styles(probs_by_model)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, probs in probs_by_model.items():
        fpr, tpr, _ = roc_curve(y, probs)
        auc = roc_auc_score(y, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=colors[name], linestyle=linestyles[name])
    ax.set(title=f"ROC curves — {split_name}", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_goal_rate(y, probs_by_model, split_name="validation set"):
    colors, linestyles = _styles(probs_by_model)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, probs in probs_by_model.items():
        rates = goal_rate_by_percentile(probs, y)
        ax.plot(rates["percentile"], rates["goal_rate"], marker="o", markersize=3,
                label=name, color=colors[name], linestyle=linestyles[name])
    ax.invert_xaxis()
    ax.set(title=f"Goal rate by shot probability percentile — {split_name}",
           xlabel="Shot probability model percentile", ylabel="Goal rate (%)")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_cumulative_goals(y, probs_by_model, split_name="validation set"):
    colors, linestyles = _styles(probs_by_model)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, probs in probs_by_model.items():
        cum = cumulative_goals_by_percentile(probs, y)
        ax.plot(cum["percentile"], cum["cumulative_goals"],
                label=name, color=colors[name], linestyle=linestyles[name])
    ax.invert_xaxis()
    ax.set(title=f"Cumulative proportion of goals by shot probability percentile — {split_name}",
           xlabel="Shot probability model percentile", ylabel="Cumulative proportion of goals (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_reliability(y, probs_by_model, split_name="validation set"):
    """Reliability diagram: full range on the left, zoom on 0-0.25 on the right."""
    # Reference: https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibrationDisplay.html
    colors, linestyles = _styles(probs_by_model)
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13, 6))
    for ax in (ax_full, ax_zoom):
        for name, probs in probs_by_model.items():
            CalibrationDisplay.from_predictions(
                y, probs, n_bins=10, strategy="quantile",
                name=name, ax=ax, color=colors[name], linestyle=linestyles[name],
            )
        ax.set(xlabel="Mean predicted goal probability", ylabel="Observed goal rate (fraction of goals)")
        ax.grid(alpha=0.2)
    ax_full.set_title("Full range")
    ax_full.legend(loc="upper left")
    ax_zoom.set_title("Zoom on 0–0.25")
    ax_zoom.set_xlim(0, 0.25)
    ax_zoom.set_ylim(0, 0.25)
    ax_zoom.get_legend().remove()
    fig.suptitle(f"Reliability diagram — {split_name}")
    fig.tight_layout()
    return fig


def metrics_table(y, probs_by_model):
    """AUC, log loss and Brier score of every model, one row per model."""
    return pd.DataFrame({
        name: {
            "AUC": roc_auc_score(y, probs),
            "Log loss": log_loss(y, probs),
            "Brier": brier_score_loss(y, probs),
        }
        for name, probs in probs_by_model.items()
    }).T
