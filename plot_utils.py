import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from collections import defaultdict
import os


_METRIC_LABELS = {
    "accuracy": "Average Per-Supplier Accuracy",
    "f1": "Average Per-Supplier F1",
}


def _metric_by_popularity(y_test, y_pred, y_train, supplier_list, metric="accuracy"):
    """Compute (x, y) series: training participation count -> mean per-supplier metric.

    metric:
        "accuracy" — recall per supplier: TP / (TP + FN)
        "f1"       — F1 per supplier: 2*P*R / (P + R)
    """
    if metric not in _METRIC_LABELS:
        raise ValueError(f"Unknown metric: {metric!r}. Expected one of {list(_METRIC_LABELS)}.")

    test_matrix = y_test.toarray() if sparse.issparse(y_test) else np.asarray(y_test)
    pred_matrix = y_pred.toarray() if sparse.issparse(y_pred) else np.asarray(y_pred)
    train_matrix = y_train.toarray() if sparse.issparse(y_train) else np.asarray(y_train)

    train_counts = train_matrix.sum(axis=0)
    test_counts = test_matrix.sum(axis=0)
    tp = ((test_matrix == 1) & (pred_matrix == 1)).sum(axis=0)
    pred_counts = pred_matrix.sum(axis=0)

    count_to_values = defaultdict(list)
    for j in range(len(supplier_list)):
        train_count = int(train_counts[j])
        test_count = int(test_counts[j])
        if train_count == 0 or test_count == 0:
            continue

        if metric == "accuracy":
            value = tp[j] / test_count
        else:  # f1
            precision = tp[j] / pred_counts[j] if pred_counts[j] > 0 else 0.0
            recall = tp[j] / test_count
            value = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        count_to_values[train_count].append(value)

    x_values = sorted(count_to_values.keys())
    y_values = [np.mean(count_to_values[c]) for c in x_values]
    return x_values, y_values


def plot_accuracy_vs_popularity(y_test, y_pred, y_train, supplier_list, output_dir, timestamp,
                                metric="accuracy"):
    """Plot per-supplier metric averaged by participation count (popularity).

    Suppliers are grouped by their training-set participation count; suppliers
    not present in the test set are excluded. Values within each group are
    averaged to produce one datapoint.

    Args:
        y_test: ground-truth binary matrix (sparse CSR or dense), shape (n_rows, n_suppliers)
        y_pred: prediction binary matrix (dense or sparse), shape (n_rows, n_suppliers)
        y_train: training binary matrix (sparse CSR or dense), shape (n_train_rows, n_suppliers)
        supplier_list: list of supplier ID strings, length n_suppliers
        output_dir: directory to save the plot
        timestamp: string timestamp for the filename
        metric: "accuracy" or "f1"

    Returns:
        Path to the saved plot file.
    """
    x_values, y_values = _metric_by_popularity(y_test, y_pred, y_train, supplier_list, metric)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(x_values, y_values, alpha=0.6, edgecolors="k", linewidths=0.5)
    ax.set_xlabel("Supplier Participation Count (# training auctions)")
    ax.set_ylabel(_METRIC_LABELS[metric])
    ax.set_title(f"Prediction {metric.upper()} vs Supplier Popularity")
    ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, f"{metric}_vs_popularity_{timestamp}.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"  {metric} vs popularity plot saved: {plot_path}")
    return plot_path


def plot_accuracy_vs_popularity_comparison(y_test, y_pred_a, y_pred_b, y_train,
                                           supplier_list, output_dir, timestamp,
                                           label_a="Pipeline A", label_b="Pipeline B",
                                           metric="accuracy"):
    """Compare per-supplier metric vs training popularity for two pipelines on one chart.

    Args:
        y_test: ground-truth binary matrix, shape (n_rows, n_suppliers)
        y_pred_a, y_pred_b: prediction binary matrices from two pipelines
        y_train: training binary matrix, shape (n_train_rows, n_suppliers)
        supplier_list: list of supplier ID strings
        output_dir: directory to save the plot
        timestamp: string timestamp for the filename
        label_a, label_b: legend labels for the two pipelines
        metric: "accuracy" or "f1"

    Returns:
        Path to the saved plot file.
    """
    x_a, y_a = _metric_by_popularity(y_test, y_pred_a, y_train, supplier_list, metric)
    x_b, y_b = _metric_by_popularity(y_test, y_pred_b, y_train, supplier_list, metric)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_a, y_a, marker="o", markersize=4, alpha=0.8, label=label_a)
    ax.plot(x_b, y_b, marker="s", markersize=4, alpha=0.8, label=label_b)
    ax.set_xlabel("Supplier Participation Count (# training auctions)")
    ax.set_ylabel(_METRIC_LABELS[metric])
    ax.set_title(f"Prediction {metric.upper()} vs Supplier Popularity")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()

    plot_path = os.path.join(output_dir, f"{metric}_vs_popularity_comparison_{timestamp}.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"  {metric} vs popularity comparison plot saved: {plot_path}")
    return plot_path
