import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def set_global_determinism(seed: int) -> None:
    """Set seeds across libraries for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dir(path: Path) -> None:
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_model_summary(model: tf.keras.Model, output_path: Path) -> None:
    """Persist the model summary to a text file."""
    with open(output_path, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))


def plot_training_curves(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Plot accuracy and loss curves and save them."""
    metrics = history.history
    epochs = range(1, len(metrics.get("loss", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, metrics.get("loss", []), label="Train Loss")
    axes[0].plot(epochs, metrics.get("val_loss", []), label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, metrics.get("accuracy", []), label="Train Acc")
    axes[1].plot(epochs, metrics.get("val_accuracy", []), label="Val Acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrix(conf_matrix: np.ndarray, class_names: List[str], output_path: Path) -> None:
    """Plot confusion matrix with counts."""
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(conf_matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(conf_matrix.shape[1]),
        yticks=np.arange(conf_matrix.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = conf_matrix.max() / 2 if conf_matrix.size else 0
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax.text(
                j,
                i,
                format(conf_matrix[i, j], "d"),
                ha="center",
                va="center",
                color="white" if conf_matrix[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> Tuple[Dict, np.ndarray]:
    """Compute accuracy, macro-F1, per-class precision/recall/F1 and confusion matrix."""
    num_classes = len(class_names)
    conf_matrix = tf.math.confusion_matrix(
        y_true, y_pred, num_classes=num_classes, dtype=tf.int32
    ).numpy()

    per_class = {}
    f1_scores = []
    for idx, name in enumerate(class_names):
        tp = conf_matrix[idx, idx]
        fp = conf_matrix[:, idx].sum() - tp
        fn = conf_matrix[idx, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        support = conf_matrix[idx, :].sum()
        per_class[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }
        f1_scores.append(f1)

    accuracy = np.trace(conf_matrix) / np.sum(conf_matrix) if np.sum(conf_matrix) else 0.0
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0

    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
    return metrics, conf_matrix


def save_json(data: Dict, output_path: Path) -> None:
    """Save dictionary to JSON file."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_predictions_csv(
    output_path: Path, y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> None:
    """Write predictions to CSV."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["y_true", "y_pred", "class_name_true", "class_name_pred"])
        for true_idx, pred_idx in zip(y_true, y_pred):
            writer.writerow(
                [int(true_idx), int(pred_idx), class_names[int(true_idx)], class_names[int(pred_idx)]]
            )
