import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf

from config import (
    AUGMENTATION_ENABLED,
    BASE_DIR,
    BATCH_SIZE,
    COLOR_MODE,
    ENABLE_FLIP,
    EPOCHS,
    IMG_SIZE,
    OUTPUT_DIR,
    SEED,
    VALIDATION_SPLIT,
)
from utils import (
    compute_classification_metrics,
    ensure_dir,
    plot_confusion_matrix,
    plot_training_curves,
    save_json,
    save_model_summary,
    save_predictions_csv,
    set_global_determinism,
)


def prepare_datasets(
    base_dir: Path, img_size: Tuple[int, int], batch_size: int, seed: int
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Create train, validation, and test datasets using directory structure."""
    train_dir = base_dir / "train"
    test_dir = base_dir / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Expected train/test folders inside {base_dir}. Check BASE_DIR in config.py."
        )

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=seed,
        color_mode=COLOR_MODE,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=seed,
        color_mode=COLOR_MODE,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
    )

    class_names = train_ds.class_names

    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        test_dir,
        seed=seed,
        color_mode=COLOR_MODE,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
        class_names=class_names,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)

    return train_ds, val_ds, test_ds, class_names


def get_data_augmentation(enable_flip: bool) -> tf.keras.Sequential:
    """Return augmentation pipeline with optional flips."""
    layers = [
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.05),
    ]
    if enable_flip:
        layers.append(tf.keras.layers.RandomFlip("horizontal"))
    return tf.keras.Sequential(layers, name="data_augmentation")


def build_model(
    input_shape: Tuple[int, int, int], num_classes: int, enable_flip: bool
) -> tf.keras.Model:
    """Construct a lightweight CNN."""
    inputs = tf.keras.Input(shape=input_shape)

    x = inputs
    if AUGMENTATION_ENABLED:
        x = get_data_augmentation(enable_flip)(x)
    x = tf.keras.layers.Rescaling(1.0 / 255)(x)

    for filters in (16, 32, 64):
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="alzheimers_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def extract_true_labels(dataset: tf.data.Dataset) -> np.ndarray:
    """Convert one-hot labels from the dataset into integer class indices."""
    labels = []
    for _, batch_labels in dataset:
        labels.append(np.argmax(batch_labels.numpy(), axis=1))
    return np.concatenate(labels, axis=0)


def main() -> None:
    if "PATH_TO_COMBINED_DATASET" in str(BASE_DIR):
        print("Please set BASE_DIR in config.py to the path containing 'Combined Dataset'.")
        sys.exit(1)

    if not BASE_DIR.exists():
        print(f"BASE_DIR does not exist: {BASE_DIR}")
        sys.exit(1)

    ensure_dir(OUTPUT_DIR)
    set_global_determinism(SEED)

    train_ds, val_ds, test_ds, class_names = prepare_datasets(
        BASE_DIR, IMG_SIZE, BATCH_SIZE, SEED
    )

    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 1)
    model = build_model(input_shape, num_classes=len(class_names), enable_flip=ENABLE_FLIP)
    save_model_summary(model, OUTPUT_DIR / "model_summary.txt")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )

    plot_training_curves(history, OUTPUT_DIR / "training_curves.png")

    probs = model.predict(test_ds)
    y_pred = np.argmax(probs, axis=1)
    y_true = extract_true_labels(test_ds)

    metrics, conf_matrix = compute_classification_metrics(y_true, y_pred, class_names)

    plot_confusion_matrix(conf_matrix, class_names, OUTPUT_DIR / "confusion_matrix.png")
    save_json(metrics, OUTPUT_DIR / "metrics.json")
    save_predictions_csv(OUTPUT_DIR / "predictions.csv", y_true, y_pred, class_names)

    print("Evaluation on test set:")
    print(f"Accuracy   : {metrics['accuracy']:.4f}")
    print(f"Macro F1   : {metrics['macro_f1']:.4f}")
    for cls_name, cls_metrics in metrics["per_class"].items():
        print(
            f"{cls_name:>20} - Precision: {cls_metrics['precision']:.4f}, "
            f"Recall: {cls_metrics['recall']:.4f}, F1: {cls_metrics['f1']:.4f}, "
            f"Support: {cls_metrics['support']}"
        )


if __name__ == "__main__":
    main()
