# Alzheimer's MRI CNN (Assessment 2 Practical)

Minimal, reproducible TensorFlow/Keras pipeline for four-way impairment classification using the provided local dataset.

## Setup
- Python 3.10+ recommended.
- Set `BASE_DIR` in `src/config.py` to the absolute path of your `Combined Dataset` directory (the folder that contains `train/` and `test/`).
- Install dependencies:
  ```bash
  python -m pip install -r requirements.txt
  ```

## Running
```bash
python src/train_eval.py
```

## What the script does
- Loads training data with an 80/20 train/validation split, grayscale mode, and fixed seed.
- Applies resize to `128x128`, scales pixels to `[0, 1]`, and uses light augmentation (small rotation/zoom). Horizontal flips are **off by default**; enable via `ENABLE_FLIP` in `config.py` if justified.
- Trains a lightweight 3-block CNN with Adam, categorical cross-entropy, EarlyStopping, and ReduceLROnPlateau.
- Evaluates on the imbalanced test split with accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix.
- Saves all artifacts to the `outputs/` directory:
  - `model_summary.txt`
  - `training_curves.png`
  - `confusion_matrix.png`
  - `metrics.json`
  - `predictions.csv`

## Reproducibility tips
- Seeds are set in `config.py` (`SEED`).
- `test_ds` uses `shuffle=False` to keep label order consistent with `predictions.csv`.
- Keep the directory names unchanged so class discovery stays consistent.
