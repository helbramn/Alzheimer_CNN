from pathlib import Path

# Path to the "Combined Dataset" directory (the folder containing train/ and test/).
BASE_DIR = Path(
    r"C:\Users\usuario\Desktop\MSMK\TOP-UP\ARTIFICIAL INTELIGENCE\ASSESSEMENT 2 AI\Alzheimer's Disease Multiclass Images Dataset\Alzheimer's Disease Multiclass Images Dataset\Combined Dataset"
)

# Image settings
IMG_SIZE = (128, 128)
COLOR_MODE = "grayscale"
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2

# Training settings
EPOCHS = 30
SEED = 42
AUGMENTATION_ENABLED = False
ENABLE_FLIP = False  # Flips are off by default; toggle to True only if justified.

# Output directory for all artifacts
OUTPUT_DIR = Path("outputs")
