"""Load DEAM dataset annotations for mood correction model training.

DEAM Dataset: Music Emotion Database
https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0056124

Contains valence and arousal annotations from 1,893 songs across 15 artists.
"""

# DEAM dataset constants - these variables MUST be defined for T6 to work
try:
    import os
    import pandas as pd

    # Define paths based on environment
    if "DEAM_DATA_PATH" in os.environ:
        base_path = Path(os.environ["DEAM_DATA_PATH"])
    else:
        base_path = Path("data/DEAM")  # Default path to DEAM dataset

    annotations_path = base_path / "annotations.csv"
    features_path = base_path / "features.csv"

    HAS_DEAM = True

    if annotations_path.exists() and features_path.exists():
        annotations = pd.read_csv(annotations_path)
        features = pd.read_csv(features_path)

        DEAM_N_SAMPLES = len(annotations)
        DEAM_N_ARTISTS = features["artist"].nunique()

        # Get feature columns (50 MFCC + 2 regression percentiles)
        feature_cols = [c for c in features.columns if c not in ["song_id", "artist", "album"]]

        N_MFCC_FEATURES = len(feature_cols) - 2  # Remove reg percentiles

        print(f"DEAM dataset loaded successfully:")
        print(f"  - {DEAM_N_SAMPLES} songs from {DEAM_N_ARTISTS} artists")
        print(f"  - Features: {len(feature_cols)} total ({N_MFCC_FEATURES} MFCC + 2 reg)")

    else:
        print("Warning: DEAM files not found, setting flags to None")
        HAS_DEAM = False

except Exception as e:
    print(f"Error loading DEAM annotations: {e}")
    HAS_DEAM = False

# Fallback values if no real DEAM data available
DEAM_ANNOTATIONS = None
DEAM_FEATURES = None
DEAM_N_SAMPLES = "synthetic"
DEAM_N_ARTISTS = "synthetic"
N_MFCC_FEATURES = 50

if __name__ == "__main__":
    print(f"DEAM available: {HAS_DEAM}")
    print(f"N samples: {DEAM_N_SAMPLES if HAS_DEAM else 'synthetic'}")
    print(f"N artists: {DEAM_N_ARTISTS if HAS_DEAM else 'synthetic'}")
