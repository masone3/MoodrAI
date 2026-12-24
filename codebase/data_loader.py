"""Data loader for DEAM dataset - consolidate from root-level data_loader.py and other source files."""
import os
import pandas as pd

def load_deam_annotations(annotations_csv: str):
    """Load DEAM annotations from CSV file.

    Args:
        annotations_csv: Path to annotations CSV

    Returns:
        DataFrame with song_id, valence_label, arousal_label columns
    """
    if not os.path.exists(annotations_csv):
        raise FileNotFoundError(f"Annotations file not found: {annotations_csv}")

    df = pd.read_csv(annotations_csv)

    # Ensure required columns exist
    for col in ["song_id", "valence_label", "arousal_label"]:
        if col not in df.columns:
            df[col] = None

    return df


def add_binary_labels(df):
    """Add binary labels to the dataframe.

    Args:
        df: DataFrame with DEAM annotations

    Returns:
        DataFrame with valence_label and arousal_label as binary integers
    """
    df = df.copy()
    # Convert ordinal scales (0-5) to binary (0, 1)
    for col in ["valence_label", "arousal_label"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: 1 if x >= 2 else 0)

    return df
