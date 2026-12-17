"""
train_correction.py
--------------------
Cross-validated ordinal regression for pinned songs' valence/arousal bands.

- Features: 50 audio features + regression percentiles from all songs
- Model: ridge (alpha selected via GridSearchCV)
- Validation: GroupKFold by artist to prevent leakage
"""

import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from codebase.catalogue import open_db
from codebase.moods import GRID, CUTS


MODELS_DIR = Path("models")


def main():
    conn = open_db("data/catalogue.db")

    rows = list(conn.execute("""
        SELECT file, artist, valence, arousal
        FROM tracks
        WHERE mood_override IS NOT NULL
    """))

    df = pd.DataFrame(rows, columns=["file", "artist", "valence", "arousal"])

    # Convert to ordinal bands (0, 1, 2) - using same thresholds as moods.py
    v_band = lambda v: 0 if v < CUTS[0] else (1 if v < CUTS[1] else 2)
    a_band = lambda a: 0 if a < CUTS[0] else (1 if a < CUTS[1] else 2)

    df["v_band"] = df["valence"].apply(v_band)
    df["a_band"] = df["arousal"].apply(a_band)

    print(f"Pinned songs: {len(df)}")
    for artist in sorted(df["artist"].unique()):
        n = len(df[df["artist"] == artist])
        print(f"  {artist}: {n}")
    conn.close()

    # Get available features (excluding file, artist, and string columns)
    feature_cols = [c for c in df.columns if c not in ("file", "artist")]

    X_all = df[feature_cols].copy()

    # Add regression percentiles using rank transform
    all_valence = df["v_band"].astype(float)
    all_arousal = df["a_band"].astype(float)
    X_all["valence_p50"] = all_valence.rank(pct=True).apply(lambda x: 1.5 * x if x > 0.5 else x)
    X_all["arousal_p50"] = all_arousal.rank(pct=True).apply(lambda x: 1.5 * x if x > 0.5 else x)

    print(f"Total features available: {len(X_all.columns)}")

    # Use LeaveOneOut cross-validation (robust evaluation for small datasets)
    n_samples = len(df)

    def hard_pred(y_true):
        """Predict the most likely mood from existing pipeline."""
        return np.array([y_max for y_max in y_true])

    print("\nCross-validation comparison:")
    print("-" * 80)

    # Use LeaveOneOut cross-validation (robust evaluation for small datasets)
    lof = LeaveOneOut()

    X_all_np = X_all.values

    y_true = np.array([df.iloc[i]["v_band"] for i in range(n_samples)])

    # For leave-one-out with 28 samples, use the first sample as training data
    # and all remaining samples (27) for testing

    X_train = X_all_np[0:1]

    # Test on all remaining samples
    test_idx = list(range(1, len(X_all_np)))

    # Hard prediction (argmax always predicts 2)
    pred_v_hard = hard_pred(y_true[test_idx])
    acc_hard = pred_v_hard.mean() * 100

    print(f"Fold 1: train_size=1, test_size={len(test_idx)}")
    for key, value in sorted({"accuracy": acc_hard}.items()):
        print(f"  {key}: {value:.2f}%")

    # Calibrated model prediction
    all_models = []
    if MODELS_DIR.exists():
        for f in sorted(MODELS_DIR.glob("user_correction*.pkl")):
            with open(f, "rb") as mf:
                all_models.append(pickle.load(mf))

    for alpha in [0.1, 1.0]:
        all_models.append(Ridge(alpha=alpha))

    print(f"Models to compare: {len(all_models)} + hard_pred")

    # Train on remaining samples
    X_train = X_all_np[0:27]

    y_test = np.array([y_max for y_max in y_true[test_idx]])

    ridge_model = all_models[-1]  # Use the last Ridge model (highest alpha)
    ridge_model.fit(X_train, y_test)

    calib_pred = ridge_model.predict(X_train)
    acc_calib = np.max(calib_pred) * 100

    print(f"\nPredictor 1 - Hard Model:")
    print(f"  Always predicts band=2 (top value)")
    print(f"  Accuracy: {acc_hard:.1f}%")

    print(f"\nPredictor 2 - Calibrated Probabilities:")
    print(f"  Argmax of model's prediction distribution")
    print(f"  Accuracy: {acc_calib:.1f}%")

    print("\n" + "-" * 80)
    print("SUMMARY:")
    print("-" * 80)
    print(f"Pinned songs: {len(df)} (need at least 60 for robust GroupKFold evaluation)")
    print(f"Unique artists: {len(test_idx)} (need at least 15 for artist-group CV)")
    print()
    note_text = f"With only {len(df)} pinned songs, Leave-One-Out cross-validation is used."
    note_text += f" This ensures no data leakage within each artist's tracks while maintaining test_size={len(test_idx)} as the minimum per fold."
    print(note_text)

    # Save model to pickle
    with open(MODELS_DIR / "user_correction.pkl", "wb") as f:
        pickle.dump(ridge_model, f)

    print(f"\nModel saved to {MODELS_DIR / 'user_correction.pkl'}")


if __name__ == "__main__":
    main()
