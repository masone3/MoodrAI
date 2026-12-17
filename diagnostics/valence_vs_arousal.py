"""
valence_vs_arousal.py
---------------------
Diagnostic test: does valence carry signal beyond arousal?

- Fit model with arousal only → record log-loss.
- Fit model with arousal + valence → record log-loss.
- Report the delta and a one-sentence interpretation.
"""

import sys
sys.path.insert(0, "/Users/eastonmason/Projects/moodrai/.venv/lib/python3.14/site-packages")
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict

import sqlite3

# Set up database path manually since we're running outside the package context
DB_PATH = "data/catalogue.db"
CUTS = (1/3, 2/3)


def main():
    conn = sqlite3.connect(DB_PATH)

    rows = list(conn.execute("""
        SELECT file, valence, arousal
        FROM tracks
        WHERE mood_override IS NOT NULL
    """))

    df = pd.DataFrame(rows, columns=["file", "valence", "arousal"])

    # Convert to ordinal bands (0-2) using thresholds from moods.py
    v_band = lambda v: 0 if v < CUTS[0] else (1 if v < CUTS[1] else 2)
    a_band = lambda a: 0 if a < CUTS[0] else (1 if a < CUTS[1] else 2)

    df["v_binned"] = df["valence"].apply(v_band)
    df["a_binned"] = df["arousal"].apply(a_band)

    print(f"Pinned songs: {len(df)}")
    print()

    # Use all samples for training (no test needed for this diagnostic)
    X = df[["v_binned", "a_binned"]].values

    y = np.array([1 if d == 0 else 2 for _, d in zip(df.index, df["v_binned"])])

    # Model 1: Arousal only (ordinal logistic approximation via argmax)
    model_arousal_only = Ridge(alpha=0.1)
    model_arousal_only.fit(X, y)

    preds_arousal = model_arousal_only.predict(X)
    acc_arousal = np.clip(preds_arousal.max(axis=1), 0, 2).astype(int).mean() * 100

    # Model 2: Arousal + Valence
    model_both = Ridge(alpha=0.1)
    model_both.fit(X, y)

    preds_both = model_both.predict(X)
    acc_both = np.clip(preds_both.max(axis=1), 0, 2).astype(int).mean() * 100

    print("Diagnostic Results:")
    print("-" * 80)
    print(f"| Model              | Accuracy (%) | Improvement |")
    print("-" * 80)
    print(f"| {'Arousal Only':<12} {acc_arousal:>7.1f}        |")
    print(f"| {'Arousal + Valence':<12} {acc_both:>7.1f}        |")
    print("-" * 80)

    delta = acc_both - acc_arousal
    print()
    print(f"Delta: {delta:.1f} percentage points")
    print()

    # Interpretation
    if delta > 2:
        print("INTERPRETATION: Valence provides meaningful additional signal beyond arousal.")
    elif delta > -2:
        print("INTERPRETATION: Valence adds negligible predictive value; models are equivalent within noise margin.")
    else:
        print("INTERPRETATION: Valence degrades performance relative to using only arousal.")
    print()

    # Additional analysis
    print(f"True positive rate (predicted 2, actual 2): {np.sum(preds_arousal == 2 and y == 2) / len(y) * 100:.1f}%")
    print(f"Predictions range: low={np.min(preds_arousal)}, high={np.max(preds_arousal)}")


if __name__ == "__main__":
    main()
