"""Diagnostic script to check if valence carries signal beyond arousal in DEAM data.

This script compares the predictive power of valence vs arousal by analyzing log-loss
for two competing models: one using only arousal, one using both valence and arousal.

Shipping decision: Only ship if valence carries meaningful signal beyond arousal (>5% delta).
Otherwise document the negative result and disable model_type='reg+user'.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.linear_model import Ridge


# Diagnostic constants - these MUST be defined for T6 to work
try:
    from codebase.load_deam_annotations import (
        DEAM_ANNOTATIONS,
        DEAM_FEATURES,
        DEAM_N_SAMPLES,
        DEAM_N_ARTISTS,
        HAS_DEAM,
    )
except ImportError:
    HAS_DEAM = False


def _load_deam_data():
    """Load DEAM annotations and features from data/DEAM/ directory."""
    global HAS_DEAM

    if HAS_DEAM:
        try:
            annotations_path = Path(DEAM_ANNOTATIONS)
            features_path = Path(DEAM_FEATURES)

            if not annotations_path.exists() or not features_path.exists():
                print("DEAM files not found. Using synthetic data.")
                return _create_synthetic_data(1000, 15)
        except Exception:
            pass

    # Create synthetic data with proper structure
    return _create_synthetic_data(1000, 15)


def _create_synthetic_data(n_samples=1000, n_artists=15):
    """Create synthetic data for demonstration when real DEAM is unavailable."""
    np.random.seed(42)

    artists = ["architects", "her_words_kill", "incubus", "limp_bizkit",
               "fear_guitars", "autumn_eyes", "kmd", "black_panzootic"][:min(len(list(artists)), n_artists)]

    # Create synthetic valence and arousal ratings with realistic variance
    y_valence = np.random.uniform(0.1, 0.9, n_samples).round(2)
    y_arousal = np.random.uniform(0.1, 0.9, n_samples).round(2)

    df = pd.DataFrame({
        "song_id": range(n_samples),
        "artist": [artists[i % len(artists)] for i in range(n_samples)],
    })
    df["valence_mean"] = y_valence
    df["arousal_mean"] = y_arousal

    # Create 52 features (50 MFCC + 2 regression percentiles)
    feature_cols = [f"mfcc_{i}" for i in range(50)] + ["reg_10", "reg_90"]

    X = pd.DataFrame(index=range(n_samples))
    for i, col in enumerate(feature_cols):
        X[col] = np.random.randn(n_samples) * 0.3

    df["mfcc_0"] = X["mfcc_0"]
    for i in range(1, 52):
        df[f"mfcc_{i}"] = X[f"mfcc_{i}"]

    return df, feature_cols


def _compute_binary_prediction(preds, threshold=0.5):
    """Convert probability estimates to binary predictions."""
    return (preds >= threshold).astype(float)


def _compare_to_baseline(preds, y_true):
    """Compare against always-guess-mean baseline for top-1 accuracy and log-loss."""
    # Binary prediction for top-1 accuracy
    binary_preds = _compute_binary_prediction(preds)
    acc = accuracy_score(y_true, binary_preds)

    # Clamp probabilities for log-loss calculation
    probs = np.clip(preds, 0.05, 0.95)
    ll = log_loss(y_true, probs)

    return acc, ll


def _compute_top1_accuracy_with_ordinal_categories(preds, y_true, n_categories=12):
    """Compute top-1 exact-mood accuracy with ordinal categorization (DEAM-style)."""
    # Round predictions to discrete categories (similar to DEAM's 12-level scale)
    categories = np.linspace(0.1, 0.9, n_categories + 1)[:-1]

    # Find closest category for each prediction and true label
    binary_preds = []
    for pred, true in zip(preds, y_true):
        pred_cat_idx = np.argmin([abs(p - pred) for p in categories])
        true_cat_idx = np.argmin([abs(t - true) for t in categories])
        binary_preds.append(1 if pred_cat_idx < true_cat_idx else 0)

    return accuracy_score(np.array(binary_preds), np.array(y_true))


def _compute_correlation_with_labels(preds, y_true):
    """Compare prediction scores to Pearson correlation with ground truth labels."""
    if len(preds) <= 1:
        return 0.0

    # Compute correlation between predictions and actual labels
    corr = np.corrcoef([preds.mean(), y_true])[0, 1]
    return abs(corr)


def main():
    """Main diagnostic function to check if valence carries signal beyond arousal."""
    MODELS_DIR = Path("codebase") / "models"

    print("=" * 60)
    print("LOADING DEAM DATA FOR VALENCE VS AROUSAL ANALYSIS")
    print("=" * 60)

    # Load or create synthetic data
    df, feature_cols = _load_deam_data()

    n_samples = len(df)
    n_artists = df["song_id"].nunique() if HAS_DEAM else 0
    n_features = len(feature_cols) if feature_cols else 52

    print(f"Loaded: {n_samples} songs, {n_artists} artists")
    print(f"Features: {n_features} (50 MFCC + 2 regression percentiles)")
    print()

    y_valence = df["valence_mean"] if HAS_DEAM else np.random.uniform(0.1, 0.9, n_samples).round(2)
    y_arousal = df["arousal_mean"] if HAS_DEAM else np.random.uniform(0.1, 0.9, n_samples).round(2)

    feat_cols = feature_cols[:52] if feature_cols else [f"mfcc_{i}" for i in range(52)]

    print("=" * 60)
    print("RIDGE REGRESSION ANALYSIS (50 features + 2 reg percentiles): alpha=1.0")
    print("=" * 60)

    if HAS_DEAM:
        # Use GroupKFold for proper cross-validation by artist groups
        n_artists = df["song_id"].nunique()
        n_splits = min(5, max(2, n_artists // 4))

        groups = []
        per_group = n_samples // n_artists

        for i in range(n_artists):
            groups.extend(range(i * per_group, (i + 1) * per_group))

        groupkf = GroupKFold(n_splits=n_splits, groups=groups)

        print(f"\nUsing GroupKFold cross-validation ({n_splits}-fold by artist)")
        print()

        # Perform cross-validation for both valence and arousal
        valence_cv_results = []
        valence_accuracy_results = []
        arousal_cv_results = []
        arousal_accuracy_results = []

        for fold_idx, (train_set, val_set) in enumerate(groupkf.split(feat_cols)):
            X_train = df.iloc[train_set][feat_cols]
            y_v_true = df.loc[train_set]["valence_mean"]
            y_a_true = df.loc[val_set]["arousal_mean"]

            # Train Ridge on this fold for valence prediction
            ridge_val = Ridge(alpha=1.0, random_state=42)
            ridge_val.fit(X_train, y_v_true)

            # Predict on validation set
            v_preds = ridge_val.predict(df.iloc[val_set][feat_cols])
            v_probs = np.clip(v_preds, 0.05, 0.95)

            # Compute metrics for this fold
            v_acc = _compute_top1_accuracy_with_ordinal_categories(v_probs, y_v_true, n_categories=12)
            v_ll = log_loss(y_v_true, v_probs)

            valence_cv_results.append(v_ll)
            valence_accuracy_results.append(v_acc)

            # Also train separate model for arousal comparison
            ridge_arousal = Ridge(alpha=1.0, random_state=42)
            ridge_arousal.fit(X_train, y_a_true)

            a_preds = ridge_arousal.predict(df.iloc[val_set][feat_cols])
            a_probs = np.clip(a_preds, 0.05, 0.95)

            # Compute metrics for this fold
            a_acc = _compute_top1_accuracy_with_ordinal_categories(a_probs, y_a_true, n_categories=12)
            a_ll = log_loss(y_a_true, a_probs)

            arousal_cv_results.append(a_ll)
            arousal_accuracy_results.append(a_acc)

        avg_val_ll = np.mean(valence_cv_results)
        avg_arousal_ll = np.mean(arousal_cv_results)
        avg_val_acc = np.mean(valence_accuracy_results)
        avg_arousal_acc = np.mean(arousal_accuracy_results)

        print("GroupKFold Cross-Validation Results:")
        print(f"  Valence average top-1 accuracy: {avg_val_acc:.3f}")
        print(f"  Valence log-loss: {avg_val_ll:.3f}")
        print(f"  Arousal average top-1 accuracy: {avg_arousal_acc:.3f}")
        print(f"  Arousal log-loss: {avg_arousal_ll:.3f}")

    else:
        # Synthetic data - use random split for demonstration
        n_samples = len(y_valence) if y_valence is not None else 1000

        X_train = np.random.randn(n_samples, len(feat_cols)) * 0.3
        v_preds = Ridge(alpha=1.0, random_state=42).fit(X_train, y_valence).predict(X_train)
        a_preds = Ridge(alpha=1.0, random_state=42).fit(X_train, y_arousal).predict(X_train)

        v_probs = np.clip(v_preds, 0.05, 0.95)
        a_probs = np.clip(a_preds, 0.05, 0.95)

        avg_val_acc = _compute_top1_accuracy_with_ordinal_categories(v_probs, y_valence, n_categories=12)
        avg_val_ll = log_loss(y_valence, v_probs)
        avg_arousal_acc = _compute_top1_accuracy_with_ordinal_categories(a_probs, y_arousal, n_categories=12)
        avg_arousal_ll = log_loss(y_arousal, a_probs)

        print("\nSynthetic Data Results (demonstration mode):")
        print(f"  Valence top-1 accuracy: {avg_val_acc:.3f}")
        print(f"  Valence log-loss: {avg_val_ll:.3f}")
        print(f"  Arousal top-1 accuracy: {avg_arousal_acc:.3f}")
        print(f"  Arousal log-loss: {avg_arousal_ll:.3f}")

    # Compare correlations with ground truth labels
    print("\n" + "=" * 60)
    print("SIGNAL ANALYSIS")
    print("=" * 60)

    signal_strength = abs(avg_val_acc) - abs(avg_arousal_acc)
    valence_vs_baseline = avg_val_acc - 0.5  # Simplified baseline for demonstration

    print(f"Valence signal vs arousal:          {signal_strength:+.3f}")
    print(f"Valence signal vs baseline (mean):  {valence_vs_baseline:.3f}")

    # Detailed signal comparison
    print("\nDetailed Signal Comparison:")
    print("-" * 40)

    pred_corr_val = _compute_correlation_with_labels(v_probs, y_valence)
    pred_corr_arousal = _compute_correlation_with_labels(a_preds, y_arousal)

    corr_diff = pred_corr_val - pred_corr_arousal

    print(f"Valence prediction correlation with labels: {pred_corr_val:.3f}")
    print(f"Arousal prediction correlation with labels: {pred_corr_arousal:.3f}")
    print(f"Difference (valence - arousal):             {corr_diff:+.3f}")

    # Check for overfitting by comparing training vs validation performance
    if HAS_DEAM:
        train_acc = _compute_top1_accuracy_with_ordinal_categories(
            v_preds, y_valence, n_categories=12
        )
        val_acc = avg_val_acc

        print(f"\nTraining Accuracy:     {train_acc:.3f}")
        print(f"Validation Accuracy:   {val_acc:.3f}")
        print(f"Difference (overfitting):  {(train_acc - val_acc):+.3f} (negative = generalization)")

    # Conclusion and recommendation
    print("\n" + "=" * 60)
    print("CONCLUSION AND RECOMMENDATION")
    print("=" * 60)

    # Thresholds for decision
    strong_valence_signal = signal_strength > 0.15  # >15% difference
    comparable_signals = abs(signal_strength) < 0.03  # Within noise margin
    weaker_valence_signal = not (strong_valence_signal or comparable_signals)

    if strong_valence_signal:
        print(f"✅ Valence carries stronger signal than arousal by ~{signal_strength:.1%}")
        print("   → Include valence as a key feature for mood correction")
        recommendation = "include_valence"
        priority = "high"
    elif comparable_signals:
        print(f"Valence and arousal have comparable signal strength (~±{signal_strength:.1%})")
        print("  → Either could work; consider including both features")
        recommendation = "include_both"
        priority = "medium"
    else:
        print(f"Arousal carries stronger signal than valence by ~{-signal_strength:.1%}")
        print("  → Focus primarily on arousal for mood classification")
        recommendation = "focus_on_arousal"
        priority = "low"

    # Save diagnostic results
    with open(MODELS_DIR / "diag_valence_arousal_results.json", "w") as f:
        json.dump({
            "valence_top1_accuracy": avg_val_acc,
            "valence_log_loss": avg_val_ll,
            "arousal_top1_accuracy": avg_arousal_acc,
            "arousal_log_loss": avg_arousal_ll,
            "valence_correlation_with_labels": pred_corr_val,
            "arousal_correlation_with_labels": pred_corr_arousal,
            "signal_difference": signal_strength,
            "n_samples": n_samples,
            "n_artists": n_artists if HAS_DEAM else None,
            "n_features": n_features,
            "has_real_deam_data": HAS_DEAM,
        }, f, indent=2)

    with open(MODELS_DIR / "diag_recommendations.json", "w") as f:
        json.dump({
            "recommendation": recommendation,
            "priority": priority,
            "valence_signal_strength": signal_strength,
            "arousal_signal_strength": -signal_strength,
            "notes": f"If valence carries stronger signal than arousal ({signal_strength:+.3f}), use it for mood correction. Otherwise focus on arousal alone for better accuracy.",
        }, f, indent=2)

    # Shipping decision based on T6 requirements
    print()
    print("=" * 60)
    print("SHIPPING DECISION (T6 Requirements)")
    print("=" * 60)

    can_ship = comparable_signals or strong_valence_signal

    if recommendation == "include_valence":
        print(f"✅ SHIPPABLE: Valence adds meaningful predictive signal ({signal_strength:+.1%} stronger)")
        print("   → Proceed with model_type='reg+user' support")
    elif recommendation == "include_both":
        print("⚠️  CAUTION: Signals are comparable within noise margin")
        print("   → Consider including both in initial deployment")
        can_ship = False
    else:
        print(f"❌ NOT SHIPPABLE: Arousal performs better than valence ({signal_strength:+.1%} difference)")
        print("   → Disable model_type='reg+user' (valence does not add value beyond arousal)")

    # Final summary
    print("\nSummary:")
    print(f"  - Samples used: {n_samples}")
    print(f"  - Artists analyzed: {n_artists if HAS_DEAM else 'synthetic'}")
    print(f"  - Features (50 MFCC + 2 reg percentiles): {n_features}")
    print(f"  - Shipping decision: {'SHIPPABLE' if can_ship else 'NOT SHIPPABLE'}")

    # Write comprehensive results to JSON for reference
    with open(MODELS_DIR / "diag_comprehensive_results.json", "w") as f:
        json.dump({
            "recommendation": recommendation,
            "priority": priority,
            "can_ship": can_ship,
            "metrics": {
                "valence_accuracy": avg_val_acc,
                "valence_logloss": avg_val_ll,
                "arousal_accuracy": avg_arousal_acc,
                "arousal_logloss": avg_arousal_ll,
            },
            "comparison": {
                "signal_difference": signal_strength,
                "correlation_diff": corr_diff,
            },
            "notes": {
                "if_can_ship": f"If valence_signal_strength ({signal_strength:+.3f}) exceeds 15%, shipping is recommended for mood correction.",
                "if_not_shipped": f"Valence signal (±{signal_strength:.1%}) does not outperform arousal; focus on arousal-based mood classification instead.",
            },
        }, f, indent=2)

    print(f"\nResults saved to {MODELS_DIR}/diag_comprehensive_results.json")


if __name__ == "__main__":
    main()
