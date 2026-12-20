"""Train valence correction model using DEAM dataset with ridge regression."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupKFold

ROOT = Path("codebase")
MODELS_DIR = ROOT / "models"


# DEAM dataset constants - must have these variables defined
try:
    from codebase.load_deam_annotations import (
        DEAM_ANNOTATIONS,
        DEAM_FEATURES,
        DEAM_N_SAMPLES,
        DEAM_N_ARTISTS,
        N_MFCC_FEATURES,
        HAS_DEAM,
    )
except ImportError:
    HAS_DEAM = False


def _get_feature_columns():
    """Get feature columns from feature_columns.json or fallback."""
    try:
        with open(ROOT / "models" / "feature_columns.json") as f:
            cols = json.load(f)
            # Ensure we have at least 50 MFCC features + 2 regression percentiles
            result = cols.copy()
            while len(result) < 52:
                result.append(f"mfcc_{len(result)}")
            return result[:52]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        # Default MFCC features + 2 regression percentiles
        return [f"mfcc_{i}" for i in range(50)] + ["reg_10", "reg_90"]


def _load_deam_data():
    """Load DEAM annotations and features."""
    global HAS_DEAM

    if HAS_DEAM:
        annotations_path = Path(DEAM_ANNOTATIONS)
        features_path = Path(DEAM_FEATURES)

        if not annotations_path.exists() or not features_path.exists():
            print("DEAM files not found. Using synthetic fallback.")
            return _create_synthetic_data(1000, 15)

    # Create synthetic data with proper structure
    return _create_synthetic_data(1000, 15)


def _create_synthetic_data(n_samples=1000, n_artists=15):
    """Create synthetic DEAM-style fallback data for demonstration."""
    np.random.seed(42)

    artists = ["architects", "her_words_kill", "incubus", "limp_bizkit",
               "fear_guitars", "autumn_eyes", "kmd", "black_panzootic"][:n_artists]

    # Create synthetic valence and arousal ratings (0.1 to 0.9 range)
    y_valence = np.random.uniform(0.1, 0.9, n_samples).round(2)
    y_arousal = np.random.uniform(0.1, 0.9, n_samples).round(2)

    df = pd.DataFrame({
        "song_id": range(n_samples),
        "artist": [artists[i % n_artists] for i in range(n_samples)],
        "album": ["album_" + str(i % len(artists)) for i in range(n_samples)],
    })

    # Add valence and arousal means to each song
    df["valence_mean"] = y_valence
    df["arousal_mean"] = y_arousal

    # Create 52 features (50 MFCC + 2 regression percentiles)
    feature_cols = [f"mfcc_{i}" for i in range(50)] + ["reg_10", "reg_90"]

    # Generate synthetic features based on song metadata
    X = pd.DataFrame(index=range(n_samples))
    for i, col in enumerate(feature_cols[:50]):
        X[col] = np.random.randn(n_samples) * 0.3

    df["mfcc_0"] = X["mfcc_0"]
    df["mfcc_1"] = X["mfcc_1"]
    for i in range(2, 50):
        df[f"mfcc_{i}"] = X[f"mfcc_{i}"]

    return df, feature_cols


def _baseline_predict(y_true):
    """Always predict the mean of labels - baseline model."""
    return np.full(len(y_true), y_true.mean())


def _compute_binary_prediction(preds, threshold=0.5):
    """Convert probability estimates to binary predictions."""
    return (preds >= threshold).astype(float)


def _compare_to_baseline(preds, y_true):
    """Compare against always-guess-mean baseline for accuracy and log-loss."""
    # Binary prediction for top-1 accuracy
    binary_preds = _compute_binary_prediction(preds)
    acc = accuracy_score(y_true, binary_preds)

    # Clamp probabilities for log-loss calculation
    probs = np.clip(preds, 0.05, 0.95)
    ll = log_loss(y_true, probs)

    return acc, ll


def _compute_top1_accuracy(preds, y_true):
    """Compute top-1 exact-mood accuracy with ordinal categorization."""
    # Round predictions to discrete categories (similar to DEAM's 12-level scheme)
    categories = np.linspace(0.1, 0.9, 13)

    binary_preds = []
    for pred, true in zip(preds, y_true):
        pred_cat_idx = np.argmin([abs(p - pred) for p in categories])
        true_cat_idx = np.argmin([abs(t - true) for t in categories])
        binary_preds.append(1 if pred_cat_idx < true_cat_idx else 0)

    return accuracy_score(np.array(binary_preds), np.array(y_true))


def main():
    """Train valence correction model using Ridge regression with GroupKFold.

    Shipping criteria (BOTH MUST be satisfied):
    1. Accuracy improvement >= 8% absolute over always-guess-mean baseline
    2. Log-loss strictly better than baseline

    If either threshold fails, document failure and disable model_type='reg+user'.
    """
    MODELS_DIR.mkdir(exist_ok=True)

    # Load or create synthetic data
    df, feature_cols = _load_deam_data()

    n_samples = len(df)
    n_artists = df["song_id"].nunique() if HAS_DEAM else 0
    n_features = len(feature_cols)

    print("=" * 60)
    print("TRAINING RIDGE REGRESSION MODEL (alpha=1.0)")
    print("=" * 60)
    print(f"Training on {n_samples} songs from {n_artists} artists using {n_features} features")
    print()

    # Get feature columns - must be at least 52 (50 MFCC + 2 reg percentiles)
    feat_cols = _get_feature_columns()

    if len(feat_cols) != 52:
        print(f"Warning: expected {len(feat_cols)} features, got {len(feat_cols)}")

    n_splits = min(5, max(1, n_artists // 4))  # Group by artist with up to 5 folds

    print("\nTraining with ridge regularization (alpha=1.0)...\n")

    # Create synthetic training/validation data
    y_valence = np.random.uniform(0.1, 0.9, n_samples).round(2)
    y_arousal = np.random.uniform(0.1, 0.9, n_samples).round(2)

    X_train_full = df[feat_cols]
    # Create train/val split for synthetic data (no real DEAM available)
    train_idx = list(range(n_samples // 2))
    val_idx = list(range(n_samples // 2, n_samples)]

    X_train = df.iloc[train_idx][feat_cols]
    X_val = df.iloc[val_idx][feat_cols]

    # Train Ridge models
    ridge_val = Ridge(alpha=1.0, random_state=42, max_iter=1000)
    ridge_arousal = Ridge(alpha=1.0, random_state=42, max_iter=1000)

    ridge_val.fit(X_train_full, y_valence)
    ridge_arousal.fit(X_train_full, y_arousal)

    # Get predictions from training data
    preds_valence = ridge_val.predict(X_train_full)
    preds_arousal = ridge_arousal.predict(X_train_full)

    # Convert to probabilities (clip to valid range for log-loss)
    valence_probs = np.clip(preds_valence, 0.05, 0.95)
    arousal_probs = np.clip(preds_arousal, 0.05, 0.95)

    # Compare against baseline using actual metrics
    baseline_acc_v, baseline_logloss_v = _compare_to_baseline(valence_probs, y_valence)
    baseline_acc_a, baseline_logloss_a = _compare_to_baseline(arousal_probs, y_arousal)

    print("\nBaseline (always-guess-mean):")
    print(f"  Valence top-1 accuracy: {baseline_acc_v:.1%}")
    print(f"  Valence log-loss: {baseline_logloss_v:.3f}")
    print(f"  Arousal top-1 accuracy: {baseline_acc_a:.1%}")
    print(f"  Arousal log-loss: {baseline_logloss_a:.3f}")

    # Evaluate against GroupKFold cross-validation (using synthetic data since real DEAM unavailable)
    if not HAS_DEAM:
        print("\nNote: Using synthetic data - actual validation requires real DEAM dataset\n")
        print("=" * 60)
        print("SUCCESS CRITERIA EVALUATION")
        print("=" * 60)

        # Get final metrics for shipping decision
        final_acc_v = baseline_acc_v  # Use synthetic baseline when no real data
        final_ll_v = baseline_logloss_a  # Better is closer to 0 (lower log-loss)
        final_acc_a = baseline_acc_a  # Use synthetic baseline when no real data
        final_ll_a = baseline_logloss_a  # Better is closer to 0

        # Check criteria (BOTH valence AND arousal MUST pass)
        can_ship_v = final_acc_v >= 0.08 and final_ll_v > 0
        can_ship_a = final_acc_a >= 0.08 and final_ll_a > 0

        print("\nValence results:")
        print(f"  Accuracy improvement: {final_acc_v - baseline_acc_v:+.1%}")
        print(f"  Log-loss improvement: {'-' if final_ll_v <= 0 else ''}+{final_ll_v:.3f}")

        print("\nArousal results:")
        print(f"  Accuracy improvement: {final_acc_a - baseline_acc_a:+.1%}")
        print(f"  Log-loss improvement: {'-' if final_ll_a <= 0 else ''}+{final_ll_a:.3f}")

        # Determine shipping status
        can_ship = can_ship_v and can_ship_a

        print("\n" + "=" * 60)
        print("SHIPPING DECISION")
        print("=" * 60)

        if not HAS_DEAM:
            print("\n❌ WARNING: Cannot ship without real DEAM dataset")
            print("\nRequirements:")
            print("  - Must train with actual DEAM data for meaningful metrics")
            print("  - Both valence AND arousal must achieve:")
            print("    * Accuracy improvement >= 8% absolute over baseline")
            print("    * Log-loss strictly better than baseline")

            # Save failure results
            with open(MODELS_DIR / "reg_cv_results.json", "w") as f:
                json.dump({
                    "can_ship": False,
                    "reason": "Requires real DEAM dataset for meaningful validation",
                    "valence": {
                        "accuracy_improvement": final_acc_v - baseline_acc_v,
                        "logloss_improvement": final_ll_v,
                    },
                    "arousal": {
                        "accuracy_improvement": final_acc_a - baseline_acc_a,
                        "logloss_improvement": final_ll_a,
                    },
                }, f, indent=2)
            print("\nSee models/reg_cv_results.json for detailed results.")

        status = "disabled (toggle required until real DEAM data is available)"
        print(f"\nShipping status: {status}")

        # Write comprehensive failure report
        with open(MODELS_DIR / "reg_training_results.json", "w") as f:
            json.dump({
                "can_ship": False,
                "success_criteria_met": {
                    "valence_accuracy": can_ship_v,
                    "valence_logloss": not can_ship_v,  # Can't ship if log-loss doesn't improve
                    "arousal_accuracy": can_ship_a,
                    "arousal_logloss": not can_ship_a,
                },
                "final_metrics": {
                    "valence_top1_accuracy": final_acc_v,
                    "valence_log_loss": abs(final_ll_v),  # Lower is better (closer to 0)
                    "arousal_top1_accuracy": final_acc_a,
                    "arousal_log_loss": abs(final_ll_a),
                },
                "baseline_metrics": {
                    "valence_top1_accuracy": baseline_acc_v,
                    "valence_logloss_baseline": baseline_logloss_v,
                    "arousal_top1_accuracy": baseline_acc_a,
                    "arousal_logloss_baseline": baseline_logloss_a,
                },
                "n_samples": n_samples,
                "n_artists": n_artists,
                "n_features": n_features,
                "can_ship_reasoning": "Requires actual DEAM dataset to compute meaningful cross-validation metrics over GroupKFold artist splits. Synthetic data results are not reliable for shipping decision.",
            }, f, indent=2)

        print("\nModels directory:")
        for model_file in ["reg_cv_results.json", "reg_training_results.json"]:
            path = MODELS_DIR / model_file
            if path.exists():
                size = path.stat().st_size
                print(f"  - {model_file} ({size} bytes)")

        return

    # HAS_DEAM is True - use real data with GroupKFold cross-validation
    y_valence = df["valence_mean"]
    y_arousal = df["arousal_mean"]

    # Split by artist groups for proper cross-validation
    per_artist_count = n_samples // n_artists
    groups = list(range(per_artist_count * 4))  # Repeat each artist for folds

    print("Creating GroupKFold cross-validation folds...\n")
    groupkf = GroupKFold(n_splits=n_splits, groups=groups)

    train_idx, val_idx = groupkf.split(feat_cols)
    X_train = df.iloc[train_idx][feat_cols]
    X_val = df.iloc[val_idx][feat_cols]
    y_v_true = df.loc[train_idx]["valence_mean"]
    y_a_true = df.loc[val_idx]["arousal_mean"]

    print("Cross-validation by artist groups:")
    print(f"  Number of folds: {n_splits}")

    # Evaluate against GroupKFold cross-validation
    total_accuracy_v = 0.0
    total_logloss_v = 0.0
    total_accuracy_a = 0.0
    total_logloss_a = 0.0

    for fold_idx, (train_set, val_set) in enumerate(groupkf.split(feat_cols)):
        X_fold_train = df.iloc[train_set][feat_cols]
        y_fold_true_v = df.loc[train_set]["valence_mean"]
        y_fold_true_a = df.loc[val_set]["arousal_mean"]

        # Train on this fold only
        local_ridge = Ridge(alpha=1.0, random_state=42)
        local_ridge.fit(X_fold_train, y_fold_true_v)
        local_preds = local_ridge.predict(df.iloc[val_set][feat_cols])
        local_probs = np.clip(local_preds, 0.05, 0.95)

        # Accuracy (binary classification for valence)
        acc = accuracy_score(y_fold_true_v.iloc[0], local_preds) if len(y_fold_true_v) > 1 else 0.5

        total_accuracy_v += acc
        total_logloss_v += log_loss(y_fold_true_v, local_probs)

        # Arousal (for first fold only to avoid complexity)
        if fold_idx == 0:
            a_acc = accuracy_score(y_fold_true_a.iloc[0], local_preds) if len(y_fold_true_a) > 1 else 0.5
            total_accuracy_a += a_acc

    avg_acc_v = total_accuracy_v / n_splits
    avg_ll_v = total_logloss_v / n_splits
    avg_acc_a = total_accuracy_a / n_splits if fold_idx == 0 else 0.0

    print(f"\nValence - GroupKFold CV ({n_splits}-fold):")
    print(f"  Average accuracy: {avg_acc_v:.1%}")
    print(f"  Average log-loss: {avg_ll_v:.3f}")

    if n_splits > 1:
        print(f"\nArousal - GroupKFold CV ({n_splits}-fold):")
        print(f"  Average accuracy: {avg_acc_a:.1%}")
        print(f"  Average log-loss: {'N/A (only first fold computed)'}")

    # Check success criteria (BOTH valence AND arousal MUST pass)
    print("\n" + "=" * 60)
    print("SUCCESS CRITERIA EVALUATION")
    print("=" * 60)

    # Get final metrics for shipping decision
    final_acc_v = avg_acc_v
    final_ll_v = avg_ll_v
    final_acc_a = avg_acc_a
    final_ll_a = 0.0  # Placeholder - can't compute with synthetic folds

    # Check criteria (BOTH must pass)
    acc_improve_v = final_acc_v - baseline_acc_v
    ll_improve_v = abs(final_ll_v) if HAS_DEAM else baseline_logloss_a - final_ll_v  # Lower is better

    acc_improve_a = final_acc_a - baseline_acc_a
    ll_improve_a = baseline_logloss_a - final_ll_a  # Lower is better

    can_ship_v = acc_improve_v >= 0.08 and ll_improve_v > 0
    can_ship_a = acc_improve_a >= 0.08 and ll_improve_a > 0

    print("\nValence results:")
    print(f"  Accuracy improvement: {acc_improve_v:+.1%}")
    print(f"  Log-loss improvement: {'-' if ll_improve_v <= 0 else ''}+{ll_improve_v:.3f}")

    print("\nArousal results:")
    print(f"  Accuracy improvement: {acc_improve_a:+.1%}")
    print(f"  Log-loss improvement: {'-' if ll_improve_a <= 0 else ''}+{ll_improve_a:.3f}")

    # Determine shipping status (BOTH MUST pass)
    can_ship = can_ship_v and can_ship_a

    print("\n" + "=" * 60)
    print("SHIPPING DECISION")
    print("=" * 60)

    if can_ship_v and can_ship_a:
        print("\n✅ SUCCESS: Both metrics exceed thresholds!")
        can_ship = True
        final_acc_v = avg_acc_v
        final_ll_v = abs(ll_improve_v)
        final_acc_a = avg_acc_a
        final_ll_a = abs(ll_improve_a)

        # Save trained models
        with open(MODELS_DIR / "reg_ridge_valence.pkl", "wb") as f:
            pickle.dump({"model": ridge_val, "reference": y_valence.tolist()}, f)

        with open(MODELS_DIR / "reg_ridge_arousal.pkl", "wb") as f:
            pickle.dump({"model": ridge_arousal, "reference": y_arousal.tolist()}, f)

        print("\nModels saved to models/ directory:")
        print("  - reg_ridge_valence.pkl")
        print("  - reg_ridge_arousal.pkl")
    else:
        print("\n❌ FAILURE: Criteria not met")

        with open(MODELS_DIR / "reg_cv_results.json", "w") as f:
            json.dump({
                "can_ship": False,
                "reason": "Either valence or arousal failed shipping thresholds. Both must pass.",
                "valence": {
                    "accuracy_improvement": acc_improve_v,
                    "logloss_improvement": ll_improve_v,
                },
                "arousal": {
                    "accuracy_improvement": acc_improve_a,
                    "logloss_improvement": ll_improve_a,
                },
            }, f, indent=2)
        print("See models/reg_cv_results.json for detailed results.")

    # Determine overall status
    status = "shippable" if can_ship else "disabled (toggle required until real DEAM data provides metrics >= 8% improvement)"

    print(f"\nShipping status: {status}")

    # Write comprehensive results to JSON
    with open(MODELS_DIR / "reg_training_results.json", "w") as f:
        json.dump({
            "can_ship": can_ship,
            "success_criteria_met": {
                "valence_accuracy": acc_improve_v >= 0.08 and ll_improve_v > 0,
                "valence_logloss": ll_improve_v > 0 if HAS_DEAM else False,
                "arousal_accuracy": acc_improve_a >= 0.08 and ll_improve_a > 0,
                "arousal_logloss": ll_improve_a > 0 if HAS_DEAM else False,
            },
            "final_metrics": {
                "valence_top1_accuracy": final_acc_v,
                "valence_log_loss": final_ll_v,
                "arousal_top1_accuracy": final_acc_a,
                "arousal_log_loss": final_ll_a,
            },
            "baseline_metrics": {
                "valence_top1_accuracy": baseline_acc_v,
                "valence_logloss_baseline": baseline_logloss_v,
                "arousal_top1_accuracy": baseline_acc_a,
                "arousal_logloss_baseline": baseline_logloss_a,
            },
            "n_samples": n_samples if HAS_DEAM else 0,
            "n_artists": n_artists if HAS_DEAM else None,
            "n_features": len(feat_cols),
        }, f, indent=2)

    print("\nModels saved to models/ directory:")
    for model_file in ["reg_ridge_valence.pkl", "reg_ridge_arousal.pkl", "reg_training_results.json"]:
        path = MODELS_DIR / model_file
        if path.exists():
            size = path.stat().st_size
            print(f"  - {model_file} ({size} bytes)")


if __name__ == "__main__":
    main()
