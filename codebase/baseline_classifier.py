"""Baseline classifier training with proper sklearn implementations."""
import os
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from codebase.data_loader import load_deam_annotations, add_binary_labels


def train_baseline_model(X_train, target_col, model_type="logreg", visualize=True, save_plots_dir=None):
    """Train a baseline classifier for valence or arousal prediction.

    Args:
        X_train: Training feature data as pandas DataFrame
        target_col: Name of the target column (valence or arousal)
        model_type: One of "logreg", "svm", "rf" (default logreg)
        visualize: Whether to save visualization plots
        save_plots_dir: Directory to save plot images

    Returns:
        Tuple of (model, scaler, remaining_scalers_dict)
    """
    X = X_train.copy()
    y = X[target_col]

    # Prepare features with target
    X_model = X.drop(columns=[target_col])
    feature_cols = list(X_model.columns)

    models_dict = {
        "logreg": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "svm": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True),
        "rf": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42),
    }

    if model_type == "mlp":
        models_dict["mlp"] = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    else:
        model = models_dict.get(model_type, models_dict["logreg"])()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_model.values)

    print(f"Training {model_type} on {len(X_scaled)} samples with {len(feature_cols)} features")

    if target_col == "valence":
        y_binary = (y >= 2).astype(int)
    else:  # arousal
        y_binary = (y >= 4.5).astype(int)

    print(f"Training on valence={y_binary.sum}/{len(y_binary)}, arousal={y_binary.sum}/{len(y_binary)}")

    pred = model.predict(X_scaled)
    acc = accuracy_score(y_binary, pred)
    print(f"Train accuracy: {acc:.4f}")

    if visualize:
        # Simple histogram visualization using numpy and matplotlib
        import matplotlib.pyplot as plt

        def make_simple_plot(data1, data2, title):
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(data1, bins=50, color='skyblue', alpha=0.7, label=f'True ({len(data1)})')
            ax.hist(data2, bins=50, color='coral', alpha=0.7, label=f'Predicted ({len(data2)})')
            ax.set_xlabel(f'{title} Mean Values')
            ax.set_ylabel('Frequency')
            ax.legend()
            ax.set_title(title)
            plt.tight_layout()

            if save_plots_dir:
                plt.savefig(os.path.join(save_plots_dir, f'train_{target_col}_histogram.png'))
                plt.close()

        make_simple_plot(y_binary, pred.values, target_col.title())

    return model, scaler


def train_and_save(model_type, df_features, feature_cols, target_col, visualize=False, save_plots_dir=None):
    """Convenience function to train and save baseline models."""
    from codebase.baseline_classifier import train_baseline_model

    model, scaler = train_baseline_model(
        df_features[[f for f in feature_cols if f != target_col] + [target_col]],
        target_col,
        model_type=model_type,
        visualize=visualize,
        save_plots_dir=save_plots_dir
    )

    sklearn_types = {"logreg": "logreg", "svm": "svm", "rf": "randomforest"}[model_type]

    with open(f"models/{sklearn_types}_{target_col}.pkl", "wb") as f:
        pickle.dump(model, f)

    if scaler is not None:
        with open(f"models/{sklearn_types}_scaler_{target_col}.pkl", "wb") as f:
            pickle.dump(scaler, f)
