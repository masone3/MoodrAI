"""Main entry point for CNN and baseline model training with proper imports from codebase modules."""
import os
import argparse
import random
import numpy as np

from codebase.data_loader import load_deam_annotations, add_binary_labels
from codebase.baseline_classifier import train_baseline_model
from codebase.cnn_model import (
    MusicMoodCNN,
    SpectrogramDataset,
    train as train_cnn,
    build_file_label_list_from_annotations,
    evaluate_cnn_calibration
)


def train_cnn_model(annotations_path, audio_dir, label_type, save_path, epochs=10, batch_size=16, lr=1e-3):
    """Train CNN for valence or arousal with proper imports."""
    print(f"\nStarting CNN training for {label_type}...")

    file_label_pairs = build_file_label_list_from_annotations(annotations_path, audio_dir, label_col=label_type)
    dataset = SpectrogramDataset(file_label_pairs)

    n_total = len(dataset)
    n_val = int(0.15 * n_total)
    n_train = n_total - n_val

    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    labels = [dataset.items[i][1] for i in train_ds.indices]
    class_sample_counts = np.bincount(labels)
    class_weights = 1. / (class_sample_counts + 1e-6)
    sample_weights = np.array([class_weights[label] for label in labels])

    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = MusicMoodCNN(num_classes=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trained_model = train_cnn(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device, save_path=save_path)

    print(f"\nTraining complete. Model saved to: {save_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Moodr AI Training Entry Point")
    parser.add_argument("--model_type", type=str, choices=["logreg", "svm", "rf", "cnn", "all"], default="logreg")
    parser.add_argument("--annotations", type=str, default="data/DEAM/processed_annotations.csv")
    parser.add_argument("--audio_dir", type=str, default="data/DEAM/audio")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)

    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    annotations = load_deam_annotations(args.annotations)
    df_labels = add_binary_labels(annotations)

    feature_cols = [c for c in df_features.columns if c not in ["song_id", "valence_mean", "arousal_mean", "valence_label", "arousal_label"]]

    q_counts = {
        "happy": len(df_features[(df_features.valence==1)&(df_features.arousal==1)]),
        "angry": len(df_features[(df_features.valence==0)&(df_features.arousal==1)]),
        "sad": len(df_features[(df_features.valence==0)&(df_features.arousal==0)]),
        "calm": len(df_features[(df_features.valence==1)&(df_features.arousal==0)]),
    }
    print("Mood distribution:", q_counts)

    def train_and_save(model_type):
        print(f"\nTraining {model_type.upper()} models...")

        sklearn_model_type = {"logreg": "logreg", "svm": "svm", "rf": "randomforest"}[model_type]

        valence_model, valence_scaler, _ = train_baseline_model(
            df_features[feature_cols + ["valence"]],
            "valence",
            model_type=sklearn_model_type,
            visualize=False
        )

        arousal_model, arousal_scaler, _ = train_baseline_model(
            df_features[feature_cols + ["arousal"]],
            "arousal",
            model_type=sklearn_model_type,
            visualize=False
        )

        with open(f"models/{model_type}_valence_model.pkl", "wb") as f:
            pickle.dump(valence_model, f)
        with open(f"models/{model_type}_arousal_model.pkl", "wb") as f:
            pickle.dump(arousal_model, f)

        if valence_scaler is not None:
            with open(f"models/{model_type}_valence_scaler.pkl", "wb") as f:
                pickle.dump(valence_scaler, f)
        if arousal_scaler is not None:
            with open(f"models/{model_type}_arousal_scaler.pkl", "wb") as f:
                pickle.dump(arousal_scaler, f)

    if args.model_type in ["logreg", "all"]:
        train_and_save("logreg")
    if args.model_type in ["svm", "all"]:
        train_and_save("svm")
    if args.model_type in ["rf", "all"]:
        train_and_save("rf")

    if args.model_type in ["cnn", "all"]:
        train_cnn_model(args.annotations, args.audio_dir, "valence_label", "models/cnn_valence_model.pth",
                       epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        train_cnn_model(args.annotations, args.audio_dir, "arousal_label", "models/cnn_arousal_model.pth",
                       epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
