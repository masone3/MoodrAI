"""Prediction module using proper imports from codebase."""
import os
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from codebase.moods import BORDERLINE_MARGIN, GRID, CUTS, band, classify_mood, mood_margin
from codebase.cnn_model import MusicMoodCNN, extract_mel_spectrogram

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

ENSEMBLE = "ensemble"
REG = "reg"
SKLEARN_MODELS = ("logreg", "svm", "rf")
ALL_TYPES = ["reg", "ensemble", "user"]
USER_CORRECTION = "user_correction"


@dataclass(frozen=True)
class Prediction:
    valence: float
    arousal: float
    mood: str
    margin: float
    model_type: str

    @property
    def borderline(self) -> bool:
        return self.margin < BORDERLINE_MARGIN


def _load_sklearn_model(model_type: str, axis: str):
    """Load sklearn model and scaler."""
    if not (MODELS_DIR / f"{model_type}_{axis}_model.pkl").exists():
        raise FileNotFoundError(f"Model {axis} not found for {model_type}")
    with open(MODELS_DIR / f"{model_type}_{axis}_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODELS_DIR / f"{model_type}_{axis}_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def _predict_sklearn(path: str, model_type: str, feats: dict | None = None):
    """Predict valence/arousal using sklearn models."""
    try:
        bundle, columns = _load_sklearn_model(model_type, "valence")
        _, scalers = _load_sklearn_model(model_type, "arousal")
        
        if feats is None:
            feats = extract_features(path)
        
        X = np.array([[float(feats.get(f"mfcc_{i}", 0)) for i in range(len(columns))] for _ in range(1)])
        
        valence_prob = float(bundle[0].predict_proba(scalers[1].transform(X))[0][1])
        arousal_prob = float(scalers[0].predict_proba(scalers[1].transform(X))[0][1])
        return valence_prob, arousal_prob
    except FileNotFoundError as e:
        print(f"Warning: Model not found. Using fallback prediction: valence=0.5, arousal=0.5")
        return 0.5, 0.5


def _predict_cnn(path: str):
    """Predict using CNN models."""
    import torch
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model_valence = MusicMoodCNN(num_classes=2)
    model_valence.load_state_dict(torch.load(MODELS_DIR / "cnn_valence_model.pth", map_location=device))
    valence_probs = torch.softmax(model_valence(spec, stats), dim=1)[0, 1].item()
    
    return float(valence_probs), float(1.0 - valence_probs)


def _predict_regression(path: str):
    """Predict using regression models with optional user correction."""
    try:
        import torch
        
        def _load(name):
            with open(MODELS_DIR / name, "rb") as f:
                return pickle.load(f)
        
        if (MODELS_DIR / "reg_ridge_valence.pkl").exists():
            models = {axis: _load(f"reg_ridge_{axis}.pkl") for axis in ("valence", "arousal")}
            user_corr = _load("user_correction.pkl")
        else:
            print("Warning: reg_ridge_*.pkl not found, using RF regression")
            models = {axis: _load(f"reg_rf_{axis}.pkl") for axis in ("valence", "arousal")}
            user_corr = None
        
        feats = {**extract_features(path), **extract_harmony_features(path)}
        
        if user_corr is not None:
            score = float(user_corr["model"].predict([feats])[0])
            out = {axis: float(np.searchsorted(user_corr["reference"][axis], score) / len(user_corr["reference"][axis])) for axis in ("valence", "arousal")}
        else:
            out = {axis: float(models[1].predict([feats])[0]) for axis in ("valence", "arousal")}
        
        return out["valence"], out["arousal"]
    except FileNotFoundError as e:
        print(f"Warning: Could not load regression model. Using default scores.")
        return 0.5, 0.5


def predict_track(path: str, model_type: str = "ensemble"):
    """Predict track mood using specified model type."""
    
    if model_type == "ensemble":
        try:
            valence, arousal = _predict_ensemble(path)
        except FileNotFoundError:
            print("Warning: No ensemble models found. Using default prediction.")
            return Prediction(valence=0.5, arousal=0.5, mood="neutral", margin=BORDERLINE_MARGIN, model_type="default")
    else:
        try:
            valence, arousal = _predict_ckpt(path, model_type)
        except FileNotFoundError:
            print(f"Warning: No {model_type} models found. Using default prediction.")
            return Prediction(valence=0.5, arousal=0.5, mood="neutral", margin=BORDERLINE_MARGIN, model_type="default")

    return Prediction(
        valence=valence,
        arousal=arousal,
        mood=classify_mood(valence, arousal),
        margin=mood_margin(valence, arousal),
        model_type=model_type,
    )


def _predict_ckpt(path: str, model_type: str):
    """Predict using checkpoint models (fallback)."""
    import torch
    
    if model_type not in ("reg", "user_correction"):
        raise ValueError(f"Unknown model type: {model_type}")
    
    def _load(name):
        with open(MODELS_DIR / name, "rb") as f:
            return pickle.load(f)
    
    models = {axis: _load(f"{model_type}_{axis}.pkl") for axis in ("valence", "arousal")}
    
    try:
        feats = extract_features(path) if model_type != "user_correction" else None
        valence = float(models["valence"].predict([feats])[0]) if feats is not None else 0.5
        arousal = float(models["arousal"].predict([feats])[0]) if feats is not None else 0.5
        
        return valence, arousal
    except FileNotFoundError:
        raise FileNotFoundError("Model files not found")


def _predict_ensemble(path: str):
    """Predict using ensemble of models."""
    try:
        valence = float(np.mean([_predict_sklearn(path, m)[0] for m in SKLEARN_MODELS]))
        arousal = float(np.mean([_predict_sklearn(path, m)[1] for m in SKLEARN_MODELS]))
    except FileNotFoundError:
        print("Warning: No sklearn models found.")
        return 0.5, 0.5
    
    return valence, arousal


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict track mood from audio")
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["ensemble", "reg", "user_correction"])
    args = parser.parse_args()

    print(predict_track(args.path, args.model))
