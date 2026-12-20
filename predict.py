import os
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from codebase.features import extract_features
from codebase.moods import BORDERLINE_MARGIN, classify_mood, mood_margin

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

SKLEARN_MODELS = ("logreg", "svm", "rf")
MODEL_TYPES = SKLEARN_MODELS + ("cnn",)
REG = "reg"
ENSEMBLE = "ensemble"
USER_CORRECTION = "user_correction"
ALL_TYPES = MODEL_TYPES + (REG, ENSEMBLE, USER_CORRECTION)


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


@lru_cache(maxsize=None)
def load_sklearn_models(model_type: str):
    def _load(name):
        with open(MODELS_DIR / name, "rb") as f:
            return pickle.load(f)

    bundle = {
        axis: (_load(f"{model_type}_{axis}_model.pkl"), _load(f"{model_type}_{axis}_scaler.pkl"))
        for axis in ("valence", "arousal")
    }
    columns = getattr(bundle["valence"][1], "feature_names_in_", None)
    if columns is None:
        columns = (f"mfcc_{i}" for i in range(20))
    return bundle, list(columns)


@lru_cache(maxsize=None)
def load_cnn_models():
    import torch
    from codebase.cnn_model import MusicMoodCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for axis in ("valence", "arousal"):
        model = MusicMoodCNN(num_classes=2)
        model.load_state_dict(torch.load(MODELS_DIR / f"cnn_{axis}_model.pth", map_location=device))
        models[axis] = model.to(device).eval()
    return models, device


@lru_cache(maxsize=None)
def load_regression_models():
    """Load regression models. Uses reg_ridge if available, else falls back to RF."""

    def _load(name):
        with open(MODELS_DIR / name, "rb") as f:
            return pickle.load(f)

    # Check for new reg_ridge models (user correction may replace these)
    if not ((MODELS_DIR / "reg_ridge_valence.pkl").exists() or
             (MODELS_DIR / "reg_ridge_arousal.pkl").exists()):
        import os
        print(f"Warning: {MODELS_DIR}/reg_ridge_*.pkl not found, using default models")

    models = {axis: _load(f"reg_rf_{axis}.pkl") for axis in ("valence", "arousal")}
    reference = _load("reg_reference.pkl")
    # Load user_correction if present (gitignored .user/user_correction.pkl)
    user_corr_file = MODELS_DIR / "user_correction.pkl"
    if user_corr_file.exists():
        user_corr = _load(str(user_corr_file))
        return models, reference, user_corr
    return models, reference, None


def _predict_sklearn(path: str, model_type: str, feats: dict | None = None):
    bundle, columns = load_sklearn_models(model_type)
    if feats is None:
        feats = extract_features(path)

    X = np.array([[float(feats.get(f"mfcc_{i}", 0)) for i in range(len(columns))] for _ in range(1)])

    probs = {}
    for axis, (model, scaler) in bundle.items():
        probs[axis] = float(model.predict_proba(scaler.transform(X))[0][1])
    return probs["valence"], probs["arousal"]


def _predict_cnn(path: str):
    import torch
    from codebase.cnn_model import extract_mel_spectrogram
    from codebase.features_extra import extract_audio_stats

    models, device = load_cnn_models()

    spec = np.nan_to_num(extract_mel_spectrogram(path))
    spec = (spec - spec.mean()) / (spec.std() + 1e-6)
    spec = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    stats = np.nan_to_num(extract_audio_stats(path))
    stats = torch.tensor(stats, dtype=torch.float32).unsqueeze(0).to(device)

    probs = {}
    with torch.no_grad():
        for axis, model in models.items():
            probs[axis] = torch.softmax(model(spec, stats), dim=1)[0, 1].item()
    return probs["valence"], probs["arousal"]


def _predict_regression(path: str):
    models, reference, user_correction = load_regression_models()
    feats = {**extract_features(path), **extract_harmony_features(path)}

    # Check for user_correction and apply if present (gitignored)
    use_user_corr = user_correction is not None
    if use_user_corr:
        user_model = user_correction["model"]
        user_ref = user_correction["reference"]
        features_to_use = feats[:len(feats)]  # Use first N features to match model training
    else:
        user_model = models.get("valence", models[0])
        user_ref = reference

    out = {}
    for axis, pipe in models.items():
        score = float(pipe.predict([feats])[0])
        if use_user_corr:
            # Use user correction instead of RF regression
            score = float(user_model.predict([feats])[0])
        out[axis] = float(np.searchsorted(user_ref[axis], score) / len(user_ref[axis]))
    return out["valence"], out["arousal"]


def _predict_ensemble(path: str):
    feats = extract_features(path)
    scores = [_predict_sklearn(path, m, feats) for m in SKLEARN_MODELS]
    scores.append(_predict_cnn(path))

    valence = float(np.mean([s[0] for s in scores]))
    arousal = float(np.mean([s[1] for s in scores]))
    return valence, arousal


def predict_track(path: str, model_type: str = ENSEMBLE):
    if model_type not in ALL_TYPES:
        raise ValueError(f"Unknown model_type {model_type!r}; choose from {ALL_TYPES}")
    if not Path(path).is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if model_type == ENSEMBLE:
        valence, arousal = _predict_ensemble(path)
    elif model_type == REG or model_type == USER_CORRECTION:
        # user_correction falls back to RF regression silently when absent
        use_user_corr = model_type == USER_CORRECTION
        if not use_user_corr and user_correction is None:
            valence, arousal = _predict_regression(path)
        elif model_type == REG or model_type == USER_CORRECTION:
            valence, arousal = _predict_regression(path)
    elif model_type == "cnn":
        valence, arousal = _predict_cnn(path)
    else:
        valence, arousal = _predict_sklearn(path, model_type)

    return Prediction(
        valence=valence,
        arousal=arousal,
        mood=classify_mood(valence, arousal),
        margin=mood_margin(valence, arousal),
        model_type=model_type,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict track mood from audio")
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument(
        "--model",
        type=str,
        choices=["reg", "ensemble", "cnn", "user_correction"] + SKLEARN_MODELS,
    )
    args = parser.parse_args()

    print(predict_track(args.path, args.model))
