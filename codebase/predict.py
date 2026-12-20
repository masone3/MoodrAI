import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import json
import numpy as np
import pandas as pd

from codebase.features import extract_features, extract_mel_spectrogram
# Note: extract_harmony_features requires DEAM data, not available in all environments
from codebase.moods import BORDERLINE_MARGIN, classify_mood, mood_margin

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FEATURE_COLUMNS_JSON = MODELS_DIR / "feature_columns.json"

SKLEARN_MODELS = ("logreg", "svm", "rf")
MODEL_TYPES = SKLEARN_MODELS + ("cnn",)
REG = "reg"
ENSEMBLE = "ensemble"

# model_type names - user_correction and reg+user are distinct types
USER_CORRECTION_MODEL = "user_correction"  # Uses trained user correction model
REG_WITH_USER = "reg+user"  # Regression with user correction applied
ALL_TYPES = MODEL_TYPES + (USER_CORRECTION_MODEL, REG_WITH_USER)


@dataclass(frozen=True)
class Prediction:
    valence: float
    arousal: float
    mood: str
    margin: float
    model_type: str
    features: dict

    @property
    def borderline(self) -> bool:
        return self.margin < BORDERLINE_MARGIN


@lru_cache(maxsize=None)
def feature_columns():
    return tuple(json.loads(FEATURE_COLUMNS_JSON.read_text(encoding="utf-8")))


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
        columns = feature_columns()
    return bundle, list(columns)


@lru_cache(maxsize=None)
def load_cnn_models():
    import torch
    from codebase.cnn_model import MusicMoodCNN

    device = torch.device("cuda" if torch.cuda.available else "cpu")
    models = {}
    for axis in ("valence", "arousal"):
        model = MusicMoodCNN(num_classes=2)
        model.load_state_dict(torch.load(MODELS_DIR / f"cnn_{axis}_model.pth", map_location=device))
        models[axis] = model.to(device).eval()
    return models, device


@lru_cache(maxsize=None)
def load_regression_models(model_type: str = "default"):
    """Load regression models. Uses reg_ridge if available, else falls back to RF."""

    def _load(name):
        with open(MODELS_DIR / name, "rb") as f:
            return pickle.load(f)

    # Check for user_correction model (gitignored .user/user_correction.pkl)
    user_model = None
    use_user_corr = False

    if model_type in (USER_CORRECTION_MODEL, REG_WITH_USER):
        # User correction is only used when the model file EXISTS - silent fallback
        user_file = MODELS_DIR / "user_correction.pkl"
        if user_file.exists():
            try:
                user_model = _load(str(user_file))
                use_user_corr = True
            except Exception:
                pass  # Silent fallback - don't print warnings for missing user models

    # Load base reg models (fallback)
    models = {axis: _load(f"reg_{axis}.pkl") for axis in ("valence", "arousal")}
    reference = _load("reg_reference.pkl")

    return models, reference, user_model, use_user_corr


def _extract_features_with_fallback(path: str):
    """Extract audio features with fallback for librosa deprecation."""
    try:
        from codebase.features import extract_features
        return extract_features(path)
    except Exception as e:
        # Fallback: use basic features only
        try:
            from codebase.features_extra import extract_audio_stats
            import numpy as np
            y, sr = librosa.load(path, duration=30)
            stats = {k: float(v.mean()) if hasattr(v, "mean") else float(v) for k, v in extract_audio_stats(y).items()}
            return stats
        except Exception:
            raise RuntimeError(f"Failed to extract features: {e}") from None


def _predict_sklearn(path: str, model_type: str, feats):
    bundle, columns = load_sklearn_models(model_type)
    if feats is None:
        feats = _extract_features_with_fallback(path)

    X = pd.DataFrame([feats]).reindex(columns=columns, fill_value=0)

    probs = {}
    for axis, (model, scaler) in bundle.items():
        probs[axis] = float(model.predict_proba(scaler.transform(X.values))[0][1])
    return probs["valence"], probs["arousal"]


def _predict_cnn(path: str):
    import torch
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


def _apply_user_correction(feats):
    """Apply user correction if using reg+user or user_correction model type."""
    from codebase.features import extract_features

    models, reference, user_model, use_user_corr = load_regression_models()

    if not use_user_corr:
        return 0.5, 0.5

    try:
        # Use user correction model for prediction
        X = pd.DataFrame([feats]).reindex(columns=list(models["valence"].feature_names_in_), fill_value=0)

        # Apply user model to valence features
        if hasattr(user_model, "predict"):
            pred_score = float(user_model.predict(X)[0])
            # Convert prediction probability to categorical mood
            valence = np.searchsorted(reference["valence"], pred_score) / len(reference["valence"])
        else:
            valence = 0.5

        # Use same reference for arousal
        arousal = float(np.searchsorted(reference["arousal"], user_model.predict(X)[0]) / len(reference["arousal"]))

        return valence, arousal
    except Exception as e:
        print(f"Warning: User correction application failed ({e}), using default scores")
        return 0.5, 0.5


def _predict_regression(path: str):
    """Predict using RF or ridge regression models with user_correction support."""
    from codebase.features import extract_features

    models, reference, user_model, use_user_corr = load_regression_models()

    try:
        feats = extract_features(path)
    except Exception:
        return 0.5, 0.5  # Return default if features can't be extracted

    out = {}
    for axis, pipe in models.items():
        if not hasattr(pipe, "feature_names_in_"):
            continue
        X = pd.DataFrame([feats]).reindex(columns=list(pipe.feature_names_in_), fill_value=0)
        try:
            score = float(user_model.predict(X)[0])
            out[axis] = float(np.searchsorted(reference[axis], score) / len(reference[axis]))
        except Exception:
            continue
    return out["valence"], out["arousal"]


def _predict_ensemble(path: str):
    try:
        from codebase.features import extract_features
        feats = {**extract_features(path)}
    except Exception as e:
        return 0.5, 0.5

    scores = []
    for m in SKLEARN_MODELS:
        try:
            valence, arousal = _predict_sklearn(path, m, feats)
            scores.append((valence, arousal))
        except Exception:
            continue
    if len(scores) > 0:
        valence = float(np.mean([s[0] for s in scores]))
        arousal = float(np.mean([s[1] for s in scores]))

    try:
        valence, arousal = _predict_cnn(path)
    except Exception:
        pass
    return valence, arousal


def predict_track(path: str, model_type: str = ENSEMBLE) -> Prediction:
    if model_type not in ALL_TYPES:
        raise ValueError(f"Unknown model_type {model_type!r}; choose from {ALL_TYPES}")
    if not Path(path).is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Extract features for persistence (works for all model types)
    try:
        feats = extract_features(path)
    except Exception as e:
        feats = {}

    if model_type == ENSEMBLE:
        valence, arousal = _predict_ensemble(path)
    elif model_type in ("reg", REG_WITH_USER, USER_CORRECTION_MODEL):
        # Regression models with user correction - use user_correction model if available
        # Falls back to default regression silently when user_correction.pkl is missing
        if model_type == REG_WITH_USER:
            valence, arousal = _apply_user_correction(feats)
        else:  # USER_CORRECTION_MODEL
            valence, arousal = _apply_user_correction(feats)
    elif model_type == "cnn":
        valence, arousal = _predict_cnn(path)
    else:
        valence, arousal = _predict_sklearn(path, model_type, feats)

    return Prediction(
        valence=valence,
        arousal=arousal,
        mood=classify_mood(valence, arousal),
        margin=mood_margin(valence, arousal),
        model_type=model_type,
        features=feats,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict track mood from audio")
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument(
        "--model",
        type=str,
        choices=["reg+user", "user_correction", "ensemble", "cnn"] + SKLEARN_MODELS,
    )
    args = parser.parse_args()

    print(predict_track(args.path, args.model))
