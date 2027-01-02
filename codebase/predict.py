"""MoodrAI prediction using DEAM regressors and optional user correction."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from codebase.features import (
    extract_features,
    extract_harmony_features,
    extract_audio_stats,
)
from codebase.moods import (
    BORDERLINE_MARGIN,
    classify_mood,
    mood_margin,
)


MODELS_DIR = Path(__file__).resolve().parent / "models"

REG = "reg"
ENSEMBLE = "ensemble"
USER_CORRECTION = "user_correction"
REG_WITH_USER = 'reg+user'

SKLEARN_MODELS = ("logreg", "svm", "rf")

ALL_TYPES = [
    REG,
    ENSEMBLE,
    *SKLEARN_MODELS,
    "cnn",
    USER_CORRECTION,
    REG_WITH_USER,
]

HARMONY_COLUMNS = [
    "key_major_corr",
    "key_minor_corr",
    "mode_diff",
    "rms_mean",
    "rms_std",
    "onset_mean",
]


@dataclass(frozen=True)
class Prediction:
    valence: float
    arousal: float
    mood: str
    margin: float
    model_type: str
    features: dict = field(default_factory=dict)

    @property
    def borderline(self) -> bool:
        return self.margin < BORDERLINE_MARGIN


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _load_feature_columns() -> list[str]:
    """Load the regression feature schema."""

    path = MODELS_DIR / "feature_columns.json"

    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(value, (list, dict)):
            columns = list(value)
        else:
            columns = []
    else:
        columns = (
            [f"mfcc_{i}" for i in range(20)]
            + [f"chroma_{i}" for i in range(12)]
            + [f"contrast_{i}" for i in range(7)]
            + [
                "centroid",
                "bandwidth",
                "rolloff",
                "zcr",
                "tempo",
            ]
        )

    for name in HARMONY_COLUMNS:
        if name not in columns:
            columns.append(name)

    return columns


def _feature_dict(path: str) -> dict[str, float]:
    """Extract core and harmony features from an audio file."""

    features = extract_features(path, n_mfcc=20)
    features.update(extract_harmony_features(path))

    return {
        str(key): float(value)
        for key, value in features.items()
    }


def _feature_matrix(
    features: dict[str, float],
    columns: list[str],
) -> np.ndarray:
    """Build a model input matrix using the exact required feature order."""

    missing = [
        name
        for name in columns
        if name not in features
    ]

    if missing:
        raise ValueError(
            "Missing required audio features: "
            + ", ".join(missing[:8])
        )

    values = np.asarray(
        [[features[name] for name in columns]],
        dtype=float,
    )

    if not np.isfinite(values).all():
        raise ValueError("Audio features contain non-finite values")

    return values


def _reference_percentile(
    value: float,
    reference: Any,
) -> float:
    """Convert a raw DEAM regression score to a 0--1 percentile."""

    values = np.asarray(
        reference if reference is not None else [],
        dtype=float,
    ).reshape(-1)

    values = values[np.isfinite(values)]

    if values.size == 0:
        return float(np.clip(value / 9.0, 0.0, 1.0))

    values.sort()

    return float(
        np.searchsorted(values, value, side="right") / values.size
    )


def load_regression_models(model_type: str = REG):
    """Load regression models and the optional user-correction artifact.

    Returns:
        models:
            Dictionary containing the valence and arousal regressors.

        reference:
            Dictionary containing the reference score distributions.

        user_model:
            Valid user-correction dictionary, or None.

        use_user_corr:
            True if a valid user-correction artifact was loaded.
    """

    models = {}

    for axis in ("valence", "arousal"):
        candidates = [
            MODELS_DIR / f"reg_ridge_{axis}.pkl",
            MODELS_DIR / f"reg_rf_{axis}.pkl",
        ]

        path = next(
            (
                candidate
                for candidate in candidates
                if candidate.exists()
            ),
            None,
        )

        if path is None:
            raise FileNotFoundError(
                f"No regression model found for {axis} in {MODELS_DIR}"
            )

        models[axis] = _load_pickle(path)

    reference_path = MODELS_DIR / "reg_reference.pkl"

    if reference_path.exists():
        reference = _load_pickle(reference_path)
    else:
        reference = {}

    if not isinstance(reference, dict):
        reference = {}

    correction_path = MODELS_DIR / "user_correction.pkl"
    user_model = None

    if correction_path.exists():
        try:
            candidate = _load_pickle(correction_path)

            valid = (
                isinstance(candidate, dict)
                and candidate.get("format") == "moodrai.user_correction"
                and candidate.get("schema_version") == 1
                and isinstance(candidate.get("models"), dict)
                and all(
                    axis in candidate["models"]
                    for axis in ("valence", "arousal")
                )
                and isinstance(candidate.get("feature_columns"), list)
            )

            if valid:
                user_model = candidate

        except (
            OSError,
            pickle.PickleError,
            EOFError,
            AttributeError,
            ValueError,
        ):
            user_model = None

    return (
        models,
        reference,
        user_model,
        user_model is not None,
    )


def _predict_regression_from_features(
    features: dict[str, float],
    *,
    use_user_correction: bool = False,
) -> tuple[float, float, str]:
    """Predict using DEAM regressors and optionally apply user corrections."""

    models, reference, user_model, has_user_model = (
        load_regression_models(REG)
    )

    columns = _load_feature_columns()
    X = _feature_matrix(features, columns)

    scores = {}

    for axis in ("valence", "arousal"):
        raw = float(
            np.asarray(models[axis].predict(X)).reshape(-1)[0]
        )

        scores[axis] = _reference_percentile(
            raw,
            reference.get(axis),
        )

    if use_user_correction and has_user_model:
        correction_columns = user_model["feature_columns"]

        correction_X = _feature_matrix(
            features,
            correction_columns,
        )

        for axis in ("valence", "arousal"):
            delta = float(
                np.asarray(
                    user_model["models"][axis].predict(correction_X)
                ).reshape(-1)[0]
            )

            scores[axis] = float(
                np.clip(scores[axis] + delta, 0.0, 1.0)
            )

        return (
            scores["valence"],
            scores["arousal"],
            REG_WITH_USER,
        )

    return (
        scores["valence"],
        scores["arousal"],
        REG,
    )


def _predict_sklearn_from_features(
    features: dict[str, float],
    model_type: str,
) -> tuple[float, float]:
    """Predict using the legacy binary sklearn classifiers."""

    values = [
        features.get(f"mfcc_{i}", 0.0)
        for i in range(20)
    ]

    values += [
        features.get(f"chroma_{i}", 0.0)
        for i in range(12)
    ]

    values += [
        features.get(f"contrast_{i}", 0.0)
        for i in range(7)
    ]

    values += [
        features.get(name, 0.0)
        for name in (
            "centroid",
            "bandwidth",
            "rolloff",
            "zcr",
            "tempo",
        )
    ]

    X = np.asarray([values], dtype=float)

    predictions = []

    for axis in ("valence", "arousal"):
        model_path = MODELS_DIR / f"{model_type}_{axis}_model.pkl"
        scaler_path = MODELS_DIR / f"{model_type}_{axis}_scaler.pkl"

        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                f"Missing {model_type} {axis} classifier or scaler"
            )

        model = _load_pickle(model_path)
        scaler = _load_pickle(scaler_path)

        probabilities = model.predict_proba(
            scaler.transform(X)
        )[0]

        predictions.append(float(probabilities[-1]))

    return predictions[0], predictions[1]


def _predict_cnn(path: str) -> tuple[float, float]:
    """Predict using the saved CNN checkpoints."""

    import torch

    from codebase.cnn_model import (
        MusicMoodCNN,
        extract_mel_spectrogram,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    spec = extract_mel_spectrogram(path)

    tensor = torch.as_tensor(
        spec,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0).unsqueeze(0)

    global_feats = torch.as_tensor(
        extract_audio_stats(path),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    output = []

    for axis in ("valence", "arousal"):
        checkpoint = MODELS_DIR / f"cnn_{axis}_model.pth"

        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        model = MusicMoodCNN(num_classes=2).to(device)

        state = torch.load(
            checkpoint,
            map_location=device,
        )

        model.load_state_dict(state)
        model.eval()

        with torch.no_grad():
            logits = model(tensor, global_feats)

            probability = torch.softmax(
                logits,
                dim=1,
            )[0, 1].item()

        output.append(float(probability))

    return output[0], output[1]


def _make_prediction(
    valence: float,
    arousal: float,
    model_type: str,
    features: dict,
) -> Prediction:
    """Build a normalized Prediction object."""

    valence = float(np.clip(valence, 0.0, 1.0))
    arousal = float(np.clip(arousal, 0.0, 1.0))

    return Prediction(
        valence=valence,
        arousal=arousal,
        mood=classify_mood(valence, arousal),
        margin=mood_margin(valence, arousal),
        model_type=model_type,
        features=dict(features),
    )


def _default_prediction(
    model_type: str = "default",
    features: dict | None = None,
) -> Prediction:
    return _make_prediction(
        0.5,
        0.5,
        model_type,
        features or {},
    )


def predict_track(
    path: str,
    model_type: str = ENSEMBLE,
) -> Prediction:
    """Predict a track's valence, arousal, and mood.

    ``user_correction`` and ``reg+user`` request the base regression model
    plus the optional pinned-song correction layer.

    If no valid correction model is installed, prediction falls back to
    ordinary regression.
    """

    requested = model_type or ENSEMBLE

    try:
        if requested in (REG, USER_CORRECTION, REG_WITH_USER):
            features = _feature_dict(path)

            valence, arousal, actual_type = (
                _predict_regression_from_features(
                    features,
                    use_user_correction=(
                        requested in (USER_CORRECTION, REG_WITH_USER)
                    ),
                )
            )

            return _make_prediction(
                valence,
                arousal,
                actual_type,
                features,
            )

        if requested in SKLEARN_MODELS:
            features = _feature_dict(path)

            valence, arousal = _predict_sklearn_from_features(
                features,
                requested,
            )

            return _make_prediction(
                valence,
                arousal,
                requested,
                features,
            )

        if requested == ENSEMBLE:
            features = _feature_dict(path)

            values = [
                _predict_sklearn_from_features(features, name)
                for name in SKLEARN_MODELS
            ]

            valence = float(
                np.mean([item[0] for item in values])
            )

            arousal = float(
                np.mean([item[1] for item in values])
            )

            return _make_prediction(
                valence,
                arousal,
                ENSEMBLE,
                features,
            )

        if requested == "cnn":
            valence, arousal = _predict_cnn(path)

            return _make_prediction(
                valence,
                arousal,
                "cnn",
                {},
            )

        raise ValueError(f"Unknown model type: {requested}")

    except (
        FileNotFoundError,
        ValueError,
        OSError,
        RuntimeError,
        EOFError,
    ) as exc:
        print(
            f"Warning: {requested} prediction unavailable ({exc}); "
            "using neutral fallback."
        )

        fallback_type = (
            REG
            if requested in (USER_CORRECTION, REG_WITH_USER)
            else "default"
        )

        return _default_prediction(fallback_type)


# Backward-compatible private helpers.

def _predict_regression(path: str):
    features = _feature_dict(path)

    valence, arousal, _ = _predict_regression_from_features(features)

    return valence, arousal


def _predict_ckpt(path: str, model_type: str):
    if model_type not in (REG, USER_CORRECTION, REG_WITH_USER):
        raise ValueError(f"Unknown model type: {model_type}")

    features = _feature_dict(path)

    valence, arousal, _ = _predict_regression_from_features(
        features,
        use_user_correction=(model_type != REG),
    )

    return valence, arousal


def _predict_sklearn(
    path: str,
    model_type: str,
    feats: dict | None = None,
):
    features = feats if feats is not None else _feature_dict(path)

    return _predict_sklearn_from_features(
        features,
        model_type,
    )


def _predict_ensemble(path: str):
    features = _feature_dict(path)

    values = [
        _predict_sklearn_from_features(features, name)
        for name in SKLEARN_MODELS
    ]

    return (
        float(np.mean([item[0] for item in values])),
        float(np.mean([item[1] for item in values])),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Predict track mood from audio"
    )

    parser.add_argument("--path", required=True)
    parser.add_argument(
        "--model",
        choices=ALL_TYPES,
        default=ENSEMBLE,
    )

    args = parser.parse_args()

    print(predict_track(args.path, args.model))