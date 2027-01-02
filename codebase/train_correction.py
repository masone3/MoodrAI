"""Train MoodrAI's user-correction layer from manually pinned catalogue songs.

The base regression models are trained on DEAM and predict scores on the 1--9
scale. This module learns a residual correction from pinned catalogue songs.

The output is:
    codebase/models/user_correction.pkl

Only tracks with a manually pinned mood and a complete feature vector are used.
No synthetic training data is generated.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from codebase.catalogue import DB_PATH, open_db
from codebase.features import extract_features, extract_harmony_features
from codebase.moods import GRID, CUTS


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

OUTPUT_PATH = MODELS_DIR / "user_correction.pkl"
REFERENCE_PATH = MODELS_DIR / "reg_reference.pkl"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"

HARMONY_COLUMNS = [
    "key_major_corr",
    "key_minor_corr",
    "mode_diff",
    "rms_mean",
    "rms_std",
    "onset_mean",
]

DEFAULT_MIN_SONGS = 60
DEFAULT_MIN_ARTISTS = 15
DEFAULT_ALPHA = 10.0


def _resolve_audio_path(value):
    """Resolve catalogue audio paths against project audio directories."""
    if not value:
        return None

    path = Path(str(value)).expanduser()

    # Use an existing absolute path.
    if path.is_absolute() and path.is_file():
        return path

    project_root = ROOT.parent

    # Try direct path matches first.
    candidates = [
        project_root / path,
        project_root / "data" / "testsongs" / path.name,
        project_root / "data" / path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Normalize filenames by removing spaces and punctuation.
    def normalize(name):
        return "".join(
            c.lower()
            for c in Path(name).stem
            if c.isalnum()
        )

    target = normalize(path.name)

    # Search audio directories, allowing an optional artist prefix.
    search_folders = [
        project_root / "data" / "testsongs",
        project_root / "data",
    ]

    for folder in search_folders:
        if not folder.is_dir():
            continue

        matches = [
            candidate
            for candidate in folder.rglob("*")
            if candidate.is_file()
            and (
                normalize(candidate.name) == target
                or normalize(candidate.name).endswith(target)
            )
        ]

        if len(matches) == 1:
            return matches[0]

        if len(matches) > 1:
            return None

    return None


def _get_feature_columns() -> list[str]:
    """Return the 50-column schema used by the DEAM regression models."""

    if FEATURE_COLUMNS_PATH.exists():
        with FEATURE_COLUMNS_PATH.open("r", encoding="utf-8") as f:
            columns = json.load(f)

        if isinstance(columns, dict):
            columns = list(columns)

        if not isinstance(columns, list):
            raise ValueError("feature_columns.json must contain a list or dictionary")

        if not all(isinstance(c, str) for c in columns):
            raise ValueError("Feature column names must be strings")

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

    # The DEAM regression models were trained with harmony features too.
    for column in HARMONY_COLUMNS:
        if column not in columns:
            columns.append(column)

    return columns


def _artist_key(value: Any) -> str:
    """Normalize an artist name for distinct-artist counting."""

    text = str(value or "").split(",", 1)[0].casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _mood_targets(mood: str) -> tuple[float, float]:
    """Convert a mood label to the centre of its valence/arousal cell."""

    reverse = {
        label: (arousal_band, valence_band)
        for (arousal_band, valence_band), label in GRID.items()
    }

    if mood not in reverse:
        raise ValueError(f"Unknown pinned mood {mood!r}")

    arousal_band, valence_band = reverse[mood]

    centres = {
        "low": CUTS[0] / 2,
        "mid": (CUTS[0] + CUTS[1]) / 2,
        "high": (1.0 + CUTS[1]) / 2,
    }

    return centres[valence_band], centres[arousal_band]


def _parse_features(raw: Any) -> dict[str, float]:
    """Convert stored feature JSON into a numeric dictionary."""

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return {}

    if not isinstance(raw, dict):
        return {}

    result = {}

    for key, value in raw.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue

        if np.isfinite(number):
            result[str(key)] = number

    return result


def _features_for_row(row, columns: list[str]) -> dict[str, float] | None:
    """Use stored features, extracting from audio if necessary."""

    features = _parse_features(row["features_json"])

    if not all(column in features for column in columns):
        audio_path = _resolve_audio_path(row["file"])

        if audio_path is None:
            return None

        try:
            fresh = extract_features(str(audio_path), n_mfcc=20)
            fresh.update(extract_harmony_features(str(audio_path)))
            features.update(_parse_features(fresh))
        except Exception:
            return None

    if not all(column in features for column in columns):
        return None

    vector = {
        column: features[column]
        for column in columns
    }

    if not all(np.isfinite(value) for value in vector.values()):
        return None

    return vector


def _load_base_models():
    """Load the existing DEAM regression models and reference distributions."""

    models = {}

    for axis in ("valence", "arousal"):
        ridge_path = MODELS_DIR / f"reg_ridge_{axis}.pkl"
        rf_path = MODELS_DIR / f"reg_rf_{axis}.pkl"

        path = ridge_path if ridge_path.exists() else rf_path

        if not path.exists():
            raise FileNotFoundError(
                f"Missing base regression model for {axis}. "
                "Train the DEAM regression models first."
            )

        with path.open("rb") as f:
            models[axis] = pickle.load(f)

    if REFERENCE_PATH.exists():
        with REFERENCE_PATH.open("rb") as f:
            reference = pickle.load(f)
    else:
        reference = {}

    if not isinstance(reference, dict):
        raise ValueError("reg_reference.pkl must contain an axis-keyed dictionary")

    return models, reference


def _percentile(value: float, reference: Any) -> float:
    """Convert a raw DEAM prediction to a normalized percentile."""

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


def _build_training_frame(
    db_path: str | Path = DB_PATH,
) -> tuple[pd.DataFrame, list[str]]:
    """Read pinned tracks and assemble their feature vectors and targets."""

    columns = _get_feature_columns()

    conn = open_db(db_path)

    try:
        rows = conn.execute(
            """
            SELECT file, artist, mood_override, features_json
            FROM tracks
            WHERE mood_override IS NOT NULL
              AND TRIM(mood_override) != ''
            ORDER BY id
            """
        ).fetchall()
    finally:
        conn.close()

    records = []
    skipped = 0

    for row in rows:
        try:
            target_v, target_a = _mood_targets(row["mood_override"])
        except ValueError:
            skipped += 1
            continue

        features = _features_for_row(row, columns)
        artist = _artist_key(row["artist"])

        if features is None or not artist:
            skipped += 1
            continue

        records.append({
            **features,
            "artist_key": artist,
            "target_valence": target_v,
            "target_arousal": target_a,
        })

    frame = pd.DataFrame.from_records(records)
    frame.attrs["skipped"] = skipped

    return frame, columns


def _cross_validate_residuals(
    X: pd.DataFrame,
    residuals: dict[str, np.ndarray],
    groups: np.ndarray,
    alpha: float,
) -> dict:
    """Calculate GroupKFold MAE for the correction layer."""

    unique_groups = np.unique(groups)

    if len(unique_groups) < 2 or len(X) < 4:
        return {
            "folds": 0,
            "reason": "Not enough artist groups for GroupKFold",
        }

    n_splits = min(5, len(unique_groups))
    splitter = GroupKFold(n_splits=n_splits)

    output = {"folds": n_splits}

    for axis in ("valence", "arousal"):
        errors = []
        y = residuals[axis]

        for train_idx, test_idx in splitter.split(X, y, groups):
            model = Ridge(alpha=alpha)

            model.fit(
                X.iloc[train_idx],
                y[train_idx],
            )

            predictions = model.predict(X.iloc[test_idx])

            errors.extend(
                np.abs(predictions - y[test_idx]).tolist()
            )

        output[axis] = {
            "mae": float(np.mean(errors)) if errors else None
        }

    return output


def train_correction(
    db_path: str | Path = DB_PATH,
    *,
    min_songs: int = DEFAULT_MIN_SONGS,
    min_artists: int = DEFAULT_MIN_ARTISTS,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """Train and save the two-axis residual correction model."""

    frame, columns = _build_training_frame(db_path)

    n_songs = len(frame)
    n_artists = (
        int(frame["artist_key"].nunique())
        if n_songs
        else 0
    )
    skipped = int(frame.attrs.get("skipped", 0))

    print(
        f"Usable pinned songs: {n_songs}; "
        f"distinct artists: {n_artists}; "
        f"skipped: {skipped}"
    )

    if n_songs < min_songs or n_artists < min_artists:
        raise RuntimeError(
            "Not enough usable pinned songs to train correction: "
            f"found {n_songs} songs from {n_artists} artists; "
            f"need at least {min_songs} songs from {min_artists} artists."
        )

    base_models, reference = _load_base_models()

    X = frame[columns].astype(float)

    targets = {
        "valence": frame["target_valence"].to_numpy(dtype=float),
        "arousal": frame["target_arousal"].to_numpy(dtype=float),
    }

    residuals = {}

    # Learn the difference between the existing DEAM model's prediction
    # and the target implied by the manually pinned mood.
    for axis in ("valence", "arousal"):
        raw_predictions = np.asarray(
            base_models[axis].predict(X),
            dtype=float,
        ).reshape(-1)

        axis_reference = reference.get(axis, [])

        base_predictions = np.asarray([
            _percentile(value, axis_reference)
            for value in raw_predictions
        ])

        residuals[axis] = targets[axis] - base_predictions

    groups = frame["artist_key"].to_numpy()

    cv_results = _cross_validate_residuals(
        X,
        residuals,
        groups,
        alpha,
    )

    correction_models = {}

    for axis in ("valence", "arousal"):
        model = Ridge(alpha=alpha)
        model.fit(X, residuals[axis])
        correction_models[axis] = model

    artifact = {
        "format": "moodrai.user_correction",
        "schema_version": 1,
        "models": correction_models,
        "feature_columns": columns,
        "training": {
            "n_songs": n_songs,
            "n_artists": n_artists,
            "skipped": skipped,
            "alpha": float(alpha),
            "target": (
                "pinned_mood_cell_centres_minus_"
                "base_regression_percentile"
            ),
        },
        "cross_validation": cv_results,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    temporary_path = OUTPUT_PATH.with_suffix(".pkl.tmp")

    with temporary_path.open("wb") as f:
        pickle.dump(
            artifact,
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    temporary_path.replace(OUTPUT_PATH)

    summary = {
        "artifact": str(OUTPUT_PATH),
        "format": artifact["format"],
        "n_songs": n_songs,
        "n_artists": n_artists,
        "skipped": skipped,
        "cross_validation": cv_results,
    }

    summary_path = MODELS_DIR / "user_correction_training.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Saved user correction model to {OUTPUT_PATH}")

    return artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the MoodrAI user-correction model"
    )

    parser.add_argument(
        "--db",
        default=str(DB_PATH),
        help="Catalogue SQLite path",
    )

    parser.add_argument(
        "--min-songs",
        type=int,
        default=DEFAULT_MIN_SONGS,
    )

    parser.add_argument(
        "--min-artists",
        type=int,
        default=DEFAULT_MIN_ARTISTS,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
    )

    args = parser.parse_args(argv)

    try:
        train_correction(
            args.db,
            min_songs=args.min_songs,
            min_artists=args.min_artists,
            alpha=args.alpha,
        )
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Training not completed: {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())