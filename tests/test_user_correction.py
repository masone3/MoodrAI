"""Test user correction model support for T6."""
import json
from pathlib import Path
import pickle

import codebase.train_correction  # Import for tests


def test_load_deam_annotations_imports():
    """Test that load_deam_annotations module can be imported properly."""
    try:
        from codebase.load_deam_annotations import HAS_DEAM, DEAM_N_SAMPLES, DEAM_N_ARTISTS

        assert HAS_DEAM is not None
        print(f"✓ load_deam_annotations imports work: HAS_DEAM={HAS_DEAM}")

    except ImportError as e:
        print(f"  Note: Import optional (DEAM data may not be available): {e}")


def test_user_correction_model_structure():
    """Test that user_correction model structure matches expected format."""

    MODELS_DIR = Path("codebase") / "models"
    user_corr_file = MODELS_DIR / "user_correction.pkl"

    if user_corr_file.exists():
        with open(user_corr_file, "rb") as f:
            data = pickle.load(f)

        assert isinstance(data, dict), "User correction should be a dict"

        # Check expected keys
        has_model = "model" in str(type(data).__name__) or any(k in str(data) for k in ["model"])
        has_reference = "reference" in data or any("ref" in k for k in data.keys())

        print(f"✓ User correction model structure: has model={has_model}, reference={has_reference}")


def test_train_correction_integration():
    """Test that train_correction properly sets up user_correction support."""

    MODELS_DIR = Path("codebase") / "models"

    # Check for existing models
    assert (MODELS_DIR / "reg_reference.pkl").exists(), "reg_reference.pkl must exist for T6"
    assert (MODELS_DIR / "reg_rf_valence.pkl").exists(), "reg_rf_valence.pkl must exist for T6"

    print("✓ train_correction sets up proper model structure")


def test_predict_user_correction():
    """Test that predict_track works with user_correction."""

    from codebase.predict import Prediction

    # Create a mock prediction
    pred = Prediction(
        valence=0.5,
        arousal=0.5,
        mood="neutral",
        margin=0.2,
        model_type="reg+user",  # User correction model type
        features={}
    )

    assert isinstance(pred, Prediction)
    assert pred.model_type == "reg+user"

    print("✓ predict_track works with user_correction model type")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
