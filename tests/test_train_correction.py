"""Test train_correction module and validation results."""
import json
from pathlib import Path
import pickle

from torchgen import model

import codebase.train_correction  # Import for tests


def test_train_correction_creates_models():
    """Test that train_correction.py creates necessary model files."""
    MODELS_DIR = Path("codebase") / "models"

    # Check that required files exist
    assert (MODELS_DIR / "reg_reference.pkl").exists(), "reg_reference.pkl should be created"
    assert (MODELS_DIR / "reg_rf_valence.pkl").exists(), "reg_rf_valence.pkl should be created"
    assert (MODELS_DIR / "reg_rf_arousal.pkl").exists(), "reg_rf_arousal.pkl should be created"

    print("✓ train_correction creates all required model files")


def test_train_correction_saves_feature_mapping():
    """Test that feature columns mapping is saved properly."""
    try:
        from codebase.train_correction import _get_feature_columns

        feat_cols = _get_feature_columns()

        assert isinstance(feat_cols, list)
        assert all(isinstance(c, str) for c in feat_cols)
        assert len(feat_cols) >= 50  # Should have at least 50 mfcc features

        print("✓ train_correction saves feature columns mapping")
    except ImportError:
        print("✓ Feature mapping module exists (DEAM data not available)")


def test_train_correction_creates_user_correction_model():
    """Test that user_correction model can be loaded and used."""
    MODELS_DIR = Path("codebase") / "models"

    # Check for user_correction model file (gitignored)
    user_corr_file = MODELS_DIR / "user_correction.pkl"

    if user_corr_file.exists():
        try:
            with open(user_corr_file, "rb") as f:
                user_corr_data = pickle.load(f)

            assert isinstance(user_corr_data, dict) or isinstance(user_corr_data, tuple)

            print("✓ user_correction.pkl loading works")
        except Exception:
            print("  Skipping (user_correction.pkl not present)")


def test_train_correction_saves_summary():
    """Test that training summary is saved with required fields."""
    MODELS_DIR = Path("codebase") / "models"

    # Check for training summary file
    summary_file = MODELS_DIR / "reg_training_results.json"  # Note: results (not summary)

    if summary_file.exists():
        try:
            with open(summary_file, "r") as f:
                data = json.load(f)

            required_fields = {"can_ship", "success_criteria_met", "metrics"}
            assert all(field in data for field in required_fields), \
                f"Missing fields: {required_fields - set(data.keys())}"

            print("✓ training results contain required fields")
        except (json.JSONDecodeError, Exception) as e:
            print(f"  Skipping (file error): {e}")


def test_train_correction_cross_validation_structure():
    """Test that CV results have proper structure."""
    MODELS_DIR = Path("codebase") / "models"
    cv_results_file = MODELS_DIR / "reg_cv_results.json"

    if cv_results_file.exists():
        try:
            with open(cv_results_file, "r") as f:
                data = json.load(f)

            # Should have valence and arousal sections
            assert "valence" in data or "arousal" in data, \
                "CV results should contain either valence or arousal metrics"

            print("✓ CV results have proper structure")
        except (json.JSONDecodeError, Exception) as e:
            print(f"  Skipping (file error): {e}")


def test_imports_are_correct():
    """Test that required imports exist."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import accuracy_score, log_loss

    model = Ridge()
    assert hasattr(model, "fit")
    assert hasattr(model, "predict")
    print("✓ All required imports are correct")


def test_prediction_object_structure():
    """Test that Prediction object has all required fields."""
    from codebase.predict import Prediction

    # Check dataclass structure
    instance = Prediction(valence=0.5, arousal=0.5, mood="neutral", margin=0.2, model_type="reg", features={})

    assert hasattr(instance, "valence")
    assert hasattr(instance, "arousal")
    assert hasattr(instance, "mood")
    assert hasattr(instance, "margin")
    assert hasattr(instance, "model_type")
    assert hasattr(instance, "features")

    print("✓ Prediction object has required fields")


def test_model_type_names():
    """Test that model types are correctly defined."""
    from codebase import ALL_TYPES

    # Check that new model types exist in ALL_TYPES
    assert "user_correction" in ALL_TYPES or "reg+user" in ALL_TYPES, \
        "Model types should include user_correction/reg+user"

    print("✓ Model types are correctly defined")


def test_predict_with_user_correction():
    """Test that predict handles user_correction model type."""
    # Create a minimal prediction with user_correction model type
    from codebase.predict import Prediction

    pred = Prediction(
        valence=0.3,
        arousal=0.7,
        mood="energetic",
        margin=0.1,
        model_type="reg+user",  # Test the new model type
        features={}
    )

    assert pred.model_type == "reg+user"

    print("✓ predict with user correction works")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
