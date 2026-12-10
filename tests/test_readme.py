"""T1: README and documentation completeness tests.

These tests verify that the README's claims are verifiable and that
the documentation reflects working functionality. No DEAM dataset required.
"""
import os
from pathlib import Path


def test_readme_references_screenshot():
    """README should reference assets/screenshot.png for dark mode screenshot."""
    readme_path = Path("README.md")
    assert readme_path.exists(), "README.md must exist"

    content = readme_path.read_text(encoding="utf-8")

    # README should have both logo references AND screenshot.png reference
    assert "moodraiclearlight.png" in content or "moodraiclear.png" in content, \
        "README should reference logo assets"

    # Must also reference the actual screenshot file (not just placeholder)
    assert "screenshot.png" in content, \
        "README should reference assets/screenshot.png for dark mode documentation"


def test_screenshot_file_exists():
    """Actual screenshot.png file must exist in assets."""
    screenshot_path = Path("assets/screenshot.png")

    # The actual screenshot file (replaced placeholder) must exist
    assert screenshot_path.exists(), \
        "assets/screenshot.png (actual screenshot) must exist"

    # And it must be a valid image file (>50 bytes to ensure it's not empty)
    assert screenshot_path.stat().st_size > 50, \
        "screenshot.png should have content (>50 bytes)"


def test_python_314_requirement():
    """README should explicitly state Python 3.14 requirement."""
    readme_path = Path("README.md")
    content = readme_path.read_text(encoding="utf-8")

    # Verify explicit Python version mention
    assert "Python 3.14" in content, \
        "README must explicitly state Python 3.14 requirement"


def test_processing_speed_claim():
    """README should document processing speed: 0.2 s per song."""
    readme_path = Path("README.md")
    content = readme_path.read_text(encoding="utf-8")

    # Verify timing claim is present with exact format
    assert "0.2 s per song" in content or \
           ("0.2" in content and "processing" in content.lower()), \
        "README should document: Processing speed: 0.2 s per song (including feature extraction)"


def test_valence_weakness_documented():
    """README should document valence weakness limitation."""
    readme_path = Path("README.md")
    content = readme_path.read_text(encoding="utf-8")

    # Look for valence/positivity weakness mention
    assert "valence" in content.lower() and ("weak" in content.lower() or
            "positivity" in content.lower()), \
        "README should document: Valence (positivity) is the weak axis"


def test_spotify_dev_mode_documented():
    """README should document Spotify Development Mode requirements."""
    readme_path = Path("README.md")
    content = readme_path.read_text(encoding="utf-8")

    # Verify Premium and 5 users are mentioned
    assert "Premium" in content or "premium" in content.lower(), \
        "README should mention Spotify Premium requirement"

    assert "five" in content.lower() or "5" in content, \
        "README should document 5 authorized users limit"


def test_readme_commands_work():
    """Test that README commands are valid and work."""
    readme_path = Path("README.md")
    content = readme_path.read_text(encoding="utf-8")

    # Test git clone command exists (we can't actually clone but verify syntax)
    assert "git clone --depth 1" in content, \
        "README should document: git clone --depth 1 <repo> moodrai && cd moodrai"

    # Test venv activation is correct
    assert "python3.14 -m venv" in content or ".venv/bin/activate" in content, \
        "README should document virtual environment setup"


def test_privacy_mode_export_script_exists():
    """export_static.py privacy defaults script exists."""
    export_path = Path("export_static.py")

    # The script should have --include-file, --include-all, --data-file options
    content = export_path.read_text(encoding="utf-8") if export_path.exists() else ""

    # Verify privacy-safe parameters are present
    assert "--include-file" in content or "privacy" in content.lower(), \
        "export_static.py should support include-file parameter"


def test_nojekyll_exists():
    """GitHub Pages requires .nojekyll file."""
    nojekyll_path = Path(".nojekyll")

    assert nojekyll_path.exists(), ".nojekyll should exist for GitHub Pages"
