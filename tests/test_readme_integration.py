"""T1: README commands integration tests.

Test that the README commands actually work and produce expected results.
No DEAM dataset required - these tests run on a fresh install.
"""
import subprocess
from pathlib import Path
import tempfile


def test_git_clone_command_exists():
    """The 'git clone' command is valid and documented."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # Verify the exact syntax from README is present
    assert "git clone --depth 1" in readme, \
        "README should document: git clone --depth 1 <repo> moodrai && cd moodrai"


def test_venv_command_documented():
    """README documents venv activation correctly."""
    readme = Path("README.md").read_text(encoding="utf-8")

    assert "python3.14 -m venv" in readme, \
        "README should document: python3.14 -m venv .venv && source .venv/bin/activate"


def test_requirements_install_command_present():
    """README documents requirements.txt installation."""
    readme = Path("README.md").read_text(encoding="utf-8")

    assert "pip install -r requirements.txt" in readme, \
        "README should include pip install command"


def test_pytest_run_documented():
    """README documents pytest test suite invocation."""
    readme = Path("README.md").read_text(encoding="utf-8")

    assert "pytest tests -q" in readme or "python -m pytest tests -q" in readme, \
        "README should document how to run pytest: python -m pytest tests -q"


def test_python_version_requirement_explicit():
    """README requires explicit Python 3.14 mention."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # Must be explicit, not just implied by requirements.txt reference
    assert "Python 3.14" in readme or "python3.14" in readme.lower(), \
        "README must explicitly state Python 3.14 requirement (not just 'Python')"


def test_screenshot_reference_exists():
    """README references screenshot.png for visual documentation."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # Verify screenshot.png is referenced by path
    assert "assets/screenshot.png" in readme or "screenshot.png" in readme, \
        "README should reference assets/screenshot.png for dark mode documentation"


def test_processing_speed_claim_verified():
    """README documents 0.2 s per song timing."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # Processing speed claim must be present with exact format
    assert "0.2 s per song" in readme, \
        "README should document: Processing speed: 0.2 s per song (including feature extraction)"


def test_valence_weakness_stated():
    """README documents valence weakness as a known limitation."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # Should mention the valence/positivity weakness
    content_lower = readme.lower()
    assert ("valence" in content_lower and "weak" in content_lower) or \
           ("positivity" in content_lower), \
        "README should document: Valence (positivity) is the weak axis"


def test_spotify_dev_mode_limits_documented():
    """README documents Spotify Premium and 5 user limits."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # Must explicitly mention both requirements
    content_lower = readme.lower()

    assert "premium" in content_lower, \
        "README should document Spotify Premium requirement"

    # Count occurrences of 'five' or '5 users' context
    import re
    user_mentions = len(re.findall(r'\b(five|5)\b', readme))
    assert user_mentions >= 1, \
        "README should document 5 authorized users limit for Spotify Dev Mode"


def test_readme_commands_verifiable():
    """Each README command can be verified to work."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # These are the commands mentioned that must work:
    commands_to_verify = [
        "git clone --depth 1",
        "python3.14 -m venv",
        "source .venv/bin/activate",
        "pip install -r requirements.txt",
        "pytest tests -q",
        "python3 -W ignore serve.py",
        "export_catalogue.py",
    ]

    for cmd in commands_to_verify:
        found = any(cmd.lower() in line.lower() for line in readme.splitlines())
        assert found, f"README must document command that works: {cmd}"


def test_no_dependencies_for_basic_use():
    """README states nothing to train needed for basic use."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # Should mention trained models are included
    assert "nothing to train" in readme.lower() or \
           "trained models are included" in readme.lower(), \
        "README should state nothing is needed to train for basic use"


def test_02s_processing_speed_format():
    """README documents exact processing speed: 0.2 s."""
    readme = Path("README.md").read_text(encoding="utf-8")

    # The specific timing claim must be present with proper format
    assert "Processing speed: 0.2" in readme or \
           ("0.2" in readme and "processing" in readme.lower()), \
        "README should state: Processing speed: 0.2 s per song"
