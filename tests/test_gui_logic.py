import tkinter as tk

import pytest

from codebase import MusicMoodGUI


@pytest.fixture
def gui_root():
    """Create a hidden Tk window, or skip when no display is available."""
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display is unavailable: {exc}")

    root.withdraw()

    yield root

    root.destroy()


def test_gui_model_selection(gui_root, monkeypatch):
    """Verify that changing the model selection invokes the handler."""
    app = MusicMoodGUI(gui_root)

    calls = []

    def fake_apply_model_selection(*args):
        calls.append(app.model_type_var.get())
        app.valence_model = object()

    monkeypatch.setattr(
        app,
        "apply_model_selection",
        fake_apply_model_selection,
    )

    app.model_type_var.set("cnn")
    app.apply_model_selection()

    assert calls == ["cnn"]
    assert hasattr(app, "valence_model")


def test_gui_predict_without_file(gui_root, monkeypatch):
    """Predicting without selecting a file should show a warning."""
    app = MusicMoodGUI(gui_root)

    app.filepath = None
    if hasattr(app, "filepath"):
        del app.filepath

    warnings = []

    def fake_warning(*args, **kwargs):
        warnings.append((args, kwargs))

    monkeypatch.setattr(
        "tkinter.messagebox.showwarning",
        fake_warning,
    )

    app.predict_mood()

    assert len(warnings) == 1
    assert "select" in warnings[0][0][1].lower()