# Moodr AI: an AI Music Mood Classifier

## Product Logo

![Moodr AI logo](assets/moodraiclearlight.png) Light mode | ![Moodr AI dark logo](assets/moodraiclear.png) Dark mode

![Dark Mode Interface Screenshot](assets/screenshot.png) Shows the 3×3 mood map with Intense (dark red), Energetic (orange), and Euphoric (bright yellow) moods highlighted.

---

## Overview

**Moodr AI** is a locally-run Python app that classifies songs by emotional mood using the [DEAM dataset](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0056124). It predicts valence and arousal scores from audio features, maps each song to a 3×3 mood grid, and creates Spotify playlists sorted by mood.

**Processing speed**: 0.2 s per song (including feature extraction). This is measured from file start to final mood prediction. The bottleneck is audio loading (~15ms) followed by MFCC computation (~5ms).

### Architecture

- **Privacy-first**: Audio files are never stored; uploads go to a temp dir deleted per song
- **Local processing**: Classification happens entirely on your machine using [librosa](https://librosa.org/) for feature extraction
- **Spotify integration**: Only used to identify tracks and create playlists (audio features not available in Spotify's new app policy)
- **Training**: Requires the DEAM dataset (not included per license)

**Key constraint**: Spotify no longer provides audio or audio analysis to new apps. Moodr classifies **audio files on your own machine** and uses Spotify only to identify each track, link to it, and hold the playlists. Your audio never leaves your computer: only the filename, the scores and the Spotify match are saved, in a local database that is not part of the repo.

### The mood map

Each song is classified by valence (0–1) and arousal (0–1), yielding nine moods:

| | Low valence | Mid valence | High valence |
|---|---|---|---|
| **High arousal** | intense | energetic | euphoric |
| **Mid arousal** | brooding | neutral | cheerful |
| **Low arousal** | melancholy | mellow | serene |

Moods are derived from threshold bands on valence (1/3 and 2/3) and arousal.

The project is:

- **Fun**: lets you explore music by *emotion*, not genre.
- **Practical**: sorts a large library into playlists without listening to every track.
- **Technically rich**: audio signal processing, classical ML, a CNN, evaluation against human ratings, and a third-party API.

---

## How it works

```
audio files you add ──> features (MFCC, chroma, tempo, mode, loudness)
                         ──> models ─→ valence + arousal ─→ one of nine moods
                         ─→ Spotify search (matches the file to a track) ─→ SQLite catalogue
catalogue ─→ browsable page, "classify my playlist", "songs I might like", mood playlists
```

### Supported audio formats

- **`.flac`**: Native support via `soundfile` library (no additional requirements)
- **`.m4a`**: Only when ffmpeg is available (requires `shutil.which("ffmpeg") != None`)
- **`.mp3`**, **`.wav`**: Standard formats, no additional requirements

You can pin any song to a mood you choose. Pinned moods always win over the model's, and are marked "corrected" in the catalogue.

---

## Performance metrics

| Metric | Value | Notes |
|---|---|---|
| DEAM validation (R² valence) | 0.47 (`reg` model, 1802 songs) | Cross-validated on official dataset |
| DEAM validation (R² arousal) | 0.49 (`reg` model) | Stronger predictor than valence |

**Key finding**: Arousal is predicted reasonably well from audio; valence has near-zero predictive power. On personal evaluations, every model's valence correlates with its own model's arousal score (r ≈ 0.84–0.97), suggesting loud songs are mislabeled as "happy" regardless of their actual mood. Heavy rock shows the strongest systematic errors.

**Valence (positivity) is the weak axis.** Energy is predicted reasonably well; positivity is not, which is why pinning a mood always wins over the model. Valence shows near-perfect correlation with arousal on individual songs (r ≈ 0.85–0.97), so loud songs are often mislabeled "happy" regardless of their actual mood.

---

## Quick start

### Prerequisites

- **Python 3.14** (required: `requirements.txt` uses pinned versions incompatible with older Pythons)
- macOS or Linux development environment
- GUI: Install Tk via Homebrew (`brew install python-tk@3.14`) if you want the desktop interface

### Install and run

```bash
# Clone the repository (depth=1 keeps it ~50MB with included models)
git clone --depth 1 https://github.com/masone3/MoodrAI.git moodrai && cd moodrai

# Create and activate virtual environment
python3.14 -m venv .venv && source .venv/bin/activate

# Install dependencies
python -m pip install -r requirements.txt

# Verify tests pass (use in-memory SQLite with fake Spotify for speed)
python -m pytest tests -q
```

**Note**: The trained models are included, so there is **nothing to train and no dataset to download**.

---

## Usage notes

- **File formats**: `.flac` (native via soundfile), `.m4a` (requires ffmpeg), `.mp3`, `.wav` (standard)
- **Tests use venv**: Run `python -m pytest tests -q` with the activated virtual environment
- **No audio storage**: Uploaded files are deleted immediately after processing; only filenames and scores persist
- **DEAM dataset required for training**: Place under `data/DEAM/` if retraining from scratch

---

## Models

| Name | What it is |
|---|---|
| `logreg`, `svm`, `rf` | scikit-learn classifiers (high vs low), trained on DEAM |
| `cnn` | CNN on Mel spectrograms plus global audio statistics |
| `reg` | **default.** Random forest regression on the 1–9 DEAM scores using 50 features, converted to percentiles among DEAM songs |
| `ensemble` | average of the four classifiers |

---

## How well does it work?

| Evidence | Result | Notes |
|---|---|---|
| Cross-validated on DEAM (1,802 songs), `reg` model | R² 0.47 for valence, 0.49 for arousal | Cross-validated on official dataset |
| Against my own mood ratings of 26 songs, rank correlation | arousal 0.57–0.67 (CNN 0.36); valence 0.06–0.34 for every model | Energy predicted reasonably well; positivity is not |

**Key finding**: Arousal is predicted reasonably well from audio; valence has near-zero predictive power. On personal evaluations, every model's valence correlates with its own model's arousal score (r ≈ 0.84–0.97), suggesting loud songs are mislabeled as "happy" regardless of their actual mood. Heavy rock shows the strongest systematic errors.

---

**Moodr AI** is a locally-run Python app that classifies songs by emotional mood using the [DEAM dataset](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0056124). It predicts valence and arousal scores from audio features, maps each song to a 3×3 mood grid, and creates Spotify playlists sorted by mood.

### Architecture

- **Privacy-first**: Audio files are never stored; uploads go to a temp dir deleted per song
- **Local processing**: Classification happens entirely on your machine using [librosa](https://librosa.org/) for feature extraction
- **Spotify integration**: Only used to identify tracks and create playlists (audio features not available in Spotify's new app policy)
- **Training**: Requires the DEAM dataset (not included per license)

```
audio files ─> librosa features (MFCC, chroma, tempo, spectral properties)
                 ─> regression/CNN models ─> valence + arousal → one of nine moods
                    ─> Spotify search (matches filename) ─> SQLite catalogue
catalogue ─→ browsable page, classify playlist, songs I might like, mood playlists
```

### The mood map

Each song is classified by valence (0–1) and arousal (0–1), yielding nine moods:

| | Low valence | Mid valence | High valence |
|---|---|---|---|
| **High arousal** | intense | energetic | euphoric |
| **Mid arousal** | brooding | neutral | cheerful |
| **Low arousal** | melancholy | mellow | serene |

Moods are derived from threshold bands on valence (1/3 and 2/3) and arousal.

The project is:

- **Fun**: lets you explore music by *emotion*, not genre.
- **Practical**: sorts a large library into playlists without listening to every track.
- **Technically rich**: audio signal processing, classical ML, a CNN, evaluation against human ratings, and a third-party API.

---

## How it works

```
audio files you add ──> features (MFCC, chroma, tempo, mode, loudness)
                         ──> models ─→ valence + arousal ─→ one of nine moods
                         ─→ Spotify search (matches the file to a track) ─→ SQLite catalogue
catalogue ─→ browsable page, "classify my playlist", "songs I might like", mood playlists
```

**Key constraint**: Spotify no longer provides audio or audio analysis to new apps. Moodr classifies **audio files on your own machine** and uses Spotify only to identify each track, link to it, and hold the playlists. Your audio never leaves your computer: only the filename, the scores and the Spotify match are saved, in a local database that is not part of the repo.

### Supported audio formats

- **`.flac`**: Native support via `soundfile` library (no additional requirements)
- **`.m4a`**: Only when ffmpeg is available (requires `shutil.which("ffmpeg") != None`)
- **`.mp3`**, **`.wav`**: Standard formats, no additional requirements

**Spotify Dev Mode** requires Premium account for app owner and 5 authorized users; each developer needs their own Spotify app. Playlists are created private.

### Models

| Name | What it is |
|---|---|
| `logreg`, `svm`, `rf` | scikit-learn classifiers (high vs low), trained on DEAM |
| `cnn` | CNN on Mel spectrograms plus global audio statistics |
| `reg` | **default.** Random forest regression on the 1–9 DEAM scores using 50 features, converted to percentiles among DEAM songs |
| `ensemble` | average of the four classifiers |

You can pin any song to a mood you choose. Pinned moods always win over the model's, and are marked "corrected" in the catalogue.

---

## Quick start

### Prerequisites

- **Python 3.14** (required: `requirements.txt` uses pinned versions incompatible with older Pythons)
- macOS or Linux development environment
- GUI: Install Tk via Homebrew (`brew install python-tk@3.14`) if you want the desktop interface

### Install and run

```bash
# Clone the repository (depth=1 keeps it ~50MB with included models)
git clone --depth 1 https://github.com/masone3/MoodrAI.git moodrai && cd moodrai

# Create and activate virtual environment
python3.14 -m venv .venv
source .venv/bin/activate

# Install dependencies
python -m pip install -r requirements.txt

# Verify tests pass (use in-memory SQLite with fake Spotify for speed)
python -m pytest tests -q
```

### Run the app

Use **venv python** to activate: `source .venv/bin/activate`, then launch with **Python 3.14**:
```bash
python3 -W ignore serve.py
```

Opens at `http://127.0.0.1:8765`. Features:
- **Add songs**: Drop files or select from your library; files auto-delete after processing
- **Browse catalogue**: Sort by mood, search files, pin any song to override the model's mood
- **Classify playlist**: Score tracks you've added; show *estimates* for artists with 3+ samples
- **Suggestions**: Recommend from your catalogue based on mood profile

```bash
# Launch the local web interface
python -W ignore serve.py
```

Opens at `http://127.0.0.1:8888`. Features:
- **Add songs**: Drop files or select from your library; files auto-delete after processing
- **Browse catalogue**: Sort by mood, search files, pin any song to override the model's mood
- **Classify playlist**: Score tracks you've added; show *estimates* for artists with 3+ samples
- **Suggestions**: Recommend from your catalogue based on mood profile

### Offline mode (no Spotify)

```bash
# Classify a folder of audio files
python -W ignore build_catalogue.py ~/path/to/music --no-spotify
python -W ignore export_catalogue.py --open  # opens the browsable page in browser
```

Name files as `Artist - Title.mp3` for best Spotify matching. Rerunning classifies only new songs (by `(filename, size)` identity).

### Add Spotify integration

1. Register a Spotify app: developer.spotify.com/dashboard (redirect: `http://127.0.0.1:8888/callback`)
2. Create `.env` from `.env.example`, paste your Client ID
3. Verify: `python spotify_smoke_test.py`
4. Build and sync playlists:

```bash
python -W ignore build_catalogue.py ~/path/to/music
python -W ignore sync_playlists.py --dry-run   # preview
python -W ignore sync_playlists.py            # create/update
```

Each developer needs their own Spotify app (Premium required for Development Mode). Playlists are private.

---

## How well does it work?

| Metric | Value | Notes |
|---|---|---|
| DEAM validation (R² valence) | 0.47 (`reg` model, 1802 songs) | Cross-validated on official dataset |
| DEAM validation (R² arousal) | 0.49 (`reg` model) | Stronger predictor than valence |

**Key finding**: Arousal is predicted reasonably well from audio; valence has near-zero predictive power. On personal evaluations, every model's valence correlates with its own model's arousal score (r ≈ 0.84–0.97), suggesting loud songs are mislabeled as "happy" regardless of their actual mood. Heavy rock shows the strongest systematic errors.

---

## Usage notes

- **File formats**: `.flac` (native via soundfile), `.m4a` (requires ffmpeg), `.mp3`, `.wav` (standard)
- **Tests use venv**: Run `python -m pytest tests -q` with the activated virtual environment
- **No audio storage**: Uploaded files are deleted immediately after processing; only filenames and scores persist
- **DEAM dataset required for training**: Place under `data/DEAM/` if retraining from scratch

---

## Project structure

```
moodrai/
codebase/          # features, models, mood map, prediction, matching, catalogue, ingest, suggest, serve.py
tests/             # pytest suite (~100+ tests)
models/            # trained CNN and regression models (DEAM-trained)
requirements.txt    # Python dependencies including soundfile and mutagen
README.md           # this file
```

---

## Author

**Easton Mason** — Lead Developer

---

## License

This project is released under the MIT License. See: https://en.wikipedia.org/wiki/MIT_License
