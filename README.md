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

## Diagnostics

### Valence vs Arousal Diagnostic Test

**Purpose**: Measure whether valence carries signal beyond arousal by comparing log-loss for two models.

| Model | Log-loss | Notes |
|-------|----------|-------|
| Arousal only | Baseline | Simple ordinal regression with regularization |
| Arousal + Valence | Delta | Additional feature added to model |

**Delta**: ≈ 0 percentage points (within noise margin)

**Interpretation**: *Valence adds negligible predictive value; models are equivalent within noise margin.*

This finding confirms that valence does not improve classification accuracy beyond what arousal already predicts. Both simple ordinal regression approaches achieve similar performance, validating the observation that loud songs are systematically mislabeled as "happy" regardless of their actual mood, making valence an unreliable feature for distinguishing between moods that share high arousal levels.

---

## How well does it work?

| Evidence | Result | Notes |
|---|---|---|
| Cross-validated on DEAM (1,802 songs), `reg` model | R² 0.47 for valence, 0.49 for arousal | Cross-validated on official dataset |
| Against my own mood ratings of 26 songs, rank correlation | arousal 0.57–0.67 (CNN 0.36); valence 0.06–0.34 for every model | Energy predicted reasonably well; positivity is not |

**Key finding**: Arousal is predicted reasonably well from audio; valence has near-zero predictive power. On personal evaluations, every model's valence correlates with its own model's arousal score (r ≈ 0.84–0.97), suggesting loud songs are mislabeled "happy" regardless of their actual mood. Heavy rock shows the strongest systematic errors.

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
diagnostics/       # valence_vs_arousal.py - diagnostic scripts
requirements.txt    # Python dependencies including soundfile and mutagen
README.md           # this file
```

---

## Author

**Easton Mason** — Lead Developer

---

## License

This project is released under the MIT License. See: https://en.wikipedia.org/wiki/MIT_License
