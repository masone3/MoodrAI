# MoodrAI Core Codebase

## Overview

The `codebase` package contains MoodrAI's core functionality for audio feature extraction, music mood prediction, catalogue management, and user-correction training.

## Core Modules

- `moods.py` — Defines MoodrAI's mood categories and valence/arousal classification.
- `features.py` — Extracts audio features, including MFCCs, chroma, spectral features, and harmony features.
- `predict.py` — Handles mood predictions using the available regression, ensemble, and user-correction models.
- `catalogue.py` — Manages the music catalogue and manually assigned mood overrides.
- `catalogue_page.py` — Renders the music catalogue interface.
- `artist_estimate.py` — Estimates moods for songs using existing predictions from the same artist.
- `train_correction.py` — Trains the user-correction layer using manually pinned catalogue songs.

## Model Training

MoodrAI uses pretrained regression models as its base prediction system.

The user-correction layer learns adjustments from manually pinned catalogue songs.

Run the training script from the project root:

```bash
python train_correction.py
```

The trainer requires at least 60 usable pinned songs from 15 distinct artists by default.

The trained model is saved to:

```text
codebase/models/user_correction.pkl
```

## Prediction Modes

MoodrAI supports:

- `reg` — Base regression prediction.
- `ensemble` — Combined prediction using available models.
- `user_correction` — User-trained correction model.
- `reg+user` — Regression prediction with user corrections applied.

## Testing

Run the complete test suite from the project root:

```bash
python -m pytest -q
```
