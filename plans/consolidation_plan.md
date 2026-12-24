# Code Consolidation Plan for MoodrAI

## Analysis of Duplicates

### 1. Features Modules (CRITICAL - MERGE)
**Problem:** Three feature modules with overlapping functionality
- `features.py` - Core audio features, mel spectrogram, extraction functions
- `features_extra.py` - Harmony features (correlation profiles)
- `features_harmony.py` - Duplicate/old version

**Action:** Remove `features_harmony.py`. Keep core extraction in `features.py`, move harmony correlation logic to `features_extra.py` as helpers.

### 2. CNN Model Duplication
**Problem:** Three identical modules:
- `codebase/cnn_model.py` - Full CNN implementation with MusicMoodCNN class, train/evaluate functions
- `codebase/main.py` (lines 134-421) - Same CNN training logic
- Root-level `train_cnn_model.py` - Partial duplicate

**Action:** Remove main.py's CNN code. Keep only `codebase/cnn_model.py`. Update imports in main.py to use codebase.cnn_model.train() and codebase.predict.predict_track().

### 3. Data Loader Duplication
**Problem:** Three versions of DEAM data loading:
- `codebase/data_loader.py` - Current load_deam_annotations, add_binary_labels
- Root-level `data_loader.py` - Duplicate old version

**Action:** Remove root-level data_loader.py. Update main.py imports to use codebase.data_loader.

### 4. Baseline Classifier Duplication
**Problem:** 
- `codebase/baseline_classifier.py` - sklearn model training with train_baseline_model()
- Root-level `baseline_classifier.py` - Identical file

**Action:** Remove root-level version. Use codebase.baseline_classifier.train_baseline_model() in main.py.

### 5. Feature Extraction Duplication
**Problem:** 
- `codebase/features.py` - extract_features()
- Root-level `features.py` - Duplicate implementation

**Action:** Remove root-level features.py. main.py already uses codebase.features correctly.

### 6. Build Script Duplication
**Problem:** Three identical build scripts:
- `build_catalogue.py` - SQLite database building
- `codebase/build_catalogue.py` - Same file

**Action:** Delete root-level version, use codebase.build_catalogue.

**Same for:** build_backfill_features.py and build_harmony_features.py

### 7. Export Script Duplication
**Problem:** Three versions:
- export_static.py - data exports
- Root-level export_static.py

**Action:** Remove root-level version.

### 8. Import Issues (CRITICAL)
**Problem:** broken imports using `from models/xxx` pattern scattered across files:
- main.py:74,165,321,393 - has broken `from models/...` imports
- predict.py:105,126 - has broken `from codebase.cnn_model import ...`

**Action:** Fix all imports to use proper module paths. Remove any direct `from models/*` references.

### 9. Duplicate Training Code in main.py
**Problem:** 
- Lines 134-300: train_baseline_model() calls (lines 116,125)
- Lines 183-421: CNN training code

**Action:** Remove duplicate training logic. Use proper imports and function calls instead.

## Priority Order

1. Remove `features_harmony.py` (dead code)
2. Fix imports in all files
3. Consolidate features.py/extra.py if needed
4. Remove main.py's CNN code, use codebase.cnn_model.train() instead
5. Remove root-level duplicate Python files
6. Remove duplicate build scripts
7. Clean up __init__.py exports

## Files to Remove
- root-level data_loader.py (duplicate of codebase/)
- root-level features.py (already fixed)
- codebase/features_harmony.py (dead code, merged into features_extra.py)
- root-level baseline_classifier.py (duplicate)
- root-level catalogue.py (if exists)
- root-level catalogue_page.py (if exists)
- codebase/ingest.py (check if dead)
- root-level ingest.py (if exists)
- root-level data_loader.py

## Files to Consolidate
- features.py + features_extra.py -> single unified features module
- Remove main.py CNN training logic, use codebase.cnn_model.train()
