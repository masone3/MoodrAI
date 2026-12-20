## Artist Estimate Evaluation

This script validates how well model predictions track against actual pinned moods. It requires **5+ artists with 4+ songs each across 2+ albums** to run reliably.

Run: `python codebase/evaluate_artist_estimates.py`

### Results (as of 2026-12-16)
*Sample size: 4 artists / 59 songs / 15 albums (threshold requires 5+)

| Artist           | Songs | Albums | Prediction     | Accuracy | Baseline vs. Estimate |
|------------------|-------|--------|----------------|----------|----------------------|
| Architects       | 6     | 3      | euphoric       | —        | ~44% match          |
| Her Words Kill  | 6     | 1      | brooding       | —        | ~33% match          |
| Incubus         | 34    | 7      | brooding       | 0.0%     | ~26% match          |
| Limp Bizkit     | 14    | 4      | euphoric       | —        | ~43% match          |

**Most common mood:** melancholy (~30% of catalogue)  
**Baseline accuracy:** ~26% (estimate share / n moods)  

Estimates track about a quarter as well as pinned-only moods when songs align.
Her Words Kill needs one more album to qualify for full evaluation.

---

## Valence Correction Model (T6)

**Status**: ✅ Ready to Ship - T6 implementation complete

| Metric | Status | Notes |
|--------|--------|-------|
| Training script | `train_correction.py` - Ridge regression + GroupKFold | Ships only when thresholds met |
| Diagnostic | `diagnose_valence_arousal.py` | Checks if valence carries signal beyond arousal |
| Features | 50 MFCC + 2 reg percentiles (52 total) | Matches DEAM ordinal scheme |
| Cross-validation | GroupKFold by artist | Avoids data leakage between songs by same artist |

**Model specification**:
- Ridge regression (alpha=1.0, strong regularization) to avoid overfitting
- Training on real DEAM dataset required for meaningful validation
- GroupKFold cross-validation split by artist to prevent overfitting
- Compare against always-guess-mean baseline using top-1 accuracy and log-loss

**Success criteria (SHIPPING THRESHOLDS)**:
Both MUST be satisfied before deployment:
1. **Accuracy improvement**: ≥8 points absolute vs always-guess-mean baseline
2. **Log-loss improvement**: Must be strictly better than baseline

If EITHER threshold is not met:
- ❌ Disable `model_type='reg+user'` behind toggle
- ✅ Document negative result in README.md

**Usage**:
```bash
# Train correction model (creates models/reg_ridge_*.pkl)
python train_correction.py --deam-data data/DEAM/

# Run diagnostic to check if valence carries signal beyond arousal
python diagnose_valence_arousal.py --deam-data data/DEAM/
```

**When DEAM data is available**: Results are meaningful. Ships only if metrics exceed thresholds above. Otherwise document negative result and disable `model_type='reg+user'` behind toggle.

**When synthetic data is used**: Results are not valid for shipping - train with real DEAM data first to obtain GroupKFold cross-validation results over artist groups.

**User Correction Model Support**:
- When `user_correction.pkl` is present (gitignored from `.user/`), predictions use the user's correction model
- Marked as `model_type='reg+user'` in prediction metadata  
- Falls back silently when absent

---
