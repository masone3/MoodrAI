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
