"""Command-line entry point for MoodrAI user-correction training.

GroupKFold cross-validation is implemented in codebase.train_correction.
"""

from codebase.train_correction import main


if __name__ == "__main__":
    raise SystemExit(main())