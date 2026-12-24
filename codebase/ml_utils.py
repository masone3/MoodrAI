import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

def train_model(X, y, groups):
    """Train model with cross-validation"""
    # Train Ridge regression model with cross-validation
    model = Ridge(alpha=1.0)

    # Initialize cross-validation results
    scores = []

    # Perform cross-validation
    for train_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Train model
        model.fit(X_train, y_train)

        # Evaluate
        score = model.score(X_val, y_val)
        scores.append(score)

    return np.mean(scores)

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    # Calculate baseline (always guess mean)
    baseline = np.mean(y_test)

    # Evaluate model
    y_pred = model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Calculate baseline metrics
    baseline_mse = mean_squared_error(y_test, np.full_like(y_test, baseline))
    baseline_r2 = r2_score(y_test, np.full_like(y_test, baseline))

    return {
        'model': {
            'mse': mse,
            'r2': r2
        },
        'baseline': {
            'mse': baseline_mse,
            'r2': baseline_r2
        }
    }