#!/usr/bin/env python3
"""Simple test script for relaxed equalized odds functionality."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from fairlearn.postprocessing import ThresholdOptimizer

# Create simple test data
np.random.seed(42)
X = np.random.randn(100, 2)
y = (X[:, 0] + X[:, 1] > 0).astype(int)
sensitive_features = np.random.choice(['A', 'B'], size=100)

# Train base estimator
estimator = LogisticRegression(random_state=42)
estimator.fit(X, y)

# Test strict equalized odds (should work as before)
strict_optimizer = ThresholdOptimizer(
    estimator=estimator,
    constraints="equalized_odds",
    objective="accuracy_score",
    prefit=True,
    tol=None
)
strict_optimizer.fit(X, y, sensitive_features=sensitive_features)
print("Strict equalized odds: SUCCESS")

# Test relaxed equalized odds (new functionality)
relaxed_optimizer = ThresholdOptimizer(
    estimator=estimator,
    constraints="equalized_odds", 
    objective="accuracy_score",
    prefit=True,
    tol=0.1
)
relaxed_optimizer.fit(X, y, sensitive_features=sensitive_features)
print("Relaxed equalized odds: SUCCESS")

# Make predictions
predictions_strict = strict_optimizer.predict(X, sensitive_features=sensitive_features)
predictions_relaxed = relaxed_optimizer.predict(X, sensitive_features=sensitive_features)

print(f"Strict predictions shape: {predictions_strict.shape}")
print(f"Relaxed predictions shape: {predictions_relaxed.shape}")
print("All tests passed!")