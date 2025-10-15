#!/usr/bin/env python3
"""Test improved relaxed equalized odds functionality."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.metrics import equalized_odds_difference

# Create test data with clear group differences
np.random.seed(42)
n_samples = 200
X = np.random.randn(n_samples, 2)

# Create labels with bias to make groups different
y = np.zeros(n_samples)
sensitive_features = np.random.choice(['A', 'B'], size=n_samples)

# Introduce significant bias between groups
for i in range(n_samples):
    if sensitive_features[i] == 'A':
        y[i] = (X[i, 0] + X[i, 1] + 1.0 > 0).astype(int)  # Easier for group A
    else:
        y[i] = (X[i, 0] + X[i, 1] - 1.0 > 0).astype(int)  # Harder for group B

# Train base estimator
estimator = LogisticRegression(random_state=42)
estimator.fit(X, y)

print("Testing improved relaxed equalized odds implementation...")

# Test with different tolerance values
tolerances = [None, 0.05, 0.1, 0.2, 0.3]

for tol in tolerances:
    print(f"\nTesting with tolerance: {tol}")
    
    optimizer = ThresholdOptimizer(
        estimator=estimator,
        constraints="equalized_odds",
        objective="accuracy_score",
        prefit=True,
        tol=tol,
        grid_size=100
    )
    
    try:
        optimizer.fit(X, y, sensitive_features=sensitive_features)
        predictions = optimizer.predict(X, sensitive_features=sensitive_features)
        
        # Calculate equalized odds difference
        eo_diff = equalized_odds_difference(y, predictions, sensitive_features=sensitive_features)
        
        print(f"  Fit successful: YES")
        print(f"  Equalized odds difference: {eo_diff:.4f}")
        print(f"  Objective value: {optimizer._y_best:.4f}")
        
        if tol is not None:
            print(f"  Within tolerance ({tol}): {eo_diff <= tol}")
            if hasattr(optimizer, '_tpr_range'):
                print(f"  TPR range: {optimizer._tpr_range:.4f}")
                print(f"  FPR range: {optimizer._fpr_range:.4f}")
                print(f"  Max constraint violation: {optimizer._between_groups:.4f}")
        
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()

print("\nTest completed!")