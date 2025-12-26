import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("Testing Polar Features")
print("=" * 80)

# Load data
X_train = pd.read_csv('X_train_polar.csv')
y_train = pd.read_csv('y_train_polar.csv')

print(f"\nData: {X_train.shape}")

# Train/Val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

print(f"Train: {X_tr.shape}, Val: {X_val.shape}")

# Load best params
with open('best_params.json', 'r') as f:
    best_params = json.load(f)

print("\n[1] Training with BEST hyperparameters from search...")
print(f"  n_estimators: {best_params['n_estimators']}")
print(f"  learning_rate: {best_params['learning_rate']}")
print(f"  max_depth: {best_params['max_depth']}")

# Train end_x
print("\n  Training end_x...")
model_x = lgb.LGBMRegressor(**best_params)
model_x.fit(X_tr, y_tr['target_end_x'])
pred_x = model_x.predict(X_val)
rmse_x = np.sqrt(mean_squared_error(y_val['target_end_x'], pred_x))

# Train end_y
print("  Training end_y...")
model_y = lgb.LGBMRegressor(**best_params)
model_y.fit(X_tr, y_tr['target_end_y'])
pred_y = model_y.predict(X_val)
rmse_y = np.sqrt(mean_squared_error(y_val['target_end_y'], pred_y))

# Euclidean
euclidean = np.sqrt(
    (y_val['target_end_x'] - pred_x)**2 +
    (y_val['target_end_y'] - pred_y)**2
).mean()

print("\n" + "=" * 80)
print("RESULTS - POLAR FEATURES")
print("=" * 80)
print(f"\nRMSE (end_x): {rmse_x:.4f}")
print(f"RMSE (end_y): {rmse_y:.4f}")
print(f"Euclidean: {euclidean:.4f}")

# Compare with previous best
print("\n" + "=" * 80)
print("COMPARISON")
print("=" * 80)
print(f"\nPrevious (28 features, optimized): 15.8717")
print(f"Current (37 polar features):        {euclidean:.4f}")
print(f"Improvement:                        {15.8717 - euclidean:+.4f}")

# Feature importance
print("\n[2] Top 15 Important Features (end_x):")
importance_x = pd.DataFrame({
    'feature': X_tr.columns,
    'importance': model_x.feature_importances_
}).sort_values('importance', ascending=False).head(15)
print(importance_x.to_string(index=False))

print("\n[3] Top 15 Important Features (end_y):")
importance_y = pd.DataFrame({
    'feature': X_tr.columns,
    'importance': model_y.feature_importances_
}).sort_values('importance', ascending=False).head(15)
print(importance_y.to_string(index=False))
