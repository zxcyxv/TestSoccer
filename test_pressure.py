import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("Testing Polar + Time-Based Pressure Features")
print("=" * 80)

# Load data
X_train = pd.read_csv('X_train_pressure.csv')
y_train = pd.read_csv('y_train_pressure.csv')

print(f"\nData: {X_train.shape}")
print(f"Features: {X_train.columns.tolist()}")

# Train/Val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

print(f"\nTrain: {X_tr.shape}, Val: {X_val.shape}")

# Load best params
with open('best_params.json', 'r') as f:
    best_params = json.load(f)

print("\n[1] Training with BEST hyperparameters...")

# Train end_x
print("  Training end_x...")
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
print("RESULTS - POLAR + PRESSURE")
print("=" * 80)
print(f"\nRMSE (end_x): {rmse_x:.4f}")
print(f"RMSE (end_y): {rmse_y:.4f}")
print(f"Euclidean: {euclidean:.4f}")

# Compare
print("\n" + "=" * 80)
print("COMPARISON")
print("=" * 80)
print(f"\nOriginal (28 features):         15.8717")
print(f"Polar (37 features):            15.4431")
print(f"Polar + Pressure (47 features): {euclidean:.4f}")
print(f"\nImprovement from polar:         {15.4431 - euclidean:+.4f}")
print(f"Total improvement from baseline: {15.8717 - euclidean:+.4f}")

# Pressure feature importance
print("\n[2] Pressure Feature Importance:")
pressure_features = [col for col in X_tr.columns if 'pressure' in col or 'defensive' in col]
importance_x = pd.DataFrame({
    'feature': X_tr.columns,
    'importance': model_x.feature_importances_
})
pressure_imp_x = importance_x[importance_x['feature'].isin(pressure_features)].sort_values('importance', ascending=False)
print("\nFor end_x:")
print(pressure_imp_x.to_string(index=False))

importance_y = pd.DataFrame({
    'feature': X_tr.columns,
    'importance': model_y.feature_importances_
})
pressure_imp_y = importance_y[importance_y['feature'].isin(pressure_features)].sort_values('importance', ascending=False)
print("\nFor end_y:")
print(pressure_imp_y.to_string(index=False))

print("\n[3] Overall Top 15 Features (end_x):")
top15_x = importance_x.sort_values('importance', ascending=False).head(15)
print(top15_x.to_string(index=False))

print("\n[4] Overall Top 15 Features (end_y):")
top15_y = importance_y.sort_values('importance', ascending=False).head(15)
print(top15_y.to_string(index=False))
