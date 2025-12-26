import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("Final 33 Features - Save & Test")
print("=" * 80)

# Load data
X_train_full = pd.read_csv('X_train_pressure.csv')
y_train = pd.read_csv('y_train_pressure.csv')
X_test_full = pd.read_csv('X_test_pressure.csv')

# Features to REMOVE (14 bad ones)
remove_features = [
    'pressure_10s_n_total', 'progression_length', 'std_pass_length',
    'progression_angle', 'last_3_mean_y', 'episode_mean_y',
    'last_3_mean_angle', 'pressure_15s_n_defensive', 'last_3_types',
    'last_5_mean_y', 'episode_mean_x', 'mean_pass_angle',
    'last_5_mean_x', 'pressure_15s_n_total'
]

# Keep only good features
good_features = [f for f in X_train_full.columns if f not in remove_features]

print(f"\nOriginal features: {len(X_train_full.columns)}")
print(f"Removed features: {len(remove_features)}")
print(f"Final features: {len(good_features)}")

X_train = X_train_full[good_features]
X_test = X_test_full[good_features]

print(f"\nFinal 33 features:")
for i, feat in enumerate(good_features, 1):
    print(f"  {i:2d}. {feat}")

# Train/Val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

print(f"\nTrain: {X_tr.shape}, Val: {X_val.shape}")

# Load best params
with open('best_params.json', 'r') as f:
    best_params = json.load(f)

print("\n[1] Training with 33 features...")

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
print("VALIDATION RESULTS - 33 FEATURES")
print("=" * 80)
print(f"\nRMSE (end_x): {rmse_x:.4f}")
print(f"RMSE (end_y): {rmse_y:.4f}")
print(f"Euclidean: {euclidean:.4f}")

# Progression
print("\n" + "=" * 80)
print("PROGRESS TIMELINE")
print("=" * 80)
print("\n1. Initial (21 features):              16.39")
print("2. Feature removal:                    16.12")
print("3. Hyperparameter tuning (28 features): 15.87")
print("4. Polar coordinates (37 features):    15.44")
print("5. Time-based pressure (47 features):  15.39")
print(f"6. Final optimization (33 features):   {euclidean:.4f}")
print(f"\nTotal improvement: {16.39 - euclidean:.4f}")
print(f"Distance to target (12.0): {euclidean - 12.0:.4f}")

# Save final features
print("\n[2] Saving final 33 features...")
X_train.to_csv('X_train_final.csv', index=False)
y_train.to_csv('y_train_final.csv', index=False)
X_test.to_csv('X_test_final.csv', index=False)

print("\n✓ Saved:")
print("  - X_train_final.csv")
print("  - y_train_final.csv")
print("  - X_test_final.csv")

# Train final models on full data
print("\n[3] Training final models on full data...")
final_model_x = lgb.LGBMRegressor(**best_params)
final_model_x.fit(X_train, y_train['target_end_x'])
print("✓ end_x trained")

final_model_y = lgb.LGBMRegressor(**best_params)
final_model_y.fit(X_train, y_train['target_end_y'])
print("✓ end_y trained")

# Generate predictions
print("\n[4] Generating test predictions...")
test_pred_x = final_model_x.predict(X_test)
test_pred_y = final_model_y.predict(X_test)

# Load test episode IDs
test_features_full = pd.read_csv('test_features_pressure.csv')
submission = pd.DataFrame({
    'game_episode': test_features_full['game_episode'],
    'end_x': test_pred_x,
    'end_y': test_pred_y
})

# Clip to field boundaries
submission['end_x'] = submission['end_x'].clip(0, 105)
submission['end_y'] = submission['end_y'].clip(0, 68)

submission.to_csv('submission_final.csv', index=False)
print("✓ Saved: submission_final.csv")

print("\n" + "=" * 80)
print("FINAL MODEL COMPLETE")
print("=" * 80)
print(f"\nValidation Performance: {euclidean:.4f}")
print(f"Features: 33 (optimized)")
print(f"Model: LightGBM with tuned hyperparameters")
