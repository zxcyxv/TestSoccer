import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
import time
warnings.filterwarnings('ignore')

print("=" * 80)
print("LightGBM - Combined Features (K-Events + 38 Aggregate)")
print("=" * 80)

# ============================================================================
# Load Data
# ============================================================================
print("\n[1] Loading data...")
start_time = time.time()

X_train = pd.read_csv('X_train_combined.csv')
y_train = pd.read_csv('y_train_combined.csv')
X_test = pd.read_csv('X_test_combined.csv')
test_features = pd.read_csv('test_features_combined.csv')

print(f"X_train: {X_train.shape}")
print(f"y_train: {y_train.shape}")
print(f"X_test: {X_test.shape}")
print(f"Loading time: {time.time() - start_time:.1f}s")

# ============================================================================
# Prepare Features
# ============================================================================
print("\n[2] Preparing features...")
prep_start = time.time()

# Extract target values
y_train_x = y_train['target_end_x'].astype(float)
y_train_y = y_train['target_end_y'].astype(float)

# Remove non-feature columns
drop_cols = ['game_episode']
X_train_feat = X_train.drop(columns=drop_cols).fillna(0)
X_test_feat = X_test.drop(columns=drop_cols).fillna(0)

print(f"Features: {X_train_feat.shape[1]}")
print(f"Preparation time: {time.time() - prep_start:.1f}s")

# ============================================================================
# Train/Val Split
# ============================================================================
print("\n[3] Creating train/validation split...")
split_start = time.time()

X_tr, X_val, y_tr_x, y_val_x = train_test_split(
    X_train_feat, y_train_x,
    test_size=0.2,
    random_state=42
)
_, _, y_tr_y, y_val_y = train_test_split(
    X_train_feat, y_train_y,
    test_size=0.2,
    random_state=42
)
print(f"Train: {X_tr.shape}, Val: {X_val.shape}")
print(f"Split time: {time.time() - split_start:.1f}s")

# ============================================================================
# Model Parameters
# ============================================================================
params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 80,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "num_threads": 1,  # Single thread - MUCH faster
    "verbose": 1,
}

print("\nModel Parameters:")
for key, value in params.items():
    if key != 'verbose':
        print(f"  {key}: {value}")

# ============================================================================
# Train Model for end_x
# ============================================================================
print("\n" + "=" * 80)
print("[4] Training model for end_x...")
print("=" * 80)
train_x_start = time.time()

dtrain_x = lgb.Dataset(X_tr, label=y_tr_x)
dvalid_x = lgb.Dataset(X_val, label=y_val_x, reference=dtrain_x)

model_x = lgb.train(
    params,
    dtrain_x,
    num_boost_round=800,
    valid_sets=[dtrain_x, dvalid_x],
    valid_names=["train", "valid"],
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(100)
    ],
)

val_pred_x = model_x.predict(X_val, num_iteration=model_x.best_iteration)
rmse_x = np.sqrt(mean_squared_error(y_val_x, val_pred_x))
mae_x = mean_absolute_error(y_val_x, val_pred_x)

train_x_time = time.time() - train_x_start
print(f"\n✓ end_x training completed in {train_x_time:.1f}s ({train_x_time/60:.1f} min)")
print(f"  Best iteration: {model_x.best_iteration}")
print(f"  Val RMSE: {rmse_x:.4f}")
print(f"  Val MAE: {mae_x:.4f}")

# ============================================================================
# Train Model for end_y
# ============================================================================
print("\n" + "=" * 80)
print("[5] Training model for end_y...")
print("=" * 80)
train_y_start = time.time()

dtrain_y = lgb.Dataset(X_tr, label=y_tr_y)
dvalid_y = lgb.Dataset(X_val, label=y_val_y, reference=dtrain_y)

model_y = lgb.train(
    params,
    dtrain_y,
    num_boost_round=800,
    valid_sets=[dtrain_y, dvalid_y],
    valid_names=["train", "valid"],
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(100)
    ],
)

val_pred_y = model_y.predict(X_val, num_iteration=model_y.best_iteration)
rmse_y = np.sqrt(mean_squared_error(y_val_y, val_pred_y))
mae_y = mean_absolute_error(y_val_y, val_pred_y)

train_y_time = time.time() - train_y_start
print(f"\n✓ end_y training completed in {train_y_time:.1f}s ({train_y_time/60:.1f} min)")
print(f"  Best iteration: {model_y.best_iteration}")
print(f"  Val RMSE: {rmse_y:.4f}")
print(f"  Val MAE: {mae_y:.4f}")

# ============================================================================
# Validation Metrics
# ============================================================================
rmse_mean = (rmse_x + rmse_y) / 2
euclidean = np.sqrt((y_val_x - val_pred_x)**2 + (y_val_y - val_pred_y)**2).mean()

print(f"\n  RMSE mean: {rmse_mean:.4f}")
print(f"  Euclidean Distance: {euclidean:.4f}")

# ============================================================================
# Feature Importance
# ============================================================================
print("\n[6] Top 20 Important Features:")

importance_x = pd.DataFrame({
    'feature': X_train_feat.columns,
    'importance': model_x.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)

importance_y = pd.DataFrame({
    'feature': X_train_feat.columns,
    'importance': model_y.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)

print("\nFor end_x:")
for i, row in importance_x.head(20).iterrows():
    print(f"  {row['feature']:40s}: {row['importance']:.0f}")

print("\nFor end_y:")
for i, row in importance_y.head(20).iterrows():
    print(f"  {row['feature']:40s}: {row['importance']:.0f}")

# ============================================================================
# Train Final Models on Full Data
# ============================================================================
print("\n" + "=" * 80)
print("[7] Training final models on full data...")
print("=" * 80)
final_start = time.time()

print(f"\nTraining final end_x model ({model_x.best_iteration} rounds)...")
dtrain_x_full = lgb.Dataset(X_train_feat, label=y_train_x)
final_model_x = lgb.train(
    params,
    dtrain_x_full,
    num_boost_round=model_x.best_iteration,
    callbacks=[lgb.log_evaluation(50)],
)
print("✓ end_x trained")

print(f"\nTraining final end_y model ({model_y.best_iteration} rounds)...")
dtrain_y_full = lgb.Dataset(X_train_feat, label=y_train_y)
final_model_y = lgb.train(
    params,
    dtrain_y_full,
    num_boost_round=model_y.best_iteration,
    callbacks=[lgb.log_evaluation(50)],
)
print("✓ end_y trained")

final_time = time.time() - final_start
print(f"\nFinal training completed in {final_time:.1f}s ({final_time/60:.1f} min)")

# ============================================================================
# Predictions
# ============================================================================
print("\n[8] Generating predictions...")
pred_start = time.time()

test_pred_x = final_model_x.predict(X_test_feat, num_iteration=final_model_x.best_iteration)
test_pred_y = final_model_y.predict(X_test_feat, num_iteration=final_model_y.best_iteration)

submission = pd.DataFrame({
    'game_episode': test_features['game_episode'],
    'end_x': test_pred_x,
    'end_y': test_pred_y
})

# Clip to field boundaries
submission['end_x'] = submission['end_x'].clip(0, 105)
submission['end_y'] = submission['end_y'].clip(0, 68)

submission.to_csv('submission_lgb_combined.csv', index=False)
print(f"✓ Saved: submission_lgb_combined.csv ({time.time() - pred_start:.1f}s)")

# ============================================================================
# Summary
# ============================================================================
total_time = time.time() - start_time

print("\n" + "=" * 80)
print("VALIDATION RESULTS - COMBINED FEATURES")
print("=" * 80)
print(f"Total features: {X_train_feat.shape[1]}")
print(f"  - K-events features: 354")
print(f"  - 38 aggregate features: 38")
print(f"\nRMSE (end_x): {rmse_x:.4f} meters")
print(f"RMSE (end_y): {rmse_y:.4f} meters")
print(f"RMSE (mean): {rmse_mean:.4f} meters")
print(f"MAE (end_x): {mae_x:.4f} meters")
print(f"MAE (end_y): {mae_y:.4f} meters")
print(f"Euclidean Distance: {euclidean:.4f} meters")
print("=" * 80)
print(f"\nTotal execution time: {total_time:.1f}s ({total_time/60:.1f} min)")
print("=" * 80)
