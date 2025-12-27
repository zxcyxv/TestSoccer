import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import time

print("=" * 80)
print("XGBoost - K Events Features")
print("=" * 80)

# Load Data
print("\n[1] Loading data...")
start_time = time.time()

X_train = pd.read_csv('X_train_k_events.csv')
y_train = pd.read_csv('y_train_k_events.csv')
X_test = pd.read_csv('X_test_k_events.csv')
test_features = pd.read_csv('test_features_k_events.csv')

print(f"X_train: {X_train.shape}")
print(f"Loading time: {time.time() - start_time:.1f}s")

# Prepare Features
print("\n[2] Preparing features...")
X_feat = X_train.drop('game_episode', axis=1).fillna(0)
X_test_feat = X_test.drop('game_episode', axis=1).fillna(0)

y_x = y_train['target_end_x'].astype(float)
y_y = y_train['target_end_y'].astype(float)

# Train/Val Split
print("\n[3] Creating train/validation split...")
X_tr, X_val, y_tr_x, y_val_x, y_tr_y, y_val_y = train_test_split(
    X_feat, y_x, y_y,
    test_size=0.2,
    random_state=42
)
print(f"Train: {X_tr.shape}, Val: {X_val.shape}")

# XGBoost Parameters
params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'learning_rate': 0.1,
    'max_depth': 6,
    'min_child_weight': 1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'tree_method': 'hist',  # Fast CPU method
    'n_jobs': -1,
}

print("\nModel Parameters:")
for key, value in params.items():
    print(f"  {key}: {value}")

# Train end_x
print("\n" + "=" * 80)
print("[4] Training model for end_x...")
print("=" * 80)
train_x_start = time.time()

dtrain_x = xgb.DMatrix(X_tr, label=y_tr_x)
dval_x = xgb.DMatrix(X_val, label=y_val_x)

model_x = xgb.train(
    params,
    dtrain_x,
    num_boost_round=200,
    evals=[(dtrain_x, 'train'), (dval_x, 'val')],
    early_stopping_rounds=20,
    verbose_eval=10
)

val_pred_x = model_x.predict(dval_x)
rmse_x = np.sqrt(mean_squared_error(y_val_x, val_pred_x))
mae_x = mean_absolute_error(y_val_x, val_pred_x)

print(f"\n✓ end_x completed in {time.time() - train_x_start:.1f}s")
print(f"  Best iteration: {model_x.best_iteration}")
print(f"  Val RMSE: {rmse_x:.4f}")
print(f"  Val MAE: {mae_x:.4f}")

# Train end_y
print("\n" + "=" * 80)
print("[5] Training model for end_y...")
print("=" * 80)
train_y_start = time.time()

dtrain_y = xgb.DMatrix(X_tr, label=y_tr_y)
dval_y = xgb.DMatrix(X_val, label=y_val_y)

model_y = xgb.train(
    params,
    dtrain_y,
    num_boost_round=200,
    evals=[(dtrain_y, 'train'), (dval_y, 'val')],
    early_stopping_rounds=20,
    verbose_eval=10
)

val_pred_y = model_y.predict(dval_y)
rmse_y = np.sqrt(mean_squared_error(y_val_y, val_pred_y))
mae_y = mean_absolute_error(y_val_y, val_pred_y)

print(f"\n✓ end_y completed in {time.time() - train_y_start:.1f}s")
print(f"  Best iteration: {model_y.best_iteration}")
print(f"  Val RMSE: {rmse_y:.4f}")
print(f"  Val MAE: {mae_y:.4f}")

# Validation Metrics
rmse_mean = (rmse_x + rmse_y) / 2
euclidean = np.sqrt((y_val_x - val_pred_x)**2 + (y_val_y - val_pred_y)**2).mean()

print(f"\n  RMSE mean: {rmse_mean:.4f}")
print(f"  Euclidean Distance: {euclidean:.4f}")

# Train Final Models
print("\n[6] Training final models on full data...")
final_start = time.time()

dtrain_x_full = xgb.DMatrix(X_feat, label=y_x)
final_model_x = xgb.train(params, dtrain_x_full, num_boost_round=model_x.best_iteration)

dtrain_y_full = xgb.DMatrix(X_feat, label=y_y)
final_model_y = xgb.train(params, dtrain_y_full, num_boost_round=model_y.best_iteration)

print(f"Final training: {time.time() - final_start:.1f}s")

# Predictions
print("\n[7] Generating predictions...")
dtest = xgb.DMatrix(X_test_feat)
test_pred_x = final_model_x.predict(dtest)
test_pred_y = final_model_y.predict(dtest)

submission = pd.DataFrame({
    'game_episode': test_features['game_episode'],
    'end_x': np.clip(test_pred_x, 0, 105),
    'end_y': np.clip(test_pred_y, 0, 68)
})

submission.to_csv('submission_xgb_k_events.csv', index=False)
print("✓ Saved: submission_xgb_k_events.csv")

# Summary
print("\n" + "=" * 80)
print("VALIDATION RESULTS")
print("=" * 80)
print(f"RMSE (end_x): {rmse_x:.4f} meters")
print(f"RMSE (end_y): {rmse_y:.4f} meters")
print(f"RMSE (mean): {rmse_mean:.4f} meters")
print(f"MAE (end_x): {mae_x:.4f} meters")
print(f"MAE (end_y): {mae_y:.4f} meters")
print(f"Euclidean Distance: {euclidean:.4f} meters")
print(f"\nTotal time: {time.time() - start_time:.1f}s ({(time.time() - start_time)/60:.1f} min)")
print("=" * 80)
