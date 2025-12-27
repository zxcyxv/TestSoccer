import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from tabpfn import TabPFNRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
import time
import os
warnings.filterwarnings('ignore')

# HF_TOKEN should be set in environment

print("=" * 80)
print("5-MODEL ENSEMBLE")
print("=" * 80)

# ============================================================================
# Load Data
# ============================================================================
print("\n[1] Loading data...")
start_time = time.time()

X_train = pd.read_csv('X_train_k_plus_essential.csv')
y_train = pd.read_csv('y_train_k_plus_essential.csv')
X_test = pd.read_csv('X_test_k_plus_essential.csv')
test_features = pd.read_csv('test_features_k_plus_essential.csv')

y_train_x = y_train['target_end_x'].astype(float)
y_train_y = y_train['target_end_y'].astype(float)

X_train_feat = X_train.drop(columns=['game_episode']).fillna(0)
X_test_feat = X_test.drop(columns=['game_episode']).fillna(0)

print(f"X_train: {X_train_feat.shape}")
print(f"X_test: {X_test_feat.shape}")

# Train/Val Split for validation
X_tr, X_val, y_tr_x, y_val_x = train_test_split(
    X_train_feat, y_train_x, test_size=0.2, random_state=42
)
_, _, y_tr_y, y_val_y = train_test_split(
    X_train_feat, y_train_y, test_size=0.2, random_state=42
)

print(f"Train: {X_tr.shape}, Val: {X_val.shape}")

# Storage for predictions
val_preds_x = {}
val_preds_y = {}
test_preds_x = {}
test_preds_y = {}

# ============================================================================
# Model 1: LightGBM
# ============================================================================
print("\n" + "=" * 80)
print("[2] Training LightGBM...")
print("=" * 80)
lgb_start = time.time()

params_lgb = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 80,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "num_threads": 1,
    "verbose": -1,
}

# Train on 80% for validation
dtrain_x = lgb.Dataset(X_tr, label=y_tr_x)
model_lgb_x = lgb.train(params_lgb, dtrain_x, num_boost_round=136)

dtrain_y = lgb.Dataset(X_tr, label=y_tr_y)
model_lgb_y = lgb.train(params_lgb, dtrain_y, num_boost_round=104)

val_preds_x['lgb'] = model_lgb_x.predict(X_val)
val_preds_y['lgb'] = model_lgb_y.predict(X_val)

# Retrain on full data for test predictions
dtrain_x_full = lgb.Dataset(X_train_feat, label=y_train_x)
model_lgb_x_full = lgb.train(params_lgb, dtrain_x_full, num_boost_round=136)

dtrain_y_full = lgb.Dataset(X_train_feat, label=y_train_y)
model_lgb_y_full = lgb.train(params_lgb, dtrain_y_full, num_boost_round=104)

test_preds_x['lgb'] = model_lgb_x_full.predict(X_test_feat)
test_preds_y['lgb'] = model_lgb_y_full.predict(X_test_feat)

print(f"Time: {time.time() - lgb_start:.1f}s")

# ============================================================================
# Model 2: XGBoost
# ============================================================================
print("\n" + "=" * 80)
print("[3] Training XGBoost...")
print("=" * 80)
xgb_start = time.time()

params_xgb = {
    'objective': 'reg:squarederror',
    'learning_rate': 0.1,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'tree_method': 'hist',
    'n_jobs': -1,
}

# Train on 80% for validation
dtrain_xgb_x = xgb.DMatrix(X_tr, label=y_tr_x)
model_xgb_x = xgb.train(params_xgb, dtrain_xgb_x, num_boost_round=150)

dtrain_xgb_y = xgb.DMatrix(X_tr, label=y_tr_y)
model_xgb_y = xgb.train(params_xgb, dtrain_xgb_y, num_boost_round=150)

dval_xgb = xgb.DMatrix(X_val)
val_preds_x['xgb'] = model_xgb_x.predict(dval_xgb)
val_preds_y['xgb'] = model_xgb_y.predict(dval_xgb)

# Retrain on full data for test predictions
dtrain_xgb_x_full = xgb.DMatrix(X_train_feat, label=y_train_x)
model_xgb_x_full = xgb.train(params_xgb, dtrain_xgb_x_full, num_boost_round=150)

dtrain_xgb_y_full = xgb.DMatrix(X_train_feat, label=y_train_y)
model_xgb_y_full = xgb.train(params_xgb, dtrain_xgb_y_full, num_boost_round=150)

dtest_xgb = xgb.DMatrix(X_test_feat)
test_preds_x['xgb'] = model_xgb_x_full.predict(dtest_xgb)
test_preds_y['xgb'] = model_xgb_y_full.predict(dtest_xgb)

print(f"Time: {time.time() - xgb_start:.1f}s")

# ============================================================================
# Model 3: TabPFN 2.5
# ============================================================================
print("\n" + "=" * 80)
print("[4] Training TabPFN 2.5...")
print("=" * 80)
tabpfn_start = time.time()

# Train on 80% for validation
model_tabpfn_x = TabPFNRegressor(device='cuda')
model_tabpfn_x.fit(X_tr, y_tr_x)
val_preds_x['tabpfn'] = model_tabpfn_x.predict(X_val)

model_tabpfn_y = TabPFNRegressor(device='cuda')
model_tabpfn_y.fit(X_tr, y_tr_y)
val_preds_y['tabpfn'] = model_tabpfn_y.predict(X_val)

# Retrain on full data for test predictions
model_tabpfn_x_full = TabPFNRegressor(device='cuda')
model_tabpfn_x_full.fit(X_train_feat, y_train_x)
test_preds_x['tabpfn'] = model_tabpfn_x_full.predict(X_test_feat)

model_tabpfn_y_full = TabPFNRegressor(device='cuda')
model_tabpfn_y_full.fit(X_train_feat, y_train_y)
test_preds_y['tabpfn'] = model_tabpfn_y_full.predict(X_test_feat)

print(f"Time: {time.time() - tabpfn_start:.1f}s")

# ============================================================================
# Model 4: Ridge
# ============================================================================
print("\n" + "=" * 80)
print("[5] Training Ridge...")
print("=" * 80)
ridge_start = time.time()

# Train on 80% for validation
model_ridge_x = Ridge(alpha=1.0)
model_ridge_x.fit(X_tr, y_tr_x)
val_preds_x['ridge'] = model_ridge_x.predict(X_val)

model_ridge_y = Ridge(alpha=1.0)
model_ridge_y.fit(X_tr, y_tr_y)
val_preds_y['ridge'] = model_ridge_y.predict(X_val)

# Retrain on full data for test predictions
model_ridge_x_full = Ridge(alpha=1.0)
model_ridge_x_full.fit(X_train_feat, y_train_x)
test_preds_x['ridge'] = model_ridge_x_full.predict(X_test_feat)

model_ridge_y_full = Ridge(alpha=1.0)
model_ridge_y_full.fit(X_train_feat, y_train_y)
test_preds_y['ridge'] = model_ridge_y_full.predict(X_test_feat)

print(f"Time: {time.time() - ridge_start:.1f}s")

# ============================================================================
# Model 5: Linear Regression
# ============================================================================
print("\n" + "=" * 80)
print("[6] Training Linear Regression...")
print("=" * 80)
lr_start = time.time()

# Train on 80% for validation
model_lr_x = LinearRegression()
model_lr_x.fit(X_tr, y_tr_x)
val_preds_x['lr'] = model_lr_x.predict(X_val)

model_lr_y = LinearRegression()
model_lr_y.fit(X_tr, y_tr_y)
val_preds_y['lr'] = model_lr_y.predict(X_val)

# Retrain on full data for test predictions
model_lr_x_full = LinearRegression()
model_lr_x_full.fit(X_train_feat, y_train_x)
test_preds_x['lr'] = model_lr_x_full.predict(X_test_feat)

model_lr_y_full = LinearRegression()
model_lr_y_full.fit(X_train_feat, y_train_y)
test_preds_y['lr'] = model_lr_y_full.predict(X_test_feat)

print(f"Time: {time.time() - lr_start:.1f}s")

# ============================================================================
# Ensemble - Simple Average
# ============================================================================
print("\n" + "=" * 80)
print("[7] Ensemble - Simple Average")
print("=" * 80)

val_ensemble_x = np.mean([val_preds_x[m] for m in val_preds_x], axis=0)
val_ensemble_y = np.mean([val_preds_y[m] for m in val_preds_y], axis=0)

test_ensemble_x = np.mean([test_preds_x[m] for m in test_preds_x], axis=0)
test_ensemble_y = np.mean([test_preds_y[m] for m in test_preds_y], axis=0)

rmse_x = np.sqrt(mean_squared_error(y_val_x, val_ensemble_x))
rmse_y = np.sqrt(mean_squared_error(y_val_y, val_ensemble_y))
euclidean = np.sqrt((y_val_x - val_ensemble_x)**2 + (y_val_y - val_ensemble_y)**2).mean()

print(f"Validation Results:")
print(f"  RMSE (end_x): {rmse_x:.4f}m")
print(f"  RMSE (end_y): {rmse_y:.4f}m")
print(f"  RMSE (mean): {(rmse_x + rmse_y)/2:.4f}m")
print(f"  Euclidean Distance: {euclidean:.4f}m")

# ============================================================================
# Individual Model Performance
# ============================================================================
print("\n" + "=" * 80)
print("Individual Model Performance on Validation Set:")
print("=" * 80)

for name in ['lgb', 'xgb', 'tabpfn', 'ridge', 'lr']:
    eucl = np.sqrt(
        (y_val_x - val_preds_x[name])**2 + (y_val_y - val_preds_y[name])**2
    ).mean()
    print(f"{name:10s}: {eucl:.4f}m")

# ============================================================================
# Save Submission
# ============================================================================
print("\n" + "=" * 80)
print("[8] Saving submission...")
print("=" * 80)

submission = pd.DataFrame({
    'game_episode': test_features['game_episode'],
    'end_x': np.clip(test_ensemble_x, 0, 105),
    'end_y': np.clip(test_ensemble_y, 0, 68)
})

submission.to_csv('submission_ensemble_5models.csv', index=False)
print(f"✓ Saved: submission_ensemble_5models.csv")

print("\n" + "=" * 80)
print(f"Total time: {time.time() - start_time:.1f}s")
print("=" * 80)
