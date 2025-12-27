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
warnings.filterwarnings('ignore')

print("=" * 80)
print("BASELINE MODEL COMPARISON")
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

print(f"X_train: {X_train.shape}")
print(f"y_train: {y_train.shape}")
print(f"Loading time: {time.time() - start_time:.1f}s")

# ============================================================================
# Prepare Features
# ============================================================================
print("\n[2] Preparing features...")

y_train_x = y_train['target_end_x'].astype(float)
y_train_y = y_train['target_end_y'].astype(float)

X_train_feat = X_train.drop(columns=['game_episode']).fillna(0)
X_test_feat = X_test.drop(columns=['game_episode']).fillna(0)

print(f"Features: {X_train_feat.shape[1]}")

# ============================================================================
# Train/Val Split
# ============================================================================
print("\n[3] Creating train/validation split...")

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

# ============================================================================
# Results Storage
# ============================================================================
results = []

def evaluate_model(name, pred_x, pred_y):
    """Calculate metrics for a model"""
    rmse_x = np.sqrt(mean_squared_error(y_val_x, pred_x))
    rmse_y = np.sqrt(mean_squared_error(y_val_y, pred_y))
    rmse_mean = (rmse_x + rmse_y) / 2

    mae_x = mean_absolute_error(y_val_x, pred_x)
    mae_y = mean_absolute_error(y_val_y, pred_y)

    euclidean = np.sqrt(
        (y_val_x - pred_x)**2 + (y_val_y - pred_y)**2
    ).mean()

    return {
        'Model': name,
        'RMSE_x': rmse_x,
        'RMSE_y': rmse_y,
        'RMSE_mean': rmse_mean,
        'MAE_x': mae_x,
        'MAE_y': mae_y,
        'Euclidean': euclidean
    }

# ============================================================================
# Model 1: LightGBM
# ============================================================================
print("\n" + "=" * 80)
print("[4] LightGBM")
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

dtrain_x = lgb.Dataset(X_tr, label=y_tr_x)
dval_x = lgb.Dataset(X_val, label=y_val_x, reference=dtrain_x)

model_lgb_x = lgb.train(
    params_lgb,
    dtrain_x,
    num_boost_round=800,
    valid_sets=[dval_x],
    callbacks=[lgb.early_stopping(50)]
)

dtrain_y = lgb.Dataset(X_tr, label=y_tr_y)
dval_y = lgb.Dataset(X_val, label=y_val_y, reference=dtrain_y)

model_lgb_y = lgb.train(
    params_lgb,
    dtrain_y,
    num_boost_round=800,
    valid_sets=[dval_y],
    callbacks=[lgb.early_stopping(50)]
)

pred_lgb_x = model_lgb_x.predict(X_val, num_iteration=model_lgb_x.best_iteration)
pred_lgb_y = model_lgb_y.predict(X_val, num_iteration=model_lgb_y.best_iteration)

lgb_time = time.time() - lgb_start
results.append(evaluate_model('LightGBM', pred_lgb_x, pred_lgb_y))
print(f"Time: {lgb_time:.1f}s")
print(f"Euclidean: {results[-1]['Euclidean']:.4f}m")

# ============================================================================
# Model 2: XGBoost
# ============================================================================
print("\n" + "=" * 80)
print("[5] XGBoost")
print("=" * 80)
xgb_start = time.time()

params_xgb = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'learning_rate': 0.1,
    'max_depth': 6,
    'min_child_weight': 1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'tree_method': 'hist',
    'n_jobs': -1,
}

dtrain_xgb_x = xgb.DMatrix(X_tr, label=y_tr_x)
dval_xgb_x = xgb.DMatrix(X_val, label=y_val_x)

model_xgb_x = xgb.train(
    params_xgb,
    dtrain_xgb_x,
    num_boost_round=200,
    evals=[(dval_xgb_x, 'val')],
    early_stopping_rounds=20,
    verbose_eval=False
)

dtrain_xgb_y = xgb.DMatrix(X_tr, label=y_tr_y)
dval_xgb_y = xgb.DMatrix(X_val, label=y_val_y)

model_xgb_y = xgb.train(
    params_xgb,
    dtrain_xgb_y,
    num_boost_round=200,
    evals=[(dval_xgb_y, 'val')],
    early_stopping_rounds=20,
    verbose_eval=False
)

pred_xgb_x = model_xgb_x.predict(dval_xgb_x)
pred_xgb_y = model_xgb_y.predict(dval_xgb_y)

xgb_time = time.time() - xgb_start
results.append(evaluate_model('XGBoost', pred_xgb_x, pred_xgb_y))
print(f"Time: {xgb_time:.1f}s")
print(f"Euclidean: {results[-1]['Euclidean']:.4f}m")

# ============================================================================
# Model 3: TabPFN 2.5
# ============================================================================
print("\n" + "=" * 80)
print("[6] TabPFN 2.5")
print("=" * 80)
tabpfn_start = time.time()

try:
    model_tabpfn_x = TabPFNRegressor(device='cuda')
    model_tabpfn_x.fit(X_tr, y_tr_x)

    model_tabpfn_y = TabPFNRegressor(device='cuda')
    model_tabpfn_y.fit(X_tr, y_tr_y)

    pred_tabpfn_x = model_tabpfn_x.predict(X_val)
    pred_tabpfn_y = model_tabpfn_y.predict(X_val)

    tabpfn_time = time.time() - tabpfn_start
    results.append(evaluate_model('TabPFN', pred_tabpfn_x, pred_tabpfn_y))
    print(f"Time: {tabpfn_time:.1f}s")
    print(f"Euclidean: {results[-1]['Euclidean']:.4f}m")
except Exception as e:
    print(f"TabPFN failed: {e}")
    print("Skipping TabPFN...")

# ============================================================================
# Model 4: Ridge Regression
# ============================================================================
print("\n" + "=" * 80)
print("[7] Ridge Regression")
print("=" * 80)
ridge_start = time.time()

model_ridge_x = Ridge(alpha=1.0)
model_ridge_x.fit(X_tr, y_tr_x)

model_ridge_y = Ridge(alpha=1.0)
model_ridge_y.fit(X_tr, y_tr_y)

pred_ridge_x = model_ridge_x.predict(X_val)
pred_ridge_y = model_ridge_y.predict(X_val)

ridge_time = time.time() - ridge_start
results.append(evaluate_model('Ridge', pred_ridge_x, pred_ridge_y))
print(f"Time: {ridge_time:.1f}s")
print(f"Euclidean: {results[-1]['Euclidean']:.4f}m")

# ============================================================================
# Model 5: Linear Regression
# ============================================================================
print("\n" + "=" * 80)
print("[8] Linear Regression")
print("=" * 80)
lr_start = time.time()

model_lr_x = LinearRegression()
model_lr_x.fit(X_tr, y_tr_x)

model_lr_y = LinearRegression()
model_lr_y.fit(X_tr, y_tr_y)

pred_lr_x = model_lr_x.predict(X_val)
pred_lr_y = model_lr_y.predict(X_val)

lr_time = time.time() - lr_start
results.append(evaluate_model('LinearRegression', pred_lr_x, pred_lr_y))
print(f"Time: {lr_time:.1f}s")
print(f"Euclidean: {results[-1]['Euclidean']:.4f}m")

# ============================================================================
# Results Summary
# ============================================================================
print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Euclidean')

print("\nSorted by Euclidean Distance (lower is better):")
print(results_df.to_string(index=False))

print("\n" + "=" * 80)
print("BEST MODEL")
print("=" * 80)
best = results_df.iloc[0]
print(f"Model: {best['Model']}")
print(f"Euclidean Distance: {best['Euclidean']:.4f} meters")
print(f"RMSE (mean): {best['RMSE_mean']:.4f} meters")
print(f"MAE (x): {best['MAE_x']:.4f} meters")
print(f"MAE (y): {best['MAE_y']:.4f} meters")

print("\n" + "=" * 80)
print(f"Total time: {time.time() - start_time:.1f}s")
print("=" * 80)
