import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from itertools import product
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("LightGBM Hyperparameter Search")
print("=" * 80)

# Load data
X_train = pd.read_csv('X_train_38.csv')
y_train = pd.read_csv('y_train_38.csv')

# Remove bad features identified in analysis
bad_features = ['episode_mean_x', 'ratio_recovery', 'last_5_mean_y', 'last_5_std_x',
                'y_progression', 'last_3_results', 'home_action_ratio', 'last_5_std_y',
                'last_zone_y', 'ratio_carry']
good_features = [f for f in X_train.columns if f not in bad_features]

print(f"\nUsing {len(good_features)} features (removed {len(bad_features)} bad features)")

X_train = X_train[good_features]

# Train/Val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

print(f"Train: {X_tr.shape}, Val: {X_val.shape}")

def evaluate_params(params, X_tr, X_val, y_tr, y_val):
    """Evaluate a set of hyperparameters"""
    # Train end_x
    model_x = lgb.LGBMRegressor(**params)
    model_x.fit(X_tr, y_tr['target_end_x'])
    pred_x = model_x.predict(X_val)
    rmse_x = np.sqrt(mean_squared_error(y_val['target_end_x'], pred_x))

    # Train end_y
    model_y = lgb.LGBMRegressor(**params)
    model_y.fit(X_tr, y_tr['target_end_y'])
    pred_y = model_y.predict(X_val)
    rmse_y = np.sqrt(mean_squared_error(y_val['target_end_y'], pred_y))

    # Euclidean
    euclidean = np.sqrt(
        (y_val['target_end_x'] - pred_x)**2 +
        (y_val['target_end_y'] - pred_y)**2
    ).mean()

    return {
        'rmse_x': rmse_x,
        'rmse_y': rmse_y,
        'euclidean': euclidean
    }

# Hyperparameter grid
param_grid = {
    'n_estimators': [300, 500, 1000, 1500],
    'learning_rate': [0.01, 0.03, 0.05, 0.1],
    'max_depth': [5, 7, 10, 15, -1],
    'num_leaves': [31, 63, 127, 255],
    'min_child_samples': [10, 20, 30, 50],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'reg_alpha': [0, 0.1, 0.5, 1.0],
    'reg_lambda': [0, 0.1, 0.5, 1.0],
}

print("\n" + "=" * 80)
print("Grid Search (Sampling)")
print("=" * 80)

# Random sampling from grid (full grid would be too large)
np.random.seed(42)
n_samples = 100

results = []
for i in range(n_samples):
    params = {
        'device': 'cpu',
        'n_jobs': -1,
        'random_state': 42,
        'verbose': -1,
        'n_estimators': np.random.choice(param_grid['n_estimators']),
        'learning_rate': np.random.choice(param_grid['learning_rate']),
        'max_depth': np.random.choice(param_grid['max_depth']),
        'num_leaves': np.random.choice(param_grid['num_leaves']),
        'min_child_samples': np.random.choice(param_grid['min_child_samples']),
        'subsample': np.random.choice(param_grid['subsample']),
        'colsample_bytree': np.random.choice(param_grid['colsample_bytree']),
        'reg_alpha': np.random.choice(param_grid['reg_alpha']),
        'reg_lambda': np.random.choice(param_grid['reg_lambda']),
    }

    res = evaluate_params(params, X_tr, X_val, y_tr, y_val)
    results.append({
        'config': i + 1,
        'euclidean': res['euclidean'],
        'rmse_x': res['rmse_x'],
        'rmse_y': res['rmse_y'],
        **params
    })

    if (i + 1) % 10 == 0:
        print(f"  Tested {i + 1}/{n_samples} configurations...")

results_df = pd.DataFrame(results)

# Show top 10
print("\n" + "=" * 80)
print("Top 10 Configurations")
print("=" * 80)

top10 = results_df.nsmallest(10, 'euclidean')
for idx, row in top10.iterrows():
    print(f"\n[#{row['config']}] Euclidean: {row['euclidean']:.4f}")
    print(f"  RMSE (end_x): {row['rmse_x']:.4f}")
    print(f"  RMSE (end_y): {row['rmse_y']:.4f}")
    print(f"  n_estimators: {row['n_estimators']}")
    print(f"  learning_rate: {row['learning_rate']}")
    print(f"  max_depth: {row['max_depth']}")
    print(f"  num_leaves: {row['num_leaves']}")
    print(f"  min_child_samples: {row['min_child_samples']}")
    print(f"  subsample: {row['subsample']}")
    print(f"  colsample_bytree: {row['colsample_bytree']}")
    print(f"  reg_alpha: {row['reg_alpha']}")
    print(f"  reg_lambda: {row['reg_lambda']}")

# Save results
results_df.to_csv('hyperparameter_results.csv', index=False)
print("\n✓ Saved: hyperparameter_results.csv")

# Best params
best = results_df.loc[results_df['euclidean'].idxmin()]
print("\n" + "=" * 80)
print("BEST CONFIGURATION")
print("=" * 80)
print(f"\nEuclidean: {best['euclidean']:.4f}")
print(f"RMSE (end_x): {best['rmse_x']:.4f}")
print(f"RMSE (end_y): {best['rmse_y']:.4f}")

print("\nBest hyperparameters:")
best_params = {
    'device': 'cpu',
    'n_jobs': -1,
    'random_state': 42,
    'verbose': -1,
    'n_estimators': int(best['n_estimators']),
    'learning_rate': float(best['learning_rate']),
    'max_depth': int(best['max_depth']),
    'num_leaves': int(best['num_leaves']),
    'min_child_samples': int(best['min_child_samples']),
    'subsample': float(best['subsample']),
    'colsample_bytree': float(best['colsample_bytree']),
    'reg_alpha': float(best['reg_alpha']),
    'reg_lambda': float(best['reg_lambda']),
}

print(best_params)

# Save best params
import json
with open('best_params.json', 'w') as f:
    json.dump(best_params, f, indent=2)
print("\n✓ Saved: best_params.json")
