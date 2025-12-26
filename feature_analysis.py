import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("Feature Ablation - Polar + Pressure")
print("=" * 80)

# Load data
X_train = pd.read_csv('X_train_pressure.csv')
y_train = pd.read_csv('y_train_pressure.csv')

print(f"\nData: {X_train.shape}")
print(f"Features ({len(X_train.columns)})")

# Train/Val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

def evaluate_features(X_tr, X_val, y_tr, y_val, feature_cols=None):
    """Train and evaluate with given features"""
    import json

    if feature_cols is None:
        feature_cols = X_tr.columns.tolist()

    X_tr_subset = X_tr[feature_cols]
    X_val_subset = X_val[feature_cols]

    # Load best params
    with open('best_params.json', 'r') as f:
        best_params = json.load(f)

    # Train end_x
    model_x = lgb.LGBMRegressor(**best_params)
    model_x.fit(X_tr_subset, y_tr['target_end_x'])
    pred_x = model_x.predict(X_val_subset)
    rmse_x = np.sqrt(mean_squared_error(y_val['target_end_x'], pred_x))

    # Train end_y
    model_y = lgb.LGBMRegressor(**best_params)
    model_y.fit(X_tr_subset, y_tr['target_end_y'])
    pred_y = model_y.predict(X_val_subset)
    rmse_y = np.sqrt(mean_squared_error(y_val['target_end_y'], pred_y))

    # Euclidean
    euclidean = np.sqrt(
        (y_val['target_end_x'] - pred_x)**2 +
        (y_val['target_end_y'] - pred_y)**2
    ).mean()

    return {
        'rmse_x': rmse_x,
        'rmse_y': rmse_y,
        'euclidean': euclidean,
        'model_x': model_x,
        'model_y': model_y
    }

# Baseline
print(f"\n[1] Baseline (All {len(X_tr.columns)} features)")
baseline = evaluate_features(X_tr, X_val, y_tr, y_val)
print(f"  RMSE (end_x): {baseline['rmse_x']:.4f}")
print(f"  RMSE (end_y): {baseline['rmse_y']:.4f}")
print(f"  Euclidean: {baseline['euclidean']:.4f}")

# Feature importance
print("\n[2] Feature Importance (end_x)")
importance_x = pd.DataFrame({
    'feature': X_tr.columns,
    'importance': baseline['model_x'].feature_importances_
}).sort_values('importance', ascending=False)
print(importance_x.to_string(index=False))

print("\n[3] Feature Importance (end_y)")
importance_y = pd.DataFrame({
    'feature': X_tr.columns,
    'importance': baseline['model_y'].feature_importances_
}).sort_values('importance', ascending=False)
print(importance_y.to_string(index=False))

# Ablation: Remove one feature at a time
print("\n" + "=" * 80)
print("[4] Ablation Study - Remove ONE feature at a time")
print("=" * 80)

results = []
all_features = X_tr.columns.tolist()

for feat in all_features:
    remaining = [f for f in all_features if f != feat]
    res = evaluate_features(X_tr, X_val, y_tr, y_val, remaining)
    improvement = baseline['euclidean'] - res['euclidean']
    results.append({
        'removed_feature': feat,
        'euclidean': res['euclidean'],
        'improvement': improvement
    })

results_df = pd.DataFrame(results).sort_values('improvement', ascending=False)
print("\nRemoving which feature IMPROVES performance most:")
print(results_df.head(10).to_string(index=False))

print("\n" + "=" * 80)
print("Bottom 5 (removing these HURTS performance):")
print(results_df.tail(5).to_string(index=False))

# Find the worst features
print("\n" + "=" * 80)
print("[5] Progressive Removal - Remove WORST features")
print("=" * 80)

features_to_remove = results_df[results_df['improvement'] > 0]['removed_feature'].tolist()
print(f"\nFeatures that IMPROVE when removed: {len(features_to_remove)}")
for feat in features_to_remove[:5]:
    print(f"  - {feat}")

if len(features_to_remove) > 0:
    # Remove all bad features
    good_features = [f for f in all_features if f not in features_to_remove]
    print(f"\nTesting with {len(good_features)} features (removed {len(features_to_remove)})...")
    res = evaluate_features(X_tr, X_val, y_tr, y_val, good_features)
    print(f"  RMSE (end_x): {res['rmse_x']:.4f}")
    print(f"  RMSE (end_y): {res['rmse_y']:.4f}")
    print(f"  Euclidean: {res['euclidean']:.4f}")
    print(f"  Improvement: {baseline['euclidean'] - res['euclidean']:+.4f}")

    print(f"\nRemaining {len(good_features)} features:")
    for feat in good_features:
        print(f"  - {feat}")
