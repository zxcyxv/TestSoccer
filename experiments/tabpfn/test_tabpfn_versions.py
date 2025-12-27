import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import warnings
import time
warnings.filterwarnings('ignore')

print("=" * 80)
print("TabPFN VERSION COMPARISON: v2 vs v2.5")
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

# Train/Val Split
X_tr, X_val, y_tr_x, y_val_x = train_test_split(
    X_train_feat, y_train_x, test_size=0.2, random_state=42
)
_, _, y_tr_y, y_val_y = train_test_split(
    X_train_feat, y_train_y, test_size=0.2, random_state=42
)

print(f"Train: {X_tr.shape}, Val: {X_val.shape}")
print(f"Loading time: {time.time() - start_time:.1f}s")

# ============================================================================
# TabPFN v2.5 (current)
# ============================================================================
print("\n" + "=" * 80)
print("[2] Testing TabPFN v2.5")
print("=" * 80)

try:
    from tabpfn import TabPFNRegressor
    import os
    # HF_TOKEN should be set in environment

    v25_start = time.time()

    # Train on validation split
    model_v25_x = TabPFNRegressor(device='cuda')
    model_v25_x.fit(X_tr, y_tr_x)
    pred_v25_x = model_v25_x.predict(X_val)

    model_v25_y = TabPFNRegressor(device='cuda')
    model_v25_y.fit(X_tr, y_tr_y)
    pred_v25_y = model_v25_y.predict(X_val)

    v25_time = time.time() - v25_start

    rmse_x = np.sqrt(mean_squared_error(y_val_x, pred_v25_x))
    rmse_y = np.sqrt(mean_squared_error(y_val_y, pred_v25_y))
    euclidean_v25 = np.sqrt((y_val_x - pred_v25_x)**2 + (y_val_y - pred_v25_y)**2).mean()

    print(f"Time: {v25_time:.1f}s")
    print(f"RMSE (end_x): {rmse_x:.4f}m")
    print(f"RMSE (end_y): {rmse_y:.4f}m")
    print(f"Euclidean Distance: {euclidean_v25:.4f}m")

    # Generate full training predictions for submission
    print("\nTraining on full dataset for submission...")
    full_start = time.time()

    model_v25_x_full = TabPFNRegressor(device='cuda')
    model_v25_x_full.fit(X_train_feat, y_train_x)
    test_pred_v25_x = model_v25_x_full.predict(X_test_feat)

    model_v25_y_full = TabPFNRegressor(device='cuda')
    model_v25_y_full.fit(X_train_feat, y_train_y)
    test_pred_v25_y = model_v25_y_full.predict(X_test_feat)

    print(f"Full training time: {time.time() - full_start:.1f}s")

    # Save submission
    submission_v25 = pd.DataFrame({
        'game_episode': test_features['game_episode'],
        'end_x': np.clip(test_pred_v25_x, 0, 105),
        'end_y': np.clip(test_pred_v25_y, 0, 68)
    })
    submission_v25.to_csv('submission_tabpfn_v2.5.csv', index=False)
    print(f"✓ Saved: submission_tabpfn_v2.5.csv")

    v25_success = True

except Exception as e:
    print(f"TabPFN v2.5 failed: {e}")
    v25_success = False
    euclidean_v25 = None

# ============================================================================
# TabPFN v2 (older, potentially different license)
# ============================================================================
print("\n" + "=" * 80)
print("[3] Testing TabPFN v2")
print("=" * 80)

try:
    # Use ModelVersion to explicitly specify v2
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    v2_start = time.time()

    # Create v2 regressor using create_default_for_version
    model_v2_x = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_x.fit(X_tr, y_tr_x)
    pred_v2_x = model_v2_x.predict(X_val)

    model_v2_y = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_y.fit(X_tr, y_tr_y)
    pred_v2_y = model_v2_y.predict(X_val)

    v2_time = time.time() - v2_start

    rmse_x = np.sqrt(mean_squared_error(y_val_x, pred_v2_x))
    rmse_y = np.sqrt(mean_squared_error(y_val_y, pred_v2_y))
    euclidean_v2 = np.sqrt((y_val_x - pred_v2_x)**2 + (y_val_y - pred_v2_y)**2).mean()

    print(f"Time: {v2_time:.1f}s")
    print(f"RMSE (end_x): {rmse_x:.4f}m")
    print(f"RMSE (end_y): {rmse_y:.4f}m")
    print(f"Euclidean Distance: {euclidean_v2:.4f}m")

    # Generate full training predictions for submission
    print("\nTraining on full dataset for submission...")
    full_start = time.time()

    model_v2_x_full = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_x_full.fit(X_train_feat, y_train_x)
    test_pred_v2_x = model_v2_x_full.predict(X_test_feat)

    model_v2_y_full = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_y_full.fit(X_train_feat, y_train_y)
    test_pred_v2_y = model_v2_y_full.predict(X_test_feat)

    print(f"Full training time: {time.time() - full_start:.1f}s")

    # Save submission
    submission_v2 = pd.DataFrame({
        'game_episode': test_features['game_episode'],
        'end_x': np.clip(test_pred_v2_x, 0, 105),
        'end_y': np.clip(test_pred_v2_y, 0, 68)
    })
    submission_v2.to_csv('submission_tabpfn_v2.csv', index=False)
    print(f"✓ Saved: submission_tabpfn_v2.csv")

    v2_success = True

except Exception as e:
    print(f"TabPFN v2 failed: {e}")
    v2_success = False
    euclidean_v2 = None

# ============================================================================
# Comparison
# ============================================================================
print("\n" + "=" * 80)
print("COMPARISON")
print("=" * 80)

if v25_success and v2_success:
    print(f"\nTabPFN v2.5: {euclidean_v25:.4f}m")
    print(f"TabPFN v2:   {euclidean_v2:.4f}m")
    print(f"Difference:  {abs(euclidean_v25 - euclidean_v2):.4f}m")

    if euclidean_v2 < euclidean_v25:
        print(f"\n✓ TabPFN v2 is BETTER by {euclidean_v25 - euclidean_v2:.4f}m")
        print("  Recommended: submission_tabpfn_v2.csv")
    elif euclidean_v25 < euclidean_v2:
        print(f"\n✓ TabPFN v2.5 is BETTER by {euclidean_v2 - euclidean_v25:.4f}m")
        print("  Recommended: submission_tabpfn_v2.5.csv")
    else:
        print("\n✓ Both versions perform equally")
elif v25_success:
    print(f"\nOnly TabPFN v2.5 available: {euclidean_v25:.4f}m")
    print("  Recommended: submission_tabpfn_v2.5.csv")
elif v2_success:
    print(f"\nOnly TabPFN v2 available: {euclidean_v2:.4f}m")
    print("  Recommended: submission_tabpfn_v2.csv")
else:
    print("\nBoth versions failed!")

print("\n" + "=" * 80)
print(f"Total time: {time.time() - start_time:.1f}s")
print("=" * 80)
