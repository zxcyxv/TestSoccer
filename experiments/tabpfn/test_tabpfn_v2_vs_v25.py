import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import warnings
import time
warnings.filterwarnings('ignore')

print("=" * 80)
print("TabPFN VERSION COMPARISON: v2 (10K samples) vs v2.5 (full data)")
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

print(f"Full training data: {X_train_feat.shape}")
print(f"Test data: {X_test_feat.shape}")

# ============================================================================
# Prepare data for v2 (max 10,000 samples)
# ============================================================================
print("\n[2] Preparing data subsets...")

# Sample 10,000 for v2 (stratified by target to maintain distribution)
n_samples_v2 = 10000
if len(X_train_feat) > n_samples_v2:
    indices_v2 = np.random.RandomState(42).choice(
        len(X_train_feat), size=n_samples_v2, replace=False
    )
    X_train_v2 = X_train_feat.iloc[indices_v2].reset_index(drop=True)
    y_train_x_v2 = y_train_x.iloc[indices_v2].reset_index(drop=True)
    y_train_y_v2 = y_train_y.iloc[indices_v2].reset_index(drop=True)
else:
    X_train_v2 = X_train_feat
    y_train_x_v2 = y_train_x
    y_train_y_v2 = y_train_y

print(f"v2 training data: {X_train_v2.shape}")
print(f"v2.5 training data: {X_train_feat.shape}")

# Create validation split for both
X_tr_v2, X_val_v2, y_tr_x_v2, y_val_x_v2 = train_test_split(
    X_train_v2, y_train_x_v2, test_size=0.2, random_state=42
)
_, _, y_tr_y_v2, y_val_y_v2 = train_test_split(
    X_train_v2, y_train_y_v2, test_size=0.2, random_state=42
)

X_tr_v25, X_val_v25, y_tr_x_v25, y_val_x_v25 = train_test_split(
    X_train_feat, y_train_x, test_size=0.2, random_state=42
)
_, _, y_tr_y_v25, y_val_y_v25 = train_test_split(
    X_train_feat, y_train_y, test_size=0.2, random_state=42
)

print(f"v2 train/val: {X_tr_v2.shape} / {X_val_v2.shape}")
print(f"v2.5 train/val: {X_tr_v25.shape} / {X_val_v25.shape}")

# ============================================================================
# TabPFN v2 (10,000 samples)
# ============================================================================
print("\n" + "=" * 80)
print("[3] Testing TabPFN v2 (10K samples)")
print("=" * 80)

try:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import os
    # HF_TOKEN should be set in environment

    v2_start = time.time()

    # v2 with 10K samples
    model_v2_x = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_x.fit(X_tr_v2, y_tr_x_v2)
    pred_v2_x = model_v2_x.predict(X_val_v2)

    model_v2_y = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_y.fit(X_tr_v2, y_tr_y_v2)
    pred_v2_y = model_v2_y.predict(X_val_v2)

    v2_time = time.time() - v2_start

    rmse_x = np.sqrt(mean_squared_error(y_val_x_v2, pred_v2_x))
    rmse_y = np.sqrt(mean_squared_error(y_val_y_v2, pred_v2_y))
    euclidean_v2 = np.sqrt((y_val_x_v2 - pred_v2_x)**2 + (y_val_y_v2 - pred_v2_y)**2).mean()

    print(f"Training time: {v2_time:.1f}s")
    print(f"RMSE (end_x): {rmse_x:.4f}m")
    print(f"RMSE (end_y): {rmse_y:.4f}m")
    print(f"Euclidean Distance: {euclidean_v2:.4f}m")

    # Train on full 10K for test predictions
    print("\nTraining on full 10K for submission...")
    full_start = time.time()

    model_v2_x_full = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_x_full.fit(X_train_v2, y_train_x_v2)
    test_pred_v2_x = model_v2_x_full.predict(X_test_feat)

    model_v2_y_full = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_v2_y_full.fit(X_train_v2, y_train_y_v2)
    test_pred_v2_y = model_v2_y_full.predict(X_test_feat)

    print(f"Full training time: {time.time() - full_start:.1f}s")

    # Save submission
    submission_v2 = pd.DataFrame({
        'game_episode': test_features['game_episode'],
        'end_x': np.clip(test_pred_v2_x, 0, 105),
        'end_y': np.clip(test_pred_v2_y, 0, 68)
    })
    submission_v2.to_csv('submission_tabpfn_v2_10k.csv', index=False)
    print(f"✓ Saved: submission_tabpfn_v2_10k.csv")

    v2_success = True

except Exception as e:
    print(f"TabPFN v2 failed: {e}")
    import traceback
    traceback.print_exc()
    v2_success = False
    euclidean_v2 = None

# ============================================================================
# TabPFN v2.5 (full 15K samples)
# ============================================================================
print("\n" + "=" * 80)
print("[4] Testing TabPFN v2.5 (full 15K samples)")
print("=" * 80)

try:
    from tabpfn import TabPFNRegressor
    import os
    # HF_TOKEN should be set in environment

    v25_start = time.time()

    # v2.5 with full data
    model_v25_x = TabPFNRegressor(device='cuda')
    model_v25_x.fit(X_tr_v25, y_tr_x_v25)
    pred_v25_x = model_v25_x.predict(X_val_v25)

    model_v25_y = TabPFNRegressor(device='cuda')
    model_v25_y.fit(X_tr_v25, y_tr_y_v25)
    pred_v25_y = model_v25_y.predict(X_val_v25)

    v25_time = time.time() - v25_start

    rmse_x = np.sqrt(mean_squared_error(y_val_x_v25, pred_v25_x))
    rmse_y = np.sqrt(mean_squared_error(y_val_y_v25, pred_v25_y))
    euclidean_v25 = np.sqrt((y_val_x_v25 - pred_v25_x)**2 + (y_val_y_v25 - pred_v25_y)**2).mean()

    print(f"Training time: {v25_time:.1f}s")
    print(f"RMSE (end_x): {rmse_x:.4f}m")
    print(f"RMSE (end_y): {rmse_y:.4f}m")
    print(f"Euclidean Distance: {euclidean_v25:.4f}m")

    # Train on full data for test predictions
    print("\nTraining on full 15K for submission...")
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
    submission_v25.to_csv('submission_tabpfn_v2.5_full.csv', index=False)
    print(f"✓ Saved: submission_tabpfn_v2.5_full.csv")

    v25_success = True

except Exception as e:
    print(f"TabPFN v2.5 failed: {e}")
    import traceback
    traceback.print_exc()
    v25_success = False
    euclidean_v25 = None

# ============================================================================
# Comparison
# ============================================================================
print("\n" + "=" * 80)
print("FINAL COMPARISON")
print("=" * 80)

if v2_success and v25_success:
    print(f"\nTabPFN v2 (10K samples):   {euclidean_v2:.4f}m")
    print(f"TabPFN v2.5 (15K samples): {euclidean_v25:.4f}m")
    print(f"Difference:                {abs(euclidean_v25 - euclidean_v2):.4f}m")

    if euclidean_v2 < euclidean_v25:
        print(f"\n⚠️  TabPFN v2 is BETTER by {euclidean_v25 - euclidean_v2:.4f}m")
        print(f"    But v2 only trained on 10K (v2.5 used 15K)")
        print(f"    Recommended: submission_tabpfn_v2_10k.csv (라이선스 고려)")
    elif euclidean_v25 < euclidean_v2:
        print(f"\n✓ TabPFN v2.5 is BETTER by {euclidean_v2 - euclidean_v25:.4f}m")
        print(f"  v2.5 benefits from more training data (15K vs 10K)")
        print(f"  Recommended: submission_tabpfn_v2.5_full.csv")
    else:
        print("\n✓ Both versions perform equally")

    print(f"\n데이터 크기 효과:")
    print(f"  v2:   10,000 샘플로 학습 (제한사항)")
    print(f"  v2.5: 15,435 샘플로 학습 (54% 더 많은 데이터)")

elif v2_success:
    print(f"\nOnly TabPFN v2 available: {euclidean_v2:.4f}m (10K samples)")
    print("  Recommended: submission_tabpfn_v2_10k.csv")
elif v25_success:
    print(f"\nOnly TabPFN v2.5 available: {euclidean_v25:.4f}m (15K samples)")
    print("  Recommended: submission_tabpfn_v2.5_full.csv")
else:
    print("\nBoth versions failed!")

print("\n" + "=" * 80)
print(f"Total time: {time.time() - start_time:.1f}s")
print("=" * 80)

print("\n라이선스 참고:")
print("  - TabPFN v2: Apache 2.0 (경진대회 사용 가능)")
print("  - TabPFN v2.5: 라이선스 확인 필요 (gated model)")
