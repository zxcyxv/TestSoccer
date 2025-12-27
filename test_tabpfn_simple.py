import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import warnings
import time
import sys
warnings.filterwarnings('ignore')

def log(msg):
    """Print with timestamp"""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()

print("=" * 80)
print("TabPFN v2 vs v2.5 SIMPLE COMPARISON")
print("=" * 80)

# ============================================================================
# Load Data
# ============================================================================
log("[1/6] Loading data...")
start_time = time.time()

X_train = pd.read_csv('X_train_k_plus_essential.csv')
y_train = pd.read_csv('y_train_k_plus_essential.csv')
X_test = pd.read_csv('X_test_k_plus_essential.csv')
test_features = pd.read_csv('test_features_k_plus_essential.csv')

y_train_x = y_train['target_end_x'].astype(float)
y_train_y = y_train['target_end_y'].astype(float)

X_train_feat = X_train.drop(columns=['game_episode']).fillna(0)
X_test_feat = X_test.drop(columns=['game_episode']).fillna(0)

log(f"  Full data: {X_train_feat.shape} train, {X_test_feat.shape} test")
log(f"  Load time: {time.time() - start_time:.1f}s")

# ============================================================================
# Prepare Validation Split (SAME for both versions)
# ============================================================================
log("[2/6] Creating validation split...")
split_start = time.time()

# Use same validation split for fair comparison
X_tr_full, X_val, y_tr_x_full, y_val_x = train_test_split(
    X_train_feat, y_train_x, test_size=0.2, random_state=42
)
_, _, y_tr_y_full, y_val_y = train_test_split(
    X_train_feat, y_train_y, test_size=0.2, random_state=42
)

log(f"  Train: {X_tr_full.shape}, Val: {X_val.shape}")

# Sample 10K from training set for v2
n_v2 = 10000
if len(X_tr_full) > n_v2:
    idx = np.random.RandomState(42).choice(len(X_tr_full), size=n_v2, replace=False)
    X_tr_v2 = X_tr_full.iloc[idx].reset_index(drop=True)
    y_tr_x_v2 = y_tr_x_full.iloc[idx].reset_index(drop=True)
    y_tr_y_v2 = y_tr_y_full.iloc[idx].reset_index(drop=True)
    log(f"  v2 train (sampled): {X_tr_v2.shape}")
else:
    X_tr_v2 = X_tr_full
    y_tr_x_v2 = y_tr_x_full
    y_tr_y_v2 = y_tr_y_full
    log(f"  v2 train (all): {X_tr_v2.shape}")

log(f"  Split time: {time.time() - split_start:.1f}s")

# ============================================================================
# TabPFN v2 (10K samples)
# ============================================================================
log("\n[3/6] Training TabPFN v2 (10K samples)...")

try:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import os
    # HF_TOKEN should be set in environment

    v2_start = time.time()

    log("  Training X-coordinate model...")
    t0 = time.time()
    model_v2_x = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device='cuda')
    model_v2_x.fit(X_tr_v2, y_tr_x_v2)
    log(f"    Fit time: {time.time() - t0:.1f}s")

    log("  Predicting X-coordinate...")
    t0 = time.time()
    pred_v2_x = model_v2_x.predict(X_val)
    log(f"    Predict time: {time.time() - t0:.1f}s")

    log("  Training Y-coordinate model...")
    t0 = time.time()
    model_v2_y = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device='cuda')
    model_v2_y.fit(X_tr_v2, y_tr_y_v2)
    log(f"    Fit time: {time.time() - t0:.1f}s")

    log("  Predicting Y-coordinate...")
    t0 = time.time()
    pred_v2_y = model_v2_y.predict(X_val)
    log(f"    Predict time: {time.time() - t0:.1f}s")

    v2_time = time.time() - v2_start

    rmse_x = np.sqrt(mean_squared_error(y_val_x, pred_v2_x))
    rmse_y = np.sqrt(mean_squared_error(y_val_y, pred_v2_y))
    euclidean_v2 = np.sqrt((y_val_x - pred_v2_x)**2 + (y_val_y - pred_v2_y)**2).mean()

    log(f"  Total v2 time: {v2_time:.1f}s")
    log(f"  RMSE X: {rmse_x:.4f}m, RMSE Y: {rmse_y:.4f}m")
    log(f"  Euclidean: {euclidean_v2:.4f}m")

    v2_success = True

except Exception as e:
    log(f"  ERROR: {e}")
    import traceback
    traceback.print_exc()
    v2_success = False
    euclidean_v2 = None

# ============================================================================
# TabPFN v2.5 (full 12K samples)
# ============================================================================
log("\n[4/6] Training TabPFN v2.5 (full ~12K samples)...")

try:
    from tabpfn import TabPFNRegressor
    import os
    # HF_TOKEN should be set in environment

    v25_start = time.time()

    log("  Training X-coordinate model...")
    t0 = time.time()
    model_v25_x = TabPFNRegressor(device='cuda')
    model_v25_x.fit(X_tr_full, y_tr_x_full)
    log(f"    Fit time: {time.time() - t0:.1f}s")

    log("  Predicting X-coordinate...")
    t0 = time.time()
    pred_v25_x = model_v25_x.predict(X_val)
    log(f"    Predict time: {time.time() - t0:.1f}s")

    log("  Training Y-coordinate model...")
    t0 = time.time()
    model_v25_y = TabPFNRegressor(device='cuda')
    model_v25_y.fit(X_tr_full, y_tr_y_full)
    log(f"    Fit time: {time.time() - t0:.1f}s")

    log("  Predicting Y-coordinate...")
    t0 = time.time()
    pred_v25_y = model_v25_y.predict(X_val)
    log(f"    Predict time: {time.time() - t0:.1f}s")

    v25_time = time.time() - v25_start

    rmse_x = np.sqrt(mean_squared_error(y_val_x, pred_v25_x))
    rmse_y = np.sqrt(mean_squared_error(y_val_y, pred_v25_y))
    euclidean_v25 = np.sqrt((y_val_x - pred_v25_x)**2 + (y_val_y - pred_v25_y)**2).mean()

    log(f"  Total v2.5 time: {v25_time:.1f}s")
    log(f"  RMSE X: {rmse_x:.4f}m, RMSE Y: {rmse_y:.4f}m")
    log(f"  Euclidean: {euclidean_v25:.4f}m")

    v25_success = True

except Exception as e:
    log(f"  ERROR: {e}")
    import traceback
    traceback.print_exc()
    v25_success = False
    euclidean_v25 = None

# ============================================================================
# Test Predictions (only for better version)
# ============================================================================
if v2_success and v25_success:
    log("\n[5/6] Generating test predictions for better version...")

    if euclidean_v2 < euclidean_v25:
        log("  v2 is better, generating v2 test predictions...")
        # Retrain v2 on all available data (still limited to 10K)
        full_v2_data = min(len(X_train_feat), 10000)
        if len(X_train_feat) > full_v2_data:
            idx = np.random.RandomState(42).choice(len(X_train_feat), size=full_v2_data, replace=False)
            X_full_v2 = X_train_feat.iloc[idx]
            y_full_x_v2 = y_train_x.iloc[idx]
            y_full_y_v2 = y_train_y.iloc[idx]
        else:
            X_full_v2 = X_train_feat
            y_full_x_v2 = y_train_x
            y_full_y_v2 = y_train_y

        model_final_x = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device='cuda')
        model_final_x.fit(X_full_v2, y_full_x_v2)
        test_x = model_final_x.predict(X_test_feat)

        model_final_y = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device='cuda')
        model_final_y.fit(X_full_v2, y_full_y_v2)
        test_y = model_final_y.predict(X_test_feat)

        submission_file = 'submission_tabpfn_v2_best.csv'
    else:
        log("  v2.5 is better, generating v2.5 test predictions...")
        model_final_x = TabPFNRegressor(device='cuda')
        model_final_x.fit(X_train_feat, y_train_x)
        test_x = model_final_x.predict(X_test_feat)

        model_final_y = TabPFNRegressor(device='cuda')
        model_final_y.fit(X_train_feat, y_train_y)
        test_y = model_final_y.predict(X_test_feat)

        submission_file = 'submission_tabpfn_v2.5_best.csv'

    submission = pd.DataFrame({
        'game_episode': test_features['game_episode'],
        'end_x': np.clip(test_x, 0, 105),
        'end_y': np.clip(test_y, 0, 68)
    })
    submission.to_csv(submission_file, index=False)
    log(f"  ✓ Saved: {submission_file}")

# ============================================================================
# Final Comparison
# ============================================================================
log("\n[6/6] FINAL RESULTS")
print("=" * 80)

if v2_success and v25_success:
    print(f"\n데이터:")
    print(f"  v2:   {len(X_tr_v2):,} 샘플로 학습")
    print(f"  v2.5: {len(X_tr_full):,} 샘플로 학습 ({100*(len(X_tr_full)-len(X_tr_v2))/len(X_tr_v2):.0f}% 더 많음)")

    print(f"\n검증 성능 (같은 validation set):")
    print(f"  TabPFN v2:   {euclidean_v2:.4f}m")
    print(f"  TabPFN v2.5: {euclidean_v25:.4f}m")
    print(f"  차이:        {abs(euclidean_v25 - euclidean_v2):.4f}m")

    if euclidean_v2 < euclidean_v25:
        print(f"\n⚠️  v2가 {euclidean_v25 - euclidean_v2:.4f}m 더 좋음!")
        print(f"    BUT: v2는 적은 데이터(10K)로 학습")
        print(f"    권장: submission_tabpfn_v2_best.csv (라이선스 안전)")
    else:
        print(f"\n✓ v2.5가 {euclidean_v2 - euclidean_v25:.4f}m 더 좋음")
        print(f"    v2.5는 더 많은 데이터({len(X_tr_full)}개)로 학습")
        print(f"    권장: submission_tabpfn_v2.5_best.csv")

elif v2_success:
    print(f"\nTabPFN v2만 성공: {euclidean_v2:.4f}m")
elif v25_success:
    print(f"\nTabPFN v2.5만 성공: {euclidean_v25:.4f}m")
else:
    print("\n둘 다 실패!")

print("\n" + "=" * 80)
log(f"총 소요 시간: {time.time() - start_time:.1f}s")
print("=" * 80)

print("\n라이선스 참고:")
print("  TabPFN v2:   Apache 2.0 (상업/경진대회 사용 자유)")
print("  TabPFN v2.5: Gated model (라이선스 확인 필요)")
