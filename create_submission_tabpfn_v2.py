import pandas as pd
import numpy as np
import warnings
import time
import sys
warnings.filterwarnings('ignore')

def log(msg):
    """Print with timestamp"""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()

print("=" * 80)
print("TabPFN v2 SUBMISSION GENERATOR")
print("=" * 80)

start_time = time.time()

# ============================================================================
# Load Data
# ============================================================================
log("[1/4] Loading data...")

X_train = pd.read_csv('X_train_k_plus_essential.csv')
y_train = pd.read_csv('y_train_k_plus_essential.csv')
X_test = pd.read_csv('X_test_k_plus_essential.csv')
test_features = pd.read_csv('test_features_k_plus_essential.csv')

y_train_x = y_train['target_end_x'].astype(float)
y_train_y = y_train['target_end_y'].astype(float)

X_train_feat = X_train.drop(columns=['game_episode']).fillna(0)
X_test_feat = X_test.drop(columns=['game_episode']).fillna(0)

log(f"  Train: {X_train_feat.shape}")
log(f"  Test: {X_test_feat.shape}")

# ============================================================================
# Prepare Training Data (TabPFN v2 limit: 10,000 samples)
# ============================================================================
log("[2/4] Preparing training data (v2 limit: 10,000 samples)...")

n_max = 10000
if len(X_train_feat) > n_max:
    log(f"  Sampling {n_max} from {len(X_train_feat)} samples...")
    indices = np.random.RandomState(42).choice(
        len(X_train_feat), size=n_max, replace=False
    )
    X_train_v2 = X_train_feat.iloc[indices].reset_index(drop=True)
    y_train_x_v2 = y_train_x.iloc[indices].reset_index(drop=True)
    y_train_y_v2 = y_train_y.iloc[indices].reset_index(drop=True)
    log(f"  Using {len(X_train_v2)} samples for training")
else:
    X_train_v2 = X_train_feat
    y_train_x_v2 = y_train_x
    y_train_y_v2 = y_train_y
    log(f"  Using all {len(X_train_v2)} samples")

# ============================================================================
# Train TabPFN v2
# ============================================================================
log("[3/4] Training TabPFN v2...")

try:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import os
    # HF_TOKEN should be set in environment

    log("  Training X-coordinate model...")
    t0 = time.time()
    model_x = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_x.fit(X_train_v2, y_train_x_v2)
    log(f"    Training time: {time.time() - t0:.1f}s")

    log("  Training Y-coordinate model...")
    t0 = time.time()
    model_y = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device='cuda'
    )
    model_y.fit(X_train_v2, y_train_y_v2)
    log(f"    Training time: {time.time() - t0:.1f}s")

except Exception as e:
    log(f"  ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# Generate Predictions
# ============================================================================
log("[4/4] Generating predictions...")

t0 = time.time()
pred_x = model_x.predict(X_test_feat)
log(f"  X predictions: {time.time() - t0:.1f}s")

t0 = time.time()
pred_y = model_y.predict(X_test_feat)
log(f"  Y predictions: {time.time() - t0:.1f}s")

# Clip to field boundaries
pred_x = np.clip(pred_x, 0, 105)
pred_y = np.clip(pred_y, 0, 68)

# ============================================================================
# Save Submission
# ============================================================================
log("Saving submission file...")

submission = pd.DataFrame({
    'game_episode': test_features['game_episode'],
    'end_x': pred_x,
    'end_y': pred_y
})

# Verify format
log(f"  Submission shape: {submission.shape}")
log(f"  Columns: {list(submission.columns)}")
log(f"  Sample:\n{submission.head()}")

# Save
submission_file = 'submission_tabpfn_v2.csv'
submission.to_csv(submission_file, index=False)

print("\n" + "=" * 80)
log(f"✓ Saved: {submission_file}")
log(f"Total time: {time.time() - start_time:.1f}s")
print("=" * 80)

print("\n라이선스:")
print("  TabPFN v2: Apache 2.0")
print("  경진대회/상업적 사용 가능")
