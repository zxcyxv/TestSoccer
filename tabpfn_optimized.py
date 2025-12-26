import pandas as pd
import numpy as np
from tabpfn import TabPFNRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("TabPFN 2.5 - OPTIMIZED (38 FEATURES)")
print("=" * 80)

# Load data
print("\n[1] Loading optimized features (38)...")
X_train = pd.read_csv('X_train_improved.csv')
y_train = pd.read_csv('y_train_improved.csv')
X_test = pd.read_csv('X_test_improved.csv')
test_features = pd.read_csv('test_features_improved.csv')

print(f"X_train: {X_train.shape}")
print(f"y_train: {y_train.shape}")
print(f"X_test: {X_test.shape}")

# Train/Val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)
print(f"\nTrain: {X_tr.shape}, Val: {X_val.shape}")

# Train models
print("\n[2] Training TabPFN 2.5 (OPTIMIZED - 38 features)...")
print("=" * 80)

print("\n[2.1] Training for end_x...")
model_x = TabPFNRegressor(device='cuda')
model_x.fit(X_tr, y_tr['target_end_x'])
print("✓ end_x model trained")

y_val_pred_x = model_x.predict(X_val)
mae_x = mean_absolute_error(y_val['target_end_x'], y_val_pred_x)
rmse_x = np.sqrt(mean_squared_error(y_val['target_end_x'], y_val_pred_x))
print(f"  Val MAE (end_x): {mae_x:.4f}")
print(f"  Val RMSE (end_x): {rmse_x:.4f}")

print("\n[2.2] Training for end_y...")
model_y = TabPFNRegressor(device='cuda')
model_y.fit(X_tr, y_tr['target_end_y'])
print("✓ end_y model trained")

y_val_pred_y = model_y.predict(X_val)
mae_y = mean_absolute_error(y_val['target_end_y'], y_val_pred_y)
rmse_y = np.sqrt(mean_squared_error(y_val['target_end_y'], y_val_pred_y))
print(f"  Val MAE (end_y): {mae_y:.4f}")
print(f"  Val RMSE (end_y): {rmse_y:.4f}")

euclidean = np.sqrt(
    (y_val['target_end_x'] - y_val_pred_x)**2 +
    (y_val['target_end_y'] - y_val_pred_y)**2
).mean()
print(f"\n  Mean Euclidean Distance: {euclidean:.4f}")

print("\n" + "=" * 80)
print("COMPARISON: 57 FEATURES vs 38 FEATURES")
print("=" * 80)

# Previous results (57 features, no leakage)
old_results = {
    'mae_x': 9.3002,
    'mae_y': 9.8599,
    'euclidean': 15.2122
}

print(f"\n57 Features (Previous):")
print(f"  MAE (end_x): {old_results['mae_x']:.4f}")
print(f"  MAE (end_y): {old_results['mae_y']:.4f}")
print(f"  Euclidean: {old_results['euclidean']:.4f}")

print(f"\n38 Features (Optimized):")
print(f"  MAE (end_x): {mae_x:.4f}")
print(f"  MAE (end_y): {mae_y:.4f}")
print(f"  Euclidean: {euclidean:.4f}")

print(f"\nChange:")
print(f"  MAE (end_x): {mae_x - old_results['mae_x']:+.4f} ({(mae_x - old_results['mae_x']) / old_results['mae_x'] * 100:+.2f}%)")
print(f"  MAE (end_y): {mae_y - old_results['mae_y']:+.4f} ({(mae_y - old_results['mae_y']) / old_results['mae_y'] * 100:+.2f}%)")
print(f"  Euclidean: {euclidean - old_results['euclidean']:+.4f} ({(euclidean - old_results['euclidean']) / old_results['euclidean'] * 100:+.2f}%)")

# Final models
print("\n\n[3] Training final models on full data...")
final_model_x = TabPFNRegressor(device='cuda')
final_model_x.fit(X_train, y_train['target_end_x'])
print("✓ Final end_x model trained")

final_model_y = TabPFNRegressor(device='cuda')
final_model_y.fit(X_train, y_train['target_end_y'])
print("✓ Final end_y model trained")

# Predictions
print("\n[4] Generating test predictions...")
test_pred_x = final_model_x.predict(X_test)
test_pred_y = final_model_y.predict(X_test)
print(f"✓ Generated {len(test_pred_x)} predictions")

# Submission
submission = pd.DataFrame({
    'game_episode': test_features['game_episode'],
    'end_x': test_pred_x,
    'end_y': test_pred_y
})

print(f"\nSubmission shape: {submission.shape}")
print("\nSample predictions:")
print(submission.head(10))

# Check bounds
out_of_bounds_x = ((submission['end_x'] < 0) | (submission['end_x'] > 105)).sum()
out_of_bounds_y = ((submission['end_y'] < 0) | (submission['end_y'] > 68)).sum()

print(f"\nOut of bounds:")
print(f"  end_x: {out_of_bounds_x} / {len(submission)}")
print(f"  end_y: {out_of_bounds_y} / {len(submission)}")

if out_of_bounds_x > 0 or out_of_bounds_y > 0:
    submission['end_x'] = submission['end_x'].clip(0, 105)
    submission['end_y'] = submission['end_y'].clip(0, 68)

submission.to_csv('submission_tabpfn_optimized.csv', index=False)
print("\n✓ Saved: submission_tabpfn_optimized.csv")

print("\n" + "=" * 80)
print("TABPFN OPTIMIZED COMPLETE")
print("=" * 80)
print(f"\nFinal Validation Performance (38 features):")
print(f"  MAE (end_x): {mae_x:.4f}")
print(f"  MAE (end_y): {mae_y:.4f}")
print(f"  Euclidean: {euclidean:.4f}")
print(f"\nFeature reduction: 57 → 38 (33% reduction)")
