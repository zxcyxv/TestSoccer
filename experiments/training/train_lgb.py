import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("LightGBM - 38 Features")
print("=" * 80)

# Load data
print("\n[1] Loading data...")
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
print("\n[2] Training LightGBM...")

print("\n[2.1] Training for end_x...")
model_x = lgb.LGBMRegressor(
    device='cpu',
    n_jobs=-1,
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=63,
    random_state=42,
    verbose=-1
)
model_x.fit(X_tr, y_tr['target_end_x'])

y_val_pred_x = model_x.predict(X_val)
mae_x = mean_absolute_error(y_val['target_end_x'], y_val_pred_x)
print(f"  Val MAE (end_x): {mae_x:.4f}")

print("\n[2.2] Training for end_y...")
model_y = lgb.LGBMRegressor(
    device='cpu',
    n_jobs=-1,
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=63,
    random_state=42,
    verbose=-1
)
model_y.fit(X_tr, y_tr['target_end_y'])

y_val_pred_y = model_y.predict(X_val)
mae_y = mean_absolute_error(y_val['target_end_y'], y_val_pred_y)
print(f"  Val MAE (end_y): {mae_y:.4f}")

euclidean = np.sqrt(
    (y_val['target_end_x'] - y_val_pred_x)**2 +
    (y_val['target_end_y'] - y_val_pred_y)**2
).mean()
print(f"\n  Euclidean: {euclidean:.4f}")

# Final models
print("\n[3] Training final models on full data...")
final_model_x = lgb.LGBMRegressor(
    device='cpu',
    n_jobs=-1,
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=63,
    random_state=42,
    verbose=-1
)
final_model_x.fit(X_train, y_train['target_end_x'])
print("✓ end_x trained")

final_model_y = lgb.LGBMRegressor(
    device='cpu',
    n_jobs=-1,
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=63,
    random_state=42,
    verbose=-1
)
final_model_y.fit(X_train, y_train['target_end_y'])
print("✓ end_y trained")

# Predictions
print("\n[4] Predictions...")
test_pred_x = final_model_x.predict(X_test)
test_pred_y = final_model_y.predict(X_test)

submission = pd.DataFrame({
    'game_episode': test_features['game_episode'],
    'end_x': test_pred_x,
    'end_y': test_pred_y
})

submission['end_x'] = submission['end_x'].clip(0, 105)
submission['end_y'] = submission['end_y'].clip(0, 68)

submission.to_csv('submission_lgb.csv', index=False)
print("✓ Saved: submission_lgb.csv")
print(f"\nValidation Euclidean: {euclidean:.4f}")
