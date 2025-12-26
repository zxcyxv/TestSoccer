import pandas as pd

print("Removing problematic ID features...")

X_train = pd.read_csv('X_train_no_leakage.csv')
y_train = pd.read_csv('y_train_no_leakage.csv')
X_test = pd.read_csv('X_test_no_leakage.csv')
test_features = pd.read_csv('test_features_no_leakage.csv')

# 제거할 피처들
remove_cols = [
    'last_team_id',
    'last_player_id', 
    'last_time'
]

# 실제 존재하는 컬럼만 제거
remove_cols_exist = [col for col in remove_cols if col in X_train.columns]

print(f"Removing {len(remove_cols_exist)} columns: {remove_cols_exist}")

X_train_clean = X_train.drop(columns=remove_cols_exist)
X_test_clean = X_test.drop(columns=remove_cols_exist)

print(f"\nOld shape: {X_train.shape}")
print(f"New shape: {X_train_clean.shape}")
print(f"Removed: {X_train.shape[1] - X_train_clean.shape[1]} features")

# Save
X_train_clean.to_csv('X_train_clean.csv', index=False)
X_test_clean.to_csv('X_test_clean.csv', index=False)
y_train.to_csv('y_train_clean.csv', index=False)

print("\nSaved clean features")
