import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FEATURE ENGINEERING - K EVENTS (WIDE FORMAT)")
print("=" * 80)

# ============================================================================
# Configuration
# ============================================================================
K = 20  # Number of last events to use

# ============================================================================
# Feature Engineering Function
# ============================================================================
def engineer_k_events_features(events, targets=None, K=20):
    """
    K-events wide format feature engineering:
    - Uses last K events from each episode
    - Converts to wide format (each event's attributes as separate columns)
    - Prevents target leakage by masking last event's end coordinates

    Args:
        events: DataFrame with action sequences
        targets: DataFrame with target coordinates (None for test data)
        K: Number of last events to use (default: 20)

    Returns:
        Feature matrix X with shape (n_episodes, K * n_features_per_event)
    """
    print(f"  Input shape: {events.shape}")
    print(f"  Using last K={K} events per episode")

    features = events.copy()

    # ================================================================
    # 1. Event Index and Relative Position
    # ================================================================
    print("  [1/7] Computing event indices...")
    features["event_idx"] = features.groupby("game_episode").cumcount()
    features["n_events"] = features.groupby("game_episode")["event_idx"].transform("max") + 1
    features["ep_idx_norm"] = features["event_idx"] / (features["n_events"] - 1).clip(lower=1)

    # ================================================================
    # 2. Spatial/Temporal Derivatives
    # ================================================================
    print("  [2/7] Computing spatial derivatives...")
    features["dx"] = features["end_x"] - features["start_x"]
    features["dy"] = features["end_y"] - features["start_y"]
    features["dist"] = np.sqrt(features["dx"]**2 + features["dy"]**2)

    # Speed (distance per time)
    features["dt"] = features.groupby("game_episode")["time_seconds"].diff().fillna(0)
    features["speed"] = features["dist"] / (features["dt"] + 1e-6)  # Avoid division by zero
    features["speed"] = features["speed"].replace([np.inf, -np.inf], 0)

    # ================================================================
    # 3. Zones and Lanes
    # ================================================================
    print("  [3/7] Computing zones and lanes...")
    # X-axis zones (7 zones: 0-6)
    features["x_zone"] = (features["start_x"] / (105/7)).astype(int).clip(0, 6)

    # Y-axis lanes (3 lanes: 0, 1, 2)
    features["lane"] = pd.cut(
        features["start_y"],
        bins=[0, 68/3, 2*68/3, 68],
        labels=[0, 1, 2],
        include_lowest=True
    ).astype(int)

    # ================================================================
    # 4. Target Leakage Prevention
    # ================================================================
    print("  [4/7] Masking last event to prevent leakage...")
    features["last_idx"] = features.groupby("game_episode")["event_idx"].transform("max")
    features["is_last"] = (features["event_idx"] == features["last_idx"]).astype(int)

    # Mask last event's end coordinates and derivatives
    mask_last = features["is_last"] == 1
    for col in ["end_x", "end_y", "dx", "dy", "dist", "speed"]:
        features.loc[mask_last, col] = np.nan

    # ================================================================
    # 5. Category Encoding
    # ================================================================
    print("  [5/7] Encoding categorical features...")

    # Handle missing values
    features["type_name"] = features["type_name"].fillna("__NA_TYPE__")
    features["result_name"] = features["result_name"].fillna("__NA_RES__")

    # Label encoding
    le_type = LabelEncoder()
    le_res = LabelEncoder()
    features["type_id"] = le_type.fit_transform(features["type_name"])
    features["res_id"] = le_res.fit_transform(features["result_name"])

    # Team encoding
    if features["team_id"].dtype == "object":
        le_team = LabelEncoder()
        features["team_id_enc"] = le_team.fit_transform(features["team_id"])
    else:
        features["team_id_enc"] = features["team_id"].astype(int)

    # ================================================================
    # 6. Select Last K Events
    # ================================================================
    print("  [6/7] Selecting last K events and padding...")

    # Reverse index (0 = last event, 1 = second to last, ...)
    features["rev_idx"] = features.groupby("game_episode")["event_idx"].transform(lambda s: s.max() - s)

    # Keep only last K events
    lastK = features[features["rev_idx"] < K].copy()

    # Assign position in K-length array (padding from left)
    def assign_pos_in_K(df):
        df = df.sort_values("event_idx")
        L = len(df)
        df = df.copy()
        # Position: 0 to K-1, with padding on the left
        # If L < K, positions will be [K-L, K-L+1, ..., K-1]
        # If L = K, positions will be [0, 1, ..., K-1]
        df["pos_in_K"] = np.arange(K - L, K)
        return df

    lastK = lastK.groupby("game_episode", group_keys=False).apply(assign_pos_in_K)

    print(f"  Last K events shape: {lastK.shape}")
    print(f"  Unique episodes: {lastK['game_episode'].nunique()}")

    # ================================================================
    # 7. Pivot to Wide Format
    # ================================================================
    print("  [7/7] Pivoting to wide format...")

    # Define feature columns
    num_cols = [
        "start_x", "start_y", "end_x", "end_y", "dx", "dy", "dist", "speed",
        "dt", "ep_idx_norm", "x_zone", "lane"
    ]
    cat_cols = ["type_id", "res_id", "team_id_enc", "is_home", "period_id", "is_last"]
    feature_cols = num_cols + cat_cols

    # Prepare data for pivot
    wide = lastK[["game_episode", "pos_in_K"] + feature_cols].copy()

    # Convert categorical columns to int (for pivot compatibility)
    for col in cat_cols:
        if col in wide.columns:
            wide[col] = wide[col].astype(int)

    # Pivot numerical features
    wide_num = wide.pivot_table(
        index="game_episode",
        columns="pos_in_K",
        values=num_cols,
        aggfunc="first"
    )
    wide_num.columns = [f"{c}_{int(pos)}" for (c, pos) in wide_num.columns]

    # Pivot categorical features
    wide_cat = wide.pivot_table(
        index="game_episode",
        columns="pos_in_K",
        values=cat_cols,
        aggfunc="first"
    )
    wide_cat.columns = [f"{c}_{int(pos)}" for (c, pos) in wide_cat.columns]

    # Combine
    X = pd.concat([wide_num, wide_cat], axis=1).reset_index()

    # Convert all feature columns to numeric (LightGBM compatibility)
    feature_cols_only = [c for c in X.columns if c != "game_episode"]
    for col in feature_cols_only:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    # ================================================================
    # 8. Merge Metadata
    # ================================================================
    # Add game_id for potential group-based cross-validation
    episode_game = events[["game_episode", "game_id"]].drop_duplicates()
    X = X.merge(episode_game, on="game_episode", how="left")

    # Add targets if provided (for train data)
    if targets is not None:
        X = X.merge(targets, on="game_episode", how="left")

    print(f"  Output shape: {X.shape}")
    print(f"  Number of features: {len(feature_cols_only)}")

    return X


# ============================================================================
# Load Data
# ============================================================================
print("\n[1] Loading data...")

train_path = Path('open_track1/train.csv')
test_path = Path('open_track1/test.csv')

if not train_path.exists():
    print(f"ERROR: {train_path} not found!")
    print("Please make sure the data files are in the 'open_track1/' directory")
    exit(1)

train_data = pd.read_csv(train_path)
print(f"  Train data: {train_data.shape}")

# Extract targets from train data
# The last action in each episode has the target coordinates
train_targets = train_data.groupby('game_episode').last()[['end_x', 'end_y']].reset_index()
train_targets.columns = ['game_episode', 'target_end_x', 'target_end_y']
print(f"  Train targets: {train_targets.shape}")

# ============================================================================
# Process Train Data
# ============================================================================
print("\n[2] Processing TRAIN data...")
X_train_full = engineer_k_events_features(train_data, train_targets, K=K)

# Separate features from targets
train_episodes = set(train_targets["game_episode"].unique())
all_episodes = set(X_train_full["game_episode"].unique())

# Check if there are test episodes in the data
test_episodes_in_data = all_episodes - train_episodes
if len(test_episodes_in_data) > 0:
    print(f"  Found {len(test_episodes_in_data)} test episodes in train file")
    X_train = X_train_full[X_train_full["game_episode"].isin(train_episodes)].copy()
    X_test_from_train = X_train_full[X_train_full["game_episode"].isin(test_episodes_in_data)].copy()
else:
    X_train = X_train_full.copy()
    X_test_from_train = None

print(f"  Train episodes: {len(X_train)}")

# ============================================================================
# Process Test Data
# ============================================================================
print("\n[3] Processing TEST data...")

if test_path.exists():
    test_index = pd.read_csv(test_path)
    print(f"  Test index: {test_index.shape}")

    # Load individual test episode files
    # Files are in open_track1/test/{game_id}/{game_episode}.csv
    test_dir = Path('open_track1/test')
    test_episodes = []

    for game_episode in test_index['game_episode']:
        game_id = game_episode.split('_')[0]
        episode_file = test_dir / game_id / f"{game_episode}.csv"
        if episode_file.exists():
            episode_data = pd.read_csv(episode_file)
            test_episodes.append(episode_data)
        else:
            print(f"  Warning: {episode_file} not found")

    if len(test_episodes) > 0:
        test_data = pd.concat(test_episodes, ignore_index=True)
        print(f"  Test data: {test_data.shape}")

        X_test = engineer_k_events_features(test_data, targets=None, K=K)
        print(f"  Test episodes: {len(X_test)}")
    else:
        print("  No test episode files found")
        X_test = X_test_from_train
else:
    print("  test.csv not found, using test episodes from train file")
    X_test = X_test_from_train

# ============================================================================
# Save Features
# ============================================================================
print("\n[4] Saving features...")

# Prepare train data for modeling
feature_cols = [c for c in X_train.columns if c not in ['game_episode', 'game_id', 'target_end_x', 'target_end_y']]
target_cols = ['target_end_x', 'target_end_y']

X_train_features = X_train[['game_episode'] + feature_cols]
y_train_targets = X_train[['game_episode'] + target_cols]

# Save
X_train_features.to_csv('X_train_k_events.csv', index=False)
y_train_targets.to_csv('y_train_k_events.csv', index=False)
print(f"  ✓ X_train_k_events.csv: {X_train_features.shape}")
print(f"  ✓ y_train_k_events.csv: {y_train_targets.shape}")

if X_test is not None:
    X_test_features = X_test[['game_episode'] + feature_cols]
    test_features_full = X_test[['game_episode', 'game_id'] + feature_cols]

    X_test_features.to_csv('X_test_k_events.csv', index=False)
    test_features_full.to_csv('test_features_k_events.csv', index=False)
    print(f"  ✓ X_test_k_events.csv: {X_test_features.shape}")
    print(f"  ✓ test_features_k_events.csv: {test_features_full.shape}")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"K (events per episode): {K}")

# Feature column definition (same as in function)
num_cols_summary = [
    "start_x", "start_y", "end_x", "end_y", "dx", "dy", "dist", "speed",
    "dt", "ep_idx_norm", "x_zone", "lane"
]
cat_cols_summary = ["type_id", "res_id", "team_id_enc", "is_home", "period_id"]

print(f"Features per event: {len(num_cols_summary + cat_cols_summary)}")
print(f"Total features: {len(feature_cols)}")
print(f"Expected: {K * len(num_cols_summary + cat_cols_summary)} (K * features_per_event)")
print(f"\nTrain episodes: {len(X_train)}")
if X_test is not None:
    print(f"Test episodes: {len(X_test)}")
print("\nFeature types:")
print(f"  Numerical: {len(num_cols_summary)} per event → {K * len(num_cols_summary)} total")
print(f"  Categorical: {len(cat_cols_summary)} per event → {K * len(cat_cols_summary)} total")
print("\nFiles saved:")
print("  - X_train_k_events.csv")
print("  - y_train_k_events.csv")
if X_test is not None:
    print("  - X_test_k_events.csv")
    print("  - test_features_k_events.csv")
print("=" * 80)
