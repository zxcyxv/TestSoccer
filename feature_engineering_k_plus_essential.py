import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FEATURE ENGINEERING - K-EVENTS + ESSENTIAL SPATIAL FEATURES")
print("=" * 80)

# ============================================================================
# Configuration
# ============================================================================
K = 20

# ============================================================================
# K-Events Feature Engineering Function
# ============================================================================
def engineer_k_events_features(events, targets=None, K=20):
    """K-events wide format feature engineering"""
    print(f"  Input shape: {events.shape}")
    print(f"  Using last K={K} events per episode")

    features = events.copy()

    print("  [1/8] Computing event indices...")
    features["event_idx"] = features.groupby("game_episode").cumcount()
    features["n_events"] = features.groupby("game_episode")["event_idx"].transform("max") + 1
    features["ep_idx_norm"] = features["event_idx"] / (features["n_events"] - 1).clip(lower=1)

    print("  [2/8] Computing spatial derivatives...")
    features["dx"] = features["end_x"] - features["start_x"]
    features["dy"] = features["end_y"] - features["start_y"]
    features["dist"] = np.sqrt(features["dx"]**2 + features["dy"]**2)

    features["dt"] = features.groupby("game_episode")["time_seconds"].diff().fillna(0)
    features["speed"] = features["dist"] / (features["dt"] + 1e-6)
    features["speed"] = features["speed"].replace([np.inf, -np.inf], 0)

    print("  [3/8] Computing zones and lanes...")
    features["x_zone"] = (features["start_x"] / (105/7)).astype(int).clip(0, 6)
    features["lane"] = pd.cut(
        features["start_y"],
        bins=[0, 68/3, 2*68/3, 68],
        labels=[0, 1, 2],
        include_lowest=True
    ).astype(int)

    print("  [4/8] Masking last event to prevent leakage...")
    features["last_idx"] = features.groupby("game_episode")["event_idx"].transform("max")
    features["is_last"] = (features["event_idx"] == features["last_idx"]).astype(int)

    mask_last = features["is_last"] == 1
    for col in ["end_x", "end_y", "dx", "dy", "dist", "speed"]:
        features.loc[mask_last, col] = np.nan

    print("  [5/8] Encoding categorical features...")
    features["type_name"] = features["type_name"].fillna("__NA_TYPE__")
    features["result_name"] = features["result_name"].fillna("__NA_RES__")

    le_type = LabelEncoder()
    le_res = LabelEncoder()
    features["type_id"] = le_type.fit_transform(features["type_name"])
    features["res_id"] = le_res.fit_transform(features["result_name"])

    if features["team_id"].dtype == "object":
        le_team = LabelEncoder()
        features["team_id_enc"] = le_team.fit_transform(features["team_id"])
    else:
        features["team_id_enc"] = features["team_id"].astype(int)

    print("  [6/8] Selecting last K events and padding...")
    features["rev_idx"] = features.groupby("game_episode")["event_idx"].transform(
        lambda s: s.max() - s
    )

    lastK = features[features["rev_idx"] < K].copy()

    def assign_pos_in_K(df):
        df = df.sort_values("event_idx")
        L = len(df)
        df = df.copy()
        df["pos_in_K"] = np.arange(K - L, K)
        return df

    lastK = lastK.groupby("game_episode", group_keys=False).apply(assign_pos_in_K)

    print(f"  Last K events shape: {lastK.shape}")
    print(f"  Unique episodes: {lastK['game_episode'].nunique()}")

    print("  [7/8] Computing goal-relative features...")
    # Distance and angle to goal for each event
    lastK["dist_to_goal"] = np.sqrt(
        (105 - lastK["start_x"])**2 + (34 - lastK["start_y"])**2
    )
    lastK["angle_to_goal"] = np.arctan2(
        34 - lastK["start_y"],
        105 - lastK["start_x"]
    ) * 180 / np.pi

    print("  [8/8] Pivoting to wide format...")
    num_cols = [
        "start_x", "start_y", "end_x", "end_y", "dx", "dy", "dist", "speed",
        "dt", "ep_idx_norm", "x_zone", "lane", "dist_to_goal", "angle_to_goal"
    ]
    cat_cols = ["type_id", "res_id", "team_id_enc", "is_home", "period_id", "is_last"]
    feature_cols = num_cols + cat_cols

    wide = lastK[["game_episode", "pos_in_K"] + feature_cols].copy()

    for col in cat_cols:
        if col in wide.columns:
            wide[col] = wide[col].astype(int)

    wide_num = wide.pivot_table(
        index="game_episode",
        columns="pos_in_K",
        values=num_cols,
        aggfunc="first"
    )
    wide_num.columns = [f"{c}_{int(pos)}" for (c, pos) in wide_num.columns]

    wide_cat = wide.pivot_table(
        index="game_episode",
        columns="pos_in_K",
        values=cat_cols,
        aggfunc="first"
    )
    wide_cat.columns = [f"{c}_{int(pos)}" for (c, pos) in wide_cat.columns]

    X = pd.concat([wide_num, wide_cat], axis=1).reset_index()

    feature_cols_only = [c for c in X.columns if c != "game_episode"]
    for col in feature_cols_only:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    # Add last action result (always the most recent action)
    last_actions = events.groupby('game_episode').last()[['result_name']].reset_index()
    last_actions['last_result'] = last_actions['result_name'].fillna('Unknown')

    le_last_result = LabelEncoder()
    last_actions['last_result_encoded'] = le_last_result.fit_transform(
        last_actions['last_result']
    )

    X = X.merge(
        last_actions[['game_episode', 'last_result_encoded']],
        on='game_episode',
        how='left'
    )
    X['last_result_encoded'] = X['last_result_encoded'].fillna(0).astype(int)

    print(f"  Output shape: {X.shape}")
    print(f"  Number of features: {len(feature_cols_only) + 1}")
    print(f"    Including dist_to_goal and angle_to_goal for each of {K} events")
    print(f"    Including last_result_encoded (success/failure of last pass)")

    return X


# ============================================================================
# Load Data
# ============================================================================
print("\n[1] Loading data...")

train_path = Path('open_track1/train.csv')
test_path = Path('open_track1/test.csv')

if not train_path.exists():
    print(f"ERROR: {train_path} not found!")
    exit(1)

train_data = pd.read_csv(train_path)
print(f"  Train data: {train_data.shape}")

train_targets = train_data.groupby('game_episode').last()[['end_x', 'end_y']].reset_index()
train_targets.columns = ['game_episode', 'target_end_x', 'target_end_y']
print(f"  Train targets: {train_targets.shape}")

# ============================================================================
# Process Train Data
# ============================================================================
print("\n[2] Processing TRAIN data...")
train_features = engineer_k_events_features(train_data, train_targets, K=K)

# Add targets
train_features = train_features.merge(
    train_targets,
    on='game_episode',
    how='left'
)

print(f"  Train features with targets: {train_features.shape}")

feature_cols = [
    c for c in train_features.columns
    if c not in ['game_episode', 'target_end_x', 'target_end_y']
]

print(f"  Total features: {len(feature_cols)}")

# ============================================================================
# Process Test Data
# ============================================================================
print("\n[3] Processing TEST data...")

if test_path.exists():
    test_index = pd.read_csv(test_path)
    print(f"  Test index: {test_index.shape}")

    test_dir = Path('open_track1/test')
    test_episodes = []

    for game_episode in test_index['game_episode']:
        game_id = game_episode.split('_')[0]
        episode_file = test_dir / game_id / f"{game_episode}.csv"

        if episode_file.exists():
            episode_data = pd.read_csv(episode_file)
            test_episodes.append(episode_data)

    if len(test_episodes) > 0:
        test_data = pd.concat(test_episodes, ignore_index=True)
        print(f"  Test data: {test_data.shape}")

        test_features = engineer_k_events_features(test_data, targets=None, K=K)
        print(f"  Test features: {test_features.shape}")
    else:
        print("  No test episode files found")
        test_features = None
else:
    print("  test.csv not found")
    test_features = None

# ============================================================================
# Prepare for Modeling
# ============================================================================
print("\n[4] Preparing for modeling...")

target_cols = ['target_end_x', 'target_end_y']

X_train = train_features[['game_episode'] + feature_cols].fillna(0)
y_train = train_features[['game_episode'] + target_cols]

print(f"  X_train: {X_train.shape}")
print(f"  y_train: {y_train.shape}")

if test_features is not None:
    X_test = test_features[['game_episode'] + feature_cols].fillna(0)
    print(f"  X_test: {X_test.shape}")

# ============================================================================
# Save Features
# ============================================================================
print("\n[5] Saving features...")

X_train.to_csv('X_train_k_plus_essential.csv', index=False)
y_train.to_csv('y_train_k_plus_essential.csv', index=False)
print(f"  ✓ X_train_k_plus_essential.csv: {X_train.shape}")
print(f"  ✓ y_train_k_plus_essential.csv: {y_train.shape}")

if test_features is not None:
    X_test.to_csv('X_test_k_plus_essential.csv', index=False)
    X_test.to_csv('test_features_k_plus_essential.csv', index=False)
    print(f"  ✓ X_test_k_plus_essential.csv: {X_test.shape}")
    print(f"  ✓ test_features_k_plus_essential.csv")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY - K-EVENTS WITH GOAL-RELATIVE FEATURES")
print("=" * 80)
print(f"K (events per episode): {K}")
print(f"Total features: {len(feature_cols)}")
print(f"\nEnhanced features (computed for each of {K} events):")
print(f"  - dist_to_goal: Distance to goal center (105, 34)")
print(f"  - angle_to_goal: Angle to goal center")
print(f"  - Plus all original K-events features:")
print(f"    start_x, start_y, end_x, end_y, dx, dy, dist, speed,")
print(f"    dt, ep_idx_norm, x_zone, lane,")
print(f"    type_id, res_id, team_id_enc, is_home, period_id, is_last")
print(f"\nTrain episodes: {len(train_features)}")
if test_features is not None:
    print(f"Test episodes: {len(test_features)}")
print("\nFiles saved:")
print("  - X_train_k_plus_essential.csv")
print("  - y_train_k_plus_essential.csv")
if test_features is not None:
    print("  - X_test_k_plus_essential.csv")
    print("  - test_features_k_plus_essential.csv")
print("=" * 80)
