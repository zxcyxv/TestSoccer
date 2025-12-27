import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FEATURE ENGINEERING - COMBINED (38 + K-EVENTS)")
print("=" * 80)

# ============================================================================
# Configuration
# ============================================================================
K = 20  # Number of last events to use for K-events features

# ============================================================================
# 38-Feature Engineering Function
# ============================================================================
def engineer_features_38(df, is_train=True):
    """
    38 features (optimized from 57):
    - Removed: Target Encoding, time features, ID features
    - Kept: Core spatial, temporal, and action features
    """
    print(f"  Input shape: {df.shape}")

    # Sort
    df = df.sort_values(['game_episode', 'action_id']).reset_index(drop=True)

    # Mark last action
    df['is_last_action'] = df.groupby('game_episode').cumcount() == df.groupby('game_episode')['action_id'].transform('size') - 1
    df_for_features = df[~df['is_last_action']].copy()

    print(f"  Actions for features: {len(df_for_features)}")

    # ================================================================
    # EPISODE AGGREGATIONS
    # ================================================================
    print("  [1/6] Episode aggregations...")

    episode_aggs = df_for_features.groupby('game_episode').agg({
        'action_id': 'count',
        'is_home': 'sum',
        'start_x': ['mean', 'std'],
        'start_y': ['mean', 'std'],
        'type_name': lambda x: (x == 'Pass').sum(),
    }).reset_index()

    episode_aggs.columns = ['game_episode', 'episode_length_excl_last',
                            'home_actions_tmp',
                            'episode_mean_x', 'episode_std_x',
                            'episode_mean_y', 'episode_std_y', 'n_pass_tmp']

    # Only keep ratios, not absolute counts
    episode_aggs['home_action_ratio'] = episode_aggs['home_actions_tmp'] / (episode_aggs['episode_length_excl_last'] + 1)
    episode_aggs['ratio_pass'] = episode_aggs['n_pass_tmp'] / (episode_aggs['episode_length_excl_last'] + 1)
    episode_aggs = episode_aggs.drop(['home_actions_tmp', 'n_pass_tmp'], axis=1)

    # ================================================================
    # ACTION TYPE COUNTS
    # ================================================================
    print("  [2/6] Action type distributions...")

    # Keep all action type ratios
    type_counts = df_for_features.groupby(['game_episode', 'type_name']).size().unstack(fill_value=0)
    for action_type in ['Carry', 'Recovery', 'Interception', 'Duel']:
        if action_type in type_counts.columns:
            count_tmp = episode_aggs['game_episode'].map(type_counts[action_type].to_dict()).fillna(0)
            episode_aggs[f'ratio_{action_type.lower()}'] = count_tmp / (episode_aggs['episode_length_excl_last'] + 1)
        else:
            episode_aggs[f'ratio_{action_type.lower()}'] = 0

    # Success rate
    result_counts = df_for_features.groupby(['game_episode', 'result_name']).size().unstack(fill_value=0)
    if 'Successful' in result_counts.columns:
        n_successful_tmp = episode_aggs['game_episode'].map(result_counts['Successful'].to_dict()).fillna(0)
    else:
        n_successful_tmp = 0

    episode_aggs['success_rate_excl_last'] = n_successful_tmp / (episode_aggs['episode_length_excl_last'] + 1)

    # ================================================================
    # LAST ACTION FEATURES
    # ================================================================
    print("  [3/6] Last action features...")

    # Remove last_type (always 'Pass', zero variance)
    last_actions = df[df['is_last_action']].copy()[['game_episode', 'result_name',
                                                      'start_x', 'start_y', 'is_home',
                                                      'end_x', 'end_y']]

    last_actions.columns = ['game_episode', 'last_result', 'last_start_x', 'last_start_y',
                            'last_is_home', 'target_end_x', 'target_end_y']

    # ================================================================
    # Spatial Features
    # ================================================================
    last_actions['dist_to_goal'] = np.sqrt(
        (105 - last_actions['last_start_x'])**2 + (34 - last_actions['last_start_y'])**2
    )
    last_actions['angle_to_goal'] = np.arctan2(
        34 - last_actions['last_start_y'],
        105 - last_actions['last_start_x']
    ) * 180 / np.pi

    last_actions['last_zone_x'] = pd.cut(last_actions['last_start_x'],
                                          bins=[0, 35, 70, 105],
                                          labels=['Defensive', 'Middle', 'Attacking'])
    last_actions['last_zone_y'] = pd.cut(last_actions['last_start_y'],
                                          bins=[0, 22.67, 45.33, 68],
                                          labels=['Top', 'Center', 'Bottom'])

    # ================================================================
    # TEMPORAL FEATURES
    # ================================================================
    print("  [4/6] Temporal features...")

    # Keep last_2, last_3, last_5 mean (no std for 2,3)
    for n in [2, 3, 5]:
        second_to_last_n = df.groupby('game_episode').apply(
            lambda x: x.iloc[-(n+1):-1] if len(x) > n else x.iloc[:-1],
            include_groups=True
        ).reset_index(drop=True)

        if len(second_to_last_n) > 0 and 'game_episode' in second_to_last_n.columns:
            if n == 5:
                # Keep both mean and std for n=5
                second_to_last_n_stats = second_to_last_n.groupby('game_episode').agg({
                    'start_x': ['mean', 'std'],
                    'start_y': ['mean', 'std'],
                }).reset_index()
                second_to_last_n_stats.columns = ['game_episode',
                                                   f'last_{n}_mean_x', f'last_{n}_std_x',
                                                   f'last_{n}_mean_y', f'last_{n}_std_y']
            else:
                # Only keep mean for n=2,3
                second_to_last_n_stats = second_to_last_n.groupby('game_episode').agg({
                    'start_x': 'mean',
                    'start_y': 'mean',
                }).reset_index()
                second_to_last_n_stats.columns = ['game_episode',
                                                   f'last_{n}_mean_x', f'last_{n}_mean_y']

            second_to_last_n_stats = second_to_last_n_stats.fillna(0)
            episode_aggs = episode_aggs.merge(second_to_last_n_stats, on='game_episode', how='left')
        else:
            episode_aggs[f'last_{n}_mean_x'] = 0
            episode_aggs[f'last_{n}_mean_y'] = 0
            if n == 5:
                episode_aggs[f'last_{n}_std_x'] = 0
                episode_aggs[f'last_{n}_std_y'] = 0

    # Action sequences
    for n in [2, 3]:
        second_to_last_n_types = df.groupby('game_episode').apply(
            lambda x: '_'.join(x['type_name'].iloc[-(n+1):-1].tolist()) if len(x) > n else 'NA',
            include_groups=False
        ).reset_index()
        second_to_last_n_types.columns = ['game_episode', f'last_{n}_types']
        episode_aggs = episode_aggs.merge(second_to_last_n_types, on='game_episode', how='left')

        second_to_last_n_results = df.groupby('game_episode').apply(
            lambda x: '_'.join(x['result_name'].fillna('NoResult').iloc[-(n+1):-1].tolist()) if len(x) > n else 'NA',
            include_groups=False
        ).reset_index()
        second_to_last_n_results.columns = ['game_episode', f'last_{n}_results']
        episode_aggs = episode_aggs.merge(second_to_last_n_results, on='game_episode', how='left')

    # ================================================================
    # MOVEMENT FEATURES
    # ================================================================
    print("  [5/6] Movement features...")

    df_for_features['movement_dist'] = np.sqrt(
        (df_for_features['end_x'] - df_for_features['start_x'])**2 +
        (df_for_features['end_y'] - df_for_features['start_y'])**2
    )

    # Keep last_2, last_3, last_5 mean movement (only std for 5)
    for n in [2, 3, 5]:
        second_to_last_n_movement = df_for_features.groupby('game_episode').apply(
            lambda x: x.iloc[-(n):] if len(x) >= n else x,
            include_groups=True
        ).reset_index(drop=True)

        if len(second_to_last_n_movement) > 0 and 'game_episode' in second_to_last_n_movement.columns:
            if n == 5:
                # Keep both mean and std for n=5
                movement_stats = second_to_last_n_movement.groupby('game_episode').agg({
                    'movement_dist': ['mean', 'std']
                }).reset_index()
                movement_stats.columns = ['game_episode',
                                           f'last_{n}_mean_movement', f'last_{n}_std_movement']
            else:
                # Only keep mean for n=2,3
                movement_stats = second_to_last_n_movement.groupby('game_episode').agg({
                    'movement_dist': 'mean'
                }).reset_index()
                movement_stats.columns = ['game_episode', f'last_{n}_mean_movement']

            movement_stats = movement_stats.fillna(0)
            episode_aggs = episode_aggs.merge(movement_stats, on='game_episode', how='left')
        else:
            episode_aggs[f'last_{n}_mean_movement'] = 0
            if n == 5:
                episode_aggs[f'last_{n}_std_movement'] = 0

    # ================================================================
    # SPATIAL PROGRESSION
    # ================================================================
    print("  [6/6] Spatial progression...")

    first_actions = df.groupby('game_episode').head(1)[['game_episode', 'start_x', 'start_y']]
    first_actions.columns = ['game_episode', 'first_x', 'first_y']

    second_to_last = df[~df['is_last_action']].groupby('game_episode').tail(1)[['game_episode', 'start_x', 'start_y']]
    second_to_last.columns = ['game_episode', 'second_to_last_x', 'second_to_last_y']

    progression = first_actions.merge(second_to_last, on='game_episode', how='left')
    progression['x_progression'] = progression['second_to_last_x'] - progression['first_x']
    progression['y_progression'] = progression['second_to_last_y'] - progression['first_y']

    last_actions = last_actions.merge(
        progression[['game_episode', 'x_progression', 'y_progression']],
        on='game_episode', how='left'
    )

    # ================================================================
    # MERGE
    # ================================================================
    print("  [7/7] Merging features...")
    features = episode_aggs.merge(last_actions, on='game_episode', how='left')

    print(f"  Output shape: {features.shape}")

    return features


# ============================================================================
# K-Events Feature Engineering Function
# ============================================================================
def engineer_k_events_features(events, targets=None, K=20):
    """
    K-events wide format feature engineering:
    - Uses last K events from each episode
    - Converts to wide format (each event's attributes as separate columns)
    - Prevents target leakage by masking last event's end coordinates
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

    print(f"  Output shape: {X.shape}")
    print(f"  Number of K-events features: {len(feature_cols_only)}")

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

# Extract targets from train data
train_targets = train_data.groupby('game_episode').last()[['end_x', 'end_y']].reset_index()
train_targets.columns = ['game_episode', 'target_end_x', 'target_end_y']
print(f"  Train targets: {train_targets.shape}")

# ============================================================================
# Process Train Data - 38 Features
# ============================================================================
print("\n[2] Processing TRAIN data - 38 features...")
train_features_38 = engineer_features_38(train_data, is_train=True)
print(f"  Train 38-features: {train_features_38.shape}")

# ============================================================================
# Process Train Data - K-Events Features
# ============================================================================
print("\n[3] Processing TRAIN data - K-events features...")
train_features_k = engineer_k_events_features(train_data, train_targets, K=K)
print(f"  Train K-events features: {train_features_k.shape}")

# ============================================================================
# Combine Train Features
# ============================================================================
print("\n[4] Combining train features...")

# Merge 38 features with K-events features
# Keep targets from 38-features
features_38_cols = [c for c in train_features_38.columns
                    if c not in ['target_end_x', 'target_end_y']]
train_combined = train_features_k.merge(
    train_features_38[features_38_cols],
    on='game_episode',
    how='left'
)

# Add targets from train_targets
train_combined = train_combined.merge(
    train_targets,
    on='game_episode',
    how='left'
)

print(f"  Combined train features: {train_combined.shape}")

# Extract feature columns
k_feature_cols = [c for c in train_features_k.columns
                  if c not in ['game_episode', 'target_end_x', 'target_end_y']]
features_38_only = [c for c in features_38_cols if c != 'game_episode']

print(f"  K-events features: {len(k_feature_cols)}")
print(f"  38 features: {len(features_38_only)}")
print(f"  Total features: {len(k_feature_cols) + len(features_38_only)}")

# ============================================================================
# Process Test Data - 38 Features
# ============================================================================
print("\n[5] Processing TEST data - 38 features...")

if test_path.exists():
    test_index = pd.read_csv(test_path)
    print(f"  Test index: {test_index.shape}")

    # Load individual test episode files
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

        test_features_38 = engineer_features_38(test_data, is_train=False)
        print(f"  Test 38-features: {test_features_38.shape}")

        # ================================================================
        # Process Test Data - K-Events Features
        # ================================================================
        print("\n[6] Processing TEST data - K-events features...")
        test_features_k = engineer_k_events_features(test_data, targets=None, K=K)
        print(f"  Test K-events features: {test_features_k.shape}")

        # ================================================================
        # Combine Test Features
        # ================================================================
        print("\n[7] Combining test features...")
        test_combined = test_features_k.merge(
            test_features_38[features_38_cols],
            on='game_episode',
            how='left'
        )
        print(f"  Combined test features: {test_combined.shape}")
    else:
        print("  No test episode files found")
        test_combined = None
else:
    print("  test.csv not found")
    test_combined = None

# ============================================================================
# Encode Categorical Features from 38-Features
# ============================================================================
print("\n[8] Encoding categorical features...")

cat_cols_38 = ['last_result', 'last_zone_x', 'last_zone_y',
               'last_2_types', 'last_2_results', 'last_3_types', 'last_3_results']

for col in cat_cols_38:
    if col in train_combined.columns:
        le = LabelEncoder()
        if test_combined is not None:
            combined = pd.concat([
                train_combined[col].astype(str),
                test_combined[col].astype(str)
            ])
            le.fit(combined)
            train_combined[col] = le.transform(train_combined[col].astype(str))
            test_combined[col] = le.transform(test_combined[col].astype(str))
        else:
            train_combined[col] = le.fit_transform(train_combined[col].astype(str))

# ============================================================================
# Prepare for Modeling
# ============================================================================
print("\n[9] Preparing for modeling...")

all_feature_cols = k_feature_cols + features_38_only
target_cols = ['target_end_x', 'target_end_y']

X_train_combined = train_combined[['game_episode'] + all_feature_cols].fillna(0)
y_train_combined = train_combined[['game_episode'] + target_cols]

# Convert all feature columns to numeric
for col in all_feature_cols:
    if col in X_train_combined.columns:
        X_train_combined[col] = pd.to_numeric(X_train_combined[col], errors='coerce').fillna(0)

print(f"  X_train_combined: {X_train_combined.shape}")
print(f"  y_train_combined: {y_train_combined.shape}")

if test_combined is not None:
    X_test_combined = test_combined[['game_episode'] + all_feature_cols].fillna(0)
    test_features_full = test_combined[['game_episode'] + all_feature_cols].fillna(0)

    # Convert all feature columns to numeric
    for col in all_feature_cols:
        if col in X_test_combined.columns:
            X_test_combined[col] = pd.to_numeric(X_test_combined[col], errors='coerce').fillna(0)
        if col in test_features_full.columns:
            test_features_full[col] = pd.to_numeric(test_features_full[col], errors='coerce').fillna(0)

    print(f"  X_test_combined: {X_test_combined.shape}")

# ============================================================================
# Save Features
# ============================================================================
print("\n[10] Saving features...")

X_train_combined.to_csv('X_train_combined.csv', index=False)
y_train_combined.to_csv('y_train_combined.csv', index=False)
print(f"  ✓ X_train_combined.csv: {X_train_combined.shape}")
print(f"  ✓ y_train_combined.csv: {y_train_combined.shape}")

if test_combined is not None:
    X_test_combined.to_csv('X_test_combined.csv', index=False)
    test_features_full.to_csv('test_features_combined.csv', index=False)
    print(f"  ✓ X_test_combined.csv: {X_test_combined.shape}")
    print(f"  ✓ test_features_combined.csv: {test_features_full.shape}")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY - COMBINED FEATURES")
print("=" * 80)
print(f"K-events features: {len(k_feature_cols)}")
print(f"38 aggregate features: {len(features_38_only)}")
print(f"Total features: {len(all_feature_cols)}")
print(f"\nTrain episodes: {len(train_combined)}")
if test_combined is not None:
    print(f"Test episodes: {len(test_combined)}")
print("\nFeature breakdown:")
print(f"  - K-events (K={K}): Last {K} events in wide format")
print(f"  - 38 features: Episode aggregates, temporal patterns, spatial progression")
print("\nFiles saved:")
print("  - X_train_combined.csv")
print("  - y_train_combined.csv")
if test_combined is not None:
    print("  - X_test_combined.csv")
    print("  - test_features_combined.csv")
print("=" * 80)
