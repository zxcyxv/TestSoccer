import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FEATURE ENGINEERING - POLAR + PRESSURE")
print("=" * 80)

def engineer_features_pressure(df, is_train=True):
    """
    Polar + Pressure features:
    - Polar coordinates (length, angle)
    - Pressure indicators based on defensive actions
    """
    print(f"  Input shape: {df.shape}")

    # Sort
    df = df.sort_values(['game_episode', 'action_id']).reset_index(drop=True)

    # Mark last action
    df['is_last_action'] = df.groupby('game_episode').cumcount() == df.groupby('game_episode')['action_id'].transform('size') - 1
    df_for_features = df[~df['is_last_action']].copy()

    print(f"  Actions for features: {len(df_for_features)}")

    # ================================================================
    # CLASSIFY ACTION TYPES
    # ================================================================
    print("  [1/8] Classifying defensive/offensive actions...")

    # Defensive actions
    defensive_actions = [
        'Interception', 'Tackle', 'Recovery', 'Block',
        'Clearance', 'Aerial Clearance', 'Intervention', 'Duel'
    ]

    df_for_features['is_defensive'] = df_for_features['type_name'].isin(defensive_actions).astype(int)

    # ================================================================
    # POLAR COORDINATES
    # ================================================================
    print("  [2/8] Computing polar coordinates...")

    df_for_features['pass_length'] = np.sqrt(
        (df_for_features['end_x'] - df_for_features['start_x'])**2 +
        (df_for_features['end_y'] - df_for_features['start_y'])**2
    )

    df_for_features['pass_angle'] = np.arctan2(
        df_for_features['end_y'] - df_for_features['start_y'],
        df_for_features['end_x'] - df_for_features['start_x']
    )

    # ================================================================
    # EPISODE AGGREGATIONS
    # ================================================================
    print("  [3/8] Episode aggregations...")

    episode_aggs = df_for_features.groupby('game_episode').agg({
        'start_x': 'mean',
        'start_y': 'mean',
        'type_name': lambda x: (x == 'Pass').sum(),
        'is_defensive': 'sum',  # Count defensive actions
    }).reset_index()

    episode_aggs.columns = ['game_episode', 'episode_mean_x', 'episode_mean_y',
                            'n_pass_tmp', 'n_defensive']

    episode_lengths = df_for_features.groupby('game_episode').size()
    episode_aggs['ratio_pass'] = episode_aggs['n_pass_tmp'] / (episode_lengths + 1)
    episode_aggs['ratio_defensive'] = episode_aggs['n_defensive'] / (episode_lengths + 1)
    episode_aggs = episode_aggs.drop(['n_pass_tmp', 'n_defensive'], axis=1)

    # Polar aggregations
    polar_aggs = df_for_features.groupby('game_episode').agg({
        'pass_length': ['mean', 'std'],
        'pass_angle': ['mean', 'std'],
    }).reset_index()
    polar_aggs.columns = ['game_episode', 'mean_pass_length', 'std_pass_length',
                          'mean_pass_angle', 'std_pass_angle']
    episode_aggs = episode_aggs.merge(polar_aggs, on='game_episode', how='left')

    # Success rate
    result_counts = df_for_features.groupby(['game_episode', 'result_name']).size().unstack(fill_value=0)
    if 'Successful' in result_counts.columns:
        n_successful = episode_aggs['game_episode'].map(result_counts['Successful'].to_dict()).fillna(0)
    else:
        n_successful = 0

    episode_aggs['success_rate_excl_last'] = n_successful / (episode_lengths + 1)

    # ================================================================
    # LAST ACTION FEATURES
    # ================================================================
    print("  [4/8] Last action features...")

    last_actions = df[df['is_last_action']].copy()[['game_episode', 'result_name',
                                                      'start_x', 'start_y', 'is_home',
                                                      'end_x', 'end_y']]

    last_actions.columns = ['game_episode', 'last_result', 'last_start_x', 'last_start_y',
                            'last_is_home', 'target_end_x', 'target_end_y']

    # Polar features for last action
    last_actions['dist_to_goal'] = np.sqrt(
        (105 - last_actions['last_start_x'])**2 + (34 - last_actions['last_start_y'])**2
    )
    last_actions['angle_to_goal'] = np.arctan2(
        34 - last_actions['last_start_y'],
        105 - last_actions['last_start_x']
    )

    last_actions['last_zone_x'] = pd.cut(last_actions['last_start_x'],
                                          bins=[0, 35, 70, 105],
                                          labels=['Defensive', 'Middle', 'Attacking'])
    last_actions['last_zone_y'] = pd.cut(last_actions['last_start_y'],
                                          bins=[0, 22.67, 45.33, 68],
                                          labels=['Top', 'Center', 'Bottom'])

    # ================================================================
    # PRESSURE INDICATORS (TIME-BASED)
    # ================================================================
    print("  [5/8] Time-based pressure indicators...")

    # Get last action time for each episode
    last_action_times = df[df['is_last_action']][['game_episode', 'time_seconds']]
    last_action_times.columns = ['game_episode', 'last_time']

    # Merge last action time into df_for_features
    df_for_features = df_for_features.merge(last_action_times, on='game_episode', how='left')

    # Calculate time difference from last action
    df_for_features['time_to_last'] = df_for_features['last_time'] - df_for_features['time_seconds']

    # Time windows: 5, 10, 15 seconds before last action
    for time_window in [5, 10, 15]:
        def calc_pressure(group):
            # Actions within time window before last action
            recent = group[group['time_to_last'] <= time_window]

            if len(recent) == 0:
                return pd.Series({
                    f'pressure_{time_window}s_n_defensive': 0,
                    f'pressure_{time_window}s_n_total': 0,
                    f'pressure_{time_window}s_ratio': 0,
                })

            n_defensive = recent['is_defensive'].sum()
            n_total = len(recent)
            ratio = n_defensive / n_total if n_total > 0 else 0

            return pd.Series({
                f'pressure_{time_window}s_n_defensive': n_defensive,
                f'pressure_{time_window}s_n_total': n_total,
                f'pressure_{time_window}s_ratio': ratio,
            })

        pressure_stats = df_for_features.groupby('game_episode').apply(calc_pressure, include_groups=False).reset_index()
        episode_aggs = episode_aggs.merge(pressure_stats, on='game_episode', how='left')

    # Clean up temporary column
    df_for_features = df_for_features.drop(['last_time', 'time_to_last'], axis=1)

    # ================================================================
    # TEMPORAL POLAR FEATURES
    # ================================================================
    print("  [6/8] Temporal polar features...")

    for n in [2, 3, 5]:
        second_to_last_n = df_for_features.groupby('game_episode').apply(
            lambda x: x.iloc[-(n):] if len(x) >= n else x,
            include_groups=True
        ).reset_index(drop=True)

        if len(second_to_last_n) > 0 and 'game_episode' in second_to_last_n.columns:
            # Spatial stats
            spatial_stats = second_to_last_n.groupby('game_episode').agg({
                'start_x': 'mean',
                'start_y': 'mean',
            }).reset_index()
            spatial_stats.columns = ['game_episode', f'last_{n}_mean_x', f'last_{n}_mean_y']

            # Polar stats
            polar_stats = second_to_last_n.groupby('game_episode').agg({
                'pass_length': 'mean',
                'pass_angle': ['mean', 'std'],
            }).reset_index()
            polar_stats.columns = ['game_episode',
                                   f'last_{n}_mean_length',
                                   f'last_{n}_mean_angle',
                                   f'last_{n}_std_angle']

            spatial_stats = spatial_stats.fillna(0)
            polar_stats = polar_stats.fillna(0)

            episode_aggs = episode_aggs.merge(spatial_stats, on='game_episode', how='left')
            episode_aggs = episode_aggs.merge(polar_stats, on='game_episode', how='left')

    # ================================================================
    # ACTION SEQUENCES
    # ================================================================
    print("  [7/8] Action sequences...")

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
    # SPATIAL PROGRESSION (Polar)
    # ================================================================
    print("  [8/8] Spatial progression...")

    first_actions = df.groupby('game_episode').head(1)[['game_episode', 'start_x', 'start_y']]
    first_actions.columns = ['game_episode', 'first_x', 'first_y']

    second_to_last = df[~df['is_last_action']].groupby('game_episode').tail(1)[['game_episode', 'start_x', 'start_y']]
    second_to_last.columns = ['game_episode', 'second_to_last_x', 'second_to_last_y']

    progression = first_actions.merge(second_to_last, on='game_episode', how='left')

    progression['progression_length'] = np.sqrt(
        (progression['second_to_last_x'] - progression['first_x'])**2 +
        (progression['second_to_last_y'] - progression['first_y'])**2
    )
    progression['progression_angle'] = np.arctan2(
        progression['second_to_last_y'] - progression['first_y'],
        progression['second_to_last_x'] - progression['first_x']
    )

    last_actions = last_actions.merge(
        progression[['game_episode', 'progression_length', 'progression_angle']],
        on='game_episode', how='left'
    )

    # ================================================================
    # MERGE
    # ================================================================
    print("  [9/9] Merging features...")
    features = episode_aggs.merge(last_actions, on='game_episode', how='left')

    print(f"  Output shape: {features.shape}")

    return features


# ============================================================================
# Process Train Data
# ============================================================================
print("\n[1] Processing TRAIN data...")
train = pd.read_csv('open_track1/train.csv')
print(f"Loaded train: {train.shape}")

train_features = engineer_features_pressure(train, is_train=True)
print(f"✓ Train features: {train_features.shape}")

# ============================================================================
# Process Test Data
# ============================================================================
print("\n[2] Processing TEST data...")
test_index = pd.read_csv('open_track1/test.csv')
print(f"Test episodes: {len(test_index)}")

print("  Loading test files...")
test_episodes = []
for idx, row in test_index.iterrows():
    episode_path = row['path'].replace('./', 'open_track1/')
    episode_df = pd.read_csv(episode_path)
    test_episodes.append(episode_df)

    if (idx + 1) % 500 == 0:
        print(f"    Loaded {idx + 1}/{len(test_index)}...")

test_combined = pd.concat(test_episodes, ignore_index=True)
print(f"  Combined test data: {test_combined.shape}")

test_features = engineer_features_pressure(test_combined, is_train=False)
print(f"✓ Test features: {test_features.shape}")

# ============================================================================
# Prepare for modeling
# ============================================================================
print("\n[3] Preparing for modeling...")

cat_cols = ['last_result', 'last_zone_x', 'last_zone_y',
            'last_2_types', 'last_2_results', 'last_3_types', 'last_3_results']
num_cols = [col for col in train_features.columns
            if col not in cat_cols + ['game_episode', 'target_end_x', 'target_end_y']]

print(f"  Categorical features: {len(cat_cols)}")
print(f"  Numerical features: {len(num_cols)}")
print(f"  Total: {len(cat_cols) + len(num_cols)}")

# Encode categorical
from sklearn.preprocessing import LabelEncoder

for col in cat_cols:
    if col in train_features.columns:
        le = LabelEncoder()
        combined = pd.concat([
            train_features[col].astype(str),
            test_features[col].astype(str)
        ])
        le.fit(combined)
        train_features[col] = le.transform(train_features[col].astype(str))
        test_features[col] = le.transform(test_features[col].astype(str))

feature_cols = cat_cols + num_cols

X_train = train_features[feature_cols].copy()
y_train = train_features[['target_end_x', 'target_end_y']].copy()
X_test = test_features[feature_cols].copy()

X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

print(f"\n✓ X_train shape: {X_train.shape}")
print(f"✓ y_train shape: {y_train.shape}")
print(f"✓ X_test shape: {X_test.shape}")

# ============================================================================
# Save
# ============================================================================
print("\n[4] Saving features...")

train_features.to_csv('train_features_pressure.csv', index=False)
test_features.to_csv('test_features_pressure.csv', index=False)
X_train.to_csv('X_train_pressure.csv', index=False)
y_train.to_csv('y_train_pressure.csv', index=False)
X_test.to_csv('X_test_pressure.csv', index=False)

print("\n✓ Saved:")
print("  - X_train_pressure.csv")
print("  - y_train_pressure.csv")
print("  - X_test_pressure.csv")

print("\n" + "=" * 80)
print("POLAR + PRESSURE FEATURES COMPLETE")
print("=" * 80)
print(f"\nTotal features: {len(feature_cols)}")
print("\nNew Pressure Features (TIME-BASED):")
print("  - ratio_defensive: Overall defensive action ratio")
print("  - pressure_5/10/15s_n_defensive: Defensive actions in last 5/10/15 seconds")
print("  - pressure_5/10/15s_n_total: Total actions in last 5/10/15 seconds")
print("  - pressure_5/10/15s_ratio: Defensive ratio in last 5/10/15 seconds")
