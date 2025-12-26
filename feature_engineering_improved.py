import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FEATURE ENGINEERING - FINAL (57 FEATURES)")
print("=" * 80)

def engineer_features_improved(df, is_train=True):
    """
    Final feature engineering (57 features):
    - ID 피처 제거 (team_id, player_id)
    - 절대/상대 시간 피처 제거 (time_*, period_*)
    - 불필요한 에피소드 통계 제거 (n_teams, n_players)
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
        'start_x': 'mean',
        'start_y': 'mean',
        'type_name': lambda x: (x == 'Pass').sum(),
    }).reset_index()

    episode_aggs.columns = ['game_episode', 'episode_length_excl_last',
                            'episode_mean_x', 'episode_mean_y', 'n_pass_tmp']

    # Only keep ratio_pass (most important action type)
    episode_aggs['ratio_pass'] = episode_aggs['n_pass_tmp'] / (episode_aggs['episode_length_excl_last'] + 1)
    episode_aggs = episode_aggs.drop(['n_pass_tmp', 'episode_length_excl_last'], axis=1)

    # ================================================================
    # ACTION TYPE COUNTS
    # ================================================================
    print("  [2/6] Action type distributions...")

    # Only keep ratio_carry (second most important), remove others
    type_counts = df_for_features.groupby(['game_episode', 'type_name']).size().unstack(fill_value=0)
    if 'Carry' in type_counts.columns:
        count_tmp = episode_aggs['game_episode'].map(type_counts['Carry'].to_dict()).fillna(0)
        # Need episode_length for calculation
        episode_lengths = df_for_features.groupby('game_episode').size()
        episode_aggs['ratio_carry'] = count_tmp / (episode_lengths + 1)
    else:
        episode_aggs['ratio_carry'] = 0

    # Only keep success_rate
    result_counts = df_for_features.groupby(['game_episode', 'result_name']).size().unstack(fill_value=0)
    if 'Successful' in result_counts.columns:
        n_successful_tmp = episode_aggs['game_episode'].map(result_counts['Successful'].to_dict()).fillna(0)
    else:
        n_successful_tmp = 0

    episode_lengths = df_for_features.groupby('game_episode').size()
    episode_aggs['success_rate_excl_last'] = n_successful_tmp / (episode_lengths + 1)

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

    # Only keep last_5 (mean and std)
    n = 5
    second_to_last_n = df.groupby('game_episode').apply(
        lambda x: x.iloc[-(n+1):-1] if len(x) > n else x.iloc[:-1],
        include_groups=True
    ).reset_index(drop=True)

    if len(second_to_last_n) > 0 and 'game_episode' in second_to_last_n.columns:
        second_to_last_n_stats = second_to_last_n.groupby('game_episode').agg({
            'start_x': ['mean', 'std'],
            'start_y': ['mean', 'std'],
        }).reset_index()
        second_to_last_n_stats.columns = ['game_episode',
                                           'last_5_mean_x', 'last_5_std_x',
                                           'last_5_mean_y', 'last_5_std_y']
        second_to_last_n_stats = second_to_last_n_stats.fillna(0)
        episode_aggs = episode_aggs.merge(second_to_last_n_stats, on='game_episode', how='left')
    else:
        episode_aggs['last_5_mean_x'] = 0
        episode_aggs['last_5_std_x'] = 0
        episode_aggs['last_5_mean_y'] = 0
        episode_aggs['last_5_std_y'] = 0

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
    # MOVEMENT & TIME DELTA
    # ================================================================
    print("  [5/6] Movement and time deltas...")

    df_for_features['movement_dist'] = np.sqrt(
        (df_for_features['end_x'] - df_for_features['start_x'])**2 +
        (df_for_features['end_y'] - df_for_features['start_y'])**2
    )

    # Remove all movement features (spatial position more important than movement distance)

    # ================================================================
    # SPATIAL PROGRESSION
    # ================================================================
    print("  [6/6] Spatial progression...")

    # Remove progression features (captured by other spatial features)

    # ================================================================
    # MERGE
    # ================================================================
    print("  [7/7] Merging features...")
    features = episode_aggs.merge(last_actions, on='game_episode', how='left')

    print(f"  Output shape: {features.shape}")

    return features


# ============================================================================
# Process Train Data
# ============================================================================
print("\n[1] Processing TRAIN data...")
train = pd.read_csv('open_track1/train.csv')
print(f"Loaded train: {train.shape}")

train_features = engineer_features_improved(train, is_train=True)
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

test_features = engineer_features_improved(test_combined, is_train=False)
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

train_features.to_csv('train_features_improved.csv', index=False)
test_features.to_csv('test_features_improved.csv', index=False)
X_train.to_csv('X_train_improved.csv', index=False)
y_train.to_csv('y_train_improved.csv', index=False)
X_test.to_csv('X_test_improved.csv', index=False)

print("\n✓ Saved (IMPROVED):")
print("  - train_features_improved.csv")
print("  - test_features_improved.csv")
print("  - X_train_improved.csv")
print("  - y_train_improved.csv")
print("  - X_test_improved.csv")

print("\n" + "=" * 80)
print("FEATURE ENGINEERING COMPLETE - CORE 20 FEATURES")
print("=" * 80)
print(f"\nTotal features: {len(feature_cols)}")
print("\nAggressive optimization:")
print("  ❌ Removed 18 more features from 38")
print("  ❌ Episode std, home_action_ratio, episode_length")
print("  ❌ last_2/3 spatial, all movement features")
print("  ❌ ratio_recovery/interception/duel")
print("  ❌ x/y_progression")
print("\n✅ Kept 20 core features:")
print("  - last_result, last_zone_x/y (핵심 categorical)")
print("  - last_2/3_types/results (시퀀스)")
print("  - episode_mean_x/y, success_rate (에피소드 패턴)")
print("  - ratio_pass/carry (주요 액션)")
print("  - last_5_mean/std_x/y (최근 공간 패턴)")
print("  - last_start_x/y, dist_to_goal, angle_to_goal, last_is_home (마지막 패스)")
