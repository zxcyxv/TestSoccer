"""Compare GPT-OSS-20B with LightGBM on same validation samples."""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
import json

import config


def load_validation_episodes():
    """Load game_episode IDs from validation prompts."""
    val_episodes = []
    with open(config.VAL_PROMPTS.parent / "val_prompts_pilot_50.jsonl", 'r') as f:
        for line in f:
            data = json.loads(line)
            val_episodes.append(data['game_episode'])
    return val_episodes


def train_and_predict_lgb():
    """Train LightGBM and get predictions for validation samples."""
    print("Loading training data...")
    X_train = pd.read_csv(config.X_TRAIN_FINAL)
    y_train = pd.read_csv(config.Y_TRAIN_FINAL)

    # Ensure game_episode is in X_train for matching
    if 'game_episode' not in X_train.columns:
        # Try to load from train.csv to get game_episode
        train_raw = pd.read_csv(config.TRAIN_CSV)
        # Get unique episodes in order
        episodes_order = train_raw.groupby('game_episode').first().reset_index()['game_episode']
        # Filter to match y_train length
        episodes_order = episodes_order[:len(y_train)]
        X_train.insert(0, 'game_episode', episodes_order.values)

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    # Get validation episodes
    val_episodes = load_validation_episodes()
    print(f"\nValidation episodes: {len(val_episodes)}")

    # Split data to match the same split used for GPT-OSS
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE
    )

    print(f"Train split: {len(X_train_split)}, Val split: {len(X_val_split)}")

    # Filter validation to match pilot episodes
    val_mask = X_val_split['game_episode'].isin(val_episodes)
    X_val_pilot = X_val_split[val_mask].copy()
    y_val_pilot = y_val_split[val_mask].copy()

    print(f"Pilot validation samples: {len(X_val_pilot)}")

    # Drop game_episode for training
    X_train_features = X_train_split.drop(columns=['game_episode'])
    X_val_features = X_val_pilot.drop(columns=['game_episode'])

    print(f"\nTraining LightGBM with {X_train_features.shape[1]} features...")

    # Train LightGBM for end_x
    lgb_x = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=31,
        random_state=config.RANDOM_STATE,
        verbose=-1
    )
    lgb_x.fit(X_train_features, y_train_split['target_end_x'])

    # Train LightGBM for end_y
    lgb_y = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=31,
        random_state=config.RANDOM_STATE,
        verbose=-1
    )
    lgb_y.fit(X_train_features, y_train_split['target_end_y'])

    print("Making predictions...")
    pred_x = lgb_x.predict(X_val_features)
    pred_y = lgb_y.predict(X_val_features)

    # Create results DataFrame
    results = pd.DataFrame({
        'game_episode': X_val_pilot['game_episode'].values,
        'predicted_x': pred_x,
        'predicted_y': pred_y,
        'ground_truth_x': y_val_pilot['target_end_x'].values,
        'ground_truth_y': y_val_pilot['target_end_y'].values
    })

    return results


def main():
    """Main comparison script."""
    print("=" * 80)
    print("LightGBM PREDICTIONS FOR SAME VALIDATION SAMPLES")
    print("=" * 80)

    # Train and predict
    lgb_results = train_and_predict_lgb()

    # Save results
    output_path = config.PREDICTIONS_DIR / "lgb_pilot_predictions_50.csv"
    lgb_results.to_csv(output_path, index=False)
    print(f"\n✓ Saved LightGBM predictions to {output_path}")

    # Calculate error
    lgb_results['error'] = np.sqrt(
        (lgb_results['predicted_x'] - lgb_results['ground_truth_x'])**2 +
        (lgb_results['predicted_y'] - lgb_results['ground_truth_y'])**2
    )

    print(f"\nLightGBM Mean Euclidean Distance: {lgb_results['error'].mean():.2f}m")
    print(f"Best prediction: {lgb_results['error'].min():.2f}m")
    print(f"Worst prediction: {lgb_results['error'].max():.2f}m")

    print("\n" + "=" * 80)
    print("COMPLETE - Use visualize_results.py to visualize LightGBM performance")
    print("=" * 80)


if __name__ == "__main__":
    main()
