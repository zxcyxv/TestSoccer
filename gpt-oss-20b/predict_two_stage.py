"""
Two-stage prediction: LLM initial prediction → LLM refinement with LightGBM hint
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
import requests
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor

import config

class TwoStagePredictor:
    def __init__(self, lgb_x_model, lgb_y_model):
        """Initialize with LightGBM models for second opinion."""
        self.vllm_url = f"{config.VLLM_BASE_URL}/chat/completions"
        self.lgb_x = lgb_x_model
        self.lgb_y = lgb_y_model

        # Load system prompts
        with open('prompts/system_prompt.txt', 'r') as f:
            self.stage1_system = f.read()

        # Stage 2 system prompt
        self.stage2_system = """# Role
You are an expert in Soccer Prediction Refinement and Ensemble Analysis.

# Objective
You made an initial prediction, and now you have access to a LightGBM model's prediction (a strong baseline with 15.29m average error). Your task is to **refine your prediction** by considering both predictions.

# Refinement Process
1. **Compare**: Analyze the difference between your initial prediction and LightGBM's prediction
2. **Evaluate**: Consider which prediction better fits the tactical context and action sequence
3. **Decide**:
   - If your prediction aligns with the patterns → keep it or adjust slightly
   - If LightGBM's prediction seems more reasonable → move toward it
   - If both seem valid → find a weighted middle ground

# Output Format
Respond with a single JSON object:
{
  "refinement_reasoning": "Analysis of both predictions and why you're making this adjustment...",
  "final_x": <float 0-105>,
  "final_y": <float 0-68>,
  "confidence_level": "<High/Medium/Low>"
}

# Constraints
- Field: 105m × 68m
- Be honest about which prediction seems better
- Don't blindly average - use tactical reasoning
"""

    def get_lgb_prediction(self, features: pd.Series) -> tuple:
        """Get LightGBM prediction for comparison."""
        X = features.values.reshape(1, -1)
        pred_x = self.lgb_x.predict(X)[0]
        pred_y = self.lgb_y.predict(X)[0]
        return pred_x, pred_y

    def predict_stage1(self, prompt: str) -> dict:
        """Stage 1: Initial LLM prediction."""
        payload = {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": self.stage1_system},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": config.MAX_TOKENS,
            "temperature": config.TEMPERATURE
        }

        response = requests.post(self.vllm_url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        message = result["choices"][0]["message"]
        response_text = message.get("content") or message.get("reasoning") or ""

        # Parse JSON
        try:
            # Try direct parse
            parsed = json.loads(response_text)
            return {
                'predicted_x': float(parsed.get('predicted_x', 52.5)),
                'predicted_y': float(parsed.get('predicted_y', 34.0)),
                'confidence': parsed.get('confidence_level', 'Failed'),
                'reasoning': parsed.get('reasoning', 'Failed to parse')
            }
        except:
            # Fallback
            return {
                'predicted_x': 52.5,
                'predicted_y': 34.0,
                'confidence': 'Failed',
                'reasoning': 'Failed to parse'
            }

    def predict_stage2(self, original_prompt: str, stage1_pred: dict, lgb_x: float, lgb_y: float) -> dict:
        """Stage 2: Refine prediction with LightGBM hint."""
        refinement_prompt = f"""# Original Prediction Task
{original_prompt}

# Your Initial Prediction (Stage 1)
- Coordinates: ({stage1_pred['predicted_x']:.2f}, {stage1_pred['predicted_y']:.2f})
- Confidence: {stage1_pred['confidence']}
- Your reasoning: {stage1_pred['reasoning'][:500]}...

# LightGBM Model's Prediction (Baseline: 15.29m avg error)
- Coordinates: ({lgb_x:.2f}, {lgb_y:.2f})
- This model uses 33 engineered features and has proven accuracy

# Task
Compare both predictions and provide your **refined final prediction**. Consider:
- Does your initial prediction align with the tactical patterns you identified?
- Does LightGBM's prediction seem more plausible given the field position?
- Should you adjust your prediction, stay with it, or find a middle ground?
"""

        payload = {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": self.stage2_system},
                {"role": "user", "content": refinement_prompt}
            ],
            "max_tokens": config.MAX_TOKENS,
            "temperature": config.TEMPERATURE
        }

        response = requests.post(self.vllm_url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        message = result["choices"][0]["message"]
        response_text = message.get("content") or message.get("reasoning") or ""

        # Parse JSON
        try:
            parsed = json.loads(response_text)
            return {
                'final_x': float(parsed.get('final_x', stage1_pred['predicted_x'])),
                'final_y': float(parsed.get('final_y', stage1_pred['predicted_y'])),
                'confidence': parsed.get('confidence_level', 'Medium'),
                'refinement_reasoning': parsed.get('refinement_reasoning', 'Failed to parse')
            }
        except:
            # Fallback to stage 1
            return {
                'final_x': stage1_pred['predicted_x'],
                'final_y': stage1_pred['predicted_y'],
                'confidence': 'Failed',
                'refinement_reasoning': 'Failed to parse stage 2'
            }

    def predict_episode(self, prompt: str, features: pd.Series, game_episode: str) -> dict:
        """Full 2-stage prediction for one episode."""
        # Stage 1: LLM initial prediction
        stage1 = self.predict_stage1(prompt)

        # Get LightGBM prediction
        lgb_x, lgb_y = self.get_lgb_prediction(features)

        # Stage 2: Refinement
        stage2 = self.predict_stage2(prompt, stage1, lgb_x, lgb_y)

        return {
            'game_episode': game_episode,
            'stage1_x': stage1['predicted_x'],
            'stage1_y': stage1['predicted_y'],
            'stage1_reasoning': stage1['reasoning'],
            'lgb_x': lgb_x,
            'lgb_y': lgb_y,
            'final_x': stage2['final_x'],
            'final_y': stage2['final_y'],
            'refinement_reasoning': stage2['refinement_reasoning'],
            'confidence': stage2['confidence']
        }


def run_two_stage_pilot(n_samples: int = 50):
    """Run 2-stage prediction on pilot samples."""
    print("=" * 80)
    print("TWO-STAGE PREDICTION PILOT")
    print("=" * 80)

    # Train LightGBM models
    print("\n1. Training LightGBM models...")
    X_train = pd.read_csv(config.X_TRAIN_FINAL)
    y_train = pd.read_csv(config.Y_TRAIN_FINAL)

    # Add game_episode if missing
    if 'game_episode' not in X_train.columns:
        train_raw = pd.read_csv(config.TRAIN_CSV)
        episodes_order = train_raw.groupby('game_episode').first().reset_index()['game_episode']
        episodes_order = episodes_order[:len(y_train)]
        X_train.insert(0, 'game_episode', episodes_order.values)

    # Split
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE
    )

    # Train models
    X_train_features = X_train_split.drop(columns=['game_episode'])

    lgb_x = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=31,
        random_state=config.RANDOM_STATE,
        verbose=-1
    )
    lgb_x.fit(X_train_features, y_train_split['target_end_x'])

    lgb_y = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=31,
        random_state=config.RANDOM_STATE,
        verbose=-1
    )
    lgb_y.fit(X_train_features, y_train_split['target_end_y'])

    print("✓ LightGBM models trained")

    # Load prompts
    print("\n2. Loading validation prompts...")
    prompts = []
    with open('data/val_prompts_pilot.jsonl', 'r') as f:
        for line in f:
            prompts.append(json.loads(line))
    prompts = prompts[:n_samples]
    print(f"✓ Loaded {len(prompts)} prompts (V1)")

    # Get validation features
    val_episodes = [p['game_episode'] for p in prompts]
    val_mask = X_val_split['game_episode'].isin(val_episodes)
    X_val_pilot = X_val_split[val_mask].copy()
    y_val_pilot = y_val_split[val_mask].copy()

    print(f"✓ Matched {len(X_val_pilot)} validation samples")

    # Initialize predictor
    print("\n3. Initializing two-stage predictor...")
    predictor = TwoStagePredictor(lgb_x, lgb_y)

    print("\n4. Running two-stage predictions...")
    results = []

    # Create episode to features mapping
    episode_to_idx = {ep: idx for idx, ep in enumerate(X_val_pilot['game_episode'].values)}

    for item in tqdm(prompts, desc="Two-stage prediction"):
        game_episode = item['game_episode']

        # Get features for this episode
        if game_episode not in episode_to_idx:
            print(f"  Warning: No features for {game_episode}")
            continue

        idx = episode_to_idx[game_episode]
        features = X_val_pilot.iloc[idx].drop('game_episode')

        # Get ground truth
        gt_x = y_val_pilot.iloc[idx]['target_end_x']
        gt_y = y_val_pilot.iloc[idx]['target_end_y']

        # Predict
        result = predictor.predict_episode(item['prompt'], features, game_episode)
        result['ground_truth_x'] = gt_x
        result['ground_truth_y'] = gt_y

        results.append(result)

        # Show progress every 10
        if len(results) % 10 == 0:
            print(f"\n  Processed {len(results)}/{n_samples}")

    # Save results
    df = pd.DataFrame(results)
    df.to_csv('data/predictions/two_stage_pilot_50_v1.csv', index=False)

    # Calculate errors
    df['stage1_error'] = np.sqrt((df['stage1_x'] - df['ground_truth_x'])**2 +
                                  (df['stage1_y'] - df['ground_truth_y'])**2)
    df['lgb_error'] = np.sqrt((df['lgb_x'] - df['ground_truth_x'])**2 +
                               (df['lgb_y'] - df['ground_truth_y'])**2)
    df['final_error'] = np.sqrt((df['final_x'] - df['ground_truth_x'])**2 +
                                 (df['final_y'] - df['ground_truth_y'])**2)

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Stage 1 (LLM initial):  {df['stage1_error'].mean():.2f}m")
    print(f"LightGBM:               {df['lgb_error'].mean():.2f}m")
    print(f"Stage 2 (LLM refined):  {df['final_error'].mean():.2f}m")
    print(f"\nImprovement over Stage 1: {df['stage1_error'].mean() - df['final_error'].mean():+.2f}m")
    print(f"Improvement over LightGBM: {df['lgb_error'].mean() - df['final_error'].mean():+.2f}m")

    return df


if __name__ == '__main__':
    df = run_two_stage_pilot(50)
