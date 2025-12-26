"""Convert episode sequences to text prompts for LLM."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
from sklearn.model_selection import train_test_split

import config
from utils import save_jsonl


class EpisodeTextConverter:
    """Convert soccer episode sequences to natural language prompts."""

    def __init__(self):
        """Initialize converter with data."""
        print("Loading data...")
        self.train_df = pd.read_csv(config.TRAIN_CSV)
        self.train_features = pd.read_csv(config.TRAIN_FEATURES)

        print(f"Loaded {len(self.train_df)} actions from {self.train_df['game_episode'].nunique()} episodes")

    def generate_episode_summary(self, episode_df: pd.DataFrame) -> str:
        """Create tactical summary of episode."""
        duration = episode_df['time_seconds'].max()
        n_actions = len(episode_df)

        # Team info
        team_id = episode_df.iloc[0]['team_id']
        is_home = "Home" if episode_df.iloc[0]['is_home'] else "Away"

        # Pass success rate
        pass_actions = episode_df[episode_df['type_name'] == 'Pass']
        if len(pass_actions) > 0:
            n_successful = (pass_actions['result_name'] == 'Successful').sum()
            pass_success = f"{n_successful}/{len(pass_actions)}"
            pass_rate = f"{100 * n_successful / len(pass_actions):.0f}%"
        else:
            pass_success = "0/0"
            pass_rate = "N/A"

        # Ball progression
        first_x = episode_df.iloc[0]['start_x']
        last_x = episode_df.iloc[-2]['start_x']  # Second to last (last is target)
        progression = last_x - first_x

        # Defensive actions count
        defensive_actions = ['Interception', 'Tackle', 'Recovery', 'Block', 'Clearance', 'Duel']
        n_defensive = episode_df['type_name'].isin(defensive_actions).sum()

        # Field zone (simple thirds)
        zone_x = "Defensive third" if last_x < 35 else ("Middle third" if last_x < 70 else "Attacking third")

        summary = f"""## Episode Overview
- Duration: {duration:.1f}s ({n_actions} actions)
- Team: {is_home} (Team {team_id})
- Current zone: {zone_x}

## Tactical Summary
- Pass success rate: {pass_rate} ({pass_success})
- Ball progression: {progression:+.1f}m {'forward' if progression > 0 else 'backward'}
- Defensive actions: {n_defensive} in episode"""

        return summary

    def analyze_sequence_patterns(self, actions_df: pd.DataFrame, last_n: int = 5) -> str:
        """Analyze patterns in recent action sequence."""
        recent = actions_df.tail(last_n)

        patterns = []

        # Movement direction trend
        if len(recent) >= 2:
            x_moves = []
            y_moves = []
            for _, row in recent.iterrows():
                if pd.notna(row['start_x']) and pd.notna(row['end_x']):
                    x_moves.append(row['end_x'] - row['start_x'])
                if pd.notna(row['start_y']) and pd.notna(row['end_y']):
                    y_moves.append(row['end_y'] - row['start_y'])

            if x_moves:
                avg_x_move = np.mean(x_moves)
                if avg_x_move > 5:
                    patterns.append(f"Forward progression trend (+{avg_x_move:.1f}m/action)")
                elif avg_x_move < -5:
                    patterns.append(f"Backward movement trend ({avg_x_move:.1f}m/action)")

            if y_moves:
                avg_y_move = np.mean(y_moves)
                if abs(avg_y_move) > 3:
                    direction = "right" if avg_y_move > 0 else "left"
                    patterns.append(f"Lateral movement {direction} ({avg_y_move:+.1f}m/action)")

        # Pass length trend
        pass_lengths = []
        for _, row in recent.iterrows():
            if row['type_name'] == 'Pass' and pd.notna(row['start_x']) and pd.notna(row['end_x']):
                length = np.sqrt((row['end_x'] - row['start_x'])**2 + (row['end_y'] - row['start_y'])**2)
                pass_lengths.append(length)

        if pass_lengths:
            avg_length = np.mean(pass_lengths)
            if avg_length < 10:
                patterns.append(f"Short passing sequence (avg {avg_length:.1f}m)")
            elif avg_length > 20:
                patterns.append(f"Long passing sequence (avg {avg_length:.1f}m)")

        # Build-up speed
        if len(recent) >= 3:
            time_span = recent.iloc[-1]['time_seconds'] - recent.iloc[0]['time_seconds']
            if time_span > 0:
                actions_per_sec = len(recent) / time_span
                if actions_per_sec > 0.5:
                    patterns.append(f"Quick build-up ({actions_per_sec:.1f} actions/sec)")
                else:
                    patterns.append(f"Slow build-up ({actions_per_sec:.1f} actions/sec)")

        if patterns:
            return "**Observed Patterns:**\n- " + "\n- ".join(patterns)
        else:
            return "**Observed Patterns:** No clear pattern detected"

    def format_action_sequence(self, actions_df: pd.DataFrame, last_n: int = 5) -> str:
        """Format last N actions with details."""
        recent = actions_df.tail(last_n)
        formatted = []

        for idx, (_, row) in enumerate(recent.iterrows(), 1):
            team = "Home" if row['is_home'] else "Away"
            action_str = (
                f"{idx}. [{row['time_seconds']:.1f}s] Player {row['player_id']} ({team}): "
                f"{row['type_name']}"
            )

            # Add location for all actions
            if pd.notna(row['start_x']) and pd.notna(row['start_y']):
                action_str += f" from ({row['start_x']:.2f}, {row['start_y']:.2f})"

            # Add target for passes/carries
            if row['type_name'] in ['Pass', 'Carry'] and pd.notna(row['end_x']) and pd.notna(row['end_y']):
                action_str += f" to ({row['end_x']:.2f}, {row['end_y']:.2f})"
                # Add distance
                dist = np.sqrt((row['end_x'] - row['start_x'])**2 + (row['end_y'] - row['start_y'])**2)
                action_str += f" [{dist:.1f}m]"

            # Add result
            if pd.notna(row['result_name']):
                action_str += f" - {row['result_name']}"

            formatted.append(action_str)

        return "\n".join(formatted)

    def describe_current_action(self, last_action: pd.Series, features_row: pd.Series) -> str:
        """Describe the action we're predicting."""
        team = "Home" if last_action['is_home'] else "Away"

        description = f"""## Current Action to Predict
- Time: {last_action['time_seconds']:.1f}s
- Player: {last_action['player_id']} ({team} team)
- Action: {last_action['type_name']}
- Start position: ({last_action['start_x']:.2f}, {last_action['start_y']:.2f})"""

        # Add features if available
        if 'dist_to_goal' in features_row and pd.notna(features_row['dist_to_goal']):
            description += f"\n- Distance to goal: {features_row['dist_to_goal']:.1f}m"

        if 'angle_to_goal' in features_row and pd.notna(features_row['angle_to_goal']):
            angle_deg = np.degrees(features_row['angle_to_goal'])
            description += f"\n- Angle to goal: {angle_deg:.1f}°"

        return description

    def generate_prompt(self, game_episode_id: str) -> Dict[str, Any]:
        """Generate complete prompt for an episode."""
        # Get episode data
        episode_df = self.train_df[self.train_df['game_episode'] == game_episode_id].copy()

        if len(episode_df) == 0:
            raise ValueError(f"Episode {game_episode_id} not found")

        # Get features
        features_row = self.train_features[self.train_features['game_episode'] == game_episode_id]

        if len(features_row) == 0:
            # Use empty series if features not found
            features_row = pd.Series()
        else:
            features_row = features_row.iloc[0]

        # Generate components
        summary = self.generate_episode_summary(episode_df)
        patterns = self.analyze_sequence_patterns(episode_df[:-1], last_n=config.RECENT_ACTIONS)
        actions = self.format_action_sequence(episode_df[:-1], last_n=config.RECENT_ACTIONS)
        current = self.describe_current_action(episode_df.iloc[-1], features_row)

        # Assemble prompt
        prompt = f"""# Soccer Pass Prediction Task

{summary}

## Recent Action Sequence (Last {config.RECENT_ACTIONS})
**CRITICAL: Analyze this sequence to understand the team's playing pattern and likely next move.**

{actions}

{patterns}

{current}

## Field Information
- Field dimensions: {config.FIELD_LENGTH}m × {config.FIELD_WIDTH}m
- Goal center: ({config.GOAL_X}, {config.GOAL_Y})
- Teams attack left → right (toward x={config.GOAL_X})

## Prediction Instructions
**You MUST consider the following when predicting:**
1. **Continuation of observed patterns** - Does the recent sequence show a specific direction/style?
2. **Pass length consistency** - Are recent passes short or long?
3. **Movement flow** - Is the team building up forward, switching play, or going backwards?
4. **Tactical context** - What zone are they in? What's the logical next move given the pattern?

Base your prediction on the COMPLETE SEQUENCE, not just the current position

Predict the END COORDINATES (end_x, end_y) for this action."""

        return {
            'game_episode': game_episode_id,
            'prompt': prompt,
            'ground_truth': {
                'end_x': float(episode_df.iloc[-1]['end_x']),
                'end_y': float(episode_df.iloc[-1]['end_y'])
            }
        }


def main():
    """Generate prompts for train, val, and test sets."""
    print("=" * 80)
    print("GENERATING TEXT PROMPTS")
    print("=" * 80)

    converter = EpisodeTextConverter()

    # Get all unique episodes
    all_episodes = converter.train_df['game_episode'].unique()
    print(f"\nTotal episodes: {len(all_episodes)}")

    # Split train/val (same split as LightGBM)
    train_episodes, val_episodes = train_test_split(
        all_episodes,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE
    )

    print(f"Train episodes: {len(train_episodes)}")
    print(f"Val episodes: {len(val_episodes)}")

    # Generate train prompts
    print("\n[1/2] Generating training prompts...")
    train_prompts = []
    for i, episode_id in enumerate(train_episodes):
        if (i + 1) % 1000 == 0:
            print(f"  Progress: {i + 1}/{len(train_episodes)}")
        try:
            prompt_data = converter.generate_prompt(episode_id)
            train_prompts.append(prompt_data)
        except Exception as e:
            print(f"  Error on episode {episode_id}: {e}")

    save_jsonl(train_prompts, config.TRAIN_PROMPTS)
    print(f"✓ Saved {len(train_prompts)} train prompts to {config.TRAIN_PROMPTS}")

    # Generate val prompts
    print("\n[2/2] Generating validation prompts...")
    val_prompts = []
    for i, episode_id in enumerate(val_episodes):
        if (i + 1) % 500 == 0:
            print(f"  Progress: {i + 1}/{len(val_episodes)}")
        try:
            prompt_data = converter.generate_prompt(episode_id)
            val_prompts.append(prompt_data)
        except Exception as e:
            print(f"  Error on episode {episode_id}: {e}")

    save_jsonl(val_prompts, config.VAL_PROMPTS)
    print(f"✓ Saved {len(val_prompts)} validation prompts to {config.VAL_PROMPTS}")

    print("\n" + "=" * 80)
    print("PROMPT GENERATION COMPLETE")
    print("=" * 80)
    print(f"\nTrain prompts: {len(train_prompts)}")
    print(f"Val prompts: {len(val_prompts)}")


if __name__ == "__main__":
    main()
