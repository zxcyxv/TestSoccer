"""Utility functions for GPT-OSS-20B Soccer Pass Prediction."""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List


def load_system_prompt(prompts_dir: Path) -> str:
    """Load system prompt from file."""
    prompt_path = prompts_dir / "system_prompt.txt"
    with open(prompt_path, 'r') as f:
        return f.read().strip()


def load_schema(schema_path: Path) -> Dict[str, Any]:
    """Load JSON schema from file."""
    with open(schema_path, 'r') as f:
        return json.load(f)


def save_jsonl(data: List[Dict[str, Any]], filepath: Path):
    """Save data to JSONL format."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')


def load_jsonl(filepath: Path) -> List[Dict[str, Any]]:
    """Load data from JSONL format."""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def validate_coordinates(x: float, y: float, field_length: int = 105, field_width: int = 68) -> tuple:
    """
    Validate and clip coordinates to field boundaries.

    Note: Schema min/max constraints already enforce bounds during generation,
    so this is primarily a safety check.
    """
    x_clipped = max(0, min(field_length, x))
    y_clipped = max(0, min(field_width, y))
    return x_clipped, y_clipped


def calculate_euclidean_distance(pred_x: float, pred_y: float, true_x: float, true_y: float) -> float:
    """Calculate Euclidean distance between predicted and true coordinates."""
    return np.sqrt((pred_x - true_x)**2 + (pred_y - true_y)**2)


def calculate_mean_euclidean(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
    """
    Calculate mean Euclidean distance.

    Args:
        predictions: Array of shape (n, 2) with (x, y) predictions
        ground_truth: Array of shape (n, 2) with (x, y) ground truth

    Returns:
        Mean Euclidean distance
    """
    distances = np.sqrt(
        (predictions[:, 0] - ground_truth[:, 0])**2 +
        (predictions[:, 1] - ground_truth[:, 1])**2
    )
    return distances.mean()


def calculate_rmse(predictions: np.ndarray, ground_truth: np.ndarray, axis: int = 0) -> float:
    """
    Calculate RMSE for a specific coordinate axis.

    Args:
        predictions: Predicted values
        ground_truth: True values
        axis: 0 for x, 1 for y

    Returns:
        RMSE
    """
    return np.sqrt(((predictions - ground_truth)**2).mean())
