"""Configuration for GPT-OSS-20B Soccer Pass Prediction."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
PREDICTIONS_DIR = DATA_DIR / "predictions"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# Source data paths (from workspace)
WORKSPACE_ROOT = Path("/workspace")
TRAIN_CSV = WORKSPACE_ROOT / "open_track1" / "train.csv"
TEST_CSV = WORKSPACE_ROOT / "open_track1" / "test.csv"
TRAIN_FEATURES = WORKSPACE_ROOT / "train_features_pressure.csv"
Y_TRAIN = WORKSPACE_ROOT / "y_train_pressure.csv"
X_TRAIN_FINAL = WORKSPACE_ROOT / "X_train_final.csv"
Y_TRAIN_FINAL = WORKSPACE_ROOT / "y_train_final.csv"

# Output paths
TRAIN_PROMPTS = DATA_DIR / "train_prompts.jsonl"
VAL_PROMPTS = DATA_DIR / "val_prompts.jsonl"
TEST_PROMPTS = DATA_DIR / "test_prompts.jsonl"
PREDICTIONS_CSV = PREDICTIONS_DIR / "parsed_predictions.csv"
RAW_RESPONSES = PREDICTIONS_DIR / "raw_responses.jsonl"
SUBMISSION_CSV = PREDICTIONS_DIR / "submission_gpt_oss.csv"

# vLLM server configuration
VLLM_HOST = os.getenv("VLLM_HOST", "localhost")
VLLM_PORT = int(os.getenv("VLLM_PORT", "8000"))
VLLM_BASE_URL = f"http://{VLLM_HOST}:{VLLM_PORT}/v1"
MODEL_NAME = "openai/gpt-oss-20b"

# Model parameters
TEMPERATURE = 0.2
MAX_TOKENS = 2048

# Data split (must match LightGBM)
RANDOM_STATE = 42
VAL_SIZE = 0.2

# Field dimensions
FIELD_LENGTH = 105  # meters
FIELD_WIDTH = 68    # meters
GOAL_X = 105
GOAL_Y = 34  # center of goal

# Processing
CHECKPOINT_INTERVAL = 100
RECENT_ACTIONS = 5  # Number of recent actions to include in prompt
