"""LLM inference via vLLM OpenAI-compatible server."""

import os
import json
import re
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List
from tqdm import tqdm
import requests
import time

import config
from utils import load_system_prompt, load_schema, load_jsonl, save_jsonl, validate_coordinates


class GPTOSSPredictor:
    """GPT-OSS-20B predictor via vLLM server."""

    def __init__(self, base_url: str = None):
        """Initialize predictor connecting to vLLM server."""
        print("Initializing GPT-OSS-20B predictor...")

        # Load system prompt
        self.system_prompt = load_system_prompt(config.PROMPTS_DIR)

        # Load JSON Schema
        schema_path = config.PROJECT_ROOT / "schema.json"
        self.schema = load_schema(schema_path)

        print(f"  System prompt loaded ({len(self.system_prompt)} chars)")
        print(f"  Schema loaded with fields: {list(self.schema['properties'].keys())}")

        # Connect to vLLM server
        self.base_url = base_url or config.VLLM_BASE_URL
        print(f"  Connecting to vLLM at {self.base_url}...")

        # Wait for server to be ready
        self._wait_for_server()

        print("✓ Connected to vLLM server")
        print("✓ Predictor initialized")

    def _wait_for_server(self, timeout: int = 300):
        """Wait for vLLM server to be ready."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                response = requests.get(f"{self.base_url.replace('/v1', '')}/health", timeout=5)
                if response.status_code == 200:
                    return
            except requests.exceptions.RequestException:
                pass
            time.sleep(5)
        raise RuntimeError(f"vLLM server not ready after {timeout}s")

    def predict_single(self, prompt: str) -> Dict[str, Any]:
        """
        Get prediction via vLLM server.

        Returns parsed dict with coordinates.
        """
        # Create messages
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]

        # Call vLLM server
        payload = {
            "model": config.MODEL_NAME,
            "messages": messages,
            "temperature": config.TEMPERATURE,
            "max_tokens": config.MAX_TOKENS,
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            message = result["choices"][0]["message"]

            # gpt-oss puts response in "reasoning" field when content is null
            response_text = message.get("content") or message.get("reasoning") or message.get("reasoning_content") or ""
        except Exception as e:
            raise RuntimeError(f"vLLM server error: {e}")

        # Parse JSON from response
        parsed = self.parse_json_response(response_text)

        return parsed

    def parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Extract JSON from LLM response."""
        # Strategy 1: Look for ```json block
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                return {
                    'predicted_x': float(data.get('predicted_x', config.FIELD_LENGTH / 2)),
                    'predicted_y': float(data.get('predicted_y', config.FIELD_WIDTH / 2)),
                    'confidence': data.get('confidence_level', 'Unknown'),
                    'reasoning': data.get('reasoning', '')
                }
            except Exception as e:
                print(f"    JSON parse error (strategy 1): {e}")

        # Strategy 2: Look for JSON object anywhere
        json_match = re.search(r'\{[^{}]*"predicted_x"[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                return {
                    'predicted_x': float(data.get('predicted_x', config.FIELD_LENGTH / 2)),
                    'predicted_y': float(data.get('predicted_y', config.FIELD_WIDTH / 2)),
                    'confidence': data.get('confidence_level', 'Unknown'),
                    'reasoning': data.get('reasoning', '')
                }
            except Exception as e:
                print(f"    JSON parse error (strategy 2): {e}")

        # Strategy 3: Regex for coordinate values
        x_match = re.search(r'"predicted_x":\s*([0-9.]+)', response_text)
        y_match = re.search(r'"predicted_y":\s*([0-9.]+)', response_text)

        if x_match and y_match:
            return {
                'predicted_x': float(x_match.group(1)),
                'predicted_y': float(y_match.group(1)),
                'confidence': 'Unknown',
                'reasoning': ''
            }

        # Fallback: field center
        print(f"    Failed to parse response, using fallback")
        return {
            'predicted_x': config.FIELD_LENGTH / 2,
            'predicted_y': config.FIELD_WIDTH / 2,
            'confidence': 'Failed',
            'reasoning': 'Failed to parse'
        }

    def predict_batch(
        self,
        prompts_path: Path,
        output_path: Path,
        checkpoint_interval: int = 100,
        resume_from: int = 0
    ) -> pd.DataFrame:
        """
        Process all prompts with checkpointing.

        Args:
            prompts_path: Path to JSONL file with prompts
            output_path: Path to save predictions CSV
            checkpoint_interval: Save checkpoint every N samples
            resume_from: Resume from sample index (default 0)

        Returns:
            DataFrame with predictions
        """
        print(f"\nProcessing prompts from {prompts_path}")

        # Load prompts
        prompts = load_jsonl(prompts_path)
        print(f"Loaded {len(prompts)} prompts")

        if resume_from > 0:
            print(f"Resuming from sample {resume_from}")
            prompts = prompts[resume_from:]

        # Create output directory
        output_path.parent.mkdir(parents=True, exist_ok=True)

        results = []
        raw_responses = []

        for i, item in enumerate(tqdm(prompts, desc="Predicting")):
            actual_idx = i + resume_from

            try:
                # Get prediction
                response = self.predict_single(item['prompt'])

                # Extract coordinates
                pred_x = float(response['predicted_x'])
                pred_y = float(response['predicted_y'])
                confidence = response['confidence']
                reasoning = response['reasoning']

                # Validate coordinates (clip to bounds)
                pred_x_clip, pred_y_clip = validate_coordinates(pred_x, pred_y)

                if pred_x != pred_x_clip or pred_y != pred_y_clip:
                    print(f"\n  Warning: Clipped coordinates for {item['game_episode']}: "
                          f"({pred_x:.2f}, {pred_y:.2f}) → ({pred_x_clip:.2f}, {pred_y_clip:.2f})")
                    pred_x, pred_y = pred_x_clip, pred_y_clip

                results.append({
                    'game_episode': item['game_episode'],
                    'predicted_x': pred_x,
                    'predicted_y': pred_y,
                    'confidence': confidence,
                    'reasoning': reasoning,
                    'ground_truth_x': item['ground_truth']['end_x'],
                    'ground_truth_y': item['ground_truth']['end_y']
                })

                raw_responses.append({
                    'game_episode': item['game_episode'],
                    'response': response
                })

            except Exception as e:
                print(f"\n  Error on {item['game_episode']}: {e}")
                # Fallback to field center
                results.append({
                    'game_episode': item['game_episode'],
                    'predicted_x': config.FIELD_LENGTH / 2,
                    'predicted_y': config.FIELD_WIDTH / 2,
                    'confidence': 'Error',
                    'reasoning': f'Error: {str(e)}',
                    'ground_truth_x': item['ground_truth']['end_x'],
                    'ground_truth_y': item['ground_truth']['end_y']
                })

            # Checkpoint
            if (i + 1) % checkpoint_interval == 0:
                self._save_checkpoint(results, raw_responses, output_path, actual_idx + 1)

        # Final save
        self._save_results(results, raw_responses, output_path)

        return pd.DataFrame(results)

    def _save_checkpoint(self, results: List[Dict], raw_responses: List[Dict], output_path: Path, n_processed: int):
        """Save checkpoint."""
        checkpoint_path = output_path.parent / f"checkpoint_{n_processed}.csv"
        df = pd.DataFrame(results)
        df.to_csv(checkpoint_path, index=False)
        print(f"\n  Checkpoint saved: {checkpoint_path}")

    def _save_results(self, results: List[Dict], raw_responses: List[Dict], output_path: Path):
        """Save final results."""
        # Save predictions CSV
        df = pd.DataFrame(results)
        df.to_csv(output_path, index=False)
        print(f"\n✓ Saved predictions to {output_path}")

        # Save raw responses
        raw_path = output_path.parent / "raw_responses.jsonl"
        save_jsonl(raw_responses, raw_path)
        print(f"✓ Saved raw responses to {raw_path}")


def main():
    """Run predictions on validation set."""
    import argparse

    parser = argparse.ArgumentParser(description="Run LLM predictions")
    parser.add_argument('--prompts', type=str, default=str(config.VAL_PROMPTS),
                        help='Path to prompts JSONL file')
    parser.add_argument('--output', type=str, default=str(config.PREDICTIONS_CSV),
                        help='Path to output predictions CSV')
    parser.add_argument('--checkpoint-interval', type=int, default=config.CHECKPOINT_INTERVAL,
                        help='Checkpoint interval')
    parser.add_argument('--resume-from', type=int, default=0,
                        help='Resume from sample index')
    parser.add_argument('--base-url', type=str, default=None,
                        help='vLLM server base URL (default: from config)')

    args = parser.parse_args()

    print("=" * 80)
    print("GPT-OSS-20B PREDICTIONS")
    print("=" * 80)

    predictor = GPTOSSPredictor(base_url=args.base_url)

    predictions = predictor.predict_batch(
        prompts_path=Path(args.prompts),
        output_path=Path(args.output),
        checkpoint_interval=args.checkpoint_interval,
        resume_from=args.resume_from
    )

    print("\n" + "=" * 80)
    print("PREDICTIONS COMPLETE")
    print("=" * 80)
    print(f"\nTotal predictions: {len(predictions)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
