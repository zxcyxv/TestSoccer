"""Evaluate GPT-OSS-20B predictions and compare with LightGBM baseline."""

import pandas as pd
import numpy as np
from pathlib import Path

import config
from utils import calculate_mean_euclidean, calculate_rmse


class Evaluator:
    """Evaluate predictions and generate reports."""

    def __init__(self, predictions_path: Path):
        """Initialize evaluator with predictions."""
        print(f"Loading predictions from {predictions_path}")
        self.preds = pd.read_csv(predictions_path)

        print(f"Loaded {len(self.preds)} predictions")

        # Validate required columns
        required = ['game_episode', 'predicted_x', 'predicted_y', 'ground_truth_x', 'ground_truth_y']
        missing = [col for col in required if col not in self.preds.columns]
        if missing:
            raise ValueError(f"Missing columns in predictions: {missing}")

    def mean_euclidean_distance(self) -> float:
        """Calculate primary metric: Mean Euclidean Distance."""
        distances = np.sqrt(
            (self.preds['predicted_x'] - self.preds['ground_truth_x'])**2 +
            (self.preds['predicted_y'] - self.preds['ground_truth_y'])**2
        )
        return distances.mean()

    def rmse_by_coordinate(self) -> tuple:
        """Calculate RMSE for x and y separately."""
        rmse_x = np.sqrt(
            ((self.preds['predicted_x'] - self.preds['ground_truth_x'])**2).mean()
        )
        rmse_y = np.sqrt(
            ((self.preds['predicted_y'] - self.preds['ground_truth_y'])**2).mean()
        )
        return rmse_x, rmse_y

    def generate_report(self, lightgbm_baseline: float = 15.29) -> str:
        """Generate comprehensive evaluation report."""
        euclidean = self.mean_euclidean_distance()
        rmse_x, rmse_y = self.rmse_by_coordinate()

        improvement = lightgbm_baseline - euclidean
        improvement_pct = 100 * improvement / lightgbm_baseline

        report = f"""
{'=' * 80}
GPT-OSS-20B EVALUATION REPORT
{'=' * 80}

PRIMARY METRIC
--------------
Mean Euclidean Distance: {euclidean:.4f}

SECONDARY METRICS
-----------------
RMSE (X-coordinate): {rmse_x:.4f}
RMSE (Y-coordinate): {rmse_y:.4f}

BASELINE COMPARISON
-------------------
LightGBM (33 features):     {lightgbm_baseline:.4f}
GPT-OSS-20B:                {euclidean:.4f}
Improvement:                {improvement:+.4f} ({improvement_pct:+.2f}%)

TARGET
------
Target (competition goal):  12.0000
Distance to target:         {euclidean - 12.0:.4f}

SAMPLE STATISTICS
-----------------
Total samples:              {len(self.preds)}
"""

        # Confidence breakdown (if available)
        if 'confidence' in self.preds.columns:
            conf_counts = self.preds['confidence'].value_counts()
            report += "\nCONFIDENCE DISTRIBUTION\n-----------------------\n"
            for conf, count in conf_counts.items():
                pct = 100 * count / len(self.preds)
                report += f"{conf:10s}: {count:5d} ({pct:5.1f}%)\n"

            # Performance by confidence
            report += "\nPERFORMANCE BY CONFIDENCE\n-------------------------\n"
            for conf in ['High', 'Medium', 'Low']:
                if conf in self.preds['confidence'].values:
                    subset = self.preds[self.preds['confidence'] == conf]
                    subset_euc = np.sqrt(
                        (subset['predicted_x'] - subset['ground_truth_x'])**2 +
                        (subset['predicted_y'] - subset['ground_truth_y'])**2
                    ).mean()
                    report += f"{conf:10s}: {subset_euc:.4f} ({len(subset)} samples)\n"

        report += "\n" + "=" * 80 + "\n"

        return report

    def analyze_errors(self, top_n: int = 10):
        """Analyze worst predictions."""
        # Calculate individual errors
        self.preds['error'] = np.sqrt(
            (self.preds['predicted_x'] - self.preds['ground_truth_x'])**2 +
            (self.preds['predicted_y'] - self.preds['ground_truth_y'])**2
        )

        # Get worst predictions
        worst = self.preds.nlargest(top_n, 'error')

        print(f"\nWORST {top_n} PREDICTIONS")
        print("=" * 80)
        for i, (_, row) in enumerate(worst.iterrows(), 1):
            print(f"\n{i}. Episode {row['game_episode']} - Error: {row['error']:.2f}m")
            print(f"   Predicted:  ({row['predicted_x']:.2f}, {row['predicted_y']:.2f})")
            print(f"   True:       ({row['ground_truth_x']:.2f}, {row['ground_truth_y']:.2f})")
            if 'confidence' in row:
                print(f"   Confidence: {row['confidence']}")
            if 'reasoning' in row and pd.notna(row['reasoning']):
                reasoning = str(row['reasoning'])[:150]
                print(f"   Reasoning:  {reasoning}...")

        # Error distribution
        print("\n" + "=" * 80)
        print("ERROR DISTRIBUTION")
        print("=" * 80)
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        for p in percentiles:
            val = np.percentile(self.preds['error'], p)
            print(f"  {p:2d}th percentile: {val:.2f}m")


def main():
    """Evaluate predictions and generate report."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate GPT-OSS-20B predictions")
    parser.add_argument('--predictions', type=str, default=str(config.PREDICTIONS_CSV),
                        help='Path to predictions CSV')
    parser.add_argument('--baseline', type=float, default=15.29,
                        help='LightGBM baseline score')
    parser.add_argument('--analyze-errors', action='store_true',
                        help='Analyze worst predictions')

    args = parser.parse_args()

    print("=" * 80)
    print("EVALUATION")
    print("=" * 80)

    evaluator = Evaluator(Path(args.predictions))

    # Generate main report
    report = evaluator.generate_report(lightgbm_baseline=args.baseline)
    print(report)

    # Save report
    report_path = Path(args.predictions).parent / "evaluation_report.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Report saved to {report_path}")

    # Error analysis if requested
    if args.analyze_errors:
        evaluator.analyze_errors()


if __name__ == "__main__":
    main()
