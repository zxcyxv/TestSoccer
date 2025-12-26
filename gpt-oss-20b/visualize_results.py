"""Visualize GPT-OSS-20B prediction results."""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

matplotlib.use('Agg')

import config


class ResultsVisualizer:
    """Visualize prediction results and errors."""

    def __init__(self, predictions_path: Path):
        """Load predictions and calculate errors."""
        print(f"Loading predictions from {predictions_path}")
        self.df = pd.read_csv(predictions_path)

        # Calculate Euclidean distance for each prediction
        self.df['error'] = np.sqrt(
            (self.df['predicted_x'] - self.df['ground_truth_x'])**2 +
            (self.df['predicted_y'] - self.df['ground_truth_y'])**2
        )

        # Sort by error
        self.df_sorted = self.df.sort_values('error')

        print(f"Loaded {len(self.df)} predictions")
        print(f"Mean error: {self.df['error'].mean():.2f}m")

    def print_best_worst(self, n: int = 5):
        """Print best and worst predictions."""
        best_n = self.df_sorted.head(n)
        worst_n = self.df_sorted.tail(n)

        print("\n" + "=" * 80)
        print(f"최고 성능 (가장 낮은 오차 {n}개)")
        print("=" * 80)
        for idx, row in best_n.iterrows():
            print(f"Episode: {row['game_episode']}")
            print(f"  예측: ({row['predicted_x']:.2f}, {row['predicted_y']:.2f})")
            print(f"  실제: ({row['ground_truth_x']:.2f}, {row['ground_truth_y']:.2f})")
            print(f"  오차: {row['error']:.2f}m")
            if 'confidence' in row:
                print(f"  Confidence: {row['confidence']}")
            print()

        print("=" * 80)
        print(f"최저 성능 (가장 높은 오차 {n}개)")
        print("=" * 80)
        for idx, row in worst_n.iterrows():
            print(f"Episode: {row['game_episode']}")
            print(f"  예측: ({row['predicted_x']:.2f}, {row['predicted_y']:.2f})")
            print(f"  실제: ({row['ground_truth_x']:.2f}, {row['ground_truth_y']:.2f})")
            print(f"  오차: {row['error']:.2f}m")
            if 'confidence' in row:
                print(f"  Confidence: {row['confidence']}")
            print()

    def print_statistics(self):
        """Print error statistics."""
        print("=" * 80)
        print("통계 요약")
        print("=" * 80)
        print(f"전체 샘플: {len(self.df)}")
        print(f"평균 오차: {self.df['error'].mean():.2f}m")
        print(f"중간값 오차: {self.df['error'].median():.2f}m")
        print(f"최소 오차: {self.df['error'].min():.2f}m")
        print(f"최대 오차: {self.df['error'].max():.2f}m")
        print(f"표준편차: {self.df['error'].std():.2f}m")
        print(f"\n25% percentile: {self.df['error'].quantile(0.25):.2f}m")
        print(f"75% percentile: {self.df['error'].quantile(0.75):.2f}m")

    def visualize(self, output_path: Path, n_best_worst: int = 5):
        """Create visualization plots."""
        best_n = self.df_sorted.head(n_best_worst)
        worst_n = self.df_sorted.tail(n_best_worst)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Error distribution histogram
        self._plot_error_distribution(axes[0, 0])

        # 2. Field visualization - Best predictions
        self._plot_field_predictions(axes[0, 1], best_n,
                                     f'Best {n_best_worst} Predictions (Avg Error: {best_n["error"].mean():.2f}m)',
                                     prediction_color='blue')

        # 3. Field visualization - Worst predictions
        self._plot_field_predictions(axes[1, 0], worst_n,
                                     f'Worst {n_best_worst} Predictions (Avg Error: {worst_n["error"].mean():.2f}m)',
                                     prediction_color='red')

        # 4. Error by index (sorted)
        self._plot_error_sorted(axes[1, 1])

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Visualization saved to {output_path}")
        plt.close()

    def _plot_error_distribution(self, ax):
        """Plot error distribution histogram."""
        ax.hist(self.df['error'], bins=20, edgecolor='black', alpha=0.7)
        ax.axvline(self.df['error'].mean(), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {self.df["error"].mean():.2f}m')
        ax.axvline(self.df['error'].median(), color='green', linestyle='--',
                   linewidth=2, label=f'Median: {self.df["error"].median():.2f}m')
        ax.set_xlabel('Euclidean Error (m)', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Error Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_field_predictions(self, ax, df_subset, title, prediction_color='blue'):
        """Plot predictions on soccer field."""
        ax.set_xlim(0, config.FIELD_LENGTH)
        ax.set_ylim(0, config.FIELD_WIDTH)
        ax.set_aspect('equal')

        # Draw field
        ax.add_patch(plt.Rectangle((0, 0), config.FIELD_LENGTH, config.FIELD_WIDTH,
                                   fill=False, edgecolor='black', linewidth=2))
        ax.axhline(config.GOAL_Y, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(config.FIELD_LENGTH / 2, color='gray', linestyle='--', alpha=0.5)

        # Plot predictions and ground truth
        for idx, row in df_subset.iterrows():
            ax.scatter(row['ground_truth_x'], row['ground_truth_y'],
                      color='green', s=100, marker='o',
                      label='Ground Truth' if idx == df_subset.index[0] else '',
                      alpha=0.7)
            ax.scatter(row['predicted_x'], row['predicted_y'],
                      color=prediction_color, s=100, marker='x',
                      label='Predicted' if idx == df_subset.index[0] else '',
                      alpha=0.7)
            ax.plot([row['ground_truth_x'], row['predicted_x']],
                   [row['ground_truth_y'], row['predicted_y']],
                   'r--', alpha=0.5, linewidth=1)

        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_error_sorted(self, ax):
        """Plot errors sorted."""
        ax.plot(range(len(self.df)), self.df_sorted['error'].values,
               marker='o', linestyle='-', markersize=4)
        ax.axhline(self.df['error'].mean(), color='red', linestyle='--',
                  linewidth=2, label=f'Mean: {self.df["error"].mean():.2f}m')
        ax.fill_between(range(len(self.df)), 0, self.df_sorted['error'].values,
                       alpha=0.3)
        ax.set_xlabel('Sample (sorted by error)', fontsize=12)
        ax.set_ylabel('Euclidean Error (m)', fontsize=12)
        ax.set_title('Error Distribution (Sorted)', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)


def main():
    """Main visualization script."""
    parser = argparse.ArgumentParser(description="Visualize prediction results")
    parser.add_argument('--predictions', type=str,
                       default=str(config.PREDICTIONS_DIR / "pilot_predictions_50.csv"),
                       help='Path to predictions CSV file')
    parser.add_argument('--output', type=str,
                       default=str(config.PREDICTIONS_DIR / "error_visualization.png"),
                       help='Path to save visualization')
    parser.add_argument('--n-best-worst', type=int, default=5,
                       help='Number of best/worst predictions to show')

    args = parser.parse_args()

    print("=" * 80)
    print("GPT-OSS-20B RESULTS VISUALIZATION")
    print("=" * 80)

    visualizer = ResultsVisualizer(Path(args.predictions))

    # Print statistics
    visualizer.print_statistics()

    # Print best/worst
    visualizer.print_best_worst(n=args.n_best_worst)

    # Create visualization
    visualizer.visualize(Path(args.output), n_best_worst=args.n_best_worst)

    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
