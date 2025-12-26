"""Analyze GPT-OSS-20B reasoning to check contextual understanding."""

import pandas as pd
import re
from pathlib import Path


def analyze_reasoning_patterns(predictions_path: Path):
    """Analyze reasoning patterns in GPT-OSS predictions."""
    df = pd.read_csv(predictions_path)

    # Filter out failed/empty reasoning
    df_valid = df[df['reasoning'].notna() & (df['reasoning'] != 'Failed to parse')].copy()

    print("=" * 80)
    print("GPT-OSS-20B REASONING 분석")
    print("=" * 80)
    print(f"\n유효한 reasoning이 있는 샘플: {len(df_valid)}/{len(df)}")

    # Define patterns to look for
    patterns = {
        '이전 액션 참조': [
            r'last.*action',
            r'previous.*pass',
            r'recent.*sequence',
            r'last \d+ actions?',
            r'recent \d+ actions?'
        ],
        '경기 상황 파악': [
            r'attacking third',
            r'defensive third',
            r'middle third',
            r'momentum',
            r'pressure',
            r'zone'
        ],
        '패스 성공률 고려': [
            r'pass success',
            r'success rate',
            r'\d+%.*success'
        ],
        '공간/위치 분석': [
            r'position',
            r'space',
            r'angle',
            r'distance.*goal',
            r'field.*bound'
        ],
        '전술적 판단': [
            r'tactical',
            r'teammate',
            r'forward',
            r'diagonal',
            r'progression'
        ],
        '좌표계 이해': [
            r'coordinate',
            r'x.*\d+',
            r'y.*\d+',
            r'field.*105',
            r'field.*68'
        ]
    }

    # Count pattern occurrences
    pattern_counts = {category: 0 for category in patterns}

    print("\n" + "=" * 80)
    print("REASONING 패턴 분석")
    print("=" * 80)

    for category, pattern_list in patterns.items():
        combined_pattern = '|'.join(pattern_list)
        matches = df_valid['reasoning'].str.contains(combined_pattern, case=False, regex=True, na=False)
        count = matches.sum()
        pattern_counts[category] = count
        pct = (count / len(df_valid)) * 100
        print(f"{category:20s}: {count:3d}/{len(df_valid):3d} ({pct:5.1f}%)")

    # Find examples
    print("\n" + "=" * 80)
    print("최고 성능 예측의 REASONING 예시")
    print("=" * 80)

    # Get best predictions
    df_valid['error'] = ((df_valid['predicted_x'] - df_valid['ground_truth_x'])**2 +
                         (df_valid['predicted_y'] - df_valid['ground_truth_y'])**2)**0.5
    best_predictions = df_valid.nsmallest(3, 'error')

    for idx, row in best_predictions.iterrows():
        print(f"\nEpisode: {row['game_episode']}")
        print(f"오차: {row['error']:.2f}m")
        print(f"예측: ({row['predicted_x']:.2f}, {row['predicted_y']:.2f})")
        print(f"실제: ({row['ground_truth_x']:.2f}, {row['ground_truth_y']:.2f})")
        print(f"\nReasoning:")
        print(textwrap.fill(row['reasoning'], width=80))
        print("-" * 80)

    print("\n" + "=" * 80)
    print("최저 성능 예측의 REASONING 예시")
    print("=" * 80)

    worst_predictions = df_valid.nlargest(3, 'error')

    for idx, row in worst_predictions.iterrows():
        print(f"\nEpisode: {row['game_episode']}")
        print(f"오차: {row['error']:.2f}m")
        print(f"예측: ({row['predicted_x']:.2f}, {row['predicted_y']:.2f})")
        print(f"실제: ({row['ground_truth_x']:.2f}, {row['ground_truth_y']:.2f})")
        print(f"\nReasoning:")
        print(textwrap.fill(row['reasoning'], width=80))
        print("-" * 80)

    # Check for context usage
    print("\n" + "=" * 80)
    print("맥락 활용 분석")
    print("=" * 80)

    # Check if reasoning mentions specific numbers/details from context
    context_indicators = 0
    for _, row in df_valid.iterrows():
        reasoning = row['reasoning'].lower()
        # Check for specific coordinates, percentages, distances mentioned
        if (re.search(r'\d+\.\d+', reasoning) or  # Decimal numbers
            re.search(r'\d+%', reasoning) or      # Percentages
            re.search(r'\d+ m', reasoning) or     # Distances
            re.search(r'\(\d+\.?\d*, \d+\.?\d*\)', reasoning)):  # Coordinates
            context_indicators += 1

    pct = (context_indicators / len(df_valid)) * 100
    print(f"구체적인 수치를 언급한 reasoning: {context_indicators}/{len(df_valid)} ({pct:.1f}%)")

    # Summary
    print("\n" + "=" * 80)
    print("종합 평가")
    print("=" * 80)

    if pattern_counts['이전 액션 참조'] > len(df_valid) * 0.3:
        print("✓ 모델이 이전 액션들의 맥락을 고려하려 시도함")
    else:
        print("✗ 모델이 이전 액션 맥락을 충분히 활용하지 못함")

    if pattern_counts['경기 상황 파악'] > len(df_valid) * 0.5:
        print("✓ 모델이 경기 상황(zone, momentum 등)을 파악하려 시도함")
    else:
        print("✗ 모델이 경기 상황을 충분히 파악하지 못함")

    if pattern_counts['전술적 판단'] > len(df_valid) * 0.6:
        print("✓ 모델이 전술적 판단을 수행함")
    else:
        print("✗ 모델의 전술적 판단이 부족함")


if __name__ == "__main__":
    import textwrap
    analyze_reasoning_patterns(Path("data/predictions/pilot_predictions_50.csv"))
