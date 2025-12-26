# 축구 이벤트 데이터 패스 예측 프로젝트

## 대회 목표

**과제**: 축구 경기 이벤트 데이터를 분석하여 각 에피소드의 **마지막 패스(Pass)의 종료 위치 (end_x, end_y)** 를 예측

- **평가 지표**: Euclidean Distance (예측 좌표와 실제 좌표 간의 유클리드 거리)
- **필드 크기**: 105m (x) × 68m (y)
- **목표**: 마지막 패스가 어디로 향할지 정확하게 예측

---

## 데이터 구조

### 기본 정보

**Train 데이터**:
- 356,721개 액션
- 15,435개 에피소드
- 198개 경기

**Test 데이터**:
- 2,414개 에피소드 (예측 대상)

### 에피소드 (Episode) 개념

- **정의**: 공이 아웃될 때까지 이어지는 연속된 액션 시퀀스
- **특징**: 각 에피소드는 항상 **Pass 액션**으로 종료됨
- **예측 대상**: 이 마지막 Pass의 end_x, end_y 좌표

### 원본 데이터 컬럼

| 컬럼 | 설명 |
|------|------|
| `game_id` | 경기 ID |
| `game_episode` | 에피소드 ID (고유 식별자) |
| `action_id` | 에피소드 내 액션 순서 |
| `period_id` | 전반(1) / 후반(2) |
| `time_seconds` | 액션 발생 시각 (초) |
| `team_id` | 팀 ID |
| `player_id` | 선수 ID |
| `is_home` | 홈팀 여부 (1/0) |
| `type_name` | 액션 타입 (Pass, Carry, Duel, Recovery, Interception 등) |
| `result_name` | 액션 결과 (Successful, Unsuccessful, NoResult) |
| `start_x` | 액션 시작 x좌표 (0~105) |
| `start_y` | 액션 시작 y좌표 (0~68) |
| `end_x` | 액션 종료 x좌표 (0~105) |
| `end_y` | 액션 종료 y좌표 (0~68) |

### 핵심 인사이트

1. **마지막 액션은 항상 Pass**: 모든 에피소드의 마지막 액션 `type_name`은 "Pass"
2. **Successful vs Unsuccessful 분포 차이**: 마지막 패스의 성공 여부에 따라 end_x, end_y 분포가 크게 다름
   - **Successful**: 상대 진영 깊숙이, 골대 근처로 패스 성공
   - **Unsuccessful**: 중앙 또는 수비 지역에서 패스 실패
3. **시간적 맥락 중요**: 이전 액션들의 시퀀스가 마지막 패스 위치 예측에 중요

---

## 현재 피처 구성 (38개)

### 1. Categorical Features (7개)

마지막 액션 및 시퀀스 정보를 범주형으로 인코딩

| 피처명 | 설명 |
|--------|------|
| `last_result` | **핵심!** 마지막 패스의 성공/실패 여부 (Successful/Unsuccessful) |
| `last_zone_x` | 마지막 패스 시작 위치의 x 구역 (Defensive/Middle/Attacking) |
| `last_zone_y` | 마지막 패스 시작 위치의 y 구역 (Top/Center/Bottom) |
| `last_2_types` | 마지막 2개 액션의 타입 시퀀스 (예: "Carry_Pass") |
| `last_2_results` | 마지막 2개 액션의 결과 시퀀스 (예: "Successful_Successful") |
| `last_3_types` | 마지막 3개 액션의 타입 시퀀스 |
| `last_3_results` | 마지막 3개 액션의 결과 시퀀스 |

### 2. Episode Aggregations (7개)

에피소드 전체의 통계적 특징

| 피처명 | 설명 |
|--------|------|
| `episode_length_excl_last` | 에피소드 길이 (마지막 액션 제외) |
| `episode_mean_x` | 에피소드 전체 액션의 평균 x좌표 |
| `episode_std_x` | 에피소드 전체 액션의 x좌표 표준편차 |
| `episode_mean_y` | 에피소드 전체 액션의 평균 y좌표 |
| `episode_std_y` | 에피소드 전체 액션의 y좌표 표준편차 |
| `home_action_ratio` | 홈팀 액션 비율 |
| `success_rate_excl_last` | 에피소드 전체 성공률 (마지막 제외) |

### 3. Action Type Ratios (5개)

에피소드 내 액션 타입별 비율

| 피처명 | 설명 |
|--------|------|
| `ratio_pass` | Pass 액션 비율 |
| `ratio_carry` | Carry 액션 비율 |
| `ratio_recovery` | Recovery 액션 비율 |
| `ratio_interception` | Interception 액션 비율 |
| `ratio_duel` | Duel 액션 비율 |

### 4. Temporal Spatial Features (12개)

최근 N개 액션의 공간적 패턴

| 피처명 | 설명 |
|--------|------|
| `last_2_mean_x` | 최근 2개 액션의 평균 x좌표 |
| `last_2_mean_y` | 최근 2개 액션의 평균 y좌표 |
| `last_3_mean_x` | 최근 3개 액션의 평균 x좌표 |
| `last_3_mean_y` | 최근 3개 액션의 평균 y좌표 |
| `last_5_mean_x` | 최근 5개 액션의 평균 x좌표 |
| `last_5_std_x` | 최근 5개 액션의 x좌표 표준편차 |
| `last_5_mean_y` | 최근 5개 액션의 평균 y좌표 |
| `last_5_std_y` | 최근 5개 액션의 y좌표 표준편차 |
| `last_2_mean_movement` | 최근 2개 액션의 평균 이동 거리 |
| `last_3_mean_movement` | 최근 3개 액션의 평균 이동 거리 |
| `last_5_mean_movement` | 최근 5개 액션의 평균 이동 거리 |
| `last_5_std_movement` | 최근 5개 액션의 이동 거리 표준편차 |

### 5. Last Action Features (7개)

마지막 패스 액션의 직접적인 특징

| 피처명 | 설명 |
|--------|------|
| `last_start_x` | 마지막 패스 시작 x좌표 |
| `last_start_y` | 마지막 패스 시작 y좌표 |
| `last_is_home` | 마지막 패스가 홈팀 액션인지 여부 |
| `dist_to_goal` | 마지막 패스 시작 위치에서 골(105, 34)까지 거리 |
| `angle_to_goal` | 마지막 패스 시작 위치에서 골까지 각도 (degree) |
| `x_progression` | 에피소드 동안 x축 진행도 (first → second_to_last) |
| `y_progression` | 에피소드 동안 y축 진행도 (first → second_to_last) |

---

## 피처 엔지니어링 히스토리

### 제거된 피처 (총 19개)

**초기 문제 피처 제거 (15개)**:
- Target Encoding (7개): team_success_rate, team_mean_start_x/end_x, player_success_rate, player_mean_start_x/end_x, player_mean_movement
  - 이유: Test set에 없는 team/player ID → Cold Start 문제
- 시간 피처 (5개): time_min, time_max, episode_duration, period_progress, period_time_remaining, is_first_half
  - 이유: 공간 예측과 약한 상관관계
- 기타 (3개): last_period, n_teams, n_players
  - 이유: 예측에 무의미한 정보

**최적화 단계 제거 (4개 추가)**:
- Tier 1 (9개): last_type, n_pass, home_actions, n_carry, n_recovery, n_interception, n_duel, n_successful_excl_last, n_unsuccessful_excl_last
  - 이유: 완벽한 중복 (ratio로 계산 가능) 또는 zero variance
- Tier 2 (9개): last_2/3_std_x, last_2/3_std_y, last_2/3_std_movement, last_2/3/5_mean_time_delta
  - 이유: 통계적 불안정 (자유도 부족) 및 시간 피처 약한 상관

### 최종 결과

- **초기**: 72개 피처
- **1차 제거 후**: 57개 피처
- **2차 최적화 후**: **38개 피처** (현재)
- **제거율**: 47% 감소

---

## 모델링 전략

### 현재 사용 모델

1. **TabPFN 2.5** (주력)
   - Prior-data Fitted Network
   - In-context learning 방식
   - GPU 가속 지원
   - 피처 수 증가 시 성능 저하 → 38개로 최적화

2. **LightGBM** (검증용)
   - Gradient Boosting
   - 빠른 학습 속도
   - 피처 중요도 분석 가능

### 핵심 설계 원칙

1. **데이터 누수 방지**: 마지막 액션(예측 대상)의 end_x, end_y를 피처 생성에 절대 사용하지 않음
2. **시간적 맥락 강조**: last_2/3/5 시퀀스로 최근 패턴 캡처
3. **공간적 특징 우선**: 시간 피처보다 공간(좌표, 거리, 각도) 피처에 집중
4. **Successful/Unsuccessful 구분**: last_result를 핵심 피처로 유지

---

## 파일 구조

```
/workspace/
├── feature_engineering_improved.py  # 38개 피처 생성 코드
├── tabpfn_improved.py              # TabPFN 학습 코드
├── train_lgb.py                    # LightGBM 학습 코드
├── X_train_improved.csv            # 학습 피처 (15,428 × 38)
├── y_train_improved.csv            # 학습 타겟 (15,428 × 2)
├── X_test_improved.csv             # 테스트 피처 (2,414 × 38)
└── submission_*.csv                # 제출 파일
```

---

## 성능 지표

### 검증 성능 (LightGBM, 38 features)

- **MAE (end_x)**: 9.86
- **MAE (end_y)**: 10.51
- **Euclidean Distance**: 16.14

### 기대 효과

- 피처 최적화로 모델 노이즈 감소
- TabPFN attention mechanism 효율화
- 과적합 위험 감소
- 학습 속도 향상
