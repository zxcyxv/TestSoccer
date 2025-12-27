# 데이터셋 구조 분석

## 📋 Overview

이 데이터셋은 **축구 경기의 이벤트 데이터**를 기반으로 **각 에피소드의 마지막 액션의 종료 위치(end_x, end_y)를 예측**하는 회귀 문제입니다.

### 핵심 태스크
- **Input**: 에피소드 내의 모든 액션 시퀀스 (마지막 액션의 end 좌표 제외)
- **Output**: 마지막 액션의 end_x, end_y 좌표 (회귀 예측)

---

## 📁 파일 구조

```
open_track1/
├── train.csv                      # 학습 데이터 (356,721 actions)
├── test.csv                       # 테스트 인덱스 파일 (2,414 episodes)
├── test/                          # 테스트 에피소드별 상세 데이터
│   ├── 153363/
│   │   ├── 153363_1.csv
│   │   ├── 153363_2.csv
│   │   └── ...
│   └── .../
├── sample_submission.csv          # 제출 형식 예시
└── data_description.xlsx          # 데이터 설명 (한글)
```

---

## 📊 데이터 상세 분석

### 1. train.csv

**Shape**: (356,721, 15)

**Columns**:
| Column | Type | Description | Notes |
|--------|------|-------------|-------|
| `game_id` | int64 | 경기 고유 ID | 198개의 고유 게임 |
| `period_id` | int64 | 전/후반 구분 | 1=전반, 2=후반 |
| `episode_id` | int64 | 에피소드 ID (게임 내) | 1부터 시작, 게임당 평균 78개 |
| `time_seconds` | float64 | period 시작 후 경과 시간(초) | 0~3614초 |
| `team_id` | int64 | 액션 수행 팀 ID | 12개 팀 |
| `player_id` | int64 | 액션 수행 선수 ID | 446명 |
| `action_id` | int64 | 경기 내 이벤트 순서 | 0부터 시작 |
| `type_name` | object | 액션 종류 | 26가지 타입 (Pass, Carry, Shot 등) |
| `result_name` | object | 액션 결과 | 8가지 (Successful, Unsuccessful 등) |
| `start_x` | float64 | 액션 시작 X 좌표 | 0~105 (FIFA 표준 규격) |
| `start_y` | float64 | 액션 시작 Y 좌표 | 0~68 |
| `end_x` | float64 | 액션 종료 X 좌표 | **예측 타겟 (테스트 세트)** |
| `end_y` | float64 | 액션 종료 Y 좌표 | **예측 타겟 (테스트 세트)** |
| `is_home` | bool | 홈 팀 여부 | True/False |
| `game_episode` | object | 게임_에피소드 통합 ID | "{game_id}_{episode_id}" 형식 |

**핵심 통계**:
- 총 액션 수: 356,721
- 고유 에피소드 수: **15,435** (학습 데이터)
- 고유 게임 수: 198
- 게임당 평균 에피소드 수: ~78 (min=58, max=110)
- 에피소드당 평균 액션 수: ~23 (min=1, max=270)
- Missing values: `result_name` 컬럼에 140,254개 (39.3%)
  - Carry, Recovery 등의 액션은 성공/실패 개념이 없음

**액션 타입 분포** (Top 10):
| type_name | Count | Percentage |
|-----------|-------|------------|
| Pass | 178,582 | 50.1% |
| Carry | 82,046 | 23.0% |
| Recovery | 27,352 | 7.7% |
| Interception | 11,088 | 3.1% |
| Duel | 8,734 | 2.4% |
| Tackle | 8,138 | 2.3% |
| Throw-In | 6,801 | 1.9% |
| Clearance | 6,563 | 1.8% |
| Intervention | 6,038 | 1.7% |
| Block | 3,983 | 1.1% |

**좌표 시스템**:
- 105 x 68 그리드 (FIFA 표준 축구장 규격)
- **모든 팀이 왼쪽→오른쪽 방향으로 공격하도록 통일** (L->R attack normalization)
- X축: 0(왼쪽 골라인) ~ 105(오른쪽 골라인)
- Y축: 0(위쪽 터치라인) ~ 68(아래쪽 터치라인)

---

### 2. test.csv

**Shape**: (2,414, 3)

**Columns**:
| Column | Type | Description |
|--------|------|-------------|
| `game_id` | int64 | 경기 ID |
| `game_episode` | object | 에피소드 통합 ID |
| `path` | object | 해당 에피소드 데이터 파일 경로 |

**특징**:
- 총 2,414개의 에피소드 (예측 대상)
- 30개의 고유 게임
- 각 에피소드의 상세 액션 데이터는 `path`에 지정된 CSV 파일에 저장

**예시**:
```
game_id    game_episode       path
153363     153363_1          ./test/153363/153363_1.csv
153363     153363_2          ./test/153363/153363_2.csv
```

---

### 3. test/{game_id}/{game_episode}.csv

각 테스트 에피소드의 상세 액션 데이터

**구조**: train.csv와 동일한 15개 컬럼

**핵심 차이점**:
- **마지막 액션의 `end_x`, `end_y`가 `NaN`으로 표시됨**
- 이것이 바로 우리가 예측해야 할 타겟 값

**예시** (153363_1.csv의 마지막 액션):
```
action_id  type_name  start_x    start_y    end_x  end_y
66         Pass       57.801450  9.203664   NaN    NaN
```

---

### 4. sample_submission.csv

**Shape**: (2,414, 3)

**Columns**:
| Column | Type | Description |
|--------|------|-------------|
| `game_episode` | object | 에피소드 ID |
| `end_x` | float64 | 예측할 X 좌표 |
| `end_y` | float64 | 예측할 Y 좌표 |

**제출 형식**:
```csv
game_episode,end_x,end_y
153363_1,52.5,34.2
153363_2,48.3,29.7
...
```

**기준 예측값**: 모든 값이 (50.0, 50.0) - 필드 중앙

---

## 🎯 에피소드(Episode) 개념

### 정의
> **공이 라인 밖으로 나가기 전까지 진행된 연속적인 플레이 단위**

### 특징
1. 각 에피소드는 **여러 개의 액션(action)**으로 구성
2. 에피소드 내에서 팀 소유권이 바뀔 수 있음 (is_home 변경)
3. 에피소드는 다음과 같은 이벤트로 종료:
   - 공이 터치라인/골라인 밖으로 나감
   - 골 발생
   - 프리킥/코너킥 등 세트피스 상황

### 에피소드 예시 (126283_1)
```
Actions: 49개
Duration: 0.667초 ~ 124.367초 (약 2분)
Teams: 주로 홈팀(True) 공격, 어웨이팀(False) 수비
Last action: Pass (Successful) - end_x=97.134, end_y=41.793
```

---

## 🔍 데이터 품질 이슈

### 1. Missing Values
- `result_name`: 140,254개 (39.3%)
  - 정상: Carry, Recovery, Intervention 등은 성공/실패 개념이 없음
  - 처리: NaN을 별도 카테고리로 처리하거나 "Not Applicable" 라벨링

### 2. 시간 순서 불일치
- `action_id`와 `time_seconds` 순서가 일부 불일치
- 데이터 수집 과정에서 일부 이벤트가 삭제됨
- **권장**: `action_id` 기준으로 정렬

### 3. Test 데이터 특이사항
- 마지막 액션의 `end_x`, `end_y`만 NaN
- 나머지 모든 액션은 완전한 정보 제공
- **이것이 예측 타겟**

---

## 📈 모델링 전략

### Task Type
**Multi-output Regression** (end_x, end_y 동시 예측)

### Input Features (가능한 접근)

#### 1. Episode-level Aggregation (에피소드 집계 특징)
- 에피소드 내 액션 개수
- 평균/최소/최대 좌표
- 팀별 액션 비율
- 액션 타입 분포
- 성공률
- 에피소드 지속 시간
- 마지막 N개 액션의 패턴

#### 2. Sequence-level Features (시퀀스 특징)
- 시계열 모델 활용 (LSTM, Transformer)
- 전체 액션 시퀀스 입력
- 마지막 액션의 컨텍스트 학습

#### 3. Spatial Features (공간 특징)
- 필드 위치 기반 구역 분할
- 마지막 액션의 start 좌표
- 이동 벡터 패턴
- 골문과의 거리/각도

### Baseline 접근
1. **Simple Aggregation + TabPFN**
   - 각 에피소드를 하나의 행으로 집계
   - TabPFN 2.5로 빠른 베이스라인 구축

2. **Last Action Features**
   - 마지막 액션의 start_x, start_y
   - 마지막 액션의 type, result
   - 직전 N개 액션의 통계

---

## 🎲 평가 지표 (예상)

문서에 명시되지 않았으나, 일반적인 좌표 예측 문제의 평가 지표:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **Euclidean Distance** (예측 좌표와 실제 좌표 간 거리)

---

## 📌 중요 발견사항

### 1. 테스트 데이터의 마지막 액션
- 모든 테스트 에피소드에서 **마지막 액션의 end 좌표가 NaN**
- 이는 **의도적인 설계**로, 이 값을 예측하는 것이 목표

### 2. 좌표 정규화
- 모든 데이터가 이미 L->R 공격 방향으로 정규화됨
- 홈/어웨이 구분 없이 일관된 좌표계 사용

### 3. 에피소드 독립성
- 각 에피소드는 독립적인 샘플
- 에피소드 간 연결성 고려 불필요

### 4. 데이터 크기
- Train: 15,435 episodes
- Test: 2,414 episodes
- **TabPFN 2.5의 최대 샘플 수(50,000)보다 작음** → 직접 사용 가능!

---

## 🚀 다음 단계

1. ✅ 데이터 구조 이해
2. 🔄 EDA (탐색적 데이터 분석)
   - 좌표 분포 시각화
   - 액션 타입별 end 좌표 패턴
   - 에피소드 길이와 타겟의 관계
3. 🔄 Feature Engineering
   - Episode aggregation features
   - Last action features
   - Spatial features
4. 🔄 TabPFN 2.5 Baseline
   - 간단한 집계 특징으로 빠른 베이스라인
   - 성능 평가
5. 🔄 Advanced Modeling
   - Sequence models (LSTM/Transformer)
   - Ensemble methods
   - Post-processing (좌표 경계 처리)

---

## 📝 참고사항

### 데이터 출처
- K리그 (한국 프로축구 리그) 이벤트 데이터
- StatsBomb 형식의 이벤트 데이터 구조

### 좌표계
- FIFA 표준 경기장: 105m x 68m
- 모든 좌표는 미터 단위 추정

### 데이터 기간
- data_description.xlsx에 따르면 2024시즌 데이터로 추정
