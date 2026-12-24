# 도마 분석 실행 안내

[프로젝트 개요](../README.md) · [실험 기록](experiments.md)

저장소 루트에서 실행한다. Python 3.12 환경에서 확인했다.

## 1. 저장된 실험 확인

```bash
python verify.py
```

표준 라이브러리만 사용한다. 원자료 다운로드와 모델 학습은 하지 않는다.

| 파일 | 확인하는 값 |
|:---|:---|
| [support-counts.csv](../results/support-counts.csv) | 두 모델이 함께 검출, 한쪽만 검출, 모두 놓친 시도의 합과 양쪽 검출 수 |
| [phase-metrics.csv](../results/phase-metrics.csv) | 앞 표와 일치하는 겹침 건수, 두 시점 및 세 시점의 판정 범위, 프레임 단위 집계 |
| [score-errors.csv](../results/score-errors.csv) | 절대오차 합과 표본 수로 전체 19시도와 두 하위 집단의 MAE 재계산 |
| [uncertainty.csv](../results/uncertainty.csv) | 평균 방식 대비 오차 차이 대조와 저장된 재표집 구간 확인 |
| [brightness.csv](../results/brightness.csv) · [pose-models.csv](../results/pose-models.csv) | 별도 실험의 표본 수와 관측·대체 건수 점검, 저장된 오차 표시 |

주 실험에서 겹침 4/64 → 23/64, 두 시점 0/64 → 10/64, 세 시점 0/53 → 5/53이 출력된다. 점수 예측 19시도의 MAE는 학습 평균, 기울기, 기울기와 시간 순서로 0.239, 0.242, 0.266점이다.

## 2. 합성 입력으로 코드 실행

별도 가상환경을 만들려면 `python -m venv .venv`를 실행한다. Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`, macOS와 Linux에서는 `source .venv/bin/activate`로 활성화한다. 다음 명령은 활성화한 환경을 기준으로 한다.

```bash
python -m pip install -r requirements.txt
python src/motion.py --demo
python src/vault_model.py --demo
python -m unittest discover -s tests
```

- [motion.py](../src/motion.py)는 사각형이 이동하는 합성 영상 13프레임에서 `(13, 272)` 특징 행렬을 만든다. 이어서 별도로 정의한 여섯 프레임의 예시 확률에서 개별 최댓값 경로 `0 2 1 1 2 3`을 순서를 지키는 `0 0 1 1 2 3`으로 바꾼다. 두 예시는 독립적이다. OpenCV가 없으면 영상 특징 계산과 그 테스트를 생략한다.
- [vault_model.py](../src/vault_model.py)는 25 fps 가상 시도의 손 접촉·이탈 오차 0, 착지 오차 −1프레임을 계산한다. 별도의 합성 학습 자료로 세 가지 E점수 예측도 실행한다. 화면에 나오는 합성 점수는 연구 결과가 아니다.

## 함수 입력

`describe`는 시간순의 uint8 회색조 프레임 배열을 받는다. `window_features`는 각 프레임에 대응하는 윤곽과 이동 행렬을 받는다. `ordered_path`는 별도로 준비한 T×4 단계 확률을 사용한다. 실제 MLP의 적합과 경기 영상에서 확률을 추론하는 단계는 공개 범위에서 제외했다.

`Review`의 접촉·이탈·착지 범위는 0부터 세며 양 끝이 포함된다. 착지 판독이 없으면 None을 사용한다. `assess`는 단계열을, `time_features`는 판독 구간과 초 단위 프레임 시각을 받는다. `predict_scores`의 열 순서는 몸통 기울기(도), 손 지지 시간(ms), 제2비행 시간(ms)이다. 제2비행 결측에는 NaN을 사용한다. 선수와 대회가 겹치지 않도록 분할하는 일은 호출자가 맡는다.

원본 경기 영상, 사람별 관절 좌표, 개별 채점표, 외부 모델 가중치는 포함하지 않는다. 여기서 얻을 수 있는 결과는 집계표에 근거한 검산과 공개용 핵심 절차의 동작 확인까지다.
