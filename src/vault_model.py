"""도마 단계 검출을 판독 범위와 대조하고 별도로 수행점수(E)를 추정한다."""

import argparse
from dataclasses import dataclass
from numbers import Integral

import numpy as np

Window = tuple[int, int]


@dataclass(frozen=True)
class Review:
    """AI 보조 판독 구간. 프레임 번호는 0부터 시작하며 양 끝을 포함한다."""

    contact: Window
    release: Window
    landing: Window | None = None  # 발이 가려져 판독할 수 없으면 None

    def __post_init__(self):
        windows = [self.contact, self.release]
        if self.landing is not None:
            windows.append(self.landing)
        for window in windows:
            if not isinstance(window, tuple) or len(window) != 2:
                raise ValueError("판독 구간에는 시작과 끝이 모두 필요합니다.")
            lo, hi = window
            if not (isinstance(lo, Integral) and isinstance(hi, Integral) and 0 <= lo <= hi):
                raise ValueError("판독 구간의 시작과 끝을 확인하세요.")
        if int(self.release[0]) - int(self.contact[1]) < 2:
            raise ValueError("접촉과 이탈 사이에 확실한 손 지지 프레임이 필요합니다.")
        if self.landing is not None and self.landing[0] <= self.release[1]:
            raise ValueError("착지 구간은 이탈 구간 뒤에 있어야 합니다.")

    def check_length(self, size: int):
        if (self.landing or self.release)[1] >= size:
            raise ValueError("판독 구간이 입력 프레임 수를 초과합니다.")


@dataclass(frozen=True)
class Assessment:
    """검출 프레임과 범위 밖 거리(프레임). 음수는 조기, 양수는 지연이다."""

    contact: int | None
    release: int | None
    landing: int | None
    contact_gap: int | None
    release_gap: int | None
    landing_gap: int | None
    matched_frames: int

    @property
    def hand_overlap(self) -> bool:
        return self.matched_frames > 0

    @property
    def both_hand(self) -> bool:
        return self.contact_gap == self.release_gap == 0

    @property
    def all_three(self) -> bool:
        return self.both_hand and self.landing_gap == 0


def _gap(frame: int | None, window: Window | None) -> int | None:
    if frame is None or window is None:
        return None
    lo, hi = window
    return frame - max(lo, min(frame, hi))


def assess(phases, review: Review) -> Assessment:
    """순서가 보장된 프레임별 단계열을 평가한다. 경로 검출 실패는 None.

    0은 지지 전, 1은 손 지지, 2는 제2비행, 3은 착지 후다.
    첫 3을 발 착지 추정값으로 삼고, 마지막 1의 다음 프레임을 이탈로 삼는다.
    """
    if phases is None:
        return Assessment(None, None, None, None, None, None, 0)
    path = np.asarray(phases)
    if (path.ndim != 1 or not np.isin(path, [0, 1, 2, 3]).all()
            or np.any(path[1:] < path[:-1])):
        raise ValueError("0~3으로 구성된 비감소 단계열이 필요합니다.")
    review.check_length(len(path))
    start, stop, after = map(int, np.searchsorted(path, [1, 2, 3]))
    contact = start if start < stop else None
    release = stop if contact is not None and stop < len(path) else None
    landing = after if after < len(path) else None

    # 접촉·이탈 후보 자체는 확실한 지지 프레임에서 제외한다.
    interior = path[review.contact[1] + 1:review.release[0]]
    return Assessment(
        contact, release, landing,
        _gap(contact, review.contact), _gap(release, review.release),
        _gap(landing, review.landing), int(np.count_nonzero(interior == 1)),
    )


def time_features(review: Review, timestamps_s, angle_deg: float) -> tuple[float, float, float]:
    """회복 시 몸통 기울기(도), 판독 기반 손 지지·제2비행 기간 중간값(ms).

    프레임별 표시 시각(초)을 사용한다. 검출 모델의 출력은 입력하지 않는다.
    """
    times = np.asarray(timestamps_s, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("프레임 시각은 유한한 값으로 계속 증가해야 합니다.")
    review.check_length(len(times))

    def midpoint(start: Window, end: Window) -> float:
        shortest = round(float(times[end[0]] - times[start[1]]) * 1000, 3)
        longest = round(float(times[end[1]] - times[start[0]]) * 1000, 3)
        return round((shortest + longest) / 2, 4)

    support = midpoint(review.contact, review.release)
    flight = midpoint(review.release, review.landing) if review.landing else np.nan
    return angle_deg, support, flight


def predict_scores(train, scores, test) -> dict[str, np.ndarray]:
    """학습 평균, 착지 특징 1개, 착지·시간 특징 3개로 각각 E를 예측한다.

    두 행렬의 각 행은 time_features의 반환 순서를 따른다. 각도가 판독된
    시도만 사용하며, 대회와 선수가 겹치지 않도록 호출 전에 분리한다.
    """
    x = np.asarray(train, dtype=float)
    z = np.asarray(test, dtype=float)
    y = np.asarray(scores, dtype=float)
    for matrix in (x, z):
        if matrix.ndim != 2 or matrix.shape[1] != 3 or not len(matrix):
            raise ValueError("각 입력은 한 행 이상인 3열 행렬이어야 합니다.")
        if np.isinf(matrix).any() or np.isnan(matrix[:, :2]).any():
            raise ValueError("제2비행 기간만 NaN으로 비워 둘 수 있습니다.")
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("학습 행마다 유한한 점수 하나가 필요합니다.")
    if np.isnan(x[:, 2]).all():
        raise ValueError("학습 표본에 제2비행 기간 관측값이 없습니다.")

    # 대체와 표준화의 기준은 학습 표본에서만 구한다.
    medians = np.nanmedian(x, axis=0)
    x = np.where(np.isnan(x), medians, x)
    z = np.where(np.isnan(z), medians, z)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    x, z = (x - center) / scale, (z - center) / scale

    baseline = y.mean()
    estimates = {"mean": np.full(len(z), baseline)}
    for name, count in (("landing", 1), ("multi_phase", 3)):
        # 단위행렬을 덧붙여 Ridge(α=1)를 최소제곱으로 푼다. 절편은 규제하지 않는다.
        design = np.vstack([x[:, :count], np.eye(count)])
        response = np.concatenate([y - baseline, np.zeros(count)])
        weights = np.linalg.lstsq(design, response, rcond=None)[0]
        estimates[name] = baseline + z[:, :count] @ weights
    return estimates


def demo():
    """가상의 한 시도와 별도 합성 학습 표본으로 두 계산을 실행한다."""
    ref = Review((1, 2), (5, 6), (21, 22))
    path = [0] * 2 + [1] * 4 + [2] * 14 + [3] * 5
    result = assess(path, ref)
    print("Synthetic demo", result)
    print(f"overlap={result.hand_overlap}, both_hand={result.both_hand}, all_three={result.all_three}")

    features = time_features(ref, np.arange(len(path)) / 25, angle_deg=17)
    train = [[8, 180, 720], [13, 160, 680], [20, 140, np.nan], [27, 180, 600]]
    predictions = predict_scores(train, [9.1, 8.8, 8.2, 7.9], [features])
    print("Features (deg, ms, ms)", features)
    for mode, estimate in predictions.items():
        print(f"{mode} E = {estimate[0]:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="합성 예시 실행")
    if parser.parse_args().demo:
        demo()
    else:
        parser.print_help()
