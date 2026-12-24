"""도마 영상의 특징 계산과 단계 순서 최적화를 각각 시연한다.

입력은 시간순 uint8 회색조 프레임과 별도로 주어진 4단계 확률이다.
특징에서 확률을 추정하는 학습 모델과 실제 영상은 포함하지 않는다.
"""

import argparse

import numpy as np


def _pool(*maps):
    """채널별로 80×96 영역을 4행 3열로 나눠 행 우선 순서로 평균을 낸다."""
    cells = np.stack(maps).reshape(len(maps), 4, 20, 3, 32)
    return cells.mean(axis=(2, 4)).ravel()


def describe(frames):
    """(T, 높이, 폭) → 윤곽 (T, 24), 직전 프레임 대비 이동 (T, 50)."""
    import cv2

    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.dtype != np.uint8 or not frames.size:
        raise ValueError("비어 있지 않은 uint8 회색조 프레임 묶음이 필요합니다.")

    edges = np.empty((len(frames), 24), dtype=np.float32)
    shifts = np.zeros((len(frames), 50), dtype=np.float32)
    previous = None
    for t, frame in enumerate(frames):
        small = cv2.resize(frame, (128, 96), interpolation=cv2.INTER_AREA)
        center = small[8:-8, 16:-16].copy()
        gradients = [cv2.Sobel(center, cv2.CV_32F, x, 1 - x) for x in (1, 0)]
        edges[t] = _pool(*np.abs(gradients)) / 255
        if previous is not None:
            flow = cv2.calcOpticalFlowFarneback(
                previous, center, None, pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
            # 화면 전체의 중앙 이동량을 빼고 좌우 크기, 아래, 위, 속력을 요약한다.
            drift = np.median(flow, axis=(0, 1))
            x, y = np.moveaxis(flow - drift, -1, 0)
            shifts[t, :48] = _pool(abs(x), y.clip(min=0), (-y).clip(min=0), np.hypot(x, y))
            shifts[t, 48:] = abs(drift[0]), drift[1]
        previous = center
    return edges, shifts


def window_features(edges, shifts, speed=1.0):
    """중심 전후 6칸에서 윤곽 3개와 세 구간씩 평균한 이동 4개를 합친다."""
    edges, shifts = np.asarray(edges), np.asarray(shifts)
    if edges.ndim != 2 or not edges.size or edges.shape[1] != 24 or shifts.shape != (len(edges), 50):
        raise ValueError("같은 길이의 (T, 24), (T, 50) 특징이 필요합니다.")
    if speed not in (0.5, 0.75, 1.0):
        raise ValueError("지원 배속은 0.5, 0.75, 1.0입니다.")

    count = len(edges)
    offsets = np.floor(np.arange(-6, 7) * speed + 0.5).astype(int)
    at = (np.arange(count)[:, None] + offsets).clip(0, count - 1)
    parts = [edges[at[:, k]] for k in (0, 6, 12)]
    for k in range(0, 12, 3):
        start, end = at[:, k:k+3], at[:, k+1:k+4]
        # 저속 재생 또는 양 끝에서 동일 프레임을 다시 쓰면 이동량은 0이다.
        movement = np.where((end > start)[..., None], shifts[end], 0)
        parts.append(movement.mean(axis=1))
    return np.hstack(parts).astype(np.float32)


def ordered_path(probabilities):
    """(T, 4) 확률에서 로그 확률의 합이 가장 큰 비감소 단계열을 구한다.

    0 손 지지 전, 1 손 지지, 2 제2비행, 3 착지 후. 단계 생략을 허용한다.
    1이 있으면 그 구간에서 적어도 한 번은 원시 argmax가 1이어야 한다.
    동점이면 1이 짧은 경로를 택한다. 로그 계산의 확률 하한은 1e-12다.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or not len(p) or p.shape[1] != 4:
        raise ValueError("한 프레임 이상인 (T, 4) 배열이 필요합니다.")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("각 행의 확률은 음이 아닌 유한한 값이며 합이 1이어야 합니다.")

    # 상태는 (단계, 손 지지 근거 충족 여부). 미충족 상태에서는 1을 벗어날 수 없다.
    scores = {(0, True): (0.0, 0)}
    history = []
    for row in p:
        costs = np.log(row.clip(min=1e-12))
        hand = row.argmax() == 1
        next_scores, parents = {}, {}
        for state in sorted(scores):
            phase, valid = state
            score, penalty = scores[state]
            for target in range(phase, 4 if valid else 2):
                verified = target != 1 or hand or (phase == 1 and valid)
                key = (target, verified)
                candidate = (score + costs[target], penalty - int(target == 1))
                if key not in next_scores or candidate > next_scores[key]:
                    next_scores[key] = candidate
                    parents[key] = state
        scores = next_scores
        history.append(parents)

    best = max((s for s in sorted(scores) if s[1]), key=scores.get)
    path = np.empty(len(p), dtype=int)
    for t in range(len(p) - 1, -1, -1):
        path[t] = best[0]
        best = history[t][best]
    return path


def demo():
    frames = np.zeros((13, 96, 128), dtype=np.uint8)
    for t, frame in enumerate(frames):
        left = 28 + 4 * t
        frame[32:48, left:left+16] = 255
    try:
        edges, shifts = describe(frames)
    except ModuleNotFoundError as exc:
        if exc.name != "cv2":
            raise
        print("OpenCV 미설치로 합성 영상 특징 계산을 생략합니다.")
    else:
        print("합성 영상 특징 행렬", window_features(edges, shifts).shape)

    p = np.array([[.9, .04, .04, .02], [.4, .1, .45, .05], [.1, .8, .05, .05],
                  [.04, .9, .04, .02], [.05, .05, .8, .1], [.02, .03, .05, .9]])
    print("영상과 독립적인 예시 확률의 프레임별 판정", p.argmax(axis=1))
    print("순서 제약 적용 후", ordered_path(p))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="합성 입력으로 두 단계 시연")
    if parser.parse_args().demo:
        demo()
    else:
        parser.print_help()
