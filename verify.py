"""공개 집계로 시도별 검출 수, 판정 단계와 점수 예측 오차를 확인한다."""
from csv import DictReader
from math import isclose
from pathlib import Path

DATA = Path(__file__).resolve().parent / "results"


def read(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


def check(test, reason):
    if not test:
        raise ValueError(reason)


def phase():
    metrics = read("phase-metrics")
    groups = {(r["seed"], r["train"]): r for r in metrics}
    paired = read("support-counts")
    check(len(groups) == len(metrics) == 6, "시드·학습 조합")
    check(sorted(r["seed"] for r in paired) == ["2026", "2027", "2028"], "시드 누락")
    for pair in paired:
        seed = pair["seed"]
        both, old, new, neither = (int(pair[k]) for k in
                                   ("both", "male_only", "augmented_only", "neither"))
        check(min(both, old, new, neither) >= 0 and both + old + new + neither == 64, "쌍 비교")
        print(f"{seed} 새 검출 {new}, 이전에만 검출 {old}")
        for arm, expected in (("men", both + old), ("augmented", both + new)):
            x = groups[seed, arm]
            n, hit, hand, visible, all_three = map(int, (x["attempts"], x["overlap"],
                x["both_hand"], x["visible_landing"], x["all_three"]))
            check(0 <= all_three <= hand <= hit == expected <= n == 64, "경계 판정")
            check(all_three <= visible == 53 and 0 <= int(x["matched_hand_frames"])
                  <= int(x["known_hand_frames"]) == 220, "판독 가능 범위")
            check(int(x["false_hand_frames"]) >= 0, "잘못된 양성 프레임 수")
            print(f"  {arm:9} 겹침 {hit}/{n}, 접촉·이탈 {hand}/{n}, "
                  f"세 시점 {all_three}/{visible} (착지 판독 가능)")


def scores():
    groups = read("score-errors")
    check({r["timing"]: int(r["attempts"]) for r in groups} == {"complete": 14, "imputed": 5}
          and len(groups) == 2, "시도 수와 결측 분리")
    models = ("mean", "landing", "multi_phase")
    for label in ("all", "complete", "imputed"):
        rows = [r for r in groups if label == "all" or r["timing"] == label]
        n = sum(int(r["attempts"]) for r in rows)
        errors = {k: sum(float(r[k + "_abs_sum"]) for r in rows) / n for k in models}
        print(f"n={n:2} 평균 / 기울기 / 기울기+시간 MAE", *(f"{v:.3f}" for v in errors.values()))
        if label == "all":
            deltas = {k: errors[k] - errors["mean"] for k in models[1:]}
    bands = read("uncertainty")
    check(len(bands) == 2 and {r["model"] for r in bands} == set(deltas), "대조군")
    for r in bands:
        d = deltas[r["model"]]
        check(isclose(d, float(r["delta_mae_vs_training_mean"]), abs_tol=1e-9), "MAE 차이")
        check(float(r["p025"]) < float(r["p975"]) and int(r["athletes"]) == 12
              and int(r["iterations"]) == 10000, "구간 메타데이터")
        # 재표집 단위인 선수별 기록은 공개하지 않으므로 저장된 경곗값을 읽는다.
        print(f"{r['model']} 평균 대비 Δ {d:+.4f}, 저장 구간 "
              f"[{float(r['p025']):+.4f}, {float(r['p975']):+.4f}]")


def pilots():
    rows = read("brightness")
    check(len(rows) == 2 and len(read("pose-models")) == 3, "보조 실험 개수")
    for r in rows:
        check(int(r["attempts"]) == 5 and int(r["held_out_folds"]) == 4, "밝기 실험")
        print(f"밝기 실험 {r['model']} MAE {float(r['mae']):.3f}")
    for r in read("pose-models"):
        n = sum(int(r[k]) for k in ("pose_available", "timing_only", "mean_fallback"))
        check(n == int(r["attempts"]) == 10, "자세 입력 사용 범위")
        check(int(r["shared_stage_n"]) == 4, "세 모델의 공통 관측 시도 수")
        print(f"자세 비교 {r['pose_model']} MAE {float(r['mae']):.3f}, "
              f"공통 4시도 {float(r['shared_stage_mae']):.3f}, 평균 대체 {r['mean_fallback']}/{n}")


if __name__ == "__main__":
    phase()
    scores()
    pilots()
