# -*- coding: utf-8 -*-
"""
CARDORA GRADING - 카테고리별 자가학습(라벨 없는 이상치 학습) 엔진
--------------------------------------------------------------------
카드 종류(게임/세트: pokemon, onepiece, digimon, nikke, sports ...)별로
'정품의 인쇄 서명' 분포를 처리할 때마다 자동으로 쌓아 "정상"을 스스로 학습하고,
새 카드가 그 분포를 벗어나면(특히 인쇄 망점이 약하면) 가품 의심으로 플래그한다.

핵심(정직하게):
  - 라벨(정품/가품) 없이 되는 "자동학습"은 여기까지다 — 카테고리별 '정상 기준'을 익혀
    이상치를 걸러내는 것. 정품/가품을 확정하는 지도학습 딥러닝은 라벨 데이터가 쌓인 뒤의 일.
  - 그러므로 기준을 깨끗이 하려면 '검증된 정품'만 학습에 넣어야 한다(--genuine). 가품을
    정상으로 학습시키면 기준이 오염된다.
  - 이것도 결국 '걸러서 사람 2차 검수'로 보내는 필터다. 통과를 확정하지 않는다.

저장: learn_profiles/<category>.json  (게임 종류가 늘면 파일이 자동으로 생긴다)
특징: result['authenticity']에서 뽑는 게임 무관 인쇄 서명 — peak_ratio/print_reg/detail/saturation
"""
import os
import sys
import json
import time
import numpy as np

PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "learn_profiles")
FEATURES = ["peak_ratio", "print_reg", "detail", "saturation"]
LOWER_BAD = {"peak_ratio", "print_reg", "detail"}  # 낮을수록 가품 의심(망점 약함·뭉개짐)
MIN_SAMPLES = 8          # 이보다 적으면 "학습중" — 아직 판단 안 함
MAX_SAMPLES = 300        # 카테고리당 최근 N개만 보관
MIN_RES_CONF = 60        # 해상도 신뢰도 낮은 측정은 기준에 넣지 않음(오염 방지)


def _profile_path(category):
    return os.path.join(PROFILE_DIR, "%s.json" % str(category).strip().lower())


def load_profile(category):
    try:
        with open(_profile_path(category), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"category": str(category).strip().lower(), "samples": [], "updated": None}


def save_profile(p):
    os.makedirs(PROFILE_DIR, exist_ok=True)
    p["samples"] = p["samples"][-MAX_SAMPLES:]
    p["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(_profile_path(p["category"]), "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=2)


def features_from_result(result):
    """grade_card() 결과에서 학습용 인쇄 서명 특징 + 신뢰도를 뽑는다."""
    a = result.get("authenticity", {}) if result else {}
    feats = {k: float(a.get(k, 0.0)) for k in FEATURES}
    feats["res_conf"] = float(a.get("res_conf", 0.0))
    return feats


def record(category, feats, trusted=True):
    """정품(검증된) 카드의 특징을 카테고리 기준에 추가. 해상도 낮거나 미검증이면 건너뜀.
    반환: (추가됨?, 사유/표본수)."""
    if not trusted:
        return False, "미검증(정품 확인된 카드만 학습)"
    if feats.get("res_conf", 0) < MIN_RES_CONF:
        return False, "해상도 신뢰도 낮음 — 매크로/스캐너로 재촬영 후 학습"
    p = load_profile(category)
    p["samples"].append({k: feats[k] for k in FEATURES})
    save_profile(p)
    return True, len(p["samples"])


def _stats(samples):
    """표본에서 특징별 로버스트 통계(median, MAD) 계산."""
    out = {}
    for k in FEATURES:
        v = np.array([s[k] for s in samples], dtype=float)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) + 1e-6
        out[k] = (med, mad)
    return out


def screen(category, feats):
    """새 카드 특징을 카테고리 학습 기준과 비교해 이상치(가품 의심)를 가린다.
    반환 dict: {status, level, fake_prob, note, n, z(특징별 로버스트 z)}.
    level은 재현율 우선(걸러서 2차 검수): 조금만 벗어나도 주의, 많이 벗어나면 의심."""
    p = load_profile(category)
    n = len(p["samples"])
    if n < MIN_SAMPLES:
        return {"status": "learning", "level": "학습중", "fake_prob": None, "n": n,
                "note": "이 카테고리는 아직 학습 표본이 %d개뿐입니다(최소 %d). 검증된 정품을 더 학습시키세요."
                        % (n, MIN_SAMPLES), "z": {}}

    if feats.get("res_conf", 100) < MIN_RES_CONF:
        return {"status": "low_res", "level": "판정보류", "fake_prob": None, "n": n,
                "note": "해상도가 낮아 학습 기준과 비교할 수 없습니다. 매크로/스캐너로 재촬영하세요.", "z": {}}

    st = _stats(p["samples"])
    z = {}
    worst_low = 0.0   # 가장 심한 '낮은 쪽' 이탈(가품 방향)
    for k in FEATURES:
        med, mad = st[k]
        zk = (feats[k] - med) / (1.4826 * mad)
        z[k] = round(zk, 2)
        if k in LOWER_BAD and zk < worst_low:
            worst_low = zk

    sev = -worst_low   # 양수, 클수록 의심
    fake_prob = float(max(0.0, min(0.95, (sev - 1.0) / 3.0)))
    if sev >= 2.5:
        level = "의심"; note = "AI 검품 결과 부적합 — 학습된 정품 기준에서 크게 벗어남(가품 의심). 2차 검수 시 자세히 살펴봐야 될 것 같습니다."
    elif sev >= 1.5:
        level = "주의"; note = "AI 검품 결과 일부 지표가 정품 기준을 벗어남 — 2차 검수 시 자세히 살펴봐야 될 것 같습니다."
    else:
        level = "양호"; note = "AI 검품 결과 학습된 정품 기준 범위이나 2차 검수 필요."
    return {"status": "ok", "level": level, "fake_prob": round(fake_prob, 2),
            "n": n, "note": note, "z": z}


def record_result(category, result, trusted=True):
    return record(category, features_from_result(result), trusted=trusted)


def screen_result(category, result):
    return screen(category, features_from_result(result))


# 진위 레벨 심각도 순위(작을수록 의심). worst = min(rank).
RANK = {"의심": 0, "주의": 1, "판정보류": 2, "학습중": 3, "양호": 4}


def list_categories():
    """학습 프로필이 있는 카테고리 이름 목록(표본 많은 순)."""
    try:
        files = [f[:-5] for f in os.listdir(PROFILE_DIR) if f.endswith(".json")]
    except OSError:
        return []
    def n(c):
        return len(load_profile(c)["samples"])
    return sorted(files, key=n, reverse=True)


def verdict(category, result):
    """규칙형(grader) 진위 + 카테고리 학습기준을 합친 최종 진위.
    학습기준이 성숙(status=='ok')하면 주신호로 승격하되, '걸러내기' 원칙상 둘 중 더 의심스러운
    쪽을 최종 채택한다(학습기준이 규칙형의 플래그를 조용히 해제하지 않음 — 재현율 안전)."""
    rule = (result.get("authenticity") or {}) if result else {}
    rule_level = rule.get("level", "판정보류")
    out = {"level": rule_level, "note": rule.get("note", ""), "source": "규칙형",
           "rule_level": rule_level, "learned": None}
    if category:
        sc = screen_result(category, result)
        out["learned"] = sc
        if sc["status"] == "ok":
            if RANK.get(sc["level"], 4) <= RANK.get(rule_level, 4):
                out.update(level=sc["level"], note=sc["note"], source="학습기준")
            else:
                out["source"] = "규칙형(학습기준은 정상범위 — 과검출일 수 있음)"
    return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _grade_file(path):
    import cv2
    import grader
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit("이미지를 열 수 없습니다: %s" % path)
    return grader.grade_card(img)


def _selftest():
    """합성 데이터로 학습→이상치 판정 로직 검증(이미지/폰트 불필요)."""
    cat = "__selftest__"
    try:
        os.remove(_profile_path(cat))
    except OSError:
        pass
    rng = np.random.default_rng(0)
    # 정품 기준: 망점 피크 ~4.0, print_reg ~84, detail ~70
    for _ in range(40):
        record(cat, {"peak_ratio": 4.0 + rng.normal(0, 0.3),
                     "print_reg": 84 + rng.normal(0, 4),
                     "detail": 70 + rng.normal(0, 5),
                     "saturation": 120 + rng.normal(0, 8),
                     "res_conf": 100})
    good = screen(cat, {"peak_ratio": 4.1, "print_reg": 85, "detail": 72, "saturation": 121, "res_conf": 100})
    fake = screen(cat, {"peak_ratio": 1.4, "print_reg": 12, "detail": 20, "saturation": 90, "res_conf": 100})
    few = screen("__empty__", {"peak_ratio": 4, "print_reg": 84, "detail": 70, "saturation": 120, "res_conf": 100})
    assert good["level"] == "양호", good
    assert fake["level"] == "의심", fake
    assert few["status"] == "learning", few
    os.remove(_profile_path(cat))
    print("selftest OK — 정품:양호 / 망점없는가품:의심 / 표본부족:학습중")


def _usage():
    print("사용법:\n"
          "  python learn.py add <카테고리> <이미지> [--genuine]   # 검증된 정품을 기준에 학습(--genuine 필수)\n"
          "  python learn.py screen <카테고리> <이미지>            # 학습 기준과 비교해 가품 의심 스크리닝\n"
          "  python learn.py stats <카테고리>                      # 학습된 기준 보기\n"
          "  python learn.py selftest                             # 로직 자체 검증(이미지 불필요)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        _usage(); sys.exit(0)
    cmd = args[0]
    if cmd == "selftest":
        _selftest()
    elif cmd == "stats" and len(args) >= 2:
        p = load_profile(args[1]); n = len(p["samples"])
        print("카테고리 %s — 표본 %d개 (갱신 %s)" % (p["category"], n, p.get("updated")))
        if n:
            for k, (med, mad) in _stats(p["samples"]).items():
                print("  %-11s 중앙값 %.2f ± MAD %.2f" % (k, med, mad))
    elif cmd == "add" and len(args) >= 3:
        trusted = "--genuine" in args
        r = _grade_file(args[2])
        ok, info = record_result(args[1], r, trusted=trusted)
        print(("학습됨" if ok else "학습 안 함") + " — " + str(info)
              + ("" if trusted else "  (정품이면 --genuine 붙이세요)"))
    elif cmd == "screen" and len(args) >= 3:
        r = _grade_file(args[2])
        res = screen_result(args[1], r)
        print("[%s] %s" % (res["level"], res["note"]))
        if res.get("z"):
            print("  이탈도(z):", res["z"], " 표본", res["n"], "개")
    else:
        _usage()
