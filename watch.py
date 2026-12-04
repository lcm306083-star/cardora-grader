# -*- coding: utf-8 -*-
"""
CARDORA - 스캔 폴더 자동 그레이딩 워처
--------------------------------------------------
스캔본을 'inbox' 폴더에 떨구면 자동으로:
  1) 상태 그레이딩(등급+항목별)      [grader]
  2) 진위 스크리닝(+학습기준)        [grader + learn]
  3) 카드 자동식별(이름/세트/번호/시세) [identify]  (종류 지정 시)
→ 결과를 out 폴더에 JSON + results.csv 한 줄로 저장하고, 처리한 스캔은 done 폴더로 옮긴다.

설계(ponytail): 새 의존성 없음(폴링 방식, watchdog 불필요). 한 스캔=한 장(앞/뒤 페어링은
스캐너 출력형식이 정해지면 파일명 규칙으로 추가). 등급별·회사별 시세(PSA10=$ 등)는 무료
소스가 없어 여기선 '미감정 raw 시세'(tcgplayer 등)까지만. 등급별 시세는 PriceCharting 등
유료 소스 연결 시 price 칸을 교체.
"""
import os
import sys
import csv
import json
import time
import shutil

import cv2
import numpy as np
import grader
import learn
import graded_price
try:
    import identify
except Exception:
    identify = None

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
CSV_COLS = ["time", "file", "card", "set", "number", "rarity", "raw_price",
            "cardora_grade", "grade_name", "graded_est", "centering", "corners", "edges",
            "surface", "print", "authenticity", "confidence", "id_conf"]


def _imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def grade_one(path, category=None):
    """한 장 스캔 → 그레이딩 + 진위 + (종류 지정 시) 식별 결과 레코드."""
    img = _imread(path)
    if img is None:
        return {"file": os.path.basename(path), "error": "이미지 열기 실패"}
    g = grader.grade_card(img)
    s = g["subs"]

    # 진위: 규칙형 + (학습기준 성숙 시) 승격
    v = learn.verdict(category, g)

    ident = None
    if category and identify is not None:
        try:
            ident = identify.identify(category, path)
        except Exception as e:
            ident = {"error": str(e)}

    best = (ident or {}).get("best") or {}
    price = best.get("price")
    raw_val = price[1] if price else None
    graded_est = graded_price.estimate_compact(raw_val, g["display_grade"])
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file": os.path.basename(path),
        "card": best.get("name"),
        "set": best.get("set"),
        "number": best.get("number") or best.get("passcode"),
        "rarity": best.get("rarity"),
        "raw_price": (f"{price[1]} ({price[0]})" if price else None),
        "graded_est": graded_est,
        "cardora_grade": g["display_grade"],
        "grade_name": g["grade_name"],
        "centering": s["CENTERING"], "corners": s["CORNERS"], "edges": s["EDGES"],
        "surface": s["SURFACE"], "print": s["PRINT"],
        "authenticity": v["level"],
        "confidence": g["centering"].get("score"),  # 참고용
        "id_conf": (ident or {}).get("confidence"),
    }
    rec["_full"] = {"grade": {k: g[k] for k in ("display_grade", "grade_name", "subs")},
                    "authenticity": {"level": v["level"], "note": v["note"], "source": v["source"]},
                    "identify": {k: (ident or {}).get(k) for k in ("confidence", "ocr", "best")} if ident else None,
                    "graded_estimate": graded_price.estimate_lines(raw_val, g["display_grade"])}
    return rec


def _append_csv(csv_path, rec):
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(rec)


def save_outputs(rec, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(rec["file"])[0]
    with open(os.path.join(out_dir, base + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec.get("_full", {}), f, ensure_ascii=False, indent=2)
    _append_csv(os.path.join(out_dir, "results.csv"), rec)


def _summary(rec):
    if rec.get("error"):
        return f"  ✗ {rec['file']}: {rec['error']}"
    card = rec["card"] or "(미식별)"
    price = rec["raw_price"] or "-"
    est = f" · 추정 {rec['graded_est']}" if rec.get("graded_est") else ""
    return (f"  ✓ {rec['file']}: 등급 {rec['cardora_grade']}({rec['grade_name']}) "
            f"· 진위 {rec['authenticity']} · {card} · raw {price}{est}")


def process_folder(inbox, out_dir, done_dir, category=None, move=True):
    """inbox의 이미지들을 한 번 처리."""
    files = [f for f in sorted(os.listdir(inbox))
             if f.lower().endswith(IMG_EXT)] if os.path.isdir(inbox) else []
    n = 0
    for f in files:
        path = os.path.join(inbox, f)
        try:
            rec = grade_one(path, category)
            save_outputs(rec, out_dir)
            print(_summary(rec))
            n += 1
            if move:
                os.makedirs(done_dir, exist_ok=True)
                shutil.move(path, os.path.join(done_dir, f))
        except Exception as e:
            print(f"  ✗ {f}: 처리 실패 {e}")
    return n


def watch(inbox, out_dir, done_dir, category=None, interval=3.0):
    print(f"[CARDORA 자동 그레이딩] 감시 시작: {inbox}  (종류: {category or '식별안함'}, {interval}s 주기)")
    print(f"  결과: {out_dir}\\results.csv  ·  처리완료 이동: {done_dir}")
    os.makedirs(inbox, exist_ok=True)
    try:
        while True:
            process_folder(inbox, out_dir, done_dir, category)
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n중지했습니다.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="CARDORA 스캔 폴더 자동 그레이딩")
    ap.add_argument("inbox", nargs="?", default="inbox", help="스캔을 떨구는 폴더")
    ap.add_argument("--out", default="out", help="결과 폴더")
    ap.add_argument("--done", default="done", help="처리완료 스캔 이동 폴더")
    ap.add_argument("--game", default="", help="식별할 종류(pokemon/yugioh/onepiece/digimon). 생략 시 식별 안 함")
    ap.add_argument("--once", action="store_true", help="한 번만 처리하고 종료(감시 안 함)")
    ap.add_argument("--no-move", action="store_true", help="처리한 스캔을 done으로 옮기지 않음")
    ap.add_argument("--interval", type=float, default=3.0)
    a = ap.parse_args()
    if a.once:
        cnt = process_folder(a.inbox, a.out, a.done, a.game or None, move=not a.no_move)
        print(f"완료: {cnt}장 처리.")
    else:
        watch(a.inbox, a.out, a.done, a.game or None, a.interval)
