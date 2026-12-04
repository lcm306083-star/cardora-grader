# -*- coding: utf-8 -*-
"""
CARDORA GRADING - AI 카드 상태 분석 엔진
--------------------------------------------------
카드 이미지를 입력받아 다음을 자동 분석한다.
  1) 카드 검출 및 원근 보정 (perspective warp)
  2) CENTERING  - 좌우/상하 여백 및 중심 정렬
  3) CORNERS    - 네 모서리 백화/손상
  4) EDGES      - 테두리 백화/찍힘
  5) SURFACE    - 스크래치/오염/결함
  6) PRINT      - 인쇄 선명도(보조)
그리고 CARDORA 12단계 등급 체계(1~10 / PRISTINE / ERROR)로 매핑한다.

주의: 이것은 전문 평가자를 보조하는 1차 자동 스크리닝 도구이다.
사업계획서의 방침대로 최종 판정은 전문 평가자가 수행한다.
"""

import cv2
import numpy as np


# ----------------------------------------------------------------------
# 1. 카드 검출 + 원근 보정
# ----------------------------------------------------------------------
def _order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]      # top-right
    rect[3] = pts[np.argmax(d)]      # bottom-left
    return rect


def _card_mask(small):
    """카드(전경) 마스크 생성.
    배경 밝기와 무관하게(어두운 책상·흰 종이·컬러 매트 모두) 동작하도록,
    이미지 '테두리 픽셀'로 배경색을 추정하고 그 색과 다른 영역을 카드로 분리한다."""
    h, w = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    # 가장자리 스트립으로 배경색(중앙값) 추정 — 밝든 어둡든 무관
    b = max(3, int(min(h, w) * 0.035))
    border = np.concatenate([
        lab[:b, :].reshape(-1, 3), lab[-b:, :].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    # 배경 자체의 산포(노이즈)를 고려한 적응형 임계값
    spread = float(np.linalg.norm(np.median(np.abs(border - bg), axis=0)))
    thr = max(20.0, spread * 3.0 + 12.0)

    dist = np.linalg.norm(lab - bg, axis=2)          # 각 픽셀의 배경색 거리
    mask = (dist > thr).astype(np.uint8) * 255

    # 배경색 기반이 부실하면(전경이 너무 적거나 거의 전체) 밝기/채도 기반으로 보완
    frac = float((mask > 0).mean())
    if frac < 0.12 or frac > 0.97:
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        S = hsv[:, :, 1]; Vb = cv2.GaussianBlur(hsv[:, :, 2], (7, 7), 0)
        tv, _ = cv2.threshold(Vb, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        alt = cv2.bitwise_or((Vb > max(tv * 0.6, 40)).astype(np.uint8) * 255,
                             (S > 55).astype(np.uint8) * 255)
        if abs(float((alt > 0).mean()) - 0.5) < abs(frac - 0.5):
            mask = alt

    # 잡음 제거 + 구멍 메우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8), iterations=2)

    # 가장 큰 전경을 볼록껍질(convex hull)로 채워 카드 전체 포함 → 잘림 방지
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) > 0.10 * h * w:
            hull = cv2.convexHull(c)
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, [hull], -1, 255, -1)
            mask = filled
    return mask


def _trim_bg(warped, max_frac=0.03):
    """워프 후 가장자리에 남은 어두운 배경 조각(sliver)을 잘라낸다.
    배경 = 매우 어둡고(V낮음) 무채색(S낮음)이면서 '균일'한 스트립.
    카드의 검은/어두운 테두리는 보통 인접 구조로 인해 분산이 커서 보존된다(잘림 방지)."""
    h, w = warped.shape[:2]
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    V = hsv[:, :, 2]; S = hsv[:, :, 1]

    def is_bg(vs, ss):
        # 균일(std 낮음)한 매우 어두운 무채색 스트립만 배경으로 간주 → 카드 테두리 보존
        return np.median(vs) < 42 and np.median(ss) < 45 and np.std(vs) < 20

    t = 0
    while t < int(h * max_frac) and is_bg(V[t, :], S[t, :]):
        t += 1
    b = h - 1
    while b > h - 1 - int(h * max_frac) and is_bg(V[b, :], S[b, :]):
        b -= 1
    l = 0
    while l < int(w * max_frac) and is_bg(V[:, l], S[:, l]):
        l += 1
    r = w - 1
    while r > w - 1 - int(w * max_frac) and is_bg(V[:, r], S[:, r]):
        r -= 1
    if b - t > h * 0.5 and r - l > w * 0.5:
        return warped[t:b + 1, l:r + 1]
    return warped


def _card_box_gradient(small):
    """카드의 물리적 경계를 '그라디언트 투영'으로 추정한 축정렬 박스(4점) 반환.
    색상이 배경과 비슷한 밝은 풀아트 카드(흰 배경 위 흰 카드 등)에서도 강건하다.
    카드 좌우 세로 에지는 세로 그라디언트(gx)가 열 전체에서 강하고,
    상하 가로 에지는 gy가 행 전체에서 강한 성질을 이용한다."""
    h, w = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).sum(axis=0)   # 열별 세로에지 에너지
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).sum(axis=1)   # 행별 가로에지 에너지

    def peak(prof, lo, hi):
        lo = max(0, lo); hi = min(len(prof), hi)
        if hi - lo < 2:
            return lo
        return lo + int(np.argmax(prof[lo:hi]))

    L = peak(gx, int(w * 0.02), int(w * 0.42)); R = peak(gx, int(w * 0.58), int(w * 0.98))
    T = peak(gy, int(h * 0.02), int(h * 0.42)); B = peak(gy, int(h * 0.58), int(h * 0.98))
    if (R - L) < w * 0.45 or (B - T) < h * 0.45:
        return None
    return np.array([[L, T], [R, T], [R, B], [L, B]], dtype="float32")


def _box_is_cardlike(box):
    """박스(4점)가 카드 비율(세로 긴 직사각형, 약 1.2~1.65)인지 검사."""
    xs = box[:, 0]; ys = box[:, 1]
    bw = xs.max() - xs.min(); bh = ys.max() - ys.min()
    if bw < 5 or bh < 5:
        return False
    ar = max(bw, bh) / min(bw, bh)
    return 1.15 <= ar <= 1.75


def detect_card(img, target_h=1000, pad=0.02, margin=0.04):
    """카드를 전경 분리 후 원근 보정하고, 카드 주위에 깨끗한 여백(margin)을 추가한다.
    → 카드가 프레임 가장자리에 붙지 않아 잘려 보이지 않고, card_box 검출로 정확한 센터링 가능.
    반환: (warped, info)  info={detected, touches_border, coverage}
    touches_border=True 면 원본 사진에서 카드가 이미 잘렸을 가능성(재촬영 권장)."""
    h, w = img.shape[:2]
    scale = 1000.0 / max(h, w)
    if scale < 1:
        small = cv2.resize(img, None, fx=scale, fy=scale)
    else:
        # 이미 작은 이미지는 축소하지 않음 → 좌표 환산 계수도 1.0이어야 박스가 줄지 않는다
        small = img.copy(); scale = 1.0
    sh, sw = small.shape[:2]
    area_img = sh * sw
    info = {"detected": False, "touches_border": False, "coverage": 0.0}

    box = None
    mask = _card_mask(small)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mbox = None; mcov = 0.0
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c); mcov = float(area / area_img)
        if area > 0.12 * area_img:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                mbox = approx.reshape(4, 2).astype("float32")
            else:
                mbox = cv2.boxPoints(cv2.minAreaRect(c)).astype("float32")

    if mbox is not None and mcov >= 0.45 and _box_is_cardlike(mbox):
        # 색상 박스가 충분히 크고 카드 비율 → 채택(원근 보정 유지)
        box = mbox; info["coverage"] = mcov
    else:
        # 밝은 배경/유사색 풀아트 카드 → 그라디언트 에지로 축정렬 박스 추정
        gbox = _card_box_gradient(small)
        if gbox is not None and _box_is_cardlike(gbox):
            box = gbox
            xs = gbox[:, 0]; ys = gbox[:, 1]
            info["coverage"] = float((xs.max() - xs.min()) * (ys.max() - ys.min()) / area_img)
        elif mbox is not None and _box_is_cardlike(mbox):
            box = mbox; info["coverage"] = mcov
        # 둘 다 신뢰 불가 → box=None → 아래에서 원본 전체 사용(절대 잘리지 않음)

    if box is None:
        # 검출 실패 → 원본 전체 사용(잘림 없음), 촬영 경고
        warped = img.copy(); info["touches_border"] = True; info["coverage"] = 1.0
    else:
        # 카드가 사진 가장자리에 닿았는지(원본에서 잘렸는지) 확인
        m = max(2, int(0.012 * max(sh, sw)))
        touch = ((box[:, 0] < m) | (box[:, 0] > sw - m) |
                 (box[:, 1] < m) | (box[:, 1] > sh - m)).any()
        info["touches_border"] = bool(touch) or info["coverage"] > 0.93

        # 바깥으로 pad 확장 → 모서리 잘림 방지 (여분 배경은 _trim_bg가 제거)
        ctr = box.mean(axis=0)
        box = ctr + (box - ctr) * (1.0 + pad)
        box = box / scale
        rect = _order_points(box)
        (tl, tr, br, bl) = rect
        wA = np.linalg.norm(br - bl); wB = np.linalg.norm(tr - tl)
        hA = np.linalg.norm(tr - br); hB = np.linalg.norm(tl - bl)
        cw = int(max(wA, wB)); ch = int(max(hA, hB))
        if cw < 20 or ch < 20:
            warped = img.copy(); info["touches_border"] = True
        else:
            dst = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (cw, ch), borderValue=(20, 20, 24))
            warped = _trim_bg(warped)
            info["detected"] = True

    if warped.shape[1] > warped.shape[0]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    # 카드 주위에 깨끗한 균일 여백 추가 → 잘려 보이지 않고 센터링 검출에 여유 확보
    if margin > 0:
        b = int(min(warped.shape[:2]) * margin)
        warped = cv2.copyMakeBorder(warped, b, b, b, b, cv2.BORDER_CONSTANT, value=(18, 18, 22))
    hh, ww = warped.shape[:2]
    r = target_h / hh
    warped = cv2.resize(warped, (max(1, int(ww * r)), target_h))
    return warped, info


# 카드가 기울어져 들어오면(촬영/검출 폴백) 외곽선 기준으로 똑바로 세운다.
# 외곽(물리 카드) 기준이라 진짜 미스컷(내부 프레임만 틀어짐)은 보정되지 않고 그대로 감점된다.
DESKEW_MIN_DEG = 0.4      # 이 이상 기울면 회전 보정
RETAKE_TILT_DEG = 8.0     # 이 이상이면 보정 대신 재촬영 경고


def _card_angle(card, bg_thr=40):
    """카드 이미지에서 '카드(밝음) vs 균일 여백(어두움)'을 분리해 외곽 회전각(도)을 구한다.
    반환: [-45,45] 범위 각도(0=똑바름). 검출 실패 시 0."""
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(gray, bg_thr, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.2 * card.shape[0] * card.shape[1]:
        return 0.0
    ang = cv2.minAreaRect(c)[2]
    # minAreaRect 각도는 버전/변 선택에 따라 0~90 → 똑바른 카드 기준 [-45,45]로 정규화
    if ang > 45:
        ang -= 90
    elif ang < -45:
        ang += 90
    return float(ang)


def _deskew_card(card, info):
    """기울어진 카드를 외곽 기준으로 똑바로 세운다. 너무 심하면 재촬영 플래그."""
    ang = _card_angle(card)
    a = abs(ang)
    if a >= RETAKE_TILT_DEG:
        info["retake"] = True
        info["retake_note"] = "카드가 너무 기울어졌습니다. 카드를 똑바로 맞춰 다시 촬영해 주세요."
        return card, info
    if a >= DESKEW_MIN_DEG:
        h, w = card.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        card = cv2.warpAffine(card, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 18, 22))
        info["deskewed_deg"] = round(ang, 1)
    return card, info


# ----------------------------------------------------------------------
# 2. 센터링 측정 (테두리 색 전이 방식)
# ----------------------------------------------------------------------
def centering_grade_from_ratio(r):
    """worst side 대칭비(0~1) -> 센터링 등급. 1.0=50/50 완벽."""
    if r >= 0.90:  return 10      # ~52/48 이내
    if r >= 0.818: return 9       # 55/45
    if r >= 0.70:  return 8       # ~59/41
    if r >= 0.60:  return 7       # ~62/38
    if r >= 0.50:  return 6       # ~67/33
    if r >= 0.43:  return 5       # 70/30
    if r >= 0.33:  return 4       # 75/25
    if r >= 0.25:  return 3       # 80/20
    if r >= 0.18:  return 2
    return 1


def _predict_standard_grades(worst_larger):
    """센터링(치우친 쪽 %)만으로 업계 관용 허용오차 기준별 예상 등급을 추정.
    특정 감정기관과 무관한 중립 참고값 — 관대/표준/엄격 3단 기준."""
    w = worst_larger
    def lenient():   # 관대 (55/45 → 최고)
        for thr, g in [(55,"10"),(60,"9"),(65,"8"),(70,"7"),(75,"6"),(80,"5"),(85,"4")]:
            if w <= thr: return g
        return "3"
    def standard():  # 표준 (52/48 → 최고)
        for thr, g in [(52,"10"),(55,"9.5"),(60,"9"),(65,"8"),(70,"7"),(78,"6")]:
            if w <= thr: return g
        return "5"
    def strict():    # 엄격 (50/50 → 최고)
        for thr, g in [(51,"10"),(53,"9.5"),(57,"9"),(62,"8.5"),(67,"8"),(72,"7")]:
            if w <= thr: return g
        return "6"
    return {"관대": lenient(), "표준": standard(), "엄격": strict()}


def _predict_house_grades(worst_larger):
    """센터링(치우친 쪽 %) 기준 PSA·BECKETT(BGS)·CGC 예상 등급(참고 추정치).
    각 사의 공개된 센터링 허용오차 경향을 근사한 값이며, 각 감정기관의 공식 결과와 무관하다."""
    w = worst_larger
    def tbl(rows, default):
        for thr, g in rows:
            if w <= thr:
                return g
        return default
    # PSA(앞면 55/45→10, 비교적 관대) / BGS(50/50 근접 요구, 엄격) / CGC(53/47→10)
    psa = tbl([(55,"10"),(60,"9"),(65,"8"),(70,"7"),(75,"6"),(80,"5")], "4")
    bgs = tbl([(50,"10"),(55,"9.5"),(58,"9"),(63,"8.5"),(68,"8"),(73,"7")], "6")
    cgc = tbl([(53,"10"),(58,"9.5"),(62,"9"),(67,"8"),(72,"7"),(78,"6")], "5")
    return {"PSA": psa, "BGS": bgs, "CGC": cgc}


def build_centering(left, right, top, bottom, w, h, card_box=None):
    """상/하/좌/우 여백 폭 + 카드 외곽 박스로 센터링 결과 dict 구성.
    card_box=(cx0,cy0,cx1,cy1) 미지정 시 이미지 전체를 카드로 간주."""
    if card_box is None:
        card_box = (0, 0, w, h)
    cx0, cy0, cx1, cy1 = [int(v) for v in card_box]
    left = max(int(left), 1); right = max(int(right), 1)
    top = max(int(top), 1);   bottom = max(int(bottom), 1)
    lr = min(left, right) / max(left, right)
    tb = min(top, bottom) / max(top, bottom)
    worst = min(lr, tb)
    grade = centering_grade_from_ratio(worst)
    lp = left / (left + right) * 100; rp = 100 - lp
    tp = top / (top + bottom) * 100;  bp = 100 - tp
    worst_larger = max(max(lp, rp), max(tp, bp))
    return {
        "left": left, "right": right, "top": top, "bottom": bottom,
        "lr_ratio": lr, "tb_ratio": tb,
        "lr_pct": f"{lp:.0f}/{rp:.0f}", "tb_pct": f"{tp:.0f}/{bp:.0f}",
        "lr_exact": f"{lp:.1f}% | {rp:.1f}%", "tb_exact": f"{tp:.1f}% | {bp:.1f}%",
        "l_pct": lp, "r_pct": rp, "t_pct": tp, "b_pct": bp,
        "house": _predict_standard_grades(worst_larger),
        "graders": _predict_house_grades(worst_larger),
        "score": int(round(worst * 100)), "grade": grade,
        "inner": (cx0 + left, cy0 + top, cx1 - right, cy1 - bottom),
        "card_box": (cx0, cy0, cx1, cy1),
    }


def _scan_line(prof, Vp, Sp, n, thr):
    """1D 라인에서 (카드 외곽 lo,hi) 및 (내부 프레임 전이 a,b)를 검출.
    내부 프레임은 '색 임계'가 아니라 '카드 가장자리에서 안쪽으로 첫 강한 색변화(그라디언트) 선'으로 찾는다.
    → 노란+빨강 다중 테두리, 홀로/풀아트, 테두리색이 아트와 비슷한 카드에서도 한쪽만 틀어지지 않는다.
    색 에지가 약하면 기존 색 임계 방식으로 폴백."""
    vth = max(55.0, float(np.percentile(Vp, 92)) * 0.40)
    cardline = (Vp > vth) | (Sp > 50)
    idx = np.where(cardline)[0]
    if len(idx) < n * 0.25:
        lo, hi = int(n * 0.02), n - 1 - int(n * 0.02)
    else:
        lo, hi = int(idx.min()), int(idx.max())
    span = max(hi - lo, 10)
    guard = max(2, int(span * 0.012))          # 카드 바깥 가장자리(cut edge) 그라디언트 건너뛰기
    mid = (lo + hi) // 2

    # 위치별 색 변화량(그라디언트) — 인쇄된 프레임 선은 뚜렷한 피크
    grad = np.sqrt((np.diff(prof, axis=0) ** 2).sum(axis=1)).astype(np.float32)
    if len(grad) >= 5:
        k = np.array([1, 2, 3, 2, 1], np.float32); k /= k.sum()
        grad = np.convolve(grad, k, mode="same")
    base = float(np.median(grad[lo:hi])) if hi > lo else 1.0
    gthr = max(2.5, base * 1.8)                 # 유의미한 프레임 선 임계(배경 대비)
    maxb = max(int(span * 0.03), int(span * 0.20))  # 테두리 탐색 최대폭(span의 20%)

    def first_edge(start, direction):
        """start에서 direction(+1/-1)으로 maxb 이내, 첫 '강한 국소피크'를 서브픽셀로 반환."""
        best = None
        for step in range(maxb):
            i = start + direction * step
            if i <= lo or i >= hi:
                break
            g = grad[i]
            if g >= gthr and g >= grad[i - 1] and g >= grad[i + 1]:
                p = float(i)
                y0, y1, y2 = grad[i - 1], grad[i], grad[i + 1]   # 포물선 서브픽셀
                den = 2.0 * (y0 - 2 * y1 + y2)
                if abs(den) > 1e-6:
                    p += (y0 - y2) / den
                best = p; break
        return best

    a = first_edge(lo + guard, +1)
    b = first_edge(hi - guard, -1)

    # 폴백: 에지가 약해 못 찾으면 기존 색 임계 방식
    if a is None or b is None:
        refw = max(4, int(span * 0.012))
        lo_s = min(lo + guard, mid - 1); hi_s = max(hi - guard, mid + 1)
        ref_lo = np.median(prof[lo_s:lo_s + refw], axis=0)
        ref_hi = np.median(prof[max(hi_s - refw, lo_s):hi_s + 1], axis=0)
        if a is None:
            for i in range(lo_s, mid):
                if np.linalg.norm(prof[i] - ref_lo) > thr:
                    a = i; break
            if a is None: a = lo + int(span * 0.06)
        if b is None:
            for i in range(hi_s, mid, -1):
                if np.linalg.norm(prof[i] - ref_hi) > thr:
                    b = i; break
            if b is None: b = hi - int(span * 0.06)
    return lo, hi, a, b


def measure_centering(card, thr=18.0):
    """카드 외곽 → 내부 프레임 여백을 측정. 카드 주위 배경 여백이 있어도 정확.
    반환 dict에 card_box(외곽)와 inner(내부 프레임 절대좌표) 포함."""
    h, w = card.shape[:2]
    blur = cv2.GaussianBlur(card, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    V = hsv[:, :, 2].astype(np.float32); S = hsv[:, :, 1].astype(np.float32)
    bands = [(0.25, 0.45), (0.42, 0.58), (0.55, 0.75)]

    los, his, aas, bbs = [], [], [], []
    for c0, c1 in bands:              # 좌우 (세로 밴드)
        r0, r1 = int(h * c0), int(h * c1)
        prof = lab[r0:r1].mean(0); Vp = V[r0:r1].mean(0); Sp = S[r0:r1].mean(0)
        lo, hi, a, b = _scan_line(prof, Vp, Sp, w, thr)
        los.append(lo); his.append(hi); aas.append(a); bbs.append(b)
    cx0 = int(np.median(los)); cx1 = int(np.median(his))
    il = int(np.median(aas)); ir = int(np.median(bbs))

    tlos, this_, tas, tbs = [], [], [], []
    for c0, c1 in bands:              # 상하 (가로 밴드)
        k0, k1 = int(w * c0), int(w * c1)
        prof = lab[:, k0:k1].mean(1); Vp = V[:, k0:k1].mean(1); Sp = S[:, k0:k1].mean(1)
        lo, hi, a, b = _scan_line(prof, Vp, Sp, h, thr)
        tlos.append(lo); this_.append(hi); tas.append(a); tbs.append(b)
    cy0 = int(np.median(tlos)); cy1 = int(np.median(this_))
    it = int(np.median(tas)); ib = int(np.median(tbs))

    left = il - cx0; right = cx1 - ir; top = it - cy0; bottom = cy1 - ib
    res = build_centering(left, right, top, bottom, w, h, card_box=(cx0, cy0, cx1, cy1))

    # 회전(기울기) 각도: 내부 프레임 4변이 카드 축 대비 얼마나 돌아갔는지 측정
    # 각 밴드에서 검출한 전이 위치의 기울기(slope)로 산정 → 재단/인쇄 회전(miscut) 지표
    bandc = np.array([(c0 + c1) / 2.0 for c0, c1 in bands])
    yc = bandc * h; xc = bandc * w

    def _slope(coord, pos):
        coord = np.asarray(coord, float); pos = np.asarray(pos, float)
        if len(coord) < 2 or np.ptp(coord) < 1.0:
            return 0.0
        return float(np.polyfit(coord, pos, 1)[0])

    sL = _slope(yc, aas); sR = _slope(yc, bbs)   # 좌/우 수직변: dx/dy
    sT = _slope(xc, tas); sB = _slope(xc, tbs)   # 상/하 수평변: dy/dx
    angs = [-np.degrees(np.arctan(sL)), -np.degrees(np.arctan(sR)),
             np.degrees(np.arctan(sT)),  np.degrees(np.arctan(sB))]
    tilt = float(np.median(angs))
    a = abs(tilt)
    res["tilt_deg"] = round(tilt, 1)
    res["tilt_abs"] = round(a, 1)
    res["tilt_note"] = ("정렬 양호" if a < 0.5 else
                        "경미한 회전" if a < 1.5 else
                        "회전 주의(재단·인쇄 각도)")
    # 회전각을 센터링 등급에 반영: 큰 회전(재단 틀어짐)은 감점
    pen = 2 if a >= 3.0 else (1 if a >= 1.5 else 0)
    res["tilt_penalty"] = pen
    if pen:
        res["grade"] = max(1, int(res["grade"]) - pen)
    return res


# ----------------------------------------------------------------------
# 3. 모서리 분석 (백화/손상)
# ----------------------------------------------------------------------
def _silver_frac(outer_line, inner_line, thr=28):
    """가장자리(outer)가 바로 안쪽 테두리(inner)보다 크게 밝은 비율 = 실버링/백화.
    카드 디자인(가장자리 안팎 모두 밝음)은 차등이 작아 제외된다."""
    d = outer_line.astype(np.float32) - inner_line.astype(np.float32)
    return float(((d > thr) & (outer_line.astype(np.float32) > 150)).mean())


def analyze_edges(card):
    h, w = card.shape[:2]
    t = max(3, int(min(h, w) * 0.010))
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    strips = {
        "상": (gray[0:t, :].mean(0),           gray[t:2 * t, :].mean(0)),
        "하": (gray[h - t:h, :].mean(0),        gray[h - 2 * t:h - t, :].mean(0)),
        "좌": (gray[:, 0:t].mean(1),            gray[:, t:2 * t].mean(1)),
        "우": (gray[:, w - t:w].mean(1),        gray[:, w - 2 * t:w - t].mean(1)),
    }
    details = {}
    fracs = []
    for name, (outer, inner) in strips.items():
        wf = _silver_frac(outer, inner)
        fracs.append(wf)
        details[name] = round(wf * 100, 1)
    avg = float(np.mean(fracs))
    score = int(max(0, 100 - avg * 100 * 4.0))   # 가장자리 4% 실버링 → 약 84점
    grade = _score_to_grade(score)
    return {"score": score, "grade": grade, "detail": details,
            "worst": max(details, key=details.get)}


def analyze_corners(card):
    h, w = card.shape[:2]
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    ps = int(min(h, w) * 0.10)              # 코너 존
    t = max(3, int(min(h, w) * 0.010))
    details = {}
    fracs = []
    # 각 코너에서 인접한 두 변(상/하 + 좌/우) 가장자리의 실버링을 차등 측정
    corners = {
        "좌상": [(gray[0:t, 0:ps].mean(0),        gray[t:2 * t, 0:ps].mean(0)),
                 (gray[0:ps, 0:t].mean(1),        gray[0:ps, t:2 * t].mean(1))],
        "우상": [(gray[0:t, w - ps:w].mean(0),     gray[t:2 * t, w - ps:w].mean(0)),
                 (gray[0:ps, w - t:w].mean(1),     gray[0:ps, w - 2 * t:w - t].mean(1))],
        "좌하": [(gray[h - t:h, 0:ps].mean(0),     gray[h - 2 * t:h - t, 0:ps].mean(0)),
                 (gray[h - ps:h, 0:t].mean(1),     gray[h - ps:h, t:2 * t].mean(1))],
        "우하": [(gray[h - t:h, w - ps:w].mean(0), gray[h - 2 * t:h - t, w - ps:w].mean(0)),
                 (gray[h - ps:h, w - t:w].mean(1), gray[h - ps:h, w - 2 * t:w - t].mean(1))],
    }
    for name, pairs in corners.items():
        wf = max(_silver_frac(o, i) for o, i in pairs)
        fracs.append(wf)
        details[name] = round(wf * 100, 1)
    avg = float(np.mean(fracs))
    score = int(max(0, 100 - avg * 100 * 5.0))
    grade = _score_to_grade(score)
    return {"score": score, "grade": grade, "detail": details,
            "worst": max(details, key=details.get)}


# ----------------------------------------------------------------------
# 5. 표면 분석 (스크래치/오염/결함)
# ----------------------------------------------------------------------
# 외부 결함 탐지 모델(로드맵 3단계)을 끼울 자리. 규칙형과 '병행'한다.
# 시그니처: fn(roi_bgr) -> {"defect_frac": float, "mask": bool ndarray(옵션)} | None
# 라벨링된 카드 결함 데이터셋이 모이면 여기에 학습 모델을 연결(규칙형과 max 블렌드).
SURFACE_ML_HOOK = None


def _surface_roi(card, inner):
    """표면 분석 ROI(테두리·여백 제외) 좌표와 잘린 이미지 반환. analyze/overlay 공용."""
    h, w = card.shape[:2]
    if inner:
        x1, y1, x2, y2 = [int(v) for v in inner]
        x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
    else:
        m = int(min(h, w) * 0.10)
        x1, y1, x2, y2 = m, m, w - m, h - m
    if x2 - x1 < 10 or y2 - y1 < 10:
        x1, y1, x2, y2 = 0, 0, w, h
    return (x1, y1, x2, y2), card[y1:y2, x1:x2]


def _surface_masks(roi):
    """표면 결함/오염 마스크와 비율을 한 곳에서 계산(분석·오버레이가 같은 결과를 쓰도록).
    핵심 개선:
      - 반사광(글레어)·과노출·완전암부는 '손상'이 아니며 가짜 스파이크를 만들므로 제외
      - 임계값을 '평균+σ'가 아니라 MAD(중앙값절대편차) 기반으로 → 글레어·홀로에 둔감
      - 오염 임계도 이미지 자체 분포로 적응 → 홀로/다크 카드가 자동 탈락하지 않음"""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    Vv = hsv[:, :, 2]; Ss = hsv[:, :, 1]
    glare = (Vv >= 250) & (Ss <= 40)
    dark = (Vv <= 10)
    valid = ~(glare | dark)
    nvalid = max(int(valid.sum()), 1)
    glare_frac = float(glare.mean())

    # (a) 결함(스크래치/찍힘): 휘도의 강한 국소 이상치(평균+6σ) — 글레어 제외만 추가
    #     (기존 방식이 결함은 잘 걸렀음 — 깨끗한 카드 0.2~0.5%. 바꾸면 미세 아트워크를 오검출)
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_64F, ksize=3))
    lv = lap[valid]
    dthr = float(lv.mean()) + 6.0 * float(lv.std())
    defect_mask = (lap > dthr) & valid
    defect_frac = float(defect_mask.sum()) / nvalid

    # (b) 오염/지문/얼룩: 큰 스케일의 매끈한 편차 — 분포 기준 적응 임계(고주파 무늬 제외)
    big = cv2.GaussianBlur(gray, (0, 0), 21)
    diff = cv2.absdiff(gray, big).astype(np.float32)
    dvv = diff[valid]
    dmed = float(np.median(dvv)); dmad = float(np.median(np.abs(dvv - dmed))) + 1e-6
    bthr = max(45.0, dmed + 9.0 * 1.4826 * dmad)   # ponytail: 최소 45, 분포 넓으면 자동 상향
    blotch_mask = (diff > bthr) & valid
    blotch_frac = float(blotch_mask.sum()) / nvalid

    return {"defect_mask": defect_mask, "blotch_mask": blotch_mask,
            "defect_frac": defect_frac, "blotch_frac": blotch_frac,
            "glare_frac": glare_frac}


def analyze_surface(card, inner=None):
    _, roi = _surface_roi(card, inner)
    if roi.size == 0:
        roi = card
    m = _surface_masks(roi)
    defect_frac = m["defect_frac"]; blotch_frac = m["blotch_frac"]

    # 외부 결함모델(있으면) 병행 — 규칙형과 max 블렌드
    if SURFACE_ML_HOOK:
        try:
            r = SURFACE_ML_HOOK(roi)
            if r and "defect_frac" in r:
                defect_frac = max(defect_frac, float(r["defect_frac"]))
        except Exception:
            pass

    score = int(max(0, 100 - defect_frac * 100 * 5.0 - blotch_frac * 100 * 1.2))
    grade = _score_to_grade(score)
    # 측정 신뢰도: 글레어(반사광)가 많으면 표면 판독 신뢰도↓ → 재촬영 권장 신호
    conf = int(max(20, round(100 - m["glare_frac"] * 100 * 2.5)))
    return {"score": score, "grade": grade,
            "defect_pct": round(defect_frac * 100, 2),
            "blotch_pct": round(blotch_frac * 100, 2),
            "glare_pct": round(m["glare_frac"] * 100, 1),
            "conf": conf}


# ----------------------------------------------------------------------
# 6. 인쇄 선명도 (보조 지표)
# ----------------------------------------------------------------------
def analyze_print(card, inner=None):
    h, w = card.shape[:2]
    if inner:
        x1, y1, x2, y2 = [int(v) for v in inner]
        roi = card[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    else:
        roi = card
    if roi.size == 0:
        roi = card
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lapvar = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gvar = float(gray.var()) + 1e-6
    # 정규화 선명도 = 고주파 에너지 / 총 대비. 해상도·밝기·대비에 둔감해 촬영마다 값이 널뛰지 않음
    # (기존 raw Laplacian.var()는 183 vs 8471처럼 촬영 조건에 따라 수십 배 차이났음).
    focus = lapvar / gvar
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = float(hsv[:, :, 1].mean())
    # PRINT는 보조지표 — 명확히 흐린 경우만 감점하고 바닥값을 둔다(촬영 소프트로 전체 등급이 끌려가지 않게).
    # ponytail: 아래 경계는 촬영 환경에 맞춘 보정 knob. 과/저평가 시 이 표만 조정.
    for th, base in [(1.0, 100), (0.5, 92), (0.25, 83), (0.12, 72), (0.0, 55)]:
        if focus >= th:
            break
    score = int(max(0, min(100, base + (sat - 60) * 0.05)))
    grade = _score_to_grade(score)
    return {"score": score, "grade": grade,
            "sharpness": round(focus * 100, 1),   # 정규화 선명도(해상도 무관, 클수록 선명)
            "sharpness_raw": round(lapvar, 1),
            "saturation": round(sat, 1),
            "conf": 100 if gvar > 50 else 60}


# ----------------------------------------------------------------------
# 6-2. 진위 스크리닝 (AUTHENTICITY) — 보조 지표 (확정 아님)
# ----------------------------------------------------------------------
AUTH_CHECKLIST = [
    "블랙코어 테스트: 카드 옆면(테두리 단면)에 검은 층이 보이는가 (정품 다수 O)",
    "라이트 테스트: 밝은 빛에 비춰 내부 차광층·잉크 번짐·비침 확인",
    "인쇄 도트: 확대경(루페)으로 규칙적인 CMYK 로제트 점 패턴 확인",
    "폰트·색상: 정품 이미지와 글씨체·색감·위치 대조",
    "질감·광택: 표면 엠보싱/코팅 감촉, 홀로 무늬가 각도에 따라 자연스러운가",
    "뒷면 정렬·색: 뒷면 문양 위치·파란색 톤이 정품과 일치하는가",
    "무게·두께: 정품 규격(약 1.7~1.9g) 대비 지나치게 가볍/두껍지 않은가",
    "커팅·모서리: 재단면이 깔끔한가(가품은 거칠거나 층 분리)",
]


# 진위 판별 학습모델(로드맵 3단계)을 끼울 자리. 정품/가품 라벨 데이터가 모이면 연결.
# 시그니처: fn(card_bgr) -> {"fake_prob": 0~1, "note": str} | None
# (사진만으로는 한계가 크므로, 매크로/백라이트/UV 촬영과 정품 레퍼런스 대조 데이터가 이상적)
AUTH_ML_HOOK = None


def _print_screen_peak(gray):
    """인쇄 스크린(하프톤) 규칙성 측정.
    정품 오프셋 인쇄는 일정 주파수의 규칙적 망점(로제트) → FFT 방사스펙트럼에 '뾰족한 피크'.
    가품(잉크젯/레이저/재스캔)은 피크가 흐리거나 다른 위치 → 피크 대 배경비(peak-to-median)로 수치화.
    반환: (peak_ratio, peak_radius_norm) — peak_ratio 높을수록 규칙적 망점(정품 경향)."""
    g = gray - gray.mean()
    g = g * np.hanning(g.shape[0])[:, None] * np.hanning(g.shape[1])[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    cy, cx = F.shape[0] // 2, F.shape[1] // 2
    Y, X = np.ogrid[:F.shape[0], :F.shape[1]]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2).astype(np.int32)
    rmax = int(r.max())
    radial = np.bincount(r.ravel(), F.ravel()) / (np.bincount(r.ravel()) + 1e-6)
    # 중주파 대역(저주파 DC·조명, 초고주파 노이즈 제외)에서 피크 탐색
    lo, hi = int(rmax * 0.12), int(rmax * 0.60)
    band = radial[lo:hi]
    if band.size < 4:
        return 0.0, 0.0
    peak = float(band.max()); base = float(np.median(radial[lo:hi]) + 1e-6)
    peak_ratio = peak / base
    peak_radius = (lo + int(np.argmax(band))) / (rmax + 1e-6)
    return peak_ratio, peak_radius


_AUTH_CHECKLISTS = None


def auth_checklist(category=None):
    """게임(카테고리)별 진위 체크리스트를 반환. auth_checklists.json에서 로드(1회 캐시).
    해당 종류가 없으면 공통(_general)으로 폴백. 반환: {title, items:[...], note}."""
    global _AUTH_CHECKLISTS
    if _AUTH_CHECKLISTS is None:
        import json, os
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "auth_checklists.json"), "r", encoding="utf-8") as f:
                _AUTH_CHECKLISTS = json.load(f)
        except Exception:
            _AUTH_CHECKLISTS = {}
    data = _AUTH_CHECKLISTS or {}
    key = str(category or "").strip().lower()
    base = data.get("_general", {"title": "공통 진위 체크", "items": list(AUTH_CHECKLIST), "note": ""})
    if key and key in data:
        return data[key]
    return base


def analyze_authenticity(card, src_px=None):
    """사진 기반 진위 '스크리닝'. 정품/가품을 확정하지 않는다 — 정밀검사 대상만 걸러낸다.
    사진 한 장으로 정교한 가품을 가려내는 데는 한계가 크므로, 결과는 반드시 플래그로만 사용한다.
    src_px: 원본 사진의 짧은 변 픽셀(해상도 신뢰도 산정용). None이면 정규화된 card 기준(부정확)."""
    h, w = card.shape[:2]
    y0, y1 = int(h * 0.16), int(h * 0.54)      # 아트워크 영역(텍스트·테두리 제외)
    x0, x1 = int(w * 0.16), int(w * 0.84)
    roi = card[y0:y1, x0:x1]
    if roi.size == 0:
        roi = card
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # (a) 인쇄 스크린 규칙성(핵심 신호) — 망점 피크비
    peak_ratio, peak_r = _print_screen_peak(gray)
    print_reg = int(max(0, min(100, (peak_ratio - 1.0) * 28)))   # 피크비 ~4.5↑ 이면 만점

    # (b) 미세 디테일 선명도(가품은 흔히 뭉개짐) — 대비 정규화
    gr = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    detail = int(max(0, min(100, (cv2.Laplacian(gr, cv2.CV_64F).var() / (float(gr.var()) + 1e-6)) * 60)))

    # (c) 색 채도(발색)
    sat = float(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].mean())

    # 입력 해상도가 낮으면 망점이 안 잡혀 (a)의 신뢰도가 급락 → 원본 해상도로 신뢰도를 매긴다.
    # 로제트는 보통 접사(매크로)여야 분해됨. card는 1000px로 정규화됐으니 원본 짧은변을 써야 한다.
    px = src_px if src_px else min(h, w)
    res_conf = int(max(0, min(100, (px - 900) / 11)))   # ~2000px↑ 면 100, 900px↓ 면 0

    idx = int(round(print_reg * 0.6 + detail * 0.4))

    # 외부 진위모델(있으면) 우선 — 규칙형보다 신뢰도 높음
    ml = None
    if AUTH_ML_HOOK:
        try:
            ml = AUTH_ML_HOOK(card)
        except Exception:
            ml = None
    if ml and "fake_prob" in ml:
        p = float(ml["fake_prob"])
        level = "의심" if p >= 0.35 else ("주의" if p >= 0.12 else "양호")  # 재현율 우선(걸러서 2차검수)
        note = ("AI 검품 결과 부적합 — 가품 의심, 2차 검수 시 자세히 살펴봐야 될 것 같습니다." if level == "의심"
                else "AI 검품 결과 일부 지표 미흡 — 2차 검수 시 자세히 살펴봐야 될 것 같습니다." if level == "주의"
                else "AI 검품 결과 정품으로 판단되나 2차 검수 필요.")
        return {"level": level, "index": int(round((1 - p) * 100)), "note": note,
                "print_reg": print_reg, "detail": detail, "saturation": round(sat, 1),
                "res_conf": res_conf, "peak_ratio": round(peak_ratio, 2), "ml": True}

    # 판정 방침: AI는 '통과'를 확정하지 않는다 — 최대한 걸러서 사람 2차 검수로 넘기는 필터.
    # 가품 핵심 신호(규칙적 인쇄 망점 부재 = 잉크젯/재스캔)는 다른 지표가 좋아도 평균에 묻지 않고
    # 단독으로 '의심' 처리한다(재현율 우선). 아래 상수는 실제 가품 샘플로 보정할 knob.
    # ponytail: 가품 데이터 생기면 PEAK_SUSPECT·IDX 컷을 ROC로 조정.
    PEAK_SUSPECT, PRINTREG_SUSPECT, IDX_REVIEW = 1.8, 30, 72
    if res_conf < 40:
        level = "판정보류"; note = ("AI 검품 불가(해상도 부족) — 아트워크를 화면 가득 채운 접사·스캐너(600DPI+) "
                                  "이미지로 재촬영 후 2차 검수가 필요합니다.")
    elif peak_ratio < PEAK_SUSPECT or print_reg < PRINTREG_SUSPECT:
        level = "의심"; note = "AI 검품 결과 부적합 — 가품 의심, 2차 검수 시 자세히 살펴봐야 될 것 같습니다."
    elif idx < IDX_REVIEW:
        level = "주의"; note = "AI 검품 결과 일부 지표 미흡 — 2차 검수 시 자세히 살펴봐야 될 것 같습니다."
    else:
        level = "양호"; note = "AI 검품 결과 정품으로 판단되나 2차 검수 필요."
    return {"level": level, "index": idx, "note": note,
            "print_reg": print_reg, "detail": detail, "saturation": round(sat, 1),
            "res_conf": res_conf, "peak_ratio": round(peak_ratio, 2), "ml": False}


# ----------------------------------------------------------------------
# 점수 -> 등급 헬퍼
# ----------------------------------------------------------------------
def _score_to_grade(score):
    table = [(97, 10), (92, 9), (85, 8), (77, 7), (68, 6),
             (58, 5), (47, 4), (35, 3), (22, 2), (0, 1)]
    for thr, g in table:
        if score >= thr:
            return g
    return 1


GRADE_NAMES = {
    1: "POOR", 2: "FAIR", 3: "GOOD", 4: "VERY GOOD", 5: "FINE",
    6: "VERY FINE", 7: "NEAR MINT", 8: "NEAR MINT+", 9: "MINT",
    10: "GEM MINT", "PRISTINE": "PRISTINE", "ERROR": "ERROR",
}
GRADE_MEAN = {
    1: "심한 손상", 2: "상당한 손상", 3: "보통 이하", 4: "보통", 5: "양호",
    6: "상당히 양호", 7: "거의 완벽", 8: "매우 우수", 9: "최상급 상태",
    10: "최고 일반등급", "PRISTINE": "최상위 특별등급", "ERROR": "제조·인쇄 특수 오류",
}


# ----------------------------------------------------------------------
# 전체 분석 파이프라인
# ----------------------------------------------------------------------
def finalize(subs, lr_ratio, tb_ratio):
    """항목 등급 dict와 센터링 비율로 최종 등급/특별등급을 산정 (자동·수동 공용).
    최종 등급은 최저 하위등급 기준(최저+1 이내), PSA 방식과 유사."""
    lowest = min(subs.values())
    avg = int(round(np.mean(list(subs.values()))))
    final = max(lowest, min(lowest + 1, avg))
    final = max(1, min(10, final))
    special = None
    if all(v == 10 for v in subs.values()) and lr_ratio >= 0.92 and tb_ratio >= 0.92:
        special = "PRISTINE"
    display = special if special else final
    return final, special, display


def grade_card(image_bgr):
    card, info = detect_card(image_bgr)
    card, info = _deskew_card(card, info)   # 기울어진 카드 바로 세우기(+너무 심하면 재촬영 플래그)
    cen = measure_centering(card)
    inner = cen["inner"]
    cor = analyze_corners(card)
    edg = analyze_edges(card)
    sur = analyze_surface(card, inner)
    prt = analyze_print(card, inner)
    # 진위(망점 분석)는 해상도가 생명 → 스캐너 등 고해상도 입력이면 1000px 정규화본이 아니라
    # 더 큰 해상도로 다시 워프한 카드로 분석(안 그러면 정규화 단계에서 로제트가 뭉개져 res_conf가 무의미).
    src_px = min(image_bgr.shape[:2])
    if src_px >= 1600:
        try:
            card_hi, _ = detect_card(image_bgr, target_h=min(2600, src_px))
        except Exception:
            card_hi = card
    else:
        card_hi = card
    auth = analyze_authenticity(card_hi, src_px=src_px)

    subs = {
        "CENTERING": cen["grade"],
        "CORNERS": cor["grade"],
        "EDGES": edg["grade"],
        "SURFACE": sur["grade"],
        "PRINT": prt["grade"],
    }
    final, special, display_grade = finalize(subs, cen["lr_ratio"], cen["tb_ratio"])
    return {
        "card_img": card,
        "detected": info["detected"],
        "detect_info": info,
        "centering": cen,
        "corners": cor,
        "edges": edg,
        "surface": sur,
        "print": prt,
        "authenticity": auth,
        "subs": subs,
        "final_grade": final,
        "display_grade": display_grade,
        "grade_name": GRADE_NAMES[display_grade],
        "grade_mean": GRADE_MEAN[display_grade],
        "note": "ERROR(제조·인쇄 오류) 판정은 전문 평가자가 별도 확인합니다.",
    }


# ----------------------------------------------------------------------
# 주석(오버레이) 이미지 생성
# ----------------------------------------------------------------------
def _qual(g):
    """등급 -> 상태 표현."""
    if g >= 10: return "완벽"
    if g >= 9:  return "최상"
    if g >= 8:  return "매우 우수"
    if g >= 7:  return "우수"
    if g >= 6:  return "양호"
    if g >= 5:  return "보통"
    if g >= 4:  return "다소 미흡"
    if g >= 3:  return "미흡"
    return "불량"


def composite(front, back, w_front=0.6, w_back=0.4):
    """앞면·뒷면 결과를 합쳐 종합 등급을 산정한다.
    - 각 항목: 앞면 60% + 뒷면 40% 가중 평균 (앞면 상태가 카드 가치에 더 큰 영향)
    - 최종: finalize() 규칙(최저 항목이 전체를 제한)
    """
    crit = ["CENTERING", "CORNERS", "EDGES", "SURFACE", "PRINT"]
    subs = {}
    for c in crit:
        f = front["subs"][c]; b = back["subs"][c]
        subs[c] = int(round(f * w_front + b * w_back))
    lr = front["centering"]["lr_ratio"] * w_front + back["centering"]["lr_ratio"] * w_back
    tb = front["centering"]["tb_ratio"] * w_front + back["centering"]["tb_ratio"] * w_back
    final, special, display = finalize(subs, lr, tb)
    # 측정 신뢰도: 표면/인쇄 판독 신뢰도의 최저값(글레어·저대비 촬영이면 낮아짐).
    # 낮으면 "재촬영 권장" 신호 — 같은 카드 재촬영 시 등급이 흔들리는 주원인이 촬영 품질이라서.
    confs = []
    for r in (front, back):
        if r:
            confs.append(r["surface"].get("conf", 100))
            confs.append(r["print"].get("conf", 100))
    conf = int(min(confs)) if confs else 100
    conf_note = ("양호" if conf >= 80 else "보통(재촬영 시 등급 변동 가능)" if conf >= 55
                 else "낮음(반사광/흐림 — 재촬영 권장)")
    return {
        "subs": subs, "final_grade": final, "special": special,
        "display_grade": display,
        "grade_name": GRADE_NAMES[display], "grade_mean": GRADE_MEAN[display],
        "w_front": w_front, "w_back": w_back,
        "confidence": conf, "confidence_note": conf_note,
    }


def explain(front, back, comp):
    """항목별 '왜 그 점수인지' 설명 텍스트를 생성한다.
    front/back 중 하나가 None이면 단면(앞면만) 기준으로 설명한다."""
    subs = comp["subs"]
    lines = {}

    def side_c(res, key):
        return res["subs"][key] if res else None

    # CENTERING
    fc = front["centering"] if front else None
    bc = back["centering"] if back else None
    g = subs["CENTERING"]
    parts = []
    if fc:
        axis = "상하" if fc["tb_ratio"] < fc["lr_ratio"] else "좌우"
        parts.append(f"앞면 좌우 {fc['lr_pct']}·상하 {fc['tb_pct']} ({side_c(front,'CENTERING')}등급, {axis} 편차가 지배)")
    if bc:
        parts.append(f"뒷면 좌우 {bc['lr_pct']}·상하 {bc['tb_pct']} ({side_c(back,'CENTERING')}등급)")
    lines["CENTERING"] = (
        " / ".join(parts) +
        f" → 앞면 {int(comp['w_front']*100)}%·뒷면 {int(comp['w_back']*100)}% 가중, "
        f"종합 {g}등급({_qual(g)}). 50/50에 가까울수록 높습니다.")
    tilt_bits = []
    if fc and "tilt_deg" in fc:
        tilt_bits.append(f"앞면 회전 {fc['tilt_deg']:+.1f}°")
    if bc and "tilt_deg" in bc:
        tilt_bits.append(f"뒷면 {bc['tilt_deg']:+.1f}°")
    if tilt_bits:
        note = fc.get("tilt_note", "") if fc else ""
        lines["CENTERING"] += "  · 기울기: " + " / ".join(tilt_bits) + (f" ({note})" if note else "")

    # CORNERS
    g = subs["CORNERS"]
    parts = []
    if front:
        parts.append(f"앞면 최대 백화 {max(front['corners']['detail'].values()):.1f}%({front['corners']['worst']})")
    if back:
        parts.append(f"뒷면 최대 백화 {max(back['corners']['detail'].values()):.1f}%({back['corners']['worst']})")
    lines["CORNERS"] = (" / ".join(parts) +
        f" → 네 모서리 백화·눌림 기준. 종합 {g}등급({_qual(g)}).")

    # EDGES
    g = subs["EDGES"]
    parts = []
    if front:
        parts.append(f"앞면 최대 백화 {max(front['edges']['detail'].values()):.1f}%({front['edges']['worst']})")
    if back:
        parts.append(f"뒷면 최대 백화 {max(back['edges']['detail'].values()):.1f}%({back['edges']['worst']})")
    lines["EDGES"] = (" / ".join(parts) +
        f" → 테두리 백화·찍힘 기준. 종합 {g}등급({_qual(g)}).")

    # SURFACE
    g = subs["SURFACE"]
    parts = []
    if front:
        parts.append(f"앞면 결함 {front['surface']['defect_pct']}%·오염 {front['surface']['blotch_pct']}%")
    if back:
        parts.append(f"뒷면 결함 {back['surface']['defect_pct']}%·오염 {back['surface']['blotch_pct']}%")
    lines["SURFACE"] = (" / ".join(parts) +
        f" → 스크래치·오염 검출(카드 고유 무늬는 제외). 종합 {g}등급({_qual(g)}).")

    # PRINT
    g = subs["PRINT"]
    parts = []
    if front:
        parts.append(f"앞면 선명도 {front['print']['sharpness']:.0f}·채도 {front['print']['saturation']:.0f}")
    if back:
        parts.append(f"뒷면 선명도 {back['print']['sharpness']:.0f}")
    lines["PRINT"] = (" / ".join(parts) +
        f" → 인쇄 선명도·발색 기준. 종합 {g}등급({_qual(g)}).")

    # 종합 판정 사유
    lowest_key = min(subs, key=subs.get)
    kor = {"CENTERING": "센터링", "CORNERS": "모서리", "EDGES": "테두리",
           "SURFACE": "표면", "PRINT": "인쇄"}
    dg = comp["display_grade"]
    summary = (f"최종 {dg}등급({comp['grade_name']}·{comp['grade_mean']}). "
               f"가장 낮은 항목인 '{kor[lowest_key]}({subs[lowest_key]}등급)'이 전체 등급을 제한합니다 "
               f"— 카드 등급은 최약점 기준으로 산정(PSA 방식)합니다.")
    if comp["special"] == "PRISTINE":
        summary = f"모든 항목 최상 + 센터링 우수 → PRISTINE 후보. {summary}"
    lines["_SUMMARY"] = summary
    return lines


def _dashed_line(img, p1, p2, color, t=1, dash=9, gap=7):
    x1, y1 = p1; x2, y2 = p2
    dist = int(round(np.hypot(x2 - x1, y2 - y1)))
    if dist == 0:
        return
    for s in range(0, dist, dash + gap):
        a = s / dist; b = min((s + dash) / dist, 1.0)
        xa = int(round(x1 + (x2 - x1) * a)); ya = int(round(y1 + (y2 - y1) * a))
        xb = int(round(x1 + (x2 - x1) * b)); yb = int(round(y1 + (y2 - y1) * b))
        cv2.line(img, (xa, ya), (xb, yb), color, t, cv2.LINE_AA)


def _seg(img, p1, p2, color, t, dashed):
    if dashed:
        _dashed_line(img, p1, p2, color, t)
    else:
        cv2.line(img, p1, p2, color, t, cv2.LINE_AA)


def draw_grid_base(card, card_box=None, n=15):
    """움직이지 않는 그리드 배경: 카드 외곽(card_box) 모서리 눈금 + 중앙 십자 + 원."""
    img = card.copy()
    h, w = img.shape[:2]
    cx0, cy0, cx1, cy1 = [int(v) for v in (card_box if card_box else (0, 0, w, h))]
    bw, bh = cx1 - cx0, cy1 - cy0
    GRID = (170, 170, 170); NUM = (210, 210, 210); CROSS = (130, 130, 130)

    step = max(6, int(min(bw, bh) * 0.013))
    arm = int(min(bw, bh) * 0.13)
    fs = max(0.30, min(bw, bh) / 2600.0)

    for i in range(1, n + 1):
        ins = i * step
        if ins * 2 >= min(bw, bh):
            break
        dashed = (i % 2 == 0)
        for (cx, cy, sx, sy) in [(cx0 + ins, cy0 + ins, 1, 1), (cx1 - ins, cy0 + ins, -1, 1),
                                 (cx0 + ins, cy1 - ins, 1, -1), (cx1 - ins, cy1 - ins, -1, -1)]:
            _seg(img, (cx, cy), (cx + sx * arm, cy), GRID, 1, dashed)
            _seg(img, (cx, cy), (cx, cy + sy * arm), GRID, 1, dashed)
        cv2.putText(img, str(i), (cx0 + ins - 3, cy0 + ins + arm + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, NUM, 1, cv2.LINE_AA)
        cv2.putText(img, str(i), (cx0 + ins + arm + 4, cy0 + ins + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, NUM, 1, cv2.LINE_AA)

    cx, cy = (cx0 + cx1) // 2, (cy0 + cy1) // 2
    cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (150, 150, 150), 1)
    cv2.line(img, (cx, cy0), (cx, cy1), CROSS, 1, cv2.LINE_AA)
    cv2.line(img, (cx0, cy), (cx1, cy), CROSS, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(min(bw, bh) * 0.032), CROSS, 1, cv2.LINE_AA)
    return img


def draw_inner_frame(base, inner, card_box=None):
    """그리드 배경 위에 내부 프레임(드래그 기준선) + 손잡이만 얹는다."""
    img = base.copy()
    h, w = img.shape[:2]
    cbx0, cby0, cbx1, cby1 = [int(v) for v in (card_box if card_box else (0, 0, w, h))]
    cx, cy = (cbx0 + cbx1) // 2, (cby0 + cby1) // 2
    HALO = (15, 15, 15)
    MAIN = (220, 40, 235)       # 마젠타
    L, T, R, B = [int(v) for v in inner]
    for x in (L, R):
        cv2.line(img, (x, cby0), (x, cby1), HALO, 4, cv2.LINE_AA)
    for y in (T, B):
        cv2.line(img, (cbx0, y), (cbx1, y), HALO, 4, cv2.LINE_AA)
    for x in (L, R):
        cv2.line(img, (x, cby0), (x, cby1), MAIN, 2, cv2.LINE_AA)
    for y in (T, B):
        cv2.line(img, (cbx0, y), (cbx1, y), MAIN, 2, cv2.LINE_AA)
    for (hx, hy) in [(L, cy), (R, cy), (cx, T), (cx, B)]:
        cv2.rectangle(img, (hx - 7, hy - 7), (hx + 7, hy + 7), MAIN, -1)
        cv2.rectangle(img, (hx - 7, hy - 7), (hx + 7, hy + 7), HALO, 1)
    return img


def draw_zone_overlay(card, cen):
    """빨간 빗금 허용오차 존(tolerance zone) 스타일 센터링 오버레이.
    - 카드 외곽(빨강, card_box) ↔ 내부 프레임(빨강) 사이 여백 밴드를 빗금+반투명 빨강으로 표시
    - 각 변에 방향 화살표 + 여백 백분율 태그
    - 카드 바깥 배경 여백은 원본 그대로 유지(사진 잘림 없음)
    """
    img = card.copy()
    h, w = img.shape[:2]
    L, T, R, B = [int(v) for v in cen["inner"]]
    cx0, cy0, cx1, cy1 = [int(v) for v in cen.get("card_box", (0, 0, w, h))]
    RED = (55, 55, 225); REDL = (90, 90, 245); WHITE = (245, 245, 245)

    # 여백 밴드 = 카드 외곽 안쪽이면서 내부 프레임 바깥
    band = np.zeros((h, w), np.uint8)
    band[cy0:cy1, cx0:cx1] = 255
    band[T:B, L:R] = 0

    red_layer = img.copy(); red_layer[band > 0] = RED
    img = cv2.addWeighted(img, 0.62, red_layer, 0.38, 0)

    tmp = img.copy(); step = 16
    for x0 in range(-h, w, step):
        cv2.line(tmp, (x0, 0), (x0 + h, h), REDL, 1, cv2.LINE_AA)
    img[band > 0] = tmp[band > 0]

    # 외곽(카드 경계) / 내부 프레임 라인
    cv2.rectangle(img, (cx0, cy0), (cx1, cy1), RED, 3)
    cv2.rectangle(img, (L, T), (R, B), RED, 3)

    # 방향 화살표 + 여백 % 태그
    cxm, cym = (cx0 + cx1) // 2, (cy0 + cy1) // 2
    al = int(min(cx1 - cx0, cy1 - cy0) * 0.045)
    def clip(v, lo, hi): return max(lo, min(v, hi))
    def arrow_tag(px, py, dx, dy, label):
        bw, bh = 104, 44
        x1 = clip(int(px - bw/2), 3, w - bw - 3)
        y1 = clip(int(py - bh/2), 3, h - bh - 3)
        cv2.rectangle(img, (x1, y1), (x1+bw, y1+bh), (40, 40, 210), -1)
        cv2.rectangle(img, (x1, y1), (x1+bw, y1+bh), WHITE, 1)
        cv2.putText(img, label, (x1+9, y1+30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 2, cv2.LINE_AA)
        # 화살표: 태그에서 해당 변(바깥) 방향으로
        sx = x1 + bw/2 + dx*(bw/2); sy = y1 + bh/2 + dy*(bh/2)
        cv2.arrowedLine(img, (int(sx), int(sy)), (int(sx+dx*al), int(sy+dy*al)),
                        WHITE, 3, cv2.LINE_AA, tipLength=0.45)

    ins = int(min(cx1 - cx0, cy1 - cy0) * 0.055)
    arrow_tag(cxm, T + ins, 0, -1, f"{cen['t_pct']:.0f}%")
    arrow_tag(cxm, B - ins, 0, 1, f"{cen['b_pct']:.0f}%")
    arrow_tag(L + ins, cym, -1, 0, f"{cen['l_pct']:.0f}%")
    arrow_tag(R - ins, cym, 1, 0, f"{cen['r_pct']:.0f}%")

    # 드래그 핸들(흰 사각형)
    for (hx, hy) in [(L, cym), (R, cym), (cxm, T), (cxm, B)]:
        cv2.rectangle(img, (hx-7, hy-7), (hx+7, hy+7), WHITE, -1)
        cv2.rectangle(img, (hx-7, hy-7), (hx+7, hy+7), (30, 30, 30), 1)

    # 회전(기울기) 지시자 — 좌상단 칩: 수평 기준선 + 기울기선 + 각도
    tilt = float(cen.get("tilt_deg", 0.0)); at = abs(tilt)
    tcol = (90, 200, 90) if at < 0.5 else ((70, 180, 235) if at < 1.5 else (60, 60, 225))
    bx, by, bw2, bh2 = 12, 12, 156, 54
    cv2.rectangle(img, (bx, by), (bx + bw2, by + bh2), (30, 30, 34), -1)
    cv2.rectangle(img, (bx, by), (bx + bw2, by + bh2), (120, 120, 130), 1)
    cv2.putText(img, "TILT / rotation", (bx + 8, by + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 205), 1, cv2.LINE_AA)
    cv2.putText(img, f"{tilt:+.1f} deg", (bx + 8, by + 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, tcol, 2, cv2.LINE_AA)
    gx, gy, gl = bx + bw2 - 30, by + 32, 20
    th = np.radians(tilt)
    cv2.line(img, (gx - gl, gy), (gx + gl, gy), (120, 120, 130), 1, cv2.LINE_AA)  # 수평 기준
    cv2.line(img, (int(gx - gl*np.cos(th)), int(gy - gl*np.sin(th))),
                  (int(gx + gl*np.cos(th)), int(gy + gl*np.sin(th))), tcol, 2, cv2.LINE_AA)
    return img


def draw_centering_grid(card, cen, n=15):
    """전체 센터링 그리드(배경+내부프레임). cen=센터링 dict."""
    cb = cen.get("card_box")
    return draw_inner_frame(draw_grid_base(card, cb, n), cen["inner"], cb)


def draw_defect_overlay(card, inner=None):
    """표면 결함(초록) / 오염·얼룩(주황) / 글레어(파랑) 위치를 카드 위에 표시.
    마스크는 저장하지 않고 여기서 재계산(analyze_surface와 동일한 _surface_masks 사용)."""
    img = card.copy()
    (x1, y1, x2, y2), roi = _surface_roi(card, inner)
    if roi.size == 0:
        return img
    m = _surface_masks(roi)
    sub = img[y1:y2, x1:x2]
    # 눈에 띄게: 결함=초록, 오염=주황 반투명, 글레어 영역은 파랑 외곽만
    sub[m["defect_mask"]] = (80, 230, 80)
    ov = sub.copy(); ov[m["blotch_mask"]] = (30, 170, 255)
    sub[:] = cv2.addWeighted(sub, 0.5, ov, 0.5, 0)
    cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)
    cv2.putText(img, f"defect {m['defect_frac']*100:.2f}% / blotch {m['blotch_frac']*100:.2f}% / glare {m['glare_frac']*100:.1f}%",
                (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def make_overlay(result):
    """리포트 저장용 오버레이 = 센터링 존."""
    return draw_zone_overlay(result["card_img"], result["centering"])


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("사용법: python grader.py <이미지경로>")
        sys.exit(0)
    img = cv2.imdecode(np.fromfile(sys.argv[1], dtype=np.uint8), cv2.IMREAD_COLOR)
    r = grade_card(img)
    print("=" * 50)
    print(f"  최종 등급: {r['display_grade']}  {r['grade_name']} ({r['grade_mean']})")
    print("=" * 50)
    c = r["centering"]
    print(f"  CENTERING : {c['grade']}등급  좌우 {c['lr_pct']}  상하 {c['tb_pct']}")
    print(f"  TILT      : {c.get('tilt_deg', 0.0):+.1f}°  ({c.get('tilt_note', '')})")
    print(f"  CORNERS   : {r['corners']['grade']}등급  {r['corners']['detail']}")
    print(f"  EDGES     : {r['edges']['grade']}등급  {r['edges']['detail']}")
    print(f"  SURFACE   : {r['surface']['grade']}등급  결함 {r['surface']['defect_pct']}%")
    print(f"  PRINT     : {r['print']['grade']}등급  선명도 {r['print']['sharpness']}")
    print("-" * 50)
    print(" ", r["note"])
