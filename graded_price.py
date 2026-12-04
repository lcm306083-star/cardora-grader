# -*- coding: utf-8 -*-
"""
CARDORA - 등급별 가치 '추정'(배수표 방식)
--------------------------------------------------
무료로 등급별·회사별 '실거래 시세'를 주는 API가 없어서, 미감정(raw) 시세에
'경험적 배수'를 곱해 등급별 가치를 추정한다.

⚠️ 매우 중요: 이건 '추정치'다. 실제 낙찰가가 아니다.
  - 배수는 카드·연식·인기에 따라 크게 다르다(빈티지·고인기 카드는 PSA10 배수가 훨씬 큼).
  - 정확한 등급별 시세가 필요하면 PriceCharting 등 유료 소스를 연결해야 한다.
  - 아래 표는 '현대 카드 일반' 기준의 보수적 기본값. 시장 데이터가 모이면 조정한다.
    (ponytail: 숫자는 튜닝 knob. 세트/등급별 실거래가 쌓이면 이 표를 대체.)
"""

# (라벨, raw 대비 배수)
GRADE_MULTIPLIERS = [
    ("미감정(raw)", 1.0),
    ("PSA 9", 1.8),
    ("PSA 10", 5.0),
    ("BGS 9.5", 3.5),
    ("BGS 10(Black)", 12.0),
    ("CGC 10", 6.0),
]


def cardora_equiv_label(grade):
    """CARDORA 등급 → 추정표에서 하이라이트할 '예상 등급' 라벨(대략)."""
    if grade in (10, "PRISTINE"):
        return "PSA 10"
    if grade == 9:
        return "PSA 9"
    return "미감정(raw)"      # 8등급 이하는 보통 raw~낮은 프리미엄


def estimate(raw_value, cardora_grade=None):
    """raw 시세(숫자) → [(라벨, 추정가, is_cardora_equiv), ...]. raw 없으면 빈 리스트."""
    if raw_value is None:
        return []
    try:
        raw_value = float(raw_value)
    except (TypeError, ValueError):
        return []
    hi = cardora_equiv_label(cardora_grade) if cardora_grade is not None else None
    return [(label, round(raw_value * m, 2), label == hi) for label, m in GRADE_MULTIPLIERS]


def estimate_lines(raw_value, cardora_grade=None, currency="$"):
    """사람이 읽는 추정표 줄들(리포트/팝업용). 추정치 고지 포함."""
    rows = estimate(raw_value, cardora_grade)
    if not rows:
        return ["등급별 추정 시세: raw 시세가 없어 계산 불가(식별 실패/시세 없음)."]
    out = ["등급별 추정 시세 (⚠ 실거래 아님·추정치):"]
    for label, val, mine in rows:
        mark = "  ◀ CARDORA 예상등급" if mine else ""
        out.append(f"   {label:<14} ≈ {currency}{val:,.2f}{mark}")
    out.append("   ※ 카드·연식별 편차 큼. 정확한 등급별 시세는 유료 소스(PriceCharting 등) 필요.")
    return out


def estimate_compact(raw_value, cardora_grade=None, currency="$"):
    """CSV/한 줄용 요약: 'PSA9 $x / PSA10 $y / BGS9.5 $z'."""
    rows = {l: v for l, v, _ in estimate(raw_value, cardora_grade)}
    if not rows:
        return ""
    pick = ["PSA 9", "PSA 10", "BGS 9.5"]
    return " / ".join(f"{k} {currency}{rows[k]:,.2f}" for k in pick if k in rows)


def _selftest():
    rows = estimate(10.0, cardora_grade=10)
    d = {l: v for l, v, _ in rows}
    assert d["미감정(raw)"] == 10.0 and d["PSA 10"] == 50.0, d
    assert any(mine and l == "PSA 10" for l, v, mine in rows), "cardora10→PSA10 하이라이트"
    assert estimate(None) == []
    assert "PSA 10" in estimate_compact(10.0)
    print("graded_price selftest OK — raw10 → PSA10 $50.00, 하이라이트/compact 정상")


if __name__ == "__main__":
    _selftest()
    print("\n예시 (raw $8.46, CARDORA 9등급):")
    print("\n".join(estimate_lines(8.46, cardora_grade=9)))
