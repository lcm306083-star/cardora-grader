# -*- coding: utf-8 -*-
"""
CARDORA - 카드 자동 식별 (포켓몬, 한/일/영 3시장)
--------------------------------------------------
스캔 이미지 → OCR(카드명·세트번호 123/198) → TCGdex(무료·다국어 API)로 조회
→ {카드명, 세트, 번호, 희귀도, 시세, 이미지}.

시장별 데이터 현실(2026-10 확인):
  - 영문(en)·일본(ja): TCGdex에 완비(각 수천~만 장).
  - 한글(ko): TCGdex에 사실상 없음(~239장). 한글판 전용 무료 DB가 없음.
    → 한글판은 '세트번호(숫자, 언어무관)'로 '일본(ja) DB'에서 매칭한다.
       한글판은 일본판과 세트 구성·번호가 거의 동일하기 때문(이름은 ja/en으로 표기됨).

설계(ponytail):
  - 풀 ML 분류 대신 'OCR + 공식 카드 API'. 핵심 매칭키 = 세트번호 + 총매수(매우 변별적).
  - 새 무거운 의존성 없음: OCR은 EasyOCR+CUDA가 깔린 무비마스터 _env 파이썬을 서브프로세스로
    재사용(OCR_PYTHON). API는 표준 urllib.
게임 확장: 유희왕/원피스는 코드규칙+API가 달라 함수 추가(여긴 포켓몬).
"""
import os
import re
import sys
import json
import base64
import tempfile
import subprocess
import urllib.parse
import urllib.request

import cv2
import numpy as np
import grader

OCR_PYTHON = r"C:\Users\lcm30\Desktop\무비마스터\_env\Scripts\python.exe"
TCGDEX = "https://api.tcgdex.net/v2"
DEFAULT_LANGS = ("en", "ja")   # 한글판도 번호로 ja에서 매칭됨. 영문 우선.


# ---------------- OCR (EasyOCR 재사용) ----------------
_OCR_WORKER = r'''
import sys, json, easyocr
reader = easyocr.Reader(["en"], gpu=True)
out = []
for p in sys.argv[1:]:
    res = reader.readtext(p, detail=1, paragraph=False)
    out.append([[list(map(float,[b[0][0][0],b[0][0][1]])), b[1], float(b[2])] for b in res])
print("<<<OCR>>>" + json.dumps(out))
'''


def _ocr_images(paths):
    try:
        import easyocr  # noqa
        reader = getattr(_ocr_images, "_reader", None) or easyocr.Reader(["en"], gpu=True)
        _ocr_images._reader = reader
        return [[(float(b[0][0][0]), float(b[0][0][1]), b[1], float(b[2]))
                 for b in reader.readtext(p, detail=1, paragraph=False)] for p in paths]
    except ImportError:
        pass
    if not os.path.exists(OCR_PYTHON):
        return _ocr_space(paths)   # 클라우드(easyocr/로컬엔진 없음) → 경량 HTTP OCR
    proc = subprocess.run([OCR_PYTHON, "-c", _OCR_WORKER, *paths], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=180)
    mark = proc.stdout.find("<<<OCR>>>")
    if mark < 0:
        raise RuntimeError("OCR 실패: " + (proc.stderr or proc.stdout)[-300:])
    raw = json.loads(proc.stdout[mark + len("<<<OCR>>>"):])
    return [[(xy[0], xy[1], t, c) for (xy, t, c) in img] for img in raw]


def _ocr_space(paths):
    """클라우드용 경량 OCR — OCR.space 무료 HTTP API. torch 불필요(512MB 서버 OK).
    반환형은 _ocr_images와 동일: [[(x, y, text, conf), ...], ...].
    OCR_SPACE_KEY 환경변수 권장(무료 발급). 없으면 데모키로 저용량 동작."""
    key = os.environ.get("OCR_SPACE_KEY") or "helloworld"
    out = []
    for p in paths:
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            out.append([]); continue
        h, w = img.shape[:2]; m = max(h, w)        # OCR.space 무료는 ~1MB 제한 → 축소
        if m > 1000:
            s = 1000.0 / m; img = cv2.resize(img, (int(w * s), int(h * s)))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        b64 = base64.b64encode(buf.tobytes()).decode()
        form = urllib.parse.urlencode({
            "apikey": key, "OCREngine": "2", "isOverlayRequired": "true",
            "scale": "true", "base64Image": "data:image/jpg;base64," + b64,
        }).encode()
        try:
            req = urllib.request.Request("https://api.ocr.space/parse/image", data=form)
            with urllib.request.urlopen(req, timeout=45) as r:
                res = json.loads(r.read())
            toks = []
            for pr in res.get("ParsedResults") or []:
                for ln in ((pr.get("TextOverlay") or {}).get("Lines") or []):
                    for wd in ln.get("Words") or []:
                        toks.append((float(wd.get("Left", 0)), float(wd.get("Top", 0)),
                                     wd.get("WordText", ""), 0.9))
            out.append(toks)
        except Exception:
            out.append([])    # OCR 실패는 치명적 아님 → 식별/시세만 생략
    return out


# ---------------- 카드에서 텍스트 추출(공용) ----------------
def _card_tokens(card):
    """워프된 카드 1장 OCR → (tokens[(x,y,text,conf)], h, w). 게임별 파서가 공용으로 사용."""
    h, w = card.shape[:2]
    tmp = tempfile.mkdtemp(prefix="cardora_ocr_")
    p = os.path.join(tmp, "card.png")
    cv2.imencode(".png", card)[1].tofile(p)
    try:
        (tokens,) = _ocr_images([p])
    finally:
        try:
            os.remove(p); os.rmdir(tmp)
        except OSError:
            pass
    return tokens, h, w


def _top_name(tokens, h, band=0.16):
    """카드 상단 band 안의 가장 긴 알파벳 텍스트를 이름 후보로."""
    top = [re.sub(r"[^A-Za-z' .\-]", "", t).strip() for (x, y, t, c) in tokens if y < h * band]
    cands = [c for c in top if len(c) >= 3 and not c.upper().startswith("HP")]
    return max(cands, key=len) if cands else ""


def extract_text(card):
    tokens, h, w = _card_tokens(card)
    joined = " ".join(t for _, _, t, _ in tokens)
    m = re.search(r"(\d{1,3})\s*/\s*(\d{1,3})", joined)
    number, total = (m.group(1), m.group(2)) if m else (None, None)
    return {"name": _top_name(tokens, h), "number": number, "total": total, "ntokens": len(tokens)}


# ---------------- TCGdex 조회 ----------------
def _get(path):
    url = f"{TCGDEX}/{path}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cardora/1.0"}), timeout=15) as r:
        return json.loads(r.read())


def _img(url):
    return (url + "/high.png") if url and not url.endswith((".png", ".webp", ".jpg")) else url


def _detail(lang, cid):
    try:
        return _get(f"{lang}/cards/{urllib.parse.quote(cid)}")
    except Exception:
        return None


def _fmt(lang, d):
    s = d.get("set") or {}
    cc = s.get("cardCount") or {}
    pr = d.get("pricing") or {}
    price = None
    for mk in ("tcgplayer", "cardmarket"):
        blk = pr.get(mk) or {}
        for k, v in blk.items():
            if isinstance(v, dict) and v.get("marketPrice"):
                price = (mk, v["marketPrice"]); break
            if isinstance(v, (int, float)) and k in ("avg", "trendPrice", "market"):
                price = (mk, v); break
        if price:
            break
    return {"lang": lang, "id": d.get("id"), "name": d.get("name"),
            "set": s.get("name"), "number": d.get("localId"),
            "printed_total": cc.get("official"), "rarity": d.get("rarity"),
            "price": price, "image": _img(d.get("image"))}


def _by_number(lang, number, total):
    """세트번호+총매수로 매칭(이름 불필요 → 한글판을 ja에서 찾는 핵심 경로).
    총매수가 같은 세트를 추려 그 안에서 localId==번호 카드를 찾는다."""
    if not (number and total):
        return []
    try:
        sets = _get(f"{lang}/sets")
    except Exception:
        return []
    want = int(total)
    hits = []
    cand_sets = [s for s in sets if (s.get("cardCount") or {}).get("official") == want]
    for s in cand_sets[:12]:            # 총매수 같은 세트는 보통 소수
        det = None
        try:
            det = _get(f"{lang}/sets/{urllib.parse.quote(s['id'])}")
        except Exception:
            continue
        for c in (det.get("cards") or []):
            if str(c.get("localId")) == str(number) or _numeq(c.get("localId"), number):
                full = _detail(lang, c["id"]) or c
                full.setdefault("set", {"name": det.get("name"), "cardCount": det.get("cardCount")})
                hits.append(_fmt(lang, full))
    return hits


def _numeq(a, b):
    try:
        return int(re.sub(r"\D", "", str(a))) == int(b)
    except (ValueError, TypeError):
        return False


def _by_name(lang, name, number):
    if not name:
        return []
    try:
        brief = _get(f"{lang}/cards?name={urllib.parse.quote(name)}")
    except Exception:
        return []
    if not isinstance(brief, list):
        return []
    if number:
        narrowed = [c for c in brief if _numeq(c.get("localId"), number) or str(c.get("localId")) == str(number)]
        brief = narrowed or brief
    out = []
    for c in brief[:5]:
        full = _detail(lang, c["id"]) or c
        out.append(_fmt(lang, full))
    return out


def lookup(name=None, number=None, total=None, langs=DEFAULT_LANGS):
    """매칭 (후보목록, 신뢰도). 이름이 또렷하면 '같은 종'을 우선(엉뚱한 카드 시세 방지),
    이름이 없으면(한글판 등) 번호+총매수로 ja DB에서 매칭."""
    nm = (name or "").strip().lower()
    def name_ok(hit):                        # 번호매칭이 OCR 이름과 종이 다르면 신뢰 안 함
        hn = (hit.get("name") or "").lower()
        return (not nm) or (nm in hn) or (hn in nm)
    if len(nm) >= 4:                         # 0) 이름 또렷 → 이름(+번호) 우선
        for lang in langs:
            hits = _by_name(lang, name, number)
            if hits:
                return hits[:5], ("high" if number else "medium")
    for lang in langs:                       # 1) 번호+총매수(가장 변별적, 언어무관)
        hits = [h for h in _by_number(lang, number, total) if name_ok(h)]
        if hits:
            return hits[:5], ("high" if len(hits) == 1 else "medium")
    for lang in langs:                       # 2) 이름 폴백
        hits = _by_name(lang, name, number)
        if hits:
            return hits[:5], ("medium" if number else "low")
    return [], "none"


def identify_pokemon(image, langs=DEFAULT_LANGS):
    if isinstance(image, str):
        image = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_COLOR)
    card, _ = grader.detect_card(image)
    ocr = extract_text(card)
    cands, conf = lookup(ocr["name"], ocr["number"], ocr["total"], langs)
    return {"matched": bool(cands), "confidence": conf, "ocr": ocr,
            "candidates": cands, "best": cands[0] if cands else None}


# ======================================================================
# 유희왕 (YGOPRODeck — 무료·무키). 카드 8자리 패스워드가 유일키라 정확도 최고.
# ======================================================================
YGO_API = "https://db.ygoprodeck.com/api/v7/cardinfo.php"


def _ygo_get(query):
    url = YGO_API + "?" + query
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cardora/1.0"}), timeout=15) as r:
            return json.loads(r.read()).get("data", [])
    except Exception:
        return []


def _ygo_fmt(c):
    p = (c.get("card_prices") or [{}])[0]
    price = None
    for k in ("tcgplayer_price", "cardmarket_price", "ebay_price"):
        v = p.get(k)
        if v and float(v) > 0:
            price = (k.replace("_price", ""), float(v)); break
    sets = c.get("card_sets") or []
    return {"name": c.get("name"), "passcode": c.get("id"), "type": c.get("type"),
            "race": c.get("race"), "archetype": c.get("archetype"),
            "set": (sets[0].get("set_name") if sets else None), "set_count": len(sets),
            "rarity": (sets[0].get("set_rarity") if sets else None),
            "price": price, "image": (c.get("card_images") or [{}])[0].get("image_url")}


def ygo_lookup(passcode=None, name=None):
    if passcode:
        data = _ygo_get("id=" + passcode)
        if data:
            return [_ygo_fmt(data[0])], "high"
    if name:
        data = _ygo_get("fname=" + urllib.parse.quote(name))
        if data:
            return [_ygo_fmt(c) for c in data[:5]], ("medium" if len(data) == 1 else "low")
    return [], "none"


def identify_yugioh(image):
    if isinstance(image, str):
        image = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_COLOR)
    card, _ = grader.detect_card(image)
    tokens, h, w = _card_tokens(card)
    joined = " ".join(t for _, _, t, _ in tokens)
    m = re.search(r"\b(\d{8})\b", joined)          # 8자리 패스워드(유일키)
    passcode = m.group(1) if m else None
    name = _top_name(tokens, h)
    cands, conf = ygo_lookup(passcode, name)
    return {"matched": bool(cands), "confidence": conf,
            "ocr": {"passcode": passcode, "name": name, "ntokens": len(tokens)},
            "candidates": cands, "best": cands[0] if cands else None}


# ======================================================================
# apitcg.com (원피스·디지몬 등 19개 게임) — 무료 'API 키' 필요
#   키 우선순위: 환경변수 APITCG_KEY  →  파일 apitcg.key(소스 옆, 비공개)
#   /api/products?tcg={game}&name=... | &code=OP01-001  → {success,data[],total}
# ======================================================================
_APITCG_KEY = None


def _apitcg_key():
    global _APITCG_KEY
    if _APITCG_KEY is None:
        _APITCG_KEY = os.environ.get("APITCG_KEY", "")
        if not _APITCG_KEY:
            kf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "apitcg.key")
            try:
                _APITCG_KEY = open(kf, encoding="utf-8").read().strip()
            except OSError:
                _APITCG_KEY = ""
    return _APITCG_KEY


def _apitcg(game, **q):
    key = _apitcg_key()
    if not key:
        raise RuntimeError("apitcg 키가 없습니다. 환경변수 APITCG_KEY 또는 apitcg.key 파일에 키를 넣으세요.")
    q["tcg"] = game
    url = "https://api.apitcg.com/api/products?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"x-api-key": key, "User-Agent": "cardora/1.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read()).get("data", [])


def _apitcg_fmt(c):
    a = c.get("attributes") or {}
    imgs = c.get("images") or [{}]
    img = imgs[0].get("large") or imgs[0].get("medium") or imgs[0].get("small")
    price = None
    tp = ((c.get("markets") or {}).get("tcgplayer") or {}).get("prices") or {}
    if tp.get("market"):
        price = ("tcgplayer", tp["market"])
    return {"name": c.get("name"), "number": c.get("code") or a.get("Number"),
            "set": (c.get("set") or {}).get("name"), "rarity": a.get("Rarity"),
            "price": price, "image": img}


def _identify_apitcg(game, image, code_re):
    if isinstance(image, str):
        image = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_COLOR)
    card, _ = grader.detect_card(image)
    tokens, h, w = _card_tokens(card)
    joined = " ".join(t for _, _, t, _ in tokens).upper()
    m = re.search(code_re, joined)
    code = m.group(1) if m else None
    name = _top_name(tokens, h)
    cands, conf = [], "none"
    try:
        data = _apitcg(game, code=code) if code else []
        if data:
            conf = "high" if len(data) == 1 else "medium"
        elif name:
            data = _apitcg(game, name=name)
            conf = "low"
        cands = [_apitcg_fmt(c) for c in data[:5]]
        if not cands:
            conf = "none"
    except Exception as e:
        return {"matched": False, "confidence": "none", "error": str(e),
                "ocr": {"code": code, "name": name, "ntokens": len(tokens)},
                "candidates": [], "best": None}
    return {"matched": bool(cands), "confidence": conf,
            "ocr": {"code": code, "name": name, "ntokens": len(tokens)},
            "candidates": cands, "best": cands[0] if cands else None}


def identify_onepiece(image):
    # 카드코드: OP01-001 / ST01-001 / EB01-001 / P-001 등
    return _identify_apitcg("one-piece", image, r"\b((?:OP|ST|EB|PRB)\d{0,2}-\d{3})\b")


def identify_digimon(image):
    # 카드코드: BT17-017 / EX1-001 / ST1-01 / P-001 등
    return _identify_apitcg("digimon", image, r"\b((?:BT|EX|ST|RB|LM|P)\d{0,2}-\d{2,3})\b")


# ======================================================================
# 게임 디스패처
# ======================================================================
# nike/sports는 데이터 소스 자체가 없어 '왜 안 되는지' 솔직히 반환.
_UNSUPPORTED = {
    "nike": "니케는 대형 실물 TCG/공개 카드 DB가 없어 자동식별이 불가합니다(발매처 공식정보 수동 확인).",
    "니케": "니케는 대형 실물 TCG/공개 카드 DB가 없어 자동식별이 불가합니다(발매처 공식정보 수동 확인).",
    "sports": "스포츠카드는 연도·브랜드·선수 조합이라 통합 무료 DB가 없어 자동식별이 사실상 불가합니다.",
    "스포츠": "스포츠카드는 연도·브랜드·선수 조합이라 통합 무료 DB가 없어 자동식별이 사실상 불가합니다.",
}


def identify(category, image):
    """종류(category)에 맞는 게임 식별기로 분기.
    지원: pokemon, yugioh, onepiece, digimon. 미지원: nike, sports."""
    cat = str(category or "").strip().lower()
    if cat in ("pokemon", "포켓몬", "pkm"):
        return identify_pokemon(image)
    if cat in ("yugioh", "유희왕", "ygo"):
        return identify_yugioh(image)
    if cat in ("onepiece", "one-piece", "원피스", "op"):
        return identify_onepiece(image)
    if cat in ("digimon", "디지몬"):
        return identify_digimon(image)
    if cat in _UNSUPPORTED:
        return {"matched": False, "confidence": "none", "unsupported": _UNSUPPORTED[cat],
                "candidates": [], "best": None}
    return {"matched": False, "confidence": "none",
            "unsupported": f"'{category}'는 아직 지원하지 않는 종류입니다(지원: pokemon, yugioh, onepiece, digimon).",
            "candidates": [], "best": None}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("사용법: python identify.py <종류> <카드이미지>   예) python identify.py yugioh card.jpg")
        print("지원: pokemon, yugioh, digimon(부분). 미지원: onepiece(키필요)/nike/sports")
        sys.exit(0)
    category, path = sys.argv[1], sys.argv[2]
    r = identify(category, path)
    if r.get("unsupported"):
        print("미지원:", r["unsupported"]); sys.exit(0)
    print("OCR:", r["ocr"])
    if r["best"]:
        b = r["best"]
        pr = f"{b['price'][1]} ({b['price'][0]})" if b.get("price") else "-"
        extra = f"{b.get('set','')} {b.get('number', b.get('passcode',''))}"
        print(f"식별[{r['confidence']}]: {b['name']}  ({extra}, {b.get('rarity')}, 시세 {pr})")
        print("이미지:", b.get("image"))
        if len(r["candidates"]) > 1:
            print("기타 후보:", ", ".join(str(c.get("name")) for c in r["candidates"][1:]))
    else:
        print("식별 실패 — OCR이 키(번호/패스워드/이름)를 못 읽었거나 매칭 없음. 더 선명한(평판 스캐너) 입력 필요.")
