# -*- coding: utf-8 -*-
"""
CARDORA - 폰 채점 서비스 (API + 모바일 촬영 페이지)
--------------------------------------------------
PC에서 `python api.py` 실행 → 같은 와이파이의 휴대폰에서 표시된 주소로 접속 →
카드를 촬영하면 등급/항목별 점수/진위/식별/시세가 바로 나온다.

설계(ponytail): 새 의존성 없음(파이썬 표준 http.server). 채점 로직은 기존 watch.grade_one 그대로 재활용.
※ 폰 촬영은 '참고용 추정' — 정식 등급은 스캐너+서버. (조명/각도/해상도 영향)
"""
import io
import os
import json
import socket
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import base64
import cv2
import numpy as np
import grader
import learn
import graded_price
try:
    import identify
except Exception:
    identify = None

PORT = int(os.environ.get("PORT", 8000))  # 클라우드(Railway/Render 등)는 PORT를 주입함
# 터널(공개주소)로 노출할 때 보호용. 설정하면 X-Grader-Token 헤더가 일치해야 채점함.
# 비워두면(로컬 와이파이 사용) 검사 안 함 → 기존처럼 그대로 동작.
GRADER_TOKEN = os.environ.get("GRADER_TOKEN")
GAMES = [("", "식별 안 함"), ("pokemon", "포켓몬"), ("yugioh", "유희왕"),
         ("onepiece", "원피스"), ("digimon", "디지몬")]

# 식별은 한 번에 하나만 (EasyOCR 서브프로세스가 무거움) → 동시요청 직렬화
_grade_lock = threading.Lock()


def _lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close()
        return ip
    except Exception:
        return "127.0.0.1"


COMPANIES = ["PSA", "BGS", "CGC", "SGC", "TAG"]


def company_grades(g):
    """CARDORA 종합등급 → 타사 추정 등급(참고). BGS는 최고가 9.5가 흔해 보수적으로."""
    if not g:
        return {}
    def f(x):
        return str(int(x)) if float(x).is_integer() else str(x)
    bgs = 9.5 if g >= 10 else g
    return {"PSA": f(g), "BGS": f(bgs), "CGC": f(g), "SGC": f(g), "TAG": f(g)}


def grade_bytes(data, category=None):
    """업로드된 이미지 바이트 → 채점 결과(JSON용 dict). 센터링 오버레이 이미지 포함."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "error": "이미지 열기 실패"}
    tmp = None
    try:
        with _grade_lock:
            g = grader.grade_card(img)                 # 상태 그레이딩(센터링/모서리/…)
            if g.get("detect_info", {}).get("retake"):  # 카드가 너무 기울어짐 → 점수 대신 재촬영
                return {"ok": False, "error": "retake",
                        "retake_note": g["detect_info"].get("retake_note", "")}
            v = learn.verdict(category or None, g)      # 진위(규칙형+학습)
            ident = None
            if category and identify is not None:       # 식별은 파일경로 필요 → 임시파일
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
                tmp.write(data); tmp.close()
                try:
                    ident = identify.identify(category, tmp.name)
                except Exception as e:
                    ident = {"error": str(e)}
            overlay_b64 = None                          # 센터링 화살표 오버레이 이미지
            try:
                ok, buf = cv2.imencode(".jpg", grader.make_overlay(g), [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    overlay_b64 = base64.b64encode(buf.tobytes()).decode()
            except Exception:
                pass
            norm_b64 = None                             # 보정된 카드 원본(인터랙티브 센터링 도구용)
            try:
                nok, nbuf = cv2.imencode(".jpg", g["card_img"], [cv2.IMWRITE_JPEG_QUALITY, 86])
                if nok:
                    norm_b64 = base64.b64encode(nbuf.tobytes()).decode()
            except Exception:
                pass
    finally:
        if tmp:
            try: os.remove(tmp.name)
            except OSError: pass

    best = (ident or {}).get("best") or {}
    price = best.get("price")
    raw_val = price[1] if price else None
    dg = g["display_grade"]
    return {
        "ok": True,
        "cdr": dg,                                   # CARDORA 종합등급
        "grade_name": g["grade_name"],
        "company": company_grades(dg),               # 타사 추정 등급 줄
        "subs": g["subs"],
        "authenticity": {"level": v["level"], "note": v["note"], "source": v["source"]},
        "features": learn.features_from_result(g),    # 학습용 인쇄 서명(웹이 Supabase에 쌓음)
        "identify": {
            "card": best.get("name"), "set": best.get("set"),
            "number": best.get("number") or best.get("passcode"),
            "rarity": best.get("rarity"),
            "raw_price": (f"{price[1]} ({price[0]})" if price else None),
        },
        "graded_estimate": graded_price.estimate_lines(raw_val, dg),
        "overlay": overlay_b64,
        "norm_image": norm_b64,                      # 보정된 카드(인터랙티브 센터링 도구가 그 위에 선을 그림)
        "center_box": {                              # 자동검출 시작점(사용자가 끌어서 미세조정)
            "w": int(g["card_img"].shape[1]), "h": int(g["card_img"].shape[0]),
            "outer": [int(x) for x in g["centering"]["card_box"]],
            "inner": [int(x) for x in g["centering"]["inner"]],
        },
    }


PAGE = """<!doctype html><html lang=ko><head>
<meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name=theme-color content="#0d0d0f">
<link rel=manifest href=/manifest.webmanifest>
<link rel=apple-touch-icon href=/icon-192.png>
<link rel=icon href=/icon-192.png>
<title>CARDORA 폰 채점</title>
<style>
:root{--gold:#c9a24b;--bg:#0d0d0f;--surf:#17171b;--line:#2a2a30;--mut:#9a9aa2;--warn:#e0a93b;--good:#4fd18b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#f3f3f5;font-family:-apple-system,"Malgun Gothic",sans-serif;padding:16px;padding-bottom:40px}
header{display:flex;align-items:center;gap:10px;margin:4px 0 16px}
header b{font-size:1.25rem;letter-spacing:.02em}header span{color:var(--gold);font-weight:800}
.card{background:var(--surf);border:1px solid var(--line);border-radius:14px;padding:16px;margin-bottom:14px}
label{display:block;font-size:.85rem;color:var(--mut);margin-bottom:6px}
select,button{font:inherit;border-radius:10px}
select{width:100%;padding:12px;background:#111;color:#fff;border:1px solid var(--line)}
.shot{display:block;width:100%;padding:16px;margin-top:12px;background:linear-gradient(180deg,var(--gold),#a9842f);color:#1a130a;font-weight:800;font-size:1.05rem;border:none;text-align:center}
#prev{width:100%;border-radius:12px;margin-top:12px;display:none}
#go{width:100%;padding:16px;margin-top:12px;background:var(--gold);color:#1a130a;font-weight:800;border:none;font-size:1.05rem;display:none}
#go:disabled{opacity:.5}
.reset{width:100%;padding:14px;margin-top:4px;background:transparent;color:var(--gold);font-weight:700;border:1px solid var(--gold);font-size:1rem}
.big{font-family:Georgia,serif;font-size:3rem;font-weight:800;color:var(--gold);line-height:1}
.gname{color:var(--mut);margin-top:2px}
.ghead{display:flex;align-items:baseline;gap:10px}.ghead .lab{color:var(--gold);font-weight:800;font-size:1.3rem;letter-spacing:.04em}
.comp{display:flex;gap:6px;overflow-x:auto;margin-top:14px;padding-bottom:4px}
.chip{flex:0 0 auto;background:#1b2636;border:1px solid #2d4056;border-radius:9px;padding:6px 11px;text-align:center;min-width:50px}
.chip b{display:block;font-size:.68rem;color:#8fb3e0;letter-spacing:.03em}.chip i{font-style:normal;font-weight:800;font-size:1.12rem}
.chip.hl{background:rgba(201,162,75,.16);border-color:var(--gold)}.chip.hl b{color:var(--gold)}.chip.hl i{color:var(--gold)}
.ov{width:100%;border-radius:10px;border:1px solid var(--line);display:block}
.row{display:flex;justify-content:space-between;padding:9px 0;border-bottom:1px solid var(--line);font-size:.95rem}
.row:last-child{border:none}
.bar{height:7px;background:#111;border-radius:4px;overflow:hidden;margin-top:5px}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--gold),#ebcf84)}
.auth{padding:12px;border-radius:10px;margin-top:8px;font-size:.92rem;line-height:1.5}
.auth.ok{background:rgba(79,209,139,.12);border:1px solid rgba(79,209,139,.4)}
.auth.warn{background:rgba(224,169,59,.12);border:1px solid rgba(224,169,59,.45)}
.mut{color:var(--mut);font-size:.85rem}
.spin{text-align:center;color:var(--gold);padding:24px;display:none}
.disc{font-size:.78rem;color:var(--mut);margin-top:10px;line-height:1.5}
h3{margin:2px 0 10px;font-size:1rem}
</style></head><body>
<header><b><span>CARDORA</span> 폰 채점</b></header>

<div class=card>
  <label>카드 종류 (식별·시세용)</label>
  <select id=cat>__OPTS__</select>
  <input id=file type=file accept="image/*" capture="environment" hidden>
  <button class=shot onclick="file.click()">📷 카드 촬영 / 사진 선택</button>
  <img id=prev>
  <button id=go onclick=grade()>채점하기</button>
  <p class=disc>앞면 전체가 프레임에 꽉 차게, 정면·고르게 밝은 곳에서 찍으세요. 반사광·기울기는 정확도를 떨어뜨립니다.</p>
</div>

<div class=spin id=spin>⏳ 채점 중… (식별 켜면 몇 초 걸려요)</div>
<div id=out></div>

<script>
let blob=null;
file.onchange=e=>{const f=e.target.files[0];if(!f)return;blob=f;prev.src=URL.createObjectURL(f);prev.style.display='block';go.style.display='block';out.innerHTML=''};
function reset(){blob=null;file.value='';prev.style.display='none';go.style.display='none';out.innerHTML='';window.scrollTo(0,0);}
const ITEMS=[['CENTERING','센터링'],['CORNERS','모서리'],['EDGES','테두리'],['SURFACE','표면'],['PRINT','인쇄']];
async function grade(){
  if(!blob)return;
  go.disabled=true;spin.style.display='block';out.innerHTML='';
  try{
    const r=await fetch('/api/grade?category='+encodeURIComponent(cat.value),{method:'POST',body:blob});
    const d=await r.json();
    out.innerHTML=d.ok?render(d):'<div class=card style="color:#e06b6b">채점 실패: '+(d.error||'알 수 없음')+'</div>';
  }catch(e){out.innerHTML='<div class=card style="color:#e06b6b">연결 오류: '+e+'</div>';}
  spin.style.display='none';go.disabled=false;
}
function render(d){
  let h='<div class=card><div class=ghead><span class=lab>CDR</span><span class=big>'+(d.cdr??'-')+'</span></div><div class=gname>CARDORA · '+(d.grade_name||'')+'</div>';
  if(d.company){
    h+='<div class=comp><div class="chip hl"><b>CDR</b><i>'+(d.cdr??'-')+'</i></div>';
    for(const c of ['PSA','BGS','CGC','SGC','TAG'])if(d.company[c])h+='<div class=chip><b>'+c+'</b><i>'+d.company[c]+'</i></div>';
    h+='</div><p class=mut style="margin:7px 0 0">※ CDR = CARDORA 등급. 타사는 추정(참고)입니다.</p>';
  }
  h+='</div>';
  if(d.overlay)h+='<div class=card><h3>센터링 측정</h3><img class=ov src="data:image/jpeg;base64,'+d.overlay+'"><p class=mut style="margin:8px 0 0">빨간 띠=여백 · 화살표=치우친 방향 · 숫자=상하·좌우 비율</p></div>';
  h+='<div class=card><h3>항목별 등급</h3>';
  for(const [k,ko] of ITEMS){const v=d.subs[k];const pct=Math.max(5,Math.min(100,(v||0)*10));
    h+='<div class=row><span>'+ko+'</span><b>'+(v??'-')+' / 10</b></div><div class=bar><i style="width:'+pct+'%"></i></div>';}
  h+='</div>';
  const a=d.authenticity||{};const warn=/의심|보류|부적합/.test((a.level||'')+(a.note||''));
  h+='<div class=card><h3>진위 (AI 1차 필터)</h3><div class="auth '+(warn?'warn':'ok')+'"><b>'+(a.level||'-')+'</b><br>'+(a.note||'')+'</div><p class=mut style=margin-top:8px>※ AI는 걸러내는 1차 필터입니다. 최종 진위는 사람 2차 검수로 확정됩니다.</p></div>';
  const id=d.identify||{};
  if(id.card||id.raw_price){
    h+='<div class=card><h3>카드 식별 · 시세</h3>';
    if(id.card)h+='<div class=row><span>카드</span><b>'+id.card+'</b></div>';
    if(id.set)h+='<div class=row><span>세트</span><span>'+id.set+'</span></div>';
    if(id.number)h+='<div class=row><span>번호</span><span>'+id.number+'</span></div>';
    if(id.rarity)h+='<div class=row><span>희귀도</span><span>'+id.rarity+'</span></div>';
    if(id.raw_price)h+='<div class=row><span>미감정 시세</span><b>'+id.raw_price+'</b></div>';
    h+='</div>';
  }
  if(Array.isArray(d.graded_estimate)&&d.graded_estimate.length){
    h+='<div class=card><h3>등급별 추정 시세 <span class=mut>(실거래 아님)</span></h3>';
    for(const line of d.graded_estimate)h+='<div class=row><span>'+line+'</span></div>';
    h+='</div>';
  }
  h+='<p class=disc>이 결과는 휴대폰 촬영 기반 <b>참고용 추정</b>입니다. 정식 등급은 스캐너 정밀 측정과 사람 검수로 확정됩니다.</p>';
  h+='<button class=reset onclick=reset()>🔄 다른 카드 채점</button>';
  return h;
}
</script></body></html>"""

MANIFEST = json.dumps({
    "name": "CARDORA 폰 채점", "short_name": "CARDORA", "start_url": "/",
    "display": "standalone", "background_color": "#0d0d0f", "theme_color": "#0d0d0f",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
    ],
})


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            opts = "".join(f'<option value="{v}">{ko}</option>' for v, ko in GAMES)
            self._send(200, PAGE.replace("__OPTS__", opts), "text/html; charset=utf-8")
        elif path in ("/icon-192.png", "/icon-512.png"):
            try:
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), path.lstrip("/")), "rb") as f:
                    self._send(200, f.read(), "image/png")
            except OSError:
                self._send(404, json.dumps({"error": "no icon"}))
        elif path == "/manifest.webmanifest":
            self._send(200, MANIFEST, "application/manifest+json")
        elif path == "/health":
            self._send(200, json.dumps({"ok": True}))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/grade":
            return self._send(404, json.dumps({"error": "not found"}))
        if GRADER_TOKEN and self.headers.get("X-Grader-Token") != GRADER_TOKEN:
            return self._send(401, json.dumps({"ok": False, "error": "unauthorized"}))
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > 30 * 1024 * 1024:
                return self._send(400, json.dumps({"ok": False, "error": "이미지 크기 오류"}))
            data = self.rfile.read(n)
            cat = (parse_qs(urlparse(self.path).query).get("category", [""])[0]) or None
            res = grade_bytes(data, cat)
            self._send(200, json.dumps(res, ensure_ascii=False))
        except Exception as e:
            self._send(500, json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))

    def log_message(self, *a):
        pass  # 조용히


def main():
    ip = _lan_ip()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print("=" * 52)
    print("  CARDORA 폰 채점 서비스 실행 중")
    print(f"  이 PC:        http://localhost:{PORT}")
    print(f"  휴대폰(같은 와이파이):  http://{ip}:{PORT}")
    print("  → 휴대폰 브라우저에서 위 주소 열고 '홈 화면에 추가'하면 앱처럼 써요.")
    print("  (중지: Ctrl+C)")
    print("=" * 52)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n중지했습니다.")


if __name__ == "__main__":
    main()
