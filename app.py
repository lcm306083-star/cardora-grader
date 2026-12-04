# -*- coding: utf-8 -*-
"""
CARDORA GRADING - AI 카드 상태 분석 프로그램 (데스크톱 GUI)
- 앞면 + 뒷면 이미지를 함께 분석하여 종합 등급 산정
- 각 항목이 '왜 그 점수인지' 설명 제공
- 센터링 기준선을 마우스로 드래그하여 정밀 조정 (실시간 재계산)
실행: python app.py
"""
import os
import csv
import json
import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# 누적 데이터베이스 (사업계획서: 카드 상태 데이터 축적 → 향후 AI 학습)
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
IMG_DIR = os.path.join(DATA_DIR, "images")
LOG_CSV = os.path.join(DATA_DIR, "grading_log.csv")
LOG_COLS = ["record_id", "일시", "최종등급", "등급명",
            "센터링", "모서리", "테두리", "표면", "인쇄",
            "앞면_파일", "앞면_LR", "앞면_TB", "앞면_센터링등급", "앞면_이미지",
            "뒷면_파일", "뒷면_LR", "뒷면_TB", "뒷면_센터링등급", "뒷면_이미지"]

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont

import grader
import learn
import identify
import graded_price

# ---------------- 브랜드 팔레트 ----------------
BG      = "#0A0A0E"
PANEL   = "#15151C"
PANEL2  = "#20202A"
GOLD    = "#C9A24B"
GOLD_LT = "#E8CE8A"
WHITE   = "#F2F2F0"
GREY    = "#A6A6B0"
GREY_D  = "#6E6E78"
TEAL    = "#45B5AC"
RED     = "#C04A4A"

GRADE_COLORS = {
    1:"#C04A4A", 2:"#B57A3C", 3:"#C9A24B", 4:"#9AA0A6", 5:"#5A86C0",
    6:"#45B5AC", 7:"#63A963", 8:"#3E7C88", 9:"#6E6FC0", 10:"#C6CBD2",
    "PRISTINE":"#C9A24B", "ERROR":"#9B6FC4",
}
FONT = "맑은 고딕"
GRAB = 14
CRIT_KOR = {"CENTERING":"센터링","CORNERS":"모서리","EDGES":"테두리","SURFACE":"표면","PRINT":"인쇄"}


class CardoraApp:
    def __init__(self, root):
        self.root = root
        root.title("CARDORA GRADING — AI 카드 상태 분석 (앞면·뒷면 종합)")
        root.configure(bg=BG)
        root.geometry("1240x820")
        root.minsize(1140, 760)

        # 앞/뒤 각각의 상태
        self.sides = {"front": self._empty_side(), "back": self._empty_side()}
        self.active = "front"
        self.comp = None
        # 자가학습 카테고리(게임/세트). 입력해두면 진위 스크리닝에 '학습된 정품 기준' 비교가 추가됨.
        self.learn_cat = tk.StringVar(value="")
        self.explain = None
        self.show_guides = tk.BooleanVar(value=True)
        self.view_mode = "zone"          # zone | grid

        self._scale = 1.0
        self._ox = self._oy = 0
        self._drag = None
        # 휠 줌/팬 (미세 흠집 확인용)
        self._fit = 1.0
        self._uzoom = 1.0
        self._panx = self._pany = 0
        self._panning = False
        self._last_card_id = None

        self._build_header()
        self._build_body()
        n = self._data_count()
        if n:
            self.status.config(text=f"준비됨 · 누적 그레이딩 데이터 {n}건 (계속 추적 중) — 앞면/뒷면 이미지를 열어 주세요")

    @staticmethod
    def _empty_side():
        return {"path": None, "image": None, "card_img": None,
                "grid_base": None, "pos": None, "result": None, "card_box": None}

    def _act(self):
        return self.sides[self.active]

    # ---------------- Header ----------------
    def _build_header(self):
        head = tk.Frame(self.root, bg=BG, height=74); head.pack(fill="x", side="top"); head.pack_propagate(False)
        tk.Frame(self.root, bg=GOLD, height=2).pack(fill="x")
        left = tk.Frame(head, bg=BG); left.pack(side="left", padx=22, pady=10)
        tk.Label(left, text="◈", font=(FONT, 26, "bold"), fg=GOLD, bg=BG).pack(side="left", padx=(0, 12))
        tf = tk.Frame(left, bg=BG); tf.pack(side="left")
        tk.Label(tf, text="CARDORA GRADING", font=(FONT, 19, "bold"), fg=GOLD_LT, bg=BG).pack(anchor="w")
        tk.Label(tf, text="AI 카드 상태 분석 · 앞면·뒷면 종합 그레이딩", font=(FONT, 10), fg=GREY, bg=BG).pack(anchor="w")
        right = tk.Frame(head, bg=BG); right.pack(side="right", padx=22)
        self._btn(right, "📂 앞면 열기", lambda: self.open_image("front"), primary=True).pack(side="left", padx=4)
        self._btn(right, "📂 뒷면 열기", lambda: self.open_image("back"), primary=True).pack(side="left", padx=4)
        self._btn(right, "🔍 종합 분석", self.run_analysis).pack(side="left", padx=4)
        self._btn(right, "🛡 진위", self.show_authenticity).pack(side="left", padx=4)
        # 카드 종류(게임/세트) — 비워도 됨. 드롭다운에서 고르거나 직접 입력 가능.
        tk.Label(right, text="종류", font=(FONT, 9), fg=GREY, bg=BG).pack(side="left", padx=(10, 2))
        self.cat_box = ttk.Combobox(right, textvariable=self.learn_cat, width=10,
                                    font=(FONT, 10), values=self._category_values())
        self.cat_box.pack(side="left", padx=(0, 2))
        self._btn(right, "📚 정품학습", self.learn_genuine).pack(side="left", padx=4)
        self._btn(right, "🔎 식별", self.identify_card).pack(side="left", padx=4)
        self._btn(right, "💾 리포트", self.save_report).pack(side="left", padx=4)
        self._btn(right, "📊 데이터", self.show_data).pack(side="left", padx=4)

    def _btn(self, parent, text, cmd, primary=False):
        return tk.Button(parent, text=text, command=cmd, font=(FONT, 11, "bold"),
                         fg=(BG if primary else GOLD_LT), bg=(GOLD if primary else PANEL2),
                         activebackground=(GOLD_LT if primary else PANEL),
                         activeforeground=(BG if primary else WHITE),
                         relief="flat", bd=0, padx=14, pady=9, cursor="hand2")

    # ---------------- Body ----------------
    def _build_body(self):
        body = tk.Frame(self.root, bg=BG); body.pack(fill="both", expand=True, padx=18, pady=12)

        # 좌: 이미지
        left = tk.Frame(body, bg=PANEL); left.pack(side="left", fill="both", expand=True, padx=(0, 12))
        topbar = tk.Frame(left, bg=PANEL); topbar.pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(topbar, text="카드 이미지", font=(FONT, 13, "bold"), fg=GOLD_LT, bg=PANEL).pack(side="left")
        # 앞/뒤 토글
        self.side_btns = {}
        for key, label in [("front", "앞면"), ("back", "뒷면")]:
            b = tk.Button(topbar, text=label, command=lambda k=key: self.switch_side(k),
                          font=(FONT, 10, "bold"), relief="flat", bd=0, padx=14, pady=5, cursor="hand2")
            b.pack(side="left", padx=(10 if key == "front" else 4, 0))
            self.side_btns[key] = b
        tk.Checkbutton(topbar, text="가이드", variable=self.show_guides, command=self._render_canvas,
                       font=(FONT, 10), fg=GREY, bg=PANEL, selectcolor=PANEL2,
                       activebackground=PANEL, activeforeground=WHITE, bd=0, highlightthickness=0).pack(side="right")
        self.mode_btn = self._btn(topbar, "모드: 존", self.toggle_mode); self.mode_btn.pack(side="right", padx=6)
        self._btn(topbar, "자동 재검출", self.auto_center).pack(side="right", padx=6)

        self.canvas = tk.Canvas(left, bg="#050507", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=14, pady=(4, 4))
        self.canvas.bind("<Configure>", lambda e: self._render_canvas())
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_hover)
        self.canvas.bind("<Double-Button-1>", self._reset_zoom)
        self.canvas.bind("<MouseWheel>", self._on_wheel)        # Windows/Mac
        self.canvas.bind("<Button-4>", self._on_wheel)          # Linux 위로
        self.canvas.bind("<Button-5>", self._on_wheel)          # Linux 아래로
        # 센터링 수치 readout — CARDORA 자체 등급을 전면, 환산은 중립 참고 표기
        readout = tk.Frame(left, bg=PANEL2); readout.pack(fill="x", padx=14, pady=(4, 4))
        self.ro_card = tk.Label(readout, text="CARDORA 센터링  —", font=(FONT, 11, "bold"), fg=GOLD, bg=PANEL2, padx=12, pady=6)
        self.ro_card.pack(side="left")
        self.ro_lr = tk.Label(readout, text="L|R  — | —", font=(FONT, 10, "bold"), fg=WHITE, bg=PANEL2, padx=8, pady=6)
        self.ro_lr.pack(side="left")
        self.ro_tb = tk.Label(readout, text="T|B  — | —", font=(FONT, 10, "bold"), fg=WHITE, bg=PANEL2, padx=8, pady=6)
        self.ro_tb.pack(side="left")
        self.ro_tilt = tk.Label(readout, text="회전  —", font=(FONT, 10, "bold"), fg=WHITE, bg=PANEL2, padx=8, pady=6)
        self.ro_tilt.pack(side="left")
        self.ro_house = tk.Label(readout, text="예상(참고)  PSA — · BGS — · CGC —", font=(FONT, 10, "bold"), fg=GREY, bg=PANEL2, padx=10, pady=6)
        self.ro_house.pack(side="right")
        tk.Label(left, text="※ CARDORA 자체 기준. PSA·BGS·CGC 예상은 센터링 허용오차 경향을 근사한 참고 추정치이며 각 감정기관의 공식 결과와 무관합니다.",
                 font=(FONT, 8), fg=GREY_D, bg=PANEL, anchor="w").pack(fill="x", padx=16, pady=(2, 0))
        tk.Label(left, text="손잡이 드래그=센터링 조정  ·  마우스 휠=확대/축소(미세 흠집 확인)  ·  드래그=이동  ·  더블클릭=초기화",
                 font=(FONT, 9), fg=TEAL, bg=PANEL, anchor="w").pack(fill="x", padx=16, pady=(0, 8))

        # 우: 결과
        right = tk.Frame(body, bg=BG, width=540); right.pack(side="right", fill="both"); right.pack_propagate(False)

        self.badge = tk.Frame(right, bg=PANEL, height=140); self.badge.pack(fill="x", pady=(0, 10)); self.badge.pack_propagate(False)
        self.badge_accent = tk.Frame(self.badge, bg=GREY_D, width=6); self.badge_accent.pack(side="left", fill="y")
        bc = tk.Frame(self.badge, bg=PANEL); bc.pack(side="left", fill="both", expand=True, padx=18, pady=12)
        tk.Label(bc, text="FINAL GRADE  (앞면·뒷면 종합)", font=(FONT, 10, "bold"), fg=GREY, bg=PANEL).pack(anchor="w")
        self.grade_num = tk.Label(bc, text="—", font=(FONT, 48, "bold"), fg=WHITE, bg=PANEL); self.grade_num.pack(anchor="w")
        self.grade_desc = tk.Label(bc, text="앞면·뒷면을 열고 [종합 분석]을 누르세요", font=(FONT, 12), fg=GREY, bg=PANEL); self.grade_desc.pack(anchor="w")

        metrics = tk.Frame(right, bg=PANEL); metrics.pack(fill="x", pady=(0, 10))
        tk.Label(metrics, text="항목별 종합 평가", font=(FONT, 13, "bold"), fg=GOLD_LT, bg=PANEL).pack(anchor="w", padx=16, pady=(12, 4))
        self.metric_rows = {}
        for key in ["CENTERING", "CORNERS", "EDGES", "SURFACE", "PRINT"]:
            self.metric_rows[key] = self._metric_row(metrics, key, CRIT_KOR[key])
        tk.Frame(metrics, bg=PANEL, height=8).pack()

        # 설명 영역
        expl = tk.Frame(right, bg=PANEL); expl.pack(fill="both", expand=True)
        tk.Label(expl, text="평가 근거 (왜 이 점수인가)", font=(FONT, 13, "bold"), fg=GOLD_LT, bg=PANEL).pack(anchor="w", padx=16, pady=(12, 4))
        tw = tk.Frame(expl, bg=PANEL); tw.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        sb = tk.Scrollbar(tw); sb.pack(side="right", fill="y")
        self.expl_text = tk.Text(tw, wrap="word", bg="#0E0E14", fg=GREY, bd=0,
                                 font=(FONT, 10), padx=10, pady=8, yscrollcommand=sb.set,
                                 highlightthickness=0, state="disabled", cursor="arrow")
        self.expl_text.pack(side="left", fill="both", expand=True); sb.config(command=self.expl_text.yview)
        self.expl_text.tag_config("h", foreground=GOLD_LT, font=(FONT, 10, "bold"), spacing1=6)
        self.expl_text.tag_config("sum", foreground=WHITE, font=(FONT, 10, "bold"), spacing1=8, spacing3=4)
        self.expl_text.tag_config("body", foreground=GREY, spacing3=6, lmargin1=4, lmargin2=4)

        self.status = tk.Label(self.root, text="준비됨 — 앞면/뒷면 이미지를 열어 주세요", font=(FONT, 9),
                               fg=GREY_D, bg=PANEL2, anchor="w", padx=14); self.status.pack(fill="x", side="bottom")

        self._update_side_btns()

    def _metric_row(self, parent, key, label):
        row = tk.Frame(parent, bg=PANEL); row.pack(fill="x", padx=16, pady=4)
        top = tk.Frame(row, bg=PANEL); top.pack(fill="x")
        tk.Label(top, text=label, font=(FONT, 11, "bold"), fg=WHITE, bg=PANEL, width=6, anchor="w").pack(side="left")
        tk.Label(top, text=key, font=(FONT, 8), fg=GREY_D, bg=PANEL).pack(side="left", padx=(4, 0))
        gnum = tk.Label(top, text="—", font=(FONT, 12, "bold"), fg=GOLD_LT, bg=PANEL); gnum.pack(side="right")
        track = tk.Frame(row, bg=PANEL2, height=8); track.pack(fill="x", pady=(4, 0)); track.pack_propagate(False)
        bar = tk.Frame(track, bg=GOLD, height=8); bar.place(x=0, y=0, relwidth=0.0, relheight=1.0)
        return {"gnum": gnum, "bar": bar}

    def _update_side_btns(self):
        for key, b in self.side_btns.items():
            loaded = self.sides[key]["image"] is not None
            act = (key == self.active)
            mark = " ✓" if loaded else ""
            b.config(text=("앞면" if key == "front" else "뒷면") + mark,
                     fg=(BG if act else (GOLD_LT if loaded else GREY_D)),
                     bg=(GOLD if act else PANEL2),
                     activebackground=(GOLD_LT if act else PANEL))

    # ================= 이미지/캔버스 =================
    def open_image(self, side):
        path = filedialog.askopenfilename(title=f"{'앞면' if side=='front' else '뒷면'} 카드 이미지 선택",
            filetypes=[("이미지", "*.jpg *.jpeg *.png *.bmp *.webp"), ("모든 파일", "*.*")])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("오류", "이미지를 불러올 수 없습니다."); return
        sd = self.sides[side]
        sd.update(self._empty_side())
        sd["path"] = path; sd["image"] = img
        sd["card_img"], _ = grader.detect_card(img)
        self.active = side
        self._update_side_btns()
        self._render_canvas()
        self.status.config(text=f"{'앞면' if side=='front' else '뒷면'} 불러옴: {os.path.basename(path)} — [종합 분석]을 누르세요")

    def switch_side(self, side):
        self.active = side
        self._update_side_btns()
        self._render_canvas()
        self._update_readout()

    def run_analysis(self):
        loaded = [s for s in ("front", "back") if self.sides[s]["image"] is not None]
        if not loaded:
            messagebox.showinfo("안내", "먼저 앞면 또는 뒷면 이미지를 열어 주세요."); return
        self.status.config(text="분석 중..."); self.root.update_idletasks()
        try:
            for s in loaded:
                sd = self.sides[s]
                res = grader.grade_card(sd["image"])
                sd["result"] = res
                sd["card_img"] = res["card_img"]
                sd["card_box"] = res["centering"]["card_box"]
                sd["grid_base"] = grader.draw_grid_base(res["card_img"], sd["card_box"])
                l, t, x2, y2 = res["centering"]["inner"]
                sd["pos"] = {"L": float(l), "R": float(x2), "T": float(t), "B": float(y2)}
        except Exception as e:
            messagebox.showerror("분석 오류", str(e)); self.status.config(text="분석 실패"); return
        self._recompute_composite()
        self._render_canvas()
        self._update_readout()
        # 카드 잘림 경고
        cropped = [nm for s, nm in [("front", "앞면"), ("back", "뒷면")]
                   if self.sides[s].get("result")
                   and self.sides[s]["result"].get("detect_info", {}).get("touches_border")]
        if cropped:
            messagebox.showwarning("촬영 확인 필요",
                f"[{' · '.join(cropped)}] 카드가 사진 가장자리에 닿아 일부가 잘렸을 수 있습니다.\n\n"
                "정확한 센터링·테두리 평가를 위해 카드 네 변이 모두 여백과 함께 나오도록\n"
                "(카드 주위에 배경이 보이게) 다시 촬영해 주세요.")
        both = len(loaded) == 2
        # 누적 데이터 자동 기록 (계속 추적)
        n = self._log_analysis()
        tail = f" · 📊 누적 데이터 {n}건 기록됨" if n else ""
        self.status.config(text=("앞면·뒷면 종합 분석 완료" if both else f"{'앞면' if loaded[0]=='front' else '뒷면'} 단면 분석 완료")
                           + (" · ⚠ 카드 잘림 의심 — 재촬영 권장" if cropped else "") + tail)

    def auto_center(self):
        sd = self._act()
        if sd["card_img"] is None or sd["result"] is None:
            return
        cen = grader.measure_centering(sd["card_img"])
        l, t, x2, y2 = cen["inner"]
        sd["pos"] = {"L": float(l), "R": float(x2), "T": float(t), "B": float(y2)}
        sd["card_box"] = cen["card_box"]
        sd["grid_base"] = grader.draw_grid_base(sd["card_img"], sd["card_box"])
        sd["result"]["centering"] = cen
        sd["result"]["subs"]["CENTERING"] = cen["grade"]
        self._recompute_composite(); self._render_canvas(); self._update_readout()
        self.status.config(text=f"{'앞면' if self.active=='front' else '뒷면'} 센터링 자동 재검출 완료")

    def _recompute_composite(self):
        f = self.sides["front"].get("result")
        b = self.sides["back"].get("result")
        if f and b:
            comp = grader.composite(f, b)
            expl = grader.explain(f, b, comp)
        elif f or b:
            one = f or b
            subs = dict(one["subs"])
            final, special, disp = grader.finalize(subs, one["centering"]["lr_ratio"], one["centering"]["tb_ratio"])
            comp = {"subs": subs, "final_grade": final, "special": special, "display_grade": disp,
                    "grade_name": grader.GRADE_NAMES[disp], "grade_mean": grader.GRADE_MEAN[disp],
                    "w_front": 1.0 if f else 0.0, "w_back": 0.0 if f else 1.0}
            expl = grader.explain(f, b, comp)
        else:
            return
        self.comp = comp; self.explain = expl
        self._show_composite(comp, expl)

    def _render_canvas(self):
        self.canvas.delete("all")
        sd = self._act()
        if sd["card_img"] is None:
            other = "뒷면" if self.active == "front" else "앞면"
            self.canvas.create_text(24, 24, anchor="nw", fill=GREY_D, font=(FONT, 12),
                text=f"\n  {'앞면' if self.active=='front' else '뒷면'} 이미지를 열어 주세요\n  (상단 [📂 {'앞면' if self.active=='front' else '뒷면'} 열기])")
            return
        # 새 카드가 로드/분석되면 줌·팬 초기화
        cid = id(sd["card_img"])
        if cid != self._last_card_id:
            self._last_card_id = cid
            self._uzoom = 1.0; self._panx = self._pany = 0
        cw = max(self.canvas.winfo_width(), 100); ch = max(self.canvas.winfo_height(), 100)
        h, w = sd["card_img"].shape[:2]
        self._fit = min((cw - 24) / w, (ch - 24) / h)
        self._scale = self._fit * self._uzoom
        dw, dh = max(1, int(w * self._scale)), max(1, int(h * self._scale))
        ox0 = (cw - dw) // 2; oy0 = (ch - dh) // 2
        # 확대 상태에서 이미지가 캔버스를 벗어나지 않도록 팬 범위 제한
        self._panx = 0 if dw <= cw else max(cw - dw - ox0, min(-ox0, self._panx))
        self._pany = 0 if dh <= ch else max(ch - dh - oy0, min(-oy0, self._pany))
        self._ox = ox0 + self._panx; self._oy = oy0 + self._pany
        disp = self._compose_display(sd)
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self._imgtk = ImageTk.PhotoImage(Image.fromarray(rgb).resize((dw, dh)))
        self.canvas.create_image(self._ox, self._oy, anchor="nw", image=self._imgtk)
        if self._uzoom > 1.01:
            self.canvas.create_text(cw - 12, 12, anchor="ne", fill=GOLD, font=(FONT, 11, "bold"),
                                    text=f"🔍 {self._uzoom:.1f}×  (휠 확대 · 드래그 이동 · 더블클릭 초기화)")

    def _compose_display(self, sd):
        if sd["pos"] is None or not self.show_guides.get():
            return sd["card_img"]
        inner = (sd["pos"]["L"], sd["pos"]["T"], sd["pos"]["R"], sd["pos"]["B"])
        if self.view_mode == "zone" and sd.get("result"):
            return grader.draw_zone_overlay(sd["card_img"], sd["result"]["centering"])
        cb = sd.get("card_box")
        base = sd["grid_base"] if sd["grid_base"] is not None else grader.draw_grid_base(sd["card_img"], cb)
        return grader.draw_inner_frame(base, inner, cb)

    def toggle_mode(self):
        self.view_mode = "grid" if self.view_mode == "zone" else "zone"
        self.mode_btn.config(text="모드: 존" if self.view_mode == "zone" else "모드: 그리드")
        self._render_canvas()

    def _update_readout(self):
        sd = self._act()
        r = sd.get("result")
        if not r:
            self.ro_card.config(text="CARDORA 센터링  —")
            self.ro_lr.config(text="L|R  — | —"); self.ro_tb.config(text="T|B  — | —")
            self.ro_tilt.config(text="회전  —", fg=WHITE)
            self.ro_house.config(text="예상(참고)  PSA — · BGS — · CGC —"); return
        c = r["centering"]
        self.ro_card.config(text=f"CARDORA 센터링  {c['grade']}등급")
        self.ro_lr.config(text=f"L|R  {c['lr_exact']}")
        self.ro_tb.config(text=f"T|B  {c['tb_exact']}")
        td = c.get("tilt_deg", 0.0); ta = abs(td)
        tcol = WHITE if ta < 0.5 else (GOLD if ta < 1.5 else "#E4736B")
        self.ro_tilt.config(text=f"회전  {td:+.1f}°", fg=tcol)
        gr = c.get("graders", {})
        self.ro_house.config(text=f"예상(참고)  PSA {gr.get('PSA','—')} · BGS {gr.get('BGS','—')} · CGC {gr.get('CGC','—')}")

    def _i2c(self, x, y): return self._ox + x * self._scale, self._oy + y * self._scale
    def _c2i(self, cx, cy): return (cx - self._ox) / self._scale, (cy - self._oy) / self._scale

    # ---- 드래그 ----
    def _nearest_line(self, cx, cy):
        sd = self._act()
        if sd["pos"] is None:
            return None
        lx, _ = self._i2c(sd["pos"]["L"], 0); rx, _ = self._i2c(sd["pos"]["R"], 0)
        _, ty = self._i2c(0, sd["pos"]["T"]); _, by = self._i2c(0, sd["pos"]["B"])
        cands = [("L", abs(cx - lx)), ("R", abs(cx - rx)), ("T", abs(cy - ty)), ("B", abs(cy - by))]
        cands.sort(key=lambda z: z[1])
        return cands[0][0] if cands[0][1] <= GRAB else None

    def _on_hover(self, e):
        n = self._nearest_line(e.x, e.y) if self._act()["pos"] is not None else None
        if n in ("L", "R"):
            cur = "sb_h_double_arrow"
        elif n in ("T", "B"):
            cur = "sb_v_double_arrow"
        elif self._uzoom > 1.01:
            cur = "fleur"
        else:
            cur = ""
        self.canvas.config(cursor=cur)

    def _on_wheel(self, e):
        sd = self._act()
        if sd["card_img"] is None:
            return
        # 방향: Windows/Mac은 e.delta, Linux는 Button-4/5(e.num)
        up = (getattr(e, "delta", 0) > 0) or (getattr(e, "num", 0) == 4)
        old = self._uzoom
        self._uzoom = max(1.0, min(8.0, old * (1.15 if up else 1 / 1.15)))
        if abs(self._uzoom - old) < 1e-6:
            return
        h, w = sd["card_img"].shape[:2]
        so = self._fit * old
        ix = (e.x - self._ox) / so; iy = (e.y - self._oy) / so   # 커서 아래 이미지 좌표
        sn = self._fit * self._uzoom
        cw = max(self.canvas.winfo_width(), 100); ch = max(self.canvas.winfo_height(), 100)
        dwn = int(w * sn); dhn = int(h * sn)
        ox0 = (cw - dwn) // 2; oy0 = (ch - dhn) // 2
        self._panx = int(e.x - ix * sn - ox0); self._pany = int(e.y - iy * sn - oy0)
        self._render_canvas()

    def _reset_zoom(self, e=None):
        self._uzoom = 1.0; self._panx = self._pany = 0
        self._render_canvas()

    def _on_press(self, e):
        self._drag = self._nearest_line(e.x, e.y)
        self._panning = (self._drag is None and self._uzoom > 1.01)
        if self._panning:
            self._pstart = (e.x, e.y, self._panx, self._pany)

    def _on_drag(self, e):
        if self._panning:
            sx, sy, px, py = self._pstart
            self._panx = px + (e.x - sx); self._pany = py + (e.y - sy)
            self._render_canvas()
            return
        if not self._drag:
            return
        sd = self._act(); h, w = sd["card_img"].shape[:2]
        cx0, cy0, cx1, cy1 = sd.get("card_box") or (0, 0, w, h)
        ix, iy = self._c2i(e.x, e.y)
        ix = min(max(ix, cx0), cx1); iy = min(max(iy, cy0), cy1)
        p = sd["pos"]
        if self._drag == "L":   p["L"] = min(ix, p["R"] - 4)
        elif self._drag == "R": p["R"] = max(ix, p["L"] + 4)
        elif self._drag == "T": p["T"] = min(iy, p["B"] - 4)
        elif self._drag == "B": p["B"] = max(iy, p["T"] + 4)
        self._recompute_centering()   # 먼저 재계산(존 오버레이가 최신 수치 반영)
        self._render_canvas()

    def _on_release(self, e):
        self._drag = None
        self._panning = False

    def _recompute_centering(self):
        sd = self._act()
        if not sd.get("result") or not sd.get("pos"):
            return
        h, w = sd["card_img"].shape[:2]
        cb = sd.get("card_box") or (0, 0, w, h)
        cx0, cy0, cx1, cy1 = cb
        left = sd["pos"]["L"] - cx0; right = cx1 - sd["pos"]["R"]
        top = sd["pos"]["T"] - cy0; bottom = cy1 - sd["pos"]["B"]
        cen = grader.build_centering(left, right, top, bottom, w, h, card_box=cb)
        sd["result"]["centering"] = cen
        sd["result"]["subs"]["CENTERING"] = cen["grade"]
        self._recompute_composite()
        self._update_readout()

    # ---------------- 결과 표시 ----------------
    def _show_composite(self, comp, expl):
        dg = comp["display_grade"]; color = GRADE_COLORS.get(dg, GOLD)
        self.grade_num.config(text=str(dg), fg=color)
        self.grade_desc.config(text=f"{comp['grade_name']}  ·  {comp['grade_mean']}")
        self.badge_accent.config(bg=color)
        for key, row in self.metric_rows.items():
            g = comp["subs"][key]
            row["gnum"].config(text=f"{g} 등급", fg=GRADE_COLORS.get(g, GOLD_LT))
            row["bar"].config(bg=GRADE_COLORS.get(g, GOLD)); row["bar"].place_configure(relwidth=g / 10.0)
        # 설명 텍스트
        self.expl_text.config(state="normal"); self.expl_text.delete("1.0", "end")
        self.expl_text.insert("end", "▣ 종합 판정\n", "h")
        self.expl_text.insert("end", expl["_SUMMARY"] + "\n\n", "sum")
        for key in ["CENTERING", "CORNERS", "EDGES", "SURFACE", "PRINT"]:
            self.expl_text.insert("end", f"■ {CRIT_KOR[key]} ({comp['subs'][key]}등급)\n", "h")
            self.expl_text.insert("end", expl[key] + "\n", "body")
        # 진위 스크리닝 (참고)
        fa = self.sides["front"].get("result", {}).get("authenticity") if self.sides["front"].get("result") else None
        ba = self.sides["back"].get("result", {}).get("authenticity") if self.sides["back"].get("result") else None
        a = fa or ba
        if a:
            self.expl_text.insert("end", f"\n■ 진위 스크리닝 (참고): {a['level']} (지표 {a['index']}/100)\n", "h")
            self.expl_text.insert("end", f"{a['note']}  [🛡 진위] 버튼에서 실물 체크리스트 확인. "
                                         "정·가품은 자동 판정하지 않으며 전문가 실물 검수로 확정합니다.\n", "body")
        self.expl_text.insert("end", "\n※ 본 결과는 전문 평가자 검수를 위한 1차 자동 스크리닝입니다. "
                                     "ERROR(제조·인쇄 오류)는 전문 평가자가 별도 확인합니다.", "body")
        self.expl_text.config(state="disabled")

    # ---------------- 누적 데이터 추적 ----------------
    def _log_analysis(self):
        """이번 분석 결과를 누적 CSV에 1건 기록하고 총 건수를 반환."""
        if self.comp is None:
            return 0
        try:
            os.makedirs(IMG_DIR, exist_ok=True)
            rid = "CD-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

            def sb(s):
                r = self.sides[s].get("result")
                if not r:
                    return {"file": "", "lr": "", "tb": "", "cg": "", "img": ""}
                c = r["centering"]
                # 분석 카드 이미지 보관 (이미지-등급 쌍 데이터셋)
                img_rel = ""
                try:
                    fn = f"{rid}_{s}.jpg"
                    cv2.imencode(".jpg", r["card_img"], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(IMG_DIR, fn))
                    img_rel = os.path.join("images", fn)
                except Exception:
                    pass
                return {"file": os.path.basename(self.sides[s]["path"] or ""),
                        "lr": c["lr_exact"], "tb": c["tb_exact"], "cg": c["grade"], "img": img_rel}
            f, b = sb("front"), sb("back")
            sub = self.comp["subs"]
            row = {
                "record_id": rid,
                "일시": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "최종등급": self.comp["display_grade"], "등급명": self.comp["grade_name"],
                "센터링": sub["CENTERING"], "모서리": sub["CORNERS"], "테두리": sub["EDGES"],
                "표면": sub["SURFACE"], "인쇄": sub["PRINT"],
                "앞면_파일": f["file"], "앞면_LR": f["lr"], "앞면_TB": f["tb"], "앞면_센터링등급": f["cg"], "앞면_이미지": f["img"],
                "뒷면_파일": b["file"], "뒷면_LR": b["lr"], "뒷면_TB": b["tb"], "뒷면_센터링등급": b["cg"], "뒷면_이미지": b["img"],
            }
            new = not os.path.exists(LOG_CSV)
            with open(LOG_CSV, "a", newline="", encoding="utf-8-sig") as fp:
                w = csv.DictWriter(fp, fieldnames=LOG_COLS)
                if new:
                    w.writeheader()
                w.writerow(row)
            return self._data_count()
        except Exception:
            return 0

    def _data_count(self):
        if not os.path.exists(LOG_CSV):
            return 0
        try:
            with open(LOG_CSV, "r", encoding="utf-8-sig") as fp:
                return max(0, sum(1 for _ in fp) - 1)
        except Exception:
            return 0

    def show_data(self):
        """누적 데이터 요약(건수·등급 분포·평균) 표시."""
        n = self._data_count()
        if n == 0:
            messagebox.showinfo("누적 데이터", "아직 기록된 데이터가 없습니다.\n[종합 분석]을 실행하면 자동으로 누적됩니다.")
            return
        dist = {}
        finals = []
        try:
            with open(LOG_CSV, "r", encoding="utf-8-sig") as fp:
                for r in csv.DictReader(fp):
                    g = r.get("최종등급", "")
                    dist[g] = dist.get(g, 0) + 1
                    try:
                        finals.append(float(g))
                    except (ValueError, TypeError):
                        pass
        except Exception as e:
            messagebox.showerror("오류", str(e)); return
        avg = (sum(finals) / len(finals)) if finals else 0
        def gk(k):
            try:
                return (0, float(k))
            except (ValueError, TypeError):
                return (1, k)
        lines = "\n".join(f"   {g}등급 : {c}건  ({c*100//n}%)" for g, c in sorted(dist.items(), key=lambda kv: gk(kv[0])))
        messagebox.showinfo("누적 그레이딩 데이터",
            f"총 기록 : {n}건\n평균 최종등급 : {avg:.2f}\n\n[등급 분포]\n{lines}\n\n"
            f"데이터 파일:\n{LOG_CSV}\n\n※ 사업계획서 로드맵의 카드 상태 데이터베이스로 축적됩니다.")

    # ---------------- 진위 스크리닝 ----------------
    # 드롭다운 값 = 자주 쓰는 종류 + 이미 학습된 종류(중복 제거, 학습된 것 앞)
    COMMON_CATEGORIES = ["pokemon", "onepiece", "digimon", "nikke", "yugioh",
                         "mtg", "lorcana", "weiss", "sports"]

    def _category_values(self):
        learned = learn.list_categories()
        return learned + [c for c in self.COMMON_CATEGORIES if c not in learned]

    def _refresh_categories(self):
        if hasattr(self, "cat_box"):
            self.cat_box["values"] = self._category_values()

    # 종류(카테고리)로 카드 자동식별 → 카드명·세트·번호·희귀도·시세 표시
    _ID_GAMES = {"pokemon", "포켓몬", "yugioh", "유희왕", "onepiece", "one-piece", "원피스", "digimon", "디지몬"}

    def identify_card(self):
        cat = self.learn_cat.get().strip()
        if not cat:
            messagebox.showinfo("안내", "상단 '종류'에 게임을 선택/입력하세요.\n지원: pokemon / yugioh / onepiece / digimon")
            return
        # 식별은 앞면(아트) 기준. 원본 이미지 경로를 넘겨 detect_card가 처리.
        side = "front" if self.sides["front"].get("path") else ("back" if self.sides["back"].get("path") else None)
        path = self.sides[side]["path"] if side else None
        if not path:
            messagebox.showinfo("안내", "먼저 카드 이미지를 열어주세요 (📂 앞면 열기).")
            return

        self.status.config(text=f"🔎 '{cat}' 카드 식별 중... (OCR 로딩에 몇 초 걸릴 수 있어요)")
        self.root.update_idletasks()
        try:
            r = identify.identify(cat, path)
        except Exception as e:
            self.status.config(text="식별 실패")
            messagebox.showerror("식별 오류", str(e))
            return

        if r.get("unsupported"):
            self.status.config(text="식별: 미지원 종류")
            messagebox.showinfo("식별", r["unsupported"]); return

        if r.get("best"):
            b = r["best"]
            num = b.get("number") or b.get("passcode") or "-"
            price = f"{b['price'][1]} ({b['price'][0]})" if b.get("price") else "-"
            lines = [f"✅ 식별 결과  [신뢰도 {r['confidence']}]", "",
                     f"카드명 : {b.get('name')}",
                     f"세트   : {b.get('set')}",
                     f"번호   : {num}" + (f" / {b.get('printed_total')}" if b.get("printed_total") else ""),
                     f"희귀도 : {b.get('rarity')}",
                     f"시세   : {price}  (tcgplayer 등 해외시세, 참고용)"]
            if b.get("image"):
                lines.append(f"이미지 : {b['image']}")
            # 등급별 추정 시세(미감정 raw 시세 × 경험 배수) — CARDORA 등급 기준 하이라이트
            raw_val = b["price"][1] if b.get("price") else None
            cardora_g = self.comp["display_grade"] if self.comp else None
            est = graded_price.estimate_lines(raw_val, cardora_g)
            if raw_val is not None:
                lines.append("")
                lines.extend(est)
            others = r.get("candidates", [])[1:]
            if others:
                lines.append("")
                lines.append("기타 후보: " + ", ".join(str(c.get("name")) for c in others))
            lines.append("")
            lines.append(f"(OCR 읽음: {r.get('ocr')})")
            self.status.config(text=f"식별 완료: {b.get('name')}")
            messagebox.showinfo("🔎 카드 식별 결과", "\n".join(lines))
        else:
            self.status.config(text="식별 실패(매칭 없음)")
            messagebox.showinfo("🔎 식별 실패",
                                "카드명/번호를 읽지 못했거나 매칭이 없습니다.\n"
                                f"OCR 읽음: {r.get('ocr')}\n\n"
                                "홀로/비스듬한 폰 사진은 인식률이 낮습니다. 평판/문서 스캐너로 "
                                "반듯하게(600DPI+) 스캔하면 정확해집니다.")

    def learn_genuine(self):
        """현재 분석된 앞/뒤를 '검증된 정품'으로 카테고리 기준에 학습시킨다.
        종류별 정품 인쇄 서명 분포가 쌓일수록 가품 이상치 탐지가 정확해진다."""
        cat = self.learn_cat.get().strip()
        if not cat:
            messagebox.showinfo("안내", "먼저 상단 '종류'에 카드 종류를 입력하세요 (예: pokemon, onepiece, sports)."); return
        done = []
        for s, nm in [("front", "앞면"), ("back", "뒷면")]:
            r = self.sides[s].get("result")
            if r:
                ok, info = learn.record_result(cat, r, trusted=True)
                done.append(f"{nm}: {'학습됨(표본 '+str(info)+'개)' if ok else '건너뜀('+str(info)+')'}")
        if not done:
            messagebox.showinfo("안내", "먼저 [종합 분석]을 실행하세요."); return
        self._refresh_categories()
        messagebox.showinfo("정품 학습", f"'{cat}' 기준에 학습했습니다.\n\n" + "\n".join(done) +
                            "\n\n※ 반드시 '검증된 정품'만 학습시키세요. 가품을 학습시키면 기준이 오염됩니다.")

    def show_authenticity(self):
        cat = self.learn_cat.get().strip()
        lines = ["🛡  진위(정·가품) 확인\n"]
        any_res = False
        for s, nm in [("front", "앞면"), ("back", "뒷면")]:
            r = self.sides[s].get("result")
            if r and r.get("authenticity"):
                a = r["authenticity"]; any_res = True
                v = learn.verdict(cat, r)
                lines.append(f"[{nm}] 최종 진위: {v['level']}  (판단근거: {v['source']})")
                lines.append(f"    → {v['note']}")
                lines.append(f"    규칙형 스크리닝: {a['level']} (지표 {a['index']}/100, 인쇄패턴 {a['print_reg']}·디테일 {a['detail']})")
                if v.get("learned"):
                    sc = v["learned"]
                    extra = f" (표본 {sc['n']}개)" if sc.get("n") else ""
                    lines.append(f"    학습기준·{cat}: {sc['level']}{extra}")
        if not any_res:
            lines.append("먼저 [종합 분석]을 실행하면 자동 스크리닝 결과가 표시됩니다.\n")
        lines.append("\n──────────────────────────────")
        lines.append("⚠ 자동 스크리닝은 참고용이며 정품/가품을 확정하지 않습니다.")
        lines.append("   진위는 아래 실물 검사로 최종 확인하세요.\n")
        cl = grader.auth_checklist(cat)
        lines.append(f"[{cl.get('title', '실물 진위 체크리스트')}]" + (f"  (종류: {cat})" if cat else "  (공통)"))
        for i, c in enumerate(cl.get("items", []), 1):
            lines.append(f"  {i}. {c}")
        if cl.get("note"):
            lines.append(f"  ※ {cl['note']}")
        messagebox.showinfo("진위 확인 (정·가품)", "\n".join(lines))

    # ---------------- 리포트 저장 ----------------
    def save_report(self):
        if self.comp is None:
            messagebox.showinfo("안내", "분석 결과가 없습니다. 먼저 [종합 분석]을 실행하세요."); return
        cid = "CD-" + datetime.datetime.now().strftime("%Y-%H%M%S")
        def side_block(s):
            r = self.sides[s].get("result")
            if not r: return None
            return {
                "source_file": os.path.basename(self.sides[s]["path"] or ""),
                "centering": {"grade": r["centering"]["grade"],
                              "lr": r["centering"]["lr_exact"], "tb": r["centering"]["tb_exact"],
                              "tilt_deg": r["centering"].get("tilt_deg", 0.0),
                              "예상_PSA_BGS_CGC": r["centering"].get("graders", {})},
                "corners": {"grade": r["corners"]["grade"], "detail": r["corners"]["detail"]},
                "edges": {"grade": r["edges"]["grade"], "detail": r["edges"]["detail"]},
                "surface": {"grade": r["surface"]["grade"], "defect_pct": r["surface"]["defect_pct"], "blotch_pct": r["surface"]["blotch_pct"]},
                "print": {"grade": r["print"]["grade"], "sharpness": r["print"]["sharpness"]},
                "authenticity_screening": r.get("authenticity", {}),
            }
        report = {
            "cardora_id": cid,
            "analyzed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "final_grade": self.comp["display_grade"], "grade_name": self.comp["grade_name"], "grade_mean": self.comp["grade_mean"],
            "composite_criteria": self.comp["subs"],
            "weights": {"front": self.comp["w_front"], "back": self.comp["w_back"]},
            "front": side_block("front"), "back": side_block("back"),
            "reasoning": {k: v for k, v in self.explain.items()},
            "disclaimer": "AI 1차 자동 스크리닝 결과이며 최종 판정은 전문 평가자가 수행합니다.",
        }
        path = filedialog.asksaveasfilename(title="리포트 저장", defaultextension=".pdf",
            initialfile=f"{cid}_report.pdf",
            filetypes=[("PDF 리포트", "*.pdf"), ("텍스트 리포트", "*.txt"), ("JSON 데이터", "*.json")])
        if not path:
            return
        base = os.path.splitext(path)[0]
        # 1) TXT (사람이 읽는 리포트)
        txt_path = base + ".txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(self._build_text_report(cid))
        saved = [os.path.basename(txt_path)]
        # 2) JSON (데이터)
        json_path = base + ".json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        saved.append(os.path.basename(json_path))
        # 3) 오버레이 이미지
        for s in ("front", "back"):
            r = self.sides[s].get("result")
            if r:
                ov = grader.draw_zone_overlay(r["card_img"], r["centering"])
                ip = base + f"_{s}_overlay.png"
                cv2.imencode(".png", ov)[1].tofile(ip); saved.append(os.path.basename(ip))
                # 표면 결함/오염/글레어 위치 오버레이(어디가 문제인지 시각화)
                dov = grader.draw_defect_overlay(r["card_img"], r["centering"]["inner"])
                dp = base + f"_{s}_defects.png"
                cv2.imencode(".png", dov)[1].tofile(dp); saved.append(os.path.basename(dp))
        # 4) PDF (설명+항목별 점수+진위여부 + 오버레이 이미지를 한 파일로)
        pdf_path = base + ".pdf"
        try:
            self._save_pdf(cid, pdf_path); saved.append(os.path.basename(pdf_path))
        except Exception as e:
            print("[PDF] 생성 실패:", e)
        self.status.config(text="리포트 저장됨: " + ", ".join(saved))
        messagebox.showinfo("저장 완료", "리포트를 저장했습니다.\n\n" + "\n".join(saved))

    def _build_text_report(self, cid):
        c = self.comp
        L = []
        bar = "═" * 52
        L.append(bar)
        L.append("        CARDORA GRADING  분석 리포트")
        L.append(bar)
        L.append(f"인증번호 : {cid}")
        L.append(f"분석일시 : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        wf = int(c['w_front']*100); wb = int(c['w_back']*100)
        L.append(f"산정방식 : 앞면 {wf}% + 뒷면 {wb}% 가중, 최저 항목 기준(PSA식)")
        L.append("")
        L.append("─" * 52)
        L.append(f"■ 최종 종합 등급 :  {c['display_grade']}   {c['grade_name']} ({c['grade_mean']})")
        if c.get("confidence") is not None:
            L.append(f"  측정 신뢰도 : {c['confidence']}/100 ({c.get('confidence_note','-')})")
        L.append("─" * 52)
        L.append("■ 항목별 종합 등급")
        for k in ["CENTERING", "CORNERS", "EDGES", "SURFACE", "PRINT"]:
            L.append(f"    {CRIT_KOR[k]:<4} ({k:<9}) :  {c['subs'][k]:>2} 등급")
        L.append("")
        for s, nm in [("front", "앞면"), ("back", "뒷면")]:
            r = self.sides[s].get("result")
            if not r:
                continue
            cen = r["centering"]; gr = cen.get("graders", {})
            det = lambda d: " · ".join(f"{k} {v}%" for k, v in d.items())
            L.append(f"■ {nm} 상세  (파일: {os.path.basename(self.sides[s]['path'] or '-')})")
            L.append(f"    센터링 : {cen['grade']:>2}등급   L|R {cen['lr_exact']}   T|B {cen['tb_exact']}")
            L.append(f"    회전   : {cen.get('tilt_deg', 0.0):+.1f}°   ({cen.get('tilt_note', '-')})")
            L.append(f"             예상(참고)  PSA {gr.get('PSA','-')} · BGS {gr.get('BGS','-')} · CGC {gr.get('CGC','-')}")
            L.append(f"    모서리 : {r['corners']['grade']:>2}등급   {det(r['corners']['detail'])}")
            L.append(f"    테두리 : {r['edges']['grade']:>2}등급   {det(r['edges']['detail'])}")
            sf = r['surface']
            gl = f" · 반사광 {sf['glare_pct']}%" if sf.get('glare_pct') else ""
            L.append(f"    표면   : {sf['grade']:>2}등급   결함 {sf['defect_pct']}% · 오염 {sf['blotch_pct']}%{gl}")
            L.append(f"    인쇄   : {r['print']['grade']:>2}등급   선명도 {r['print']['sharpness']:.0f}(정규화) · 채도 {r['print']['saturation']:.0f}")
            au = r.get("authenticity")
            if au:
                L.append(f"    진위   : 스크리닝 {au['level']} (지표 {au['index']}/100, 인쇄망점 {au['print_reg']}·피크 {au.get('peak_ratio','-')}·디테일 {au['detail']}, 해상도신뢰 {au.get('res_conf','-')}/100) ※참고·확정아님")
            L.append("")
        L.append("─" * 52)
        L.append("■ 평가 근거")
        ex = self.explain or {}
        if ex.get("_SUMMARY"):
            L.append(f"  [종합] {ex['_SUMMARY']}")
        for k in ["CENTERING", "CORNERS", "EDGES", "SURFACE", "PRINT"]:
            if ex.get(k):
                L.append(f"  [{CRIT_KOR[k]}] {ex[k]}")
        L.append("")
        # 진위 스크리닝 종합(가장 보수적인 쪽 채택) — 가품 의심 카드 필터링용
        auths = [self.sides[s]["result"].get("authenticity") for s in ("front", "back")
                 if self.sides[s].get("result")]
        auths = [a for a in auths if a]
        if auths:
            cat = self.learn_cat.get().strip()
            # 앞/뒤 각각의 최종 진위(규칙형+학습기준 승격) 중 더 의심스러운 쪽을 대표로
            vs = [learn.verdict(cat, self.sides[s]["result"])
                  for s in ("front", "back") if self.sides[s].get("result")]
            worst = min(vs, key=lambda v: learn.RANK.get(v["level"], 4))
            L.append("─" * 52)
            L.append(f"■ 진위 스크리닝(참고) : {worst['level']}  (판단근거: {worst['source']})")
            L.append(f"  {worst['note']}")
        # 종류별 실물 진위 체크리스트(2차 검수자용)
        cl = grader.auth_checklist(self.learn_cat.get().strip())
        L.append("─" * 52)
        L.append(f"■ 2차 검수 체크리스트 — {cl.get('title', '공통')}")
        for i, c in enumerate(cl.get("items", []), 1):
            L.append(f"  {i}. {c}")
        if cl.get("note"):
            L.append(f"  ※ {cl['note']}")
        L.append("─" * 52)
        L.append("※ 본 결과는 전문 평가자 검수를 위한 AI 1차 자동 스크리닝입니다.")
        L.append("   최종 판정은 전문 평가자가 수행합니다.")
        L.append("   ERROR(제조·인쇄 오류)는 전문 평가자가 별도 확인합니다.")
        L.append("   진위(정·가품)는 자동 판정하지 않으며, 실물 정밀검사(블랙코어·확대·대조)로 확정합니다.")
        L.append("   PSA·BGS·CGC 예상은 센터링 허용오차 경향을 근사한 참고 추정치이며 각 감정기관의 공식 결과와 무관합니다.")
        L.append(bar)
        L.append("        카드의 가치를, 정확하게 평가합니다.  ·  CARDORA GRADING")
        L.append(bar)
        return "\n".join(L)

    @staticmethod
    def _report_font(size, bold=False):
        # Windows 기본 한글 폰트(맑은 고딕). 없으면 굴림/기본으로 폴백.
        cands = ([r"C:\Windows\Fonts\malgunbd.ttf"] if bold else []) + \
                [r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\gulim.ttc"]
        for p in cands:
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    def _save_pdf(self, cid, pdf_path):
        """텍스트 리포트(설명+항목별 점수+진위여부)와 오버레이 이미지를 한 PDF로 저장.
        추가 라이브러리 없이 Pillow만 사용(텍스트를 이미지 페이지에 렌더 → 멀티페이지 PDF)."""
        W, H, MARGIN, LH = 1240, 1754, 70, 30
        body = self._report_font(22)
        maxw = W - 2 * MARGIN
        pages = []

        def new_page():
            img = Image.new("RGB", (W, H), (250, 250, 250))
            return img, ImageDraw.Draw(img)

        def wrap(line):
            if not line:
                return [""]
            out, cur = [], ""
            for ch in line:
                if body.getlength(cur + ch) <= maxw:
                    cur += ch
                else:
                    out.append(cur); cur = ch
            out.append(cur)
            return out

        img, d = new_page(); y = MARGIN
        for raw in self._build_text_report(cid).split("\n"):
            for seg in wrap(raw):
                if y > H - MARGIN:
                    pages.append(img); img, d = new_page(); y = MARGIN
                d.text((MARGIN, y), seg, font=body, fill=(25, 25, 30)); y += LH
        pages.append(img)

        # 오버레이 이미지 페이지(센터링 존 + 표면 결함 위치)
        title_f = self._report_font(28, True)
        for s, nm in [("front", "앞면"), ("back", "뒷면")]:
            r = self.sides[s].get("result")
            if not r:
                continue
            shots = [(f"{nm} · 센터링", grader.draw_zone_overlay(r["card_img"], r["centering"])),
                     (f"{nm} · 표면 결함/오염", grader.draw_defect_overlay(r["card_img"], r["centering"]["inner"]))]
            for title, bgr in shots:
                pim = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cw, ch = W - 2 * MARGIN, H - 2 * MARGIN - 50
                sc = min(cw / pim.width, ch / pim.height)
                pim = pim.resize((max(1, int(pim.width * sc)), max(1, int(pim.height * sc))))
                img, d = new_page()
                d.text((MARGIN, MARGIN - 40), title, font=title_f, fill=(25, 25, 30))
                img.paste(pim, (MARGIN + (cw - pim.width) // 2, MARGIN + 30))
                pages.append(img)

        pages[0].save(pdf_path, save_all=True, append_images=pages[1:], resolution=150.0)


def main():
    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.2)
    except Exception:
        pass
    CardoraApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
