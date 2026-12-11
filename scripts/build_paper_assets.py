r"""Deterministic, zero-external-plotting-dependency figure & LaTeX table generator for the HARP-Q arXiv paper.

Produces crisp publication-quality vector SVG, vector PDF 1.4, and high-DPI PNG figures plus
`\input`-ready LaTeX tables grounded strictly in HARP-Q's sealed G61-G73 evidence ledgers.

Zero pip dependencies beyond stdlib + Pillow (for optional PNG preview rasterization); vector
SVG and vector PDF 1.4 are emitted directly by a clean pure-Python 2D vector canvas so the
package builds identically on macOS, Linux, and CI with no matplotlib/LaTeX required.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# Colorblind-safe Okabe-Ito / publication palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6B7280",
    "lightgray": "#E5E7EB",
    "dark": "#111827",
    "bg": "#FFFFFF",
    "panel": "#F9FAFB",
}

SEALED_LEDGERS = [
    "docs/evidence/g61_g63_diverse_colibri.sha256",
    "docs/evidence/g64_g67_colibri_surpass.sha256",
    "docs/evidence/g68_g69_small_pc_giant_models.sha256",
    "docs/evidence/g70_g71_deepseek70b_fast_streaming.sha256",
    "docs/evidence/g72_deepseek70b_open_speculative.sha256",
    "docs/evidence/g73_gptoss120b_small_pc_moe.sha256",
    "docs/evidence/g74_glm53_744b_small_pc_moe.sha256",
    "docs/evidence/g75_glm53_744b_mtp_pipe_speedup.sha256",
    "docs/evidence/g76_sm89_prefill_speedup.sha256",
]


def _hex_to_rgb01(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0


def _hex_to_rgb255(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _pdf_escape(text: str) -> str:
    # Keep PDF Helvetica WinAnsi clean ASCII/Latin-1
    repl = {
        "\u00d7": "x",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2192": "->",
        "\u2014": "--",
        "\u2013": "-",
        "\u0394": "d",
        "\u00b5": "u",
        "\u00b7": "*",
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    out = []
    for ch in text:
        code = ord(ch)
        if ch in ("\\", "(", ")"):
            out.append("\\" + ch)
        elif 32 <= code <= 126:
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


class VectorCanvas:
    """Simultaneous pure-Python SVG + Vector PDF 1.4 + high-DPI PNG canvas."""

    def __init__(self, width: float, height: float) -> None:
        self.w = float(width)
        self.h = float(height)
        self._svg: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" '
            f'viewBox="0 0 {width:.1f} {height:.1f}">',
            '<style>text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        ]
        self._pdf: List[str] = []
        self._ops: List[tuple] = []
        self.rect(0, 0, width, height, fill=PALETTE["bg"])

    def _py(self, y: float) -> float:
        return self.h - y

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: Optional[str] = None,
        stroke: Optional[str] = None,
        stroke_width: float = 1.0,
        rx: float = 0.0,
    ) -> None:
        attrs = [f'x="{x:.2f}"', f'y="{y:.2f}"', f'width="{w:.2f}"', f'height="{h:.2f}"']
        if rx > 0:
            attrs.append(f'rx="{rx:.2f}"')
        attrs.append(f'fill="{fill or "none"}"')
        if stroke:
            attrs.append(f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"')
        self._svg.append("<rect " + " ".join(attrs) + "/>")

        self._pdf.append("q")
        if fill:
            r, g, b = _hex_to_rgb01(fill)
            self._pdf.append(f"{r:.3f} {g:.3f} {b:.3f} rg")
        if stroke:
            r, g, b = _hex_to_rgb01(stroke)
            self._pdf.append(f"{r:.3f} {g:.3f} {b:.3f} RG {stroke_width:.2f} w")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self._pdf.append(f"{x:.2f} {self._py(y + h):.2f} {w:.2f} {h:.2f} re {op}")
        self._pdf.append("Q")
        self._ops.append(("rect", x, y, w, h, fill, stroke, stroke_width))

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = PALETTE["dark"],
        stroke_width: float = 1.0,
        dash: Optional[Tuple[float, float]] = None,
    ) -> None:
        d_attr = f' stroke-dasharray="{dash[0]:.1f},{dash[1]:.1f}"' if dash else ""
        self._svg.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{d_attr}/>'
        )
        r, g, b = _hex_to_rgb01(stroke)
        self._pdf.append("q")
        if dash:
            self._pdf.append(f"[{dash[0]:.1f} {dash[1]:.1f}] 0 d")
        self._pdf.append(f"{r:.3f} {g:.3f} {b:.3f} RG {stroke_width:.2f} w")
        self._pdf.append(f"{x1:.2f} {self._py(y1):.2f} m {x2:.2f} {self._py(y2):.2f} l S")
        self._pdf.append("Q")
        self._ops.append(("line", x1, y1, x2, y2, stroke, stroke_width, dash))

    def polyline(
        self,
        pts: Sequence[Tuple[float, float]],
        *,
        stroke: str = PALETTE["blue"],
        stroke_width: float = 2.0,
        dash: Optional[Tuple[float, float]] = None,
    ) -> None:
        if len(pts) < 2:
            return
        pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        d_attr = f' stroke-dasharray="{dash[0]:.1f},{dash[1]:.1f}"' if dash else ""
        self._svg.append(
            f'<polyline fill="none" points="{pts_str}" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linejoin="round" stroke-linecap="round"{d_attr}/>'
        )
        r, g, b = _hex_to_rgb01(stroke)
        self._pdf.append("q")
        if dash:
            self._pdf.append(f"[{dash[0]:.1f} {dash[1]:.1f}] 0 d")
        self._pdf.append(f"{r:.3f} {g:.3f} {b:.3f} RG {stroke_width:.2f} w 1 J 1 j")
        cmds = [f"{pts[0][0]:.2f} {self._py(pts[0][1]):.2f} m"]
        for x, y in pts[1:]:
            cmds.append(f"{x:.2f} {self._py(y):.2f} l")
        self._pdf.append(" ".join(cmds) + " S")
        self._pdf.append("Q")
        for a, b_pt in zip(pts[:-1], pts[1:]):
            self._ops.append(("line", a[0], a[1], b_pt[0], b_pt[1], stroke, stroke_width, dash))

    def circle(
        self,
        cx: float,
        cy: float,
        rad: float,
        *,
        fill: str = PALETTE["blue"],
        stroke: str = "#FFFFFF",
        stroke_width: float = 1.2,
    ) -> None:
        self._svg.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{rad:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"/>'
        )
        # Approximate circle with 4 cubic Bezier segments in PDF
        k = 0.55228475 * rad
        py = self._py(cy)
        rf, gf, bf = _hex_to_rgb01(fill)
        rs, gs, bs = _hex_to_rgb01(stroke)
        self._pdf.append("q")
        self._pdf.append(f"{rf:.3f} {gf:.3f} {bf:.3f} rg {rs:.3f} {gs:.3f} {bs:.3f} RG {stroke_width:.2f} w")
        self._pdf.append(
            f"{cx + rad:.2f} {py:.2f} m "
            f"{cx + rad:.2f} {py + k:.2f} {cx + k:.2f} {py + rad:.2f} {cx:.2f} {py + rad:.2f} c "
            f"{cx - k:.2f} {py + rad:.2f} {cx - rad:.2f} {py + k:.2f} {cx - rad:.2f} {py:.2f} c "
            f"{cx - rad:.2f} {py - k:.2f} {cx - k:.2f} {py - rad:.2f} {cx:.2f} {py - rad:.2f} c "
            f"{cx + k:.2f} {py - rad:.2f} {cx + rad:.2f} {py - k:.2f} {cx + rad:.2f} {py:.2f} c B"
        )
        self._pdf.append("Q")
        self._ops.append(("circle", cx, cy, rad, fill, stroke, stroke_width))

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        size: float = 11.0,
        color: str = PALETTE["dark"],
        weight: str = "normal",
        anchor: str = "start",  # start | middle | end
        rotate: float = 0.0,
    ) -> None:
        fw = ' font-weight="bold"' if weight == "bold" else ""
        tr = f' transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"' if rotate != 0 else ""
        self._svg.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:.1f}" fill="{color}" '
            f'text-anchor="{anchor}"{fw}{tr}>{html.escape(s)}</text>'
        )
        # Approximate Helvetica text width for PDF alignment
        est_w = len(s) * size * (0.54 if weight == "bold" else 0.50)
        dx = 0.0 if anchor == "start" else (-est_w * 0.5 if anchor == "middle" else -est_w)
        font_key = "/F2" if weight == "bold" else "/F1"
        r, g, b = _hex_to_rgb01(color)
        esc = _pdf_escape(s)
        self._pdf.append("q")
        self._pdf.append(f"{r:.3f} {g:.3f} {b:.3f} rg BT {font_key} {size:.1f} Tf")
        if rotate == 0:
            self._pdf.append(f"1 0 0 1 {x + dx:.2f} {self._py(y):.2f} Tm ({esc}) Tj ET")
        else:
            rad = math.radians(-rotate)
            ca, sa = math.cos(rad), math.sin(rad)
            px = x + dx * ca
            py = self._py(y) + dx * sa
            self._pdf.append(f"{ca:.4f} {sa:.4f} {-sa:.4f} {ca:.4f} {px:.2f} {py:.2f} Tm ({esc}) Tj ET")
        self._pdf.append("Q")
        self._ops.append(("text", x, y, s, size, color, weight, anchor, rotate))

    def save_all(self, stem: Path) -> None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        # 1. SVG
        (stem.with_suffix(".svg")).write_text("\n".join(self._svg + ["</svg>"]) + "\n", encoding="utf-8")

        # 2. Vector PDF 1.4 (Helvetica + Helvetica-Bold built-in Type1 fonts)
        stream_bytes = ("\n".join(self._pdf) + "\n").encode("latin-1")
        objs = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            (
                f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
                f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n"
            ).encode("latin-1"),
            b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
            f"6 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"endstream\nendobj\n",
        ]
        pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(pdf))
            pdf.extend(o)
        xref_off = len(pdf)
        pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        pdf.extend(
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n".encode("latin-1")
        )
        stem.with_suffix(".pdf").write_bytes(pdf)

        # 3. High-DPI PNG preview via Pillow (2x supersampled!)
        if HAS_PIL:
            sc = 2
            img = Image.new("RGB", (int(self.w * sc), int(self.h * sc)), (255, 255, 255))
            draw = ImageDraw.Draw(img)

            def get_font(sz: float, weight: str):
                px = max(10, int(round(sz * sc)))
                cands = (
                    ["/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
                    if weight == "bold"
                    else ["/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
                )
                for fp in cands:
                    if Path(fp).exists():
                        try:
                            idx = 1 if (fp.endswith(".ttc") and weight == "bold") else 0
                            return ImageFont.truetype(fp, px, index=idx)
                        except OSError:
                            continue
                return ImageFont.load_default()

            for op in self._ops:
                kind = op[0]
                if kind == "rect":
                    _, x, y, w, h, fill, stroke, sw = op
                    box = [x * sc, y * sc, (x + w) * sc, (y + h) * sc]
                    draw.rectangle(
                        box,
                        fill=_hex_to_rgb255(fill) if fill else None,
                        outline=_hex_to_rgb255(stroke) if stroke else None,
                        width=max(1, int(round(sw * sc))) if stroke else 0,
                    )
                elif kind == "line":
                    _, x1, y1, x2, y2, stroke, sw, dash = op
                    col = _hex_to_rgb255(stroke)
                    lw = max(1, int(round(sw * sc)))
                    if not dash:
                        draw.line([x1 * sc, y1 * sc, x2 * sc, y2 * sc], fill=col, width=lw)
                    else:
                        dx, dy = x2 - x1, y2 - y1
                        dist = math.hypot(dx, dy)
                        if dist > 0:
                            ux, uy = dx / dist, dy / dist
                            pos = 0.0
                            on = True
                            while pos < dist:
                                seg = dash[0] if on else dash[1]
                                nxt = min(dist, pos + seg)
                                if on:
                                    draw.line(
                                        [(x1 + ux * pos) * sc, (y1 + uy * pos) * sc,
                                         (x1 + ux * nxt) * sc, (y1 + uy * nxt) * sc],
                                        fill=col,
                                        width=lw,
                                    )
                                pos = nxt
                                on = not on
                elif kind == "circle":
                    _, cx, cy, rad, fill, stroke, sw = op
                    box = [(cx - rad) * sc, (cy - rad) * sc, (cx + rad) * sc, (cy + rad) * sc]
                    draw.ellipse(
                        box,
                        fill=_hex_to_rgb255(fill),
                        outline=_hex_to_rgb255(stroke),
                        width=max(1, int(round(sw * sc))),
                    )
                elif kind == "text":
                    _, x, y, s, sz, color, weight, anchor, rotate = op
                    fnt = get_font(sz, weight)
                    col = _hex_to_rgb255(color)
                    bbox = draw.textbbox((0, 0), s, font=fnt)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    if rotate == 0:
                        tx = x * sc if anchor == "start" else (x * sc - tw / 2 if anchor == "middle" else x * sc - tw)
                        ty = y * sc - th * 0.85
                        draw.text((tx, ty), s, fill=col, font=fnt)
                    else:
                        txt_img = Image.new("RGBA", (int(tw + 20), int(th + 20)), (0, 0, 0, 0))
                        td = ImageDraw.Draw(txt_img)
                        td.text((10, 10 - bbox[1]), s, fill=col + (255,), font=fnt)
                        rot = txt_img.rotate(-rotate, expand=True)
                        px = int(x * sc - rot.width / 2)
                        py = int(y * sc - rot.height / 2)
                        img.paste(rot, (px, py), rot)
            img.save(stem.with_suffix(".png"))


def build_fig1_small_pc_moe(out_dir: Path) -> None:
    """Fig 1: Two-panel Small-PC MoE Pareto:
    Left: Qwen3-Coder-30B-A3B Combined PC Memory (VRAM+RAM) vs Throughput (HARP-Q vs Colibri v2.4.0, G68).
    Right: Frontier gpt-oss:120b (116.8B) across 4-20 GB VRAM + 0.242 GB Host RAM (paged_p2 vs prog_p1_p2 vs p1, G73).
    """
    c = VectorCanvas(940, 385)
    c.text(470, 24, "Zero-Host-RAM-Mirror Frontier MoE Scaling on Consumer GPUs (Exclusive RTX 4090, Sealed G68 & G73)", size=13.5, weight="bold", anchor="middle")

    # ---- LEFT PANEL: Qwen3-Coder-30B-A3B Combined PC Memory vs Tok/s ----
    lx, ly, lw, lh = 66, 62, 385, 250
    c.rect(lx, ly, lw, lh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(lx + lw / 2, ly - 10, "(a) Qwen3-Coder-30B-A3B (30.5B): Combined PC Mem vs Speed", size=11.0, weight="bold", anchor="middle")

    def map_l(mem_gb: float, tps: float) -> Tuple[float, float]:
        px = lx + (mem_gb / 40.0) * lw
        py = ly + lh - (tps / 170.0) * lh
        return px, py

    for yv in [0, 40, 80, 120, 160]:
        _, py = map_l(0, yv)
        c.line(lx, py, lx + lw, py, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(lx - 7, py + 4, str(yv), size=9.5, color=PALETTE["gray"], anchor="end")
    for xv in [0, 8, 16, 24, 32, 40]:
        px, _ = map_l(xv, 0)
        c.line(px, ly, px, ly + lh, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(px, ly + lh + 15, f"{xv}", size=9.5, color=PALETTE["gray"], anchor="middle")

    # 16 GB PC RAM boundary line
    px16, _ = map_l(16.0, 0)
    c.line(px16, ly, px16, ly + lh, stroke=PALETTE["vermilion"], stroke_width=1.2, dash=(4, 3))
    c.text(px16 + 4, ly + 15, "16 GB PC limit", size=8.5, color=PALETTE["vermilion"], weight="bold")

    # Data series (verbatim G68)
    colibri_pts = [(21.0, 24.73), (25.0, 29.52), (29.1, 38.54), (33.1, 60.98), (36.1, 113.77)]
    hq_p2_pts = [(4.63, 9.98), (6.19, 14.21), (8.15, 22.64), (12.05, 39.72), (16.40, 148.52)]
    hq_prog_pts = [(9.65, 154.10), (12.05, 142.87), (19.86, 135.62)]
    hq_p1_pts = [(4.63, 23.26), (6.19, 41.16), (8.15, 52.30)]

    c.polyline([map_l(*p) for p in colibri_pts], stroke=PALETTE["vermilion"], stroke_width=2.2, dash=(5, 3))
    for p in colibri_pts:
        c.circle(*map_l(*p), 4.2, fill=PALETTE["vermilion"])

    c.polyline([map_l(*p) for p in hq_p2_pts], stroke=PALETTE["blue"], stroke_width=2.3)
    for p in hq_p2_pts:
        c.circle(*map_l(*p), 4.2, fill=PALETTE["blue"])

    c.polyline([map_l(*p) for p in hq_p1_pts], stroke=PALETTE["sky"], stroke_width=2.0, dash=(3, 2))
    for p in hq_p1_pts:
        c.circle(*map_l(*p), 3.8, fill=PALETTE["sky"])

    for p in hq_prog_pts:
        c.circle(*map_l(*p), 5.0, fill=PALETTE["teal"])

    # Direct key annotations (non-overlapping with generous whitespace)
    px96, py96 = map_l(9.65, 154.10)
    c.text(px96 - 10, py96 - 4, "9.6G: 154.1", size=8.2, color=PALETTE["teal"], weight="bold", anchor="end")
    px12, py12 = map_l(12.05, 142.87)
    c.line(px12 - 3, py12 + 4, lx + 92, py12 + 26, stroke=PALETTE["teal"], stroke_width=0.9, dash=(2, 2))
    c.text(lx + 90, py12 + 36, "prog_p1_hot_p2: 142.9 (3.7x)", size=8.2, color=PALETTE["teal"], weight="bold", anchor="middle")
    px16r, py16r = map_l(16.40, 148.52)
    c.text(px16r + 10, py16r + 9, "res_p2: 148.5 (2.4x)", size=8.3, color=PALETTE["blue"], weight="bold")
    px, py = map_l(36.1, 113.77)
    c.text(px - 6, py + 15, "Colibri auto (17G RAM)", size=8.2, color=PALETTE["vermilion"], anchor="end")
    px, py = map_l(21.0, 24.73)
    c.text(px + 6, py + 11, "Colibri 4G (21G tot)", size=8.2, color=PALETTE["vermilion"])
    px, py = map_l(4.63, 9.98)
    c.text(px + 7, py + 4, "4.6G tot", size=8.0, color=PALETTE["blue"])

    c.text(lx + lw / 2, ly + lh + 34, "Combined PC Memory: GPU VRAM + Host Peak RSS (GB)", size=10.0, weight="bold", anchor="middle")
    c.text(20, ly + lh / 2, "Steady Decode (tok/s)", size=10.0, weight="bold", anchor="middle", rotate=-90)

    # Legend left (cleanly spaced, zero overlap)
    c.rect(lx, ly + lh + 44, lw, 22, fill="#FFFFFF", stroke=PALETTE["lightgray"])
    items_l = [
        (lx + 11, PALETTE["blue"], "HARP-Q p2"),
        (lx + 92, PALETTE["teal"], "HARP-Q prog"),
        (lx + 188, PALETTE["sky"], "HARP-Q p1"),
        (lx + 266, PALETTE["vermilion"], "Colibri (17G RAM)"),
    ]
    for cx_leg, col, lbl in items_l:
        c.circle(cx_leg, ly + lh + 55, 3.6, fill=col)
        c.text(cx_leg + 7, ly + lh + 58.5, lbl, size=8.0)

    # ---- RIGHT PANEL: gpt-oss:120b (116.8B) across 4-20 GB VRAM (G73) ----
    rx, ry, rw, rh = 528, 62, 385, 250
    c.rect(rx, ry, rw, rh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(rx + rw / 2, ry - 10, "(b) OpenAI gpt-oss:120b (116.8B, 0.24 GB RAM): 4-20 GB VRAM", size=11.0, weight="bold", anchor="middle")

    tiers = [4, 8, 12, 16, 20]
    p2_vals = [2.85, 4.05, 5.28, 7.43, 7.53]
    prog_vals = [3.59, 5.31, 6.90, 9.20, 10.81]
    p1_vals = [5.06, 8.07, 12.69, 21.43, 33.36]

    def map_r(idx: int, tps: float) -> Tuple[float, float]:
        gx = rx + 38 + idx * 78
        py = ry + rh - (tps / 38.0) * rh
        return gx, py

    for yv in [0, 5, 10, 15, 20, 25, 30, 35]:
        _, py = map_r(0, yv)
        c.line(rx, py, rx + rw, py, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(rx - 7, py + 4, str(yv), size=9.5, color=PALETTE["gray"], anchor="end")

    bar_w = 18.0
    for i, t_gb in enumerate(tiers):
        gx, _ = map_r(i, 0)
        c.text(gx, ry + rh + 15, f"{t_gb} GB", size=9.5, color=PALETTE["dark"], anchor="middle", weight="bold")
        for j, (val, col) in enumerate([(p2_vals[i], PALETTE["blue"]), (prog_vals[i], PALETTE["teal"]), (p1_vals[i], PALETTE["orange"])]):
            bx = gx + (j - 1.5) * (bar_w + 2)
            bh = (val / 38.0) * rh
            c.rect(bx, ry + rh - bh, bar_w, bh, fill=col)
            c.text(bx + bar_w / 2, ry + rh - bh - 4, f"{val:.1f}" if val >= 10 else f"{val:.2f}", size=7.6, color=col, anchor="middle", weight="bold")

    c.text(rx + 25, ry + 18, "Host RAM = 0.242 GB at all tiers (968x < BF16)", size=8.8, color=PALETTE["navy"], weight="bold")
    c.text(rx + 25, ry + 32, "prog_p1_p2: +24%..+44% tok/s, -25%..-30% SSD, PPL 51.48 vs 52.60", size=8.2, color=PALETTE["teal"])
    c.text(rx + rw / 2, ry + rh + 34, "Consumer GPU VRAM Budget Tier (4,608 Experts, O_DIRECT + CRC32C)", size=10.0, weight="bold", anchor="middle")
    c.text(485, ry + rh / 2, "Steady Decode (tok/s)", size=10.0, weight="bold", anchor="middle", rotate=-90)

    c.rect(rx, ry + rh + 44, rw, 22, fill="#FFFFFF", stroke=PALETTE["lightgray"])
    items_r = [
        (rx + 12, PALETTE["blue"], "paged_p2 (4.5b)"),
        (rx + 126, PALETTE["teal"], "paged_prog_p1_p2 (Top-2)"),
        (rx + 278, PALETTE["orange"], "paged_p1 (2.5b)"),
    ]
    for cx_leg, col, lbl in items_r:
        c.rect(cx_leg - 4, ry + rh + 51, 8, 8, fill=col)
        c.text(cx_leg + 8, ry + rh + 58.5, lbl, size=8.2)

    c.save_all(out_dir / "fig1_small_pc_memory_pareto")


def build_fig2_deepseek70b_ssd_wall(out_dir: Path) -> None:
    """Fig 2: Breaking the Dense 70.6B (DeepSeek-R1-Distill-Llama-70B) 35.3 GB/tok SSD Wall (G69-G72)."""
    c = VectorCanvas(940, 390)
    c.text(470, 24, "Breaking the Dense 70.6B (35.3 GB/tok) NVMe SSD Wall Without Retraining (Sealed G69-G72)", size=13.5, weight="bold", anchor="middle")

    # ---- LEFT PANEL: Horizontal Bar Chart of SSD GB/tok Reduction (log-friendly linear + exact labels) ----
    lx, ly, lw, lh = 195, 62, 280, 255
    c.rect(lx, ly, lw, lh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(lx + lw / 2, ly - 10, "(a) Streamed SSD Traffic per Token (GB/tok, lower is better)", size=10.5, weight="bold", anchor="middle")

    rows = [
        ("G69 Serial res0 (3.4G)", 35.30, 0.070, PALETTE["gray"]),
        ("G70 Pipelined res28 (15G)", 22.94, 0.243, PALETTE["sky"]),
        ("G72 1B->70B res0 (6.1G)", 11.22, 0.532, PALETTE["blue"]),
        ("G71 HQDN2 40% gap<=1", 10.27, 0.239, PALETTE["purple"]),
        ("G71 HQDN2 40% gap=0", 8.64, 0.177, PALETTE["purple"]),
        ("G72 8B->70B res20 (17G)", 6.12, 1.026, PALETTE["blue"]),
        ("G72+G71 8B->HQDN2 40%", 4.54, 0.943, PALETTE["teal"]),
        ("G70-C parB=16 open (5.9G)", 2.21, 2.520, PALETTE["orange"]),
        ("G70-B RAG lookup (15G)", 1.91, 2.941, PALETTE["teal"]),
        ("G70+G71 RAG stacked", 0.856, 3.933, PALETTE["navy"]),
    ]

    for xv in [0, 10, 20, 30, 35]:
        px = lx + (xv / 38.0) * lw
        c.line(px, ly, px, ly + lh, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(px, ly + lh + 15, str(xv), size=9.0, color=PALETTE["gray"], anchor="middle")

    step_y = lh / len(rows)
    for i, (lbl, gb_tok, tps, col) in enumerate(rows):
        yc = ly + i * step_y + step_y * 0.5
        bh = step_y * 0.62
        bw = max(3.0, (gb_tok / 38.0) * lw)
        c.rect(lx, yc - bh / 2, bw, bh, fill=col)
        c.text(lx - 6, yc + 3.5, lbl, size=8.6, color=PALETTE["dark"], anchor="end")
        lbl_val = f"{gb_tok:.2f} GB ({tps:.2f} t/s)" if gb_tok >= 1.0 else f"{gb_tok:.3f} GB ({tps:.2f} t/s)"
        tx = lx + bw + 5 if bw < lw * 0.62 else lx + bw - 5
        anc = "start" if bw < lw * 0.62 else "end"
        tcol = PALETTE["dark"] if bw < lw * 0.62 else "#FFFFFF"
        c.text(tx, yc + 3.5, lbl_val, size=7.8, color=tcol, weight="bold", anchor=anc)

    c.text(lx + lw / 2, ly + lh + 34, "Physical O_DIRECT / io_uring NVMe Bytes Read per Token (GB/tok)", size=9.8, weight="bold", anchor="middle")

    # ---- RIGHT PANEL: G71 Dense SwiGLU Granularity Proof (blk=1 vs blk=16/32/128, WikiText-2 TEST 127t) ----
    rx, ry, rw, rh = 550, 62, 365, 255
    c.rect(rx, ry, rw, rh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(rx + rw / 2, ry - 10, "(b) G71 Granularity Law: Why Coarse Static Blocks Fail SwiGLU", size=10.5, weight="bold", anchor="middle")

    bars = [
        ("Dense\n100%", 26.24, PALETTE["gray"], "0.0%"),
        ("blk=1\n50% e4", 25.67, PALETTE["teal"], "-2.2%"),
        ("blk=1\n40% e4", 26.31, PALETTE["teal"], "+0.3%"),
        ("blk=1\n30% e4", 36.75, PALETTE["orange"], "+40%"),
        ("blk=16\ncoact", 44.87, PALETTE["vermilion"], "+71%"),
        ("blk=32\ncoact", 51.46, PALETTE["vermilion"], "+96%"),
        ("blk=128\ncoact", 76.41, PALETTE["vermilion"], "+191%"),
    ]

    for yv in [0, 20, 40, 60, 80]:
        py = ry + rh - (yv / 88.0) * rh
        c.line(rx, py, rx + rw, py, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(rx - 7, py + 4, str(yv), size=9.0, color=PALETTE["gray"], anchor="end")

    # Dense reference dashed line
    py_ref = ry + rh - (26.24 / 88.0) * rh
    c.line(rx, py_ref, rx + rw, py_ref, stroke=PALETTE["teal"], stroke_width=1.2, dash=(4, 3))

    bw_r = 34.0
    gap = (rw - 24) / len(bars)
    for i, (lbl, ppl, col, delta) in enumerate(bars):
        bx = rx + 12 + i * gap + (gap - bw_r) * 0.5
        bh = (ppl / 88.0) * rh
        c.rect(bx, ry + rh - bh, bw_r, bh, fill=col)
        c.text(bx + bw_r / 2, ry + rh - bh - 12, f"{ppl:.1f}", size=8.2, color=col, weight="bold", anchor="middle")
        c.text(bx + bw_r / 2, ry + rh - bh - 3, delta, size=7.5, color=PALETTE["dark"], anchor="middle")
        l1, l2 = lbl.split("\n")
        c.text(bx + bw_r / 2, ry + rh + 13, l1, size=8.0, color=PALETTE["dark"], anchor="middle", weight="bold")
        c.text(bx + bw_r / 2, ry + rh + 23, l2, size=7.6, color=PALETTE["gray"], anchor="middle")

    c.text(rx + 14, ry + 17, "WikiText-2 TEST (127t, zero calibration for blk=1)", size=8.3, color=PALETTE["navy"], weight="bold")
    c.text(rx + 14, ry + 30, "HQDN0002 physical io_uring 40%: PPL 28.68 (+2.87%)", size=8.1, color=PALETTE["teal"])
    c.text(508, ry + rh / 2, "Held-Out Perplexity (lower is better)", size=9.8, weight="bold", anchor="middle", rotate=-90)

    c.save_all(out_dir / "fig2_deepseek70b_ssd_wall")


def build_fig3_mistral_and_rht32(out_dir: Path) -> None:
    """Fig 3: Left (G67): Pure C++17/CUDA harpq_run vs llama.cpp Q4_K_M FA1 across d=16..2048.
    Right (G65-C): Matched-Block RHT-32 + g=32 (HQSP0002) beating Colibri Q4_K_M on Qwen3-1.7B.
    """
    c = VectorCanvas(940, 380)
    c.text(470, 24, "Pure C++17/CUDA Decode Scaling (G67) & Matched-Block RHT-32 Compact-Model Recovery (G65-C)", size=13.2, weight="bold", anchor="middle")

    # ---- LEFT PANEL: G67 Context-Depth Decode Scaling ----
    lx, ly, lw, lh = 66, 62, 390, 245
    c.rect(lx, ly, lw, lh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(lx + lw / 2, ly - 10, "(a) Mistral-7B Pure C++ harpq_run vs llama.cpp FA1 (d=16..2048)", size=10.5, weight="bold", anchor="middle")

    depths = [16, 256, 512, 1024, 2048]
    xs = [0, 1, 2, 3, 4]
    s_p1 = [272.83, 266.26, 258.13, 244.13, 220.53]
    s_p2 = [203.96, 200.21, 195.81, 187.67, 173.46]
    s_q4t = [193.57, 190.19, 186.22, 178.86, 165.95]
    s_q4e = [182.05, 179.06, 175.56, 169.05, 157.47]
    s_llama = [162.90, 161.56, 160.24, 155.91, 151.64]
    s_p3 = [145.12, 143.21, 141.02, 136.77, 129.12]

    def map_l(idx: int, v: float) -> Tuple[float, float]:
        px = lx + 24 + (idx / 4.0) * (lw - 104)
        py = ly + lh - ((v - 100.0) / 190.0) * lh
        return px, py

    for yv in [120, 160, 200, 240, 280]:
        _, py = map_l(0, yv)
        c.line(lx, py, lx + lw, py, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(lx - 7, py + 4, str(yv), size=9.2, color=PALETTE["gray"], anchor="end")
    for idx, d in enumerate(depths):
        px, _ = map_l(idx, 100)
        c.line(px, ly, px, ly + lh, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(px, ly + lh + 15, str(d), size=9.2, color=PALETTE["dark"], anchor="middle")

    series = [
        (s_p1, PALETTE["orange"], None, "p1 (2.13b)"),
        (s_p2, PALETTE["blue"], None, "p2 (4.13b)"),
        (s_q4t, PALETTE["teal"], None, "q4tier (-8% B)"),
        (s_q4e, PALETTE["sky"], None, "q4_eq_attn"),
        (s_llama, PALETTE["vermilion"], (5, 3), "llama.cpp FA1"),
        (s_p3, PALETTE["purple"], (3, 2), "p3 (6.13b)"),
    ]
    for vals, col, dash, name in series:
        pts = [map_l(i, v) for i, v in enumerate(vals)]
        c.polyline(pts, stroke=col, stroke_width=2.2, dash=dash)
        for p in pts:
            c.circle(*p, 3.6, fill=col)
        c.text(pts[-1][0] + 6, pts[-1][1] + 3, name, size=7.8, color=col, weight="bold")

    c.text(lx + lw / 2, ly + lh + 34, "KV Cache Context Depth d (tokens)", size=10.0, weight="bold", anchor="middle")
    c.text(20, ly + lh / 2, "Decode Throughput (tok/s)", size=10.0, weight="bold", anchor="middle", rotate=-90)

    # ---- RIGHT PANEL: G65-C Qwen3-1.7B PPL vs Speed Tradeoff ----
    rx, ry, rw, rh = 535, 62, 380, 245
    c.rect(rx, ry, rw, rh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(rx + rw / 2, ry - 10, "(b) Qwen3-1.7B: HQSP0002 (g=32, RHT-32) vs Colibri Q4_K_M", size=10.5, weight="bold", anchor="middle")

    # Plot PPL (y: 24..39, inverted feel or normal with lower=better arrow) vs Speed (x: 180..305 tok/s)
    def map_r(tps: float, ppl: float) -> Tuple[float, float]:
        px = rx + ((tps - 180.0) / 120.0) * rw
        py = ry + rh - ((ppl - 24.0) / 15.0) * rh
        return px, py

    for yv in [25, 28, 31, 34, 37]:
        _, py = map_r(180, yv)
        c.line(rx, py, rx + rw, py, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(rx - 7, py + 4, str(yv), size=9.2, color=PALETTE["gray"], anchor="end")
    for xv in [190, 220, 250, 280]:
        px, _ = map_r(xv, 24)
        c.line(px, ry, px, ry + rh, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(px, ry + rh + 15, str(xv), size=9.2, color=PALETTE["gray"], anchor="middle")

    # BF16 horizontal reference line
    _, py_bf = map_r(180, 25.5047)
    c.line(rx, py_bf, rx + rw, py_bf, stroke=PALETTE["gray"], stroke_width=1.3, dash=(4, 3))
    c.text(rx + rw - 6, py_bf - 5, "BF16 ref = 25.50", size=8.3, color=PALETTE["gray"], anchor="end", weight="bold")

    # Points (verbatim G63 + G65-C)
    pts_g128 = [(288.82, 37.36), (281.07, 34.09), (261.95, 26.06)]
    pts_g32 = [(236.30, 33.42), (231.77, 26.04), (220.80, 25.39)]
    pt_coli = (196.73, 26.57)

    c.polyline([map_r(*p) for p in pts_g128], stroke=PALETTE["sky"], stroke_width=2.0, dash=(3, 2))
    for p in pts_g128:
        c.circle(*map_r(*p), 4.3, fill=PALETTE["sky"])

    c.polyline([map_r(*p) for p in pts_g32], stroke=PALETTE["teal"], stroke_width=2.4)
    for p in pts_g32:
        c.circle(*map_r(*p), 5.0, fill=PALETTE["teal"])

    c.circle(*map_r(*pt_coli), 5.5, fill=PALETTE["vermilion"])

    # Clean non-overlapping labels with leader lines where needed
    px_c, py_c = map_r(*pt_coli)
    c.line(px_c, py_c - 6, px_c + 2, py_c - 24, stroke=PALETTE["vermilion"], stroke_width=0.9, dash=(2, 2))
    c.text(rx + 8, py_c - 38, "Colibri Q4_K_M", size=8.4, color=PALETTE["vermilion"], weight="bold")
    c.text(rx + 8, py_c - 27, "26.57 / 196.7 t/s", size=7.8, color=PALETTE["vermilion"])

    px_dv, py_dv = map_r(231.77, 26.04)
    lbl_x, lbl_y = map_r(183.0, 31.6)
    c.line(px_dv - 3, py_dv - 4, lbl_x + 128, lbl_y + 2, stroke=PALETTE["teal"], stroke_width=0.9, dash=(2, 2))
    c.text(lbl_x, lbl_y - 5, "HQSP0002 down_v_p3", size=8.4, color=PALETTE["teal"], weight="bold")
    c.text(lbl_x, lbl_y + 6, "26.04 (-2.0%) / 231.8 t/s (+18%)", size=7.6, color=PALETTE["teal"])

    px, py = map_r(220.80, 25.39)
    c.text(px - 2, py + 15, "g=32 p3: 25.39 (beats BF16!)", size=8.1, color=PALETTE["teal"], weight="bold", anchor="middle")

    px, py = map_r(236.30, 33.42)
    c.text(px + 8, py + 3, "g=32 p2 (33.4)", size=7.9, color=PALETTE["teal"], anchor="start")

    px, py = map_r(288.82, 37.36)
    c.text(px - 8, py + 4, "g=128 p2 (37.4)", size=8.0, color=PALETTE["blue"], anchor="end")

    px, py = map_r(261.95, 26.06)
    c.text(px + 6, py + 15, "g=128 p3: 26.06", size=7.9, color=PALETTE["blue"], anchor="middle")

    c.text(rx + rw / 2, ry + rh + 34, "Live Decode Speed on RTX 4090 (tok/s, higher is better)", size=9.8, weight="bold", anchor="middle")
    c.text(493, ry + rh / 2, "WikiText-2 TEST PPL (lower is better)", size=9.8, weight="bold", anchor="middle", rotate=-90)

    c.save_all(out_dir / "fig3_mistral_context_and_compact_rht32")


def build_fig4_granite_zerostall(out_dir: Path) -> None:
    """Fig 4: Vertical x Horizontal Progressive LFRU MoE (Granite-3.1-1B-A400M, 1,536 experts, G66)."""
    c = VectorCanvas(940, 360)
    c.text(470, 24, "Vertical x Horizontal Progressive LFRU MoE vs Static-Slab Offload (Granite 1,536 Experts, G66)", size=13.2, weight="bold", anchor="middle")

    budgets = ["460 MB\n(74% of p2)", "700 MB\n(76% of p3)", "820 MB\n(89% of p3)"]
    # Left panel: Throughput (tok/s)
    lx, ly, lw, lh = 66, 62, 390, 230
    c.rect(lx, ly, lw, lh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(lx + lw / 2, ly - 10, "(a) Steady Decode Throughput (tok/s, higher is better)", size=10.5, weight="bold", anchor="middle")

    tps_static = [20.21, 11.79, 34.13]
    tps_sync = [61.40, 77.25, 86.74]
    tps_zero = [157.43, 172.46, 170.62]

    for yv in [0, 40, 80, 120, 160, 200]:
        py = ly + lh - (yv / 200.0) * lh
        c.line(lx, py, lx + lw, py, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(lx - 7, py + 4, str(yv), size=9.2, color=PALETTE["gray"], anchor="end")

    bw = 26.0
    for i, blbl in enumerate(budgets):
        gx = lx + 72 + i * 124
        l1, l2 = blbl.split("\n")
        c.text(gx, ly + lh + 14, l1, size=9.0, weight="bold", anchor="middle")
        c.text(gx, ly + lh + 25, l2, size=8.0, color=PALETTE["gray"], anchor="middle")
        for j, (v, col) in enumerate([(tps_static[i], PALETTE["vermilion"]), (tps_sync[i], PALETTE["orange"]), (tps_zero[i], PALETTE["teal"])]):
            bx = gx + (j - 1.5) * (bw + 3)
            bh = (v / 200.0) * lh
            c.rect(bx, ly + lh - bh, bw, bh, fill=col)
            c.text(bx + bw / 2, ly + lh - bh - 4, f"{v:.1f}", size=8.0, color=col, weight="bold", anchor="middle")
        mult = tps_zero[i] / tps_static[i]
        c.text(gx + bw + 3, ly + lh - (tps_zero[i] / 200.0) * lh - 15, f"({mult:.1f}x)", size=8.2, color=PALETTE["navy"], weight="bold", anchor="middle")

    c.text(20, ly + lh / 2, "Steady Decode (tok/s)", size=10.0, weight="bold", anchor="middle", rotate=-90)

    # Right panel: Real O_DIRECT SSD I/O (MB, lower is better)
    rx, ry, rw, rh = 530, 62, 385, 230
    c.rect(rx, ry, rw, rh, fill=PALETTE["panel"], stroke=PALETTE["lightgray"])
    c.text(rx + rw / 2, ry - 10, "(b) Real O_DIRECT SSD I/O Across 256 Steps (MB, lower is better)", size=10.5, weight="bold", anchor="middle")

    io_static = [3615.7, 4871.0, 2109.9]
    io_sync = [847.0, 838.9, 706.9]
    io_zero = [381.3, 363.3, 391.4]

    for yv in [0, 1000, 2000, 3000, 4000, 5000]:
        py = ry + rh - (yv / 5400.0) * rh
        c.line(rx, py, rx + rw, py, stroke=PALETTE["lightgray"], stroke_width=0.8)
        c.text(rx - 7, py + 4, str(yv), size=9.0, color=PALETTE["gray"], anchor="end")

    for i, blbl in enumerate(budgets):
        gx = rx + 72 + i * 124
        l1, l2 = blbl.split("\n")
        c.text(gx, ry + rh + 14, l1, size=9.0, weight="bold", anchor="middle")
        c.text(gx, ry + rh + 25, l2, size=8.0, color=PALETTE["gray"], anchor="middle")
        for j, (v, col) in enumerate([(io_static[i], PALETTE["vermilion"]), (io_sync[i], PALETTE["orange"]), (io_zero[i], PALETTE["teal"])]):
            bx = gx + (j - 1.5) * (bw + 3)
            bh = (v / 5400.0) * rh
            c.rect(bx, ry + rh - bh, bw, bh, fill=col)
            c.text(bx + bw / 2, ry + rh - bh - 4, f"{v:.0f}", size=7.8, color=col, weight="bold", anchor="middle")

    c.text(485, ry + rh / 2, "O_DIRECT Read Volume (MB)", size=10.0, weight="bold", anchor="middle", rotate=-90)

    # Shared bottom legend (wide box so zero text overflows right border)
    c.rect(112, 326, 716, 24, fill="#FFFFFF", stroke=PALETTE["lightgray"])
    leg = [
        (124, PALETTE["vermilion"], "static_slab (Colibri-style, 1.7k-4.4k stalls)"),
        (366, PALETTE["orange"], "harpq_prog_delta_sync"),
        (518, PALETTE["teal"], "harpq_prog_delta_zerostall (0 stalls, +1.1%..+4.3% PPL)"),
    ]
    for cx, col, lbl in leg:
        c.rect(cx, 334, 9, 9, fill=col)
        c.text(cx + 13, 342, lbl, size=8.4)

    c.save_all(out_dir / "fig4_granite_zerostall_moe")


def build_latex_tables(tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Frontier Models Portfolio & Zero-Host-RAM-Mirror Footprints (G61-G73 + HQGLM001)
    tab1 = r"""\begin{table*}[t]
\centering
\caption{HARP-Q multi-architecture portfolio validated on exclusive NVIDIA RTX 4090 (24\,GB, \texttt{sm\_89}) with zero Host-RAM weight mirroring and hardware SSE4.2 CRC32C integrity. Combined PC memory is measured GPU VRAM plus Linux \texttt{VmHWM} Host Peak RSS.}
\label{tab:portfolio}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{llrrrrrl}
\toprule
\textbf{Model (Architecture)} & \textbf{Format} & \textbf{Params} & \textbf{BF16} & \textbf{Min VRAM} & \textbf{Host RSS} & \textbf{Peak Speed} & \textbf{Sealed Gate} \\
\midrule
Llama-3.2-1B-Instruct (Dense) & \texttt{HQDN0001} & 1.24\,B & 2.5\,GB & 2.22\,GB & 0.165\,GB & 464.9\,tok/s & G72 \\
Qwen3-1.7B (Dense, QK-Norm) & \texttt{HQSP0002} & 1.72\,B & 3.4\,GB & 1.83\,GB & 0.22\,GB & 236.3\,tok/s & G63, G65-C \\
Qwen2.5-3B (Dense, QKV-Bias) & \texttt{HQSP0001} & 3.09\,B & 6.2\,GB & 4.34\,GB & 0.44\,GB & 233.1\,tok/s & G62 \\
Mistral-7B-v0.1 (Dense, GQA-4) & \texttt{HQDN0001/2} & 7.24\,B & 14.5\,GB & 1.75\,GB & 0.172\,GB & 272.8\,tok/s & G61, G67, G69 \\
DeepSeek-R1-8B (Dense, GQA-4) & \texttt{HQDN0001} & 8.03\,B & 16.1\,GB & 5.28\,GB & 0.226\,GB & 154.4\,tok/s & G72 \\
Granite-3.1-1B-A400M (1.5k MoE) & \texttt{HQSP0001} & 1.3\,B & 2.6\,GB & 0.46\,GB & 0.22\,GB & 172.5\,tok/s & G66 \\
Qwen3-Coder-30B-A3B (6.1k MoE) & \texttt{HQMOE001} & 30.5\,B & 61.1\,GB & 4.44\,GB & 0.195\,GB & 154.1\,tok/s & G68 \\
DeepSeek-R1-Llama-70B (Dense) & \texttt{HQDN0001/2} & 70.6\,B & 141.1\,GB & 2.55\,GB & 0.346\,GB & 3.93\,tok/s* & G69--G72 \\
OpenAI \texttt{gpt-oss:20b} (768 MoE) & \texttt{HQGOE001} & 21.0\,B & 42.0\,GB & 4.70\,GB & 0.241\,GB & 221.3\,tok/s & G73 \\
OpenAI \texttt{gpt-oss:120b} (4.6k MoE) & \texttt{HQGOE001} & 116.8\,B & 234\,GB & 4.15\,GB & 0.241\,GB & 33.4\,tok/s & G73 \\
\midrule
GLM-5.3 (19.2k MoE + MLA + MTP) & \texttt{HQGLM001/MTP} & 744\,B & 1,488\,GB & \textbf{15.49\,GB} & \textbf{0.267\,GB} & 1.79\,tok/s$^\dagger$ & \textbf{G74--G75} \\
\bottomrule
\end{tabular}
\vspace{2pt}
\footnotesize{*70.6\,B peak is stacked G70+G71 RAG lookup (3.93\,tok/s, 0.856\,GB/tok); open-ended lossless speculative reaches 1.27\,tok/s (G72) and 100\% resident \texttt{p1} reaches 29.48\,tok/s (G69). $^\dagger$744\,B \texttt{GLM-5.3} (\texttt{HQGLM001 + HQMTP001}) sealed live on RTX~4090 (Table~\ref{tab:glm53}): 0.469 / 0.627 / 0.883\,tok/s inside 15.49\,GB VRAM + 0.270\,GB RSS (G74, 2.80$\times$ faster TTFT 31.7\,s in G75-A), and up to 1.595\,tok/s (0.95\,GB/tok) / \textbf{1.790\,tok/s} with native \texttt{blk.78} MTP on 4$\times$RTX~4090 Full Layer-Pipeline at 0.518--0.555\,GB Host RSS (G75-B/C).}
\end{table*}
"""
    (tables_dir / "tab_portfolio.tex").write_text(tab1, encoding="utf-8")

    # Table 5: GLM-5.3 (744B) Live 1-GPU (<16/24 GB) & 4x RTX 4090 Pipeline + Native blk.78 MTP (G74-G75)
    tab5 = r"""\begin{table*}[t]
\centering
\caption{Live 744\,B \texttt{GLM-5.3} (19,200 experts + 576-dim absorbed MLA + native \texttt{blk.78} MTP, 1,488\,GB BF16 / 365.3\,GB GGUF) executed with zero Host-RAM weight mirroring (0.267--0.555\,GB Host RSS). Gates~G74--G75: progressive split-pool routing dominates uniform \texttt{paged\_p2} at $<$16/24\,GB, batched prefill cuts TTFT up to 2.80$\times$, and 4$\times$RTX~4090 Full Layer-Pipeline + native \texttt{blk.78} MTP reaches 1.790\,tok/s (72.2\% code accept on \texttt{p2}, 35/35 bit-exact).}
\label{tab:glm53}
\small
\setlength{\tabcolsep}{3.9pt}
\begin{tabular}{llrrrrrrr}
\toprule
\textbf{Tier / Config} & \textbf{Mode (MTP)} & \textbf{VRAM (+Peer)} & \textbf{Host RSS} & \textbf{TTFT (40t)} & \textbf{Steady tok/s} & \textbf{p50 (ms)} & \textbf{SSD GB/tok} & \textbf{L1 Hit / PPL} \\
\midrule
1-GPU $<$16\,GB (G74/75A) & \texttt{paged\_p2} (4.13\,bpw) & \textbf{15.50\,GB} & \textbf{0.269\,GB} & 88.7 $\rightarrow$ \textbf{31.7\,s} & 0.469 & 2201 & 10.52 & 4.3\% / 121.79 \\
1-GPU $<$16\,GB (G74/75A) & \textbf{\texttt{paged\_prog\_p1\_p2}} & \textbf{15.49\,GB} & \textbf{0.270\,GB} & 66.9 $\rightarrow$ \textbf{26.5\,s} & \textbf{0.627} (+34\%) & 1665 & \textbf{7.64} (-27\%) & 5.7\% / \textbf{108.14} \\
1-GPU $<$16\,GB (G74/75A) & \texttt{paged\_p1} (2.13\,bpw) & 15.50\,GB & 0.270\,GB & 43.6 $\rightarrow$ \textbf{18.6\,s} & 0.883 (1.88$\times$) & 1126 & 5.13 (-51\%) & 16.2\% / 186.31 \\
\midrule
1-GPU 24\,GB (G74) & \texttt{paged\_p2} & 23.24\,GB & 0.269\,GB & 75.5\,s & 0.580 & 1711 & 8.34 & 21.0\% / 121.79 \\
1-GPU 24\,GB (G74) & \textbf{\texttt{paged\_prog\_p1\_p2}} & 23.24\,GB & 0.270\,GB & 56.1\,s & \textbf{0.782} (+35\%) & 1270 & \textbf{5.92} (-29\%) & 24.4\% / \textbf{108.14} \\
1-GPU 24\,GB (G74) & \texttt{paged\_p1} & 23.24\,GB & 0.269\,GB & 36.2\,s & 1.143 (1.97$\times$) & 875 & 3.82 (-54\%) & 36.6\% / 186.31 \\
\midrule
4-GPU Pipe (G75-C) & \texttt{paged\_p2} (Prose) & 22.10 (+61.84) & 0.519\,GB & 33.5\,s & \textbf{0.728} & 1376 & 3.67 & 68.6\% (19/19 eq) \\
4-GPU Pipe (G75-C) & \textbf{\texttt{paged\_prog\_p1\_p2}} & 22.10 (+61.84) & 0.519\,GB & 27.7\,s & \textbf{0.918} & 1160 & 2.36 & 69.5\% \\
4-GPU Pipe (G75-C) & \texttt{paged\_p1} (Prose / Code) & 22.10 (+61.87) & 0.518\,GB & 19.4\,s & 1.566 / 1.595 & 618 & \textbf{0.95} & \textbf{84.2\%} \\
\midrule
4-GPU + \texttt{blk.78} (G75-B) & \texttt{p2} Code (\texttt{k=1}, 72.2\%) & 21.30 (+62.18) & 0.555\,GB & 33.6\,s & 0.609 & \textbf{1503} & 4.63 & 1.68\,t/p (\textbf{35/35 eq}) \\
4-GPU + \texttt{blk.78} (G75-B) & \textbf{\texttt{p1} Prose (\texttt{k=1}, 40.9\%)} & 21.31 (+62.20) & 0.555\,GB & 19.6\,s & \textbf{1.768 (+12.9\%)} & \textbf{542} & 1.26 & 82.1\% (1.39\,t/p) \\
4-GPU + \texttt{blk.78} (G75-B) & \textbf{\texttt{p1} Code (\texttt{k=1}, 55.0\%)} & 21.31 (+62.20) & 0.555\,GB & 20.0\,s & \textbf{1.790 (+12.2\%)} & \textbf{512} & 1.29 & 80.4\% (1.52\,t/p) \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (tables_dir / "tab_glm53_744b.tex").write_text(tab5, encoding="utf-8")

    # Table 2: gpt-oss:120b (116.8B) Small-PC Sweep (G73)
    tab2 = r"""\begin{table*}[t]
\centering
\caption{Frontier OpenAI \texttt{gpt-oss:120b} (116.8\,B MoE, 4,608 experts, $\sim$234\,GB BF16 / 65.4\,GB GGUF) executed inside 4--20\,GB GPU VRAM with \textbf{0.241--0.242\,GB Host Peak RSS} (968$\times$ smaller than BF16, zero Host-RAM weight mirror). Progressive split-pool routing (\texttt{paged\_prog\_p1\_p2}, Top-2 \texttt{p2} + cold tail \texttt{p1}) strictly dominates uniform \texttt{paged\_p2} at every tier (G73).}
\label{tab:gptoss120b}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{llrrrrrrr}
\toprule
\textbf{GPU Tier} & \textbf{Mode} & \textbf{VRAM} & \textbf{Host RSS} & \textbf{Slots ($s_0/s_1$)} & \textbf{Steady tok/s} & \textbf{p99 (ms)} & \textbf{SSD GB/tok} & \textbf{Held-Out PPL} \\
\midrule
4\,GB & \texttt{paged\_p2} (4.5\,bpw) & 4.16\,GB & 0.242\,GB & 101 / 0 & 2.85 & 514.6 & 1.649 & 52.60 \\
4\,GB & \textbf{\texttt{paged\_prog\_p1\_p2}} & \textbf{4.15\,GB} & \textbf{0.241\,GB} & 112 / 86 & \textbf{3.59} (+26\%) & 392.7 & \textbf{1.229} (-25\%) & \textbf{51.48} \\
4\,GB & \texttt{paged\_p1} (2.5\,bpw) & 4.15\,GB & 0.241\,GB & 181 / 0 & 5.06 (1.78$\times$) & 340.7 & 0.776 (-53\%) & 58.40 \\
\midrule
8\,GB & \texttt{paged\_p2} & 7.92\,GB & 0.242\,GB & 389 / 0 & 4.05 & 444.5 & 1.041 & 52.60 \\
8\,GB & \textbf{\texttt{paged\_prog\_p1\_p2}} & \textbf{7.91\,GB} & \textbf{0.242\,GB} & 433 / 333 & \textbf{5.31} (+31\%) & 323.0 & \textbf{0.753} (-28\%) & \textbf{51.48} \\
8\,GB & \texttt{paged\_p1} & 7.91\,GB & 0.242\,GB & 699 / 0 & 8.07 (1.99$\times$) & 265.8 & 0.420 (-60\%) & 58.40 \\
\midrule
12\,GB & \texttt{paged\_p2} & 11.82\,GB & 0.241\,GB & 688 / 0 & 5.28 & 374.5 & 0.731 & 52.60 \\
12\,GB & \textbf{\texttt{paged\_prog\_p1\_p2}} & \textbf{11.82\,GB} & \textbf{0.242\,GB} & 767 / 589 & \textbf{6.90} (+31\%) & 296.1 & \textbf{0.531} (-27\%) & \textbf{51.48} \\
12\,GB & \texttt{paged\_p1} & 11.82\,GB & 0.241\,GB & 1,237 / 0 & 12.69 (2.40$\times$) & 135.2 & 0.243 (-67\%) & 58.40 \\
\midrule
16\,GB & \texttt{paged\_p2} & 15.72\,GB & 0.242\,GB & 987 / 0 & 7.43 & 280.7 & 0.486 & 52.60 \\
16\,GB & \textbf{\texttt{paged\_prog\_p1\_p2}} & \textbf{15.73\,GB} & \textbf{0.242\,GB} & 1,101 / 845 & \textbf{9.20} (+24\%) & 222.3 & \textbf{0.347} (-29\%) & \textbf{51.48} \\
16\,GB & \texttt{paged\_p1} & 15.73\,GB & 0.242\,GB & 1,776 / 0 & 21.43 (2.88$\times$) & 81.5 & 0.110 (-77\%) & 58.40 \\
\midrule
20\,GB & \texttt{paged\_p2} & 19.62\,GB & 0.242\,GB & 1,286 / 0 & 7.53 & 254.3 & 0.409 & 52.60 \\
20\,GB & \textbf{\texttt{paged\_prog\_p1\_p2}} & \textbf{19.63\,GB} & \textbf{0.242\,GB} & 1,434 / 1,101 & \textbf{10.81} (+44\%) & 164.0 & \textbf{0.286} (-30\%) & \textbf{51.48} \\
20\,GB & \texttt{paged\_p1} & 19.64\,GB & 0.242\,GB & 2,314 / 0 & 33.36 (4.43$\times$) & 76.7 & 0.069 (-83\%) & 58.40 \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (tables_dir / "tab_gptoss120b.tex").write_text(tab2, encoding="utf-8")

    # Table 3: DeepSeek-R1-70B Open-Ended Speculative Streaming (G72)
    tab3 = r"""\begin{table*}[t]
\centering
\caption{Open-ended single-user \texttt{DeepSeek-R1-Distill-Llama-70B} (70.6\,B dense, 141.1\,GB BF16) streaming with small resident HARP-Q draft packs (G72). Both GPU VRAM and Host RSS report \emph{true combined} target + draft allocations across 4 open-ended prompts (96 generated tokens/config).}
\label{tab:g72_spec}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lrrrrrrl}
\toprule
\textbf{Configuration (4-bit \texttt{p2})} & \textbf{Comb.\ VRAM} & \textbf{Comb.\ RSS} & \textbf{tok/pass} & \textbf{Mean tok/s} & \textbf{Code / Math} & \textbf{SSD GB/tok} & \textbf{Parity vs $B=1$} \\
\midrule
\texttt{HQDN0001} $B=1$ (\texttt{res=0}) & 3.92\,GB & 0.532\,GB & 1.00 & 0.161 & 0.161 / 0.161 & 34.41 & reference \\
\texttt{HQDN0001} $B=1$ (\texttt{res=28}) & 15.04\,GB & 0.533\,GB & 1.00 & 0.248 & 0.247 / 0.248 & 22.50 & reference \\
\texttt{Llama-3.2-1B} $\rightarrow$ 70B \texttt{res=0} ($k=8$) & \textbf{6.14\,GB} & \textbf{0.698\,GB} & 3.27 & 0.532 & 0.535 / 0.375 & 11.22 & \textbf{96/96 (100\%)} \\
\texttt{DS-R1-8B} $\rightarrow$ 70B \texttt{res=0} ($k=12$) & 9.20\,GB & 0.759\,GB & 4.66 & 0.757 & 0.935 / 0.931 & 8.23 & \textbf{96/96 (100\%)} \\
\textbf{\texttt{DS-R1-8B} $\rightarrow$ 70B \texttt{res=20} ($k=12$)} & 17.44\,GB & 0.759\,GB & \textbf{4.66} & \textbf{1.026} & \textbf{1.266 / 1.260} & 6.12 & \textbf{96/96 (100\%)} \\
\texttt{DS-R1-8B} $\rightarrow$ \texttt{HQDN0002} 40\% ($k=12$) & 19.59\,GB & 0.765\,GB & 3.74 & 0.943 & \textbf{1.462} / 1.149 & \textbf{4.54} & sparse-approx \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (tables_dir / "tab_g72_spec.tex").write_text(tab3, encoding="utf-8")

    # Table 4: Mistral-7B 800-Q Zero-Shot + Passkey + Pure C++ Decode (G67) & Pipelined MMA Prefill (G76) vs llama.cpp
    tab4 = r"""\begin{table*}[t]
\centering
\caption{Single-file progressive precision scaling on \texttt{Mistral-7B-v0.1}: 800-question zero-shot reasoning (ARC-E/C, BoolQ, HellaSwag, G61), 20-trial passkey retrieval (512--4096 ctx, G61), pure C++17/CUDA \texttt{harpq\_run} decode throughput across 5 context depths (G67), and G76 pipelined \texttt{sm\_89} MMA + FlashAttention-2 prefill ($pp=512$, ABBA vs \texttt{llama.cpp Q4\_K\_M -fa 1}).}
\label{tab:mistral}
\small
\setlength{\tabcolsep}{3.8pt}
\begin{tabular}{lrrrrrrrrr}
\toprule
\textbf{Tier / Engine} & \textbf{Disk vs Q4KM} & \textbf{800-Q} & \textbf{Passkey} & \textbf{$d=16$} & \textbf{$d=256$} & \textbf{$d=512$} & \textbf{$d=1024$} & \textbf{$d=2048$} & \textbf{$pp=512$ (G76)} \\
\midrule
\texttt{BF16} Reference & +234\% & 69.50\% & 20/20 & --- & --- & --- & --- & --- & --- \\
\texttt{llama.cpp Q4\_K\_M FA1} & 0.00\% & 69.50\% & 20/20 & 162.90 & 161.56 & 160.24 & 155.91 & 151.64 & 12,471 \\
\texttt{harpq\_run p1} (2.125\,bpw) & -56.0\% & --- & --- & \textbf{273.58} & \textbf{266.44} & \textbf{257.31} & \textbf{243.05} & \textbf{220.56} & 11,567 (92.8\%) \\
\texttt{harpq\_run p2} (4.125\,bpw) & -14.3\% & 67.63\% & 20/20 & \textbf{204.41} & \textbf{200.50} & \textbf{195.71} & \textbf{187.54} & \textbf{173.58} & 10,336 (82.9\%) \\
\texttt{harpq\_run q4tier} (4.413\,bpw) & \textbf{-7.95\%} & 69.00\% & 20/20 & \textbf{193.97} & \textbf{190.47} & \textbf{186.18} & \textbf{178.64} & \textbf{166.03} & 10,459 (83.9\%) \\
\textbf{\texttt{harpq\_run q4\_equal\_attn}} & \textbf{-0.32\%} & \textbf{69.75\%} & \textbf{20/20} & \textbf{182.40} & \textbf{179.24} & \textbf{175.45} & \textbf{168.97} & \textbf{157.53} & 10,098 (81.0\%) \\
\texttt{harpq\_run p3} (6.125\,bpw) & +27.7\% & \textbf{69.75\%} & \textbf{20/20} & 145.34 & 143.37 & 141.01 & 136.78 & 129.04 & 9,788 (78.5\%) \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (tables_dir / "tab_mistral.tex").write_text(tab4, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build HARP-Q S6 academic paper figures & LaTeX tables")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--paper-dir", type=Path, default=None)
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    paper_dir = (args.paper_dir or (repo_root / "paper")).resolve()
    fig_dir = paper_dir / "figures"
    tab_dir = paper_dir / "tables"

    # Verify all referenced sealed evidence SHA-256 ledgers exist in repo!
    missing = [rel for rel in SEALED_LEDGERS if not (repo_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing sealed evidence ledgers: {missing}")

    build_fig1_small_pc_moe(fig_dir)
    build_fig2_deepseek70b_ssd_wall(fig_dir)
    build_fig3_mistral_and_rht32(fig_dir)
    build_fig4_granite_zerostall(fig_dir)
    build_latex_tables(tab_dir)

    summary = {
        "paper_dir": str(paper_dir),
        "figures": sorted(p.name for p in fig_dir.iterdir() if p.is_file()),
        "tables": sorted(p.name for p in tab_dir.iterdir() if p.is_file()),
        "sealed_ledgers_verified": len(SEALED_LEDGERS),
        "pil_png_enabled": HAS_PIL,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
