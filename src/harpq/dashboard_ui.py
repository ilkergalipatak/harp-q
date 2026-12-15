"""Self-contained live observability dashboard UI for HARP-Q.

Provides two real-time views driven strictly by live engine & HTTP telemetry (zero mock data):
  1. Animated Optical CD-Changer & 4x GPU Spindle Visualizer:
     - NVMe model cartridges (mount / eject / hot-swap)
     - Qwen4 NVMe-only streaming discs (token_embd_f16.bin 4096 B sectors + 21.76 GB PLE n-gram table)
     - Per-GPU concentric bit-plane optical platters with 8 real laser read-head arcs at active Top-8
       MoE expert coordinates (e_i / 256 * 360 deg), live KV VMM slab arc, and DFlash2/N-gram/MTP burst badges.
  2. Live Request & Client IP Audit Log Console:
     - Real-time SSE table of every incoming request (real IP, API flavor, model, GPU bay, tokens, TTFT, tok/s, status)
     - Clickable per-IP summary pills, search/status/API filters, and safe DOM rendering (no innerHTML XSS).
"""

from __future__ import annotations


def render_dashboard_html(*, title: str = "HARP-Q Optical Telemetry Deck", auth_required: bool = False) -> str:
    """Return the self-contained HTML5 document for the live HARP-Q observatory."""
    safe_title = title.replace("<", "&lt;").replace(">", "&gt;")
    auth_flag = "true" if auth_required else "false"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark light">
  <title>{safe_title}</title>
  <style>
    :root {{
      color-scheme: dark light;

      /* Dark hardware-lab default fallback */
      --bg: #090d12;
      --bg-grid: rgba(148, 163, 184, 0.045);
      --panel: #101620;
      --panel-elev: #151e2b;
      --panel-well: #0c1118;
      --border: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(148, 163, 184, 0.28);
      --ink: #eef2f7;
      --ink-muted: #93a4b8;
      --ink-dim: #64748b;

      --accent-amber: #f59e0b;
      --accent-amber-soft: rgba(245, 158, 11, 0.16);
      --accent-cyan: #22d3ee;
      --accent-cyan-soft: rgba(34, 211, 238, 0.15);
      --accent-emerald: #10b981;
      --accent-emerald-soft: rgba(16, 185, 129, 0.16);
      --accent-violet: #a78bfa;
      --accent-violet-soft: rgba(167, 139, 250, 0.16);
      --accent-rose: #fb7185;
      --accent-rose-soft: rgba(251, 113, 133, 0.17);

      --disc-track-bg: #1a2433;
      --disc-hub: #0d131c;
      --row-hover: rgba(56, 189, 248, 0.08);
      --shadow-panel: 0 10px 28px rgba(0, 0, 0, 0.35);

      --font-sans: "Space Grotesk", "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --font-mono: "JetBrains Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

      --radius: 12px;
      --radius-sm: 8px;

      scrollbar-color: var(--border-strong) transparent;
      scrollbar-width: thin;
    }}

    @media (prefers-color-scheme: light) {{
      :root:not([data-theme="dark"]) {{
        --bg: #f1f4f8;
        --bg-grid: rgba(15, 23, 42, 0.045);
        --panel: #ffffff;
        --panel-elev: #f7f9fc;
        --panel-well: #eaeff5;
        --border: rgba(15, 23, 42, 0.12);
        --border-strong: rgba(15, 23, 42, 0.24);
        --ink: #0f172a;
        --ink-muted: #475569;
        --ink-dim: #64748b;

        --accent-amber: #b45309;
        --accent-amber-soft: rgba(180, 83, 9, 0.12);
        --accent-cyan: #0e7490;
        --accent-cyan-soft: rgba(14, 116, 144, 0.12);
        --accent-emerald: #047857;
        --accent-emerald-soft: rgba(4, 120, 87, 0.12);
        --accent-violet: #6d28d9;
        --accent-violet-soft: rgba(109, 40, 217, 0.12);
        --accent-rose: #be123c;
        --accent-rose-soft: rgba(190, 18, 60, 0.12);

        --disc-track-bg: #dbe3ee;
        --disc-hub: #f8fafc;
        --row-hover: rgba(14, 116, 144, 0.07);
        --shadow-panel: 0 8px 24px rgba(15, 23, 42, 0.07);
      }}
    }}

    @supports (color: light-dark(white, black)) {{
      :root {{
        --bg: light-dark(#f1f4f8, #090d12);
        --bg-grid: light-dark(rgba(15, 23, 42, 0.045), rgba(148, 163, 184, 0.045));
        --panel: light-dark(#ffffff, #101620);
        --panel-elev: light-dark(#f7f9fc, #151e2b);
        --panel-well: light-dark(#eaeff5, #0c1118);
        --border: light-dark(rgba(15, 23, 42, 0.12), rgba(148, 163, 184, 0.16));
        --border-strong: light-dark(rgba(15, 23, 42, 0.24), rgba(148, 163, 184, 0.28));
        --ink: light-dark(#0f172a, #eef2f7);
        --ink-muted: light-dark(#475569, #93a4b8);
        --ink-dim: light-dark(#64748b, #64748b);
        --accent-amber: light-dark(#b45309, #f59e0b);
        --accent-amber-soft: light-dark(rgba(180, 83, 9, 0.12), rgba(245, 158, 11, 0.16));
        --accent-cyan: light-dark(#0e7490, #22d3ee);
        --accent-cyan-soft: light-dark(rgba(14, 116, 144, 0.12), rgba(34, 211, 238, 0.15));
        --accent-emerald: light-dark(#047857, #10b981);
        --accent-emerald-soft: light-dark(rgba(4, 120, 87, 0.12), rgba(16, 185, 129, 0.16));
        --accent-violet: light-dark(#6d28d9, #a78bfa);
        --accent-violet-soft: light-dark(rgba(109, 40, 217, 0.12), rgba(167, 139, 250, 0.16));
        --accent-rose: light-dark(#be123c, #fb7185);
        --accent-rose-soft: light-dark(rgba(190, 18, 60, 0.12), rgba(251, 113, 133, 0.17));
        --disc-track-bg: light-dark(#dbe3ee, #1a2433);
        --disc-hub: light-dark(#f8fafc, #0d131c);
        --row-hover: light-dark(rgba(14, 116, 144, 0.07), rgba(56, 189, 248, 0.08));
        --shadow-panel: light-dark(0 8px 24px rgba(15, 23, 42, 0.07), 0 10px 28px rgba(0, 0, 0, 0.35));
      }}
    }}

    :root[data-theme="dark"] {{ color-scheme: dark; }}
    :root[data-theme="light"] {{ color-scheme: light; }}

    @supports not (scrollbar-color: auto) {{
      ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
      ::-webkit-scrollbar-track {{ background: transparent; }}
      ::-webkit-scrollbar-thumb {{ background: var(--border-strong); border-radius: 4px; }}
    }}

    *, *::before, *::after {{ box-sizing: border-box; }}

    html, body {{
      margin: 0;
      padding: 0;
      min-height: 100%;
      background-color: var(--bg);
      background-image:
        linear-gradient(to right, var(--bg-grid) 1px, transparent 1px),
        linear-gradient(to bottom, var(--bg-grid) 1px, transparent 1px);
      background-size: 28px 28px;
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }}

    .mono {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }}

    .shell {{
      max-width: 1580px;
      margin: 0 auto;
      padding: 16px 20px 44px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}

    /* ---------- Top Telemetry Header ---------- */
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px 18px;
      padding: 12px 16px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow-panel);
    }}

    .brand-group {{
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }}

    .brand-disc {{
      width: 34px;
      height: 34px;
      border-radius: 50%;
      background: conic-gradient(from 40deg, var(--accent-cyan), var(--accent-amber), var(--accent-emerald), var(--accent-violet), var(--accent-cyan));
      display: grid;
      place-items: center;
      flex: 0 0 auto;
    }}
    .brand-disc::after {{
      content: "";
      width: 12px;
      height: 12px;
      border-radius: 50%;
      background: var(--panel);
      border: 2px solid var(--ink);
    }}

    .brand-title {{
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
    .brand-sub {{
      font-size: 12px;
      color: var(--ink-muted);
    }}

    .header-metrics {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }}

    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--panel-elev);
      font-size: 12px;
      white-space: nowrap;
    }}

    .dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--ink-dim);
      flex: 0 0 auto;
    }}
    .dot-live {{ background: var(--accent-emerald); box-shadow: 0 0 8px var(--accent-emerald); }}
    .dot-warn {{ background: var(--accent-amber); }}
    .dot-err {{ background: var(--accent-rose); }}

    .controls-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}

    button, select, input {{
      font: inherit;
      color: var(--ink);
    }}

    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--panel-elev);
      cursor: pointer;
      font-size: 12px;
      font-weight: 600;
      transition: background-color 140ms ease, border-color 140ms ease, transform 100ms ease;
    }}
    .btn:hover {{
      border-color: var(--accent-cyan);
      background: var(--accent-cyan-soft);
    }}
    .btn:focus-visible, input:focus-visible, select:focus-visible, .table-wrapper:focus-visible {{
      outline: 2px solid var(--accent-cyan);
      outline-offset: 2px;
    }}
    .btn:active {{ transform: scale(0.98); }}
    .btn-sm {{ padding: 4px 9px; font-size: 11px; }}
    .btn-emerald {{ border-color: var(--accent-emerald); color: var(--accent-emerald); }}
    .btn-rose {{ border-color: var(--accent-rose); color: var(--accent-rose); }}

    .select, .input {{
      padding: 6px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--panel-well);
      font-size: 12px;
    }}

    /* Auth banner (only shown when server requires API key) */
    .auth-bar {{
      display: none;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      padding: 10px 14px;
      border-radius: var(--radius);
      border: 1px solid var(--accent-amber);
      background: var(--accent-amber-soft);
    }}
    .auth-bar.visible {{ display: flex; }}
    .auth-form {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}

    /* ---------- Panels ---------- */
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow-panel);
      overflow: hidden;
    }}

    .panel-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      background: var(--panel-elev);
    }}

    .panel-title {{
      margin: 0;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .panel-tag {{
      font-size: 11px;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 4px;
      background: var(--accent-cyan-soft);
      color: var(--accent-cyan);
      letter-spacing: 0.04em;
    }}
    .panel-sub {{
      font-size: 12px;
      color: var(--ink-muted);
    }}

    .panel-body {{
      padding: 16px;
    }}

    /* ---------- Optical CD-Changer & 4x GPU Stage ---------- */
    .optical-stage {{
      display: grid;
      grid-template-columns: minmax(250px, 310px) minmax(150px, 210px) minmax(0, 1fr);
      gap: 16px;
      align-items: stretch;
    }}

    @media (max-width: 1140px) {{
      .optical-stage {{
        grid-template-columns: 1fr;
      }}
    }}

    .sub-box {{
      background: var(--panel-well);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}

    .sub-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
    }}

    /* Model Cartridge Slots */
    .cartridge-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}

    .cartridge {{
      position: relative;
      padding: 9px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--panel);
      display: flex;
      flex-direction: column;
      gap: 6px;
      transition: transform 240ms cubic-bezier(0.22, 1, 0.36, 1), border-color 180ms ease;
    }}
    .cartridge.loaded {{
      border-color: var(--accent-emerald);
      box-shadow: inset 3px 0 0 var(--accent-emerald);
      transform: translateX(6px);
    }}
    .cartridge-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    .cartridge-name {{
      font-weight: 700;
      font-size: 12px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .cartridge-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      font-size: 11px;
      color: var(--ink-muted);
    }}

    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      border: 1px solid transparent;
    }}
    .badge-emerald {{ background: var(--accent-emerald-soft); color: var(--accent-emerald); border-color: rgba(16, 185, 129, 0.3); }}
    .badge-amber {{ background: var(--accent-amber-soft); color: var(--accent-amber); border-color: rgba(245, 158, 11, 0.32); }}
    .badge-cyan {{ background: var(--accent-cyan-soft); color: var(--accent-cyan); border-color: rgba(34, 211, 238, 0.32); }}
    .badge-violet {{ background: var(--accent-violet-soft); color: var(--accent-violet); border-color: rgba(167, 139, 250, 0.32); }}
    .badge-rose {{ background: var(--accent-rose-soft); color: var(--accent-rose); border-color: rgba(251, 113, 133, 0.35); }}
    .badge-muted {{ background: var(--panel-elev); color: var(--ink-muted); border-color: var(--border); }}

    /* NVMe Streaming Discs */
    .nvme-disc-card {{
      padding: 9px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--panel);
      display: flex;
      flex-direction: column;
      gap: 4px;
      transition: border-color 150ms ease;
    }}
    .nvme-disc-card.pulse {{
      border-color: var(--accent-cyan);
    }}
    .nvme-disc-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 11px;
    }}

    /* PCIe DMA Optical Shuttle Bridge */
    .bus-stage {{
      position: relative;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 10px;
    }}

    .bus-lane-wrap {{
      position: relative;
      min-height: 158px;
      border-radius: var(--radius-sm);
      border: 1px dashed var(--border-strong);
      background:
        repeating-linear-gradient(
          90deg,
          transparent 0 14px,
          var(--bg-grid) 14px 16px
        ),
        var(--panel);
      overflow: hidden;
      padding: 8px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 10px;
    }}

    .bus-rail {{
      position: relative;
      height: 22px;
      border-radius: 999px;
      background: var(--panel-well);
      border: 1px solid var(--border);
      overflow: hidden;
      display: flex;
      align-items: center;
      padding: 0 8px;
      font-size: 10px;
      color: var(--ink-dim);
    }}

    .dma-capsule {{
      position: absolute;
      top: 2px;
      left: 0;
      height: 16px;
      padding: 0 7px;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 700;
      line-height: 16px;
      white-space: nowrap;
      pointer-events: none;
      opacity: 0;
      will-change: transform, opacity;
    }}
    .dma-cyan {{ background: var(--accent-cyan); color: #05161a; }}
    .dma-amber {{ background: var(--accent-amber); color: #1f1302; }}
    .dma-rose {{ background: var(--accent-rose); color: #24050c; }}
    .dma-emerald {{ background: var(--accent-emerald); color: #031f16; }}

    @media (prefers-reduced-motion: no-preference) {{
      .dma-capsule.fly {{
        animation: dma-shuttle 720ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
      }}
    }}
    :root[data-motion="paused"] .dma-capsule.fly {{
      animation: none !important;
      opacity: 0.95;
      transform: translateX(24px);
    }}

    @keyframes dma-shuttle {{
      0%   {{ opacity: 0; transform: translateX(-18px) scale(0.92); }}
      14%  {{ opacity: 1; }}
      82%  {{ opacity: 1; }}
      100% {{ opacity: 0; transform: translateX(170px) scale(0.98); }}
    }}

    /* Compartment bar */
    .comp-stack {{
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .comp-item {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 11px;
    }}
    .comp-bar-track {{
      height: 6px;
      border-radius: 999px;
      background: var(--disc-track-bg);
      overflow: hidden;
      margin-top: 2px;
    }}
    .comp-bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}

    /* 4x GPU Optical Spindle Grid */
    .gpu-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 12px;
    }}

    .gpu-bay {{
      background: var(--panel-well);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      transition: border-color 180ms ease;
    }}
    .gpu-bay.state-prefill {{ border-color: var(--accent-cyan); }}
    .gpu-bay.state-decoding {{ border-color: var(--accent-amber); }}
    .gpu-bay.state-ejected {{ border-color: var(--accent-rose); opacity: 0.72; }}

    .gpu-bay-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    .gpu-label {{
      font-weight: 700;
      font-size: 13px;
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    .platter-wrap {{
      position: relative;
      width: 168px;
      height: 168px;
      margin: 0 auto;
    }}

    .platter-svg {{
      width: 168px;
      height: 168px;
      display: block;
    }}

    .platter-rotor {{
      transform-origin: 84px 84px;
    }}

    @media (prefers-reduced-motion: no-preference) {{
      .gpu-bay.state-prefill .platter-rotor {{
        animation: spindle-spin 1.8s linear infinite;
      }}
      .gpu-bay.state-decoding .platter-rotor {{
        animation: spindle-spin 2.8s linear infinite;
      }}
    }}
    :root[data-motion="paused"] .platter-rotor {{
      animation: none !important;
    }}

    @keyframes spindle-spin {{
      from {{ transform: rotate(0deg); }}
      to   {{ transform: rotate(360deg); }}
    }}

    .laser-arm {{
      transform-origin: 84px 84px;
      transition: transform 220ms cubic-bezier(0.22, 1, 0.36, 1);
    }}

    .platter-center {{
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      pointer-events: none;
      text-align: center;
    }}
    .platter-tps {{
      font-size: 16px;
      font-weight: 700;
      line-height: 1.1;
    }}
    .platter-unit {{
      font-size: 10px;
      color: var(--ink-muted);
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }}

    .gpu-stats {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 5px 8px;
      font-size: 11px;
    }}
    .gpu-kv {{
      display: flex;
      flex-direction: column;
      min-width: 0;
    }}
    .gpu-k {{
      font-size: 10px;
      color: var(--ink-dim);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .gpu-v {{
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 600;
    }}

    .expert-chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      min-height: 20px;
    }}
    .exp-chip {{
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 10px;
      background: var(--accent-amber-soft);
      color: var(--accent-amber);
      border: 1px solid rgba(245, 158, 11, 0.28);
    }}

    /* Live Hardware Tape */
    .tape-wrap {{
      margin-top: 14px;
      border-top: 1px solid var(--border);
      padding-top: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .tape-list {{
      max-height: 164px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 4px;
      padding-right: 4px;
    }}
    .tape-item {{
      display: grid;
      grid-template-columns: 82px 92px 62px minmax(0, 1fr) auto;
      gap: 8px;
      align-items: center;
      padding: 5px 8px;
      border-radius: 6px;
      background: var(--panel-well);
      border: 1px solid var(--border);
      font-size: 11px;
    }}
    @media (max-width: 780px) {{
      .tape-item {{
        grid-template-columns: auto auto 1fr;
      }}
    }}

    /* ---------- Request & IP Audit Log Console ---------- */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .kpi-card {{
      background: var(--panel-well);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .kpi-label {{
      font-size: 11px;
      color: var(--ink-muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .kpi-val {{
      font-size: 20px;
      font-weight: 700;
      line-height: 1.15;
    }}

    .ip-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      margin-bottom: 12px;
    }}
    .ip-pill {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 10px;
      border-radius: 999px;
      border: 1px solid var(--border-strong);
      background: var(--panel-well);
      font-size: 12px;
      cursor: pointer;
      transition: border-color 140ms ease, background-color 140ms ease;
    }}
    .ip-pill:hover {{
      border-color: var(--accent-cyan);
    }}
    .ip-pill.active-filter {{
      border-color: var(--accent-cyan);
      background: var(--accent-cyan-soft);
      color: var(--accent-cyan);
    }}

    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .filter-bar .input {{
      flex: 1 1 220px;
    }}

    /* Accessible Responsive Table (Modern Web Guidance: @container + tabindex="0" + role="region") */
    .table-wrapper {{
      container-type: inline-size;
      overflow-x: auto;
      max-height: 490px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--panel-well);
    }}

    table.req-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      --label-1: "Time";
      --label-2: "Client IP";
      --label-3: "API & Endpoint";
      --label-4: "Model & GPU";
      --label-5: "Status";
      --label-6: "Tokens";
      --label-7: "Speed / TTFT";
      --label-8: "Duration";
    }}

    table.req-table caption {{
      text-align: left;
      padding: 8px 12px;
      font-size: 11px;
      color: var(--ink-muted);
      border-bottom: 1px solid var(--border);
      background: var(--panel-elev);
    }}

    table.req-table thead th {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: var(--panel-elev);
      color: var(--ink-muted);
      text-align: left;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      padding: 9px 10px;
      border-bottom: 1px solid var(--border-strong);
      white-space: nowrap;
    }}

    table.req-table tbody td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }}

    table.req-table tbody tr {{
      cursor: pointer;
      transition: background-color 120ms ease;
    }}
    table.req-table tbody tr:hover {{
      background: var(--row-hover);
    }}
    table.req-table tbody tr.selected {{
      background: var(--accent-cyan-soft);
    }}

    @container (width < 720px) {{
      table.req-table thead {{
        display: none;
      }}
      table.req-table tbody tr {{
        display: block;
        border: 1px solid var(--border);
        border-radius: var(--radius-sm);
        margin: 8px;
        padding: 8px 10px;
        background: var(--panel);
      }}
      table.req-table tbody td {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 12px;
        border-bottom: 1px dashed var(--border);
        padding: 5px 0;
      }}
      table.req-table tbody td:last-child {{
        border-bottom: none;
      }}
      table.req-table tbody td::before {{
        font-weight: 700;
        color: var(--ink-muted);
        font-size: 11px;
        text-transform: uppercase;
        flex: 0 0 auto;
      }}
      table.req-table tbody td:nth-child(1)::before {{ content: var(--label-1) ": "; }}
      table.req-table tbody td:nth-child(2)::before {{ content: var(--label-2) ": "; }}
      table.req-table tbody td:nth-child(3)::before {{ content: var(--label-3) ": "; }}
      table.req-table tbody td:nth-child(4)::before {{ content: var(--label-4) ": "; }}
      table.req-table tbody td:nth-child(5)::before {{ content: var(--label-5) ": "; }}
      table.req-table tbody td:nth-child(6)::before {{ content: var(--label-6) ": "; }}
      table.req-table tbody td:nth-child(7)::before {{ content: var(--label-7) ": "; }}
      table.req-table tbody td:nth-child(8)::before {{ content: var(--label-8) ": "; }}
    }}

    /* Request Detail Drawer */
    .detail-drawer {{
      display: none;
      margin-top: 12px;
      padding: 12px 14px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--panel-elev);
    }}
    .detail-drawer.open {{ display: block; }}
    .detail-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 8px 14px;
      margin-top: 8px;
      font-size: 12px;
    }}
    .empty-msg {{
      padding: 24px 12px;
      text-align: center;
      color: var(--ink-muted);
      font-size: 12px;
    }}

    .legend-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 11px;
      color: var(--ink-muted);
      align-items: center;
    }}
    .legend-swatch {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }}
    .swatch {{
      width: 10px;
      height: 10px;
      border-radius: 3px;
      display: inline-block;
    }}
  </style>
</head>
<body>
  <div class="shell">
    <!-- TOP TELEMETRY BAR -->
    <header class="topbar">
      <div class="brand-group">
        <div class="brand-disc" aria-hidden="true"></div>
        <div>
          <h1 class="brand-title">HARP-Q Optical Telemetry Deck</h1>
          <div class="brand-sub">Live NVMe &harr; PCIe &harr; GPU Bit-Plane Streaming &amp; Client IP Audit Console</div>
        </div>
      </div>

      <div class="header-metrics">
        <span class="pill" id="sse-pill">
          <span class="dot dot-warn" id="sse-dot"></span>
          <span id="sse-label" class="mono">CONNECTING</span>
        </span>
        <span class="pill mono" id="hdr-model">Model: —</span>
        <span class="pill mono" id="hdr-vram">VRAM: —</span>
        <span class="pill mono" id="hdr-sched">In-Flight: 0/0</span>
      </div>

      <div class="controls-group">
        <button type="button" class="btn" id="motion-toggle">Pause Motion</button>
        <label class="sr-only" for="theme-select" style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)">Theme</label>
        <select id="theme-select" class="select" aria-label="Color theme">
          <option value="auto">Theme: Auto</option>
          <option value="dark">Theme: Dark</option>
          <option value="light">Theme: Light</option>
        </select>
        <button type="button" class="btn" id="refresh-btn">Sync Now</button>
      </div>
    </header>

    <!-- OPTIONAL API KEY UNLOCK BAR -->
    <section class="auth-bar" id="auth-bar" aria-label="API authentication">
      <div class="mono" style="font-size:12px;">
        API key required to stream live telemetry &amp; request logs.
      </div>
      <form class="auth-form" id="auth-form">
        <input type="password" id="api-key-input" class="input mono" placeholder="Enter HARP-Q API key" autocomplete="off">
        <button type="submit" class="btn">Unlock Stream</button>
      </form>
    </section>

    <!-- SECTION 1: ANIMATED OPTICAL CD-CHANGER & 4x GPU SPINDLE VISUALIZER -->
    <section class="panel" aria-labelledby="optical-heading">
      <div class="panel-head">
        <div>
          <h2 class="panel-title" id="optical-heading">
            Optical Disc Changer &amp; Live Model Hierarchy
            <span class="panel-tag">100% LIVE ENGINE TRACE</span>
          </h2>
          <div class="panel-sub">Real-time NVMe cartridges, 4096 B token/PLE streaming sectors, Top-8 MoE laser read-heads, and Elastic KV VMM slabs</div>
        </div>
        <div class="legend-row">
          <span class="legend-swatch"><span class="swatch" style="background:var(--accent-emerald)"></span>Trunk 6-bit (s0+s1+s2)</span>
          <span class="legend-swatch"><span class="swatch" style="background:var(--accent-amber)"></span>Top-8 MoE Experts (256)</span>
          <span class="legend-swatch"><span class="swatch" style="background:var(--accent-violet)"></span>Elastic KV VMM (rht2)</span>
          <span class="legend-swatch"><span class="swatch" style="background:var(--accent-cyan)"></span>NVMe O_DIRECT (Embd/PLE)</span>
        </div>
      </div>

      <div class="panel-body">
        <div class="optical-stage">
          <!-- LEFT COLUMN: NVMe CARTRIDGE RACK + STREAMING DISCS -->
          <div class="sub-box">
            <div class="sub-head">
              <span>NVMe Cartridge Library</span>
              <span class="mono" id="cartridge-count">0 packs</span>
            </div>
            <div class="cartridge-list" id="cartridge-list">
              <div class="empty-msg">Loading NVMe pack catalog...</div>
            </div>

            <div class="sub-head" style="margin-top:6px;">
              <span>NVMe-Only Live Discs</span>
              <span class="mono">4096 B O_DIRECT</span>
            </div>
            <div class="nvme-disc-card" id="disc-embd">
              <div class="nvme-disc-row">
                <strong class="mono" id="embd-name">token_embd_f16.bin</strong>
                <span class="badge badge-cyan" id="embd-size-tag">NVMe</span>
              </div>
              <div class="nvme-disc-row mono" style="color:var(--ink-muted)">
                <span>Last Sector:</span>
                <span id="embd-sector">idle</span>
              </div>
            </div>
            <div class="nvme-disc-card" id="disc-ple">
              <div class="nvme-disc-row">
                <strong class="mono" id="ple-name">NVMe Streaming Table</strong>
                <span class="badge badge-cyan" id="ple-size-tag">O_DIRECT</span>
              </div>
              <div class="nvme-disc-row mono" style="color:var(--ink-muted)">
                <span>O_DIRECT / Dedup:</span>
                <span id="ple-live-stat">0.0 MB</span>
              </div>
            </div>
          </div>

          <!-- CENTER COLUMN: PCIe DMA SHUTTLE + COMPARTMENTS -->
          <div class="sub-box bus-stage">
            <div class="sub-head">
              <span>PCIe DMA Optical Bus</span>
              <span class="mono" id="bus-rate">0 ops</span>
            </div>
            <div class="bus-lane-wrap" id="bus-lanes" aria-live="off">
              <div class="bus-rail mono" id="rail-0"><span>NVMe &rarr; Ring (32 MB)</span></div>
              <div class="bus-rail mono" id="rail-1"><span>PLE 16-Head &rarr; GPU</span></div>
              <div class="bus-rail mono" id="rail-2"><span>Top-8 Expert Read</span></div>
              <div class="bus-rail mono" id="rail-3"><span>Cartridge Mount/Eject</span></div>
            </div>

            <div class="sub-head">
              <span>Active Model Compartments</span>
              <span class="mono" id="comp-format">—</span>
            </div>
            <div class="comp-stack" id="comp-stack">
              <div class="empty-msg" style="padding:10px 0;">Waiting for active model...</div>
            </div>
          </div>

          <!-- RIGHT COLUMN: 4x GPU OPTICAL SPINDLE BAYS -->
          <div class="sub-box">
            <div class="sub-head">
              <span>GPU Optical Spindle Bays</span>
              <span class="mono" id="gpu-summary">0 active / 0 GPUs</span>
            </div>
            <div class="gpu-grid" id="gpu-grid">
              <div class="empty-msg">Waiting for GPU telemetry...</div>
            </div>
          </div>
        </div>

        <!-- LIVE HARDWARE EVENT TAPE -->
        <div class="tape-wrap">
          <div class="sub-head">
            <span>Live Optical Read-Head &amp; Cartridge Swap Tape (Newest First)</span>
            <span class="mono" id="tape-count">0 events</span>
          </div>
          <div class="tape-list mono" id="tape-list">
            <div class="empty-msg">No live engine trace events yet — send any inference request to watch real Top-8 experts, PLE sectors, and KV slabs light up.</div>
          </div>
        </div>
      </div>
    </section>

    <!-- SECTION 2: LIVE REQUEST & CLIENT IP AUDIT LOG CONSOLE -->
    <section class="panel" aria-labelledby="logs-heading">
      <div class="panel-head">
        <div>
          <h2 class="panel-title" id="logs-heading">
            Live Request &amp; Client IP Audit Console
            <span class="panel-tag">REAL-TIME STREAM</span>
          </h2>
          <div class="panel-sub">Incoming HTTP traffic by real client IP (X-Forwarded-For / CF-Connecting-IP / peer), GPU assignment, latency, and token throughput</div>
        </div>
        <div class="mono" style="font-size:12px; color:var(--ink-muted);" id="log-showing">Showing 0 requests</div>
      </div>

      <div class="panel-body">
        <!-- KPI SUMMARY STRIP -->
        <div class="kpi-grid" id="kpi-grid">
          <div class="kpi-card"><span class="kpi-label">Total Requests</span><span class="kpi-val mono" id="kpi-total">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Active Now</span><span class="kpi-val mono" style="color:var(--accent-cyan)" id="kpi-active">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Unique IPs</span><span class="kpi-val mono" style="color:var(--accent-emerald)" id="kpi-ips">0</span></div>
          <div class="kpi-card"><span class="kpi-label">429 Limited</span><span class="kpi-val mono" style="color:var(--accent-rose)" id="kpi-429">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Prompt Tokens</span><span class="kpi-val mono" id="kpi-ptok">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Generated Tokens</span><span class="kpi-val mono" style="color:var(--accent-amber)" id="kpi-ctok">0</span></div>
          <div class="kpi-card"><span class="kpi-label">NVMe PLE Read</span><span class="kpi-val mono" style="color:var(--accent-violet)" id="kpi-ple">0.0 MB</span></div>
        </div>

        <!-- CLICKABLE PER-IP FILTER PILLS -->
        <div class="ip-bar" id="ip-bar" aria-label="Filter by client IP"></div>

        <!-- FILTER BAR -->
        <div class="filter-bar">
          <input type="search" id="search-input" class="input mono" placeholder="Search IP, path, model, req_id, user-agent..." aria-label="Search request logs">
          <select id="status-filter" class="select" aria-label="Filter by status">
            <option value="">Status: All</option>
            <option value="active">Active (In-Flight)</option>
            <option value="ok">200 OK</option>
            <option value="429">429 Rate Limited</option>
            <option value="error">4xx / 5xx Errors</option>
          </select>
          <select id="api-filter" class="select" aria-label="Filter by API flavor">
            <option value="">API: All</option>
            <option value="openai">OpenAI / vLLM</option>
            <option value="anthropic">Anthropic / Claude</option>
            <option value="ollama">Ollama</option>
            <option value="harpq">HARP-Q Control</option>
          </select>
          <button type="button" class="btn" id="clear-filters-btn">Clear Filters</button>
        </div>

        <!-- ACCESSIBLE RESPONSIVE TABLE -->
        <div tabindex="0" role="region" aria-labelledby="req-log-caption" class="table-wrapper">
          <table class="req-table">
            <caption id="req-log-caption">Real-time HARP-Q API request log (click any row to inspect full headers, queue wait, and NVMe telemetry)</caption>
            <thead>
              <tr>
                <th scope="col">Time (UTC)</th>
                <th scope="col">Client IP</th>
                <th scope="col">API &amp; Endpoint</th>
                <th scope="col">Model &amp; GPU</th>
                <th scope="col">Status</th>
                <th scope="col">Tokens</th>
                <th scope="col">Speed / TTFT</th>
                <th scope="col">Duration</th>
              </tr>
            </thead>
            <tbody id="req-tbody">
              <tr><td colspan="8" class="empty-msg">Waiting for requests...</td></tr>
            </tbody>
          </table>
        </div>

        <!-- CLICKABLE ROW DETAIL DRAWER -->
        <div class="detail-drawer" id="detail-drawer" aria-live="polite">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
            <strong class="mono" id="detail-title">Request Details</strong>
            <button type="button" class="btn btn-sm" id="detail-close">Close</button>
          </div>
          <div class="detail-grid mono" id="detail-grid"></div>
        </div>
      </div>
    </section>
  </div>

  <script>
    (() => {{
      "use strict";

      const AUTH_REQUIRED = {auth_flag};
      const BASE = window.location.pathname
        .replace(/\\/(ui|dashboard)\\/?$/, "")
        .replace(/\\/$/, "");

      const state = {{
        apiKey: sessionStorage.getItem("harpq_api_key") || "",
        motionPaused: false,
        logsMap: new Map(),
        logsOrder: [],
        ipSummary: [],
        stats: {{}},
        hierarchy: null,
        gpuSlots: new Map(),
        tapeOps: [],
        selectedIp: "",
        selectedReqId: "",
        busOpCounter: 0,
        sse: null,
        reconnectTimer: null,
      }};

      const $ = (id) => document.getElementById(id);

      // Safe DOM helpers (zero innerHTML with untrusted values)
      function el(tag, attrs = {{}}, children = []) {{
        const node = document.createElement(tag);
        for (const [k, v] of Object.entries(attrs)) {{
          if (v === null || v === undefined) continue;
          if (k === "className") node.className = v;
          else if (k === "text") node.textContent = String(v);
          else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
          else node.setAttribute(k, String(v));
        }}
        for (const ch of children) {{
          if (ch === null || ch === undefined) continue;
          if (typeof ch === "string") node.appendChild(document.createTextNode(ch));
          else node.appendChild(ch);
        }}
        return node;
      }}

      function svgEl(tag, attrs = {{}}) {{
        const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const [k, v] of Object.entries(attrs)) {{
          node.setAttribute(k, String(v));
        }}
        return node;
      }}

      function fmtNum(n) {{
        const v = Number(n || 0);
        if (v >= 1_000_000) return (v / 1_000_000).toFixed(2) + "M";
        if (v >= 10_000) return (v / 1_000).toFixed(1) + "k";
        return v.toLocaleString("en-US");
      }}

      function fmtTime(iso) {{
        if (!iso || typeof iso !== "string") return "—";
        const idx = iso.indexOf("T");
        return idx >= 0 ? iso.slice(idx + 1, idx + 13) : iso.slice(0, 12);
      }}

      function fmtDur(ms) {{
        const v = Number(ms || 0);
        if (v >= 1000) return (v / 1000).toFixed(2) + "s";
        return Math.round(v) + "ms";
      }}

      function apiHeaders() {{
        const h = {{ "Accept": "application/json" }};
        if (state.apiKey) h["Authorization"] = "Bearer " + state.apiKey;
        return h;
      }}

      function apiUrl(path) {{
        return BASE + path;
      }}

      // ---------- Theme & Motion Controls ----------
      const savedTheme = localStorage.getItem("harpq_theme") || "auto";
      const themeSelect = $("theme-select");
      themeSelect.value = savedTheme;
      function applyTheme(mode) {{
        if (mode === "dark" || mode === "light") {{
          document.documentElement.setAttribute("data-theme", mode);
        }} else {{
          document.documentElement.removeAttribute("data-theme");
        }}
        localStorage.setItem("harpq_theme", mode);
      }}
      applyTheme(savedTheme);
      themeSelect.addEventListener("change", () => applyTheme(themeSelect.value));

      const motionBtn = $("motion-toggle");
      function updateMotionUI() {{
        if (state.motionPaused) {{
          document.documentElement.setAttribute("data-motion", "paused");
          motionBtn.textContent = "Resume Motion";
        }} else {{
          document.documentElement.removeAttribute("data-motion");
          motionBtn.textContent = "Pause Motion";
        }}
      }}
      motionBtn.addEventListener("click", () => {{
        state.motionPaused = !state.motionPaused;
        updateMotionUI();
      }});

      $("auth-form").addEventListener("submit", (ev) => {{
        ev.preventDefault();
        state.apiKey = $("api-key-input").value.trim();
        sessionStorage.setItem("harpq_api_key", state.apiKey);
        $("auth-bar").classList.remove("visible");
        bootstrap();
      }});

      $("refresh-btn").addEventListener("click", () => fetchInitialState());
      $("detail-close").addEventListener("click", () => {{
        state.selectedReqId = "";
        $("detail-drawer").classList.remove("open");
        renderRequestTable();
      }});

      $("search-input").addEventListener("input", () => renderRequestTable());
      $("status-filter").addEventListener("change", () => renderRequestTable());
      $("api-filter").addEventListener("change", () => renderRequestTable());
      $("clear-filters-btn").addEventListener("click", () => {{
        state.selectedIp = "";
        $("search-input").value = "";
        $("status-filter").value = "";
        $("api-filter").value = "";
        renderIpBar();
        renderRequestTable();
      }});

      // ---------- SSE Connection Status ----------
      function setSseStatus(kind, label) {{
        const dot = $("sse-dot");
        dot.className = "dot " + (kind === "live" ? "dot-live" : kind === "err" ? "dot-err" : "dot-warn");
        $("sse-label").textContent = label;
      }}

      // ---------- Optical Platter SVG Renderer ----------
      function polarArcPath(cx, cy, r, degStart, degEnd) {{
        const rad1 = ((degStart - 90) * Math.PI) / 180;
        const rad2 = ((degEnd - 90) * Math.PI) / 180;
        const x1 = cx + r * Math.cos(rad1);
        const y1 = cy + r * Math.sin(rad1);
        const x2 = cx + r * Math.cos(rad2);
        const y2 = cy + r * Math.sin(rad2);
        const largeArc = degEnd - degStart > 180 ? 1 : 0;
        return `M ${{x1.toFixed(2)}} ${{y1.toFixed(2)}} A ${{r}} ${{r}} 0 ${{largeArc}} 1 ${{x2.toFixed(2)}} ${{y2.toFixed(2)}}`;
      }}

      function buildPlatterSvg(slot) {{
        const svg = svgEl("svg", {{ viewBox: "0 0 168 168", class: "platter-svg", "aria-hidden": "true" }});
        const cx = 84, cy = 84;

        // Outer metallic platter rim
        svg.appendChild(svgEl("circle", {{ cx, cy, r: 79, fill: "var(--panel)", stroke: "var(--border-strong)", "stroke-width": "1.5" }}));

        // Outer track background: Elastic KV Cache VMM (rht2)
        svg.appendChild(svgEl("circle", {{ cx, cy, r: 71, fill: "none", stroke: "var(--disc-track-bg)", "stroke-width": "7" }}));
        const maxSeq = Math.max(1, Number(slot.max_seq || 0));
        const pos = Math.max(0, Number(slot.pos || 0));
        const kvFrac = Math.min(1, pos / maxSeq);
        if (kvFrac > 0.002) {{
          const deg = Math.max(6, kvFrac * 356);
          svg.appendChild(svgEl("path", {{
            d: polarArcPath(cx, cy, 71, 0, deg),
            fill: "none",
            stroke: "var(--accent-violet)",
            "stroke-width": "7",
            "stroke-linecap": "round",
          }}));
        }}

        // Middle track background: 256 MoE Experts (s0 2-bit + s1 +2-bit)
        svg.appendChild(svgEl("circle", {{ cx, cy, r: 56, fill: "none", stroke: "var(--disc-track-bg)", "stroke-width": "11" }}));

        // Spinning rotor group: inner 6-bit trunk grooves & optical tick marks
        const rotor = svgEl("g", {{ class: "platter-rotor" }});
        rotor.appendChild(svgEl("circle", {{
          cx, cy, r: 41, fill: "none",
          stroke: "var(--accent-emerald)",
          "stroke-width": "6",
          "stroke-dasharray": "18 5 10 4",
          opacity: slot.state === "ejected" ? "0.25" : "0.85",
        }}));
        rotor.appendChild(svgEl("circle", {{
          cx, cy, r: 32, fill: "none",
          stroke: "var(--accent-cyan)",
          "stroke-width": "2.5",
          "stroke-dasharray": "6 10",
          opacity: "0.7",
        }}));
        for (let a = 0; a < 360; a += 45) {{
          const rad = (a * Math.PI) / 180;
          const x1 = cx + 47 * Math.cos(rad);
          const y1 = cy + 47 * Math.sin(rad);
          const x2 = cx + 63 * Math.cos(rad);
          const y2 = cy + 63 * Math.sin(rad);
          rotor.appendChild(svgEl("line", {{
            x1: x1.toFixed(1), y1: y1.toFixed(1), x2: x2.toFixed(1), y2: y2.toFixed(1),
            stroke: "var(--border)", "stroke-width": "1",
          }}));
        }}
        svg.appendChild(rotor);

        // Live Top-8 MoE Expert laser read-head arcs at EXACT real coordinates (e_i / 256 * 360 deg)
        const experts = Array.isArray(slot.experts) ? slot.experts : [];
        if (experts.length > 0) {{
          for (const eid of experts) {{
            const angle = ((Number(eid) % 256) / 256) * 360;
            svg.appendChild(svgEl("path", {{
              d: polarArcPath(cx, cy, 56, angle - 4.5, angle + 4.5),
              fill: "none",
              stroke: "var(--accent-amber)",
              "stroke-width": "11",
            }}));
          }}
          // Optical laser actuator arm pointing to primary routed expert
          const primaryAngle = ((Number(experts[0]) % 256) / 256) * 360;
          const arm = svgEl("g", {{
            class: "laser-arm",
            style: `transform: rotate(${{primaryAngle.toFixed(1)}}deg)`,
          }});
          arm.appendChild(svgEl("line", {{
            x1: cx, y1: cy - 26, x2: cx, y2: cy - 61,
            stroke: "var(--accent-amber)", "stroke-width": "2", "stroke-linecap": "round",
          }}));
          arm.appendChild(svgEl("circle", {{ cx, cy: cy - 56, r: 3.5, fill: "var(--accent-amber)" }}));
          svg.appendChild(arm);
        }}

        // Spindle hub
        svg.appendChild(svgEl("circle", {{ cx, cy, r: 26, fill: "var(--disc-hub)", stroke: "var(--border-strong)", "stroke-width": "1.5" }}));
        return svg;
      }}

      // ---------- Render Functions ----------
      function renderHeader() {{
        const h = state.hierarchy;
        if (!h) return;
        const activeModel = h.active_model || "none";
        const activeFmt = h.active_format ? ` · ${{h.active_format}}` : "";
        $("hdr-model").textContent = `Model: ${{activeModel}}${{activeFmt}}`;

        const vram = Number(h.gpu_vram_used_gb || 0).toFixed(2);
        const rss = Number(h.host_peak_rss_gb || 0).toFixed(2);
        $("hdr-vram").textContent = `VRAM ${{vram}} GB · RAM ${{rss}} GB`;

        const sc = h.scheduler || {{}};
        $("hdr-sched").textContent = `In-Flight: ${{sc.in_flight || 0}}/${{sc.max_concurrent || 0}} · Q: ${{sc.queued || 0}}`;
      }}

      async function triggerCartridgeAction(action, modelId) {{
        const verb = action === "load" ? "Mount into VRAM" : "Eject from VRAM";
        if (!window.confirm(`${{verb}}: ${{modelId}}?`)) return;
        try {{
          const resp = await fetch(apiUrl(action === "load" ? "/v1/harpq/models/load" : "/v1/harpq/models/unload"), {{
            method: "POST",
            headers: {{ ...apiHeaders(), "Content-Type": "application/json" }},
            body: JSON.stringify({{ model: modelId }}),
          }});
          if (!resp.ok) {{
            const errTxt = await resp.text();
            window.alert(`Action failed (${{resp.status}}): ${{errTxt.slice(0, 200)}}`);
          }}
          await fetchInitialState();
        }} catch (err) {{
          window.alert("Request failed: " + String(err));
        }}
      }}

      function renderCartridges() {{
        const list = $("cartridge-list");
        const models = (state.hierarchy && state.hierarchy.models && state.hierarchy.models.available) || [];
        $("cartridge-count").textContent = `${{models.length}} pack${{models.length === 1 ? "" : "s"}}`;
        if (!models.length) {{
          list.replaceChildren(el("div", {{ className: "empty-msg", text: "No packs registered." }}));
          return;
        }}
        const frag = document.createDocumentFragment();
        for (const m of models) {{
          const isLoaded = Boolean(m.loaded);
          const actionBtn = el("button", {{
            type: "button",
            className: "btn btn-sm " + (isLoaded ? "btn-rose" : "btn-emerald"),
            text: isLoaded ? "Eject" : "Mount",
            onclick: () => triggerCartridgeAction(isLoaded ? "unload" : "load", m.id),
          }});
          const card = el("div", {{ className: "cartridge" + (isLoaded ? " loaded" : "") }}, [
            el("div", {{ className: "cartridge-top" }}, [
              el("span", {{ className: "cartridge-name mono", text: m.id, title: m.id }}),
              el("span", {{ className: "badge " + (isLoaded ? "badge-emerald" : "badge-muted"), text: isLoaded ? "IN VRAM" : "NVMe" }}),
            ]),
            el("div", {{ className: "cartridge-meta mono" }}, [
              el("span", {{ text: m.format || "HARPQ" }}),
              el("span", {{ text: `${{Number(m.disk_gb || 0).toFixed(2)}} GB` }}),
              actionBtn,
            ]),
          ]);
          frag.appendChild(card);
        }}
        list.replaceChildren(frag);
      }}

      function renderNvmeDiscMeta() {{
        const discs = (state.hierarchy && state.hierarchy.nvme_discs) || [];
        if (discs[0]) {{
          $("embd-name").textContent = discs[0].name || "token_embd_f16.bin";
          $("embd-size-tag").textContent = discs[0].size_label || "NVMe";
        }}
        if (discs[1]) {{
          $("ple-name").textContent = discs[1].name || "NVMe Streaming Table";
          $("ple-size-tag").textContent = discs[1].size_label || "O_DIRECT";
        }}
      }}

      function renderCompartments() {{
        const box = $("comp-stack");
        const comps = (state.hierarchy && state.hierarchy.compartments) || [];
        $("comp-format").textContent = (state.hierarchy && state.hierarchy.active_format) || "—";
        if (!comps.length) {{
          box.replaceChildren(el("div", {{ className: "empty-msg", text: "No model loaded in VRAM." }}));
          return;
        }}
        const maxGb = Math.max(0.1, ...comps.map((c) => Number(c.size_gb || 0)));
        const frag = document.createDocumentFragment();
        for (const c of comps) {{
          const pct = Math.max(6, Math.min(100, (Number(c.size_gb || 0) / maxGb) * 100));
          const colorVar =
            c.tier === "nvme" ? "var(--accent-cyan)" :
            c.tier === "experts" ? "var(--accent-amber)" :
            c.tier === "kv" ? "var(--accent-violet)" : "var(--accent-emerald)";
          const item = el("div", {{}}, [
            el("div", {{ className: "comp-item mono" }}, [
              el("span", {{ text: c.name }}),
              el("span", {{ text: `${{c.size_label}} · ${{c.location}}`, style: "color:var(--ink-muted)" }}),
            ]),
            el("div", {{ className: "comp-bar-track" }}, [
              el("div", {{ className: "comp-bar-fill", style: `width:${{pct.toFixed(1)}}%;background:${{colorVar}}` }}),
            ]),
          ]);
          frag.appendChild(item);
        }}
        box.replaceChildren(frag);
      }}

      function renderGpuBays() {{
        const grid = $("gpu-grid");
        const slots = Array.from(state.gpuSlots.values()).sort((a, b) => Number(a.gpu_id) - Number(b.gpu_id));
        const activeCnt = slots.filter((s) => s.state === "prefill" || s.state === "decoding").length;
        $("gpu-summary").textContent = `${{activeCnt}} active / ${{slots.length}} GPU${{slots.length === 1 ? "" : "s"}}`;
        if (!slots.length) {{
          grid.replaceChildren(el("div", {{ className: "empty-msg", text: "No GPU spindles online." }}));
          return;
        }}
        const frag = document.createDocumentFragment();
        for (const s of slots) {{
          const st = String(s.state || "idle");
          const badgeClass =
            st === "prefill" ? "badge-cyan" :
            st === "decoding" ? "badge-amber" :
            st === "ejected" ? "badge-rose" : "badge-muted";

          const tpsVal = (st === "decoding" || st === "prefill")
            ? (Number(s.live_tok_s || 0) > 0 ? Number(s.live_tok_s).toFixed(1) : st.toUpperCase())
            : (Number(s.live_tok_s || 0) > 0 ? Number(s.live_tok_s).toFixed(1) : "IDLE");
          const unitVal = (st === "decoding" || Number(s.live_tok_s || 0) > 0) ? "tok/s" : st;

          const platterWrap = el("div", {{ className: "platter-wrap" }}, [
            buildPlatterSvg(s),
            el("div", {{ className: "platter-center mono" }}, [
              el("span", {{ className: "platter-tps", text: tpsVal }}),
              el("span", {{ className: "platter-unit", text: unitVal }}),
            ]),
          ]);

          const experts = Array.isArray(s.experts) ? s.experts : [];
          const expChips = el("div", {{ className: "expert-chips mono" }});
          if (experts.length) {{
            for (const eid of experts) {{
              expChips.appendChild(el("span", {{ className: "exp-chip", text: "E" + eid }}));
            }}
          }} else {{
            expChips.appendChild(el("span", {{ style: "font-size:10px;color:var(--ink-dim)", text: "Top-8 Experts: idle" }}));
          }}

          const draftTxt = s.drafter && s.drafter !== "idle"
            ? `${{s.drafter}} (${{s.n_acc || 0}}/${{s.n_draft || 0}})`
            : "idle";
          const ctxTxt = s.max_seq ? `${{fmtNum(s.pos || 0)}} / ${{fmtNum(s.max_seq)}}` : fmtNum(s.pos || 0);
          const kvTxt = `${{Number(s.kv_mb || 0).toFixed(1)}} MB (${{s.kv_slabs || 0}} slabs)`;
          const ioTxt = Number(s.ssd_mb || 0) > 0
            ? `SSD ${{Number(s.ssd_mb).toFixed(1)}} MB · Ev ${{s.evictions || 0}}`
            : `PLE ${{Number(s.ple_odirect_mb || 0).toFixed(2)}} MB · +${{Number(s.ple_delta_kb || 0).toFixed(0)}} KB`;

          const bay = el("article", {{ className: `gpu-bay state-${{st}}` }}, [
            el("div", {{ className: "gpu-bay-head" }}, [
              el("span", {{ className: "gpu-label mono", text: `GPU ${{s.gpu_id}}` }}),
              el("span", {{ className: `badge ${{badgeClass}}`, text: st }}),
            ]),
            platterWrap,
            expChips,
            el("div", {{ className: "gpu-stats mono" }}, [
              el("div", {{ className: "gpu-kv" }}, [
                el("span", {{ className: "gpu-k", text: "Client IP" }}),
                el("span", {{ className: "gpu-v", text: s.client_ip || "—", title: s.client_ip || "" }}),
              ]),
              el("div", {{ className: "gpu-kv" }}, [
                el("span", {{ className: "gpu-k", text: "Context Pos" }}),
                el("span", {{ className: "gpu-v", text: ctxTxt }}),
              ]),
              el("div", {{ className: "gpu-kv" }}, [
                el("span", {{ className: "gpu-k", text: "Speculative" }}),
                el("span", {{ className: "gpu-v", text: draftTxt }}),
              ]),
              el("div", {{ className: "gpu-kv" }}, [
                el("span", {{ className: "gpu-k", text: "KV VMM (rht2)" }}),
                el("span", {{ className: "gpu-v", text: kvTxt }}),
              ]),
              el("div", {{ className: "gpu-kv", style: "grid-column: span 2" }}, [
                el("span", {{ className: "gpu-k", text: "Direct NVMe Stream" }}),
                el("span", {{ className: "gpu-v", text: ioTxt }}),
              ]),
            ]),
          ]);
          frag.appendChild(bay);
        }}
        grid.replaceChildren(frag);
      }}

      function pulseNvmeDiscs(op) {{
        if (op.embd_sector_hex) {{
          $("embd-sector").textContent = `tok #${{op.token_id}} @ ${{op.embd_sector_hex}}`;
          const d = $("disc-embd");
          d.classList.add("pulse");
          setTimeout(() => d.classList.remove("pulse"), 350);
        }}
        if (Number(op.ple_delta_kb || 0) > 0 || Number(op.ple_dedup_hits || 0) > 0) {{
          if (state.stats && Number(op.ple_delta_kb || 0) > 0) {{
            state.stats.total_ple_odirect_mb = Number(state.stats.total_ple_odirect_mb || 0) + Number(op.ple_delta_kb) / 1000.0;
            renderKpis();
          }}
          $("ple-live-stat").textContent = `+${{Number(op.ple_delta_kb || 0).toFixed(1)}} KB · dedup ${{op.ple_dedup_hits || 0}}`;
          const d = $("disc-ple");
          d.classList.add("pulse");
          setTimeout(() => d.classList.remove("pulse"), 350);
        }}
      }}

      function launchDmaCapsule(railIdx, cls, text) {{
        const rail = $("rail-" + railIdx);
        if (!rail) return;
        const cap = el("span", {{ className: `dma-capsule ${{cls}} fly`, text }});
        rail.appendChild(cap);
        setTimeout(() => cap.remove(), 800);
        state.busOpCounter += 1;
        $("bus-rate").textContent = `${{state.busOpCounter}} live ops`;
      }}

      function renderTape() {{
        const list = $("tape-list");
        $("tape-count").textContent = `${{state.tapeOps.length}} events`;
        if (!state.tapeOps.length) {{
          list.replaceChildren(el("div", {{ className: "empty-msg", text: "No live engine trace events yet — send an inference request to see live sectors, experts, and swaps." }}));
          return;
        }}
        const frag = document.createDocumentFragment();
        for (const op of state.tapeOps.slice(0, 40)) {{
          const kind = String(op.kind || "trace");
          let bCls = "badge-amber";
          let bTxt = "EXPERT";
          let detail = "";
          if (kind === "ple_stream") {{
            bCls = "badge-cyan"; bTxt = "PLE NVMe";
            detail = `sec=${{op.embd_sector_hex || "—"}} +${{Number(op.ple_delta_kb || 0).toFixed(1)}} KB · E[${{(op.experts || []).join(",")}}] · KV ${{Number(op.kv_mb || 0).toFixed(1)}} MB`;
          }} else if (kind === "ssd_swap") {{
            bCls = "badge-rose"; bTxt = "SSD SWAP";
            detail = `+${{Number(op.ssd_delta_kb || 0).toFixed(1)}} KB · evict=${{op.evict_delta || 0}} · pos=${{op.pos || 0}}`;
          }} else if (kind.startsWith("model_")) {{
            bCls = kind === "model_ejected" ? "badge-rose" : "badge-emerald";
            bTxt = kind === "model_ejected" ? "EJECT" : (kind === "model_mounted" ? "MOUNTED" : "MOUNTING");
            detail = `${{op.model || ""}} (${{op.format || ""}}) · ${{Number(op.disk_gb || 0).toFixed(2)}} GB · reason=${{op.reason || ""}}`;
          }} else {{
            detail = `${{op.phase || "decode"}} pos=${{op.pos || 0}} tok=${{op.token_id || 0}} · E[${{(op.experts || []).join(",")}}] · ${{op.drafter || "base"}} ${{op.n_acc || 0}}/${{op.n_draft || 0}}`;
          }}
          const gpuTag = op.gpu_id !== undefined ? `GPU ${{op.gpu_id}}` : (Array.isArray(op.gpu_ids) && op.gpu_ids.length ? `GPU ${{op.gpu_ids.join(",")}}` : "HOST");
          const row = el("div", {{ className: "tape-item" }}, [
            el("span", {{ style: "color:var(--ink-dim)", text: fmtTime(op.ts) }}),
            el("span", {{ className: `badge ${{bCls}}`, text: bTxt }}),
            el("span", {{ style: "font-weight:700", text: gpuTag }}),
            el("span", {{ style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap", text: detail, title: detail }}),
            el("span", {{ style: "color:var(--ink-muted)", text: op.client_ip || "" }}),
          ]);
          frag.appendChild(row);
        }}
        list.replaceChildren(frag);
      }}

      // ---------- Request Log & IP Summary Rendering ----------
      function renderKpis() {{
        const st = state.stats || {{}};
        $("kpi-total").textContent = fmtNum(st.total_requests || 0);
        $("kpi-active").textContent = fmtNum(st.active_requests || 0);
        $("kpi-ips").textContent = fmtNum(st.unique_ips || 0);
        $("kpi-429").textContent = fmtNum(st.total_429 || 0);
        $("kpi-ptok").textContent = fmtNum(st.total_prompt_tokens || 0);
        $("kpi-ctok").textContent = fmtNum(st.total_completion_tokens || 0);
        $("kpi-ple").textContent = Number(st.total_ple_odirect_mb || 0).toFixed(2) + " MB";
      }}

      function renderIpBar() {{
        const bar = $("ip-bar");
        const frag = document.createDocumentFragment();
        const allBtn = el("button", {{
          type: "button",
          className: "ip-pill mono" + (state.selectedIp === "" ? " active-filter" : ""),
          onclick: () => {{ state.selectedIp = ""; renderIpBar(); renderRequestTable(); }},
        }}, [
          el("span", {{ text: "All IPs" }}),
          el("span", {{ className: "badge badge-muted", text: String(state.ipSummary.length) }}),
        ]);
        frag.appendChild(allBtn);

        for (const item of state.ipSummary) {{
          const active = state.selectedIp === item.ip;
          const pill = el("button", {{
            type: "button",
            className: "ip-pill mono" + (active ? " active-filter" : ""),
            onclick: () => {{
              state.selectedIp = state.selectedIp === item.ip ? "" : item.ip;
              renderIpBar();
              renderRequestTable();
            }},
          }}, [
            el("span", {{ text: item.ip }}),
            el("span", {{ className: "badge badge-muted", text: `${{item.requests}} req` }}),
            item.active > 0 ? el("span", {{ className: "badge badge-cyan", text: `${{item.active}} live` }}) : null,
            item.rate_limited > 0 ? el("span", {{ className: "badge badge-rose", text: `${{item.rate_limited}}x 429` }}) : null,
          ]);
          frag.appendChild(pill);
        }}
        bar.replaceChildren(frag);
      }}

      function statusBadgeInfo(r) {{
        const st = String(r.state || "");
        const code = Number(r.status || 0);
        if (st === "queued") return ["badge-violet", "QUEUED"];
        if (st === "prefill") return ["badge-cyan", "PREFILL"];
        if (st === "decoding") return ["badge-amber", "DECODING"];
        if (code === 429) return ["badge-rose", "429 LIMIT"];
        if (code >= 400 || st === "error" || st === "rejected") return ["badge-rose", code ? `${{code}} ERR` : "ERROR"];
        if (st === "canceled") return ["badge-muted", "CANCELED"];
        return ["badge-emerald", code ? `${{code}} OK` : "DONE"];
      }}

      function apiBadgeInfo(flavor) {{
        const f = String(flavor || "").toLowerCase();
        if (f === "anthropic") return ["badge-amber", "ANTHROPIC"];
        if (f === "ollama") return ["badge-violet", "OLLAMA"];
        if (f === "harpq") return ["badge-muted", "HARPQ"];
        return ["badge-cyan", "OPENAI"];
      }}

      function openDetailDrawer(r) {{
        state.selectedReqId = r.req_id;
        $("detail-title").textContent = `Request ${{r.req_id}} · ${{r.method}} ${{r.path}}`;
        const fields = [
          ["Timestamp", r.ts || "—"],
          ["Client IP (Resolved)", r.ip || "—"],
          ["Raw Socket Peer", r.raw_ip || "—"],
          ["Client Key / ID", r.client_id || "—"],
          ["API / Stream", `${{r.api_flavor || "—"}} · stream=${{Boolean(r.stream)}}`],
          ["Model / GPU", `${{r.model || "—"}} · ${{r.gpu_id !== null && r.gpu_id !== undefined ? "GPU " + r.gpu_id : "—"}}`],
          ["State / HTTP", `${{r.state || "—"}} (${{r.status || 0}})`],
          ["Finish Reason", r.finish_reason || "—"],
          ["Prompt / Out Tokens", `${{fmtNum(r.prompt_tokens)}} / ${{fmtNum(r.completion_tokens)}}`],
          ["Tool Calls", `${{r.tool_calls_count || 0}} (tools=${{Boolean(r.has_tools)}})`],
          ["TTFT / Queue Wait", `${{fmtDur(r.ttft_ms)}} / ${{fmtDur(r.queue_wait_ms)}}`],
          ["Steady Speed", `${{Number(r.steady_tok_s || 0).toFixed(1)}} tok/s`],
          ["PLE O_DIRECT / KV", `${{Number(r.ple_odirect_mb || 0).toFixed(2)}} MB / ${{Number(r.kv_committed_gb || 0).toFixed(3)}} GB`],
          ["Duration", fmtDur(r.duration_ms)],
          ["User-Agent", r.user_agent || "—"],
          ["Error", r.error || "none"],
        ];
        const frag = document.createDocumentFragment();
        for (const [k, v] of fields) {{
          frag.appendChild(el("div", {{}}, [
            el("div", {{ style: "font-size:10px;color:var(--ink-dim);text-transform:uppercase", text: k }}),
            el("div", {{ style: "word-break:break-word;font-weight:600", text: v }}),
          ]));
        }}
        $("detail-grid").replaceChildren(frag);
        $("detail-drawer").classList.add("open");
        renderRequestTable();
      }}

      function renderRequestTable() {{
        const tbody = $("req-tbody");
        const q = $("search-input").value.trim().toLowerCase();
        const stFilter = $("status-filter").value;
        const apiFilter = $("api-filter").value;

        const filtered = [];
        for (const id of state.logsOrder) {{
          const r = state.logsMap.get(id);
          if (!r) continue;
          if (state.selectedIp && r.ip !== state.selectedIp) continue;
          if (apiFilter && String(r.api_flavor || "").toLowerCase() !== apiFilter) continue;
          if (stFilter) {{
            const isAct = ["queued", "prefill", "decoding"].includes(String(r.state || ""));
            const code = Number(r.status || 0);
            if (stFilter === "active" && !isAct) continue;
            if (stFilter === "ok" && code !== 200) continue;
            if (stFilter === "429" && code !== 429) continue;
            if (stFilter === "error" && code < 400 && r.state !== "error" && r.state !== "rejected") continue;
          }}
          if (q) {{
            const hay = `${{r.ip}} ${{r.raw_ip}} ${{r.client_id}} ${{r.path}} ${{r.model}} ${{r.req_id}} ${{r.user_agent}} ${{r.error}}`.toLowerCase();
            if (!hay.includes(q)) continue;
          }}
          filtered.push(r);
        }}

        $("log-showing").textContent = `Showing ${{filtered.length}} of ${{state.logsOrder.length}} requests`;
        if (!filtered.length) {{
          tbody.replaceChildren(el("tr", {{}}, [
            el("td", {{ colspan: "8", className: "empty-msg", text: "No matching requests yet." }}),
          ]));
          return;
        }}

        const frag = document.createDocumentFragment();
        for (const r of filtered.slice(0, 200)) {{
          const [stCls, stTxt] = statusBadgeInfo(r);
          const [apiCls, apiTxt] = apiBadgeInfo(r.api_flavor);
          const ipCell = el("td", {{ className: "mono" }}, [
            el("strong", {{ text: r.ip || "—" }}),
            r.raw_ip && r.raw_ip !== r.ip
              ? el("div", {{ style: "font-size:10px;color:var(--ink-dim)", text: `via ${{r.raw_ip}}` }})
              : null,
          ]);
          const epCell = el("td", {{ className: "mono" }}, [
            el("span", {{ className: `badge ${{apiCls}}`, text: apiTxt, style: "margin-right:6px" }}),
            el("span", {{ text: `${{r.method}} ${{r.path}}` }}),
          ]);
          const gpuPill = r.gpu_id !== null && r.gpu_id !== undefined
            ? el("span", {{ className: "badge badge-muted", text: `GPU ${{r.gpu_id}}`, style: "margin-left:6px" }})
            : null;
          const modelCell = el("td", {{ className: "mono" }}, [
            el("span", {{ text: r.model || "—" }}),
            gpuPill,
          ]);
          const tokCell = el("td", {{ className: "mono" }}, [
            el("span", {{ text: `${{fmtNum(r.prompt_tokens)}} / ${{fmtNum(r.completion_tokens)}}` }}),
            Number(r.tool_calls_count || 0) > 0
              ? el("span", {{ className: "badge badge-amber", text: `${{r.tool_calls_count}} tool`, style: "margin-left:6px" }})
              : null,
          ]);
          const speedTxt = Number(r.steady_tok_s || 0) > 0
            ? `${{Number(r.steady_tok_s).toFixed(1)}} t/s · ${{fmtDur(r.ttft_ms)}}`
            : (Number(r.ttft_ms || 0) > 0 ? `TTFT ${{fmtDur(r.ttft_ms)}}` : "—");

          const tr = el("tr", {{
            className: r.req_id === state.selectedReqId ? "selected" : "",
            onclick: () => openDetailDrawer(r),
          }}, [
            el("td", {{ className: "mono", text: fmtTime(r.ts) }}),
            ipCell,
            epCell,
            modelCell,
            el("td", {{}}, [el("span", {{ className: `badge ${{stCls}}`, text: stTxt }})]),
            tokCell,
            el("td", {{ className: "mono", text: speedTxt }}),
            el("td", {{ className: "mono", text: fmtDur(r.duration_ms) }}),
          ]);
          frag.appendChild(tr);
        }}
        tbody.replaceChildren(frag);
      }}

      // ---------- State Mutation from Snapshot & Live SSE ----------
      function upsertRequest(snap) {{
        if (!snap || !snap.req_id) return;
        const existed = state.logsMap.has(snap.req_id);
        state.logsMap.set(snap.req_id, snap);
        if (!existed) {{
          state.logsOrder.unshift(snap.req_id);
          if (state.logsOrder.length > 500) {{
            const drop = state.logsOrder.pop();
            state.logsMap.delete(drop);
          }}
        }}
        if (state.selectedReqId === snap.req_id) {{
          openDetailDrawer(snap);
        }}
      }}

      function recomputeQuickStats() {{
        // Lightweight immediate counter update while periodic heartbeat syncs authoritative totals
        let active = 0;
        const ipMap = new Map();
        for (const id of state.logsOrder) {{
          const r = state.logsMap.get(id);
          if (!r) continue;
          const isAct = ["queued", "prefill", "decoding"].includes(String(r.state || ""));
          if (isAct) active += 1;
          const ip = r.ip || "unknown";
          let rec = ipMap.get(ip);
          if (!rec) {{
            rec = {{ ip, requests: 0, active: 0, rate_limited: 0, last_ts: Number(r.started_at || 0) }};
            ipMap.set(ip, rec);
          }}
          rec.requests += 1;
          if (isAct) rec.active += 1;
          if (Number(r.status || 0) === 429) rec.rate_limited += 1;
          rec.last_ts = Math.max(rec.last_ts, Number(r.started_at || 0));
        }}
        state.stats.active_requests = active;
        state.stats.unique_ips = Math.max(Number(state.stats.unique_ips || 0), ipMap.size);
        state.ipSummary = Array.from(ipMap.values()).sort((a, b) => (b.active - a.active) || (b.last_ts - a.last_ts));
      }}

      function applySnapshot(payload) {{
        if (!payload) return;
        if (payload.logs_data) {{
          state.logsMap.clear();
          state.logsOrder = [];
          for (const r of (payload.logs_data.logs || [])) {{
            state.logsMap.set(r.req_id, r);
            state.logsOrder.push(r.req_id);
          }}
          state.ipSummary = payload.logs_data.ip_summary || [];
          state.stats = payload.logs_data.stats || {{}};
        }}
        if (payload.hierarchy) {{
          state.hierarchy = payload.hierarchy;
          state.gpuSlots.clear();
          for (const s of (payload.hierarchy.gpu_slots || [])) {{
            state.gpuSlots.set(Number(s.gpu_id), s);
          }}
          state.tapeOps = (payload.hierarchy.recent_ops || []).slice(0, 80);
        }}
        renderHeader();
        renderCartridges();
        renderNvmeDiscMeta();
        renderCompartments();
        renderGpuBays();
        renderTape();
        renderKpis();
        renderIpBar();
        renderRequestTable();
      }}

      async function fetchInitialState() {{
        try {{
          const [logsResp, hierResp] = await Promise.all([
            fetch(apiUrl("/v1/harpq/logs?limit=250"), {{ headers: apiHeaders() }}),
            fetch(apiUrl("/v1/harpq/hierarchy"), {{ headers: apiHeaders() }}),
          ]);
          if (logsResp.status === 401 || hierResp.status === 401) {{
            $("auth-bar").classList.add("visible");
            setSseStatus("err", "AUTH REQUIRED");
            return false;
          }}
          if (!logsResp.ok || !hierResp.ok) {{
            setSseStatus("warn", `HTTP ${{logsResp.status}}/${{hierResp.status}}`);
            return false;
          }}
          const [logsData, hierData] = await Promise.all([logsResp.json(), hierResp.json()]);
          applySnapshot({{ logs_data: logsData, hierarchy: hierData }});
          return true;
        }} catch (_err) {{
          setSseStatus("warn", "OFFLINE");
          return false;
        }}
      }}

      function connectSse() {{
        if (state.sse) {{
          state.sse.close();
          state.sse = null;
        }}
        if (state.reconnectTimer) {{
          clearTimeout(state.reconnectTimer);
          state.reconnectTimer = null;
        }}
        let url = apiUrl("/v1/harpq/events");
        if (state.apiKey) {{
          url += "?api_key=" + encodeURIComponent(state.apiKey);
        }}
        setSseStatus("warn", "CONNECTING");
        const es = new EventSource(url);
        state.sse = es;

        es.onopen = () => setSseStatus("live", "LIVE SSE");

        es.addEventListener("snapshot", (ev) => {{
          try {{
            applySnapshot(JSON.parse(ev.data));
            setSseStatus("live", "LIVE SSE");
          }} catch (_e) {{}}
        }});

        es.addEventListener("req_update", (ev) => {{
          try {{
            const snap = JSON.parse(ev.data);
            upsertRequest(snap);
            recomputeQuickStats();
            renderKpis();
            renderIpBar();
            renderRequestTable();
          }} catch (_e) {{}}
        }});

        es.addEventListener("disc_op", (ev) => {{
          try {{
            const data = JSON.parse(ev.data);
            if (data.gpu_slot) {{
              state.gpuSlots.set(Number(data.gpu_slot.gpu_id), data.gpu_slot);
            }}
            if (data.op) {{
              const op = data.op;
              state.tapeOps.unshift(op);
              if (state.tapeOps.length > 80) state.tapeOps.pop();
              pulseNvmeDiscs(op);
              if (op.embd_sector_hex) {{
                launchDmaCapsule(0, "dma-cyan", `4KB ${{op.embd_sector_hex}}`);
              }}
              if (Number(op.ple_delta_kb || 0) > 0) {{
                launchDmaCapsule(1, "dma-cyan", `PLE +${{Number(op.ple_delta_kb).toFixed(0)}}KB -> GPU${{op.gpu_id}}`);
              }} else if (Number(op.ssd_delta_kb || 0) > 0) {{
                launchDmaCapsule(1, "dma-rose", `SSD +${{Number(op.ssd_delta_kb).toFixed(0)}}KB -> GPU${{op.gpu_id}}`);
              }}
              if (Array.isArray(op.experts) && op.experts.length) {{
                launchDmaCapsule(2, "dma-amber", `GPU${{op.gpu_id}} E[${{op.experts.slice(0, 4).join(",")}}..]`);
              }}
            }}
            renderGpuBays();
            renderTape();
          }} catch (_e) {{}}
        }});

        es.addEventListener("gpu_idle", (ev) => {{
          try {{
            const slot = JSON.parse(ev.data);
            state.gpuSlots.set(Number(slot.gpu_id), slot);
            renderGpuBays();
          }} catch (_e) {{}}
        }});

        es.addEventListener("model_swap", (ev) => {{
          try {{
            const op = JSON.parse(ev.data);
            state.tapeOps.unshift(op);
            if (state.tapeOps.length > 80) state.tapeOps.pop();
            const cls = op.kind === "model_ejected" ? "dma-rose" : "dma-emerald";
            launchDmaCapsule(3, cls, `${{op.kind === "model_ejected" ? "EJECT" : "MOUNT"}} ${{op.model}}`);
            renderTape();
            fetchInitialState();
          }} catch (_e) {{}}
        }});

        es.addEventListener("heartbeat", (ev) => {{
          try {{
            const hb = JSON.parse(ev.data);
            if (hb.stats) state.stats = hb.stats;
            if (hb.scheduler && state.hierarchy) state.hierarchy.scheduler = hb.scheduler;
            if (hb.gpu_vram_used_gb !== undefined && state.hierarchy) {{
              state.hierarchy.gpu_vram_used_gb = hb.gpu_vram_used_gb;
              state.hierarchy.host_peak_rss_gb = hb.host_peak_rss_gb;
            }}
            renderHeader();
            renderKpis();
          }} catch (_e) {{}}
        }});

        es.onerror = () => {{
          setSseStatus("warn", "RECONNECTING");
          es.close();
          state.sse = null;
          if (!state.reconnectTimer) {{
            state.reconnectTimer = setTimeout(() => {{
              state.reconnectTimer = null;
              bootstrap();
            }}, 2500);
          }}
        }};
      }}

      async function bootstrap() {{
        if (AUTH_REQUIRED && !state.apiKey) {{
          $("auth-bar").classList.add("visible");
          setSseStatus("err", "AUTH REQUIRED");
          return;
        }}
        const ok = await fetchInitialState();
        if (ok) connectSse();
      }}

      bootstrap();
    }})();
  </script>
</body>
</html>
"""
