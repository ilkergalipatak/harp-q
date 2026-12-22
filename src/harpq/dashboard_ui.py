"""Self-contained live observability & interactive neural flow simulator UI for HARP-Q.

Provides two real-time views driven strictly by live engine & HTTP telemetry (zero mock data):
  1. Full-Width TensorFlow-Playground-Style Live Neural & Hardware Flow Simulator:
     - 5-column interactive hardware graph with dynamic cubic Bezier synapses and travelling data pulses
     - Separate physical modules that light up & plug-in/eject on real live CUDA traces:
       Col 1: NVMe Media (Model Cartridge, token_embd_f16.bin 4096 B sectors, 21.76 GB PLE 16-Head, SSD Pool)
       Col 2: Host Zero-Mirror Bus (32 MB Pinned Ring, PLE Dedup/Cache, PCIe Gen4 DMA Switch)
       Col 3: Resident 6-bit Trunk & Elastic KV VMM (GDN 30L, QSA 10L, HC/Shared Q8_128, KV VMM rht2 slabs)
       Col 4: 256 MoE Experts Interactive 16x16 Heatmap Matrix + 8-Slot Live Plug-In / Eject (Tak-Cikar) Tray
       Col 5: Speculative Verifier (DFlash2 / N-gram / MTP live accept strip) + 4x RTX 4090 GPU Blade Nodes
  2. Live Request & Client IP Audit Log Console:
     - Real-time SSE table of every incoming request (real IP, API flavor, model, GPU bay, tokens, TTFT, tok/s, status)
     - Clickable per-IP summary pills, search/status/API filters, and strictly XSS-safe DOM rendering.
"""

from __future__ import annotations


def render_dashboard_html(*, title: str = "HARP-Q Live Neural & Optical Flow Simulator", auth_required: bool = False) -> str:
    """Return the self-contained HTML5 document for the live HARP-Q simulator & audit console."""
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

      --bg: #080c12;
      --bg-dot: rgba(148, 163, 184, 0.11);
      --panel: #0f151f;
      --panel-elev: #141d2b;
      --panel-well: #0a0f17;
      --mod-bg: #111926;
      --mod-border: rgba(148, 163, 184, 0.18);
      --border: rgba(148, 163, 184, 0.15);
      --border-strong: rgba(148, 163, 184, 0.28);
      --ink: #eef2f7;
      --ink-muted: #94a3b8;
      --ink-dim: #64748b;

      --accent-amber: #f59e0b;
      --accent-amber-soft: rgba(245, 158, 11, 0.16);
      --accent-cyan: #22d3ee;
      --accent-cyan-soft: rgba(34, 211, 238, 0.16);
      --accent-emerald: #10b981;
      --accent-emerald-soft: rgba(16, 185, 129, 0.17);
      --accent-violet: #a78bfa;
      --accent-violet-soft: rgba(167, 139, 250, 0.17);
      --accent-rose: #fb7185;
      --accent-rose-soft: rgba(251, 113, 133, 0.18);

      --cell-idle: #151f2e;
      --disc-track-bg: #1b2536;
      --disc-hub: #0b1018;
      --wire-idle: rgba(148, 163, 184, 0.22);
      --row-hover: rgba(56, 189, 248, 0.08);
      --shadow-panel: 0 12px 30px rgba(0, 0, 0, 0.36);

      --font-sans: "Space Grotesk", "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --font-mono: "JetBrains Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

      --radius: 12px;
      --radius-sm: 8px;

      scrollbar-color: var(--border-strong) transparent;
      scrollbar-width: thin;
    }}

    @media (prefers-color-scheme: light) {{
      :root:not([data-theme="dark"]) {{
        --bg: #eef2f7;
        --bg-dot: rgba(15, 23, 42, 0.10);
        --panel: #ffffff;
        --panel-elev: #f6f8fb;
        --panel-well: #e8edf4;
        --mod-bg: #ffffff;
        --mod-border: rgba(15, 23, 42, 0.14);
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

        --cell-idle: #e2e8f0;
        --disc-track-bg: #d7e0ec;
        --disc-hub: #f8fafc;
        --wire-idle: rgba(15, 23, 42, 0.16);
        --row-hover: rgba(14, 116, 144, 0.07);
        --shadow-panel: 0 8px 24px rgba(15, 23, 42, 0.08);
      }}
    }}

    @supports (color: light-dark(white, black)) {{
      :root {{
        --bg: light-dark(#eef2f7, #080c12);
        --bg-dot: light-dark(rgba(15, 23, 42, 0.10), rgba(148, 163, 184, 0.11));
        --panel: light-dark(#ffffff, #0f151f);
        --panel-elev: light-dark(#f6f8fb, #141d2b);
        --panel-well: light-dark(#e8edf4, #0a0f17);
        --mod-bg: light-dark(#ffffff, #111926);
        --mod-border: light-dark(rgba(15, 23, 42, 0.14), rgba(148, 163, 184, 0.18));
        --border: light-dark(rgba(15, 23, 42, 0.12), rgba(148, 163, 184, 0.15));
        --border-strong: light-dark(rgba(15, 23, 42, 0.24), rgba(148, 163, 184, 0.28));
        --ink: light-dark(#0f172a, #eef2f7);
        --ink-muted: light-dark(#475569, #94a3b8);
        --ink-dim: light-dark(#64748b, #64748b);
        --accent-amber: light-dark(#b45309, #f59e0b);
        --accent-amber-soft: light-dark(rgba(180, 83, 9, 0.12), rgba(245, 158, 11, 0.16));
        --accent-cyan: light-dark(#0e7490, #22d3ee);
        --accent-cyan-soft: light-dark(rgba(14, 116, 144, 0.12), rgba(34, 211, 238, 0.16));
        --accent-emerald: light-dark(#047857, #10b981);
        --accent-emerald-soft: light-dark(rgba(4, 120, 87, 0.12), rgba(16, 185, 129, 0.17));
        --accent-violet: light-dark(#6d28d9, #a78bfa);
        --accent-violet-soft: light-dark(rgba(109, 40, 217, 0.12), rgba(167, 139, 250, 0.17));
        --accent-rose: light-dark(#be123c, #fb7185);
        --accent-rose-soft: light-dark(rgba(190, 18, 60, 0.12), rgba(251, 113, 133, 0.18));
        --cell-idle: light-dark(#e2e8f0, #151f2e);
        --disc-track-bg: light-dark(#d7e0ec, #1b2536);
        --disc-hub: light-dark(#f8fafc, #0b1018);
        --wire-idle: light-dark(rgba(15, 23, 42, 0.16), rgba(148, 163, 184, 0.22));
        --row-hover: light-dark(rgba(14, 116, 144, 0.07), rgba(56, 189, 248, 0.08));
        --shadow-panel: light-dark(0 8px 24px rgba(15, 23, 42, 0.08), 0 12px 30px rgba(0, 0, 0, 0.36));
      }}
    }}

    :root[data-theme="dark"] {{ color-scheme: dark; }}
    :root[data-theme="light"] {{ color-scheme: light; }}

    @supports not (scrollbar-color: auto) {{
      :root {{ scrollbar-width: auto; }}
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
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.42;
      -webkit-font-smoothing: antialiased;
    }}

    .mono {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }}

    .shell {{
      width: 100%;
      max-width: 1920px;
      margin: 0 auto;
      padding: 12px 16px 44px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}

    /* ---------- Top Telemetry Bar ---------- */
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 16px;
      padding: 10px 16px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow-panel);
    }}

    .brand-group {{
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }}

    .brand-disc {{
      width: 30px;
      height: 30px;
      border-radius: 50%;
      background: conic-gradient(from 40deg, var(--accent-cyan), var(--accent-amber), var(--accent-emerald), var(--accent-violet), var(--accent-cyan));
      display: grid;
      place-items: center;
      flex: 0 0 auto;
    }}
    .brand-disc::after {{
      content: "";
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--panel);
      border: 2px solid var(--ink);
    }}

    .brand-title {{
      margin: 0;
      font-size: 15px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
    .brand-sub {{
      font-size: 11px;
      color: var(--ink-muted);
    }}

    .header-metrics, .controls-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}

    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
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

    button, select, input {{
      font: inherit;
      color: var(--ink);
    }}

    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 11px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--panel-elev);
      cursor: pointer;
      font-size: 12px;
      font-weight: 600;
      transition: background-color 140ms ease, border-color 140ms ease, transform 100ms ease;
    }}
    .btn:hover {{ border-color: var(--accent-cyan); background: var(--accent-cyan-soft); }}
    .btn.active-btn {{ border-color: var(--accent-cyan); background: var(--accent-cyan-soft); color: var(--accent-cyan); }}
    .btn:focus-visible, input:focus-visible, select:focus-visible, .table-wrapper:focus-visible {{
      outline: 2px solid var(--accent-cyan);
      outline-offset: 2px;
    }}
    .btn:active {{ transform: scale(0.98); }}
    .btn-sm {{ padding: 3px 8px; font-size: 11px; }}
    .btn-emerald {{ border-color: var(--accent-emerald); color: var(--accent-emerald); }}
    .btn-rose {{ border-color: var(--accent-rose); color: var(--accent-rose); }}

    .select, .input {{
      padding: 5px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--panel-well);
      font-size: 12px;
    }}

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
      white-space: nowrap;
    }}
    .badge-emerald {{ background: var(--accent-emerald-soft); color: var(--accent-emerald); border-color: rgba(16, 185, 129, 0.34); }}
    .badge-amber {{ background: var(--accent-amber-soft); color: var(--accent-amber); border-color: rgba(245, 158, 11, 0.35); }}
    .badge-cyan {{ background: var(--accent-cyan-soft); color: var(--accent-cyan); border-color: rgba(34, 211, 238, 0.34); }}
    .badge-violet {{ background: var(--accent-violet-soft); color: var(--accent-violet); border-color: rgba(167, 139, 250, 0.34); }}
    .badge-rose {{ background: var(--accent-rose-soft); color: var(--accent-rose); border-color: rgba(251, 113, 133, 0.36); }}
    .badge-muted {{ background: var(--panel-elev); color: var(--ink-muted); border-color: var(--border); }}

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
      padding: 11px 16px;
      border-bottom: 1px solid var(--border);
      background: var(--panel-elev);
    }}

    .panel-title {{
      margin: 0;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .panel-tag {{
      font-size: 10px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 4px;
      background: var(--accent-cyan-soft);
      color: var(--accent-cyan);
      letter-spacing: 0.05em;
    }}
    .panel-sub {{
      font-size: 12px;
      color: var(--ink-muted);
    }}

    .panel-body {{ padding: 14px 16px; }}

    /* =========================================================================
       HERO: FULL-WIDTH TENSORFLOW-PLAYGROUND-STYLE LIVE HARDWARE SIMULATOR
       ========================================================================= */
    #sim-panel:fullscreen {{
      width: 100vw;
      height: 100vh;
      border-radius: 0;
      display: flex;
      flex-direction: column;
      background: var(--bg);
      overflow-y: auto;
    }}
    #sim-panel:fullscreen .sim-canvas-wrap {{
      flex: 1 1 auto;
      min-height: 640px;
    }}

    .sim-toolbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}

    .sim-canvas-wrap {{
      position: relative;
      padding: 18px 16px 20px;
      background-color: var(--panel-well);
      background-image: radial-gradient(var(--bg-dot) 1.25px, transparent 1.25px);
      background-size: 20px 20px;
      overflow-x: auto;
    }}

    .sim-wires {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 1;
      overflow: visible;
    }}

    .sim-wire {{
      fill: none;
      stroke: var(--wire-idle);
      stroke-width: 1.6;
      transition: stroke 180ms ease, stroke-width 180ms ease, opacity 180ms ease;
    }}
    .sim-wire.active-cyan {{ stroke: var(--accent-cyan); stroke-width: 2.7; opacity: 0.92; }}
    .sim-wire.active-emerald {{ stroke: var(--accent-emerald); stroke-width: 2.6; opacity: 0.9; }}
    .sim-wire.active-amber {{ stroke: var(--accent-amber); stroke-width: 2.8; opacity: 0.95; }}
    .sim-wire.active-violet {{ stroke: var(--accent-violet); stroke-width: 2.6; opacity: 0.92; }}
    .sim-wire.active-rose {{ stroke: var(--accent-rose); stroke-width: 2.8; opacity: 0.95; }}

    @media (prefers-reduced-motion: no-preference) {{
      .sim-wire.flowing {{
        stroke-dasharray: 8 6;
        animation: wire-flow 0.65s linear infinite;
      }}
    }}
    :root[data-motion="paused"] .sim-wire.flowing {{
      animation: none !important;
    }}
    @keyframes wire-flow {{
      from {{ stroke-dashoffset: 28; }}
      to   {{ stroke-dashoffset: 0; }}
    }}

    .sim-columns {{
      position: relative;
      z-index: 2;
      display: grid;
      grid-template-columns:
        minmax(205px, 1.02fr)
        minmax(185px, 0.88fr)
        minmax(210px, 1.04fr)
        minmax(340px, 1.72fr)
        minmax(235px, 1.12fr);
      gap: 28px;
      align-items: stretch;
      min-height: 550px;
    }}

    @media (max-width: 1320px) {{
      .sim-columns {{
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 16px;
      }}
      .sim-wires {{ display: none; }}
    }}

    .sim-col {{
      display: flex;
      flex-direction: column;
      gap: 11px;
      min-width: 0;
    }}

    .sim-col-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 5px 8px;
      border-radius: 6px;
      background: var(--panel-elev);
      border: 1px solid var(--border);
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--ink-muted);
    }}

    .sim-col-body {{
      flex: 1 1 auto;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 11px;
    }}

    /* Physical Module Card (TensorFlow Playground Node + Hardware Cartridge) */
    .mod-node {{
      position: relative;
      padding: 10px 11px;
      border-radius: 10px;
      border: 1.5px solid var(--mod-border);
      background: var(--mod-bg);
      display: flex;
      flex-direction: column;
      gap: 6px;
      transition: transform 200ms cubic-bezier(0.22, 1, 0.36, 1), border-color 180ms ease, box-shadow 180ms ease, opacity 180ms ease;
    }}
    .mod-node.standby {{
      opacity: 0.72;
    }}
    .mod-node.hot-cyan {{
      opacity: 1;
      border-color: var(--accent-cyan);
      box-shadow: 0 0 0 1px rgba(34, 211, 238, 0.32), 0 8px 20px rgba(34, 211, 238, 0.14);
      transform: translateY(-1px);
    }}
    .mod-node.hot-emerald {{
      opacity: 1;
      border-color: var(--accent-emerald);
      box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.32), 0 8px 20px rgba(16, 185, 129, 0.14);
      transform: translateY(-1px);
    }}
    .mod-node.hot-amber {{
      opacity: 1;
      border-color: var(--accent-amber);
      box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.34), 0 8px 20px rgba(245, 158, 11, 0.15);
      transform: translateY(-1px);
    }}
    .mod-node.hot-violet {{
      opacity: 1;
      border-color: var(--accent-violet);
      box-shadow: 0 0 0 1px rgba(167, 139, 250, 0.34), 0 8px 20px rgba(167, 139, 250, 0.14);
      transform: translateY(-1px);
    }}
    .mod-node.hot-rose {{
      opacity: 1;
      border-color: var(--accent-rose);
      box-shadow: 0 0 0 1px rgba(251, 113, 133, 0.38), 0 8px 20px rgba(251, 113, 133, 0.18);
      transform: translateY(-1px);
    }}
    .mod-node.ejected-cartridge {{
      opacity: 0.52;
      border-style: dashed;
      border-color: var(--accent-rose);
      transform: translateX(-8px);
    }}

    /* Connection anchor sockets on left/right edges of module nodes */
    .port-in, .port-out {{
      position: absolute;
      top: 50%;
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--panel-elev);
      border: 1.5px solid var(--border-strong);
      transform: translateY(-50%);
      pointer-events: none;
    }}
    .port-in {{ left: -5px; }}
    .port-out {{ right: -5px; }}
    .mod-node.hot-cyan .port-out, .mod-node.hot-cyan .port-in {{ border-color: var(--accent-cyan); background: var(--accent-cyan); }}
    .mod-node.hot-emerald .port-out, .mod-node.hot-emerald .port-in {{ border-color: var(--accent-emerald); background: var(--accent-emerald); }}
    .mod-node.hot-amber .port-out, .mod-node.hot-amber .port-in {{ border-color: var(--accent-amber); background: var(--accent-amber); }}
    .mod-node.hot-violet .port-out, .mod-node.hot-violet .port-in {{ border-color: var(--accent-violet); background: var(--accent-violet); }}
    .mod-node.hot-rose .port-out, .mod-node.hot-rose .port-in {{ border-color: var(--accent-rose); background: var(--accent-rose); }}

    .mod-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    .mod-title {{
      font-size: 12px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .mod-led {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--ink-dim);
      flex: 0 0 auto;
    }}
    .hot-cyan .mod-led {{ background: var(--accent-cyan); box-shadow: 0 0 8px var(--accent-cyan); }}
    .hot-emerald .mod-led {{ background: var(--accent-emerald); box-shadow: 0 0 8px var(--accent-emerald); }}
    .hot-amber .mod-led {{ background: var(--accent-amber); box-shadow: 0 0 8px var(--accent-amber); }}
    .hot-violet .mod-led {{ background: var(--accent-violet); box-shadow: 0 0 8px var(--accent-violet); }}
    .hot-rose .mod-led {{ background: var(--accent-rose); box-shadow: 0 0 8px var(--accent-rose); }}

    .mod-meta {{
      font-size: 11px;
      color: var(--ink-muted);
      display: flex;
      justify-content: space-between;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .mod-readout {{
      padding: 5px 7px;
      border-radius: 6px;
      background: var(--panel-well);
      border: 1px solid var(--border);
      font-size: 11px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}

    /* Mini LED / Slab strips inside modules */
    .led-strip {{
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      gap: 3px;
    }}
    .led-seg {{
      height: 7px;
      border-radius: 2px;
      background: var(--cell-idle);
      transition: background-color 140ms ease, transform 140ms ease;
    }}
    .led-seg.on-cyan {{ background: var(--accent-cyan); }}
    .led-seg.on-emerald {{ background: var(--accent-emerald); }}
    .led-seg.on-violet {{ background: var(--accent-violet); }}
    .led-seg.on-amber {{ background: var(--accent-amber); }}
    .led-seg.on-rose {{ background: var(--accent-rose); }}

    .bar-track {{
      height: 6px;
      border-radius: 999px;
      background: var(--cell-idle);
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
      transition: width 220ms ease;
    }}

    /* ---------- COLUMN 4: 256 MoE EXPERTS 16x16 MATRIX & 8-SLOT CD TRAY ---------- */
    .moe-node {{
      flex: 1 1 auto;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 10px;
    }}

    .expert-matrix {{
      display: grid;
      grid-template-columns: repeat(16, minmax(0, 1fr));
      gap: 3px;
      padding: 8px;
      border-radius: 8px;
      background: var(--panel-well);
      border: 1px solid var(--border);
    }}
    .expert-matrix.dense-grid {{
      grid-template-columns: repeat(var(--dense-cols, 4), minmax(0, 1fr));
      gap: 4px;
    }}
    .exp-cell.layer-cell {{
      aspect-ratio: auto;
      min-height: 20px;
      padding: 2px 4px;
      font-size: 9px;
      letter-spacing: 0.02em;
      color: var(--ink-muted);
      border: 1px solid var(--border);
    }}
    .exp-cell.layer-cell:hover {{
      transform: scale(1.08);
      color: var(--ink);
    }}
    .exp-cell.layer-swa {{
      background: rgba(34, 211, 238, 0.11);
      border-color: rgba(34, 211, 238, 0.28);
      color: var(--accent-cyan);
    }}
    .exp-cell.layer-global {{
      background: rgba(167, 139, 250, 0.15);
      border-color: rgba(167, 139, 250, 0.38);
      color: var(--accent-violet);
    }}
    .exp-cell.layer-stream {{
      border-style: dashed;
      border-color: var(--accent-rose);
    }}
    .exp-cell.layer-firing-swa {{
      background: var(--accent-cyan);
      border-color: #cffafe;
      color: #021c24;
      box-shadow: 0 0 11px rgba(34, 211, 238, 0.78);
      transform: scale(1.06);
      z-index: 3;
    }}
    .exp-cell.layer-firing-global {{
      background: var(--accent-violet);
      border-color: #ede9fe;
      color: #16092e;
      box-shadow: 0 0 12px rgba(167, 139, 250, 0.82);
      transform: scale(1.08);
      z-index: 4;
    }}
    .exp-cell.layer-firing-stream {{
      background: var(--accent-emerald);
      border-color: #d1fae5;
      color: #022016;
      box-shadow: 0 0 12px rgba(16, 185, 129, 0.85);
      transform: scale(1.08);
      z-index: 4;
    }}
    .tray-slot.slot-cyan {{
      border-color: var(--accent-cyan);
      background: var(--accent-cyan-soft);
      transform: translateY(-2px);
    }}
    .tray-slot.slot-violet {{
      border-color: var(--accent-violet);
      background: var(--accent-violet-soft);
    }}

    .exp-cell {{
      aspect-ratio: 1 / 1;
      border-radius: 3px;
      background: var(--cell-idle);
      border: 1px solid transparent;
      display: grid;
      place-items: center;
      font-size: 8px;
      font-weight: 700;
      color: transparent;
      cursor: default;
      transition: transform 180ms cubic-bezier(0.22, 1, 0.36, 1), background-color 220ms ease, border-color 180ms ease;
      user-select: none;
    }}
    .exp-cell:hover {{
      color: var(--ink);
      border-color: var(--ink-muted);
      z-index: 4;
      transform: scale(1.35);
    }}
    .exp-cell.heat-1 {{ background: rgba(245, 158, 11, 0.16); }}
    .exp-cell.heat-2 {{ background: rgba(245, 158, 11, 0.30); }}
    .exp-cell.heat-3 {{ background: rgba(245, 158, 11, 0.48); }}
    .exp-cell.heat-4 {{ background: rgba(245, 158, 11, 0.68); }}

    .exp-cell.ejected {{
      background: var(--accent-rose-soft);
      border-color: var(--accent-rose);
      color: var(--accent-rose);
      transform: scale(0.88);
    }}
    .exp-cell.active {{
      background: var(--accent-amber);
      border-color: #fef3c7;
      color: #1a1002;
      box-shadow: 0 0 10px rgba(245, 158, 11, 0.72);
      transform: scale(1.18);
      z-index: 3;
    }}
    .exp-cell.plugged-in {{
      background: var(--accent-emerald);
      border-color: #d1fae5;
      color: #022016;
      box-shadow: 0 0 12px rgba(16, 185, 129, 0.8);
      transform: scale(1.24);
      z-index: 4;
    }}

    /* 8-Slot Physical Tak-Cikar Cartridge Tray */
    .tray-section {{
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .tray-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 6px;
    }}
    .tray-slot {{
      padding: 6px 7px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--panel-well);
      display: flex;
      flex-direction: column;
      gap: 2px;
      transition: transform 220ms cubic-bezier(0.22, 1, 0.36, 1), border-color 180ms ease, background-color 180ms ease;
    }}
    .tray-slot.slot-in {{
      border-color: var(--accent-emerald);
      background: var(--accent-emerald-soft);
      transform: translateY(-2px);
    }}
    .tray-slot.slot-kept {{
      border-color: var(--accent-amber);
      background: var(--accent-amber-soft);
    }}
    .tray-slot-num {{
      font-size: 9px;
      color: var(--ink-dim);
      display: flex;
      justify-content: space-between;
    }}
    .tray-slot-id {{
      font-size: 13px;
      font-weight: 700;
    }}

    .ejected-strip {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
      padding: 5px 8px;
      border-radius: 6px;
      border: 1px dashed var(--border-strong);
      background: var(--panel-well);
      font-size: 10px;
      min-height: 28px;
    }}

    /* ---------- COLUMN 5: SPECULATIVE STRIP + 4x RTX 4090 GPU BLADES ---------- */
    .gpu-blade-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex: 1 1 auto;
      justify-content: space-between;
    }}

    .gpu-blade {{
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 8px 10px;
    }}
    .gpu-blade.focused {{
      outline: 2px solid var(--accent-cyan);
      outline-offset: 1px;
    }}

    .mini-platter-svg {{
      width: 54px;
      height: 54px;
      flex: 0 0 auto;
    }}
    .platter-rotor {{
      transform-origin: 27px 27px;
    }}
    @media (prefers-reduced-motion: no-preference) {{
      .gpu-blade.state-prefill .platter-rotor {{ animation: spindle-spin 1.4s linear infinite; }}
      .gpu-blade.state-decoding .platter-rotor {{ animation: spindle-spin 2.2s linear infinite; }}
    }}
    :root[data-motion="paused"] .platter-rotor {{
      animation: none !important;
    }}
    @keyframes spindle-spin {{
      from {{ transform: rotate(0deg); }}
      to   {{ transform: rotate(360deg); }}
    }}

    .gpu-blade-info {{
      flex: 1 1 auto;
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .gpu-blade-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    .gpu-blade-sub {{
      font-size: 10px;
      color: var(--ink-muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}

    /* ---------- SECONDARY ROW: CARTRIDGE LIBRARY + LIVE SIGNAL TAPE ---------- */
    .secondary-grid {{
      display: grid;
      grid-template-columns: minmax(300px, 380px) minmax(0, 1fr);
      gap: 14px;
      align-items: stretch;
    }}
    @media (max-width: 980px) {{
      .secondary-grid {{ grid-template-columns: 1fr; }}
    }}

    .cartridge-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .cartridge {{
      padding: 9px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--panel-well);
      display: flex;
      flex-direction: column;
      gap: 6px;
      transition: transform 220ms cubic-bezier(0.22, 1, 0.36, 1), border-color 180ms ease;
    }}
    .cartridge.loaded {{
      border-color: var(--accent-emerald);
      box-shadow: inset 3px 0 0 var(--accent-emerald);
      transform: translateX(4px);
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
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 11px;
      color: var(--ink-muted);
    }}

    .tape-list {{
      max-height: 220px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 5px;
      padding-right: 4px;
    }}
    .tape-item {{
      display: grid;
      grid-template-columns: 82px 86px 56px minmax(0, 1fr) auto;
      gap: 8px;
      align-items: center;
      padding: 5px 8px;
      border-radius: 6px;
      background: var(--panel-well);
      border: 1px solid var(--border);
      font-size: 11px;
    }}
    @media (max-width: 780px) {{
      .tape-item {{ grid-template-columns: auto auto 1fr; }}
    }}

    /* ---------- SECTION 3: LIVE REQUEST & CLIENT IP AUDIT CONSOLE ---------- */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }}
    .kpi-card {{
      background: var(--panel-well);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 9px 12px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .kpi-label {{
      font-size: 10px;
      color: var(--ink-muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .kpi-val {{
      font-size: 19px;
      font-weight: 700;
      line-height: 1.15;
    }}

    .ip-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      margin-bottom: 10px;
    }}
    .ip-pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border-strong);
      background: var(--panel-well);
      font-size: 12px;
      cursor: pointer;
    }}
    .ip-pill:hover, .ip-pill.active-filter {{
      border-color: var(--accent-cyan);
      background: var(--accent-cyan-soft);
      color: var(--accent-cyan);
    }}

    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
    }}
    .filter-bar .input {{ flex: 1 1 220px; }}

    /* Accessible Responsive Table (Modern Web Guidance: @container + tabindex="0" + role="region") */
    .table-wrapper {{
      container-type: inline-size;
      overflow-x: auto;
      max-height: 460px;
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
    table.req-table tbody tr:hover {{ background: var(--row-hover); }}
    table.req-table tbody tr.selected {{ background: var(--accent-cyan-soft); }}

    @container (width < 720px) {{
      table.req-table thead {{ display: none; }}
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
      table.req-table tbody td:last-child {{ border-bottom: none; }}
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

    .detail-drawer {{
      display: none;
      margin-top: 10px;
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
      padding: 20px 12px;
      text-align: center;
      color: var(--ink-muted);
      font-size: 12px;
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
          <h1 class="brand-title">HARP-Q Neural &amp; Optical Flow Simulator</h1>
          <div class="brand-sub" id="brand-sub">Real-Time Modular Signal Graph &middot; Live Tak-Cikar Matrix &middot; Client IP Audit Console</div>
        </div>
      </div>

      <div class="header-metrics">
        <span class="pill" id="sse-pill">
          <span class="dot dot-warn" id="sse-dot"></span>
          <span id="sse-label" class="mono">CONNECTING</span>
        </span>
        <span class="pill mono" id="hdr-model">Model: &mdash;</span>
        <span class="pill mono" id="hdr-vram">VRAM: &mdash;</span>
        <span class="pill mono" id="hdr-sched">In-Flight: 0/0</span>
      </div>

      <div class="controls-group">
        <button type="button" class="btn" id="motion-toggle">Pause Motion</button>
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
      <div class="mono" style="font-size:12px;">API key required to stream live telemetry &amp; request logs.</div>
      <form class="auth-form" id="auth-form">
        <input type="password" id="api-key-input" class="input mono" placeholder="Enter HARP-Q API key" autocomplete="off">
        <button type="submit" class="btn">Unlock Stream</button>
      </form>
    </section>

    <!-- =======================================================================
         SECTION 1 (HERO): FULL-WIDTH TENSORFLOW-STYLE LIVE MODULE SIMULATOR
         ======================================================================= -->
    <section class="panel" id="sim-panel" aria-labelledby="sim-heading">
      <div class="panel-head">
        <div>
          <h2 class="panel-title" id="sim-heading">
            Live Modular Architecture Simulation
            <span class="panel-tag mono" id="sim-ops-tag">0 LIVE OPS</span>
            <span class="badge badge-muted mono" id="sim-phase-badge">STANDBY</span>
          </h2>
          <div class="panel-sub" id="sim-subtitle">Watch live data packets flow from NVMe sectors through Host Ring, Trunk, KV VMM, and Tak-Cikar module slots into active RTX 4090 GPUs</div>
        </div>

        <div class="sim-toolbar">
          <div class="sim-toolbar" id="gpu-focus-bar" aria-label="Filter simulation by GPU"></div>
          <button type="button" class="btn btn-sm" id="reset-heat-btn">Reset Heatmap</button>
          <button type="button" class="btn btn-sm" id="fullscreen-btn">Fullscreen</button>
        </div>
      </div>

      <div class="sim-canvas-wrap" id="sim-canvas-wrap">
        <!-- SVG Cubic Bezier Synapses & Animated Live Signal Pulses -->
        <svg class="sim-wires" id="sim-wires" aria-hidden="true">
          <g id="sim-wire-group"></g>
          <g id="sim-pulse-group"></g>
        </svg>

        <!-- 5-COLUMN NEURAL & HARDWARE GRAPH -->
        <div class="sim-columns" id="sim-columns">

          <!-- COLUMN 1: NVMe STORAGE MEDIA -->
          <div class="sim-col">
            <div class="sim-col-head"><span>1. NVMe Storage Media</span><span class="mono">O_DIRECT</span></div>
            <div class="sim-col-body">
              <article class="mod-node" id="mod-cartridge">
                <span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span>Model Cartridge</span>
                  <span class="badge badge-emerald" id="cart-state-badge">LOADED</span>
                </div>
                <div class="mod-meta mono">
                  <span id="cart-model-name">&mdash;</span>
                  <span id="cart-format-tag">&mdash;</span>
                </div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)">NVMe Pack</span>
                  <strong id="cart-disk-size">&mdash;</strong>
                </div>
              </article>

              <article class="mod-node standby" id="mod-embd">
                <span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title mono"><span class="mod-led"></span><span id="sim-embd-name">token_embd_f16.bin</span></span>
                  <span class="badge badge-cyan" id="sim-embd-size">1.02 GB</span>
                </div>
                <div class="mod-meta mono"><span id="sim-embd-sub">4096 B page-aligned</span><span id="sim-embd-tok">tok #&mdash;</span></div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)">Sector</span>
                  <strong id="sim-embd-hex">idle</strong>
                </div>
                <div class="led-strip" id="embd-leds"></div>
              </article>

              <article class="mod-node standby" id="mod-ple">
                <span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title mono"><span class="mod-led"></span><span id="sim-ple-name">qwen4_ngram_q8.gguf</span></span>
                  <span class="badge badge-cyan" id="sim-ple-size">21.76 GB</span>
                </div>
                <div class="mod-meta mono"><span id="sim-ple-sub">PLE 16-Head Table</span><span id="sim-ple-cum">0.0 MB</span></div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)" id="sim-ple-readout-lbl">Burst</span>
                  <strong id="sim-ple-delta">+0.0 KB</strong>
                </div>
                <div class="led-strip" id="ple-leds"></div>
              </article>

              <article class="mod-node standby" id="mod-ssd-pool">
                <span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-ssd-title">Bit-Plane SSD Pool</span></span>
                  <span class="badge badge-muted" id="sim-ssd-badge">VRAM RESIDENT</span>
                </div>
                <div class="mod-meta mono"><span id="sim-ssd-sub">s0 / s1 / s2 / s3</span><span id="sim-vram-hit">100% hit</span></div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)">Swap / Evict</span>
                  <strong id="sim-ssd-delta">0 KB &middot; 0 ev</strong>
                </div>
              </article>
            </div>
          </div>

          <!-- COLUMN 2: HOST PINNED RING & PCIe DMA -->
          <div class="sim-col">
            <div class="sim-col-head"><span>2. Host Ring &amp; PCIe</span><span class="mono">ZERO-MIRROR</span></div>
            <div class="sim-col-body">
              <article class="mod-node standby" id="mod-ring">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-ring-title">32 MB Pinned Ring</span></span>
                  <span class="badge badge-emerald" id="sim-crc-badge">CRC32C</span>
                </div>
                <div class="mod-meta mono"><span>Host RSS</span><span id="sim-host-rss">0.00 GB</span></div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)">In-Flight I/O</span>
                  <strong id="sim-ring-kb">0 KB</strong>
                </div>
                <div class="bar-track"><div class="bar-fill" id="sim-ring-bar" style="width:8%;background:var(--accent-cyan)"></div></div>
              </article>

              <article class="mod-node standby" id="mod-dedup">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-dedup-title">PLE Dedup &amp; Cache</span></span>
                  <span class="badge badge-cyan" id="sim-dedup-badge">L1 HIT</span>
                </div>
                <div class="mod-meta mono"><span id="sim-dedup-meta-lbl">Rows Read</span><span id="sim-ple-rows">0</span></div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)" id="sim-dedup-readout-lbl">Cache / Dedup</span>
                  <strong id="sim-ple-hits">0 / 0</strong>
                </div>
              </article>

              <article class="mod-node standby" id="mod-pcie">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span>PCIe Gen4 DMA</span>
                  <span class="badge badge-muted" id="sim-pcie-lane">IDLE</span>
                </div>
                <div class="mod-meta mono"><span>Active Client</span><span id="sim-pcie-ip">&mdash;</span></div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)">Bus Ops</span>
                  <strong id="sim-pcie-rate">0 ops</strong>
                </div>
              </article>
            </div>
          </div>

          <!-- COLUMN 3: RESIDENT TRUNK & ELASTIC KV VMM -->
          <div class="sim-col">
            <div class="sim-col-head"><span id="sim-col3-head">3. Trunk 6-bit &amp; KV</span><span class="mono">VRAM</span></div>
            <div class="sim-col-body">
              <article class="mod-node standby" id="mod-gdn">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-gdn-title">GDN Linear Attn (30L)</span></span>
                  <span class="badge badge-emerald" id="sim-trunk-size">2.00 GB</span>
                </div>
                <div class="mod-meta mono"><span id="sim-gdn-meta">6-bit s0+s1+s2</span><span id="sim-gdn-phase">standby</span></div>
                <div class="mod-readout mono">
                  <span style="color:var(--ink-dim)" id="sim-gdn-pos-lbl">Context Pos</span>
                  <strong id="sim-gdn-pos">0</strong>
                </div>
              </article>

              <article class="mod-node standby" id="mod-qsa">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-qsa-title">QSA Full Attn (10L)</span></span>
                  <span class="badge badge-violet" id="sim-qsa-badge">FLASH-2</span>
                </div>
                <div class="mod-meta mono"><span id="sim-qsa-meta">Sparse Top-K Index</span><span id="sim-qsa-max">524k ctx</span></div>
              </article>

              <article class="mod-node standby" id="mod-kv">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-kv-title">Elastic KV VMM</span></span>
                  <span class="badge badge-violet" id="sim-kv-slabs">0 slabs</span>
                </div>
                <div class="mod-meta mono"><span id="sim-kv-meta">rht2 2-bit Slabs</span><span id="sim-kv-mb">0.0 MB</span></div>
                <div class="led-strip" id="kv-slab-leds"></div>
                <div class="bar-track"><div class="bar-fill" id="sim-kv-bar" style="width:2%;background:var(--accent-violet)"></div></div>
              </article>

              <article class="mod-node standby" id="mod-hc">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-hc-title">HC / Shared + Router</span></span>
                  <span class="badge badge-amber" id="sim-hc-badge">TOP-8 GATE</span>
                </div>
                <div class="mod-meta mono"><span id="sim-hc-meta">Q8_128 Shared</span><span id="sim-router-gpu">GPU &mdash;</span></div>
              </article>
            </div>
          </div>

          <!-- COLUMN 4: LIVE ARCHITECTURE MATRIX — TAK-CIKAR SHOWPIECE (MoE 256E OR DENSE 52L) -->
          <div class="sim-col">
            <div class="sim-col-head"><span id="sim-col4-head">4. 256 MoE Experts &middot; Tak-Cikar</span><span class="mono" id="sim-moe-size">16.69 GB</span></div>
            <div class="sim-col-body">
              <article class="mod-node moe-node" id="mod-moe">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span><span id="sim-moe-title">Live 16&times;16 Expert Activation Matrix (E0&ndash;E255)</span></span>
                  <span class="badge badge-amber mono" id="sim-moe-diff">IDLE</span>
                </div>
                <div class="mod-meta mono">
                  <span id="sim-moe-meta">s0 2-bit + s1 +2-bit (4-bit p2)</span>
                  <span id="sim-moe-unique">0 / 256 visited</span>
                </div>

                <!-- 16x16 = 256 expert tiles (MoE) OR live N-layer SWA/Global grid (Dense HQDN0001) -->
                <div class="expert-matrix mono" id="expert-matrix" aria-label="Live expert or layer activation matrix"></div>

                <!-- 8-Slot Physical Plug-In / Eject (Tak-Cikar) Tray -->
                <div class="tray-section">
                  <div class="mod-meta mono" style="font-size:10px;text-transform:uppercase;letter-spacing:0.05em;">
                    <span id="sim-tray-label">Active 8-Slot Expert Bay (Takili Moduller)</span>
                    <span id="sim-tray-legend"><span style="color:var(--accent-emerald)">&bull; TAKILDI (IN)</span> &nbsp; <span style="color:var(--accent-amber)">&bull; SABIT (HOT)</span></span>
                  </div>
                  <div class="tray-grid mono" id="expert-tray"></div>
                  <div class="ejected-strip mono" id="ejected-strip">
                    <span style="color:var(--ink-dim)">Cikarilan (Ejected): bekliyor...</span>
                  </div>
                </div>
              </article>
            </div>
          </div>

          <!-- COLUMN 5: SPECULATIVE ENGINE & 4x RTX 4090 GPU BLADES -->
          <div class="sim-col">
            <div class="sim-col-head"><span>5. Speculative &amp; 4&times; GPUs</span><span class="mono" id="sim-gpu-active-hdr">0 ACTIVE</span></div>
            <div class="sim-col-body">
              <article class="mod-node standby" id="mod-dflash">
                <span class="port-in"></span><span class="port-out"></span>
                <div class="mod-top">
                  <span class="mod-title"><span class="mod-led"></span>Speculative Head</span>
                  <span class="badge badge-emerald mono" id="sim-draft-badge">IDLE</span>
                </div>
                <div class="mod-meta mono"><span id="sim-draft-name">DFlash2 5L / N-gram</span><span id="sim-draft-rate">0/0 acc</span></div>
                <div class="led-strip" id="draft-leds"></div>
              </article>

              <div class="gpu-blade-list" id="gpu-blade-list">
                <div class="empty-msg">Waiting for GPU telemetry...</div>
              </div>
            </div>
          </div>

        </div>
      </div>
    </section>

    <!-- =======================================================================
         SECTION 2: NVMe CARTRIDGE LIBRARY (MOUNT/EJECT) + LIVE SIGNAL TAPE
         ======================================================================= -->
    <div class="secondary-grid">
      <section class="panel" aria-labelledby="cart-heading">
        <div class="panel-head">
          <div>
            <h2 class="panel-title" id="cart-heading">NVMe Model Cartridges</h2>
            <div class="panel-sub">Click Mount / Eject to swap packs in VRAM</div>
          </div>
          <span class="mono badge badge-muted" id="cartridge-count">0 packs</span>
        </div>
        <div class="panel-body">
          <div class="cartridge-list" id="cartridge-list">
            <div class="empty-msg">Loading NVMe pack catalog...</div>
          </div>
        </div>
      </section>

      <section class="panel" aria-labelledby="tape-heading">
        <div class="panel-head">
          <div>
            <h2 class="panel-title" id="tape-heading">Live Hardware Signal &amp; Tak-Cikar Event Tape</h2>
            <div class="panel-sub">Real CUDA trace packets: NVMe sectors, PLE bursts, expert plug-in/eject diffs, and cartridge swaps</div>
          </div>
          <span class="mono badge badge-muted" id="tape-count">0 events</span>
        </div>
        <div class="panel-body">
          <div class="tape-list mono" id="tape-list">
            <div class="empty-msg">No live engine trace events yet &mdash; send an inference request to watch the neural simulator come alive.</div>
          </div>
        </div>
      </section>
    </div>

    <!-- =======================================================================
         SECTION 3: LIVE REQUEST & CLIENT IP AUDIT LOG CONSOLE
         ======================================================================= -->
    <section class="panel" aria-labelledby="logs-heading">
      <div class="panel-head">
        <div>
          <h2 class="panel-title" id="logs-heading">
            Live Request &amp; Client IP Audit Console
            <span class="panel-tag">REAL-TIME STREAM</span>
          </h2>
          <div class="panel-sub">Incoming HTTP traffic by real client IP (CF-Connecting-IP / X-Real-IP / X-Forwarded-For / peer), GPU assignment, latency, and token throughput</div>
        </div>
        <div class="mono" style="font-size:12px; color:var(--ink-muted);" id="log-showing">Showing 0 requests</div>
      </div>

      <div class="panel-body">
        <div class="kpi-grid">
          <div class="kpi-card"><span class="kpi-label">Total Requests</span><span class="kpi-val mono" id="kpi-total">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Active Now</span><span class="kpi-val mono" style="color:var(--accent-cyan)" id="kpi-active">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Unique IPs</span><span class="kpi-val mono" style="color:var(--accent-emerald)" id="kpi-ips">0</span></div>
          <div class="kpi-card"><span class="kpi-label">429 Limited</span><span class="kpi-val mono" style="color:var(--accent-rose)" id="kpi-429">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Prompt Tokens</span><span class="kpi-val mono" id="kpi-ptok">0</span></div>
          <div class="kpi-card"><span class="kpi-label">Generated Tokens</span><span class="kpi-val mono" style="color:var(--accent-amber)" id="kpi-ctok">0</span></div>
          <div class="kpi-card"><span class="kpi-label" id="kpi-nvme-label">NVMe O_DIRECT</span><span class="kpi-val mono" style="color:var(--accent-violet)" id="kpi-ple">0.0 MB</span></div>
        </div>

        <div class="ip-bar" id="ip-bar" aria-label="Filter by client IP"></div>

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

        <div tabindex="0" role="region" aria-labelledby="req-log-caption" class="table-wrapper">
          <table class="req-table">
            <caption id="req-log-caption">Real-time HARP-Q API request log (click any row to inspect headers, queue wait, and NVMe telemetry)</caption>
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
        focusGpu: "all",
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
        recentOpTimes: [],
        archMode: "moe",
        denseKey: "",
        denseProfile: null,
        denseLayerCells: [],
        denseLayerHits: new Uint32Array(128),
        denseWaveCursor: 0,
        denseFiringLayers: new Set(),
        expertHits: new Uint32Array(256),
        expertLastGpu: new Int16Array(256).fill(-1),
        activeExperts: new Set(),
        inExperts: new Set(),
        outExperts: new Set(),
        wireEls: new Map(),
        wireTimers: new Map(),
        modTimers: new Map(),
        pulses: [],
        pulseRaf: 0,
        sse: null,
        reconnectTimer: null,
      }};

      const $ = (id) => document.getElementById(id);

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
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
        return node;
      }}

      function fmtNum(n) {{
        const v = Number(n || 0);
        if (v >= 1_000_000) return (v / 1_000_000).toFixed(2) + "M";
        if (v >= 10_000) return (v / 1_000).toFixed(1) + "k";
        return v.toLocaleString("en-US");
      }}

      function fmtTime(iso) {{
        if (!iso || typeof iso !== "string") return "\u2014";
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

      function apiUrl(path) {{ return BASE + path; }}

      function reducedMotion() {{
        return state.motionPaused || window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      }}

      // ---------- Initialize Static Simulator Grids (256 Experts + LED strips + 8 Tray Slots) ----------
      const expertCells = [];
      function initStaticGrids() {{
        const mat = $("expert-matrix");
        const frag = document.createDocumentFragment();
        for (let i = 0; i < 256; i++) {{
          const cell = el("div", {{ className: "exp-cell", text: String(i), title: `Expert E${{i}} \u00b7 0 activations` }});
          expertCells.push(cell);
          frag.appendChild(cell);
        }}
        mat.replaceChildren(frag);

        for (const stripId of ["embd-leds", "ple-leds", "kv-slab-leds", "draft-leds"]) {{
          const s = $(stripId);
          const lf = document.createDocumentFragment();
          for (let i = 0; i < 8; i++) lf.appendChild(el("span", {{ className: "led-seg" }}));
          s.replaceChildren(lf);
        }}

        renderExpertTray([], [], [], []);
      }}

      // ---------- Theme, Motion & Fullscreen Controls ----------
      const savedTheme = localStorage.getItem("harpq_theme") || "auto";
      const themeSelect = $("theme-select");
      themeSelect.value = savedTheme;
      function applyTheme(mode) {{
        if (mode === "dark" || mode === "light") document.documentElement.setAttribute("data-theme", mode);
        else document.documentElement.removeAttribute("data-theme");
        localStorage.setItem("harpq_theme", mode);
      }}
      applyTheme(savedTheme);
      themeSelect.addEventListener("change", () => applyTheme(themeSelect.value));

      const motionBtn = $("motion-toggle");
      motionBtn.addEventListener("click", () => {{
        state.motionPaused = !state.motionPaused;
        if (state.motionPaused) {{
          document.documentElement.setAttribute("data-motion", "paused");
          motionBtn.textContent = "Resume Motion";
          state.pulses = [];
          $("sim-pulse-group").replaceChildren();
        }} else {{
          document.documentElement.removeAttribute("data-motion");
          motionBtn.textContent = "Pause Motion";
        }}
      }});

      $("fullscreen-btn").addEventListener("click", () => {{
        const panel = $("sim-panel");
        if (!document.fullscreenElement) {{
          panel.requestFullscreen?.().catch(() => {{}});
        }} else {{
          document.exitFullscreen?.().catch(() => {{}});
        }}
      }});
      document.addEventListener("fullscreenchange", () => {{
        $("fullscreen-btn").textContent = document.fullscreenElement ? "Exit Fullscreen" : "Fullscreen";
        setTimeout(rebuildWires, 60);
      }});

      $("reset-heat-btn").addEventListener("click", () => {{
        state.expertHits.fill(0);
        state.expertLastGpu.fill(-1);
        state.activeExperts.clear();
        state.inExperts.clear();
        state.outExperts.clear();
        state.denseLayerHits.fill(0);
        state.denseFiringLayers.clear();
        state.denseWaveCursor = 0;
        if (state.archMode === "dense") {{
          renderDenseLayerMatrix();
          renderDenseModuleTray(null);
        }} else {{
          renderExpertMatrix();
          renderExpertTray([], [], [], []);
        }}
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

      function setSseStatus(kind, label) {{
        $("sse-dot").className = "dot " + (kind === "live" ? "dot-live" : kind === "err" ? "dot-err" : "dot-warn");
        $("sse-label").textContent = label;
      }}

      // ---------- Dynamic Cubic Bezier Synapses (TensorFlow Playground Style) ----------
      function getAnchor(nodeId, side) {{
        const wrap = $("sim-canvas-wrap");
        const node = $(nodeId);
        if (!wrap || !node) return null;
        const wr = wrap.getBoundingClientRect();
        const nr = node.getBoundingClientRect();
        if (nr.width === 0 || nr.height === 0) return null;
        const x = (side === "right" ? nr.right : nr.left) - wr.left + wrap.scrollLeft;
        const y = nr.top + nr.height * 0.5 - wr.top + wrap.scrollTop;
        return {{ x, y }};
      }}

      function bezierD(a, b) {{
        const dx = Math.max(26, Math.abs(b.x - a.x) * 0.48);
        return `M ${{a.x.toFixed(1)}} ${{a.y.toFixed(1)}} C ${{(a.x + dx).toFixed(1)}} ${{a.y.toFixed(1)}}, ${{(b.x - dx).toFixed(1)}} ${{b.y.toFixed(1)}}, ${{b.x.toFixed(1)}} ${{b.y.toFixed(1)}}`;
      }}

      function rebuildWires() {{
        const wg = $("sim-wire-group");
        if (!wg) return;
        const pairs = [
          ["w-cart-ring", "mod-cartridge", "mod-ring"],
          ["w-embd-ring", "mod-embd", "mod-ring"],
          ["w-ple-dedup", "mod-ple", "mod-dedup"],
          ["w-ssd-pcie", "mod-ssd-pool", "mod-pcie"],
          ["w-ring-pcie", "mod-ring", "mod-pcie"],
          ["w-dedup-pcie", "mod-dedup", "mod-pcie"],
          ["w-ring-gdn", "mod-ring", "mod-gdn"],
          ["w-dedup-qsa", "mod-dedup", "mod-qsa"],
          ["w-pcie-kv", "mod-pcie", "mod-kv"],
          ["w-pcie-hc", "mod-pcie", "mod-hc"],
          ["w-gdn-moe", "mod-gdn", "mod-moe"],
          ["w-qsa-moe", "mod-qsa", "mod-moe"],
          ["w-kv-moe", "mod-kv", "mod-moe"],
          ["w-hc-moe", "mod-hc", "mod-moe"],
          ["w-moe-dflash", "mod-moe", "mod-dflash"],
        ];
        const slots = Array.from(state.gpuSlots.values()).sort((a, b) => Number(a.gpu_id) - Number(b.gpu_id));
        for (const s of slots) {{
          pairs.push([`w-moe-gpu-${{s.gpu_id}}`, "mod-moe", `mod-gpu-${{s.gpu_id}}`]);
        }}

        const frag = document.createDocumentFragment();
        state.wireEls.clear();
        for (const [wid, srcId, dstId] of pairs) {{
          const a = getAnchor(srcId, "right");
          const b = getAnchor(dstId, "left");
          if (!a || !b) continue;
          const p = svgEl("path", {{ id: wid, class: "sim-wire", d: bezierD(a, b) }});
          state.wireEls.set(wid, p);
          frag.appendChild(p);
        }}
        wg.replaceChildren(frag);
      }}

      const WIRE_COLORS = {{
        cyan: "var(--accent-cyan)",
        emerald: "var(--accent-emerald)",
        amber: "var(--accent-amber)",
        violet: "var(--accent-violet)",
        rose: "var(--accent-rose)",
      }};

      function fireWire(wid, colorName, withPulse = true) {{
        const path = state.wireEls.get(wid);
        if (!path) return;
        path.setAttribute("class", `sim-wire active-${{colorName}} flowing`);
        const prev = state.wireTimers.get(wid);
        if (prev) clearTimeout(prev);
        state.wireTimers.set(wid, setTimeout(() => {{
          path.setAttribute("class", "sim-wire");
        }}, 1100));

        if (withPulse && !reducedMotion() && state.pulses.length < 36) {{
          const len = path.getTotalLength();
          if (len > 4) {{
            const dot = svgEl("circle", {{
              r: "4.2",
              fill: WIRE_COLORS[colorName] || "var(--accent-cyan)",
              opacity: "0.96",
            }});
            $("sim-pulse-group").appendChild(dot);
            state.pulses.push({{ path, len, dot, t0: performance.now(), dur: 520 + Math.random() * 140 }});
            if (!state.pulseRaf) state.pulseRaf = requestAnimationFrame(stepPulses);
          }}
        }}
      }}

      function stepPulses(now) {{
        const alive = [];
        for (const p of state.pulses) {{
          const u = (now - p.t0) / p.dur;
          if (u >= 1) {{
            p.dot.remove();
            continue;
          }}
          const eased = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
          const pt = p.path.getPointAtLength(eased * p.len);
          p.dot.setAttribute("cx", pt.x.toFixed(1));
          p.dot.setAttribute("cy", pt.y.toFixed(1));
          p.dot.setAttribute("opacity", String(u > 0.85 ? (1 - u) / 0.15 : 0.96));
          alive.push(p);
        }}
        state.pulses = alive;
        if (alive.length > 0 && !reducedMotion()) {{
          state.pulseRaf = requestAnimationFrame(stepPulses);
        }} else {{
          state.pulseRaf = 0;
        }}
      }}

      function flashModule(modId, colorName, holdMs = 1050) {{
        const node = $(modId);
        if (!node) return;
        node.classList.remove("standby", "hot-cyan", "hot-emerald", "hot-amber", "hot-violet", "hot-rose");
        node.classList.add("hot-" + colorName);
        const prev = state.modTimers.get(modId);
        if (prev) clearTimeout(prev);
        state.modTimers.set(modId, setTimeout(() => {{
          node.classList.remove("hot-cyan", "hot-emerald", "hot-amber", "hot-violet", "hot-rose");
          if (modId !== "mod-cartridge" && modId !== "mod-moe") node.classList.add("standby");
        }}, holdMs));
      }}

      // ---------- 256-Expert Matrix & 8-Slot Tak-Cikar Tray Rendering ----------
      function renderExpertMatrix() {{
        let maxHit = 1;
        let visited = 0;
        for (let i = 0; i < 256; i++) {{
          const h = state.expertHits[i];
          if (h > 0) visited++;
          if (h > maxHit) maxHit = h;
        }}
        $("sim-moe-unique").textContent = `${{visited}} / 256 visited`;

        for (let i = 0; i < 256; i++) {{
          const cell = expertCells[i];
          const hits = state.expertHits[i];
          let cls = "exp-cell";
          if (state.inExperts.has(i)) cls += " plugged-in";
          else if (state.activeExperts.has(i)) cls += " active";
          else if (state.outExperts.has(i)) cls += " ejected";
          else if (hits > 0) {{
            const ratio = hits / maxHit;
            cls += ratio > 0.7 ? " heat-4" : ratio > 0.4 ? " heat-3" : ratio > 0.18 ? " heat-2" : " heat-1";
          }}
          if (cell.className !== cls) cell.className = cls;
          const lg = state.expertLastGpu[i];
          cell.title = `Expert E${{i}} \u00b7 ${{hits}} activation${{hits === 1 ? "" : "s"}}${{lg >= 0 ? " \u00b7 last GPU " + lg : ""}}`;
        }}
      }}

      function renderExpertTray(experts, inList, keptList, outList) {{
        const tray = $("expert-tray");
        const inSet = new Set(inList || []);
        const keptSet = new Set(keptList || []);
        const frag = document.createDocumentFragment();
        for (let s = 0; s < 8; s++) {{
          const eid = experts && experts[s] !== undefined ? experts[s] : null;
          const isIn = eid !== null && inSet.has(eid);
          const isKept = eid !== null && keptSet.has(eid);
          const cls = "tray-slot" + (isIn ? " slot-in" : isKept ? " slot-kept" : "");
          const tag = eid === null ? "EMPTY" : (isIn ? "IN \u2191" : isKept ? "HOT \u25cf" : "ACTIVE");
          const tagColor = isIn ? "color:var(--accent-emerald)" : isKept ? "color:var(--accent-amber)" : "color:var(--ink-dim)";
          frag.appendChild(el("div", {{ className: cls }}, [
            el("div", {{ className: "tray-slot-num" }}, [
              el("span", {{ text: `S${{s + 1}}` }}),
              el("span", {{ style: tagColor, text: tag }}),
            ]),
            el("div", {{ className: "tray-slot-id", text: eid !== null ? `E${{eid}}` : "\u2014" }}),
          ]));
        }}
        tray.replaceChildren(frag);

        const ej = $("ejected-strip");
        if (outList && outList.length) {{
          const ef = document.createDocumentFragment();
          ef.appendChild(el("span", {{ style: "color:var(--accent-rose);font-weight:700", text: "EJECTED \u2193:" }}));
          for (const oid of outList) {{
            ef.appendChild(el("span", {{ className: "badge badge-rose", text: `E${{oid}}` }}));
          }}
          ej.replaceChildren(ef);
        }} else {{
          ej.replaceChildren(el("span", {{ style: "color:var(--ink-dim)", text: "Ejected (Cikarilan): none on last pass" }}));
        }}
      }}

      function setLedStrip(stripId, count, colorClass, altCount = 0, altClass = "") {{
        const strip = $(stripId);
        if (!strip) return;
        const segs = strip.children;
        for (let i = 0; i < segs.length; i++) {{
          if (i < count) segs[i].className = "led-seg " + colorClass;
          else if (altClass && i < count + altCount) segs[i].className = "led-seg " + altClass;
          else segs[i].className = "led-seg";
        }}
      }}

      // ---------- Mini Spinning Optical Disc SVG for Column 5 GPU Blades ----------
      function buildMiniPlatterSvg(slot) {{
        const svg = svgEl("svg", {{ viewBox: "0 0 54 54", class: "mini-platter-svg", "aria-hidden": "true" }});
        const cx = 27, cy = 27;
        svg.appendChild(svgEl("circle", {{ cx, cy, r: 25, fill: "var(--panel-well)", stroke: "var(--border-strong)", "stroke-width": "1.2" }}));
        svg.appendChild(svgEl("circle", {{ cx, cy, r: 20, fill: "none", stroke: "var(--disc-track-bg)", "stroke-width": "4.5" }}));
        const rotor = svgEl("g", {{ class: "platter-rotor" }});
        rotor.appendChild(svgEl("circle", {{ cx, cy, r: 13.5, fill: "none", stroke: "var(--accent-emerald)", "stroke-width": "3", "stroke-dasharray": "9 4 5 3" }}));
        rotor.appendChild(svgEl("circle", {{ cx, cy, r: 9.5, fill: "none", stroke: "var(--accent-cyan)", "stroke-width": "1.6", "stroke-dasharray": "4 5" }}));
        svg.appendChild(rotor);
        const experts = Array.isArray(slot.experts) ? slot.experts : [];
        for (const eid of experts) {{
          const rad = (((Number(eid) % 256) / 256) * 360 - 90) * Math.PI / 180;
          svg.appendChild(svgEl("circle", {{
            cx: (cx + 20 * Math.cos(rad)).toFixed(1),
            cy: (cy + 20 * Math.sin(rad)).toFixed(1),
            r: "2.3",
            fill: "var(--accent-amber)",
          }}));
        }}
        svg.appendChild(svgEl("circle", {{ cx, cy, r: 6.5, fill: "var(--disc-hub)", stroke: "var(--border-strong)", "stroke-width": "1" }}));
        return svg;
      }}

      // ---------- Render GPU Blades & Focus Bar ----------
      function renderGpuFocusBar() {{
        const bar = $("gpu-focus-bar");
        const slots = Array.from(state.gpuSlots.values()).sort((a, b) => Number(a.gpu_id) - Number(b.gpu_id));
        const frag = document.createDocumentFragment();
        frag.appendChild(el("button", {{
          type: "button",
          className: "btn btn-sm" + (state.focusGpu === "all" ? " active-btn" : ""),
          text: `All ${{slots.length}} GPUs`,
          onclick: () => {{ state.focusGpu = "all"; renderGpuFocusBar(); renderGpuBlades(); }},
        }}));
        for (const s of slots) {{
          const key = String(s.gpu_id);
          frag.appendChild(el("button", {{
            type: "button",
            className: "btn btn-sm mono" + (state.focusGpu === key ? " active-btn" : ""),
            text: `GPU ${{s.gpu_id}}`,
            onclick: () => {{ state.focusGpu = state.focusGpu === key ? "all" : key; renderGpuFocusBar(); renderGpuBlades(); }},
          }}));
        }}
        bar.replaceChildren(frag);
      }}

      function renderGpuBlades() {{
        const list = $("gpu-blade-list");
        const slots = Array.from(state.gpuSlots.values()).sort((a, b) => Number(a.gpu_id) - Number(b.gpu_id));
        const activeCnt = slots.filter((s) => s.state === "prefill" || s.state === "decoding").length;
        $("sim-gpu-active-hdr").textContent = `${{activeCnt}} / ${{slots.length}} ACTIVE`;
        if (!slots.length) {{
          list.replaceChildren(el("div", {{ className: "empty-msg", text: "No GPUs online." }}));
          return;
        }}
        const frag = document.createDocumentFragment();
        for (const s of slots) {{
          const st = String(s.state || "idle");
          const isHot = st === "prefill" || st === "decoding";
          const hotCls = st === "prefill" ? " hot-cyan" : st === "decoding" ? " hot-amber" : st === "ejected" ? " ejected-cartridge" : " standby";
          const focused = state.focusGpu === String(s.gpu_id);
          const bCls = st === "prefill" ? "badge-cyan" : st === "decoding" ? "badge-amber" : st === "ejected" ? "badge-rose" : "badge-muted";
          const tpsTxt = Number(s.live_tok_s || 0) > 0 ? `${{Number(s.live_tok_s).toFixed(1)}} t/s` : st.toUpperCase();
          const subTxt = isHot
            ? `${{s.client_ip || "local"}} \u00b7 pos ${{fmtNum(s.pos || 0)}} \u00b7 ${{s.drafter || "base"}}`
            : (Number(s.pos || 0) > 0 ? `last pos ${{fmtNum(s.pos)}} \u00b7 KV ${{Number(s.kv_mb || 0).toFixed(0)}} MB` : "ready in VRAM");

          const blade = el("article", {{
            id: `mod-gpu-${{s.gpu_id}}`,
            className: `mod-node gpu-blade state-${{st}}${{hotCls}}${{focused ? " focused" : ""}}`,
            onclick: () => {{
              const k = String(s.gpu_id);
              state.focusGpu = state.focusGpu === k ? "all" : k;
              renderGpuFocusBar();
              renderGpuBlades();
            }},
          }}, [
            el("span", {{ className: "port-in" }}),
            buildMiniPlatterSvg(s),
            el("div", {{ className: "gpu-blade-info mono" }}, [
              el("div", {{ className: "gpu-blade-top" }}, [
                el("strong", {{ text: `GPU ${{s.gpu_id}}` }}),
                el("span", {{ className: `badge ${{bCls}}`, text: tpsTxt }}),
              ]),
              el("div", {{ className: "gpu-blade-sub", text: subTxt, title: subTxt }}),
            ]),
          ]);
          frag.appendChild(blade);
        }}
        list.replaceChildren(frag);
        requestAnimationFrame(rebuildWires);
      }}

      function isLayerLocalSwa(l, prof) {{
        if (!prof || !prof.sliding_window || !prof.global_layer_period) return false;
        return (l % Number(prof.global_layer_period)) !== Number(prof.global_layer_offset || 0);
      }}

      function buildDenseLayerMatrix(prof) {{
        const mat = $("expert-matrix");
        const nLayers = Math.max(1, Number((prof && prof.n_layers) || 52));
        const resLayers = Number((prof && prof.resident_layers) || nLayers);
        const period = Number((prof && prof.global_layer_period) || 0);
        const cols = (period > 0 && period <= 8) ? period : (nLayers >= 32 ? 8 : 4);
        mat.classList.add("dense-grid");
        mat.style.setProperty("--dense-cols", String(cols));
        state.denseLayerCells = [];
        if (state.denseLayerHits.length < nLayers) state.denseLayerHits = new Uint32Array(nLayers);
        const frag = document.createDocumentFragment();
        for (let l = 0; l < nLayers; l++) {{
          const isLocal = isLayerLocalSwa(l, prof);
          const isStream = l >= resLayers;
          const baseCls = "exp-cell layer-cell " + (isLocal ? "layer-swa" : "layer-global") + (isStream ? " layer-stream" : "");
          const lbl = period > 0 ? (isLocal ? `L${{l}}` : `L${{l}}\u2605`) : `L${{l}}`;
          const kindTxt = period > 0 ? (isLocal ? `Local SWA-${{prof.sliding_window}} + RoPE` : "Global Full + NoPE") : "Dense Transformer Layer";
          const resTxt = isStream ? "NVMe O_DIRECT Streamed" : `VRAM Resident (p${{(prof && prof.prefix) || 2}})`;
          const cell = el("div", {{
            className: baseCls,
            text: lbl,
            title: `Layer L${{l}} \u00b7 ${{kindTxt}} \u00b7 ${{resTxt}} \u00b7 0 passes`,
          }});
          state.denseLayerCells.push(cell);
          frag.appendChild(cell);
        }}
        mat.replaceChildren(frag);
      }}

      function renderDenseLayerMatrix() {{
        const prof = state.denseProfile || {{}};
        const nLayers = state.denseLayerCells.length;
        const resLayers = Number(prof.resident_layers || nLayers);
        const period = Number(prof.global_layer_period || 0);
        let maxPass = 0;
        for (let l = 0; l < nLayers; l++) {{
          if (state.denseLayerHits[l] > maxPass) maxPass = state.denseLayerHits[l];
        }}
        $("sim-moe-unique").textContent = `${{resLayers}}/${{nLayers}} VRAM \u00b7 ${{fmtNum(maxPass)}} passes`;
        for (let l = 0; l < nLayers; l++) {{
          const cell = state.denseLayerCells[l];
          const isLocal = isLayerLocalSwa(l, prof);
          const isStream = l >= resLayers;
          const firing = state.denseFiringLayers.has(l);
          let cls = "exp-cell layer-cell ";
          if (firing) {{
            cls += isStream ? "layer-firing-stream" : (isLocal ? "layer-firing-swa" : "layer-firing-global");
          }} else {{
            cls += (isLocal ? "layer-swa" : "layer-global") + (isStream ? " layer-stream" : "");
          }}
          if (cell.className !== cls) cell.className = cls;
          const passes = state.denseLayerHits[l];
          const kindTxt = period > 0 ? (isLocal ? `Local SWA-${{prof.sliding_window}} + RoPE` : "Global Full + NoPE") : "Dense Transformer Layer";
          const resTxt = isStream ? "NVMe O_DIRECT Streamed" : `VRAM Resident (p${{prof.prefix || 2}})`;
          cell.title = `Layer L${{l}} \u00b7 ${{kindTxt}} \u00b7 ${{resTxt}} \u00b7 ${{passes}} pass${{passes === 1 ? "" : "es"}}`;
        }}
      }}

      function renderDenseModuleTray(op) {{
        const tray = $("expert-tray");
        const prof = state.denseProfile || {{}};
        const nL = Number((op && op.n_layers) || prof.n_layers || 52);
        const resL = Number((op && op.resident_layers) || prof.resident_layers || nL);
        const strL = Math.max(0, nL - resL);
        const nLoc = Number((op && op.n_local_layers) || prof.n_local_layers || 0);
        const nGlob = Number((op && op.n_global_layers) || prof.n_global_layers || 0);
        const sw = Number((op && op.sliding_window) || prof.sliding_window || 0);
        const hasGate = Boolean(prof.has_attn_gate || ((op && op.arch_flags) & 2));
        const softcap = Number(prof.final_logit_softcapping || 0);
        const live = Boolean(op);
        const embKb = op ? Number(op.emb_delta_kb || 0) : 0;
        const ssdKb = op ? Number(op.ssd_delta_kb || 0) : 0;
        const stepParity = (state.denseWaveCursor & 1) === 0;

        const slots = [
          {{
            num: "S1",
            id: "EMBD",
            tag: live ? (embKb > 0 ? `+${{embKb.toFixed(0)}}K \u2191` : "READ \u2191") : "NVMe",
            cls: live ? "slot-cyan" : "",
            color: live ? "color:var(--accent-cyan)" : "color:var(--ink-dim)",
          }},
          {{
            num: "S2",
            id: "s0 2-bit",
            tag: strL > 0 && live ? "STREAM \u2191" : (live ? "HOT \u25cf" : "MOUNT"),
            cls: strL > 0 && live ? "slot-in" : (live ? "slot-kept" : ""),
            color: strL > 0 && live ? "color:var(--accent-emerald)" : (live ? "color:var(--accent-amber)" : "color:var(--ink-dim)"),
          }},
          {{
            num: "S3",
            id: "s1 +2-bit",
            tag: strL > 0 && live ? "SWAP \u2191" : (live ? "p2 4b" : "MOUNT"),
            cls: strL > 0 && live ? "slot-in" : (live ? "slot-kept" : ""),
            color: strL > 0 && live ? "color:var(--accent-emerald)" : (live ? "color:var(--accent-amber)" : "color:var(--ink-dim)"),
          }},
          {{
            num: "S4",
            id: nLoc > 0 ? `SWA ${{nLoc}}L` : `GQA ${{nL}}L`,
            tag: live ? (sw > 0 ? `R${{op.swa_ring_pos || 0}}` : "HOT \u25cf") : "READY",
            cls: live ? (stepParity ? "slot-cyan" : "slot-kept") : "",
            color: live ? "color:var(--accent-cyan)" : "color:var(--ink-dim)",
          }},
          {{
            num: "S5",
            id: nGlob > 0 ? `NoPE ${{nGlob}}L` : "RoPE",
            tag: live ? `${{Number(op.kv_global_mb || op.kv_mb || 0).toFixed(1)}}M` : "READY",
            cls: live ? "slot-violet" : "",
            color: live ? "color:var(--accent-violet)" : "color:var(--ink-dim)",
          }},
          {{
            num: "S6",
            id: hasGate ? "GATE+QK" : "RHT-128",
            tag: live ? (stepParity ? "IN \u2191" : "HOT \u25cf") : "READY",
            cls: live ? (stepParity ? "slot-in" : "slot-kept") : "",
            color: live ? "color:var(--accent-emerald)" : "color:var(--ink-dim)",
          }},
          {{
            num: "S7",
            id: hasGate ? "POST-NRM" : "SwiGLU",
            tag: live ? "HOT \u25cf" : "READY",
            cls: live ? "slot-kept" : "",
            color: live ? "color:var(--accent-amber)" : "color:var(--ink-dim)",
          }},
          {{
            num: "S8",
            id: softcap > 0 ? `CAP ${{softcap.toFixed(0)}}` : "LM_HEAD",
            tag: live ? (!stepParity ? "LOGIT \u2191" : "HOT \u25cf") : "READY",
            cls: live ? (!stepParity ? "slot-in" : "slot-violet") : "",
            color: live ? "color:var(--accent-emerald)" : "color:var(--ink-dim)",
          }},
        ];

        const frag = document.createDocumentFragment();
        for (const sl of slots) {{
          frag.appendChild(el("div", {{ className: "tray-slot " + sl.cls }}, [
            el("div", {{ className: "tray-slot-num" }}, [
              el("span", {{ text: sl.num }}),
              el("span", {{ style: sl.color, text: sl.tag }}),
            ]),
            el("div", {{ className: "tray-slot-id", text: sl.id }}),
          ]));
        }}
        tray.replaceChildren(frag);

        const ej = $("ejected-strip");
        if (op) {{
          const ef = document.createDocumentFragment();
          ef.appendChild(el("span", {{ style: "color:var(--accent-cyan);font-weight:700", text: "LIVE BUS:" }}));
          ef.appendChild(el("span", {{ className: "badge badge-cyan", text: `EMBD ${{op.embd_sector_hex || "\u2014"}}` }}));
          ef.appendChild(el("span", {{ className: "badge badge-emerald", text: `${{op.crc_ok || 0}} CRC32C` }}));
          if (strL > 0 || ssdKb > 0) {{
            ef.appendChild(el("span", {{ className: "badge badge-rose", text: `STREAM ${{strL}}L (+${{ssdKb.toFixed(0)}}KB)` }}));
          }} else {{
            ef.appendChild(el("span", {{ className: "badge badge-violet", text: `${{resL}}/${{nL}}L p${{op.prefix || 2}} RESIDENT` }}));
          }}
          ej.replaceChildren(ef);
        }} else {{
          ej.replaceChildren(el("span", {{ style: "color:var(--ink-dim)", text: `Dense Cartridge: ${{resL}}/${{nL}}L mounted in VRAM \u00b7 token_embd_f16.bin NVMe O_DIRECT standby` }}));
        }}
      }}

      function syncArchitectureMode(h) {{
        const prof = (h && h.arch_profile) || null;
        const fmt = String((h && h.active_format) || (prof && prof.format) || "");
        const isDense = (prof && prof.kind === "dense") || fmt === "HQDN0001" || fmt === "HQDN0002";
        const nextMode = isDense ? "dense" : "moe";
        const nextKey = isDense
          ? `${{fmt}}:${{prof ? prof.n_layers : 0}}:${{prof ? prof.resident_layers : 0}}:${{prof ? prof.sliding_window : 0}}:${{prof ? prof.has_attn_gate : false}}`
          : "moe";

        if (isDense) {{
          state.archMode = "dense";
          state.denseProfile = prof || {{ n_layers: 52, resident_layers: 52, n_local_layers: 39, n_global_layers: 13, sliding_window: 2048, global_layer_period: 4, global_layer_offset: 3, has_attn_gate: true, final_logit_softcapping: 20, emb_row_align: 16384, prefix: 2, max_seq: 262144 }};
          const p = state.denseProfile;
          const nL = Number(p.n_layers || 52);
          const nLoc = Number(p.n_local_layers || 0);
          const nGlob = Number(p.n_global_layers || 0);
          const sw = Number(p.sliding_window || 0);
          const alignKb = Math.max(4, Math.round(Number(p.emb_row_align || 4096) / 1024));
          const maxK = Math.round(Number(p.max_seq || 262144) / 1024);

          $("brand-sub").textContent = `Real-Time Modular Signal Graph \u00b7 ${{nL}}L Dense Tak-Cikar Pipeline \u00b7 Client IP Audit Console`;
          $("sim-subtitle").textContent = `Watch live NVMe O_DIRECT token embeddings (${{alignKb}} KiB/tok), s0+s1 bit-planes, ${{nLoc > 0 ? `${{nLoc}} SWA-${{sw}} + ${{nGlob}} Global NoPE` : `${{nL}}L`}} layers, and Hybrid KV flow into active RTX 4090 GPUs`;
          $("sim-embd-sub").textContent = `${{alignKb}} KiB O_DIRECT demand-read`;
          $("sim-ple-sub").textContent = "2-bit Base Bit-Plane (s0)";
          $("sim-ple-readout-lbl").textContent = "Mode";
          $("sim-ssd-title").textContent = "Refine-1 Plane (s1)";
          $("sim-ssd-sub").textContent = `p${{p.prefix || 2}} (${{p.resident_layers || nL}}/${{nL}}L VRAM)`;
          $("sim-ring-title").textContent = "Pinned Host Ring";
          $("sim-dedup-title").textContent = "RHT-128 & Normed Emb";
          $("sim-dedup-badge").textContent = "FWHT-128";
          $("sim-dedup-meta-lbl").textContent = "NVMe Embd Rows";
          $("sim-dedup-readout-lbl").textContent = "Embd / Bit-Plane";
          $("sim-col3-head").textContent = "3. Hybrid Attn & KV";
          $("sim-gdn-title").textContent = nLoc > 0 ? `Local SWA-${{sw}} (${{nLoc}}L)` : `Dense Attn (${{nL}}L)`;
          $("sim-gdn-meta").textContent = nLoc > 0 ? "Sliding Ring + RoPE" : "Grouped-Query Attn";
          $("sim-gdn-pos-lbl").textContent = nLoc > 0 ? "Pos / SWA Ring" : "Context Pos";
          $("sim-qsa-title").textContent = nGlob > 0 ? `Global NoPE (${{nGlob}}L)` : "Full Context RoPE";
          $("sim-qsa-badge").textContent = nGlob > 0 ? "NOPE FULL" : "FLASH-GQA";
          $("sim-qsa-meta").textContent = nGlob > 0 ? "3:1 Interleaved Global" : "Split-K Decode";
          $("sim-qsa-max").textContent = `${{maxK}}k ctx`;
          $("sim-kv-title").textContent = nLoc > 0 ? "Hybrid SWA+NoPE KV" : "Dense FP16 KV";
          $("sim-kv-meta").textContent = nLoc > 0 ? `${{nLoc}} Ring + ${{nGlob}} Full` : `${{nL}}L KV Cache`;
          $("sim-hc-title").textContent = p.has_attn_gate ? "Gated Attn + QK-Norm" : "RHT-128 SwiGLU MLP";
          $("sim-hc-badge").textContent = p.has_attn_gate ? "SIGMOID \u00d73.87" : "INT8 MMA";
          $("sim-hc-meta").textContent = p.final_logit_softcapping > 0 ? `Post-Norm + Cap ${{p.final_logit_softcapping}}` : "Centered RMSNorm";
          $("sim-col4-head").textContent = `4. ${{nL}}L Dense Pipeline \u00b7 Tak-Cikar`;
          $("sim-moe-title").textContent = nLoc > 0
            ? `Live ${{nL}}-Layer SWA/NoPE Matrix (L0\u2013L${{nL - 1}})`
            : `Live ${{nL}}-Layer Bit-Plane Matrix (L0\u2013L${{nL - 1}})`;
          $("sim-moe-meta").textContent = `s0 2-bit + s1 +2-bit (p${{p.prefix || 2}}) \u00b7 ${{nLoc > 0 ? "Cyan=SWA \u00b7 Violet=NoPE\u2605" : "4096 B CRC32C"}}`;
          $("sim-tray-label").textContent = "Active 8-Slot Hardware Module Bay (Takili Moduller)";
          $("sim-tray-legend").innerHTML = '<span style="color:var(--accent-cyan)">&bull; NVMe READ</span> &nbsp; <span style="color:var(--accent-emerald)">&bull; ACTIVE (IN)</span> &nbsp; <span style="color:var(--accent-violet)">&bull; GLOBAL</span>';
          $("kpi-nvme-label").textContent = "NVMe O_DIRECT";

          if (state.denseKey !== nextKey) {{
            state.denseKey = nextKey;
            state.denseLayerHits.fill(0);
            state.denseFiringLayers.clear();
            state.denseWaveCursor = 0;
            buildDenseLayerMatrix(p);
            renderDenseLayerMatrix();
            renderDenseModuleTray(null);
            requestAnimationFrame(rebuildWires);
          }}
        }} else {{
          const switched = state.archMode !== "moe";
          state.archMode = "moe";
          state.denseKey = "";
          $("brand-sub").textContent = "Real-Time Modular Signal Graph \u00b7 256-Expert Tak-Cikar Matrix \u00b7 Client IP Audit Console";
          $("sim-subtitle").textContent = "Watch live data packets flow from NVMe sectors through Host Ring, Trunk, KV VMM, and 256-Expert Tak-Cikar slots into active RTX 4090 GPUs";
          $("sim-embd-sub").textContent = "4096 B page-aligned";
          $("sim-ple-sub").textContent = "PLE 16-Head Table";
          $("sim-ple-readout-lbl").textContent = "Burst";
          $("sim-ssd-title").textContent = "Bit-Plane SSD Pool";
          $("sim-ssd-sub").textContent = "s0 / s1 / s2 / s3";
          $("sim-ring-title").textContent = "32 MB Pinned Ring";
          $("sim-dedup-title").textContent = "PLE Dedup & Cache";
          $("sim-dedup-badge").textContent = "L1 HIT";
          $("sim-dedup-meta-lbl").textContent = "Rows Read";
          $("sim-dedup-readout-lbl").textContent = "Cache / Dedup";
          $("sim-col3-head").textContent = "3. Trunk 6-bit & KV";
          $("sim-gdn-title").textContent = "GDN Linear Attn (30L)";
          $("sim-gdn-meta").textContent = "6-bit s0+s1+s2";
          $("sim-gdn-pos-lbl").textContent = "Context Pos";
          $("sim-qsa-title").textContent = "QSA Full Attn (10L)";
          $("sim-qsa-badge").textContent = "FLASH-2";
          $("sim-qsa-meta").textContent = "Sparse Top-K Index";
          $("sim-qsa-max").textContent = "524k ctx";
          $("sim-kv-title").textContent = "Elastic KV VMM";
          $("sim-kv-meta").textContent = "rht2 2-bit Slabs";
          $("sim-hc-title").textContent = "HC / Shared + Router";
          $("sim-hc-badge").textContent = "TOP-8 GATE";
          $("sim-hc-meta").textContent = "Q8_128 Shared";
          $("sim-col4-head").textContent = "4. 256 MoE Experts \u00b7 Tak-Cikar";
          $("sim-moe-title").textContent = "Live 16\u00d716 Expert Activation Matrix (E0\u2013E255)";
          $("sim-moe-meta").textContent = "s0 2-bit + s1 +2-bit (4-bit p2)";
          $("sim-tray-label").textContent = "Active 8-Slot Expert Bay (Takili Moduller)";
          $("sim-tray-legend").innerHTML = '<span style="color:var(--accent-emerald)">&bull; TAKILDI (IN)</span> &nbsp; <span style="color:var(--accent-amber)">&bull; SABIT (HOT)</span>';
          $("kpi-nvme-label").textContent = "NVMe PLE Read";

          if (switched) {{
            const mat = $("expert-matrix");
            mat.classList.remove("dense-grid");
            mat.style.removeProperty("--dense-cols");
            expertCells.length = 0;
            initStaticGrids();
            renderExpertMatrix();
            requestAnimationFrame(rebuildWires);
          }}
        }}
      }}

      // ---------- Apply Live Engine Trace Event to the 5-Column Simulator ----------
      function applyDiscOpToSimulator(op) {{
        if (!op) return;
        if (state.focusGpu !== "all" && String(op.gpu_id) !== state.focusGpu) return;

        state.busOpCounter += 1;
        const now = Date.now();
        state.recentOpTimes.push(now);
        while (state.recentOpTimes.length && now - state.recentOpTimes[0] > 5000) state.recentOpTimes.shift();
        const opsSec = (state.recentOpTimes.length / 5.0).toFixed(1);
        $("sim-ops-tag").textContent = `${{state.busOpCounter}} LIVE OPS \u00b7 ${{opsSec}}/s`;
        $("sim-pcie-rate").textContent = `${{state.busOpCounter}} ops (${{opsSec}}/s)`;

        const phase = String(op.phase || "decode").toUpperCase();
        const pb = $("sim-phase-badge");
        pb.textContent = `GPU ${{op.gpu_id}} \u00b7 ${{phase}}`;
        pb.className = "badge mono " + (phase === "PREFILL" ? "badge-cyan" : "badge-amber");

        const isDenseOp = state.archMode === "dense" || op.arch === "dense" || op.kind === "dense_step";

        // Column 1: Embd & PLE (or Dense s0/s1) NVMe Discs
        if (op.embd_sector_hex) {{
          $("sim-embd-tok").textContent = `tok #${{op.token_id}}`;
          $("sim-embd-hex").textContent = op.embd_sector_hex;
          flashModule("mod-embd", "cyan");
          setLedStrip("embd-leds", 1 + (Number(op.token_id || 0) % 8), "on-cyan");
          fireWire("w-embd-ring", "cyan", true);
        }}

        const pleKb = Number(op.ple_delta_kb || 0);
        const embKb = Number(op.emb_delta_kb || 0);
        const ssdKb = Number(op.ssd_delta_kb || 0);
        const evDelta = Number(op.evict_delta || 0);

        if (isDenseOp) {{
          if (state.stats && (embKb > 0 || ssdKb > 0)) {{
            state.stats.total_emb_odirect_mb = Number(state.stats.total_emb_odirect_mb || 0) + embKb / 1000.0;
            state.stats.total_nvme_odirect_mb = Number(state.stats.total_nvme_odirect_mb || 0) + (embKb + ssdKb) / 1000.0;
            renderKpis();
          }}
          $("sim-ple-cum").textContent = `${{Number(op.emb_odirect_mb || 0).toFixed(2)}} MB`;
          $("sim-ple-delta").textContent = op.streamed_layers > 0 ? `STREAM ${{op.streamed_layers}}L` : `p${{op.prefix || 2}} VRAM`;
          flashModule("mod-ple", "emerald");
          setLedStrip("ple-leds", Math.max(2, Math.min(8, 2 + (state.busOpCounter % 7))), "on-emerald");
          fireWire("w-ple-dedup", "emerald", true);
        }} else if (pleKb > 0 || Number(op.ple_dedup_hits || 0) > 0) {{
          if (state.stats && pleKb > 0) {{
            state.stats.total_ple_odirect_mb = Number(state.stats.total_ple_odirect_mb || 0) + pleKb / 1000.0;
            renderKpis();
          }}
          $("sim-ple-delta").textContent = `+${{pleKb.toFixed(1)}} KB`;
          $("sim-ple-cum").textContent = `${{Number((state.stats && state.stats.total_ple_odirect_mb) || 0).toFixed(2)}} MB`;
          flashModule("mod-ple", "cyan");
          setLedStrip("ple-leds", Math.max(2, Math.min(8, Math.ceil(pleKb / 350))), "on-cyan");
          fireWire("w-ple-dedup", "cyan", true);
        }}

        if (ssdKb > 0 || evDelta > 0) {{
          $("sim-ssd-badge").textContent = "NVMe SWAP";
          $("sim-ssd-badge").className = "badge badge-rose";
          $("sim-ssd-delta").textContent = `+${{ssdKb.toFixed(1)}} KB \u00b7 ${{evDelta}} ev`;
          flashModule("mod-ssd-pool", "rose");
          fireWire("w-ssd-pcie", "rose", true);
        }} else {{
          $("sim-ssd-badge").textContent = isDenseOp ? `p${{op.prefix || 2}} RESIDENT` : "VRAM RESIDENT";
          $("sim-ssd-badge").className = "badge " + (isDenseOp ? "badge-emerald" : "badge-muted");
          $("sim-vram-hit").textContent = `${{Number(op.vram_hit_pct ?? 100).toFixed(0)}}% hit`;
          if (isDenseOp) {{
            $("sim-ssd-delta").textContent = `+${{embKb.toFixed(0)}} KB embd`;
            flashModule("mod-ssd-pool", "amber");
            fireWire("w-ssd-pcie", "amber", false);
          }}
        }}

        // Column 2: Host Ring, PLE Dedup (or RHT-128), PCIe DMA
        const ringKb = isDenseOp ? (embKb + ssdKb) : (pleKb + ssdKb + (op.embd_sector_hex ? 4.0 : 0.0));
        $("sim-ring-kb").textContent = `+${{ringKb.toFixed(1)}} KB`;
        $("sim-ring-bar").style.width = `${{Math.max(12, Math.min(100, (ringKb / (isDenseOp ? 512 : 2600)) * 100)).toFixed(0)}}%`;
        if (Number(op.crc_ok || 0) > 0) {{
          $("sim-crc-badge").textContent = `${{fmtNum(op.crc_ok)}} CRC`;
        }}
        flashModule("mod-ring", "cyan");
        fireWire("w-ring-pcie", "cyan", true);
        fireWire("w-ring-gdn", "emerald", false);

        if (isDenseOp) {{
          $("sim-ple-rows").textContent = fmtNum(op.emb_reads || op.pos || 0);
          $("sim-ple-hits").textContent = `${{Number(op.emb_odirect_mb || 0).toFixed(2)}} MB / p${{op.prefix || 2}}`;
          flashModule("mod-dedup", "cyan");
          fireWire("w-dedup-pcie", "cyan", true);
          fireWire("w-dedup-qsa", "violet", false);
        }} else {{
          $("sim-ple-rows").textContent = fmtNum(op.ple_rows || 0);
          $("sim-ple-hits").textContent = `${{fmtNum(op.ple_cache_hits || 0)}} / ${{fmtNum(op.ple_dedup_hits || 0)}}`;
          if (pleKb > 0 || Number(op.ple_rows || 0) > 0) {{
            flashModule("mod-dedup", "cyan");
            fireWire("w-dedup-pcie", "cyan", true);
            fireWire("w-dedup-qsa", "cyan", false);
          }}
        }}

        $("sim-pcie-lane").textContent = `GPU ${{op.gpu_id}}`;
        $("sim-pcie-lane").className = "badge badge-cyan";
        $("sim-pcie-ip").textContent = op.client_ip || "local";
        flashModule("mod-pcie", "cyan");

        // Column 3: Resident Trunk (GDN/QSA or SWA/NoPE, KV, HC/Gated Attn)
        $("sim-gdn-phase").textContent = phase.toLowerCase();
        if (isDenseOp && Number(op.sliding_window || 0) > 0) {{
          $("sim-gdn-pos").textContent = `${{fmtNum(op.pos || 0)}} \u00b7 R${{op.swa_ring_pos || 0}}`;
          flashModule("mod-gdn", "cyan");
          flashModule("mod-qsa", "violet");
          fireWire("w-gdn-moe", "cyan", true);
          fireWire("w-qsa-moe", "violet", true);
        }} else {{
          $("sim-gdn-pos").textContent = fmtNum(op.pos || 0);
          flashModule("mod-gdn", "emerald");
          flashModule("mod-qsa", "emerald");
          fireWire("w-gdn-moe", "emerald", true);
          fireWire("w-qsa-moe", "emerald", false);
        }}

        const kvMb = Number(op.kv_mb || 0);
        const kvSlabs = Number(op.kv_slabs || 0);
        if (isDenseOp && (Number(op.kv_swa_mb || 0) > 0 || Number(op.kv_global_mb || 0) > 0)) {{
          $("sim-kv-mb").textContent = `${{kvMb.toFixed(1)}} MB (S:${{Number(op.kv_swa_mb || 0).toFixed(1)}} G:${{Number(op.kv_global_mb || 0).toFixed(1)}})`;
        }} else {{
          $("sim-kv-mb").textContent = `${{kvMb.toFixed(1)}} MB`;
        }}
        $("sim-kv-slabs").textContent = `${{kvSlabs}} slab${{kvSlabs === 1 ? "" : "s"}}`;
        setLedStrip("kv-slab-leds", Math.max(kvSlabs > 0 ? 1 : 0, Math.min(8, kvSlabs)), "on-violet");
        const slotObj = state.gpuSlots.get(Number(op.gpu_id));
        const maxSeq = Math.max(1, Number((slotObj && slotObj.max_seq) || (state.denseProfile && state.denseProfile.max_seq) || 524288));
        $("sim-kv-bar").style.width = `${{Math.max(3, Math.min(100, (Number(op.pos || 0) / maxSeq) * 100)).toFixed(1)}}%`;
        flashModule("mod-kv", "violet");
        fireWire("w-pcie-kv", "violet", false);
        fireWire("w-kv-moe", "violet", true);

        $("sim-router-gpu").textContent = `GPU ${{op.gpu_id}}`;
        flashModule("mod-hc", "amber");
        fireWire("w-pcie-hc", "amber", false);
        fireWire("w-hc-moe", "amber", true);

        // Column 4: Live Architecture Matrix (MoE 256 Experts OR Dense N-Layer SWA/NoPE Pipeline)
        const exps = Array.isArray(op.experts) ? op.experts : [];
        if (isDenseOp) {{
          const nL = state.denseLayerCells.length || Number(op.n_layers || 52);
          const period = Number((state.denseProfile && state.denseProfile.global_layer_period) || 4);
          const groupSz = Math.max(1, Math.min(8, period || 4));
          const nGroups = Math.max(1, Math.ceil(nL / groupSz));
          const grp = state.denseWaveCursor % nGroups;
          state.denseWaveCursor += 1;
          state.denseFiringLayers.clear();
          const l0 = grp * groupSz;
          const l1 = Math.min(nL, l0 + groupSz);
          for (let l = 0; l < nL; l++) {{
            state.denseLayerHits[l] += 1;
          }}
          for (let l = l0; l < l1; l++) {{
            state.denseFiringLayers.add(l);
          }}
          if (Number(op.streamed_layers || 0) > 0) {{
            const resL = Number(op.resident_layers || 0);
            const strIdx = resL + (state.denseWaveCursor % Math.max(1, nL - resL));
            state.denseFiringLayers.add(strIdx);
          }}
          const tpsBadge = Number(op.live_tok_s || 0) > 0 ? `${{Number(op.live_tok_s).toFixed(1)}} t/s` : `L${{l0}}\u2013L${{l1 - 1}}`;
          $("sim-moe-diff").textContent = `${{phase}} \u00b7 ${{tpsBadge}}`;
          flashModule("mod-moe", phase === "PREFILL" ? "cyan" : "violet", 1200);
          renderDenseLayerMatrix();
          renderDenseModuleTray(op);
          fireWire(`w-moe-gpu-${{op.gpu_id}}`, phase === "PREFILL" ? "cyan" : "amber", true);
        }} else if (exps.length > 0) {{
          const inList = Array.isArray(op.experts_in) && op.experts_in.length ? op.experts_in : exps.filter((e) => !state.activeExperts.has(e));
          const keptList = Array.isArray(op.experts_kept) ? op.experts_kept : exps.filter((e) => state.activeExperts.has(e));
          const outList = Array.isArray(op.experts_out) ? op.experts_out : Array.from(state.activeExperts).filter((e) => !exps.includes(e));

          state.activeExperts = new Set(exps);
          state.inExperts = new Set(inList);
          state.outExperts = new Set(outList);
          for (const eid of exps) {{
            const idx = Number(eid) & 255;
            state.expertHits[idx] += 1;
            state.expertLastGpu[idx] = Number(op.gpu_id);
          }}
          $("sim-moe-diff").textContent = `+${{inList.length}} IN / -${{outList.length}} OUT`;
          flashModule("mod-moe", "amber", 1200);
          renderExpertMatrix();
          renderExpertTray(exps, inList, keptList, outList);
          fireWire(`w-moe-gpu-${{op.gpu_id}}`, "amber", true);
        }}

        // Column 5: Speculative Drafter Head (DFlash2 / N-gram Lookup / Base)
        const drName = String(op.drafter || "base");
        const nDr = Number(op.n_draft || 0);
        const nAc = Number(op.n_acc || 0);
        $("sim-draft-name").textContent =
          drName === "dflash2" ? "DFlash2 5L Drafter" :
          drName === "lookup" ? "N-gram Lookup Spec" :
          (isDenseOp ? "Dense p2 Greedy / Lookup" : drName.toUpperCase());
        if (nDr > 0) {{
          const pct = Math.round((nAc / nDr) * 100);
          $("sim-draft-badge").textContent = `${{pct}}% ACC`;
          $("sim-draft-badge").className = "badge mono " + (pct >= 50 ? "badge-emerald" : "badge-amber");
          $("sim-draft-rate").textContent = `${{nAc}}/${{nDr}} tokens`;
          setLedStrip("draft-leds", Math.min(8, nAc), "on-emerald", Math.min(8 - nAc, Math.max(0, nDr - nAc)), "on-rose");
          flashModule("mod-dflash", "emerald");
          fireWire("w-moe-dflash", "emerald", true);
        }} else {{
          $("sim-draft-badge").textContent = phase;
          $("sim-draft-badge").className = "badge badge-cyan mono";
          $("sim-draft-rate").textContent = Number(op.live_tok_s || 0) > 0 ? `${{Number(op.live_tok_s).toFixed(1)}} t/s` : drName;
          if (isDenseOp) {{
            setLedStrip("draft-leds", 1 + (state.busOpCounter % 8), phase === "PREFILL" ? "on-cyan" : "on-amber");
            flashModule("mod-dflash", phase === "PREFILL" ? "cyan" : "amber");
            fireWire("w-moe-dflash", "cyan", false);
          }}
        }}
      }}

      // ---------- Header, Cartridges & Static Compartment Sizes ----------
      function renderHeaderAndModules() {{
        const h = state.hierarchy;
        if (!h) return;
        syncArchitectureMode(h);
        const activeModel = h.active_model || "none";
        const activeFmt = h.active_format ? ` \u00b7 ${{h.active_format}}` : "";
        $("hdr-model").textContent = `Model: ${{activeModel}}${{activeFmt}}`;

        const vram = Number(h.gpu_vram_used_gb || 0).toFixed(2);
        const rss = Number(h.host_peak_rss_gb || 0).toFixed(2);
        $("hdr-vram").textContent = `VRAM ${{vram}} GB \u00b7 RAM ${{rss}} GB`;
        $("sim-host-rss").textContent = `${{rss}} GB total`;

        const sc = h.scheduler || {{}};
        $("hdr-sched").textContent = `In-Flight: ${{sc.in_flight || 0}}/${{sc.max_concurrent || 0}} \u00b7 Q: ${{sc.queued || 0}}`;

        // Populate Col 1 Cartridge & NVMe disc labels from real files on disk
        const models = (h.models && h.models.available) || [];
        const loadedMod = models.find((m) => m.loaded);
        $("cart-model-name").textContent = loadedMod ? loadedMod.id : activeModel;
        $("cart-format-tag").textContent = h.active_format || "\u2014";
        $("cart-disk-size").textContent = loadedMod ? `${{Number(loadedMod.disk_gb || 0).toFixed(2)}} GB` : "\u2014";
        const cartNode = $("mod-cartridge");
        if (loadedMod) {{
          cartNode.classList.remove("ejected-cartridge");
          $("cart-state-badge").textContent = "MOUNTED";
          $("cart-state-badge").className = "badge badge-emerald";
        }} else {{
          cartNode.classList.add("ejected-cartridge");
          $("cart-state-badge").textContent = "EJECTED";
          $("cart-state-badge").className = "badge badge-rose";
        }}

        const discs = h.nvme_discs || [];
        if (discs[0]) {{
          $("sim-embd-name").textContent = discs[0].name || "token_embd_f16.bin";
          $("sim-embd-size").textContent = discs[0].size_label || "NVMe";
        }}
        if (discs[1]) {{
          $("sim-ple-name").textContent = discs[1].name || "qwen4_ngram_q8.gguf";
          $("sim-ple-size").textContent = discs[1].size_label || "O_DIRECT";
        }}

        const comps = h.compartments || [];
        for (const c of comps) {{
          const nm = String(c.name || "");
          if (nm.includes("Trunk")) $("sim-trunk-size").textContent = c.size_label;
          if (nm.includes("MoE Experts") || nm.includes("Bit-Plane")) $("sim-moe-size").textContent = c.size_label;
        }}
        if (state.archMode === "dense" && discs[2]) {{
          $("sim-ssd-sub").textContent = `${{discs[2].name}} \u00b7 ${{discs[2].size_label}}`;
        }}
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
          frag.appendChild(el("div", {{ className: "cartridge" + (isLoaded ? " loaded" : "") }}, [
            el("div", {{ className: "cartridge-top" }}, [
              el("span", {{ className: "cartridge-name mono", text: m.id, title: m.id }}),
              el("span", {{ className: "badge " + (isLoaded ? "badge-emerald" : "badge-muted"), text: isLoaded ? "IN VRAM" : "NVMe" }}),
            ]),
            el("div", {{ className: "cartridge-meta mono" }}, [
              el("span", {{ text: `${{m.format || "HARPQ"}} \u00b7 ${{Number(m.disk_gb || 0).toFixed(2)}} GB` }}),
              actionBtn,
            ]),
          ]));
        }}
        list.replaceChildren(frag);
      }}

      function renderTape() {{
        const list = $("tape-list");
        $("tape-count").textContent = `${{state.tapeOps.length}} events`;
        if (!state.tapeOps.length) {{
          list.replaceChildren(el("div", {{ className: "empty-msg", text: "No live engine trace events yet \u2014 send an inference request to watch the neural simulator light up." }}));
          return;
        }}
        const frag = document.createDocumentFragment();
        for (const op of state.tapeOps.slice(0, 45)) {{
          const kind = String(op.kind || "trace");
          let bCls = "badge-amber", bTxt = "EXPERT", detail = "";
          if (kind === "ple_stream") {{
            bCls = "badge-cyan"; bTxt = "PLE NVMe";
            const inCnt = (op.experts_in || []).length;
            const outCnt = (op.experts_out || []).length;
            const swapTag = (inCnt || outCnt) ? ` (+${{inCnt}}/-${{outCnt}} swap)` : "";
            detail = `${{op.embd_sector_hex || "\u2014"}} +${{Number(op.ple_delta_kb || 0).toFixed(0)}}KB \u00b7 E[${{(op.experts || []).join(",")}}]${{swapTag}} \u00b7 ${{op.drafter || ""}} ${{op.n_acc || 0}}/${{op.n_draft || 0}}`;
          }} else if (kind === "dense_step") {{
            bCls = op.phase === "prefill" ? "badge-cyan" : "badge-violet";
            bTxt = op.phase === "prefill" ? "DENSE PRE" : "DENSE NVMe";
            const tps = Number(op.live_tok_s || 0) > 0 ? ` \u00b7 ${{Number(op.live_tok_s).toFixed(1)}} t/s` : "";
            const linfo = op.n_layers ? `${{op.resident_layers || op.n_layers}}/${{op.n_layers}}L p${{op.prefix || 2}}` : "dense";
            detail = `${{op.embd_sector_hex || "\u2014"}} +${{Number(op.emb_delta_kb || 0).toFixed(0)}}KB \u00b7 ${{linfo}} \u00b7 KV ${{Number(op.kv_mb || 0).toFixed(1)}}MB \u00b7 pos=${{op.pos || 0}}${{tps}}`;
          }} else if (kind === "ssd_swap") {{
            bCls = "badge-rose"; bTxt = "SSD SWAP";
            detail = `+${{Number(op.ssd_delta_kb || 0).toFixed(1)}} KB \u00b7 evict=${{op.evict_delta || 0}} \u00b7 pos=${{op.pos || 0}}`;
          }} else if (kind.startsWith("model_")) {{
            bCls = kind === "model_ejected" ? "badge-rose" : "badge-emerald";
            bTxt = kind === "model_ejected" ? "EJECT" : (kind === "model_mounted" ? "MOUNTED" : "MOUNTING");
            detail = `${{op.model || ""}} (${{op.format || ""}}) \u00b7 ${{Number(op.disk_gb || 0).toFixed(2)}} GB \u00b7 ${{op.reason || ""}}`;
          }} else {{
            detail = `${{op.phase || "decode"}} pos=${{op.pos || 0}} tok=${{op.token_id || 0}} \u00b7 E[${{(op.experts || []).join(",")}}]`;
          }}
          const gpuTag = op.gpu_id !== undefined ? `GPU ${{op.gpu_id}}` : "HOST";
          frag.appendChild(el("div", {{ className: "tape-item" }}, [
            el("span", {{ style: "color:var(--ink-dim)", text: fmtTime(op.ts) }}),
            el("span", {{ className: `badge ${{bCls}}`, text: bTxt }}),
            el("span", {{ style: "font-weight:700", text: gpuTag }}),
            el("span", {{ style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap", text: detail, title: detail }}),
            el("span", {{ style: "color:var(--ink-muted)", text: op.client_ip || "" }}),
          ]));
        }}
        list.replaceChildren(frag);
      }}

      // ---------- Request Log & IP Summary ----------
      function renderKpis() {{
        const st = state.stats || {{}};
        $("kpi-total").textContent = fmtNum(st.total_requests || 0);
        $("kpi-active").textContent = fmtNum(st.active_requests || 0);
        $("kpi-ips").textContent = fmtNum(st.unique_ips || 0);
        $("kpi-429").textContent = fmtNum(st.total_429 || 0);
        $("kpi-ptok").textContent = fmtNum(st.total_prompt_tokens || 0);
        $("kpi-ctok").textContent = fmtNum(st.total_completion_tokens || 0);
        const nvmeMb = state.archMode === "dense"
          ? Number(st.total_nvme_odirect_mb || st.total_emb_odirect_mb || 0)
          : Number(st.total_ple_odirect_mb || 0);
        $("kpi-ple").textContent = nvmeMb.toFixed(2) + " MB";
      }}

      function renderIpBar() {{
        const bar = $("ip-bar");
        const frag = document.createDocumentFragment();
        frag.appendChild(el("button", {{
          type: "button",
          className: "ip-pill mono" + (state.selectedIp === "" ? " active-filter" : ""),
          onclick: () => {{ state.selectedIp = ""; renderIpBar(); renderRequestTable(); }},
        }}, [
          el("span", {{ text: "All IPs" }}),
          el("span", {{ className: "badge badge-muted", text: String(state.ipSummary.length) }}),
        ]));
        for (const item of state.ipSummary) {{
          const active = state.selectedIp === item.ip;
          frag.appendChild(el("button", {{
            type: "button",
            className: "ip-pill mono" + (active ? " active-filter" : ""),
            onclick: () => {{ state.selectedIp = active ? "" : item.ip; renderIpBar(); renderRequestTable(); }},
          }}, [
            el("span", {{ text: item.ip }}),
            el("span", {{ className: "badge badge-muted", text: `${{item.requests}} req` }}),
            item.active > 0 ? el("span", {{ className: "badge badge-cyan", text: `${{item.active}} live` }}) : null,
            item.rate_limited > 0 ? el("span", {{ className: "badge badge-rose", text: `${{item.rate_limited}}x 429` }}) : null,
          ]));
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
        $("detail-title").textContent = `Request ${{r.req_id}} \u00b7 ${{r.method}} ${{r.path}}`;
        const fields = [
          ["Timestamp", r.ts || "\u2014"],
          ["Client IP (Resolved)", r.ip || "\u2014"],
          ["Raw Socket Peer", r.raw_ip || "\u2014"],
          ["Client Key / ID", r.client_id || "\u2014"],
          ["API / Stream", `${{r.api_flavor || "\u2014"}} \u00b7 stream=${{Boolean(r.stream)}}`],
          ["Model / GPU", `${{r.model || "\u2014"}} \u00b7 ${{r.gpu_id !== null && r.gpu_id !== undefined ? "GPU " + r.gpu_id : "\u2014"}}`],
          ["State / HTTP", `${{r.state || "\u2014"}} (${{r.status || 0}})`],
          ["Finish Reason", r.finish_reason || "\u2014"],
          ["Prompt / Out Tokens", `${{fmtNum(r.prompt_tokens)}} / ${{fmtNum(r.completion_tokens)}}`],
          ["Tool Calls", `${{r.tool_calls_count || 0}} (tools=${{Boolean(r.has_tools)}})`],
          ["TTFT / Queue Wait", `${{fmtDur(r.ttft_ms)}} / ${{fmtDur(r.queue_wait_ms)}}`],
          ["Steady Speed", `${{Number(r.steady_tok_s || 0).toFixed(1)}} tok/s`],
          ["PLE O_DIRECT / KV", `${{Number(r.ple_odirect_mb || 0).toFixed(2)}} MB / ${{Number(r.kv_committed_gb || 0).toFixed(3)}} GB`],
          ["Duration", fmtDur(r.duration_ms)],
          ["User-Agent", r.user_agent || "\u2014"],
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
            el("strong", {{ text: r.ip || "\u2014" }}),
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
            el("span", {{ text: r.model || "\u2014" }}),
            gpuPill,
          ]);
          const tokCell = el("td", {{ className: "mono" }}, [
            el("span", {{ text: `${{fmtNum(r.prompt_tokens)}} / ${{fmtNum(r.completion_tokens)}}` }}),
            Number(r.tool_calls_count || 0) > 0
              ? el("span", {{ className: "badge badge-amber", text: `${{r.tool_calls_count}} tool`, style: "margin-left:6px" }})
              : null,
          ]);
          const speedTxt = Number(r.steady_tok_s || 0) > 0
            ? `${{Number(r.steady_tok_s).toFixed(1)}} t/s \u00b7 ${{fmtDur(r.ttft_ms)}}`
            : (Number(r.ttft_ms || 0) > 0 ? `TTFT ${{fmtDur(r.ttft_ms)}}` : "\u2014");

          frag.appendChild(el("tr", {{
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
          ]));
        }}
        tbody.replaceChildren(frag);
      }}

      // ---------- Snapshot & Live SSE Integration ----------
      function upsertRequest(snap) {{
        if (!snap || !snap.req_id) return;
        const existed = state.logsMap.has(snap.req_id);
        state.logsMap.set(snap.req_id, snap);
        if (!existed) {{
          state.logsOrder.unshift(snap.req_id);
          if (state.logsOrder.length > 500) state.logsMap.delete(state.logsOrder.pop());
        }}
        if (state.selectedReqId === snap.req_id) openDetailDrawer(snap);
      }}

      function recomputeQuickStats() {{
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

          syncArchitectureMode(payload.hierarchy);
          // Seed expert heatmap OR dense layer matrix from recent historical ops on initial page open
          if (state.busOpCounter === 0 && state.tapeOps.length > 0) {{
            if (state.archMode === "dense") {{
              const denseOps = state.tapeOps.filter((o) => o.arch === "dense" || o.kind === "dense_step");
              const nL = state.denseLayerCells.length;
              for (let i = 0; i < denseOps.length; i++) {{
                for (let l = 0; l < nL; l++) state.denseLayerHits[l] += 1;
              }}
              const latestD = denseOps[0];
              if (latestD) {{
                renderDenseLayerMatrix();
                renderDenseModuleTray(latestD);
                $("sim-embd-hex").textContent = latestD.embd_sector_hex || "idle";
                $("sim-embd-tok").textContent = `tok #${{latestD.token_id || 0}}`;
                $("sim-kv-mb").textContent = `${{Number(latestD.kv_mb || 0).toFixed(1)}} MB`;
                $("sim-kv-slabs").textContent = `${{latestD.kv_slabs || 0}} slab${{latestD.kv_slabs === 1 ? "" : "s"}}`;
                setLedStrip("kv-slab-leds", Math.max(latestD.kv_slabs > 0 ? 1 : 0, Math.min(8, Number(latestD.kv_slabs || 0))), "on-violet");
                $("sim-gdn-pos").textContent = fmtNum(latestD.pos || 0);
              }}
            }} else {{
              for (let i = state.tapeOps.length - 1; i >= 0; i--) {{
                const op = state.tapeOps[i];
                if (Array.isArray(op.experts)) {{
                  for (const eid of op.experts) {{
                    state.expertHits[Number(eid) & 255] += 1;
                    state.expertLastGpu[Number(eid) & 255] = Number(op.gpu_id || 0);
                  }}
                }}
              }}
              const latest = state.tapeOps.find((o) => Array.isArray(o.experts) && o.experts.length > 0);
              if (latest) {{
                state.activeExperts = new Set(latest.experts);
                renderExpertTray(latest.experts, latest.experts_in || [], latest.experts_kept || [], latest.experts_out || []);
                $("sim-embd-hex").textContent = latest.embd_sector_hex || "idle";
                $("sim-embd-tok").textContent = `tok #${{latest.token_id || 0}}`;
                $("sim-ple-cum").textContent = `${{Number((state.stats && state.stats.total_ple_odirect_mb) || 0).toFixed(2)}} MB`;
                $("sim-kv-mb").textContent = `${{Number(latest.kv_mb || 0).toFixed(1)}} MB`;
                $("sim-kv-slabs").textContent = `${{latest.kv_slabs || 0}} slab${{latest.kv_slabs === 1 ? "" : "s"}}`;
                setLedStrip("kv-slab-leds", Math.max(latest.kv_slabs > 0 ? 1 : 0, Math.min(8, Number(latest.kv_slabs || 0))), "on-violet");
                $("sim-gdn-pos").textContent = fmtNum(latest.pos || 0);
              }}
              renderExpertMatrix();
            }}
          }}
        }}
        renderHeaderAndModules();
        renderCartridges();
        renderGpuFocusBar();
        renderGpuBlades();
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
        if (state.sse) {{ state.sse.close(); state.sse = null; }}
        if (state.reconnectTimer) {{ clearTimeout(state.reconnectTimer); state.reconnectTimer = null; }}
        let url = apiUrl("/v1/harpq/events");
        if (state.apiKey) url += "?api_key=" + encodeURIComponent(state.apiKey);
        setSseStatus("warn", "CONNECTING");
        const es = new EventSource(url);
        state.sse = es;

        es.onopen = () => setSseStatus("live", "LIVE SSE");

        es.addEventListener("snapshot", (ev) => {{
          try {{ applySnapshot(JSON.parse(ev.data)); setSseStatus("live", "LIVE SSE"); }} catch (_e) {{}}
        }});

        es.addEventListener("req_update", (ev) => {{
          try {{
            upsertRequest(JSON.parse(ev.data));
            recomputeQuickStats();
            renderKpis();
            renderIpBar();
            renderRequestTable();
          }} catch (_e) {{}}
        }});

        es.addEventListener("disc_op", (ev) => {{
          try {{
            const data = JSON.parse(ev.data);
            if (data.gpu_slot) state.gpuSlots.set(Number(data.gpu_slot.gpu_id), data.gpu_slot);
            if (data.op) {{
              state.tapeOps.unshift(data.op);
              if (state.tapeOps.length > 80) state.tapeOps.pop();
              applyDiscOpToSimulator(data.op);
            }}
            renderGpuBlades();
            renderTape();
          }} catch (_e) {{}}
        }});

        es.addEventListener("gpu_idle", (ev) => {{
          try {{
            const slot = JSON.parse(ev.data);
            state.gpuSlots.set(Number(slot.gpu_id), slot);
            renderGpuBlades();
            const anyBusy = Array.from(state.gpuSlots.values()).some((s) => s.state === "prefill" || s.state === "decoding");
            if (!anyBusy) {{
              $("sim-phase-badge").textContent = "STANDBY";
              $("sim-phase-badge").className = "badge badge-muted mono";
            }}
          }} catch (_e) {{}}
        }});

        es.addEventListener("model_swap", (ev) => {{
          try {{
            const op = JSON.parse(ev.data);
            state.tapeOps.unshift(op);
            if (state.tapeOps.length > 80) state.tapeOps.pop();
            const isEj = op.kind === "model_ejected";
            flashModule("mod-cartridge", isEj ? "rose" : "emerald", 1800);
            fireWire("w-cart-ring", isEj ? "rose" : "emerald", true);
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
            renderHeaderAndModules();
            renderKpis();
          }} catch (_e) {{}}
        }});

        es.onerror = () => {{
          setSseStatus("warn", "RECONNECTING");
          es.close();
          state.sse = null;
          if (!state.reconnectTimer) {{
            state.reconnectTimer = setTimeout(() => {{ state.reconnectTimer = null; bootstrap(); }}, 2500);
          }}
        }};
      }}

      // Auto-recompute curved SVG Bezier wires whenever viewport/canvas resizes
      const ro = new ResizeObserver(() => requestAnimationFrame(rebuildWires));
      ro.observe($("sim-canvas-wrap"));
      window.addEventListener("resize", () => requestAnimationFrame(rebuildWires));

      async function bootstrap() {{
        if (expertCells.length === 0) initStaticGrids();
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
